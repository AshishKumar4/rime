//! Stage 4 Causal Depthwise Conv1D (+ Optional SiLU Activation + Streaming State Carry)
//! Forward & Backward Direct PTX Emitters (`sm_80`..`sm_120a`).
//!
//! Zero-atomic, SMEM-free direct PTX kernels supporting arbitrary channel width `C` and arbitrary
//! kernel width `W >= 1` (no fixed cutoff), optional `init_state[B, W-1, C]` /
//! `final_state[B, W-1, C]` / `d_state_in[B, W-1, C]` / `d_final_state[B, W-1, C]` for zero-copy
//! streaming decode & chunked training, optional bias, and optional fused SiLU activation:
//! - Short taps (`W <= 16`): unrolled single-pass `W-1` register shift buffer (reads `x` once,
//!   writes `final_state` and `dx`/`d_state_in` directly from shift registers, zero atomics).
//! - Long taps (`W > 16`): constant-register streaming loop (zero register growth with `W`,
//!   zero SMEM, zero atomics — each thread owns one channel `c` exclusively).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType,
};
use crate::codegen::legalize::{IsaRequest, NvidiaTargetFacts};
use crate::codegen::recurrence::{
    PlannedRecurrenceKernel, finalize_planned_recurrence_kernel, legalize_recurrence_request,
};
use crate::codegen::recurrence::plan::{
    RecurrenceKernelKind, RecurrencePlanError, RecurrencePlanRequest,
    derive_recurrence_plan,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{
    emit_gate_act_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Maximum kernel width lowered to unrolled scalar shift registers (keeps bwd <= 64 FP32 regs,
/// 0 spills); wider filters automatically use the constant-register streaming loop.
const CONV1D_REG_SHIFT_MAX_WIDTH: u32 = 16;

/// Complete specification for Stage 4 causal depthwise conv1d forward/backward kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthwiseConv1dSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: RecurrencePlanRequest,
}

/// Emits 64-bit element byte address `base + ((bt_base + t) * C + c) * elem_bytes` into `%rd_ptr`.
fn emit_btc_addr(body: &mut Vec<String>, base_reg: &str, t_reg: &str, elem_bytes: u32) {
    body.push(format!("cvt.u64.u32 %rd_tmp, {t_reg};"));
    body.push("add.u64 %rd_el, %rd_bt_base, %rd_tmp;".into());
    body.push("mul.lo.u64 %rd_el, %rd_el, %rd_C;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
    if elem_bytes == 4 {
        body.push("shl.b64 %rd_off, %rd_el, 2;".into());
    } else if elem_bytes == 2 {
        body.push("shl.b64 %rd_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_off, %rd_el;".into());
    }
    body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"));
}

/// Emits 64-bit state element byte address `base + (b * state_len + s) * C * elem_bytes + c * elem_bytes`.
fn emit_state_addr_imm(body: &mut Vec<String>, base_reg: &str, s_imm: u32, elem_bytes: u32) {
    if s_imm == 0 {
        body.push("mov.u64 %rd_el, %rd_bs_base;".into());
    } else {
        body.push(format!("add.u64 %rd_el, %rd_bs_base, {s_imm};"));
    }
    body.push("mul.lo.u64 %rd_el, %rd_el, %rd_C;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
    if elem_bytes == 4 {
        body.push("shl.b64 %rd_off, %rd_el, 2;".into());
    } else if elem_bytes == 2 {
        body.push("shl.b64 %rd_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_off, %rd_el;".into());
    }
    body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"));
}

/// Emits 64-bit state element byte address `base + (b * state_len + s_reg) * C * elem_bytes + c * elem_bytes`.
fn emit_state_addr_reg(body: &mut Vec<String>, base_reg: &str, s_reg: &str, elem_bytes: u32) {
    body.push(format!("cvt.u64.u32 %rd_tmp, {s_reg};"));
    body.push("add.u64 %rd_el, %rd_bs_base, %rd_tmp;".into());
    body.push("mul.lo.u64 %rd_el, %rd_el, %rd_C;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
    if elem_bytes == 4 {
        body.push("shl.b64 %rd_off, %rd_el, 2;".into());
    } else if elem_bytes == 2 {
        body.push("shl.b64 %rd_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_off, %rd_el;".into());
    }
    body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"));
}

/// Emits causal depthwise conv1d forward kernel (`[B, T, C]` + `weight[C, W]` -> `[B, T, C]`
/// and optional `final_state[B, W-1, C]`) across arbitrary `W >= 1` (`W <= 16` unrolled shift
/// registers; `W > 16` constant-register streaming loop).
pub fn emit_depthwise_conv1d_fwd_ptx(
    spec: DepthwiseConv1dSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_depthwise_conv1d_fwd_ptx_with_facts(spec, facts)
}

/// Plans causal depthwise conv1d forward kernel against explicit hardware `facts` without
/// emitting PTX or running `audit_protocol`.
pub fn plan_depthwise_conv1d_fwd_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::DepthwiseConv1dFwd) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_recurrence_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let w_len = plan.conv_width;
    let state_len = w_len - 1;
    let has_sin = req.has_state_in;
    let has_sout = req.has_state_out;

    let kernel_name = format!(
        "rime_rec_conv1d_fwd_{}_w{}_t{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        w_len,
        threads,
        if req.has_bias { "_b" } else { "" },
        if req.has_silu { "_silu" } else { "" },
        if has_sin { "_sin" } else { "" },
        if has_sout { "_sout" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 2 };

    let mut params = vec![
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_c, DimConstraint::Fixed(w_len), d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any; 2];

    if req.has_bias {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_sin {
        params.push(PtxParam { name: "p_state_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(3),
        dims: [eq_b, eq_t, eq_c, d_any, d_any],
        same_dtype_as_arg: Some(0),
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);

    if has_sout {
        params.push(PtxParam { name: "p_state_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.extend([
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_channels".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 2 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 2, div: threads, mul: 1 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits causal depthwise conv1d forward kernel against explicit hardware `facts`
/// (validating `facts.target_sm == spec.target_sm`).
pub fn emit_depthwise_conv1d_fwd_ptx_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let planned = plan_depthwise_conv1d_fwd_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let w_len = plan.conv_width;
    let state_len = w_len - 1;
    let has_sin = req.has_state_in;
    let has_sout = req.has_state_out;
    let use_reg_shift = w_len <= CONV1D_REG_SHIFT_MAX_WIDTH;

    let mut body = Vec::with_capacity(224);
    body.push("// Stage 4 causal depthwise conv1d forward (optional SiLU + streaming state carry)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    if req.has_bias {
        body.push("ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    if has_sin {
        body.push("ld.param.u64 %rd_sin, [p_state_in]; cvta.to.global.u64 %rd_sin, %rd_sin;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    if has_sout {
        body.push("ld.param.u64 %rd_sout, [p_state_out]; cvta.to.global.u64 %rd_sout, %rd_sout;".into());
    }
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    body.push("ld.param.u32 %r_C, [p_channels];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_b, %ctaid.x;".into());
    body.push("mov.u32 %r_cy, %ctaid.y;".into());
    body.push(format!("mad.lo.u32 %r_c, %r_cy, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_c, %r_C;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    body.push("cvt.u64.u32 %rd_C, %r_C;".into());
    body.push("cvt.u64.u32 %rd_c, %r_c;".into());
    body.push("mul.wide.u32 %rd_bt_base, %r_b, %r_T;".into());
    if state_len > 0 {
        body.push(format!("mul.wide.u32 %rd_bs_base, %r_b, {state_len};"));
    }
    body.push(format!("mul.wide.u32 %rd_wrow, %r_c, {};", w_len * 4));
    body.push("add.u64 %rd_wrow, %rd_w, %rd_wrow;".into());
    if req.has_bias {
        body.push("shl.b64 %rd_off, %rd_c, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_bias, %rd_off;".into());
        body.push("ld.global.f32 %f_bias, [%rd_ptr];".into());
    }

    if use_reg_shift {
        for k in 0..w_len {
            body.push(format!("ld.global.f32 %f_w{k}, [%rd_wrow + {}];", k * 4));
        }
        for s in 0..state_len {
            if has_sin {
                emit_state_addr_imm(&mut body, "%rd_sin", s, elem_bytes);
                emit_scalar_load_to_f32(&mut body, &format!("%f_s{s}"), "%rd_ptr", spec.io_dtype);
            } else {
                body.push(format!("mov.f32 %f_s{s}, 0f00000000;"));
            }
        }

        body.push("mov.u32 %r_t, 0;".into());
        body.push("L_T:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
        body.push("@%p_done bra L_T_END;".into());

        emit_btc_addr(&mut body, "%rd_x", "%r_t", elem_bytes);
        emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);

        if req.has_bias {
            body.push("mov.f32 %f_acc, %f_bias;".into());
        } else {
            body.push("mov.f32 %f_acc, 0f00000000;".into());
        }
        for k in 0..state_len {
            body.push(format!("fma.rn.f32 %f_acc, %f_s{k}, %f_w{k}, %f_acc;"));
        }
        body.push(format!("fma.rn.f32 %f_acc, %f_cur, %f_w{state_len}, %f_acc;"));

        if req.has_silu {
            emit_gate_act_f32(&mut body, "%f_acc", "%f_acc", None, GateActivation::Silu, req.accurate);
        }
        emit_btc_addr(&mut body, "%rd_out", "%r_t", elem_bytes);
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);

        if state_len > 0 {
            for s in 0..(state_len - 1) {
                body.push(format!("mov.f32 %f_s{s}, %f_s{};", s + 1));
            }
            body.push(format!("mov.f32 %f_s{}, %f_cur;", state_len - 1));
        }

        body.push("add.u32 %r_t, %r_t, 1;".into());
        body.push("bra L_T;".into());
        body.push("L_T_END:".into());

        if has_sout {
            for s in 0..state_len {
                emit_state_addr_imm(&mut body, "%rd_sout", s, elem_bytes);
                emit_scalar_store_from_f32(&mut body, "%rd_ptr", &format!("%f_s{s}"), spec.io_dtype);
            }
        }
    } else {
        // Arbitrary long-tap streaming loop (`W > 16`): constant registers, zero SMEM, zero spills.
        body.push("mov.u32 %r_t, 0;".into());
        body.push("L_T:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
        body.push("@%p_done bra L_T_END;".into());

        if req.has_bias {
            body.push("mov.f32 %f_acc, %f_bias;".into());
        } else {
            body.push("mov.f32 %f_acc, 0f00000000;".into());
        }
        body.push("mov.u32 %r_k, 0;".into());
        body.push("L_K:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_kdone, %r_k, {w_len};"));
        body.push("@%p_kdone bra L_K_END;".into());
        body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_wrow, %rd_off;".into());
        body.push("ld.global.f32 %f_wk, [%rd_ptr];".into());
        body.push("add.u32 %r_ts, %r_t, %r_k;".into());
        body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
        body.push("@%p_is_sin bra L_K_SIN;".into());
        body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
        emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
        emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
        body.push("bra L_K_MAC;".into());
        body.push("L_K_SIN:".into());
        if has_sin {
            emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
        } else {
            body.push("mov.f32 %f_cur, 0f00000000;".into());
        }
        body.push("L_K_MAC:".into());
        body.push("fma.rn.f32 %f_acc, %f_cur, %f_wk, %f_acc;".into());
        body.push("add.u32 %r_k, %r_k, 1;".into());
        body.push("bra L_K;".into());
        body.push("L_K_END:".into());

        if req.has_silu {
            emit_gate_act_f32(&mut body, "%f_acc", "%f_acc", None, GateActivation::Silu, req.accurate);
        }
        emit_btc_addr(&mut body, "%rd_out", "%r_t", elem_bytes);
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);

        body.push("add.u32 %r_t, %r_t, 1;".into());
        body.push("bra L_T;".into());
        body.push("L_T_END:".into());

        if has_sout {
            body.push("mov.u32 %r_s, 0;".into());
            body.push("L_SOUT:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_s, {state_len};"));
            body.push("@%p_kdone bra L_SOUT_END;".into());
            body.push("add.u32 %r_ts, %r_T, %r_s;".into());
            body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
            body.push("@%p_is_sin bra L_SOUT_SIN;".into());
            body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
            emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            body.push("bra L_SOUT_ST;".into());
            body.push("L_SOUT_SIN:".into());
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            } else {
                body.push("mov.f32 %f_cur, 0f00000000;".into());
            }
            body.push("L_SOUT_ST:".into());
            emit_state_addr_reg(&mut body, "%rd_sout", "%r_s", elem_bytes);
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_cur", spec.io_dtype);
            body.push("add.u32 %r_s, %r_s, 1;".into());
            body.push("bra L_SOUT;".into());
            body.push("L_SOUT_END:".into());
        }
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = vec![
        "%f_acc".into(),
        "%f_cur".into(),
        "%f_bias".into(),
        "%f_sig_tmp".into(),
        "%f_one_m_sig".into(),
    ];
    let mut u32_names: Vec<&str> = vec![
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_b", "%r_cy", "%r_c", "%r_t", "%r_cvt",
    ];
    let mut pred_names: Vec<&str> = vec!["%p_oob", "%p_done", "%p_sig_zero"];
    if use_reg_shift {
        for k in 0..w_len {
            f32_names.push(format!("%f_w{k}"));
        }
        for s in 0..state_len {
            f32_names.push(format!("%f_s{s}"));
        }
    } else {
        f32_names.push("%f_wk".into());
        u32_names.extend(["%r_k", "%r_s", "%r_ts", "%r_tpos"]);
        pred_names.extend(["%p_kdone", "%p_is_sin"]);
    }

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &pred_names),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::U32, &u32_names),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_w", "%rd_bias", "%rd_sin", "%rd_out", "%rd_sout", "%rd_wrow",
                "%rd_C", "%rd_c", "%rd_bt_base", "%rd_bs_base", "%rd_el", "%rd_off", "%rd_tmp",
                "%rd_ptr",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];

    finalize_planned_recurrence_kernel(Emitter::Conv1d, facts, planned, 2, None, reg_decls, body)
}

/// Emits zero-atomic, deterministic causal depthwise conv1d backward kernel (`dx[B, T, C]`,
/// `dw[C, W]`, optional `dbias[C]`, optional `d_state_in[B, W-1, C]`) with exact fused SiLU
/// derivative and optional `d_final_state[B, W-1, C]` (`has_state_out=true`) cotangent folding
/// across arbitrary `W >= 1`.
pub fn emit_depthwise_conv1d_bwd_ptx(
    spec: DepthwiseConv1dSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_depthwise_conv1d_bwd_ptx_with_facts(spec, facts)
}

/// Plans causal depthwise conv1d backward kernel against explicit hardware `facts` without
/// emitting PTX or running `audit_protocol`.
pub fn plan_depthwise_conv1d_bwd_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::DepthwiseConv1dBwd) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_recurrence_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let w_len = plan.conv_width;
    let state_len = w_len - 1;
    let has_sin = req.has_state_in;
    let has_sout = req.has_state_out;

    let kernel_name = format!(
        "rime_rec_conv1d_bwd_{}_w{}_t{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        w_len,
        threads,
        if req.has_bias { "_b" } else { "" },
        if req.has_silu { "_silu" } else { "" },
        if has_sin { "_sin" } else { "" },
        if has_sout { "_dsout" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 2 };

    let mut params = vec![
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_c, DimConstraint::Fixed(w_len), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_t, eq_c, d_any, d_any], same_dtype_as_arg: Some(0) },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if req.has_bias {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_sin {
        params.push(PtxParam { name: "p_state_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_sout {
        params.push(PtxParam { name: "p_dstate_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, eq_t, eq_c, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_c, DimConstraint::Fixed(w_len), d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    params.push(PtxParam { name: "p_dx".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1)]);
    scalar_rules.extend([ScalarParamRule::Any; 2]);

    if req.has_bias {
        params.push(PtxParam { name: "p_dbias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_sin {
        params.push(PtxParam { name: "p_dstate_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.extend([
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_channels".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 2 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 0, dim: 2, div: threads, mul: 1 },
        GridDimRule::Fixed(1),
        GridDimRule::Fixed(1),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits causal depthwise conv1d backward kernel against explicit hardware `facts`
/// (validating `facts.target_sm == spec.target_sm`).
pub fn emit_depthwise_conv1d_bwd_ptx_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let planned = plan_depthwise_conv1d_bwd_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let w_len = plan.conv_width;
    let state_len = w_len - 1;
    let has_sin = req.has_state_in;
    let has_sout = req.has_state_out;
    let use_reg_shift = w_len <= CONV1D_REG_SHIFT_MAX_WIDTH;

    let mut body = Vec::with_capacity(288);
    body.push("// Stage 4 causal depthwise conv1d backward (zero-atomic + exact d_state_in + d_final_state)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
    if req.has_bias {
        body.push("ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into());
        body.push("ld.param.u64 %rd_dbias, [p_dbias]; cvta.to.global.u64 %rd_dbias, %rd_dbias;".into());
    }
    if has_sin {
        body.push("ld.param.u64 %rd_sin, [p_state_in]; cvta.to.global.u64 %rd_sin, %rd_sin;".into());
        body.push("ld.param.u64 %rd_dsin, [p_dstate_in]; cvta.to.global.u64 %rd_dsin, %rd_dsin;".into());
    }
    if has_sout {
        body.push("ld.param.u64 %rd_dsout, [p_dstate_out]; cvta.to.global.u64 %rd_dsout, %rd_dsout;".into());
    }
    body.push("ld.param.u64 %rd_dx, [p_dx]; cvta.to.global.u64 %rd_dx, %rd_dx;".into());
    body.push("ld.param.u64 %rd_dw, [p_dw]; cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    body.push("ld.param.u32 %r_C, [p_channels];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push(format!("mad.lo.u32 %r_c, %r_cx, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_c, %r_C;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    body.push("cvt.u64.u32 %rd_C, %r_C;".into());
    body.push("cvt.u64.u32 %rd_c, %r_c;".into());
    body.push(format!("mul.wide.u32 %rd_wrow, %r_c, {};", w_len * 4));
    body.push("add.u64 %rd_dwrow, %rd_dw, %rd_wrow;".into());
    body.push("add.u64 %rd_wrow, %rd_w, %rd_wrow;".into());

    if req.has_bias {
        body.push("shl.b64 %rd_off, %rd_c, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_bias, %rd_off;".into());
        body.push("ld.global.f32 %f_bias, [%rd_ptr];".into());
        body.push("mov.f32 %f_dbias, 0f00000000;".into());
    }

    if use_reg_shift {
        for k in 0..w_len {
            body.push(format!("ld.global.f32 %f_w{k}, [%rd_wrow + {}];", k * 4));
            body.push(format!("mov.f32 %f_dw{k}, 0f00000000;"));
        }

        body.push("mov.u32 %r_b, 0;".into());
        body.push("L_B:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_bdone, %r_b, %r_B;".into());
        body.push("@%p_bdone bra L_B_END;".into());
        body.push("mul.wide.u32 %rd_bt_base, %r_b, %r_T;".into());
        if state_len > 0 {
            body.push(format!("mul.wide.u32 %rd_bs_base, %r_b, {state_len};"));
        }

        for s in 0..state_len {
            if has_sin {
                emit_state_addr_imm(&mut body, "%rd_sin", s, elem_bytes);
                emit_scalar_load_to_f32(&mut body, &format!("%f_s{s}"), "%rd_ptr", spec.io_dtype);
            } else {
                body.push(format!("mov.f32 %f_s{s}, 0f00000000;"));
            }
            body.push(format!("mov.f32 %f_dx{s}, 0f00000000;"));
        }

        body.push("mov.u32 %r_t, 0;".into());
        body.push("L_T:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
        body.push("@%p_done bra L_T_END;".into());

        emit_btc_addr(&mut body, "%rd_x", "%r_t", elem_bytes);
        emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
        emit_btc_addr(&mut body, "%rd_dy", "%r_t", elem_bytes);
        emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);

        if req.has_silu {
            if req.has_bias {
                body.push("mov.f32 %f_pre, %f_bias;".into());
            } else {
                body.push("mov.f32 %f_pre, 0f00000000;".into());
            }
            for k in 0..state_len {
                body.push(format!("fma.rn.f32 %f_pre, %f_s{k}, %f_w{k}, %f_pre;"));
            }
            body.push(format!("fma.rn.f32 %f_pre, %f_cur, %f_w{state_len}, %f_pre;"));
            emit_gate_act_f32(
                &mut body,
                "%f_pre",
                "%f_act",
                Some("%f_slope"),
                GateActivation::Silu,
                req.accurate,
            );
            body.push("mul.f32 %f_dy, %f_dy, %f_slope;".into());
        }

        if req.has_bias {
            body.push("add.f32 %f_dbias, %f_dbias, %f_dy;".into());
        }

        for k in 0..state_len {
            body.push(format!("fma.rn.f32 %f_dw{k}, %f_dy, %f_s{k}, %f_dw{k};"));
        }
        body.push(format!("fma.rn.f32 %f_dw{state_len}, %f_dy, %f_cur, %f_dw{state_len};"));

        if state_len == 0 {
            body.push("mul.f32 %f_dx_new, %f_dy, %f_w0;".into());
            emit_btc_addr(&mut body, "%rd_dx", "%r_t", 4);
            body.push("st.global.f32 [%rd_ptr], %f_dx_new;".into());
        } else {
            for k in 0..state_len {
                body.push(format!("fma.rn.f32 %f_dx{k}, %f_dy, %f_w{k}, %f_dx{k};"));
            }
            body.push(format!("mul.f32 %f_dx_new, %f_dy, %f_w{state_len};"));
            body.push(format!("setp.lt.u32 %p_is_sin, %r_t, {state_len};"));
            body.push("@%p_is_sin bra L_ST_SIN;".into());
            body.push(format!("sub.u32 %r_tpos, %r_t, {state_len};"));
            emit_btc_addr(&mut body, "%rd_dx", "%r_tpos", 4);
            body.push("st.global.f32 [%rd_ptr], %f_dx0;".into());
            body.push("bra L_ST_DONE;".into());
            body.push("L_ST_SIN:".into());
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_dsin", "%r_t", 4);
                body.push("st.global.f32 [%rd_ptr], %f_dx0;".into());
            }
            body.push("L_ST_DONE:".into());
            for s in 0..(state_len - 1) {
                body.push(format!("mov.f32 %f_dx{s}, %f_dx{};", s + 1));
                body.push(format!("mov.f32 %f_s{s}, %f_s{};", s + 1));
            }
            body.push(format!("mov.f32 %f_dx{}, %f_dx_new;", state_len - 1));
            body.push(format!("mov.f32 %f_s{}, %f_cur;", state_len - 1));
        }

        body.push("add.u32 %r_t, %r_t, 1;".into());
        body.push("bra L_T;".into());
        body.push("L_T_END:".into());

        // Flush the remaining `state_len` accumulated gradients, folding optional `d_final_state`
        // (`final_state[s]` equals padded input `P[T + s]`, the exact slot flushed by `%f_dx{s}`).
        for s in 0..state_len {
            if has_sout {
                emit_state_addr_imm(&mut body, "%rd_dsout", s, elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_tmp", "%rd_ptr", spec.io_dtype);
                body.push(format!("add.f32 %f_dx{s}, %f_dx{s}, %f_tmp;"));
            }
            body.push(format!("add.u32 %r_ts, %r_T, {s};"));
            body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
            body.push(format!("@%p_is_sin bra L_FL_SIN_{s};"));
            body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
            emit_btc_addr(&mut body, "%rd_dx", "%r_tpos", 4);
            body.push(format!("st.global.f32 [%rd_ptr], %f_dx{s};"));
            body.push(format!("bra L_FL_END_{s};"));
            body.push(format!("L_FL_SIN_{s}:"));
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_dsin", "%r_ts", 4);
                body.push(format!("st.global.f32 [%rd_ptr], %f_dx{s};"));
            }
            body.push(format!("L_FL_END_{s}:"));
        }

        body.push("add.u32 %r_b, %r_b, 1;".into());
        body.push("bra L_B;".into());
        body.push("L_B_END:".into());

        // Guard 16-byte `st.global.v4.f32` against unaligned foreign subviews (`base % 16 != 0`).
        if w_len.is_multiple_of(4) {
            body.push("cvt.u32.u64 %r_t, %rd_dwrow;".into());
            body.push("and.b32 %r_t, %r_t, 15;".into());
            body.push("setp.ne.u32 %p_dw_v4, %r_t, 0;".into());
            body.push("@%p_dw_v4 bra L_DW_SHORT_SCAL;".into());
            for k in (0..w_len).step_by(4) {
                let taps: Vec<String> = (k..k + 4).map(|k| format!("%f_dw{k}")).collect();
                body.push(format!("st.global.v4.f32 [%rd_dwrow + {}], {{{}}};", k * 4, taps.join(", ")));
            }
            body.push("bra L_DW_SHORT_DONE;".into());
            body.push("L_DW_SHORT_SCAL:".into());
            for k in 0..w_len {
                body.push(format!("st.global.f32 [%rd_dwrow + {}], %f_dw{k};", k * 4));
            }
            body.push("L_DW_SHORT_DONE:".into());
        } else {
            for k in 0..w_len {
                body.push(format!("st.global.f32 [%rd_dwrow + {}], %f_dw{k};", k * 4));
            }
        }
    } else {
        // Arbitrary long-tap backward (`W > 16`): thread `c` owns channel `c` exclusively across
        // all `b, t, k, s`. Eliminates per-tap global RMW on `dx`, `d_state_in`, and `dw`:
        // - If `has_silu`, Pass A computes `dy_post[t]` once and stages it in `dx[b, t]` (1 write).
        // - Pass B accumulates each `dw[k]` in a register over `t` (1 store/RMW per batch, not per tap).
        // - Pass C computes each `d_state_in[s]` in a register (1 write, folding `d_state_out`).
        // - Pass D sweeps `t_pos = 0..T-1` forward, reading `dy_post[t_pos + d]` (`>= t_pos`, strictly
        //   untouched in `dx` when `has_silu`) and writing final `dx[t_pos]` once (folding `d_state_out`).
        body.push("mov.u32 %r_b, 0;".into());
        body.push("L_B:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_bdone, %r_b, %r_B;".into());
        body.push("@%p_bdone bra L_B_END;".into());
        body.push("mul.wide.u32 %rd_bt_base, %r_b, %r_T;".into());
        body.push(format!("mul.wide.u32 %rd_bs_base, %r_b, {state_len};"));

        let load_dy_post = |body: &mut Vec<String>, t_reg: &str, dst: &str| {
            if req.has_silu {
                emit_btc_addr(body, "%rd_dx", t_reg, 4);
                body.push(format!("ld.global.f32 {dst}, [%rd_ptr];"));
            } else {
                emit_btc_addr(body, "%rd_dy", t_reg, elem_bytes);
                emit_scalar_load_to_f32(body, dst, "%rd_ptr", spec.io_dtype);
            }
        };

        if req.has_silu {
            // Pass A: compute `dy_post[b, t] = dy[b, t] * silu'(pre[b, t])` once and stage in `dx[b, t]`.
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_T_END;".into());
            emit_btc_addr(&mut body, "%rd_dy", "%r_t", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);
            if req.has_bias {
                body.push("mov.f32 %f_pre, %f_bias;".into());
            } else {
                body.push("mov.f32 %f_pre, 0f00000000;".into());
            }
            body.push("mov.u32 %r_k, 0;".into());
            body.push("L_PRE_K:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_k, {w_len};"));
            body.push("@%p_kdone bra L_PRE_K_END;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_wrow, %rd_off;".into());
            body.push("ld.global.f32 %f_wk, [%rd_ptr];".into());
            body.push("add.u32 %r_ts, %r_t, %r_k;".into());
            body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
            body.push("@%p_is_sin bra L_PK_SIN;".into());
            body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
            emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            body.push("bra L_PK_MAC;".into());
            body.push("L_PK_SIN:".into());
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            } else {
                body.push("mov.f32 %f_cur, 0f00000000;".into());
            }
            body.push("L_PK_MAC:".into());
            body.push("fma.rn.f32 %f_pre, %f_cur, %f_wk, %f_pre;".into());
            body.push("add.u32 %r_k, %r_k, 1;".into());
            body.push("bra L_PRE_K;".into());
            body.push("L_PRE_K_END:".into());
            emit_gate_act_f32(
                &mut body,
                "%f_pre",
                "%f_act",
                Some("%f_slope"),
                GateActivation::Silu,
                req.accurate,
            );
            body.push("mul.f32 %f_dy, %f_dy, %f_slope;".into());
            if req.has_bias {
                body.push("add.f32 %f_dbias, %f_dbias, %f_dy;".into());
            }
            emit_btc_addr(&mut body, "%rd_dx", "%r_t", 4);
            body.push("st.global.f32 [%rd_ptr], %f_dy;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_T;".into());
            body.push("L_T_END:".into());
        } else if req.has_bias {
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DB_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_DB_END;".into());
            emit_btc_addr(&mut body, "%rd_dy", "%r_t", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);
            body.push("add.f32 %f_dbias, %f_dbias, %f_dy;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DB_T;".into());
            body.push("L_DB_END:".into());
        }

        // Pass B: accumulate `dw[k..k+4]` in 4 registers over all `t` so aligned 4-tap runs use
        // 16-byte `st.global.v4.f32` (and `ld.global.v4.f32` when `b > 0`), with a scalar tail
        // only for the remaining `< 4` taps (or unaligned rows when `w_len % 4 != 0`).
        body.push("setp.eq.u32 %p_b0, %r_b, 0;".into());
        let w_vec = (w_len / 4) * 4;
        if w_vec > 0 {
            body.push("cvt.u32.u64 %r_k, %rd_dwrow;".into());
            body.push("and.b32 %r_k, %r_k, 15;".into());
            body.push("setp.eq.u32 %p_dw_v4, %r_k, 0;".into());
            body.push("mov.u32 %r_k, 0;".into());
            body.push("L_DW4_K:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_k, {w_vec};"));
            body.push("@%p_kdone bra L_DW4_K_END;".into());
            body.push("mov.f32 %f_dw0, 0f00000000;".into());
            body.push("mov.f32 %f_dw1, 0f00000000;".into());
            body.push("mov.f32 %f_dw2, 0f00000000;".into());
            body.push("mov.f32 %f_dw3, 0f00000000;".into());
            body.push("@%p_b0 bra L_DW4_ACC;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("@!%p_dw_v4 bra L_DW4_LD_SC;".into());
            body.push("ld.global.v4.f32 {%f_dw0, %f_dw1, %f_dw2, %f_dw3}, [%rd_ptr];".into());
            body.push("bra L_DW4_ACC;".into());
            body.push("L_DW4_LD_SC:".into());
            for j in 0..4u32 {
                let off = if j == 0 {
                    "[%rd_ptr]".to_string()
                } else {
                    format!("[%rd_ptr + {}]", j * 4)
                };
                body.push(format!("ld.global.f32 %f_dw{j}, {off};"));
            }
            body.push("L_DW4_ACC:".into());
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DW4_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_DW4_T_END;".into());
            load_dy_post(&mut body, "%r_t", "%f_dy");
            for j in 0..4u32 {
                body.push("add.u32 %r_ts, %r_t, %r_k;".into());
                if j > 0 {
                    body.push(format!("add.u32 %r_ts, %r_ts, {j};"));
                }
                body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
                body.push(format!("@%p_is_sin bra L_DW4_SIN_{j};"));
                body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
                emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
                body.push(format!("bra L_DW4_MAC_{j};"));
                body.push(format!("L_DW4_SIN_{j}:"));
                if has_sin {
                    emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
                    emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
                } else {
                    body.push("mov.f32 %f_cur, 0f00000000;".into());
                }
                body.push(format!("L_DW4_MAC_{j}:"));
                body.push(format!("fma.rn.f32 %f_dw{j}, %f_dy, %f_cur, %f_dw{j};"));
            }
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DW4_T;".into());
            body.push("L_DW4_T_END:".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("@!%p_dw_v4 bra L_DW4_ST_SC;".into());
            body.push("st.global.v4.f32 [%rd_ptr], {%f_dw0, %f_dw1, %f_dw2, %f_dw3};".into());
            body.push("bra L_DW4_NEXT;".into());
            body.push("L_DW4_ST_SC:".into());
            for j in 0..4u32 {
                let off = if j == 0 {
                    "[%rd_ptr]".to_string()
                } else {
                    format!("[%rd_ptr + {}]", j * 4)
                };
                body.push(format!("st.global.f32 {off}, %f_dw{j};"));
            }
            body.push("L_DW4_NEXT:".into());
            body.push("add.u32 %r_k, %r_k, 4;".into());
            body.push("bra L_DW4_K;".into());
            body.push("L_DW4_K_END:".into());
        }
        if w_vec < w_len {
            body.push(format!("mov.u32 %r_k, {w_vec};"));
            body.push("L_DW_K:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_k, {w_len};"));
            body.push("@%p_kdone bra L_DW_K_END;".into());
            body.push("mov.f32 %f_tmp, 0f00000000;".into());
            body.push("@%p_b0 bra L_DW_ACC;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("L_DW_ACC:".into());
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DW_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_DW_T_END;".into());
            load_dy_post(&mut body, "%r_t", "%f_dy");
            body.push("add.u32 %r_ts, %r_t, %r_k;".into());
            body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
            body.push("@%p_is_sin bra L_DW_SIN;".into());
            body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
            emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            body.push("bra L_DW_MAC;".into());
            body.push("L_DW_SIN:".into());
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            } else {
                body.push("mov.f32 %f_cur, 0f00000000;".into());
            }
            body.push("L_DW_MAC:".into());
            body.push("fma.rn.f32 %f_tmp, %f_dy, %f_cur, %f_tmp;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DW_T;".into());
            body.push("L_DW_T_END:".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
            body.push("add.u32 %r_k, %r_k, 1;".into());
            body.push("bra L_DW_K;".into());
            body.push("L_DW_K_END:".into());
        }

        // Pass C: compute each `d_state_in[s]` in `%f_tmp` and store once (folding `d_state_out`).
        if has_sin {
            body.push("mov.u32 %r_s, 0;".into());
            body.push("L_DSIN_S:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_s, {state_len};"));
            body.push("@%p_kdone bra L_DSIN_END;".into());
            body.push("mov.f32 %f_tmp, 0f00000000;".into());
            if has_sout {
                body.push("setp.lt.u32 %p_is_sin, %r_s, %r_T;".into());
                body.push("@%p_is_sin bra L_DSIN_NO_SOUT;".into());
                body.push("sub.u32 %r_ts, %r_s, %r_T;".into());
                emit_state_addr_reg(&mut body, "%rd_dsout", "%r_ts", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_tmp", "%rd_ptr", spec.io_dtype);
                body.push("L_DSIN_NO_SOUT:".into());
            }
            body.push("add.u32 %r_lim, %r_s, 1;".into());
            body.push("min.u32 %r_lim, %r_lim, %r_T;".into());
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DSIN_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_lim;".into());
            body.push("@%p_done bra L_DSIN_T_END;".into());
            load_dy_post(&mut body, "%r_t", "%f_dy");
            body.push("sub.u32 %r_k, %r_s, %r_t;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_wrow, %rd_off;".into());
            body.push("ld.global.f32 %f_wk, [%rd_ptr];".into());
            body.push("fma.rn.f32 %f_tmp, %f_dy, %f_wk, %f_tmp;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DSIN_T;".into());
            body.push("L_DSIN_T_END:".into());
            emit_state_addr_reg(&mut body, "%rd_dsin", "%r_s", 4);
            body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
            body.push("add.u32 %r_s, %r_s, 1;".into());
            body.push("bra L_DSIN_S;".into());
            body.push("L_DSIN_END:".into());
        }

        // Pass D: sweep `t_pos = 0..T-1` forward, gathering `dy_post[t_pos + d]` (`d >= 0` stays
        // strictly >= `t_pos` so staged `dx` is never clobbered before read) and writing `dx[t_pos]` once.
        body.push("mov.u32 %r_tpos, 0;".into());
        body.push("L_DX_T:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_done, %r_tpos, %r_T;".into());
        body.push("@%p_done bra L_DX_END;".into());
        body.push("mov.f32 %f_tmp, 0f00000000;".into());
        if has_sout {
            body.push(format!("add.u32 %r_ts, %r_tpos, {state_len};"));
            body.push("setp.lt.u32 %p_is_sin, %r_ts, %r_T;".into());
            body.push("@%p_is_sin bra L_DX_NO_SOUT;".into());
            body.push("sub.u32 %r_s, %r_ts, %r_T;".into());
            emit_state_addr_reg(&mut body, "%rd_dsout", "%r_s", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_tmp", "%rd_ptr", spec.io_dtype);
            body.push("L_DX_NO_SOUT:".into());
        }
        body.push("sub.u32 %r_lim, %r_T, %r_tpos;".into());
        body.push(format!("min.u32 %r_lim, %r_lim, {w_len};"));
        body.push("mov.u32 %r_k, 0;".into());
        body.push("L_DX_D:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_kdone, %r_k, %r_lim;".into());
        body.push("@%p_kdone bra L_DX_D_END;".into());
        body.push("add.u32 %r_t, %r_tpos, %r_k;".into());
        load_dy_post(&mut body, "%r_t", "%f_dy");
        body.push(format!("mov.u32 %r_ts, {state_len};"));
        body.push("sub.u32 %r_ts, %r_ts, %r_k;".into());
        body.push("mul.wide.u32 %rd_off, %r_ts, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_wrow, %rd_off;".into());
        body.push("ld.global.f32 %f_wk, [%rd_ptr];".into());
        body.push("fma.rn.f32 %f_tmp, %f_dy, %f_wk, %f_tmp;".into());
        body.push("add.u32 %r_k, %r_k, 1;".into());
        body.push("bra L_DX_D;".into());
        body.push("L_DX_D_END:".into());
        emit_btc_addr(&mut body, "%rd_dx", "%r_tpos", 4);
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
        body.push("add.u32 %r_tpos, %r_tpos, 1;".into());
        body.push("bra L_DX_T;".into());
        body.push("L_DX_END:".into());

        body.push("add.u32 %r_b, %r_b, 1;".into());
        body.push("bra L_B;".into());
        body.push("L_B_END:".into());
    }

    if req.has_bias {
        body.push("shl.b64 %rd_off, %rd_c, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_dbias, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_dbias;".into());
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = vec![
        "%f_cur".into(),
        "%f_dy".into(),
        "%f_pre".into(),
        "%f_act".into(),
        "%f_slope".into(),
        "%f_bias".into(),
        "%f_dbias".into(),
        "%f_tmp".into(),
        "%f_sig_tmp".into(),
        "%f_one_m_sig".into(),
    ];
    let mut u32_names: Vec<&str> = vec![
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_cx", "%r_c", "%r_b", "%r_t", "%r_ts", "%r_tpos",
        "%r_cvt",
    ];
    let mut pred_names: Vec<&str> = vec!["%p_oob", "%p_bdone", "%p_done", "%p_is_sin", "%p_sig_zero"];
    if use_reg_shift {
        f32_names.push("%f_dx_new".into());
        for k in 0..w_len {
            f32_names.push(format!("%f_w{k}"));
            f32_names.push(format!("%f_dw{k}"));
        }
        for s in 0..state_len {
            f32_names.push(format!("%f_s{s}"));
            f32_names.push(format!("%f_dx{s}"));
        }
    } else {
        f32_names.extend([
            "%f_wk".into(),
            "%f_dw0".into(),
            "%f_dw1".into(),
            "%f_dw2".into(),
            "%f_dw3".into(),
        ]);
        u32_names.extend(["%r_k", "%r_s", "%r_lim"]);
        pred_names.extend(["%p_kdone", "%p_b0"]);
    }
    pred_names.push("%p_dw_v4");

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &pred_names),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::U32, &u32_names),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_w", "%rd_dy", "%rd_bias", "%rd_dbias", "%rd_sin", "%rd_dsin",
                "%rd_dsout", "%rd_dx", "%rd_dw", "%rd_wrow", "%rd_dwrow", "%rd_C", "%rd_c",
                "%rd_bt_base", "%rd_bs_base", "%rd_el", "%rd_off", "%rd_tmp", "%rd_ptr",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];

    finalize_planned_recurrence_kernel(
        Emitter::Conv1dBackward,
        facts,
        planned,
        2,
        None,
        reg_decls,
        body,
    )
}
