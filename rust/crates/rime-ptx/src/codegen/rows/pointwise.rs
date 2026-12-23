//! Stage 4 Pointwise, SwiGLU (apart & zero-copy packed), LoopRes+/mHC stream norms & mixes,
//! register/SMEM-checkpointed Sinkhorn, and LoopRes+ MixedSources depth-read PTX emitters.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::rows::plan::{
    GateActivation, GatedReadSpec, MhcCollapsedNormSpec, MhcFormedStatisticsSpec,
    MhcMixesReverseSpec, MhcStreamMixSpec, MixedSourcesKind, MixedSourcesSpec, RowLaunchPlan,
    RowSpecError, SinkhornPlan, SinkhornSpec, StreamMixKind, SwigluLayout, SwigluSpec,
    validate_gated_read_spec, validate_mhc_collapsed_spec, validate_mhc_formed_statistics_spec,
    validate_mhc_mixes_reverse_spec, validate_mhc_stream_mix_spec, validate_mixed_sources_spec,
    validate_sinkhorn_spec, validate_swiglu_spec,
};
use crate::codegen::rows::primitives::{
    PlannedRowKernel, RESULTS, ReduceOp, emit_block_reduce_f32, emit_gate_act_f32,
    emit_results_store, emit_round_to_io_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_smem_scalar_load_to_f32, emit_smem_scalar_store_from_f32, emit_v4_global_load_to_f32,
    emit_v4_global_store_from_f32, finalize_planned_row_kernel, io_to_buffer_dtype,
    plan_row_kernel, results_per_store,
};
use crate::codegen::tma::BufferDType;

const G_REGS: [&str; 8] = [
    "%f_g0", "%f_g1", "%f_g2", "%f_g3", "%f_g4", "%f_g5", "%f_g6", "%f_g7",
];
const U_REGS: [&str; 8] = [
    "%f_u0", "%f_u1", "%f_u2", "%f_u3", "%f_u4", "%f_u5", "%f_u6", "%f_u7",
];
const D_REGS: [&str; 8] = [
    "%f_d0", "%f_d1", "%f_d2", "%f_d3", "%f_d4", "%f_d5", "%f_d6", "%f_d7",
];

/// Emits `twice_scaled(dy, up, slope)` for accurate SwiGLU gate gradient (overflow-safe when
/// `dy * up` overflows fp32 while `(dy * slope) * up` is finite).
fn emit_swiglu_dgate(
    body: &mut Vec<String>,
    dst: &str,
    dy: &str,
    up: &str,
    slope: &str,
    accurate: bool,
) {
    if accurate {
        body.push(format!("abs.f32 %f_au, {up};"));
        body.push(format!("abs.f32 %f_as, {slope};"));
        body.push("setp.gt.f32 %p_swap, %f_au, %f_as;".into());
        body.push(format!("selp.f32 %f_t0, {slope}, {up}, %p_swap;"));
        body.push(format!("selp.f32 %f_t1, {up}, {slope}, %p_swap;"));
        body.push(format!("mul.f32 %f_t0, {dy}, %f_t0;"));
        body.push(format!("mul.f32 {dst}, %f_t0, %f_t1;"));
    } else {
        body.push(format!("mul.f32 %f_t0, {dy}, {up};"));
        body.push(format!("mul.f32 {dst}, %f_t0, {slope};"));
    }
}

/// Emits vectorized Stage 4 SwiGLU kernel (separate `gate`/`up` or zero-copy packed `[R, 2*H]`,
/// forward or backward, arbitrary non-power-of-2 widths via 128-bit `v4` bulk + scalar tail).
pub fn emit_swiglu_ptx(spec: SwigluSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_swiglu_ptx_with_facts(spec, facts)
}

fn plan_swiglu_inner(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_swiglu_spec(spec, facts)?;
    let packed = matches!(spec.layout, SwigluLayout::Packed);
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let half_c = DimConstraint::DivArgDim { arg: 0, dim: 1, div: 2 };

    let (params, arg_specs, ret_specs, param_roles, scalar_rules) = match (packed, spec.backward) {
        (false, false) => (
            vec![
                PtxParam { name: "p_gate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarU32],
            vec![ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDim { arg: 0, dim: 1 }],
        ),
        (true, false) => (
            vec![
                PtxParam { name: "p_gate_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(2), d_any, d_any, d_any], same_dtype_as_arg: None }],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, half_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarU32],
            vec![ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: 2 }],
        ),
        (false, true) => (
            vec![
                PtxParam { name: "p_gate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dgate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dup".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            ],
            vec![
                FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceArg(2),
                FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1),
                FormalParamRole::ScalarU32, FormalParamRole::ScalarU32,
            ],
            vec![
                ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
            ],
        ),
        (true, true) => (
            vec![
                PtxParam { name: "p_gate_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dgate_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(2), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, half_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![
                FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceRet(0),
                FormalParamRole::ScalarU32, FormalParamRole::ScalarU32,
            ],
            vec![
                ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: 2 },
            ],
        ),
    };

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 SwiGLU kernel without emitting PTX or auditing.
pub fn plan_swiglu_with_facts(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_swiglu_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_swiglu_ptx_with_facts(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_swiglu_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let packed = matches!(spec.layout, SwigluLayout::Packed);
    let elem_bytes = spec.io_dtype.element_bytes();
    let vlen = plan.vec_elems as usize;
    let stride = plan.threads_per_block;
    let vstride_bytes = stride * 16;

    let kernel_name = format!(
        "rime_rows_swiglu_{}_{}_{}_{}{}_{}",
        if packed { "packed" } else { "apart" },
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 vectorized SwiGLU kernel (128-bit v4 bulk + non-power-of-2 tail)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if packed {
        body.push("ld.param.u64 %rd_g, [p_gate_up]; cvta.to.global.u64 %rd_g, %rd_g;".into());
        if spec.backward {
            body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
            body.push("ld.param.u64 %rd_dg, [p_dgate_up]; cvta.to.global.u64 %rd_dg, %rd_dg;".into());
        } else {
            body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
        }
    } else {
        body.push("ld.param.u64 %rd_g, [p_gate]; cvta.to.global.u64 %rd_g, %rd_g;".into());
        body.push("ld.param.u64 %rd_u, [p_up]; cvta.to.global.u64 %rd_u, %rd_u;".into());
        if spec.backward {
            body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
            body.push("ld.param.u64 %rd_dg, [p_dgate]; cvta.to.global.u64 %rd_dg, %rd_dg;".into());
            body.push("ld.param.u64 %rd_du, [p_dup]; cvta.to.global.u64 %rd_du, %rd_du;".into());
        } else {
            body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
        }
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());

    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push(format!("mul.wide.u32 %rd_col_bytes, %r_cols, {elem_bytes};"));
    if packed {
        body.push("shl.b64 %rd_row2_off, %rd_row_off, 1;".into());
        body.push("add.u64 %rd_g_row, %rd_g, %rd_row2_off;".into());
        body.push("add.u64 %rd_u_row, %rd_g_row, %rd_col_bytes;".into());
        if spec.backward {
            body.push("add.u64 %rd_dy_row, %rd_dy, %rd_row_off;".into());
            body.push("add.u64 %rd_dg_row, %rd_dg, %rd_row2_off;".into());
            body.push("add.u64 %rd_du_row, %rd_dg_row, %rd_col_bytes;".into());
        } else {
            body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
        }
    } else {
        body.push("add.u64 %rd_g_row, %rd_g, %rd_row_off;".into());
        body.push("add.u64 %rd_u_row, %rd_u, %rd_row_off;".into());
        if spec.backward {
            body.push("add.u64 %rd_dy_row, %rd_dy, %rd_row_off;".into());
            body.push("add.u64 %rd_dg_row, %rd_dg, %rd_row_off;".into());
            body.push("add.u64 %rd_du_row, %rd_du, %rd_row_off;".into());
        } else {
            body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
        }
    }

    // 16B alignment check across active row pointers.
    body.push("or.b64 %rd_or, %rd_g_row, %rd_u_row;".into());
    if spec.backward {
        body.push("or.b64 %rd_or, %rd_or, %rd_dy_row;".into());
        body.push("or.b64 %rd_or, %rd_or, %rd_dg_row;".into());
        body.push("or.b64 %rd_or, %rd_or, %rd_du_row;".into());
    } else {
        body.push("or.b64 %rd_or, %rd_or, %rd_out_row;".into());
    }
    body.push("cvt.u32.u64 %r_align, %rd_or; and.b32 %r_align, %r_align, 15;".into());
    body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
    body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {elem_bytes};"));
    body.push("and.b32 %r_vbytes, %r_row_bytes, 0xfffffff0;".into());
    body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
    body.push(format!("shr.u32 %r_vcol, %r_vbytes, {};", if elem_bytes == 4 { 2 } else { 1 }));

    // Vectorized v4 bulk loop.
    body.push("shl.b32 %r_soff, %r_tid, 4;".into());
    body.push("L_vec:".into());
    body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_vec_end;".into());
    body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
    body.push("add.u64 %rd_ptr, %rd_g_row, %rd_coff;".into());
    emit_v4_global_load_to_f32(&mut body, &G_REGS[..vlen], "%rd_ptr", spec.io_dtype);
    body.push("add.u64 %rd_ptr, %rd_u_row, %rd_coff;".into());
    emit_v4_global_load_to_f32(&mut body, &U_REGS[..vlen], "%rd_ptr", spec.io_dtype);
    if spec.backward {
        body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(&mut body, &D_REGS[..vlen], "%rd_ptr", spec.io_dtype);
        for i in 0..vlen {
            emit_gate_act_f32(&mut body, G_REGS[i], "%f_act", Some("%f_slope"), GateActivation::Silu, spec.accurate);
            emit_swiglu_dgate(&mut body, G_REGS[i], D_REGS[i], U_REGS[i], "%f_slope", spec.accurate);
            body.push(format!("mul.f32 {}, {}, %f_act;", U_REGS[i], D_REGS[i]));
        }
        body.push("add.u64 %rd_ptr, %rd_dg_row, %rd_coff;".into());
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &G_REGS[..vlen], spec.io_dtype);
        body.push("add.u64 %rd_ptr, %rd_du_row, %rd_coff;".into());
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &U_REGS[..vlen], spec.io_dtype);
    } else {
        for i in 0..vlen {
            emit_gate_act_f32(&mut body, G_REGS[i], "%f_act", None, GateActivation::Silu, spec.accurate);
            emit_round_to_io_f32(&mut body, "%f_act", spec.io_dtype);
            body.push(format!("mul.f32 {}, %f_act, {};", G_REGS[i], U_REGS[i]));
        }
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &G_REGS[..vlen], spec.io_dtype);
    }
    body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes};"));
    body.push("bra L_vec;".into());
    body.push("L_vec_end:".into());

    // Scalar tail loop for arbitrary non-power-of-2 widths.
    body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
    body.push("L_tail:".into());
    body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
    body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_g_row, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_g0", "%rd_ptr", spec.io_dtype);
    body.push("add.u64 %rd_ptr, %rd_u_row, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_u0", "%rd_ptr", spec.io_dtype);
    if spec.backward {
        body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_d0", "%rd_ptr", spec.io_dtype);
        emit_gate_act_f32(&mut body, "%f_g0", "%f_act", Some("%f_slope"), GateActivation::Silu, spec.accurate);
        emit_swiglu_dgate(&mut body, "%f_g0", "%f_d0", "%f_u0", "%f_slope", spec.accurate);
        body.push("mul.f32 %f_u0, %f_d0, %f_act;".into());
        body.push("add.u64 %rd_ptr, %rd_dg_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_g0", spec.io_dtype);
        body.push("add.u64 %rd_ptr, %rd_du_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_u0", spec.io_dtype);
    } else {
        emit_gate_act_f32(&mut body, "%f_g0", "%f_act", None, GateActivation::Silu, spec.accurate);
        emit_round_to_io_f32(&mut body, "%f_act", spec.io_dtype);
        body.push("mul.f32 %f_g0, %f_act, %f_u0;".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_g0", spec.io_dtype);
    }
    body.push(format!("add.u32 %r_col, %r_col, {stride};"));
    body.push("bra L_tail;".into());

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_act", "%f_slope", "%f_sig_tmp", "%f_one_m_sig", "%f_au", "%f_as", "%f_t0",
                "%f_t1", "%f_g0", "%f_g1", "%f_g2", "%f_g3", "%f_g4", "%f_g5", "%f_g6", "%f_g7",
                "%f_u0", "%f_u1", "%f_u2", "%f_u3", "%f_u4", "%f_u5", "%f_u6", "%f_u7",
                "%f_d0", "%f_d1", "%f_d2", "%f_d3", "%f_d4", "%f_d5", "%f_d6", "%f_d7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_col", "%r_vcol", "%r_vbytes", "%r_row_bytes", "%r_soff", "%r_align", "%r_cvt"],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_g", "%rd_u", "%rd_dy", "%rd_out", "%rd_dg", "%rd_du", "%rd_row_el",
                "%rd_row_off", "%rd_row2_off", "%rd_col_bytes", "%rd_g_row", "%rd_u_row",
                "%rd_dy_row", "%rd_out_row", "%rd_dg_row", "%rd_du_row", "%rd_or", "%rd_coff", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_vec", "%p_sig_zero", "%p_swap"]),
    ];

    finalize_planned_row_kernel(
        Emitter::Swiglu,
        facts,
        planned,
        kernel_name,
        None,
        reg_decls,
        body,
    )
}

/// Emits fused LoopRes+/mHC collapsed-stream RMSNorm kernel (forward or backward):
/// collapses `S` streams `[R, S*D]` with per-row weights `pre[R, S]` into `read[R, D]` and
/// normalizes in one pass (SMEM-staged `read`); backward computes `dstreams`, `dpre`, and
/// persistent `dw_partials` in one pass.
pub fn emit_mhc_collapsed_norm_ptx(
    spec: MhcCollapsedNormSpec,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mhc_collapsed_norm_ptx_with_facts(spec, facts)
}

fn plan_mhc_collapsed_norm_inner(
    spec: MhcCollapsedNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, u32, u32, u32, PlannedRowKernel), RowSpecError> {
    let plan = validate_mhc_collapsed_spec(spec, facts)?;
    let s_cnt = spec.streams;
    let pre_smem_off = plan.reduce_scratch_bytes;
    let pre_smem_bytes = align_up(s_cnt * 4, 128);
    let total_smem = plan.reduce_scratch_bytes + pre_smem_bytes + plan.stage_smem_bytes;
    let (stage_off, stage_cap, final_smem) = if total_smem <= facts.max_smem_bytes {
        (pre_smem_off + pre_smem_bytes, plan.stage_smem_bytes, total_smem)
    } else {
        (pre_smem_off + pre_smem_bytes, 0, plan.reduce_scratch_bytes + pre_smem_bytes)
    };
    if final_smem > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_sd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: s_cnt as u16 };

    let mut params = vec![
        PtxParam { name: "p_streams".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_pre".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];
    let mut ret_specs = Vec::new();

    if spec.backward {
        params.push(PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });

        params.push(PtxParam { name: "p_msq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });

        if spec.has_weight {
            params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(1), dims: [div_d, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        }
        if spec.has_read_cotangent {
            params.push(PtxParam { name: "p_dread".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        }
        // Returns: dstreams [R, S*D], dpre [R, S] f32, optional dw [grid_x, D] f32.
        params.push(PtxParam { name: "p_dstreams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });

        params.push(PtxParam { name: "p_dpre".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });

        if spec.has_weight {
            params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(2));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [d_any, div_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        }
        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
            ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
        ]);
    } else {
        if spec.has_weight {
            params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(1), dims: [div_d, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        }
        // Returns: y [R, D], read [R, D], mean_square [R] f32.
        params.push(PtxParam { name: "p_y".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });

        params.push(PtxParam { name: "p_read".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });

        params.push(PtxParam { name: "p_msq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(2));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });

        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32, FormalParamRole::ScalarF32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
            ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
            ScalarParamRule::Any,
        ]);
    }

    let grid0 = if spec.backward && spec.has_weight {
        GridDimRule::EqRetDim { ret: 2, dim: 0 }
    } else {
        GridDimRule::EqArgDim { arg: 0, dim: 0 }
    };
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: final_smem,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, pre_smem_off, stage_off, stage_cap, planned))
}

/// Plans a Stage 4 collapsed-stream RMSNorm kernel without emitting PTX or auditing.
pub fn plan_mhc_collapsed_norm_with_facts(
    spec: MhcCollapsedNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_collapsed_norm_inner(spec, facts).map(|(_, _, _, _, planned)| planned)
}

pub fn emit_mhc_collapsed_norm_ptx_with_facts(
    spec: MhcCollapsedNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, pre_smem_off, stage_off, stage_cap, planned) =
        plan_mhc_collapsed_norm_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let s_cnt = spec.streams;

    let kernel_name = format!(
        "rime_rows_mhc_collapsed_{}_{}_s{}_w{}_off{}_ac{}_dr{}_{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        s_cnt,
        u8::from(spec.has_weight),
        u8::from(spec.weight_offset),
        u8::from(spec.after_cast),
        u8::from(spec.backward && spec.has_read_cotangent),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(384);
    body.push("// Stage 4 LoopRes+/mHC collapsed-stream RMSNorm".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_st, [p_streams]; cvta.to.global.u64 %rd_st, %rd_st;".into());
    body.push("ld.param.u64 %rd_pre, [p_pre]; cvta.to.global.u64 %rd_pre, %rd_pre;".into());
    if spec.has_weight {
        body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if spec.backward {
        body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
        body.push("ld.param.u64 %rd_msq, [p_msq]; cvta.to.global.u64 %rd_msq, %rd_msq;".into());
        if spec.has_read_cotangent {
            body.push("ld.param.u64 %rd_dread, [p_dread]; cvta.to.global.u64 %rd_dread, %rd_dread;".into());
        }
        body.push("ld.param.u64 %rd_dst, [p_dstreams]; cvta.to.global.u64 %rd_dst, %rd_dst;".into());
        body.push("ld.param.u64 %rd_dpre, [p_dpre]; cvta.to.global.u64 %rd_dpre, %rd_dpre;".into());
        if spec.has_weight {
            body.push("ld.param.u64 %rd_dw, [p_dw]; cvta.to.global.u64 %rd_dw, %rd_dw;".into());
        }
    } else {
        body.push("ld.param.u64 %rd_y, [p_y]; cvta.to.global.u64 %rd_y, %rd_y;".into());
        body.push("ld.param.u64 %rd_read, [p_read]; cvta.to.global.u64 %rd_read, %rd_read;".into());
        body.push("ld.param.u64 %rd_msq, [p_msq]; cvta.to.global.u64 %rd_msq, %rd_msq;".into());
        body.push("ld.param.f32 %f_eps, [p_eps];".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_pre_base, %r_smem_base, {pre_smem_off};"));
    body.push(format!("add.u32 %r_stage_base, %r_smem_base, {stage_off};"));
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));

    let emit_collapse_col = |body: &mut Vec<String>, tag: &str| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("mov.f32 %f_val, 0f00000000;".into());
        body.push("mov.u32 %r_s, 0;".into());
        body.push(format!("L_{tag}_s:"));
        body.push(format!("setp.ge.u32 %p_sdone, %r_s, {s_cnt}; @%p_sdone bra L_{tag}_se;"));
        body.push("shl.b32 %r_soff, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(body, "%f_sv", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_val, %f_ps, %f_sv, %f_val;".into());
        body.push("add.u32 %r_s, %r_s, 1;".into());
        body.push(format!("bra L_{tag}_s;"));
        body.push(format!("L_{tag}_se:"));
        emit_round_to_io_f32(body, "%f_val", spec.io_dtype);
    };

    if !spec.backward {
        body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {elem_bytes};"));
        if stage_cap > 0 {
            body.push(format!("setp.le.u32 %p_smem, %r_row_bytes, {stage_cap};"));
        } else {
            body.push("setp.lt.u32 %p_smem, %r_cols, 0;".into());
        }
        // Cache row's pre[row, 0..S] in SMEM.
        body.push(format!("setp.lt.u32 %p_inw, %r_tid, {s_cnt}; @!%p_inw bra L_pre_done;"));
        body.push(format!("mad.lo.u32 %r_soff, %r_row, {s_cnt}, %r_tid;"));
        body.push("mul.wide.u32 %rd_ptr, %r_soff, 4; add.u64 %rd_ptr, %rd_pre, %rd_ptr;".into());
        body.push("ld.global.f32 %f_ps, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_tid, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_ps;".into());
        body.push("L_pre_done: bar.sync 0;".into());

        body.push("mul.wide.u32 %rd_row_off, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_off, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
        body.push("add.u64 %rd_st_row, %rd_st, %rd_st_off;".into());
        body.push("add.u64 %rd_y_row, %rd_y, %rd_row_off;".into());
        body.push("add.u64 %rd_read_row, %rd_read, %rd_row_off;".into());

        // Pass 1: collapse streams -> write read, stage in SMEM, accumulate sumsq.
        body.push("mov.f32 %f_acc0, 0f00000000; mov.u32 %r_col, %r_tid;".into());
        body.push("L_cf_p1: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cf_p1e;".into());
        emit_collapse_col(&mut body, "cf1");
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", spec.io_dtype);
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf_nos;".into());
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_store_from_f32(&mut body, "%r_saddr", "%f_val", spec.io_dtype);
            body.push("L_cf_nos:".into());
        }
        body.push("fma.rn.f32 %f_acc0, %f_val, %f_val, %f_acc0;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cf_p1;"));
        body.push("L_cf_p1e:".into());

        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "cf_sq");
        if spec.accurate {
            body.push("div.rn.f32 %f_msq, %f_sum0, %f_cols; add.f32 %f_msq, %f_msq, %f_eps;".into());
            body.push("sqrt.rn.f32 %f_std, %f_msq; div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
            body.push("fma.rn.f32 %f_msq, %f_sum0, %f_inv_cols, %f_eps;".into());
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cf_p2s;".into());
        body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_msq, %rd_ptr;".into());
        body.push("st.global.f32 [%rd_ptr], %f_msq;".into());
        body.push("L_cf_p2s: mov.u32 %r_col, %r_tid;".into());
        body.push("L_cf_p2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf2_g;".into());
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_load_to_f32(&mut body, "%f_val", "%r_saddr", spec.io_dtype);
            body.push("bra L_cf2_l; L_cf2_g:".into());
        }
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        if stage_cap > 0 {
            body.push("L_cf2_l:".into());
        }
        body.push("mul.f32 %f_val, %f_val, %f_inv;".into());
        if spec.after_cast {
            emit_round_to_io_f32(&mut body, "%f_val", spec.io_dtype);
        }
        if spec.has_weight {
            body.push("add.u64 %rd_ptr, %rd_w, %rd_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", spec.io_dtype);
            if spec.weight_offset {
                body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                emit_round_to_io_f32(&mut body, "%f_w", spec.io_dtype);
            }
            body.push("mul.f32 %f_val, %f_val, %f_w;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_y_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", spec.io_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cf_p2;"));
    } else {
        // Backward persistent loop (over CTA's strided rows when weighted, else 1 row/CTA).
        body.push("mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ncta, %nctaid.x;".into());
        if !spec.accurate {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
        }
        if spec.has_weight {
            body.push("mul.wide.u32 %rd_ptr, %r_cta, %r_cols; shl.b64 %rd_ptr, %rd_ptr, 2;".into());
            body.push("add.u64 %rd_dw_row, %rd_dw, %rd_ptr;".into());
            body.push("mov.f32 %f_std, 0f00000000; mov.u32 %r_col, %r_tid;".into());
            body.push("L_cb_z: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_ze;".into());
            body.push("mul.wide.u32 %rd_coff, %r_col, 4; add.u64 %rd_ptr, %rd_dw_row, %rd_coff;".into());
            body.push("st.global.f32 [%rd_ptr], %f_std;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_z; L_cb_ze:"));
        }
        body.push("mov.u32 %r_row, %r_cta;".into());
        body.push("L_cb_row: setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        body.push(format!("setp.lt.u32 %p_inw, %r_tid, {s_cnt}; @!%p_inw bra L_cb_pre;"));
        body.push(format!("mad.lo.u32 %r_soff, %r_row, {s_cnt}, %r_tid;"));
        body.push("mul.wide.u32 %rd_ptr, %r_soff, 4; add.u64 %rd_ptr, %rd_pre, %rd_ptr;".into());
        body.push("ld.global.f32 %f_ps, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_tid, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_ps;".into());
        body.push("L_cb_pre: bar.sync 0;".into());

        body.push("mul.wide.u32 %rd_row_off, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_off, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
        body.push("add.u64 %rd_st_row, %rd_st, %rd_st_off;".into());
        body.push("add.u64 %rd_dst_row, %rd_dst, %rd_st_off;".into());
        body.push("add.u64 %rd_dy_row, %rd_dy, %rd_row_off;".into());
        if spec.has_read_cotangent {
            body.push("add.u64 %rd_dread_row, %rd_dread, %rd_row_off;".into());
        }
        body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_msq, %rd_ptr;".into());
        body.push("ld.global.f32 %f_msq, [%rd_ptr];".into());
        if spec.accurate {
            body.push("sqrt.rn.f32 %f_std, %f_msq; div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }

        // Pass 1: collapse & reduce sum(dy * w * read * inv).
        body.push("mov.f32 %f_acc0, 0f00000000; mov.u32 %r_col, %r_tid;".into());
        body.push("L_cb_p1: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p1e;".into());
        emit_collapse_col(&mut body, "cb1");
        body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);
        if spec.has_weight {
            body.push("add.u64 %rd_ptr, %rd_w, %rd_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", spec.io_dtype);
            if spec.weight_offset {
                body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                emit_round_to_io_f32(&mut body, "%f_w", spec.io_dtype);
            }
            body.push("mul.f32 %f_m, %f_dy, %f_w;".into());
        } else {
            body.push("mov.f32 %f_m, %f_dy;".into());
        }
        body.push("mul.f32 %f_std, %f_val, %f_inv; fma.rn.f32 %f_acc0, %f_m, %f_std, %f_acc0;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_p1; L_cb_p1e:"));
        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "cb_sq");
        if spec.accurate {
            body.push("div.rn.f32 %f_corr, 0fbf000000, %f_msq; mul.f32 %f_corr, %f_sum0, %f_corr; div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_corr, %f_msq; mul.f32 %f_corr, %f_corr, 0fbf000000; mul.f32 %f_corr, %f_sum0, %f_corr; mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
        }

        // Pass 2: compute dx_read, accumulate dw, store dstreams, and reduce dpre per stream.
        body.push("mov.u32 %r_s_out, 0;".into());
        body.push("L_cb_s_outer:".into());
        body.push(format!("setp.ge.u32 %p_sdone, %r_s_out, {s_cnt}; @%p_sdone bra L_cb_row_next;"));
        body.push("shl.b32 %r_soff, %r_s_out, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_ps_out, [%r_saddr];".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_s_out; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
        body.push("mov.f32 %f_acc0, 0f00000000; mov.u32 %r_col, %r_tid;".into());
        body.push("L_cb_p2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p2e;".into());
        emit_collapse_col(&mut body, "cb2");
        body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);
        if spec.has_weight {
            body.push("add.u64 %rd_ptr, %rd_w, %rd_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", spec.io_dtype);
            if spec.weight_offset {
                body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                emit_round_to_io_f32(&mut body, "%f_w", spec.io_dtype);
            }
            body.push("mul.f32 %f_m, %f_dy, %f_w;".into());
        } else {
            body.push("mov.f32 %f_m, %f_dy;".into());
        }
        body.push("mul.f32 %f_dx, %f_m, %f_inv; add.f32 %f_std, %f_val, %f_val; fma.rn.f32 %f_dx, %f_std, %f_corr, %f_dx;".into());
        if spec.has_read_cotangent {
            body.push("add.u64 %rd_ptr, %rd_dread_row, %rd_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_std", "%rd_ptr", spec.io_dtype);
            body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
        }
        // Accumulate dw once (on s_out == 0).
        if spec.has_weight {
            body.push("setp.ne.u32 %p_t0, %r_s_out, 0; @%p_t0 bra L_cb_nodw;".into());
            body.push("mul.f32 %f_std, %f_val, %f_inv;".into());
            if spec.after_cast {
                emit_round_to_io_f32(&mut body, "%f_std", spec.io_dtype);
            }
            body.push("mul.f32 %f_std, %f_dy, %f_std;".into());
            body.push("mul.wide.u32 %rd_tmp, %r_col, 4; add.u64 %rd_ptr, %rd_dw_row, %rd_tmp;".into());
            body.push("ld.global.f32 %f_w, [%rd_ptr]; add.f32 %f_w, %f_w, %f_std; st.global.f32 [%rd_ptr], %f_w;".into());
            body.push("L_cb_nodw:".into());
        }
        // Store dstreams[row, s_out * D + col] = pre[s_out] * dx_read & accumulate dpre[s_out].
        body.push("mul.f32 %f_std, %f_ps_out, %f_dx;".into());
        body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_std", spec.io_dtype);
        body.push("add.u64 %rd_ptr, %rd_st_row, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_sv", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc0, %f_sv, %f_dx, %f_acc0;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_p2; L_cb_p2e:"));

        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum1", ReduceOp::Sum, plan.warps_per_block, 0, "cb_dp");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cb_sn;".into());
        body.push(format!("mad.lo.u32 %r_soff, %r_row, {s_cnt}, %r_s_out;"));
        body.push("mul.wide.u32 %rd_ptr, %r_soff, 4; add.u64 %rd_ptr, %rd_dpre, %rd_ptr;".into());
        body.push("st.global.f32 [%rd_ptr], %f_sum1;".into());
        body.push("L_cb_sn: add.u32 %r_s_out, %r_s_out, 1; bra L_cb_s_outer;".into());
        // Order SMEM reads of `pre_base` before persistent next-row overwrite (including 1-warp CTAs).
        let reuse_bar = if plan.warps_per_block > 1 {
            "bar.sync 0;"
        } else {
            "bar.warp.sync 0xffffffff;"
        };
        body.push(format!("L_cb_row_next: {reuse_bar} add.u32 %r_row, %r_row, %r_ncta; bra L_cb_row;"));
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_eps", "%f_cols", "%f_inv_cols", "%f_acc0", "%f_val", "%f_ps", "%f_ps_out",
                "%f_sv", "%f_sum0", "%f_sum1", "%f_msq", "%f_std", "%f_inv", "%f_w", "%f_dy",
                "%f_m", "%f_corr", "%f_dx", "%f_shfl", "%f_wacc",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_cta", "%r_ncta", "%r_tid", "%r_lane", "%r_warp",
                "%r_smem_base", "%r_pre_base", "%r_stage_base", "%r_soff", "%r_saddr", "%r_col",
                "%r_row_bytes", "%r_s", "%r_s_out", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_st", "%rd_pre", "%rd_w", "%rd_y", "%rd_read", "%rd_msq", "%rd_dy", "%rd_dread",
                "%rd_dst", "%rd_dpre", "%rd_dw", "%rd_smem_tmp", "%rd_d_bytes", "%rd_row_off",
                "%rd_st_off", "%rd_st_row", "%rd_y_row", "%rd_read_row", "%rd_dst_row", "%rd_dy_row",
                "%rd_dread_row", "%rd_dw_row", "%rd_coff", "%rd_s_off", "%rd_tmp", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_sdone", "%p_smem", "%p_lane0", "%p_w0", "%p_inw", "%p_t0"]),
    ];

    finalize_planned_row_kernel(
        Emitter::MhcCollapsedNorm,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
    )
}

/// Emits fused multi-stream mixing / cross-pass memory blend kernel (forward or backward):
/// caches `[S, S]` mixing matrix and `[S]` rate vector in SMEM once per row, then streams
/// all `S` lanes in a single pass with zero intermediate stream materialization.
pub fn emit_mhc_stream_mix_ptx(spec: MhcStreamMixSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mhc_stream_mix_ptx_with_facts(spec, facts)
}

fn plan_mhc_stream_mix_inner(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_mhc_stream_mix_spec(spec, facts)?;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let smem_bytes = align_up((ss + s_cnt) * 4, 128);
    if smem_bytes > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let br_mask = dtype_bit(io_to_buffer_dtype(spec.branch_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_sd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: s_cnt as u16 };

    let (params, arg_specs, ret_specs, param_roles, scalar_rules) = if !spec.backward {
        (
            vec![
                PtxParam { name: "p_lanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_mix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: br_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: None },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![
                FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceArg(2), FormalParamRole::DeviceArg(3),
                FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarU32,
            ],
            vec![
                ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::Any, ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
            ],
        )
    } else {
        (
            vec![
                PtxParam { name: "p_dout".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_mix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dlanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_dbranch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: br_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: None },
            ],
            vec![
                FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceArg(2),
                FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1),
                FormalParamRole::ScalarU32, FormalParamRole::ScalarU32,
            ],
            vec![
                ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::Any, ScalarParamRule::Any,
                ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
            ],
        )
    };

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 multi-stream mix / memory blend kernel without emitting PTX or auditing.
pub fn plan_mhc_stream_mix_with_facts(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_stream_mix_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_mhc_stream_mix_ptx_with_facts(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_mhc_stream_mix_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let br_elem_bytes = spec.branch_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let is_blend = matches!(spec.kind, StreamMixKind::MemoryBlend);
    let br_tag = if spec.branch_dtype != spec.io_dtype {
        format!("_br{}", spec.branch_dtype.tag())
    } else {
        String::new()
    };
    let kernel_name = format!(
        "rime_rows_{}_{}_{}{}_s{}{}{}_{}",
        if is_blend { "memblend" } else { "mhcmix" },
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        br_tag,
        s_cnt,
        if spec.comb_transposed { "_ct" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 fused multi-stream mixing / memory blend".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if !spec.backward {
        body.push("ld.param.u64 %rd_in, [p_lanes]; cvta.to.global.u64 %rd_in, %rd_in;".into());
        body.push("ld.param.u64 %rd_mix, [p_mix]; cvta.to.global.u64 %rd_mix, %rd_mix;".into());
        body.push("ld.param.u64 %rd_rate, [p_rate]; cvta.to.global.u64 %rd_rate, %rd_rate;".into());
        body.push("ld.param.u64 %rd_br, [p_branch]; cvta.to.global.u64 %rd_br, %rd_br;".into());
        body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    } else {
        body.push("ld.param.u64 %rd_in, [p_dout]; cvta.to.global.u64 %rd_in, %rd_in;".into());
        body.push("ld.param.u64 %rd_mix, [p_mix]; cvta.to.global.u64 %rd_mix, %rd_mix;".into());
        body.push("ld.param.u64 %rd_rate, [p_rate]; cvta.to.global.u64 %rd_rate, %rd_rate;".into());
        body.push("ld.param.u64 %rd_out, [p_dlanes]; cvta.to.global.u64 %rd_out, %rd_out;".into());
        body.push("ld.param.u64 %rd_br, [p_dbranch]; cvta.to.global.u64 %rd_br, %rd_br;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_mix; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_rate_base, %r_smem_base, {};", ss * 4));

    // Collaboratively load row's M[S*S] and rate[S] into SMEM.
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_lm: setp.ge.u32 %p_done, %r_i, {ss}; @%p_done bra L_lme;"));
    body.push(format!("mad.lo.u32 %r_off, %r_row, {ss}, %r_i;"));
    body.push("mul.wide.u32 %rd_ptr, %r_off, 4; add.u64 %rd_ptr, %rd_mix, %rd_ptr;".into());
    body.push("ld.global.f32 %f_m, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_smem_base, %r_off; st.shared.f32 [%r_saddr], %f_m;".into());
    body.push(format!("add.u32 %r_i, %r_i, {stride}; bra L_lm; L_lme:"));
    body.push(format!("setp.lt.u32 %p_done, %r_tid, {s_cnt}; @!%p_done bra L_lre;"));
    body.push(format!("mad.lo.u32 %r_off, %r_row, {s_cnt}, %r_tid;"));
    body.push("mul.wide.u32 %rd_ptr, %r_off, 4; add.u64 %rd_ptr, %rd_rate, %rd_ptr;".into());
    body.push("ld.global.f32 %f_r, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_tid, 2; add.u32 %r_saddr, %r_rate_base, %r_off; st.shared.f32 [%r_saddr], %f_r;".into());
    body.push("L_lre: bar.sync 0;".into());

    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push(format!("mul.lo.u64 %rd_br_row_off, %rd_row_el, {br_elem_bytes};"));
    body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_st_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_st_off;".into());
    body.push("add.u64 %rd_br_row, %rd_br, %rd_br_row_off;".into());

    body.push("mov.u32 %r_col, %r_tid;".into());
    body.push("L_col: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
    body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
    body.push(format!("mul.wide.u32 %rd_br_coff, %r_col, {br_elem_bytes};"));
    if !spec.backward {
        body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_br", "%rd_ptr", spec.branch_dtype);
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_fi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_col_n;"));
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_j, 0;".into());
        body.push(format!("L_fj: setp.ge.u32 %p_jd, %r_j, {s_cnt}; @%p_jd bra L_fje;"));
        if spec.comb_transposed {
            body.push(format!("mad.lo.u32 %r_off, %r_j, {s_cnt}, %r_i; shl.b32 %r_off, %r_off, 2;"));
        } else {
            body.push(format!("mad.lo.u32 %r_off, %r_i, {s_cnt}, %r_j; shl.b32 %r_off, %r_off, 2;"));
        }
        body.push("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_j; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_m, %f_v, %f_acc;".into());
        body.push("add.u32 %r_j, %r_j, 1; bra L_fj; L_fje:".into());
        body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
        if is_blend {
            body.push("sub.f32 %f_omr, 0f3f800000, %f_r; mul.f32 %f_acc, %f_omr, %f_acc;".into());
        }
        body.push("fma.rn.f32 %f_acc, %f_r, %f_br, %f_acc;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
        body.push("add.u32 %r_i, %r_i, 1; bra L_fi;".into());
    } else {
        // Backward: dbranch = sum_i rate[i] * dout[i]; dlanes[j] = sum_i M[i,j] * (1-r[i] if blend else 1) * dout[i].
        body.push("mov.f32 %f_br, 0f00000000; mov.u32 %r_i, 0;".into());
        body.push(format!("L_bbr: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_bbre;"));
        body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_br, %f_r, %f_v, %f_br;".into());
        body.push("add.u32 %r_i, %r_i, 1; bra L_bbr; L_bbre:".into());
        body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_br", spec.branch_dtype);

        body.push("mov.u32 %r_j, 0;".into());
        body.push(format!("L_bj: setp.ge.u32 %p_jd, %r_j, {s_cnt}; @%p_jd bra L_col_n;"));
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_i, 0;".into());
        body.push(format!("L_bi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_bie;"));
        if spec.comb_transposed {
            body.push(format!("mad.lo.u32 %r_off, %r_j, {s_cnt}, %r_i; shl.b32 %r_off, %r_off, 2;"));
        } else {
            body.push(format!("mad.lo.u32 %r_off, %r_i, {s_cnt}, %r_j; shl.b32 %r_off, %r_off, 2;"));
        }
        body.push("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        if is_blend {
            body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
            body.push("sub.f32 %f_omr, 0f3f800000, %f_r; mul.f32 %f_v, %f_omr, %f_v;".into());
        }
        body.push("fma.rn.f32 %f_acc, %f_m, %f_v, %f_acc;".into());
        body.push("add.u32 %r_i, %r_i, 1; bra L_bi; L_bie:".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_j; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
        body.push("add.u32 %r_j, %r_j, 1; bra L_bj;".into());
    }
    body.push(format!("L_col_n: add.u32 %r_col, %r_col, {stride}; bra L_col;"));
    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_m", "%f_r", "%f_omr", "%f_br", "%f_v", "%f_acc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_smem_base", "%r_rate_base", "%r_i", "%r_j", "%r_off", "%r_saddr", "%r_col", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_mix", "%rd_rate", "%rd_br", "%rd_out", "%rd_smem_tmp", "%rd_d_bytes", "%rd_row_el", "%rd_row_off", "%rd_br_row_off", "%rd_st_off", "%rd_in_row", "%rd_out_row", "%rd_br_row", "%rd_coff", "%rd_br_coff", "%rd_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_id", "%p_jd"]),
    ];

    finalize_planned_row_kernel(
        Emitter::MhcStreamMix,
        facts,
        planned,
        kernel_name,
        Some("smem_mix".into()),
        reg_decls,
        body,
    )
}

/// Emits fused softmax + alternating Sinkhorn normalization kernel (1 matrix/thread, `[M, H*H]`).
/// Consumes `validate_sinkhorn_spec`'s exact SMEM workspace and checkpoint plan (`kept_checkpoints`,
/// `checkpoint_every`, `per_thread_floats`, `smem_bytes`) so backward saves real SMEM checkpoints
/// and replays at most `checkpoint_every - 1` rounds per backward step with zero register spills.
pub fn emit_sinkhorn_ptx(spec: SinkhornSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_sinkhorn_ptx_with_facts(spec, facts)
}

fn plan_sinkhorn_inner(
    spec: SinkhornSpec,
    facts: NvidiaTargetFacts,
) -> Result<(SinkhornPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_sinkhorn_spec(spec, facts)?;
    let threads = plan.threads_per_block;
    let smem_bytes = plan.smem_bytes;
    let hh = spec.dim * spec.dim;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let fix_hh = DimConstraint::Fixed(hh);

    let (params, arg_specs, ret_specs, param_roles, scalar_rules) = if !spec.backward {
        (
            vec![
                PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: None }],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarF32],
            vec![ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::Any],
        )
    } else {
        (
            vec![
                PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_cot".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
                PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
                PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            ],
            vec![FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, fix_hh, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
            vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceRet(0), FormalParamRole::ScalarU32, FormalParamRole::ScalarF32],
            vec![ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::Any, ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::Any],
        )
    };

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: threads, mul: 1 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        threads,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 Sinkhorn kernel without emitting PTX or auditing.
pub fn plan_sinkhorn_with_facts(
    spec: SinkhornSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_sinkhorn_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_sinkhorn_ptx_with_facts(
    spec: SinkhornSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_sinkhorn_inner(spec, facts)?;
    let threads = plan.threads_per_block;
    let kept = plan.kept_checkpoints;
    let every = plan.checkpoint_every;
    let per_thread_floats = plan.per_thread_floats;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let h = spec.dim;
    let hh = h * h;

    let kernel_name = format!(
        "rime_rows_sinkhorn_{}_{}_h{}_i{}_c{}_{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        h,
        spec.iters,
        every,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(384);
    body.push("// Stage 4 fused softmax + Sinkhorn (1 matrix/thread, SMEM-backed zero-spill)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_in, [p_logits]; cvta.to.global.u64 %rd_in, %rd_in;".into());
    if spec.backward {
        body.push("ld.param.u64 %rd_cot, [p_cot]; cvta.to.global.u64 %rd_cot, %rd_cot;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.f32 %f_eps, [p_eps];".into());
    body.push("mov.u32 %r_tid, %tid.x; mov.u32 %r_cta, %ctaid.x;".into());
    body.push(format!("mad.lo.u32 %r_m, %r_cta, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_m, %r_rows; @%p_oob bra L_exit;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_sk; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("mad.lo.u32 %r_base, %r_tid, {}, %r_smem_base;", per_thread_floats * 4));
    body.push(format!("mul.wide.u32 %rd_row_off, %r_m, {};", hh * elem_bytes));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_row_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
    if spec.backward {
        body.push("add.u64 %rd_cot_row, %rd_cot, %rd_row_off;".into());
    }

    let mat_bytes = hh * 4;
    let ex2_inst = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let emit_div = |body: &mut Vec<String>, dst: &str, num: &str, den: &str| {
        if spec.accurate {
            body.push(format!("div.rn.f32 {dst}, {num}, {den};"));
        } else {
            body.push(format!("rcp.approx.ftz.f32 %f_rcp, {den}; mul.f32 {dst}, {num}, %f_rcp;"));
        }
    };

    // Helper: normalize matrix at `src_base` -> `dst_base` along columns (`by_col=true`) or rows,
    // optionally saving line sums to `sums_base`.
    let emit_norm_lines = |body: &mut Vec<String>, src_base: &str, dst_base: &str, sums_base: Option<&str>, by_col: bool, tag: &str| {
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_{tag}_o: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_{tag}_oe;"));
        body.push("mov.f32 %f_sum, %f_eps; mov.u32 %r_j, 0;".into());
        body.push(format!("L_{tag}_s: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_se;"));
        if by_col {
            body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
        } else {
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
        }
        body.push(format!("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, {src_base}, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        body.push("add.f32 %f_sum, %f_sum, %f_v; add.u32 %r_j, %r_j, 1;".into());
        body.push(format!("bra L_{tag}_s; L_{tag}_se:"));
        if let Some(sb) = sums_base {
            body.push(format!("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, {sb}, %r_off; st.shared.f32 [%r_saddr], %f_sum;"));
        }
        body.push("mov.u32 %r_j, 0;".into());
        body.push(format!("L_{tag}_w: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_we;"));
        if by_col {
            body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
        } else {
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
        }
        body.push(format!("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, {src_base}, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        emit_div(body, "%f_v", "%f_v", "%f_sum");
        body.push(format!("add.u32 %r_saddr, {dst_base}, %r_off; st.shared.f32 [%r_saddr], %f_v;"));
        body.push("add.u32 %r_j, %r_j, 1;".into());
        body.push(format!("bra L_{tag}_w; L_{tag}_we: add.u32 %r_i, %r_i, 1; bra L_{tag}_o; L_{tag}_oe:"));
    };

    // Row-wise softmax of input logits -> slot 0 (`%r_base`).
    body.push("mov.u32 %r_i, 0;".into());
    body.push(format!("L_sm_r: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_sm_re;"));
    body.push("mov.f32 %f_max, 0fff800000; mov.u32 %r_j, 0;".into());
    body.push(format!("L_sm_m: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_sm_me;"));
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.wide.u32 %rd_coff, %r_idx, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push("max.f32 %f_max, %f_max, %f_v; add.u32 %r_j, %r_j, 1; bra L_sm_m; L_sm_me:".into());
    body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_j, 0;".into());
    body.push(format!("L_sm_e: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_sm_ee;"));
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.wide.u32 %rd_coff, %r_idx, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push(format!("sub.f32 %f_v, %f_v, %f_max; mul.f32 %f_v, %f_v, 0f3fb8aa3b; {ex2_inst} %f_v, %f_v;"));
    body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_base, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
    body.push("add.f32 %f_sum, %f_sum, %f_v; add.u32 %r_j, %r_j, 1; bra L_sm_e; L_sm_ee:".into());
    body.push("mov.u32 %r_j, 0;".into());
    body.push(format!("L_sm_n: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_sm_ne;"));
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_base, %r_off;"));
    body.push("ld.shared.f32 %f_v, [%r_saddr];".into());
    emit_div(&mut body, "%f_v", "%f_v", "%f_sum");
    if !spec.backward {
        body.push("add.f32 %f_v, %f_v, %f_eps;".into());
    }
    body.push("st.shared.f32 [%r_saddr], %f_v; add.u32 %r_j, %r_j, 1; bra L_sm_n; L_sm_ne:".into());
    body.push("add.u32 %r_i, %r_i, 1; bra L_sm_r; L_sm_re:".into());

    // Writes the matrix at `matrix` to global output and leaves.
    let write_matrix = |body: &mut Vec<String>, matrix: &str| {
        let lanes = results_per_store(hh, spec.io_dtype);
        body.push("mov.u32 %r_idx, 0;".into());
        body.push(format!("L_fw: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_exit;"));
        body.push(format!("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, {matrix}, %r_off;"));
        for i in 0..lanes {
            body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr + {}];", 4 * i));
        }
        body.push(format!("mul.wide.u32 %rd_coff, %r_idx, {elem_bytes}; add.u64 %rd_ptr, %rd_out_row, %rd_coff;"));
        emit_results_store(body, "%rd_ptr", lanes, spec.io_dtype);
        body.push(format!("add.u32 %r_idx, %r_idx, {lanes}; bra L_fw;"));
    };
    if !spec.backward {
        // First column normalization, then `iters - 1` rounds of row + column normalization.
        emit_norm_lines(&mut body, "%r_base", "%r_base", None, true, "f_c0");
        if spec.iters > 1 {
            body.push("mov.u32 %r_it, 1;".into());
            body.push(format!("L_fit: setp.ge.u32 %p_d0, %r_it, {}; @%p_d0 bra L_fite;", spec.iters));
            emit_norm_lines(&mut body, "%r_base", "%r_base", None, false, "f_rn");
            emit_norm_lines(&mut body, "%r_base", "%r_base", None, true, "f_cn");
            body.push("add.u32 %r_it, %r_it, 1; bra L_fit; L_fite:".into());
        }
        write_matrix(&mut body, "%r_base");
    } else {
        // Backward: slots: 0=softmax, 1=state, 2=rowed, 3=col_norm, 4=cot, + sums_r/sums_c + kept checkpoints.
        body.push(format!("add.u32 %r_b_st, %r_base, {};", mat_bytes));
        body.push(format!("add.u32 %r_b_rw, %r_base, {};", 2 * mat_bytes));
        body.push(format!("add.u32 %r_b_cn, %r_base, {};", 3 * mat_bytes));
        body.push(format!("add.u32 %r_b_ct, %r_base, {};", 4 * mat_bytes));
        body.push(format!("add.u32 %r_b_sr, %r_base, {};", 5 * mat_bytes));
        body.push(format!("add.u32 %r_b_sc, %r_b_sr, {};", h * 4));
        body.push(format!("add.u32 %r_b_ck, %r_b_sc, {};", h * 4));

        // Load incoming cotangent into slot 4 (`%r_b_ct`).
        body.push("mov.u32 %r_idx, 0;".into());
        body.push(format!("L_bc_l: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_bc_le;"));
        body.push(format!("mul.wide.u32 %rd_coff, %r_idx, {elem_bytes}; add.u64 %rd_ptr, %rd_cot_row, %rd_coff;"));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_b_ct, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_idx, %r_idx, 1; bra L_bc_l; L_bc_le:".into());

        // Helper: pull cotangent in `%r_b_ct` back through one line normalization (`found`, `sums`).
        let emit_pull_line = |body: &mut Vec<String>, found_base: &str, sums_base: &str, by_col: bool, tag: &str| {
            body.push("mov.u32 %r_i, 0;".into());
            body.push(format!("L_{tag}_o: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_{tag}_oe;"));
            body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_j, 0;".into());
            body.push(format!("L_{tag}_d: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_de;"));
            if by_col {
                body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
            } else {
                body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
            }
            body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
            body.push(format!("add.u32 %r_saddr, {found_base}, %r_off; ld.shared.f32 %f_f, [%r_saddr];"));
            body.push("fma.rn.f32 %f_sum, %f_v, %f_f, %f_sum; add.u32 %r_j, %r_j, 1;".into());
            body.push(format!("bra L_{tag}_d; L_{tag}_de:"));
            body.push(format!("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, {sums_base}, %r_off; ld.shared.f32 %f_den, [%r_saddr];"));
            body.push("mov.u32 %r_j, 0;".into());
            body.push(format!("L_{tag}_u: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_ue;"));
            if by_col {
                body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
            } else {
                body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
            }
            body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
            body.push("sub.f32 %f_v, %f_v, %f_sum;".into());
            emit_div(body, "%f_v", "%f_v", "%f_den");
            body.push("st.shared.f32 [%r_saddr], %f_v; add.u32 %r_j, %r_j, 1;".into());
            body.push(format!("bra L_{tag}_u; L_{tag}_ue: add.u32 %r_i, %r_i, 1; bra L_{tag}_o; L_{tag}_oe:"));
        };

        // Recompute & pull back rounds `iters - 1` down to `1` using real SMEM checkpoints.
        if spec.iters > 1 {
            if kept > 0 {
                // One-time forward checkpoint save: slot `c` holds state `S_{c * every}` entering
                // round `c * every + 1` (slot 0 = `col_norm(softmax + eps)`).
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_cp_init: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cp_inite;"));
                body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
                body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp_init; L_cp_inite:".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "ck_c0");
                // Save checkpoint 0 (`S_0`).
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_sv0: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_sv0e;"));
                body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_b_st, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
                body.push("add.u32 %r_saddr, %r_b_ck, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_sv0; L_sv0e:".into());
                if kept > 1 {
                    body.push("mov.u32 %r_c, 1;".into());
                    body.push(format!("L_ck_fwd: setp.ge.u32 %p_d0, %r_c, {kept}; @%p_d0 bra L_ck_fwde;"));
                    body.push("mov.u32 %r_it, 0;".into());
                    body.push(format!("L_ck_adv: setp.ge.u32 %p_d0, %r_it, {every}; @%p_d0 bra L_ck_adve;"));
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, false, "ck_r");
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "ck_c");
                    body.push("add.u32 %r_it, %r_it, 1; bra L_ck_adv; L_ck_adve:".into());
                    body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_b_ck;"));
                    body.push("mov.u32 %r_idx, 0;".into());
                    body.push(format!("L_svk: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_svke;"));
                    body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_b_st, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
                    body.push("add.u32 %r_saddr, %r_ck_src, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                    body.push("add.u32 %r_idx, %r_idx, 1; bra L_svk; L_svke:".into());
                    body.push("add.u32 %r_c, %r_c, 1; bra L_ck_fwd; L_ck_fwde:".into());
                }

                // Backward sweep: reload nearest checkpoint `c = (round - 1) / every` and replay only `(round - 1) % every` rounds.
                body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                body.push("sub.u32 %r_r0, %r_round, 1;".into());
                if every == 1 {
                    body.push("mov.u32 %r_c, %r_r0; mov.u32 %r_rem, 0;".into());
                } else {
                    body.push(format!("div.u32 %r_c, %r_r0, {every}; rem.u32 %r_rem, %r_r0, {every};"));
                }
                body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_b_ck;"));
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_cp: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cpe;"));
                body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_ck_src, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
                body.push("add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp; L_cpe:".into());
                if every > 1 {
                    body.push("mov.u32 %r_it, 0;".into());
                    body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_rem; @%p_d0 bra L_rpe;".into());
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, false, "rp_r");
                    emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "rp_c");
                    body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                }
                // Forward this round capturing rowed + col_norm + sums.
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_rw", Some("%r_b_sr"), false, "br_r");
                emit_norm_lines(&mut body, "%r_b_rw", "%r_b_cn", Some("%r_b_sc"), true, "br_c");
                // Pull cotangent back through col norm then row norm.
                emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "bp_c");
                emit_pull_line(&mut body, "%r_b_rw", "%r_b_sr", false, "bp_r");
                body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
            } else {
                // Zero-checkpoint fallback when SMEM holds only the 5 working matrices.
                body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_cp: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cpe;"));
                body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
                body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp; L_cpe:".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "rp_c0");
                body.push("mov.u32 %r_it, 1;".into());
                body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_round; @%p_d0 bra L_rpe;".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, false, "rp_r");
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "rp_c");
                body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_rw", Some("%r_b_sr"), false, "br_r");
                emit_norm_lines(&mut body, "%r_b_rw", "%r_b_cn", Some("%r_b_sc"), true, "br_c");
                emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "bp_c");
                emit_pull_line(&mut body, "%r_b_rw", "%r_b_sr", false, "bp_r");
                body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
            }
        }
        // Pull back through initial column normalization (`softmax + eps`).
        body.push("mov.u32 %r_idx, 0;".into());
        body.push(format!("L_cp0: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_cp0e;"));
        body.push("shl.b32 %r_off, %r_idx, 2; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp0; L_cp0e:".into());
        emit_norm_lines(&mut body, "%r_b_st", "%r_b_cn", Some("%r_b_sc"), true, "b0_c");
        emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "b0_p");

        // Pull back through initial row softmax (`p * (dp - sum(dp * p))`) and store to global output.
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_bsm: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_bsme;"));
        body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_j, 0;".into());
        body.push(format!("L_bsd: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_bsde;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; shl.b32 %r_off, %r_idx, 2;"));
        body.push("add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_f, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_sum, %f_v, %f_f, %f_sum; add.u32 %r_j, %r_j, 1; bra L_bsd; L_bsde:".into());
        body.push("mov.u32 %r_j, 0;".into());
        body.push(format!("L_bsw: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_bswe;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; shl.b32 %r_off, %r_idx, 2;"));
        body.push("add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_f, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("sub.f32 %f_v, %f_v, %f_sum; mul.f32 %f_v, %f_f, %f_v; st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_j, %r_j, 1; bra L_bsw; L_bswe: add.u32 %r_i, %r_i, 1; bra L_bsm; L_bsme:".into());
        write_matrix(&mut body, "%r_b_ct");
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_eps", "%f_v", "%f_f", "%f_max", "%f_sum", "%f_den", "%f_rcp"]),
        PtxRegDecl::named(PtxType::F32, &RESULTS),
        PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_tid", "%r_cta", "%r_m", "%r_smem_base", "%r_base", "%r_b_st", "%r_b_rw", "%r_b_cn", "%r_b_ct", "%r_b_sr", "%r_b_sc", "%r_b_ck", "%r_c", "%r_r0", "%r_rem", "%r_ck_src", "%r_i", "%r_j", "%r_idx", "%r_off", "%r_saddr", "%r_it", "%r_round", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_cot", "%rd_out", "%rd_smem_tmp", "%rd_row_off", "%rd_in_row", "%rd_cot_row", "%rd_out_row", "%rd_coff", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_d0", "%p_d1"]),
    ];

    finalize_planned_row_kernel(
        Emitter::Sinkhorn,
        facts,
        planned,
        kernel_name,
        Some("smem_sk".into()),
        reg_decls,
        body,
    )
}

/// Emits fused LoopRes+ multi-source depth read (`anchored` or `mixture`):
/// computes per-source squares and query dots in Pass 1, exact RMS-scaled softmax / anchored
/// `n * softmax` shares in SMEM, and weighted departure (+ optional shifted state add) in Pass 2.
pub fn emit_mixed_sources_ptx(spec: MixedSourcesSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mixed_sources_ptx_with_facts(spec, facts)
}

fn plan_mixed_sources_inner(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_mixed_sources_spec(spec, facts)?;
    let n_src = spec.sources;
    let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_nd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: n_src as u16 };

    let mut params = vec![
        PtxParam { name: "p_sources".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_query".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_starts".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(n_src), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [DimConstraint::Fixed(n_src), d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1), FormalParamRole::DeviceArg(2)];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if is_anchored {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, eq_nd, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if spec.has_known {
        params.push(PtxParam { name: "p_known".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(n_src), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if spec.has_valid {
        params.push(PtxParam { name: "p_valid".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [DimConstraint::Fixed(n_src), d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if spec.shifted {
        params.push(PtxParam { name: "p_state".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }

    let out_mask = if spec.shifted { io_mask } else { f32_mask };
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: out_mask,
        rank: Some(2),
        dims: [eq_r, div_d, d_any, d_any, d_any],
        same_dtype_as_arg: if spec.shifted { Some(0) } else { None },
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: n_src },
        ScalarParamRule::Any,
    ]);

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 LoopRes+ multi-source depth read kernel without emitting PTX or auditing.
pub fn plan_mixed_sources_with_facts(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mixed_sources_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_mixed_sources_ptx_with_facts(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_mixed_sources_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let n_src = spec.sources;
    let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
    let shares_smem_off = plan.reduce_scratch_bytes;

    let kernel_name = format!(
        "rime_rows_mixed_sources_{}_{}_n{}_sc{}_k{}_v{}_sh{}_{}{}_{}",
        if is_anchored { "anchored" } else { "mixture" },
        spec.io_dtype.tag(),
        n_src,
        u8::from(spec.scaled),
        u8::from(spec.has_known),
        u8::from(spec.has_valid),
        u8::from(spec.shifted),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 4 LoopRes+ fused multi-source depth read".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_src, [p_sources]; cvta.to.global.u64 %rd_src, %rd_src;".into());
    body.push("ld.param.u64 %rd_q, [p_query]; cvta.to.global.u64 %rd_q, %rd_q;".into());
    body.push("ld.param.u64 %rd_st, [p_starts]; cvta.to.global.u64 %rd_st, %rd_st;".into());
    if is_anchored {
        body.push("ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    if spec.has_known {
        body.push("ld.param.u64 %rd_kn, [p_known]; cvta.to.global.u64 %rd_kn, %rd_kn;".into());
    }
    if spec.has_valid {
        body.push("ld.param.u64 %rd_val, [p_valid]; cvta.to.global.u64 %rd_val, %rd_val;".into());
    }
    if spec.shifted {
        body.push("ld.param.u64 %rd_state, [p_state]; cvta.to.global.u64 %rd_state, %rd_state;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols]; ld.param.f32 %f_eps, [p_eps];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_ms; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_sc_base, %r_smem_base, {shares_smem_off};"));
    body.push(format!("add.u32 %r_sh_base, %r_sc_base, {};", n_src * 4));
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
    if spec.scaled {
        if spec.accurate {
            body.push("sqrt.rn.f32 %f_tmp, %f_cols; div.rn.f32 %f_fac, 0f3f800000, %f_tmp;".into());
        } else {
            body.push("rsqrt.approx.ftz.f32 %f_fac, %f_cols;".into());
        }
    } else {
        body.push("mov.f32 %f_fac, 0f3f800000;".into());
    }

    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_df_bytes, %r_cols, 4;".into());
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2;".into());
    body.push(format!("mul.lo.u64 %rd_src_off, %rd_row_off, {n_src};"));
    body.push("add.u64 %rd_src_row, %rd_src, %rd_src_off;".into());
    body.push("add.u64 %rd_q_row, %rd_q, %rd_row_f_off;".into());
    if is_anchored {
        body.push(format!("mul.lo.u64 %rd_tmp, %rd_row_f_off, {n_src}; add.u64 %rd_bias_row, %rd_bias, %rd_tmp;"));
    }
    if spec.shifted {
        body.push("add.u64 %rd_state_row, %rd_state, %rd_row_off;".into());
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
    } else {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_f_off;".into());
    }

    // Pass 1: for each source s in 0..N, compute sum(v_s^2) and sum(v_s * q) -> score_s in SMEM.
    body.push("mov.u32 %r_s, 0;".into());
    body.push(format!("L_ms_p1: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_sh;"));
    body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
    body.push("add.u64 %rd_s_ptr, %rd_src_row, %rd_s_off;".into());
    body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.u32 %r_col, %r_tid;".into());
    body.push("L_ms_c1: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_ms_c1e;".into());
    body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes}; add.u64 %rd_ptr, %rd_s_ptr, %rd_coff;"));
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push("mul.wide.u32 %rd_fcoff, %r_col, 4; add.u64 %rd_ptr, %rd_q_row, %rd_fcoff; ld.global.f32 %f_q, [%rd_ptr];".into());
    body.push("fma.rn.f32 %f_acc0, %f_v, %f_v, %f_acc0; fma.rn.f32 %f_acc1, %f_v, %f_q, %f_acc1;".into());
    body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_ms_c1; L_ms_c1e:"));
    let slot_b = plan.warps_per_block * 4;
    emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sq", ReduceOp::Sum, plan.warps_per_block, 0, "ms_sq");
    emit_block_reduce_f32(&mut body, "%f_acc1", "%f_dot", ReduceOp::Sum, plan.warps_per_block, slot_b, "ms_dt");
    body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_sn;".into());
    if spec.accurate {
        body.push("div.rn.f32 %f_tmp, %f_sq, %f_cols; add.f32 %f_tmp, %f_tmp, %f_eps; sqrt.rn.f32 %f_tmp, %f_tmp; div.rn.f32 %f_inv, 0f3f800000, %f_tmp;".into());
    } else {
        body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; fma.rn.f32 %f_tmp, %f_sq, %f_tmp, %f_eps; rsqrt.approx.ftz.f32 %f_inv, %f_tmp;".into());
    }
    body.push("mul.f32 %f_sc, %f_dot, %f_inv; mul.f32 %f_sc, %f_sc, %f_fac;".into());
    if spec.has_known {
        body.push(format!("mad.lo.u32 %r_off, %r_row, {n_src}, %r_s; mul.wide.u32 %rd_ptr, %r_off, 4; add.u64 %rd_ptr, %rd_kn, %rd_ptr;"));
        body.push("ld.global.f32 %f_tmp, [%rd_ptr]; add.f32 %f_sc, %f_sc, %f_tmp;".into());
    }
    if spec.has_valid {
        body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_val, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_sc, %f_sc, 0fff800000, %p_vld;".into());
    }
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; st.shared.f32 [%r_saddr], %f_sc;".into());
    body.push("L_ms_sn: add.u32 %r_s, %r_s, 1; bra L_ms_p1;".into());

    // Thread 0 computes softmax / anchored `n_valid * softmax` shares into `%r_sh_base[0..N]`.
    body.push("L_ms_sh: bar.sync 0; setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_p2;".into());
    body.push("mov.f32 %f_max, 0fff800000; mov.u32 %r_s, 0;".into());
    body.push(format!("L_shm: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shme;"));
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
    body.push("max.f32 %f_max, %f_max, %f_sc; add.u32 %r_s, %r_s, 1; bra L_shm; L_shme:".into());
    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    body.push("mov.f32 %f_sum, 0f00000000; mov.f32 %f_vcnt, 0f00000000; mov.u32 %r_s, 0;".into());
    body.push(format!("L_she: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shee;"));
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
    body.push(format!("sub.f32 %f_sc, %f_sc, %f_max; mul.f32 %f_sc, %f_sc, 0f3fb8aa3b; {ex2} %f_sc, %f_sc;"));
    body.push("add.u32 %r_saddr, %r_sh_base, %r_off; st.shared.f32 [%r_saddr], %f_sc; add.f32 %f_sum, %f_sum, %f_sc;".into());
    if is_anchored {
        if spec.has_valid {
            body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_val, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_tmp, 0f3f800000, 0f00000000, %p_vld; add.f32 %f_vcnt, %f_vcnt, %f_tmp;".into());
        } else {
            body.push("add.f32 %f_vcnt, %f_vcnt, 0f3f800000;".into());
        }
    }
    body.push("add.u32 %r_s, %r_s, 1; bra L_she; L_shee:".into());
    if is_anchored {
        if spec.accurate {
            body.push("div.rn.f32 %f_sum, %f_sum, %f_vcnt;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_vcnt; mul.f32 %f_sum, %f_sum, %f_tmp;".into());
        }
    }
    body.push("mov.u32 %r_s, 0;".into());
    body.push(format!("L_shn: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_p2;"));
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
    if spec.accurate {
        body.push("div.rn.f32 %f_sc, %f_sc, %f_sum;".into());
    } else {
        body.push("rcp.approx.ftz.f32 %f_tmp, %f_sum; mul.f32 %f_sc, %f_sc, %f_tmp;".into());
    }
    body.push("st.shared.f32 [%r_saddr], %f_sc; add.u32 %r_s, %r_s, 1; bra L_shn;".into());

    // Pass 2: combine sources using shares & starts (+ optional bias + optional shifted state).
    body.push("L_ms_p2: bar.sync 0; mov.u32 %r_col, %r_tid;".into());
    body.push("L_ms_c2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
    body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
    body.push("mov.f32 %f_acc0, 0f00000000; mov.u32 %r_s, 0;".into());
    body.push(format!("L_ms_s2: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_s2e;"));
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
    body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_st, %rd_ptr; ld.global.f32 %f_om, [%rd_ptr];".into());
    if is_anchored {
        body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_bias_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff; ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("add.f32 %f_tmp, %f_om, %f_tmp; mul.f32 %f_sc, %f_sc, %f_tmp; sub.f32 %f_sc, %f_sc, %f_om;".into());
    } else {
        body.push("sub.f32 %f_sc, %f_sc, %f_om;".into());
    }
    body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
    body.push("add.u64 %rd_ptr, %rd_src_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push("fma.rn.f32 %f_acc0, %f_sc, %f_v, %f_acc0; add.u32 %r_s, %r_s, 1; bra L_ms_s2; L_ms_s2e:".into());
    if spec.shifted {
        body.push("add.u64 %rd_ptr, %rd_state_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_tmp", "%rd_ptr", spec.io_dtype);
        body.push("add.f32 %f_acc0, %f_acc0, %f_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc0", spec.io_dtype);
    } else {
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_fcoff; st.global.f32 [%rd_ptr], %f_acc0;".into());
    }
    body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_ms_c2;"));

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_eps", "%f_cols", "%f_fac", "%f_acc0", "%f_acc1", "%f_v", "%f_q", "%f_sq", "%f_dot", "%f_inv", "%f_sc", "%f_tmp", "%f_max", "%f_sum", "%f_vcnt", "%f_om", "%f_shfl", "%f_wacc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_sc_base", "%r_sh_base", "%r_s", "%r_col", "%r_off", "%r_soff", "%r_saddr", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_src", "%rd_q", "%rd_st", "%rd_bias", "%rd_kn", "%rd_val", "%rd_state", "%rd_out", "%rd_smem_tmp", "%rd_d_bytes", "%rd_df_bytes", "%rd_row_el", "%rd_row_off", "%rd_row_f_off", "%rd_src_off", "%rd_src_row", "%rd_q_row", "%rd_bias_row", "%rd_state_row", "%rd_out_row", "%rd_s_off", "%rd_s_ptr", "%rd_coff", "%rd_fcoff", "%rd_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_sd", "%p_done", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_vld"]),
    ];

    finalize_planned_row_kernel(
        Emitter::MixedSources,
        facts,
        planned,
        kernel_name,
        Some("smem_ms".into()),
        reg_decls,
        body,
    )
}

/// Emits fused mHC formed-stream write + row sum of squares + optional table projection
/// (`streams_out, squares[, sums]` in one pass, with each written element rounded once before
/// squaring and table projection).
pub fn emit_mhc_formed_statistics_ptx(
    spec: MhcFormedStatisticsSpec,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mhc_formed_statistics_ptx_with_facts(spec, facts)
}

fn plan_mhc_formed_statistics_inner(
    spec: MhcFormedStatisticsSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_mhc_formed_statistics_spec(spec, facts)?;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let smem_bytes = align_up(plan.reduce_scratch_bytes + (ss + s_cnt) * 4, 128);
    if smem_bytes > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_sd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: s_cnt as u16 };

    let mut params = vec![
        PtxParam { name: "p_lanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_mix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_rate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 4];

    if spec.has_table {
        params.push(PtxParam { name: "p_table".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [d_any, eq_sd, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        param_roles.push(FormalParamRole::DeviceArg(4));
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_squares".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    param_roles.push(FormalParamRole::DeviceRet(0));
    param_roles.push(FormalParamRole::DeviceRet(1));
    scalar_rules.push(ScalarParamRule::Any);
    scalar_rules.push(ScalarParamRule::Any);

    if spec.has_table {
        params.push(PtxParam { name: "p_sums".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        ret_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::EqArgDim { arg: 4, dim: 0 }, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        param_roles.push(FormalParamRole::DeviceRet(2));
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.push(FormalParamRole::ScalarU32);
    param_roles.push(FormalParamRole::ScalarU32);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    scalar_rules.push(ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt });
    if spec.has_table {
        params.push(PtxParam { name: "p_mixes".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: 4, dim: 0 });
    }

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 mHC formed-statistics kernel without emitting PTX or auditing.
pub fn plan_mhc_formed_statistics_with_facts(
    spec: MhcFormedStatisticsSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_formed_statistics_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_mhc_formed_statistics_ptx_with_facts(
    spec: MhcFormedStatisticsSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_mhc_formed_statistics_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let is_blend = matches!(spec.kind, StreamMixKind::MemoryBlend);
    let mix_smem_off = plan.reduce_scratch_bytes;
    let rate_smem_off = mix_smem_off + ss * 4;
    let kernel_name = format!(
        "rime_rows_{}_stats_{}_s{}{}{}{}_{}",
        if is_blend { "memblend" } else { "mhcmix" },
        spec.io_dtype.tag(),
        s_cnt,
        if spec.comb_transposed { "_ct" } else { "" },
        if spec.has_table { "_tbl" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    const TILE_M: usize = 8;
    let m_regs = [
        "%f_m0", "%f_m1", "%f_m2", "%f_m3", "%f_m4", "%f_m5", "%f_m6", "%f_m7",
    ];

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 fused mHC formed-stream write + row sum of squares + optional table projection".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_in, [p_lanes]; cvta.to.global.u64 %rd_in, %rd_in;".into());
    body.push("ld.param.u64 %rd_mix, [p_mix]; cvta.to.global.u64 %rd_mix, %rd_mix;".into());
    body.push("ld.param.u64 %rd_rate, [p_rate]; cvta.to.global.u64 %rd_rate, %rd_rate;".into());
    body.push("ld.param.u64 %rd_br, [p_branch]; cvta.to.global.u64 %rd_br, %rd_br;".into());
    if spec.has_table {
        body.push("ld.param.u64 %rd_tbl, [p_table]; cvta.to.global.u64 %rd_tbl, %rd_tbl;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u64 %rd_sq, [p_squares]; cvta.to.global.u64 %rd_sq, %rd_sq;".into());
    if spec.has_table {
        body.push("ld.param.u64 %rd_sums, [p_sums]; cvta.to.global.u64 %rd_sums, %rd_sums;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    if spec.has_table {
        body.push("ld.param.u32 %r_mixes, [p_mixes];".into());
    }
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_fs; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_mix_base, %r_smem_base, {mix_smem_off};"));
    body.push(format!("add.u32 %r_rate_base, %r_smem_base, {rate_smem_off};"));

    // Cache row's mix[S*S] and rate[S] in SMEM once per CTA.
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_lm: setp.ge.u32 %p_done, %r_i, {ss}; @%p_done bra L_lme;"));
    body.push(format!("mad.lo.u32 %r_off, %r_row, {ss}, %r_i;"));
    body.push("mul.wide.u32 %rd_ptr, %r_off, 4; add.u64 %rd_ptr, %rd_mix, %rd_ptr;".into());
    body.push("ld.global.f32 %f_m, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_mix_base, %r_off; st.shared.f32 [%r_saddr], %f_m;".into());
    body.push(format!("add.u32 %r_i, %r_i, {stride}; bra L_lm; L_lme:"));
    body.push(format!("setp.lt.u32 %p_done, %r_tid, {s_cnt}; @!%p_done bra L_lre;"));
    body.push(format!("mad.lo.u32 %r_off, %r_row, {s_cnt}, %r_tid;"));
    body.push("mul.wide.u32 %rd_ptr, %r_off, 4; add.u64 %rd_ptr, %rd_rate, %rd_ptr;".into());
    body.push("ld.global.f32 %f_r, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_tid, 2; add.u32 %r_saddr, %r_rate_base, %r_off; st.shared.f32 [%r_saddr], %f_r;".into());
    body.push("L_lre: bar.sync 0;".into());

    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_row_off, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_off, {elem_bytes};"));
    body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_st_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_st_off;".into());
    body.push("add.u64 %rd_br_row, %rd_br, %rd_row_off;".into());
    if spec.has_table {
        body.push(format!("mul.wide.u32 %rd_w_fbytes, %r_cols, {};", s_cnt * 4));
        body.push("mul.wide.u32 %rd_d_fbytes, %r_cols, 4;".into());
        body.push("mul.wide.u32 %rd_sums_row, %r_row, %r_mixes; shl.b64 %rd_sums_row, %rd_sums_row, 2;".into());
        body.push("add.u64 %rd_sums_row, %rd_sums, %rd_sums_row;".into());
    }

    body.push("mov.f32 %f_sq, 0f00000000;".into());
    if spec.has_table {
        for r in &m_regs {
            body.push(format!("mov.f32 {r}, 0f00000000;"));
        }
    }

    // Pass 0: form each output stream element, round once to io_dtype, store streams_out,
    // accumulate squares and the first TILE_M table projections.
    body.push("mov.u32 %r_col, %r_tid;".into());
    body.push("L_col: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_col_end;".into());
    body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
    if spec.has_table {
        body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_br_row, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_br", "%rd_ptr", spec.io_dtype);
    body.push("mov.u32 %r_i, 0;".into());
    body.push(format!("L_fi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_col_n;"));
    body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_j, 0;".into());
    body.push(format!("L_fj: setp.ge.u32 %p_jd, %r_j, {s_cnt}; @%p_jd bra L_fje;"));
    if spec.comb_transposed {
        body.push(format!("mad.lo.u32 %r_off, %r_j, {s_cnt}, %r_i; shl.b32 %r_off, %r_off, 2;"));
    } else {
        body.push(format!("mad.lo.u32 %r_off, %r_i, {s_cnt}, %r_j; shl.b32 %r_off, %r_off, 2;"));
    }
    body.push("add.u32 %r_saddr, %r_mix_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
    body.push("cvt.u64.u32 %rd_tmp, %r_j; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push("fma.rn.f32 %f_acc, %f_m, %f_v, %f_acc;".into());
    body.push("add.u32 %r_j, %r_j, 1; bra L_fj; L_fje:".into());
    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
    if is_blend {
        body.push("sub.f32 %f_omr, 0f3f800000, %f_r; mul.f32 %f_acc, %f_omr, %f_acc;".into());
    }
    body.push("fma.rn.f32 %f_acc, %f_r, %f_br, %f_acc;".into());
    // Round once before storing and before squaring / table projection (matches stream_mixes).
    emit_round_to_io_f32(&mut body, "%f_acc", spec.io_dtype);
    body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
    body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
    body.push("fma.rn.f32 %f_sq, %f_acc, %f_acc, %f_sq;".into());
    if spec.has_table {
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_fbytes;".into());
        body.push("add.u64 %rd_fcol, %rd_tmp, %rd_fcoff; add.u64 %rd_tptr, %rd_tbl, %rd_fcol;".into());
        for (t, reg) in m_regs.iter().enumerate() {
            body.push(format!("setp.gt.u32 %p_tm, %r_mixes, {t}; @!%p_tm bra L_p0_m{t}_s;"));
            body.push("ld.global.f32 %f_tv, [%rd_tptr];".into());
            body.push(format!("fma.rn.f32 {reg}, %f_acc, %f_tv, {reg};"));
            body.push("add.u64 %rd_tptr, %rd_tptr, %rd_w_fbytes;".into());
            body.push(format!("L_p0_m{t}_s:"));
        }
    }
    body.push("add.u32 %r_i, %r_i, 1; bra L_fi;".into());
    body.push(format!("L_col_n: add.u32 %r_col, %r_col, {stride}; bra L_col; L_col_end:"));

    // Reduce squares across CTA and write squares[r].
    emit_block_reduce_f32(&mut body, "%f_sq", "%f_red", ReduceOp::Sum, warps, 0, "fs_sq");
    body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_sq_done;".into());
    body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_sq, %rd_ptr;".into());
    body.push("st.global.f32 [%rd_ptr], %f_red; L_sq_done:".into());

    if spec.has_table {
        // Reduce first TILE_M table projections and write sums[r, 0..min(8, M)].
        for (t, reg) in m_regs.iter().enumerate() {
            body.push(format!("setp.le.u32 %p_tm, %r_mixes, {t}; @%p_tm bra L_r0_m{t}_s;"));
            emit_block_reduce_f32(&mut body, reg, "%f_red", ReduceOp::Sum, warps, 0, &format!("fs_m0_{t}"));
            body.push(format!("@!%p_t0 bra L_r0_m{t}_s;"));
            body.push(format!("add.u64 %rd_ptr, %rd_sums_row, {};", t * 4));
            body.push(format!("st.global.f32 [%rd_ptr], %f_red; L_r0_m{t}_s:"));
        }

        // Remaining mix tiles (m_base = 8, 16, ...) read the thread's own just-written streams_out.
        body.push(format!("mov.u32 %r_mb, {TILE_M};"));
        body.push("L_mtile: setp.ge.u32 %p_done, %r_mb, %r_mixes; @%p_done bra L_exit;".into());
        for r in &m_regs {
            body.push(format!("mov.f32 {r}, 0f00000000;"));
        }
        body.push("cvt.u64.u32 %rd_tmp, %r_mb; mul.lo.u64 %rd_tbase, %rd_tmp, %rd_w_fbytes;".into());
        body.push("add.u64 %rd_tbase, %rd_tbl, %rd_tbase;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_c2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_c2_end;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_fi2: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_c2_n;"));
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_acc", "%rd_ptr", spec.io_dtype);
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_fbytes;".into());
        body.push("add.u64 %rd_fcol, %rd_tmp, %rd_fcoff; add.u64 %rd_tptr, %rd_tbase, %rd_fcol;".into());
        for (t, reg) in m_regs.iter().enumerate() {
            body.push(format!("add.u32 %r_m, %r_mb, {t}; setp.lt.u32 %p_tm, %r_m, %r_mixes; @!%p_tm bra L_p2_m{t}_s;"));
            body.push("ld.global.f32 %f_tv, [%rd_tptr];".into());
            body.push(format!("fma.rn.f32 {reg}, %f_acc, %f_tv, {reg};"));
            body.push("add.u64 %rd_tptr, %rd_tptr, %rd_w_fbytes;".into());
            body.push(format!("L_p2_m{t}_s:"));
        }
        body.push("add.u32 %r_i, %r_i, 1; bra L_fi2;".into());
        body.push(format!("L_c2_n: add.u32 %r_col, %r_col, {stride}; bra L_c2; L_c2_end:"));
        for (t, reg) in m_regs.iter().enumerate() {
            body.push(format!("add.u32 %r_m, %r_mb, {t}; setp.ge.u32 %p_tm, %r_m, %r_mixes; @%p_tm bra L_r2_m{t}_s;"));
            emit_block_reduce_f32(&mut body, reg, "%f_red", ReduceOp::Sum, warps, 0, &format!("fs_m2_{t}"));
            body.push(format!("@!%p_t0 bra L_r2_m{t}_s;"));
            body.push("mul.wide.u32 %rd_tmp, %r_m, 4; add.u64 %rd_ptr, %rd_sums_row, %rd_tmp;".into());
            body.push(format!("st.global.f32 [%rd_ptr], %f_red; L_r2_m{t}_s:"));
        }
        body.push(format!("add.u32 %r_mb, %r_mb, {TILE_M}; bra L_mtile;"));
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_m", "%f_r", "%f_omr", "%f_br", "%f_v", "%f_acc", "%f_sq", "%f_red",
                "%f_tv", "%f_shfl", "%f_wacc",
                "%f_m0", "%f_m1", "%f_m2", "%f_m3", "%f_m4", "%f_m5", "%f_m6", "%f_m7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_mixes", "%r_row", "%r_tid", "%r_lane", "%r_warp",
                "%r_smem_base", "%r_mix_base", "%r_rate_base", "%r_i", "%r_j", "%r_off",
                "%r_soff", "%r_saddr", "%r_col", "%r_mb", "%r_m", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_in", "%rd_mix", "%rd_rate", "%rd_br", "%rd_tbl", "%rd_out", "%rd_sq",
                "%rd_sums", "%rd_smem_tmp", "%rd_d_bytes", "%rd_d_fbytes", "%rd_w_fbytes",
                "%rd_row_off", "%rd_st_off", "%rd_in_row", "%rd_out_row", "%rd_br_row",
                "%rd_sums_row", "%rd_coff", "%rd_fcoff", "%rd_fcol", "%rd_tbase", "%rd_tptr",
                "%rd_tmp", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_id", "%p_jd", "%p_tm",
                "%p_lane0", "%p_w0", "%p_inw", "%p_t0",
            ],
        ),
    ];

    finalize_planned_row_kernel(
        Emitter::MhcFormedStatistics,
        facts,
        planned,
        kernel_name,
        Some("smem_fs".into()),
        reg_decls,
        body,
    )
}

/// Emits fused mHC stream-map reverse kernel (`dstreams[, dtable]`):
/// - `dstreams[r, c] = round_to_io(coeff[r] * streams[r, c] + sum_m scaled[r, m] * table[m, c])`
/// - `dtable[m, c] = sum_r scaled[r, m] * streams[r, c]` (when `compute_dtable` is true)
///
/// Zero SMEM, zero barriers, zero atomics, single-rounded output, deterministic FP32 `dtable`.
pub fn emit_mhc_mixes_reverse_ptx(
    spec: MhcMixesReverseSpec,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mhc_mixes_reverse_ptx_with_facts(spec, facts)
}

fn plan_mhc_mixes_reverse_inner(
    spec: MhcMixesReverseSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_mhc_mixes_reverse_spec(spec, facts)?;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_w = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_m = DimConstraint::EqArgDim { arg: 1, dim: 1 };

    let mut params = vec![
        PtxParam { name: "p_streams".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_scaled".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_coeff".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_table".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dstreams".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_m, eq_w, d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [eq_r, eq_w, d_any, d_any, d_any],
        same_dtype_as_arg: Some(0),
    }];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
        FormalParamRole::DeviceRet(0),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 5];

    if spec.compute_dtable {
        params.push(PtxParam { name: "p_dtable".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        ret_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [eq_m, eq_w, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        param_roles.push(FormalParamRole::DeviceRet(1));
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_mixes".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.push(FormalParamRole::ScalarU32);
    param_roles.push(FormalParamRole::ScalarU32);
    param_roles.push(FormalParamRole::ScalarU32);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 1, dim: 1 });

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::CeilDivArgDim {
                arg: 0,
                dim: 1,
                div: plan.threads_per_block,
                mul: 1,
            },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 mHC stream-map reverse kernel without emitting PTX or auditing.
pub fn plan_mhc_mixes_reverse_with_facts(
    spec: MhcMixesReverseSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_mixes_reverse_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_mhc_mixes_reverse_ptx_with_facts(
    spec: MhcMixesReverseSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_mhc_mixes_reverse_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let block = plan.threads_per_block;
    let kernel_name = format!(
        "rime_rows_mixes_rev_{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.compute_dtable { "_dtbl" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    const TILE_M: usize = 8;
    let t_regs = [
        "%f_t0", "%f_t1", "%f_t2", "%f_t3", "%f_t4", "%f_t5", "%f_t6", "%f_t7",
    ];
    let dt_regs = [
        "%f_dt0", "%f_dt1", "%f_dt2", "%f_dt3", "%f_dt4", "%f_dt5", "%f_dt6", "%f_dt7",
    ];

    let mut body = Vec::with_capacity(380);
    body.push("// Stage 4 fused mHC stream-map reverse (column walk, zero SMEM/atomics)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_st, [p_streams]; cvta.to.global.u64 %rd_st, %rd_st;".into());
    body.push("ld.param.u64 %rd_sc, [p_scaled]; cvta.to.global.u64 %rd_sc, %rd_sc;".into());
    body.push("ld.param.u64 %rd_cf, [p_coeff]; cvta.to.global.u64 %rd_cf, %rd_cf;".into());
    body.push("ld.param.u64 %rd_tbl, [p_table]; cvta.to.global.u64 %rd_tbl, %rd_tbl;".into());
    body.push("ld.param.u64 %rd_dst, [p_dstreams]; cvta.to.global.u64 %rd_dst, %rd_dst;".into());
    if spec.compute_dtable {
        body.push("ld.param.u64 %rd_dtbl, [p_dtable]; cvta.to.global.u64 %rd_dtbl, %rd_dtbl;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols]; ld.param.u32 %r_mixes, [p_mixes];".into());
    body.push(format!("mov.u32 %r_cta, %ctaid.x; mov.u32 %r_tid, %tid.x; mad.lo.u32 %r_col, %r_cta, {block}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_col, %r_cols; @%p_oob bra L_exit;".into());

    body.push(format!("mul.wide.u32 %rd_w_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_w_fbytes, %r_cols, 4;".into());
    body.push("mul.wide.u32 %rd_m_fbytes, %r_mixes, 4;".into());
    body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
    body.push("add.u64 %rd_tcol, %rd_tbl, %rd_fcoff;".into());

    // Preload first TILE_M table rows for this column into registers.
    body.push("mov.u64 %rd_tptr, %rd_tcol;".into());
    for (t, reg) in t_regs.iter().enumerate() {
        body.push(format!("mov.f32 {reg}, 0f00000000;"));
        body.push(format!("setp.gt.u32 %p_tm, %r_mixes, {t}; @!%p_tm bra L_lt{t}_s;"));
        body.push(format!("ld.global.f32 {reg}, [%rd_tptr];"));
        body.push("add.u64 %rd_tptr, %rd_tptr, %rd_w_fbytes;".into());
        body.push(format!("L_lt{t}_s:"));
    }
    if spec.compute_dtable {
        for reg in &dt_regs {
            body.push(format!("mov.f32 {reg}, 0f00000000;"));
        }
    }

    // Pass 1: compute exact single-rounded dstreams[r, c] for all r and accumulate dtable[0..min(8, M), c].
    body.push("mov.u32 %r_r, 0;".into());
    body.push("add.u64 %rd_sptr, %rd_st, %rd_coff;".into());
    body.push("add.u64 %rd_dptr, %rd_dst, %rd_coff;".into());
    body.push("mov.u64 %rd_sc_row, %rd_sc;".into());
    body.push("mov.u64 %rd_cf_ptr, %rd_cf;".into());
    body.push("L_r1: setp.ge.u32 %p_done, %r_r, %r_rows; @%p_done bra L_r1_end;".into());
    emit_scalar_load_to_f32(&mut body, "%f_s", "%rd_sptr", spec.io_dtype);
    body.push("ld.global.f32 %f_cf, [%rd_cf_ptr]; mul.f32 %f_acc, %f_cf, %f_s;".into());
    for t in 0..TILE_M {
        body.push(format!("setp.gt.u32 %p_tm, %r_mixes, {t}; @!%p_tm bra L_r1_m{t}_s;"));
        body.push(format!("add.u64 %rd_ptr, %rd_sc_row, {}; ld.global.f32 %f_sc, [%rd_ptr];", t * 4));
        body.push(format!("fma.rn.f32 %f_acc, %f_sc, {}, %f_acc;", t_regs[t]));
        if spec.compute_dtable {
            body.push(format!("fma.rn.f32 {}, %f_sc, %f_s, {};", dt_regs[t], dt_regs[t]));
        }
        body.push(format!("L_r1_m{t}_s:"));
    }
    // Tail mixes m = 8..M-1 for dstreams (table[m, c] stays L1-hot across rows).
    body.push(format!("mov.u32 %r_m, {TILE_M};"));
    body.push("shl.b64 %rd_tptr, %rd_w_fbytes, 3; add.u64 %rd_tptr, %rd_tcol, %rd_tptr;".into());
    body.push("L_r1_mt: setp.ge.u32 %p_tm, %r_m, %r_mixes; @%p_tm bra L_r1_mte;".into());
    body.push("mul.wide.u32 %rd_tmp, %r_m, 4; add.u64 %rd_ptr, %rd_sc_row, %rd_tmp; ld.global.f32 %f_sc, [%rd_ptr];".into());
    body.push("ld.global.f32 %f_tv, [%rd_tptr]; fma.rn.f32 %f_acc, %f_sc, %f_tv, %f_acc;".into());
    body.push("add.u64 %rd_tptr, %rd_tptr, %rd_w_fbytes; add.u32 %r_m, %r_m, 1; bra L_r1_mt; L_r1_mte:".into());
    emit_scalar_store_from_f32(&mut body, "%rd_dptr", "%f_acc", spec.io_dtype);
    body.push("add.u64 %rd_sptr, %rd_sptr, %rd_w_bytes; add.u64 %rd_dptr, %rd_dptr, %rd_w_bytes;".into());
    body.push("add.u64 %rd_sc_row, %rd_sc_row, %rd_m_fbytes; add.u64 %rd_cf_ptr, %rd_cf_ptr, 4;".into());
    body.push("add.u32 %r_r, %r_r, 1; bra L_r1; L_r1_end:".into());

    if spec.compute_dtable {
        // Store dtable[0..min(8, M), c].
        body.push("add.u64 %rd_dtptr, %rd_dtbl, %rd_fcoff;".into());
        for (t, reg) in dt_regs.iter().enumerate() {
            body.push(format!("setp.gt.u32 %p_tm, %r_mixes, {t}; @!%p_tm bra L_st0_m{t}_s;"));
            body.push(format!("st.global.f32 [%rd_dtptr], {reg};"));
            body.push("add.u64 %rd_dtptr, %rd_dtptr, %rd_w_fbytes;".into());
            body.push(format!("L_st0_m{t}_s:"));
        }

        // Additional dtable passes for m_base = 8, 16, ...
        body.push(format!("mov.u32 %r_mb, {TILE_M};"));
        body.push("L_dtile: setp.ge.u32 %p_done, %r_mb, %r_mixes; @%p_done bra L_exit;".into());
        for reg in &dt_regs {
            body.push(format!("mov.f32 {reg}, 0f00000000;"));
        }
        body.push("mov.u32 %r_r, 0; add.u64 %rd_sptr, %rd_st, %rd_coff;".into());
        body.push("mul.wide.u32 %rd_tmp, %r_mb, 4; add.u64 %rd_sc_row, %rd_sc, %rd_tmp;".into());
        body.push("L_r2: setp.ge.u32 %p_done, %r_r, %r_rows; @%p_done bra L_r2_end;".into());
        emit_scalar_load_to_f32(&mut body, "%f_s", "%rd_sptr", spec.io_dtype);
        for (t, reg) in dt_regs.iter().enumerate() {
            body.push(format!("add.u32 %r_m, %r_mb, {t}; setp.lt.u32 %p_tm, %r_m, %r_mixes; @!%p_tm bra L_r2_m{t}_s;"));
            body.push(format!("add.u64 %rd_ptr, %rd_sc_row, {}; ld.global.f32 %f_sc, [%rd_ptr];", t * 4));
            body.push(format!("fma.rn.f32 {reg}, %f_sc, %f_s, {reg};"));
            body.push(format!("L_r2_m{t}_s:"));
        }
        body.push("add.u64 %rd_sptr, %rd_sptr, %rd_w_bytes; add.u64 %rd_sc_row, %rd_sc_row, %rd_m_fbytes;".into());
        body.push("add.u32 %r_r, %r_r, 1; bra L_r2; L_r2_end:".into());

        body.push("cvt.u64.u32 %rd_tmp, %r_mb; mul.lo.u64 %rd_dtptr, %rd_tmp, %rd_w_fbytes;".into());
        body.push("add.u64 %rd_dtptr, %rd_dtbl, %rd_dtptr; add.u64 %rd_dtptr, %rd_dtptr, %rd_fcoff;".into());
        for (t, reg) in dt_regs.iter().enumerate() {
            body.push(format!("add.u32 %r_m, %r_mb, {t}; setp.lt.u32 %p_tm, %r_m, %r_mixes; @!%p_tm bra L_st2_m{t}_s;"));
            body.push(format!("st.global.f32 [%rd_dtptr], {reg};"));
            body.push("add.u64 %rd_dtptr, %rd_dtptr, %rd_w_fbytes;".into());
            body.push(format!("L_st2_m{t}_s:"));
        }
        body.push(format!("add.u32 %r_mb, %r_mb, {TILE_M}; bra L_dtile;"));
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_s", "%f_cf", "%f_sc", "%f_tv", "%f_acc",
                "%f_t0", "%f_t1", "%f_t2", "%f_t3", "%f_t4", "%f_t5", "%f_t6", "%f_t7",
                "%f_dt0", "%f_dt1", "%f_dt2", "%f_dt3", "%f_dt4", "%f_dt5", "%f_dt6", "%f_dt7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_rows", "%r_cols", "%r_mixes", "%r_cta", "%r_tid", "%r_col", "%r_r", "%r_m", "%r_mb", "%r_cvt"],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_st", "%rd_sc", "%rd_cf", "%rd_tbl", "%rd_dst", "%rd_dtbl",
                "%rd_w_bytes", "%rd_w_fbytes", "%rd_m_fbytes", "%rd_coff", "%rd_fcoff",
                "%rd_tcol", "%rd_tptr", "%rd_sptr", "%rd_dptr", "%rd_sc_row", "%rd_cf_ptr",
                "%rd_dtptr", "%rd_tmp", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_tm"]),
    ];

    finalize_planned_row_kernel(
        Emitter::MhcMixesReverse,
        facts,
        planned,
        kernel_name,
        None,
        reg_decls,
        body,
    )
}

/// Emits fused hyper-connection gated read (`out = mean_w(sigmoid(up) * streams)`) and its reverse
/// (`d_up, d_streams [+ other]`), supporting both contiguous (`run_cols == 0`) and power-of-two
/// interleaved wide-run (`run_cols > 0`) layouts for `up` / `d_up`. Zero SMEM, zero barriers.
pub fn emit_gated_read_ptx(
    spec: GatedReadSpec,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_gated_read_ptx_with_facts(spec, facts)
}

fn plan_gated_read_inner(
    spec: GatedReadSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_gated_read_spec(spec, facts)?;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_wc = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_w = DimConstraint::DivArgDim {
        arg: 0,
        dim: 1,
        div: spec.ways as u16,
    };
    let mult = if spec.run_cols > 0 {
        spec.ways
            .checked_mul(spec.run_cols)
            .ok_or(RowSpecError::InvalidChainConfig)?
    } else {
        spec.ways
    };
    let wide_dim = DimConstraint::MultipleOf(mult);

    let mut params = vec![
        PtxParam { name: "p_up".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_streams".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [d_any, wide_dim, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_wc, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        },
    ];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceArg(1)];
    let mut scalar_rules = vec![ScalarParamRule::Any; 2];

    let ret_specs = if !spec.backward {
        params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        vec![FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, div_w, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        }]
    } else {
        params.push(PtxParam { name: "p_dread".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, div_w, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
        param_roles.push(FormalParamRole::DeviceArg(2));
        scalar_rules.push(ScalarParamRule::Any);
        if spec.has_other {
            params.push(PtxParam {
                name: "p_other".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            });
            arg_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, eq_wc, d_any, d_any, d_any],
                same_dtype_as_arg: Some(0),
            });
            param_roles.push(FormalParamRole::DeviceArg(3));
            scalar_rules.push(ScalarParamRule::Any);
        }
        params.push(PtxParam { name: "p_dup".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_dstreams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        param_roles.push(FormalParamRole::DeviceRet(1));
        scalar_rules.push(ScalarParamRule::Any);
        scalar_rules.push(ScalarParamRule::Any);
        vec![
            FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, eq_wc, d_any, d_any, d_any],
                same_dtype_as_arg: Some(0),
            },
            FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, eq_wc, d_any, d_any, d_any],
                same_dtype_as_arg: Some(0),
            },
        ]
    };

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_width".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.push(FormalParamRole::ScalarU32);
    param_roles.push(FormalParamRole::ScalarU32);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    scalar_rules.push(ScalarParamRule::EqArgDiv {
        arg: 0,
        dim: 1,
        div: spec.ways,
    });

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [plan.threads_per_block, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 hyper-connection gated-read kernel without emitting PTX or auditing.
pub fn plan_gated_read_with_facts(
    spec: GatedReadSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_gated_read_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_gated_read_ptx_with_facts(
    spec: GatedReadSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_gated_read_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let block = plan.threads_per_block;
    let ways = spec.ways;
    let inv_ways_hex = format!("0f{:08x}", (1.0f32 / (ways as f32)).to_bits());
    let log2_run = if spec.run_cols > 0 {
        spec.run_cols.trailing_zeros()
    } else {
        0
    };
    let run_mask = spec.run_cols.saturating_sub(1);
    let kernel_name = format!(
        "rime_rows_gated_read_{}_{}_w{}_r{}{}{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        ways,
        spec.run_cols,
        if spec.has_other { "_oth" } else { "" },
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 fused hyper-connection gated read (zero SMEM, zero barriers)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_up, [p_up]; cvta.to.global.u64 %rd_up, %rd_up;".into());
    body.push("ld.param.u64 %rd_st, [p_streams]; cvta.to.global.u64 %rd_st, %rd_st;".into());
    if !spec.backward {
        body.push("ld.param.u64 %rd_out, [p_out]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    } else {
        body.push("ld.param.u64 %rd_dr, [p_dread]; cvta.to.global.u64 %rd_dr, %rd_dr;".into());
        if spec.has_other {
            body.push("ld.param.u64 %rd_oth, [p_other]; cvta.to.global.u64 %rd_oth, %rd_oth;".into());
        }
        body.push("ld.param.u64 %rd_dup, [p_dup]; cvta.to.global.u64 %rd_dup, %rd_dup;".into());
        body.push("ld.param.u64 %rd_dst, [p_dstreams]; cvta.to.global.u64 %rd_dst, %rd_dst;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_width, [p_width];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());

    body.push(format!("mul.wide.u32 %rd_row_w, %r_width, {elem_bytes};"));
    body.push("cvt.u64.u32 %rd_off, %r_row; mul.lo.u64 %rd_off, %rd_off, %rd_row_w;".into());
    body.push(format!("mul.lo.u64 %rd_row_ws, %rd_off, {ways};"));
    body.push("add.u64 %rd_up_row, %rd_up, %rd_row_ws;".into());
    body.push("add.u64 %rd_st_row, %rd_st, %rd_row_ws;".into());
    if !spec.backward {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_off;".into());
    } else {
        body.push("add.u64 %rd_dr_row, %rd_dr, %rd_off;".into());
        if spec.has_other {
            body.push("add.u64 %rd_oth_row, %rd_oth, %rd_row_ws;".into());
        }
        body.push("add.u64 %rd_dup_row, %rd_dup, %rd_row_ws;".into());
        body.push("add.u64 %rd_dst_row, %rd_dst, %rd_row_ws;".into());
    }

    body.push("mov.u32 %r_col, %tid.x;".into());
    body.push("L_col: setp.ge.u32 %p_done, %r_col, %r_width; @%p_done bra L_exit;".into());
    if spec.run_cols > 0 {
        body.push(format!("shr.u32 %r_unit, %r_col, {log2_run};"));
        body.push(format!("and.b32 %r_lane, %r_col, {run_mask};"));
        body.push(format!("mul.lo.u32 %r_unit, %r_unit, {ways};"));
    }
    if !spec.backward {
        body.push("mov.f32 %f_acc, 0f00000000;".into());
        for w in 0..ways {
            if spec.run_cols > 0 {
                body.push(format!("add.u32 %r_up_col, %r_unit, {w};"));
                body.push(format!("shl.b32 %r_up_col, %r_up_col, {log2_run};"));
                body.push("add.u32 %r_up_col, %r_up_col, %r_lane;".into());
                body.push(format!("mul.wide.u32 %rd_off, %r_up_col, {elem_bytes};"));
            } else {
                body.push(format!("mad.lo.u32 %r_st_col, %r_width, {w}, %r_col;"));
                body.push(format!("mul.wide.u32 %rd_off, %r_st_col, {elem_bytes};"));
            }
            body.push("add.u64 %rd_ptr, %rd_up_row, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_u", "%rd_ptr", spec.io_dtype);
            if spec.run_cols > 0 {
                body.push(format!("mad.lo.u32 %r_st_col, %r_width, {w}, %r_col;"));
                body.push(format!("mul.wide.u32 %rd_off, %r_st_col, {elem_bytes};"));
            }
            body.push("add.u64 %rd_ptr, %rd_st_row, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_s", "%rd_ptr", spec.io_dtype);
            emit_gate_act_f32(
                &mut body,
                "%f_u",
                "%f_g",
                None,
                GateActivation::Sigmoid,
                spec.accurate,
            );
            emit_round_to_io_f32(&mut body, "%f_g", spec.io_dtype);
            body.push("mul.f32 %f_p, %f_g, %f_s;".into());
            emit_round_to_io_f32(&mut body, "%f_p", spec.io_dtype);
            body.push("add.f32 %f_acc, %f_acc, %f_p;".into());
        }
        body.push(format!("mul.f32 %f_acc, %f_acc, {inv_ways_hex};"));
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
    } else {
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_dr_row, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_dr", "%rd_ptr", spec.io_dtype);
        body.push(format!("mul.f32 %f_dr, %f_dr, {inv_ways_hex};"));
        for w in 0..ways {
            if spec.run_cols > 0 {
                body.push(format!("add.u32 %r_up_col, %r_unit, {w};"));
                body.push(format!("shl.b32 %r_up_col, %r_up_col, {log2_run};"));
                body.push("add.u32 %r_up_col, %r_up_col, %r_lane;".into());
                body.push(format!("mul.wide.u32 %rd_up_off, %r_up_col, {elem_bytes};"));
            } else {
                body.push(format!("mad.lo.u32 %r_st_col, %r_width, {w}, %r_col;"));
                body.push(format!("mul.wide.u32 %rd_up_off, %r_st_col, {elem_bytes};"));
            }
            body.push("add.u64 %rd_ptr, %rd_up_row, %rd_up_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_u", "%rd_ptr", spec.io_dtype);
            if spec.run_cols > 0 {
                body.push(format!("mad.lo.u32 %r_st_col, %r_width, {w}, %r_col;"));
                body.push(format!("mul.wide.u32 %rd_off, %r_st_col, {elem_bytes};"));
            } else {
                body.push("mov.u64 %rd_off, %rd_up_off;".into());
            }
            body.push("add.u64 %rd_ptr, %rd_st_row, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_s", "%rd_ptr", spec.io_dtype);
            emit_gate_act_f32(
                &mut body,
                "%f_u",
                "%f_g",
                Some("%f_sl"),
                GateActivation::Sigmoid,
                spec.accurate,
            );
            body.push("mul.f32 %f_du, %f_dr, %f_s; mul.f32 %f_du, %f_du, %f_sl;".into());
            body.push("add.u64 %rd_ptr, %rd_dup_row, %rd_up_off;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_du", spec.io_dtype);
            body.push("mul.f32 %f_ds, %f_dr, %f_g;".into());
            if spec.has_other {
                body.push("add.u64 %rd_ptr, %rd_oth_row, %rd_off;".into());
                emit_scalar_load_to_f32(&mut body, "%f_oth", "%rd_ptr", spec.io_dtype);
                body.push("add.f32 %f_ds, %f_ds, %f_oth;".into());
            }
            body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_off;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_ds", spec.io_dtype);
        }
    }
    body.push(format!("add.u32 %r_col, %r_col, {block}; bra L_col;"));

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_u", "%f_s", "%f_g", "%f_sl", "%f_p", "%f_acc", "%f_dr", "%f_du", "%f_ds",
                "%f_oth", "%f_sig_tmp", "%f_one_m_sig",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_width", "%r_row", "%r_col", "%r_unit", "%r_lane", "%r_up_col",
                "%r_st_col", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_up", "%rd_st", "%rd_out", "%rd_dr", "%rd_oth", "%rd_dup", "%rd_dst",
                "%rd_row_w", "%rd_row_ws", "%rd_up_row", "%rd_st_row", "%rd_out_row",
                "%rd_dr_row", "%rd_oth_row", "%rd_dup_row", "%rd_dst_row", "%rd_up_off",
                "%rd_off", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_sig_zero"]),
    ];

    finalize_planned_row_kernel(
        Emitter::GatedRead,
        facts,
        planned,
        kernel_name,
        None,
        reg_decls,
        body,
    )
}
