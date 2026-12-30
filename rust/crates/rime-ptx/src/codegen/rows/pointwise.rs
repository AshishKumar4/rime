//! Stage 4 Pointwise, SwiGLU (apart & zero-copy packed), LoopRes+/mHC stream norms & mixes,
//! register/SMEM-checkpointed Sinkhorn, and LoopRes+ MixedSources depth-read PTX emitters.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::Extent;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    CollapsedHookOut, CollapsedHooks, RowAbiTables, RowHookRole, check_param_budget,
    declare_collapsed_cotangent_outputs, declare_formed_sides_anchoring_cols, declare_sides,
    emit_load_output_ptrs, emit_load_side_ptrs, emit_program_at, emit_store_parted_output,
    emit_store_row_output, emit_store_rowsum_output, hooks_symbol_tag_with_epilogue,
    validate_collapsed_hooks,
};
use crate::codegen::rows::plan::{
    GateActivation, MhcCollapsedNormSpec, MhcStreamMixSpec, MixedSourcesKind, MixedSourcesSpec,
    RowLaunchPlan, RowSpecError, SinkhornPlan, SinkhornSpec, StreamMixKind, SwigluLayout,
    SwigluSpec, validate_mhc_collapsed_spec, validate_mhc_stream_mix_spec,
    validate_mixed_sources_spec, validate_sinkhorn_spec, validate_swiglu_spec,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, RESULTS, ReduceOp, emit_4elem_smem_load_to_f32,
    emit_4elem_smem_store_from_f32, emit_b32_global_store_from_f32, emit_block_reduce_f32,
    emit_gate_act_f32, emit_or_aligned_ptr, emit_results_store, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, emit_smem_scalar_load_to_f32,
    emit_smem_scalar_store_from_f32, emit_v2_global_load_to_f32,
    emit_v2_global_store_from_f32, emit_v4_global_load_to_f32, emit_v4_global_store_from_f32,
    emit_v4_smem_load_to_f32, emit_v4_smem_store_from_f32, emit_vec_global_load_matching,
    emit_vec_global_store_matching, finalize_planned_row_kernel,
    finalize_planned_row_kernel_turning, io_to_buffer_dtype, plain_row_abi, plan_row_kernel,
    results_per_store, row_legalize_dtype,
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

/// Emits `normal(val)`: `tiny <= |val| < inf` into `dst_pred` (overwrites `%f_t0`, `%p_lt_inf`, `%p_ge_tiny`).
fn emit_is_normal_f32(body: &mut Vec<String>, val: &str, dst_pred: &str) {
    body.push(format!("abs.f32 %f_t0, {val};"));
    body.push("setp.lt.f32 %p_lt_inf, %f_t0, 0f7f800000;".into());
    body.push("setp.ge.f32 %p_ge_tiny, %f_t0, 0f00800000;".into());
    body.push(format!("and.pred {dst_pred}, %p_lt_inf, %p_ge_tiny;"));
}

/// Emits `twice_scaled(dy, up, slope)` for accurate SwiGLU gate gradient (normal/keep/join rule
/// protecting both overflow and subnormal underflow while keeping the original order whenever
/// `dy * up` is normal or `dy == 0`).
fn emit_swiglu_dgate(
    body: &mut Vec<String>,
    dst: &str,
    dy: &str,
    up: &str,
    slope: &str,
    accurate: bool,
) {
    if accurate {
        // keep = normal(dy * up) | (dy == 0)
        body.push(format!("mul.f32 %f_t1, {dy}, {up};"));
        emit_is_normal_f32(body, "%f_t1", "%p_keep");
        body.push(format!("setp.eq.f32 %p_p0, {dy}, 0f00000000;"));
        body.push("or.pred %p_keep, %p_keep, %p_p0;".into());
        // once = dy * where(keep, up, slope); scales = up * slope
        body.push(format!("selp.f32 %f_t1, {up}, {slope}, %p_keep;"));
        body.push(format!("mul.f32 %f_au, {dy}, %f_t1;"));
        body.push(format!("mul.f32 %f_as, {up}, {slope};"));
        // join = !normal(once) & (dy != 0) & (normal(scales) | (up == 0))
        emit_is_normal_f32(body, "%f_au", "%p_once_norm");
        body.push("not.pred %p_join, %p_once_norm;".into());
        body.push("not.pred %p_nz, %p_p0;".into());
        emit_is_normal_f32(body, "%f_as", "%p_sc_norm");
        body.push(format!("setp.eq.f32 %p_f0, {up}, 0f00000000;"));
        body.push("or.pred %p_sc_norm, %p_sc_norm, %p_f0;".into());
        body.push("and.pred %p_join, %p_join, %p_nz;".into());
        body.push("and.pred %p_join, %p_join, %p_sc_norm;".into());
        // dst = where(join, dy, once) * where(join, scales, where(keep, slope, up))
        body.push(format!("selp.f32 %f_t0, {dy}, %f_au, %p_join;"));
        body.push(format!("selp.f32 %f_t1, {slope}, {up}, %p_keep;"));
        body.push("selp.f32 %f_t1, %f_as, %f_t1, %p_join;".into());
        body.push(format!("mul.f32 {dst}, %f_t0, %f_t1;"));
    } else {
        body.push(format!("mul.f32 %f_t0, {dy}, {up};"));
        body.push(format!("mul.f32 {dst}, %f_t0, {slope};"));
    }
}

/// Shared per-element SwiGLU forward/backward arithmetic used by both vector bulk and scalar tail.
fn emit_swiglu_elem(
    body: &mut Vec<String>,
    g_reg: &str,
    u_reg: &str,
    d_reg: Option<&str>,
    gate_dtype: ReductionIoDType,
    mixed: bool,
    accurate: bool,
) {
    if let Some(dy_reg) = d_reg {
        emit_gate_act_f32(body, g_reg, "%f_act", Some("%f_slope"), GateActivation::Silu, accurate);
        emit_swiglu_dgate(body, g_reg, dy_reg, u_reg, "%f_slope", accurate);
        if mixed {
            emit_round_to_io_f32(body, "%f_act", gate_dtype);
        }
        body.push(format!("mul.f32 {u_reg}, {dy_reg}, %f_act;"));
    } else {
        emit_gate_act_f32(body, g_reg, "%f_act", None, GateActivation::Silu, accurate);
        emit_round_to_io_f32(body, "%f_act", gate_dtype);
        body.push(format!("mul.f32 {g_reg}, %f_act, {u_reg};"));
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
    let mixed = spec.is_mixed();
    let gate_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let up_mask = dtype_bit(io_to_buffer_dtype(spec.up_dtype));
    let out_mask = dtype_bit(io_to_buffer_dtype(spec.out_dtype()));
    let same_as_gate = (!mixed).then_some(0);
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
                FormalBufferSpec { dtype_mask: gate_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: up_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: same_as_gate },
            ],
            vec![FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: same_as_gate }],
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
            vec![FormalBufferSpec { dtype_mask: gate_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(2), d_any, d_any, d_any], same_dtype_as_arg: None }],
            vec![FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, half_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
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
                FormalBufferSpec { dtype_mask: gate_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: up_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: same_as_gate },
                FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: same_as_gate },
            ],
            vec![
                FormalBufferSpec { dtype_mask: gate_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: up_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(1) },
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
                FormalBufferSpec { dtype_mask: gate_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(2), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, half_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
            ],
            vec![FormalBufferSpec { dtype_mask: gate_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: Some(0) }],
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

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: 0,
    });
    let legalize_dtype = row_legalize_dtype(spec.io_dtype, &[spec.up_dtype]);
    let planned = plan_row_kernel(
        spec.target_sm,
        legalize_dtype,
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

/// Emits the standard row-kernel exit epilogue (`L_exit:`, optional PDL launch-dependents, `ret;`).
fn emit_row_exit(body: &mut Vec<String>, uses_pdl: bool) {
    body.push("L_exit:".into());
    if uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
}

pub fn emit_swiglu_ptx_with_facts(
    spec: SwigluSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_swiglu_inner(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let packed = matches!(spec.layout, SwigluLayout::Packed);
    let gate_dtype = spec.io_dtype;
    let up_dtype = spec.up_dtype;
    let out_dtype = spec.out_dtype();
    let mixed = spec.is_mixed();
    let vlen = plan.vec_elems as usize;
    let stride = plan.threads_per_block;
    let vstep = stride * plan.vec_elems;
    let uses_4b = gate_dtype.element_bytes() == 4
        || up_dtype.element_bytes() == 4
        || out_dtype.element_bytes() == 4;
    let uses_2b = gate_dtype.element_bytes() == 2
        || up_dtype.element_bytes() == 2
        || out_dtype.element_bytes() == 2;
    let row_off = |dt: ReductionIoDType| {
        if dt.element_bytes() == 4 { "%rd_row_off4" } else { "%rd_row_off2" }
    };
    let col_off = |dt: ReductionIoDType| {
        if dt.element_bytes() == 4 { "%rd_coff4" } else { "%rd_coff2" }
    };

    let dtype_tag = if mixed {
        format!("{}_{}", gate_dtype.tag(), up_dtype.tag())
    } else {
        gate_dtype.tag().to_string()
    };
    let spec_key = format!(
        "rime_rows_swiglu_{}_{}_{}_t{stride}_{}{}_{}",
        if packed { "packed" } else { "apart" },
        if spec.backward { "bwd" } else { "fwd" },
        dtype_tag,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_swiglu_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            dtype_tag
        ),
        &spec_key,
    );

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 vectorized SwiGLU kernel (128-bit/64-bit bulk + non-power-of-2 tail)".into());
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
    if uses_4b {
        body.push("mul.lo.u64 %rd_row_off4, %rd_row_el, 4;".into());
    }
    if uses_2b {
        body.push("mul.lo.u64 %rd_row_off2, %rd_row_el, 2;".into());
    }
    if packed {
        let elem_bytes = gate_dtype.element_bytes();
        let ro = row_off(gate_dtype);
        body.push(format!("mul.wide.u32 %rd_col_bytes, %r_cols, {elem_bytes};"));
        body.push(format!("shl.b64 %rd_row2_off, {ro}, 1;"));
        body.push("add.u64 %rd_g_row, %rd_g, %rd_row2_off;".into());
        body.push("add.u64 %rd_u_row, %rd_g_row, %rd_col_bytes;".into());
        if spec.backward {
            body.push(format!("add.u64 %rd_dy_row, %rd_dy, {ro};"));
            body.push("add.u64 %rd_dg_row, %rd_dg, %rd_row2_off;".into());
            body.push("add.u64 %rd_du_row, %rd_dg_row, %rd_col_bytes;".into());
        } else {
            body.push(format!("add.u64 %rd_out_row, %rd_out, {ro};"));
        }
    } else {
        body.push(format!("add.u64 %rd_g_row, %rd_g, {};", row_off(gate_dtype)));
        body.push(format!("add.u64 %rd_u_row, %rd_u, {};", row_off(up_dtype)));
        if spec.backward {
            body.push(format!("add.u64 %rd_dy_row, %rd_dy, {};", row_off(out_dtype)));
            body.push(format!("add.u64 %rd_dg_row, %rd_dg, {};", row_off(gate_dtype)));
            body.push(format!("add.u64 %rd_du_row, %rd_du, {};", row_off(up_dtype)));
        } else {
            body.push(format!("add.u64 %rd_out_row, %rd_out, {};", row_off(out_dtype)));
        }
    }

    // Per-pointer vector alignment check (16 B for v4 accesses, 8 B for 4x16-bit v2 accesses).
    let mut ptrs16: Vec<&str> = Vec::new();
    let mut ptrs8: Vec<&str> = Vec::new();
    let mut push_ptr = |ptr: &'static str, dt: ReductionIoDType| {
        if vlen * dt.element_bytes() as usize == 16 {
            ptrs16.push(ptr);
        } else {
            ptrs8.push(ptr);
        }
    };
    push_ptr("%rd_g_row", gate_dtype);
    push_ptr("%rd_u_row", up_dtype);
    if spec.backward {
        push_ptr("%rd_dy_row", out_dtype);
        push_ptr("%rd_dg_row", gate_dtype);
        push_ptr("%rd_du_row", up_dtype);
    } else {
        push_ptr("%rd_out_row", out_dtype);
    }
    let emit_align_pred = |body: &mut Vec<String>, ptrs: &[&str], or_reg: &str, al_reg: &str, pred: &str, mask: u32| {
        body.push(format!("mov.b64 {or_reg}, {};", ptrs[0]));
        for &p in &ptrs[1..] {
            body.push(format!("or.b64 {or_reg}, {or_reg}, {p};"));
        }
        body.push(format!("cvt.u32.u64 {al_reg}, {or_reg}; and.b32 {al_reg}, {al_reg}, {mask};"));
        body.push(format!("setp.eq.u32 {pred}, {al_reg}, 0;"));
    };
    emit_align_pred(&mut body, &ptrs16, "%rd_or", "%r_align", "%p_vec", 15);
    if !ptrs8.is_empty() {
        emit_align_pred(&mut body, &ptrs8, "%rd_or8", "%r_align8", "%p_vec8", 7);
        body.push("and.pred %p_vec, %p_vec, %p_vec8;".into());
    }
    let vcol_mask = !(plan.vec_elems - 1);
    body.push(format!("and.b32 %r_vcol, %r_cols, {vcol_mask:#x};"));
    body.push("selp.u32 %r_vcol, %r_vcol, 0, %p_vec;".into());

    let emit_vec_load = |body: &mut Vec<String>, dsts: &[&str], row_ptr: &str, dt: ReductionIoDType| {
        body.push(format!("add.u64 %rd_ptr, {row_ptr}, {};", col_off(dt)));
        if dsts.len() == 4 && dt.element_bytes() == 2 {
            emit_v2_global_load_to_f32(body, dsts, "%rd_ptr", dt);
        } else {
            emit_v4_global_load_to_f32(body, dsts, "%rd_ptr", dt);
        }
    };
    let emit_vec_store = |body: &mut Vec<String>, row_ptr: &str, srcs: &[&str], dt: ReductionIoDType| {
        body.push(format!("add.u64 %rd_ptr, {row_ptr}, {};", col_off(dt)));
        if srcs.len() == 4 && dt.element_bytes() == 2 {
            emit_v2_global_store_from_f32(body, "%rd_ptr", srcs, dt);
        } else {
            emit_v4_global_store_from_f32(body, "%rd_ptr", srcs, dt);
        }
    };

    // Vectorized bulk loop (`vlen = 8` for same-dtype 16-bit, `vlen = 4` for F32 / mixed),
    // using 64-bit column counters so near-u32::MAX rows cannot wrap on start or stride.
    let vshift = if vlen == 8 { 3 } else { 2 };
    body.push("cvt.u64.u32 %rd_cols, %r_cols; cvt.u64.u32 %rd_vcol, %r_vcol; cvt.u64.u32 %rd_tid, %r_tid;".into());
    body.push(format!("shl.b64 %rd_col, %rd_tid, {vshift};"));
    body.push("L_vec:".into());
    body.push("setp.ge.u64 %p_done, %rd_col, %rd_vcol; @%p_done bra L_vec_end;".into());
    if uses_4b {
        body.push("shl.b64 %rd_coff4, %rd_col, 2;".into());
    }
    if uses_2b {
        body.push("shl.b64 %rd_coff2, %rd_col, 1;".into());
    }
    emit_vec_load(&mut body, &G_REGS[..vlen], "%rd_g_row", gate_dtype);
    emit_vec_load(&mut body, &U_REGS[..vlen], "%rd_u_row", up_dtype);
    if spec.backward {
        emit_vec_load(&mut body, &D_REGS[..vlen], "%rd_dy_row", out_dtype);
        for i in 0..vlen {
            emit_swiglu_elem(&mut body, G_REGS[i], U_REGS[i], Some(D_REGS[i]), gate_dtype, mixed, spec.accurate);
        }
        emit_vec_store(&mut body, "%rd_dg_row", &G_REGS[..vlen], gate_dtype);
        emit_vec_store(&mut body, "%rd_du_row", &U_REGS[..vlen], up_dtype);
    } else {
        for i in 0..vlen {
            emit_swiglu_elem(&mut body, G_REGS[i], U_REGS[i], None, gate_dtype, mixed, spec.accurate);
        }
        emit_vec_store(&mut body, "%rd_out_row", &G_REGS[..vlen], out_dtype);
    }
    body.push(format!("add.u64 %rd_col, %rd_col, {vstep};"));
    body.push("bra L_vec;".into());
    body.push("L_vec_end:".into());

    // Scalar tail loop for arbitrary non-power-of-2 widths (64-bit counter prevents wrap).
    body.push("add.u64 %rd_col, %rd_vcol, %rd_tid;".into());
    body.push("L_tail:".into());
    body.push("setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra L_exit;".into());
    if uses_4b {
        body.push("shl.b64 %rd_coff4, %rd_col, 2;".into());
    }
    if uses_2b {
        body.push("shl.b64 %rd_coff2, %rd_col, 1;".into());
    }
    body.push(format!("add.u64 %rd_ptr, %rd_g_row, {};", col_off(gate_dtype)));
    emit_scalar_load_to_f32(&mut body, "%f_g0", "%rd_ptr", gate_dtype);
    body.push(format!("add.u64 %rd_ptr, %rd_u_row, {};", col_off(up_dtype)));
    emit_scalar_load_to_f32(&mut body, "%f_u0", "%rd_ptr", up_dtype);
    if spec.backward {
        body.push(format!("add.u64 %rd_ptr, %rd_dy_row, {};", col_off(out_dtype)));
        emit_scalar_load_to_f32(&mut body, "%f_d0", "%rd_ptr", out_dtype);
        emit_swiglu_elem(&mut body, "%f_g0", "%f_u0", Some("%f_d0"), gate_dtype, mixed, spec.accurate);
        body.push(format!("add.u64 %rd_ptr, %rd_dg_row, {};", col_off(gate_dtype)));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_g0", gate_dtype);
        body.push(format!("add.u64 %rd_ptr, %rd_du_row, {};", col_off(up_dtype)));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_u0", up_dtype);
    } else {
        emit_swiglu_elem(&mut body, "%f_g0", "%f_u0", None, gate_dtype, mixed, spec.accurate);
        body.push(format!("add.u64 %rd_ptr, %rd_out_row, {};", col_off(out_dtype)));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_g0", out_dtype);
    }
    body.push(format!("add.u64 %rd_col, %rd_col, {stride};"));
    body.push("bra L_tail;".into());

    emit_row_exit(&mut body, spec.uses_pdl);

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
            &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_vcol", "%r_align", "%r_align8", "%r_cvt"],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_g", "%rd_u", "%rd_dy", "%rd_out", "%rd_dg", "%rd_du", "%rd_row_el",
                "%rd_row_off4", "%rd_row_off2", "%rd_row2_off", "%rd_col_bytes", "%rd_g_row",
                "%rd_u_row", "%rd_dy_row", "%rd_out_row", "%rd_dg_row", "%rd_du_row", "%rd_or",
                "%rd_or8", "%rd_cols", "%rd_vcol", "%rd_tid", "%rd_col", "%rd_coff4", "%rd_coff2",
                "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_vec", "%p_vec8", "%p_sig_zero", "%p_lt_inf",
                "%p_ge_tiny", "%p_keep", "%p_p0", "%p_once_norm", "%p_sc_norm", "%p_f0",
                "%p_nz", "%p_join",
            ],
        ),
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

/// Mixed-dtype and norm-order options extending [`MhcCollapsedNormSpec`] without changing its
/// Aeneas-extracted hardware plan struct (`out_dtype` for `y`/`dy`, `weight_dtype` for `w`,
/// `weight_first`, and `inverse_rounded`, matching [`super::norm::RowNormOperands`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MhcCollapsedOptions {
    /// Forward `y` / backward `dy` storage dtype (`None` defaults to `spec.io_dtype`).
    pub out_dtype: Option<ReductionIoDType>,
    /// Norm weight `w` storage dtype (`None` defaults to `spec.io_dtype`).
    pub weight_dtype: Option<ReductionIoDType>,
    /// Multiply `read * w` before `* inv` when `!after_cast`.
    pub weight_first: bool,
    /// Round `inv` (and backward direct/correction terms) to `out_dtype`.
    pub inverse_rounded: bool,
}

impl MhcCollapsedOptions {
    pub const fn out_dtype(self, spec: MhcCollapsedNormSpec) -> ReductionIoDType {
        match self.out_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }

    pub const fn weight_dtype(self, spec: MhcCollapsedNormSpec) -> ReductionIoDType {
        match self.weight_dtype {
            Some(dt) => dt,
            None => spec.io_dtype,
        }
    }
}

/// Shared layout decision: elements processed per thread per vector step in `MhcCollapsedNorm`.
pub(crate) const fn mhc_collapsed_vec_elems(spec: MhcCollapsedNormSpec) -> u32 {
    if spec.backward {
        if spec.streams > 8 {
            1
        } else if spec.streams > 4 {
            4
        } else {
            16 / spec.io_dtype.element_bytes()
        }
    } else {
        16 / spec.io_dtype.element_bytes()
    }
}

/// Shared layout decision: elements processed per thread per vector step in `MhcStreamMix`.
pub(crate) const fn mhc_stream_mix_vec_elems(spec: MhcStreamMixSpec) -> u32 {
    if spec.streams <= 4 {
        16 / spec.io_dtype.element_bytes()
    } else if spec.streams <= 8 {
        4
    } else {
        1
    }
}

/// Single source of truth for `MhcCollapsedNorm` pre-epilogue value (`y_pre`) shared across
/// forward/backward vector and scalar paths so `weight_first` rounding agrees bit-for-bit.
fn emit_mhc_preact_f32(
    body: &mut Vec<String>,
    dst: &str,
    read_reg: &str,
    w_reg: Option<&str>,
    opts: MhcCollapsedOptions,
    spec: MhcCollapsedNormSpec,
    has_epilogue: bool,
) {
    let out_dtype = opts.out_dtype(spec);
    if let Some(wr) = w_reg {
        if opts.weight_first && !spec.after_cast {
            body.push(format!("mul.f32 {dst}, {read_reg}, {wr};"));
            body.push(format!("mul.f32 {dst}, {dst}, %f_mult;"));
        } else {
            body.push(format!("mul.f32 {dst}, {read_reg}, %f_mult;"));
            if spec.after_cast {
                emit_round_to_io_f32(body, dst, out_dtype);
            }
            body.push(format!("mul.f32 {dst}, {dst}, {wr};"));
        }
    } else {
        body.push(format!("mul.f32 {dst}, {read_reg}, %f_mult;"));
        if spec.after_cast && !has_epilogue {
            emit_round_to_io_f32(body, dst, out_dtype);
        }
    }
}

fn plan_mhc_collapsed_norm_inner(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, u32, u32, u32, PlannedRowKernel), RowSpecError> {
    let mut plan = validate_mhc_collapsed_spec(spec, facts)?;
    let s_cnt = spec.streams;
    validate_collapsed_hooks(hooks, s_cnt, spec.backward, facts)?;
    let s_u16 = u16::try_from(s_cnt).map_err(|_| RowSpecError::InvalidStreamCount)?;
    let has_bwd_hooks = spec.backward && (hooks.formed.is_some() || hooks.cotangent.is_some());
    if has_bwd_hooks {
        let num_rowsums = hooks.cotangent.map_or(0u32, |(_, outs)| {
            outs.iter()
                .filter(|o| matches!(o, CollapsedHookOut::RowSums(_)))
                .count() as u32
        });
        let extra_regs = (2u32 + num_rowsums)
            .checked_mul(s_cnt)
            .and_then(|v| v.checked_add(48))
            .ok_or(RowSpecError::InvalidStreamCount)?;
        if extra_regs > facts.thread_registers {
            return Err(RowSpecError::InvalidStreamCount);
        }
        // Vectorized backward (`S <= 8`) with `formed`/`cotangent` hooks holds `S` stream vectors +
        // hook/reduction live state; derive auto-thread cap and `min_cta_per_sm` directly from
        // `facts.block_registers` so `sm_80..sm_120a` stay zero-spill (e.g. `256t` 4-stream needs
        // `min_cta_per_sm = 1` for a 255-reg budget instead of `2` CTAs -> 128-reg spill on sm_80).
        let vec_bwd_regs = if s_cnt <= 8 {
            96u32.saturating_add(s_cnt.saturating_mul(24)).min(facts.thread_registers)
        } else {
            extra_regs
        };
        if spec.threads_per_block == 0
            && facts.block_registers / plan.threads_per_block.max(1) < vec_bwd_regs
        {
            let max_threads = ((facts.block_registers / vec_bwd_regs.max(1)) / 32 * 32).max(32);
            plan = validate_mhc_collapsed_spec(
                MhcCollapsedNormSpec { threads_per_block: max_threads, ..spec },
                facts,
            )?;
        }
        if plan.min_cta_per_sm > 1
            && facts.block_registers / plan.threads_per_block.saturating_mul(2).max(1) < vec_bwd_regs
        {
            plan.min_cta_per_sm = 1;
        }
    }

    let out_dtype = opts.out_dtype(spec);
    let weight_dtype = opts.weight_dtype(spec);
    let pre_smem_off = plan.reduce_scratch_bytes;
    let pre_smem_bytes = align_up(s_cnt * 4, 128);
    let stage_off = pre_smem_off + pre_smem_bytes;
    let stage_cap = plan.stage_smem_bytes.saturating_sub(pre_smem_bytes);
    let final_smem = plan.total_smem_bytes;

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let out_mask = dtype_bit(io_to_buffer_dtype(out_dtype));
    let weight_mask = dtype_bit(io_to_buffer_dtype(weight_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;

    let mut params = Vec::new();
    let mut arg_specs = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    let mut ret_specs = Vec::new();

    let (rows_ext, cols_ext, io_anchor_arg): (Extent, Extent, Option<u8>) = if let Some(formed) = hooks.formed {
        params.push(PtxParam { name: "p_pre".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        let r_ext = Extent::of(0, 0);
        if spec.backward {
            params.push(PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(1));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: out_mask,
                rank: Some(2),
                dims: [r_ext.whole(), d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            let anchor = (out_dtype == spec.io_dtype).then_some(1);
            (r_ext, Extent::of(1, 1), anchor)
        } else if spec.has_weight {
            params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(1));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: weight_mask,
                rank: Some(1),
                dims: [d_any, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            let anchor = (weight_dtype == spec.io_dtype).then_some(1);
            (r_ext, Extent::of(1, 0), anchor)
        } else {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            let c_ext = declare_formed_sides_anchoring_cols(
                &mut tables,
                formed,
                r_ext,
            )?;
            (r_ext, c_ext, None)
        }
    } else {
        params.push(PtxParam { name: "p_streams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        params.push(PtxParam { name: "p_pre".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(1));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        (Extent::of(0, 0), Extent { arg: 0, dim: 1, div: s_u16 }, Some(0))
    };

    let eq_r = rows_ext.whole();
    let eq_c = cols_ext.whole();
    let eq_sd = cols_ext.parts(s_u16).ok_or(RowSpecError::InvalidStreamCount)?;
    let out_same = (out_dtype == spec.io_dtype).then_some(io_anchor_arg).flatten();
    let w_same = (weight_dtype == spec.io_dtype).then_some(io_anchor_arg).flatten();

    if spec.backward {
        if hooks.formed.is_none() {
            params.push(PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: out_same });
        }
        params.push(PtxParam { name: "p_msq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });

        if spec.has_weight {
            params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: weight_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: w_same });
        }
        if spec.has_read_cotangent {
            params.push(PtxParam { name: "p_dread".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: io_anchor_arg });
        }
    } else if spec.has_weight && hooks.formed.is_none() {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: weight_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: w_same });
    }

    // Declare formed-input side operands if not already declared as the forward column anchor.
    if let Some(fp) = hooks.formed
        && (spec.backward || spec.has_weight)
    {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, fp, RowHookRole::Formed, rows_ext, cols_ext)?;
    }
    if let Some((cot_prog, _)) = hooks.cotangent {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, cot_prog, RowHookRole::Cotangent, rows_ext, cols_ext)?;
    }
    if let Some(ep) = hooks.epilogue {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, ep, RowHookRole::Epilogue, rows_ext, cols_ext)?;
    }

    let mut dw_ret_idx: Option<u8> = None;
    if spec.backward {
        if hooks.cotangent.is_none() {
            params.push(PtxParam { name: "p_dstreams".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: io_anchor_arg });
        }
        params.push(PtxParam { name: "p_dpre".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None });

        if spec.has_weight {
            let idx = ret_specs.len() as u8;
            dw_ret_idx = Some(idx);
            params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(idx));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [d_any, eq_c, d_any, d_any, d_any], same_dtype_as_arg: None });
        }
        if let Some((_, outs)) = hooks.cotangent {
            let mut tables = RowAbiTables {
                params: &mut params,
                param_roles: &mut param_roles,
                scalar_rules: &mut scalar_rules,
                arg_specs: &mut arg_specs,
                ret_specs: &mut ret_specs,
            };
            declare_collapsed_cotangent_outputs(&mut tables, outs, s_cnt, rows_ext, cols_ext)?;
        }
        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim },
            if cols_ext.div == 1 {
                ScalarParamRule::EqArgDim { arg: cols_ext.arg, dim: cols_ext.dim }
            } else {
                ScalarParamRule::EqArgDiv { arg: cols_ext.arg, dim: cols_ext.dim, div: u32::from(cols_ext.div) }
            },
        ]);
    } else {
        params.push(PtxParam { name: "p_y".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: out_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: out_same });

        params.push(PtxParam { name: "p_read".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, d_any], same_dtype_as_arg: io_anchor_arg });

        params.push(PtxParam { name: "p_msq".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(2));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });

        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32, FormalParamRole::ScalarF32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim },
            if cols_ext.div == 1 {
                ScalarParamRule::EqArgDim { arg: cols_ext.arg, dim: cols_ext.dim }
            } else {
                ScalarParamRule::EqArgDiv { arg: cols_ext.arg, dim: cols_ext.dim, div: u32::from(cols_ext.div) }
            },
            ScalarParamRule::Any,
        ]);
    }
    check_param_budget(params.len())?;

    let grid0 = match dw_ret_idx {
        Some(ret_idx) => GridDimRule::EqRetDim { ret: ret_idx, dim: 0 },
        None => GridDimRule::EqArgDim { arg: rows_ext.arg, dim: rows_ext.dim },
    };
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [grid0, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: final_smem,
    });
    let legalize_dtype = row_legalize_dtype(
        spec.io_dtype,
        &[out_dtype, if spec.has_weight { weight_dtype } else { spec.io_dtype }],
    );
    let planned = plan_row_kernel(
        spec.target_sm,
        legalize_dtype,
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
    plan_mhc_collapsed_norm_with_options(spec, MhcCollapsedOptions::default(), CollapsedHooks::default(), facts)
}

/// Plans a Stage 4 collapsed-stream RMSNorm kernel with optional `formed` prologue and/or
/// `cotangent` consumer hook without emitting PTX or auditing.
pub fn plan_mhc_collapsed_norm_hooked(
    spec: MhcCollapsedNormSpec,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_collapsed_norm_with_options(spec, MhcCollapsedOptions::default(), hooks, facts)
}

/// Plans a Stage 4 collapsed-stream RMSNorm kernel with mixed dtypes, norm-order flags, and hooks.
pub fn plan_mhc_collapsed_norm_with_options(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_collapsed_norm_inner(spec, opts, hooks, facts).map(|(_, _, _, _, planned)| planned)
}

pub fn emit_mhc_collapsed_norm_ptx_with_facts(
    spec: MhcCollapsedNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mhc_collapsed_norm_ptx_with_options(spec, MhcCollapsedOptions::default(), CollapsedHooks::default(), facts)
}

/// Emits a certified Stage 4 collapsed-stream RMSNorm kernel with optional `formed` input prologue
/// (`lanes == 0`, `outputs == streams`, omitting `p_streams`) and/or backward `cotangent` consumer
/// hook (`lanes == streams`, omitting `p_dstreams` and writing declared `Row`/`Parted`/`RowSums`
/// outputs).
pub fn emit_mhc_collapsed_norm_ptx_hooked(
    spec: MhcCollapsedNormSpec,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mhc_collapsed_norm_ptx_with_options(spec, MhcCollapsedOptions::default(), hooks, facts)
}

/// Emits a certified Stage 4 collapsed-stream RMSNorm kernel with mixed `out_dtype`/`weight_dtype`,
/// `weight_first`/`inverse_rounded`, and optional `formed`/`cotangent`/`epilogue` hooks.
pub fn emit_mhc_collapsed_norm_ptx_with_options(
    spec: MhcCollapsedNormSpec,
    opts: MhcCollapsedOptions,
    hooks: CollapsedHooks<'_>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, pre_smem_off, stage_off, stage_cap, planned) =
        plan_mhc_collapsed_norm_inner(spec, opts, hooks, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let out_dtype = opts.out_dtype(spec);
    let weight_dtype = opts.weight_dtype(spec);
    let elem_bytes = spec.io_dtype.element_bytes();
    let out_bytes = out_dtype.element_bytes();
    let w_bytes = weight_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let s_cnt = spec.streams;
    let cot_outs_slice = hooks.cotangent.map_or(&[][..], |(_, outs)| outs);
    let hook_tag = hooks_symbol_tag_with_epilogue(
        hooks.formed,
        hooks.cotangent.map(|(p, _)| p),
        hooks.epilogue,
        cot_outs_slice,
    );
    let mut opt_tag = String::new();
    if out_dtype != spec.io_dtype {
        opt_tag.push_str("_oy_");
        opt_tag.push_str(out_dtype.tag());
    }
    if spec.has_weight && weight_dtype != spec.io_dtype {
        opt_tag.push_str("_ow_");
        opt_tag.push_str(weight_dtype.tag());
    }
    if opts.inverse_rounded {
        opt_tag.push_str("_ir1");
    }
    if opts.weight_first {
        opt_tag.push_str("_wf1");
    }

    let spec_key = format!(
        "rime_rows_mhc_collapsed_{}_{}_s{}_w{}_off{}_ac{}_dr{}_t{}_{}{}{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        s_cnt,
        u8::from(spec.has_weight),
        u8::from(spec.weight_offset),
        u8::from(spec.after_cast),
        u8::from(spec.backward && spec.has_read_cotangent),
        stride,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        opt_tag,
        hook_tag,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_mhc_collapsed_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 LoopRes+/mHC collapsed-stream RMSNorm".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if hooks.formed.is_none() {
        body.push("ld.param.u64 %rd_st, [p_streams]; cvta.to.global.u64 %rd_st, %rd_st;".into());
    }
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
        if hooks.cotangent.is_none() {
            body.push("ld.param.u64 %rd_dst, [p_dstreams]; cvta.to.global.u64 %rd_dst, %rd_dst;".into());
        }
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
    if let Some(fp) = hooks.formed {
        emit_load_side_ptrs(&mut body, fp.sides().len(), RowHookRole::Formed);
    }
    if let Some((cot_prog, outs)) = hooks.cotangent {
        emit_load_side_ptrs(&mut body, cot_prog.sides().len(), RowHookRole::Cotangent);
        emit_load_output_ptrs(&mut body, outs.len());
    }
    if let Some(ep) = hooks.epilogue {
        emit_load_side_ptrs(&mut body, ep.sides().len(), RowHookRole::Epilogue);
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_pre_base, %r_smem_base, {pre_smem_off};"));
    body.push(format!("add.u32 %r_stage_base, %r_smem_base, {stage_off};"));
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));

    let emit_collapse_col = |body: &mut Vec<String>, tag: &str, save_streams: bool| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("mov.f32 %f_val, 0f00000000;".into());
        if let Some(fp) = hooks.formed {
            let formed_regs = emit_program_at(
                body,
                fp,
                RowHookRole::Formed,
                &[],
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            for (s, (s_reg, out_spec)) in formed_regs.iter().zip(fp.outputs()).enumerate() {
                crate::codegen::hooks::emit::emit_round(body, out_spec.dtype, s_reg, "%f_sv");
                if save_streams {
                    body.push(format!("mov.f32 %f_hsv{s}, %f_sv;"));
                }
                body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
                body.push("fma.rn.f32 %f_val, %f_ps, %f_sv, %f_val;".into());
            }
        } else if save_streams {
            for s in 0..s_cnt {
                body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
                if s == 0 {
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_bytes, {s};"));
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                }
                emit_scalar_load_to_f32(body, "%f_sv", "%rd_ptr", spec.io_dtype);
                body.push(format!("mov.f32 %f_hsv{s}, %f_sv;"));
                body.push("fma.rn.f32 %f_val, %f_ps, %f_sv, %f_val;".into());
            }
        } else {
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
        }
        emit_round_to_io_f32(body, "%f_val", spec.io_dtype);
    };

    let vlen = (16 / elem_bytes) as usize;
    let col_shift = if elem_bytes == 4 { 2u32 } else { 1u32 };
    let vstride_bytes = stride * 16;
    let x_vec = ["%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7"];
    let t_vec = ["%f_t0", "%f_t1", "%f_t2", "%f_t3", "%f_t4", "%f_t5", "%f_t6", "%f_t7"];
    let dy_vec = ["%f_dy0", "%f_dy1", "%f_dy2", "%f_dy3", "%f_dy4", "%f_dy5", "%f_dy6", "%f_dy7"];
    let w_vec = ["%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7"];
    let dw_vec = ["%f_dw0", "%f_dw1", "%f_dw2", "%f_dw3", "%f_dw4", "%f_dw5", "%f_dw6", "%f_dw7"];
    let vlen_bwd = mhc_collapsed_vec_elems(spec) as usize;
    let vec_bwd_fast = spec.backward && vlen_bwd > 1;
    let vec_align = |elems: usize, bytes: u32| ((elems as u32) * bytes).min(16);
    let emit_vec_formed_collapse =
        |body: &mut Vec<String>, fp: &crate::codegen::hooks::Program, dst_x: &[&str], save_streams: bool| {
            body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
            for (i, &xr) in dst_x.iter().enumerate() {
                if i > 0 {
                    body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                }
                let formed_regs = emit_program_at(
                    body,
                    fp,
                    RowHookRole::Formed,
                    &[],
                    "%r_row",
                    "%r_hcol",
                    "%r_rows",
                    "%r_cols",
                    spec.accurate,
                );
                for (s, (s_reg, out_spec)) in formed_regs.iter().zip(fp.outputs()).enumerate() {
                    let dst_reg = if save_streams { format!("%f_sv{s}_{i}") } else { "%f_sv".to_owned() };
                    crate::codegen::hooks::emit::emit_round(body, out_spec.dtype, s_reg, &dst_reg);
                    body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                    body.push("ld.shared.f32 %f_ps, [%r_saddr];".into());
                    body.push(format!("fma.rn.f32 {xr}, %f_ps, {dst_reg}, {xr};"));
                }
            }
        };

    if !spec.backward {
        body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        if stage_cap > 0 {
            let max_staged_cols = stage_cap / elem_bytes;
            body.push(format!("setp.le.u32 %p_smem, %r_cols, {max_staged_cols};"));
        } else {
            body.push("setp.lt.u32 %p_smem, %r_cols, 0;".into());
        }
        // Collaboratively cache row's pre[row, 0..S] in SMEM (works for any S within SMEM budget).
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_pre, %rd_tmp;", s_cnt * 4));
        body.push("mov.u32 %r_s, %r_tid;".into());
        body.push(format!("L_pre_lp: setp.ge.u32 %p_inw, %r_s, {s_cnt}; @%p_inw bra L_pre_done;"));
        body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
        body.push("ld.global.f32 %f_ps, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_ps;".into());
        body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_pre_lp;"));
        body.push("L_pre_done: bar.sync 0;".into());

        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_out_row_off, %rd_row_el, {out_bytes};"));
        if hooks.formed.is_none() {
            body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
            body.push("add.u64 %rd_st_row, %rd_st, %rd_st_off;".into());
        }
        body.push("add.u64 %rd_y_row, %rd_y, %rd_out_row_off;".into());
        body.push("add.u64 %rd_read_row, %rd_read, %rd_row_off;".into());

        // Check per-pointer vector access alignment (`(vlen * op_bytes).min(16)` per
        // `emit_vec_global_{load,store}_matching`), including `%rd_d_bytes` even with `formed`
        // so raw, `formed`, and mixed-width epilogue variants share identical reduction grouping.
        body.push("or.b64 %rd_or_ptrs, %rd_read_row, %rd_d_bytes;".into());
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_y_row", vec_align(vlen, out_bytes));
        if hooks.formed.is_none() {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_st_row", vec_align(vlen, elem_bytes));
        }
        if spec.has_weight {
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_w", vec_align(vlen, w_bytes));
        }
        body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
        body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
        body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {elem_bytes};"));
        body.push("and.b32 %r_vbytes, %r_row_bytes, 0xfffffff0;".into());
        body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
        body.push(format!("shr.u32 %r_vcol, %r_vbytes, {col_shift};"));

        // Pass 1: collapse streams -> write read, stage in SMEM, accumulate sumsq.
        // Vectorized `vlen` bulk loop runs for BOTH raw `streams` and `formed=` prologues.
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_cf_p1_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cf_p1_ve;".into());
        body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
        for &xr in &x_vec[..vlen] {
            body.push(format!("mov.f32 {xr}, 0f00000000;"));
        }
        if let Some(fp) = hooks.formed {
            emit_vec_formed_collapse(&mut body, fp, &x_vec[..vlen], false);
        } else if s_cnt <= 8 {
            for s in 0..s_cnt {
                body.push(format!("add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps, [%r_saddr];", s * 4));
                if s == 0 {
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_coff;".into());
                } else {
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_bytes, {s};"));
                    body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                }
                emit_v4_global_load_to_f32(&mut body, &t_vec[..vlen], "%rd_ptr", spec.io_dtype);
                for i in 0..vlen {
                    body.push(format!("fma.rn.f32 {}, %f_ps, {}, {};", x_vec[i], t_vec[i], x_vec[i]));
                }
            }
        } else {
            body.push("mov.u32 %r_s, 0;".into());
            body.push("L_cf1v_s:".into());
            body.push(format!("setp.ge.u32 %p_sdone, %r_s, {s_cnt}; @%p_sdone bra L_cf1v_se;"));
            body.push("shl.b32 %r_saddr, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_saddr; ld.shared.f32 %f_ps, [%r_saddr];".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_st_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_v4_global_load_to_f32(&mut body, &t_vec[..vlen], "%rd_ptr", spec.io_dtype);
            for i in 0..vlen {
                body.push(format!("fma.rn.f32 {}, %f_ps, {}, {};", x_vec[i], t_vec[i], x_vec[i]));
            }
            body.push("add.u32 %r_s, %r_s, 1; bra L_cf1v_s; L_cf1v_se:".into());
        }
        for &xr in &x_vec[..vlen] {
            emit_round_to_io_f32(&mut body, xr, spec.io_dtype);
        }
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr", &x_vec[..vlen], spec.io_dtype);
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf1v_nos;".into());
            body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
            emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &x_vec[..vlen], spec.io_dtype);
            body.push("L_cf1v_nos:".into());
        }
        for &xr in &x_vec[..vlen] {
            body.push(format!("fma.rn.f32 %f_acc0, {xr}, {xr}, %f_acc0;"));
        }
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_cf_p1_vec; L_cf_p1_ve:"));
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        body.push("L_cf_p1: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cf_p1e;".into());
        emit_collapse_col(&mut body, "cf1", false);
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
        body.push("mov.f32 %f_mult, %f_inv;".into());
        if opts.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_mult", out_dtype);
        }
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cf_p2s;".into());
        body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_msq, %rd_ptr;".into());
        body.push("st.global.f32 [%rd_ptr], %f_msq;".into());
        body.push("L_cf_p2s:".into());
        // Pass 2 vectorized bulk (all dtype pairs and optional epilogue hook).
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_cf_p2_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cf_p2_ve;".into());
        body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_cf2v_g;".into());
            body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
            emit_v4_smem_load_to_f32(&mut body, &x_vec[..vlen], "%r_saddr", spec.io_dtype);
            body.push("bra L_cf2v_l; L_cf2v_g:".into());
        }
        body.push("add.u64 %rd_ptr, %rd_read_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(&mut body, &x_vec[..vlen], "%rd_ptr", spec.io_dtype);
        if stage_cap > 0 {
            body.push("L_cf2v_l:".into());
        }
        if spec.has_weight {
            emit_vec_global_load_matching(
                &mut body,
                &w_vec[..vlen],
                "%rd_w",
                "%rd_coff",
                "%rd_ptr",
                spec.io_dtype,
                weight_dtype,
            );
            for i in 0..vlen {
                if spec.weight_offset {
                    body.push(format!("add.f32 {}, {}, 0f3f800000;", w_vec[i], w_vec[i]));
                    emit_round_to_io_f32(&mut body, w_vec[i], weight_dtype);
                }
                emit_mhc_preact_f32(
                    &mut body,
                    x_vec[i],
                    x_vec[i],
                    Some(w_vec[i]),
                    opts,
                    spec,
                    hooks.epilogue.is_some(),
                );
            }
        } else {
            for &xr in &x_vec[..vlen] {
                emit_mhc_preact_f32(
                    &mut body,
                    xr,
                    xr,
                    None,
                    opts,
                    spec,
                    hooks.epilogue.is_some(),
                );
            }
        }
        if let Some(ep) = hooks.epilogue {
            body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
            for (i, &xr) in x_vec[..vlen].iter().enumerate() {
                if i > 0 {
                    body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                }
                let outs = emit_program_at(
                    &mut body,
                    ep,
                    RowHookRole::Epilogue,
                    &[xr],
                    "%r_row",
                    "%r_hcol",
                    "%r_rows",
                    "%r_cols",
                    spec.accurate,
                );
                if let Some(out_reg) = outs.first() {
                    body.push(format!("mov.f32 {xr}, {out_reg};"));
                }
            }
        }
        emit_vec_global_store_matching(
            &mut body,
            "%rd_y_row",
            "%rd_coff",
            "%rd_optr",
            &x_vec[..vlen],
            spec.io_dtype,
            out_dtype,
        );
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes}; bra L_cf_p2_vec; L_cf_p2_ve:"));
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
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
        if spec.has_weight {
            if w_bytes == elem_bytes {
                body.push("add.u64 %rd_ptr, %rd_w, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {w_bytes}; add.u64 %rd_ptr, %rd_w, %rd_tmp;"));
            }
            emit_scalar_load_to_f32(&mut body, "%f_w", "%rd_ptr", weight_dtype);
            if spec.weight_offset {
                body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                emit_round_to_io_f32(&mut body, "%f_w", weight_dtype);
            }
            emit_mhc_preact_f32(
                &mut body,
                "%f_val",
                "%f_val",
                Some("%f_w"),
                opts,
                spec,
                hooks.epilogue.is_some(),
            );
        } else {
            emit_mhc_preact_f32(
                &mut body,
                "%f_val",
                "%f_val",
                None,
                opts,
                spec,
                hooks.epilogue.is_some(),
            );
        }
        if let Some(ep) = hooks.epilogue {
            let outs = emit_program_at(
                &mut body,
                ep,
                RowHookRole::Epilogue,
                &["%f_val"],
                "%r_row",
                "%r_col",
                "%r_rows",
                "%r_cols",
                spec.accurate,
            );
            if let Some(out_reg) = outs.first() {
                body.push(format!("mov.f32 %f_val, {out_reg};"));
            }
        }
        if out_bytes == elem_bytes {
            body.push("add.u64 %rd_ptr, %rd_y_row, %rd_coff;".into());
        } else {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {out_bytes}; add.u64 %rd_ptr, %rd_y_row, %rd_tmp;"));
        }
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_val", out_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cf_p2;"));
    } else {
        // Shared backward per-column term computation (Pass 1, hooked Pass 2, and unhooked Pass 2):
        // expects `%f_val` = collapsed read, `%rd_coff = %r_col * elem_bytes`, `%f_mult`.
        // Leaves `%f_dy` (post-epilogue), `%f_xhat` (post-after_cast), `%f_w`, and `%f_m = %f_dy * %f_w`.
        let emit_mhc_epilogue_deriv =
            |body: &mut Vec<String>, advance_col: bool, col_reg: &str, xr: &str, dyr: &str, wr: &str| {
                if let Some(ep) = hooks.epilogue {
                    if advance_col {
                        body.push(format!("add.u32 {col_reg}, {col_reg}, 1;"));
                    }
                    emit_mhc_preact_f32(
                        body,
                        "%f_ypre",
                        xr,
                        spec.has_weight.then_some(wr),
                        opts,
                        spec,
                        true,
                    );
                    let outs = emit_program_at(
                        body,
                        ep,
                        RowHookRole::Epilogue,
                        &["%f_ypre"],
                        "%r_row",
                        col_reg,
                        "%r_rows",
                        "%r_cols",
                        spec.accurate,
                    );
                    if let Some(slope_reg) = outs.first() {
                        body.push(format!("mul.f32 {dyr}, {dyr}, {slope_reg};"));
                    }
                }
            };
        let emit_cb_bwd_col_terms = |body: &mut Vec<String>| {
            if out_bytes == elem_bytes {
                body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
            } else {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {out_bytes}; add.u64 %rd_ptr, %rd_dy_row, %rd_tmp;"));
            }
            emit_scalar_load_to_f32(body, "%f_dy", "%rd_ptr", out_dtype);
            if spec.has_weight {
                if w_bytes == elem_bytes {
                    body.push("add.u64 %rd_ptr, %rd_w, %rd_coff;".into());
                } else {
                    body.push(format!("mul.wide.u32 %rd_tmp, %r_col, {w_bytes}; add.u64 %rd_ptr, %rd_w, %rd_tmp;"));
                }
                emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr", weight_dtype);
                if spec.weight_offset {
                    body.push("add.f32 %f_w, %f_w, 0f3f800000;".into());
                    emit_round_to_io_f32(body, "%f_w", weight_dtype);
                }
            }
            body.push("mul.f32 %f_xhat, %f_val, %f_mult;".into());
            if spec.after_cast {
                emit_round_to_io_f32(body, "%f_xhat", out_dtype);
            }
            emit_mhc_epilogue_deriv(body, false, "%r_col", "%f_val", "%f_dy", "%f_w");
            if spec.has_weight {
                body.push("mul.f32 %f_m, %f_dy, %f_w;".into());
            } else {
                body.push("mov.f32 %f_m, %f_dy;".into());
            }
        };
        let emit_cb_dx = |body: &mut Vec<String>| {
            if opts.inverse_rounded {
                body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
                emit_round_to_io_f32(body, "%f_dx", out_dtype);
                body.push("add.f32 %f_std, %f_val, %f_val;".into());
                body.push("mul.f32 %f_std, %f_std, %f_corr;".into());
                emit_round_to_io_f32(body, "%f_std", out_dtype);
                body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
            } else {
                body.push("mul.f32 %f_dx, %f_m, %f_mult; add.f32 %f_std, %f_val, %f_val; fma.rn.f32 %f_dx, %f_std, %f_corr, %f_dx;".into());
            }
            if spec.has_read_cotangent {
                body.push("add.u64 %rd_ptr, %rd_dread_row, %rd_coff;".into());
                emit_scalar_load_to_f32(body, "%f_std", "%rd_ptr", spec.io_dtype);
                body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
            }
        };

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
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_pre, %rd_tmp;", s_cnt * 4));
        body.push("mov.u32 %r_s, %r_tid;".into());
        body.push(format!("L_cb_pre_lp: setp.ge.u32 %p_inw, %r_s, {s_cnt}; @%p_inw bra L_cb_pre;"));
        body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
        body.push("ld.global.f32 %f_ps, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_s, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_ps;".into());
        body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_cb_pre_lp;"));
        body.push("L_cb_pre: bar.sync 0;".into());

        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_out_row_off, %rd_row_el, {out_bytes};"));
        if hooks.formed.is_none() || hooks.cotangent.is_none() {
            body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
        }
        if hooks.formed.is_none() {
            body.push("add.u64 %rd_st_row, %rd_st, %rd_st_off;".into());
        }
        if hooks.cotangent.is_none() {
            body.push("add.u64 %rd_dst_row, %rd_dst, %rd_st_off;".into());
        }
        body.push("add.u64 %rd_dy_row, %rd_dy, %rd_out_row_off;".into());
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
        body.push("mov.f32 %f_mult, %f_inv;".into());
        if opts.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_mult", out_dtype);
        }

        // Shared vectorized load of one tile (collapse S streams into `x_vec`, round, load `dy`,
        // optional `w` + offset, optional hook column) used by both Pass 1 and Pass 2.
        #[derive(Clone, Copy)]
        enum MhcBwdStreamDst<'a> {
            Scratch(&'a [&'a str]),
            KeepPerStream,
        }
        let emit_vec_bwd_tile_load = |body: &mut Vec<String>, stream_dst: MhcBwdStreamDst<'_>| {
            body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
            for &xr in &x_vec[..vlen_bwd] {
                body.push(format!("mov.f32 {xr}, 0f00000000;"));
            }
            if let Some(fp) = hooks.formed {
                let save = matches!(stream_dst, MhcBwdStreamDst::KeepPerStream);
                emit_vec_formed_collapse(body, fp, &x_vec[..vlen_bwd], save);
            } else {
                for s in 0..s_cnt {
                    body.push(format!(
                        "add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps, [%r_saddr];",
                        s * 4
                    ));
                    if s == 0 {
                        body.push("mov.u64 %rd_ptr, %rd_st_row;".into());
                    } else {
                        body.push(format!(
                            "mul.lo.u64 %rd_s_off, %rd_d_bytes, {s}; add.u64 %rd_ptr, %rd_st_row, %rd_s_off;"
                        ));
                    }
                    let owned_names: Vec<String>;
                    let owned_refs: Vec<&str>;
                    let dst_regs: &[&str] = match stream_dst {
                        MhcBwdStreamDst::Scratch(regs) => regs,
                        MhcBwdStreamDst::KeepPerStream => {
                            owned_names = (0..vlen_bwd).map(|i| format!("%f_sv{s}_{i}")).collect();
                            owned_refs = owned_names.iter().map(String::as_str).collect();
                            &owned_refs
                        }
                    };
                    emit_vec_global_load_matching(
                        body,
                        dst_regs,
                        "%rd_ptr",
                        "%rd_coff",
                        "%rd_ptr2",
                        spec.io_dtype,
                        spec.io_dtype,
                    );
                    for i in 0..vlen_bwd {
                        body.push(format!("fma.rn.f32 {}, %f_ps, {}, {};", x_vec[i], dst_regs[i], x_vec[i]));
                    }
                }
            }
            for &xr in &x_vec[..vlen_bwd] {
                emit_round_to_io_f32(body, xr, spec.io_dtype);
            }
            emit_vec_global_load_matching(
                body,
                &dy_vec[..vlen_bwd],
                "%rd_dy_row",
                "%rd_coff",
                "%rd_ptr2",
                spec.io_dtype,
                out_dtype,
            );
            if spec.has_weight {
                emit_vec_global_load_matching(
                    body,
                    &w_vec[..vlen_bwd],
                    "%rd_w",
                    "%rd_coff",
                    "%rd_ptr2",
                    spec.io_dtype,
                    weight_dtype,
                );
                if spec.weight_offset {
                    for &wr in &w_vec[..vlen_bwd] {
                        body.push(format!("add.f32 {wr}, {wr}, 0f3f800000;"));
                        emit_round_to_io_f32(body, wr, weight_dtype);
                    }
                }
            }
            if hooks.epilogue.is_some() {
                body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
            }
        };

        // Pass 1: collapse & reduce sum(dy * w * read * inv) (or rounded dy * w * read for inverse_rounded).
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        if vec_bwd_fast {
            let vbwd_bytes = (vlen_bwd as u32) * elem_bytes;
            let vbwd_shift = if vbwd_bytes == 16 { 4u32 } else { 3u32 };
            let vbwd_mask = !(vbwd_bytes - 1);
            let vbwd_stride_bytes = stride * vbwd_bytes;
            let io_align = vec_align(vlen_bwd, elem_bytes);
            body.push("mov.u64 %rd_or_ptrs, 0;".into());
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_d_bytes", io_align);
            emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dy_row", vec_align(vlen_bwd, out_bytes));
            if hooks.formed.is_none() {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_st_row", io_align);
            }
            if hooks.cotangent.is_none() {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dst_row", io_align);
            }
            if spec.has_weight {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_w", vec_align(vlen_bwd, w_bytes));
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dw_row", vec_align(vlen_bwd, 4));
            }
            if spec.has_read_cotangent {
                emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_dread_row", io_align);
            }
            body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15;".into());
            body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
            body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {elem_bytes};"));
            body.push(format!("and.b32 %r_vbytes, %r_row_bytes, 0x{vbwd_mask:08x};"));
            body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
            body.push(format!("shr.u32 %r_vcol, %r_vbytes, {col_shift};"));

            body.push(format!("shl.b32 %r_soff, %r_tid, {vbwd_shift};"));
            body.push("L_cb_p1_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cb_p1_ve;".into());
            emit_vec_bwd_tile_load(&mut body, MhcBwdStreamDst::Scratch(&t_vec[..vlen_bwd]));
            for i in 0..vlen_bwd {
                let xr = x_vec[i];
                let dyr = dy_vec[i];
                let wr = w_vec[i];
                emit_mhc_epilogue_deriv(&mut body, i > 0, "%r_hcol", xr, dyr, wr);
                if spec.has_weight {
                    body.push(format!("mul.f32 %f_m, {dyr}, {wr};"));
                } else {
                    body.push(format!("mov.f32 %f_m, {dyr};"));
                }
                if opts.inverse_rounded {
                    body.push(format!("mul.f32 %f_corr, %f_m, {xr};"));
                    emit_round_to_io_f32(&mut body, "%f_corr", out_dtype);
                    body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
                } else {
                    body.push(format!("mul.f32 %f_std, {xr}, %f_inv; fma.rn.f32 %f_acc0, %f_m, %f_std, %f_acc0;"));
                }
            }
            body.push(format!("add.u32 %r_soff, %r_soff, {vbwd_stride_bytes}; bra L_cb_p1_vec; L_cb_p1_ve:"));
            body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        } else {
            body.push("mov.u32 %r_col, %r_tid;".into());
        }
        body.push("L_cb_p1: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p1e;".into());
        emit_collapse_col(&mut body, "cb1", false);
        emit_cb_bwd_col_terms(&mut body);
        if opts.inverse_rounded {
            body.push("mul.f32 %f_corr, %f_m, %f_val;".into());
            emit_round_to_io_f32(&mut body, "%f_corr", out_dtype);
            body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
        } else {
            body.push("mul.f32 %f_std, %f_val, %f_inv; fma.rn.f32 %f_acc0, %f_m, %f_std, %f_acc0;".into());
        }
        body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_p1; L_cb_p1e:"));
        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "cb_sq");
        if opts.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_sum0", out_dtype);
            if spec.accurate {
                body.push("div.rn.f32 %f_slope, %f_inv, %f_msq; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope; div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_slope, %f_msq; mul.f32 %f_slope, %f_inv, %f_slope; mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope; mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
            }
        } else if spec.accurate {
            body.push("div.rn.f32 %f_corr, 0fbf000000, %f_msq; mul.f32 %f_corr, %f_sum0, %f_corr; div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_corr, %f_msq; mul.f32 %f_corr, %f_corr, 0fbf000000; mul.f32 %f_corr, %f_sum0, %f_corr; mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
        }

        if vec_bwd_fast || hooks.formed.is_some() || hooks.cotangent.is_some() {
            // Single-pass Pass 2 over all S streams simultaneously: vectorized `vlen_bwd` bulk
            // for `S <= 8` (both unhooked and `formed`/`cotangent` hooked) + single-pass scalar tail.
            let num_rowsums = cot_outs_slice
                .iter()
                .filter(|o| matches!(o, CollapsedHookOut::RowSums(_)))
                .count();
            for s in 0..s_cnt {
                body.push(format!("mov.f32 %f_hdp{s}, 0f00000000;"));
            }
            for rs in 0..(num_rowsums * s_cnt as usize) {
                body.push(format!("mov.f32 %f_hrs{rs}, 0f00000000;"));
            }

            let emit_cot_step = |body: &mut Vec<String>, col_reg: &str, dx_reg: &str| {
                let Some((cot_prog, outs)) = hooks.cotangent else {
                    return;
                };
                let mut lane_names = Vec::with_capacity(s_cnt as usize);
                for s in 0..s_cnt {
                    body.push(format!("add.u32 %r_saddr, %r_pre_base, {};", s * 4));
                    body.push("ld.shared.f32 %f_ps_out, [%r_saddr];".into());
                    let reg = format!("%f_hcs{s}");
                    body.push(format!("mul.f32 {reg}, %f_ps_out, {dx_reg};"));
                    emit_round_to_io_f32(body, &reg, spec.io_dtype);
                    lane_names.push(reg);
                }
                let lane_refs: Vec<&str> = lane_names.iter().map(String::as_str).collect();
                let cot_regs = emit_program_at(
                    body,
                    cot_prog,
                    RowHookRole::Cotangent,
                    &lane_refs,
                    "%r_row",
                    col_reg,
                    "%r_rows",
                    "%r_cols",
                    spec.accurate,
                );
                let mut k = 0usize;
                let mut rs_idx = 0usize;
                for (out_idx, out) in outs.iter().enumerate() {
                    match *out {
                        CollapsedHookOut::Row(dt) => {
                            emit_store_row_output(
                                body,
                                out_idx,
                                &cot_regs[k],
                                dt,
                                "%r_row",
                                col_reg,
                                "%r_cols",
                            );
                            k += 1;
                        }
                        CollapsedHookOut::Parted(dt) => {
                            for s in 0..s_cnt {
                                emit_store_parted_output(
                                    body,
                                    out_idx,
                                    &cot_regs[k + s as usize],
                                    dt,
                                    "%r_row",
                                    s,
                                    s_cnt,
                                    col_reg,
                                    "%r_cols",
                                );
                            }
                            k += s_cnt as usize;
                        }
                        CollapsedHookOut::RowSums(_) => {
                            for s in 0..s_cnt {
                                let slot = rs_idx * s_cnt as usize + s as usize;
                                body.push(format!(
                                    "add.f32 %f_hrs{slot}, %f_hrs{slot}, {};",
                                    cot_regs[k + s as usize]
                                ));
                            }
                            rs_idx += 1;
                            k += s_cnt as usize;
                        }
                    }
                }
            };

            if vec_bwd_fast {
                let vbwd_bytes = (vlen_bwd as u32) * elem_bytes;
                let vbwd_shift = if vbwd_bytes == 16 { 4u32 } else { 3u32 };
                let vbwd_stride_bytes = stride * vbwd_bytes;
                body.push(format!("shl.b32 %r_soff, %r_tid, {vbwd_shift};"));
                body.push("L_cb_p2_vec: setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_cb_p2_ve;".into());
                emit_vec_bwd_tile_load(&mut body, MhcBwdStreamDst::KeepPerStream);
                for i in 0..vlen_bwd {
                    let xr = x_vec[i];
                    let dyr = dy_vec[i];
                    let wr = w_vec[i];
                    let dxr = t_vec[i];
                    body.push(format!("mul.f32 %f_xhat, {xr}, %f_mult;"));
                    if spec.after_cast {
                        emit_round_to_io_f32(&mut body, "%f_xhat", out_dtype);
                    }
                    emit_mhc_epilogue_deriv(&mut body, i > 0, "%r_hcol", xr, dyr, wr);
                    if spec.has_weight {
                        body.push(format!("mul.f32 %f_m, {dyr}, {wr};"));
                        body.push(format!("mul.f32 {}, {dyr}, %f_xhat;", dw_vec[i]));
                    } else {
                        body.push(format!("mov.f32 %f_m, {dyr};"));
                    }
                    if opts.inverse_rounded {
                        body.push(format!("mul.f32 {dxr}, %f_m, %f_mult;"));
                        emit_round_to_io_f32(&mut body, dxr, out_dtype);
                        body.push(format!("add.f32 %f_std, {xr}, {xr}; mul.f32 %f_std, %f_std, %f_corr;"));
                        emit_round_to_io_f32(&mut body, "%f_std", out_dtype);
                        body.push(format!("add.f32 {dxr}, {dxr}, %f_std;"));
                    } else {
                        body.push(format!("mul.f32 {dxr}, %f_m, %f_mult; add.f32 %f_std, {xr}, {xr}; fma.rn.f32 {dxr}, %f_std, %f_corr, {dxr};"));
                    }
                }
                if spec.has_read_cotangent {
                    emit_vec_global_load_matching(
                        &mut body,
                        &x_vec[..vlen_bwd],
                        "%rd_dread_row",
                        "%rd_coff",
                        "%rd_ptr2",
                        spec.io_dtype,
                        spec.io_dtype,
                    );
                    for i in 0..vlen_bwd {
                        body.push(format!("add.f32 {}, {}, {};", t_vec[i], t_vec[i], x_vec[i]));
                    }
                }
                if spec.has_weight {
                    emit_vec_global_load_matching(
                        &mut body,
                        &x_vec[..vlen_bwd],
                        "%rd_dw_row",
                        "%rd_coff",
                        "%rd_ptr2",
                        spec.io_dtype,
                        ReductionIoDType::F32,
                    );
                    for i in 0..vlen_bwd {
                        body.push(format!("add.f32 {}, {}, {};", x_vec[i], x_vec[i], dw_vec[i]));
                    }
                    emit_vec_global_store_matching(
                        &mut body,
                        "%rd_dw_row",
                        "%rd_coff",
                        "%rd_optr",
                        &x_vec[..vlen_bwd],
                        spec.io_dtype,
                        ReductionIoDType::F32,
                    );
                }
                if hooks.cotangent.is_some() {
                    // Finish all `%f_sv{s}_{i}` reads before invoking the cotangent program so
                    // per-stream registers do not overlap with hook temporaries.
                    for s in 0..s_cnt {
                        for (i, &dxr) in t_vec[..vlen_bwd].iter().enumerate() {
                            body.push(format!("fma.rn.f32 %f_hdp{s}, %f_sv{s}_{i}, {dxr}, %f_hdp{s};"));
                        }
                    }
                    body.push(format!("shr.u32 %r_hcol, %r_soff, {col_shift};"));
                    for (i, &dxr) in t_vec[..vlen_bwd].iter().enumerate() {
                        if i > 0 {
                            body.push("add.u32 %r_hcol, %r_hcol, 1;".into());
                        }
                        emit_cot_step(&mut body, "%r_hcol", dxr);
                    }
                } else {
                    for s in 0..s_cnt {
                        body.push(format!("add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps_out, [%r_saddr];", s * 4));
                        for i in 0..vlen_bwd {
                            body.push(format!("fma.rn.f32 %f_hdp{s}, %f_sv{s}_{i}, {}, %f_hdp{s};", t_vec[i]));
                            body.push(format!("mul.f32 {}, %f_ps_out, {};", dw_vec[i], t_vec[i]));
                        }
                        if s == 0 {
                            body.push("mov.u64 %rd_ptr, %rd_dst_row;".into());
                        } else {
                            body.push(format!("mul.lo.u64 %rd_s_off, %rd_d_bytes, {s}; add.u64 %rd_ptr, %rd_dst_row, %rd_s_off;"));
                        }
                        emit_vec_global_store_matching(
                            &mut body,
                            "%rd_ptr",
                            "%rd_coff",
                            "%rd_optr",
                            &dw_vec[..vlen_bwd],
                            spec.io_dtype,
                            spec.io_dtype,
                        );
                    }
                }
                body.push(format!("add.u32 %r_soff, %r_soff, {vbwd_stride_bytes}; bra L_cb_p2_vec; L_cb_p2_ve:"));
                body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
            } else {
                body.push("mov.u32 %r_col, %r_tid;".into());
            }

            // Single-pass scalar tail (and `S > 8` hooked full row).
            body.push("L_cb_p2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p2e;".into());
            emit_collapse_col(&mut body, "cb2", true);
            emit_cb_bwd_col_terms(&mut body);
            emit_cb_dx(&mut body);
            if spec.has_weight {
                body.push("mul.f32 %f_std, %f_dy, %f_xhat;".into());
                body.push("mul.wide.u32 %rd_tmp, %r_col, 4; add.u64 %rd_ptr, %rd_dw_row, %rd_tmp;".into());
                body.push("ld.global.f32 %f_w, [%rd_ptr]; add.f32 %f_w, %f_w, %f_std; st.global.f32 [%rd_ptr], %f_w;".into());
            }
            for s in 0..s_cnt {
                body.push(format!("fma.rn.f32 %f_hdp{s}, %f_hsv{s}, %f_dx, %f_hdp{s};"));
            }
            if hooks.cotangent.is_some() {
                emit_cot_step(&mut body, "%r_col", "%f_dx");
            } else {
                for s in 0..s_cnt {
                    body.push(format!("add.u32 %r_saddr, %r_pre_base, {}; ld.shared.f32 %f_ps_out, [%r_saddr];", s * 4));
                    body.push("mul.f32 %f_std, %f_ps_out, %f_dx;".into());
                    if s == 0 {
                        body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_coff;".into());
                    } else {
                        body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_bytes, {s};"));
                        body.push("add.u64 %rd_ptr, %rd_dst_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
                    }
                    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_std", spec.io_dtype);
                }
            }
            body.push(format!("add.u32 %r_col, %r_col, {stride}; bra L_cb_p2; L_cb_p2e:"));

            for s in 0..s_cnt {
                emit_block_reduce_f32(
                    &mut body,
                    &format!("%f_hdp{s}"),
                    "%f_sum1",
                    ReduceOp::Sum,
                    plan.warps_per_block,
                    0,
                    &format!("cb_dp_{s}"),
                );
                body.push(format!("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cb_dpn_{s};"));
                body.push(format!("mul.wide.u32 %rd_ptr, %r_row, {}; add.u64 %rd_ptr, %rd_dpre, %rd_ptr;", s_cnt * 4));
                if s > 0 {
                    body.push(format!("add.u64 %rd_ptr, %rd_ptr, {};", s * 4));
                }
                body.push("st.global.f32 [%rd_ptr], %f_sum1;".into());
                body.push(format!("L_cb_dpn_{s}:"));
            }
            let mut rs_idx = 0usize;
            for (out_idx, out) in cot_outs_slice.iter().enumerate() {
                if let CollapsedHookOut::RowSums(dt) = *out {
                    for s in 0..s_cnt {
                        let slot = rs_idx * s_cnt as usize + s as usize;
                        emit_block_reduce_f32(
                            &mut body,
                            &format!("%f_hrs{slot}"),
                            "%f_sum1",
                            ReduceOp::Sum,
                            plan.warps_per_block,
                            0,
                            &format!("cb_rs_{out_idx}_{s}"),
                        );
                        body.push(format!("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_cb_rsn_{out_idx}_{s};"));
                        emit_store_rowsum_output(&mut body, out_idx, "%f_sum1", dt, "%r_row", s, s_cnt);
                        body.push(format!("L_cb_rsn_{out_idx}_{s}:"));
                    }
                    rs_idx += 1;
                }
            }
        } else {
            // General fallback for unhooked S > 8: compute dx_read, accumulate dw, store dstreams,
            // and reduce dpre per stream without register pressure growth.
            body.push("mov.u32 %r_s_out, 0;".into());
            body.push("L_cb_s_outer:".into());
            body.push(format!("setp.ge.u32 %p_sdone, %r_s_out, {s_cnt}; @%p_sdone bra L_cb_row_next;"));
            body.push("shl.b32 %r_soff, %r_s_out, 2; add.u32 %r_saddr, %r_pre_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_ps_out, [%r_saddr];".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_s_out; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
            body.push("mov.f32 %f_acc0, 0f00000000; mov.u32 %r_col, %r_tid;".into());
            body.push("L_cb_p2: setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_cb_p2e;".into());
            emit_collapse_col(&mut body, "cb2", false);
            emit_cb_bwd_col_terms(&mut body);
            emit_cb_dx(&mut body);
            // Accumulate dw once (on s_out == 0).
            if spec.has_weight {
                body.push("setp.ne.u32 %p_t0, %r_s_out, 0; @%p_t0 bra L_cb_nodw;".into());
                body.push("mul.f32 %f_std, %f_dy, %f_xhat;".into());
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
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_dpre, %rd_tmp;", s_cnt * 4));
            body.push("mul.wide.u32 %rd_ptr, %r_s_out, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
            body.push("st.global.f32 [%rd_ptr], %f_sum1;".into());
            body.push("L_cb_sn: add.u32 %r_s_out, %r_s_out, 1; bra L_cb_s_outer;".into());
        }
        // Order SMEM reads of `pre_base` before persistent next-row overwrite (including 1-warp CTAs).
        let reuse_bar = if plan.warps_per_block > 1 {
            "bar.sync 0;"
        } else {
            "bar.warp.sync 0xffffffff;"
        };
        body.push(format!("L_cb_row_next: {reuse_bar} add.u32 %r_row, %r_row, %r_ncta; bra L_cb_row;"));
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_eps", "%f_cols", "%f_inv_cols", "%f_acc0", "%f_val", "%f_ps", "%f_ps_out",
                "%f_sv", "%f_sum0", "%f_sum1", "%f_msq", "%f_std", "%f_inv", "%f_mult", "%f_w",
                "%f_dy", "%f_m", "%f_xhat", "%f_ypre", "%f_slope", "%f_corr", "%f_dx", "%f_shfl",
                "%f_wacc",
                "%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7",
                "%f_t0", "%f_t1", "%f_t2", "%f_t3", "%f_t4", "%f_t5", "%f_t6", "%f_t7",
                "%f_dy0", "%f_dy1", "%f_dy2", "%f_dy3", "%f_dy4", "%f_dy5", "%f_dy6", "%f_dy7",
                "%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7",
                "%f_dw0", "%f_dw1", "%f_dw2", "%f_dw3", "%f_dw4", "%f_dw5", "%f_dw6", "%f_dw7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_cta", "%r_ncta", "%r_tid", "%r_lane", "%r_warp",
                "%r_smem_base", "%r_pre_base", "%r_stage_base", "%r_soff", "%r_saddr", "%r_col",
                "%r_row_bytes", "%r_s", "%r_s_out", "%r_cvt", "%r_vbytes", "%r_vcol", "%r_align",
                "%r_hcol",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_st", "%rd_pre", "%rd_w", "%rd_y", "%rd_read", "%rd_msq", "%rd_dy", "%rd_dread",
                "%rd_dst", "%rd_dpre", "%rd_dw", "%rd_smem_tmp", "%rd_d_bytes", "%rd_row_el",
                "%rd_row_off", "%rd_out_row_off", "%rd_st_off", "%rd_st_row", "%rd_y_row",
                "%rd_read_row", "%rd_dst_row", "%rd_dy_row", "%rd_dread_row", "%rd_dw_row",
                "%rd_coff", "%rd_s_off", "%rd_tmp", "%rd_ptr", "%rd_ptr2", "%rd_optr", "%rd_or_ptrs",
            ],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &["%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_sdone", "%p_smem", "%p_lane0", "%p_w0", "%p_inw", "%p_t0",
                "%p_vec",
            ],
        ),
    ];
    if vec_bwd_fast || (spec.backward && (hooks.formed.is_some() || hooks.cotangent.is_some())) {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hsv", s_cnt));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hdp", s_cnt));
        if vec_bwd_fast {
            for s in 0..s_cnt {
                reg_decls.push(PtxRegDecl::bank(PtxType::F32, format!("%f_sv{s}_"), vlen_bwd as u32));
            }
        }
        if hooks.cotangent.is_some() {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hcs", s_cnt));
            let num_rowsums = cot_outs_slice
                .iter()
                .filter(|o| matches!(o, CollapsedHookOut::RowSums(_)))
                .count() as u32;
            if num_rowsums > 0 {
                reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_hrs", num_rowsums * s_cnt));
            }
        }
    }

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
/// Extended options for Stage 4 `mhc_stream_mix` without altering Aeneas-extracted
/// [`MhcStreamMixSpec`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MhcStreamMixOptions {
    /// On forward (`!spec.backward`), also emit per-row FP32 sum of squares
    /// `p_squares [R] = sum_{s, c} f32(round_io(out[r, s, c]))^2` in the same pass
    /// (fuses hyper-connection write + next-site `stream_mixes` RMS statistics).
    pub emit_squares: bool,
}

/// Emits fused multi-stream mixing / memory blend kernel:
/// caches `[S, S]` mixing matrix and `[S]` rate vector in SMEM once per row, then streams
/// all `S` lanes in a single pass with zero intermediate stream materialization.
pub fn emit_mhc_stream_mix_ptx(spec: MhcStreamMixSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mhc_stream_mix_ptx_with_options(spec, MhcStreamMixOptions::default(), facts)
}

fn plan_mhc_stream_mix_inner(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, u32, PlannedRowKernel), RowSpecError> {
    if opts.emit_squares && spec.backward {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut plan = validate_mhc_stream_mix_spec(spec, facts)?;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let red_off = crate::codegen::ir::checked_align_up(plan.stage_smem_bytes, 16)
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    let smem_bytes = if opts.emit_squares {
        let total = red_off
            .checked_add(plan.reduce_scratch_bytes)
            .ok_or(RowSpecError::SmemBudgetInsufficient)?;
        if total > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        plan.total_smem_bytes = total;
        total
    } else {
        plan.stage_smem_bytes
    };
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let branch_mask = dtype_bit(io_to_buffer_dtype(spec.branch_dtype));
    let branch_same = (spec.branch_dtype == spec.io_dtype).then_some(0);
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_sd = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let div_d = DimConstraint::DivArgDim { arg: 0, dim: 1, div: s_cnt as u16 };

    let (params, arg_specs, ret_specs, param_roles, scalar_rules) = if !spec.backward {
        let mut params = vec![
            PtxParam { name: "p_lanes".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_mix".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_rate".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
            PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        ];
        let mut ret_specs = vec![FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_sd, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        }];
        let mut param_roles = vec![
            FormalParamRole::DeviceArg(0),
            FormalParamRole::DeviceArg(1),
            FormalParamRole::DeviceArg(2),
            FormalParamRole::DeviceArg(3),
            FormalParamRole::DeviceRet(0),
        ];
        let mut scalar_rules = vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
        ];
        if opts.emit_squares {
            params.push(PtxParam { name: "p_squares".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(1),
                dims: [eq_r, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            param_roles.push(FormalParamRole::DeviceRet(1));
            scalar_rules.push(ScalarParamRule::Any);
        }
        params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
        scalar_rules.extend([
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
            ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: s_cnt },
        ]);
        (
            params,
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [d_any, DimConstraint::MultipleOf(s_cnt), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: branch_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: branch_same },
            ],
            ret_specs,
            param_roles,
            scalar_rules,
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
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(ss.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
                FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(s_cnt.into()), d_any, d_any, d_any], same_dtype_as_arg: None },
            ],
            vec![
                FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_sd, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
                FormalBufferSpec { dtype_mask: branch_mask, rank: Some(2), dims: [eq_r, div_d, d_any, d_any, d_any], same_dtype_as_arg: branch_same },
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

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
    });
    let legalize_dtype = row_legalize_dtype(spec.io_dtype, &[spec.branch_dtype]);
    let planned = plan_row_kernel(
        spec.target_sm,
        legalize_dtype,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, red_off, planned))
}

/// Plans a Stage 4 multi-stream mix / memory blend kernel without emitting PTX or auditing.
pub fn plan_mhc_stream_mix_with_facts(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_stream_mix_with_options(spec, MhcStreamMixOptions::default(), facts)
}

/// Plans a Stage 4 multi-stream mix / memory blend kernel with extended options (`emit_squares`).
pub fn plan_mhc_stream_mix_with_options(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mhc_stream_mix_inner(spec, opts, facts).map(|(_, _, planned)| planned)
}

pub fn emit_mhc_stream_mix_ptx_with_facts(
    spec: MhcStreamMixSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mhc_stream_mix_ptx_with_options(spec, MhcStreamMixOptions::default(), facts)
}

pub fn emit_mhc_stream_mix_ptx_with_options(
    spec: MhcStreamMixSpec,
    opts: MhcStreamMixOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, red_off, planned) = plan_mhc_stream_mix_inner(spec, opts, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let br_elem_bytes = spec.branch_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let s_cnt = spec.streams;
    let ss = s_cnt * s_cnt;
    let is_blend = matches!(spec.kind, StreamMixKind::MemoryBlend);
    let br_tag = if spec.branch_dtype != spec.io_dtype {
        format!("_br_{}", spec.branch_dtype.tag())
    } else {
        String::new()
    };
    let sq_tag = if opts.emit_squares { "_sq" } else { "" };
    let spec_key = format!(
        "rime_rows_{}_{}_{}{}_s{}_t{stride}{}{}_{}",
        if is_blend { "memblend" } else { "mhcmix" },
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        br_tag,
        s_cnt,
        sq_tag,
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_{}_{}_{}",
            if is_blend { "memblend" } else { "mhcmix" },
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let mut body = Vec::with_capacity(288);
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
        if opts.emit_squares {
            body.push("ld.param.u64 %rd_sq, [p_squares]; cvta.to.global.u64 %rd_sq, %rd_sq;".into());
        }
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
    if opts.emit_squares {
        body.push("and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
        body.push("mov.f32 %f_sq, 0f00000000;".into());
    }
    body.push("mov.u64 %rd_smem_tmp, smem_mix; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_rate_base, %r_smem_base, {};", ss * 4));

    // Collaboratively load row's M[S*S] and rate[S] into SMEM.
    body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_mix, %rd_tmp;", ss * 4));
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_lm: setp.ge.u32 %p_done, %r_i, {ss}; @%p_done bra L_lme;"));
    body.push("mul.wide.u32 %rd_ptr, %r_i, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
    body.push("ld.global.f32 %f_m, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_smem_base, %r_off; st.shared.f32 [%r_saddr], %f_m;".into());
    body.push(format!("add.u32 %r_i, %r_i, {stride}; bra L_lm; L_lme:"));
    body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_rate, %rd_tmp;", s_cnt * 4));
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_lr: setp.ge.u32 %p_done, %r_i, {s_cnt}; @%p_done bra L_lre;"));
    body.push("mul.wide.u32 %rd_ptr, %r_i, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
    body.push("ld.global.f32 %f_r, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; st.shared.f32 [%r_saddr], %f_r;".into());
    body.push(format!("add.u32 %r_i, %r_i, {stride}; bra L_lr; L_lre: bar.sync 0;"));

    body.push("cvt.u64.u32 %rd_cols, %r_cols;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push(format!("mul.lo.u64 %rd_br_row_off, %rd_row_el, {br_elem_bytes};"));
    body.push(format!("mul.lo.u64 %rd_st_off, %rd_row_off, {s_cnt};"));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_st_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_st_off;".into());
    body.push("add.u64 %rd_br_row, %rd_br, %rd_br_row_off;".into());

    let col_done_lbl = if opts.emit_squares { "L_col_end" } else { "L_exit" };
    // Register-tiled coalesced vector fast path (`S <= 8`, `cols % vec_elems == 0`, per-pointer aligned):
    // loads each input stream ONCE into registers (`v4.b32` = 8 BF16/F16 elems for `S <= 4`,
    // `v4.f32` / `v2.b32` = 4 elems for F32 or `5 <= S <= 8`), computes all `S` output vectors
    // from registers, and emits `S` coalesced vector stores (eliminating S-fold global re-reads).
    let raw_vec = mhc_stream_mix_vec_elems(spec);
    let vec_elems: u32 = if raw_vec > 1 { raw_vec } else { 0 };
    let emit_vec_load = |body: &mut Vec<String>, dsts: &[String], ptr: &str, dt: ReductionIoDType| {
        let refs: Vec<&str> = dsts.iter().map(String::as_str).collect();
        match (dsts.len(), dt) {
            (8, ReductionIoDType::Bf16 | ReductionIoDType::F16)
            | (4, ReductionIoDType::F32) => emit_v4_global_load_to_f32(body, &refs, ptr, dt),
            (8, ReductionIoDType::F32) => {
                emit_v4_global_load_to_f32(body, &refs[0..4], ptr, dt);
                body.push(format!("add.u64 %rd_vptr, {ptr}, 16;"));
                emit_v4_global_load_to_f32(body, &refs[4..8], "%rd_vptr", dt);
            }
            (4, ReductionIoDType::Bf16 | ReductionIoDType::F16) => {
                emit_v2_global_load_to_f32(body, &refs, ptr, dt);
            }
            _ => unreachable!(),
        }
    };
    let emit_vec_store = |body: &mut Vec<String>, ptr: &str, srcs: &[String], dt: ReductionIoDType| {
        let refs: Vec<&str> = srcs.iter().map(String::as_str).collect();
        match (srcs.len(), dt) {
            (8, ReductionIoDType::Bf16 | ReductionIoDType::F16)
            | (4, ReductionIoDType::F32) => emit_v4_global_store_from_f32(body, ptr, &refs, dt),
            (8, ReductionIoDType::F32) => {
                emit_v4_global_store_from_f32(body, ptr, &refs[0..4], dt);
                body.push(format!("add.u64 %rd_vptr, {ptr}, 16;"));
                emit_v4_global_store_from_f32(body, "%rd_vptr", &refs[4..8], dt);
            }
            (4, ReductionIoDType::Bf16 | ReductionIoDType::F16) => {
                emit_v2_global_store_from_f32(body, ptr, &refs, dt);
            }
            _ => unreachable!(),
        }
    };
    let out_regs: Vec<String> = (0..(vec_elems as usize)).map(|k| format!("%f_vo{k}")).collect();
    let io_align = (vec_elems * elem_bytes).min(16);
    if vec_elems > 0 {
        let ve = vec_elems as usize;
        let br_regs: Vec<String> = (0..ve).map(|k| format!("%f_vbr{k}")).collect();
        let stream_regs: Vec<Vec<String>> = (0..s_cnt)
            .map(|s| (0..ve).map(|k| format!("%f_vs{s}_{k}")).collect())
            .collect();
        let br_align = (vec_elems * br_elem_bytes).min(16);
        body.push("mov.u64 %rd_al, 0;".into());
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_in_row", io_align);
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_out_row", io_align);
        emit_or_aligned_ptr(&mut body, "%rd_al", "%rd_br_row", br_align);
        body.push("cvt.u32.u64 %r_vtmp, %rd_al; and.b32 %r_vtmp, %r_vtmp, 15;".into());
        body.push(format!("and.b32 %r_off, %r_cols, {}; or.b32 %r_vtmp, %r_vtmp, %r_off;", vec_elems - 1));
        body.push("setp.eq.u32 %p_vec, %r_vtmp, 0; @!%p_vec bra L_col_scalar;".into());
        body.push(format!("mul.wide.u32 %rd_col, %r_tid, {vec_elems};"));
        body.push(format!("L_vcol: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra {col_done_lbl};"));
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_br_coff, %rd_col, {br_elem_bytes};"));
        // Load all `S` input streams ONCE into registers.
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_coff;".into());
        for (s, sregs) in stream_regs.iter().enumerate() {
            if s > 0 {
                body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
            }
            emit_vec_load(&mut body, sregs, "%rd_ptr", spec.io_dtype);
        }
        if !spec.backward {
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_vec_load(&mut body, &br_regs, "%rd_ptr", spec.branch_dtype);
            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
            for i in 0..s_cnt {
                if i > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                }
                for out in &out_regs {
                    body.push(format!("mov.f32 {out}, 0f00000000;"));
                }
                for (j, sregs) in stream_regs.iter().enumerate() {
                    let m_off = (i * s_cnt + (j as u32)) * 4;
                    body.push(format!("ld.shared.f32 %f_m, [%r_smem_base + {m_off}];"));
                    for (out, sreg) in out_regs.iter().zip(sregs) {
                        body.push(format!("fma.rn.f32 {out}, %f_m, {sreg}, {out};"));
                    }
                }
                body.push(format!("ld.shared.f32 %f_r, [%r_rate_base + {}];", i * 4));
                if is_blend {
                    body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
                    for out in &out_regs {
                        body.push(format!("mul.f32 {out}, %f_omr, {out};"));
                    }
                }
                for (out, br) in out_regs.iter().zip(&br_regs) {
                    body.push(format!("fma.rn.f32 {out}, %f_r, {br}, {out};"));
                }
                if opts.emit_squares {
                    for out in &out_regs {
                        emit_round_to_io_f32(&mut body, out, spec.io_dtype);
                        body.push(format!("fma.rn.f32 %f_sq, {out}, {out}, %f_sq;"));
                    }
                }
                emit_vec_store(&mut body, "%rd_ptr", &out_regs, spec.io_dtype);
            }
        } else {
            // Backward: dbranch = sum_i rate[i] * dout[i]; dlanes[j] = sum_i M[i,j] * (1-r[i] if blend) * dout[i].
            for out in &out_regs {
                body.push(format!("mov.f32 {out}, 0f00000000;"));
            }
            for (i, sregs) in stream_regs.iter().enumerate() {
                body.push(format!("ld.shared.f32 %f_r, [%r_rate_base + {}];", (i as u32) * 4));
                for (out, sreg) in out_regs.iter().zip(sregs) {
                    body.push(format!("fma.rn.f32 {out}, %f_r, {sreg}, {out};"));
                }
                if is_blend {
                    body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
                    for sreg in sregs {
                        body.push(format!("mul.f32 {sreg}, %f_omr, {sreg};"));
                    }
                }
            }
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_vec_store(&mut body, "%rd_ptr", &out_regs, spec.branch_dtype);

            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_coff;".into());
            for j in 0..s_cnt {
                if j > 0 {
                    body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                }
                for out in &out_regs {
                    body.push(format!("mov.f32 {out}, 0f00000000;"));
                }
                for (i, sregs) in stream_regs.iter().enumerate() {
                    let m_off = ((i as u32) * s_cnt + j) * 4;
                    body.push(format!("ld.shared.f32 %f_m, [%r_smem_base + {m_off}];"));
                    for (out, sreg) in out_regs.iter().zip(sregs) {
                        body.push(format!("fma.rn.f32 {out}, %f_m, {sreg}, {out};"));
                    }
                }
                emit_vec_store(&mut body, "%rd_ptr", &out_regs, spec.io_dtype);
            }
        }
        body.push(format!("add.u64 %rd_col, %rd_col, {}; bra L_vcol;", u64::from(stride) * u64::from(vec_elems)));
        body.push("L_col_scalar:".into());
    }
    let emit_fwd_stream_elem = |body: &mut Vec<String>, col_reg: &str, load_br: bool, tag: &str| {
        body.push(format!("mul.lo.u64 %rd_coff, {col_reg}, {elem_bytes};"));
        if load_br {
            body.push(format!("mul.lo.u64 %rd_br_coff, {col_reg}, {br_elem_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_scalar_load_to_f32(body, "%f_br", "%rd_ptr", spec.branch_dtype);
        }
        body.push("mov.f32 %f_acc, 0f00000000; mov.u32 %r_j, 0;".into());
        body.push(format!("L_fj_{tag}: setp.ge.u32 %p_jd, %r_j, {s_cnt}; @%p_jd bra L_fje_{tag};"));
        body.push(format!("mad.lo.u32 %r_off, %r_i, {s_cnt}, %r_j; shl.b32 %r_off, %r_off, 2;"));
        body.push("add.u32 %r_saddr, %r_smem_base, %r_off; ld.shared.f32 %f_m, [%r_saddr];".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_j; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        emit_scalar_load_to_f32(body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_m, %f_v, %f_acc;".into());
        body.push(format!("add.u32 %r_j, %r_j, 1; bra L_fj_{tag}; L_fje_{tag}:"));
        if is_blend {
            body.push("mul.f32 %f_acc, %f_omr, %f_acc;".into());
        }
        body.push("fma.rn.f32 %f_acc, %f_r, %f_br, %f_acc;".into());
        if opts.emit_squares {
            // Round to `io_dtype` first so squares match reading back the written streams bit-for-bit.
            emit_round_to_io_f32(body, "%f_acc", spec.io_dtype);
            body.push("fma.rn.f32 %f_sq, %f_acc, %f_acc, %f_sq;".into());
        }
    };
    if !spec.backward && opts.emit_squares && vec_elems > 0 {
        // Chunked 64-bit scalar fallback preserving exact `L_vcol` per-thread column grouping and
        // stream-outer / lane-inner `emit_squares` FP32 order, while coalescing aligned full-chunk
        // output stores via `emit_vec_store` (`coalesced-stores` certified).
        body.push(format!("mul.wide.u32 %rd_col, %r_tid, {vec_elems};"));
        body.push(format!("L_col: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra {col_done_lbl};"));
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_fi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_col_n;"));
        body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
        if is_blend {
            body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
        }
        for (k, out_r) in out_regs.iter().enumerate() {
            if k == 0 {
                body.push("mov.u64 %rd_c, %rd_col;".into());
            } else {
                body.push(format!("add.u64 %rd_c, %rd_col, {k}; setp.ge.u64 %p_kd, %rd_c, %rd_cols; @%p_kd bra L_fk_end;"));
            }
            emit_fwd_stream_elem(&mut body, "%rd_c", true, &format!("k{k}"));
            body.push(format!("mov.f32 {out_r}, %f_acc;"));
        }
        body.push("L_fk_end:".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_i; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_d_bytes;".into());
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        body.push(format!("add.u64 %rd_c, %rd_col, {vec_elems}; setp.le.u64 %p_kd, %rd_c, %rd_cols;"));
        body.push(format!("cvt.u32.u64 %r_vtmp, %rd_ptr; and.b32 %r_vtmp, %r_vtmp, {};", io_align - 1));
        body.push("setp.eq.u32 %p_jd, %r_vtmp, 0; and.pred %p_kd, %p_kd, %p_jd; @!%p_kd bra L_fs_sc;".into());
        emit_vec_store(&mut body, "%rd_ptr", &out_regs, spec.io_dtype);
        body.push("bra L_fi_n; L_fs_sc:".into());
        let half = (vec_elems as usize) / 2;
        let half_bytes = (half as u32) * elem_bytes;
        for h in 0..2usize {
            let base = h * half;
            if h == 1 {
                body.push(format!("add.u64 %rd_c, %rd_col, {base}; setp.ge.u64 %p_kd, %rd_c, %rd_cols; @%p_kd bra L_fi_n;"));
            }
            let hptr = if h == 0 {
                "%rd_ptr"
            } else {
                body.push(format!("add.u64 %rd_vptr, %rd_ptr, {};", (base as u32) * elem_bytes));
                "%rd_vptr"
            };
            let hregs: Vec<&str> = out_regs[base..base + half].iter().map(String::as_str).collect();
            body.push(format!("add.u64 %rd_c, %rd_col, {}; setp.le.u64 %p_kd, %rd_c, %rd_cols;", base + half));
            body.push(format!("cvt.u32.u64 %r_vtmp, {hptr}; and.b32 %r_vtmp, %r_vtmp, {};", half_bytes - 1));
            body.push(format!("setp.eq.u32 %p_jd, %r_vtmp, 0; and.pred %p_kd, %p_kd, %p_jd; @!%p_kd bra L_fs_h{h}_sc;"));
            if half_bytes == 8 {
                emit_v2_global_store_from_f32(&mut body, hptr, &hregs, spec.io_dtype);
            } else {
                emit_b32_global_store_from_f32(&mut body, hptr, &hregs, spec.io_dtype);
            }
            body.push(format!("bra L_fs_h{h}_done; L_fs_h{h}_sc:"));
            for (j, out_r) in hregs.iter().enumerate() {
                let k = base + j;
                if k == 0 {
                    emit_scalar_store_from_f32(&mut body, "%rd_ptr", out_r, spec.io_dtype);
                } else {
                    body.push(format!("add.u64 %rd_c, %rd_col, {k}; setp.ge.u64 %p_kd, %rd_c, %rd_cols; @%p_kd bra L_fi_n;"));
                    body.push(format!("add.u64 %rd_vptr, %rd_ptr, {};", (k as u32) * elem_bytes));
                    emit_scalar_store_from_f32(&mut body, "%rd_vptr", out_r, spec.io_dtype);
                }
            }
            body.push(format!("L_fs_h{h}_done:"));
        }
        body.push("L_fi_n: add.u32 %r_i, %r_i, 1; bra L_fi;".into());
        body.push(format!("L_col_n: add.u64 %rd_col, %rd_col, {}; bra L_col;", u64::from(stride) * u64::from(vec_elems)));
    } else {
        // Warp-coalesced 64-bit scalar fallback (backward, or forward without vector-matched squares).
        body.push("cvt.u64.u32 %rd_col, %r_tid;".into());
        body.push(format!("L_col: setp.ge.u64 %p_done, %rd_col, %rd_cols; @%p_done bra {col_done_lbl};"));
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col, {elem_bytes};"));
        body.push(format!("mul.lo.u64 %rd_br_coff, %rd_col, {br_elem_bytes};"));
        if !spec.backward {
            body.push("add.u64 %rd_ptr, %rd_br_row, %rd_br_coff;".into());
            emit_scalar_load_to_f32(&mut body, "%f_br", "%rd_ptr", spec.branch_dtype);
            body.push("mov.u32 %r_i, 0;".into());
            body.push(format!("L_fi: setp.ge.u32 %p_id, %r_i, {s_cnt}; @%p_id bra L_col_n;"));
            body.push("shl.b32 %r_off, %r_i, 2; add.u32 %r_saddr, %r_rate_base, %r_off; ld.shared.f32 %f_r, [%r_saddr];".into());
            if is_blend {
                body.push("sub.f32 %f_omr, 0f3f800000, %f_r;".into());
            }
            emit_fwd_stream_elem(&mut body, "%rd_col", false, "sc");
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
            body.push(format!("mad.lo.u32 %r_off, %r_i, {s_cnt}, %r_j; shl.b32 %r_off, %r_off, 2;"));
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
        body.push(format!("L_col_n: add.u64 %rd_col, %rd_col, {stride}; bra L_col;"));
    }
    if opts.emit_squares {
        body.push("L_col_end:".into());
        emit_block_reduce_f32(&mut body, "%f_sq", "%f_sq_tot", ReduceOp::Sum, plan.warps_per_block, red_off, "mm_sq");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_exit;".into());
        body.push("mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_sq, %rd_ptr; st.global.f32 [%rd_ptr], %f_sq_tot;".into());
    }
    emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_m", "%f_r", "%f_omr", "%f_br", "%f_v", "%f_acc"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_smem_base", "%r_rate_base", "%r_i", "%r_j", "%r_off", "%r_vtmp", "%r_saddr", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_mix", "%rd_rate", "%rd_br", "%rd_out", "%rd_smem_tmp", "%rd_cols", "%rd_d_bytes", "%rd_row_el", "%rd_row_off", "%rd_br_row_off", "%rd_st_off", "%rd_in_row", "%rd_out_row", "%rd_br_row", "%rd_al", "%rd_col", "%rd_c", "%rd_coff", "%rd_br_coff", "%rd_tmp", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_done", "%p_id", "%p_jd", "%p_kd"]),
    ];
    if vec_elems > 0 {
        let mut vf32 = Vec::with_capacity(((s_cnt as usize) + 2) * (vec_elems as usize));
        for k in 0..vec_elems {
            vf32.push(format!("%f_vo{k}"));
            vf32.push(format!("%f_vbr{k}"));
        }
        for s in 0..s_cnt {
            for k in 0..vec_elems {
                vf32.push(format!("%f_vs{s}_{k}"));
            }
        }
        let vrefs: Vec<&str> = vf32.iter().map(String::as_str).collect();
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &vrefs));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_vptr"]));
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_vec"]));
    }
    if opts.emit_squares {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_sq", "%f_sq_tot", "%f_shfl", "%f_wacc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_lane", "%r_warp", "%r_soff"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_sq"]));
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_cvt"]));
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_lane0", "%p_w0", "%p_inw", "%p_t0"]));
    } else if vec_elems > 0 {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_cvt"]));
    }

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
    let fix_hh = DimConstraint::Fixed(hh.into());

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

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: threads,
        grid_rules: [GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: threads, mul: 1 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes,
    });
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
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let h = spec.dim;
    let hh = h * h;

    let spec_key = format!(
        "rime_rows_sinkhorn_{}_{}_h{}_i{}_c{}_t{threads}_reg{}_{}{}_{}",
        if spec.backward { "bwd" } else { "fwd" },
        spec.io_dtype.tag(),
        h,
        spec.iters,
        every,
        u8::from(plan.working_in_regs),
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rows_sinkhorn_{}_{}",
            if spec.backward { "bwd" } else { "fwd" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let mut body = Vec::with_capacity(512);
    let uses_smem = plan.smem_bytes > 0;
    body.push(if plan.working_in_regs {
        "// Stage 4 fused softmax + Sinkhorn (1 matrix/thread, register-resident)".into()
    } else {
        "// Stage 4 fused softmax + Sinkhorn (1 matrix/thread, SMEM-backed zero-spill)".into()
    });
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
    let t_stride = threads * 4;
    if uses_smem {
        // Structure-of-Arrays SMEM layout (`[slot][tid]`): lanes `0..31` hit banks `0..31` with
        // zero bank conflicts instead of `per_thread_floats * 4` AoS 16/32-way conflicts.
        body.push("mov.u64 %rd_smem_tmp, smem_sk; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
        body.push("shl.b32 %r_off, %r_tid, 2; add.u32 %r_base, %r_smem_base, %r_off;".into());
    }
    body.push(format!("mul.wide.u32 %rd_row_off, %r_m, {};", hh * elem_bytes));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_row_off;".into());
    body.push("add.u64 %rd_out_row, %rd_out, %rd_row_off;".into());
    if spec.backward {
        body.push("add.u64 %rd_cot_row, %rd_cot, %rd_row_off;".into());
    }

    let mat_bytes = hh * t_stride;
    let h_bytes = h * t_stride;
    let ex2_inst = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let emit_div = |body: &mut Vec<String>, dst: &str, num: &str, den: &str| {
        if spec.accurate {
            body.push(format!("div.rn.f32 {dst}, {num}, {den};"));
        } else {
            body.push(format!("rcp.approx.ftz.f32 %f_rcp, {den}; mul.f32 {dst}, {num}, %f_rcp;"));
        }
    };

    if plan.working_in_regs {
        // Unrolled register-resident path: holds working matrices directly in FP32 registers
        // (0 B SMEM on forward, SMEM used strictly for backward checkpoints when `kept > 0`).
        let emit_load_reg_mat = |body: &mut Vec<String>, row_ptr: &str, bank: &str| {
            let v4_elems = 16 / elem_bytes;
            if (hh * elem_bytes).is_multiple_of(16) && hh.is_multiple_of(v4_elems) {
                let mut idx = 0u32;
                while idx < hh {
                    let byte_off = idx * elem_bytes;
                    if byte_off == 0 {
                        body.push(format!("mov.u64 %rd_ptr, {row_ptr};"));
                    } else {
                        body.push(format!("add.u64 %rd_ptr, {row_ptr}, {byte_off};"));
                    }
                    let regs: Vec<String> = (0..v4_elems).map(|k| format!("{bank}{}", idx + k)).collect();
                    let refs: Vec<&str> = regs.iter().map(String::as_str).collect();
                    emit_v4_global_load_to_f32(body, &refs, "%rd_ptr", spec.io_dtype);
                    idx += v4_elems;
                }
            } else {
                for idx in 0..hh {
                    let byte_off = idx * elem_bytes;
                    if byte_off == 0 {
                        body.push(format!("mov.u64 %rd_ptr, {row_ptr};"));
                    } else {
                        body.push(format!("add.u64 %rd_ptr, {row_ptr}, {byte_off};"));
                    }
                    emit_scalar_load_to_f32(body, &format!("{bank}{idx}"), "%rd_ptr", spec.io_dtype);
                }
            }
        };

        let emit_store_reg_mat = |body: &mut Vec<String>, bank: &str| {
            let lanes = results_per_store(hh, spec.io_dtype);
            let mut idx = 0u32;
            while idx < hh {
                for k in 0..lanes {
                    body.push(format!("mov.f32 %f_w{k}, {bank}{};", idx + k));
                }
                let byte_off = idx * elem_bytes;
                if byte_off == 0 {
                    body.push("mov.u64 %rd_ptr, %rd_out_row;".into());
                } else {
                    body.push(format!("add.u64 %rd_ptr, %rd_out_row, {byte_off};"));
                }
                emit_results_store(body, "%rd_ptr", lanes, spec.io_dtype);
                idx += lanes;
            }
        };

        let emit_reg_norm_lines = |body: &mut Vec<String>, src: &str, dst: &str, sums: Option<&str>, by_col: bool| {
            for i in 0..h {
                body.push("mov.f32 %f_sum, %f_eps;".into());
                for j in 0..h {
                    let idx = if by_col { j * h + i } else { i * h + j };
                    body.push(format!("add.f32 %f_sum, %f_sum, {src}{idx};"));
                }
                if let Some(sb) = sums {
                    body.push(format!("mov.f32 {sb}{i}, %f_sum;"));
                }
                if !spec.accurate {
                    body.push("rcp.approx.ftz.f32 %f_rcp, %f_sum;".into());
                }
                for j in 0..h {
                    let idx = if by_col { j * h + i } else { i * h + j };
                    if spec.accurate {
                        body.push(format!("div.rn.f32 {dst}{idx}, {src}{idx}, %f_sum;"));
                    } else {
                        body.push(format!("mul.f32 {dst}{idx}, {src}{idx}, %f_rcp;"));
                    }
                }
            }
        };

        // Load logits once into `%f_rp` (backward) or `%f_rs` (forward) and compute row-wise softmax.
        let sm_bank = if spec.backward { "%f_rp" } else { "%f_rs" };
        emit_load_reg_mat(&mut body, "%rd_in_row", sm_bank);
        for r in 0..h {
            body.push(format!("mov.f32 %f_max, {sm_bank}{};", r * h));
            for c in 1..h {
                body.push(format!("max.f32 %f_max, %f_max, {sm_bank}{};", r * h + c));
            }
            body.push("mov.f32 %f_sum, 0f00000000;".into());
            for c in 0..h {
                let idx = r * h + c;
                body.push(format!(
                    "sub.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_max; mul.f32 {sm_bank}{idx}, {sm_bank}{idx}, 0f3fb8aa3b; {ex2_inst} {sm_bank}{idx}, {sm_bank}{idx}; add.f32 %f_sum, %f_sum, {sm_bank}{idx};"
                ));
            }
            if !spec.accurate {
                body.push("rcp.approx.ftz.f32 %f_rcp, %f_sum;".into());
            }
            for c in 0..h {
                let idx = r * h + c;
                if spec.accurate {
                    body.push(format!("div.rn.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_sum;"));
                    if !spec.backward {
                        body.push(format!("add.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_eps;"));
                    }
                } else if !spec.backward {
                    body.push(format!("fma.rn.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_rcp, %f_eps;"));
                } else {
                    body.push(format!("mul.f32 {sm_bank}{idx}, {sm_bank}{idx}, %f_rcp;"));
                }
            }
        }

        if !spec.backward {
            emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
            if spec.iters > 1 {
                body.push("mov.u32 %r_it, 1;".into());
                body.push(format!("L_fit: setp.ge.u32 %p_d0, %r_it, {}; @%p_d0 bra L_fite;", spec.iters));
                emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                body.push("add.u32 %r_it, %r_it, 1; bra L_fit; L_fite:".into());
            }
            emit_store_reg_mat(&mut body, "%f_rs");
        } else {
            // Backward with all 5 working matrices + line sums in registers; checkpoints (if any) at `%r_base`.
            emit_load_reg_mat(&mut body, "%rd_cot_row", "%f_rct");

            let emit_reg_pull_line = |body: &mut Vec<String>, found: &str, sums: &str, by_col: bool| {
                for i in 0..h {
                    body.push("mov.f32 %f_sum, 0f00000000;".into());
                    for j in 0..h {
                        let idx = if by_col { j * h + i } else { i * h + j };
                        body.push(format!("fma.rn.f32 %f_sum, %f_rct{idx}, {found}{idx}, %f_sum;"));
                    }
                    if !spec.accurate {
                        body.push(format!("rcp.approx.ftz.f32 %f_rcp, {sums}{i};"));
                    }
                    for j in 0..h {
                        let idx = if by_col { j * h + i } else { i * h + j };
                        body.push(format!("sub.f32 %f_rct{idx}, %f_rct{idx}, %f_sum;"));
                        if spec.accurate {
                            body.push(format!("div.rn.f32 %f_rct{idx}, %f_rct{idx}, {sums}{i};"));
                        } else {
                            body.push(format!("mul.f32 %f_rct{idx}, %f_rct{idx}, %f_rcp;"));
                        }
                    }
                }
            };

            let emit_save_ckpt = |body: &mut Vec<String>, addr_reg: &str| {
                for idx in 0..hh {
                    body.push(format!("st.shared.f32 [{addr_reg} + {}], %f_rs{idx};", idx * t_stride));
                }
            };
            let emit_load_ckpt = |body: &mut Vec<String>, addr_reg: &str| {
                for idx in 0..hh {
                    body.push(format!("ld.shared.f32 %f_rs{idx}, [{addr_reg} + {}];", idx * t_stride));
                }
            };

            if spec.iters > 1 {
                if kept > 0 {
                    for idx in 0..hh {
                        body.push(format!("add.f32 %f_rs{idx}, %f_rp{idx}, %f_eps;"));
                    }
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                    emit_save_ckpt(&mut body, "%r_base");
                    if kept > 1 {
                        body.push("mov.u32 %r_c, 1;".into());
                        body.push(format!("L_ck_fwd: setp.ge.u32 %p_d0, %r_c, {kept}; @%p_d0 bra L_ck_fwde;"));
                        body.push("mov.u32 %r_it, 0;".into());
                        body.push(format!("L_ck_adv: setp.ge.u32 %p_d0, %r_it, {every}; @%p_d0 bra L_ck_adve;"));
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                        body.push("add.u32 %r_it, %r_it, 1; bra L_ck_adv; L_ck_adve:".into());
                        body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_base;"));
                        emit_save_ckpt(&mut body, "%r_ck_src");
                        body.push("add.u32 %r_c, %r_c, 1; bra L_ck_fwd; L_ck_fwde:".into());
                    }

                    body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                    body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                    body.push("sub.u32 %r_r0, %r_round, 1;".into());
                    if every == 1 {
                        body.push("mov.u32 %r_c, %r_r0; mov.u32 %r_rem, 0;".into());
                    } else {
                        body.push(format!("div.u32 %r_c, %r_r0, {every}; rem.u32 %r_rem, %r_r0, {every};"));
                    }
                    body.push(format!("mad.lo.u32 %r_ck_src, %r_c, {mat_bytes}, %r_base;"));
                    emit_load_ckpt(&mut body, "%r_ck_src");
                    if every > 1 {
                        body.push("mov.u32 %r_it, 0;".into());
                        body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_rem; @%p_d0 bra L_rpe;".into());
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                        emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                        body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                    }
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rrw", Some("%f_rsr"), false);
                    emit_reg_norm_lines(&mut body, "%f_rrw", "%f_rcn", Some("%f_rsc"), true);
                    emit_reg_pull_line(&mut body, "%f_rcn", "%f_rsc", true);
                    emit_reg_pull_line(&mut body, "%f_rrw", "%f_rsr", false);
                    body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
                } else {
                    body.push(format!("mov.u32 %r_round, {};", spec.iters - 1));
                    body.push("L_br: setp.eq.u32 %p_d0, %r_round, 0; @%p_d0 bra L_bre;".into());
                    for idx in 0..hh {
                        body.push(format!("add.f32 %f_rs{idx}, %f_rp{idx}, %f_eps;"));
                    }
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                    body.push("mov.u32 %r_it, 1;".into());
                    body.push("L_rp: setp.ge.u32 %p_d0, %r_it, %r_round; @%p_d0 bra L_rpe;".into());
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, false);
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rs", None, true);
                    body.push("add.u32 %r_it, %r_it, 1; bra L_rp; L_rpe:".into());
                    emit_reg_norm_lines(&mut body, "%f_rs", "%f_rrw", Some("%f_rsr"), false);
                    emit_reg_norm_lines(&mut body, "%f_rrw", "%f_rcn", Some("%f_rsc"), true);
                    emit_reg_pull_line(&mut body, "%f_rcn", "%f_rsc", true);
                    emit_reg_pull_line(&mut body, "%f_rrw", "%f_rsr", false);
                    body.push("sub.u32 %r_round, %r_round, 1; bra L_br; L_bre:".into());
                }
            }
            for idx in 0..hh {
                body.push(format!("add.f32 %f_rs{idx}, %f_rp{idx}, %f_eps;"));
            }
            emit_reg_norm_lines(&mut body, "%f_rs", "%f_rcn", Some("%f_rsc"), true);
            emit_reg_pull_line(&mut body, "%f_rcn", "%f_rsc", true);

            // Pull back through initial row softmax (`p * (dp - sum(dp * p))`).
            for r in 0..h {
                body.push("mov.f32 %f_sum, 0f00000000;".into());
                for c in 0..h {
                    let idx = r * h + c;
                    body.push(format!("fma.rn.f32 %f_sum, %f_rct{idx}, %f_rp{idx}, %f_sum;"));
                }
                for c in 0..h {
                    let idx = r * h + c;
                    body.push(format!("sub.f32 %f_rct{idx}, %f_rct{idx}, %f_sum; mul.f32 %f_rct{idx}, %f_rp{idx}, %f_rct{idx};"));
                }
            }
            emit_store_reg_mat(&mut body, "%f_rct");
        }
    } else {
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
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, {src_base}, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        body.push("add.f32 %f_sum, %f_sum, %f_v; add.u32 %r_j, %r_j, 1;".into());
        body.push(format!("bra L_{tag}_s; L_{tag}_se:"));
        if let Some(sb) = sums_base {
            body.push(format!("mul.lo.u32 %r_off, %r_i, {t_stride}; add.u32 %r_saddr, {sb}, %r_off; st.shared.f32 [%r_saddr], %f_sum;"));
        }
        if !spec.accurate {
            body.push("rcp.approx.ftz.f32 %f_rcp, %f_sum;".into());
        }
        body.push("mov.u32 %r_j, 0;".into());
        body.push(format!("L_{tag}_w: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_we;"));
        if by_col {
            body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
        } else {
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
        }
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, {src_base}, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        if spec.accurate {
            body.push("div.rn.f32 %f_v, %f_v, %f_sum;".into());
        } else {
            body.push("mul.f32 %f_v, %f_v, %f_rcp;".into());
        }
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
    body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; st.shared.f32 [%r_saddr], %f_v;"));
    body.push("add.f32 %f_sum, %f_sum, %f_v; add.u32 %r_j, %r_j, 1; bra L_sm_e; L_sm_ee:".into());
    body.push("mov.u32 %r_j, 0;".into());
    body.push(format!("L_sm_n: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_sm_ne;"));
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off;"));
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
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, {matrix}, %r_off;"));
        for i in 0..lanes {
            body.push(format!("ld.shared.f32 %f_w{i}, [%r_saddr + {}];", i * t_stride));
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
        body.push(format!("add.u32 %r_b_sc, %r_b_sr, {h_bytes};"));
        body.push(format!("add.u32 %r_b_ck, %r_b_sc, {h_bytes};"));

        // Load incoming cotangent into slot 4 (`%r_b_ct`).
        body.push("mov.u32 %r_idx, 0;".into());
        body.push(format!("L_bc_l: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_bc_le;"));
        body.push(format!("mul.wide.u32 %rd_coff, %r_idx, {elem_bytes}; add.u64 %rd_ptr, %rd_cot_row, %rd_coff;"));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_ct, %r_off; st.shared.f32 [%r_saddr], %f_v;"));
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
            body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
            body.push(format!("add.u32 %r_saddr, {found_base}, %r_off; ld.shared.f32 %f_f, [%r_saddr];"));
            body.push("fma.rn.f32 %f_sum, %f_v, %f_f, %f_sum; add.u32 %r_j, %r_j, 1;".into());
            body.push(format!("bra L_{tag}_d; L_{tag}_de:"));
            body.push(format!("mul.lo.u32 %r_off, %r_i, {t_stride}; add.u32 %r_saddr, {sums_base}, %r_off; ld.shared.f32 %f_den, [%r_saddr];"));
            body.push("mov.u32 %r_j, 0;".into());
            body.push(format!("L_{tag}_u: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_{tag}_ue;"));
            if by_col {
                body.push(format!("mad.lo.u32 %r_idx, %r_j, {h}, %r_i;"));
            } else {
                body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j;"));
            }
            body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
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
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
                body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
                body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp_init; L_cp_inite:".into());
                emit_norm_lines(&mut body, "%r_b_st", "%r_b_st", None, true, "ck_c0");
                // Save checkpoint 0 (`S_0`).
                body.push("mov.u32 %r_idx, 0;".into());
                body.push(format!("L_sv0: setp.ge.u32 %p_d0, %r_idx, {hh}; @%p_d0 bra L_sv0e;"));
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_st, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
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
                    body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_b_st, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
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
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_ck_src, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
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
                body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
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
        body.push(format!("mul.lo.u32 %r_off, %r_idx, {t_stride}; add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_v, [%r_saddr];"));
        body.push("add.f32 %f_v, %f_v, %f_eps; add.u32 %r_saddr, %r_b_st, %r_off; st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_idx, %r_idx, 1; bra L_cp0; L_cp0e:".into());
        emit_norm_lines(&mut body, "%r_b_st", "%r_b_cn", Some("%r_b_sc"), true, "b0_c");
        emit_pull_line(&mut body, "%r_b_cn", "%r_b_sc", true, "b0_p");

        // Pull back through initial row softmax (`p * (dp - sum(dp * p))`) and store to global output.
        body.push("mov.u32 %r_i, 0;".into());
        body.push(format!("L_bsm: setp.ge.u32 %p_d0, %r_i, {h}; @%p_d0 bra L_bsme;"));
        body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_j, 0;".into());
        body.push(format!("L_bsd: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_bsde;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.lo.u32 %r_off, %r_idx, {t_stride};"));
        body.push("add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_f, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_sum, %f_v, %f_f, %f_sum; add.u32 %r_j, %r_j, 1; bra L_bsd; L_bsde:".into());
        body.push("mov.u32 %r_j, 0;".into());
        body.push(format!("L_bsw: setp.ge.u32 %p_d1, %r_j, {h}; @%p_d1 bra L_bswe;"));
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {h}, %r_j; mul.lo.u32 %r_off, %r_idx, {t_stride};"));
        body.push("add.u32 %r_saddr, %r_base, %r_off; ld.shared.f32 %f_f, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_b_ct, %r_off; ld.shared.f32 %f_v, [%r_saddr];".into());
        body.push("sub.f32 %f_v, %f_v, %f_sum; mul.f32 %f_v, %f_f, %f_v; st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_j, %r_j, 1; bra L_bsw; L_bswe: add.u32 %r_i, %r_i, 1; bra L_bsm; L_bsme:".into());
        write_matrix(&mut body, "%r_b_ct");
    }
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &["%f_eps", "%f_v", "%f_f", "%f_max", "%f_sum", "%f_den", "%f_rcp"]),
        PtxRegDecl::named(PtxType::F32, &RESULTS),
        PtxRegDecl::named(PtxType::B32, &["%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt"]),
        PtxRegDecl::named(PtxType::U32, &["%r_rows", "%r_tid", "%r_cta", "%r_m", "%r_smem_base", "%r_base", "%r_b_st", "%r_b_rw", "%r_b_cn", "%r_b_ct", "%r_b_sr", "%r_b_sc", "%r_b_ck", "%r_c", "%r_r0", "%r_rem", "%r_ck_src", "%r_i", "%r_j", "%r_idx", "%r_off", "%r_saddr", "%r_it", "%r_round", "%r_cvt"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_in", "%rd_cot", "%rd_out", "%rd_smem_tmp", "%rd_row_off", "%rd_in_row", "%rd_cot_row", "%rd_out_row", "%rd_coff", "%rd_ptr"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_d0", "%p_d1"]),
    ];
    if plan.working_in_regs {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rs", hh));
        if spec.backward {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rp", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rrw", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rcn", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rct", hh));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rsr", h));
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rsc", h));
        }
    }

    // Sinkhorn iterates `spec.iters` times in registers or shared memory without walking
    // new global memory words; state its loop-turn bound so small-matrix launches (e.g.
    // `dim = 1, iters = 20`) pass the protocol auditor's runaway-step budget.
    let sinkhorn_turns = {
        let iters = u64::from(spec.iters);
        let dim = u64::from(h);
        let dim2 = dim * dim;
        let per_step = if plan.working_in_regs { 1 } else { 6 * dim2 + 2 * dim };
        let steps = if !spec.backward {
            iters
        } else if kept > 0 {
            let k = u64::from(kept);
            let e = u64::from(every).max(1);
            k * e + iters * (e + 2)
        } else {
            iters * (iters + 2)
        };
        steps
            .saturating_mul(per_step)
            .saturating_add(if plan.working_in_regs { 0 } else { 8 * dim2 })
    };

    finalize_planned_row_kernel_turning(
        Emitter::Sinkhorn,
        facts,
        planned,
        kernel_name,
        uses_smem.then(|| "smem_sk".into()),
        reg_decls,
        body,
        sinkhorn_turns,
    )
}

/// Extended options for Stage 4 `mixed_sources` forward and backward kernels without altering
/// Aeneas-extracted [`MixedSourcesSpec`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MixedSourcesOptions {
    /// Emit the analytical backward cotangent kernel (`d_sources`, `d_query`, `d_starts_row`, plus
    /// optional `d_bias`, `d_known`, `d_state`, `d_anchor`, and `d_weights`).
    pub backward: bool,
    /// Last source `s = N - 1` is a `Partial(state, anchor)` formed on the fly as
    /// `round_io(state - anchor)`. `p_sources` holds the `N - 1` explicit sources (omitted when
    /// `N == 1`), and `p_state [R, D]` + `p_anchor [R, D]` (`io_dtype`) are passed as inputs.
    pub last_partial: bool,
    /// Forward: also emit the start-weighed stream `sum_s starts[s] * v_s` (`io_dtype` when
    /// `shifted`, else `f32`, `[R, D]`). Backward: accept its cotangent `d_stream` in that dtype.
    pub emit_stream: bool,
    /// When `> 0`, `p_query` (`[r, D]`), optional `p_bias` (`[r, n * D]`), and optional `p_known`
    /// (`[r, n]`) are compact `r = table_rows` knot tables mixed per row by `p_weights`
    /// (`[R_w, r]` f32, where `R_w` divides `R`), skipping zero knots (`w[k] == 0.0`) so `[R, D]`
    /// / `[R, n * D]` tables are never materialized in device memory. In backward, persistent CTAs
    /// accumulate deterministic partials `p_dquery [G, r, D]` and optional `p_dbias [G, r, n * D]`
    /// (zero atomics), plus per-row `p_dstarts [R, n]`, optional `p_dknown [R, n]` (`d_score`),
    /// and optional `p_dweights [R, r]` (computed over all `r` knots including zero knots).
    pub table_rows: u32,
    /// When `backward && table_rows > 0`, also emit per-row `p_dweights [R, r]` (`f32`) summing
    /// query, bias, and known contributions over ALL `r` knots (including zero knots).
    pub want_dweights: bool,
    /// When `> 0`, the leading `fixed_scores_cols <= sources` sources take their precomputed scores
    /// from `p_fixed [R, fixed_scores_cols]` (`f32`) instead of computing `q · RMSNorm(v_s)`.
    /// Backward skips `q`/`v` score cotangents on `s < fixed_scores_cols` and emits
    /// `p_dfixed [R, fixed_scores_cols]` (`f32`).
    pub fixed_scores_cols: u32,
    /// When `backward && emit_stream`, accept `p_dstream [R, D]` in `f32` even when `shifted` is true.
    pub stream_f32: bool,
    /// When `backward`, consume forward-saved FP32 statistics (`p_shares [R, n]`, plus `p_dots`
    /// and `p_inv` `[R, n - pre]` when `n > fixed_scores_cols`) instead of recomputing scores/RMS/softmax.
    /// `p_fixed` is omitted in this mode while `p_dfixed` is still emitted when `fixed_scores_cols > 0`.
    pub saved_stats: bool,
    /// When `backward`, omit `p_dstarts` output and skip unused start-gradient reductions.
    pub skip_dstarts: bool,
    /// When `!backward && emit_stream`, emit FP32 `p_out`, normalized `io_dtype` `p_stream_out`
    /// (`sum_s (starts[s] * stream_rms_inv) * v_s`), and forward statistics (`p_shares_out [R, n]`,
    /// optional `p_dots_out` + `p_inv_out [R, n - pre]`, and `p_str_inv_out [R]`).
    pub emit_stats: bool,
    /// Pass explicit sources as `explicit_n` separate `[R, D]` operands `p_src_0..` (and on
    /// backward return `explicit_n` separate `[R, D]` outputs `p_dsrc_0..`) instead of one
    /// concatenated `[R, explicit_n * D]` buffer, eliminating host/XLA concat & split copies.
    pub split_sources: bool,
    /// When `backward && emit_stream && !stream_f32`, `p_dstream` carries `d_normed` (`io_dtype`
    /// `[R, D]`) and `p_str_inv` (`f32` `[R]`) carries forward's `stream_rms_inv`; the kernel
    /// fuses the RMSNorm pullback `d_stream = sinv * d_normed - (dot(d_normed, stream) * sinv^3 / D) * stream`
    /// directly inside the multi-source backward pass.
    pub stream_norm_bwd: bool,
    /// When `stream_norm_bwd`, also emit the normalized stream `round_io(sum_s (starts[s] * sinv) * v_s)`
    /// (`io_dtype` `[R, D]`) as a trailing output `p_normed_out` so callers reuse it for adapter
    /// weight gradients without re-reading sources or checkpointing it from forward.
    pub emit_normed: bool,
}

impl MixedSourcesOptions {
    pub const fn is_table_folded(self) -> bool {
        self.table_rows > 0
    }

    /// Single source of truth for active backward reductions `(need_score, need_dv, need_dsh, need_dsd)`
    /// shared across layout sizing, general & `fast_r1` PTX emission, and CM02 cost pricing.
    pub(crate) const fn active_bwd_reductions(
        self,
        spec: MixedSourcesSpec,
    ) -> (bool, bool, bool, bool) {
        let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
        let need_score_red = !self.saved_stats && spec.sources > self.fixed_scores_cols;
        let need_dv_red = self.backward && (!is_anchored || !self.skip_dstarts);
        let need_dsh_red = self.backward && is_anchored;
        let need_dsd_red = self.backward && self.emit_stream && !self.skip_dstarts;
        (need_score_red, need_dv_red, need_dsh_red, need_dsd_red)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MixedSourcesSmemLayout {
    shares_off: u32,
    sinv_off: u32,
    w_off: u32,
    dw_off: u32,
    dw_k_tile: u32,
    q_stage_off: u32,
    q_stage_cols: u32,
    batched_red_off: u32,
    batched_red_slots: u32,
    dq_acc_off: u32,
    db_acc_off: u32,
    bias_cache_off: u32,
    dout_cache_off: u32,
    dstr_cache_off: u32,
    v_cache_off: u32,
    pub(crate) fast_r1_cols: u32,
    pub(crate) fast_r1_vlen: u32,
    pub(crate) fast_r1_reg: bool,
    pub(crate) fast_fwd_reg: bool,
    pub(crate) has_bias_cache: bool,
    pub(crate) fwd_persist_ctas: u32,
    pub(crate) has_db_acc: bool,
    pub(crate) has_cot_cache: bool,
    pub(crate) has_dstr_cache: bool,
    pub(crate) has_v_cache: bool,
}

/// Per-thread register estimate for register-resident `fast_fwd_reg` / `fast_r1_reg` schedules,
/// derived from the vector width (`vlen in {4, 8}`), live packed source registers (`sources * vlen/2`),
/// and fused stream-RMSNorm backward state (`stream_norm_bwd`).
pub(crate) const fn mixed_sources_fast_reg_est(
    opts: MixedSourcesOptions,
    sources: u32,
    vlen: u32,
) -> u32 {
    let base = if opts.backward {
        let saved_skip = (opts.saved_stats && opts.skip_dstarts) as u32;
        if vlen == 8 {
            96 + 8 * opts.stream_norm_bwd as u32 - 8 * saved_skip
        } else {
            52 + 8 * opts.stream_norm_bwd as u32 - 4 * saved_skip
        }
    } else if vlen == 8 {
        56
    } else {
        40
    };
    base + sources.saturating_mul(vlen / 2)
}

/// Conservative per-thread register estimate for [`emit_mixed_sources_ptx_with_options`],
/// shared by layout/occupancy validation and CM02 row thread selection.
pub(crate) const fn mixed_sources_est_regs(opts: MixedSourcesOptions) -> u32 {
    if opts.backward && opts.table_rows == 1 && !opts.want_dweights {
        96
    } else if opts.backward && opts.want_dweights {
        // Multi-knot `want_dweights` backward with stream/partial/known/valid live state requires
        // ~136 regs on Blackwell `ptxas` (`> 128`), so cap at `<= 256` threads/block (1 CTA/SM) for 0 spills.
        136
    } else if opts.backward && opts.is_table_folded() {
        112
    } else if opts.backward {
        80
    } else {
        56
    }
}

pub(crate) fn validate_mixed_sources_layout(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, MixedSourcesSmemLayout), RowSpecError> {
    if opts.want_dweights && (!opts.backward || opts.table_rows == 0) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let explicit_n = if opts.last_partial {
        spec.sources.saturating_sub(1)
    } else {
        spec.sources
    };
    if opts.fixed_scores_cols > spec.sources
        || (opts.stream_f32 && !(opts.emit_stream && opts.backward))
        || ((opts.saved_stats || opts.skip_dstarts) && !opts.backward)
        || (opts.emit_stats && (opts.backward || !opts.emit_stream))
        || (opts.split_sources && explicit_n == 0)
        || (opts.stream_norm_bwd && !(opts.backward && opts.emit_stream && !opts.stream_f32))
        || (opts.emit_normed && !opts.stream_norm_bwd)
    {
        return Err(RowSpecError::InvalidChainConfig);
    }
    let mut plan = validate_mixed_sources_spec(spec, facts)?;
    // Use `est_regs` strictly for multi-CTA occupancy (`fits_two`) and cost-model ranking, never
    // to reject legal explicit `threads_per_block` launches that fit within hardware register limits.
    let est_regs = mixed_sources_est_regs(opts);
    let mut head = rime_cute::SmemStorage::new(1).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    head.tile(1, plan.reduce_scratch_bytes, 1)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    // Keep exact `2` (fwd) / `4` (fwd+emit_stats) / `8` (bwd) slots: slot 0 holds `scores -> shares`
    // in place, slot 1 caches `p_starts`, slots 2..3 hold `inv`/`dot`, and backward `d_score`
    // reuses retired `dsh` (slot 4).
    let src_slots: u32 = if opts.backward {
        8
    } else if opts.emit_stats {
        4
    } else {
        2
    };
    let shares_off = head
        .tile(spec.sources, src_slots, 4)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let sinv_off = if opts.emit_stats || opts.stream_norm_bwd {
        head.tile(1, 1, 4)
            .map_err(|_| RowSpecError::SmemBudgetInsufficient)?
    } else {
        0
    };
    if !opts.is_table_folded() {
        if facts.block_registers / plan.threads_per_block < est_regs {
            return Err(RowSpecError::InvalidThreadsPerBlock);
        }
        let mut aligned =
            rime_cute::SmemStorage::new(128).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
        aligned
            .overlay(head)
            .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
        let total = aligned.bytes();
        if total > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        plan.stage_smem_bytes = total - shares_off;
        plan.total_smem_bytes = total;
        let fits_two = total <= facts.max_smem_bytes / 2
            && plan.threads_per_block <= 512
            && plan.threads_per_block * 2 <= facts.resident_threads
            && est_regs <= facts.block_registers / (plan.threads_per_block * 2);
        plan.min_cta_per_sm = if fits_two { 2 } else { 1 };
        return Ok((
            plan,
            MixedSourcesSmemLayout {
                shares_off,
                sinv_off,
                w_off: 0,
                dw_off: 0,
                dw_k_tile: 0,
                q_stage_off: 0,
                q_stage_cols: 0,
                batched_red_off: 0,
                batched_red_slots: 0,
                dq_acc_off: 0,
                db_acc_off: 0,
                bias_cache_off: 0,
                dout_cache_off: 0,
                dstr_cache_off: 0,
                v_cache_off: 0,
                fast_r1_cols: 0,
                fast_r1_vlen: 0,
                fast_r1_reg: false,
                fast_fwd_reg: false,
                has_bias_cache: false,
                fwd_persist_ctas: 0,
                has_db_acc: false,
                has_cot_cache: false,
                has_dstr_cache: false,
                has_v_cache: false,
            },
        ));
    }

    let r = opts.table_rows;
    let w_off = head
        .tile(r, 1, 4)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let mut smem =
        rime_cute::SmemStorage::new(128).map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    smem.overlay(head)
        .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
    let after_w = smem.bytes();
    if after_w > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }

    let two_cta_cap = (facts.smem_per_sm / 2).saturating_sub(facts.reserved_smem_per_cta);
    let half_cap = two_cta_cap.min(facts.max_smem_bytes / 2);
    let (dw_off, dw_k_tile) = if opts.want_dweights {
        let per_k_bytes = plan
            .threads_per_block
            .checked_mul(4)
            .ok_or(RowSpecError::SmemBudgetInsufficient)?;
        let half_k = half_cap.saturating_sub(after_w) / per_k_bytes;
        let full_k = facts.max_smem_bytes.saturating_sub(after_w) / per_k_bytes;
        let k_tile = if half_k >= r {
            r
        } else if half_k >= 8 {
            half_k.min(r)
        } else {
            full_k.min(r)
        };
        if k_tile == 0 {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        let off = smem
            .tile(k_tile, plan.threads_per_block, 4)
            .map_err(|_| RowSpecError::SmemBudgetInsufficient)?;
        if smem.bytes() > facts.max_smem_bytes {
            return Err(RowSpecError::SmemBudgetInsufficient);
        }
        (off, k_tile)
    } else {
        (after_w, 0)
    };

    let after_dw = smem.bytes();
    let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
    let mut batched_red_off = 0u32;
    let mut batched_red_slots = 0u32;
    let mut dq_acc_off = 0u32;
    let mut db_acc_off = 0u32;
    let mut bias_cache_off = 0u32;
    let mut dout_cache_off = 0u32;
    let mut dstr_cache_off = 0u32;
    let mut v_cache_off = 0u32;
    let mut fast_r1_cols = 0u32;
    let mut fast_r1_vlen = 0u32;
    let mut fast_r1_reg = false;
    let mut fast_fwd_reg = false;
    let mut has_bias_cache = false;
    let mut fwd_persist_ctas = 0u32;
    let mut has_db_acc = false;
    let mut has_cot_cache = false;
    let mut has_dstr_cache = false;
    let mut has_v_cache = false;

    let reg_vlen: u32 = if spec.row_width_hint > 0
        && matches!(spec.io_dtype, ReductionIoDType::Bf16 | ReductionIoDType::F16)
    {
        if spec.row_width_hint.is_multiple_of(8)
            && spec.row_width_hint > plan.threads_per_block.saturating_mul(4)
            && spec.row_width_hint <= plan.threads_per_block.saturating_mul(8)
        {
            8
        } else if spec.row_width_hint.is_multiple_of(4)
            && spec.row_width_hint <= plan.threads_per_block.saturating_mul(4)
        {
            4
        } else {
            0
        }
    } else {
        0
    };
    let reg_slab_cols = plan.threads_per_block.saturating_mul(reg_vlen);

    // Persistent 1-vector-per-thread register-resident forward path (`!backward`, `r == 1`,
    // `vlen in {4, 8}`, BF16/F16): caches `q` in registers, `starts` and (when fitting within
    // `half_cap`) bank-conflict-free `bias` in SMEM once per persistent CTA, front-loads all
    // sources once with 64-bit (`vlen=4`) or 128-bit (`vlen=8`) loads, reduces scores + optional
    // `stream_rms_inv` in 1 barrier, and writes `out` + `stream_out` (and optional stats) with
    // zero global `q`/`bias` re-reads across persistent rows. Eligibility is derived directly
    // from the target's register file and shared-memory budget.
    let fwd_reg_est = if reg_vlen > 0 {
        mixed_sources_fast_reg_est(opts, spec.sources, reg_vlen)
    } else {
        u32::MAX
    };
    let fast_fwd_reg_eligible = !opts.backward
        && r == 1
        && reg_vlen > 0
        && spec.sources <= 32
        && fwd_reg_est <= (facts.block_registers / plan.threads_per_block).min(facts.thread_registers);
    if fast_fwd_reg_eligible {
        let fwd_slots = spec.sources * 2 + u32::from(opts.emit_stats);
        let mut cand = smem;
        if let Ok(red_off) = cand.tile(plan.warps_per_block, fwd_slots, 4)
            && cand.bytes() <= half_cap
        {
            smem = cand;
            batched_red_off = red_off;
            batched_red_slots = fwd_slots;
            fast_r1_cols = spec.row_width_hint;
            fast_r1_vlen = reg_vlen;
            fast_fwd_reg = true;
            if is_anchored {
                let mut cand_b = smem;
                if let Ok(bc_off) = cand_b.tile(spec.sources, reg_slab_cols, 4)
                    && cand_b.bytes() <= half_cap
                {
                    smem = cand_b;
                    bias_cache_off = bc_off;
                    has_bias_cache = true;
                }
            }
        }
    }

    // 1-vector-per-thread register-resident persistent `r == 1` backward path (`vlen in {4, 8}`,
    // BF16/F16): caches `bias` once per CTA in bank-conflict-free SMEM, accumulates `d_bias` in
    // SMEM (zero global RMWs, zero spills), and holds `q`, `dq`, packed `v`, `dout` (and optional
    // `d_normed`) in thread registers. Eligibility is derived from target registers (retaining
    // 2 CTAs/SM without spilling) and SMEM capacity (`half_cap`).
    let (need_score_red, need_dv_red, need_dsh_red, need_dsd_red) = opts.active_bwd_reductions(spec);
    let snb_dsd_extra = u32::from(opts.stream_norm_bwd && need_dsd_red);
    let slots = (2 * u32::from(need_score_red)
        + u32::from(need_dv_red)
        + u32::from(need_dsh_red)
        + u32::from(need_dsd_red)
        + snb_dsd_extra)
    .max(1);
    let bwd_reg_est = if reg_vlen > 0 {
        mixed_sources_fast_reg_est(opts, spec.sources, reg_vlen)
    } else {
        u32::MAX
    };
    let bwd_reg_cap = (facts.block_registers / plan.threads_per_block).min(facts.thread_registers);
    let bwd_fits_two_regs = plan.threads_per_block <= 512
        && plan.threads_per_block * 2 <= facts.resident_threads
        && bwd_reg_est
            <= (facts.block_registers / (plan.threads_per_block * 2)).min(facts.thread_registers);
    let fast_r1_reg_eligible = opts.backward
        && r == 1
        && !opts.want_dweights
        && reg_vlen > 0
        && spec.sources <= 32
        && bwd_reg_est <= bwd_reg_cap;
    if fast_r1_reg_eligible {
        let total_red_slots = spec.sources * slots + u32::from(opts.stream_norm_bwd);
        let mut cand = smem;
        if let Ok(red_off) = cand.tile(plan.warps_per_block, total_red_slots, 4) {
            let chosen = if !is_anchored {
                (cand.bytes() <= facts.max_smem_bytes).then_some((cand, 0u32, 0u32, false, false))
            } else {
                let mut cand_both = cand;
                let both = cand_both
                    .tile(spec.sources, reg_slab_cols, 4)
                    .ok()
                    .and_then(|bc| {
                        cand_both
                            .tile(spec.sources, reg_slab_cols, 4)
                            .ok()
                            .map(|db| (cand_both, bc, db, true, true))
                    });
                let mut cand_db = cand;
                let db_only = cand_db
                    .tile(spec.sources, reg_slab_cols, 4)
                    .ok()
                    .map(|db| (cand_db, 0u32, db, false, true));
                // Prefer 2-CTA/SM residency (with `bias_cache` first, else L2-streamed `bias` +
                // SMEM `db_acc`), then 1-CTA/SM with `bias_cache`, then 1-CTA/SM with `db_acc` only.
                both.filter(|(c, ..)| bwd_fits_two_regs && c.bytes() <= half_cap)
                    .or_else(|| db_only.filter(|(c, ..)| bwd_fits_two_regs && c.bytes() <= half_cap))
                    .or_else(|| both.filter(|(c, ..)| c.bytes() <= facts.max_smem_bytes))
                    .or_else(|| db_only.filter(|(c, ..)| c.bytes() <= facts.max_smem_bytes))
            };
            if let Some((next_smem, bc_off, db_off, bc_ok, db_ok)) = chosen {
                smem = next_smem;
                batched_red_off = red_off;
                batched_red_slots = slots;
                bias_cache_off = bc_off;
                db_acc_off = db_off;
                has_bias_cache = bc_ok;
                has_db_acc = db_ok;
                fast_r1_cols = spec.row_width_hint;
                fast_r1_vlen = reg_vlen;
                fast_r1_reg = true;
            }
        }
    }

    let (q_stage_off, q_stage_cols) = if !fast_r1_reg && !fast_fwd_reg && spec.row_width_hint > 0 {
        let cap = if after_dw <= half_cap {
            half_cap
        } else {
            facts.max_smem_bytes
        };
        let mut with_q = smem;
        if let Ok(off) = with_q.tile(1, spec.row_width_hint, 4)
            && with_q.bytes() <= cap
        {
            smem = with_q;
            (off, spec.row_width_hint)
        } else {
            (after_dw, 0)
        }
    } else {
        (after_dw, 0)
    };

    // Fast persistent `r == 1` backward path (`!want_dweights`) for wider rows or larger source
    // counts (including `stream_norm_bwd` + `emit_normed`): reserve batched 1-barrier warp-reduction
    // scratch, SMEM `d_q` / `d_bias` accumulators, and per-row SMEM caches within `half_cap`.
    let fast_r1_eligible = !fast_r1_reg
        && opts.backward
        && r == 1
        && !opts.want_dweights
        && q_stage_cols > 0
        && q_stage_cols.is_multiple_of(4)
        && spec.sources <= 32;
    if fast_r1_eligible {
        let total_red_slots = spec.sources * slots + u32::from(opts.stream_norm_bwd);
        let mut cand = smem;
        let base_ok = cand
            .tile(plan.warps_per_block, total_red_slots, 4)
            .ok()
            .and_then(|red_off| {
                cand.tile(1, q_stage_cols, 4).ok().and_then(|dq_off| {
                    if opts.stream_norm_bwd {
                        cand.tile(1, q_stage_cols, 4)
                            .ok()
                            .map(|sc_off| (red_off, dq_off, Some(sc_off)))
                    } else {
                        Some((red_off, dq_off, None))
                    }
                })
            });
        if let Some((red_off, dq_off, snb_sc_off)) = base_ok
            && cand.bytes() <= half_cap
        {
            smem = cand;
            batched_red_off = red_off;
            batched_red_slots = slots;
            dq_acc_off = dq_off;
            fast_r1_cols = q_stage_cols;
            if let Some(sc_off) = snb_sc_off {
                dstr_cache_off = sc_off;
                has_dstr_cache = true;
            }
            if is_anchored {
                let mut cand_db = smem;
                if let Ok(db_off) = cand_db.tile(spec.sources, q_stage_cols, 4)
                    && cand_db.bytes() <= half_cap
                {
                    smem = cand_db;
                    db_acc_off = db_off;
                    has_db_acc = true;
                }
            }
            // Per-row SMEM caches for `dout` (+ `dstream` when non-`stream_norm_bwd` Pass 1 reads it)
            // and `v_s[0..n_src]` so each row reads HBM once across Pass 1 and Pass 2.
            let dout_eb = if spec.shifted { spec.io_dtype.element_bytes() } else { 4 };
            let dstr_eb = if opts.stream_f32 || !spec.shifted {
                4
            } else {
                spec.io_dtype.element_bytes()
            };
            let stage_dstr = !opts.stream_norm_bwd && need_dsd_red;
            let mut cand_cot = smem;
            if let Ok(do_off) = cand_cot.tile(1, q_stage_cols, dout_eb) {
                let ds_ok = if stage_dstr {
                    cand_cot.tile(1, q_stage_cols, dstr_eb).ok()
                } else {
                    Some(0)
                };
                if let Some(ds_off) = ds_ok
                    && cand_cot.bytes() <= half_cap
                {
                    smem = cand_cot;
                    dout_cache_off = do_off;
                    if stage_dstr {
                        dstr_cache_off = ds_off;
                        has_dstr_cache = true;
                    }
                    has_cot_cache = true;
                }
            }
            let mut cand_v = smem;
            if let Ok(vc_off) = cand_v.tile(spec.sources, q_stage_cols, spec.io_dtype.element_bytes())
                && cand_v.bytes() <= half_cap
            {
                smem = cand_v;
                v_cache_off = vc_off;
                has_v_cache = true;
            }
        }
    }

    let total = smem.bytes();
    if total > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    plan.stage_smem_bytes = total - shares_off;
    plan.total_smem_bytes = total;
    let eff_est_regs = if fast_fwd_reg || fast_r1_reg {
        mixed_sources_fast_reg_est(opts, spec.sources, fast_r1_vlen)
    } else {
        est_regs
    };
    if facts.block_registers / plan.threads_per_block < eff_est_regs {
        return Err(RowSpecError::InvalidThreadsPerBlock);
    }
    if fast_fwd_reg {
        let smem_per_cta = total.saturating_add(facts.reserved_smem_per_cta).max(1);
        let max_by_smem = facts.smem_per_sm / smem_per_cta;
        let max_by_thr = facts.resident_threads / plan.threads_per_block;
        let max_by_reg = facts.block_registers / (plan.threads_per_block * eff_est_regs);
        plan.min_cta_per_sm = max_by_smem
            .min(max_by_thr)
            .min(max_by_reg)
            .min(facts.resident_blocks)
            .max(1);
        fwd_persist_ctas = facts.multiprocessors.saturating_mul(plan.min_cta_per_sm.max(2));
    } else {
        let fits_two = total <= half_cap
            && plan.threads_per_block <= 512
            && plan.threads_per_block * 2 <= facts.resident_threads
            && eff_est_regs <= facts.block_registers / (plan.threads_per_block * 2);
        plan.min_cta_per_sm = if fits_two { 2 } else { 1 };
    }
    Ok((
        plan,
        MixedSourcesSmemLayout {
            shares_off,
            sinv_off,
            w_off,
            dw_off,
            dw_k_tile,
            q_stage_off,
            q_stage_cols,
            batched_red_off,
            batched_red_slots,
            dq_acc_off,
            db_acc_off,
            bias_cache_off,
            dout_cache_off,
            dstr_cache_off,
            v_cache_off,
            fast_r1_cols,
            fast_r1_vlen,
            fast_r1_reg,
            fast_fwd_reg,
            has_bias_cache,
            fwd_persist_ctas,
            has_db_acc,
            has_cot_cache,
            has_dstr_cache,
            has_v_cache,
        },
    ))
}

/// Emits fused LoopRes+ multi-source depth read (`anchored` or `mixture`):
/// computes per-source squares and query dots in Pass 1, exact RMS-scaled softmax / anchored
/// `n * softmax` shares in SMEM, and weighted departure (+ optional shifted state add) in Pass 2.
pub fn emit_mixed_sources_ptx(spec: MixedSourcesSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_mixed_sources_ptx_with_options(spec, MixedSourcesOptions::default(), facts)
}

fn plan_mixed_sources_inner(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, MixedSourcesSmemLayout, PlannedRowKernel), RowSpecError> {
    let (plan, layout) = validate_mixed_sources_layout(spec, opts, facts)?;
    let n_src = spec.sources;
    let explicit_n = if opts.last_partial { n_src - 1 } else { n_src };
    let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
    let table_folded = opts.is_table_folded();
    let r = opts.table_rows;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;

    // Identify which device arg carries `[R, ...]` and `[..., D]` (handles `explicit_n == 0`
    // together with `table_folded`, where `p_weights` is `[R_w, r]` and `p_query` is `[r, D]`,
    // so `p_state [R, D]` is the canonical row/col carrier).
    let weights_arg: Option<u8> = if table_folded {
        Some(if explicit_n == 0 {
            0
        } else if opts.split_sources {
            u8::try_from(explicit_n).map_err(|_| RowSpecError::InvalidStreamCount)?
        } else {
            1
        })
    } else {
        None
    };
    let row_dim_arg: u8 = if explicit_n > 0 || !table_folded {
        0
    } else {
        3 + u8::from(is_anchored) + u8::from(spec.has_known) + u8::from(spec.has_valid)
    };
    let eq_r = DimConstraint::EqArgDim { arg: row_dim_arg, dim: 0 };
    let (cols_dim, nd_dim, p_cols_rule) = if explicit_n > 0 && opts.split_sources {
        let n_u16 = u16::try_from(n_src).map_err(|_| RowSpecError::InvalidStreamCount)?;
        (
            DimConstraint::EqArgDim { arg: 0, dim: 1 },
            if n_src == 1 {
                DimConstraint::EqArgDim { arg: 0, dim: 1 }
            } else {
                DimConstraint::MulDivArgDim { arg: 0, dim: 1, mul: n_u16, div: 1 }
            },
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        )
    } else if explicit_n > 0 {
        let exp_u16 = u16::try_from(explicit_n).map_err(|_| RowSpecError::InvalidStreamCount)?;
        let n_u16 = u16::try_from(n_src).map_err(|_| RowSpecError::InvalidStreamCount)?;
        (
            DimConstraint::DivArgDim { arg: 0, dim: 1, div: exp_u16 },
            if explicit_n == n_src {
                DimConstraint::EqArgDim { arg: 0, dim: 1 }
            } else {
                DimConstraint::MulDivArgDim { arg: 0, dim: 1, mul: n_u16, div: exp_u16 }
            },
            ScalarParamRule::EqArgDiv { arg: 0, dim: 1, div: explicit_n },
        )
    } else {
        // `last_partial && sources == 1`: `p_query` (non-folded) or `p_state` (folded) is `[R, D]`.
        (
            DimConstraint::EqArgDim { arg: row_dim_arg, dim: 1 },
            DimConstraint::EqArgDim { arg: row_dim_arg, dim: 1 },
            ScalarParamRule::EqArgDim { arg: row_dim_arg, dim: 1 },
        )
    };
    let same_src_dtype = (explicit_n > 0).then_some(0);
    let r_row_constraint = match weights_arg {
        Some(wa) => DimConstraint::MultipleOfArgDim { arg: wa, dim: 0 },
        None => d_any,
    };

    let mut params = Vec::new();
    let mut arg_specs = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    if explicit_n > 0 && opts.split_sources {
        for s in 0..explicit_n {
            params.push(PtxParam { name: format!("p_src_{s}"), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: if s == 0 {
                    [r_row_constraint, d_any, d_any, d_any, d_any]
                } else {
                    [eq_r, cols_dim, d_any, d_any, d_any]
                },
                same_dtype_as_arg: (s > 0).then_some(0),
            });
        }
    } else if explicit_n > 0 {
        params.push(PtxParam { name: "p_sources".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [r_row_constraint, DimConstraint::MultipleOf(explicit_n), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    if table_folded {
        params.push(PtxParam { name: "p_weights".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [d_any, DimConstraint::Fixed(r.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    params.push(PtxParam { name: "p_query".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    scalar_rules.push(ScalarParamRule::Any);
    arg_specs.push(FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: if table_folded {
            [DimConstraint::Fixed(r.into()), cols_dim, d_any, d_any, d_any]
        } else if explicit_n > 0 {
            [eq_r, cols_dim, d_any, d_any, d_any]
        } else {
            [d_any, d_any, d_any, d_any, d_any]
        },
        same_dtype_as_arg: None,
    });
    params.push(PtxParam { name: "p_starts".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    scalar_rules.push(ScalarParamRule::Any);
    arg_specs.push(FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(1),
        dims: [DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    });

    if is_anchored {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [
                if table_folded { DimConstraint::Fixed(r.into()) } else { eq_r },
                nd_dim,
                d_any,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        });
    }
    if spec.has_known {
        params.push(PtxParam { name: "p_known".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [
                if table_folded { DimConstraint::Fixed(r.into()) } else { eq_r },
                DimConstraint::Fixed(n_src.into()),
                d_any,
                d_any,
                d_any,
            ],
            same_dtype_as_arg: None,
        });
    }
    if spec.has_valid {
        params.push(PtxParam { name: "p_valid".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    let has_state = spec.shifted || opts.last_partial;
    let state_arg_idx = has_state.then_some(arg_specs.len() as u8);
    if has_state {
        let state_is_carrier = explicit_n == 0 && table_folded;
        params.push(PtxParam { name: "p_state".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: if state_is_carrier {
                [r_row_constraint, d_any, d_any, d_any, d_any]
            } else {
                [eq_r, cols_dim, d_any, d_any, d_any]
            },
            same_dtype_as_arg: same_src_dtype,
        });
    }
    if opts.last_partial {
        params.push(PtxParam { name: "p_anchor".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, cols_dim, d_any, d_any, d_any],
            same_dtype_as_arg: same_src_dtype.or(state_arg_idx),
        });
    }
    if opts.fixed_scores_cols > 0 && !opts.saved_stats {
        params.push(PtxParam { name: "p_fixed".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::Fixed(opts.fixed_scores_cols.into()), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
    }

    let io_same = same_src_dtype.or(state_arg_idx);
    let mut ret_specs = Vec::new();
    let mut dq_ret_idx = 0u8;
    if !opts.backward {
        let out_is_io = spec.shifted && !opts.emit_stats;
        let out_mask = if out_is_io { io_mask } else { f32_mask };
        params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: out_mask,
            rank: Some(2),
            dims: [eq_r, cols_dim, d_any, d_any, d_any],
            same_dtype_as_arg: if out_is_io { io_same } else { None },
        });
        if opts.emit_stream {
            let str_is_io = opts.emit_stats || spec.shifted;
            params.push(PtxParam { name: "p_stream_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: if str_is_io { io_mask } else { f32_mask },
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: if str_is_io { io_same } else { None },
            });
        }
        if opts.emit_stats {
            params.push(PtxParam { name: "p_shares_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            let tail_n = n_src - opts.fixed_scores_cols;
            if tail_n > 0 {
                for name in ["p_dots_out", "p_inv_out"] {
                    params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
                    param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
                    scalar_rules.push(ScalarParamRule::Any);
                    ret_specs.push(FormalBufferSpec {
                        dtype_mask: f32_mask,
                        rank: Some(2),
                        dims: [eq_r, DimConstraint::Fixed(tail_n.into()), d_any, d_any, d_any],
                        same_dtype_as_arg: None,
                    });
                }
            }
            params.push(PtxParam { name: "p_str_inv_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(1),
                dims: [eq_r, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
    } else {
        // Backward cotangent inputs.
        let dout_mask = if spec.shifted { io_mask } else { f32_mask };
        params.push(PtxParam { name: "p_dout".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec {
            dtype_mask: dout_mask,
            rank: Some(2),
            dims: [eq_r, cols_dim, d_any, d_any, d_any],
            same_dtype_as_arg: if spec.shifted { io_same } else { None },
        });
        if opts.emit_stream {
            let dstr_f32 = !opts.stream_norm_bwd && (opts.stream_f32 || !spec.shifted);
            params.push(PtxParam { name: "p_dstream".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: if dstr_f32 { f32_mask } else { io_mask },
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: if dstr_f32 { None } else { io_same },
            });
            if opts.stream_norm_bwd {
                params.push(PtxParam { name: "p_str_inv".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
                param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
                scalar_rules.push(ScalarParamRule::Any);
                arg_specs.push(FormalBufferSpec {
                    dtype_mask: f32_mask,
                    rank: Some(1),
                    dims: [eq_r, d_any, d_any, d_any, d_any],
                    same_dtype_as_arg: None,
                });
            }
        }
        if opts.saved_stats {
            params.push(PtxParam { name: "p_shares".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            arg_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            let tail_n = n_src - opts.fixed_scores_cols;
            if tail_n > 0 {
                for name in ["p_dots", "p_inv"] {
                    params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
                    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
                    scalar_rules.push(ScalarParamRule::Any);
                    arg_specs.push(FormalBufferSpec {
                        dtype_mask: f32_mask,
                        rank: Some(2),
                        dims: [eq_r, DimConstraint::Fixed(tail_n.into()), d_any, d_any, d_any],
                        same_dtype_as_arg: None,
                    });
                }
            }
        }
        // Backward cotangent outputs.
        if explicit_n > 0 && opts.split_sources {
            for s in 0..explicit_n {
                params.push(PtxParam { name: format!("p_dsrc_{s}"), kind: PtxParamKind::Scalar(PtxType::U64) });
                param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
                scalar_rules.push(ScalarParamRule::Any);
                ret_specs.push(FormalBufferSpec {
                    dtype_mask: io_mask,
                    rank: Some(2),
                    dims: [eq_r, cols_dim, d_any, d_any, d_any],
                    same_dtype_as_arg: Some(0),
                });
            }
        } else if explicit_n > 0 {
            params.push(PtxParam { name: "p_dsources".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::EqArgDim { arg: 0, dim: 1 }, d_any, d_any, d_any],
                same_dtype_as_arg: Some(0),
            });
        }
        dq_ret_idx = ret_specs.len() as u8;
        params.push(PtxParam { name: "p_dquery".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(dq_ret_idx));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(if table_folded {
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [d_any, DimConstraint::Fixed(r.into()), cols_dim, d_any, d_any],
                same_dtype_as_arg: None,
            }
        } else {
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            }
        });
        if !opts.skip_dstarts {
            params.push(PtxParam { name: "p_dstarts".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        if is_anchored {
            params.push(PtxParam { name: "p_dbias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(if table_folded {
                FormalBufferSpec {
                    dtype_mask: f32_mask,
                    rank: Some(3),
                    dims: [
                        DimConstraint::EqRetDim { ret: dq_ret_idx, dim: 0 },
                        DimConstraint::Fixed(r.into()),
                        nd_dim,
                        d_any,
                        d_any,
                    ],
                    same_dtype_as_arg: None,
                }
            } else {
                FormalBufferSpec {
                    dtype_mask: f32_mask,
                    rank: Some(2),
                    dims: [eq_r, nd_dim, d_any, d_any, d_any],
                    same_dtype_as_arg: None,
                }
            });
        }
        if spec.has_known {
            params.push(PtxParam { name: "p_dknown".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(n_src.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        if has_state {
            params.push(PtxParam { name: "p_dstate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: io_same,
            });
        }
        if opts.last_partial {
            params.push(PtxParam { name: "p_danchor".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: io_same,
            });
        }
        if opts.want_dweights {
            params.push(PtxParam { name: "p_dweights".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(r.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        if opts.fixed_scores_cols > 0 {
            params.push(PtxParam { name: "p_dfixed".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_r, DimConstraint::Fixed(opts.fixed_scores_cols.into()), d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
        }
        if opts.emit_normed {
            params.push(PtxParam { name: "p_normed_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            scalar_rules.push(ScalarParamRule::Any);
            ret_specs.push(FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(2),
                dims: [eq_r, cols_dim, d_any, d_any, d_any],
                same_dtype_as_arg: io_same,
            });
        }
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: row_dim_arg, dim: 0 },
        p_cols_rule,
    ]);
    if let Some(wa) = weights_arg {
        params.push(PtxParam { name: "p_weight_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: wa, dim: 0 });
    }
    params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });
    param_roles.push(FormalParamRole::ScalarF32);
    scalar_rules.push(ScalarParamRule::Any);

    let grid_x = if opts.backward && table_folded {
        GridDimRule::EqRetDim { ret: dq_ret_idx, dim: 0 }
    } else if layout.fast_fwd_reg {
        GridDimRule::CeilDivArgDimClamped {
            arg: row_dim_arg,
            dim: 0,
            div: 1,
            mul: 1,
            max: layout.fwd_persist_ctas,
        }
    } else {
        GridDimRule::EqArgDim { arg: row_dim_arg, dim: 0 }
    };

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: plan.threads_per_block,
        grid_rules: [grid_x, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
    });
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
    Ok((plan, layout, planned))
}

/// Plans a Stage 4 LoopRes+ multi-source depth read kernel without emitting PTX or auditing.
pub fn plan_mixed_sources_with_facts(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mixed_sources_with_options(spec, MixedSourcesOptions::default(), facts)
}

/// Plans a Stage 4 LoopRes+ multi-source depth read (forward/backward, optional `Partial(state, anchor)`,
/// optional start-weighed stream output/cotangent, optional table-folded query/bias/known) without emitting PTX.
pub fn plan_mixed_sources_with_options(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_mixed_sources_inner(spec, opts, facts).map(|(_, _, planned)| planned)
}

pub fn emit_mixed_sources_ptx_with_facts(
    spec: MixedSourcesSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_mixed_sources_ptx_with_options(spec, MixedSourcesOptions::default(), facts)
}

/// Emits a certified Stage 4 LoopRes+ multi-source depth read kernel (forward or backward, with
/// optional `Partial(state, anchor)` last source, optional start-weighed stream output/cotangent,
/// and optional table-folded query/bias/known with sparse non-zero knot skipping).
pub fn emit_mixed_sources_ptx_with_options(
    spec: MixedSourcesSpec,
    opts: MixedSourcesOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, layout, planned) = plan_mixed_sources_inner(spec, opts, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let stride = plan.threads_per_block;
    let n_src = spec.sources;
    let explicit_n = if opts.last_partial { n_src - 1 } else { n_src };
    let is_anchored = matches!(spec.kind, MixedSourcesKind::Anchored);
    let has_state = spec.shifted || opts.last_partial;
    let table_folded = opts.is_table_folded();
    let r = opts.table_rows;
    let pre = opts.fixed_scores_cols;
    let dstr_f32 = !opts.stream_norm_bwd && (opts.stream_f32 || !spec.shifted);
    let persistent = opts.backward && table_folded;
    let row_loop = persistent || layout.fast_fwd_reg;
    let shares_smem_off = layout.shares_off;

    let mut ext = String::new();
    if opts.backward {
        ext.push_str("_bwd");
    }
    if opts.last_partial {
        ext.push_str("_part");
    }
    if opts.emit_stream {
        ext.push_str("_str");
    }
    if table_folded {
        ext.push_str(&format!("_tbl{r}"));
    }
    if opts.want_dweights {
        ext.push_str("_dw");
    }
    if pre > 0 {
        ext.push_str(&format!("_pre{pre}"));
    }
    if opts.stream_f32 {
        ext.push_str("_sf32");
    }
    if opts.saved_stats {
        ext.push_str("_ss");
    }
    if opts.skip_dstarts {
        ext.push_str("_nds");
    }
    if opts.emit_stats {
        ext.push_str("_es");
    }
    if opts.split_sources {
        ext.push_str("_sp");
    }
    if opts.stream_norm_bwd {
        ext.push_str("_snb");
    }
    if opts.emit_normed {
        ext.push_str("_en");
    }
    if layout.fast_r1_cols > 0 {
        if layout.fast_fwd_reg {
            ext.push_str(&format!(
                "_ffwd{}_v{}_bc{}_t{}_mc{}",
                layout.fast_r1_cols,
                layout.fast_r1_vlen,
                u8::from(layout.has_bias_cache),
                stride,
                plan.min_cta_per_sm
            ));
        } else if layout.fast_r1_reg {
            ext.push_str(&format!(
                "_fr1r{}_v{}_bc{}_t{}_mc{}",
                layout.fast_r1_cols,
                layout.fast_r1_vlen,
                u8::from(layout.has_bias_cache),
                stride,
                plan.min_cta_per_sm
            ));
        } else {
            ext.push_str(&format!(
                "_fr1c{}_db{}_cc{}_dc{}_vc{}_t{}_mc{}",
                layout.fast_r1_cols,
                u8::from(layout.has_db_acc),
                u8::from(layout.has_cot_cache),
                u8::from(layout.has_dstr_cache),
                u8::from(layout.has_v_cache),
                stride,
                plan.min_cta_per_sm,
            ));
        }
    } else {
        ext.push_str(&format!("_t{}_mc{}", stride, plan.min_cta_per_sm));
    }
    let spec_key = format!(
        "rime_rows_mixed_sources_{}_{}_n{}_sc{}_k{}_v{}_sh{}_t{}_qs{}_dwk{}_{}{}{}_{}",
        if is_anchored { "anchored" } else { "mixture" },
        spec.io_dtype.tag(),
        n_src,
        u8::from(spec.scaled),
        u8::from(spec.has_known),
        u8::from(spec.has_valid),
        u8::from(spec.shifted),
        stride,
        layout.q_stage_cols,
        layout.dw_k_tile,
        if spec.accurate { "acc" } else { "fast" },
        if spec.uses_pdl { "_pdl" } else { "" },
        ext,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_mixed_sources_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    const V_VEC: [&str; 4] = ["%f_vv0", "%f_vv1", "%f_vv2", "%f_vv3"];
    const Q_VEC: [&str; 4] = ["%f_vq0", "%f_vq1", "%f_vq2", "%f_vq3"];
    const T_VEC: [&str; 4] = ["%f_vt0", "%f_vt1", "%f_vt2", "%f_vt3"];
    const A0_VEC: [&str; 4] = ["%f_va0", "%f_va1", "%f_va2", "%f_va3"];
    const A1_VEC: [&str; 4] = ["%f_vb0", "%f_vb1", "%f_vb2", "%f_vb3"];
    const BS_VEC: [&str; 4] = ["%f_vs0", "%f_vs1", "%f_vs2", "%f_vs3"];
    const DQ_VEC: [&str; 4] = ["%f_vd0", "%f_vd1", "%f_vd2", "%f_vd3"];
    let out_dt = if spec.shifted && !opts.emit_stats {
        spec.io_dtype
    } else {
        ReductionIoDType::F32
    };
    let str_dt = if opts.emit_stats || spec.shifted {
        spec.io_dtype
    } else {
        ReductionIoDType::F32
    };
    let dout_dt = if spec.shifted { spec.io_dtype } else { ReductionIoDType::F32 };
    let dstr_dt = if dstr_f32 { ReductionIoDType::F32 } else { spec.io_dtype };
    let io_align = 4 * elem_bytes;
    let out_align = 4 * out_dt.element_bytes();
    let str_align = 4 * str_dt.element_bytes();
    let dout_align = 4 * dout_dt.element_bytes();
    let dstr_align = 4 * dstr_dt.element_bytes();
    let vstride_cols = u64::from(stride) * 4;
    if layout.q_stage_cols > 0 {
        debug_assert_eq!(layout.q_stage_off % 16, 0);
    }

    let emit_load_4 = |body: &mut Vec<String>, dsts: &[&str; 4], ptr: &str, dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v4_global_load_to_f32(body, dsts, ptr, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_v2_global_load_to_f32(body, dsts, ptr, dt),
    };
    let emit_store_4 = |body: &mut Vec<String>, ptr: &str, srcs: &[&str; 4], dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v4_global_store_from_f32(body, ptr, srcs, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_v2_global_store_from_f32(body, ptr, srcs, dt),
    };
    // Shared 4-lane global load/store: `vec_mode=true` emits coalesced `v4.f32`/`v2.b32`;
    // `vec_mode=false` populates the exact same 4-lane registers via `%p_l0..3`-guarded scalar
    // ops (preserving `ptr` in `%rd_ptr` using `%rd_ptr2` for lane offsets) so every reduction
    // and `d_weights` accumulation executes in identical FP32 order across both paths.
    let emit_load_4_mode = |body: &mut Vec<String>,
                            dsts: &[&str; 4],
                            ptr: &str,
                            dt: ReductionIoDType,
                            vec_mode: bool,
                            tag: &str| {
        if vec_mode {
            emit_load_4(body, dsts, ptr, dt);
        } else {
            let eb = dt.element_bytes();
            for (e, &dst) in dsts.iter().enumerate() {
                body.push(format!("mov.f32 {dst}, 0f00000000;"));
                body.push(format!("@!%p_l{e} bra L_{tag}_l{e};"));
                if e == 0 {
                    emit_scalar_load_to_f32(body, dst, ptr, dt);
                } else {
                    body.push(format!("add.u64 %rd_ptr2, {ptr}, {};", (e as u32) * eb));
                    emit_scalar_load_to_f32(body, dst, "%rd_ptr2", dt);
                }
                body.push(format!("L_{tag}_l{e}:"));
            }
        }
    };
    let emit_store_2 = |body: &mut Vec<String>, ptr: &str, srcs: &[&str; 2], dt: ReductionIoDType| match dt {
        ReductionIoDType::F32 => emit_v2_global_store_from_f32(body, ptr, srcs, dt),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => emit_b32_global_store_from_f32(body, ptr, srcs, dt),
    };
    let emit_store_4_mode = |body: &mut Vec<String>,
                             ptr: &str,
                             srcs: &[&str; 4],
                             dt: ReductionIoDType,
                             vec_mode: bool,
                             tag: &str| {
        if vec_mode {
            emit_store_4(body, ptr, srcs, dt);
        } else {
            // Coalesce any aligned live 4-lane (`v4.f32`/`v2.b32`) or 2-lane (`v2.f32`/`b32`)
            // stores before falling back to scalar stores for odd/unaligned lanes (`coalesced-stores`).
            let eb = dt.element_bytes();
            body.push(format!("cvt.u32.u64 %r_off, {ptr};"));
            body.push(format!("and.b32 %r_align, %r_off, {};", eb * 4 - 1));
            body.push("setp.eq.u32 %p_nz, %r_align, 0; and.pred %p_nz, %p_nz, %p_l3;".into());
            body.push(format!("@!%p_nz bra L_{tag}_h0;"));
            emit_store_4(body, ptr, srcs, dt);
            body.push(format!("bra L_{tag}_sd;"));
            for half in 0..2usize {
                let lane0 = half * 2;
                let lane1 = lane0 + 1;
                body.push(format!("L_{tag}_h{half}:"));
                if half == 1 {
                    body.push(format!("@!%p_l2 bra L_{tag}_sd;"));
                }
                body.push(format!("and.b32 %r_align, %r_off, {};", eb * 2 - 1));
                body.push(format!("setp.eq.u32 %p_nz, %r_align, 0; and.pred %p_nz, %p_nz, %p_l{lane1};"));
                body.push(format!("@!%p_nz bra L_{tag}_sc{half};"));
                let hptr = if half == 0 {
                    ptr
                } else {
                    body.push(format!("add.u64 %rd_ptr2, {ptr}, {};", (lane0 as u32) * eb));
                    "%rd_ptr2"
                };
                emit_store_2(body, hptr, &[srcs[lane0], srcs[lane1]], dt);
                body.push(format!("bra L_{tag}_d{half}; L_{tag}_sc{half}:"));
                for e in [lane0, lane1] {
                    body.push(format!("@!%p_l{e} bra L_{tag}_s{e};"));
                    if e == 0 {
                        emit_scalar_store_from_f32(body, ptr, srcs[e], dt);
                    } else {
                        body.push(format!("add.u64 %rd_ptr2, {ptr}, {};", (e as u32) * eb));
                        emit_scalar_store_from_f32(body, "%rd_ptr2", srcs[e], dt);
                    }
                    body.push(format!("L_{tag}_s{e}:"));
                }
                body.push(format!("L_{tag}_d{half}:"));
            }
            body.push(format!("L_{tag}_sd:"));
        }
    };
    let emit_lane_preds = |body: &mut Vec<String>| {
        for e in 0..4u64 {
            body.push(format!("add.u64 %rd_tmp, %rd_col64, {e}; setp.lt.u64 %p_l{e}, %rd_tmp, %rd_cols64;"));
        }
    };

    let mut body = Vec::with_capacity(960);
    body.push("// Stage 4 LoopRes+ fused multi-source depth read".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    // Keep only inner-loop base pointers in registers; phase-local pointers are loaded from
    // constant-cache parameter memory on demand to avoid register pressure across persistent rows.
    body.push("ld.param.u64 %rd_q, [p_query]; cvta.to.global.u64 %rd_q, %rd_q;".into());
    if is_anchored {
        body.push("ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols]; ld.param.f32 %f_eps, [p_eps];".into());
    if table_folded {
        body.push("ld.param.u32 %r_wrows, [p_weight_rows];".into());
    }
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_ms; cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    // Slot 0 holds `scores` -> `shares` in place; slot 1 caches `p_starts[0..n_src]` once per CTA;
    // backward slots 2..7 hold `inv`, `dot`, `dsh` (retired into `d_score`), `dv` (`d_starts_row`), `al`, `bt`.
    body.push(format!("add.u32 %r_sc_base, %r_smem_base, {shares_smem_off};"));
    body.push("mov.u32 %r_sh_base, %r_sc_base;".into());
    body.push(format!("add.u32 %r_st_base, %r_sc_base, {};", n_src * 4));
    if opts.backward || opts.emit_stats {
        body.push(format!("add.u32 %r_inv_base, %r_sc_base, {};", 2 * n_src * 4));
        body.push(format!("add.u32 %r_dot_base, %r_sc_base, {};", 3 * n_src * 4));
    }
    if opts.emit_stats || opts.stream_norm_bwd {
        body.push(format!("add.u32 %r_sinv_off, %r_smem_base, {};", layout.sinv_off));
    }
    if opts.backward {
        body.push(format!("add.u32 %r_dsh_base, %r_sc_base, {};", 4 * n_src * 4));
        body.push(format!("add.u32 %r_dv_base, %r_sc_base, {};", 5 * n_src * 4));
        body.push(format!("add.u32 %r_al_base, %r_sc_base, {};", 6 * n_src * 4));
        body.push(format!("add.u32 %r_bt_base, %r_sc_base, {};", 7 * n_src * 4));
    }
    if table_folded {
        body.push(format!("add.u32 %r_w_base, %r_smem_base, {};", layout.w_off));
        if opts.want_dweights {
            body.push(format!("add.u32 %r_dw_base, %r_smem_base, {};", layout.dw_off));
        }
        if layout.q_stage_cols > 0 {
            body.push(format!("add.u32 %r_q_base, %r_smem_base, {};", layout.q_stage_off));
        }
        if layout.fast_r1_cols > 0 {
            body.push(format!("add.u32 %r_bred_base, %r_smem_base, {};", layout.batched_red_off));
            if layout.fast_fwd_reg {
                if layout.has_bias_cache {
                    body.push(format!("add.u32 %r_bc_base, %r_smem_base, {};", layout.bias_cache_off));
                }
            } else if opts.backward {
                if layout.fast_r1_reg {
                    if layout.has_bias_cache {
                        body.push(format!("add.u32 %r_bc_base, %r_smem_base, {};", layout.bias_cache_off));
                    }
                    if layout.has_db_acc {
                        body.push(format!("add.u32 %r_dba_base, %r_smem_base, {};", layout.db_acc_off));
                    }
                } else {
                    body.push(format!("add.u32 %r_dqa_base, %r_smem_base, {};", layout.dq_acc_off));
                    if layout.has_db_acc {
                        body.push(format!("add.u32 %r_dba_base, %r_smem_base, {};", layout.db_acc_off));
                    }
                    if layout.has_cot_cache {
                        body.push(format!("add.u32 %r_doc_base, %r_smem_base, {};", layout.dout_cache_off));
                    }
                    if layout.has_dstr_cache {
                        body.push(format!("add.u32 %r_dsc_base, %r_smem_base, {};", layout.dstr_cache_off));
                    }
                    if layout.has_v_cache {
                        body.push(format!("add.u32 %r_vc_base, %r_smem_base, {};", layout.v_cache_off));
                    }
                }
            }
        }
    }
    // Stage `p_starts[0..n_src]` into SMEM once per CTA, eliminating `n_src * cols` global reloads.
    body.push("ld.param.u64 %rd_base, [p_starts]; cvta.to.global.u64 %rd_base, %rd_base;".into());
    body.push("mov.u32 %r_s, %r_tid;".into());
    body.push(format!("L_st_ld: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_st_sync;"));
    body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; st.shared.f32 [%r_saddr], %f_tmp;".into());
    body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_st_ld; L_st_sync: bar.sync 0;"));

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
    body.push("cvt.u64.u32 %rd_cols64, %r_cols;".into());
    body.push(format!("mul.wide.u32 %rd_d_bytes, %r_cols, {elem_bytes};"));
    body.push("mul.wide.u32 %rd_df_bytes, %r_cols, 4;".into());
    body.push("and.b32 %r_tmp, %r_cols, 3; setp.eq.u32 %p_v4, %r_tmp, 0;".into());
    if layout.fast_r1_vlen == 8 {
        body.push("and.b32 %r_tmp, %r_cols, 7; setp.eq.u32 %p_v8, %r_tmp, 0;".into());
    }

    // CTA-uniform `vlen = 4` alignment guard checked once against `%rd_df_bytes` (enforcing
    // `cols % 4 == 0` so every row/source stride preserves alignment) and every active tensor base.
    body.push("or.b64 %rd_or_ptrs, %rd_df_bytes, %rd_q;".into());
    let fast_needs_16 = (layout.fast_fwd_reg || layout.fast_r1_reg) && layout.fast_r1_vlen == 8;
    if fast_needs_16 {
        body.push("mov.u64 %rd_or_fast, %rd_d_bytes;".into());
    }
    if is_anchored {
        emit_or_aligned_ptr(&mut body, "%rd_or_ptrs", "%rd_bias", 16);
    }
    let or_param_ptr = |body: &mut Vec<String>, param: &str, align: u32, check_fast16: bool| {
        body.push(format!("ld.param.u64 %rd_base, [{param}]; cvta.to.global.u64 %rd_base, %rd_base;"));
        emit_or_aligned_ptr(body, "%rd_or_ptrs", "%rd_base", align);
        if fast_needs_16 && check_fast16 {
            body.push("or.b64 %rd_or_fast, %rd_or_fast, %rd_base;".into());
        }
    };
    if explicit_n > 0 {
        if opts.split_sources {
            for s in 0..explicit_n {
                or_param_ptr(&mut body, &format!("p_src_{s}"), io_align, true);
            }
        } else {
            or_param_ptr(&mut body, "p_sources", io_align, true);
        }
    }
    if has_state {
        or_param_ptr(&mut body, "p_state", io_align, true);
    }
    if opts.last_partial {
        or_param_ptr(&mut body, "p_anchor", io_align, true);
    }
    if !opts.backward {
        or_param_ptr(&mut body, "p_out", out_align, spec.shifted && !opts.emit_stats);
        if opts.emit_stream {
            or_param_ptr(&mut body, "p_stream_out", str_align, opts.emit_stats || spec.shifted);
        }
    } else {
        or_param_ptr(&mut body, "p_dout", dout_align, spec.shifted);
        if opts.emit_stream {
            or_param_ptr(&mut body, "p_dstream", dstr_align, !dstr_f32);
        }
        if opts.emit_normed {
            or_param_ptr(&mut body, "p_normed_out", io_align, true);
        }
        if explicit_n > 0 {
            if opts.split_sources {
                for s in 0..explicit_n {
                    or_param_ptr(&mut body, &format!("p_dsrc_{s}"), io_align, true);
                }
            } else {
                or_param_ptr(&mut body, "p_dsources", io_align, true);
            }
        }
        or_param_ptr(&mut body, "p_dquery", 16, false);
        if is_anchored {
            or_param_ptr(&mut body, "p_dbias", 16, false);
        }
        if has_state {
            or_param_ptr(&mut body, "p_dstate", io_align, true);
        }
        if opts.last_partial {
            or_param_ptr(&mut body, "p_danchor", io_align, true);
        }
    }
    body.push("cvt.u32.u64 %r_align, %rd_or_ptrs; and.b32 %r_align, %r_align, 15; setp.eq.u32 %p_vec, %r_align, 0;".into());
    if fast_needs_16 {
        body.push("cvt.u32.u64 %r_align, %rd_or_fast; and.b32 %r_align, %r_align, 15; setp.eq.u32 %p_fvec, %r_align, 0; and.pred %p_fvec, %p_fvec, %p_vec;".into());
    }

    if row_loop {
        body.push("mov.u32 %r_cta, %ctaid.x; mov.u32 %r_nctas, %nctaid.x;".into());
    }
    if layout.fast_fwd_reg {
        let align_p = if layout.fast_r1_vlen == 8 { "%p_v8" } else { "%p_v4" };
        let ptr_p = if fast_needs_16 { "%p_fvec" } else { "%p_vec" };
        body.push(format!("setp.le.u32 %p_fr1, %r_cols, {}; and.pred %p_fr1, %p_fr1, {align_p}; and.pred %p_fr1, %p_fr1, {ptr_p}; @%p_fr1 bra L_ffwd_entry;", layout.fast_r1_cols));
    }
    if persistent {
        // Persistent CTAs compute their `[r, D]` and `[r, n * D]` partial slice pointers once.
        let emit_zero_f32_slice = |body: &mut Vec<String>, tag: &str, base_reg: &str, elems_reg: &str| {
            body.push("mov.f32 %f_tmp, 0f00000000;".into());
            body.push(format!("@!%p_vec bra L_{tag}_s;"));
            body.push("mul.wide.u32 %rd_zi, %r_tid, 4;".into());
            body.push(format!("L_{tag}_v: setp.ge.u64 %p_done, %rd_zi, {elems_reg}; @%p_done bra L_{tag}_e;"));
            body.push(format!("shl.b64 %rd_tmp, %rd_zi, 2; add.u64 %rd_ptr, {base_reg}, %rd_tmp;"));
            body.push("st.global.v4.f32 [%rd_ptr], {%f_tmp, %f_tmp, %f_tmp, %f_tmp};".into());
            body.push(format!("add.u64 %rd_zi, %rd_zi, {vstride_cols}; bra L_{tag}_v;"));
            body.push(format!("L_{tag}_s: cvt.u64.u32 %rd_zi, %r_tid;"));
            body.push(format!("L_{tag}: setp.ge.u64 %p_done, %rd_zi, {elems_reg}; @%p_done bra L_{tag}_e;"));
            body.push(format!("shl.b64 %rd_tmp, %rd_zi, 2; add.u64 %rd_ptr, {base_reg}, %rd_tmp; st.global.f32 [%rd_ptr], %f_tmp;"));
            body.push(format!("add.u64 %rd_zi, %rd_zi, {stride}; bra L_{tag}; L_{tag}_e:"));
        };
        body.push(format!("mul.wide.u32 %rd_qtbl_el, %r_cols, {r};"));
        body.push("shl.b64 %rd_qtbl_bytes, %rd_qtbl_el, 2;".into());
        body.push("ld.param.u64 %rd_base, [p_dquery]; cvta.to.global.u64 %rd_base, %rd_base;".into());
        body.push("cvt.u64.u32 %rd_tmp, %r_cta; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_qtbl_bytes; add.u64 %rd_dq_cta, %rd_base, %rd_tmp;".into());
        if is_anchored {
            body.push(format!("mul.lo.u64 %rd_btbl_el, %rd_qtbl_el, {n_src};"));
            body.push("shl.b64 %rd_btbl_bytes, %rd_btbl_el, 2;".into());
            body.push("ld.param.u64 %rd_base, [p_dbias]; cvta.to.global.u64 %rd_base, %rd_base;".into());
            body.push("cvt.u64.u32 %rd_tmp, %r_cta; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_btbl_bytes; add.u64 %rd_db_cta, %rd_base, %rd_tmp;".into());
        }
        if layout.fast_r1_cols > 0 {
            let align_p = if layout.fast_r1_reg && layout.fast_r1_vlen == 8 { "%p_v8" } else { "%p_v4" };
            let ptr_p = if fast_needs_16 { "%p_fvec" } else { "%p_vec" };
            body.push(format!("setp.le.u32 %p_fr1, %r_cols, {}; and.pred %p_fr1, %p_fr1, {align_p}; and.pred %p_fr1, %p_fr1, {ptr_p}; @%p_fr1 bra L_f1_entry;", layout.fast_r1_cols));
        }
        // General persistent path zeroes its global partial slices before looping rows.
        emit_zero_f32_slice(&mut body, "zq", "%rd_dq_cta", "%rd_qtbl_el");
        if is_anchored {
            emit_zero_f32_slice(&mut body, "zb", "%rd_db_cta", "%rd_btbl_el");
        }
        body.push("bar.sync 0;".into());
    }
    if table_folded {
        body.push("setp.eq.u32 %p_oob, %r_wrows, 0; @%p_oob bra L_exit;".into());
        body.push("setp.gt.u32 %p_oob, %r_wrows, %r_rows; @%p_oob bra L_exit;".into());
        body.push("div.u32 %r_per, %r_rows, %r_wrows;".into());
        body.push("setp.eq.u32 %p_oob, %r_per, 0; @%p_oob bra L_exit;".into());
    }
    if row_loop {
        body.push("cvt.u64.u32 %rd_row64, %r_cta; cvt.u64.u32 %rd_rows64, %r_rows; cvt.u64.u32 %rd_nctas64, %r_nctas;".into());
        body.push("L_row_loop: setp.ge.u64 %p_oob, %rd_row64, %rd_rows64; @%p_oob bra L_exit;".into());
        body.push("cvt.u32.u64 %r_row, %rd_row64;".into());
    } else {
        body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    }

    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2;".into());
    if explicit_n > 0 && !opts.split_sources {
        body.push(format!("mul.lo.u64 %rd_src_off, %rd_row_off, {explicit_n};"));
        body.push("ld.param.u64 %rd_base, [p_sources]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_src_row, %rd_base, %rd_src_off;".into());
    }
    if !table_folded {
        body.push("add.u64 %rd_q_row, %rd_q, %rd_row_f_off;".into());
        if is_anchored {
            body.push(format!("mul.lo.u64 %rd_tmp, %rd_row_f_off, {n_src}; add.u64 %rd_bias_row, %rd_bias, %rd_tmp;"));
        }
    }
    if has_state {
        body.push("ld.param.u64 %rd_base, [p_state]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_state_row, %rd_base, %rd_row_off;".into());
    }
    if opts.last_partial {
        body.push("ld.param.u64 %rd_base, [p_anchor]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_anch_row, %rd_base, %rd_row_off;".into());
    }
    if pre > 0 && !opts.saved_stats {
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; ld.param.u64 %rd_base, [p_fixed]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_fix_row, %rd_base, %rd_tmp;", pre * 4));
    }
    if !opts.backward {
        let out_row_off = if spec.shifted && !opts.emit_stats { "%rd_row_off" } else { "%rd_row_f_off" };
        body.push(format!("ld.param.u64 %rd_base, [p_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_out_row, %rd_base, {out_row_off};"));
        if opts.emit_stream {
            let str_row_off = if opts.emit_stats || spec.shifted { "%rd_row_off" } else { "%rd_row_f_off" };
            body.push(format!("ld.param.u64 %rd_base, [p_stream_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_strout_row, %rd_base, {str_row_off};"));
        }
    } else {
        let dout_row_off = if spec.shifted { "%rd_row_off" } else { "%rd_row_f_off" };
        let dstr_row_off = if dstr_f32 { "%rd_row_f_off" } else { "%rd_row_off" };
        body.push(format!("ld.param.u64 %rd_base, [p_dout]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dout_row, %rd_base, {dout_row_off};"));
        if opts.emit_stream {
            body.push(format!("ld.param.u64 %rd_base, [p_dstream]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dstr_row, %rd_base, {dstr_row_off};"));
        }
    }

    // Table-folded setup: collaboratively load `p_weights[w_row, 0..r]` into affine SMEM
    // `%r_w_base[k]` (so every SMEM access is data-independent affine while zero knots are skipped
    // uniformly across the CTA before any global table access), and optionally stage `q[0..cols]`.
    let emit_table_fold_4 = |body: &mut Vec<String>,
                             tag: &str,
                             tbl_base: &str,
                             dsts: &[&str; 4],
                             by_source: bool,
                             vec_mode: bool| {
        for &dr in dsts {
            body.push(format!("mov.f32 {dr}, 0f00000000;"));
        }
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_{tag}_f4l: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_{tag}_f4dn;"));
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; ld.shared.f32 %f_kw, [%r_saddr];".into());
        body.push(format!("setp.eq.f32 %p_nz, %f_kw, 0f00000000; @%p_nz bra L_{tag}_f4sk;"));
        if by_source {
            body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; cvt.u64.u32 %rd_tmp, %r_ks; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;"));
        } else {
            body.push("cvt.u64.u32 %rd_tmp, %r_k; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
        }
        body.push(format!("add.u64 %rd_ptr, {tbl_base}, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_f4"));
        for (&dr, &tr) in dsts.iter().zip(&T_VEC) {
            body.push(format!("fma.rn.f32 {dr}, %f_kw, {tr}, {dr};"));
        }
        body.push(format!("L_{tag}_f4sk: add.u32 %r_k, %r_k, 1; bra L_{tag}_f4l; L_{tag}_f4dn:"));
    };
    let emit_inline_fold_q_4 = |body: &mut Vec<String>, tag: &str, vec_mode: bool| {
        emit_table_fold_4(body, &format!("{tag}_q"), "%rd_q", &Q_VEC, false, vec_mode);
    };
    if table_folded {
        body.push("div.u32 %r_wrow, %r_row, %r_per;".into());
        body.push(format!("ld.param.u64 %rd_base, [p_weights]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_wrow, {}; add.u64 %rd_base, %rd_base, %rd_tmp;", r * 4));
        body.push("mov.u32 %r_k, %r_tid;".into());
        body.push(format!("L_w_load: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_w_sync;"));
        body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_kw, [%rd_ptr];".into());
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; st.shared.f32 [%r_saddr], %f_kw;".into());
        body.push(format!("add.u32 %r_k, %r_k, {stride}; bra L_w_load;"));
        body.push("L_w_sync: bar.sync 0;".into());
        if layout.q_stage_cols > 0 {
            body.push(format!("setp.le.u32 %p_stq, %r_cols, {}; @!%p_stq bra L_qst_sync;", layout.q_stage_cols));
            body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
            body.push("@!%p_vec bra L_qst_s;".into());
            for vec_mode in [true, false] {
                let m = if vec_mode { "v" } else { "s" };
                body.push(format!("L_qst_{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_qst_sync;"));
                if !vec_mode {
                    emit_lane_preds(&mut body);
                }
                body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
                emit_inline_fold_q_4(&mut body, &format!("qst_{m}"), vec_mode);
                body.push("cvt.u32.u64 %r_off, %rd_fcoff; add.u32 %r_saddr, %r_q_base, %r_off;".into());
                if vec_mode {
                    emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &Q_VEC, ReductionIoDType::F32);
                } else {
                    for (e, &qr) in Q_VEC.iter().enumerate() {
                        body.push(format!("@%p_l{e} st.shared.f32 [%r_saddr + {}], {qr};", e * 4));
                    }
                }
                body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_qst_{m};"));
            }
            body.push("L_qst_sync: bar.sync 0;".into());
        }
    }

    let emit_load_q_4 = |body: &mut Vec<String>, tag: &str, vec_mode: bool| {
        if !table_folded {
            body.push("add.u64 %rd_ptr, %rd_q_row, %rd_fcoff;".into());
            emit_load_4_mode(body, &Q_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_q"));
        } else if layout.q_stage_cols > 0 {
            body.push(format!("@!%p_stq bra L_{tag}_q4inl;"));
            body.push("cvt.u32.u64 %r_off, %rd_fcoff; add.u32 %r_saddr, %r_q_base, %r_off;".into());
            if vec_mode {
                emit_v4_smem_load_to_f32(body, &Q_VEC, "%r_saddr", ReductionIoDType::F32);
            } else {
                for (e, &qr) in Q_VEC.iter().enumerate() {
                    body.push(format!("mov.f32 {qr}, 0f00000000; @%p_l{e} ld.shared.f32 {qr}, [%r_saddr + {}];", e * 4));
                }
            }
            body.push(format!("bra L_{tag}_q4done; L_{tag}_q4inl:"));
            emit_inline_fold_q_4(body, tag, vec_mode);
            body.push(format!("L_{tag}_q4done:"));
        } else {
            emit_inline_fold_q_4(body, tag, vec_mode);
        }
    };

    let emit_load_bias_4 = |body: &mut Vec<String>, dsts: &[&str; 4], tag: &str, vec_mode: bool| {
        if !table_folded {
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
            body.push("add.u64 %rd_ptr, %rd_bias_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;".into());
            emit_load_4_mode(body, dsts, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_b"));
        } else {
            emit_table_fold_4(body, &format!("{tag}_b"), "%rd_bias", dsts, true, vec_mode);
        }
    };

    let emit_explicit_ptr_dyn = |body: &mut Vec<String>, is_dst: bool| {
        if opts.split_sources {
            let pfx = if is_dst { "p_dsrc" } else { "p_src" };
            for s in 0..explicit_n {
                body.push(format!("setp.eq.u32 %p_inw, %r_s, {s}; @%p_inw ld.param.u64 %rd_base, [{pfx}_{s}];"));
            }
            body.push("cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
        } else {
            let row_reg = if is_dst { "%rd_dsrc_row" } else { "%rd_src_row" };
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_d_bytes;".into());
            body.push(format!("add.u64 %rd_ptr, {row_reg}, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;"));
        }
    };
    let emit_load_io_v4 = |body: &mut Vec<String>, dsts: &[&str; 4], ptr: &str| {
        emit_load_4(body, dsts, ptr, spec.io_dtype);
    };
    let emit_store_io_v4 = |body: &mut Vec<String>, ptr: &str, srcs: &[&str; 4]| {
        emit_store_4(body, ptr, srcs, spec.io_dtype);
    };
    let emit_load_source_v4 = |body: &mut Vec<String>, tag: &str| {
        const VS: [&str; 4] = ["%f_v0", "%f_v1", "%f_v2", "%f_v3"];
        const TS: [&str; 4] = ["%f_t0", "%f_t1", "%f_t2", "%f_t3"];
        if !opts.last_partial {
            emit_explicit_ptr_dyn(body, false);
            emit_load_io_v4(body, &VS, "%rd_ptr");
        } else if explicit_n == 0 {
            body.push("add.u64 %rd_ptr, %rd_state_row, %rd_coff;".into());
            emit_load_io_v4(body, &VS, "%rd_ptr");
            body.push("add.u64 %rd_ptr, %rd_anch_row, %rd_coff;".into());
            emit_load_io_v4(body, &TS, "%rd_ptr");
            for i in 0..4 {
                body.push(format!("sub.f32 %f_v{i}, %f_v{i}, %f_t{i};"));
                emit_round_to_io_f32(body, &format!("%f_v{i}"), spec.io_dtype);
            }
        } else {
            body.push(format!("setp.eq.u32 %p_last, %r_s, {}; @%p_last bra L_{tag}_part4;", n_src - 1));
            emit_explicit_ptr_dyn(body, false);
            emit_load_io_v4(body, &VS, "%rd_ptr");
            body.push(format!("bra L_{tag}_done4; L_{tag}_part4:"));
            body.push("add.u64 %rd_ptr, %rd_state_row, %rd_coff;".into());
            emit_load_io_v4(body, &VS, "%rd_ptr");
            body.push("add.u64 %rd_ptr, %rd_anch_row, %rd_coff;".into());
            emit_load_io_v4(body, &TS, "%rd_ptr");
            for i in 0..4 {
                body.push(format!("sub.f32 %f_v{i}, %f_v{i}, %f_t{i};"));
                emit_round_to_io_f32(body, &format!("%f_v{i}"), spec.io_dtype);
            }
            body.push(format!("L_{tag}_done4:"));
        }
    };

    // Helper: load source `%r_s` into 4-lane `V_VEC`, forming `Partial(state, anchor)` on the fly
    // for `s == n_src - 1` when `opts.last_partial` is set.
    let emit_load_source_4 = |body: &mut Vec<String>, tag: &str, vec_mode: bool| {
        let emit_part_4 = |body: &mut Vec<String>| {
            body.push("add.u64 %rd_ptr, %rd_state_row, %rd_coff;".into());
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_st"));
            body.push("add.u64 %rd_ptr, %rd_anch_row, %rd_coff;".into());
            emit_load_4_mode(body, &T_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_an"));
            for (&vr, &tr) in V_VEC.iter().zip(&T_VEC) {
                body.push(format!("sub.f32 {vr}, {vr}, {tr};"));
                emit_round_to_io_f32(body, vr, spec.io_dtype);
            }
        };
        if !opts.last_partial {
            emit_explicit_ptr_dyn(body, false);
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_src"));
        } else if explicit_n == 0 {
            emit_part_4(body);
        } else {
            body.push(format!("setp.eq.u32 %p_last, %r_s, {}; @%p_last bra L_{tag}_vpart;", n_src - 1));
            emit_explicit_ptr_dyn(body, false);
            emit_load_4_mode(body, &V_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("{tag}_src"));
            body.push(format!("bra L_{tag}_vdone; L_{tag}_vpart:"));
            emit_part_4(body);
            body.push(format!("L_{tag}_vdone:"));
        }
    };

    // General path fused stream RMSNorm backward pre-pass: computes
    // `gamma = -(dot(d_normed, stream) * sinv^3) / cols` (stored in `[%r_sinv_off]`), optionally
    // emits `p_normed_out = round_io(sum_s (om_s * sinv) * v_s)`, and when `gen_need_dsd` also
    // accumulates `dsd_s = sinv * dot(d_normed, v_s) + gamma * dot(stream, v_s)` into `bt_base[s]`
    // in strictly linear `O(n_src)` source reads per column (zero quadratic rereads in Pass 1).
    let (gen_need_score_raw, gen_need_dv, gen_need_dsh, gen_need_dsd) =
        opts.active_bwd_reductions(spec);
    let slot_b = plan.warps_per_block * 4;
    let gen_need_score = gen_need_score_raw || (!opts.backward && !opts.saved_stats);
    let tail_n = n_src - pre;
    if opts.stream_norm_bwd {
        body.push("ld.param.u64 %rd_base, [p_str_inv]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_sinv, [%rd_ptr];".into());
        if opts.emit_normed {
            body.push("ld.param.u64 %rd_base, [p_normed_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_strout_row, %rd_base, %rd_row_off;".into());
        }
        if gen_need_dsd {
            body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_snb_zdn; mov.u32 %r_s, 0;".into());
            body.push(format!("L_snb_z: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_snb_zdn;"));
            body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_al_base, %r_off; st.shared.f32 [%r_saddr], 0f00000000;".into());
            body.push("add.u32 %r_saddr, %r_bt_base, %r_off; st.shared.f32 [%r_saddr], 0f00000000; add.u32 %r_s, %r_s, 1; bra L_snb_z; L_snb_zdn:".into());
        }
        body.push("mov.f32 %f_acc2, 0f00000000;".into());
        body.push("mov.u64 %rd_k0, 0;".into());
        body.push("@!%p_vec bra L_ms_snbs;".into());
        for vec_mode in [true, false] {
            let m = if vec_mode { "v" } else { "s" };
            body.push(format!("L_ms_snb{m}: setp.ge.u64 %p_done, %rd_k0, %rd_cols64; @%p_done bra L_ms_snb_e;"));
            body.push("mul.wide.u32 %rd_col64, %r_tid, 4; add.u64 %rd_col64, %rd_col64, %rd_k0; setp.lt.u64 %p_active, %rd_col64, %rd_cols64;".into());
            if !vec_mode {
                emit_lane_preds(&mut body);
            }
            body.push(format!("@!%p_active bra L_ms_snb{m}_dsd;"));
            body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
            for &dr in &DQ_VEC {
                body.push(format!("mov.f32 {dr}, 0f00000000;"));
            }
            if opts.emit_normed {
                for &ar in &A0_VEC {
                    body.push(format!("mov.f32 {ar}, 0f00000000;"));
                }
            }
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_ms_snbs{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_snbs{m}e;"));
            body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
            if opts.emit_normed {
                body.push("mul.f32 %f_bt, %f_om, %f_sinv;".into());
            }
            emit_load_source_4(&mut body, &format!("snb_{m}"), vec_mode);
            for e in 0..4usize {
                let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                body.push(format!("{pfx}fma.rn.f32 {}, %f_om, {}, {};", DQ_VEC[e], V_VEC[e], DQ_VEC[e]));
                if opts.emit_normed {
                    body.push(format!("{pfx}fma.rn.f32 {}, %f_bt, {}, {};", A0_VEC[e], V_VEC[e], A0_VEC[e]));
                }
            }
            body.push(format!("add.u32 %r_s, %r_s, 1; bra L_ms_snbs{m}; L_ms_snbs{m}e:"));
            if opts.emit_normed {
                body.push("add.u64 %rd_ptr, %rd_strout_row, %rd_coff;".into());
                emit_store_4_mode(&mut body, "%rd_ptr", &A0_VEC, spec.io_dtype, vec_mode, &format!("snbn_{m}"));
            }
            body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff;".into());
            emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("snbd_{m}"));
            for e in 0..4usize {
                let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                body.push(format!("{pfx}fma.rn.f32 %f_acc2, {}, {}, %f_acc2;", A1_VEC[e], DQ_VEC[e]));
            }
            body.push(format!("L_ms_snb{m}_dsd:"));
            if gen_need_dsd {
                body.push("mov.u32 %r_s, 0;".into());
                body.push(format!("L_snb{m}_ds: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_snb{m}_dse;"));
                body.push(format!("mov.f32 %f_acc3, 0f00000000; mov.f32 %f_acc4, 0f00000000; @!%p_active bra L_snb{m}_rd;"));
                emit_load_source_4(&mut body, &format!("snbd2_{m}"), vec_mode);
                for e in 0..4usize {
                    let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                    body.push(format!("{pfx}fma.rn.f32 %f_acc3, {}, {}, %f_acc3; {pfx}fma.rn.f32 %f_acc4, {}, {}, %f_acc4;", A1_VEC[e], V_VEC[e], DQ_VEC[e], V_VEC[e]));
                }
                body.push(format!("L_snb{m}_rd:"));
                emit_block_reduce_f32(&mut body, "%f_acc3", "%f_dv", ReduceOp::Sum, plan.warps_per_block, 0, &format!("snb{m}_dn"));
                emit_block_reduce_f32(&mut body, "%f_acc4", "%f_dsh", ReduceOp::Sum, plan.warps_per_block, slot_b, &format!("snb{m}_st"));
                body.push(format!("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_snb{m}_dnx;"));
                body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_al_base, %r_off; ld.shared.f32 %f_tmp, [%r_saddr]; add.f32 %f_tmp, %f_tmp, %f_dv; st.shared.f32 [%r_saddr], %f_tmp;".into());
                body.push(format!("add.u32 %r_saddr, %r_bt_base, %r_off; ld.shared.f32 %f_tmp, [%r_saddr]; add.f32 %f_tmp, %f_tmp, %f_dsh; st.shared.f32 [%r_saddr], %f_tmp; L_snb{m}_dnx:"));
                body.push(format!("add.u32 %r_s, %r_s, 1; bra L_snb{m}_ds; L_snb{m}_dse:"));
            }
            body.push(format!("add.u64 %rd_k0, %rd_k0, {vstride_cols}; bra L_ms_snb{m};"));
        }
        body.push("L_ms_snb_e:".into());
        emit_block_reduce_f32(&mut body, "%f_acc2", "%f_sq", ReduceOp::Sum, plan.warps_per_block, 0, "ms_snb");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_snb_sync;".into());
        body.push("mul.f32 %f_tmp, %f_sinv, %f_sinv; mul.f32 %f_tmp, %f_tmp, %f_sinv; mul.f32 %f_gamma, %f_sq, %f_tmp;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_gamma, %f_gamma, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; mul.f32 %f_gamma, %f_gamma, %f_tmp;".into());
        }
        body.push("neg.f32 %f_gamma, %f_gamma; st.shared.f32 [%r_sinv_off], %f_gamma;".into());
        if gen_need_dsd {
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_snb_cb: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_snb_sync;"));
            body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_al_base, %r_off; ld.shared.f32 %f_dv, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_bt_base, %r_off; ld.shared.f32 %f_dsh, [%r_saddr];".into());
            body.push("mul.f32 %f_tmp, %f_sinv, %f_dv; fma.rn.f32 %f_tmp, %f_gamma, %f_dsh, %f_tmp; st.shared.f32 [%r_saddr], %f_tmp;".into());
            body.push("add.u32 %r_s, %r_s, 1; bra L_snb_cb;".into());
        }
        body.push("L_ms_snb_sync: bar.sync 0; ld.shared.f32 %f_gamma, [%r_sinv_off];".into());
    }

    // Pass 1: per source s in 0..N, compute sum(v_s^2), sum(v_s * q) -> score_s in SMEM
    // (skipped when `opts.saved_stats`), plus active backward d_share_s / d_vdot_s / d_strdot_s reductions.
    // Both aligned (`vec_mode=true`) and fallback (`vec_mode=false`) share the exact same 4-lane
    // math over identical `u64` chunks so reductions are bit-exact across alignment.
    body.push("mov.u32 %r_s, 0;".into());
    body.push(format!("L_ms_p1: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_sh;"));
    if pre > 0 {
        body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre};"));
        if !opts.backward {
            body.push("@%p_pre bra L_ms_p1_t0;".into());
        }
    }
    if opts.backward {
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
    }
    body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;".into());
    if opts.backward {
        body.push("mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000; mov.f32 %f_acc4, 0f00000000;".into());
    }
    body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
    body.push("@!%p_vec bra L_ms_c1s;".into());
    for vec_mode in [true, false] {
        let m = if vec_mode { "v" } else { "s" };
        let tag = format!("p1_{m}");
        body.push(format!("L_ms_c1{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_ms_c1e;"));
        if !vec_mode {
            emit_lane_preds(&mut body);
        }
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
        body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
        emit_load_source_4(&mut body, &tag, vec_mode);
        if gen_need_score {
            if pre > 0 {
                body.push(format!("@%p_pre bra L_{tag}_noq;"));
            }
            emit_load_q_4(&mut body, &tag, vec_mode);
            for e in 0..4usize {
                let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                let vr = V_VEC[e];
                let qr = Q_VEC[e];
                body.push(format!("{pfx}fma.rn.f32 %f_acc0, {vr}, {vr}, %f_acc0; {pfx}fma.rn.f32 %f_acc1, {vr}, {qr}, %f_acc1;"));
            }
            if pre > 0 {
                body.push(format!("L_{tag}_noq:"));
            }
        }
        if opts.backward {
            let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
            if gen_need_dv || gen_need_dsh {
                body.push(format!("add.u64 %rd_ptr, %rd_dout_row, {do_off};"));
                emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", dout_dt, vec_mode, &format!("{tag}_do"));
            }
            if gen_need_dsh {
                emit_load_bias_4(&mut body, &BS_VEC, &tag, vec_mode);
            }
            if gen_need_dsd && !opts.stream_norm_bwd {
                let ds_off = if dstr_f32 { "%rd_fcoff" } else { "%rd_coff" };
                body.push(format!("add.u64 %rd_ptr, %rd_dstr_row, {ds_off};"));
                emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", dstr_dt, vec_mode, &format!("{tag}_ds"));
            }
            for e in 0..4usize {
                let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                let vr = V_VEC[e];
                if gen_need_dv || gen_need_dsh {
                    let dor = A0_VEC[e];
                    body.push(format!("{pfx}mul.f32 %f_tmp, {dor}, {vr};"));
                    if gen_need_dv {
                        body.push(format!("{pfx}add.f32 %f_acc2, %f_acc2, %f_tmp;"));
                    }
                    if gen_need_dsh {
                        let bsr = BS_VEC[e];
                        body.push(format!("{pfx}add.f32 %f_bs, %f_om, {bsr}; {pfx}fma.rn.f32 %f_acc3, %f_tmp, %f_bs, %f_acc3;"));
                    }
                }
                if gen_need_dsd && !opts.stream_norm_bwd {
                    let dsr = A1_VEC[e];
                    body.push(format!("{pfx}fma.rn.f32 %f_acc4, {dsr}, {vr}, %f_acc4;"));
                }
            }
        }
        body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_ms_c1{m};"));
    }
    body.push("L_ms_c1e:".into());
    if gen_need_score {
        if pre > 0 {
            body.push("@%p_pre bra L_ms_p1_bwd_red;".into());
        }
        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sq", ReduceOp::Sum, plan.warps_per_block, 0, "ms_sq");
        emit_block_reduce_f32(&mut body, "%f_acc1", "%f_dot", ReduceOp::Sum, plan.warps_per_block, slot_b, "ms_dt");
        if pre > 0 {
            body.push("L_ms_p1_bwd_red:".into());
        }
    }
    if gen_need_dv {
        emit_block_reduce_f32(&mut body, "%f_acc2", "%f_dv", ReduceOp::Sum, plan.warps_per_block, 0, "ms_dv");
    }
    if gen_need_dsh {
        emit_block_reduce_f32(&mut body, "%f_acc3", "%f_dsh", ReduceOp::Sum, plan.warps_per_block, slot_b, "ms_ds");
    }
    if gen_need_dsd && !opts.stream_norm_bwd {
        emit_block_reduce_f32(&mut body, "%f_acc4", "%f_dsd", ReduceOp::Sum, plan.warps_per_block, 0, "ms_sd");
    }
    body.push("L_ms_p1_t0: setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_sn;".into());
    if opts.saved_stats {
        body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; ld.param.u64 %rd_base, [p_shares]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_base, %rd_base, %rd_tmp; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_sc, [%rd_ptr];", n_src * 4));
        body.push("mov.f32 %f_inv, 0f00000000; mov.f32 %f_dot, 0f00000000;".into());
        if tail_n > 0 {
            if pre > 0 {
                body.push("@%p_pre bra L_ms_ss_st;".into());
            }
            body.push(format!("sub.u32 %r_k, %r_s, {pre}; mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr;", tail_n * 4));
            body.push("ld.param.u64 %rd_base, [p_dots]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_dot, [%rd_ptr];".into());
            body.push("ld.param.u64 %rd_base, [p_inv]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_inv, [%rd_ptr];".into());
            if pre > 0 {
                body.push("L_ms_ss_st:".into());
            }
        }
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; st.shared.f32 [%r_saddr], %f_sc;".into());
        body.push("add.u32 %r_saddr, %r_inv_base, %r_off; st.shared.f32 [%r_saddr], %f_inv;".into());
        body.push("add.u32 %r_saddr, %r_dot_base, %r_off; st.shared.f32 [%r_saddr], %f_dot;".into());
        if gen_need_dv {
            body.push("add.u32 %r_saddr, %r_dv_base, %r_off; st.shared.f32 [%r_saddr], %f_dv;".into());
        }
        let dsh_reg = if is_anchored { "%f_dsh" } else { "%f_dv" };
        body.push(format!("add.u32 %r_saddr, %r_dsh_base, %r_off; st.shared.f32 [%r_saddr], {dsh_reg};"));
        if gen_need_dsd && !opts.stream_norm_bwd {
            body.push("add.u32 %r_saddr, %r_bt_base, %r_off; st.shared.f32 [%r_saddr], %f_dsd;".into());
        }
    } else {
        if pre > 0 {
            body.push("@!%p_pre bra L_ms_p1_calc;".into());
            body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_fix_row, %rd_ptr; ld.global.f32 %f_sc, [%rd_ptr];".into());
            body.push("mov.f32 %f_inv, 0f00000000; mov.f32 %f_dot, 0f00000000; bra L_ms_p1_asc; L_ms_p1_calc:".into());
        }
        if spec.accurate {
            body.push("div.rn.f32 %f_tmp, %f_sq, %f_cols; add.f32 %f_tmp, %f_tmp, %f_eps; sqrt.rn.f32 %f_tmp, %f_tmp; div.rn.f32 %f_inv, 0f3f800000, %f_tmp;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; fma.rn.f32 %f_tmp, %f_sq, %f_tmp, %f_eps; rsqrt.approx.ftz.f32 %f_inv, %f_tmp;".into());
        }
        body.push("mul.f32 %f_sc, %f_dot, %f_inv; mul.f32 %f_sc, %f_sc, %f_fac;".into());
        if pre > 0 {
            body.push("L_ms_p1_asc:".into());
        }
        if spec.has_known {
            body.push("ld.param.u64 %rd_base, [p_known]; cvta.to.global.u64 %rd_base, %rd_base;".into());
            if !table_folded {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_tmp, %rd_base, %rd_tmp;", n_src * 4));
                body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_tmp, %rd_ptr;".into());
                body.push("ld.global.f32 %f_tmp, [%rd_ptr]; add.f32 %f_sc, %f_sc, %f_tmp;".into());
            } else {
                body.push("mov.u32 %r_k, 0;".into());
                body.push(format!("L_kn_l: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_kn_e;"));
                body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; ld.shared.f32 %f_kw, [%r_saddr];".into());
                body.push("setp.eq.f32 %p_nz, %f_kw, 0f00000000; @%p_nz bra L_kn_sk;".into());
                body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; mul.wide.u32 %rd_ptr, %r_ks, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr;"));
                body.push("ld.global.f32 %f_tmp, [%rd_ptr]; fma.rn.f32 %f_sc, %f_kw, %f_tmp, %f_sc; L_kn_sk: add.u32 %r_k, %r_k, 1; bra L_kn_l; L_kn_e:".into());
            }
        }
        if spec.has_valid {
            body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_sc, %f_sc, 0fff800000, %p_vld;".into());
        }
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; st.shared.f32 [%r_saddr], %f_sc;".into());
        if opts.backward || opts.emit_stats {
            body.push("add.u32 %r_saddr, %r_inv_base, %r_off; st.shared.f32 [%r_saddr], %f_inv;".into());
            body.push("add.u32 %r_saddr, %r_dot_base, %r_off; st.shared.f32 [%r_saddr], %f_dot;".into());
        }
        if opts.backward {
            if gen_need_dv {
                body.push("add.u32 %r_saddr, %r_dv_base, %r_off; st.shared.f32 [%r_saddr], %f_dv;".into());
            }
            let dsh_reg = if is_anchored { "%f_dsh" } else { "%f_dv" };
            body.push(format!("add.u32 %r_saddr, %r_dsh_base, %r_off; st.shared.f32 [%r_saddr], {dsh_reg};"));
            if gen_need_dsd && !opts.stream_norm_bwd {
                body.push("add.u32 %r_saddr, %r_bt_base, %r_off; st.shared.f32 [%r_saddr], %f_dsd;".into());
            }
        }
    }
    body.push("L_ms_sn: add.u32 %r_s, %r_s, 1; bra L_ms_p1;".into());

    // Thread 0 computes softmax / anchored `n_valid * softmax` shares into `%r_sh_base[0..N]`
    // (skipped when `opts.saved_stats`), then backward softmax VJP + d_known + d_starts_row + alpha/beta.
    body.push("L_ms_sh: bar.sync 0; setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_p2;".into());
    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    if opts.saved_stats {
        if is_anchored {
            if spec.has_valid {
                body.push("mov.f32 %f_vcnt, 0f00000000; mov.u32 %r_s, 0;".into());
                body.push(format!("L_ss_vc: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ss_vce;"));
                body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
                body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_tmp, 0f3f800000, 0f00000000, %p_vld; add.f32 %f_vcnt, %f_vcnt, %f_tmp; add.u32 %r_s, %r_s, 1; bra L_ss_vc; L_ss_vce:".into());
            } else {
                body.push(format!("mov.f32 %f_vcnt, 0f{:08x};", (n_src as f32).to_bits()));
            }
        }
    } else {
        body.push("mov.f32 %f_max, 0fff800000; mov.u32 %r_s, 0;".into());
        body.push(format!("L_shm: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shme;"));
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push("max.f32 %f_max, %f_max, %f_sc; add.u32 %r_s, %r_s, 1; bra L_shm; L_shme:".into());
        body.push("mov.f32 %f_sum, 0f00000000; mov.f32 %f_vcnt, 0f00000000; mov.u32 %r_s, 0;".into());
        body.push(format!("L_she: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shee;"));
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sc_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push(format!("sub.f32 %f_sc, %f_sc, %f_max; mul.f32 %f_sc, %f_sc, 0f3fb8aa3b; {ex2} %f_sc, %f_sc;"));
        body.push("add.u32 %r_saddr, %r_sh_base, %r_off; st.shared.f32 [%r_saddr], %f_sc; add.f32 %f_sum, %f_sum, %f_sc;".into());
        if is_anchored {
            if spec.has_valid {
                body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
                body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_tmp, 0f3f800000, 0f00000000, %p_vld; add.f32 %f_vcnt, %f_vcnt, %f_tmp;".into());
            } else {
                body.push("add.f32 %f_vcnt, %f_vcnt, 0f3f800000;".into());
            }
        }
        body.push("add.u32 %r_s, %r_s, 1; bra L_she; L_shee:".into());
        if is_anchored {
            // Dew `mixed_sources.py:992`: preserve exact unit shares at equal scores (`total == count`)
            // so fast reciprocal rounding cannot create non-zero departure.
            body.push("setp.eq.f32 %p_vld, %f_sum, %f_vcnt;".into());
            if spec.accurate {
                body.push("div.rn.f32 %f_scale, %f_vcnt, %f_sum;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_tmp, %f_sum; mul.f32 %f_scale, %f_vcnt, %f_tmp;".into());
            }
            body.push("selp.f32 %f_scale, 0f3f800000, %f_scale, %p_vld;".into());
        } else if spec.accurate {
            body.push("div.rn.f32 %f_scale, 0f3f800000, %f_sum;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_scale, %f_sum;".into());
        }
        body.push("mov.u32 %r_s, 0;".into());
        body.push(format!("L_shn: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_shne;"));
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push("mul.f32 %f_sc, %f_sc, %f_scale;".into());
        body.push("st.shared.f32 [%r_saddr], %f_sc;".into());
        if opts.emit_stats {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; ld.param.u64 %rd_base, [p_shares_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_base, %rd_base, %rd_tmp; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; st.global.f32 [%rd_ptr], %f_sc;", n_src * 4));
            if tail_n > 0 {
                if pre > 0 {
                    body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre}; @%p_pre bra L_shn_es_sk;"));
                }
                body.push(format!("sub.u32 %r_k, %r_s, {pre}; mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr;", tail_n * 4));
                body.push("add.u32 %r_saddr, %r_dot_base, %r_off; ld.shared.f32 %f_dot, [%r_saddr]; ld.param.u64 %rd_base, [p_dots_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; st.global.f32 [%rd_ptr], %f_dot;".into());
                body.push("add.u32 %r_saddr, %r_inv_base, %r_off; ld.shared.f32 %f_inv, [%r_saddr]; ld.param.u64 %rd_base, [p_inv_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; st.global.f32 [%rd_ptr], %f_inv;".into());
                if pre > 0 {
                    body.push("L_shn_es_sk:".into());
                }
            }
        }
        body.push("add.u32 %r_s, %r_s, 1; bra L_shn; L_shne:".into());
    }

    if opts.backward {
        // bar = sum_s share_s * dsh_s (/ vcnt if anchored)
        body.push("mov.f32 %f_bar, 0f00000000; mov.u32 %r_s, 0;".into());
        body.push(format!("L_bbar: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_bbare;"));
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsh, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_bar, %f_sc, %f_dsh, %f_bar; add.u32 %r_s, %r_s, 1; bra L_bbar; L_bbare:".into());
        if is_anchored {
            if spec.accurate {
                body.push("div.rn.f32 %f_bar, %f_bar, %f_vcnt;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_tmp, %f_vcnt; mul.f32 %f_bar, %f_bar, %f_tmp;".into());
            }
        }
        // Per-source d_score, d_known, d_starts_row, alpha, beta (staged in dead SMEM slots so
        // Pass 2 writes `p_dstarts` / `p_dknown` coalesced across threads after `L_ms_p2`).
        body.push("mov.u32 %r_s, 0;".into());
        body.push(format!("L_bprep: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_p2;"));
        body.push("shl.b32 %r_off, %r_s, 2;".into());
        body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsh, [%r_saddr];".into());
        if !opts.skip_dstarts {
            body.push("add.u32 %r_saddr, %r_dv_base, %r_off; ld.shared.f32 %f_dv, [%r_saddr];".into());
        }
        body.push("add.u32 %r_saddr, %r_inv_base, %r_off; ld.shared.f32 %f_inv, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dot_base, %r_off; ld.shared.f32 %f_dot, [%r_saddr];".into());
        // d_score_s = share_s * (dsh_s - bar)
        body.push("sub.f32 %f_tmp, %f_dsh, %f_bar; mul.f32 %f_dsc, %f_sc, %f_tmp;".into());
        if spec.has_known || pre > 0 {
            // Reuse retired `dsh` slot in SMEM (`%r_dsh_base`) for coalesced `p_dknown` / `p_dfixed`
            // writes and `d_weights += d_score @ known.T` without clobbering live `shares` in slot 0.
            body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; st.shared.f32 [%r_saddr], %f_dsc;".into());
        }
        if !opts.skip_dstarts {
            // d_starts_row[r, s] staged into dead `dv` slot in SMEM after `%f_dv` was read above.
            if is_anchored {
                body.push("sub.f32 %f_tmp, %f_sc, 0f3f800000; mul.f32 %f_tmp, %f_tmp, %f_dv;".into());
            } else {
                body.push("neg.f32 %f_tmp, %f_dv;".into());
            }
            if opts.emit_stream {
                body.push("add.u32 %r_saddr, %r_bt_base, %r_off; ld.shared.f32 %f_dsd, [%r_saddr]; add.f32 %f_tmp, %f_tmp, %f_dsd;".into());
            }
            body.push("add.u32 %r_saddr, %r_dv_base, %r_off; st.shared.f32 [%r_saddr], %f_tmp;".into());
        }
        // alpha_s = d_score_s * fac * inv_s; beta_s = -(alpha_s * dot_s * inv_s^2) / cols (both 0 for `s < pre`)
        body.push("mul.f32 %f_al, %f_dsc, %f_fac; mul.f32 %f_al, %f_al, %f_inv;".into());
        body.push("mul.f32 %f_bt, %f_al, %f_dot; mul.f32 %f_bt, %f_bt, %f_inv; mul.f32 %f_bt, %f_bt, %f_inv;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_bt, %f_bt, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; mul.f32 %f_bt, %f_bt, %f_tmp;".into());
        }
        body.push("neg.f32 %f_bt, %f_bt;".into());
        if pre > 0 {
            body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre};"));
            body.push("selp.f32 %f_al, 0f00000000, %f_al, %p_pre; selp.f32 %f_bt, 0f00000000, %f_bt, %p_pre;".into());
        }
        body.push("add.u32 %r_saddr, %r_al_base, %r_off; st.shared.f32 [%r_saddr], %f_al;".into());
        body.push("add.u32 %r_saddr, %r_bt_base, %r_off; st.shared.f32 [%r_saddr], %f_bt;".into());
        body.push("add.u32 %r_s, %r_s, 1; bra L_bprep;".into());
    }

    // Pass 2: forward combination OR backward per-column cotangents (+ sparse table partials & d_weights).
    body.push("L_ms_p2: bar.sync 0;".into());
    if opts.backward {
        if !opts.skip_dstarts || spec.has_known {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {};", n_src * 4));
        }
        if !opts.skip_dstarts {
            body.push("ld.param.u64 %rd_base, [p_dstarts]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dst_row, %rd_base, %rd_tmp;".into());
        }
        if spec.has_known {
            body.push("ld.param.u64 %rd_base, [p_dknown]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dkn_row, %rd_base, %rd_tmp;".into());
        }
        if pre > 0 {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; ld.param.u64 %rd_base, [p_dfixed]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dfix_row, %rd_base, %rd_tmp;", pre * 4));
        }
        if !opts.skip_dstarts || spec.has_known || pre > 0 {
            body.push("mov.u32 %r_s, %r_tid;".into());
            body.push(format!("L_bst: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_bste;"));
            body.push("shl.b32 %r_off, %r_s, 2;".into());
            if !opts.skip_dstarts {
                body.push("add.u32 %r_saddr, %r_dv_base, %r_off; ld.shared.f32 %f_tmp, [%r_saddr];".into());
                body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_dst_row, %rd_ptr; st.global.f32 [%rd_ptr], %f_tmp;".into());
            }
            if spec.has_known {
                body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsc, [%r_saddr];".into());
                body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_dkn_row, %rd_ptr; st.global.f32 [%rd_ptr], %f_dsc;".into());
            }
            if pre > 0 {
                body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre}; @!%p_pre bra L_bst_nf;"));
                body.push("add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsc, [%r_saddr];".into());
                body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_dfix_row, %rd_ptr; st.global.f32 [%rd_ptr], %f_dsc; L_bst_nf:".into());
            }
            body.push(format!("add.u32 %r_s, %r_s, {stride}; bra L_bst; L_bste:"));
        }
        if explicit_n > 0 && !opts.split_sources {
            body.push("ld.param.u64 %rd_base, [p_dsources]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dsrc_row, %rd_base, %rd_src_off;".into());
        }
        if !table_folded {
            body.push("ld.param.u64 %rd_base, [p_dquery]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dq_row, %rd_base, %rd_row_f_off;".into());
            if is_anchored {
                body.push(format!("ld.param.u64 %rd_base, [p_dbias]; cvta.to.global.u64 %rd_base, %rd_base; mul.lo.u64 %rd_tmp, %rd_row_f_off, {n_src}; add.u64 %rd_dbias_row, %rd_base, %rd_tmp;"));
            }
        }
        if has_state {
            body.push("ld.param.u64 %rd_base, [p_dstate]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dstate_row, %rd_base, %rd_row_off;".into());
        }
        if opts.last_partial {
            body.push("ld.param.u64 %rd_base, [p_danchor]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_danch_row, %rd_base, %rd_row_off;".into());
        }
    }
    if opts.want_dweights {
        let k_tile = layout.dw_k_tile;
        body.push(format!("mul.lo.u32 %r_dw_tbase, %r_tid, {}; add.u32 %r_dw_tbase, %r_dw_base, %r_dw_tbase;", k_tile * 4));
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_dwz0: setp.ge.u32 %p_jd, %r_k, {k_tile}; @%p_jd bra L_dwz0e;"));
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_dw_tbase, %r_off; st.shared.f32 [%r_saddr], 0f00000000;".into());
        body.push("add.u32 %r_k, %r_k, 1; bra L_dwz0; L_dwz0e:".into());
    }
    if opts.emit_stats {
        // Compute `stream_rms_inv = rsqrt(mean((sum_s starts[s] * v_s)^2) + eps)` across the row
        // before Pass 2 writes the normalized stream.
        body.push("mov.f32 %f_acc2, 0f00000000;".into());
        body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
        body.push("@!%p_vec bra L_ms_ssqs;".into());
        for vec_mode in [true, false] {
            let m = if vec_mode { "v" } else { "s" };
            body.push(format!("L_ms_ssq{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_ms_ssq_e;"));
            if !vec_mode {
                emit_lane_preds(&mut body);
            }
            body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
            for &ar in &A1_VEC {
                body.push(format!("mov.f32 {ar}, 0f00000000;"));
            }
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_ms_ssqs{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_ssqs{m}e;"));
            body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
            emit_load_source_4(&mut body, &format!("ssq_{m}"), vec_mode);
            for e in 0..4usize {
                let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                body.push(format!("{pfx}fma.rn.f32 {}, %f_om, {}, {};", A1_VEC[e], V_VEC[e], A1_VEC[e]));
            }
            body.push(format!("add.u32 %r_s, %r_s, 1; bra L_ms_ssqs{m}; L_ms_ssqs{m}e:"));
            for e in 0..4usize {
                let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
                body.push(format!("{pfx}fma.rn.f32 %f_acc2, {}, {}, %f_acc2;", A1_VEC[e], A1_VEC[e]));
            }
            body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_ms_ssq{m};"));
        }
        body.push("L_ms_ssq_e:".into());
        emit_block_reduce_f32(&mut body, "%f_acc2", "%f_sq", ReduceOp::Sum, plan.warps_per_block, 0, "ms_ssq");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_ms_ssq_sync;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_tmp, %f_sq, %f_cols; add.f32 %f_tmp, %f_tmp, %f_eps; sqrt.rn.f32 %f_tmp, %f_tmp; div.rn.f32 %f_sinv, 0f3f800000, %f_tmp;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; fma.rn.f32 %f_tmp, %f_sq, %f_tmp, %f_eps; rsqrt.approx.ftz.f32 %f_sinv, %f_tmp;".into());
        }
        body.push("st.shared.f32 [%r_sinv_off], %f_sinv;".into());
        body.push("ld.param.u64 %rd_base, [p_str_inv_out]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; st.global.f32 [%rd_ptr], %f_sinv;".into());
        body.push("L_ms_ssq_sync: bar.sync 0; ld.shared.f32 %f_sinv, [%r_sinv_off];".into());
    }

    // Pass 2: shared 4-lane forward combination OR backward per-column cotangents (+ sparse table
    // partials & `d_weights`), run with coalesced vector I/O when `%p_vec` holds and `%p_l0..3`-guarded
    // scalar I/O otherwise so every output and `d_weights` reduction is bit-exact across alignment.
    let emit_dw_accum_4 = |body: &mut Vec<String>,
                           tag: &str,
                           tbl_base: &str,
                           k0_reg: Option<&str>,
                           len_expr: &str,
                           vals: &[&str; 4],
                           by_source: bool,
                           vec_mode: bool| {
        let idx_reg = if k0_reg.is_some() { "%r_j" } else { "%r_k" };
        body.push(format!("mov.u32 {idx_reg}, 0;"));
        body.push(format!("L_{tag}_dw4: setp.ge.u32 %p_jd, {idx_reg}, {len_expr}; @%p_jd bra L_{tag}_dw4e;"));
        if let Some(k0) = k0_reg {
            body.push(format!("add.u32 %r_k, {k0}, %r_j;"));
        }
        if by_source {
            body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; cvt.u64.u32 %rd_tmp, %r_ks; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;"));
        } else {
            body.push("cvt.u64.u32 %rd_tmp, %r_k; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
        }
        body.push(format!("add.u64 %rd_ptr, {tbl_base}, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_dw"));
        body.push(format!("shl.b32 %r_off, {idx_reg}, 2; add.u32 %r_saddr, %r_dw_tbase, %r_off; ld.shared.f32 %f_kw, [%r_saddr];"));
        for (e, (&vr, &tr)) in vals.iter().zip(&T_VEC).enumerate() {
            let pfx = if vec_mode { String::new() } else { format!("@%p_l{e} ") };
            body.push(format!("{pfx}fma.rn.f32 %f_kw, {vr}, {tr}, %f_kw;"));
        }
        body.push("st.shared.f32 [%r_saddr], %f_kw;".into());
        body.push(format!("add.u32 {idx_reg}, {idx_reg}, 1; bra L_{tag}_dw4; L_{tag}_dw4e:"));
    };
    let emit_sparse_accum_4 = |body: &mut Vec<String>,
                               tag: &str,
                               cta_base: &str,
                               tbl_base: &str,
                               vals: &[&str; 4],
                               by_source: bool,
                               vec_mode: bool| {
        body.push("mov.u32 %r_k, 0;".into());
        body.push(format!("L_{tag}_sp4: setp.ge.u32 %p_jd, %r_k, {r}; @%p_jd bra L_{tag}_sp4e;"));
        body.push("shl.b32 %r_off, %r_k, 2; add.u32 %r_saddr, %r_w_base, %r_off; ld.shared.f32 %f_kw, [%r_saddr];".into());
        body.push(format!("setp.eq.f32 %p_nz, %f_kw, 0f00000000; @%p_nz bra L_{tag}_sp4k;"));
        if by_source {
            body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; cvt.u64.u32 %rd_tmp, %r_ks; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;"));
        } else {
            body.push("cvt.u64.u32 %rd_tmp, %r_k; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
        }
        body.push(format!("add.u64 %rd_ptr, {cta_base}, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
        emit_load_4_mode(body, &T_VEC, "%rd_ptr", ReductionIoDType::F32, vec_mode, &format!("{tag}_spl"));
        for (&tr, &vr) in T_VEC.iter().zip(vals) {
            body.push(format!("fma.rn.f32 {tr}, %f_kw, {vr}, {tr};"));
        }
        emit_store_4_mode(body, "%rd_ptr", &T_VEC, ReductionIoDType::F32, vec_mode, &format!("{tag}_sps"));
        body.push(format!("L_{tag}_sp4k: add.u32 %r_k, %r_k, 1; bra L_{tag}_sp4; L_{tag}_sp4e:"));
        if opts.want_dweights {
            let k_tile = layout.dw_k_tile.to_string();
            emit_dw_accum_4(body, tag, tbl_base, None, &k_tile, vals, by_source, vec_mode);
        }
    };

    body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
    body.push("@!%p_vec bra L_ms_c2s;".into());
    for vec_mode in [true, false] {
        let m = if vec_mode { "v" } else { "s" };
        body.push(format!("L_ms_c2{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_ms_c2e;"));
        if !vec_mode {
            emit_lane_preds(&mut body);
        }
        body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
        body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
        if !opts.backward {
            for &ar in &A0_VEC {
                body.push(format!("mov.f32 {ar}, 0f00000000;"));
            }
            if opts.emit_stream {
                for &ar in &A1_VEC {
                    body.push(format!("mov.f32 {ar}, 0f00000000;"));
                }
            }
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_ms_s2{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_s2{m}e;"));
            body.push("shl.b32 %r_off, %r_s, 2;".into());
            body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
            if opts.emit_stats {
                body.push("mul.f32 %f_bt, %f_om, %f_sinv;".into());
            }
            emit_load_source_4(&mut body, &format!("p2_{m}"), vec_mode);
            if is_anchored {
                emit_load_bias_4(&mut body, &BS_VEC, &format!("f2_{m}"), vec_mode);
                for e in 0..4usize {
                    body.push(format!(
                        "add.f32 %f_tmp, %f_om, {}; mul.f32 %f_tmp, %f_sc, %f_tmp; sub.f32 %f_tmp, %f_tmp, %f_om; fma.rn.f32 {}, %f_tmp, {}, {};",
                        BS_VEC[e], A0_VEC[e], V_VEC[e], A0_VEC[e]
                    ));
                }
            } else {
                body.push("sub.f32 %f_sc, %f_sc, %f_om;".into());
                for (&ar, &vr) in A0_VEC.iter().zip(&V_VEC) {
                    body.push(format!("fma.rn.f32 {ar}, %f_sc, {vr}, {ar};"));
                }
            }
            if opts.emit_stats {
                for (&ar, &vr) in A1_VEC.iter().zip(&V_VEC) {
                    body.push(format!("fma.rn.f32 {ar}, %f_bt, {vr}, {ar};"));
                }
            } else if opts.emit_stream {
                for (&ar, &vr) in A1_VEC.iter().zip(&V_VEC) {
                    body.push(format!("fma.rn.f32 {ar}, %f_om, {vr}, {ar};"));
                }
            }
            body.push(format!("add.u32 %r_s, %r_s, 1; bra L_ms_s2{m}; L_ms_s2{m}e:"));
            if spec.shifted {
                body.push("add.u64 %rd_ptr, %rd_state_row, %rd_coff;".into());
                emit_load_4_mode(&mut body, &T_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("f2st_{m}"));
                for (&ar, &tr) in A0_VEC.iter().zip(&T_VEC) {
                    body.push(format!("add.f32 {ar}, {ar}, {tr};"));
                }
            }
            let out_off = if spec.shifted && !opts.emit_stats { "%rd_coff" } else { "%rd_fcoff" };
            body.push(format!("add.u64 %rd_ptr, %rd_out_row, {out_off};"));
            emit_store_4_mode(&mut body, "%rd_ptr", &A0_VEC, out_dt, vec_mode, &format!("f2out_{m}"));
            if opts.emit_stream {
                let strout_off = if opts.emit_stats || spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
                body.push(format!("add.u64 %rd_ptr, %rd_strout_row, {strout_off};"));
                emit_store_4_mode(&mut body, "%rd_ptr", &A1_VEC, str_dt, vec_mode, &format!("f2str_{m}"));
            }
        } else {
            let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
            body.push(format!("add.u64 %rd_ptr, %rd_dout_row, {do_off};"));
            emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", dout_dt, vec_mode, &format!("b2do_{m}"));
            emit_load_q_4(&mut body, &format!("b2_{m}"), vec_mode);
            if opts.emit_stream {
                if opts.stream_norm_bwd {
                    body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff;".into());
                    emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", spec.io_dtype, vec_mode, &format!("b2ds_{m}"));
                    for &dr in &DQ_VEC {
                        body.push(format!("mov.f32 {dr}, 0f00000000;"));
                    }
                    body.push("mov.u32 %r_s, 0;".into());
                    body.push(format!("L_p2snb{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_p2snb{m}e;"));
                    body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
                    emit_load_source_4(&mut body, &format!("p2snb_{m}"), vec_mode);
                    for (&dr, &vr) in DQ_VEC.iter().zip(&V_VEC) {
                        body.push(format!("fma.rn.f32 {dr}, %f_om, {vr}, {dr};"));
                    }
                    body.push(format!("add.u32 %r_s, %r_s, 1; bra L_p2snb{m}; L_p2snb{m}e:"));
                    for (&dsr, &dr) in A1_VEC.iter().zip(&DQ_VEC) {
                        body.push(format!("mul.f32 {dsr}, %f_sinv, {dsr}; fma.rn.f32 {dsr}, %f_gamma, {dr}, {dsr};"));
                    }
                } else {
                    let ds_off = if dstr_f32 { "%rd_fcoff" } else { "%rd_coff" };
                    body.push(format!("add.u64 %rd_ptr, %rd_dstr_row, {ds_off};"));
                    emit_load_4_mode(&mut body, &A1_VEC, "%rd_ptr", dstr_dt, vec_mode, &format!("b2ds_{m}"));
                }
            }
            for &dr in &DQ_VEC {
                body.push(format!("mov.f32 {dr}, 0f00000000;"));
            }
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_ms_b2{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_ms_b2{m}e;"));
            if pre > 0 {
                body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre};"));
            }
            body.push("shl.b32 %r_off, %r_s, 2;".into());
            body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_al_base, %r_off; ld.shared.f32 %f_al, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_bt_base, %r_off; ld.shared.f32 %f_bt, [%r_saddr];".into());
            body.push("add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
            emit_load_source_4(&mut body, &format!("b2_{m}"), vec_mode);
            if is_anchored {
                emit_load_bias_4(&mut body, &BS_VEC, &format!("b2_{m}"), vec_mode);
                for e in 0..4usize {
                    let bsr = BS_VEC[e];
                    body.push(format!("add.f32 %f_tmp, %f_om, {bsr}; mul.f32 %f_tmp, %f_sc, %f_tmp; sub.f32 %f_tmp, %f_tmp, %f_om; mul.f32 {bsr}, {}, %f_tmp;", A0_VEC[e]));
                }
            } else {
                body.push("sub.f32 %f_tmp, %f_sc, %f_om;".into());
                for (&bsr, &dor) in BS_VEC.iter().zip(&A0_VEC) {
                    body.push(format!("mul.f32 {bsr}, {dor}, %f_tmp;"));
                }
            }
            if opts.emit_stream {
                for (&bsr, &dsr) in BS_VEC.iter().zip(&A1_VEC) {
                    body.push(format!("fma.rn.f32 {bsr}, {dsr}, %f_om, {bsr};"));
                }
            }
            if pre > 0 {
                body.push(format!("@%p_pre bra L_b2{m}_nosc;"));
            }
            for e in 0..4usize {
                let bsr = BS_VEC[e];
                body.push(format!("fma.rn.f32 {bsr}, %f_al, {}, {bsr}; fma.rn.f32 {bsr}, %f_bt, {}, {bsr};", Q_VEC[e], V_VEC[e]));
                body.push(format!("fma.rn.f32 {}, %f_al, {}, {};", DQ_VEC[e], V_VEC[e], DQ_VEC[e]));
            }
            if pre > 0 {
                body.push(format!("L_b2{m}_nosc:"));
            }
            let emit_store_dv_part_4 = |body: &mut Vec<String>| {
                if spec.shifted {
                    for e in 0..4usize {
                        body.push(format!("add.f32 {}, {}, {};", T_VEC[e], A0_VEC[e], BS_VEC[e]));
                    }
                    body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                    emit_store_4_mode(body, "%rd_ptr", &T_VEC, spec.io_dtype, vec_mode, &format!("b2pst_{m}"));
                } else {
                    body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                    emit_store_4_mode(body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2pst_{m}"));
                }
                for (&tr, &bsr) in T_VEC.iter().zip(&BS_VEC) {
                    body.push(format!("neg.f32 {tr}, {bsr};"));
                }
                body.push("add.u64 %rd_ptr, %rd_danch_row, %rd_coff;".into());
                emit_store_4_mode(body, "%rd_ptr", &T_VEC, spec.io_dtype, vec_mode, &format!("b2pan_{m}"));
            };
            if !opts.last_partial {
                emit_explicit_ptr_dyn(&mut body, true);
                emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2src_{m}"));
            } else if explicit_n == 0 {
                emit_store_dv_part_4(&mut body);
            } else {
                body.push(format!("setp.eq.u32 %p_last, %r_s, {}; @%p_last bra L_b2{m}_st_part;", n_src - 1));
                emit_explicit_ptr_dyn(&mut body, true);
                emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, spec.io_dtype, vec_mode, &format!("b2src_{m}"));
                body.push(format!("bra L_b2{m}_st_done; L_b2{m}_st_part:"));
                emit_store_dv_part_4(&mut body);
                body.push(format!("L_b2{m}_st_done:"));
            }
            if is_anchored {
                // `BS_VEC` (`dv`) is dead after storing; reuse it for `d_bias_row = d_out * share_s * v_s`.
                for e in 0..4usize {
                    body.push(format!("mul.f32 {}, {}, %f_sc; mul.f32 {}, {}, {};", BS_VEC[e], A0_VEC[e], BS_VEC[e], BS_VEC[e], V_VEC[e]));
                }
                if !table_folded {
                    body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes;".into());
                    body.push("add.u64 %rd_ptr, %rd_dbias_row, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;".into());
                    emit_store_4_mode(&mut body, "%rd_ptr", &BS_VEC, ReductionIoDType::F32, vec_mode, &format!("b2db_{m}"));
                } else {
                    emit_sparse_accum_4(&mut body, &format!("db_{m}"), "%rd_db_cta", "%rd_bias", &BS_VEC, true, vec_mode);
                }
            }
            body.push(format!("add.u32 %r_s, %r_s, 1; bra L_ms_b2{m}; L_ms_b2{m}e:"));
            if spec.shifted && !opts.last_partial {
                body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                emit_store_4_mode(&mut body, "%rd_ptr", &A0_VEC, spec.io_dtype, vec_mode, &format!("b2dst_{m}"));
            }
            if !table_folded {
                body.push("add.u64 %rd_ptr, %rd_dq_row, %rd_fcoff;".into());
                emit_store_4_mode(&mut body, "%rd_ptr", &DQ_VEC, ReductionIoDType::F32, vec_mode, &format!("b2dq_{m}"));
            } else {
                emit_sparse_accum_4(&mut body, &format!("dq_{m}"), "%rd_dq_cta", "%rd_q", &DQ_VEC, false, vec_mode);
            }
        }
        body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_ms_c2{m};"));
    }
    body.push("L_ms_c2e:".into());

    if opts.want_dweights {
        let k_tile = layout.dw_k_tile;
        // Reduce `smem_dw[0..stride, k]` across threads for tile `[0, k_tile)`, add `d_score @ known.T`, store.
        let emit_reduce_dw_tile = |body: &mut Vec<String>, tag: &str, k0_reg: &str, len_reg: &str| {
            body.push("bar.sync 0;".into());
            body.push("mov.u32 %r_j, %r_tid;".into());
            body.push(format!("L_{tag}_rk: setp.ge.u32 %p_jd, %r_j, {len_reg}; @%p_jd bra L_{tag}_rke;"));
            body.push("mov.f32 %f_sum, 0f00000000; mov.u32 %r_t, 0;".into());
            body.push(format!("L_{tag}_rt: setp.ge.u32 %p_done, %r_t, {stride}; @%p_done bra L_{tag}_rte;"));
            body.push(format!("mad.lo.u32 %r_off, %r_t, {k_tile}, %r_j; shl.b32 %r_off, %r_off, 2;"));
            body.push("add.u32 %r_saddr, %r_dw_base, %r_off; ld.shared.f32 %f_tmp, [%r_saddr]; add.f32 %f_sum, %f_sum, %f_tmp;".into());
            body.push(format!("add.u32 %r_t, %r_t, 1; bra L_{tag}_rt; L_{tag}_rte:"));
            body.push(format!("add.u32 %r_k, {k0_reg}, %r_j;"));
            if spec.has_known {
                body.push("ld.param.u64 %rd_base, [p_known]; cvta.to.global.u64 %rd_base, %rd_base;".into());
                body.push("mov.u32 %r_s, 0;".into());
                body.push(format!("L_{tag}_rkn: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_{tag}_rkne;"));
                body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_dsh_base, %r_off; ld.shared.f32 %f_dsc, [%r_saddr];".into());
                body.push(format!("mad.lo.u32 %r_ks, %r_k, {n_src}, %r_s; mul.wide.u32 %rd_ptr, %r_ks, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr;"));
                body.push("ld.global.f32 %f_tmp, [%rd_ptr]; fma.rn.f32 %f_sum, %f_dsc, %f_tmp, %f_sum;".into());
                body.push(format!("add.u32 %r_s, %r_s, 1; bra L_{tag}_rkn; L_{tag}_rkne:"));
            }
            body.push(format!("ld.param.u64 %rd_base, [p_dweights]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_row, {}; add.u64 %rd_base, %rd_base, %rd_tmp;", r * 4));
            body.push("mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; st.global.f32 [%rd_ptr], %f_sum;".into());
            body.push(format!("add.u32 %r_j, %r_j, {stride}; bra L_{tag}_rk; L_{tag}_rke:"));
        };
        body.push(format!("mov.u32 %r_k0, 0; mov.u32 %r_klen, {k_tile};"));
        emit_reduce_dw_tile(&mut body, "dw0", "%r_k0", "%r_klen");
        if k_tile < r {
            body.push(format!("mov.u32 %r_k0, {k_tile};"));
            body.push(format!("L_dwt_loop: setp.ge.u32 %p_oob, %r_k0, {r}; @%p_oob bra L_dwt_end;"));
            body.push(format!("sub.u32 %r_klen, {r}, %r_k0; min.u32 %r_klen, %r_klen, {k_tile};"));
            body.push("bar.sync 0; mov.u32 %r_j, 0;".into());
            body.push("L_dwzt: setp.ge.u32 %p_jd, %r_j, %r_klen; @%p_jd bra L_dwzte;".into());
            body.push("shl.b32 %r_off, %r_j, 2; add.u32 %r_saddr, %r_dw_tbase, %r_off; st.shared.f32 [%r_saddr], 0f00000000;".into());
            body.push("add.u32 %r_j, %r_j, 1; bra L_dwzt; L_dwzte:".into());
            body.push("mul.wide.u32 %rd_col64, %r_tid, 4;".into());
            body.push("@!%p_vec bra L_dwt_cs;".into());
            for vec_mode in [true, false] {
                let m = if vec_mode { "v" } else { "s" };
                body.push(format!("L_dwt_c{m}: setp.ge.u64 %p_done, %rd_col64, %rd_cols64; @%p_done bra L_dwt_ce;"));
                if !vec_mode {
                    emit_lane_preds(&mut body);
                }
                body.push(format!("mul.lo.u64 %rd_coff, %rd_col64, {elem_bytes};"));
                body.push("shl.b64 %rd_fcoff, %rd_col64, 2;".into());
                if is_anchored {
                    let do_off = if spec.shifted { "%rd_coff" } else { "%rd_fcoff" };
                    body.push(format!("add.u64 %rd_ptr, %rd_dout_row, {do_off};"));
                    emit_load_4_mode(&mut body, &A0_VEC, "%rd_ptr", out_dt, vec_mode, &format!("dwt_do_{m}"));
                }
                for &dr in &DQ_VEC {
                    body.push(format!("mov.f32 {dr}, 0f00000000;"));
                }
                body.push("mov.u32 %r_s, 0;".into());
                body.push(format!("L_dwt_s{m}: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_dwt_s{m}e;"));
                body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_al_base, %r_off; ld.shared.f32 %f_al, [%r_saddr];".into());
                emit_load_source_4(&mut body, &format!("dwt_{m}"), vec_mode);
                for (&dr, &vr) in DQ_VEC.iter().zip(&V_VEC) {
                    body.push(format!("fma.rn.f32 {dr}, %f_al, {vr}, {dr};"));
                }
                if is_anchored {
                    body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
                    for e in 0..4usize {
                        body.push(format!("mul.f32 {}, {}, %f_sc; mul.f32 {}, {}, {};", BS_VEC[e], A0_VEC[e], BS_VEC[e], BS_VEC[e], V_VEC[e]));
                    }
                    emit_dw_accum_4(&mut body, &format!("dwt_b_{m}"), "%rd_bias", Some("%r_k0"), "%r_klen", &BS_VEC, true, vec_mode);
                }
                body.push(format!("add.u32 %r_s, %r_s, 1; bra L_dwt_s{m}; L_dwt_s{m}e:"));
                emit_dw_accum_4(&mut body, &format!("dwt_q_{m}"), "%rd_q", Some("%r_k0"), "%r_klen", &DQ_VEC, false, vec_mode);
                body.push(format!("add.u64 %rd_col64, %rd_col64, {vstride_cols}; bra L_dwt_c{m};"));
            }
            body.push("L_dwt_ce:".into());
            emit_reduce_dw_tile(&mut body, "dwt", "%r_k0", "%r_klen");
            body.push(format!("add.u32 %r_k0, %r_k0, {k_tile}; bra L_dwt_loop; L_dwt_end:"));
        }
    }

    if row_loop {
        body.push("bar.sync 0;".into());
        body.push("add.u64 %rd_row64, %rd_row64, %rd_nctas64; bra L_row_loop;".into());
    }

    if layout.fast_fwd_reg {
        let warps = plan.warps_per_block;
        let fwd_slots = layout.batched_red_slots;
        let vlen = layout.fast_r1_vlen;
        let n_halves = vlen / 4;
        let col_shift = if vlen == 8 { 3u32 } else { 2u32 };
        let slab_bytes = stride * 16;
        let emit_warp_sum = |body: &mut Vec<String>, reg: &str| {
            for delta in [16u32, 8, 4, 2, 1] {
                body.push(format!("mov.b32 %b_shfl_in, {reg}; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %f_shfl, %b_shfl_out; add.f32 {reg}, {reg}, %f_shfl;"));
            }
        };
        let emit_warp_max = |body: &mut Vec<String>, reg: &str| {
            for delta in [16u32, 8, 4, 2, 1] {
                body.push(format!("mov.b32 %b_shfl_in, {reg}; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %f_shfl, %b_shfl_out; max.f32 {reg}, {reg}, %f_shfl;"));
            }
        };
        let cvt_u = match spec.io_dtype {
            ReductionIoDType::Bf16 => "cvt.f32.bf16",
            ReductionIoDType::F16 => "cvt.f32.f16",
            ReductionIoDType::F32 => unreachable!("fast_fwd_reg requires BF16/F16"),
        };
        let pack_2 = match spec.io_dtype {
            ReductionIoDType::Bf16 => "cvt.rn.bf16x2.f32",
            ReductionIoDType::F16 => "cvt.rn.f16x2.f32",
            ReductionIoDType::F32 => unreachable!("fast_fwd_reg requires BF16/F16"),
        };
        let emit_unpack_pair = |body: &mut Vec<String>, r0: &str, r1: &str, dsts: &[&str; 4]| {
            body.push(format!("mov.b32 {{%h0, %h1}}, {r0}; {cvt_u} {}, %h0; {cvt_u} {}, %h1;", dsts[0], dsts[1]));
            body.push(format!("mov.b32 {{%h0, %h1}}, {r1}; {cvt_u} {}, %h0; {cvt_u} {}, %h1;", dsts[2], dsts[3]));
        };
        let emit_ld_io_v = |body: &mut Vec<String>, pfx: &str, ptr: &str| {
            if vlen == 8 {
                body.push(format!("ld.global.v4.b32 {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}}, [{ptr}];"));
            } else {
                body.push(format!("ld.global.v2.b32 {{{pfx}0, {pfx}1}}, [{ptr}];"));
            }
        };
        const VS: [&str; 4] = ["%f_v0", "%f_v1", "%f_v2", "%f_v3"];
        const TS: [&str; 4] = ["%f_t0", "%f_t1", "%f_t2", "%f_t3"];

        body.push("L_ffwd_entry:".into());
        // `p_starts[0..n_src]` is already staged in `%r_st_base` by `L_st_ld` before branching here.
        body.push(format!("shl.b32 %r_col, %r_tid, {col_shift}; setp.lt.u32 %p_active, %r_col, %r_cols;"));
        if layout.has_bias_cache {
            body.push("shl.b32 %r_off, %r_tid, 4; add.u32 %r_bcol_off, %r_bc_base, %r_off;".into());
        }
        if tail_n > 0 {
            for i in 0..vlen {
                body.push(format!("mov.f32 %f_rq{i}, 0f00000000;"));
            }
        }
        body.push("@!%p_active bra L_ffwd_init_dn;".into());
        body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
        if tail_n > 0 {
            body.push("add.u64 %rd_ptr, %rd_q, %rd_fcoff; ld.global.v4.f32 {%f_rq0, %f_rq1, %f_rq2, %f_rq3}, [%rd_ptr];".into());
            if vlen == 8 {
                body.push("ld.global.v4.f32 {%f_rq4, %f_rq5, %f_rq6, %f_rq7}, [%rd_ptr + 16];".into());
            }
        }
        if layout.has_bias_cache {
            for s in 0..n_src {
                if s == 0 {
                    body.push("add.u64 %rd_ptr, %rd_bias, %rd_fcoff;".into());
                } else {
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_df_bytes, {s}; add.u64 %rd_ptr, %rd_bias, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
                }
                for h in 0..n_halves {
                    if h == 0 {
                        body.push("ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_ptr];".into());
                    } else {
                        body.push("ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_ptr + 16];".into());
                    }
                    let sb_off = (s * n_halves + h) * slab_bytes;
                    if sb_off == 0 {
                        body.push("st.shared.v4.f32 [%r_bcol_off], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
                    } else {
                        body.push(format!("st.shared.v4.f32 [%r_bcol_off + {sb_off}], {{%f_t0, %f_t1, %f_t2, %f_t3}};"));
                    }
                }
            }
        }
        let out_is_io = spec.shifted && !opts.emit_stats;
        let str_is_io = opts.emit_stats || spec.shifted;
        body.push("L_ffwd_init_dn: bar.sync 0;".into());
        body.push("setp.eq.u32 %p_oob, %r_wrows, 0; @%p_oob bra L_exit;".into());
        body.push("setp.gt.u32 %p_oob, %r_wrows, %r_rows; @%p_oob bra L_exit;".into());
        body.push("div.u32 %r_per, %r_rows, %r_wrows; setp.eq.u32 %p_oob, %r_per, 0; @%p_oob bra L_exit;".into());
        body.push("setp.eq.u32 %p_fr1, %r_wrows, 1; @!%p_fr1 bra L_ffwd_rinit;".into());
        body.push("ld.param.u64 %rd_base, [p_weights]; cvta.to.global.u64 %rd_base, %rd_base; ld.global.f32 %f_kw, [%rd_base];".into());
        body.push("setp.eq.f32 %p_nz, %f_kw, 0f00000000;".into());
        body.push("L_ffwd_rinit: mov.u32 %r_row, %r_cta;".into());
        body.push("L_ffwd_row: setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
        body.push("@%p_fr1 bra L_ffwd_kw_ok;".into());
        body.push("div.u32 %r_wrow, %r_row, %r_per;".into());
        body.push("ld.param.u64 %rd_base, [p_weights]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_wrow, 4; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_kw, [%rd_ptr];".into());
        body.push("setp.eq.f32 %p_nz, %f_kw, 0f00000000;".into());
        body.push("L_ffwd_kw_ok:".into());
        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
        body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes}; mul.wide.u32 %rd_fcoff, %r_col, 4;"));

        // Front-load ALL `n_src` sources back-to-back into packed registers (one single HBM pass!).
        body.push("@!%p_active bra L_ffwd_p1;".into());
        if explicit_n > 0 {
            if opts.split_sources {
                for s in 0..explicit_n {
                    body.push(format!("ld.param.u64 %rd_base, [p_src_{s}]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;"));
                    emit_ld_io_v(&mut body, &format!("%b_rv_{s}_"), "%rd_ptr");
                }
            } else {
                body.push(format!("mul.lo.u64 %rd_tmp, %rd_row_off, {explicit_n}; ld.param.u64 %rd_base, [p_sources]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_coff;"));
                for s in 0..explicit_n {
                    if s > 0 {
                        body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                    }
                    emit_ld_io_v(&mut body, &format!("%b_rv_{s}_"), "%rd_ptr");
                }
            }
        }
        if opts.last_partial {
            let s = n_src - 1;
            body.push("ld.param.u64 %rd_base, [p_state]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_ld_io_v(&mut body, "%b_rdo", "%rd_ptr");
            body.push("ld.param.u64 %rd_base, [p_anchor]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_ld_io_v(&mut body, "%b_vp", "%rd_ptr");
            for h in 0..n_halves {
                let p0 = 2 * h;
                let p1 = p0 + 1;
                emit_unpack_pair(&mut body, &format!("%b_rdo{p0}"), &format!("%b_rdo{p1}"), &VS);
                emit_unpack_pair(&mut body, &format!("%b_vp{p0}"), &format!("%b_vp{p1}"), &TS);
                for i in 0..4 {
                    body.push(format!("sub.f32 %f_v{i}, %f_v{i}, %f_t{i};"));
                }
                body.push(format!("{pack_2} %b_rv_{s}_{p0}, %f_v1, %f_v0; {pack_2} %b_rv_{s}_{p1}, %f_v3, %f_v2;"));
            }
        }
        body.push("L_ffwd_p1:".into());
        if opts.emit_stats {
            body.push("mov.f32 %f_dq0, 0f00000000; mov.f32 %f_dq1, 0f00000000; mov.f32 %f_dq2, 0f00000000; mov.f32 %f_dq3, 0f00000000;".into());
            if n_halves == 2 {
                body.push("mov.f32 %f_dv0, 0f00000000; mov.f32 %f_dv1, 0f00000000; mov.f32 %f_dv2, 0f00000000; mov.f32 %f_dv3, 0f00000000;".into());
            }
        }
        for s in 0..n_src {
            let need_sc_s = s >= pre;
            if need_sc_s || opts.emit_stats {
                if need_sc_s {
                    body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;".into());
                }
                body.push(format!("@!%p_active bra L_ffwd_wr_{s};"));
                if opts.emit_stats {
                    let s4 = s * 4;
                    if s4 == 0 {
                        body.push("ld.shared.f32 %f_om, [%r_st_base];".into());
                    } else {
                        body.push(format!("ld.shared.f32 %f_om, [%r_st_base + {s4}];"));
                    }
                }
                for h in 0..n_halves {
                    let p0 = 2 * h;
                    let p1 = p0 + 1;
                    emit_unpack_pair(&mut body, &format!("%b_rv_{s}_{p0}"), &format!("%b_rv_{s}_{p1}"), &VS);
                    if need_sc_s {
                        for i in 0..4 {
                            let qi = h * 4 + i;
                            body.push(format!("mul.f32 %f_tmp, %f_rq{qi}, %f_kw; selp.f32 %f_tmp, 0f00000000, %f_tmp, %p_nz;"));
                            body.push(format!("fma.rn.f32 %f_acc0, %f_v{i}, %f_v{i}, %f_acc0; fma.rn.f32 %f_acc1, %f_v{i}, %f_tmp, %f_acc1;"));
                        }
                    }
                    if opts.emit_stats {
                        let dst = if h == 0 { "%f_dq" } else { "%f_dv" };
                        for i in 0..4 {
                            body.push(format!("fma.rn.f32 {dst}{i}, %f_om, %f_v{i}, {dst}{i};"));
                        }
                    }
                }
                body.push(format!("L_ffwd_wr_{s}:"));
                if need_sc_s {
                    emit_warp_sum(&mut body, "%f_acc0");
                    emit_warp_sum(&mut body, "%f_acc1");
                    body.push(format!("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_ffwd_sn_{s};"));
                    body.push(format!("mul.lo.u32 %r_off, %r_warp, {fwd_slots}; add.u32 %r_off, %r_off, {}; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_bred_base, %r_off;", s * 2));
                    body.push("st.shared.f32 [%r_saddr], %f_acc0; st.shared.f32 [%r_saddr + 4], %f_acc1;".into());
                    body.push(format!("L_ffwd_sn_{s}:"));
                }
            }
        }
        if opts.emit_stats {
            body.push("mov.f32 %f_acc2, 0f00000000;".into());
            body.push("@!%p_active bra L_ffwd_ssq_w;".into());
            for i in 0..4 {
                body.push(format!("fma.rn.f32 %f_acc2, %f_dq{i}, %f_dq{i}, %f_acc2;"));
            }
            if n_halves == 2 {
                for i in 0..4 {
                    body.push(format!("fma.rn.f32 %f_acc2, %f_dv{i}, %f_dv{i}, %f_acc2;"));
                }
            }
            body.push("L_ffwd_ssq_w:".into());
            emit_warp_sum(&mut body, "%f_acc2");
            body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_ffwd_red;".into());
            body.push(format!("mul.lo.u32 %r_off, %r_warp, {fwd_slots}; add.u32 %r_off, %r_off, {}; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_bred_base, %r_off;", n_src * 2));
            body.push("st.shared.f32 [%r_saddr], %f_acc2;".into());
        }

        // Single barrier + convergent warp-0 parallel softmax & stats flush.
        body.push("L_ffwd_red: bar.sync 0;".into());
        body.push("setp.eq.u32 %p_w0, %r_warp, 0; @!%p_w0 bra L_ffwd_p2;".into());
        body.push("mov.u32 %r_s, %r_lane;".into());
        body.push(format!("setp.lt.u32 %p_inw, %r_s, {n_src};"));
        body.push("mov.f32 %f_sc, 0fff800000; mov.f32 %f_vcnt, 0f00000000;".into());
        body.push("@!%p_inw bra L_ffwd_w0_sh;".into());
        body.push("mov.f32 %f_sq, 0f00000000; mov.f32 %f_dot, 0f00000000; mov.f32 %f_inv, 0f00000000;".into());
        if pre > 0 {
            body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre}; @!%p_pre bra L_ffwd_w0_calc;"));
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr; ld.param.u64 %rd_base, [p_fixed]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_sc, [%rd_ptr];", pre * 4));
            body.push("bra L_ffwd_w0_asc; L_ffwd_w0_calc:".into());
        }
        body.push("shl.b32 %r_off, %r_s, 3; add.u32 %r_saddr, %r_bred_base, %r_off;".into());
        let w_stride = fwd_slots * 4;
        for k in 0..warps {
            let base_k = k * w_stride;
            body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {base_k}]; add.f32 %f_sq, %f_sq, %f_tmp; ld.shared.f32 %f_tmp, [%r_saddr + {}]; add.f32 %f_dot, %f_dot, %f_tmp;", base_k + 4));
        }
        if spec.accurate {
            body.push("div.rn.f32 %f_tmp, %f_sq, %f_cols; add.f32 %f_tmp, %f_tmp, %f_eps; sqrt.rn.f32 %f_tmp, %f_tmp; div.rn.f32 %f_inv, 0f3f800000, %f_tmp;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; fma.rn.f32 %f_tmp, %f_sq, %f_tmp, %f_eps; rsqrt.approx.ftz.f32 %f_inv, %f_tmp;".into());
        }
        body.push("mul.f32 %f_sc, %f_dot, %f_inv; mul.f32 %f_sc, %f_sc, %f_fac;".into());
        if pre > 0 {
            body.push("L_ffwd_w0_asc:".into());
        }
        if spec.has_known {
            body.push("@%p_nz bra L_ffwd_kn_sk;".into());
            body.push("ld.param.u64 %rd_base, [p_known]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr]; fma.rn.f32 %f_sc, %f_kw, %f_tmp, %f_sc; L_ffwd_kn_sk:".into());
        }
        if spec.has_valid {
            body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_sc, %f_sc, 0fff800000, %p_vld; selp.f32 %f_vcnt, 0f3f800000, 0f00000000, %p_vld;".into());
        } else {
            body.push("mov.f32 %f_vcnt, 0f3f800000;".into());
        }
        body.push("L_ffwd_w0_sh:".into());
        body.push("mov.f32 %f_max, %f_sc;".into());
        emit_warp_max(&mut body, "%f_max");
        body.push(format!("sub.f32 %f_tmp, %f_sc, %f_max; mul.f32 %f_tmp, %f_tmp, 0f3fb8aa3b; {ex2} %f_tmp, %f_tmp; selp.f32 %f_sc, %f_tmp, 0f00000000, %p_inw;"));
        body.push("mov.f32 %f_sum, %f_sc;".into());
        emit_warp_sum(&mut body, "%f_sum");
        if is_anchored {
            emit_warp_sum(&mut body, "%f_vcnt");
            body.push("setp.eq.f32 %p_vld, %f_sum, %f_vcnt;".into());
            if spec.accurate {
                body.push("div.rn.f32 %f_scale, %f_vcnt, %f_sum;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_tmp, %f_sum; mul.f32 %f_scale, %f_vcnt, %f_tmp;".into());
            }
            body.push("selp.f32 %f_scale, 0f3f800000, %f_scale, %p_vld;".into());
        } else if spec.accurate {
            body.push("div.rn.f32 %f_scale, 0f3f800000, %f_sum;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_scale, %f_sum;".into());
        }
        body.push("mul.f32 %f_sc, %f_sc, %f_scale;".into());
        body.push("@!%p_inw bra L_ffwd_w0_sinv;".into());
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_sh_base, %r_off; st.shared.f32 [%r_saddr], %f_sc;".into());
        if opts.emit_stats {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; ld.param.u64 %rd_base, [p_shares_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_base, %rd_base, %rd_tmp; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; st.global.f32 [%rd_ptr], %f_sc;", n_src * 4));
            if tail_n > 0 {
                if pre > 0 {
                    body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre}; @%p_pre bra L_ffwd_w0_sinv;"));
                }
                body.push(format!("sub.u32 %r_k, %r_s, {pre}; mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr;", tail_n * 4));
                body.push("ld.param.u64 %rd_base, [p_dots_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; st.global.f32 [%rd_ptr], %f_dot;".into());
                body.push("ld.param.u64 %rd_base, [p_inv_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; st.global.f32 [%rd_ptr], %f_inv;".into());
            }
        }
        body.push("L_ffwd_w0_sinv:".into());
        if opts.emit_stats {
            body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_ffwd_p2;".into());
            body.push(format!("add.u32 %r_saddr, %r_bred_base, {}; mov.f32 %f_sq, 0f00000000;", n_src * 8));
            for k in 0..warps {
                let off_k = k * w_stride;
                body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {off_k}]; add.f32 %f_sq, %f_sq, %f_tmp;"));
            }
            if spec.accurate {
                body.push("div.rn.f32 %f_tmp, %f_sq, %f_cols; add.f32 %f_tmp, %f_tmp, %f_eps; sqrt.rn.f32 %f_tmp, %f_tmp; div.rn.f32 %f_sinv, 0f3f800000, %f_tmp;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; fma.rn.f32 %f_tmp, %f_sq, %f_tmp, %f_eps; rsqrt.approx.ftz.f32 %f_sinv, %f_tmp;".into());
            }
            body.push("st.shared.f32 [%r_sinv_off], %f_sinv;".into());
            body.push("ld.param.u64 %rd_base, [p_str_inv_out]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_row, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; st.global.f32 [%rd_ptr], %f_sinv;".into());
        }

        // Single barrier + register-resident Pass 2 (ZERO source/q/bias HBM re-reads!).
        body.push("L_ffwd_p2: bar.sync 0;".into());
        body.push("@!%p_active bra L_ffwd_next;".into());
        if opts.emit_stats {
            body.push("ld.shared.f32 %f_sinv, [%r_sinv_off];".into());
        }
        if spec.shifted && !opts.last_partial {
            body.push("ld.param.u64 %rd_base, [p_state]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            emit_ld_io_v(&mut body, "%b_rdo", "%rd_ptr");
        }
        for h in 0..n_halves {
            let p0 = 2 * h;
            let p1 = p0 + 1;
            body.push("mov.f32 %f_dv0, 0f00000000; mov.f32 %f_dv1, 0f00000000; mov.f32 %f_dv2, 0f00000000; mov.f32 %f_dv3, 0f00000000;".into());
            if opts.emit_stream {
                body.push("mov.f32 %f_dq0, 0f00000000; mov.f32 %f_dq1, 0f00000000; mov.f32 %f_dq2, 0f00000000; mov.f32 %f_dq3, 0f00000000;".into());
            }
            for s in 0..n_src {
                let s4 = s * 4;
                if s4 == 0 {
                    body.push("ld.shared.f32 %f_sc, [%r_sh_base]; ld.shared.f32 %f_om, [%r_st_base];".into());
                } else {
                    body.push(format!("ld.shared.f32 %f_sc, [%r_sh_base + {s4}]; ld.shared.f32 %f_om, [%r_st_base + {s4}];"));
                }
                emit_unpack_pair(&mut body, &format!("%b_rv_{s}_{p0}"), &format!("%b_rv_{s}_{p1}"), &VS);
                if is_anchored {
                    if layout.has_bias_cache {
                        let sb_off = (s * n_halves + h) * slab_bytes;
                        if sb_off == 0 {
                            body.push("ld.shared.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%r_bcol_off];".into());
                        } else {
                            body.push(format!("ld.shared.v4.f32 {{%f_bs0, %f_bs1, %f_bs2, %f_bs3}}, [%r_bcol_off + {sb_off}];"));
                        }
                    } else {
                        if s == 0 {
                            body.push("add.u64 %rd_ptr, %rd_bias, %rd_fcoff;".into());
                        } else {
                            body.push(format!("mul.lo.u64 %rd_tmp, %rd_df_bytes, {s}; add.u64 %rd_ptr, %rd_bias, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
                        }
                        if h == 0 {
                            body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr];".into());
                        } else {
                            body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr + 16];".into());
                        }
                    }
                    for i in 0..4 {
                        body.push(format!("mul.f32 %f_bs{i}, %f_bs{i}, %f_kw; selp.f32 %f_bs{i}, 0f00000000, %f_bs{i}, %p_nz; add.f32 %f_tmp, %f_om, %f_bs{i}; mul.f32 %f_tmp, %f_sc, %f_tmp; sub.f32 %f_tmp, %f_tmp, %f_om; fma.rn.f32 %f_dv{i}, %f_tmp, %f_v{i}, %f_dv{i};"));
                    }
                } else {
                    body.push("sub.f32 %f_tmp, %f_sc, %f_om;".into());
                    for i in 0..4 {
                        body.push(format!("fma.rn.f32 %f_dv{i}, %f_tmp, %f_v{i}, %f_dv{i};"));
                    }
                }
                if opts.emit_stats {
                    body.push("mul.f32 %f_tmp, %f_om, %f_sinv;".into());
                    for i in 0..4 {
                        body.push(format!("fma.rn.f32 %f_dq{i}, %f_tmp, %f_v{i}, %f_dq{i};"));
                    }
                } else if opts.emit_stream {
                    for i in 0..4 {
                        body.push(format!("fma.rn.f32 %f_dq{i}, %f_om, %f_v{i}, %f_dq{i};"));
                    }
                }
            }
            if spec.shifted {
                emit_unpack_pair(&mut body, &format!("%b_rdo{p0}"), &format!("%b_rdo{p1}"), &TS);
                for i in 0..4 {
                    body.push(format!("add.f32 %f_dv{i}, %f_dv{i}, %f_t{i};"));
                }
            }
            if out_is_io {
                body.push(format!("{pack_2} %b_vp{p0}, %f_dv1, %f_dv0; {pack_2} %b_vp{p1}, %f_dv3, %f_dv2;"));
            } else if h == 0 {
                body.push("ld.param.u64 %rd_base, [p_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_f_off; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff; st.global.v4.f32 [%rd_ptr], {%f_dv0, %f_dv1, %f_dv2, %f_dv3};".into());
            } else {
                body.push("ld.param.u64 %rd_base, [p_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_f_off; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff; st.global.v4.f32 [%rd_ptr + 16], {%f_dv0, %f_dv1, %f_dv2, %f_dv3};".into());
            }
            if opts.emit_stream {
                if str_is_io {
                    body.push(format!("{pack_2} %b_rdn{p0}, %f_dq1, %f_dq0; {pack_2} %b_rdn{p1}, %f_dq3, %f_dq2;"));
                } else if h == 0 {
                    body.push("ld.param.u64 %rd_base, [p_stream_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_f_off; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff; st.global.v4.f32 [%rd_ptr], {%f_dq0, %f_dq1, %f_dq2, %f_dq3};".into());
                } else {
                    body.push("ld.param.u64 %rd_base, [p_stream_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_f_off; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff; st.global.v4.f32 [%rd_ptr + 16], {%f_dq0, %f_dq1, %f_dq2, %f_dq3};".into());
                }
            }
        }
        if out_is_io {
            body.push("ld.param.u64 %rd_base, [p_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            if vlen == 8 {
                body.push("st.global.v4.b32 [%rd_ptr], {%b_vp0, %b_vp1, %b_vp2, %b_vp3};".into());
            } else {
                body.push("st.global.v2.b32 [%rd_ptr], {%b_vp0, %b_vp1};".into());
            }
        }
        if opts.emit_stream && str_is_io {
            body.push("ld.param.u64 %rd_base, [p_stream_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;".into());
            if vlen == 8 {
                body.push("st.global.v4.b32 [%rd_ptr], {%b_rdn0, %b_rdn1, %b_rdn2, %b_rdn3};".into());
            } else {
                body.push("st.global.v2.b32 [%rd_ptr], {%b_rdn0, %b_rdn1};".into());
            }
        }
        body.push("L_ffwd_next: add.u32 %r_row, %r_row, %r_nctas; bra L_ffwd_row;".into());
    }

    // Fast persistent `r == 1` (`!want_dweights`, `n_src <= 32`) backward path:
    // - Caches `p_query[0]`, `p_starts`, and `vcnt` once per CTA.
    // - Accumulates `d_q` (and `d_bias` when fitting within 2-CTA SMEM) in SMEM across all rows.
    // - When `opts.saved_stats` and/or `opts.skip_dstarts`, eliminates unused Pass-1 reductions,
    //   forward recomputation, and `dstream` SMEM staging.
    // - Replaces thread-0 serial softmax/VJP with one convergent warp-0 parallel reduction & VJP
    //   (2 CTA barriers per row total instead of 3+ and zero 1-thread serial bottlenecks).
    if opts.backward && layout.fast_r1_cols > 0 {
        let cmax = layout.fast_r1_cols;
        let red_slots = layout.batched_red_slots;
        let warps = plan.warps_per_block;
        let (need_score_red, need_dv_red, need_dsh_red, need_dsd_red) =
            opts.active_bwd_reductions(spec);
        let emit_warp_sum = |body: &mut Vec<String>, reg: &str| {
            for delta in [16u32, 8, 4, 2, 1] {
                body.push(format!("mov.b32 %b_shfl_in, {reg}; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %f_shfl, %b_shfl_out; add.f32 {reg}, {reg}, %f_shfl;"));
            }
        };
        let emit_warp_max = |body: &mut Vec<String>, reg: &str| {
            for delta in [16u32, 8, 4, 2, 1] {
                body.push(format!("mov.b32 %b_shfl_in, {reg}; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %f_shfl, %b_shfl_out; max.f32 {reg}, {reg}, %f_shfl;"));
            }
        };
        let emit_f1_warp0 = |body: &mut Vec<String>, p2_label: &str, stats_prefetched: bool| {
            let warp_red_slots = n_src * red_slots + u32::from(opts.stream_norm_bwd);
            let w_stride = warp_red_slots * 4;
            body.push("L_f1_red: bar.sync 0;".into());
            body.push(format!("setp.eq.u32 %p_w0, %r_warp, 0; @!%p_w0 bra {p2_label};"));
            if opts.stream_norm_bwd {
                // Reduce `ds_dot = sum_c d_normed[c] * stream[c]` across all warps and publish
                // `gamma = -(ds_dot * sinv^3) / cols` to `[%r_sinv_off]` for Pass 2 (broadcast
                // SMEM reads across warp 0, zero divergence, zero extra barrier).
                body.push(format!("add.u32 %r_saddr, %r_bred_base, {}; mov.f32 %f_gamma, 0f00000000;", n_src * red_slots * 4));
                for k in 0..warps {
                    let off_k = k * w_stride;
                    body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {off_k}]; add.f32 %f_gamma, %f_gamma, %f_tmp;"));
                }
                body.push("mul.f32 %f_tmp, %f_sinv, %f_sinv; mul.f32 %f_tmp, %f_tmp, %f_sinv; mul.f32 %f_gamma, %f_gamma, %f_tmp;".into());
                if spec.accurate {
                    body.push("div.rn.f32 %f_gamma, %f_gamma, %f_cols;".into());
                } else {
                    body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; mul.f32 %f_gamma, %f_gamma, %f_tmp;".into());
                }
                body.push("neg.f32 %f_gamma, %f_gamma;".into());
                body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @%p_lane0 st.shared.f32 [%r_sinv_off], %f_gamma;".into());
            }
            body.push("mov.u32 %r_s, %r_lane;".into());
            body.push(format!("setp.lt.u32 %p_inw, %r_s, {n_src};"));
            if !stats_prefetched {
                body.push(if opts.saved_stats {
                    "mov.f32 %f_sc, 0f00000000; mov.f32 %f_dsh, 0f00000000;".into()
                } else {
                    "mov.f32 %f_sc, 0fff800000; mov.f32 %f_dsh, 0f00000000;".into()
                });
            } else {
                body.push("mov.f32 %f_dsh, 0f00000000;".into());
            }
            body.push("@!%p_inw bra L_f1_w0_sh;".into());
            body.push("mov.f32 %f_sq, 0f00000000; mov.f32 %f_dot, 0f00000000; mov.f32 %f_dv, 0f00000000; mov.f32 %f_dsd, 0f00000000;".into());
            if opts.stream_norm_bwd && need_dsd_red {
                body.push("mov.f32 %f_acc5, 0f00000000;".into());
            }
            if stats_prefetched {
                body.push("mov.f32 %f_dot, %f_wacc;".into());
            } else if opts.saved_stats {
                // Issue saved-stats global reads ahead of the SMEM warp-partial reduction so
                // HBM/L2 latency overlaps the inter-warp SMEM reduction inside warp 0.
                body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; ld.param.u64 %rd_base, [p_shares]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_base, %rd_base, %rd_tmp; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_sc, [%rd_ptr];", n_src * 4));
                body.push("mov.f32 %f_inv, 0f00000000;".into());
                if tail_n > 0 {
                    if pre > 0 {
                        body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre}; @%p_pre bra L_f1_w0_ss_dn;"));
                    }
                    body.push(format!("sub.u32 %r_k, %r_s, {pre}; mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_k, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr;", tail_n * 4));
                    body.push("ld.param.u64 %rd_base, [p_dots]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_dot, [%rd_ptr];".into());
                    body.push("ld.param.u64 %rd_base, [p_inv]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_inv, [%rd_ptr];".into());
                    if pre > 0 {
                        body.push("L_f1_w0_ss_dn:".into());
                    }
                }
            }
            // Unrolled warp-partial reduction across `0..warps` (overlaps saved-stats global reads).
            body.push(format!("mul.lo.u32 %r_off, %r_s, {}; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_bred_base, %r_off;", red_slots));
            for k in 0..warps {
                let base_k = k * w_stride;
                let mut rslot = base_k;
                if need_score_red {
                    body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {rslot}]; add.f32 %f_sq, %f_sq, %f_tmp; ld.shared.f32 %f_tmp, [%r_saddr + {}]; add.f32 %f_dot, %f_dot, %f_tmp;", rslot + 4));
                    rslot += 8;
                }
                if need_dv_red {
                    body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {rslot}]; add.f32 %f_dv, %f_dv, %f_tmp;"));
                    rslot += 4;
                }
                if need_dsh_red {
                    body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {rslot}]; add.f32 %f_dsh, %f_dsh, %f_tmp;"));
                    rslot += 4;
                }
                if need_dsd_red {
                    body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {rslot}]; add.f32 %f_dsd, %f_dsd, %f_tmp;"));
                    rslot += 4;
                    if opts.stream_norm_bwd {
                        body.push(format!("ld.shared.f32 %f_tmp, [%r_saddr + {rslot}]; add.f32 %f_acc5, %f_acc5, %f_tmp;"));
                    }
                }
            }
            if opts.stream_norm_bwd && need_dsd_red {
                body.push("mul.f32 %f_dsd, %f_dsd, %f_sinv; fma.rn.f32 %f_dsd, %f_gamma, %f_acc5, %f_dsd;".into());
            }
            if !is_anchored {
                body.push("mov.f32 %f_dsh, %f_dv;".into());
            }
            if !opts.saved_stats {
                if pre > 0 {
                    body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre}; @!%p_pre bra L_f1_calc;"));
                    body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr; ld.param.u64 %rd_base, [p_fixed]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_sc, [%rd_ptr];", pre * 4));
                    body.push("mov.f32 %f_inv, 0f00000000; mov.f32 %f_dot, 0f00000000; bra L_f1_asc; L_f1_calc:".into());
                }
                if spec.accurate {
                    body.push("div.rn.f32 %f_tmp, %f_sq, %f_cols; add.f32 %f_tmp, %f_tmp, %f_eps; sqrt.rn.f32 %f_tmp, %f_tmp; div.rn.f32 %f_inv, 0f3f800000, %f_tmp;".into());
                } else {
                    body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; fma.rn.f32 %f_tmp, %f_sq, %f_tmp, %f_eps; rsqrt.approx.ftz.f32 %f_inv, %f_tmp;".into());
                }
                body.push("mul.f32 %f_sc, %f_dot, %f_inv; mul.f32 %f_sc, %f_sc, %f_fac;".into());
                if pre > 0 {
                    body.push("L_f1_asc:".into());
                }
                if spec.has_known {
                    body.push("@%p_nz bra L_f1_kn_sk;".into());
                    body.push("ld.param.u64 %rd_base, [p_known]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr]; fma.rn.f32 %f_sc, %f_kw, %f_tmp, %f_sc; L_f1_kn_sk:".into());
                }
                if spec.has_valid {
                    body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
                    body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_sc, %f_sc, 0fff800000, %p_vld;".into());
                }
            }
            // Convergent warp-0 section (all 32 lanes execute shuffles).
            body.push("L_f1_w0_sh:".into());
            if !opts.saved_stats {
                body.push("mov.f32 %f_max, %f_sc;".into());
                emit_warp_max(body, "%f_max");
                body.push(format!("sub.f32 %f_tmp, %f_sc, %f_max; mul.f32 %f_tmp, %f_tmp, 0f3fb8aa3b; {ex2} %f_tmp, %f_tmp; selp.f32 %f_sc, %f_tmp, 0f00000000, %p_inw;"));
                body.push("mov.f32 %f_sum, %f_sc;".into());
                emit_warp_sum(body, "%f_sum");
                if is_anchored {
                    body.push("setp.eq.f32 %p_vld, %f_sum, %f_vcnt;".into());
                    if spec.accurate {
                        body.push("div.rn.f32 %f_scale, %f_vcnt, %f_sum;".into());
                    } else {
                        body.push("rcp.approx.ftz.f32 %f_tmp, %f_sum; mul.f32 %f_scale, %f_vcnt, %f_tmp;".into());
                    }
                    body.push("selp.f32 %f_scale, 0f3f800000, %f_scale, %p_vld;".into());
                } else if spec.accurate {
                    body.push("div.rn.f32 %f_scale, 0f3f800000, %f_sum;".into());
                } else {
                    body.push("rcp.approx.ftz.f32 %f_scale, %f_sum;".into());
                }
                body.push("mul.f32 %f_sc, %f_sc, %f_scale;".into());
            }
            body.push("mul.f32 %f_bar, %f_sc, %f_dsh;".into());
            emit_warp_sum(body, "%f_bar");
            if is_anchored {
                if spec.accurate {
                    body.push("div.rn.f32 %f_bar, %f_bar, %f_vcnt;".into());
                } else {
                    body.push("rcp.approx.ftz.f32 %f_tmp, %f_vcnt; mul.f32 %f_bar, %f_bar, %f_tmp;".into());
                }
            }
            body.push(format!("@!%p_inw bra {p2_label};"));
            body.push("shl.b32 %r_off, %r_s, 2;".into());
            body.push("add.u32 %r_saddr, %r_sh_base, %r_off; st.shared.f32 [%r_saddr], %f_sc;".into());
            body.push("sub.f32 %f_tmp, %f_dsh, %f_bar; mul.f32 %f_dsc, %f_sc, %f_tmp;".into());
            if !opts.skip_dstarts || spec.has_known {
                body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr;", n_src * 4));
            }
            if !opts.skip_dstarts {
                if is_anchored {
                    body.push("sub.f32 %f_tmp, %f_sc, 0f3f800000; mul.f32 %f_tmp, %f_tmp, %f_dv;".into());
                } else {
                    body.push("neg.f32 %f_tmp, %f_dv;".into());
                }
                if opts.emit_stream {
                    body.push("add.f32 %f_tmp, %f_tmp, %f_dsd;".into());
                }
                body.push("ld.param.u64 %rd_base, [p_dstarts]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; st.global.f32 [%rd_ptr], %f_tmp;".into());
            }
            if spec.has_known {
                body.push("ld.param.u64 %rd_base, [p_dknown]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; st.global.f32 [%rd_ptr], %f_dsc;".into());
            }
            if pre > 0 {
                body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre}; @!%p_pre bra L_f1_w0_nfx;"));
                body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {}; mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_tmp, %rd_tmp, %rd_ptr; ld.param.u64 %rd_base, [p_dfixed]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_tmp; st.global.f32 [%rd_ptr], %f_dsc; L_f1_w0_nfx:", pre * 4));
            }
            body.push("mul.f32 %f_al, %f_dsc, %f_fac; mul.f32 %f_al, %f_al, %f_inv;".into());
            body.push("mul.f32 %f_bt, %f_al, %f_dot; mul.f32 %f_bt, %f_bt, %f_inv; mul.f32 %f_bt, %f_bt, %f_inv;".into());
            if spec.accurate {
                body.push("div.rn.f32 %f_bt, %f_bt, %f_cols;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_tmp, %f_cols; mul.f32 %f_bt, %f_bt, %f_tmp;".into());
            }
            body.push("neg.f32 %f_bt, %f_bt;".into());
            if pre > 0 {
                body.push("selp.f32 %f_al, 0f00000000, %f_al, %p_pre; selp.f32 %f_bt, 0f00000000, %f_bt, %p_pre;".into());
            }
            body.push("add.u32 %r_saddr, %r_al_base, %r_off; st.shared.f32 [%r_saddr], %f_al;".into());
            body.push("add.u32 %r_saddr, %r_bt_base, %r_off; st.shared.f32 [%r_saddr], %f_bt;".into());
        };

        body.push("L_f1_entry:".into());
        // `p_starts[0..n_src]` is already staged in `%r_st_base` by `L_st_ld`; compute `%f_vcnt` once per CTA.
        if is_anchored {
            if spec.has_valid {
                body.push("mov.f32 %f_vcnt, 0f00000000; mov.u32 %r_s, 0;".into());
                body.push("ld.param.u64 %rd_base, [p_valid]; cvta.to.global.u64 %rd_base, %rd_base;".into());
                body.push(format!("L_f1_vc: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_f1_vce;"));
                body.push("mul.wide.u32 %rd_ptr, %r_s, 4; add.u64 %rd_ptr, %rd_base, %rd_ptr; ld.global.f32 %f_tmp, [%rd_ptr];".into());
                body.push("setp.gt.f32 %p_vld, %f_tmp, 0f00000000; selp.f32 %f_tmp, 0f3f800000, 0f00000000, %p_vld; add.f32 %f_vcnt, %f_vcnt, %f_tmp; add.u32 %r_s, %r_s, 1; bra L_f1_vc; L_f1_vce:".into());
            } else {
                body.push(format!("mov.f32 %f_vcnt, 0f{:08x};", (n_src as f32).to_bits()));
            }
        }
        const VS: [&str; 4] = ["%f_v0", "%f_v1", "%f_v2", "%f_v3"];
        const DOS: [&str; 4] = ["%f_do0", "%f_do1", "%f_do2", "%f_do3"];
        const DSS: [&str; 4] = ["%f_ds0", "%f_ds1", "%f_ds2", "%f_ds3"];
        const DVS: [&str; 4] = ["%f_dv0", "%f_dv1", "%f_dv2", "%f_dv3"];
        const TS: [&str; 4] = ["%f_t0", "%f_t1", "%f_t2", "%f_t3"];
        if layout.fast_r1_reg {
            let vlen = layout.fast_r1_vlen;
            let n_halves = vlen / 4;
            let col_shift = if vlen == 8 { 3u32 } else { 2u32 };
            let slab_bytes = stride * 16;
            let warp_red_slots = n_src * red_slots + u32::from(opts.stream_norm_bwd);
            let cvt_u = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
                "cvt.f32.bf16"
            } else {
                "cvt.f32.f16"
            };
            let pack_2 = if matches!(spec.io_dtype, ReductionIoDType::Bf16) {
                "cvt.rn.bf16x2.f32"
            } else {
                "cvt.rn.f16x2.f32"
            };
            let emit_unpack_pair = |body: &mut Vec<String>, b0: &str, b1: &str, dst: &[&str; 4]| {
                body.push(format!("mov.b32 {{%h0, %h1}}, {b0}; {cvt_u} {}, %h0; {cvt_u} {}, %h1;", dst[0], dst[1]));
                body.push(format!("mov.b32 {{%h0, %h1}}, {b1}; {cvt_u} {}, %h0; {cvt_u} {}, %h1;", dst[2], dst[3]));
            };
            let emit_ld_io_v = |body: &mut Vec<String>, pfx: &str, ptr: &str| {
                if vlen == 8 {
                    body.push(format!("ld.global.v4.b32 {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}}, [{ptr}];"));
                } else {
                    body.push(format!("ld.global.v2.b32 {{{pfx}0, {pfx}1}}, [{ptr}];"));
                }
            };
            let emit_st_io_v = |body: &mut Vec<String>, ptr: &str, pfx: &str| {
                if vlen == 8 {
                    body.push(format!("st.global.v4.b32 [{ptr}], {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}};"));
                } else {
                    body.push(format!("st.global.v2.b32 [{ptr}], {{{pfx}0, {pfx}1}};"));
                }
            };
            body.push(format!("shl.b32 %r_col, %r_tid, {col_shift}; setp.lt.u32 %p_active, %r_col, %r_cols;"));
            if is_anchored {
                body.push("shl.b32 %r_off, %r_tid, 4; add.u32 %r_dbcol_off, %r_dba_base, %r_off;".into());
                if layout.has_bias_cache {
                    body.push("add.u32 %r_bcol_off, %r_bc_base, %r_off;".into());
                }
            }
            for i in 0..vlen {
                body.push(format!("mov.f32 %f_rq{i}, 0f00000000; mov.f32 %f_rdq{i}, 0f00000000;"));
            }
            body.push("@!%p_active bra L_f1r_init_dn;".into());
            body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_q, %rd_fcoff; ld.global.v4.f32 {%f_rq0, %f_rq1, %f_rq2, %f_rq3}, [%rd_ptr];".into());
            if vlen == 8 {
                body.push("ld.global.v4.f32 {%f_rq4, %f_rq5, %f_rq6, %f_rq7}, [%rd_ptr + 16];".into());
            }
            if is_anchored {
                body.push("mov.f32 %f_tmp, 0f00000000;".into());
                for s in 0..n_src {
                    if layout.has_bias_cache {
                        if s == 0 {
                            body.push("add.u64 %rd_ptr, %rd_bias, %rd_fcoff;".into());
                        } else {
                            body.push(format!("mul.lo.u64 %rd_tmp, %rd_df_bytes, {s}; add.u64 %rd_ptr, %rd_bias, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
                        }
                    }
                    for h in 0..n_halves {
                        let sb_off = (s * n_halves + h) * slab_bytes;
                        if layout.has_bias_cache {
                            if h == 0 {
                                body.push("ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_ptr];".into());
                            } else {
                                body.push("ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_ptr + 16];".into());
                            }
                            if sb_off == 0 {
                                body.push("st.shared.v4.f32 [%r_bcol_off], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
                            } else {
                                body.push(format!("st.shared.v4.f32 [%r_bcol_off + {sb_off}], {{%f_t0, %f_t1, %f_t2, %f_t3}};"));
                            }
                        }
                        if sb_off == 0 {
                            body.push("st.shared.v4.f32 [%r_dbcol_off], {%f_tmp, %f_tmp, %f_tmp, %f_tmp};".into());
                        } else {
                            body.push(format!("st.shared.v4.f32 [%r_dbcol_off + {sb_off}], {{%f_tmp, %f_tmp, %f_tmp, %f_tmp}};"));
                        }
                    }
                }
            }
            // Hoist loop-invariant byte offsets and shared global base pointers once outside `L_f1r_row`.
            body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
            body.push(format!(
                "ld.param.u64 %rd_dout_row, [p_dout]; cvta.to.global.u64 %rd_dout_row, %rd_dout_row; add.u64 %rd_dout_row, %rd_dout_row, {};",
                if spec.shifted { "%rd_coff" } else { "%rd_fcoff" }
            ));
            if opts.emit_stream {
                body.push(format!(
                    "ld.param.u64 %rd_dstr_row, [p_dstream]; cvta.to.global.u64 %rd_dstr_row, %rd_dstr_row; add.u64 %rd_dstr_row, %rd_dstr_row, {};",
                    if dstr_f32 { "%rd_fcoff" } else { "%rd_coff" }
                ));
            }
            if opts.emit_normed {
                body.push("ld.param.u64 %rd_out_row, [p_normed_out]; cvta.to.global.u64 %rd_out_row, %rd_out_row; add.u64 %rd_out_row, %rd_out_row, %rd_coff;".into());
            }
            if explicit_n > 0 && !opts.split_sources {
                body.push("ld.param.u64 %rd_src_row, [p_sources]; cvta.to.global.u64 %rd_src_row, %rd_src_row; add.u64 %rd_src_row, %rd_src_row, %rd_coff;".into());
                body.push("ld.param.u64 %rd_dsrc_row, [p_dsources]; cvta.to.global.u64 %rd_dsrc_row, %rd_dsrc_row; add.u64 %rd_dsrc_row, %rd_dsrc_row, %rd_coff;".into());
            }
            if has_state {
                body.push("ld.param.u64 %rd_state_row, [p_state]; cvta.to.global.u64 %rd_state_row, %rd_state_row; add.u64 %rd_state_row, %rd_state_row, %rd_coff;".into());
                body.push("ld.param.u64 %rd_dstate_row, [p_dstate]; cvta.to.global.u64 %rd_dstate_row, %rd_dstate_row; add.u64 %rd_dstate_row, %rd_dstate_row, %rd_coff;".into());
            }
            if opts.last_partial {
                body.push("ld.param.u64 %rd_anch_row, [p_anchor]; cvta.to.global.u64 %rd_anch_row, %rd_anch_row; add.u64 %rd_anch_row, %rd_anch_row, %rd_coff;".into());
                body.push("ld.param.u64 %rd_danch_row, [p_danchor]; cvta.to.global.u64 %rd_danch_row, %rd_danch_row; add.u64 %rd_danch_row, %rd_danch_row, %rd_coff;".into());
            }
            body.push("L_f1r_init_dn: bar.sync 0;".into());
            if opts.stream_norm_bwd {
                body.push("ld.param.u64 %rd_strout_row, [p_str_inv]; cvta.to.global.u64 %rd_strout_row, %rd_strout_row;".into());
            }
            body.push("setp.eq.u32 %p_oob, %r_wrows, 0; @%p_oob bra L_f1r_epilogue;".into());
            body.push("setp.gt.u32 %p_oob, %r_wrows, %r_rows; @%p_oob bra L_f1r_epilogue;".into());
            body.push("div.u32 %r_per, %r_rows, %r_wrows;".into());
            body.push("setp.eq.u32 %p_oob, %r_per, 0; @%p_oob bra L_f1r_epilogue;".into());
            // When `wrows == 1` (scalar-time folded), hoist `p_weights[0]` once outside the row loop
            // (eliminating per-row `div.u32` and `ld.global.f32`) with zero inner-loop branches.
            body.push("setp.eq.u32 %p_fr1, %r_wrows, 1;".into());
            body.push("@!%p_fr1 bra L_f1r_row_init;".into());
            body.push("ld.param.u64 %rd_base, [p_weights]; cvta.to.global.u64 %rd_base, %rd_base; ld.global.f32 %f_kw, [%rd_base];".into());
            body.push("setp.eq.f32 %p_nz, %f_kw, 0f00000000;".into());
            body.push("L_f1r_row_init: mov.u32 %r_row, %r_cta;".into());
            body.push("L_f1r_row: setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_f1r_epilogue;".into());

            // Row setup (keep minimal 64-bit state live across Pass 1 -> Pass 2).
            body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
            body.push("@%p_fr1 bra L_f1r_kw_ok;".into());
            body.push("div.u32 %r_wrow, %r_row, %r_per;".into());
            body.push("ld.param.u64 %rd_base, [p_weights]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_wrow, 4; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_kw, [%rd_ptr];".into());
            body.push("setp.eq.f32 %p_nz, %f_kw, 0f00000000;".into());
            body.push("L_f1r_kw_ok:".into());
            if opts.stream_norm_bwd {
                // Loaded by all threads (including warp 0) so `emit_f1_warp0` computes `gamma`.
                body.push("mul.wide.u32 %rd_tmp, %r_row, 4; add.u64 %rd_ptr, %rd_strout_row, %rd_tmp; ld.global.f32 %f_sinv, [%rd_ptr];".into());
            }

            // Front-load `dout`, optional `d_normed` / `dstream`, and ALL `n_src` sources back-to-back
            // into registers with 128-bit (`vlen=8`) or 64-bit (`vlen=4`) HBM loads.
            body.push("@!%p_active bra L_f1r_p1_start;".into());
            if spec.shifted {
                body.push("add.u64 %rd_ptr, %rd_dout_row, %rd_row_off;".into());
                emit_ld_io_v(&mut body, "%b_rdo", "%rd_ptr");
            } else {
                body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2; add.u64 %rd_ptr, %rd_dout_row, %rd_row_f_off;".into());
                body.push("ld.global.v4.f32 {%f_rdo0, %f_rdo1, %f_rdo2, %f_rdo3}, [%rd_ptr];".into());
                if vlen == 8 {
                    body.push("ld.global.v4.f32 {%f_rdo4, %f_rdo5, %f_rdo6, %f_rdo7}, [%rd_ptr + 16];".into());
                }
            }
            if opts.stream_norm_bwd {
                body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_row_off;".into());
                emit_ld_io_v(&mut body, "%b_rdn", "%rd_ptr");
            } else if need_dsd_red {
                if dstr_f32 {
                    body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2; add.u64 %rd_ptr, %rd_dstr_row, %rd_row_f_off;".into());
                    body.push("ld.global.v4.f32 {%f_ds0, %f_ds1, %f_ds2, %f_ds3}, [%rd_ptr];".into());
                    if vlen == 8 {
                        body.push("ld.global.v4.f32 {%f_ds4, %f_ds5, %f_ds6, %f_ds7}, [%rd_ptr + 16];".into());
                    }
                } else {
                    body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_row_off;".into());
                    emit_ld_io_v(&mut body, "%b_vp", "%rd_ptr");
                    emit_unpack_pair(&mut body, "%b_vp0", "%b_vp1", &DSS);
                    if vlen == 8 {
                        const DSS_HI: [&str; 4] = ["%f_ds4", "%f_ds5", "%f_ds6", "%f_ds7"];
                        emit_unpack_pair(&mut body, "%b_vp2", "%b_vp3", &DSS_HI);
                    }
                }
            }
            if explicit_n > 0 {
                if opts.split_sources {
                    for s in 0..explicit_n {
                        body.push(format!("ld.param.u64 %rd_base, [p_src_{s}]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;"));
                        emit_ld_io_v(&mut body, &format!("%b_rv_{s}_"), "%rd_ptr");
                    }
                } else {
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_row_off, {explicit_n}; add.u64 %rd_ptr, %rd_src_row, %rd_tmp;"));
                    for s in 0..explicit_n {
                        if s > 0 {
                            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_d_bytes;".into());
                        }
                        emit_ld_io_v(&mut body, &format!("%b_rv_{s}_"), "%rd_ptr");
                    }
                }
            }
            if opts.last_partial {
                let s = n_src - 1;
                body.push("add.u64 %rd_ptr, %rd_state_row, %rd_row_off;".into());
                emit_ld_io_v(&mut body, &format!("%b_rv_{s}_"), "%rd_ptr");
                body.push("add.u64 %rd_ptr, %rd_anch_row, %rd_row_off;".into());
                emit_ld_io_v(&mut body, "%b_vp", "%rd_ptr");
                for h in 0..n_halves {
                    let p0 = 2 * h;
                    let p1 = p0 + 1;
                    emit_unpack_pair(&mut body, &format!("%b_rv_{s}_{p0}"), &format!("%b_rv_{s}_{p1}"), &VS);
                    emit_unpack_pair(&mut body, &format!("%b_vp{p0}"), &format!("%b_vp{p1}"), &TS);
                    for i in 0..4 {
                        body.push(format!("sub.f32 %f_v{i}, %f_v{i}, %f_t{i};"));
                    }
                    body.push(format!("{pack_2} %b_rv_{s}_{p0}, %f_v1, %f_v0; {pack_2} %b_rv_{s}_{p1}, %f_v3, %f_v2;"));
                }
            }
            body.push("L_f1r_p1_start:".into());

            // Fused stream RMSNorm backward pre-reduction + optional `p_normed_out` write from
            // front-loaded `%b_rv_*` (zero extra HBM reads and zero extra CTA barriers!).
            if opts.stream_norm_bwd {
                body.push("mov.f32 %f_acc2, 0f00000000;".into());
                body.push("@!%p_active bra L_f1r_snb_wred;".into());
                for h in 0..n_halves {
                    let p0 = 2 * h;
                    let p1 = p0 + 1;
                    body.push("mov.f32 %f_dq0, 0f00000000; mov.f32 %f_dq1, 0f00000000; mov.f32 %f_dq2, 0f00000000; mov.f32 %f_dq3, 0f00000000;".into());
                    if opts.emit_normed {
                        body.push("mov.f32 %f_dv0, 0f00000000; mov.f32 %f_dv1, 0f00000000; mov.f32 %f_dv2, 0f00000000; mov.f32 %f_dv3, 0f00000000;".into());
                    }
                    for s in 0..n_src {
                        let s4 = s * 4;
                        if s4 == 0 {
                            body.push("ld.shared.f32 %f_om, [%r_st_base];".into());
                        } else {
                            body.push(format!("ld.shared.f32 %f_om, [%r_st_base + {s4}];"));
                        }
                        if opts.emit_normed {
                            body.push("mul.f32 %f_bt, %f_om, %f_sinv;".into());
                        }
                        emit_unpack_pair(&mut body, &format!("%b_rv_{s}_{p0}"), &format!("%b_rv_{s}_{p1}"), &VS);
                        for i in 0..4 {
                            body.push(format!("fma.rn.f32 %f_dq{i}, %f_om, %f_v{i}, %f_dq{i};"));
                            if opts.emit_normed {
                                body.push(format!("fma.rn.f32 %f_dv{i}, %f_bt, %f_v{i}, %f_dv{i};"));
                            }
                        }
                    }
                    if opts.emit_normed {
                        body.push(format!("{pack_2} %b_vp{p0}, %f_dv1, %f_dv0; {pack_2} %b_vp{p1}, %f_dv3, %f_dv2;"));
                    }
                    // Retain `stream` in `%f_ds0..vlen` so Pass 2 computes `d_stream = sinv * d_normed + gamma * stream`
                    // directly without re-unpacking all `n_src` sources.
                    for i in 0..4 {
                        let dsi = h * 4 + i;
                        body.push(format!("mov.f32 %f_ds{dsi}, %f_dq{i};"));
                    }
                    emit_unpack_pair(&mut body, &format!("%b_rdn{p0}"), &format!("%b_rdn{p1}"), &TS);
                    for i in 0..4 {
                        body.push(format!("fma.rn.f32 %f_acc2, %f_t{i}, %f_dq{i}, %f_acc2;"));
                    }
                }
                if opts.emit_normed {
                    body.push("add.u64 %rd_ptr, %rd_out_row, %rd_row_off;".into());
                    emit_st_io_v(&mut body, "%rd_ptr", "%b_vp");
                }
                body.push("L_f1r_snb_wred:".into());
                emit_warp_sum(&mut body, "%f_acc2");
                body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_f1r_snb_dn;".into());
                body.push(format!("mul.lo.u32 %r_off, %r_warp, {warp_red_slots}; add.u32 %r_off, %r_off, {}; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_bred_base, %r_off;", n_src * red_slots));
                body.push("st.shared.f32 [%r_saddr], %f_acc2; L_f1r_snb_dn:".into());
            }

            // Unrolled Pass 1: unpack front-loaded `%b_rv_{s}_*`, read bank-conflict-free SMEM
            // `bias[s, h]`, and reduce active warp sums with zero inner-loop branches.
            for s in 0..n_src {
                if need_score_red && s >= pre {
                    body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;".into());
                }
                if need_dv_red {
                    body.push("mov.f32 %f_acc2, 0f00000000;".into());
                }
                if need_dsh_red {
                    body.push("mov.f32 %f_acc3, 0f00000000;".into());
                }
                if need_dsd_red {
                    body.push("mov.f32 %f_acc4, 0f00000000;".into());
                    if opts.stream_norm_bwd {
                        body.push("mov.f32 %f_acc5, 0f00000000;".into());
                    }
                }
                body.push(format!("@!%p_active bra L_f1r_wred_{s};"));
                if need_dsh_red {
                    let st_off = s * 4;
                    if st_off == 0 {
                        body.push("ld.shared.f32 %f_om, [%r_st_base];".into());
                    } else {
                        body.push(format!("ld.shared.f32 %f_om, [%r_st_base + {st_off}];"));
                    }
                }
                for h in 0..n_halves {
                    let p0 = 2 * h;
                    let p1 = p0 + 1;
                    emit_unpack_pair(&mut body, &format!("%b_rv_{s}_{p0}"), &format!("%b_rv_{s}_{p1}"), &VS);
                    if need_score_red && s >= pre {
                        for i in 0..4 {
                            let qi = h * 4 + i;
                            body.push(format!("mul.f32 %f_tmp, %f_rq{qi}, %f_kw; selp.f32 %f_tmp, 0f00000000, %f_tmp, %p_nz;"));
                            body.push(format!("fma.rn.f32 %f_acc0, %f_v{i}, %f_v{i}, %f_acc0; fma.rn.f32 %f_acc1, %f_v{i}, %f_tmp, %f_acc1;"));
                        }
                    }
                    if need_dsh_red {
                        if layout.has_bias_cache {
                            let sb_off = (s * n_halves + h) * slab_bytes;
                            if sb_off == 0 {
                                body.push("ld.shared.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%r_bcol_off];".into());
                            } else {
                                body.push(format!("ld.shared.v4.f32 {{%f_bs0, %f_bs1, %f_bs2, %f_bs3}}, [%r_bcol_off + {sb_off}];"));
                            }
                        } else {
                            if s == 0 {
                                body.push("add.u64 %rd_ptr, %rd_bias, %rd_fcoff;".into());
                            } else {
                                body.push(format!("mul.lo.u64 %rd_tmp, %rd_df_bytes, {s}; add.u64 %rd_ptr, %rd_bias, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
                            }
                            if h == 0 {
                                body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr];".into());
                            } else {
                                body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr + 16];".into());
                            }
                        }
                        for i in 0..4 {
                            body.push(format!("mul.f32 %f_bs{i}, %f_bs{i}, %f_kw; selp.f32 %f_bs{i}, 0f00000000, %f_bs{i}, %p_nz; add.f32 %f_bs{i}, %f_om, %f_bs{i};"));
                        }
                    }
                    if need_dv_red || need_dsh_red {
                        if spec.shifted {
                            emit_unpack_pair(&mut body, &format!("%b_rdo{p0}"), &format!("%b_rdo{p1}"), &DOS);
                        }
                        for i in 0..4 {
                            let do_reg = if spec.shifted {
                                format!("%f_do{i}")
                            } else {
                                format!("%f_rdo{}", h * 4 + i)
                            };
                            body.push(format!("mul.f32 %f_tmp, {do_reg}, %f_v{i};"));
                            if need_dv_red {
                                body.push("add.f32 %f_acc2, %f_acc2, %f_tmp;".into());
                            }
                            if need_dsh_red {
                                body.push(format!("fma.rn.f32 %f_acc3, %f_tmp, %f_bs{i}, %f_acc3;"));
                            }
                        }
                    }
                    if need_dsd_red {
                        if opts.stream_norm_bwd {
                            emit_unpack_pair(&mut body, &format!("%b_rdn{p0}"), &format!("%b_rdn{p1}"), &TS);
                            for i in 0..4 {
                                let dsi = h * 4 + i;
                                body.push(format!("fma.rn.f32 %f_acc4, %f_t{i}, %f_v{i}, %f_acc4; fma.rn.f32 %f_acc5, %f_ds{dsi}, %f_v{i}, %f_acc5;"));
                            }
                        } else {
                            for i in 0..4 {
                                let dsi = h * 4 + i;
                                body.push(format!("fma.rn.f32 %f_acc4, %f_ds{dsi}, %f_v{i}, %f_acc4;"));
                            }
                        }
                    }
                }
                body.push(format!("L_f1r_wred_{s}:"));
                if need_score_red && s >= pre {
                    emit_warp_sum(&mut body, "%f_acc0");
                    emit_warp_sum(&mut body, "%f_acc1");
                }
                if need_dv_red {
                    emit_warp_sum(&mut body, "%f_acc2");
                }
                if need_dsh_red {
                    emit_warp_sum(&mut body, "%f_acc3");
                }
                if need_dsd_red {
                    emit_warp_sum(&mut body, "%f_acc4");
                    if opts.stream_norm_bwd {
                        emit_warp_sum(&mut body, "%f_acc5");
                    }
                }
                body.push(format!("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_f1r_sn_{s};"));
                body.push(format!("mul.lo.u32 %r_off, %r_warp, {warp_red_slots}; add.u32 %r_off, %r_off, {}; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_bred_base, %r_off;", s * red_slots));
                let mut slot_off = 0u32;
                if need_score_red {
                    if s >= pre {
                        body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc0; st.shared.f32 [%r_saddr + {}], %f_acc1;", slot_off + 4));
                    } else {
                        body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], 0f00000000; st.shared.f32 [%r_saddr + {}], 0f00000000;", slot_off + 4));
                    }
                    slot_off += 8;
                }
                if need_dv_red {
                    body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc2;"));
                    slot_off += 4;
                }
                if need_dsh_red {
                    body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc3;"));
                    slot_off += 4;
                }
                if need_dsd_red {
                    body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc4;"));
                    slot_off += 4;
                    if opts.stream_norm_bwd {
                        body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc5;"));
                    }
                }
                body.push(format!("L_f1r_sn_{s}:"));
            }

            // Single barrier + convergent warp-0 parallel softmax/VJP (+ `gamma` when `stream_norm_bwd`).
            emit_f1_warp0(&mut body, "L_f1r_p2", false);

            // Single barrier + unrolled Pass 2: zero global `bias`/`v`/`q` reads, 128-bit HBM stores!
            body.push("L_f1r_p2: bar.sync 0;".into());
            body.push("@!%p_active bra L_f1r_next;".into());
            if opts.emit_stream {
                if opts.stream_norm_bwd {
                    body.push("ld.shared.f32 %f_gamma, [%r_sinv_off];".into());
                    for h in 0..n_halves {
                        let p0 = 2 * h;
                        let p1 = p0 + 1;
                        emit_unpack_pair(&mut body, &format!("%b_rdn{p0}"), &format!("%b_rdn{p1}"), &TS);
                        for i in 0..4 {
                            let dsi = h * 4 + i;
                            body.push(format!("mul.f32 %f_tmp, %f_sinv, %f_t{i}; fma.rn.f32 %f_ds{dsi}, %f_gamma, %f_ds{dsi}, %f_tmp;"));
                        }
                    }
                } else if dstr_f32 {
                    body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2; add.u64 %rd_ptr, %rd_dstr_row, %rd_row_f_off;".into());
                    body.push("ld.global.v4.f32 {%f_ds0, %f_ds1, %f_ds2, %f_ds3}, [%rd_ptr];".into());
                    if vlen == 8 {
                        body.push("ld.global.v4.f32 {%f_ds4, %f_ds5, %f_ds6, %f_ds7}, [%rd_ptr + 16];".into());
                    }
                } else {
                    body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_row_off;".into());
                    emit_ld_io_v(&mut body, "%b_vp", "%rd_ptr");
                    emit_unpack_pair(&mut body, "%b_vp0", "%b_vp1", &DSS);
                    if vlen == 8 {
                        const DSS_HI: [&str; 4] = ["%f_ds4", "%f_ds5", "%f_ds6", "%f_ds7"];
                        emit_unpack_pair(&mut body, "%b_vp2", "%b_vp3", &DSS_HI);
                    }
                }
            }
            for s in 0..n_src {
                let is_part_s = opts.last_partial && s == n_src - 1;
                let s4 = s * 4;
                if s4 == 0 {
                    body.push("ld.shared.f32 %f_sc, [%r_sh_base]; ld.shared.f32 %f_om, [%r_st_base];".into());
                    if s >= pre {
                        body.push("ld.shared.f32 %f_al, [%r_al_base]; ld.shared.f32 %f_bt, [%r_bt_base];".into());
                    }
                } else {
                    body.push(format!("ld.shared.f32 %f_sc, [%r_sh_base + {s4}]; ld.shared.f32 %f_om, [%r_st_base + {s4}];"));
                    if s >= pre {
                        body.push(format!("ld.shared.f32 %f_al, [%r_al_base + {s4}]; ld.shared.f32 %f_bt, [%r_bt_base + {s4}];"));
                    }
                }
                if s >= pre {
                    body.push("mul.f32 %f_al, %f_al, %f_kw; selp.f32 %f_al, 0f00000000, %f_al, %p_nz;".into());
                }
                for h in 0..n_halves {
                    let p0 = 2 * h;
                    let p1 = p0 + 1;
                    emit_unpack_pair(&mut body, &format!("%b_rv_{s}_{p0}"), &format!("%b_rv_{s}_{p1}"), &VS);
                    if spec.shifted {
                        emit_unpack_pair(&mut body, &format!("%b_rdo{p0}"), &format!("%b_rdo{p1}"), &DOS);
                    }
                    if is_anchored {
                        let sb_off = (s * n_halves + h) * slab_bytes;
                        if layout.has_bias_cache {
                            if sb_off == 0 {
                                body.push("ld.shared.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%r_bcol_off];".into());
                            } else {
                                body.push(format!("ld.shared.v4.f32 {{%f_bs0, %f_bs1, %f_bs2, %f_bs3}}, [%r_bcol_off + {sb_off}];"));
                            }
                        } else {
                            if s == 0 {
                                body.push("add.u64 %rd_ptr, %rd_bias, %rd_fcoff;".into());
                            } else {
                                body.push(format!("mul.lo.u64 %rd_tmp, %rd_df_bytes, {s}; add.u64 %rd_ptr, %rd_bias, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
                            }
                            if h == 0 {
                                body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr];".into());
                            } else {
                                body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr + 16];".into());
                            }
                        }
                        for i in 0..4 {
                            let do_reg = if spec.shifted {
                                format!("%f_do{i}")
                            } else {
                                format!("%f_rdo{}", h * 4 + i)
                            };
                            body.push(format!("mul.f32 %f_bs{i}, %f_bs{i}, %f_kw; selp.f32 %f_bs{i}, 0f00000000, %f_bs{i}, %p_nz; add.f32 %f_bs{i}, %f_om, %f_bs{i};"));
                            body.push(format!("mul.f32 %f_db{i}, {do_reg}, %f_sc; mul.f32 %f_db{i}, %f_db{i}, %f_v{i};"));
                        }
                        body.push(format!("@%p_nz bra L_f1r_dbsk_{s}_{h};"));
                        if sb_off == 0 {
                            body.push("ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_dbcol_off];".into());
                        } else {
                            body.push(format!("ld.shared.v4.f32 {{%f_t0, %f_t1, %f_t2, %f_t3}}, [%r_dbcol_off + {sb_off}];"));
                        }
                        body.push("fma.rn.f32 %f_t0, %f_kw, %f_db0, %f_t0; fma.rn.f32 %f_t1, %f_kw, %f_db1, %f_t1; fma.rn.f32 %f_t2, %f_kw, %f_db2, %f_t2; fma.rn.f32 %f_t3, %f_kw, %f_db3, %f_t3;".into());
                        if sb_off == 0 {
                            body.push("st.shared.v4.f32 [%r_dbcol_off], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
                        } else {
                            body.push(format!("st.shared.v4.f32 [%r_dbcol_off + {sb_off}], {{%f_t0, %f_t1, %f_t2, %f_t3}};"));
                        }
                        body.push(format!("L_f1r_dbsk_{s}_{h}:"));
                    }
                    for i in 0..4 {
                        let qi = h * 4 + i;
                        let do_reg = if spec.shifted {
                            format!("%f_do{i}")
                        } else {
                            format!("%f_rdo{qi}")
                        };
                        if is_anchored {
                            body.push(format!("mul.f32 %f_tmp, %f_sc, %f_bs{i}; sub.f32 %f_tmp, %f_tmp, %f_om;"));
                        } else if i == 0 {
                            body.push("sub.f32 %f_tmp, %f_sc, %f_om;".into());
                        }
                        body.push(format!("mul.f32 %f_dv{i}, {do_reg}, %f_tmp;"));
                        if opts.emit_stream {
                            body.push(format!("fma.rn.f32 %f_dv{i}, %f_ds{qi}, %f_om, %f_dv{i};"));
                        }
                        if s >= pre {
                            body.push(format!("fma.rn.f32 %f_dv{i}, %f_al, %f_rq{qi}, %f_dv{i}; fma.rn.f32 %f_dv{i}, %f_bt, %f_v{i}, %f_dv{i}; fma.rn.f32 %f_rdq{qi}, %f_al, %f_v{i}, %f_rdq{qi};"));
                        }
                    }
                    if is_part_s {
                        if spec.shifted {
                            for i in 0..4 {
                                body.push(format!("add.f32 %f_t{i}, %f_do{i}, %f_dv{i};"));
                            }
                            body.push(format!("{pack_2} %b_vp{p0}, %f_t1, %f_t0; {pack_2} %b_vp{p1}, %f_t3, %f_t2;"));
                        } else {
                            body.push(format!("{pack_2} %b_vp{p0}, %f_dv1, %f_dv0; {pack_2} %b_vp{p1}, %f_dv3, %f_dv2;"));
                        }
                        for i in 0..4 {
                            body.push(format!("neg.f32 %f_t{i}, %f_dv{i};"));
                        }
                        body.push(format!("{pack_2} %b_rv_{s}_{p0}, %f_t1, %f_t0; {pack_2} %b_rv_{s}_{p1}, %f_t3, %f_t2;"));
                    } else {
                        body.push(format!("{pack_2} %b_vp{p0}, %f_dv1, %f_dv0; {pack_2} %b_vp{p1}, %f_dv3, %f_dv2;"));
                    }
                }
                if is_part_s {
                    body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_row_off;".into());
                    emit_st_io_v(&mut body, "%rd_ptr", "%b_vp");
                    body.push("add.u64 %rd_ptr, %rd_danch_row, %rd_row_off;".into());
                    emit_st_io_v(&mut body, "%rd_ptr", &format!("%b_rv_{s}_"));
                } else if opts.split_sources {
                    body.push(format!("ld.param.u64 %rd_base, [p_dsrc_{s}]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_ptr, %rd_base, %rd_row_off; add.u64 %rd_ptr, %rd_ptr, %rd_coff;"));
                    emit_st_io_v(&mut body, "%rd_ptr", "%b_vp");
                } else {
                    body.push(format!("mul.lo.u64 %rd_tmp, %rd_row_off, {explicit_n}; add.u64 %rd_ptr, %rd_dsrc_row, %rd_tmp;"));
                    if s > 0 {
                        body.push(format!("mul.lo.u64 %rd_tmp, %rd_d_bytes, {s}; add.u64 %rd_ptr, %rd_ptr, %rd_tmp;"));
                    }
                    emit_st_io_v(&mut body, "%rd_ptr", "%b_vp");
                }
            }
            if spec.shifted && !opts.last_partial {
                body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_row_off;".into());
                emit_st_io_v(&mut body, "%rd_ptr", "%b_rdo");
            }
            body.push("L_f1r_next: add.u32 %r_row, %r_row, %r_nctas; bra L_f1r_row;".into());

            // Epilogue: flush register-resident `dq` and bank-conflict-free SMEM `db` accumulators.
            body.push("L_f1r_epilogue: @!%p_active bra L_exit;".into());
            body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dq_cta, %rd_fcoff; st.global.v4.f32 [%rd_ptr], {%f_rdq0, %f_rdq1, %f_rdq2, %f_rdq3};".into());
            if vlen == 8 {
                body.push("st.global.v4.f32 [%rd_ptr + 16], {%f_rdq4, %f_rdq5, %f_rdq6, %f_rdq7};".into());
            }
            if is_anchored {
                for s in 0..n_src {
                    if s == 0 {
                        body.push("add.u64 %rd_ptr, %rd_db_cta, %rd_fcoff;".into());
                    } else {
                        body.push(format!("mul.lo.u64 %rd_tmp, %rd_df_bytes, {s}; add.u64 %rd_ptr, %rd_db_cta, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;"));
                    }
                    for h in 0..n_halves {
                        let sb_off = (s * n_halves + h) * slab_bytes;
                        if sb_off == 0 {
                            body.push("ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_dbcol_off];".into());
                        } else {
                            body.push(format!("ld.shared.v4.f32 {{%f_t0, %f_t1, %f_t2, %f_t3}}, [%r_dbcol_off + {sb_off}];"));
                        }
                        if h == 0 {
                            body.push("st.global.v4.f32 [%rd_ptr], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
                        } else {
                            body.push("st.global.v4.f32 [%rd_ptr + 16], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
                        }
                    }
                }
            }
        } else {
        // Load `p_query[0, 0..cols]` into SMEM once and zero `dq_acc` SMEM.
        body.push("mov.f32 %f_tmp, 0f00000000;".into());
        body.push("shl.b32 %r_col, %r_tid, 2;".into());
        body.push(format!("L_f1_initq: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_initqe;"));
        body.push("shl.b32 %r_off, %r_col, 2;".into());
        body.push("add.u32 %r_saddr, %r_dqa_base, %r_off; st.shared.v4.f32 [%r_saddr], {%f_tmp, %f_tmp, %f_tmp, %f_tmp};".into());
        body.push("setp.lt.u32 %p_vld, %r_col, %r_cols; @!%p_vld bra L_f1_initqn;".into());
        body.push("mul.wide.u32 %rd_fcoff, %r_col, 4; add.u64 %rd_ptr, %rd_q, %rd_fcoff; ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_ptr];".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_off; st.shared.v4.f32 [%r_saddr], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
        body.push(format!("L_f1_initqn: add.u32 %r_col, %r_col, {}; bra L_f1_initq; L_f1_initqe:", stride * 4));
        if layout.has_db_acc {
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_f1_zdb_s: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_f1_zdb_e;"));
            body.push("shl.b32 %r_col, %r_tid, 2;".into());
            body.push(format!("L_f1_zdb_c: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_zdb_ce;"));
            body.push(format!("mad.lo.u32 %r_off, %r_s, {cmax}, %r_col; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_dba_base, %r_off;"));
            body.push("st.shared.v4.f32 [%r_saddr], {%f_tmp, %f_tmp, %f_tmp, %f_tmp};".into());
            body.push(format!("add.u32 %r_col, %r_col, {}; bra L_f1_zdb_c; L_f1_zdb_ce: add.u32 %r_s, %r_s, 1; bra L_f1_zdb_s; L_f1_zdb_e:", stride * 4));
        } else if is_anchored {
            body.push("cvt.u64.u32 %rd_zi, %r_tid;".into());
            body.push("L_f1_zb: setp.ge.u64 %p_done, %rd_zi, %rd_btbl_el; @%p_done bra L_f1_zbe;".into());
            body.push("shl.b64 %rd_tmp, %rd_zi, 2; add.u64 %rd_ptr, %rd_db_cta, %rd_tmp; st.global.f32 [%rd_ptr], 0f00000000;".into());
            body.push(format!("add.u64 %rd_zi, %rd_zi, {stride}; bra L_f1_zb; L_f1_zbe:"));
        }
        body.push("bar.sync 0;".into());
        body.push("setp.eq.u32 %p_oob, %r_wrows, 0; @%p_oob bra L_f1_epilogue;".into());
        body.push("setp.gt.u32 %p_oob, %r_wrows, %r_rows; @%p_oob bra L_f1_epilogue;".into());
        body.push("div.u32 %r_per, %r_rows, %r_wrows;".into());
        body.push("setp.eq.u32 %p_oob, %r_per, 0; @%p_oob bra L_f1_epilogue;".into());
        body.push("mov.u32 %r_row, %r_cta;".into());
        body.push("L_f1_row: setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_f1_epilogue;".into());

        // Row pointer setup.
        body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
        body.push("shl.b64 %rd_row_f_off, %rd_row_el, 2;".into());
        if explicit_n > 0 && !opts.split_sources {
            body.push(format!("mul.lo.u64 %rd_src_off, %rd_row_off, {explicit_n};"));
            body.push("ld.param.u64 %rd_base, [p_sources]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_src_row, %rd_base, %rd_src_off;".into());
            body.push("ld.param.u64 %rd_base, [p_dsources]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dsrc_row, %rd_base, %rd_src_off;".into());
        }
        if has_state {
            body.push("ld.param.u64 %rd_base, [p_state]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_state_row, %rd_base, %rd_row_off;".into());
            body.push("ld.param.u64 %rd_base, [p_dstate]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dstate_row, %rd_base, %rd_row_off;".into());
        }
        if opts.last_partial {
            body.push("ld.param.u64 %rd_base, [p_anchor]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_anch_row, %rd_base, %rd_row_off;".into());
            body.push("ld.param.u64 %rd_base, [p_danchor]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_danch_row, %rd_base, %rd_row_off;".into());
        }
        if pre > 0 {
            body.push(format!("mul.wide.u32 %rd_tmp, %r_row, {};", pre * 4));
            if !opts.saved_stats {
                body.push("ld.param.u64 %rd_base, [p_fixed]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_fix_row, %rd_base, %rd_tmp;".into());
            }
            body.push("ld.param.u64 %rd_base, [p_dfixed]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dfix_row, %rd_base, %rd_tmp;".into());
        }
        let dout_row_off = if spec.shifted { "%rd_row_off" } else { "%rd_row_f_off" };
        let dstr_row_off = if dstr_f32 { "%rd_row_f_off" } else { "%rd_row_off" };
        body.push(format!("ld.param.u64 %rd_base, [p_dout]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dout_row, %rd_base, {dout_row_off};"));
        if opts.emit_stream {
            body.push(format!("ld.param.u64 %rd_base, [p_dstream]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_dstr_row, %rd_base, {dstr_row_off};"));
        }
        body.push("div.u32 %r_wrow, %r_row, %r_per;".into());
        body.push("ld.param.u64 %rd_base, [p_weights]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_wrow, 4; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_kw, [%rd_ptr];".into());
        body.push("setp.eq.f32 %p_nz, %f_kw, 0f00000000;".into());
        if opts.stream_norm_bwd {
            body.push("ld.param.u64 %rd_base, [p_str_inv]; cvta.to.global.u64 %rd_base, %rd_base; mul.wide.u32 %rd_tmp, %r_row, 4; add.u64 %rd_ptr, %rd_base, %rd_tmp; ld.global.f32 %f_sinv, [%rd_ptr];".into());
            if opts.emit_normed {
                body.push("ld.param.u64 %rd_base, [p_normed_out]; cvta.to.global.u64 %rd_base, %rd_base; add.u64 %rd_strout_row, %rd_base, %rd_row_off;".into());
            }
        }

        // Pass 1: batched warp-shuffle reductions across all `n_src` sources with ZERO barriers inside `L_f1_p1`.
        let dout_dtype = if spec.shifted { spec.io_dtype } else { ReductionIoDType::F32 };
        let dout_shift = if dout_dtype == ReductionIoDType::F32 { 2u32 } else { 1u32 };
        let dstr_dtype = if dstr_f32 { ReductionIoDType::F32 } else { spec.io_dtype };
        let dstr_shift = if dstr_dtype == ReductionIoDType::F32 { 2u32 } else { 1u32 };
        let v_shift = if elem_bytes == 4 { 2u32 } else { 1u32 };
        let f1_warp_red_slots = n_src * red_slots + u32::from(opts.stream_norm_bwd);
        if layout.has_cot_cache {
            // Stage `dout` (+ `dstream` only when non-`stream_norm_bwd` Pass 1 also consumes `dstream`) into thread-private SMEM.
            body.push("shl.b32 %r_col, %r_tid, 2;".into());
            body.push(format!("L_f1_cot: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_cote;"));
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_f1_cote;".into());
            body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
            body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
            if dout_dtype == ReductionIoDType::F32 {
                body.push("add.u64 %rd_ptr, %rd_dout_row, %rd_fcoff; ld.global.v4.f32 {%f_do0, %f_do1, %f_do2, %f_do3}, [%rd_ptr];".into());
                body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_doc_base, %r_off; st.shared.v4.f32 [%r_saddr], {%f_do0, %f_do1, %f_do2, %f_do3};".into());
            } else {
                body.push("add.u64 %rd_ptr, %rd_dout_row, %rd_coff; ld.global.v2.b32 {%b_vp0, %b_vp1}, [%rd_ptr];".into());
                body.push("shl.b32 %r_off, %r_col, 1; add.u32 %r_saddr, %r_doc_base, %r_off; st.shared.v2.b32 [%r_saddr], {%b_vp0, %b_vp1};".into());
            }
            if layout.has_dstr_cache && !opts.stream_norm_bwd {
                if dstr_dtype == ReductionIoDType::F32 {
                    body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_fcoff; ld.global.v4.f32 {%f_ds0, %f_ds1, %f_ds2, %f_ds3}, [%rd_ptr];".into());
                    body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_dsc_base, %r_off; st.shared.v4.f32 [%r_saddr], {%f_ds0, %f_ds1, %f_ds2, %f_ds3};".into());
                } else {
                    body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff; ld.global.v2.b32 {%b_vp0, %b_vp1}, [%rd_ptr];".into());
                    body.push("shl.b32 %r_off, %r_col, 1; add.u32 %r_saddr, %r_dsc_base, %r_off; st.shared.v2.b32 [%r_saddr], {%b_vp0, %b_vp1};".into());
                }
            }
            body.push(format!("add.u32 %r_col, %r_col, {}; bra L_f1_cot; L_f1_cote:", stride * 4));
        }
        if opts.stream_norm_bwd {
            // Compute `stream_c` once per column into SMEM `dstr_cache` (FP32), populate `v_cache`
            // if present, emit optional `p_normed_out`, and reduce `ds_dot = sum_c d_normed * stream`
            // into `batched_red[warp, n_src * red_slots]` with ZERO extra CTA barriers.
            body.push("mov.f32 %f_acc2, 0f00000000; shl.b32 %r_col, %r_tid, 2;".into());
            body.push(format!("L_f1_snb_c: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_snb_ce;"));
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_f1_snb_ce;".into());
            body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
            body.push("mov.f32 %f_dq0, 0f00000000; mov.f32 %f_dq1, 0f00000000; mov.f32 %f_dq2, 0f00000000; mov.f32 %f_dq3, 0f00000000;".into());
            if opts.emit_normed {
                body.push("mov.f32 %f_dv0, 0f00000000; mov.f32 %f_dv1, 0f00000000; mov.f32 %f_dv2, 0f00000000; mov.f32 %f_dv3, 0f00000000;".into());
            }
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_f1_snb_s: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_f1_snb_se;"));
            body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
            if opts.emit_normed {
                body.push("mul.f32 %f_bt, %f_om, %f_sinv;".into());
            }
            emit_load_source_v4(&mut body, "f1snb");
            if layout.has_v_cache {
                body.push(format!("mad.lo.u32 %r_off, %r_s, {cmax}, %r_col; shl.b32 %r_off, %r_off, {v_shift}; add.u32 %r_saddr, %r_vc_base, %r_off;"));
                emit_4elem_smem_store_from_f32(&mut body, "%r_saddr", &VS, spec.io_dtype);
            }
            for i in 0..4 {
                body.push(format!("fma.rn.f32 %f_dq{i}, %f_om, %f_v{i}, %f_dq{i};"));
                if opts.emit_normed {
                    body.push(format!("fma.rn.f32 %f_dv{i}, %f_bt, %f_v{i}, %f_dv{i};"));
                }
            }
            body.push("add.u32 %r_s, %r_s, 1; bra L_f1_snb_s; L_f1_snb_se:".into());
            body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_dsc_base, %r_off; st.shared.v4.f32 [%r_saddr], {%f_dq0, %f_dq1, %f_dq2, %f_dq3};".into());
            if opts.emit_normed {
                body.push("add.u64 %rd_ptr, %rd_strout_row, %rd_coff;".into());
                emit_store_io_v4(&mut body, "%rd_ptr", &DVS);
            }
            body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff;".into());
            emit_load_io_v4(&mut body, &DSS, "%rd_ptr");
            for i in 0..4 {
                body.push(format!("fma.rn.f32 %f_acc2, %f_ds{i}, %f_dq{i}, %f_acc2;"));
            }
            body.push(format!("add.u32 %r_col, %r_col, {}; bra L_f1_snb_c; L_f1_snb_ce:", stride * 4));
            emit_warp_sum(&mut body, "%f_acc2");
            body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_f1_snb_dn;".into());
            body.push(format!("mul.lo.u32 %r_off, %r_warp, {f1_warp_red_slots}; add.u32 %r_off, %r_off, {}; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_bred_base, %r_off;", n_src * red_slots));
            body.push("st.shared.f32 [%r_saddr], %f_acc2; L_f1_snb_dn:".into());
        }
        body.push("mov.u32 %r_s, 0;".into());
        body.push(format!("L_f1_p1: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_f1_red;"));
        if pre > 0 && need_score_red {
            body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre};"));
        }
        body.push("shl.b32 %r_off, %r_s, 2; add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
        if need_score_red {
            body.push("mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;".into());
        }
        if need_dv_red {
            body.push("mov.f32 %f_acc2, 0f00000000;".into());
        }
        if need_dsh_red {
            body.push("mov.f32 %f_acc3, 0f00000000;".into());
        }
        if need_dsd_red {
            body.push("mov.f32 %f_acc4, 0f00000000;".into());
            if opts.stream_norm_bwd {
                body.push("mov.f32 %f_acc5, 0f00000000;".into());
            }
        }
        body.push("shl.b32 %r_col, %r_tid, 2;".into());
        body.push(format!("L_f1_c1: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_c1e;"));
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_f1_c1e;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
        if layout.has_v_cache && opts.stream_norm_bwd {
            body.push(format!("mad.lo.u32 %r_off, %r_s, {cmax}, %r_col; shl.b32 %r_off, %r_off, {v_shift}; add.u32 %r_saddr, %r_vc_base, %r_off;"));
            emit_4elem_smem_load_to_f32(&mut body, &VS, "%r_saddr", spec.io_dtype);
        } else {
            emit_load_source_v4(&mut body, "f1p1");
            if layout.has_v_cache {
                body.push(format!("mad.lo.u32 %r_off, %r_s, {cmax}, %r_col; shl.b32 %r_off, %r_off, {v_shift}; add.u32 %r_saddr, %r_vc_base, %r_off;"));
                emit_4elem_smem_store_from_f32(&mut body, "%r_saddr", &VS, spec.io_dtype);
            }
        }
        if need_score_red {
            if pre > 0 {
                body.push("@%p_pre bra L_f1_p1_noq;".into());
            }
            body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_q_base, %r_off; ld.shared.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%r_saddr];".into());
            for i in 0..4 {
                body.push(format!("mul.f32 %f_q{i}, %f_q{i}, %f_kw; selp.f32 %f_q{i}, 0f00000000, %f_q{i}, %p_nz;"));
                body.push(format!("fma.rn.f32 %f_acc0, %f_v{i}, %f_v{i}, %f_acc0; fma.rn.f32 %f_acc1, %f_v{i}, %f_q{i}, %f_acc1;"));
            }
            if pre > 0 {
                body.push("L_f1_p1_noq:".into());
            }
        }
        if layout.has_cot_cache {
            body.push(format!("shl.b32 %r_off, %r_col, {dout_shift}; add.u32 %r_saddr, %r_doc_base, %r_off;"));
            emit_4elem_smem_load_to_f32(&mut body, &DOS, "%r_saddr", dout_dtype);
        } else if spec.shifted {
            body.push("add.u64 %rd_ptr, %rd_dout_row, %rd_coff;".into());
            emit_load_io_v4(&mut body, &DOS, "%rd_ptr");
        } else {
            body.push("add.u64 %rd_ptr, %rd_dout_row, %rd_fcoff; ld.global.v4.f32 {%f_do0, %f_do1, %f_do2, %f_do3}, [%rd_ptr];".into());
        }
        if is_anchored {
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes; add.u64 %rd_ptr, %rd_bias, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;".into());
            body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr];".into());
            for i in 0..4 {
                body.push(format!("mul.f32 %f_bs{i}, %f_bs{i}, %f_kw; selp.f32 %f_bs{i}, 0f00000000, %f_bs{i}, %p_nz;"));
            }
        }
        for i in 0..4 {
            body.push(format!("mul.f32 %f_tmp, %f_do{i}, %f_v{i};"));
            if need_dv_red {
                body.push("add.f32 %f_acc2, %f_acc2, %f_tmp;".into());
            }
            if need_dsh_red {
                body.push(format!("add.f32 %f_bs{i}, %f_om, %f_bs{i}; fma.rn.f32 %f_acc3, %f_tmp, %f_bs{i}, %f_acc3;"));
            }
        }
        if need_dsd_red {
            if opts.stream_norm_bwd {
                body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff;".into());
                emit_load_io_v4(&mut body, &DSS, "%rd_ptr");
                body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_dsc_base, %r_off; ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_saddr];".into());
                for i in 0..4 {
                    body.push(format!("fma.rn.f32 %f_acc4, %f_ds{i}, %f_v{i}, %f_acc4; fma.rn.f32 %f_acc5, %f_t{i}, %f_v{i}, %f_acc5;"));
                }
            } else {
                if layout.has_dstr_cache {
                    body.push(format!("shl.b32 %r_off, %r_col, {dstr_shift}; add.u32 %r_saddr, %r_dsc_base, %r_off;"));
                    emit_4elem_smem_load_to_f32(&mut body, &DSS, "%r_saddr", dstr_dtype);
                } else if dstr_f32 {
                    body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_fcoff; ld.global.v4.f32 {%f_ds0, %f_ds1, %f_ds2, %f_ds3}, [%rd_ptr];".into());
                } else {
                    body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff;".into());
                    emit_load_io_v4(&mut body, &DSS, "%rd_ptr");
                }
                for i in 0..4 {
                    body.push(format!("fma.rn.f32 %f_acc4, %f_ds{i}, %f_v{i}, %f_acc4;"));
                }
            }
        }
        body.push(format!("add.u32 %r_col, %r_col, {}; bra L_f1_c1; L_f1_c1e:", stride * 4));

        // Warp-level butterfly sums -> store ONLY active lane-0 partials to batched SMEM.
        if need_score_red {
            if pre > 0 {
                body.push("@%p_pre bra L_f1_wred_bwd;".into());
            }
            emit_warp_sum(&mut body, "%f_acc0");
            emit_warp_sum(&mut body, "%f_acc1");
            if pre > 0 {
                body.push("L_f1_wred_bwd:".into());
            }
        }
        if need_dv_red {
            emit_warp_sum(&mut body, "%f_acc2");
        }
        if need_dsh_red {
            emit_warp_sum(&mut body, "%f_acc3");
        }
        if need_dsd_red {
            emit_warp_sum(&mut body, "%f_acc4");
            if opts.stream_norm_bwd {
                emit_warp_sum(&mut body, "%f_acc5");
            }
        }
        body.push("setp.eq.u32 %p_lane0, %r_lane, 0; @!%p_lane0 bra L_f1_sn;".into());
        body.push(format!("mul.lo.u32 %r_off, %r_warp, {f1_warp_red_slots}; mad.lo.u32 %r_off, %r_s, {red_slots}, %r_off; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_bred_base, %r_off;"));
        let mut slot_off = 0u32;
        if need_score_red {
            body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc0; st.shared.f32 [%r_saddr + {}], %f_acc1;", slot_off + 4));
            slot_off += 8;
        }
        if need_dv_red {
            body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc2;"));
            slot_off += 4;
        }
        if need_dsh_red {
            body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc3;"));
            slot_off += 4;
        }
        if need_dsd_red {
            body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc4;"));
            slot_off += 4;
            if opts.stream_norm_bwd {
                body.push(format!("st.shared.f32 [%r_saddr + {slot_off}], %f_acc5;"));
            }
        }
        body.push("L_f1_sn: add.u32 %r_s, %r_s, 1; bra L_f1_p1;".into());

        // Single barrier + convergent warp-0 parallel inter-warp reduce, softmax/VJP, and direct
        // `p_dstarts` / `p_dknown` / `p_dfixed` stores (zero thread-0 serial loops!).
        emit_f1_warp0(&mut body, "L_f1_p2", false);

        // Pass 2: compute `d_sources` and accumulate `d_q` / `d_bias` in SMEM (zero global RMWs!).
        body.push("L_f1_p2: bar.sync 0;".into());
        if opts.stream_norm_bwd {
            body.push("ld.shared.f32 %f_gamma, [%r_sinv_off];".into());
        }
        body.push("shl.b32 %r_col, %r_tid, 2;".into());
        body.push(format!("L_f1_c2: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_c2e;"));
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_f1_c2e;".into());
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("mul.wide.u32 %rd_fcoff, %r_col, 4;".into());
        if layout.has_cot_cache {
            body.push(format!("shl.b32 %r_off, %r_col, {dout_shift}; add.u32 %r_saddr, %r_doc_base, %r_off;"));
            emit_4elem_smem_load_to_f32(&mut body, &DOS, "%r_saddr", dout_dtype);
        } else if spec.shifted {
            body.push("add.u64 %rd_ptr, %rd_dout_row, %rd_coff;".into());
            emit_load_io_v4(&mut body, &DOS, "%rd_ptr");
        } else {
            body.push("add.u64 %rd_ptr, %rd_dout_row, %rd_fcoff; ld.global.v4.f32 {%f_do0, %f_do1, %f_do2, %f_do3}, [%rd_ptr];".into());
        }
        if tail_n > 0 {
            body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_q_base, %r_off; ld.shared.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%r_saddr];".into());
            for i in 0..4 {
                body.push(format!("mul.f32 %f_q{i}, %f_q{i}, %f_kw; selp.f32 %f_q{i}, 0f00000000, %f_q{i}, %p_nz;"));
            }
        }
        if opts.emit_stream {
            if opts.stream_norm_bwd {
                body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff;".into());
                emit_load_io_v4(&mut body, &DSS, "%rd_ptr");
                body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_dsc_base, %r_off; ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_saddr];".into());
                for i in 0..4 {
                    body.push(format!("mul.f32 %f_ds{i}, %f_sinv, %f_ds{i}; fma.rn.f32 %f_ds{i}, %f_gamma, %f_t{i}, %f_ds{i};"));
                }
            } else if layout.has_dstr_cache {
                body.push(format!("shl.b32 %r_off, %r_col, {dstr_shift}; add.u32 %r_saddr, %r_dsc_base, %r_off;"));
                emit_4elem_smem_load_to_f32(&mut body, &DSS, "%r_saddr", dstr_dtype);
            } else if dstr_f32 {
                body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_fcoff; ld.global.v4.f32 {%f_ds0, %f_ds1, %f_ds2, %f_ds3}, [%rd_ptr];".into());
            } else {
                body.push("add.u64 %rd_ptr, %rd_dstr_row, %rd_coff;".into());
                emit_load_io_v4(&mut body, &DSS, "%rd_ptr");
            }
        }
        body.push("mov.f32 %f_dq0, 0f00000000; mov.f32 %f_dq1, 0f00000000; mov.f32 %f_dq2, 0f00000000; mov.f32 %f_dq3, 0f00000000; mov.u32 %r_s, 0;".into());
        body.push(format!("L_f1_b2: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_f1_b2e;"));
        if pre > 0 {
            body.push(format!("setp.lt.u32 %p_pre, %r_s, {pre};"));
        }
        body.push("shl.b32 %r_off, %r_s, 2;".into());
        body.push("add.u32 %r_saddr, %r_sh_base, %r_off; ld.shared.f32 %f_sc, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_al_base, %r_off; ld.shared.f32 %f_al, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_bt_base, %r_off; ld.shared.f32 %f_bt, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_st_base, %r_off; ld.shared.f32 %f_om, [%r_saddr];".into());
        if layout.has_v_cache {
            body.push(format!("mad.lo.u32 %r_off, %r_s, {cmax}, %r_col; shl.b32 %r_off, %r_off, {v_shift}; add.u32 %r_saddr, %r_vc_base, %r_off;"));
            emit_4elem_smem_load_to_f32(&mut body, &VS, "%r_saddr", spec.io_dtype);
        } else {
            emit_load_source_v4(&mut body, "f1b2");
        }
        if is_anchored {
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes; add.u64 %rd_ptr, %rd_bias, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;".into());
            body.push("ld.global.v4.f32 {%f_bs0, %f_bs1, %f_bs2, %f_bs3}, [%rd_ptr];".into());
            for i in 0..4 {
                body.push(format!("mul.f32 %f_bs{i}, %f_bs{i}, %f_kw; selp.f32 %f_bs{i}, 0f00000000, %f_bs{i}, %p_nz;"));
                body.push(format!("mul.f32 %f_db{i}, %f_do{i}, %f_sc; mul.f32 %f_db{i}, %f_db{i}, %f_v{i};"));
            }
            body.push("@%p_nz bra L_f1_dbsk;".into());
            if layout.has_db_acc {
                body.push(format!("mad.lo.u32 %r_off, %r_s, {cmax}, %r_col; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_dba_base, %r_off;"));
                body.push("ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_saddr];".into());
                body.push("fma.rn.f32 %f_t0, %f_kw, %f_db0, %f_t0; fma.rn.f32 %f_t1, %f_kw, %f_db1, %f_t1; fma.rn.f32 %f_t2, %f_kw, %f_db2, %f_t2; fma.rn.f32 %f_t3, %f_kw, %f_db3, %f_t3;".into());
                body.push("st.shared.v4.f32 [%r_saddr], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
            } else {
                body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_tmp, %rd_tmp, %rd_df_bytes; add.u64 %rd_ptr, %rd_db_cta, %rd_tmp; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff;".into());
                body.push("ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_ptr];".into());
                body.push("fma.rn.f32 %f_t0, %f_kw, %f_db0, %f_t0; fma.rn.f32 %f_t1, %f_kw, %f_db1, %f_t1; fma.rn.f32 %f_t2, %f_kw, %f_db2, %f_t2; fma.rn.f32 %f_t3, %f_kw, %f_db3, %f_t3;".into());
                body.push("st.global.v4.f32 [%rd_ptr], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
            }
            body.push("L_f1_dbsk:".into());
        }
        for i in 0..4 {
            if is_anchored {
                body.push(format!("add.f32 %f_tmp, %f_om, %f_bs{i}; mul.f32 %f_tmp, %f_sc, %f_tmp; sub.f32 %f_tmp, %f_tmp, %f_om;"));
            } else if i == 0 {
                body.push("sub.f32 %f_tmp, %f_sc, %f_om;".into());
            }
            body.push(format!("mul.f32 %f_dv{i}, %f_do{i}, %f_tmp;"));
            if opts.emit_stream {
                body.push(format!("fma.rn.f32 %f_dv{i}, %f_ds{i}, %f_om, %f_dv{i};"));
            }
        }
        if tail_n > 0 {
            if pre > 0 {
                body.push("@%p_pre bra L_f1_b2_nosc;".into());
            }
            for i in 0..4 {
                body.push(format!("fma.rn.f32 %f_dv{i}, %f_al, %f_q{i}, %f_dv{i}; fma.rn.f32 %f_dv{i}, %f_bt, %f_v{i}, %f_dv{i}; fma.rn.f32 %f_dq{i}, %f_al, %f_v{i}, %f_dq{i};"));
            }
            if pre > 0 {
                body.push("L_f1_b2_nosc:".into());
            }
        }
        if !opts.last_partial {
            emit_explicit_ptr_dyn(&mut body, true);
            emit_store_io_v4(&mut body, "%rd_ptr", &DVS);
        } else if explicit_n == 0 {
            if spec.shifted {
                for i in 0..4 {
                    body.push(format!("add.f32 %f_t{i}, %f_do{i}, %f_dv{i};"));
                }
                body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                emit_store_io_v4(&mut body, "%rd_ptr", &TS);
            } else {
                body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                emit_store_io_v4(&mut body, "%rd_ptr", &DVS);
            }
            for i in 0..4 {
                body.push(format!("neg.f32 %f_t{i}, %f_dv{i};"));
            }
            body.push("add.u64 %rd_ptr, %rd_danch_row, %rd_coff;".into());
            emit_store_io_v4(&mut body, "%rd_ptr", &TS);
        } else {
            body.push(format!("setp.eq.u32 %p_last, %r_s, {}; @%p_last bra L_f1_stp;", n_src - 1));
            emit_explicit_ptr_dyn(&mut body, true);
            emit_store_io_v4(&mut body, "%rd_ptr", &DVS);
            body.push("bra L_f1_std; L_f1_stp:".into());
            if spec.shifted {
                for i in 0..4 {
                    body.push(format!("add.f32 %f_t{i}, %f_do{i}, %f_dv{i};"));
                }
                body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                emit_store_io_v4(&mut body, "%rd_ptr", &TS);
            } else {
                body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
                emit_store_io_v4(&mut body, "%rd_ptr", &DVS);
            }
            for i in 0..4 {
                body.push(format!("neg.f32 %f_t{i}, %f_dv{i};"));
            }
            body.push("add.u64 %rd_ptr, %rd_danch_row, %rd_coff;".into());
            emit_store_io_v4(&mut body, "%rd_ptr", &TS);
            body.push("L_f1_std:".into());
        }
        body.push("add.u32 %r_s, %r_s, 1; bra L_f1_b2; L_f1_b2e:".into());
        if spec.shifted && !opts.last_partial {
            body.push("add.u64 %rd_ptr, %rd_dstate_row, %rd_coff;".into());
            emit_store_io_v4(&mut body, "%rd_ptr", &DOS);
        }
        if tail_n > 0 {
            body.push("@%p_nz bra L_f1_dqsk;".into());
            body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_dqa_base, %r_off;".into());
            body.push("ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_saddr];".into());
            body.push("fma.rn.f32 %f_t0, %f_kw, %f_dq0, %f_t0; fma.rn.f32 %f_t1, %f_kw, %f_dq1, %f_t1; fma.rn.f32 %f_t2, %f_kw, %f_dq2, %f_t2; fma.rn.f32 %f_t3, %f_kw, %f_dq3, %f_t3;".into());
            body.push("st.shared.v4.f32 [%r_saddr], {%f_t0, %f_t1, %f_t2, %f_t3}; L_f1_dqsk:".into());
        }
        body.push(format!("add.u32 %r_col, %r_col, {}; bra L_f1_c2; L_f1_c2e:", stride * 4));
        // No trailing barrier needed: `L_f1_p2: bar.sync 0` already released `batched_red`, and the
        // next row's `L_f1_red: bar.sync 0` fences all Pass-2 `sh/al/bt` reads before warp 0 overwrites them.
        body.push("add.u32 %r_row, %r_row, %r_nctas; bra L_f1_row;".into());

        // Epilogue: stream accumulated `dq_acc` and `db_acc` from SMEM to global once per CTA.
        body.push("L_f1_epilogue:".into());
        body.push("shl.b32 %r_col, %r_tid, 2;".into());
        body.push(format!("L_f1_eq: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_eqe;"));
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_f1_eqe;".into());
        body.push("shl.b32 %r_off, %r_col, 2; add.u32 %r_saddr, %r_dqa_base, %r_off; ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_saddr];".into());
        body.push("mul.wide.u32 %rd_fcoff, %r_col, 4; add.u64 %rd_ptr, %rd_dq_cta, %rd_fcoff; st.global.v4.f32 [%rd_ptr], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
        body.push(format!("add.u32 %r_col, %r_col, {}; bra L_f1_eq; L_f1_eqe:", stride * 4));
        if layout.has_db_acc {
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_f1_ebs: setp.ge.u32 %p_sd, %r_s, {n_src}; @%p_sd bra L_f1_ebe;"));
            body.push("cvt.u64.u32 %rd_tmp, %r_s; mul.lo.u64 %rd_s_off, %rd_tmp, %rd_df_bytes;".into());
            body.push("shl.b32 %r_col, %r_tid, 2;".into());
            body.push(format!("L_f1_ebc: setp.ge.u32 %p_done, %r_col, {cmax}; @%p_done bra L_f1_ebce;"));
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_f1_ebce;".into());
            body.push(format!("mad.lo.u32 %r_off, %r_s, {cmax}, %r_col; shl.b32 %r_off, %r_off, 2; add.u32 %r_saddr, %r_dba_base, %r_off;"));
            body.push("ld.shared.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%r_saddr];".into());
            body.push("mul.wide.u32 %rd_fcoff, %r_col, 4; add.u64 %rd_ptr, %rd_db_cta, %rd_s_off; add.u64 %rd_ptr, %rd_ptr, %rd_fcoff; st.global.v4.f32 [%rd_ptr], {%f_t0, %f_t1, %f_t2, %f_t3};".into());
            body.push(format!("add.u32 %r_col, %r_col, {}; bra L_f1_ebc; L_f1_ebce: add.u32 %r_s, %r_s, 1; bra L_f1_ebs; L_f1_ebe:", stride * 4));
        }
        }
    }

    emit_row_exit(&mut body, spec.uses_pdl);

    let mut f32_regs: Vec<String> = vec![
        "%f_eps", "%f_cols", "%f_fac", "%f_acc0", "%f_acc1", "%f_acc2", "%f_acc3", "%f_acc4",
        "%f_acc5", "%f_gamma",
        "%f_v", "%f_q", "%f_do", "%f_bs", "%f_ds", "%f_sq", "%f_dot", "%f_dv", "%f_dsh",
        "%f_dsd", "%f_inv", "%f_sc", "%f_scale", "%f_tmp", "%f_max", "%f_sum", "%f_vcnt", "%f_om",
        "%f_bar", "%f_dsc", "%f_al", "%f_bt", "%f_dq", "%f_db", "%f_kw", "%f_shfl", "%f_wacc", "%f_sinv",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if layout.fast_r1_cols > 0 {
        f32_regs.extend(
            [
                "%f_v0", "%f_v1", "%f_v2", "%f_v3", "%f_q0", "%f_q1", "%f_q2", "%f_q3",
                "%f_do0", "%f_do1", "%f_do2", "%f_do3", "%f_bs0", "%f_bs1", "%f_bs2", "%f_bs3",
                "%f_ds0", "%f_ds1", "%f_ds2", "%f_ds3", "%f_dv0", "%f_dv1", "%f_dv2", "%f_dv3",
                "%f_dq0", "%f_dq1", "%f_dq2", "%f_dq3", "%f_db0", "%f_db1", "%f_db2", "%f_db3",
                "%f_t0", "%f_t1", "%f_t2", "%f_t3",
            ]
            .into_iter()
            .map(String::from),
        );
    }
    let mut b32_regs: Vec<String> = vec!["%b_shfl_in", "%b_shfl_out", "%b_cvt", "%b_vp0", "%b_vp1"]
        .into_iter()
        .map(String::from)
        .collect();
    if layout.fast_r1_reg || layout.fast_fwd_reg {
        let vlen = layout.fast_r1_vlen;
        let b_cnt = vlen / 2;
        if vlen == 8 {
            b32_regs.push("%b_vp2".into());
            b32_regs.push("%b_vp3".into());
        }
        if layout.fast_fwd_reg && tail_n > 0 {
            for i in 0..vlen {
                f32_regs.push(format!("%f_rq{i}"));
            }
        }
        if layout.fast_r1_reg {
            for i in 0..vlen {
                f32_regs.push(format!("%f_rq{i}"));
                f32_regs.push(format!("%f_rdq{i}"));
                if !spec.shifted {
                    f32_regs.push(format!("%f_rdo{i}"));
                }
            }
            if vlen == 8 && opts.emit_stream {
                for i in 4..8 {
                    f32_regs.push(format!("%f_ds{i}"));
                }
            }
        }
        if (layout.fast_r1_reg && spec.shifted)
            || (layout.fast_fwd_reg && (opts.last_partial || spec.shifted))
        {
            for p in 0..b_cnt {
                b32_regs.push(format!("%b_rdo{p}"));
            }
        }
        if (layout.fast_r1_reg && opts.stream_norm_bwd)
            || (layout.fast_fwd_reg && opts.emit_stream && (opts.emit_stats || spec.shifted))
        {
            for p in 0..b_cnt {
                b32_regs.push(format!("%b_rdn{p}"));
            }
        }
        for s in 0..n_src {
            for p in 0..b_cnt {
                b32_regs.push(format!("%b_rv_{s}_{p}"));
            }
        }
    }
    let f32_refs: Vec<&str> = f32_regs.iter().map(String::as_str).collect();
    let b32_refs: Vec<&str> = b32_regs.iter().map(String::as_str).collect();
    let mut pred_regs: Vec<&str> = vec![
        "%p_oob", "%p_sd", "%p_done", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_vld",
        "%p_last", "%p_jd", "%p_nz", "%p_stq", "%p_v4", "%p_pre", "%p_fr1", "%p_active",
        "%p_vec", "%p_l0", "%p_l1", "%p_l2", "%p_l3",
    ];
    if layout.fast_r1_vlen == 8 {
        pred_regs.push("%p_v8");
    }
    if fast_needs_16 {
        pred_regs.push("%p_fvec");
    }

    let mut reg_decls = vec![
        PtxRegDecl::named(PtxType::F32, &f32_refs),
        PtxRegDecl::named(PtxType::F32, &V_VEC),
        PtxRegDecl::named(PtxType::F32, &Q_VEC),
        PtxRegDecl::named(PtxType::F32, &T_VEC),
        PtxRegDecl::named(PtxType::F32, &A0_VEC),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_wrows", "%r_per", "%r_wrow", "%r_cta", "%r_nctas",
                "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base",
                "%r_sc_base", "%r_sh_base", "%r_st_base", "%r_inv_base", "%r_dot_base", "%r_sinv_off",
                "%r_dsh_base", "%r_dv_base", "%r_al_base", "%r_bt_base", "%r_w_base",
                "%r_q_base", "%r_dw_base", "%r_dw_tbase",
                "%r_bred_base", "%r_dqa_base", "%r_dba_base", "%r_bc_base", "%r_bcol_off", "%r_dbcol_off",
                "%r_doc_base", "%r_dsc_base", "%r_vc_base",
                "%r_s", "%r_col", "%r_j", "%r_k", "%r_k0", "%r_klen", "%r_ks", "%r_t",
                "%r_off", "%r_soff", "%r_saddr", "%r_cvt", "%r_tmp", "%r_align",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_base", "%rd_q", "%rd_bias", "%rd_smem_tmp",
                "%rd_cols64", "%rd_col64", "%rd_row64", "%rd_rows64", "%rd_nctas64", "%rd_k0",
                "%rd_d_bytes", "%rd_df_bytes", "%rd_row_el", "%rd_row_off", "%rd_row_f_off",
                "%rd_src_off", "%rd_src_row", "%rd_q_row", "%rd_bias_row", "%rd_state_row",
                "%rd_anch_row", "%rd_fix_row", "%rd_out_row", "%rd_strout_row", "%rd_dout_row", "%rd_dstr_row",
                "%rd_dsrc_row", "%rd_dq_row", "%rd_dst_row", "%rd_dbias_row", "%rd_dkn_row", "%rd_dfix_row",
                "%rd_dstate_row", "%rd_danch_row", "%rd_dq_cta", "%rd_db_cta",
                "%rd_qtbl_el", "%rd_qtbl_bytes", "%rd_btbl_el", "%rd_btbl_bytes", "%rd_zi",
                "%rd_s_off", "%rd_coff", "%rd_fcoff", "%rd_tmp", "%rd_ptr", "%rd_ptr2",
                "%rd_or_ptrs", "%rd_or_fast",
            ],
        ),
        PtxRegDecl::named(PtxType::B32, &b32_refs),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::Pred, &pred_regs),
    ];
    if opts.emit_stream {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &A1_VEC));
    }
    if opts.backward || is_anchored {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &BS_VEC));
    }
    if opts.backward {
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &DQ_VEC));
    }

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
