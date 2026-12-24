//! Unified Stage 4 Row Normalization emitter (Forward & Backward, `sm_80` through `sm_120a`).
//!
//! Absorbs RMSNorm, LayerNorm, pre-norm residual seams (`stream_rms_norm` + grouped mHC injected
//! residual seams), all 4 Gated RMSNorm forms (`gate_after`/`gate_first` × `rounded`, `silu`/`sigmoid`),
//! periodic-weight QK-norm/stream-norm, and fused post-norm dynamic FP8 E4M3 quantization into
//! ONE vectorized, SMEM-staged, persistent-backward direct PTX emitter with zero static width caps.

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::hooks::{Extent, Program};
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::hooked::{
    RowAbiTables, RowHookRole, check_param_budget, declare_rms_cotangent_outputs, declare_sides,
    emit_load_output_ptrs, emit_load_side_ptrs, emit_program_at, emit_store_row_output,
    hooks_symbol_tag, validate_row_program,
};
use crate::codegen::rows::plan::{
    ResidualMode, RowLaunchPlan, RowNormEpilogue, RowNormKind, RowNormSpec,
    RowSpecError, validate_row_norm_spec,
};
use crate::codegen::rows::primitives::{
    PlannedRowKernel, ReduceOp, emit_block_reduce_f32, emit_gate_act_f32, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, emit_smem_scalar_load_to_f32,
    emit_smem_scalar_store_from_f32, emit_v4_global_load_to_f32, emit_v4_global_store_from_f32,
    emit_v4_smem_load_to_f32, emit_v4_smem_store_from_f32, finalize_planned_row_kernel,
    io_to_buffer_dtype, plan_row_kernel,
};
use crate::codegen::tma::BufferDType;

const X_VEC_REGS: [&str; 8] = [
    "%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7",
];
const B_VEC_REGS: [&str; 8] = [
    "%f_b0", "%f_b1", "%f_b2", "%f_b3", "%f_b4", "%f_b5", "%f_b6", "%f_b7",
];
const G_VEC_REGS: [&str; 8] = [
    "%f_g0", "%f_g1", "%f_g2", "%f_g3", "%f_g4", "%f_g5", "%f_g6", "%f_g7",
];
const W_VEC_REGS: [&str; 8] = [
    "%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7",
];

fn norm_kernel_name(spec: RowNormSpec, backward: bool) -> String {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let dir = if backward { "bwd" } else { "fwd" };
    let prec = if spec.accurate { "acc" } else { "fast" };
    format!(
        "rime_rows_{}_{}_{}_{}_{}_{}_{}_{}_w{}_b{}_p{}_ig{}_off{}_ac{}_ir{}_wf{}_ds{}{}_{}",
        spec.kind.tag(),
        dir,
        spec.io_dtype.tag(),
        spec.residual.tag(),
        spec.gate_form.tag(),
        spec.gate_activation.tag(),
        spec.epilogue.tag(),
        prec,
        u8::from(spec.has_weight),
        u8::from(spec.has_bias),
        spec.weight_period,
        spec.inject_group_size,
        u8::from(spec.weight_offset),
        u8::from(spec.after_cast),
        u8::from(spec.inverse_rounded),
        u8::from(spec.weight_first),
        u8::from(backward && spec.has_stream_cotangent),
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    )
}

fn common_norm_reg_decls() -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_eps", "%f_cols", "%f_inv_cols", "%f_acc0", "%f_acc1", "%f_acc2", "%f_val",
                "%f_res", "%f_inj", "%f_gate", "%f_gact", "%f_gslope", "%f_sig_tmp", "%f_one_m_sig",
                "%f_shfl", "%f_wacc", "%f_sum0", "%f_sum1", "%f_mean", "%f_ex2", "%f_neg_m",
                "%f_var", "%f_msq", "%f_std", "%f_inv", "%f_mult", "%f_w", "%f_b", "%f_dy",
                "%f_ds", "%f_dx", "%f_dg", "%f_xhat", "%f_xhat_raw", "%f_m", "%f_corr", "%f_slope", "%f_dw",
                "%f_db", "%f_absmax", "%f_aval", "%f_row_absmax", "%f_scale_val", "%f_qscale",
                "%f_x0", "%f_x1", "%f_x2", "%f_x3", "%f_x4", "%f_x5", "%f_x6", "%f_x7",
                "%f_b0", "%f_b1", "%f_b2", "%f_b3", "%f_b4", "%f_b5", "%f_b6", "%f_b7",
                "%f_g0", "%f_g1", "%f_g2", "%f_g3", "%f_g4", "%f_g5", "%f_g6", "%f_g7",
                "%f_w0", "%f_w1", "%f_w2", "%f_w3", "%f_w4", "%f_w5", "%f_w6", "%f_w7",
                "%f_o0", "%f_o1", "%f_o2", "%f_o3", "%f_o4", "%f_o5", "%f_o6", "%f_o7",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_ncta", "%r_cta", "%r_res_id", "%r_b_row",
                "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_stage_base", "%r_db_stage_base",
                "%r_soff", "%r_saddr", "%r_col", "%r_vcol", "%r_vbytes", "%r_row_bytes",
                "%r_align", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_y", "%rd_stream", "%rd_stat0", "%rd_stat1", "%rd_scale_out",
                "%rd_w", "%rd_b", "%rd_branch", "%rd_inject", "%rd_gate", "%rd_dy", "%rd_ds",
                "%rd_dx", "%rd_dgate", "%rd_dinject", "%rd_dw", "%rd_db", "%rd_smem_tmp",
                "%rd_row_el", "%rd_row_off", "%rd_x_row", "%rd_y_row", "%rd_stream_row",
                "%rd_branch_row", "%rd_gate_row", "%rd_w_row", "%rd_b_row", "%rd_dy_row",
                "%rd_ds_row", "%rd_dx_row", "%rd_dgate_row", "%rd_dw_row", "%rd_db_row",
                "%rd_coff", "%rd_ptr", "%rd_ptr2", "%rd_optr", "%rd_stat_off", "%rd_or_ptrs",
            ],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_vp2", "%b_vp3", "%b_cvt",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_lane0", "%p_w0", "%p_inw", "%p_t0", "%p_sig_zero",
                "%p_vec", "%p_smem",
            ],
        ),
    ]
}

fn emit_weight_transform(body: &mut Vec<String>, w_reg: &str, spec: RowNormSpec) {
    if spec.weight_offset {
        body.push(format!("add.f32 {w_reg}, {w_reg}, 0f3f800000;"));
        emit_round_to_io_f32(body, w_reg, spec.io_dtype);
    }
    if spec.gate_form.is_rounded() {
        emit_round_to_io_f32(body, w_reg, spec.io_dtype);
    }
}

/// Emits forward norm element computation into `val_reg` (given `x_reg`, optional `w_reg`,
/// optional `b_reg`, optional `g_reg`, `%f_mean`, `%f_mult`).
fn emit_fwd_norm_elem(
    body: &mut Vec<String>,
    val_reg: &str,
    w_reg: Option<&str>,
    b_reg: Option<&str>,
    g_reg: Option<&str>,
    spec: RowNormSpec,
) {
    if matches!(spec.kind, RowNormKind::LayerNorm) {
        body.push(format!("sub.f32 {val_reg}, {val_reg}, %f_mean;"));
    }
    if spec.weight_first && spec.has_weight && !spec.after_cast && !spec.gate_form.is_rounded() {
        let w = w_reg.expect("has_weight");
        body.push(format!("mul.f32 %f_m, %f_mult, {w};"));
        body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_m;"));
    } else {
        body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_mult;"));
        if spec.after_cast || spec.gate_form.is_rounded() {
            emit_round_to_io_f32(body, val_reg, spec.io_dtype);
        }
        if let Some(w) = w_reg {
            body.push(format!("mul.f32 {val_reg}, {val_reg}, {w};"));
        }
    }
    if let Some(b) = b_reg {
        body.push(format!("add.f32 {val_reg}, {val_reg}, {b};"));
    }
    if spec.gate_form.is_gated() && !spec.gate_form.is_gate_first() {
        let g = g_reg.expect("gated");
        if spec.gate_form.is_rounded() {
            emit_round_to_io_f32(body, val_reg, spec.io_dtype);
        }
        emit_gate_act_f32(body, g, "%f_gact", None, spec.gate_activation, spec.accurate);
        body.push(format!("mul.f32 {val_reg}, {val_reg}, %f_gact;"));
    }
}

/// Emits one complete certified Stage 4 forward row-norm kernel (RMSNorm / LayerNorm /
/// StreamRmsNorm / Injected mHC seam / GatedRMSNorm 4 forms / periodic QK-norm / FP8 quantize).
pub fn emit_row_norm_fwd_ptx(spec: RowNormSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_row_norm_fwd_ptx_with_facts(spec, facts)
}

fn plan_row_norm_fwd_inner(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_row_norm_spec(spec, facts)?;
    let has_stream = !matches!(spec.residual, ResidualMode::None);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let is_gated = spec.gate_form.is_gated();
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);

    // Build PTX parameters & formal ABI in lockstep.
    let mut params = vec![PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    if !is_stats_only {
        params.push(PtxParam { name: "p_y".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    if has_stream {
        params.push(PtxParam { name: "p_stream".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    params.push(PtxParam { name: "p_stat0".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    if is_ln {
        params.push(PtxParam { name: "p_stat1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    if is_fp8 {
        params.push(PtxParam { name: "p_scale_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    if spec.has_weight {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    if spec.has_bias {
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    if has_stream {
        params.push(PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    if has_inject {
        params.push(PtxParam { name: "p_inject".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    if is_gated {
        params.push(PtxParam { name: "p_gate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_eps".into(), kind: PtxParamKind::Scalar(PtxType::F32) });

    let formal_abi = build_norm_fwd_abi(spec, plan);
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

/// Plans a Stage 4 forward row-norm kernel (hardware plan + ISA legality + [`FormalKernelAbi`])
/// without emitting PTX or running protocol audit.
pub fn plan_row_norm_fwd_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_norm_fwd_inner(spec, facts).map(|(_, planned)| planned)
}

pub fn emit_row_norm_fwd_ptx_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_row_norm_fwd_inner(spec, facts)?;
    let kernel_name = norm_kernel_name(spec, false);
    let elem_bytes = spec.io_dtype.element_bytes();
    let vlen = plan.vec_elems as usize;
    let stride = plan.threads_per_block;
    let vstride_bytes = stride * 16;
    let has_stream = !matches!(spec.residual, ResidualMode::None);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let is_gated = spec.gate_form.is_gated();
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let stage_off = plan.reduce_scratch_bytes;
    let stage_cap = plan.stage_smem_bytes;
    // Gate-first stages unrounded FP32 (`x * act(gate)`) so staged and streaming passes agree bit-for-bit.
    let stage_dtype = if spec.gate_form.is_gate_first() {
        ReductionIoDType::F32
    } else {
        spec.io_dtype
    };
    let stage_elem_bytes = stage_dtype.element_bytes();

    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 vectorized SMEM-staged row normalization (forward)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    if !is_stats_only {
        body.push("ld.param.u64 %rd_y, [p_y]; cvta.to.global.u64 %rd_y, %rd_y;".into());
    }
    if has_stream {
        body.push("ld.param.u64 %rd_stream, [p_stream]; cvta.to.global.u64 %rd_stream, %rd_stream;".into());
    }
    body.push("ld.param.u64 %rd_stat0, [p_stat0]; cvta.to.global.u64 %rd_stat0, %rd_stat0;".into());
    if is_ln {
        body.push("ld.param.u64 %rd_stat1, [p_stat1]; cvta.to.global.u64 %rd_stat1, %rd_stat1;".into());
    }
    if is_fp8 {
        body.push("ld.param.u64 %rd_scale_out, [p_scale_out]; cvta.to.global.u64 %rd_scale_out, %rd_scale_out;".into());
    }
    if spec.has_weight {
        body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if spec.has_bias {
        body.push("ld.param.u64 %rd_b, [p_b]; cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    if has_stream {
        body.push("ld.param.u64 %rd_branch, [p_branch]; cvta.to.global.u64 %rd_branch, %rd_branch;".into());
    }
    if has_inject {
        body.push("ld.param.u64 %rd_inject, [p_inject]; cvta.to.global.u64 %rd_inject, %rd_inject;".into());
    }
    if is_gated {
        body.push("ld.param.u64 %rd_gate, [p_gate]; cvta.to.global.u64 %rd_gate, %rd_gate;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_cols, [p_cols];".into());
    body.push("ld.param.f32 %f_eps, [p_eps];".into());

    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_row;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_stage_base, %r_smem_base, {stage_off};"));

    // Row pointer arithmetic.
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push("add.u64 %rd_x_row, %rd_x, %rd_row_off;".into());
    if !is_stats_only {
        body.push("add.u64 %rd_y_row, %rd_y, %rd_row_off;".into());
    }
    if has_stream {
        body.push("add.u64 %rd_stream_row, %rd_stream, %rd_row_off;".into());
        if has_inject {
            body.push(format!("div.u32 %r_b_row, %r_row, {};", spec.inject_group_size));
            body.push("mul.wide.u32 %rd_ptr, %r_b_row, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {elem_bytes};"));
            body.push("add.u64 %rd_branch_row, %rd_branch, %rd_ptr;".into());
            body.push("mul.wide.u32 %rd_ptr, %r_row, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_inject, %rd_ptr;".into());
            body.push("ld.global.f32 %f_inj, [%rd_ptr];".into());
        } else {
            body.push("add.u64 %rd_branch_row, %rd_branch, %rd_row_off;".into());
        }
    }
    if is_gated {
        body.push("add.u64 %rd_gate_row, %rd_gate, %rd_row_off;".into());
    }
    if spec.has_weight || spec.has_bias {
        if spec.weight_period == 1 {
            if spec.has_weight {
                body.push("mov.u64 %rd_w_row, %rd_w;".into());
            }
            if spec.has_bias {
                body.push("mov.u64 %rd_b_row, %rd_b;".into());
            }
        } else {
            body.push(format!("rem.u32 %r_res_id, %r_row, {};", spec.weight_period));
            body.push("mul.wide.u32 %rd_ptr, %r_res_id, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {elem_bytes};"));
            if spec.has_weight {
                body.push("add.u64 %rd_w_row, %rd_w, %rd_ptr;".into());
            }
            if spec.has_bias {
                body.push("add.u64 %rd_b_row, %rd_b, %rd_ptr;".into());
            }
        }
    }

    // Check 16B pointer alignment across active row pointers + SMEM staging capacity.
    body.push("mov.u64 %rd_or_ptrs, %rd_x_row;".into());
    if !is_fp8 && !is_stats_only {
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_y_row;".into());
    }
    if has_stream {
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_stream_row;".into());
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_branch_row;".into());
    }
    if is_gated {
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_gate_row;".into());
    }
    if spec.has_weight {
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_w_row;".into());
    }
    if spec.has_bias {
        body.push("or.b64 %rd_or_ptrs, %rd_or_ptrs, %rd_b_row;".into());
    }
    body.push("cvt.u32.u64 %r_align, %rd_or_ptrs;".into());
    body.push("and.b32 %r_align, %r_align, 15;".into());
    body.push("setp.eq.u32 %p_vec, %r_align, 0;".into());
    body.push(format!("mul.lo.u32 %r_row_bytes, %r_cols, {elem_bytes};"));
    // Bulk vectorized byte limit = (row_bytes & !15) when 16B-aligned, else 0.
    body.push("and.b32 %r_vbytes, %r_row_bytes, 0xfffffff0;".into());
    body.push("selp.u32 %r_vbytes, %r_vbytes, 0, %p_vec;".into());
    body.push(format!("shr.u32 %r_vcol, %r_vbytes, {};", if elem_bytes == 4 { 2 } else { 1 }));
    if stage_cap > 0 {
        let max_staged_cols = stage_cap / stage_elem_bytes;
        body.push(format!("setp.le.u32 %p_smem, %r_cols, {max_staged_cols};"));
    } else {
        body.push("setp.lt.u32 %p_smem, %r_cols, 0;".into());
    }
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());

    // Helper: emit effective scalar load of x[col] (+ residual + gate_first) into %f_val, optionally staging.
    let emit_load_eff_scalar = |body: &mut Vec<String>, write_stream_and_stage: bool| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
        if has_stream {
            body.push("add.u64 %rd_ptr2, %rd_branch_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_res", "%rd_ptr2", spec.io_dtype);
            if has_inject {
                body.push("mul.f32 %f_res, %f_res, %f_inj;".into());
                emit_round_to_io_f32(body, "%f_res", spec.io_dtype);
            }
            body.push("add.f32 %f_val, %f_val, %f_res;".into());
            emit_round_to_io_f32(body, "%f_val", spec.io_dtype);
            if write_stream_and_stage {
                body.push("add.u64 %rd_ptr2, %rd_stream_row, %rd_coff;".into());
                emit_scalar_store_from_f32(body, "%rd_ptr2", "%f_val", spec.io_dtype);
            }
        }
        if spec.gate_form.is_gate_first() {
            body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_gate", "%rd_ptr2", spec.io_dtype);
            emit_gate_act_f32(body, "%f_gate", "%f_gact", None, spec.gate_activation, spec.accurate);
            body.push("mul.f32 %f_val, %f_val, %f_gact;".into());
        }
        if write_stream_and_stage && stage_cap > 0 {
            body.push("@!%p_smem bra L_skip_st_sc;".into());
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {stage_elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_store_from_f32(body, "%r_saddr", "%f_val", stage_dtype);
            body.push("L_skip_st_sc:".into());
        }
    };

    // Pass 1: vectorized v4 bulk + scalar tail.
    body.push("mov.f32 %f_acc0, 0f00000000;".into());
    body.push("mov.f32 %f_acc1, 0f00000000;".into());
    body.push("shl.b32 %r_soff, %r_tid, 4;".into());
    body.push("L_p1_vec:".into());
    body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_p1_vec_end;".into());
    body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
    body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
    emit_v4_global_load_to_f32(&mut body, &X_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
    if has_stream {
        body.push("add.u64 %rd_ptr2, %rd_branch_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(&mut body, &B_VEC_REGS[..vlen], "%rd_ptr2", spec.io_dtype);
        for i in 0..vlen {
            if has_inject {
                body.push(format!("mul.f32 {}, {}, %f_inj;", B_VEC_REGS[i], B_VEC_REGS[i]));
                emit_round_to_io_f32(&mut body, B_VEC_REGS[i], spec.io_dtype);
            }
            body.push(format!("add.f32 {}, {}, {};", X_VEC_REGS[i], X_VEC_REGS[i], B_VEC_REGS[i]));
            emit_round_to_io_f32(&mut body, X_VEC_REGS[i], spec.io_dtype);
        }
        body.push("add.u64 %rd_ptr2, %rd_stream_row, %rd_coff;".into());
        emit_v4_global_store_from_f32(&mut body, "%rd_ptr2", &X_VEC_REGS[..vlen], spec.io_dtype);
    }
    if spec.gate_form.is_gate_first() {
        body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
        emit_v4_global_load_to_f32(&mut body, &G_VEC_REGS[..vlen], "%rd_ptr2", spec.io_dtype);
        for i in 0..vlen {
            emit_gate_act_f32(&mut body, G_VEC_REGS[i], "%f_gact", None, spec.gate_activation, spec.accurate);
            body.push(format!("mul.f32 {}, {}, %f_gact;", X_VEC_REGS[i], X_VEC_REGS[i]));
        }
    }
    if stage_cap > 0 {
        body.push("@!%p_smem bra L_p1_skip_sv;".into());
        if stage_dtype == spec.io_dtype {
            body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
            emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &X_VEC_REGS[..vlen], stage_dtype);
        } else {
            // BF16/FP16 global v4 = 8 elems (16B) -> 2× v4 FP32 SMEM stores (32B).
            body.push("shl.b32 %r_saddr, %r_soff, 1; add.u32 %r_saddr, %r_stage_base, %r_saddr;".into());
            emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &X_VEC_REGS[0..4], ReductionIoDType::F32);
            body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
            emit_v4_smem_store_from_f32(&mut body, "%r_saddr", &X_VEC_REGS[4..8], ReductionIoDType::F32);
        }
        body.push("L_p1_skip_sv:".into());
    }
    for &xr in &X_VEC_REGS[..vlen] {
        if is_ln {
            body.push(format!("add.f32 %f_acc0, %f_acc0, {xr};"));
            if !spec.accurate {
                body.push(format!("fma.rn.f32 %f_acc1, {xr}, {xr}, %f_acc1;"));
            }
        } else {
            body.push(format!("fma.rn.f32 %f_acc0, {xr}, {xr}, %f_acc0;"));
        }
    }
    body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes};"));
    body.push("bra L_p1_vec;".into());
    body.push("L_p1_vec_end:".into());

    // Scalar tail for non-power-of-2 / unaligned remainder.
    body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
    body.push("L_p1_tail:".into());
    body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_p1_tail_end;".into());
    emit_load_eff_scalar(&mut body, true);
    if is_ln {
        body.push("add.f32 %f_acc0, %f_acc0, %f_val;".into());
        if !spec.accurate {
            body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
        }
    } else {
        body.push("fma.rn.f32 %f_acc0, %f_val, %f_val, %f_acc0;".into());
    }
    body.push(format!("add.u32 %r_col, %r_col, {stride};"));
    body.push("bra L_p1_tail;".into());
    body.push("L_p1_tail_end:".into());

    // Block reduction & statistics computation.
    let slot_b = plan.warps_per_block * 4;
    if is_ln {
        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "ln_sum");
        if spec.accurate {
            body.push("div.rn.f32 %f_mean, %f_sum0, %f_cols;".into());
            // Accurate two-pass centered variance reading SMEM when staged.
            body.push("mov.f32 %f_acc1, 0f00000000;".into());
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_ln_cvar:".into());
            body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_ln_cvar_end;".into());
            if stage_cap > 0 {
                body.push("@!%p_smem bra L_cvar_gmem;".into());
                body.push(format!("mad.lo.u32 %r_saddr, %r_col, {stage_elem_bytes}, %r_stage_base;"));
                emit_smem_scalar_load_to_f32(&mut body, "%f_val", "%r_saddr", stage_dtype);
                body.push("bra L_cvar_loaded;".into());
                body.push("L_cvar_gmem:".into());
            }
            emit_load_eff_scalar(&mut body, false);
            if stage_cap > 0 {
                body.push("L_cvar_loaded:".into());
            }
            body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
            body.push("fma.rn.f32 %f_acc1, %f_val, %f_val, %f_acc1;".into());
            body.push(format!("add.u32 %r_col, %r_col, {stride};"));
            body.push("bra L_ln_cvar;".into());
            body.push("L_ln_cvar_end:".into());
            emit_block_reduce_f32(&mut body, "%f_acc1", "%f_sum1", ReduceOp::Sum, plan.warps_per_block, slot_b, "ln_var");
            body.push("div.rn.f32 %f_var, %f_sum1, %f_cols;".into());
            body.push("add.f32 %f_msq, %f_var, %f_eps;".into());
            body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
            body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            emit_block_reduce_f32(&mut body, "%f_acc1", "%f_sum1", ReduceOp::Sum, plan.warps_per_block, slot_b, "ln_sq");
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
            body.push("mul.f32 %f_mean, %f_sum0, %f_inv_cols;".into());
            body.push("mul.f32 %f_ex2, %f_sum1, %f_inv_cols;".into());
            body.push("neg.f32 %f_neg_m, %f_mean;".into());
            body.push("fma.rn.f32 %f_var, %f_neg_m, %f_mean, %f_ex2;".into());
            body.push("max.f32 %f_var, %f_var, 0f00000000;".into());
            body.push("add.f32 %f_msq, %f_var, %f_eps;".into());
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }
    } else {
        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, plan.warps_per_block, 0, "rms_sq");
        if spec.accurate {
            body.push("div.rn.f32 %f_msq, %f_sum0, %f_cols;".into());
            body.push("add.f32 %f_msq, %f_msq, %f_eps;".into());
            body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
            body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
            body.push("fma.rn.f32 %f_msq, %f_sum0, %f_inv_cols, %f_eps;".into());
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }
    }
    if !is_stats_only {
        body.push("mov.f32 %f_mult, %f_inv;".into());
        if spec.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_mult", spec.io_dtype);
        }
    }

    // Thread 0 stores saved statistics for backward.
    body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_after_stat;".into());
    body.push("mul.wide.u32 %rd_stat_off, %r_row, 4;".into());
    body.push("add.u64 %rd_optr, %rd_stat0, %rd_stat_off;".into());
    if is_ln {
        body.push("st.global.f32 [%rd_optr], %f_mean;".into());
        body.push("add.u64 %rd_optr, %rd_stat1, %rd_stat_off;".into());
        body.push("st.global.f32 [%rd_optr], %f_msq;".into());
    } else if is_stats_only {
        body.push("st.global.f32 [%rd_optr], %f_inv;".into());
    } else {
        body.push("st.global.f32 [%rd_optr], %f_msq;".into());
    }
    body.push("L_after_stat:".into());

    // Optional FP8 dynamic absmax scale pass (reads SMEM when staged).
    let emit_scalar_norm_val = |body: &mut Vec<String>, tag: &str| {
        if stage_cap > 0 {
            body.push(format!("@!%p_smem bra L_{tag}_gmem;"));
            body.push(format!("mad.lo.u32 %r_saddr, %r_col, {stage_elem_bytes}, %r_stage_base;"));
            emit_smem_scalar_load_to_f32(body, "%f_val", "%r_saddr", stage_dtype);
            body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
            body.push(format!("bra L_{tag}_loaded;"));
            body.push(format!("L_{tag}_gmem:"));
        }
        emit_load_eff_scalar(body, false);
        if stage_cap > 0 {
            body.push(format!("L_{tag}_loaded:"));
        }
        if spec.has_weight {
            body.push("add.u64 %rd_ptr2, %rd_w_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr2", spec.io_dtype);
            emit_weight_transform(body, "%f_w", spec);
        }
        if spec.has_bias {
            body.push("add.u64 %rd_ptr2, %rd_b_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_b", "%rd_ptr2", spec.io_dtype);
        }
        if is_gated && !spec.gate_form.is_gate_first() {
            body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_gate", "%rd_ptr2", spec.io_dtype);
        }
        emit_fwd_norm_elem(
            body,
            "%f_val",
            if spec.has_weight { Some("%f_w") } else { None },
            if spec.has_bias { Some("%f_b") } else { None },
            if is_gated && !spec.gate_form.is_gate_first() { Some("%f_gate") } else { None },
            spec,
        );
    };

    if is_stats_only {
        // Stats-only emits `inv_rms` (and `stream` when `has_stream`) with no Pass 2.
    } else if is_fp8 {
        body.push("mov.f32 %f_absmax, 0f00000000;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_fp8_abs:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_fp8_abs_end;".into());
        emit_scalar_norm_val(&mut body, "fp8a");
        body.push("abs.f32 %f_aval, %f_val;".into());
        body.push("max.f32 %f_absmax, %f_absmax, %f_aval;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_fp8_abs;".into());
        body.push("L_fp8_abs_end:".into());
        emit_block_reduce_f32(&mut body, "%f_absmax", "%f_row_absmax", ReduceOp::MaxNonNeg, plan.warps_per_block, 0, "fp8_max");
        body.push("max.f32 %f_row_absmax, %f_row_absmax, 0f2b8cbccc;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_scale_val, %f_row_absmax, 0f43e00000;".into());
            body.push("div.rn.f32 %f_qscale, 0f43e00000, %f_row_absmax;".into());
        } else {
            body.push("mul.f32 %f_scale_val, %f_row_absmax, 0f3b124925;".into());
            body.push("rcp.approx.ftz.f32 %f_qscale, %f_scale_val;".into());
        }
        body.push("@!%p_t0 bra L_fp8_store_loop;".into());
        body.push("add.u64 %rd_optr, %rd_scale_out, %rd_stat_off;".into());
        body.push("st.global.f32 [%rd_optr], %f_scale_val;".into());
        body.push("L_fp8_store_loop:".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_fp8_out:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        emit_scalar_norm_val(&mut body, "fp8o");
        body.push("mul.f32 %f_val, %f_val, %f_qscale;".into());
        body.push("cvt.rn.satfinite.e4m3x2.f32 %h0, %f_val, %f_val;".into());
        body.push("mov.b16 %uh0, %h0; cvt.u32.u16 %r_cvt, %uh0;".into());
        body.push("add.u64 %rd_optr, %rd_y, %rd_row_el;".into());
        body.push("cvt.u64.u32 %rd_ptr2, %r_col; add.u64 %rd_optr, %rd_optr, %rd_ptr2;".into());
        body.push("st.global.u8 [%rd_optr], %r_cvt;".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_fp8_out;".into());
    } else {
        // Pass 2 vectorized v4 bulk (reading SMEM when staged, else GMEM).
        body.push("shl.b32 %r_soff, %r_tid, 4;".into());
        body.push("L_p2_vec:".into());
        body.push("setp.ge.u32 %p_done, %r_soff, %r_vbytes; @%p_done bra L_p2_vec_end;".into());
        body.push("cvt.u64.u32 %rd_coff, %r_soff;".into());
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_p2v_gmem;".into());
            if stage_dtype == spec.io_dtype {
                body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
                emit_v4_smem_load_to_f32(&mut body, &X_VEC_REGS[..vlen], "%r_saddr", stage_dtype);
            } else {
                body.push("shl.b32 %r_saddr, %r_soff, 1; add.u32 %r_saddr, %r_stage_base, %r_saddr;".into());
                emit_v4_smem_load_to_f32(&mut body, &X_VEC_REGS[0..4], "%r_saddr", ReductionIoDType::F32);
                body.push("add.u32 %r_saddr, %r_saddr, 16;".into());
                emit_v4_smem_load_to_f32(&mut body, &X_VEC_REGS[4..8], "%r_saddr", ReductionIoDType::F32);
            }
            body.push("bra L_p2v_loaded;".into());
            body.push("L_p2v_gmem:".into());
        }
        if has_stream {
            body.push("add.u64 %rd_ptr, %rd_stream_row, %rd_coff;".into());
        } else {
            body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        }
        emit_v4_global_load_to_f32(&mut body, &X_VEC_REGS[..vlen], "%rd_ptr", spec.io_dtype);
        if spec.gate_form.is_gate_first() {
            body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
            emit_v4_global_load_to_f32(&mut body, &G_VEC_REGS[..vlen], "%rd_ptr2", spec.io_dtype);
            for i in 0..vlen {
                emit_gate_act_f32(&mut body, G_VEC_REGS[i], "%f_gact", None, spec.gate_activation, spec.accurate);
                body.push(format!("mul.f32 {}, {}, %f_gact;", X_VEC_REGS[i], X_VEC_REGS[i]));
            }
        }
        if stage_cap > 0 {
            body.push("L_p2v_loaded:".into());
        }
        if spec.has_weight {
            body.push("add.u64 %rd_ptr2, %rd_w_row, %rd_coff;".into());
            emit_v4_global_load_to_f32(&mut body, &W_VEC_REGS[..vlen], "%rd_ptr2", spec.io_dtype);
            for &wr in &W_VEC_REGS[..vlen] {
                emit_weight_transform(&mut body, wr, spec);
            }
        }
        if spec.has_bias {
            body.push("add.u64 %rd_ptr2, %rd_b_row, %rd_coff;".into());
            emit_v4_global_load_to_f32(&mut body, &B_VEC_REGS[..vlen], "%rd_ptr2", spec.io_dtype);
        }
        if is_gated && !spec.gate_form.is_gate_first() {
            body.push("add.u64 %rd_ptr2, %rd_gate_row, %rd_coff;".into());
            emit_v4_global_load_to_f32(&mut body, &G_VEC_REGS[..vlen], "%rd_ptr2", spec.io_dtype);
        }
        for i in 0..vlen {
            emit_fwd_norm_elem(
                &mut body,
                X_VEC_REGS[i],
                if spec.has_weight { Some(W_VEC_REGS[i]) } else { None },
                if spec.has_bias { Some(B_VEC_REGS[i]) } else { None },
                if is_gated && !spec.gate_form.is_gate_first() { Some(G_VEC_REGS[i]) } else { None },
                spec,
            );
        }
        body.push("add.u64 %rd_optr, %rd_y_row, %rd_coff;".into());
        emit_v4_global_store_from_f32(&mut body, "%rd_optr", &X_VEC_REGS[..vlen], spec.io_dtype);
        body.push(format!("add.u32 %r_soff, %r_soff, {vstride_bytes};"));
        body.push("bra L_p2_vec;".into());
        body.push("L_p2_vec_end:".into());

        // Scalar tail.
        body.push("add.u32 %r_col, %r_vcol, %r_tid;".into());
        body.push("L_p2_tail:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        emit_scalar_norm_val(&mut body, "p2t");
        body.push("add.u64 %rd_optr, %rd_y_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_optr", "%f_val", spec.io_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_p2_tail;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    finalize_planned_row_kernel(
        Emitter::RowNorm,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        common_norm_reg_decls(),
        body,
    )
}

fn build_norm_fwd_abi(spec: RowNormSpec, plan: RowLaunchPlan) -> FormalKernelAbi {
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let has_stream = !matches!(spec.residual, ResidualMode::None);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let is_gated = spec.gate_form.is_gated();
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);

    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [d_any, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut ret_specs = Vec::new();
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];
    if !is_stats_only {
        param_roles.push(FormalParamRole::DeviceRet(0));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec {
            dtype_mask: if is_fp8 { dtype_bit(BufferDType::F8E4M3Fn) } else { io_mask },
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: if is_fp8 { None } else { Some(0) },
        });
    }

    if has_stream {
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
    scalar_rules.push(ScalarParamRule::Any);
    ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    if is_ln {
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if is_fp8 {
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    let wb_spec = if spec.weight_period == 1 {
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) }
    } else {
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [DimConstraint::Fixed(spec.weight_period.into()), eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) }
    };
    if spec.has_weight {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(wb_spec);
    }
    if spec.has_bias {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(wb_spec);
    }
    if has_stream {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        let br_dim0 = if has_inject && spec.inject_group_size > 1 {
            DimConstraint::DivArgDim {
                arg: 0,
                dim: 0,
                div: spec.inject_group_size as u16,
            }
        } else {
            eq_r
        };
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [br_dim0, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    if has_inject {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if is_gated {
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::Any,
    ]);

    FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [plan.threads_per_block, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(1),
        GridDimRule::Fixed(1),
    ],
    smem_bytes: plan.total_smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], }
}

/// Emits one complete certified Stage 4 persistent backward row-norm kernel (RMSNorm / LayerNorm /
/// StreamRmsNorm with fused `ds` add / Injected `dinject` row dot / GatedRMSNorm 4 forms /
/// periodic-weight `dw` & `db` persistent partial-row accumulation in SMEM or disjoint GMEM).
pub fn emit_row_norm_bwd_ptx(spec: RowNormSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_row_norm_bwd_ptx_with_facts(spec, facts)
}

fn plan_row_norm_bwd_inner(
    spec: RowNormSpec,
    cotangent: Option<&Program>,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    if matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3) {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if let Some(prog) = cotangent {
        validate_row_program(prog, 1, facts)?;
    }
    // Backward SMEM staging holds fp32 `dw` (and `db` for LayerNorm) partials across the persistent walk!
    let partial_rows = u32::from(spec.has_weight) + u32::from(spec.has_bias);
    let base_plan = validate_row_norm_spec(spec, facts)?;
    let bwd_plan = crate::codegen::rows::plan::derive_row_launch_plan(
        crate::codegen::reduction::ReductionIoDType::F32,
        spec.row_width_hint,
        partial_rows,
        spec.gate_form.is_gated(),
        base_plan.threads_per_block,
        facts,
    )?;

    let (params, formal_abi) = build_norm_bwd_abi_and_params(spec, bwd_plan, cotangent)?;
    let planned = plan_row_kernel(
        spec.target_sm,
        spec.io_dtype,
        bwd_plan.threads_per_block,
        bwd_plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((bwd_plan, planned))
}

/// Plans a Stage 4 backward row-norm kernel (hardware plan + ISA legality + [`FormalKernelAbi`])
/// without emitting PTX or running protocol audit.
pub fn plan_row_norm_bwd_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_norm_bwd_hooked(spec, None, facts)
}

/// Plans a Stage 4 backward row-norm kernel with an optional post-cotangent `codegen::hooks::Program`.
pub fn plan_row_norm_bwd_hooked(
    spec: RowNormSpec,
    cotangent: Option<&Program>,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_row_norm_bwd_inner(spec, cotangent, facts).map(|(_, planned)| planned)
}

pub fn emit_row_norm_bwd_ptx_with_facts(
    spec: RowNormSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_row_norm_bwd_ptx_hooked(spec, None, facts)
}

/// Emits a certified Stage 4 backward row-norm kernel with an optional post-cotangent consumer
/// `Program` (`lanes == 1`: rounded-then-widened `dx` after `ds` add; `p_dx` stored unchanged and
/// every `Program` output stored to an extra `[R, C]` result `p_hook_o0..`).
pub fn emit_row_norm_bwd_ptx_hooked(
    spec: RowNormSpec,
    cotangent: Option<&Program>,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (bwd_plan, planned) = plan_row_norm_bwd_inner(spec, cotangent, facts)?;
    let partial_rows = u32::from(spec.has_weight) + u32::from(spec.has_bias);
    let kernel_name = format!(
        "{}{}",
        norm_kernel_name(spec, true),
        hooks_symbol_tag(None, cotangent, &[])
    );
    let elem_bytes = spec.io_dtype.element_bytes();
    let stride = bwd_plan.threads_per_block;
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_gated = spec.gate_form.is_gated();
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let has_ds = spec.has_stream_cotangent;
    let stage_off = bwd_plan.reduce_scratch_bytes;
    let stage_cap = bwd_plan.stage_smem_bytes;
    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 persistent row normalization backward (SMEM partial accumulation)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
    body.push("ld.param.u64 %rd_stat0, [p_stat0]; cvta.to.global.u64 %rd_stat0, %rd_stat0;".into());
    if is_ln {
        body.push("ld.param.u64 %rd_stat1, [p_stat1]; cvta.to.global.u64 %rd_stat1, %rd_stat1;".into());
    }
    if spec.has_weight {
        body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    }
    if is_gated {
        body.push("ld.param.u64 %rd_gate, [p_gate]; cvta.to.global.u64 %rd_gate, %rd_gate;".into());
    }
    if has_ds {
        body.push("ld.param.u64 %rd_ds, [p_ds]; cvta.to.global.u64 %rd_ds, %rd_ds;".into());
    }
    if has_inject {
        body.push("ld.param.u64 %rd_branch, [p_branch]; cvta.to.global.u64 %rd_branch, %rd_branch;".into());
    }
    body.push("ld.param.u64 %rd_dx, [p_dx]; cvta.to.global.u64 %rd_dx, %rd_dx;".into());
    if is_gated {
        body.push("ld.param.u64 %rd_dgate, [p_dgate]; cvta.to.global.u64 %rd_dgate, %rd_dgate;".into());
    }
    if has_inject {
        body.push("ld.param.u64 %rd_dinject, [p_dinject]; cvta.to.global.u64 %rd_dinject, %rd_dinject;".into());
    }
    if spec.has_weight {
        body.push("ld.param.u64 %rd_dw, [p_dw]; cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    }
    if spec.has_bias {
        body.push("ld.param.u64 %rd_db, [p_db]; cvta.to.global.u64 %rd_db, %rd_db;".into());
    }
    if let Some(prog) = cotangent {
        emit_load_side_ptrs(&mut body, prog.sides().len(), RowHookRole::Cotangent);
        emit_load_output_ptrs(&mut body, prog.outputs().len());
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_cols, [p_cols];".into());
    body.push("setp.eq.u32 %p_oob, %r_cols, 0; @%p_oob bra L_exit;".into());

    body.push("mov.u32 %r_cta, %ctaid.x;".into());
    body.push("mov.u32 %r_ncta, %nctaid.x;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u64 %rd_smem_tmp, smem_row;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem_tmp;".into());
    body.push(format!("add.u32 %r_stage_base, %r_smem_base, {stage_off};"));
    body.push("cvt.rn.f32.u32 %f_cols, %r_cols;".into());
    if !spec.accurate {
        body.push("rcp.approx.ftz.f32 %f_inv_cols, %f_cols;".into());
    }

    // Weight row for this CTA's residue (`cta % period`).
    if spec.has_weight {
        if spec.weight_period == 1 {
            body.push("mov.u64 %rd_w_row, %rd_w;".into());
        } else {
            body.push(format!("rem.u32 %r_res_id, %r_cta, {};", spec.weight_period));
            body.push("mul.wide.u32 %rd_ptr, %r_res_id, %r_cols;".into());
            body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {elem_bytes};"));
            body.push("add.u64 %rd_w_row, %rd_w, %rd_ptr;".into());
        }
    }

    // Partial output pointers `[cta, cols]` fp32 + SMEM vs GMEM partial accumulator selection.
    if partial_rows > 0 {
        body.push("mul.wide.u32 %rd_ptr, %r_cta, %r_cols;".into());
        body.push("shl.b64 %rd_ptr, %rd_ptr, 2;".into());
        if spec.has_weight {
            body.push("add.u64 %rd_dw_row, %rd_dw, %rd_ptr;".into());
        }
        if spec.has_bias {
            body.push("add.u64 %rd_db_row, %rd_db, %rd_ptr;".into());
        }
        if stage_cap > 0 {
            let max_staged_cols = stage_cap / (partial_rows * 4);
            body.push(format!("setp.le.u32 %p_smem, %r_cols, {max_staged_cols};"));
        } else {
            body.push("setp.lt.u32 %p_smem, %r_cols, 0;".into());
        }
        if spec.has_weight && spec.has_bias {
            body.push("shl.b32 %r_soff, %r_cols, 2;".into());
            body.push("add.u32 %r_db_stage_base, %r_stage_base, %r_soff;".into());
        } else if spec.has_bias {
            body.push("mov.u32 %r_db_stage_base, %r_stage_base;".into());
        }
        // Zero partial accumulators (SMEM or disjoint GMEM row).
        body.push("mov.f32 %f_std, 0f00000000;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_zero_part:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_zero_part_end;".into());
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_zero_gmem;".into());
            body.push("shl.b32 %r_soff, %r_col, 2;".into());
            if spec.has_weight {
                body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
                body.push("st.shared.f32 [%r_saddr], %f_std;".into());
            }
            if spec.has_bias {
                body.push("add.u32 %r_saddr, %r_db_stage_base, %r_soff;".into());
                body.push("st.shared.f32 [%r_saddr], %f_std;".into());
            }
            body.push("bra L_zero_next;".into());
            body.push("L_zero_gmem:".into());
        }
        body.push("mul.wide.u32 %rd_coff, %r_col, 4;".into());
        if spec.has_weight {
            body.push("add.u64 %rd_optr, %rd_dw_row, %rd_coff;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        if spec.has_bias {
            body.push("add.u64 %rd_optr, %rd_db_row, %rd_coff;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        body.push("L_zero_next:".into());
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_zero_part;".into());
        body.push("L_zero_part_end:".into());
    }

    // Persistent row walk: row = cta; while row < rows; row += ncta.
    body.push("mov.u32 %r_row, %r_cta;".into());
    body.push("L_row_loop:".into());
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_flush_partials;".into());

    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_off, %rd_row_el, {elem_bytes};"));
    body.push("add.u64 %rd_x_row, %rd_x, %rd_row_off;".into());
    if !is_stats_only {
        body.push("add.u64 %rd_dy_row, %rd_dy, %rd_row_off;".into());
    }
    body.push("add.u64 %rd_dx_row, %rd_dx, %rd_row_off;".into());
    if is_gated {
        body.push("add.u64 %rd_gate_row, %rd_gate, %rd_row_off;".into());
        body.push("add.u64 %rd_dgate_row, %rd_dgate, %rd_row_off;".into());
    }
    if has_ds {
        body.push("add.u64 %rd_ds_row, %rd_ds, %rd_row_off;".into());
    }
    if has_inject {
        body.push(format!("div.u32 %r_b_row, %r_row, {};", spec.inject_group_size));
        body.push("mul.wide.u32 %rd_ptr, %r_b_row, %r_cols;".into());
        body.push(format!("mul.lo.u64 %rd_ptr, %rd_ptr, {elem_bytes};"));
        body.push("add.u64 %rd_branch_row, %rd_branch, %rd_ptr;".into());
    }
    // Load saved row statistics.
    body.push("mul.wide.u32 %rd_stat_off, %r_row, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_stat0, %rd_stat_off;".into());
    if is_stats_only {
        // Stats-only backward takes `inv_rms` (`p_stat0`) and `d_inv_rms` (`p_dy`) directly:
        // d_x[r, k] = -(inv^3 / D) * d_inv * x[r, k] (+ d_stream[r, k]).
        body.push("ld.global.f32 %f_inv, [%rd_ptr];".into());
        body.push("add.u64 %rd_ptr, %rd_dy, %rd_stat_off;".into());
        body.push("ld.global.f32 %f_dy, [%rd_ptr];".into());
        body.push("mul.f32 %f_m, %f_inv, %f_inv;".into());
        body.push("mul.f32 %f_m, %f_m, %f_inv;".into());
        if spec.accurate {
            body.push("div.rn.f32 %f_m, %f_m, %f_cols;".into());
        } else {
            body.push("mul.f32 %f_m, %f_m, %f_inv_cols;".into());
        }
        body.push("mul.f32 %f_corr, %f_m, %f_dy;".into());
        body.push("neg.f32 %f_corr, %f_corr;".into());
    } else {
        if is_ln {
            body.push("ld.global.f32 %f_mean, [%rd_ptr];".into());
            body.push("add.u64 %rd_ptr, %rd_stat1, %rd_stat_off;".into());
            body.push("ld.global.f32 %f_msq, [%rd_ptr];".into());
        } else {
            body.push("ld.global.f32 %f_msq, [%rd_ptr];".into());
            body.push("mov.f32 %f_mean, 0f00000000;".into());
        }
        if spec.accurate {
            body.push("sqrt.rn.f32 %f_std, %f_msq;".into());
            body.push("div.rn.f32 %f_inv, 0f3f800000, %f_std;".into());
        } else {
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_msq;".into());
        }
        body.push("mov.f32 %f_mult, %f_inv;".into());
        if spec.inverse_rounded {
            emit_round_to_io_f32(&mut body, "%f_mult", spec.io_dtype);
        }
    }

    // Helper closure for loading per-column backward terms into registers.
    let emit_bwd_col_terms = |body: &mut Vec<String>| {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_scalar_load_to_f32(body, "%f_val", "%rd_ptr", spec.io_dtype);
        body.push("add.u64 %rd_ptr, %rd_dy_row, %rd_coff;".into());
        emit_scalar_load_to_f32(body, "%f_dy", "%rd_ptr", spec.io_dtype);
        if spec.has_weight {
            body.push("add.u64 %rd_ptr, %rd_w_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_w", "%rd_ptr", spec.io_dtype);
            emit_weight_transform(body, "%f_w", spec);
        } else {
            body.push("mov.f32 %f_w, 0f3f800000;".into());
        }
        if is_gated {
            body.push("add.u64 %rd_ptr, %rd_gate_row, %rd_coff;".into());
            emit_scalar_load_to_f32(body, "%f_gate", "%rd_ptr", spec.io_dtype);
            emit_gate_act_f32(body, "%f_gate", "%f_gact", Some("%f_gslope"), spec.gate_activation, spec.accurate);
            if spec.gate_form.is_gate_first() {
                body.push("mov.f32 %f_res, %f_val;".into()); // save ungated x
                body.push("mul.f32 %f_val, %f_val, %f_gact;".into());
            }
        }
        if is_ln {
            body.push("sub.f32 %f_val, %f_val, %f_mean;".into());
        }
        // Keep unrounded FP32 `%f_xhat_raw = centered * inv` for LayerNorm variance Jacobian (`dx`),
        // and `%f_xhat = centered * mult` (optionally cast to IO dtype) for `dw` / gated-after `dgate`.
        body.push("mul.f32 %f_xhat_raw, %f_val, %f_inv;".into());
        if spec.inverse_rounded {
            body.push("mul.f32 %f_xhat, %f_val, %f_mult;".into());
        } else {
            body.push("mov.f32 %f_xhat, %f_xhat_raw;".into());
        }
        if spec.after_cast || spec.gate_form.is_rounded() {
            emit_round_to_io_f32(body, "%f_xhat", spec.io_dtype);
        }
        if is_gated && !spec.gate_form.is_gate_first() {
            body.push("mul.f32 %f_m, %f_xhat, %f_w;".into());
            if spec.gate_form.is_rounded() {
                emit_round_to_io_f32(body, "%f_m", spec.io_dtype);
            }
            body.push("mul.f32 %f_dg, %f_dy, %f_m;".into());
            body.push("mul.f32 %f_dg, %f_dg, %f_gslope;".into());
            body.push("mul.f32 %f_dy, %f_dy, %f_gact;".into());
        }
        body.push("mul.f32 %f_m, %f_dy, %f_w;".into());
    };

    if !is_stats_only {
        // Pass 1: reduce row statistics for dx.
        body.push("mov.f32 %f_acc0, 0f00000000;".into());
        body.push("mov.f32 %f_acc1, 0f00000000;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_bwd_p1:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_bwd_p1_end;".into());
        emit_bwd_col_terms(&mut body);
        if is_ln {
            // sum0 = sum(m), sum1 = sum(m * xhat_raw)
            body.push("add.f32 %f_acc0, %f_acc0, %f_m;".into());
            body.push("fma.rn.f32 %f_acc1, %f_m, %f_xhat_raw, %f_acc1;".into());
        } else if spec.inverse_rounded {
            body.push("mul.f32 %f_corr, %f_m, %f_val;".into());
            emit_round_to_io_f32(&mut body, "%f_corr", spec.io_dtype);
            body.push("add.f32 %f_acc0, %f_acc0, %f_corr;".into());
        } else {
            // Overflow-safe normalized reduction `m * (x * inv)` (ledger 2692).
            body.push("mul.f32 %f_corr, %f_val, %f_inv;".into());
            body.push("fma.rn.f32 %f_acc0, %f_m, %f_corr, %f_acc0;".into());
        }
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_bwd_p1;".into());
        body.push("L_bwd_p1_end:".into());

        let slot_b = bwd_plan.warps_per_block * 4;
        emit_block_reduce_f32(&mut body, "%f_acc0", "%f_sum0", ReduceOp::Sum, bwd_plan.warps_per_block, 0, "bwd_s0");
        if is_ln {
            emit_block_reduce_f32(&mut body, "%f_acc1", "%f_sum1", ReduceOp::Sum, bwd_plan.warps_per_block, slot_b, "bwd_s1");
            if spec.accurate {
                body.push("div.rn.f32 %f_sum0, %f_sum0, %f_cols;".into());
                body.push("div.rn.f32 %f_sum1, %f_sum1, %f_cols;".into());
            } else {
                body.push("mul.f32 %f_sum0, %f_sum0, %f_inv_cols;".into());
                body.push("mul.f32 %f_sum1, %f_sum1, %f_inv_cols;".into());
            }
        } else if spec.inverse_rounded {
            // correction = round(sum0) * (-0.5 * (inv / msq)) / cols
            emit_round_to_io_f32(&mut body, "%f_sum0", spec.io_dtype);
            if spec.accurate {
                body.push("div.rn.f32 %f_slope, %f_inv, %f_msq;".into());
                body.push("mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope;".into());
                body.push("div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
            } else {
                body.push("rcp.approx.ftz.f32 %f_slope, %f_msq;".into());
                body.push("mul.f32 %f_slope, %f_inv, %f_slope;".into());
                body.push("mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
                body.push("mul.f32 %f_corr, %f_sum0, %f_slope;".into());
                body.push("mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
            }
        } else if spec.accurate {
            body.push("div.rn.f32 %f_slope, 0fbf000000, %f_msq;".into());
            body.push("mul.f32 %f_corr, %f_sum0, %f_slope;".into());
            body.push("div.rn.f32 %f_corr, %f_corr, %f_cols;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_slope, %f_msq;".into());
            body.push("mul.f32 %f_slope, %f_slope, 0fbf000000;".into());
            body.push("mul.f32 %f_corr, %f_sum0, %f_slope;".into());
            body.push("mul.f32 %f_corr, %f_corr, %f_inv_cols;".into());
        }
    }

    // Pass 2: write dx (+ ds), dgate, accumulate dw/db partials, and optionally reduce dinject.
    body.push("mov.f32 %f_acc2, 0f00000000;".into());
    body.push("mov.u32 %r_col, %r_tid;".into());
    body.push("L_bwd_p2:".into());
    body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_bwd_p2_end;".into());
    if is_stats_only {
        body.push(format!("mul.wide.u32 %rd_coff, %r_col, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_x_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_val", "%rd_ptr", spec.io_dtype);
        body.push("mul.f32 %f_dx, %f_corr, %f_val;".into());
    } else {
        emit_bwd_col_terms(&mut body);
        if is_ln {
            // dx = mult * (m - sum0/cols) - inv * (xhat_raw * (sum1/cols)),
            // using rounded `mult` (`q`) for the direct centered cotangent and unrounded `inv` for the variance pullback.
            body.push("sub.f32 %f_dx, %f_m, %f_sum0;".into());
            body.push("mul.f32 %f_dx, %f_dx, %f_mult;".into());
            body.push("mul.f32 %f_neg_m, %f_xhat_raw, %f_sum1;".into());
            body.push("neg.f32 %f_neg_m, %f_neg_m;".into());
            body.push("fma.rn.f32 %f_dx, %f_neg_m, %f_inv, %f_dx;".into());
        } else if spec.inverse_rounded {
            body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
            emit_round_to_io_f32(&mut body, "%f_dx", spec.io_dtype);
            body.push("add.f32 %f_std, %f_val, %f_val;".into());
            body.push("mul.f32 %f_std, %f_std, %f_corr;".into());
            emit_round_to_io_f32(&mut body, "%f_std", spec.io_dtype);
            body.push("add.f32 %f_dx, %f_dx, %f_std;".into());
        } else {
            body.push("mul.f32 %f_dx, %f_m, %f_mult;".into());
            body.push("add.f32 %f_std, %f_val, %f_val;".into());
            body.push("fma.rn.f32 %f_dx, %f_std, %f_corr, %f_dx;".into());
        }
    }
    if spec.gate_form.is_gate_first() {
        body.push("mul.f32 %f_dg, %f_dx, %f_res;".into());
        body.push("mul.f32 %f_dg, %f_dg, %f_gslope;".into());
        body.push("mul.f32 %f_dx, %f_dx, %f_gact;".into());
    }
    if has_ds {
        body.push("add.u64 %rd_ptr, %rd_ds_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_ds", "%rd_ptr", spec.io_dtype);
        body.push("add.f32 %f_dx, %f_dx, %f_ds;".into());
    }
    if has_inject {
        body.push("add.u64 %rd_ptr, %rd_branch_row, %rd_coff;".into());
        emit_scalar_load_to_f32(&mut body, "%f_res", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc2, %f_dx, %f_res, %f_acc2;".into());
    }
    body.push("add.u64 %rd_optr, %rd_dx_row, %rd_coff;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_optr", "%f_dx", spec.io_dtype);
    if let Some(prog) = cotangent {
        body.push("mov.f32 %f_std, %f_dx;".into());
        emit_round_to_io_f32(&mut body, "%f_std", spec.io_dtype);
        let outs = emit_program_at(
            &mut body,
            prog,
            RowHookRole::Cotangent,
            &["%f_std"],
            "%r_row",
            "%r_col",
            "%r_rows",
            "%r_cols",
            spec.accurate,
        );
        for (idx, (out_reg, out_spec)) in outs.iter().zip(prog.outputs()).enumerate() {
            emit_store_row_output(
                &mut body,
                idx,
                out_reg,
                out_spec.dtype,
                "%r_row",
                "%r_col",
                "%r_cols",
            );
        }
    }
    if is_gated {
        body.push("add.u64 %rd_optr, %rd_dgate_row, %rd_coff;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_optr", "%f_dg", spec.io_dtype);
    }
    if partial_rows > 0 {
        if spec.has_weight {
            body.push("mul.f32 %f_dw, %f_dy, %f_xhat;".into());
        }
        if spec.has_bias {
            body.push("mov.f32 %f_db, %f_dy;".into());
        }
        if stage_cap > 0 {
            body.push("@!%p_smem bra L_acc_gmem;".into());
            body.push("shl.b32 %r_soff, %r_col, 2;".into());
            if spec.has_weight {
                body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
                body.push("add.f32 %f_std, %f_std, %f_dw;".into());
                body.push("st.shared.f32 [%r_saddr], %f_std;".into());
            }
            if spec.has_bias {
                body.push("add.u32 %r_saddr, %r_db_stage_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
                body.push("add.f32 %f_std, %f_std, %f_db;".into());
                body.push("st.shared.f32 [%r_saddr], %f_std;".into());
            }
            body.push("bra L_acc_done;".into());
            body.push("L_acc_gmem:".into());
        }
        body.push("mul.wide.u32 %rd_ptr2, %r_col, 4;".into());
        if spec.has_weight {
            body.push("add.u64 %rd_optr, %rd_dw_row, %rd_ptr2;".into());
            body.push("ld.global.f32 %f_std, [%rd_optr];".into());
            body.push("add.f32 %f_std, %f_std, %f_dw;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        if spec.has_bias {
            body.push("add.u64 %rd_optr, %rd_db_row, %rd_ptr2;".into());
            body.push("ld.global.f32 %f_std, [%rd_optr];".into());
            body.push("add.f32 %f_std, %f_std, %f_db;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        body.push("L_acc_done:".into());
    }
    body.push(format!("add.u32 %r_col, %r_col, {stride};"));
    body.push("bra L_bwd_p2;".into());
    body.push("L_bwd_p2_end:".into());

    if has_inject {
        emit_block_reduce_f32(&mut body, "%f_acc2", "%f_sum0", ReduceOp::Sum, bwd_plan.warps_per_block, 0, "bwd_inj");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_after_dinj;".into());
        body.push("add.u64 %rd_optr, %rd_dinject, %rd_stat_off;".into());
        body.push("st.global.f32 [%rd_optr], %f_sum0;".into());
        body.push("L_after_dinj:".into());
    }
    body.push("add.u32 %r_row, %r_row, %r_ncta;".into());
    body.push("bra L_row_loop;".into());

    // Flush SMEM-accumulated fp32 partial rows to GMEM once per CTA.
    body.push("L_flush_partials:".into());
    if partial_rows > 0 && stage_cap > 0 {
        body.push("@!%p_smem bra L_exit;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_flush_loop:".into());
        body.push("setp.ge.u32 %p_done, %r_col, %r_cols; @%p_done bra L_exit;".into());
        body.push("shl.b32 %r_soff, %r_col, 2;".into());
        body.push("mul.wide.u32 %rd_ptr2, %r_col, 4;".into());
        if spec.has_weight {
            body.push("add.u32 %r_saddr, %r_stage_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
            body.push("add.u64 %rd_optr, %rd_dw_row, %rd_ptr2;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        if spec.has_bias {
            body.push("add.u32 %r_saddr, %r_db_stage_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_std, [%r_saddr];".into());
            body.push("add.u64 %rd_optr, %rd_db_row, %rd_ptr2;".into());
            body.push("st.global.f32 [%rd_optr], %f_std;".into());
        }
        body.push(format!("add.u32 %r_col, %r_col, {stride};"));
        body.push("bra L_flush_loop;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    finalize_planned_row_kernel(
        Emitter::RowNormBackward,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        common_norm_reg_decls(),
        body,
    )
}

fn build_norm_bwd_abi_and_params(
    spec: RowNormSpec,
    plan: RowLaunchPlan,
    cotangent: Option<&Program>,
) -> Result<(Vec<PtxParam>, FormalKernelAbi), RowSpecError> {
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
    let is_gated = spec.gate_form.is_gated();
    let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
    let has_inject = matches!(spec.residual, ResidualMode::Injected);
    let has_ds = spec.has_stream_cotangent;

    let mut params = vec![
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_stat0".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let dy_spec = if is_stats_only {
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [eq_r, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        }
    } else {
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, eq_c, d_any, d_any, d_any],
            same_dtype_as_arg: Some(0),
        }
    };
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [d_any, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
        dy_spec,
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [eq_r, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if is_ln {
        params.push(PtxParam { name: "p_stat1".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if spec.has_weight {
        params.push(PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(if spec.weight_period == 1 {
            FormalBufferSpec { dtype_mask: io_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) }
        } else {
            FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [DimConstraint::Fixed(spec.weight_period.into()), eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) }
        });
    }
    if is_gated {
        params.push(PtxParam { name: "p_gate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    if has_ds {
        params.push(PtxParam { name: "p_ds".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    if has_inject {
        params.push(PtxParam { name: "p_branch".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        let br_dim0 = if spec.inject_group_size > 1 {
            DimConstraint::DivArgDim {
                arg: 0,
                dim: 0,
                div: spec.inject_group_size as u16,
            }
        } else {
            eq_r
        };
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [br_dim0, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }

    let mut ret_specs = Vec::new();
    if let Some(prog) = cotangent {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_sides(&mut tables, prog, RowHookRole::Cotangent, Extent::of(0, 0), Extent::of(0, 1))?;
    }

    params.push(PtxParam { name: "p_dx".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    ret_specs.push(FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [eq_r, eq_c, d_any, d_any, d_any],
        same_dtype_as_arg: Some(0),
    });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);

    if is_gated {
        params.push(PtxParam { name: "p_dgate".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
    }
    if has_inject {
        params.push(PtxParam { name: "p_dinject".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_r, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    let mut partial_grid_ret: Option<u8> = None;
    if spec.has_weight {
        let idx = ret_specs.len() as u8;
        partial_grid_ret = Some(idx);
        params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(idx));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [DimConstraint::MultipleOf(spec.weight_period), eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if spec.has_bias {
        let idx = ret_specs.len() as u8;
        let dim0 = match partial_grid_ret {
            Some(dw_idx) => DimConstraint::EqRetDim { ret: dw_idx, dim: 0 },
            None => {
                partial_grid_ret = Some(idx);
                DimConstraint::MultipleOf(spec.weight_period)
            }
        };
        params.push(PtxParam { name: "p_db".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(idx));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [dim0, eq_c, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    }
    if let Some(prog) = cotangent {
        let mut tables = RowAbiTables {
            params: &mut params,
            param_roles: &mut param_roles,
            scalar_rules: &mut scalar_rules,
            arg_specs: &mut arg_specs,
            ret_specs: &mut ret_specs,
        };
        declare_rms_cotangent_outputs(&mut tables, prog, Extent::of(0, 0), Extent::of(0, 1))?;
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    check_param_budget(params.len())?;
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);
    let grid0 = match partial_grid_ret {
        Some(ret_idx) => GridDimRule::EqRetDim { ret: ret_idx, dim: 0 },
        None => GridDimRule::EqArgDim { arg: 0, dim: 0 },
    };

    Ok((
        params,
        FormalKernelAbi {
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
            smem_bytes: plan.total_smem_bytes,
            subbyte_fp4: false,
            tma_expectations: Vec::new(),
            starts: Default::default(),
            ptx_blake3: [0u8; 32],
        },
    ))
}
