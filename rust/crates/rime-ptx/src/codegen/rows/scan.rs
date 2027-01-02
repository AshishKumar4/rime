//! Stage 4 High-Occupancy `top_k_mask` & Hierarchical Chunked Prefix Scan (`Add`, `Mul`,
//! `LogSumExp`, and linear-recurrence `Affine` `(a, b) ∘ (a', b') = (a*a', a'*b + b')`, inclusive/
//! exclusive, forward/reverse, multi-tile carry-in/carry-out) Direct PTX Emitters (`sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).

use crate::codegen::cute::schedule::builder::emit_load_global_ptr;
use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{
    ChunkedPrefixScanSpec, PrefixScanOp, RowCacheTier, RowLaunchPlan, RowSpecError,
    TOPK_RADIX_REGISTERS, TopKMaskSpec, derive_row_warps, validate_chunked_prefix_scan_spec,
    validate_top_k_mask_spec,
};
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, emit_branch_unless_vector_aligned, emit_f32_order_key_u32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, emit_v2_global_load_to_f32,
    emit_v2_global_store_from_f32, emit_v4_global_load_to_f32, emit_v4_global_store_from_f32,
    emit_warp_argmax_key_idx, finalize_planned_row_kernel_turning, io_to_buffer_dtype, plain_row_abi,
    plan_row_kernel, row_target_min_cta_per_sm,
};
use crate::codegen::tma::BufferDType;

/// Emits high-occupancy Top-K selection kernel (`[R, V] -> masked[R, V]`):
/// - Mask-only (`!emit_indices && !emit_values`): `O(V)` 3-pass 11/11/10-bit SMEM radix-select
///   histogram + warp-ballot lowest-index tie cutoff (4 streaming passes for ANY `K`, including
///   `K = 2048` at `V = 131072`).
/// - Sorted outputs (`emit_indices || emit_values`): deterministic descending `O(V * K)` frontier.
///
/// Supports optional `U8 [R, V]` eligibility mask (`has_keep`) and direct `U8 [R, V]` 0/1 mask
/// output (`mask_output`).
pub fn emit_top_k_mask_ptx(spec: TopKMaskSpec) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_top_k_mask_ptx_with_facts(spec, facts)
}

/// Hardware-derived `(min_cta_per_sm, live_regs)` for `O(V)` SMEM radix Top-K, shared by
/// `plan_top_k_mask_inner` and `codegen::cost::row_launch_work`.
pub(crate) fn topk_radix_launch_config(plan: RowLaunchPlan, facts: NvidiaTargetFacts) -> (u32, u32) {
    let threads = plan.threads_per_block;
    let min_cta_per_sm = row_target_min_cta_per_sm(
        threads,
        plan.total_smem_bytes,
        TOPK_RADIX_REGISTERS,
        plan.min_cta_per_sm,
        facts,
    );
    let live_regs = (facts.block_registers / (threads * min_cta_per_sm)).min(TOPK_RADIX_REGISTERS);
    (min_cta_per_sm, live_regs)
}

fn emit_warp_inclusive_scan_u32(
    body: &mut impl ins::EmitPtx,
    src: &str,
    dst: &str,
    active_lanes: u32,
    pred: &str,
) {
    body.emit(Line::scalar(Alu::MovU32, dst, [vreg_op(src)]));
    for delta in [1u32, 2, 4, 8, 16] {
        if delta >= active_lanes {
            break;
        }
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(dst)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%r_peer", [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::SetpGeU32, pred, [vreg_op("%r_lane"), imm(delta as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op(dst), vreg_op("%r_peer")]));
        body.emit(Line::scalar(Alu::SelpU32, dst, [vreg_op("%r_tmp"), vreg_op(dst), vreg_op(pred)]));
    }
}

fn plan_top_k_mask_inner(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let plan = validate_top_k_mask_spec(spec, facts)?;
    let threads = plan.threads_per_block;
    let top_k = spec.top_k;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let u8_mask = dtype_bit(BufferDType::U8);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_v = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = vec![PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [d_any, DimConstraint::AtLeast(top_k), d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any];

    if spec.has_keep {
        params.push(PtxParam { name: "p_keep".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(1));
        arg_specs.push(FormalBufferSpec { dtype_mask: u8_mask, rank: Some(2), dims: [eq_r, eq_v, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_masked".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);
    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: if spec.mask_output { u8_mask } else { io_mask },
        rank: Some(2),
        dims: [eq_r, eq_v, d_any, d_any, d_any],
        same_dtype_as_arg: if spec.mask_output { None } else { Some(0) },
    }];

    if spec.emit_indices {
        params.push(PtxParam { name: "p_indices".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(top_k.into()), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.emit_values {
        params.push(PtxParam { name: "p_values".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(top_k.into()), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }
    let extent = params.len();
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: threads,
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: plan.total_smem_bytes,
    });
    let min_cta_per_sm = if !spec.emit_indices && !spec.emit_values {
        topk_radix_launch_config(plan, facts).0
    } else {
        plan.min_cta_per_sm
    };
    let planned = plan_row_kernel(
        spec.target_sm, spec.io_dtype, min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: rime_schedule::tile_graph::GridAxis::X },
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 Top-K logit/mask kernel without emitting PTX or auditing.
pub fn plan_top_k_mask_with_facts(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_top_k_mask_inner(spec, facts).map(|(_, planned)| planned)
}

fn scan_row_addresses(body: &mut impl ins::EmitPtx, spec: TopKMaskSpec) {
    let bytes = spec.io_dtype.element_bytes();
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_cols")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_row_b", [vreg_op("%rd_row_el"), imm(bytes.into())]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_in_row", [vreg_op("%rd_in"), vreg_op("%rd_row_b")]));
    if spec.has_keep {
        body.emit(Line::scalar(Alu::AddU64, "%rd_keep_row", [vreg_op("%rd_keep"), vreg_op("%rd_row_el")]));
    }
    let offset = if spec.mask_output { "%rd_row_el" } else { "%rd_row_b" };
    body.emit(Line::scalar(Alu::AddU64, "%rd_out_row", [vreg_op("%rd_out"), vreg_op(offset)]));
}

fn bin_index(body: &mut impl ins::EmitPtx, shift: u32) {
    body.emit(if shift == 0 {
        Line::scalar(Alu::MovU32, "%r_bin", [vreg_op("%r_key")])
    } else {
        Line::scalar(Alu::ShrU32, "%r_bin", [vreg_op("%r_key"), imm(shift.into())])
    });
}

/// Break equal-value ties by the original column, in scan order.
fn rank_against_previous(body: &mut impl ins::EmitPtx) {
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_lti", [vreg_op("%r_c"), vreg_op("%r_prev_idx")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
    body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_prev_idx"), ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
}

/// Emits high-occupancy Top-K logit/mask kernel using caller-supplied hardware facts.
pub fn emit_top_k_mask_ptx_with_facts(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_top_k_mask_inner(spec, facts)?;
    if !spec.emit_indices && !spec.emit_values {
        return emit_top_k_mask_radix_ptx(spec, facts, plan, planned);
    }
    let arch = spec.target_sm;
    let eb = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let warp_key_off = plan.reduce_scratch_bytes;
    let warp_idx_off = warp_key_off + warps * 4;
    let frontier_off = warp_idx_off + warps * 4;

    let spec_key = format!(
        "rime_rows_topk_mask_k{top_k}_t{threads}_{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.has_keep { "_keep" } else { "" },
        if spec.mask_output { "_u8" } else { "" },
        if spec.emit_indices { "_idx" } else { "" },
        if spec.emit_values { "_val" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_topk_mask_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let mut body = Vec::with_capacity(280);
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_in".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_logits".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_in", [vreg_op("%rd_in")]));
    if spec.has_keep {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_keep".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_keep".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_keep", [vreg_op("%rd_keep")]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_out".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_masked".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_out", [vreg_op("%rd_out")]));
    if spec.emit_indices {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_idx".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_indices".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_idx", [vreg_op("%rd_idx")]));
    }
    if spec.emit_values {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_val".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_values".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_val", [vreg_op("%rd_val")]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_oob", [vreg_op("%r_cols"), imm(top_k as u64)]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_lane"), imm(0)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));

    scan_row_addresses(&mut body, spec);

    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_row".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_wkey_base", [vreg_op("%r_smem_base"), imm(warp_key_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_widx_base", [vreg_op("%r_smem_base"), imm(warp_idx_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_fr_base", [vreg_op("%r_smem_base"), imm(frontier_off as u64)]));

    // Register-resident cache when `cols <= 8 * threads`: reads `in`/`keep` from global ONCE,
    // computes order-preserving keys once into `%r_ck0..%r_ck7`, and reuses them across all
    // `top_k` selection rounds and Pass 2 masking with zero global re-reads.
    const REG_CACHE: u32 = 8;
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_cached", [vreg_op("%r_cols"), imm((REG_CACHE * threads) as u64)]));
    body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_CACHE_DONE".into() }));
    for i in 0..REG_CACHE {
        let base = i * threads;
        body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_tid"), imm(base as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_cdone", [vreg_op("%r_c"), vreg_op("%r_cols")]));
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_ck{i}"), [imm(0)]));
        if !spec.mask_output {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_c{i}"), [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
        }
        body.emit(Line::guarded("%p_cdone", true, Typed::Bra { target: format!("L_CF_{i}") }));
        if spec.has_keep {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_c")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_keep_row"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_kv".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_keep", [vreg_op("%r_kv"), imm(0)]));
            body.emit(Line::guarded("%p_keep", true, Typed::Bra { target: format!("L_CF_{i}") }));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
        let val_dst = if spec.mask_output { "%f_v".to_string() } else { format!("%f_c{i}") };
        emit_scalar_load_to_f32(&mut body, &val_dst, "%rd_ptr", spec.io_dtype);
        emit_f32_order_key_u32(&mut body, &format!("%r_ck{i}"), &val_dst);
        body.emit(Line::Label(format!("L_CF_{i}")));
    }
    body.emit(Line::Label("L_CACHE_DONE".into()));

    // Pass 1: O(V*K) exact streaming top-K using deterministic IEEE-754 order-preserving `u32`
    // keys (NaN > +inf > finite > -inf > forbidden(0), -0.0 == +0.0, lowest-index tie break).
    body.emit(Line::scalar(Alu::MovU32, "%r_prev_key", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_prev_idx", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
    body.emit(Line::Label("L_K".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), imm(top_k as u64)]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_K_DONE".into() }));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_has_prev", [vreg_op("%r_k"), imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_best_key", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_best", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_SCAN_G".into() }));
    for i in 0..REG_CACHE {
        let base = i * threads;
        body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_tid"), imm(base as u64)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_cdone", [vreg_op(&format!("%r_ck{i}")), imm(0)]));
        body.emit(Line::guarded("%p_cdone", false, Typed::Bra { target: format!("L_SC_{i}") }));
        body.emit(Line::scalar(Alu::MovU32, "%r_key", [vreg_op(&format!("%r_ck{i}"))]));
        body.emit(Line::guarded("%p_has_prev", true, Typed::Bra { target: format!("L_SE_{i}") }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_elig", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_lti", [vreg_op("%r_c"), vreg_op("%r_prev_idx")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_elig", [vreg_op("%p_elig"), vreg_op("%p_eq")]));
        body.emit(Line::guarded("%p_elig", true, Typed::Bra { target: format!("L_SC_{i}") }));
        body.emit(Line::Label(format!("L_SE_{i}")));
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_key"), vreg_op("%r_best_key")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_best_key")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_c"), vreg_op("%r_best")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_best_key", [vreg_op("%r_key"), vreg_op("%r_best_key"), vreg_op("%p_gt")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_best", [vreg_op("%r_c"), vreg_op("%r_best"), vreg_op("%p_gt")]));
        body.emit(Line::Label(format!("L_SC_{i}")));
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_SCAN_END".into() }));
    body.emit(Line::Label("L_SCAN_G".into()));
    body.emit(Line::scalar(Alu::MovU32, "%r_c", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_SCAN".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_cdone", [vreg_op("%r_c"), vreg_op("%r_cols")]));
    body.emit(Line::guarded("%p_cdone", false, Typed::Bra { target: "L_SCAN_END".into() }));
    if spec.has_keep {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_c")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_keep_row"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_kv".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_keep", [vreg_op("%r_kv"), imm(0)]));
        body.emit(Line::guarded("%p_keep", true, Typed::Bra { target: "L_SCAN_NEXT".into() }));
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(eb as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    body.emit(Line::guarded("%p_has_prev", true, Typed::Bra { target: "L_ELIG_OK".into() }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_elig", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_prev_key")]));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_lti", [vreg_op("%r_c"), vreg_op("%r_prev_idx")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
    body.emit(Line::scalar(Alu::OrPred, "%p_elig", [vreg_op("%p_elig"), vreg_op("%p_eq")]));
    body.emit(Line::guarded("%p_elig", true, Typed::Bra { target: "L_SCAN_NEXT".into() }));
    body.emit(Line::Label("L_ELIG_OK".into()));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_key"), vreg_op("%r_best_key")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_key"), vreg_op("%r_best_key")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_c"), vreg_op("%r_best")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
    body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_best_key", [vreg_op("%r_key"), vreg_op("%r_best_key"), vreg_op("%p_gt")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_best", [vreg_op("%r_c"), vreg_op("%r_best"), vreg_op("%p_gt")]));
    body.emit(Line::Label("L_SCAN_NEXT".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_SCAN".into() }));
    body.emit(Line::Label("L_SCAN_END".into()));

    emit_warp_argmax_key_idx(&mut body, "%r_best_key", "%r_best", "%r_peer_key", "%r_peer");
    body.emit(Line::guarded("%p_lane0", true, Typed::Bra { target: "L_W_SKIP".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wkey_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_best_key")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_widx_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_best")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::Label("L_W_SKIP".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // Thread 0 resolves cross-warp winner, broadcasts updated frontier, and stores original value.
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_K_NEXT".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_best_key", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_best", [ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
    for w in 0..warps {
        let woff = w * 4;
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_peer_key".into()], addr: ins::Addr { base: vreg_op("%r_wkey_base"), offset: (woff) as i64 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_peer".into()], addr: ins::Addr { base: vreg_op("%r_widx_base"), offset: (woff) as i64 } }));
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_gt", [vreg_op("%r_peer_key"), vreg_op("%r_best_key")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eq", [vreg_op("%r_peer_key"), vreg_op("%r_best_key")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lti", [vreg_op("%r_peer"), vreg_op("%r_best")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_lti")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_best_key", [vreg_op("%r_peer_key"), vreg_op("%r_best_key"), vreg_op("%p_gt")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_best", [vreg_op("%r_peer"), vreg_op("%r_best"), vreg_op("%p_gt")]));
    }
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_best_key")], addr: ins::Addr::from("%r_fr_base") }));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_best")], addr: ins::Addr { base: vreg_op("%r_fr_base"), offset: 4 } }));
    if spec.emit_indices {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row"), imm(top_k as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_idx"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op("%r_best")], addr: ins::Addr::from("%rd_ptr") }));
    }
    if spec.emit_values {
        body.emit(Line::scalar(Alu::MovF32, "%f_v", [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_gt", [vreg_op("%r_best"), ins::Operand::Imm(ins::Imm::Hex(0xffffffff))]));
        body.emit(Line::guarded("%p_gt", false, Typed::Bra { target: "L_VAL_PAD".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_best"), imm(eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.emit(Line::Label("L_VAL_PAD".into()));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row"), imm(top_k as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_k")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_val"), vreg_op("%rd_off")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_v", spec.io_dtype);
    }
    body.emit(Line::Label("L_K_NEXT".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_prev_key".into()], addr: ins::Addr::from("%r_fr_base") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_prev_idx".into()], addr: ins::Addr { base: vreg_op("%r_fr_base"), offset: 4 } }));
    body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_K".into() }));

    // Pass 2: O(V) exact total-order mask using the K-th winner `(prev_key, prev_idx)`.
    body.emit(Line::Label("L_K_DONE".into()));
    body.emit(Line::guarded("%p_cached", true, Typed::Bra { target: "L_MASK_G".into() }));
    for i in 0..REG_CACHE {
        let base = i * threads;
        body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_tid"), imm(base as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_cdone", [vreg_op("%r_c"), vreg_op("%r_cols")]));
        body.emit(Line::guarded("%p_cdone", true, Typed::Bra { target: format!("L_MC_{i}") }));
        body.emit(Line::scalar(Alu::MovU32, "%r_key", [vreg_op(&format!("%r_ck{i}"))]));
        rank_against_previous(&mut body);
        if spec.has_keep {
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_keep", [vreg_op("%r_key"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_keep")]));
        }
        if spec.mask_output {
            body.emit(Line::scalar(Alu::SelpU32, "%r_mbyte", [imm(1), imm(0), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_koff", [vreg_op("%r_c")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_koff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_mbyte")], addr: ins::Addr::from("%rd_ptr") }));
        } else {
            body.emit(Line::scalar(Alu::SelpF32, "%f_out", [vreg_op(&format!("%f_c{i}")), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_gt")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(eb as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_off")]));
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_out", spec.io_dtype);
        }
        body.emit(Line::Label(format!("L_MC_{i}")));
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::Label("L_MASK_G".into()));
    body.emit(Line::scalar(Alu::MovU32, "%r_c", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_MASK".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_cdone", [vreg_op("%r_c"), vreg_op("%r_cols")]));
    body.emit(Line::guarded("%p_cdone", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(eb as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    if spec.has_keep {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_koff", [vreg_op("%r_c")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_keep_row"), vreg_op("%rd_koff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_kv".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_keep", [vreg_op("%r_kv"), imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_key", [imm(0)]));
        body.emit(Line::guarded("%p_keep", true, Typed::Bra { target: "L_MKEY_RDY".into() }));
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
        body.emit(Line::Label("L_MKEY_RDY".into()));
    } else {
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    }
    rank_against_previous(&mut body);
    if spec.has_keep {
        body.emit(Line::scalar(Alu::AndPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_keep")]));
    }
    if spec.mask_output {
        body.emit(Line::scalar(Alu::SelpU32, "%r_mbyte", [imm(1), imm(0), vreg_op("%p_gt")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_koff", [vreg_op("%r_c")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_koff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_mbyte")], addr: ins::Addr::from("%rd_ptr") }));
    } else {
        body.emit(Line::scalar(Alu::SelpF32, "%f_out", [vreg_op("%f_v"), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_gt")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_off")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_out", spec.io_dtype);
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_MASK".into() }));

    super::primitives::emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_lane0", "%p_t0", "%p_kdone", "%p_has_prev", "%p_cdone", "%p_elig",
                "%p_gt", "%p_eq", "%p_lti", "%p_ok_nan", "%p_ok_sign", "%p_keep", "%p_cached",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base",
                "%r_wkey_base", "%r_widx_base", "%r_fr_base", "%r_k", "%r_prev_key", "%r_prev_idx",
                "%r_key", "%r_best_key", "%r_best", "%r_peer_key", "%r_peer", "%r_c", "%r_soff",
                "%r_saddr", "%r_cvt", "%r_ok_pos", "%r_ok_neg", "%r_kv", "%r_mbyte",
            ],
        ),
        PtxRegDecl::bank(PtxType::U32, "%r_ck", REG_CACHE),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_in", "%rd_keep", "%rd_out", "%rd_idx", "%rd_val", "%rd_smem", "%rd_row_el",
                "%rd_row_b", "%rd_in_row", "%rd_keep_row", "%rd_out_row", "%rd_off", "%rd_koff",
                "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::F32, &["%f_v", "%f_out", "%f_ok_c"]),
    ];
    if !spec.mask_output {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_c", REG_CACHE));
    }

    finalize_planned_row_kernel_turning(
        Emitter::TopKMask,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
        0,
    )
}

/// Emits `O(V)` 3-pass 11/11/10-bit SMEM radix-select Top-K + warp-ballot lowest-index tie cutoff
/// (4 streaming passes for ANY `K` from `1` to `V`, including `K = 2048` at `V = 131072`).
fn emit_top_k_mask_radix_ptx(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
    plan: RowLaunchPlan,
    planned: PlannedRowKernel,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let arch = spec.target_sm;
    let eb = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let hist_off = plan.reduce_scratch_bytes;
    let warp_off = hist_off + 8192;
    let state_off = warp_off + 128;
    let cand_off = state_off + 32;
    // Per-thread strictly disjoint SMEM candidate slots (`threads * slots_per_thread <= 2048` u32s = 8 KiB):
    // zero atomic contention and statically race-free for every warp-multiple `threads`.
    let slots_per_thread = (2048 / threads).max(1);

    let spec_key = format!(
        "rime_rows_topk_radix_k{top_k}_t{threads}_m{}_{}{}{}{}_{}",
        planned.min_cta_per_sm,
        spec.io_dtype.tag(),
        if spec.has_keep { "_keep" } else { "" },
        if spec.mask_output { "_u8" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_topk_radix_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let mut body = Vec::with_capacity(420);
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptr(&mut body, "%rd_in", "p_logits");
    if spec.has_keep {
        emit_load_global_ptr(&mut body, "%rd_keep", "p_keep");
    }
    emit_load_global_ptr(&mut body, "%rd_out", "p_masked");
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_cols".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cols".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_oob", [vreg_op("%r_cols"), imm(top_k as u64)]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane0", [vreg_op("%r_lane"), imm(0)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));

    scan_row_addresses(&mut body, spec);

    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_row".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_hist_base", [vreg_op("%r_smem_base"), imm(hist_off as u64)]));

    body.emit(Line::scalar(Alu::MovU32, "%r_prefix", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_rem_k", [imm(top_k as u64)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cidx", [imm(0)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_exact", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_smem_p2", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
    // Zero the 8 KiB disjoint SMEM candidate buffer once (2048 u32s = 512 v4 stores) so Pass 2's
    // constant-bound SMEM loop never reads uninitialized bytes on sparse rows.
    body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_ZCAND".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(512)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ZCANDE".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_tmp"), vreg_op("%r_tmp"), vreg_op("%r_tmp"), vreg_op("%r_tmp")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (cand_off) as i64 } }));
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_ZCAND".into() }));
    body.emit(Line::Label("L_ZCANDE".into()));

    // Check 4-element alignment for vectorized `keep`/`in`/`out` fast paths.
    let in_align_mask = eb * 4 - 1;
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_in_row")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(in_align_mask as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_vec4", [vreg_op("%r_tmp"), imm(0)]));
    if spec.has_keep {
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_keep_row")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(3)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_vec4", [vreg_op("%p_vec4"), vreg_op("%p_done")]));
    }
    body.emit(Line::scalar(Alu::AndB32, "%r_vcols", [vreg_op("%r_cols"), ins::Operand::Imm(ins::Imm::Hex(0xfffffffc))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_vcols", [vreg_op("%r_vcols"), imm(0), vreg_op("%p_vec4")]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_vquads", [vreg_op("%r_vcols"), imm(2)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_act_quads", [vreg_op("%r_vquads")]));

    let emit_load4_f32 = |body: &mut Vec<Line>, ptr: &str| {
        let dsts = ["%f_v0", "%f_v1", "%f_v2", "%f_v3"];
        if spec.io_dtype == ReductionIoDType::F32 {
            emit_v4_global_load_to_f32(body, &dsts, ptr, spec.io_dtype);
        } else {
            emit_v2_global_load_to_f32(body, &dsts, ptr, spec.io_dtype);
        }
    };
    let emit_store4_f32 = |body: &mut Vec<Line>, ptr: &str| {
        let srcs = ["%f_v0", "%f_v1", "%f_v2", "%f_v3"];
        if spec.io_dtype == ReductionIoDType::F32 {
            emit_v4_global_store_from_f32(body, ptr, &srcs, spec.io_dtype);
        } else {
            emit_v2_global_store_from_f32(body, ptr, &srcs, spec.io_dtype);
        }
    };

    let emit_save_cand = |body: &mut Vec<Line>, skip_lbl: &str| {
        body.emit(Line::guarded("%p_smem_p2", true, Typed::Bra { target: skip_lbl.into() }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_cidx"), imm(slots_per_thread.into())]));
        body.emit(Line::guarded("%p_done", true, Typed::AtomSharedAddU32 {
            dst: "%r_tmp".into(), addr: ("%r_smem_base", state_off + 20).into(), src: imm(1),
        }));
        body.emit(Line::scalar(Alu::MinU32, "%r_tmp", [vreg_op("%r_cidx"), imm((slots_per_thread - 1).into())]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_tid"), imm(slots_per_thread.into()), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
        body.emit(Line::guarded("%p_done", false, Typed::Store {
            space: ins::Space::Shared, ty: PtxTy::U32, addr: ("%r_saddr", cand_off).into(), src: vec![vreg_op("%r_key")],
        }));
        body.emit(Line::guarded("%p_done", false, Typed::Scalar {
            op: Alu::AddU32, dst: "%r_cidx".into(), srcs: vec![vreg_op("%r_cidx"), imm(1)],
        }));
        body.emit(Line::Label(skip_lbl.into()));
    };

    // Order-preserving u32 key of exact IEEE-754 `-inf` (`0xFF800000 -> 0x007FFFFF`).
    const NINF_KEY: u32 = 0x007F_FFFF;

    // Passes 0, 1, 2: 11-bit (bits 31..21), 11-bit (bits 20..10), 10-bit (bits 9..0).
    let passes: [(u32, u32, u32, u32); 3] = [
        (21, 2048, 0x7FF, 0x0000_0000),
        (10, 2048, 0x7FF, 0xFFE0_0000),
        (0, 1024, 0x3FF, 0xFFFF_FC00),
    ];
    for (p, (shift, nbins, bin_mask, prefix_mask)) in passes.into_iter().enumerate() {
        let per_lane = nbins / 32;
        let skip_prefix = if spec.has_keep { 0u32 } else { NINF_KEY & prefix_mask };
        let skip_bin_off = if spec.has_keep { 0u32 } else { ((NINF_KEY >> shift) & bin_mask) * 4 };
        // Zero histogram bins in SMEM (`v4.u32`); predicate store off when an earlier pass resolved `%p_exact`.
        body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
        body.emit(Line::Label(format!("L_Z{p}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm((nbins / 4) as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_ZE{p}") }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
        if p > 0 {
            body.emit(Line::guarded("%p_exact", true, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_tmp"), vreg_op("%r_tmp"), vreg_op("%r_tmp"), vreg_op("%r_tmp")], addr: ins::Addr::from("%r_saddr") }));
        } else {
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_tmp"), vreg_op("%r_tmp"), vreg_op("%r_tmp"), vreg_op("%r_tmp")], addr: ins::Addr::from("%r_saddr") }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_Z{p}") }));
        body.emit(Line::Label(format!("L_ZE{p}")));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        if p == 2 {
            // Fast path: when Pass 0's winning bin had <= 2048 candidates and no thread overflowed its
            // disjoint SMEM slice during Pass 1, build Pass 2's 1024-bin histogram purely from SMEM (0 HBM reads).
            body.emit(Line::scalar(Alu::NotPred, "%p_hit", [vreg_op("%p_exact")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_done", [vreg_op("%p_smem_p2"), vreg_op("%p_hit")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_cand_n", [vreg_op("%r_cidx"), imm(0), vreg_op("%p_done")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
            body.emit(Line::Label("L_SMEM_P2".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_j"), imm(slots_per_thread.into())]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_SMEM_P2E".into() }));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_match", [vreg_op("%r_j"), vreg_op("%r_cand_n")]));
            body.emit(Line::guarded("%p_match", true, Typed::Bra { target: "L_SMEM_P2N".into() }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_tid"), imm(slots_per_thread.into()), vreg_op("%r_j")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_key".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (cand_off) as i64 } }));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_key"), ins::Operand::Imm(ins::Imm::Hex(prefix_mask as u64))]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_match", [vreg_op("%r_tmp"), vreg_op("%r_prefix")]));
            body.emit(Line::guarded("%p_match", true, Typed::Bra { target: "L_SMEM_P2N".into() }));
            body.emit(Line::scalar(Alu::AndB32, "%r_bin", [vreg_op("%r_key"), ins::Operand::Imm(ins::Imm::Hex(bin_mask.into()))]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_bin"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::AtomSharedAddU32 { dst: "%r_tmp".into(), addr: "%r_saddr".into(), src: imm(1) }));
            body.emit(Line::Label("L_SMEM_P2N".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_SMEM_P2".into() }));
            body.emit(Line::Label("L_SMEM_P2E".into()));
        }

        // Track masked-out (`keep == 0`) or causal `-inf` elements in registers (`%r_zcnt`) and
        // record the last active quad (`%r_max_q` -> `%r_act_quads`) so Passes 1, 2, and 4 skip
        // trailing masked/causal upper-triangle HBM loads completely.
        body.emit(Line::scalar(Alu::MovU32, "%r_zcnt", [imm(0)]));
        if p == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_max_q", [imm(0)]));
            // Run-length coalesce adjacent identical Pass-0 exponent bins in `(%r_seg_hi, %r_cnt)`
            // before issuing SMEM atomics (reuses scan registers dead until `L_SC0`).
            body.emit(Line::scalar(Alu::MovU32, "%r_seg_hi", [imm(0)]));
            body.emit(Line::scalar(Alu::MovU32, "%r_cnt", [imm(0)]));
        } else {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_pzero", [vreg_op("%r_prefix"), ins::Operand::Imm(ins::Imm::Hex(skip_prefix as u64))]));
            body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_vquads"), vreg_op("%r_act_quads")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(2)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_done", [vreg_op("%p_t0"), vreg_op("%p_pzero")]));
            if p == 1 {
                body.emit(Line::scalar(Alu::NotPred, "%p_hit", [vreg_op("%p_exact")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_done", [vreg_op("%p_done"), vreg_op("%p_hit")]));
            } else {
                body.emit(Line::scalar(Alu::OrPred, "%p_hit", [vreg_op("%p_exact"), vreg_op("%p_smem_p2")]));
                body.emit(Line::scalar(Alu::NotPred, "%p_hit", [vreg_op("%p_hit")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_done", [vreg_op("%p_done"), vreg_op("%p_hit")]));
            }
            body.emit(Line::guarded("%p_done", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_zcnt"), vreg_op("%r_tmp")] }));
        }
        // Vectorized 4-element bulk histogram pass (quad indices prevent u32 wraparound at 2^32-512).
        body.emit(Line::scalar(Alu::MovU32, "%r_c", [vreg_op("%r_tid")]));
        body.emit(Line::Label(format!("L_H4_{p}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_c"), vreg_op("%r_vquads")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_H4E_{p}") }));
        if p == 1 {
            // Skip all HBM loads & atomics once Pass 0 already resolved the exact threshold.
            body.emit(Line::guarded("%p_exact", false, Typed::Bra { target: format!("L_H4N_{p}") }));
        } else if p == 2 {
            // Skip all HBM loads & atomics when exact OR already histogrammed from SMEM above.
            body.emit(Line::scalar(Alu::OrPred, "%p_done", [vreg_op("%p_exact"), vreg_op("%p_smem_p2")]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_H4N_{p}") }));
        }
        if p > 0 {
            // Skip HBM loads past the last active (`keep != 0` or non-`-inf`) quad found in Pass 0.
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_kzero", [vreg_op("%r_c"), vreg_op("%r_act_quads")]));
            body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: format!("L_H4N_{p}") }));
        }
        let emit_quad_skip_and_track = |body: &mut Vec<Line>| {
            if p == 0 {
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_zcnt"), imm(4)] }));
            } else {
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_tmp".into(), srcs: vec![vreg_op("%r_zcnt"), imm(4)] }));
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::SelpU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_tmp"), vreg_op("%r_zcnt"), vreg_op("%p_pzero")] }));
            }
            body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: format!("L_H4N_{p}") }));
            if p == 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_c"), imm(1)]));
                body.emit(Line::scalar(Alu::MaxU32, "%r_max_q", [vreg_op("%r_max_q"), vreg_op("%r_tmp")]));
            }
        };
        if spec.has_keep {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_keep_row"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_k4".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_k4"), imm(0)]));
            emit_quad_skip_and_track(&mut body);
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm((eb * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
        emit_load4_f32(&mut body, "%rd_ptr");
        if !spec.has_keep {
            // Fast-skip all-`-inf` causal quads with zero order-key math and zero SMEM atomics.
            body.emit(Line::scalar(Alu::MovB32, "%r_tmp", [vreg_op("%f_v0")]));
            body.emit(Line::scalar(Alu::XorB32, "%r_k4", [vreg_op("%r_tmp"), ins::Operand::Imm(ins::Imm::Hex(0xff800000))]));
            for v in ["%f_v1", "%f_v2", "%f_v3"] {
                body.emit(Line::scalar(Alu::MovB32, "%r_tmp", [vreg_op(v)]));
                body.emit(Line::scalar(Alu::XorB32, "%r_kv", [vreg_op("%r_tmp"), ins::Operand::Imm(ins::Imm::Hex(0xff800000))]));
                body.emit(Line::scalar(Alu::OrB32, "%r_k4", [vreg_op("%r_k4"), vreg_op("%r_kv")]));
            }
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_k4"), imm(0)]));
            emit_quad_skip_and_track(&mut body);
        }
        for q in 0..4u32 {
            if spec.has_keep {
                let mask = 0xffu32 << (q * 8);
                body.emit(Line::scalar(Alu::AndB32, "%r_kv", [vreg_op("%r_k4"), ins::Operand::Imm(ins::Imm::Hex(mask as u64))]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_kv"), imm(0)]));
            } else {
                body.emit(Line::scalar(Alu::MovB32, "%r_kv", [vreg_op(&format!("%f_v{q}"))]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_kv"), ins::Operand::Imm(ins::Imm::Hex(0xff800000))]));
            }
            if p == 0 {
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_zcnt"), imm(1)] }));
            } else {
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_tmp".into(), srcs: vec![vreg_op("%r_zcnt"), imm(1)] }));
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::SelpU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_tmp"), vreg_op("%r_zcnt"), vreg_op("%p_pzero")] }));
            }
            body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: format!("L_H4Q_{p}_{q}") }));
            emit_f32_order_key_u32(&mut body, "%r_key", &format!("%f_v{q}"));
            if p > 0 {
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_key"), ins::Operand::Imm(ins::Imm::Hex(prefix_mask as u64))]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_match", [vreg_op("%r_tmp"), vreg_op("%r_prefix")]));
                body.emit(Line::guarded("%p_match", true, Typed::Bra { target: format!("L_H4Q_{p}_{q}") }));
            }
            if p == 1 {
                emit_save_cand(&mut body, &format!("L_CS4_{q}"));
            }
            bin_index(&mut body, shift);
            if p > 0 {
                body.emit(Line::scalar(Alu::AndB32, "%r_bin", [vreg_op("%r_bin"), ins::Operand::Imm(ins::Imm::Hex(bin_mask.into()))]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_bin"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::AtomSharedAddU32 { dst: "%r_tmp".into(), addr: "%r_saddr".into(), src: imm(1) }));
            } else {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_hit", [vreg_op("%r_bin"), vreg_op("%r_seg_hi")]));
                body.emit(Line::guarded("%p_hit", false, Typed::Bra { target: format!("L_H4C_{q}") }));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_hit", [vreg_op("%r_cnt"), imm(0)]));
                body.emit(Line::guarded("%p_hit", false, Typed::Bra { target: format!("L_H4S_{q}") }));
                body.emit(Line::scalar(Alu::AndB32, "%r_soff", [vreg_op("%r_seg_hi"), ins::Operand::Imm(ins::Imm::Hex(bin_mask.into()))]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::AtomSharedAddU32 { dst: "%r_tmp".into(), addr: "%r_saddr".into(), src: vreg_op("%r_cnt") }));
                body.emit(Line::Label(format!("L_H4S_{q}")));
                body.emit(Line::scalar(Alu::MovU32, "%r_seg_hi", [vreg_op("%r_bin")]));
                body.emit(Line::scalar(Alu::MovU32, "%r_cnt", [imm(0)]));
                body.emit(Line::Label(format!("L_H4C_{q}")));
                body.emit(Line::scalar(Alu::AddU32, "%r_cnt", [vreg_op("%r_cnt"), imm(1)]));
            }
            body.emit(Line::Label(format!("L_H4Q_{p}_{q}")));
        }
        body.emit(Line::Label(format!("L_H4N_{p}")));
        body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_c"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_H4_{p}") }));
        body.emit(Line::Label(format!("L_H4E_{p}")));
        if p == 0 {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_hit", [vreg_op("%r_cnt"), imm(0)]));
            body.emit(Line::guarded("%p_hit", false, Typed::Bra { target: "L_H4F_0".into() }));
            body.emit(Line::scalar(Alu::AndB32, "%r_soff", [vreg_op("%r_seg_hi"), ins::Operand::Imm(ins::Imm::Hex(bin_mask.into()))]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_soff"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::AtomSharedAddU32 { dst: "%r_tmp".into(), addr: "%r_saddr".into(), src: vreg_op("%r_cnt") }));
            body.emit(Line::Label("L_H4F_0".into()));
        }

        // Scalar tail (or full row when unaligned) with deferred masked/causal-element count.
        // Uses tail-relative indices (`cols - vcols`) so `vcols + tid` never wraps at `cols >= 2^32 - threads`.
        body.emit(Line::scalar(Alu::SubU32, "%r_i", [vreg_op("%r_cols"), vreg_op("%r_vcols")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_j", [vreg_op("%r_tid")]));
        body.emit(Line::Label(format!("L_H{p}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_j"), vreg_op("%r_i")]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_HE{p}") }));
        if p == 1 {
            body.emit(Line::guarded("%p_exact", false, Typed::Bra { target: format!("L_HN{p}") }));
        } else if p == 2 {
            body.emit(Line::scalar(Alu::OrPred, "%p_done", [vreg_op("%p_exact"), vreg_op("%p_smem_p2")]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_HN{p}") }));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_vcols"), vreg_op("%r_j")]));
        if spec.has_keep {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_c")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_keep_row"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_kv".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_keep", [vreg_op("%r_kv"), imm(0)]));
            if p == 0 {
                body.emit(Line::guarded("%p_keep", true, Typed::Scalar { op: Alu::AddU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_zcnt"), imm(1)] }));
            } else {
                body.emit(Line::guarded("%p_keep", true, Typed::Scalar { op: Alu::AddU32, dst: "%r_tmp".into(), srcs: vec![vreg_op("%r_zcnt"), imm(1)] }));
                body.emit(Line::guarded("%p_keep", true, Typed::Scalar { op: Alu::SelpU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_tmp"), vreg_op("%r_zcnt"), vreg_op("%p_pzero")] }));
            }
            body.emit(Line::guarded("%p_keep", true, Typed::Bra { target: format!("L_HN{p}") }));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        if !spec.has_keep {
            body.emit(Line::scalar(Alu::MovB32, "%r_kv", [vreg_op("%f_v")]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_kv"), ins::Operand::Imm(ins::Imm::Hex(0xff800000))]));
            if p == 0 {
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_zcnt"), imm(1)] }));
            } else {
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_tmp".into(), srcs: vec![vreg_op("%r_zcnt"), imm(1)] }));
                body.emit(Line::guarded("%p_kzero", false, Typed::Scalar { op: Alu::SelpU32, dst: "%r_zcnt".into(), srcs: vec![vreg_op("%r_tmp"), vreg_op("%r_zcnt"), vreg_op("%p_pzero")] }));
            }
            body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: format!("L_HN{p}") }));
        }
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
        if p > 0 {
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_key"), ins::Operand::Imm(ins::Imm::Hex(prefix_mask as u64))]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_match", [vreg_op("%r_tmp"), vreg_op("%r_prefix")]));
            body.emit(Line::guarded("%p_match", true, Typed::Bra { target: format!("L_HN{p}") }));
        }
        if p == 1 {
            emit_save_cand(&mut body, "L_CSS");
        }
        bin_index(&mut body, shift);
        if p > 0 {
            body.emit(Line::scalar(Alu::AndB32, "%r_bin", [vreg_op("%r_bin"), ins::Operand::Imm(ins::Imm::Hex(bin_mask.into()))]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_bin"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::AtomSharedAddU32 { dst: "%r_tmp".into(), addr: "%r_saddr".into(), src: imm(1) }));
        body.emit(Line::Label(format!("L_HN{p}")));
        body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_i"), vreg_op("%r_j")]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_done", [vreg_op("%r_tmp"), imm(threads as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_HE{p}") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_H{p}") }));
        body.emit(Line::Label(format!("L_HE{p}")));
        for delta in [16u32, 8, 4, 2, 1] {
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%r_zcnt")]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, "%r_peer", [vreg_op("%b_shfl_out")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_zcnt", [vreg_op("%r_zcnt"), vreg_op("%r_peer")]));
        }
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_kzero", [vreg_op("%r_zcnt"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kzero", [vreg_op("%p_kzero"), vreg_op("%p_lane0")]));
        body.emit(Line::guarded("%p_kzero", false, Typed::AtomSharedAddU32 {
            dst: "%r_tmp".into(), addr: ("%r_hist_base", skip_bin_off).into(), src: vreg_op("%r_zcnt"),
        }));
        if p == 0 {
            for delta in [16u32, 8, 4, 2, 1] {
                body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%r_max_q")]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%r_peer", [vreg_op("%b_shfl_out")]));
                body.emit(Line::scalar(Alu::MaxU32, "%r_max_q", [vreg_op("%r_max_q"), vreg_op("%r_peer")]));
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::guarded("%p_lane0", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_max_q")], addr: ins::Addr::from("%r_saddr") }));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        if p == 0 {
            body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MQ_DONE".into() }));
            body.emit(Line::scalar(Alu::MovU32, "%r_max_q", [imm(0)]));
            for w in 0..warps {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmp".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (w * 4) as i64 } }));
                body.emit(Line::scalar(Alu::MaxU32, "%r_max_q", [vreg_op("%r_max_q"), vreg_op("%r_tmp")]));
            }
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_max_q")], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (warp_off + 4) as i64 } }));
            body.emit(Line::Label("L_MQ_DONE".into()));
        }

        // Warp 0 parallel descending suffix scan across 32 lanes (64 or 32 bins/lane);
        // `.pragma "nounroll"` prevents `sm_90a+` ptxas from hoisting 64 LDS loads into registers,
        // and `j ^ lane` permutes each 32/64-bin segment across 32 distinct SMEM banks (0 conflicts).
        body.emit(Line::guarded("%p_w0", true, Typed::Bra { target: format!("L_S{p}_DONE") }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_seg_hi", [vreg_op("%r_lane"), imm(per_lane as u64)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_seg_hi", [imm((nbins - 1) as u64), vreg_op("%r_seg_hi")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_cnt", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
        body.emit(Line::Label(format!("L_SC{p}")));
        body.emit(Line::instruction(Typed::NoUnroll));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_j"), imm(per_lane as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_SCE{p}") }));
        body.emit(Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_j"), vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_b", [vreg_op("%r_seg_hi"), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_b"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
        if p > 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_hv", [imm(0)]));
            body.emit(Line::guarded("%p_exact", true, Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_hv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_cnt", [vreg_op("%r_cnt"), vreg_op("%r_hv")]));
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_hv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_cnt", [vreg_op("%r_cnt"), vreg_op("%r_hv")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_SC{p}") }));
        body.emit(Line::Label(format!("L_SCE{p}")));

        // Warp inclusive prefix sum of `%r_cnt` via `shfl.sync.up.b32`.
        emit_warp_inclusive_scan_u32(&mut body, "%r_cnt", "%r_incl", 32, "%p_up");
        body.emit(Line::scalar(Alu::SubU32, "%r_excl", [vreg_op("%r_incl"), vreg_op("%r_cnt")]));
        // Unique winning lane satisfies `excl < rem_k && rem_k <= incl` (suppressed when already exact).
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lo", [vreg_op("%r_excl"), vreg_op("%r_rem_k")]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_hi", [vreg_op("%r_rem_k"), vreg_op("%r_incl")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_win", [vreg_op("%p_lo"), vreg_op("%p_hi")]));
        if p > 0 {
            body.emit(Line::scalar(Alu::NotPred, "%p_hit", [vreg_op("%p_exact")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_win", [vreg_op("%p_win"), vreg_op("%p_hit")]));
        }
        // Warp-parallel refinement across all 32 lanes of warp 0 (zero serial loop, zero dynamic
        // shuffle index): recover unique winning lane via `vote.sync.ballot` + `clz.b32`, broadcast
        // winning `excl` via 5-step static `shfl.sync.bfly.b32` OR-reduce, compute exact descending
        // bin indices via `(win_lane ^ 31, lane ^ 31)` bit-packing (proving 8B alignment and
        // `[0..nbins)` SMEM bounds), load 2 bins/lane via `ld.shared.v2.u32` (Passes 0/1) or
        // 1 bin/lane (Pass 2), and select the exact cutoff bin in one warp scan.
        body.emit(Line::instruction(Typed::VoteBallot { dst: "%b_shfl_in".into(), pred: "%p_win".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%r_tmp", [vreg_op("%b_shfl_in")]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_hit", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::ClzB32, "%r_tmp", [vreg_op("%b_shfl_in")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_win_lane", [imm(31), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_win_lane", [vreg_op("%r_win_lane"), imm(31)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_excl", [vreg_op("%r_excl"), imm(0), vreg_op("%p_win")]));
        for delta in [16u32, 8, 4, 2, 1] {
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%r_excl")]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, "%r_peer", [vreg_op("%b_shfl_out")]));
            body.emit(Line::scalar(Alu::OrB32, "%r_excl", [vreg_op("%r_excl"), vreg_op("%r_peer")]));
        }
        body.emit(Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_win_lane"), imm(31)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(5)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_b", [vreg_op("%r_lane"), imm(31)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_b")]));
        if per_lane == 64 {
            body.emit(Line::scalar(Alu::ShlB32, "%r_b", [vreg_op("%r_tmp"), imm(1)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_tmp"), imm(3)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_hv_lo".into(), "%r_hv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_cnt", [vreg_op("%r_hv"), vreg_op("%r_hv_lo")]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_b", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_b"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_hist_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_hv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MovU32, "%r_cnt", [vreg_op("%r_hv")]));
        }
        emit_warp_inclusive_scan_u32(&mut body, "%r_cnt", "%r_incl", 32, "%p_up");
        body.emit(Line::scalar(Alu::SubU32, "%r_acc", [vreg_op("%r_incl"), vreg_op("%r_cnt")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_acc", [vreg_op("%r_acc"), vreg_op("%r_excl")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_next_acc", [vreg_op("%r_acc"), vreg_op("%r_cnt")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_lo", [vreg_op("%r_acc"), vreg_op("%r_rem_k")]));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_hi", [vreg_op("%r_rem_k"), vreg_op("%r_next_acc")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_win", [vreg_op("%p_lo"), vreg_op("%p_hi")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_win", [vreg_op("%p_win"), vreg_op("%p_hit")]));
        body.emit(Line::guarded("%p_win", true, Typed::Bra { target: format!("L_S{p}_DONE") }));
        if per_lane == 64 {
            // Descending pair `(b_hi = %r_b + 1, b_lo = %r_b)`: pick `b_hi` iff `acc + hv_hi >= rem_k`.
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_acc"), vreg_op("%r_hv")]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_hi", [vreg_op("%r_tmp"), vreg_op("%r_rem_k")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_win_lane", [vreg_op("%r_b"), imm(1)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_b", [vreg_op("%r_win_lane"), vreg_op("%r_b"), vreg_op("%p_hi")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_acc", [vreg_op("%r_acc"), vreg_op("%r_tmp"), vreg_op("%p_hi")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_hv", [vreg_op("%r_hv"), vreg_op("%r_hv_lo"), vreg_op("%p_hi")]));
        }
        body.emit(Line::scalar(Alu::SubU32, "%r_new_rem", [vreg_op("%r_rem_k"), vreg_op("%r_acc")]));
        if shift > 0 {
            body.emit(Line::scalar(Alu::ShlB32, "%r_b", [vreg_op("%r_b"), imm(shift as u64)]));
        }
        body.emit(Line::scalar(Alu::OrB32, "%r_new_pre", [vreg_op("%r_prefix"), vreg_op("%r_b")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_new_pre")], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off) as i64 } }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_new_rem")], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off + 4) as i64 } }));
        // Exact bin boundary (`hv == new_rem`, including unique pivot `hv == 1` on any pass 0..=2):
        // later radix passes skip all HBM loads, SMEM atomics, and candidate saves.
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_hit", [vreg_op("%r_hv"), vreg_op("%r_new_rem")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm(1), imm(0), vreg_op("%p_hit")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_tmp")], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (warp_off) as i64 } }));
        if p == 0 {
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_hv")], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off + 16) as i64 } }));
            body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [imm(0)]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_tmp")], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off + 20) as i64 } }));
        }
        body.emit(Line::Label(format!("L_S{p}_DONE")));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_prefix".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off) as i64 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_rem_k".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off + 4) as i64 } }));
        if p == 0 {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_act_quads".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (warp_off + 4) as i64 } }));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmp".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (warp_off) as i64 } }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::OrPred, "%p_exact", [vreg_op("%p_exact"), vreg_op("%p_done")]));
        if p == 0 {
            // Enable SMEM candidate Pass-2 whenever Pass-0's winning bin has <= 2048 elements and
            // excludes the deferred-count bin (`0` for `has_keep`, `0x00600000` for `-inf`).
            let skip_p1_prefix = if spec.has_keep { 0u32 } else { NINF_KEY & 0xFFE0_0000 };
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_cand_n".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off + 16) as i64 } }));
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_smem_p2", [vreg_op("%r_cand_n"), imm(2048)]));
            body.emit(Line::scalar(Alu::NotPred, "%p_done", [vreg_op("%p_exact")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_smem_p2", [vreg_op("%p_smem_p2"), vreg_op("%p_done")]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_prefix"), ins::Operand::Imm(ins::Imm::Hex(skip_p1_prefix as u64))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_smem_p2", [vreg_op("%p_smem_p2"), vreg_op("%p_done")]));
        }
        if p == 1 {
            // Disable SMEM Pass-2 cleanly (CTA-uniform) if any thread overflowed its disjoint SMEM slice.
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmp".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (state_off + 20) as i64 } }));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_tmp"), imm(0)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_smem_p2", [vreg_op("%p_smem_p2"), vreg_op("%p_done")]));
        }
    }

    // Pass 4: Unified 4-element contiguous CTA output with exact lowest-index tie-breaking
    // (`L_P4V`), parallel warp-0 tie-count prefix scan, and active-quad HBM load skipping.
    let half_bytes = warps * 4;
    let out_align_mask = if spec.mask_output { 3 } else { eb * 4 - 1 };
    body.emit(Line::scalar(Alu::ShrU32, "%r_fquads", [vreg_op("%r_cols"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_cols"), imm(3)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_tmp"), imm(0)]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm(1), imm(0), vreg_op("%p_done")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_quads", [vreg_op("%r_fquads"), vreg_op("%r_tmp")]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_out_row")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(out_align_mask as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_p4vec", [vreg_op("%r_tmp"), imm(0)]));
    if !spec.has_keep {
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_pzero", [vreg_op("%r_prefix"), ins::Operand::Imm(ins::Imm::Hex(NINF_KEY as u64))]));
    }

    body.emit(Line::scalar(Alu::MovU32, "%r_run_ties", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cbase", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_flip", [imm(0)]));
    body.emit(Line::Label("L_P4V".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_cbase"), vreg_op("%r_quads")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_quads"), vreg_op("%r_cbase")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), vreg_op("%r_tmp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op("%r_cbase"), vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_fast", [vreg_op("%r_c"), vreg_op("%r_vquads")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tcnt", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_amask", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tmask", [imm(0)]));
    if !spec.mask_output {
        for q in 0..4u32 {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_v{q}"), [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
        }
    }
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_P4V_SCAN".into() }));
    body.emit(Line::guarded("%p_fast", true, Typed::Bra { target: "L_P4V_SCALAR".into() }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kzero", [vreg_op("%r_c"), vreg_op("%r_act_quads")]));
    if !spec.has_keep {
        body.emit(Line::scalar(Alu::AndPred, "%p_kzero", [vreg_op("%p_kzero"), vreg_op("%p_pzero")]));
    }
    body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: "L_P4V_SCAN".into() }));
    if spec.has_keep {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_koff", [vreg_op("%r_c"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_keep_row"), vreg_op("%rd_koff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_k4".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_k4"), imm(0)]));
        body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: "L_P4V_SCAN".into() }));
    }
    let emit_classify = |body: &mut Vec<Line>, val_reg: &str, q: u32| {
        emit_f32_order_key_u32(body, "%r_key", val_reg);
        body.emit(Line::scalar(Alu::SetpGtU32, "%p_above", [vreg_op("%r_key"), vreg_op("%r_prefix")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_tie", [vreg_op("%r_key"), vreg_op("%r_prefix")]));
        body.emit(Line::guarded("%p_above", false, Typed::Scalar { op: Alu::OrB32, dst: "%r_amask".into(), srcs: vec![vreg_op("%r_amask"), imm((1u32 << q) as u64)] }));
        body.emit(Line::guarded("%p_tie", false, Typed::Scalar { op: Alu::OrB32, dst: "%r_tmask".into(), srcs: vec![vreg_op("%r_tmask"), imm((1u32 << q) as u64)] }));
        body.emit(Line::guarded("%p_tie", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_tcnt".into(), srcs: vec![vreg_op("%r_tcnt"), imm(1)] }));
    };
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm((eb * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
    emit_load4_f32(&mut body, "%rd_ptr");
    for q in 0..4u32 {
        if spec.has_keep {
            let mask = 0xffu32 << (q * 8);
            body.emit(Line::scalar(Alu::AndB32, "%r_kv", [vreg_op("%r_k4"), ins::Operand::Imm(ins::Imm::Hex(mask as u64))]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_kv"), imm(0)]));
            body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: format!("L_P4VQ_{q}") }));
        }
        emit_classify(&mut body, &format!("%f_v{q}"), q);
        body.emit(Line::Label(format!("L_P4VQ_{q}")));
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_P4V_SCAN".into() }));
    body.emit(Line::Label("L_P4V_SCALAR".into()));
    body.emit(Line::scalar(Alu::ShlB32, "%r_b", [vreg_op("%r_c"), imm(2)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_j", [vreg_op("%r_cols"), vreg_op("%r_b")]));
    for q in 0..4u32 {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_done", [vreg_op("%r_j"), imm(q as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_P4V_SCAN".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_b"), imm(q as u64)]));
        if spec.has_keep {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_koff", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_keep_row"), vreg_op("%rd_koff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_kv".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_kzero", [vreg_op("%r_kv"), imm(0)]));
            body.emit(Line::guarded("%p_kzero", false, Typed::Bra { target: format!("L_P4VS_{q}") }));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), imm(eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_row"), vreg_op("%rd_off")]));
        let vreg = format!("%f_v{q}");
        emit_scalar_load_to_f32(&mut body, &vreg, "%rd_ptr", spec.io_dtype);
        emit_classify(&mut body, &vreg, q);
        body.emit(Line::Label(format!("L_P4VS_{q}")));
    }
    body.emit(Line::Label("L_P4V_SCAN".into()));
    emit_warp_inclusive_scan_u32(&mut body, "%r_tcnt", "%r_incl", 32, "%p_up");
    body.emit(Line::scalar(Alu::SubU32, "%r_lrank", [vreg_op("%r_incl"), vreg_op("%r_tcnt")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_lane31", [vreg_op("%r_lane"), imm(31)]));
    body.emit(Line::guarded("%p_lane31", true, Typed::Bra { target: "L_P4V_WST".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_flip"), imm(half_bytes as u64), vreg_op("%r_soff")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_incl")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::Label("L_P4V_WST".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    // Parallel warp-0 exclusive prefix scan over `warps` (<= 32) per-warp tie counts.
    body.emit(Line::guarded("%p_w0", true, Typed::Bra { target: "L_P4V_WSC".into() }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_up", [vreg_op("%r_lane"), imm(warps as u64)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_hv", [imm(0)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_flip"), imm(half_bytes as u64), vreg_op("%r_soff")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
    body.emit(Line::guarded("%p_up", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_hv".into()], addr: ins::Addr::from("%r_saddr") }));
    emit_warp_inclusive_scan_u32(&mut body, "%r_hv", "%r_incl", warps, "%p_lo");
    body.emit(Line::scalar(Alu::SubU32, "%r_excl", [vreg_op("%r_incl"), vreg_op("%r_hv")]));
    body.emit(Line::guarded("%p_up", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_excl")], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_lo", [vreg_op("%r_lane"), imm((warps - 1) as u64)]));
    body.emit(Line::guarded("%p_lo", true, Typed::Bra { target: "L_P4V_WSC".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_flip"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_tmp")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_incl")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (state_off + 8) as i64 } }));
    body.emit(Line::Label("L_P4V_WSC".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_flip"), imm(half_bytes as u64), vreg_op("%r_soff")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_wpre".into()], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_flip"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_tmp")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_cties".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (state_off + 8) as i64 } }));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_P4V_NEXT".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_trank", [vreg_op("%r_run_ties"), vreg_op("%r_wpre")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_trank", [vreg_op("%r_trank"), vreg_op("%r_lrank")]));
    if spec.mask_output {
        body.emit(Line::scalar(Alu::MovU32, "%r_mbyte", [imm(0)]));
    }
    for q in 0..4u32 {
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_amask"), imm((1u32 << q) as u64)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_above", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmask"), imm((1u32 << q) as u64)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_tie", [vreg_op("%r_tmp"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_tok", [vreg_op("%r_trank"), vreg_op("%r_rem_k")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_twin", [vreg_op("%p_tie"), vreg_op("%p_tok")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_sel", [vreg_op("%p_above"), vreg_op("%p_twin")]));
        if spec.mask_output {
            body.emit(Line::guarded("%p_sel", false, Typed::Scalar {
                op: Alu::OrB32, dst: "%r_mbyte".into(), srcs: vec![vreg_op("%r_mbyte"), ins::Operand::Imm(ins::Imm::Hex(1 << (q * 8)))],
            }));
        } else {
            body.emit(Line::scalar(Alu::SelpF32, &format!("%f_v{q}"), [vreg_op(&format!("%f_v{q}")), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_sel")]));
        }
        body.emit(Line::guarded("%p_tie", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_trank".into(), srcs: vec![vreg_op("%r_trank"), imm(1)] }));
    }
    body.emit(Line::Label("L_P4V_STORE".into()));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_c"), vreg_op("%r_fquads")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_done", [vreg_op("%p_done"), vreg_op("%p_p4vec")]));
    body.emit(Line::guarded("%p_done", true, Typed::Bra { target: "L_P4V_STSCALAR".into() }));
    if spec.mask_output {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_koff", [vreg_op("%r_c"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_koff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op("%r_mbyte")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::instruction(Typed::Bra { target: "L_P4V_NEXT".into() }));
    } else {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm((eb * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_off")]));
        emit_store4_f32(&mut body, "%rd_ptr");
        body.emit(Line::instruction(Typed::Bra { target: "L_P4V_NEXT".into() }));
    }
    body.emit(Line::Label("L_P4V_STSCALAR".into()));
    body.emit(Line::scalar(Alu::ShlB32, "%r_b", [vreg_op("%r_c"), imm(2)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_j", [vreg_op("%r_cols"), vreg_op("%r_b")]));
    for q in 0..4u32 {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_done", [vreg_op("%r_j"), imm(q as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_P4V_NEXT".into() }));
        if spec.mask_output {
            if q == 0 {
                body.emit(Line::scalar(Alu::AndB32, "%r_kv", [vreg_op("%r_mbyte"), ins::Operand::Imm(ins::Imm::Hex(0xff))]));
            } else {
                body.emit(Line::scalar(Alu::ShrU32, "%r_kv", [vreg_op("%r_mbyte"), imm((q * 8) as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_kv", [vreg_op("%r_kv"), ins::Operand::Imm(ins::Imm::Hex(0xff))]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_b"), imm(q as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_koff", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_koff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_kv")], addr: ins::Addr::from("%rd_ptr") }));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_b"), imm(q as u64)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), imm(eb as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_row"), vreg_op("%rd_off")]));
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", &format!("%f_v{q}"), spec.io_dtype);
        }
    }
    body.emit(Line::Label("L_P4V_NEXT".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_run_ties", [vreg_op("%r_run_ties"), vreg_op("%r_cties")]));
    body.emit(Line::scalar(Alu::XorB32, "%r_flip", [vreg_op("%r_flip"), imm(1)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_cbase", [vreg_op("%r_cbase"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_P4V".into() }));

    super::primitives::emit_row_exit(&mut body, spec.uses_pdl);

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_w0", "%p_lane0", "%p_lane31", "%p_t0", "%p_done", "%p_keep",
                "%p_match", "%p_up", "%p_lo", "%p_hi", "%p_win", "%p_hit", "%p_in", "%p_above",
                "%p_tie", "%p_tok", "%p_twin", "%p_sel", "%p_ok_nan", "%p_ok_sign", "%p_vec4",
                "%p_p4vec", "%p_fast", "%p_kzero", "%p_pzero", "%p_exact", "%p_smem_p2",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_cvt"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_vcols", "%r_vquads", "%r_fquads", "%r_quads", "%r_row",
                "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_hist_base",
                "%r_prefix", "%r_rem_k", "%r_i", "%r_c",
                "%r_soff", "%r_saddr", "%r_kv", "%r_k4", "%r_zcnt", "%r_key", "%r_tmp", "%r_bin",
                "%r_seg_hi", "%r_cnt", "%r_j", "%r_b", "%r_hv", "%r_hv_lo", "%r_win_lane",
                "%r_incl", "%r_peer", "%r_excl",
                "%r_acc", "%r_next_acc", "%r_new_rem", "%r_new_pre", "%r_run_ties", "%r_cbase",
                "%r_lrank", "%r_wpre", "%r_cties", "%r_trank", "%r_mbyte", "%r_cvt", "%r_ok_pos",
                "%r_ok_neg", "%r_tcnt", "%r_amask", "%r_tmask", "%r_flip", "%r_max_q",
                "%r_act_quads", "%r_cidx", "%r_cand_n",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_in", "%rd_keep", "%rd_out", "%rd_smem", "%rd_row_el", "%rd_row_b",
                "%rd_in_row", "%rd_keep_row", "%rd_out_row", "%rd_off", "%rd_koff", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::F32, &["%f_v", "%f_v0", "%f_v1", "%f_v2", "%f_v3", "%f_ok_c"]),
    ];

    finalize_planned_row_kernel_turning(
        Emitter::TopKMask,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
        0,
    )
}

/// Emits associative combine `(dst_a, dst_b) = (lhs_a, lhs_b) ∘ (rhs_a, rhs_b)` for `PrefixScanOp`.
/// Element type of a 32-bit `rime.chunked_prefix_scan` kernel (all 4-byte scalars sharing
/// identical 1024-element tile geometry and Lean-certified `RowLaunchPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScanDType {
    #[default]
    F32,
    S32,
    U32,
}

impl ScanDType {
    pub const fn buffer_dtype(self) -> BufferDType {
        match self {
            Self::F32 => BufferDType::F32,
            Self::S32 => BufferDType::S32,
            Self::U32 => BufferDType::U32,
        }
    }

    pub const fn is_int(self) -> bool {
        matches!(self, Self::S32 | Self::U32)
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32 => "",
            Self::S32 => "_s32",
            Self::U32 => "_u32",
        }
    }
}

/// Optional scalar extrema extension (`Max`/`Min`) paired with `PrefixScanOp::Add`'s 1-scalar
/// SMEM plan so `rows/plan.rs` Lean proofs stay untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ScanExtOp {
    #[default]
    Spec,
    Max,
    Min,
}

/// Combined element type and optional extrema op for `rime.chunked_prefix_scan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ScanMode {
    pub dtype: ScanDType,
    pub ext: ScanExtOp,
}

impl ScanMode {
    pub const fn is_default(self) -> bool {
        matches!((self.dtype, self.ext), (ScanDType::F32, ScanExtOp::Spec))
    }

    pub const fn encode_byte(self) -> Option<u8> {
        match (self.dtype, self.ext) {
            (ScanDType::F32, ScanExtOp::Spec) => None,
            (ScanDType::F32, ScanExtOp::Max) => Some(1),
            (ScanDType::F32, ScanExtOp::Min) => Some(2),
            (ScanDType::S32, ScanExtOp::Spec) => Some(3),
            (ScanDType::S32, ScanExtOp::Max) => Some(4),
            (ScanDType::S32, ScanExtOp::Min) => Some(5),
            (ScanDType::U32, ScanExtOp::Spec) => Some(6),
            (ScanDType::U32, ScanExtOp::Max) => Some(7),
            (ScanDType::U32, ScanExtOp::Min) => Some(8),
        }
    }

    pub const fn decode_byte(byte: u8) -> Option<Self> {
        Some(match byte {
            1 => Self { dtype: ScanDType::F32, ext: ScanExtOp::Max },
            2 => Self { dtype: ScanDType::F32, ext: ScanExtOp::Min },
            3 => Self { dtype: ScanDType::S32, ext: ScanExtOp::Spec },
            4 => Self { dtype: ScanDType::S32, ext: ScanExtOp::Max },
            5 => Self { dtype: ScanDType::S32, ext: ScanExtOp::Min },
            6 => Self { dtype: ScanDType::U32, ext: ScanExtOp::Spec },
            7 => Self { dtype: ScanDType::U32, ext: ScanExtOp::Max },
            8 => Self { dtype: ScanDType::U32, ext: ScanExtOp::Min },
            _ => return None,
        })
    }

    pub const fn op_tag(self, op: PrefixScanOp) -> &'static str {
        match self.ext {
            ScanExtOp::Spec => op.tag(),
            ScanExtOp::Max => "max",
            ScanExtOp::Min => "min",
        }
    }
}

/// Validates that `(op, mode, terms)` is a supported 32-bit scan configuration.
pub const fn validate_scan_mode(
    op: PrefixScanOp,
    mode: ScanMode,
    terms: ScanTerms,
) -> Result<(), RowSpecError> {
    if !matches!(mode.ext, ScanExtOp::Spec) && !matches!(op, PrefixScanOp::Add) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if mode.dtype.is_int() && !matches!(op, PrefixScanOp::Add | PrefixScanOp::Mul) {
        return Err(RowSpecError::InvalidChainConfig);
    }
    if !mode.is_default() && terms.has_terms() {
        return Err(RowSpecError::InvalidChainConfig);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ScanPtx {
    reg_ty: PtxType,
    pfx: &'static str,
    mov: Alu,
    selp: Alu,
    identity: ins::Imm,
    fold: ScanFold,
}

#[derive(Clone, Copy)]
enum ScanFold {
    Binary(Alu),
    LogSumExp,
    Affine,
}

impl ScanPtx {
    fn of(op: PrefixScanOp, mode: ScanMode) -> Result<Self, RowSpecError> {
        use ScanDType::{F32, S32, U32};
        use ScanExtOp::{Max, Min, Spec};
        use ScanFold::Binary;
        use ins::Imm::{Dec, Hex};
        let float = |f: f32| ins::Imm::F32(f.to_bits());
        let (identity, fold) = match (mode.dtype, mode.ext, op) {
            (F32, Spec, PrefixScanOp::Add) => (float(0.0), Binary(Alu::AddF32)),
            (F32, Spec, PrefixScanOp::Mul) => (float(1.0), Binary(Alu::MulF32)),
            (F32, Spec, PrefixScanOp::LogSumExp) => (float(f32::NEG_INFINITY), ScanFold::LogSumExp),
            (F32, Spec, PrefixScanOp::Affine) => (float(0.0), ScanFold::Affine),
            (F32, Max, _) => (float(f32::NEG_INFINITY), Binary(Alu::MaxNanF32)),
            (F32, Min, _) => (float(f32::INFINITY), Binary(Alu::MinNanF32)),
            (S32 | U32, Spec, PrefixScanOp::Add) => (Dec(0), Binary(Alu::AddU32)),
            (S32 | U32, Spec, PrefixScanOp::Mul) => (Dec(1), Binary(Alu::MulLoU32)),
            (S32, Max, _) => (Hex(0x80000000), Binary(Alu::MaxS32)),
            (S32, Min, _) => (Hex(0x7fffffff), Binary(Alu::MinS32)),
            (U32, Max, _) => (Dec(0), Binary(Alu::MaxU32)),
            (U32, Min, _) => (Hex(0xffffffff), Binary(Alu::MinU32)),
            _ => return Err(RowSpecError::InvalidChainConfig),
        };
        let (reg_ty, pfx, mov, selp) = if mode.dtype.is_int() {
            (PtxTy::B32, "%v", Alu::MovB32, Alu::SelpB32)
        } else {
            (PtxTy::F32, "%f", Alu::MovF32, Alu::SelpF32)
        };
        Ok(Self { reg_ty, pfx, mov, selp, identity, fold })
    }

    fn load(self, space: ins::Space, addr: impl Into<ins::Addr>, dst: impl IntoIterator<Item = String>) -> Typed {
        Typed::Load { space, ty: self.reg_ty, addr: addr.into(), dst: dst.into_iter().map(Into::into).collect() }
    }

    fn store(self, space: ins::Space, addr: impl Into<ins::Addr>, src: impl IntoIterator<Item = String>) -> Typed {
        Typed::Store {
            space, ty: self.reg_ty, addr: addr.into(),
            src: src.into_iter().map(|r| ins::Operand::Reg(r.into())).collect(),
        }
    }
}

fn emit_scan_combine(
    body: &mut Vec<Line>, mode: ScanFold,
    (lhs_a, lhs_b): (&str, &str), (rhs_a, rhs_b): (&str, &str), (dst_a, dst_b): (&str, &str),
) {
    match mode {
        ScanFold::Binary(op) => body.emit(Line::scalar(op, dst_b, [vreg_op(lhs_b), vreg_op(rhs_b)])),
        ScanFold::LogSumExp => {
            body.emit(Line::scalar(Alu::MaxF32, "%f_mx", [vreg_op(lhs_b), vreg_op(rhs_b)]));
            body.emit(Line::scalar(Alu::MinF32, "%f_mn", [vreg_op(lhs_b), vreg_op(rhs_b)]));
            body.emit(Line::scalar(Alu::SetpEqF32, "%p_ninf", [vreg_op("%f_mn"), ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
            body.emit(Line::scalar(Alu::SubF32, "%f_df", [vreg_op("%f_mn"), vreg_op("%f_mx")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_df", [vreg_op("%f_df"), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))]));
            body.emit(Line::scalar(Alu::Ex2F32, "%f_df", [vreg_op("%f_df")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_df", [vreg_op("%f_df"), ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
            body.emit(Line::scalar(Alu::Lg2F32, "%f_df", [vreg_op("%f_df")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_df", [vreg_op("%f_df"), ins::Operand::Imm(ins::Imm::F32(0x3f317218))]));
            body.emit(Line::scalar(Alu::AddF32, "%f_df", [vreg_op("%f_mx"), vreg_op("%f_df")]));
            body.emit(Line::scalar(Alu::SelpF32, dst_b, [vreg_op("%f_mx"), vreg_op("%f_df"), vreg_op("%p_ninf")]));
        }
        ScanFold::Affine => {
            // `(lhs_a, lhs_b) ∘ (rhs_a, rhs_b) = (lhs_a * rhs_a, rhs_a * lhs_b + rhs_b)`
            body.emit(Line::scalar(Alu::FmaF32, "%f_nb", [vreg_op(rhs_a), vreg_op(lhs_b), vreg_op(rhs_b)]));
            body.emit(Line::scalar(Alu::MulF32, dst_a, [vreg_op(lhs_a), vreg_op(rhs_a)]));
            body.emit(Line::scalar(Alu::MovF32, dst_b, [vreg_op("%f_nb")]));
        }
    }
}

/// Emits high-occupancy hierarchical chunked prefix scan (`tile = threads * 4`, 2-level warp
/// Hillis-Steele `shfl.sync.up.b32` + cross-warp SMEM prefix + optional `chunk_totals` & `carry_in`).
///
/// Grid: `(batch_rows, ceil(seq_len / (threads * 4)), 1)` — places `rows` on CUDA's `2^31 - 1`
/// X-axis so large row counts (`>= 65,536`) never overflow `grid.y <= 65,535`.
/// For scalar ops (`Add`, `Mul`, `LogSumExp`), operates on `F32[rows, seq_len]`.
/// For `PrefixScanOp::Affine`, operates on `(p_a[rows, seq_len], p_b[rows, seq_len])` ->
/// `(p_out_a[rows, seq_len], p_out_b[rows, seq_len])` solving `h_t = a_t * h_{t-1} + b_t` in parallel!
pub fn emit_chunked_prefix_scan_ptx(
    spec: ChunkedPrefixScanSpec,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_chunked_prefix_scan_ptx_with_facts(spec, facts)
}

/// Widest aligned FP32 vector load/store width (`4`, `2`, or `1`) whose token stride
/// `channels * 4` bytes stays naturally aligned on every token row.
pub const fn channel_vec_lanes(channels: u64) -> u8 {
    if channels.is_multiple_of(4) {
        4
    } else if channels.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Form a channel scan's additive term as (b + addend) * scale, and its aligned per-thread
/// channel width (`4` for `v4.f32`, `2` for `v2.f32`, `1` for scalar `f32`).
/// A token mask zeroes that input in the forward direction and projects
/// the output in the reverse direction, leaving the carried sum intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanTerms {
    scale_bits: u32,
    pub addend: bool,
    pub masked: bool,
    vec_lanes: u8,
}

impl ScanTerms {
    /// Preserve the f32 bits across the plan and the emitted instruction.
    /// Defaults to scalar (`vec_lanes = 1`) so shape-agnostic callers accept any channel count;
    /// use [`Self::for_channels`] or [`Self::with_vec_lanes`] when channels are known aligned.
    pub fn new(scale: f32, addend: bool, masked: bool) -> Result<Self, &'static str> {
        if !scale.is_finite() {
            return Err("a scan scale must be finite");
        }
        Ok(Self { scale_bits: scale.to_bits(), addend, masked, vec_lanes: 1 })
    }

    pub const fn with_vec_lanes(self, vec_lanes: u8) -> Result<Self, &'static str> {
        match vec_lanes {
            1 | 2 | 4 => Ok(Self { vec_lanes, ..self }),
            _ => Err("channel scan vector width must be 1, 2, or 4"),
        }
    }

    pub const fn for_channels(self, channels: u64) -> Self {
        Self { vec_lanes: channel_vec_lanes(channels), ..self }
    }

    pub const fn scale_bits(self) -> u32 {
        self.scale_bits
    }

    pub const fn vec_lanes(self) -> u8 {
        self.vec_lanes
    }

    pub const fn has_terms(self) -> bool {
        self.scale_bits != 1.0f32.to_bits() || self.addend || self.masked
    }
}

impl Default for ScanTerms {
    fn default() -> Self {
        Self { scale_bits: 1.0f32.to_bits(), addend: false, masked: false, vec_lanes: 1 }
    }
}

/// Elements processed per thread in one `rime.chunked_prefix_scan` tile (`tile_elems = threads * 4`).
pub const SCAN_ITEMS_PER_THREAD: u32 = 4;

fn plan_chunked_prefix_scan_inner(
    spec: ChunkedPrefixScanSpec,
    mode: ScanMode,
    facts: NvidiaTargetFacts,
    channels: Option<ScanTerms>,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let channels_last = channels.is_some();
    let terms = channels.unwrap_or_default();
    validate_scan_mode(spec.op, mode, terms)?;
    let lanes = u32::from(terms.vec_lanes());
    let plan = if channels_last {
        // Each lane owns its entire carry. No allocation or budget is
        // needed for cross-warp totals. plan_row_kernel checks PDL.
        let warps = derive_row_warps(0, false, spec.threads_per_block, facts)?;
        let threads = warps * 32;
        RowLaunchPlan {
            threads_per_block: threads,
            warps_per_block: warps,
            vec_elems: lanes,
            reduce_scratch_bytes: 0,
            stage_smem_bytes: 0,
            total_smem_bytes: 0,
            min_cta_per_sm: if 2 * threads <= facts.resident_threads { 2 } else { 1 },
            cache_tier: RowCacheTier::Streaming,
        }
    } else {
        validate_chunked_prefix_scan_spec(spec, facts)?
    };
    let threads = plan.threads_per_block;
    let tile_elems = threads * SCAN_ITEMS_PER_THREAD;
    let affine = matches!(spec.op, PrefixScanOp::Affine);
    let rank = if channels_last { 3 } else { 2 };
    let val_dtype_mask = dtype_bit(mode.dtype.buffer_dtype());
    let mut params = Vec::new();
    let mut arg_specs = Vec::new();
    let mut ret_specs = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();

    for (name, used, output, tiles, dims_count) in [
        ("p_a", affine, false, false, rank),
        ("p_b", true, false, false, rank),
        ("p_carry_a", spec.has_carry_in && affine, false, true, rank),
        ("p_carry_b", spec.has_carry_in, false, true, rank),
        ("p_addend", terms.addend, false, false, rank),
        ("p_mask", terms.masked, false, false, 2),
        ("p_out_a", affine, true, false, rank),
        ("p_out_b", true, true, false, rank),
        ("p_tot_a", spec.emit_chunk_totals && affine, true, true, rank),
        ("p_tot_b", spec.emit_chunk_totals, true, true, rank),
    ] {
        if !used {
            continue;
        }
        let mut dims = [DimConstraint::AnyPos; 5];
        if arg_specs.is_empty() {
            if channels_last && lanes > 1 {
                dims[2] = DimConstraint::MultipleOf(lanes);
            }
        } else {
            for dim in 0..dims_count {
                dims[usize::from(dim)] = DimConstraint::EqArgDim { arg: 0, dim };
            }
            if tiles {
                dims[1] = DimConstraint::CeilDivArgDim { arg: 0, dim: 1, div: tile_elems as u16 };
            }
        }
        let buffer = FormalBufferSpec {
            dtype_mask: if name == "p_mask" { dtype_bit(BufferDType::F32) } else { val_dtype_mask },
            rank: Some(dims_count),
            dims,
            same_dtype_as_arg: None,
        };
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        if output {
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            ret_specs.push(buffer);
        } else {
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(buffer);
        }
        scalar_rules.push(ScalarParamRule::Any);
    }
    let extent = params.len();
    let sizes = ["p_rows", "p_len", "p_channels"];
    for dim in 0..rank {
        let name = sizes[usize::from(dim)];
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim });
    }

    let grid_rules = if channels_last {
        // Place adjacent channels on `grid.x` (`plan.vec_elems` floats/thread) so concurrent CTAs
        // sweep across all HBM/L2 slices without serializing unaligned trailing channel widths.
        [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 2, div: threads * plan.vec_elems, mul: 1 },
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 1, div: tile_elems, mul: 1, max: 65_535 },
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 0, div: 1, mul: 1, max: 65_535 },
        ]
    } else {
        [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::CeilDivArgDimClamped { arg: 0, dim: 1, div: tile_elems, mul: 1, max: 65_535 },
            GridDimRule::Fixed(1),
        ]
    };
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles, scalar_rules, arg_specs, ret_specs,
        threads_per_block: threads,
        grid_rules,
        smem_bytes: plan.total_smem_bytes,
    });
    let planned = plan_row_kernel(
        spec.target_sm, ReductionIoDType::F32, plan.min_cta_per_sm, spec.uses_pdl, facts, (params, formal_abi),
        super::primitives::RowDomain::Rows { operand: extent, axis: if channels_last { rime_schedule::tile_graph::GridAxis::Z } else { rime_schedule::tile_graph::GridAxis::X } },
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 chunked prefix scan kernel without emitting PTX or auditing.
pub fn plan_chunked_prefix_scan_with_facts(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_chunked_prefix_scan_with_mode(spec, ScanMode::default(), facts)
}

/// Plans a Stage 4 chunked prefix scan kernel with explicit [`ScanMode`] (`F32`/`S32`/`U32` and
/// optional `Max`/`Min`).
pub fn plan_chunked_prefix_scan_with_mode(
    spec: ChunkedPrefixScanSpec,
    mode: ScanMode,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_chunked_prefix_scan_inner(spec, mode, facts, None).map(|(_, planned)| planned)
}

/// A scan along the middle axis of [rows, sequence, channels]. Each lane
/// carries one channel, with no shared-memory exchange between channels.
pub fn plan_channel_prefix_scan(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_channel_scan_with_terms(spec, facts, ScanTerms::default())
}

/// Plan the same scan with the terms read by the channel lanes.
pub fn plan_channel_scan_with_terms(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
    terms: ScanTerms,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_channel_scan_with_mode(spec, ScanMode::default(), terms, facts)
}

/// Plan a 3-D channel scan with explicit [`ScanMode`] and [`ScanTerms`].
pub fn plan_channel_scan_with_mode(
    spec: ChunkedPrefixScanSpec,
    mode: ScanMode,
    terms: ScanTerms,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_chunked_prefix_scan_inner(spec, mode, facts, Some(terms)).map(|(_, planned)| planned)
}



/// Scan the middle axis directly. A warp reads adjacent channels from
/// each token, with several token loads in flight before it advances
/// its local carries. The tile boundaries are those of the row scan.
pub fn emit_channel_prefix_scan(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_channel_scan_with_terms(spec, facts, ScanTerms::default())
}

fn channel_registers(prefix: &str, base: u32, lanes: u32) -> Vec<String> {
    (base..base + lanes).map(|i| format!("{prefix}{i}")).collect()
}

/// Emits the `(row, tile, token)` scan loops for one planned channel vector width (`lanes` in
/// `{4, 2, 1}` corresponding to `v4`, `v2`, or scalar 32-bit transfers).
#[allow(clippy::too_many_arguments)]
fn emit_channel_scan_rows(
    body: &mut Vec<Line>,
    spec: ChunkedPrefixScanSpec,
    ptx: ScanPtx,
    terms: ScanTerms,
    fields: &[&str],

    tile: u32,
    lanes: u32,
    loads: u32,
) {
    let p = ptx.pfx;
    let advance = if spec.reverse { Alu::SubU64 } else { Alu::AddU64 };
    body.emit(Line::scalar(Alu::ShlB64, "%rd_c", [vreg_op("%rd_c_idx"), imm(2)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
    body.emit(Line::Label("L_ROW".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_row"), vreg_op("%r_rows")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ROW_DONE".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row", [vreg_op("%r_row"), vreg_op("%r_len")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tot", [vreg_op("%r_row"), vreg_op("%r_ntiles")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tile", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::Label("L_TILE".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_tile"), vreg_op("%r_ntiles")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_TILE_DONE".into() }));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_first", [vreg_op("%r_tile"), imm(tile as u64)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_count", [vreg_op("%r_len"), vreg_op("%r_first")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_count", [vreg_op("%r_count"), imm(tile as u64)]));
    if spec.has_carry_in || spec.emit_chunk_totals {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_index", [vreg_op("%r_tile")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_index", [vreg_op("%rd_tot"), vreg_op("%rd_index")]));
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_slot", [vreg_op("%rd_index"), vreg_op("%rd_step"), vreg_op("%rd_c")]));
    }
    for field in fields {
        if spec.has_carry_in {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_carry_{field}")), vreg_op("%rd_slot")]));
            let dst = channel_registers(&format!("{p}_carry_{field}"), 0, lanes);
            body.emit(Line::instruction(ptx.load(ins::Space::Global, "%rd_ptr", dst)));
        } else {
            let id = if *field == "a" { ins::Imm::F32(1.0f32.to_bits()) } else { ptx.identity };
            for lane in 0..lanes {
                body.emit(Line::scalar(ptx.mov, &format!("{p}_carry_{field}{lane}"), [ins::Operand::Imm(id)]));
            }
        }
    }
    if spec.reverse {
        body.emit(Line::scalar(Alu::SubU32, "%r_first", [vreg_op("%r_len"), vreg_op("%r_first")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_first", [vreg_op("%r_first"), imm(1)]));
    }
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_index", [vreg_op("%r_first")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_index", [vreg_op("%rd_row"), vreg_op("%rd_index")]));
    body.emit(Line::scalar(Alu::MadLoU64, "%rd_pos", [vreg_op("%rd_index"), vreg_op("%rd_step"), vreg_op("%rd_c")]));
    if terms.masked {
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_zero", [vreg_op("%rd_index"), imm(4), vreg_op("%rd_mask")]));
    }
    body.emit(Line::Label("L_TOKENS".into()));
    body.emit(Line::scalar(Alu::MovU64, "%rd_out_pos", [vreg_op("%rd_pos")]));
    for i in 0..loads {
        body.emit(Line::scalar(Alu::SetpGtU32, &format!("%p_in{i}"), [vreg_op("%r_count"), imm(i as u64)]));
        for field in fields {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_{field}")), vreg_op("%rd_pos")]));
            let dst = channel_registers(&format!("{p}_{field}"), i * lanes, lanes);
            body.emit(Line::guarded(&format!("%p_in{i}"), false, ptx.load(ins::Space::Global, "%rd_ptr", dst)));
        }
        if terms.addend {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_addend"), vreg_op("%rd_pos")]));
            let dst = channel_registers("%f_add", i * lanes, lanes);
            body.emit(Line::guarded(&format!("%p_in{i}"), false, ptx.load(ins::Space::Global, "%rd_ptr", dst)));
        }
        if terms.masked {
            body.emit(Line::guarded(&format!("%p_in{i}"), false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_mask{i}").into()], addr: ins::Addr::from("%rd_zero") }));
            body.emit(Line::scalar(advance, "%rd_zero", [vreg_op("%rd_zero"), imm(4)]));
        }
        body.emit(Line::scalar(advance, "%rd_pos", [vreg_op("%rd_pos"), vreg_op("%rd_step")]));
    }
    for i in 0..loads {
        body.emit(Line::guarded(&format!("%p_in{i}"), true, Typed::Bra { target: "L_TOTAL".into() }));
        if terms.masked {
            body.emit(Line::scalar(Alu::SetpNeuF32, "%p_zero", [vreg_op(&format!("%f_mask{i}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        for lane in 0..lanes {
            let idx = i * lanes + lane;
            if terms.addend {
                body.emit(Line::scalar(Alu::AddF32, &format!("%f_b{idx}"), [vreg_op(&format!("%f_b{idx}")), vreg_op(&format!("%f_add{idx}"))]));
            }
            if terms.scale_bits != 1.0f32.to_bits() {
                body.emit(Line::scalar(Alu::MulRnF32, &format!("%f_b{idx}"), [vreg_op(&format!("%f_b{idx}")), ins::Operand::Imm(ins::Imm::F32(terms.scale_bits))]));
            }
            if terms.masked && !spec.reverse {
                body.emit(Line::guarded("%p_zero", false, Typed::Scalar { op: Alu::MovF32, dst: format!("%f_b{idx}").into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
            }
        }
        let store = |body: &mut Vec<Line>| {
            for field in fields {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_out_{field}")), vreg_op("%rd_out_pos")]));
                if terms.masked && spec.reverse && *field == "b" {
                    for lane in 0..lanes {
                        body.emit(Line::scalar(Alu::SelpF32, &format!("%f_proj{lane}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_carry_b{lane}")), vreg_op("%p_zero")]));
                    }
                    let src = channel_registers("%f_proj", 0, lanes);
                    body.emit(Line::instruction(ptx.store(ins::Space::Global, "%rd_ptr", src)));
                } else {
                    let src = channel_registers(&format!("{p}_carry_{field}"), 0, lanes);
                    body.emit(Line::instruction(ptx.store(ins::Space::Global, "%rd_ptr", src)));
                }
            }
        };
        if spec.exclusive {
            store(body);
        }
        for lane in 0..lanes {
            let idx = i * lanes + lane;
            let (ca, cb) = (format!("{p}_carry_a{lane}"), format!("{p}_carry_b{lane}"));
            let (ra, rb) = (format!("{p}_a{idx}"), format!("{p}_b{idx}"));
            emit_scan_combine(body, ptx.fold, (&ca, &cb), (&ra, &rb), (&ca, &cb));
        }
        if !spec.exclusive {
            store(body);
        }
        body.emit(Line::scalar(advance, "%rd_out_pos", [vreg_op("%rd_out_pos"), vreg_op("%rd_step")]));
    }
    body.emit(Line::scalar(Alu::SubU32, "%r_count", [vreg_op("%r_count"), imm(loads as u64)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_count"), imm(0)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_TOKENS".into() }));
    body.emit(Line::Label("L_TOTAL".into()));
    if spec.emit_chunk_totals {
        for field in fields {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_tot_{field}")), vreg_op("%rd_slot")]));
            let src = channel_registers(&format!("{p}_carry_{field}"), 0, lanes);
            body.emit(Line::instruction(ptx.store(ins::Space::Global, "%rd_ptr", src)));
        }
    }
    body.emit(Line::scalar(Alu::SubU32, "%r_rem", [vreg_op("%r_ntiles"), vreg_op("%r_tile")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tile", [vreg_op("%r_tile"), vreg_op("%r_gy")]));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_done", [vreg_op("%r_rem"), vreg_op("%r_gy")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_TILE".into() }));
    body.emit(Line::Label("L_TILE_DONE".into()));
    body.emit(Line::scalar(Alu::SubU32, "%r_rem", [vreg_op("%r_rows"), vreg_op("%r_row")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_gz")]));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_done", [vreg_op("%r_rem"), vreg_op("%r_gz")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ROW".into() }));
    body.emit(Line::Label("L_ROW_DONE".into()));
}

/// Walks `grid.x` in contiguous 64-bit lane units (`cx * threads + tid`, stride `gx * threads`)
/// for one planned vector width `lanes` in `{1, 2, 4}`, invoking `emit_body(body, lanes)` with
/// `%rd_c_idx = lane * lanes < channels`.
fn emit_channel_grid_walk(
    body: &mut Vec<Line>,
    threads: u32,
    lanes: u32,
    cx_src: &str,
    gx_src: &str,
    mut emit_body: impl FnMut(&mut Vec<Line>, u32),
) {
    let shift = lanes.trailing_zeros();
    body.emit(Line::scalar(Alu::MovU32, "%r_gx", [vreg_op(gx_src)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_cx", [vreg_op(cx_src)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_channels", [vreg_op("%r_channels")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_c0", [vreg_op("%r_cx"), imm(threads as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_c", [vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_c0", [vreg_op("%rd_c0"), vreg_op("%rd_c")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_stride", [vreg_op("%r_gx"), imm(threads as u64)]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_step", [vreg_op("%rd_channels"), imm(2)]));
    if shift > 0 {
        body.emit(Line::scalar(Alu::ShrU64, "%rd_limit", [vreg_op("%rd_channels"), imm(shift as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_limit", [vreg_op("%rd_channels")]));
    }
    body.emit(Line::scalar(Alu::SetpGeU64, "%p_done", [vreg_op("%rd_c0"), vreg_op("%rd_limit")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::Label("L_CHANNEL".into()));
    if shift > 0 {
        body.emit(Line::scalar(Alu::ShlB64, "%rd_c_idx", [vreg_op("%rd_c0"), imm(shift as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MovU64, "%rd_c_idx", [vreg_op("%rd_c0")]));
    }
    emit_body(body, lanes);
    body.emit(Line::scalar(Alu::AddU64, "%rd_c0", [vreg_op("%rd_c0"), vreg_op("%rd_stride")]));
    body.emit(Line::scalar(Alu::SetpLtU64, "%p_done", [vreg_op("%rd_c0"), vreg_op("%rd_limit")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_CHANNEL".into() }));
    body.emit(Line::Label("L_exit".into()));
}

/// Load and scale the terms before advancing the channel carries.
pub fn emit_channel_scan_with_terms(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
    terms: ScanTerms,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_channel_scan_with_mode(spec, ScanMode::default(), terms, facts)
}

/// Emit a 3-D channel scan with explicit [`ScanMode`] and [`ScanTerms`].
pub fn emit_channel_scan_with_mode(
    spec: ChunkedPrefixScanSpec,
    mode: ScanMode,
    terms: ScanTerms,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_chunked_prefix_scan_inner(spec, mode, facts, Some(terms))?;
    let ptx = ScanPtx::of(spec.op, mode)?;
    let p = ptx.pfx;
    let threads = plan.threads_per_block;
    let lanes = plan.vec_elems;
    let tile = threads * 4;
    let affine = spec.op == PrefixScanOp::Affine;
    let fields = if affine { &["a", "b"][..] } else { &["b"][..] };
    let loads: u32 = if affine { 2 } else { 4 };
    let mut body = Vec::new();
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    let mut pointers = Vec::new();
    for field in fields {
        for (role, used) in [("", true), ("out_", true), ("carry_", spec.has_carry_in), ("tot_", spec.emit_chunk_totals)] {
            if used {
                let ptr = format!("%rd_{role}{field}");
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![ptr.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(format!("p_{role}{field}")), offset: 0 } }));
                body.emit(Line::scalar(Alu::CvtaGlobalU64, &ptr, [vreg_op(&ptr)]));
                pointers.push(ptr);
            }
        }
    }
    for (field, used) in [("addend", terms.addend), ("mask", terms.masked)] {
        if used {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![format!("%rd_{field}").into()], addr: ins::Addr { base: ins::Operand::Symbol(format!("p_{field}")), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, &format!("%rd_{field}"), [vreg_op(&format!("%rd_{field}"))]));
            pointers.push(format!("%rd_{field}"));
        }
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_len".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_len".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_channels".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_channels".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MovU32, "%r_gy", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_gz", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Z))]));
    body.emit(Line::scalar(Alu::SubU32, "%r_ntiles", [vreg_op("%r_len"), imm(1)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_ntiles", [vreg_op("%r_ntiles"), imm(tile as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ntiles", [vreg_op("%r_ntiles"), imm(1)]));
    emit_channel_grid_walk(&mut body, threads, lanes, "%ctaid.x", "%nctaid.x", |body, lanes| {
        emit_channel_scan_rows(body, spec, ptx, terms, fields, tile, lanes, loads);
    });
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::instruction(Typed::LaunchDependents));
    }
    body.emit(Line::instruction(Typed::Ret));
    let mut regs = vec![
        PtxRegDecl::Named { ty: PtxType::U64, names: pointers },
        PtxRegDecl::named(PtxType::U32, &[
            "%r_rows", "%r_len", "%r_channels", "%r_row", "%r_cx", "%r_tid",
            "%r_tile", "%r_gx", "%r_gy", "%r_gz", "%r_first", "%r_ntiles", "%r_count", "%r_rem",
        ]),
        PtxRegDecl::named(PtxType::U64, &[
            "%rd_channels", "%rd_limit", "%rd_c0", "%rd_c_idx", "%rd_stride",
            "%rd_row", "%rd_tot", "%rd_step", "%rd_c", "%rd_index", "%rd_slot", "%rd_ptr", "%rd_pos",
            "%rd_out_pos",
        ]),
        PtxRegDecl::named(PtxType::Pred, &["%p_done"]),
        PtxRegDecl::bank(PtxType::Pred, "%p_in", loads),
        PtxRegDecl::bank(ptx.reg_ty, format!("{p}_carry_b"), lanes),
        PtxRegDecl::bank(ptx.reg_ty, format!("{p}_b"), loads * lanes),
    ];
    if affine {
        regs.push(PtxRegDecl::bank(PtxType::F32, "%f_carry_a", lanes));
        regs.push(PtxRegDecl::bank(PtxType::F32, "%f_a", loads * lanes));
        regs.push(PtxRegDecl::named(PtxType::F32, &["%f_nb"]));
    }
    if spec.op == PrefixScanOp::LogSumExp {
        regs.push(PtxRegDecl::named(PtxType::F32, &["%f_mx", "%f_mn", "%f_df"]));
        regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_ninf"]));
    }
    if terms.addend {
        regs.push(PtxRegDecl::bank(PtxType::F32, "%f_add", loads * lanes));
    }
    if terms.masked {
        regs.push(PtxRegDecl::bank(PtxType::F32, "%f_mask", loads));
        regs.push(PtxRegDecl::named(PtxType::U64, &["%rd_zero"]));
        regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_zero"]));
        if spec.reverse {
            regs.push(PtxRegDecl::bank(PtxType::F32, "%f_proj", lanes));
        }
    }
    let extra = if terms.has_terms() {
        format!(
            "_s{:08x}{}{}",
            terms.scale_bits,
            if terms.addend { "_add" } else { "" },
            if terms.masked { "_masked" } else { "" }
        )
    } else {
        String::new()
    };
    let symbol = scan_symbol(spec, mode, tile, &format!("_channels_v{lanes}{extra}"));
    finalize_planned_row_kernel_turning(Emitter::PrefixScan, facts, planned, symbol, None, regs, body, 0)
}

fn scan_symbol(spec: ChunkedPrefixScanSpec, mode: ScanMode, tile: u32, layout: &str) -> String {
    let dir = if spec.reverse { "rev" } else { "fwd" };
    let op_tag = mode.op_tag(spec.op);
    let dtype_tag = mode.dtype.tag();
    let spec_key = format!(
        "rime_rows_scan_{op_tag}{dtype_tag}_{}_{dir}_t{tile}{layout}{}_{}",
        if spec.exclusive { "excl" } else { "incl" },
        [
            if spec.emit_chunk_totals { "_tot" } else { "" },
            if spec.has_carry_in { "_cin" } else { "" },
            if spec.uses_pdl { "_pdl" } else { "" },
        ].concat(),
        spec.target_sm,
    );
    crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_scan_{op_tag}{dtype_tag}_{dir}"),
        &spec_key,
    )
}

/// Emit a hierarchical row scan using the target's hardware facts.
pub fn emit_chunked_prefix_scan_ptx_with_facts(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_chunked_prefix_scan_ptx_with_mode(spec, ScanMode::default(), facts)
}

/// Emit a hierarchical 2-D row scan with explicit [`ScanMode`] (`F32`/`S32`/`U32` and optional
/// `Max`/`Min`).
pub fn emit_chunked_prefix_scan_ptx_with_mode(
    spec: ChunkedPrefixScanSpec,
    mode: ScanMode,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_chunked_prefix_scan_inner(spec, mode, facts, None)?;
    let ptx = ScanPtx::of(spec.op, mode)?;
    let p = ptx.pfx;
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let tile_elems = threads * 4;
    let is_affine = matches!(spec.op, PrefixScanOp::Affine);
    let wa_off = plan.reduce_scratch_bytes;
    let wb_off = wa_off + warps * 4;

    let (id_a, id_b) = (ins::Imm::F32(1.0f32.to_bits()), ptx.identity);
    let kernel_name = scan_symbol(spec, mode, tile_elems, "");

    let mut body = Vec::with_capacity(320);
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    if is_affine {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_a".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_a".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_a", [vreg_op("%rd_a")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_oa".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_a".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_oa", [vreg_op("%rd_oa")]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_b".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_b".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_b", [vreg_op("%rd_b")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ob".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_b".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ob", [vreg_op("%rd_ob")]));
    if spec.has_carry_in {
        if is_affine {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ca".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_carry_a".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ca", [vreg_op("%rd_ca")]));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_cb".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_carry_b".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_cb", [vreg_op("%rd_cb")]));
    }
    if spec.emit_chunk_totals {
        if is_affine {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ta".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_tot_a".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ta", [vreg_op("%rd_ta")]));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_tb".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_tot_b".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_tb", [vreg_op("%rd_tb")]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_rows".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_rows".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_len".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_len".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tile", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_gy", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_rows")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_len"), imm(0)]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    // Compute exact `ntiles = ((len - 1) / tile_elems) + 1` once without `u32` addition overflow.
    body.emit(Line::scalar(Alu::SubU32, "%r_ntiles", [vreg_op("%r_len"), imm(1)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_ntiles", [vreg_op("%r_ntiles"), imm(tile_elems as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ntiles", [vreg_op("%r_ntiles"), imm(1)]));

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_t4", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_row_el", [vreg_op("%r_row"), vreg_op("%r_len")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_row_b", [vreg_op("%rd_row_el"), imm(2)]));
    if is_affine {
        body.emit(Line::scalar(Alu::AddU64, "%rd_a_row", [vreg_op("%rd_a"), vreg_op("%rd_row_b")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_oa_row", [vreg_op("%rd_oa"), vreg_op("%rd_row_b")]));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_b_row", [vreg_op("%rd_b"), vreg_op("%rd_row_b")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ob_row", [vreg_op("%rd_ob"), vreg_op("%rd_row_b")]));

    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_row".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_wa_base", [vreg_op("%r_smem_base"), imm(wa_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_wb_base", [vreg_op("%r_smem_base"), imm(wb_off as u64)]));

    // Grid-stride tile loop over `tile = ctaid.y, ctaid.y + gridDim.y, ... < ntiles` so
    // arbitrarily long sequences stay strictly within CUDA's `grid.y <= 65,535` hardware limit.
    body.emit(Line::Label("L_TILE".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_tile"), vreg_op("%r_ntiles")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_exit".into() }));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_tbase", [vreg_op("%r_tile"), imm(tile_elems as u64)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_rem", [vreg_op("%r_len"), vreg_op("%r_tbase")]));

    // 1. Load 4 logical elements per thread (`loc = tid*4 + j < len - tbase`, reversed via `len - 1 - idx`),
    //    coalescing into 128-bit `ld.global.v4.f32` whenever all 4 elements are in-bounds and 16B aligned.
    for j in 0..4u32 {
        body.emit(Line::scalar(Alu::AddU32, "%r_loc", [vreg_op("%r_t4"), imm(j as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_in{j}"), [vreg_op("%r_loc"), vreg_op("%r_rem")]));
        body.emit(Line::scalar(Alu::AddU32, &format!("%r_idx{j}"), [vreg_op("%r_tbase"), vreg_op("%r_loc")]));
        if spec.reverse {
            body.emit(Line::scalar(Alu::SubU32, &format!("%r_pidx{j}"), [vreg_op("%r_len"), imm(1)]));
            body.emit(Line::scalar(Alu::SubU32, &format!("%r_pidx{j}"), [vreg_op(&format!("%r_pidx{j}")), vreg_op(&format!("%r_idx{j}"))]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, &format!("%r_pidx{j}"), [vreg_op(&format!("%r_idx{j}"))]));
        }
    }
    let order = if spec.reverse { [3, 2, 1, 0] } else { [0, 1, 2, 3] };
    let b_bank = format!("{p}_b");
    let inputs: Vec<(&str, &str, ins::Imm)> = if is_affine {
        vec![("%rd_a_row", "%f_a", id_a), ("%rd_b_row", b_bank.as_str(), id_b)]
    } else {
        vec![("%rd_b_row", b_bank.as_str(), id_b)]
    };
    for &(row, bank, id) in &inputs {
        let tag = format!("L_LD{}", &bank[3..]);
        body.emit(Line::guarded("%p_in3", true, Typed::Bra { target: format!("{tag}_s") }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(&format!("%r_pidx{}", order[0])), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(row), vreg_op("%rd_off")]));
        emit_branch_unless_vector_aligned(&mut body, "%rd_ptr", &format!("{tag}_s"));
        let lanes = order.map(|j| format!("{bank}{j}"));
        body.emit(Line::instruction(ptx.load(ins::Space::Global, "%rd_ptr", lanes)));
        body.emit(Line::instruction(Typed::Bra { target: format!("{tag}_done") }));
        body.emit(Line::Label(format!("{tag}_s")));
        for j in 0..4u32 {
            body.emit(Line::scalar(ptx.mov, &format!("{bank}{j}"), [ins::Operand::Imm(id)]));
            body.emit(Line::guarded(&format!("%p_in{j}"), true, Typed::Bra { target: format!("{tag}_e{j}") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(&format!("%r_pidx{j}")), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(row), vreg_op("%rd_off")]));
            body.emit(Line::instruction(ptx.load(ins::Space::Global, "%rd_ptr", [format!("{bank}{j}")])));
            body.emit(Line::Label(format!("{tag}_e{j}")));
        }
        body.emit(Line::Label(format!("{tag}_done")));
    }

    // 2. Thread-local 4-element inclusive prefix scan.
    if is_affine {
        body.emit(Line::scalar(Alu::MovF32, "%f_pa0", [vreg_op("%f_a0")]));
    }
    body.emit(Line::scalar(ptx.mov, &format!("{p}_pb0"), [vreg_op(&format!("{p}_b0"))]));
    for j in 1..4u32 {
        let p_idx = j - 1;
        emit_scan_combine(
            &mut body, ptx.fold,
            (&format!("%f_pa{p_idx}"), &format!("{p}_pb{p_idx}")),
            (&format!("%f_a{j}"), &format!("{p}_b{j}")),
            (&format!("%f_pa{j}"), &format!("{p}_pb{j}")),
        );
    }

    // 3. Warp-level Hillis-Steele inclusive prefix scan on per-thread totals `(pa3, pb3)`.
    if is_affine {
        body.emit(Line::scalar(Alu::MovF32, "%f_wa", [vreg_op("%f_pa3")]));
    }
    body.emit(Line::scalar(ptx.mov, &format!("{p}_wb"), [vreg_op(&format!("{p}_pb3"))]));
    for delta in [1u32, 2, 4, 8, 16] {
        if is_affine {
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_wa")]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, "%f_sa", [vreg_op("%b_shfl_out")]));
        }
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&format!("{p}_wb"))]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, &format!("{p}_sb"), [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_up", [vreg_op("%r_lane"), imm(delta as u64)]));
        emit_scan_combine(
            &mut body, ptx.fold,
            ("%f_sa", &format!("{p}_sb")),
            ("%f_wa", &format!("{p}_wb")),
            ("%f_ta", &format!("{p}_tb")),
        );
        if is_affine {
            body.emit(Line::scalar(Alu::SelpF32, "%f_wa", [vreg_op("%f_ta"), vreg_op("%f_wa"), vreg_op("%p_up")]));
        }
        body.emit(Line::scalar(ptx.selp, &format!("{p}_wb"), [vreg_op(&format!("{p}_tb")), vreg_op(&format!("{p}_wb")), vreg_op("%p_up")]));
    }

    // Exclusive prefix from preceding lanes in the same warp (`lane == 0` gets identity).
    if is_affine {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_wa")]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(1), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_la", [vreg_op("%b_shfl_out")]));
    }
    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&format!("{p}_wb"))]));
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(1), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::MovB32, &format!("{p}_lb"), [vreg_op("%b_shfl_out")]));
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_up", [vreg_op("%r_lane"), imm(0)]));
    if is_affine {
        body.emit(Line::scalar(Alu::SelpF32, "%f_la", [vreg_op("%f_la"), ins::Operand::Imm(id_a), vreg_op("%p_up")]));
    }
    body.emit(Line::scalar(ptx.selp, &format!("{p}_lb"), [vreg_op(&format!("{p}_lb")), ins::Operand::Imm(id_b), vreg_op("%p_up")]));

    // 4. Cross-warp SMEM prefix scan (`lane == 31` publishes warp total -> thread 0 scans `warps`).
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_l31", [vreg_op("%r_lane"), imm(31)]));
    body.emit(Line::guarded("%p_l31", true, Typed::Bra { target: "L_W_PUB_DONE".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
    if is_affine {
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wa_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_wa")], addr: ins::Addr::from("%r_saddr") }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wb_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(ptx.store(ins::Space::Shared, "%r_saddr", [format!("{p}_wb")])));
    body.emit(Line::Label("L_W_PUB_DONE".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_W_SCAN_DONE".into() }));
    if is_affine {
        body.emit(Line::scalar(Alu::MovF32, "%f_ra", [ins::Operand::Imm(id_a)]));
    }
    body.emit(Line::scalar(ptx.mov, &format!("{p}_rb"), [ins::Operand::Imm(id_b)]));
    for w in 0..warps {
        let woff = w * 4;
        if is_affine {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_sa".into()], addr: ins::Addr { base: vreg_op("%r_wa_base"), offset: (woff) as i64 } }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_ra")], addr: ins::Addr { base: vreg_op("%r_wa_base"), offset: (woff) as i64 } }));
        }
        body.emit(Line::instruction(ptx.load(ins::Space::Shared, ("%r_wb_base", woff), [format!("{p}_sb")])));
        body.emit(Line::instruction(ptx.store(ins::Space::Shared, ("%r_wb_base", woff), [format!("{p}_rb")])));
        emit_scan_combine(
            &mut body, ptx.fold,
            ("%f_ra", &format!("{p}_rb")),
            ("%f_sa", &format!("{p}_sb")),
            ("%f_ra", &format!("{p}_rb")),
        );
    }
    let emit_tile_offset = |body: &mut Vec<Line>| {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row"), vreg_op("%r_ntiles")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_tile")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]));
    };
    let emit_carry_in = |body: &mut Vec<Line>| {
        if is_affine {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ca"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_sa".into()], addr: ins::Addr::from("%rd_ptr") }));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_cb"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(ptx.load(ins::Space::Global, "%rd_ptr", [format!("{p}_sb")])));
        emit_scan_combine(
            body, ptx.fold,
            ("%f_sa", &format!("{p}_sb")),
            ("%f_ra", &format!("{p}_rb")),
            ("%f_ra", &format!("{p}_rb")),
        );
    };
    if spec.emit_chunk_totals {
        emit_tile_offset(&mut body);
        if spec.has_carry_in {
            emit_carry_in(&mut body);
        }
        if is_affine {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ta"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_ra")], addr: ins::Addr::from("%rd_ptr") }));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tb"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(ptx.store(ins::Space::Global, "%rd_ptr", [format!("{p}_rb")])));
    }
    body.emit(Line::Label("L_W_SCAN_DONE".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // 5. Combine optional tile `carry_in` ∘ `warp_excl_prefix` ∘ `lane_excl_prefix`.
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_warp"), imm(2)]));
    if is_affine {
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wa_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ra".into()], addr: ins::Addr::from("%r_saddr") }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_wb_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(ptx.load(ins::Space::Shared, "%r_saddr", [format!("{p}_rb")])));
    if spec.has_carry_in {
        emit_tile_offset(&mut body);
        emit_carry_in(&mut body);
    }
    emit_scan_combine(
        &mut body, ptx.fold,
        ("%f_ra", &format!("{p}_rb")),
        ("%f_la", &format!("{p}_lb")),
        ("%f_prea", &format!("{p}_preb")),
    );

    // 6. Emit final 4 elements (inclusive or exclusive) and store to global output, together where all are in
    //    the row and start at a multiple of 16 bytes.
    for j in 0..4u32 {
        let (oa, ob) = (format!("%f_oa{j}"), format!("{p}_ob{j}"));
        // The exclusive prefix ends before the element.
        let last = if spec.exclusive { j.checked_sub(1) } else { Some(j) };
        if let Some(prev) = last {
            emit_scan_combine(
                &mut body, ptx.fold,
                ("%f_prea", &format!("{p}_preb")),
                (&format!("%f_pa{prev}"), &format!("{p}_pb{prev}")),
                (&oa, &ob),
            );
        } else {
            if is_affine {
                body.emit(Line::scalar(Alu::MovF32, &oa, [vreg_op("%f_prea")]));
            }
            body.emit(Line::scalar(ptx.mov, &ob, [vreg_op(&format!("{p}_preb"))]));
        }
    }
    let ob_bank = format!("{p}_ob");
    let results: Vec<(&str, &str)> = if is_affine {
        vec![("%rd_oa_row", "%f_oa"), ("%rd_ob_row", ob_bank.as_str())]
    } else {
        vec![("%rd_ob_row", ob_bank.as_str())]
    };
    // A reversed row stores its last element first (same `order` as Step 1).
    for (row, bank) in results {
        let elements = format!("L_ST{}", &bank[3..]);
        body.emit(Line::guarded("%p_in3", true, Typed::Bra { target: format!("{elements}_0") }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(&format!("%r_pidx{}", order[0])), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(row), vreg_op("%rd_off")]));
        emit_branch_unless_vector_aligned(&mut body, "%rd_ptr", &format!("{elements}_0"));
        let lanes = order.map(|j| format!("{bank}{j}"));
        body.emit(Line::instruction(ptx.store(ins::Space::Global, "%rd_ptr", lanes)));
        body.emit(Line::instruction(Typed::Bra { target: format!("{elements}_4") }));
        for j in 0..4u32 {
            body.emit(Line::Label(format!("{elements}_{j}")));
            body.emit(Line::guarded(&format!("%p_in{j}"), true, Typed::Bra { target: format!("{elements}_4") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(&format!("%r_pidx{j}")), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(row), vreg_op("%rd_off")]));
            body.emit(Line::instruction(ptx.store(ins::Space::Global, "%rd_ptr", [format!("{bank}{j}")])));
        }
        body.emit(Line::Label(format!("{elements}_4")));
    }
    // Order Step 5 SMEM reads before the next tile's Step 4 SMEM writes.
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::AddU32, "%r_tile", [vreg_op("%r_tile"), vreg_op("%r_gy")]));
    body.emit(Line::instruction(Typed::Bra { target: "L_TILE".into() }));

    super::primitives::emit_row_exit(&mut body, spec.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_in0", "%p_in1", "%p_in2", "%p_in3", "%p_up", "%p_l31", "%p_t0", "%p_ninf", "%p_low"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_len", "%r_tile", "%r_gy", "%r_row", "%r_tbase", "%r_rem", "%r_loc",
                "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_wa_base", "%r_wb_base",
                "%r_t4", "%r_idx0", "%r_idx1", "%r_idx2", "%r_idx3", "%r_pidx0", "%r_pidx1",
                "%r_pidx2", "%r_pidx3", "%r_soff", "%r_saddr", "%r_ntiles", "%r_low",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_a", "%rd_b", "%rd_oa", "%rd_ob", "%rd_ca", "%rd_cb", "%rd_ta", "%rd_tb",
                "%rd_row_el", "%rd_row_b", "%rd_a_row", "%rd_b_row", "%rd_oa_row", "%rd_ob_row",
                "%rd_smem", "%rd_off", "%rd_ptr",
            ],
        ),
    ];
    if mode.dtype.is_int() {
        reg_decls.push(PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_shfl_in", "%b_shfl_out",
                "%v_b0", "%v_b1", "%v_b2", "%v_b3",
                "%v_pb0", "%v_pb1", "%v_pb2", "%v_pb3",
                "%v_wb", "%v_sb", "%v_tb", "%v_lb", "%v_rb", "%v_preb",
                "%v_ob0", "%v_ob1", "%v_ob2", "%v_ob3",
            ],
        ));
    } else {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]));
        reg_decls.push(PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_a0", "%f_a1", "%f_a2", "%f_a3", "%f_b0", "%f_b1", "%f_b2", "%f_b3",
                "%f_pa0", "%f_pa1", "%f_pa2", "%f_pa3", "%f_pb0", "%f_pb1", "%f_pb2", "%f_pb3",
                "%f_wa", "%f_wb", "%f_sa", "%f_sb", "%f_ta", "%f_tb", "%f_la", "%f_lb",
                "%f_ra", "%f_rb", "%f_prea", "%f_preb", "%f_oa0", "%f_oa1", "%f_oa2",
                "%f_oa3", "%f_ob0", "%f_ob1", "%f_ob2", "%f_ob3",
                "%f_mx", "%f_mn", "%f_df", "%f_nb",
            ],
        ));
    }

    finalize_planned_row_kernel_turning(
        Emitter::PrefixScan,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
        0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::machine::launch::{ParamVal, f32_bytes, read_f32s, run_ptx_grid_3d};
    use rime_facts::TargetSm;

    #[test]
    fn channel_scans_keep_each_tiles_carry_across_resets_and_partial_warps() {
        let sm = TargetSm::Sm86;
        let facts = NvidiaTargetFacts { max_smem_bytes: 128, ..NvidiaTargetFacts::for_sm(sm).unwrap() };
        let tile = 128usize;
        let paired = ScanTerms::new(0.5, true, true).unwrap();
        // Exercise all three derived channel widths (`v1` odd `35`, `v2` even `70`, `v4` aligned
        // `132`/`256` across >1 CTA), verifying the planned ABI grid divisor + alignment constraint
        // and numerical exactness across Affine/Add + grid-stride clamping.
        for (rows, len, channels, op) in [
            (2usize, 137usize, 35usize, PrefixScanOp::Affine),
            (1usize, 33usize, 511usize, PrefixScanOp::Add),
            (2usize, 137usize, 70usize, PrefixScanOp::Affine),
            (2usize, 137usize, 132usize, PrefixScanOp::Affine),
            (2usize, 64usize, 256usize, PrefixScanOp::Add),
        ] {
            let tiles = len.div_ceil(tile);
            let n = rows * len * channels;
            let slots = rows * tiles * channels;
            let a: Vec<_> = (0..n).map(|i| if i % 47 == 0 { 0.0 } else { 1.0 }).collect();
            let b: Vec<_> = (0..n).map(|i| (i % 13) as f32 - 6.0).collect();
            let ca = vec![1.0; slots];
            let cb: Vec<_> = (0..slots).map(|i| i as f32).collect();
            let add: Vec<_> = (0..n).map(|i| (i % 7) as f32).collect();
            let mask: Vec<_> = (0..rows * len)
                .map(|t| if t % 19 == 0 { 1.0 } else if t % 23 == 0 { f32::NAN } else { 0.0 })
                .collect();
            let affine = op == PrefixScanOp::Affine;
            let expected_lanes = u32::from(channel_vec_lanes(channels as u64));
            for (reverse, exclusive, base_terms) in [
                (false, false, ScanTerms::default()),
                (false, true, paired),
                (true, false, ScanTerms::new(1.0, false, true).unwrap()),
                (true, true, paired),
            ] {
                let terms = base_terms.for_channels(channels as u64);
                let kernel = emit_channel_scan_with_terms(ChunkedPrefixScanSpec {
                    target_sm: sm, op, exclusive, reverse,
                    emit_chunk_totals: true, has_carry_in: true, uses_pdl: false, threads_per_block: 32,
                }, facts, terms).unwrap();
                let x_div = 32 * expected_lanes;
                assert_eq!(
                    kernel.formal_abi.grid_rules[0],
                    GridDimRule::CeilDivArgDim { arg: 0, dim: 2, div: x_div, mul: 1 },
                );
                assert_eq!(
                    kernel.formal_abi.arg_specs[0].dims[2],
                    if expected_lanes > 1 { DimConstraint::MultipleOf(expected_lanes) } else { DimConstraint::AnyPos },
                );
                // On the reverse pass let one block walk all three grid strides (channels, tiles, rows).
                let grid = if reverse { [1, 1, 1] } else { [channels.div_ceil(x_div as usize) as u32, tiles as u32, rows as u32] };
                let mut buffers = if affine {
                    vec![f32_bytes(&a), f32_bytes(&b), f32_bytes(&ca), f32_bytes(&cb)]
                } else {
                    vec![f32_bytes(&b), f32_bytes(&cb)]
                };
                if terms.addend {
                    buffers.push(f32_bytes(&add));
                }
                if terms.masked {
                    buffers.push(f32_bytes(&mask));
                }
                let outputs = buffers.len();
                let out_sizes: &[usize] = if affine { &[n, n, slots, slots] } else { &[n, slots] };
                buffers.extend(out_sizes.iter().map(|&words| vec![0xff; words * 4]));
                let mut args: Vec<_> = kernel.module.kernels[0].params.iter().take(buffers.len())
                    .enumerate().map(|(i, p)| (p.name.as_str(), ParamVal::Buf(i))).collect();
                args.extend([
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_len", ParamVal::U32(len as u32)),
                    ("p_channels", ParamVal::U32(channels as u32)),
                ]);
                let actual = run_ptx_grid_3d(&kernel.ptx_text, grid, kernel.threads_per_block, kernel.smem_bytes, &args, buffers);
                let (oa, ob, ta, tb) = if affine {
                    (
                        Some(read_f32s(&actual.buffers[outputs])),
                        read_f32s(&actual.buffers[outputs + 1]),
                        Some(read_f32s(&actual.buffers[outputs + 2])),
                        read_f32s(&actual.buffers[outputs + 3]),
                    )
                } else {
                    (None, read_f32s(&actual.buffers[outputs]), None, read_f32s(&actual.buffers[outputs + 1]))
                };
                for s in 0..slots {
                    let (r, t, col) = (s / channels / tiles, s / channels % tiles, s % channels);
                    let mut carry = (if affine { ca[s] } else { 1.0 }, cb[s]);
                    for k in t * tile..((t + 1) * tile).min(len) {
                        let token = if reverse { len - 1 - k } else { k };
                        let i = (r * len + token) * channels + col;
                        let prior = carry;
                        let masked = terms.masked && mask[r * len + token] != 0.0;
                        let offset = if terms.addend { b[i] + add[i] } else { b[i] };
                        let term = if !reverse && masked { 0.0 } else { offset * f32::from_bits(terms.scale_bits()) };
                        carry = if affine { (carry.0 * a[i], a[i] * carry.1 + term) } else { (1.0, carry.1 + term) };
                        let (slope, value) = if exclusive { prior } else { carry };
                        assert_eq!(ob[i], if reverse && masked { 0.0 } else { value });
                        if let Some(ref oa) = oa {
                            assert_eq!(oa[i], slope);
                        }
                    }
                    assert_eq!(tb[s], carry.1);
                    if let Some(ref ta) = ta {
                        assert_eq!(ta[s], carry.0);
                    }
                }
            }
        }

        // Shape-agnostic public entry (`plan_channel_prefix_scan` / `emit_channel_prefix_scan`)
        // defaults to scalar `vec_lanes = 1` so odd channel widths such as 511 stay admitted with
        // full per-channel x-CTA parallelism.
        let agnostic_spec = ChunkedPrefixScanSpec {
            target_sm: sm,
            op: PrefixScanOp::Add,
            exclusive: false,
            reverse: false,
            emit_chunk_totals: false,
            has_carry_in: false,
            uses_pdl: false,
            threads_per_block: 128,
        };
        let agnostic_plan = plan_channel_prefix_scan(agnostic_spec, facts).unwrap();
        let agnostic_kernel = emit_channel_prefix_scan(agnostic_spec, facts).unwrap();
        assert_eq!(agnostic_plan.formal_abi.grid_rules[0], GridDimRule::CeilDivArgDim { arg: 0, dim: 2, div: 128, mul: 1 });
        assert_eq!(agnostic_plan.formal_abi.arg_specs[0].dims[2], DimConstraint::AnyPos);
        assert_eq!(agnostic_plan.formal_abi.grid_rules, agnostic_kernel.formal_abi.grid_rules);
        assert_eq!(agnostic_plan.formal_abi.arg_specs, agnostic_kernel.formal_abi.arg_specs);

        // Near-`u32::MAX` channel counts across all three derived lane widths (`v4`, `v2`, `v1`,
        // including non-power-of-two 96 threads crossing `u32::MAX` mid-warp on `gx - 2`) drive
        // the shared `emit_channel_grid_walk` emitter directly with supplied `(cx, gx)` inputs.
        for (threads, channels, cta_from_end) in [
            (128u32, u32::MAX - 3, 1u32),
            (128u32, u32::MAX - 1, 1u32),
            (96u32, u32::MAX, 2u32),
        ] {
            let lanes = u32::from(channel_vec_lanes(u64::from(channels)));
            let gx = u64::from(channels).div_ceil(u64::from(threads) * u64::from(lanes)) as u32;
            let probe_cx = gx - cta_from_end;
            let mut stmts = Vec::<Line>::new();
            for (dst, param, ty) in [
                ("%rd_v", "p_visits", PtxTy::U64), ("%rd_l", "p_last", PtxTy::U64),
                ("%r_channels", "p_channels", PtxTy::U32), ("%r_in_cx", "p_cx", PtxTy::U32),
                ("%r_in_gx", "p_gx", PtxTy::U32),
            ] {
                stmts.emit(Line::instruction(Typed::Load {
                    space: ins::Space::Param, ty, dst: vec![dst.into()],
                    addr: ins::Addr { base: ins::Operand::Symbol(param.into()), offset: 0 },
                }));
            }
            emit_channel_grid_walk(&mut stmts, threads, lanes, "%r_in_cx", "%r_in_gx", |body, lanes| {
                for (base, shift, ty, value) in [
                    ("%rd_v", 2, PtxTy::U32, "%r_rem"), ("%rd_l", 3, PtxTy::U64, "%rd_c_idx"),
                ] {
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_tid")]));
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(shift)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base), vreg_op("%rd_ptr")]));
                    if ty == PtxTy::U32 {
                        body.emit(Line::instruction(Typed::Load {
                            space: ins::Space::Global, ty, dst: vec![value.into()], addr: "%rd_ptr".into(),
                        }));
                        body.emit(Line::scalar(Alu::AddU32, value, [vreg_op(value), imm(lanes.into())]));
                    }
                    body.emit(Line::instruction(Typed::Store {
                        space: ins::Space::Global, ty, src: vec![vreg_op(value)], addr: "%rd_ptr".into(),
                    }));
                }
            });
            stmts.emit(Line::instruction(Typed::Ret));
            let args = [
                ("p_visits", ParamVal::Buf(0)),
                ("p_last", ParamVal::Buf(1)),
                ("p_channels", ParamVal::U32(channels)),
                ("p_cx", ParamVal::U32(probe_cx)),
                ("p_gx", ParamVal::U32(gx)),
            ];
            let res = crate::codegen::machine::launch::try_run_ptx_stmts(
                &stmts,
                None,
                [1, 1, 1],
                [1, 1, 1],
                threads,
                0,
                &args,
                vec![vec![0u8; threads as usize * 4], vec![0xffu8; threads as usize * 8]],
            )
            .expect("channel walk probe must terminate without wrap");
            let covered: Vec<u32> = res.buffers[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            let last_idx: Vec<u64> = res.buffers[1]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            let limit = u64::from(channels) / u64::from(lanes);
            let stride = u64::from(gx) * u64::from(threads);
            let base = u64::from(probe_cx) * u64::from(threads);
            for (tid, (&got_covered, &got_last)) in covered.iter().zip(&last_idx).enumerate() {
                let start = base + tid as u64;
                if start < limit {
                    let want_visits = ((limit - 1 - start) / stride + 1) as u32;
                    let want_lane = start + u64::from(want_visits - 1) * stride;
                    let want_last = want_lane * u64::from(lanes);
                    assert_eq!(got_covered, want_visits * lanes, "threads={threads} channels={channels} tid={tid}");
                    assert_eq!(got_last, want_last, "threads={threads} channels={channels} tid={tid} last_idx");
                } else {
                    assert_eq!(got_covered, 0, "OOB lane {tid} must not wrap into valid channels");
                }
            }
        }
    }

    #[test]
    fn topk_radix_vectorized_masked_logits_prefix_scan_v4_loads_and_symbols() {
        use crate::codegen::machine::launch::{bf16_bytes, read_bf16s, run_ptx_grid};
        let sm = TargetSm::Sm103a;

        // 1. Unified 4-wide radix Top-K masked logits (`mask_output=false`) across F32 & BF16,
        //    exercising non-multiple widths (`cols=37`), multi-quad/warp ties (`k=9`), `has_keep=true`
        //    (including all-zero quads past `%r_act_quads`, tail-only kept element, and `< k` kept),
        //    and independent input/output misalignment parity.
        let (rows, cols, top_k) = (3usize, 37usize, 9u32);
        let logits_f32: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let r = i / cols;
                let c = i % cols;
                if r == 0 && (c % 4 == 1) {
                    2.5 // ties spanning 9+ quads
                } else if r == 2 && c == cols - 1 {
                    10.0 // tail-only active element
                } else {
                    ((c * 13 + r * 7) % 23) as f32 * 0.25 - 2.0
                }
            })
            .collect();
        let keep_u8: Vec<u8> = (0..rows * cols)
            .map(|i| {
                let r = i / cols;
                let c = i % cols;
                if r == 0 {
                    u8::from(c < 20 || c == 36) // quads 5..8 all zero (`act_quads = 5`), tail c=36 active
                } else if r == 1 {
                    u8::from(c == 3 || c == 11 || c == 29) // fewer than top_k kept
                } else {
                    u8::from(c == cols - 1) // ONLY tail element kept (`act_quads = 0`)
                }
            })
            .collect();

        let oracle_masked = |vals: &[f32], keep: Option<&[u8]>| -> Vec<f32> {
            let mut out = vec![f32::NEG_INFINITY; vals.len()];
            for r in 0..rows {
                let mut cand: Vec<(f32, usize)> = (0..cols)
                    .filter(|&c| keep.is_none_or(|k| k[r * cols + c] != 0))
                    .map(|c| (vals[r * cols + c], c))
                    .collect();
                cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for &(v, c) in cand.iter().take(top_k as usize) {
                    out[r * cols + c] = v;
                }
            }
            out
        };

        for &(dt, has_keep) in &[
            (ReductionIoDType::F32, false),
            (ReductionIoDType::F32, true),
            (ReductionIoDType::Bf16, true),
        ] {
            let k = emit_top_k_mask_ptx(TopKMaskSpec {
                target_sm: sm,
                io_dtype: dt,
                top_k,
                emit_indices: false,
                emit_values: false,
                has_keep,
                mask_output: false,
                uses_pdl: false,
                threads_per_block: 64,
            })
            .unwrap();
            let eb = dt.element_bytes() as usize;
            let raw_in = match dt {
                ReductionIoDType::F32 => f32_bytes(&logits_f32),
                ReductionIoDType::Bf16 => bf16_bytes(&logits_f32),
                ReductionIoDType::F16 => unreachable!(),
            };
            let q_in: Vec<f32> = match dt {
                ReductionIoDType::F32 => logits_f32.clone(),
                ReductionIoDType::Bf16 => read_bf16s(&raw_in),
                ReductionIoDType::F16 => unreachable!(),
            };
            let want = oracle_masked(&q_in, has_keep.then_some(keep_u8.as_slice()));

            let run = |shift_in: usize, shift_out: usize| {
                let mut bufs = Vec::new();
                let mut params = Vec::new();
                let mut in_b = vec![0u8; shift_in];
                in_b.extend_from_slice(&raw_in);
                params.push((
                    "p_logits",
                    if shift_in > 0 { ParamVal::BufFrom(0, shift_in) } else { ParamVal::Buf(0) },
                ));
                bufs.push(in_b);
                if has_keep {
                    params.push(("p_keep", ParamVal::Buf(bufs.len())));
                    bufs.push(keep_u8.clone());
                }
                let out_idx = bufs.len();
                params.push((
                    "p_masked",
                    if shift_out > 0 {
                        ParamVal::BufFrom(out_idx, shift_out)
                    } else {
                        ParamVal::Buf(out_idx)
                    },
                ));
                bufs.push(vec![0u8; shift_out + rows * cols * eb]);
                params.push(("p_rows", ParamVal::U32(rows as u32)));
                params.push(("p_cols", ParamVal::U32(cols as u32)));
                let res = run_ptx_grid(
                    &k.ptx_text,
                    [rows as u32, 1],
                    k.threads_per_block,
                    k.smem_bytes,
                    &params,
                    bufs,
                );
                let slice = &res.buffers[out_idx][shift_out..];
                match dt {
                    ReductionIoDType::F32 => read_f32s(slice),
                    ReductionIoDType::Bf16 => read_bf16s(slice),
                    ReductionIoDType::F16 => unreachable!(),
                }
            };
            let al = run(0, 0);
            let mi = run(eb, 0);
            let mo = run(0, eb);
            assert_eq!(al, want, "radix masked logits oracle mismatch (dt={dt:?}, keep={has_keep})");
            assert_eq!(al, mi, "radix masked logits misaligned input drift");
            assert_eq!(al, mo, "radix masked logits misaligned output drift");
        }

        // 1b. Causal `-inf` upper-triangle fast-skip, Pass-0 run-length bin coalescing, Pass-2
        //     exact zero-barrier `L_P4_EXACT`, and `< top_k` finite `-inf` tie fallback (`L_P4V`),
        //     plus B300 512t `min_cta_per_sm == 2` (50% SM occupancy target).
        let k512 = emit_top_k_mask_ptx(TopKMaskSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::F32,
            top_k: 2048,
            emit_indices: false,
            emit_values: false,
            has_keep: false,
            mask_output: true,
            uses_pdl: false,
            threads_per_block: 512,
        })
        .unwrap();
        assert_eq!(
            k512.module.kernels[0].directives.minnctapersm,
            Some(2),
            "B300 512t radix Top-K must target 2 CTAs/SM (50% occ)"
        );

        let verify_causal = |c_rows: usize, c_cols: usize, c_k: u32, causal_logits: &[f32]| {
            for &mask_output in &[true, false] {
                let ck = emit_top_k_mask_ptx(TopKMaskSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::F32,
                    top_k: c_k,
                    emit_indices: false,
                    emit_values: false,
                    has_keep: false,
                    mask_output,
                    uses_pdl: false,
                    threads_per_block: 64,
                })
                .unwrap();
                let out_bytes = if mask_output { c_rows * c_cols } else { c_rows * c_cols * 4 };
                let res = run_ptx_grid(
                    &ck.ptx_text,
                    [c_rows as u32, 1],
                    ck.threads_per_block,
                    ck.smem_bytes,
                    &[
                        ("p_logits", ParamVal::Buf(0)),
                        ("p_masked", ParamVal::Buf(1)),
                        ("p_rows", ParamVal::U32(c_rows as u32)),
                        ("p_cols", ParamVal::U32(c_cols as u32)),
                    ],
                    vec![f32_bytes(causal_logits), vec![0u8; out_bytes]],
                );
                for r in 0..c_rows {
                    let mut order: Vec<(usize, u32)> = (0..c_cols)
                        .map(|c| {
                            let v = causal_logits[r * c_cols + c] + 0.0;
                            let key = if v.is_nan() {
                                u32::MAX
                            } else {
                                let b = v.to_bits();
                                if b >= 0x8000_0000 { !b } else { b ^ 0x8000_0000 }
                            };
                            (c, key)
                        })
                        .collect();
                    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut sel = vec![false; c_cols];
                    for &(c, _) in order.iter().take(c_k as usize) {
                        sel[c] = true;
                    }
                    if mask_output {
                        let want_u8: Vec<u8> = sel.iter().map(|&b| u8::from(b)).collect();
                        assert_eq!(&res.buffers[1][r * c_cols..(r + 1) * c_cols], want_u8.as_slice(), "causal mask cols={c_cols} row {r}");
                    } else {
                        let got = read_f32s(&res.buffers[1][r * c_cols * 4..(r + 1) * c_cols * 4]);
                        for c in 0..c_cols {
                            let exp = if sel[c] { causal_logits[r * c_cols + c] } else { f32::NEG_INFINITY };
                            if exp.is_nan() {
                                assert!(got[c].is_nan(), "causal masked cols={c_cols} row {r} col {c} expected NaN");
                            } else {
                                assert_eq!(got[c].to_bits(), exp.to_bits(), "causal masked cols={c_cols} row {r} col {c}");
                            }
                        }
                    }
                }
            }
        };

        // 16B-aligned multi-row matrix (`cols = 48`): every row keeps `%p_vec4 == true` so
        // vectorized causal `-inf` tail skipping runs on unique-pivot (`%p_exact`), tied,
        // `< k` finite (`%p_pzero == false`), and all-`-inf` (`act_quads == 0`) rows alike.
        let (c_rows, c_cols, c_k) = (4usize, 48usize, 7u32);
        let mut aligned_causal = vec![f32::NEG_INFINITY; c_rows * c_cols];
        for (c, slot) in aligned_causal.iter_mut().take(20).enumerate() {
            *slot = 1.0 + (c as f32) * 0.03125;
        }
        for c in 0..16 {
            aligned_causal[c_cols + c] = if c % 2 == 0 { 1.5 } else { 0.5 + (c as f32) * 0.01 };
        }
        for c in 0..4 {
            aligned_causal[2 * c_cols + c] = 2.0 - (c as f32) * 0.25;
        }
        // Row 3 stays all `-inf` (`act_quads == 0`).
        verify_causal(c_rows, c_cols, c_k, &aligned_causal);

        // Single 16B-aligned row of non-multiple width `cols = 43`: ONLY scalar tail cols 41..42
        // are non-`-inf` (`act_quads == 0` in vectorized loop, plus NaN ordering).
        let mut tail_only = vec![f32::NEG_INFINITY; 43];
        tail_only[41] = 5.0;
        tail_only[42] = f32::NAN;
        verify_causal(1, 43, 5, &tail_only);

        // 2. Hierarchical `ChunkedPrefixScan` 128-bit `v4.f32` loads (forward + reverse, Add + Affine,
        //    aligned + misaligned inputs, multiple-of-4 and non-multiple lengths).
        for &(op, reverse, exclusive, len) in &[
            (PrefixScanOp::Add, false, false, 32usize),
            (PrefixScanOp::Add, true, true, 35usize),
            (PrefixScanOp::Affine, false, false, 32usize),
            (PrefixScanOp::Affine, true, false, 32usize),
            (PrefixScanOp::Affine, true, false, 35usize),
        ] {
            let k = emit_chunked_prefix_scan_ptx(ChunkedPrefixScanSpec {
                target_sm: sm,
                op,
                exclusive,
                reverse,
                emit_chunk_totals: false,
                has_carry_in: false,
                uses_pdl: false,
                threads_per_block: 64,
            })
            .unwrap();
            let a_vals: Vec<f32> = (0..len).map(|i| 0.5 + ((i % 5) as f32) * 0.1).collect();
            let b_vals: Vec<f32> = (0..len).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
            let run = |shift: usize| {
                let mut bufs = Vec::new();
                let mut params = Vec::new();
                if matches!(op, PrefixScanOp::Affine) {
                    let mut ab = vec![0u8; shift];
                    ab.extend_from_slice(&f32_bytes(&a_vals));
                    params.push(("p_a", if shift > 0 { ParamVal::BufFrom(bufs.len(), shift) } else { ParamVal::Buf(bufs.len()) }));
                    bufs.push(ab);
                }
                let mut bb = vec![0u8; shift];
                bb.extend_from_slice(&f32_bytes(&b_vals));
                params.push(("p_b", if shift > 0 { ParamVal::BufFrom(bufs.len(), shift) } else { ParamVal::Buf(bufs.len()) }));
                bufs.push(bb);
                let oa_idx = if matches!(op, PrefixScanOp::Affine) {
                    let idx = bufs.len();
                    params.push(("p_out_a", ParamVal::Buf(idx)));
                    bufs.push(vec![0u8; len * 4]);
                    Some(idx)
                } else {
                    None
                };
                let ob_idx = bufs.len();
                params.push(("p_out_b", ParamVal::Buf(ob_idx)));
                bufs.push(vec![0u8; len * 4]);
                params.push(("p_rows", ParamVal::U32(1)));
                params.push(("p_len", ParamVal::U32(len as u32)));
                let res = run_ptx_grid(&k.ptx_text, [1, 1], k.threads_per_block, k.smem_bytes, &params, bufs);
                (oa_idx.map(|i| read_f32s(&res.buffers[i])), read_f32s(&res.buffers[ob_idx]))
            };
            let (al_a, al_b) = run(0);
            let (mi_a, mi_b) = run(4);
            assert_eq!(al_a, mi_a, "scan aligned vs misaligned p_a drift (op={op:?}, rev={reverse}, len={len})");
            assert_eq!(al_b, mi_b, "scan aligned vs misaligned p_b drift (op={op:?}, rev={reverse}, len={len})");
            // Independent f64 oracle check.
            let mut acc_a = 1.0f64;
            let mut acc_b = 0.0f64;
            for step in 0..len {
                let idx = if reverse { len - 1 - step } else { step };
                let (want_a, want_b) = if exclusive {
                    (acc_a, acc_b)
                } else {
                    match op {
                        PrefixScanOp::Add => (1.0, acc_b + f64::from(b_vals[idx])),
                        PrefixScanOp::Affine => (acc_a * f64::from(a_vals[idx]), acc_b * f64::from(a_vals[idx]) + f64::from(b_vals[idx])),
                        _ => unreachable!(),
                    }
                };
                if let Some(ref got_a) = al_a {
                    assert!((f64::from(got_a[idx]) - want_a).abs() < 1e-4, "scan a oracle mismatch at {idx}");
                }
                assert!((f64::from(al_b[idx]) - want_b).abs() < 1e-4, "scan b oracle mismatch at {idx}");
                match op {
                    PrefixScanOp::Add => acc_b += f64::from(b_vals[idx]),
                    PrefixScanOp::Affine => {
                        let a = f64::from(a_vals[idx]);
                        acc_a *= a;
                        acc_b = acc_b * a + f64::from(b_vals[idx]);
                    }
                    _ => unreachable!(),
                }
            }
        }

        // 3. Distinct CUPTI symbols across `threads_per_block` for both radix and frontier TopKMask.
        for emit_iv in [false, true] {
            let base = TopKMaskSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                top_k: 32,
                emit_indices: emit_iv,
                emit_values: emit_iv,
                has_keep: false,
                mask_output: false,
                uses_pdl: false,
                threads_per_block: 64,
            };
            assert_ne!(
                emit_top_k_mask_ptx(base).unwrap().module.kernels[0].name,
                emit_top_k_mask_ptx(TopKMaskSpec { threads_per_block: 128, ..base })
                    .unwrap()
                    .module
                    .kernels[0]
                    .name,
                "threads_per_block must disambiguate topk symbol (emit_iv={emit_iv})"
            );
        }
    }

    #[test]
    fn int_and_extrema_chunked_scans_cover_2d_3d_nan_signed_overflow_and_audit() {
        use crate::codegen::machine::launch::run_ptx_grid;

        let sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();

        // 1. `validate_scan_mode` rejects unsupported (op, mode, terms) combinations.
        assert!(validate_scan_mode(PrefixScanOp::LogSumExp, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }, ScanTerms::default()).is_err());
        assert!(validate_scan_mode(PrefixScanOp::Affine, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Spec }, ScanTerms::default()).is_err());
        assert!(validate_scan_mode(PrefixScanOp::Mul, ScanMode { dtype: ScanDType::F32, ext: ScanExtOp::Max }, ScanTerms::default()).is_err());
        assert!(validate_scan_mode(PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }, ScanTerms::new(0.5, false, false).unwrap()).is_err());
        assert!(validate_scan_mode(PrefixScanOp::Add, ScanMode { dtype: ScanDType::F32, ext: ScanExtOp::Min }, ScanTerms::new(1.0, true, false).unwrap()).is_err());

        let combine_word = |op: PrefixScanOp, mode: ScanMode, a: u32, b: u32| -> u32 {
            match (mode.dtype, mode.ext, op) {
                (ScanDType::S32 | ScanDType::U32, ScanExtOp::Spec, PrefixScanOp::Add) => a.wrapping_add(b),
                (ScanDType::S32 | ScanDType::U32, ScanExtOp::Spec, PrefixScanOp::Mul) => a.wrapping_mul(b),
                (ScanDType::S32, ScanExtOp::Max, _) => (a as i32).max(b as i32) as u32,
                (ScanDType::S32, ScanExtOp::Min, _) => (a as i32).min(b as i32) as u32,
                (ScanDType::U32, ScanExtOp::Max, _) => a.max(b),
                (ScanDType::U32, ScanExtOp::Min, _) => a.min(b),
                (ScanDType::F32, ScanExtOp::Max, _) => {
                    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                    if fa.is_nan() || fb.is_nan() {
                        0x7fff_ffff
                    } else if fa == 0.0 && fb == 0.0 {
                        if a == 0 || b == 0 { 0 } else { (-0.0f32).to_bits() }
                    } else {
                        fa.max(fb).to_bits()
                    }
                }
                (ScanDType::F32, ScanExtOp::Min, _) => {
                    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                    if fa.is_nan() || fb.is_nan() {
                        0x7fff_ffff
                    } else if fa == 0.0 && fb == 0.0 {
                        if a == (-0.0f32).to_bits() || b == (-0.0f32).to_bits() {
                            (-0.0f32).to_bits()
                        } else {
                            0
                        }
                    } else {
                        fa.min(fb).to_bits()
                    }
                }
                _ => unreachable!(),
            }
        };
        let identity_word = |op: PrefixScanOp, mode: ScanMode| -> u32 {
            match (mode.dtype, mode.ext, op) {
                (ScanDType::S32 | ScanDType::U32, ScanExtOp::Spec, PrefixScanOp::Add) => 0,
                (ScanDType::S32 | ScanDType::U32, ScanExtOp::Spec, PrefixScanOp::Mul) => 1,
                (ScanDType::S32, ScanExtOp::Max, _) => i32::MIN as u32,
                (ScanDType::S32, ScanExtOp::Min, _) => i32::MAX as u32,
                (ScanDType::U32, ScanExtOp::Max, _) => 0,
                (ScanDType::U32, ScanExtOp::Min, _) => u32::MAX,
                (ScanDType::F32, ScanExtOp::Max, _) => f32::NEG_INFINITY.to_bits(),
                (ScanDType::F32, ScanExtOp::Min, _) => f32::INFINITY.to_bits(),
                _ => unreachable!(),
            }
        };
        let words_to_bytes = |ws: &[u32]| -> Vec<u8> { ws.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let bytes_to_words = |bs: &[u8]| -> Vec<u32> {
            bs.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
        };

        // 2. 2-D row scans across all 10 new (op, dtype, ext) combinations: wrapping S32/U32
        //    Add/Mul, signed-vs-unsigned 0x8000_0000 extrema, F32 Max/Min with -0.0/+0.0 & NaN,
        //    multi-tile (`len = 135 > tile = 128`), aligned & misaligned (`shift = 4`).
        let rows = 2usize;
        let len = 135usize;
        let tile = 128usize;
        let ntiles = len.div_ceil(tile);
        let row_cases: &[(PrefixScanOp, ScanMode, bool, bool)] = &[
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }, false, false),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }, true, true),
            (PrefixScanOp::Mul, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }, false, true),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Max }, false, false),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Min }, true, false),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Spec }, false, true),
            (PrefixScanOp::Mul, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Spec }, true, false),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Max }, false, false),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Min }, true, true),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::F32, ext: ScanExtOp::Max }, false, false),
            (PrefixScanOp::Add, ScanMode { dtype: ScanDType::F32, ext: ScanExtOp::Min }, true, false),
        ];
        let make_spec = |op, exclusive, reverse| ChunkedPrefixScanSpec {
            target_sm: sm,
            op,
            exclusive,
            reverse,
            emit_chunk_totals: true,
            has_carry_in: true,
            uses_pdl: false,
            threads_per_block: 32,
        };
        for &(op, mode, reverse, exclusive) in row_cases {
            let spec = make_spec(op, exclusive, reverse);
            let kernel = emit_chunked_prefix_scan_ptx_with_mode(spec, mode, facts)
                .unwrap_or_else(|e| panic!("emit 2D scan {op:?} {mode:?}: {e}"));
            let mut input = vec![0u32; rows * len];
            let mut carry = vec![0u32; rows * ntiles];
            if mode.dtype.is_int() {
                for (i, slot) in input.iter_mut().enumerate() {
                    *slot = match i % 7 {
                        0 => 0x8000_0000, // i32::MIN vs 2^31 u32
                        1 => 0x7fff_ffff, // i32::MAX (triggers wrapping add/mul)
                        2 => (-3i32) as u32,
                        3 => 5,
                        4 => 0xffff_fffe,
                        5 => 2,
                        _ => (i as u32).wrapping_mul(3).wrapping_sub(11),
                    };
                }
                for (i, slot) in carry.iter_mut().enumerate() {
                    *slot = if matches!(op, PrefixScanOp::Mul) { 3 + i as u32 } else { (i as u32).wrapping_sub(2) };
                }
            } else {
                for (i, slot) in input.iter_mut().enumerate() {
                    *slot = match i % 9 {
                        0 => (-0.0f32).to_bits(),
                        1 => 0.0f32.to_bits(),
                        2 => (-2.5f32).to_bits(),
                        3 => 1.25f32.to_bits(),
                        _ => (((i % 11) as f32) - 5.0).to_bits(),
                    };
                }
                // Inject NaN near the end of row 1 to verify NaN propagation (`max.NaN`/`min.NaN`).
                input[len + 130] = f32::NAN.to_bits();
                for (i, slot) in carry.iter_mut().enumerate() {
                    *slot = if i == 0 {
                        identity_word(op, mode)
                    } else if mode.ext == ScanExtOp::Max {
                        (-0.0f32).to_bits()
                    } else {
                        0.0f32.to_bits()
                    };
                }
            }
            for shift in [0usize, 4usize] {
                let mut b_buf = vec![0u8; shift];
                b_buf.extend_from_slice(&words_to_bytes(&input));
                let c_buf = words_to_bytes(&carry);
                let out_buf = vec![0xa5u8; shift + rows * len * 4];
                let tot_buf = vec![0xa5u8; rows * ntiles * 4];
                let args = [
                    ("p_b", if shift > 0 { ParamVal::BufFrom(0, shift) } else { ParamVal::Buf(0) }),
                    ("p_carry_b", ParamVal::Buf(1)),
                    ("p_out_b", if shift > 0 { ParamVal::BufFrom(2, shift) } else { ParamVal::Buf(2) }),
                    ("p_tot_b", ParamVal::Buf(3)),
                    ("p_rows", ParamVal::U32(rows as u32)),
                    ("p_len", ParamVal::U32(len as u32)),
                ];
                let res = run_ptx_grid(
                    &kernel.ptx_text,
                    [rows as u32, ntiles as u32],
                    kernel.threads_per_block,
                    kernel.smem_bytes,
                    &args,
                    vec![b_buf, c_buf, out_buf, tot_buf],
                );
                let got_out = bytes_to_words(&res.buffers[2][shift..]);
                let got_tot = bytes_to_words(&res.buffers[3]);
                for r in 0..rows {
                    for t in 0..ntiles {
                        let start = t * tile;
                        let end = (start + tile).min(len);
                        let mut acc = carry[r * ntiles + t];
                        for k in start..end {
                            let idx = r * len + if reverse { len - 1 - k } else { k };
                            let prior = acc;
                            acc = combine_word(op, mode, acc, input[idx]);
                            let want = if exclusive { prior } else { acc };
                            let actual = got_out[idx];
                            if mode.dtype == ScanDType::F32 && f32::from_bits(want).is_nan() {
                                assert!(f32::from_bits(actual).is_nan(), "expected NaN at ({r},{k})");
                            } else {
                                assert_eq!(
                                    actual, want,
                                    "2D scan mismatch {op:?} {mode:?} rev={reverse} excl={exclusive} shift={shift} ({r},{k}): {actual:#010x} vs {want:#010x}"
                                );
                            }
                        }
                        let want_t = acc;
                        let actual_t = got_tot[r * ntiles + t];
                        if mode.dtype == ScanDType::F32 && f32::from_bits(want_t).is_nan() {
                            assert!(f32::from_bits(actual_t).is_nan(), "expected NaN total at ({r},{t})");
                        } else {
                            assert_eq!(actual_t, want_t, "2D scan total mismatch {op:?} {mode:?} ({r},{t})");
                        }
                    }
                }
            }
        }

        // 3. 3-D channel scans across v1 (`35`), v2 (`70`), and v4 (`132`) channel widths.
        for &(channels, op, mode, reverse, exclusive) in &[
            (35usize, PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }, false, false),
            (70usize, PrefixScanOp::Add, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Max }, true, true),
            (132usize, PrefixScanOp::Add, ScanMode { dtype: ScanDType::F32, ext: ScanExtOp::Min }, false, false),
        ] {
            let len_3d = 131usize;
            let ntiles_3d = len_3d.div_ceil(tile);
            let terms = ScanTerms::default().for_channels(channels as u64);
            let spec = make_spec(op, exclusive, reverse);
            let kernel = emit_channel_scan_with_mode(spec, mode, terms, facts)
                .expect("emit 3D channel scan with mode");
            let n = rows * len_3d * channels;
            let slots = rows * ntiles_3d * channels;
            let input: Vec<u32> = (0..n)
                .map(|i| {
                    if mode.dtype.is_int() {
                        if i % 13 == 0 { 0x8000_0000 } else { (i as u32).wrapping_mul(7).wrapping_sub(19) }
                    } else if i % 29 == 0 {
                        (-0.0f32).to_bits()
                    } else if i == n - 3 {
                        f32::NAN.to_bits()
                    } else {
                        (((i % 17) as f32) - 8.0).to_bits()
                    }
                })
                .collect();
            let carry: Vec<u32> = (0..slots)
                .map(|i| if mode.dtype.is_int() { (i as u32) & 15 } else { 0.0f32.to_bits() })
                .collect();
            let x_div = 32 * u32::from(terms.vec_lanes());
            let grid = [channels.div_ceil(x_div as usize) as u32, ntiles_3d as u32, rows as u32];
            let args = [
                ("p_b", ParamVal::Buf(0)),
                ("p_carry_b", ParamVal::Buf(1)),
                ("p_out_b", ParamVal::Buf(2)),
                ("p_tot_b", ParamVal::Buf(3)),
                ("p_rows", ParamVal::U32(rows as u32)),
                ("p_len", ParamVal::U32(len_3d as u32)),
                ("p_channels", ParamVal::U32(channels as u32)),
            ];
            let res = run_ptx_grid_3d(
                &kernel.ptx_text,
                grid,
                kernel.threads_per_block,
                kernel.smem_bytes,
                &args,
                vec![words_to_bytes(&input), words_to_bytes(&carry), vec![0xa5; n * 4], vec![0xa5; slots * 4]],
            );
            let got_out = bytes_to_words(&res.buffers[2]);
            let got_tot = bytes_to_words(&res.buffers[3]);
            for s in 0..slots {
                let (r, t, c) = (s / channels / ntiles_3d, s / channels % ntiles_3d, s % channels);
                let mut acc = carry[s];
                for k in t * tile..((t + 1) * tile).min(len_3d) {
                    let tok = if reverse { len_3d - 1 - k } else { k };
                    let idx = (r * len_3d + tok) * channels + c;
                    let prior = acc;
                    acc = combine_word(op, mode, acc, input[idx]);
                    let want = if exclusive { prior } else { acc };
                    if mode.dtype == ScanDType::F32 && f32::from_bits(want).is_nan() {
                        assert!(f32::from_bits(got_out[idx]).is_nan());
                    } else {
                        assert_eq!(got_out[idx], want, "3D channel scan mismatch ch={channels} {mode:?} ({r},{k},{c})");
                    }
                }
                if mode.dtype == ScanDType::F32 && f32::from_bits(acc).is_nan() {
                    assert!(f32::from_bits(got_tot[s]).is_nan());
                } else {
                    assert_eq!(got_tot[s], acc, "3D channel scan total mismatch ch={channels} {mode:?} s={s}");
                }
            }
        }
    }
}
