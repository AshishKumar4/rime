//! Stage 4 High-Occupancy `top_k_mask` & Hierarchical Chunked Prefix Scan (`Add`, `Mul`,
//! `LogSumExp`, and linear-recurrence `Affine` `(a, b) ∘ (a', b') = (a*a', a'*b + b')`, inclusive/
//! exclusive, forward/reverse, multi-tile carry-in/carry-out) Direct PTX Emitters (`sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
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
    emit_warp_argmax_key_idx, finalize_planned_row_kernel, io_to_buffer_dtype, plain_row_abi,
    plan_row_kernel,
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

pub const RADIX_KEY_CACHE_ELEMS: u32 = 8192;

/// Single source of truth for `TopKMask` launch SMEM and residency across planning, pricing,
/// and PTX emission. Reserves the 32 KiB SMEM row-key cache only for mask-only radix launches
/// whose known row width is eligible (`0` = unknown runtime width, or `<= 8192 && % 4 == 0`).
pub(crate) fn derive_top_k_mask_layout(
    spec: TopKMaskSpec,
    row_width_hint: u32,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, bool), RowSpecError> {
    let mut plan = validate_top_k_mask_spec(spec, facts)?;
    let width_eligible = row_width_hint == 0
        || (row_width_hint <= RADIX_KEY_CACHE_ELEMS && row_width_hint.is_multiple_of(4));
    let mut has_key_cache = false;
    if !spec.emit_indices
        && !spec.emit_values
        && spec.mask_output
        && spec.top_k < RADIX_KEY_CACHE_ELEMS
        && width_eligible
    {
        let cand_off = plan.reduce_scratch_bytes + 8352;
        let with_cache = align_up(cand_off + RADIX_KEY_CACHE_ELEMS * 4, 128);
        if with_cache <= facts.max_smem_bytes {
            plan.total_smem_bytes = with_cache;
            plan.stage_smem_bytes = with_cache - plan.reduce_scratch_bytes;
            let fits_two = with_cache <= facts.max_smem_bytes / 2
                && plan.threads_per_block <= 512
                && plan.threads_per_block * 2 <= facts.resident_threads
                && TOPK_RADIX_REGISTERS <= facts.block_registers / (plan.threads_per_block * 2);
            plan.min_cta_per_sm = if fits_two { 2 } else { 1 };
            has_key_cache = true;
        }
    }
    Ok((plan, has_key_cache))
}

fn plan_top_k_mask_inner(
    spec: TopKMaskSpec,
    row_width_hint: u32,
    facts: NvidiaTargetFacts,
) -> Result<(RowLaunchPlan, bool, PlannedRowKernel), RowSpecError> {
    let (plan, has_key_cache) = derive_top_k_mask_layout(spec, row_width_hint, facts)?;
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
    Ok((plan, has_key_cache, planned))
}

/// Plans a Stage 4 Top-K logit/mask kernel with an optional known row width (`0` = dynamic).
pub fn plan_top_k_mask_with_width(
    spec: TopKMaskSpec,
    row_width_hint: u32,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_top_k_mask_inner(spec, row_width_hint, facts).map(|(_, _, planned)| planned)
}

/// Plans a Stage 4 Top-K logit/mask kernel without emitting PTX or auditing.
pub fn plan_top_k_mask_with_facts(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_top_k_mask_with_width(spec, 0, facts)
}

/// Emits high-occupancy Top-K logit/mask kernel using caller-supplied hardware facts.
pub fn emit_top_k_mask_ptx_with_facts(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    emit_top_k_mask_ptx_with_width(spec, 0, facts)
}

/// Emits high-occupancy Top-K logit/mask kernel with an optional known row width (`0` = dynamic).
pub fn emit_top_k_mask_ptx_with_width(
    spec: TopKMaskSpec,
    row_width_hint: u32,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, has_key_cache, planned) = plan_top_k_mask_inner(spec, row_width_hint, facts)?;
    if !spec.emit_indices && !spec.emit_values {
        return emit_top_k_mask_radix_ptx(spec, facts, plan, has_key_cache, planned);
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
    body.push("// Stage 4 high-occupancy streaming Top-K logit mask kernel".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_in, [p_logits];".into());
    body.push("cvta.to.global.u64 %rd_in, %rd_in;".into());
    if spec.has_keep {
        body.push("ld.param.u64 %rd_keep, [p_keep];".into());
        body.push("cvta.to.global.u64 %rd_keep, %rd_keep;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_masked];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    if spec.emit_indices {
        body.push("ld.param.u64 %rd_idx, [p_indices];".into());
        body.push("cvta.to.global.u64 %rd_idx, %rd_idx;".into());
    }
    if spec.emit_values {
        body.push("ld.param.u64 %rd_val, [p_values];".into());
        body.push("cvta.to.global.u64 %rd_val, %rd_val;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows;".into());
    body.push("@%p_oob bra L_exit;".into());
    body.push(format!("setp.lt.u32 %p_oob, %r_cols, {top_k};"));
    body.push("@%p_oob bra L_exit;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_lane0, %r_lane, 0;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());

    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_b, %rd_row_el, {eb};"));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_row_b;".into());
    if spec.has_keep {
        body.push("add.u64 %rd_keep_row, %rd_keep, %rd_row_el;".into());
    }
    if spec.mask_output {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_el;".into());
    } else {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_b;".into());
    }

    body.push("mov.u64 %rd_smem, smem_row;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_wkey_base, %r_smem_base, {warp_key_off};"));
    body.push(format!("add.u32 %r_widx_base, %r_smem_base, {warp_idx_off};"));
    body.push(format!("add.u32 %r_fr_base, %r_smem_base, {frontier_off};"));

    // Register-resident cache when `cols <= 8 * threads`: reads `in`/`keep` from global ONCE,
    // computes order-preserving keys once into `%r_ck0..%r_ck7`, and reuses them across all
    // `top_k` selection rounds and Pass 2 masking with zero global re-reads.
    const REG_CACHE: u32 = 8;
    body.push(format!("setp.le.u32 %p_cached, %r_cols, {};", REG_CACHE * threads));
    body.push("@!%p_cached bra L_CACHE_DONE;".into());
    for i in 0..REG_CACHE {
        let base = i * threads;
        body.push(format!("add.u32 %r_c, %r_tid, {base};"));
        body.push("setp.lt.u32 %p_cdone, %r_c, %r_cols;".into());
        body.push(format!("mov.u32 %r_ck{i}, 0;"));
        if !spec.mask_output {
            body.push(format!("mov.f32 %f_c{i}, 0fff800000;"));
        }
        body.push(format!("@!%p_cdone bra L_CF_{i};"));
        if spec.has_keep {
            body.push("cvt.u64.u32 %rd_off, %r_c; add.u64 %rd_ptr, %rd_keep_row, %rd_off;".into());
            body.push("ld.global.u8 %r_kv, [%rd_ptr]; setp.ne.u32 %p_keep, %r_kv, 0;".into());
            body.push(format!("@!%p_keep bra L_CF_{i};"));
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb};"));
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_off;".into());
        let val_dst = if spec.mask_output { "%f_v".to_string() } else { format!("%f_c{i}") };
        emit_scalar_load_to_f32(&mut body, &val_dst, "%rd_ptr", spec.io_dtype);
        emit_f32_order_key_u32(&mut body, &format!("%r_ck{i}"), &val_dst);
        body.push(format!("L_CF_{i}:"));
    }
    body.push("L_CACHE_DONE:".into());

    // Pass 1: O(V*K) exact streaming top-K using deterministic IEEE-754 order-preserving `u32`
    // keys (NaN > +inf > finite > -inf > forbidden(0), -0.0 == +0.0, lowest-index tie break).
    body.push("mov.u32 %r_prev_key, 0xffffffff;".into());
    body.push("mov.u32 %r_prev_idx, 0xffffffff;".into());
    body.push("mov.u32 %r_k, 0;".into());
    body.push("L_K:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {top_k};"));
    body.push("@%p_kdone bra L_K_DONE;".into());
    body.push("setp.gt.u32 %p_has_prev, %r_k, 0;".into());
    body.push("mov.u32 %r_best_key, 0;".into());
    body.push("mov.u32 %r_best, 0xffffffff;".into());
    body.push("@!%p_cached bra L_SCAN_G;".into());
    for i in 0..REG_CACHE {
        let base = i * threads;
        body.push(format!("add.u32 %r_c, %r_tid, {base};"));
        body.push(format!("setp.eq.u32 %p_cdone, %r_ck{i}, 0;"));
        body.push(format!("@%p_cdone bra L_SC_{i};"));
        body.push(format!("mov.u32 %r_key, %r_ck{i};"));
        body.push(format!("@!%p_has_prev bra L_SE_{i};"));
        body.push("setp.lt.u32 %p_elig, %r_key, %r_prev_key;".into());
        body.push("setp.eq.u32 %p_eq, %r_key, %r_prev_key;".into());
        body.push("setp.gt.u32 %p_lti, %r_c, %r_prev_idx;".into());
        body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
        body.push("or.pred %p_elig, %p_elig, %p_eq;".into());
        body.push(format!("@!%p_elig bra L_SC_{i};"));
        body.push(format!("L_SE_{i}:"));
        body.push("setp.gt.u32 %p_gt, %r_key, %r_best_key;".into());
        body.push("setp.eq.u32 %p_eq, %r_key, %r_best_key;".into());
        body.push("setp.lt.u32 %p_lti, %r_c, %r_best;".into());
        body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
        body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
        body.push("selp.u32 %r_best_key, %r_key, %r_best_key, %p_gt;".into());
        body.push("selp.u32 %r_best, %r_c, %r_best, %p_gt;".into());
        body.push(format!("L_SC_{i}:"));
    }
    body.push("bra L_SCAN_END;".into());
    body.push("L_SCAN_G:".into());
    body.push("mov.u32 %r_c, %r_tid;".into());
    body.push("L_SCAN:".into());
    body.push("setp.ge.u32 %p_cdone, %r_c, %r_cols;".into());
    body.push("@%p_cdone bra L_SCAN_END;".into());
    if spec.has_keep {
        body.push("cvt.u64.u32 %rd_off, %r_c; add.u64 %rd_ptr, %rd_keep_row, %rd_off;".into());
        body.push("ld.global.u8 %r_kv, [%rd_ptr]; setp.ne.u32 %p_keep, %r_kv, 0;".into());
        body.push("@!%p_keep bra L_SCAN_NEXT;".into());
    }
    body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    body.push("@!%p_has_prev bra L_ELIG_OK;".into());
    body.push("setp.lt.u32 %p_elig, %r_key, %r_prev_key;".into());
    body.push("setp.eq.u32 %p_eq, %r_key, %r_prev_key;".into());
    body.push("setp.gt.u32 %p_lti, %r_c, %r_prev_idx;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
    body.push("or.pred %p_elig, %p_elig, %p_eq;".into());
    body.push("@!%p_elig bra L_SCAN_NEXT;".into());
    body.push("L_ELIG_OK:".into());
    body.push("setp.gt.u32 %p_gt, %r_key, %r_best_key;".into());
    body.push("setp.eq.u32 %p_eq, %r_key, %r_best_key;".into());
    body.push("setp.lt.u32 %p_lti, %r_c, %r_best;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
    body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
    body.push("selp.u32 %r_best_key, %r_key, %r_best_key, %p_gt;".into());
    body.push("selp.u32 %r_best, %r_c, %r_best, %p_gt;".into());
    body.push("L_SCAN_NEXT:".into());
    body.push(format!("add.u32 %r_c, %r_c, {threads};"));
    body.push("bra L_SCAN;".into());
    body.push("L_SCAN_END:".into());

    emit_warp_argmax_key_idx(&mut body, "%r_best_key", "%r_best", "%r_peer_key", "%r_peer");
    body.push("@!%p_lane0 bra L_W_SKIP;".into());
    body.push("shl.b32 %r_soff, %r_warp, 2;".into());
    body.push("add.u32 %r_saddr, %r_wkey_base, %r_soff;".into());
    body.push("st.shared.u32 [%r_saddr], %r_best_key;".into());
    body.push("add.u32 %r_saddr, %r_widx_base, %r_soff;".into());
    body.push("st.shared.u32 [%r_saddr], %r_best;".into());
    body.push("L_W_SKIP:".into());
    body.push("bar.sync 0;".into());

    // Thread 0 resolves cross-warp winner, broadcasts updated frontier, and stores original value.
    body.push("@!%p_t0 bra L_K_NEXT;".into());
    body.push("mov.u32 %r_best_key, 0;".into());
    body.push("mov.u32 %r_best, 0xffffffff;".into());
    for w in 0..warps {
        let woff = w * 4;
        body.push(format!("ld.shared.u32 %r_peer_key, [%r_wkey_base + {woff}];"));
        body.push(format!("ld.shared.u32 %r_peer, [%r_widx_base + {woff}];"));
        body.push("setp.gt.u32 %p_gt, %r_peer_key, %r_best_key;".into());
        body.push("setp.eq.u32 %p_eq, %r_peer_key, %r_best_key;".into());
        body.push("setp.lt.u32 %p_lti, %r_peer, %r_best;".into());
        body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
        body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
        body.push("selp.u32 %r_best_key, %r_peer_key, %r_best_key, %p_gt;".into());
        body.push("selp.u32 %r_best, %r_peer, %r_best, %p_gt;".into());
    }
    body.push("st.shared.u32 [%r_fr_base], %r_best_key;".into());
    body.push("st.shared.u32 [%r_fr_base + 4], %r_best;".into());
    if spec.emit_indices {
        body.push(format!("mul.wide.u32 %rd_off, %r_row, {top_k};"));
        body.push("cvt.u64.u32 %rd_ptr, %r_k;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_idx, %rd_off;".into());
        body.push("st.global.u32 [%rd_ptr], %r_best;".into());
    }
    if spec.emit_values {
        body.push("mov.f32 %f_v, 0fff800000;".into());
        body.push("setp.eq.u32 %p_gt, %r_best, 0xffffffff;".into());
        body.push("@%p_gt bra L_VAL_PAD;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_best, {eb};"));
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("L_VAL_PAD:".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_row, {top_k};"));
        body.push("cvt.u64.u32 %rd_ptr, %r_k;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
        body.push(format!("mul.lo.u64 %rd_off, %rd_off, {eb};"));
        body.push("add.u64 %rd_ptr, %rd_val, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_v", spec.io_dtype);
    }
    body.push("L_K_NEXT:".into());
    body.push("bar.sync 0;".into());
    body.push("ld.shared.u32 %r_prev_key, [%r_fr_base];".into());
    body.push("ld.shared.u32 %r_prev_idx, [%r_fr_base + 4];".into());
    body.push("add.u32 %r_k, %r_k, 1;".into());
    body.push("bra L_K;".into());

    // Pass 2: O(V) exact total-order mask using the K-th winner `(prev_key, prev_idx)`.
    body.push("L_K_DONE:".into());
    body.push("@!%p_cached bra L_MASK_G;".into());
    for i in 0..REG_CACHE {
        let base = i * threads;
        body.push(format!("add.u32 %r_c, %r_tid, {base};"));
        body.push("setp.lt.u32 %p_cdone, %r_c, %r_cols;".into());
        body.push(format!("@!%p_cdone bra L_MC_{i};"));
        body.push(format!("mov.u32 %r_key, %r_ck{i};"));
        body.push("setp.gt.u32 %p_gt, %r_key, %r_prev_key;".into());
        body.push("setp.eq.u32 %p_eq, %r_key, %r_prev_key;".into());
        body.push("setp.le.u32 %p_lti, %r_c, %r_prev_idx;".into());
        body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
        body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
        body.push("setp.eq.u32 %p_eq, %r_prev_idx, 0xffffffff;".into());
        body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
        if spec.has_keep {
            body.push("setp.ne.u32 %p_keep, %r_key, 0;".into());
            body.push("and.pred %p_gt, %p_gt, %p_keep;".into());
        }
        if spec.mask_output {
            body.push("selp.u32 %r_mbyte, 1, 0, %p_gt;".into());
            body.push("cvt.u64.u32 %rd_koff, %r_c; add.u64 %rd_ptr, %rd_out_row, %rd_koff;".into());
            body.push("st.global.u8 [%rd_ptr], %r_mbyte;".into());
        } else {
            body.push(format!("selp.f32 %f_out, %f_c{i}, 0fff800000, %p_gt;"));
            body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb};"));
            body.push("add.u64 %rd_ptr, %rd_out_row, %rd_off;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_out", spec.io_dtype);
        }
        body.push(format!("L_MC_{i}:"));
    }
    body.push("bra L_exit;".into());
    body.push("L_MASK_G:".into());
    body.push("mov.u32 %r_c, %r_tid;".into());
    body.push("L_MASK:".into());
    body.push("setp.ge.u32 %p_cdone, %r_c, %r_cols;".into());
    body.push("@%p_cdone bra L_exit;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    if spec.has_keep {
        body.push("cvt.u64.u32 %rd_koff, %r_c; add.u64 %rd_ptr, %rd_keep_row, %rd_koff;".into());
        body.push("ld.global.u8 %r_kv, [%rd_ptr]; setp.ne.u32 %p_keep, %r_kv, 0;".into());
        body.push("mov.u32 %r_key, 0; @!%p_keep bra L_MKEY_RDY;".into());
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
        body.push("L_MKEY_RDY:".into());
    } else {
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    }
    body.push("setp.gt.u32 %p_gt, %r_key, %r_prev_key;".into());
    body.push("setp.eq.u32 %p_eq, %r_key, %r_prev_key;".into());
    body.push("setp.le.u32 %p_lti, %r_c, %r_prev_idx;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
    body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
    body.push("setp.eq.u32 %p_eq, %r_prev_idx, 0xffffffff;".into());
    body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
    if spec.has_keep {
        body.push("and.pred %p_gt, %p_gt, %p_keep;".into());
    }
    if spec.mask_output {
        body.push("selp.u32 %r_mbyte, 1, 0, %p_gt;".into());
        body.push("cvt.u64.u32 %rd_koff, %r_c; add.u64 %rd_ptr, %rd_out_row, %rd_koff;".into());
        body.push("st.global.u8 [%rd_ptr], %r_mbyte;".into());
    } else {
        body.push("selp.f32 %f_out, %f_v, 0fff800000, %p_gt;".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_out", spec.io_dtype);
    }
    body.push(format!("add.u32 %r_c, %r_c, {threads};"));
    body.push("bra L_MASK;".into());

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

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

    finalize_planned_row_kernel(
        Emitter::TopKMask,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
    )
}

/// Emits `O(V)` 3-pass 11/11/10-bit SMEM radix-select Top-K + warp-ballot lowest-index tie cutoff
/// (4 streaming passes for ANY `K` from `1` to `V`, including `K = 2048` at `V = 131072`).
fn emit_top_k_mask_radix_ptx(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
    plan: RowLaunchPlan,
    has_key_cache: bool,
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
    // indexed via `tid * slots_per_thread + slot`, statically race-free for every legal CTA width.
    let slots_per_thread = (2048 / threads).max(1);

    let spec_key = format!(
        "rime_rows_topk_radix_k{top_k}_t{threads}_{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.has_keep { "_keep" } else { "" },
        if spec.mask_output { "_u8" } else { "" },
        if has_key_cache { "_kc8k" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_topk_radix_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 O(V) 3-pass 11/11/10-bit SMEM radix-select Top-K + warp-ballot tie cutoff".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_in, [p_logits]; cvta.to.global.u64 %rd_in, %rd_in;".into());
    if spec.has_keep {
        body.push("ld.param.u64 %rd_keep, [p_keep]; cvta.to.global.u64 %rd_keep, %rd_keep;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_masked]; cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_cols, [p_cols];".into());
    body.push("mov.u32 %r_row, %ctaid.x; setp.ge.u32 %p_oob, %r_row, %r_rows; @%p_oob bra L_exit;".into());
    body.push(format!("setp.lt.u32 %p_oob, %r_cols, {top_k}; @%p_oob bra L_exit;"));
    body.push("mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_w0, %r_warp, 0; setp.eq.u32 %p_lane0, %r_lane, 0; setp.eq.u32 %p_t0, %r_tid, 0;".into());

    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_cols;".into());
    body.push(format!("mul.lo.u64 %rd_row_b, %rd_row_el, {eb};"));
    body.push("add.u64 %rd_in_row, %rd_in, %rd_row_b;".into());
    if spec.has_keep {
        body.push("add.u64 %rd_keep_row, %rd_keep, %rd_row_el;".into());
    }
    if spec.mask_output {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_el;".into());
    } else {
        body.push("add.u64 %rd_out_row, %rd_out, %rd_row_b;".into());
    }

    body.push("mov.u64 %rd_smem, smem_row; cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_hist_base, %r_smem_base, {hist_off};"));
    body.push(format!("add.u32 %r_warp_base, %r_smem_base, {warp_off};"));
    body.push(format!("add.u32 %r_state_base, %r_smem_base, {state_off};"));
    body.push(format!("add.u32 %r_cand_base, %r_smem_base, {cand_off};"));

    body.push("mov.u32 %r_prefix, 0;".into());
    body.push(format!("mov.u32 %r_rem_k, {top_k};"));
    body.push("mov.u32 %r_cidx, 0;".into());
    body.push("setp.ne.u32 %p_exact, %r_tid, %r_tid;".into());
    body.push("setp.ne.u32 %p_smem_p2, %r_tid, %r_tid;".into());
    // Check 4-element alignment for vectorized `keep`/`in`/`out` fast paths.
    let in_align_mask = eb * 4 - 1;
    body.push(format!("cvt.u32.u64 %r_tmp, %rd_in_row; and.b32 %r_tmp, %r_tmp, {in_align_mask};"));
    body.push("setp.eq.u32 %p_vec4, %r_tmp, 0;".into());
    if spec.has_keep {
        body.push("cvt.u32.u64 %r_tmp, %rd_keep_row; and.b32 %r_tmp, %r_tmp, 3;".into());
        body.push("setp.eq.u32 %p_done, %r_tmp, 0; and.pred %p_vec4, %p_vec4, %p_done;".into());
    }
    body.push("and.b32 %r_vcols, %r_cols, 0xfffffffc;".into());
    body.push("selp.u32 %r_vcols, %r_vcols, 0, %p_vec4;".into());
    body.push("shr.u32 %r_vquads, %r_vcols, 2;".into());
    body.push("mov.u32 %r_act_quads, %r_vquads;".into());

    if has_key_cache {
        // Fast SMEM row-key cache for aligned `cols <= 8192 && cols % 4 == 0`: reads `logits`
        // (and `keep`) ONCE in Pass 0 into 32 KiB SMEM `cand_base`, runs Passes 1, 2, and 4 purely
        // from SMEM (4x less HBM traffic), and warp-aggregates `+0.0` / `bin == 0` histogram updates.
        body.push(format!("setp.le.u32 %p_kcache, %r_cols, {RADIX_KEY_CACHE_ELEMS};"));
        body.push("and.b32 %r_tmp, %r_cols, 3; setp.eq.u32 %p_done, %r_tmp, 0; and.pred %p_kcache, %p_kcache, %p_done;".into());
        body.push("and.pred %p_kcache, %p_kcache, %p_vec4;".into());
        body.push("cvt.u32.u64 %r_tmp, %rd_out_row; and.b32 %r_tmp, %r_tmp, 3; setp.eq.u32 %p_done, %r_tmp, 0; and.pred %p_kcache, %p_kcache, %p_done;".into());
        body.push("@%p_kcache bra L_KC_ENTRY;".into());
    }

    // Zero the 8 KiB disjoint SMEM candidate buffer once (2048 u32s = 512 v4 stores) for the
    // streaming path so Pass 2's constant-bound SMEM loop never reads uninitialized bytes.
    body.push("mov.u32 %r_tmp, 0; mov.u32 %r_i, %r_tid;".into());
    body.push("L_ZCAND: setp.ge.u32 %p_done, %r_i, 512; @%p_done bra L_ZCANDE;".into());
    body.push("shl.b32 %r_soff, %r_i, 4; add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
    body.push("st.shared.v4.u32 [%r_saddr], {%r_tmp, %r_tmp, %r_tmp, %r_tmp};".into());
    body.push(format!("add.u32 %r_i, %r_i, {threads}; bra L_ZCAND; L_ZCANDE:"));

    // Shared bank-conflict-free all-warp parallel descending suffix scan across `nbins` bins:
    // each warp walks a contiguous descending stripe of `nbins / warps` bins (`32` consecutive
    // bins per iteration = 0 SMEM bank conflicts), reduces warp totals via SMEM + `shfl.up`,
    // and only the unique winning warp cooperatively resolves its winning chunk and lane.
    let emit_parallel_suffix_scan = |body: &mut Vec<String>,
                                     pfx: &str,
                                     p: usize,
                                     shift: u32,
                                     nbins: u32,
                                     skip_when_exact: bool,
                                     record_cand_n: bool,
                                     allow_zero_rem_cut: bool| {
        let total_chunks = nbins / 32;
        let iters = total_chunks.div_ceil(warps);
        let exact_div = total_chunks.is_multiple_of(warps);
        let per_warp = iters * 32;
        body.push(format!("mul.lo.u32 %r_seg_hi, %r_warp, {per_warp};"));
        body.push(format!("sub.u32 %r_seg_hi, {}, %r_seg_hi;", nbins - 1));
        body.push("sub.u32 %r_b, %r_seg_hi, %r_lane;".into());
        body.push("mov.u32 %r_cnt, 0; mov.u32 %r_j, 0;".into());
        body.push(format!("L_{pfx}SC{p}: setp.ge.u32 %p_done, %r_j, {iters}; @%p_done bra L_{pfx}SCE{p};"));
        if exact_div {
            body.push("shl.b32 %r_soff, %r_b, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
            if skip_when_exact {
                body.push("mov.u32 %r_hv, 0; @!%p_exact ld.shared.u32 %r_hv, [%r_saddr]; add.u32 %r_cnt, %r_cnt, %r_hv;".into());
            } else {
                body.push("ld.shared.u32 %r_hv, [%r_saddr]; add.u32 %r_cnt, %r_cnt, %r_hv;".into());
            }
            body.push(format!("sub.u32 %r_b, %r_b, 32; add.u32 %r_j, %r_j, 1; bra L_{pfx}SC{p}; L_{pfx}SCE{p}:"));
        } else {
            body.push(format!("mad.lo.u32 %r_tmp, %r_warp, {iters}, %r_j; setp.lt.u32 %p_in, %r_tmp, {total_chunks};"));
            body.push(format!("min.u32 %r_tmp, %r_tmp, {}; shl.b32 %r_tmp, %r_tmp, 5; add.u32 %r_tmp, %r_tmp, %r_lane;", total_chunks - 1));
            body.push(format!("sub.u32 %r_b, {}, %r_tmp; shl.b32 %r_soff, %r_b, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;", nbins - 1));
            if skip_when_exact {
                body.push("not.pred %p_hit, %p_exact; and.pred %p_in, %p_in, %p_hit;".into());
            }
            body.push("mov.u32 %r_hv, 0; @%p_in ld.shared.u32 %r_hv, [%r_saddr]; add.u32 %r_cnt, %r_cnt, %r_hv;".into());
            body.push(format!("add.u32 %r_j, %r_j, 1; bra L_{pfx}SC{p}; L_{pfx}SCE{p}:"));
        }
        for delta in [16u32, 8, 4, 2, 1] {
            body.push(format!(
                "mov.b32 %b_shfl_in, %r_cnt; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; add.u32 %r_cnt, %r_cnt, %r_peer;"
            ));
        }
        body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
        body.push("@%p_lane0 st.shared.u32 [%r_saddr], %r_cnt;".into());
        body.push("bar.sync 0;".into());
        body.push(format!("setp.lt.u32 %p_in, %r_lane, {warps}; mov.u32 %r_cnt, 0;"));
        body.push("@%p_in shl.b32 %r_soff, %r_lane, 2; @%p_in add.u32 %r_saddr, %r_smem_base, %r_soff; @%p_in ld.shared.u32 %r_cnt, [%r_saddr];".into());
        body.push("mov.u32 %r_incl, %r_cnt;".into());
        for delta in [1u32, 2, 4, 8, 16] {
            body.push(format!(
                "mov.b32 %b_shfl_in, %r_incl; shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; setp.ge.u32 %p_up, %r_lane, {delta}; add.u32 %r_tmp, %r_incl, %r_peer; selp.u32 %r_incl, %r_tmp, %r_incl, %p_up;"
            ));
        }
        body.push("sub.u32 %r_excl, %r_incl, %r_cnt;".into());
        body.push("mov.b32 %b_shfl_in, %r_excl; shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, %r_warp, 31, 0xffffffff; mov.b32 %r_acc, %b_shfl_out;".into());
        body.push("mov.b32 %b_shfl_in, %r_incl; shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, %r_warp, 31, 0xffffffff; mov.b32 %r_tmp, %b_shfl_out;".into());
        body.push("setp.lt.u32 %p_lo, %r_acc, %r_rem_k; setp.le.u32 %p_hi, %r_rem_k, %r_tmp; and.pred %p_win, %p_lo, %p_hi;".into());
        if skip_when_exact {
            body.push("not.pred %p_hit, %p_exact; and.pred %p_win, %p_win, %p_hit;".into());
        }
        // Fixed-count (`iters <= 8` for 8 warps) warp-convergent search over the winning warp's
        // 32-bin chunks: non-winning warps predicate off SMEM loads & stores while every warp
        // executes `shfl.sync` unconditionally (required by `machine/mod.rs::check_optional`).
        body.push("sub.u32 %r_b, %r_seg_hi, %r_lane; mov.u32 %r_j, 0;".into());
        body.push(format!("L_{pfx}SW{p}: setp.ge.u32 %p_done, %r_j, {iters}; @%p_done bra L_{pfx}S{p}_D;"));
        if exact_div {
            body.push("shl.b32 %r_soff, %r_b, 2; add.u32 %r_saddr, %r_hist_base, %r_soff; mov.u32 %r_hv, 0; @%p_win ld.shared.u32 %r_hv, [%r_saddr];".into());
        } else {
            body.push(format!("mad.lo.u32 %r_tmp, %r_warp, {iters}, %r_j; setp.lt.u32 %p_in, %r_tmp, {total_chunks};"));
            body.push(format!("min.u32 %r_tmp, %r_tmp, {}; shl.b32 %r_tmp, %r_tmp, 5; add.u32 %r_tmp, %r_tmp, %r_lane;", total_chunks - 1));
            body.push(format!("sub.u32 %r_b, {}, %r_tmp; shl.b32 %r_soff, %r_b, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;", nbins - 1));
            body.push("and.pred %p_in, %p_in, %p_win; mov.u32 %r_hv, 0; @%p_in ld.shared.u32 %r_hv, [%r_saddr];".into());
        }
        body.push("mov.u32 %r_incl, %r_hv;".into());
        for delta in [1u32, 2, 4, 8, 16] {
            body.push(format!(
                "mov.b32 %b_shfl_in, %r_incl; shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; setp.ge.u32 %p_up, %r_lane, {delta}; add.u32 %r_tmp, %r_incl, %r_peer; selp.u32 %r_incl, %r_tmp, %r_incl, %p_up;"
            ));
        }
        body.push("sub.u32 %r_excl, %r_incl, %r_hv;".into());
        body.push("mov.b32 %b_shfl_in, %r_incl; shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, 31, 31, 0xffffffff; mov.b32 %r_tmp, %b_shfl_out;".into());
        body.push("add.u32 %r_next_acc, %r_acc, %r_tmp;".into());
        body.push("add.u32 %r_excl, %r_acc, %r_excl; add.u32 %r_incl, %r_acc, %r_incl;".into());
        body.push("setp.lt.u32 %p_lo, %r_excl, %r_rem_k; setp.le.u32 %p_hi, %r_rem_k, %r_incl; and.pred %p_hit, %p_lo, %p_hi;".into());
        if exact_div {
            body.push("and.pred %p_hit, %p_hit, %p_win;".into());
        } else {
            body.push("and.pred %p_hit, %p_hit, %p_in;".into());
        }
        body.push(format!("@!%p_hit bra L_{pfx}SWN{p};"));
        body.push("sub.u32 %r_new_rem, %r_rem_k, %r_excl;".into());
        if shift > 0 {
            body.push(format!("shl.b32 %r_tmp, %r_b, {shift}; or.b32 %r_new_pre, %r_prefix, %r_tmp;"));
        } else {
            body.push("or.b32 %r_new_pre, %r_prefix, %r_b;".into());
        }
        if allow_zero_rem_cut {
            // Exact bin boundary (`hv == new_rem && new_pre > 0`): all elements `>= new_pre` are
            // selected with zero partial ties, equivalent to `kk > new_pre - 1` with `rem_k = 0`.
            body.push("setp.eq.u32 %p_hit, %r_hv, %r_new_rem; setp.ne.u32 %p_done, %r_new_pre, 0; and.pred %p_hit, %p_hit, %p_done;".into());
            body.push("sub.u32 %r_tmp, %r_new_pre, 1; selp.u32 %r_new_pre, %r_tmp, %r_new_pre, %p_hit;".into());
            body.push("selp.u32 %r_new_rem, 0, %r_new_rem, %p_hit;".into());
            body.push("st.shared.u32 [%r_state_base], %r_new_pre; st.shared.u32 [%r_state_base + 4], %r_new_rem;".into());
            if p < 2 {
                body.push("selp.u32 %r_tmp, 1, 0, %p_hit; st.shared.u32 [%r_warp_base], %r_tmp;".into());
            }
        } else {
            body.push("st.shared.u32 [%r_state_base], %r_new_pre; st.shared.u32 [%r_state_base + 4], %r_new_rem;".into());
            if p < 2 {
                body.push("setp.eq.u32 %p_hit, %r_hv, %r_new_rem; selp.u32 %r_tmp, 1, 0, %p_hit; st.shared.u32 [%r_warp_base], %r_tmp;".into());
            }
        }
        if record_cand_n {
            body.push("st.shared.u32 [%r_state_base + 16], %r_hv;".into());
            body.push("mov.u32 %r_tmp, 0; st.shared.u32 [%r_state_base + 20], %r_tmp;".into());
        }
        if exact_div {
            body.push(format!("L_{pfx}SWN{p}: mov.u32 %r_acc, %r_next_acc; sub.u32 %r_b, %r_b, 32; add.u32 %r_j, %r_j, 1; bra L_{pfx}SW{p};"));
        } else {
            body.push(format!("L_{pfx}SWN{p}: mov.u32 %r_acc, %r_next_acc; add.u32 %r_j, %r_j, 1; bra L_{pfx}SW{p};"));
        }
        body.push(format!("L_{pfx}S{p}_D: bar.sync 0;"));
    };

    let emit_load4_f32 = |body: &mut Vec<String>, ptr: &str| {
        let dsts = ["%f_v0", "%f_v1", "%f_v2", "%f_v3"];
        if spec.io_dtype == ReductionIoDType::F32 {
            emit_v4_global_load_to_f32(body, &dsts, ptr, spec.io_dtype);
        } else {
            emit_v2_global_load_to_f32(body, &dsts, ptr, spec.io_dtype);
        }
    };
    let emit_store4_f32 = |body: &mut Vec<String>, ptr: &str| {
        let srcs = ["%f_v0", "%f_v1", "%f_v2", "%f_v3"];
        if spec.io_dtype == ReductionIoDType::F32 {
            emit_v4_global_store_from_f32(body, ptr, &srcs, spec.io_dtype);
        } else {
            emit_v2_global_store_from_f32(body, ptr, &srcs, spec.io_dtype);
        }
    };

    // Passes 0, 1, 2: 11-bit (bits 31..21), 11-bit (bits 20..10), 10-bit (bits 9..0).
    let passes: [(u32, u32, u32, u32); 3] = [
        (21, 2048, 0x7FF, 0x0000_0000),
        (10, 2048, 0x7FF, 0xFFE0_0000),
        (0, 1024, 0x3FF, 0xFFFF_FC00),
    ];
    for (p, (shift, nbins, bin_mask, prefix_mask)) in passes.into_iter().enumerate() {
        // Zero histogram bins in SMEM (`v4.u32`); predicate store off when an earlier pass resolved `%p_exact`.
        body.push("mov.u32 %r_tmp, 0; mov.u32 %r_i, %r_tid;".into());
        body.push(format!("L_Z{p}: setp.ge.u32 %p_done, %r_i, {}; @%p_done bra L_ZE{p};", nbins / 4));
        body.push("shl.b32 %r_soff, %r_i, 4; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
        if p > 0 {
            body.push("@!%p_exact st.shared.v4.u32 [%r_saddr], {%r_tmp, %r_tmp, %r_tmp, %r_tmp};".into());
        } else {
            body.push("st.shared.v4.u32 [%r_saddr], {%r_tmp, %r_tmp, %r_tmp, %r_tmp};".into());
        }
        body.push(format!("add.u32 %r_i, %r_i, {threads}; bra L_Z{p}; L_ZE{p}: bar.sync 0;"));

        if p == 2 {
            // Fast path: when Pass 0's winning bin had <= 2048 candidates and no thread overflowed its
            // disjoint SMEM slice during Pass 1, build Pass 2's 1024-bin histogram purely from SMEM (0 HBM reads).
            body.push("not.pred %p_hit, %p_exact; and.pred %p_done, %p_smem_p2, %p_hit;".into());
            body.push("selp.u32 %r_cand_n, %r_cidx, 0, %p_done;".into());
            body.push("mov.u32 %r_j, 0;".into());
            body.push(format!("L_SMEM_P2: setp.ge.u32 %p_done, %r_j, {slots_per_thread}; @%p_done bra L_SMEM_P2E;"));
            body.push("setp.lt.u32 %p_match, %r_j, %r_cand_n; @!%p_match bra L_SMEM_P2N;".into());
            body.push(format!("mad.lo.u32 %r_soff, %r_tid, {slots_per_thread}, %r_j;"));
            body.push("shl.b32 %r_soff, %r_soff, 2;".into());
            body.push("add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
            body.push("ld.shared.u32 %r_key, [%r_saddr];".into());
            body.push(format!("and.b32 %r_tmp, %r_key, 0x{prefix_mask:08x};"));
            body.push("setp.eq.u32 %p_match, %r_tmp, %r_prefix; @!%p_match bra L_SMEM_P2N;".into());
            body.push(format!("and.b32 %r_bin, %r_key, 0x{bin_mask:x};"));
            body.push("shl.b32 %r_soff, %r_bin, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
            body.push("atom.shared.add.u32 %r_tmp, [%r_saddr], 1;".into());
            body.push("L_SMEM_P2N: add.u32 %r_j, %r_j, 1; bra L_SMEM_P2;".into());
            body.push("L_SMEM_P2E:".into());
        }

        if spec.has_keep {
            body.push("mov.u32 %r_zcnt, 0;".into());
            if p == 0 {
                body.push("mov.u32 %r_max_q, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_pzero, %r_prefix, 0;".into());
                // Account for all skipped tail zero quads `[act_quads .. vquads)` once on thread 0 when prefix == 0.
                body.push("sub.u32 %r_tmp, %r_vquads, %r_act_quads; shl.b32 %r_tmp, %r_tmp, 2;".into());
                body.push("and.pred %p_done, %p_t0, %p_pzero; @%p_done add.u32 %r_zcnt, %r_zcnt, %r_tmp;".into());
            }
        }
        // Vectorized 4-element bulk histogram pass (quad indices prevent u32 wraparound at 2^32-512).
        body.push("mov.u32 %r_c, %r_tid;".into());
        body.push(format!("L_H4_{p}: setp.ge.u32 %p_done, %r_c, %r_vquads; @%p_done bra L_H4E_{p};"));
        if p == 1 {
            // Skip all HBM loads & atomics once Pass 0 already resolved the exact threshold.
            body.push(format!("@%p_exact bra L_H4N_{p};"));
        } else if p == 2 {
            // Skip all HBM loads & atomics when exact OR already histogrammed from SMEM above.
            body.push("or.pred %p_done, %p_exact, %p_smem_p2;".into());
            body.push(format!("@%p_done bra L_H4N_{p};"));
        }
        if spec.has_keep {
            if p > 0 {
                // Skip both `keep` and `logits` HBM loads past the last active quad found in Pass 0.
                body.push(format!("setp.ge.u32 %p_kzero, %r_c, %r_act_quads; @%p_kzero bra L_H4N_{p};"));
            }
            body.push("mul.wide.u32 %rd_off, %r_c, 4; add.u64 %rd_ptr, %rd_keep_row, %rd_off;".into());
            body.push("ld.global.u32 %r_k4, [%rd_ptr]; setp.eq.u32 %p_kzero, %r_k4, 0;".into());
            if p == 0 {
                body.push("@%p_kzero add.u32 %r_zcnt, %r_zcnt, 4;".into());
            } else {
                body.push("@%p_kzero add.u32 %r_tmp, %r_zcnt, 4;".into());
                body.push("@%p_kzero selp.u32 %r_zcnt, %r_tmp, %r_zcnt, %p_pzero;".into());
            }
            body.push(format!("@%p_kzero bra L_H4N_{p};"));
            if p == 0 {
                body.push("add.u32 %r_tmp, %r_c, 1; max.u32 %r_max_q, %r_max_q, %r_tmp;".into());
            }
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_c, {}; add.u64 %rd_ptr, %rd_in_row, %rd_off;", eb * 4));
        emit_load4_f32(&mut body, "%rd_ptr");
        for q in 0..4u32 {
            if spec.has_keep {
                let mask = 0xffu32 << (q * 8);
                body.push(format!("and.b32 %r_kv, %r_k4, 0x{mask:08x}; setp.eq.u32 %p_kzero, %r_kv, 0;"));
                if p == 0 {
                    body.push("@%p_kzero add.u32 %r_zcnt, %r_zcnt, 1;".into());
                } else {
                    body.push("@%p_kzero add.u32 %r_tmp, %r_zcnt, 1;".into());
                    body.push("@%p_kzero selp.u32 %r_zcnt, %r_tmp, %r_zcnt, %p_pzero;".into());
                }
                body.push(format!("@%p_kzero bra L_H4Q_{p}_{q};"));
            }
            emit_f32_order_key_u32(&mut body, "%r_key", &format!("%f_v{q}"));
            if p > 0 {
                body.push(format!("and.b32 %r_tmp, %r_key, 0x{prefix_mask:08x};"));
                body.push(format!("setp.eq.u32 %p_match, %r_tmp, %r_prefix; @!%p_match bra L_H4Q_{p}_{q};"));
            }
            if p == 1 {
                body.push(format!("@!%p_smem_p2 bra L_CS4_{q};"));
                body.push(format!("setp.lt.u32 %p_done, %r_cidx, {slots_per_thread};"));
                body.push("@!%p_done atom.shared.add.u32 %r_tmp, [%r_state_base + 20], 1;".into());
                body.push(format!("min.u32 %r_tmp, %r_cidx, {};", slots_per_thread - 1));
                body.push(format!("mad.lo.u32 %r_soff, %r_tid, {slots_per_thread}, %r_tmp;"));
                body.push("shl.b32 %r_soff, %r_soff, 2;".into());
                body.push("add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
                body.push("@%p_done st.shared.u32 [%r_saddr], %r_key;".into());
                body.push("@%p_done add.u32 %r_cidx, %r_cidx, 1;".into());
                body.push(format!("L_CS4_{q}:"));
            }
            if shift > 0 {
                body.push(format!("shr.u32 %r_bin, %r_key, {shift};"));
            } else {
                body.push("mov.u32 %r_bin, %r_key;".into());
            }
            if p > 0 {
                body.push(format!("and.b32 %r_bin, %r_bin, 0x{bin_mask:x};"));
            }
            body.push("shl.b32 %r_soff, %r_bin, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
            body.push("atom.shared.add.u32 %r_tmp, [%r_saddr], 1;".into());
            body.push(format!("L_H4Q_{p}_{q}:"));
        }
        body.push(format!("L_H4N_{p}: add.u32 %r_c, %r_c, {threads}; bra L_H4_{p}; L_H4E_{p}:"));

        // Scalar tail (or full row when unaligned) with deferred masked-element count.
        // Uses tail-relative indices (`cols - vcols`) so `vcols + tid` never wraps at `cols >= 2^32 - threads`.
        body.push("sub.u32 %r_i, %r_cols, %r_vcols; mov.u32 %r_j, %r_tid;".into());
        body.push(format!("L_H{p}: setp.ge.u32 %p_done, %r_j, %r_i; @%p_done bra L_HE{p};"));
        if p == 1 {
            body.push(format!("@%p_exact bra L_HN{p};"));
        } else if p == 2 {
            body.push("or.pred %p_done, %p_exact, %p_smem_p2;".into());
            body.push(format!("@%p_done bra L_HN{p};"));
        }
        body.push("add.u32 %r_c, %r_vcols, %r_j;".into());
        if spec.has_keep {
            body.push("cvt.u64.u32 %rd_off, %r_c; add.u64 %rd_ptr, %rd_keep_row, %rd_off;".into());
            body.push("ld.global.u8 %r_kv, [%rd_ptr]; setp.ne.u32 %p_keep, %r_kv, 0;".into());
            if p == 0 {
                body.push("@!%p_keep add.u32 %r_zcnt, %r_zcnt, 1;".into());
            } else {
                body.push("@!%p_keep add.u32 %r_tmp, %r_zcnt, 1;".into());
                body.push("@!%p_keep selp.u32 %r_zcnt, %r_tmp, %r_zcnt, %p_pzero;".into());
            }
            body.push(format!("@!%p_keep bra L_HN{p};"));
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb}; add.u64 %rd_ptr, %rd_in_row, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
        if p > 0 {
            body.push(format!("and.b32 %r_tmp, %r_key, 0x{prefix_mask:08x};"));
            body.push(format!("setp.eq.u32 %p_match, %r_tmp, %r_prefix; @!%p_match bra L_HN{p};"));
        }
        if p == 1 {
            body.push("@!%p_smem_p2 bra L_CSS;".into());
            body.push(format!("setp.lt.u32 %p_done, %r_cidx, {slots_per_thread};"));
            body.push("@!%p_done atom.shared.add.u32 %r_tmp, [%r_state_base + 20], 1;".into());
            body.push(format!("min.u32 %r_tmp, %r_cidx, {};", slots_per_thread - 1));
            body.push(format!("mad.lo.u32 %r_soff, %r_tid, {slots_per_thread}, %r_tmp;"));
            body.push("shl.b32 %r_soff, %r_soff, 2;".into());
            body.push("add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
            body.push("@%p_done st.shared.u32 [%r_saddr], %r_key;".into());
            body.push("@%p_done add.u32 %r_cidx, %r_cidx, 1;".into());
            body.push("L_CSS:".into());
        }
        if shift > 0 {
            body.push(format!("shr.u32 %r_bin, %r_key, {shift};"));
        } else {
            body.push("mov.u32 %r_bin, %r_key;".into());
        }
        if p > 0 {
            body.push(format!("and.b32 %r_bin, %r_bin, 0x{bin_mask:x};"));
        }
        body.push("shl.b32 %r_soff, %r_bin, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
        body.push("atom.shared.add.u32 %r_tmp, [%r_saddr], 1;".into());
        body.push(format!(
            "L_HN{p}: sub.u32 %r_tmp, %r_i, %r_j; setp.le.u32 %p_done, %r_tmp, {threads}; @%p_done bra L_HE{p}; add.u32 %r_j, %r_j, {threads}; bra L_H{p}; L_HE{p}:"
        ));
        if spec.has_keep {
            for delta in [16u32, 8, 4, 2, 1] {
                body.push("mov.b32 %b_shfl_in, %r_zcnt;".into());
                body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
                body.push("mov.b32 %r_peer, %b_shfl_out; add.u32 %r_zcnt, %r_zcnt, %r_peer;".into());
            }
            body.push("setp.ne.u32 %p_kzero, %r_zcnt, 0; and.pred %p_kzero, %p_kzero, %p_lane0;".into());
            body.push("@%p_kzero atom.shared.add.u32 %r_tmp, [%r_hist_base], %r_zcnt;".into());
            if p == 0 {
                for delta in [16u32, 8, 4, 2, 1] {
                    body.push("mov.b32 %b_shfl_in, %r_max_q;".into());
                    body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
                    body.push("mov.b32 %r_peer, %b_shfl_out; max.u32 %r_max_q, %r_max_q, %r_peer;".into());
                }
                body.push(format!("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff;", warps * 4));
                body.push("@%p_lane0 st.shared.u32 [%r_saddr], %r_max_q;".into());
            }
        }
        body.push("bar.sync 0;".into());
        if spec.has_keep && p == 0 {
            body.push("@!%p_t0 bra L_MQ_DONE;".into());
            body.push("mov.u32 %r_max_q, 0;".into());
            for w in 0..warps {
                body.push(format!("ld.shared.u32 %r_tmp, [%r_smem_base + {}]; max.u32 %r_max_q, %r_max_q, %r_tmp;", (warps + w) * 4));
            }
            body.push("st.shared.u32 [%r_warp_base + 4], %r_max_q;".into());
            body.push("L_MQ_DONE:".into());
        }

        emit_parallel_suffix_scan(&mut body, "", p, shift, nbins, p > 0, p == 0, false);
        body.push("ld.shared.u32 %r_prefix, [%r_state_base]; ld.shared.u32 %r_rem_k, [%r_state_base + 4];".into());
        if spec.has_keep && p == 0 {
            body.push("ld.shared.u32 %r_act_quads, [%r_warp_base + 4];".into());
        }
        if p < 2 {
            body.push("ld.shared.u32 %r_tmp, [%r_warp_base]; setp.ne.u32 %p_done, %r_tmp, 0; or.pred %p_exact, %p_exact, %p_done;".into());
        }
        if p == 0 {
            // Enable SMEM candidate Pass-2 whenever Pass-0's winning bin has <= 2048 elements (and
            // when `has_keep`, excludes bin 0 whose masked-out elements are accounted via `%r_zcnt`).
            body.push("ld.shared.u32 %r_cand_n, [%r_state_base + 16];".into());
            body.push("setp.le.u32 %p_smem_p2, %r_cand_n, 2048;".into());
            body.push("not.pred %p_done, %p_exact; and.pred %p_smem_p2, %p_smem_p2, %p_done;".into());
            if spec.has_keep {
                body.push("setp.ne.u32 %p_done, %r_prefix, 0; and.pred %p_smem_p2, %p_smem_p2, %p_done;".into());
            }
        }
        if p == 1 {
            // Disable SMEM Pass-2 cleanly (CTA-uniform) if any thread overflowed its disjoint SMEM slice.
            body.push("ld.shared.u32 %r_tmp, [%r_state_base + 20];".into());
            body.push("setp.eq.u32 %p_done, %r_tmp, 0; and.pred %p_smem_p2, %p_smem_p2, %p_done;".into());
        }
    }

    // Pass 4: Unified 4-element contiguous CTA chunks + exact lowest-index tie cutoff for both
    // `mask_output` (`u8` / 4B `u32` stores) and masked logits (`io_dtype` / `v4.f32` or `v2.b32`
    // stores): independent input/output vector alignment guards, per-lane scalar fallback for
    // unaligned rows or trailing 1..3 elements, and one ping-pong SMEM CTA prefix scan.
    body.push("mov.u32 %r_run_ties, 0; mov.u32 %r_cbase, 0;".into());
    let half_bytes = warps * 4;
    let out_align_mask = if spec.mask_output { 3 } else { eb * 4 - 1 };
    body.push("shr.u32 %r_fquads, %r_cols, 2; and.b32 %r_tmp, %r_cols, 3;".into());
    body.push("setp.ne.u32 %p_done, %r_tmp, 0; selp.u32 %r_tmp, 1, 0, %p_done;".into());
    body.push("add.u32 %r_quads, %r_fquads, %r_tmp;".into());
    body.push(format!("cvt.u32.u64 %r_tmp, %rd_out_row; and.b32 %r_tmp, %r_tmp, {out_align_mask};"));
    body.push("setp.eq.u32 %p_p4vec, %r_tmp, 0;".into());
    body.push("mov.u32 %r_flip, 0;".into());
    body.push("L_P4V:".into());
    body.push("setp.ge.u32 %p_done, %r_cbase, %r_quads; @%p_done bra L_exit;".into());
    body.push("sub.u32 %r_tmp, %r_quads, %r_cbase; setp.lt.u32 %p_in, %r_tid, %r_tmp;".into());
    body.push("add.u32 %r_c, %r_cbase, %r_tid;".into());
    body.push("setp.lt.u32 %p_fast, %r_c, %r_vquads;".into());
    body.push("mov.u32 %r_tcnt, 0; mov.u32 %r_amask, 0; mov.u32 %r_tmask, 0;".into());
    if !spec.mask_output {
        for q in 0..4u32 {
            body.push(format!("mov.f32 %f_v{q}, 0fff800000;"));
        }
    }
    body.push("@!%p_in bra L_P4V_SCAN;".into());
    body.push("@!%p_fast bra L_P4V_SCALAR;".into());
    if spec.has_keep {
        // Skip both `keep` and `logits` HBM loads past the last active quad found in Pass 0.
        body.push("setp.ge.u32 %p_kzero, %r_c, %r_act_quads; @%p_kzero bra L_P4V_SCAN;".into());
        body.push("mul.wide.u32 %rd_koff, %r_c, 4; add.u64 %rd_ptr, %rd_keep_row, %rd_koff;".into());
        body.push("ld.global.u32 %r_k4, [%rd_ptr]; setp.eq.u32 %p_kzero, %r_k4, 0;".into());
        body.push("@%p_kzero bra L_P4V_SCAN;".into());
    }
    let emit_classify = |body: &mut Vec<String>, val_reg: &str, q: u32| {
        emit_f32_order_key_u32(body, "%r_key", val_reg);
        body.push("setp.gt.u32 %p_above, %r_key, %r_prefix;".into());
        body.push("setp.eq.u32 %p_tie, %r_key, %r_prefix;".into());
        body.push(format!("@%p_above or.b32 %r_amask, %r_amask, {};", 1u32 << q));
        body.push(format!("@%p_tie or.b32 %r_tmask, %r_tmask, {};", 1u32 << q));
        body.push("@%p_tie add.u32 %r_tcnt, %r_tcnt, 1;".into());
    };
    body.push(format!("mul.wide.u32 %rd_off, %r_c, {}; add.u64 %rd_ptr, %rd_in_row, %rd_off;", eb * 4));
    emit_load4_f32(&mut body, "%rd_ptr");
    for q in 0..4u32 {
        if spec.has_keep {
            let mask = 0xffu32 << (q * 8);
            body.push(format!("and.b32 %r_kv, %r_k4, 0x{mask:08x}; setp.eq.u32 %p_kzero, %r_kv, 0;"));
            body.push(format!("@%p_kzero bra L_P4VQ_{q};"));
        }
        emit_classify(&mut body, &format!("%f_v{q}"), q);
        body.push(format!("L_P4VQ_{q}:"));
    }
    body.push("bra L_P4V_SCAN;".into());
    body.push("L_P4V_SCALAR:".into());
    body.push("shl.b32 %r_b, %r_c, 2; sub.u32 %r_j, %r_cols, %r_b;".into());
    for q in 0..4u32 {
        body.push(format!("setp.le.u32 %p_done, %r_j, {q}; @%p_done bra L_P4V_SCAN;"));
        body.push(format!("add.u32 %r_tmp, %r_b, {q};"));
        if spec.has_keep {
            body.push("cvt.u64.u32 %rd_koff, %r_tmp; add.u64 %rd_ptr, %rd_keep_row, %rd_koff;".into());
            body.push("ld.global.u8 %r_kv, [%rd_ptr]; setp.eq.u32 %p_kzero, %r_kv, 0;".into());
            body.push(format!("@%p_kzero bra L_P4VS_{q};"));
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_tmp, {eb}; add.u64 %rd_ptr, %rd_in_row, %rd_off;"));
        let vreg = format!("%f_v{q}");
        emit_scalar_load_to_f32(&mut body, &vreg, "%rd_ptr", spec.io_dtype);
        emit_classify(&mut body, &vreg, q);
        body.push(format!("L_P4VS_{q}:"));
    }
    body.push("L_P4V_SCAN:".into());
    body.push("mov.u32 %r_incl, %r_tcnt;".into());
    for delta in [1u32, 2, 4, 8, 16] {
        body.push("mov.b32 %b_shfl_in, %r_incl;".into());
        body.push(format!("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff;"));
        body.push("mov.b32 %r_peer, %b_shfl_out;".into());
        body.push(format!("setp.ge.u32 %p_up, %r_lane, {delta};"));
        body.push("add.u32 %r_tmp, %r_incl, %r_peer; selp.u32 %r_incl, %r_tmp, %r_incl, %p_up;".into());
    }
    body.push("sub.u32 %r_lrank, %r_incl, %r_tcnt;".into());
    body.push("setp.eq.u32 %p_lane31, %r_lane, 31; @!%p_lane31 bra L_P4V_WST;".into());
    body.push("shl.b32 %r_soff, %r_warp, 2;".into());
    body.push(format!("mad.lo.u32 %r_soff, %r_flip, {half_bytes}, %r_soff;"));
    body.push("add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
    body.push("st.shared.u32 [%r_saddr], %r_incl;".into());
    body.push("L_P4V_WST: bar.sync 0;".into());
    body.push("@!%p_t0 bra L_P4V_WSC;".into());
    body.push(format!("mov.u32 %r_acc, 0; mad.lo.u32 %r_saddr, %r_flip, {half_bytes}, %r_smem_base;"));
    for w in 0..warps {
        let woff = w * 4;
        body.push(format!("ld.shared.u32 %r_hv, [%r_saddr + {woff}];"));
        body.push(format!("st.shared.u32 [%r_saddr + {woff}], %r_acc;"));
        body.push("add.u32 %r_acc, %r_acc, %r_hv;".into());
    }
    body.push("shl.b32 %r_tmp, %r_flip, 2; add.u32 %r_saddr, %r_state_base, %r_tmp;".into());
    body.push("st.shared.u32 [%r_saddr + 8], %r_acc;".into());
    body.push("L_P4V_WSC: bar.sync 0;".into());
    body.push("shl.b32 %r_soff, %r_warp, 2;".into());
    body.push(format!("mad.lo.u32 %r_soff, %r_flip, {half_bytes}, %r_soff;"));
    body.push("add.u32 %r_saddr, %r_smem_base, %r_soff; ld.shared.u32 %r_wpre, [%r_saddr];".into());
    body.push("shl.b32 %r_tmp, %r_flip, 2; add.u32 %r_saddr, %r_state_base, %r_tmp;".into());
    body.push("ld.shared.u32 %r_cties, [%r_saddr + 8];".into());
    body.push("@!%p_in bra L_P4V_NEXT;".into());
    body.push("add.u32 %r_trank, %r_run_ties, %r_wpre; add.u32 %r_trank, %r_trank, %r_lrank;".into());
    if spec.mask_output {
        body.push("mov.u32 %r_mbyte, 0;".into());
    }
    for q in 0..4u32 {
        body.push(format!("and.b32 %r_tmp, %r_amask, {}; setp.ne.u32 %p_above, %r_tmp, 0;", 1u32 << q));
        body.push(format!("and.b32 %r_tmp, %r_tmask, {}; setp.ne.u32 %p_tie, %r_tmp, 0;", 1u32 << q));
        body.push("setp.lt.u32 %p_tok, %r_trank, %r_rem_k;".into());
        body.push("and.pred %p_twin, %p_tie, %p_tok; or.pred %p_sel, %p_above, %p_twin;".into());
        if spec.mask_output {
            body.push(format!("@%p_sel or.b32 %r_mbyte, %r_mbyte, 0x{:08x};", 1u32 << (q * 8)));
        } else {
            body.push(format!("selp.f32 %f_v{q}, %f_v{q}, 0fff800000, %p_sel;"));
        }
        body.push("@%p_tie add.u32 %r_trank, %r_trank, 1;".into());
    }
    body.push("setp.lt.u32 %p_done, %r_c, %r_fquads; and.pred %p_done, %p_done, %p_p4vec;".into());
    body.push("@!%p_done bra L_P4V_STSCALAR;".into());
    if spec.mask_output {
        body.push("mul.wide.u32 %rd_koff, %r_c, 4; add.u64 %rd_ptr, %rd_out_row, %rd_koff;".into());
        body.push("st.global.u32 [%rd_ptr], %r_mbyte; bra L_P4V_NEXT;".into());
    } else {
        body.push(format!("mul.wide.u32 %rd_off, %r_c, {}; add.u64 %rd_ptr, %rd_out_row, %rd_off;", eb * 4));
        emit_store4_f32(&mut body, "%rd_ptr");
        body.push("bra L_P4V_NEXT;".into());
    }
    body.push("L_P4V_STSCALAR:".into());
    body.push("shl.b32 %r_b, %r_c, 2; sub.u32 %r_j, %r_cols, %r_b;".into());
    for q in 0..4u32 {
        body.push(format!("setp.le.u32 %p_done, %r_j, {q}; @%p_done bra L_P4V_NEXT;"));
        if spec.mask_output {
            if q == 0 {
                body.push("and.b32 %r_kv, %r_mbyte, 0xff;".into());
            } else {
                body.push(format!("shr.u32 %r_kv, %r_mbyte, {}; and.b32 %r_kv, %r_kv, 0xff;", q * 8));
            }
            body.push(format!("add.u32 %r_tmp, %r_b, {q}; cvt.u64.u32 %rd_koff, %r_tmp; add.u64 %rd_ptr, %rd_out_row, %rd_koff;"));
            body.push("st.global.u8 [%rd_ptr], %r_kv;".into());
        } else {
            body.push(format!("add.u32 %r_tmp, %r_b, {q}; mul.wide.u32 %rd_off, %r_tmp, {eb}; add.u64 %rd_ptr, %rd_out_row, %rd_off;"));
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", &format!("%f_v{q}"), spec.io_dtype);
        }
    }
    body.push("L_P4V_NEXT:".into());
    body.push("add.u32 %r_run_ties, %r_run_ties, %r_cties;".into());
    body.push("xor.b32 %r_flip, %r_flip, 1;".into());
    body.push(format!("add.u32 %r_cbase, %r_cbase, {threads}; bra L_P4V;"));

    if has_key_cache {
        let max_quads = RADIX_KEY_CACHE_ELEMS / 4;
        body.push("L_KC_ENTRY:".into());
        // Passes 0, 1, 2 over 32 KiB SMEM key cache (`cand_base[0..cols)`).
        let kc_passes: [(u32, u32, u32, u32); 3] = [
            (21, 2048, 0x7FF, 0x0000_0000),
            (10, 2048, 0x7FF, 0xFFE0_0000),
            (0, 1024, 0x3FF, 0xFFFF_FC00),
        ];
        for (p, (shift, nbins, bin_mask, prefix_mask)) in kc_passes.into_iter().enumerate() {
            // Zero SMEM histogram bins (`v4.u32`) + Pass-0 `gt0`/`p0` totals; skip loop cleanly
            // before `bar.sync 0` when an earlier pass already resolved `%p_exact`.
            body.push("mov.u32 %r_tmp, 0; mov.u32 %r_i, %r_tid;".into());
            if p == 0 {
                body.push("@%p_t0 st.shared.u32 [%r_state_base + 16], %r_tmp;".into());
                body.push("@%p_t0 st.shared.u32 [%r_state_base + 20], %r_tmp;".into());
            }
            body.push(format!("L_KC_Z{p}: setp.ge.u32 %p_done, %r_i, {}; @%p_done bra L_KC_ZE{p};", nbins / 4));
            body.push("shl.b32 %r_soff, %r_i, 4; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
            if p > 0 {
                body.push("@!%p_exact st.shared.v4.u32 [%r_saddr], {%r_tmp, %r_tmp, %r_tmp, %r_tmp};".into());
            } else {
                body.push("st.shared.v4.u32 [%r_saddr], {%r_tmp, %r_tmp, %r_tmp, %r_tmp};".into());
            }
            body.push(format!("add.u32 %r_i, %r_i, {threads}; bra L_KC_Z{p}; L_KC_ZE{p}: bar.sync 0;"));

            body.push("mov.u32 %r_zcnt, 0; mov.u32 %r_p0cnt, 0; mov.u32 %r_gt0cnt, 0;".into());
            if p == 0 {
                if spec.has_keep {
                    body.push("mov.u32 %r_max_q, 0;".into());
                }
                // Pass 0: single HBM read -> compute 4 order keys -> store into SMEM `cand_base`,
                // warp-aggregating masked zeros (`bin 0`), exact `+0.0` (`0x8000_0000`), and
                // strictly positive counts (`key > 0x8000_0000`) for exact fast-cutoff checks.
                body.push("mov.u32 %r_c, %r_tid;".into());
                body.push(format!("L_KC_H0: setp.ge.u32 %p_done, %r_c, {max_quads}; @%p_done bra L_KC_H0E;"));
                body.push("setp.ge.u32 %p_done, %r_c, %r_vquads; @%p_done bra L_KC_H0E;".into());
                if spec.has_keep {
                    body.push("mul.wide.u32 %rd_off, %r_c, 4; add.u64 %rd_ptr, %rd_keep_row, %rd_off;".into());
                    body.push("ld.global.u32 %r_k4, [%rd_ptr]; setp.eq.u32 %p_kzero, %r_k4, 0;".into());
                    body.push("shl.b32 %r_soff, %r_c, 4; add.u32 %r_saddr, %r_cand_base, %r_soff; mov.u32 %r_tmp, 0;".into());
                    body.push("@%p_kzero st.shared.v4.u32 [%r_saddr], {%r_tmp, %r_tmp, %r_tmp, %r_tmp};".into());
                    body.push("@%p_kzero add.u32 %r_zcnt, %r_zcnt, 4; @%p_kzero bra L_KC_H0N;".into());
                    body.push("add.u32 %r_tmp, %r_c, 1; max.u32 %r_max_q, %r_max_q, %r_tmp;".into());
                }
                body.push(format!("mul.wide.u32 %rd_off, %r_c, {}; add.u64 %rd_ptr, %rd_in_row, %rd_off;", eb * 4));
                emit_load4_f32(&mut body, "%rd_ptr");
                for q in 0..4u32 {
                    body.push(format!("mov.u32 %r_kk{q}, 0;"));
                    if spec.has_keep {
                        let mask = 0xffu32 << (q * 8);
                        body.push(format!("and.b32 %r_kv, %r_k4, 0x{mask:08x}; setp.eq.u32 %p_kzero, %r_kv, 0;"));
                        body.push("@%p_kzero add.u32 %r_zcnt, %r_zcnt, 1;".into());
                        body.push(format!("@%p_kzero bra L_KC_H0Q_{q};"));
                    }
                    emit_f32_order_key_u32(&mut body, &format!("%r_kk{q}"), &format!("%f_v{q}"));
                    body.push(format!("setp.eq.u32 %p_hit, %r_kk{q}, 0x80000000;"));
                    body.push("@%p_hit add.u32 %r_p0cnt, %r_p0cnt, 1;".into());
                    body.push(format!("@%p_hit bra L_KC_H0Q_{q};"));
                    body.push(format!("setp.gt.u32 %p_hit, %r_kk{q}, 0x80000000; @%p_hit add.u32 %r_gt0cnt, %r_gt0cnt, 1;"));
                    body.push(format!("shr.u32 %r_bin, %r_kk{q}, 21; shl.b32 %r_soff, %r_bin, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;"));
                    body.push("atom.shared.add.u32 %r_tmp, [%r_saddr], 1;".into());
                    body.push(format!("L_KC_H0Q_{q}:"));
                }
                body.push("shl.b32 %r_soff, %r_c, 4; add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
                body.push("st.shared.v4.u32 [%r_saddr], {%r_kk0, %r_kk1, %r_kk2, %r_kk3};".into());
                body.push(format!("L_KC_H0N: add.u32 %r_c, %r_c, {threads}; bra L_KC_H0; L_KC_H0E:"));
                // Warp-reduce `zcnt` -> `hist[0]`, `p0cnt` -> `hist[1024]` & `state[20]`, `gt0cnt` -> `state[16]`.
                if spec.has_keep {
                    for delta in [16u32, 8, 4, 2, 1] {
                        body.push(format!("mov.b32 %b_shfl_in, %r_zcnt; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; add.u32 %r_zcnt, %r_zcnt, %r_peer;"));
                    }
                    body.push("setp.ne.u32 %p_kzero, %r_zcnt, 0; and.pred %p_kzero, %p_kzero, %p_lane0; @%p_kzero atom.shared.add.u32 %r_tmp, [%r_hist_base], %r_zcnt;".into());
                }
                for delta in [16u32, 8, 4, 2, 1] {
                    body.push(format!("mov.b32 %b_shfl_in, %r_p0cnt; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; add.u32 %r_p0cnt, %r_p0cnt, %r_peer;"));
                }
                body.push("setp.ne.u32 %p_kzero, %r_p0cnt, 0; and.pred %p_kzero, %p_kzero, %p_lane0;".into());
                body.push("@%p_kzero atom.shared.add.u32 %r_tmp, [%r_hist_base + 4096], %r_p0cnt;".into());
                body.push("@%p_kzero atom.shared.add.u32 %r_tmp, [%r_state_base + 20], %r_p0cnt;".into());
                for delta in [16u32, 8, 4, 2, 1] {
                    body.push(format!("mov.b32 %b_shfl_in, %r_gt0cnt; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; add.u32 %r_gt0cnt, %r_gt0cnt, %r_peer;"));
                }
                body.push("setp.ne.u32 %p_kzero, %r_gt0cnt, 0; and.pred %p_kzero, %p_kzero, %p_lane0; @%p_kzero atom.shared.add.u32 %r_tmp, [%r_state_base + 16], %r_gt0cnt;".into());
                if spec.has_keep {
                    for delta in [16u32, 8, 4, 2, 1] {
                        body.push(format!("mov.b32 %b_shfl_in, %r_max_q; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; max.u32 %r_max_q, %r_max_q, %r_peer;"));
                    }
                    body.push(format!("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, {}; add.u32 %r_saddr, %r_saddr, %r_soff; @%p_lane0 st.shared.u32 [%r_saddr], %r_max_q;", warps * 4));
                }
            } else {
                // Passes 1 & 2: purely from SMEM `cand_base` (0 HBM reads), warp-aggregating `bin == 0`.
                body.push("mov.u32 %r_c, %r_tid;".into());
                body.push(format!("L_KC_H{p}: setp.ge.u32 %p_done, %r_c, {max_quads}; @%p_done bra L_KC_H{p}E;"));
                body.push(format!("setp.ge.u32 %p_done, %r_c, %r_vquads; @%p_done bra L_KC_H{p}E;"));
                body.push(format!("@%p_exact bra L_KC_H{p}N;"));
                if spec.has_keep {
                    body.push(format!("setp.ge.u32 %p_done, %r_c, %r_act_quads; @%p_done bra L_KC_H{p}N;"));
                }
                body.push("shl.b32 %r_soff, %r_c, 4; add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
                body.push("ld.shared.v4.u32 {%r_kk0, %r_kk1, %r_kk2, %r_kk3}, [%r_saddr];".into());
                for q in 0..4u32 {
                    body.push(format!("and.b32 %r_tmp, %r_kk{q}, 0x{prefix_mask:08x}; setp.eq.u32 %p_match, %r_tmp, %r_prefix; @!%p_match bra L_KC_H{p}Q_{q};"));
                    if shift > 0 {
                        body.push(format!("shr.u32 %r_bin, %r_kk{q}, {shift}; and.b32 %r_bin, %r_bin, 0x{bin_mask:x};"));
                    } else {
                        body.push(format!("and.b32 %r_bin, %r_kk{q}, 0x{bin_mask:x};"));
                    }
                    body.push("setp.eq.u32 %p_hit, %r_bin, 0; @%p_hit add.u32 %r_zcnt, %r_zcnt, 1;".into());
                    body.push(format!("@%p_hit bra L_KC_H{p}Q_{q};"));
                    body.push("shl.b32 %r_soff, %r_bin, 2; add.u32 %r_saddr, %r_hist_base, %r_soff; atom.shared.add.u32 %r_tmp, [%r_saddr], 1;".into());
                    body.push(format!("L_KC_H{p}Q_{q}:"));
                }
                body.push(format!("L_KC_H{p}N: add.u32 %r_c, %r_c, {threads}; bra L_KC_H{p}; L_KC_H{p}E:"));
                for delta in [16u32, 8, 4, 2, 1] {
                    body.push(format!("mov.b32 %b_shfl_in, %r_zcnt; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; add.u32 %r_zcnt, %r_zcnt, %r_peer;"));
                }
                body.push("setp.ne.u32 %p_kzero, %r_zcnt, 0; and.pred %p_kzero, %p_kzero, %p_lane0;".into());
                body.push("@%p_kzero atom.shared.add.u32 %r_tmp, [%r_hist_base], %r_zcnt;".into());
            }

            body.push("bar.sync 0;".into());
            if p == 0 {
                if spec.has_keep {
                    body.push(format!("setp.lt.u32 %p_in, %r_lane, {warps}; mov.u32 %r_act_quads, 0;"));
                    body.push(format!("@%p_in shl.b32 %r_soff, %r_lane, 2; @%p_in add.u32 %r_saddr, %r_smem_base, {}; @%p_in add.u32 %r_saddr, %r_saddr, %r_soff; @%p_in ld.shared.u32 %r_act_quads, [%r_saddr];", warps * 4));
                    for delta in [16u32, 8, 4, 2, 1] {
                        body.push(format!("mov.b32 %b_shfl_in, %r_act_quads; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; max.u32 %r_act_quads, %r_act_quads, %r_peer;"));
                    }
                }
                // CTA-uniform Pass-0 exact cutoffs (sets `%p_exact = true` so Pass-0 scan, Pass 1,
                // and Pass 2 skip all SMEM histogram reads/writes/atomics without diverging `bar.sync`):
                // 1) Shortage/exact-all (`valid_total <= top_k`): `prefix = 0`, `rem_k = 0`.
                // 2) Zero-plateau/exact-positive (`gt0 <= top_k <= gt0 + p0`): `prefix = 0x8000_0000`, `rem_k = top_k - gt0`.
                if spec.has_keep {
                    body.push("ld.shared.u32 %r_tmp, [%r_hist_base]; sub.u32 %r_tmp, %r_cols, %r_tmp;".into());
                } else {
                    body.push("mov.u32 %r_tmp, %r_cols;".into());
                }
                body.push(format!("setp.le.u32 %p_lo, %r_tmp, {top_k};"));
                body.push("ld.shared.u32 %r_acc, [%r_state_base + 16]; ld.shared.u32 %r_hv, [%r_state_base + 20];".into());
                body.push("add.u32 %r_tmp, %r_acc, %r_hv;".into());
                body.push(format!("setp.le.u32 %p_hi, %r_acc, {top_k}; setp.le.u32 %p_done, {top_k}, %r_tmp; and.pred %p_hi, %p_hi, %p_done;"));
                body.push("or.pred %p_exact, %p_lo, %p_hi;".into());
                body.push("selp.u32 %r_new_pre, 0, 0x80000000, %p_lo;".into());
                body.push(format!("sub.u32 %r_tmp, {top_k}, %r_acc; selp.u32 %r_new_rem, 0, %r_tmp, %p_lo;"));
                body.push("and.pred %p_hit, %p_t0, %p_exact;".into());
                body.push("@%p_hit st.shared.u32 [%r_state_base], %r_new_pre;".into());
                body.push("@%p_hit st.shared.u32 [%r_state_base + 4], %r_new_rem;".into());
                body.push("@%p_hit mov.u32 %r_tmp, 1; @%p_hit st.shared.u32 [%r_warp_base], %r_tmp;".into());
            }
            emit_parallel_suffix_scan(&mut body, "KC_", p, shift, nbins, true, false, true);
            body.push("ld.shared.u32 %r_prefix, [%r_state_base]; ld.shared.u32 %r_rem_k, [%r_state_base + 4];".into());
            if p < 2 {
                body.push("ld.shared.u32 %r_tmp, [%r_warp_base]; setp.ne.u32 %p_done, %r_tmp, 0; or.pred %p_exact, %p_exact, %p_done;".into());
            }
        }

        // Pass 4 (cached): 1-barrier per-warp contiguous quad-range tie allocation over parameter-
        // bounded `[wlo, whi)` (`vquads`) with coalesced 128-byte warp global stores (down from 16
        // CTA barriers). When `rem_k == 0`, Phase 4A skips all SMEM reads; masked tails (`c >= act_quads`)
        // skip SMEM reads and emit zero directly in Phase 4B.
        if warps.is_power_of_two() {
            let warp_shift = warps.trailing_zeros();
            body.push(format!("add.u32 %r_tmp, %r_vquads, {}; shr.u32 %r_tmp, %r_tmp, {warp_shift};", warps - 1));
        } else {
            body.push(format!("add.u32 %r_tmp, %r_vquads, {}; div.u32 %r_tmp, %r_tmp, {warps};", warps - 1));
        }
        body.push("mul.lo.u32 %r_wlo, %r_warp, %r_tmp; min.u32 %r_wlo, %r_wlo, %r_vquads;".into());
        body.push("add.u32 %r_whi, %r_wlo, %r_tmp; min.u32 %r_whi, %r_whi, %r_vquads;".into());
        // Phase 4A: each warp counts ties across its contiguous range `[wlo, whi)` (skipped when `rem_k == 0`).
        body.push("mov.u32 %r_wcnt, 0; add.u32 %r_c, %r_wlo, %r_lane;".into());
        body.push("setp.eq.u32 %p_pzero, %r_rem_k, 0;".into());
        body.push("L_KC_P4A: setp.ge.u32 %p_done, %r_c, %r_whi; @%p_done bra L_KC_P4AE;".into());
        body.push("@%p_pzero bra L_KC_P4AN;".into());
        if spec.has_keep {
            body.push("setp.ge.u32 %p_done, %r_c, %r_act_quads; @%p_done bra L_KC_P4AN;".into());
        }
        body.push("shl.b32 %r_soff, %r_c, 4; add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
        body.push("ld.shared.v4.u32 {%r_kk0, %r_kk1, %r_kk2, %r_kk3}, [%r_saddr];".into());
        for q in 0..4u32 {
            body.push(format!("setp.eq.u32 %p_tie, %r_kk{q}, %r_prefix; @%p_tie add.u32 %r_wcnt, %r_wcnt, 1;"));
        }
        body.push("L_KC_P4AN: add.u32 %r_c, %r_c, 32; bra L_KC_P4A; L_KC_P4AE:".into());
        for delta in [16u32, 8, 4, 2, 1] {
            body.push(format!("mov.b32 %b_shfl_in, %r_wcnt; shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; add.u32 %r_wcnt, %r_wcnt, %r_peer;"));
        }
        body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_smem_base, %r_soff; @%p_lane0 st.shared.u32 [%r_saddr], %r_wcnt;".into());
        body.push("bar.sync 0;".into());
        // Exclusive prefix sum of warp tie totals in registers -> `%r_run_ties` (0 extra barriers).
        body.push(format!("setp.lt.u32 %p_in, %r_lane, {warps}; mov.u32 %r_cnt, 0;"));
        body.push("@%p_in shl.b32 %r_soff, %r_lane, 2; @%p_in add.u32 %r_saddr, %r_smem_base, %r_soff; @%p_in ld.shared.u32 %r_cnt, [%r_saddr];".into());
        body.push("mov.u32 %r_incl, %r_cnt;".into());
        for delta in [1u32, 2, 4, 8, 16] {
            body.push(format!("mov.b32 %b_shfl_in, %r_incl; shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; setp.ge.u32 %p_up, %r_lane, {delta}; add.u32 %r_tmp, %r_incl, %r_peer; selp.u32 %r_incl, %r_tmp, %r_incl, %p_up;"));
        }
        body.push("sub.u32 %r_excl, %r_incl, %r_cnt;".into());
        body.push("mov.b32 %b_shfl_in, %r_excl; shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, %r_warp, 31, 0xffffffff; mov.b32 %r_run_ties, %b_shfl_out;".into());
        // Phase 4B: barrier-free warp-convergent write of `[wlo, whi)` with coalesced 128B warp stores.
        body.push("mov.u32 %r_cbase, %r_wlo;".into());
        body.push("L_KC_P4B: setp.ge.u32 %p_done, %r_cbase, %r_whi; @%p_done bra L_exit;".into());
        body.push("add.u32 %r_c, %r_cbase, %r_lane; setp.lt.u32 %p_in, %r_c, %r_whi;".into());
        body.push("mov.u32 %r_tcnt, 0; mov.u32 %r_amask, 0; mov.u32 %r_tmask, 0;".into());
        body.push("@!%p_in bra L_KC_P4B_SCAN;".into());
        if spec.has_keep {
            body.push("setp.ge.u32 %p_done, %r_c, %r_act_quads; @%p_done bra L_KC_P4B_SCAN;".into());
        }
        body.push("shl.b32 %r_soff, %r_c, 4; add.u32 %r_saddr, %r_cand_base, %r_soff;".into());
        body.push("ld.shared.v4.u32 {%r_kk0, %r_kk1, %r_kk2, %r_kk3}, [%r_saddr];".into());
        for q in 0..4u32 {
            body.push(format!("setp.gt.u32 %p_above, %r_kk{q}, %r_prefix; setp.eq.u32 %p_tie, %r_kk{q}, %r_prefix;"));
            body.push(format!("@%p_above or.b32 %r_amask, %r_amask, {}; @%p_tie or.b32 %r_tmask, %r_tmask, {}; @%p_tie add.u32 %r_tcnt, %r_tcnt, 1;", 1u32 << q, 1u32 << q));
        }
        body.push("L_KC_P4B_SCAN: mov.u32 %r_incl, %r_tcnt;".into());
        for delta in [1u32, 2, 4, 8, 16] {
            body.push(format!("mov.b32 %b_shfl_in, %r_incl; shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff; mov.b32 %r_peer, %b_shfl_out; setp.ge.u32 %p_up, %r_lane, {delta}; add.u32 %r_tmp, %r_incl, %r_peer; selp.u32 %r_incl, %r_tmp, %r_incl, %p_up;"));
        }
        body.push("sub.u32 %r_lrank, %r_incl, %r_tcnt;".into());
        body.push("mov.b32 %b_shfl_in, %r_incl; shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, 31, 31, 0xffffffff; mov.b32 %r_cties, %b_shfl_out;".into());
        body.push("@!%p_in bra L_KC_P4B_NEXT;".into());
        body.push("add.u32 %r_trank, %r_run_ties, %r_lrank; mov.u32 %r_mbyte, 0;".into());
        for q in 0..4u32 {
            body.push(format!("and.b32 %r_tmp, %r_amask, {}; setp.ne.u32 %p_above, %r_tmp, 0;", 1u32 << q));
            body.push(format!("and.b32 %r_tmp, %r_tmask, {}; setp.ne.u32 %p_tie, %r_tmp, 0;", 1u32 << q));
            body.push("setp.lt.u32 %p_tok, %r_trank, %r_rem_k; and.pred %p_twin, %p_tie, %p_tok; or.pred %p_sel, %p_above, %p_twin;".into());
            body.push(format!("@%p_sel or.b32 %r_mbyte, %r_mbyte, 0x{:08x}; @%p_tie add.u32 %r_trank, %r_trank, 1;", 1u32 << (q * 8)));
        }
        body.push("mul.wide.u32 %rd_koff, %r_c, 4; add.u64 %rd_ptr, %rd_out_row, %rd_koff; st.global.u32 [%rd_ptr], %r_mbyte;".into());
        body.push("L_KC_P4B_NEXT: add.u32 %r_run_ties, %r_run_ties, %r_cties; add.u32 %r_cbase, %r_cbase, 32; bra L_KC_P4B;".into());
    }

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_w0", "%p_lane0", "%p_lane31", "%p_t0", "%p_done", "%p_keep",
                "%p_match", "%p_up", "%p_lo", "%p_hi", "%p_win", "%p_hit", "%p_in", "%p_above",
                "%p_tie", "%p_tok", "%p_twin", "%p_sel", "%p_ok_nan", "%p_ok_sign", "%p_vec4",
                "%p_p4vec", "%p_fast", "%p_kzero", "%p_pzero", "%p_exact", "%p_smem_p2", "%p_kcache",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_vp0", "%b_vp1", "%b_cvt"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_vcols", "%r_vquads", "%r_fquads", "%r_quads", "%r_row",
                "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_hist_base", "%r_warp_base",
                "%r_state_base", "%r_cand_base", "%r_prefix", "%r_rem_k", "%r_i", "%r_c",
                "%r_soff", "%r_saddr", "%r_kv", "%r_k4", "%r_zcnt", "%r_key", "%r_tmp", "%r_bin",
                "%r_seg_hi", "%r_cnt", "%r_j", "%r_b", "%r_hv", "%r_incl", "%r_peer", "%r_excl",
                "%r_acc", "%r_next_acc", "%r_new_rem", "%r_new_pre", "%r_run_ties", "%r_cbase",
                "%r_bmask", "%r_wcnt", "%r_lmask", "%r_lrank", "%r_wpre", "%r_cties", "%r_trank",
                "%r_mbyte", "%r_cvt", "%r_ok_pos", "%r_ok_neg", "%r_tcnt", "%r_amask", "%r_tmask",
                "%r_flip", "%r_max_q", "%r_act_quads", "%r_cidx", "%r_cand_n", "%r_p0cnt",
                "%r_gt0cnt", "%r_wlo", "%r_whi", "%r_kk0", "%r_kk1", "%r_kk2", "%r_kk3",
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

    finalize_planned_row_kernel(
        Emitter::TopKMask,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
    )
}

/// Emits associative combine `(dst_a, dst_b) = (lhs_a, lhs_b) ∘ (rhs_a, rhs_b)` for `PrefixScanOp`.
fn emit_scan_combine(
    body: &mut Vec<String>,
    op: PrefixScanOp,
    lhs: (&str, &str),
    rhs: (&str, &str),
    dst: (&str, &str),
) {
    let (lhs_a, lhs_b) = lhs;
    let (rhs_a, rhs_b) = rhs;
    let (dst_a, dst_b) = dst;
    match op {
        PrefixScanOp::Add => {
            body.push(format!("add.f32 {dst_b}, {lhs_b}, {rhs_b};"));
        }
        PrefixScanOp::Mul => {
            body.push(format!("mul.f32 {dst_b}, {lhs_b}, {rhs_b};"));
        }
        PrefixScanOp::LogSumExp => {
            // `max(x, y) + ln(1 + exp(-|x - y|))` (safe when either operand is `-inf`).
            body.push(format!("max.f32 %f_mx, {lhs_b}, {rhs_b};"));
            body.push(format!("min.f32 %f_mn, {lhs_b}, {rhs_b};"));
            body.push("setp.eq.f32 %p_ninf, %f_mn, 0fff800000;".into());
            body.push("sub.f32 %f_df, %f_mn, %f_mx;".into());
            body.push("mul.f32 %f_df, %f_df, 0f3fb8aa3b;".into());
            body.push("ex2.approx.f32 %f_df, %f_df;".into());
            body.push("add.f32 %f_df, %f_df, 0f3f800000;".into());
            body.push("lg2.approx.f32 %f_df, %f_df;".into());
            body.push("mul.f32 %f_df, %f_df, 0f3f317218;".into());
            body.push("add.f32 %f_df, %f_mx, %f_df;".into());
            body.push(format!("selp.f32 {dst_b}, %f_mx, %f_df, %p_ninf;"));
        }
        PrefixScanOp::Affine => {
            // `(lhs_a, lhs_b) ∘ (rhs_a, rhs_b) = (lhs_a * rhs_a, rhs_a * lhs_b + rhs_b)`
            body.push(format!("fma.rn.f32 %f_nb, {rhs_a}, {lhs_b}, {rhs_b};"));
            body.push(format!("mul.f32 {dst_a}, {lhs_a}, {rhs_a};"));
            body.push(format!("mov.f32 {dst_b}, %f_nb;"));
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
    facts: NvidiaTargetFacts,
    channels: Option<ScanTerms>,
) -> Result<(RowLaunchPlan, PlannedRowKernel), RowSpecError> {
    let channels_last = channels.is_some();
    let terms = channels.unwrap_or_default();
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
            dtype_mask: dtype_bit(BufferDType::F32),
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
        spec.target_sm,
        ReductionIoDType::F32,
        threads,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )?;
    Ok((plan, planned))
}

/// Plans a Stage 4 chunked prefix scan kernel without emitting PTX or auditing.
pub fn plan_chunked_prefix_scan_with_facts(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    plan_chunked_prefix_scan_inner(spec, facts, None).map(|(_, planned)| planned)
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
    plan_chunked_prefix_scan_inner(spec, facts, Some(terms)).map(|(_, planned)| planned)
}

fn scan_identity(op: PrefixScanOp) -> (&'static str, &'static str) {
    let value = match op {
        PrefixScanOp::Add | PrefixScanOp::Affine => "0f00000000",
        PrefixScanOp::Mul => "0f3f800000",
        PrefixScanOp::LogSumExp => "0fff800000",
    };
    ("0f3f800000", value)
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

fn channel_reg_operand(prefix: &str, base: u32, lanes: u32) -> String {
    match lanes {
        4 => format!(
            "{{{}{}, {}{}, {}{}, {}{}}}",
            prefix,
            base,
            prefix,
            base + 1,
            prefix,
            base + 2,
            prefix,
            base + 3,
        ),
        2 => format!("{{{}{}, {}{}}}", prefix, base, prefix, base + 1),
        1 => format!("{prefix}{base}"),
        other => unreachable!("unsupported channel scan vector width {other}"),
    }
}

/// Emits the `(row, tile, token)` scan loops for one planned channel vector width (`lanes` in
/// `{4, 2, 1}` corresponding to `v4.f32`, `v2.f32`, or scalar `f32`).
#[allow(clippy::too_many_arguments)]
fn emit_channel_scan_rows(
    body: &mut Vec<String>,
    spec: ChunkedPrefixScanSpec,
    terms: ScanTerms,
    fields: &[&str],
    id_a: &str,
    id_b: &str,
    tile: u32,
    lanes: u32,
    loads: u32,
) {
    let (ld, st) = match lanes {
        4 => ("ld.global.v4.f32", "st.global.v4.f32"),
        2 => ("ld.global.v2.f32", "st.global.v2.f32"),
        1 => ("ld.global.f32", "st.global.f32"),
        other => unreachable!("unsupported channel scan vector width {other}"),
    };
    let advance = if spec.reverse { "sub" } else { "add" };
    body.extend([
        "shl.b64 %rd_c, %rd_c_idx, 2;".into(),
        "mov.u32 %r_row, %ctaid.z;".into(),
        "L_ROW:".into(),
        "setp.ge.u32 %p_done, %r_row, %r_rows;".into(),
        "@%p_done bra L_ROW_DONE;".into(),
        "mul.wide.u32 %rd_row, %r_row, %r_len;".into(),
        "mul.wide.u32 %rd_tot, %r_row, %r_ntiles;".into(),
        "mov.u32 %r_tile, %ctaid.y;".into(),
        "L_TILE:".into(),
        "setp.ge.u32 %p_done, %r_tile, %r_ntiles;".into(),
        "@%p_done bra L_TILE_DONE;".into(),
        format!("mul.lo.u32 %r_first, %r_tile, {tile};"),
        "sub.u32 %r_count, %r_len, %r_first;".into(),
        format!("min.u32 %r_count, %r_count, {tile};"),
    ]);
    if spec.has_carry_in || spec.emit_chunk_totals {
        body.push("cvt.u64.u32 %rd_index, %r_tile;".into());
        body.push("add.u64 %rd_index, %rd_tot, %rd_index;".into());
        body.push("mad.lo.u64 %rd_slot, %rd_index, %rd_step, %rd_c;".into());
    }
    for field in fields {
        if spec.has_carry_in {
            body.push(format!("add.u64 %rd_ptr, %rd_carry_{field}, %rd_slot;"));
            let dst = channel_reg_operand(&format!("%f_carry_{field}"), 0, lanes);
            body.push(format!("{ld} {dst}, [%rd_ptr];"));
        } else {
            let id = if *field == "a" { id_a } else { id_b };
            for lane in 0..lanes {
                body.push(format!("mov.f32 %f_carry_{field}{lane}, {id};"));
            }
        }
    }
    if spec.reverse {
        body.push("sub.u32 %r_first, %r_len, %r_first;".into());
        body.push("sub.u32 %r_first, %r_first, 1;".into());
    }
    body.push("cvt.u64.u32 %rd_index, %r_first;".into());
    body.push("add.u64 %rd_index, %rd_row, %rd_index;".into());
    body.push("mad.lo.u64 %rd_pos, %rd_index, %rd_step, %rd_c;".into());
    if terms.masked {
        body.push("mad.lo.u64 %rd_zero, %rd_index, 4, %rd_mask;".into());
    }
    body.push("L_TOKENS:".into());
    body.push("mov.u64 %rd_out_pos, %rd_pos;".into());
    for i in 0..loads {
        body.push(format!("setp.gt.u32 %p_in{i}, %r_count, {i};"));
        for field in fields {
            body.push(format!("add.u64 %rd_ptr, %rd_{field}, %rd_pos;"));
            let dst = channel_reg_operand(&format!("%f_{field}"), i * lanes, lanes);
            body.push(format!("@%p_in{i} {ld} {dst}, [%rd_ptr];"));
        }
        if terms.addend {
            body.push("add.u64 %rd_ptr, %rd_addend, %rd_pos;".into());
            let dst = channel_reg_operand("%f_add", i * lanes, lanes);
            body.push(format!("@%p_in{i} {ld} {dst}, [%rd_ptr];"));
        }
        if terms.masked {
            body.push(format!("@%p_in{i} ld.global.f32 %f_mask{i}, [%rd_zero];"));
            body.push(format!("{advance}.u64 %rd_zero, %rd_zero, 4;"));
        }
        body.push(format!("{advance}.u64 %rd_pos, %rd_pos, %rd_step;"));
    }
    for i in 0..loads {
        body.push(format!("@!%p_in{i} bra L_TOTAL;"));
        if terms.masked {
            body.push(format!("setp.neu.f32 %p_zero, %f_mask{i}, 0f00000000;"));
        }
        for lane in 0..lanes {
            let idx = i * lanes + lane;
            if terms.addend {
                body.push(format!("add.f32 %f_b{idx}, %f_b{idx}, %f_add{idx};"));
            }
            if terms.scale_bits != 1.0f32.to_bits() {
                body.push(format!("mul.rn.f32 %f_b{idx}, %f_b{idx}, 0f{:08X};", terms.scale_bits));
            }
            if terms.masked && !spec.reverse {
                body.push(format!("@%p_zero mov.f32 %f_b{idx}, 0f00000000;"));
            }
        }
        let store = |body: &mut Vec<String>| {
            for field in fields {
                body.push(format!("add.u64 %rd_ptr, %rd_out_{field}, %rd_out_pos;"));
                if terms.masked && spec.reverse && *field == "b" {
                    for lane in 0..lanes {
                        body.push(format!(
                            "selp.f32 %f_proj{lane}, 0f00000000, %f_carry_b{lane}, %p_zero;"
                        ));
                    }
                    let src = channel_reg_operand("%f_proj", 0, lanes);
                    body.push(format!("{st} [%rd_ptr], {src};"));
                } else {
                    let src = channel_reg_operand(&format!("%f_carry_{field}"), 0, lanes);
                    body.push(format!("{st} [%rd_ptr], {src};"));
                }
            }
        };
        if spec.exclusive {
            store(body);
        }
        for lane in 0..lanes {
            let idx = i * lanes + lane;
            let (ca, cb) = (format!("%f_carry_a{lane}"), format!("%f_carry_b{lane}"));
            let (ra, rb) = (format!("%f_a{idx}"), format!("%f_b{idx}"));
            emit_scan_combine(body, spec.op, (&ca, &cb), (&ra, &rb), (&ca, &cb));
        }
        if !spec.exclusive {
            store(body);
        }
        body.push(format!("{advance}.u64 %rd_out_pos, %rd_out_pos, %rd_step;"));
    }
    body.push(format!("sub.u32 %r_count, %r_count, {loads};"));
    body.push("setp.ne.u32 %p_done, %r_count, 0;".into());
    body.push("@%p_done bra L_TOKENS;".into());
    body.push("L_TOTAL:".into());
    if spec.emit_chunk_totals {
        for field in fields {
            body.push(format!("add.u64 %rd_ptr, %rd_tot_{field}, %rd_slot;"));
            let src = channel_reg_operand(&format!("%f_carry_{field}"), 0, lanes);
            body.push(format!("{st} [%rd_ptr], {src};"));
        }
    }
    body.extend([
        "sub.u32 %r_rem, %r_ntiles, %r_tile;".into(),
        "add.u32 %r_tile, %r_tile, %r_gy;".into(),
        "setp.gt.u32 %p_done, %r_rem, %r_gy;".into(),
        "@%p_done bra L_TILE;".into(),
        "L_TILE_DONE:".into(),
        "sub.u32 %r_rem, %r_rows, %r_row;".into(),
        "add.u32 %r_row, %r_row, %r_gz;".into(),
        "setp.gt.u32 %p_done, %r_rem, %r_gz;".into(),
        "@%p_done bra L_ROW;".into(),
        "L_ROW_DONE:".into(),
    ]);
}

/// Walks `grid.x` in contiguous 64-bit lane units (`cx * threads + tid`, stride `gx * threads`)
/// for one planned vector width `lanes` in `{1, 2, 4}`, invoking `emit_body(body, lanes)` with
/// `%rd_c_idx = lane * lanes < channels`.
fn emit_channel_grid_walk(
    body: &mut Vec<String>,
    threads: u32,
    lanes: u32,
    cx_src: &str,
    gx_src: &str,
    mut emit_body: impl FnMut(&mut Vec<String>, u32),
) {
    let shift = lanes.trailing_zeros();
    body.extend([
        format!("mov.u32 %r_gx, {gx_src};"),
        "mov.u32 %r_tid, %tid.x;".into(),
        format!("mov.u32 %r_cx, {cx_src};"),
        "cvt.u64.u32 %rd_channels, %r_channels;".into(),
        format!("mul.wide.u32 %rd_c0, %r_cx, {threads};"),
        "cvt.u64.u32 %rd_c, %r_tid;".into(),
        "add.u64 %rd_c0, %rd_c0, %rd_c;".into(),
        format!("mul.wide.u32 %rd_stride, %r_gx, {threads};"),
        "shl.b64 %rd_step, %rd_channels, 2;".into(),
    ]);
    if shift > 0 {
        body.push(format!("shr.u64 %rd_limit, %rd_channels, {shift};"));
    } else {
        body.push("mov.u64 %rd_limit, %rd_channels;".into());
    }
    body.extend([
        "setp.ge.u64 %p_done, %rd_c0, %rd_limit;".into(),
        "@%p_done bra L_exit;".into(),
        "L_CHANNEL:".into(),
    ]);
    if shift > 0 {
        body.push(format!("shl.b64 %rd_c_idx, %rd_c0, {shift};"));
    } else {
        body.push("mov.u64 %rd_c_idx, %rd_c0;".into());
    }
    emit_body(body, lanes);
    body.extend([
        "add.u64 %rd_c0, %rd_c0, %rd_stride;".into(),
        "setp.lt.u64 %p_done, %rd_c0, %rd_limit;".into(),
        "@%p_done bra L_CHANNEL;".into(),
        "L_exit:".into(),
    ]);
}

/// Load and scale the terms before advancing the channel carries.
pub fn emit_channel_scan_with_terms(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
    terms: ScanTerms,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_chunked_prefix_scan_inner(spec, facts, Some(terms))?;
    let threads = plan.threads_per_block;
    let lanes = plan.vec_elems;
    let tile = threads * 4;
    let affine = spec.op == PrefixScanOp::Affine;
    let fields = if affine { &["a", "b"][..] } else { &["b"][..] };
    let loads: u32 = if affine { 2 } else { 4 };
    let (id_a, id_b) = scan_identity(spec.op);
    let mut body = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    let mut pointers = Vec::new();
    for field in fields {
        for (role, used) in [("", true), ("out_", true), ("carry_", spec.has_carry_in), ("tot_", spec.emit_chunk_totals)] {
            if used {
                let ptr = format!("%rd_{role}{field}");
                body.push(format!("ld.param.u64 {ptr}, [p_{role}{field}];"));
                body.push(format!("cvta.to.global.u64 {ptr}, {ptr};"));
                pointers.push(ptr);
            }
        }
    }
    for (field, used) in [("addend", terms.addend), ("mask", terms.masked)] {
        if used {
            body.push(format!("ld.param.u64 %rd_{field}, [p_{field}];"));
            body.push(format!("cvta.to.global.u64 %rd_{field}, %rd_{field};"));
            pointers.push(format!("%rd_{field}"));
        }
    }
    body.extend([
        "ld.param.u32 %r_rows, [p_rows];".into(),
        "ld.param.u32 %r_len, [p_len];".into(),
        "ld.param.u32 %r_channels, [p_channels];".into(),
        "mov.u32 %r_gy, %nctaid.y;".into(),
        "mov.u32 %r_gz, %nctaid.z;".into(),
        "sub.u32 %r_ntiles, %r_len, 1;".into(),
        format!("div.u32 %r_ntiles, %r_ntiles, {tile};"),
        "add.u32 %r_ntiles, %r_ntiles, 1;".into(),
    ]);
    emit_channel_grid_walk(&mut body, threads, lanes, "%ctaid.x", "%nctaid.x", |body, lanes| {
        emit_channel_scan_rows(body, spec, terms, fields, id_a, id_b, tile, lanes, loads);
    });
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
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
        PtxRegDecl::bank(PtxType::F32, "%f_carry_b", lanes),
        PtxRegDecl::bank(PtxType::F32, "%f_b", loads * lanes),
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
    let symbol = scan_symbol(spec, tile, &format!("_channels_v{lanes}{extra}"));
    finalize_planned_row_kernel(Emitter::PrefixScan, facts, planned, symbol, None, regs, body)
}

fn scan_symbol(spec: ChunkedPrefixScanSpec, tile: u32, layout: &str) -> String {
    let dir = if spec.reverse { "rev" } else { "fwd" };
    let spec_key = format!(
        "rime_rows_scan_{}_{}_{dir}_t{tile}{layout}{}_{}",
        spec.op.tag(),
        if spec.exclusive { "excl" } else { "incl" },
        [
            if spec.emit_chunk_totals { "_tot" } else { "" },
            if spec.has_carry_in { "_cin" } else { "" },
            if spec.uses_pdl { "_pdl" } else { "" },
        ].concat(),
        spec.target_sm,
    );
    crate::codegen::ir::kernel_symbol(
        &format!("rime_rows_scan_{}_{dir}", spec.op.tag()),
        &spec_key,
    )
}

/// Emit a hierarchical row scan using the target's hardware facts.
pub fn emit_chunked_prefix_scan_ptx_with_facts(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let (plan, planned) = plan_chunked_prefix_scan_inner(spec, facts, None)?;
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let tile_elems = threads * 4;
    let is_affine = matches!(spec.op, PrefixScanOp::Affine);
    let wa_off = plan.reduce_scratch_bytes;
    let wb_off = wa_off + warps * 4;

    let (id_a, id_b) = scan_identity(spec.op);
    let kernel_name = scan_symbol(spec, tile_elems, "");

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 4 hierarchical 2-level chunked prefix scan (4x coarsened, warp shfl.up)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if is_affine {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        body.push("ld.param.u64 %rd_oa, [p_out_a];".into());
        body.push("cvta.to.global.u64 %rd_oa, %rd_oa;".into());
    }
    body.push("ld.param.u64 %rd_b, [p_b];".into());
    body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
    body.push("ld.param.u64 %rd_ob, [p_out_b];".into());
    body.push("cvta.to.global.u64 %rd_ob, %rd_ob;".into());
    if spec.has_carry_in {
        if is_affine {
            body.push("ld.param.u64 %rd_ca, [p_carry_a];".into());
            body.push("cvta.to.global.u64 %rd_ca, %rd_ca;".into());
        }
        body.push("ld.param.u64 %rd_cb, [p_carry_b];".into());
        body.push("cvta.to.global.u64 %rd_cb, %rd_cb;".into());
    }
    if spec.emit_chunk_totals {
        if is_affine {
            body.push("ld.param.u64 %rd_ta, [p_tot_a];".into());
            body.push("cvta.to.global.u64 %rd_ta, %rd_ta;".into());
        }
        body.push("ld.param.u64 %rd_tb, [p_tot_b];".into());
        body.push("cvta.to.global.u64 %rd_tb, %rd_tb;".into());
    }
    body.push("ld.param.u32 %r_rows, [p_rows];".into());
    body.push("ld.param.u32 %r_len, [p_len];".into());
    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("mov.u32 %r_tile, %ctaid.y;".into());
    body.push("mov.u32 %r_gy, %nctaid.y;".into());
    body.push("setp.ge.u32 %p_oob, %r_row, %r_rows;".into());
    body.push("@%p_oob bra L_exit;".into());
    body.push("setp.eq.u32 %p_oob, %r_len, 0;".into());
    body.push("@%p_oob bra L_exit;".into());
    // Compute exact `ntiles = ((len - 1) / tile_elems) + 1` once without `u32` addition overflow.
    body.push("sub.u32 %r_ntiles, %r_len, 1;".into());
    body.push(format!("div.u32 %r_ntiles, %r_ntiles, {tile_elems};"));
    body.push("add.u32 %r_ntiles, %r_ntiles, 1;".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("shl.b32 %r_t4, %r_tid, 2;".into());
    body.push("mul.wide.u32 %rd_row_el, %r_row, %r_len;".into());
    body.push("shl.b64 %rd_row_b, %rd_row_el, 2;".into());
    if is_affine {
        body.push("add.u64 %rd_a_row, %rd_a, %rd_row_b;".into());
        body.push("add.u64 %rd_oa_row, %rd_oa, %rd_row_b;".into());
    }
    body.push("add.u64 %rd_b_row, %rd_b, %rd_row_b;".into());
    body.push("add.u64 %rd_ob_row, %rd_ob, %rd_row_b;".into());

    body.push("mov.u64 %rd_smem, smem_row;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_wa_base, %r_smem_base, {wa_off};"));
    body.push(format!("add.u32 %r_wb_base, %r_smem_base, {wb_off};"));

    // Grid-stride tile loop over `tile = ctaid.y, ctaid.y + gridDim.y, ... < ntiles` so
    // arbitrarily long sequences stay strictly within CUDA's `grid.y <= 65,535` hardware limit.
    body.push("L_TILE:".into());
    body.push("setp.ge.u32 %p_oob, %r_tile, %r_ntiles;".into());
    body.push("@%p_oob bra L_exit;".into());
    body.push(format!("mul.lo.u32 %r_tbase, %r_tile, {tile_elems};"));
    body.push("sub.u32 %r_rem, %r_len, %r_tbase;".into());

    // 1. Load 4 logical elements per thread (`loc = tid*4 + j < len - tbase`, reversed via `len - 1 - idx`),
    //    coalescing into 128-bit `ld.global.v4.f32` whenever all 4 elements are in-bounds and 16B aligned.
    for j in 0..4u32 {
        body.push(format!("add.u32 %r_loc, %r_t4, {j};"));
        body.push(format!("setp.lt.u32 %p_in{j}, %r_loc, %r_rem;"));
        body.push(format!("add.u32 %r_idx{j}, %r_tbase, %r_loc;"));
        if spec.reverse {
            body.push(format!("sub.u32 %r_pidx{j}, %r_len, 1;"));
            body.push(format!("sub.u32 %r_pidx{j}, %r_pidx{j}, %r_idx{j};"));
        } else {
            body.push(format!("mov.u32 %r_pidx{j}, %r_idx{j};"));
        }
    }
    let order = if spec.reverse { [3, 2, 1, 0] } else { [0, 1, 2, 3] };
    let inputs: &[(&str, &str, &str)] = if is_affine {
        &[("%rd_a_row", "%f_a", id_a), ("%rd_b_row", "%f_b", id_b)]
    } else {
        &[("%rd_b_row", "%f_b", id_b)]
    };
    for &(row, bank, id) in inputs {
        let tag = format!("L_LD{}", &bank[3..]);
        body.push(format!("@!%p_in3 bra {tag}_s;"));
        body.push(format!("mul.wide.u32 %rd_off, %r_pidx{}, 4;", order[0]));
        body.push(format!("add.u64 %rd_ptr, {row}, %rd_off;"));
        emit_branch_unless_vector_aligned(&mut body, "%rd_ptr", &format!("{tag}_s"));
        let lanes = order.map(|j| format!("{bank}{j}")).join(", ");
        body.push(format!("ld.global.v4.f32 {{{lanes}}}, [%rd_ptr];"));
        body.push(format!("bra {tag}_done;"));
        body.push(format!("{tag}_s:"));
        for j in 0..4u32 {
            body.push(format!("mov.f32 {bank}{j}, {id};"));
            body.push(format!("@!%p_in{j} bra {tag}_e{j};"));
            body.push(format!("mul.wide.u32 %rd_off, %r_pidx{j}, 4;"));
            body.push(format!("add.u64 %rd_ptr, {row}, %rd_off;"));
            body.push(format!("ld.global.f32 {bank}{j}, [%rd_ptr];"));
            body.push(format!("{tag}_e{j}:"));
        }
        body.push(format!("{tag}_done:"));
    }

    // 2. Thread-local 4-element inclusive prefix scan.
    if is_affine {
        body.push("mov.f32 %f_pa0, %f_a0;".into());
    }
    body.push("mov.f32 %f_pb0, %f_b0;".into());
    for j in 1..4u32 {
        let p = j - 1;
        emit_scan_combine(
            &mut body,
            spec.op,
            (&format!("%f_pa{p}"), &format!("%f_pb{p}")),
            (&format!("%f_a{j}"), &format!("%f_b{j}")),
            (&format!("%f_pa{j}"), &format!("%f_pb{j}")),
        );
    }

    // 3. Warp-level Hillis-Steele inclusive prefix scan on per-thread totals `(pa3, pb3)`.
    if is_affine {
        body.push("mov.f32 %f_wa, %f_pa3;".into());
    }
    body.push("mov.f32 %f_wb, %f_pb3;".into());
    for delta in [1u32, 2, 4, 8, 16] {
        if is_affine {
            body.push("mov.b32 %b_shfl_in, %f_wa;".into());
            body.push(format!("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff;"));
            body.push("mov.b32 %f_sa, %b_shfl_out;".into());
        }
        body.push("mov.b32 %b_shfl_in, %f_wb;".into());
        body.push(format!("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff;"));
        body.push("mov.b32 %f_sb, %b_shfl_out;".into());
        body.push(format!("setp.ge.u32 %p_up, %r_lane, {delta};"));
        emit_scan_combine(
            &mut body,
            spec.op,
            ("%f_sa", "%f_sb"),
            ("%f_wa", "%f_wb"),
            ("%f_ta", "%f_tb"),
        );
        if is_affine {
            body.push("selp.f32 %f_wa, %f_ta, %f_wa, %p_up;".into());
        }
        body.push("selp.f32 %f_wb, %f_tb, %f_wb, %p_up;".into());
    }

    // Exclusive prefix from preceding lanes in the same warp (`lane == 0` gets identity).
    if is_affine {
        body.push("mov.b32 %b_shfl_in, %f_wa;".into());
        body.push("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, 1, 0, 0xffffffff;".into());
        body.push("mov.b32 %f_la, %b_shfl_out;".into());
    }
    body.push("mov.b32 %b_shfl_in, %f_wb;".into());
    body.push("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, 1, 0, 0xffffffff;".into());
    body.push("mov.b32 %f_lb, %b_shfl_out;".into());
    body.push("setp.gt.u32 %p_up, %r_lane, 0;".into());
    if is_affine {
        body.push(format!("selp.f32 %f_la, %f_la, {id_a}, %p_up;"));
    }
    body.push(format!("selp.f32 %f_lb, %f_lb, {id_b}, %p_up;"));

    // 4. Cross-warp SMEM prefix scan (`lane == 31` publishes warp total -> thread 0 scans `warps`).
    body.push("setp.eq.u32 %p_l31, %r_lane, 31;".into());
    body.push("@!%p_l31 bra L_W_PUB_DONE;".into());
    body.push("shl.b32 %r_soff, %r_warp, 2;".into());
    if is_affine {
        body.push("add.u32 %r_saddr, %r_wa_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_wa;".into());
    }
    body.push("add.u32 %r_saddr, %r_wb_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_wb;".into());
    body.push("L_W_PUB_DONE:".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_W_SCAN_DONE;".into());
    if is_affine {
        body.push(format!("mov.f32 %f_ra, {id_a};"));
    }
    body.push(format!("mov.f32 %f_rb, {id_b};"));
    for w in 0..warps {
        let woff = w * 4;
        if is_affine {
            body.push(format!("ld.shared.f32 %f_sa, [%r_wa_base + {woff}];"));
            body.push(format!("st.shared.f32 [%r_wa_base + {woff}], %f_ra;"));
        }
        body.push(format!("ld.shared.f32 %f_sb, [%r_wb_base + {woff}];"));
        body.push(format!("st.shared.f32 [%r_wb_base + {woff}], %f_rb;"));
        emit_scan_combine(
            &mut body,
            spec.op,
            ("%f_ra", "%f_rb"),
            ("%f_sa", "%f_sb"),
            ("%f_ra", "%f_rb"),
        );
    }
    if spec.emit_chunk_totals {
        body.push("mul.wide.u32 %rd_off, %r_row, %r_ntiles;".into());
        body.push("cvt.u64.u32 %rd_ptr, %r_tile;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        if spec.has_carry_in {
            if is_affine {
                body.push("add.u64 %rd_ptr, %rd_ca, %rd_off;".into());
                body.push("ld.global.f32 %f_sa, [%rd_ptr];".into());
            }
            body.push("add.u64 %rd_ptr, %rd_cb, %rd_off;".into());
            body.push("ld.global.f32 %f_sb, [%rd_ptr];".into());
            emit_scan_combine(
                &mut body,
                spec.op,
                ("%f_sa", "%f_sb"),
                ("%f_ra", "%f_rb"),
                ("%f_ra", "%f_rb"),
            );
        }
        if is_affine {
            body.push("add.u64 %rd_ptr, %rd_ta, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_ra;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_tb, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_rb;".into());
    }
    body.push("L_W_SCAN_DONE:".into());
    body.push("bar.sync 0;".into());

    // 5. Combine optional tile `carry_in` ∘ `warp_excl_prefix` ∘ `lane_excl_prefix`.
    body.push("shl.b32 %r_soff, %r_warp, 2;".into());
    if is_affine {
        body.push("add.u32 %r_saddr, %r_wa_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_ra, [%r_saddr];".into());
    }
    body.push("add.u32 %r_saddr, %r_wb_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_rb, [%r_saddr];".into());
    if spec.has_carry_in {
        body.push("mul.wide.u32 %rd_off, %r_row, %r_ntiles;".into());
        body.push("cvt.u64.u32 %rd_ptr, %r_tile;".into());
        body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
        body.push("shl.b64 %rd_off, %rd_off, 2;".into());
        if is_affine {
            body.push("add.u64 %rd_ptr, %rd_ca, %rd_off;".into());
            body.push("ld.global.f32 %f_sa, [%rd_ptr];".into());
        }
        body.push("add.u64 %rd_ptr, %rd_cb, %rd_off;".into());
        body.push("ld.global.f32 %f_sb, [%rd_ptr];".into());
        emit_scan_combine(
            &mut body,
            spec.op,
            ("%f_sa", "%f_sb"),
            ("%f_ra", "%f_rb"),
            ("%f_ra", "%f_rb"),
        );
    }
    emit_scan_combine(
        &mut body,
        spec.op,
        ("%f_ra", "%f_rb"),
        ("%f_la", "%f_lb"),
        ("%f_prea", "%f_preb"),
    );

    // 6. Emit final 4 elements (inclusive or exclusive) and store to global output, together where all are in
    //    the row and start at a multiple of 16 bytes.
    for j in 0..4u32 {
        let (oa, ob) = (format!("%f_oa{j}"), format!("%f_ob{j}"));
        // The exclusive prefix ends before the element.
        let last = if spec.exclusive { j.checked_sub(1) } else { Some(j) };
        if let Some(p) = last {
            emit_scan_combine(
                &mut body,
                spec.op,
                ("%f_prea", "%f_preb"),
                (&format!("%f_pa{p}"), &format!("%f_pb{p}")),
                (&oa, &ob),
            );
        } else {
            if is_affine {
                body.push(format!("mov.f32 {oa}, %f_prea;"));
            }
            body.push(format!("mov.f32 {ob}, %f_preb;"));
        }
    }
    let results: &[(&str, &str)] =
        if is_affine { &[("%rd_oa_row", "%f_oa"), ("%rd_ob_row", "%f_ob")] } else { &[("%rd_ob_row", "%f_ob")] };
    // A reversed row stores its last element first (same `order` as Step 1).
    for (row, bank) in results {
        let elements = format!("L_ST{}", &bank[3..]);
        body.push(format!("@!%p_in3 bra {elements}_0;"));
        body.push(format!("mul.wide.u32 %rd_off, %r_pidx{}, 4;", order[0]));
        body.push(format!("add.u64 %rd_ptr, {row}, %rd_off;"));
        emit_branch_unless_vector_aligned(&mut body, "%rd_ptr", &format!("{elements}_0"));
        let lanes = order.map(|j| format!("{bank}{j}")).join(", ");
        body.push(format!("st.global.v4.f32 [%rd_ptr], {{{lanes}}};"));
        body.push(format!("bra {elements}_4;"));
        for j in 0..4u32 {
            body.push(format!("{elements}_{j}:"));
            body.push(format!("@!%p_in{j} bra {elements}_4;"));
            body.push(format!("mul.wide.u32 %rd_off, %r_pidx{j}, 4;"));
            body.push(format!("add.u64 %rd_ptr, {row}, %rd_off;"));
            body.push(format!("st.global.f32 [%rd_ptr], {bank}{j};"));
        }
        body.push(format!("{elements}_4:"));
    }
    // Order Step 5 SMEM reads before the next tile's Step 4 SMEM writes.
    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_tile, %r_tile, %r_gy;".into());
    body.push("bra L_TILE;".into());

    body.push("L_exit:".into());
    if spec.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_in0", "%p_in1", "%p_in2", "%p_in3", "%p_up", "%p_l31", "%p_t0", "%p_ninf", "%p_low"],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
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
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_a0", "%f_a1", "%f_a2", "%f_a3", "%f_b0", "%f_b1", "%f_b2", "%f_b3",
                "%f_pa0", "%f_pa1", "%f_pa2", "%f_pa3", "%f_pb0", "%f_pb1", "%f_pb2", "%f_pb3",
                "%f_wa", "%f_wb", "%f_sa", "%f_sb", "%f_ta", "%f_tb", "%f_la", "%f_lb",
                "%f_ra", "%f_rb", "%f_prea", "%f_preb", "%f_oa0", "%f_oa1", "%f_oa2",
                "%f_oa3", "%f_ob0", "%f_ob1", "%f_ob2", "%f_ob3",
                "%f_mx", "%f_mn", "%f_df", "%f_nb",
            ],
        ),
    ];

    finalize_planned_row_kernel(
        Emitter::PrefixScan,
        facts,
        planned,
        kernel_name,
        Some("smem_row".into()),
        reg_decls,
        body,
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
            let mut body = vec![
                "ld.param.u64 %rd_v, [p_visits];".into(),
                "ld.param.u64 %rd_l, [p_last];".into(),
                "ld.param.u32 %r_channels, [p_channels];".into(),
                "ld.param.u32 %r_in_cx, [p_cx];".into(),
                "ld.param.u32 %r_in_gx, [p_gx];".into(),
            ];
            emit_channel_grid_walk(&mut body, threads, lanes, "%r_in_cx", "%r_in_gx", |body, lanes| {
                body.extend([
                    "cvt.u64.u32 %rd_ptr, %r_tid;".into(),
                    "shl.b64 %rd_ptr, %rd_ptr, 2;".into(),
                    "add.u64 %rd_ptr, %rd_v, %rd_ptr;".into(),
                    "ld.global.u32 %r_rem, [%rd_ptr];".into(),
                    format!("add.u32 %r_rem, %r_rem, {lanes};"),
                    "st.global.u32 [%rd_ptr], %r_rem;".into(),
                    "cvt.u64.u32 %rd_ptr, %r_tid;".into(),
                    "shl.b64 %rd_ptr, %rd_ptr, 3;".into(),
                    "add.u64 %rd_ptr, %rd_l, %rd_ptr;".into(),
                    "st.global.u64 [%rd_ptr], %rd_c_idx;".into(),
                ]);
            });
            body.push("ret;".into());
            let stmts = crate::codegen::inst::parse_ptx_body(&body).expect("parse channel walk probe");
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
}
