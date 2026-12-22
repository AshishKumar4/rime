//! Stage 4 High-Occupancy `top_k_mask` & Hierarchical Chunked Prefix Scan (`Add`, `Mul`,
//! `LogSumExp`, and linear-recurrence `Affine` `(a, b) ∘ (a', b') = (a*a', a'*b + b')`, inclusive/
//! exclusive, forward/reverse, multi-tile carry-in/carry-out) Direct PTX Emitters (`sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{
    ChunkedPrefixScanSpec, PrefixScanOp, RowSpecError, TopKMaskSpec,
    validate_chunked_prefix_scan_spec, validate_top_k_mask_spec,
};
use crate::codegen::rows::primitives::{
    emit_branch_unless_vector_aligned, emit_f32_order_key_u32, emit_scalar_load_to_f32,
    emit_scalar_store_from_f32, emit_warp_argmax_key_idx, finalize_row_kernel, io_to_buffer_dtype,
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

/// Emits high-occupancy Top-K logit/mask kernel using caller-supplied hardware facts.
pub fn emit_top_k_mask_ptx_with_facts(
    spec: TopKMaskSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let plan = validate_top_k_mask_spec(spec, facts)?;
    if !spec.emit_indices && !spec.emit_values {
        return emit_top_k_mask_radix_ptx(spec, plan);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let eb = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let warp_key_off = plan.reduce_scratch_bytes;
    let warp_idx_off = warp_key_off + warps * 4;
    let frontier_off = warp_idx_off + warps * 4;

    let kernel_name = format!(
        "rime_rows_topk_mask_k{top_k}_{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.has_keep { "_keep" } else { "" },
        if spec.mask_output { "_u8" } else { "" },
        if spec.emit_indices { "_idx" } else { "" },
        if spec.emit_values { "_val" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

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
        ret_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(top_k), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.emit_values {
        params.push(PtxParam { name: "p_values".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(2), dims: [eq_r, DimConstraint::Fixed(top_k), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(1),
        GridDimRule::Fixed(1),
    ],
    smem_bytes: plan.total_smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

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

    finalize_row_kernel(
        Emitter::TopKMask,
        spec.target_sm,
        spec.io_dtype,
        plan.total_smem_bytes,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        kernel_name,
        params,
        Some("smem_row".into()),
        reg_decls,
        body,
        formal_abi,
    )
}

/// Emits `O(V)` 3-pass 11/11/10-bit SMEM radix-select Top-K + warp-ballot lowest-index tie cutoff
/// (4 streaming passes for ANY `K` from `1` to `V`, including `K = 2048` at `V = 131072`).
fn emit_top_k_mask_radix_ptx(
    spec: TopKMaskSpec,
    plan: crate::codegen::rows::plan::RowLaunchPlan,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let eb = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let hist_off = plan.reduce_scratch_bytes;
    let warp_off = hist_off + 8192;
    let state_off = warp_off + 128;

    let kernel_name = format!(
        "rime_rows_topk_radix_k{top_k}_{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.has_keep { "_keep" } else { "" },
        if spec.mask_output { "_u8" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let u8_mask = dtype_bit(BufferDType::U8);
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
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);
    let ret_specs = vec![FormalBufferSpec {
        dtype_mask: if spec.mask_output { u8_mask } else { io_mask },
        rank: Some(2),
        dims: [eq_r, eq_v, d_any, d_any, d_any],
        same_dtype_as_arg: if spec.mask_output { None } else { Some(0) },
    }];

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(1),
        GridDimRule::Fixed(1),
    ],
    smem_bytes: plan.total_smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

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

    body.push("mov.u32 %r_prefix, 0;".into());
    body.push(format!("mov.u32 %r_rem_k, {top_k};"));

    // Passes 0, 1, 2: 11-bit (bits 31..21), 11-bit (bits 20..10), 10-bit (bits 9..0).
    let passes: [(u32, u32, u32, u32); 3] = [
        (21, 2048, 0x7FF, 0x0000_0000),
        (10, 2048, 0x7FF, 0xFFE0_0000),
        (0, 1024, 0x3FF, 0xFFFF_FC00),
    ];
    for (p, (shift, nbins, bin_mask, prefix_mask)) in passes.into_iter().enumerate() {
        let per_lane = nbins / 32;
        // Zero histogram bins in SMEM.
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push(format!("L_Z{p}: setp.ge.u32 %p_done, %r_i, {nbins}; @%p_done bra L_ZE{p};"));
        body.push("shl.b32 %r_soff, %r_i, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
        body.push("st.shared.u32 [%r_saddr], 0;".into());
        body.push(format!("add.u32 %r_i, %r_i, {threads}; bra L_Z{p}; L_ZE{p}: bar.sync 0;"));

        // Stream row once and atomically bin matching keys.
        body.push("mov.u32 %r_c, %r_tid;".into());
        body.push(format!("L_H{p}: setp.ge.u32 %p_done, %r_c, %r_cols; @%p_done bra L_HE{p};"));
        if spec.has_keep {
            body.push("cvt.u64.u32 %rd_off, %r_c; add.u64 %rd_ptr, %rd_keep_row, %rd_off;".into());
            body.push("ld.global.u8 %r_kv, [%rd_ptr]; setp.ne.u32 %p_keep, %r_kv, 0;".into());
            body.push(format!("mov.u32 %r_key, 0; @!%p_keep bra L_HK{p};"));
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb}; add.u64 %rd_ptr, %rd_in_row, %rd_off;"));
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
        if spec.has_keep {
            body.push(format!("L_HK{p}:"));
        }
        if p > 0 {
            body.push(format!("and.b32 %r_tmp, %r_key, 0x{prefix_mask:08x};"));
            body.push(format!("setp.eq.u32 %p_match, %r_tmp, %r_prefix; @!%p_match bra L_HN{p};"));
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
        body.push(format!("L_HN{p}: add.u32 %r_c, %r_c, {threads}; bra L_H{p}; L_HE{p}: bar.sync 0;"));

        // Warp 0 parallel descending suffix scan across 32 lanes (64 or 32 bins/lane).
        body.push(format!("@!%p_w0 bra L_S{p}_DONE;"));
        body.push(format!("mul.lo.u32 %r_seg_hi, %r_lane, {per_lane};"));
        body.push(format!("sub.u32 %r_seg_hi, {}, %r_seg_hi;", nbins - 1));
        body.push("mov.u32 %r_cnt, 0; mov.u32 %r_j, 0;".into());
        body.push(format!("L_SC{p}: setp.ge.u32 %p_done, %r_j, {per_lane}; @%p_done bra L_SCE{p};"));
        body.push("sub.u32 %r_b, %r_seg_hi, %r_j; shl.b32 %r_soff, %r_b, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
        body.push("ld.shared.u32 %r_hv, [%r_saddr]; add.u32 %r_cnt, %r_cnt, %r_hv;".into());
        body.push(format!("add.u32 %r_j, %r_j, 1; bra L_SC{p}; L_SCE{p}:"));

        // Warp inclusive prefix sum of `%r_cnt` via `shfl.sync.up.b32`.
        body.push("mov.u32 %r_incl, %r_cnt;".into());
        for delta in [1u32, 2, 4, 8, 16] {
            body.push("mov.b32 %b_shfl_in, %r_incl;".into());
            body.push(format!("shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff;"));
            body.push("mov.b32 %r_peer, %b_shfl_out;".into());
            body.push(format!("setp.ge.u32 %p_up, %r_lane, {delta};"));
            body.push("add.u32 %r_tmp, %r_incl, %r_peer; selp.u32 %r_incl, %r_tmp, %r_incl, %p_up;".into());
        }
        body.push("sub.u32 %r_excl, %r_incl, %r_cnt;".into());
        // Unique winning lane satisfies `excl < rem_k && rem_k <= incl`.
        body.push("setp.lt.u32 %p_lo, %r_excl, %r_rem_k; setp.le.u32 %p_hi, %r_rem_k, %r_incl;".into());
        body.push(format!("and.pred %p_win, %p_lo, %p_hi; @!%p_win bra L_S{p}_DONE;"));
        body.push("mov.u32 %r_acc, %r_excl; mov.u32 %r_j, 0;".into());
        body.push(format!("L_SW{p}: setp.ge.u32 %p_done, %r_j, {per_lane}; @%p_done bra L_S{p}_DONE;"));
        body.push("sub.u32 %r_b, %r_seg_hi, %r_j; shl.b32 %r_soff, %r_b, 2; add.u32 %r_saddr, %r_hist_base, %r_soff;".into());
        body.push("ld.shared.u32 %r_hv, [%r_saddr]; add.u32 %r_next_acc, %r_acc, %r_hv;".into());
        body.push(format!("setp.ge.u32 %p_hit, %r_next_acc, %r_rem_k; @!%p_hit bra L_SWN{p};"));
        body.push("sub.u32 %r_new_rem, %r_rem_k, %r_acc;".into());
        if shift > 0 {
            body.push(format!("shl.b32 %r_b, %r_b, {shift};"));
        }
        body.push("or.b32 %r_new_pre, %r_prefix, %r_b;".into());
        body.push("st.shared.u32 [%r_state_base], %r_new_pre; st.shared.u32 [%r_state_base + 4], %r_new_rem;".into());
        body.push(format!("bra L_S{p}_DONE;"));
        body.push(format!("L_SWN{p}: mov.u32 %r_acc, %r_next_acc; add.u32 %r_j, %r_j, 1; bra L_SW{p};"));
        body.push(format!("L_S{p}_DONE: bar.sync 0;"));
        body.push("ld.shared.u32 %r_prefix, [%r_state_base]; ld.shared.u32 %r_rem_k, [%r_state_base + 4];".into());
    }

    // Pass 4: Contiguous CTA chunks + warp-ballot tie prefix for exact lowest-index tie cutoff.
    body.push("mov.u32 %r_run_ties, 0; mov.u32 %r_cbase, 0;".into());
    body.push("L_P4:".into());
    body.push("setp.ge.u32 %p_done, %r_cbase, %r_cols; @%p_done bra L_exit;".into());
    body.push("add.u32 %r_c, %r_cbase, %r_tid; setp.lt.u32 %p_in, %r_c, %r_cols;".into());
    body.push("setp.ne.u32 %p_keep, %r_tid, %r_tid;".into()); // false
    body.push("setp.ne.u32 %p_above, %r_tid, %r_tid;".into()); // false
    body.push("setp.ne.u32 %p_tie, %r_tid, %r_tid;".into()); // false
    body.push("@!%p_in bra L_P4_BALLOT;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb}; add.u64 %rd_ptr, %rd_in_row, %rd_off;"));
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    if spec.has_keep {
        body.push("cvt.u64.u32 %rd_koff, %r_c; add.u64 %rd_ptr, %rd_keep_row, %rd_koff;".into());
        body.push("ld.global.u8 %r_kv, [%rd_ptr]; setp.ne.u32 %p_keep, %r_kv, 0;".into());
        body.push("@!%p_keep bra L_P4_BALLOT;".into());
    } else {
        body.push("setp.eq.u32 %p_keep, %r_tid, %r_tid;".into()); // true
    }
    emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    body.push("setp.gt.u32 %p_above, %r_key, %r_prefix;".into());
    body.push("setp.eq.u32 %p_tie, %r_key, %r_prefix;".into());

    body.push("L_P4_BALLOT:".into());
    body.push("vote.sync.ballot.b32 %r_bmask, %p_tie, 0xffffffff;".into());
    body.push("popc.b32 %r_wcnt, %r_bmask;".into());
    body.push("shl.b32 %r_lmask, 1, %r_lane; sub.u32 %r_lmask, %r_lmask, 1;".into());
    body.push("and.b32 %r_lmask, %r_bmask, %r_lmask; popc.b32 %r_lrank, %r_lmask;".into());
    body.push("@!%p_lane0 bra L_P4_WSTORE;".into());
    body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_warp_base, %r_soff;".into());
    body.push("st.shared.u32 [%r_saddr], %r_wcnt;".into());
    body.push("L_P4_WSTORE: bar.sync 0;".into());
    body.push("@!%p_t0 bra L_P4_WSCAN;".into());
    body.push("mov.u32 %r_acc, 0;".into());
    for w in 0..warps {
        let woff = w * 4;
        body.push(format!("ld.shared.u32 %r_hv, [%r_warp_base + {woff}];"));
        body.push(format!("st.shared.u32 [%r_warp_base + {woff}], %r_acc;"));
        body.push("add.u32 %r_acc, %r_acc, %r_hv;".into());
    }
    body.push("st.shared.u32 [%r_state_base + 8], %r_acc;".into());
    body.push("L_P4_WSCAN: bar.sync 0;".into());
    body.push("shl.b32 %r_soff, %r_warp, 2; add.u32 %r_saddr, %r_warp_base, %r_soff;".into());
    body.push("ld.shared.u32 %r_wpre, [%r_saddr]; ld.shared.u32 %r_cties, [%r_state_base + 8];".into());

    body.push("add.u32 %r_trank, %r_run_ties, %r_wpre; add.u32 %r_trank, %r_trank, %r_lrank;".into());
    body.push("setp.lt.u32 %p_tok, %r_trank, %r_rem_k;".into());
    body.push("and.pred %p_twin, %p_tie, %p_tok; or.pred %p_sel, %p_above, %p_twin; and.pred %p_sel, %p_sel, %p_keep;".into());
    body.push("@!%p_in bra L_P4_NEXT;".into());
    if spec.mask_output {
        body.push("selp.u32 %r_mbyte, 1, 0, %p_sel;".into());
        body.push("cvt.u64.u32 %rd_koff, %r_c; add.u64 %rd_ptr, %rd_out_row, %rd_koff;".into());
        body.push("st.global.u8 [%rd_ptr], %r_mbyte;".into());
    } else {
        body.push("selp.f32 %f_out, %f_v, 0fff800000, %p_sel;".into());
        body.push("add.u64 %rd_ptr, %rd_out_row, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_out", spec.io_dtype);
    }
    body.push("L_P4_NEXT:".into());
    body.push("add.u32 %r_run_ties, %r_run_ties, %r_cties;".into());
    body.push(format!("add.u32 %r_cbase, %r_cbase, {threads};"));
    body.push("bar.sync 0; bra L_P4;".into());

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
                "%p_oob", "%p_w0", "%p_lane0", "%p_t0", "%p_done", "%p_keep", "%p_match", "%p_up",
                "%p_lo", "%p_hi", "%p_win", "%p_hit", "%p_in", "%p_above", "%p_tie", "%p_tok",
                "%p_twin", "%p_sel", "%p_ok_nan", "%p_ok_sign",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_cols", "%r_row", "%r_tid", "%r_lane", "%r_warp", "%r_smem_base",
                "%r_hist_base", "%r_warp_base", "%r_state_base", "%r_prefix", "%r_rem_k", "%r_i",
                "%r_c", "%r_soff", "%r_saddr", "%r_kv", "%r_key", "%r_tmp", "%r_bin", "%r_seg_hi",
                "%r_cnt", "%r_j", "%r_b", "%r_hv", "%r_incl", "%r_peer", "%r_excl", "%r_acc",
                "%r_next_acc", "%r_new_rem", "%r_new_pre", "%r_run_ties", "%r_cbase", "%r_bmask",
                "%r_wcnt", "%r_lmask", "%r_lrank", "%r_wpre", "%r_cties", "%r_trank", "%r_mbyte",
                "%r_cvt", "%r_ok_pos", "%r_ok_neg",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_in", "%rd_keep", "%rd_out", "%rd_smem", "%rd_row_el", "%rd_row_b",
                "%rd_in_row", "%rd_keep_row", "%rd_out_row", "%rd_off", "%rd_koff", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::F32, &["%f_v", "%f_out", "%f_ok_c"]),
    ];

    finalize_row_kernel(
        Emitter::TopKMask,
        spec.target_sm,
        spec.io_dtype,
        plan.total_smem_bytes,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        kernel_name,
        params,
        Some("smem_row".into()),
        reg_decls,
        body,
        formal_abi,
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

/// Emits hierarchical chunked prefix scan kernel using caller-supplied hardware facts.
pub fn emit_chunked_prefix_scan_ptx_with_facts(
    spec: ChunkedPrefixScanSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let plan = validate_chunked_prefix_scan_spec(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let tile_elems = threads * 4;
    let is_affine = matches!(spec.op, PrefixScanOp::Affine);
    let wa_off = plan.reduce_scratch_bytes;
    let wb_off = wa_off + warps * 4;

    let (id_a, id_b) = match spec.op {
        PrefixScanOp::Add => ("0f3f800000", "0f00000000"),
        PrefixScanOp::Mul => ("0f3f800000", "0f3f800000"),
        PrefixScanOp::LogSumExp => ("0f3f800000", "0fff800000"),
        PrefixScanOp::Affine => ("0f3f800000", "0f00000000"),
    };

    let kernel_name = format!(
        "rime_rows_scan_{}_{}_{}_t{}{}{}{}_{}",
        spec.op.tag(),
        if spec.exclusive { "excl" } else { "incl" },
        if spec.reverse { "rev" } else { "fwd" },
        tile_elems,
        if spec.emit_chunk_totals { "_tot" } else { "" },
        if spec.has_carry_in { "_cin" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let tiles_dim = DimConstraint::CeilDivArgDim { arg: 0, dim: 1, div: tile_elems as u16 };

    let mut params = Vec::new();
    let mut arg_specs = Vec::new();
    let mut ret_specs = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();

    if is_affine {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    arg_specs.push(FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: if is_affine { [eq_r, eq_t, d_any, d_any, d_any] } else { [d_any, d_any, d_any, d_any, d_any] },
        same_dtype_as_arg: None,
    });
    scalar_rules.push(ScalarParamRule::Any);

    if spec.has_carry_in {
        if is_affine {
            params.push(PtxParam { name: "p_carry_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        params.push(PtxParam { name: "p_carry_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    if is_affine {
        params.push(PtxParam { name: "p_out_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, eq_t, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_out_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
    ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, eq_t, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    scalar_rules.push(ScalarParamRule::Any);

    if spec.emit_chunk_totals {
        if is_affine {
            params.push(PtxParam { name: "p_tot_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        params.push(PtxParam { name: "p_tot_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_len".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::CeilDivArgDimClamped {
            arg: 0,
            dim: 1,
            div: tile_elems,
            mul: 1,
            max: 65_535,
        },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: plan.total_smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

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

    // 1. Load 4 logical elements per thread (`loc = tid*4 + j < len - tbase`, reversed via `len - 1 - idx`).
    for j in 0..4u32 {
        body.push(format!("add.u32 %r_loc, %r_t4, {j};"));
        body.push(format!("setp.lt.u32 %p_in{j}, %r_loc, %r_rem;"));
        if is_affine {
            body.push(format!("mov.f32 %f_a{j}, {id_a};"));
        }
        body.push(format!("mov.f32 %f_b{j}, {id_b};"));
        body.push(format!("@!%p_in{j} bra L_LD_{j};"));
        body.push(format!("add.u32 %r_idx{j}, %r_tbase, %r_loc;"));
        if spec.reverse {
            body.push(format!("sub.u32 %r_pidx{j}, %r_len, 1;"));
            body.push(format!("sub.u32 %r_pidx{j}, %r_pidx{j}, %r_idx{j};"));
        } else {
            body.push(format!("mov.u32 %r_pidx{j}, %r_idx{j};"));
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_pidx{j}, 4;"));
        if is_affine {
            body.push("add.u64 %rd_ptr, %rd_a_row, %rd_off;".into());
            body.push(format!("ld.global.f32 %f_a{j}, [%rd_ptr];"));
        }
        body.push("add.u64 %rd_ptr, %rd_b_row, %rd_off;".into());
        body.push(format!("ld.global.f32 %f_b{j}, [%rd_ptr];"));
        body.push(format!("L_LD_{j}:"));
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
    // A reversed row stores its last element first.
    let order = if spec.reverse { [3, 2, 1, 0] } else { [0, 1, 2, 3] };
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

    finalize_row_kernel(
        Emitter::PrefixScan,
        spec.target_sm,
        ReductionIoDType::F32,
        plan.total_smem_bytes,
        plan.threads_per_block,
        plan.min_cta_per_sm,
        spec.uses_pdl,
        kernel_name,
        params,
        Some("smem_row".into()),
        reg_decls,
        body,
        formal_abi,
    )
}
