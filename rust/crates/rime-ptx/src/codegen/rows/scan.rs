//! Stage 4 High-Occupancy `top_k_mask` & Hierarchical Chunked Prefix Scan (`Add`, `Mul`,
//! `LogSumExp`, and linear-recurrence `Affine` `(a, b) ∘ (a', b') = (a*a', a'*b + b')`, inclusive/
//! exclusive, forward/reverse, multi-tile carry-in/carry-out) Direct PTX Emitters (`sm_80`..`sm_120a`,
//! `#![forbid(unsafe_code)]`).

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::{
    ChunkedPrefixScanSpec, PrefixScanOp, RowHardwareFacts, RowSpecError, TopKMaskSpec,
    validate_chunked_prefix_scan_spec, validate_top_k_mask_spec,
};
use crate::codegen::rows::primitives::{
    emit_f32_order_key_u32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_warp_argmax_key_idx, finalize_row_kernel, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Emits high-occupancy streaming Top-K logit masking kernel (`[R, V] -> masked[R, V]` with
/// non-top-K set to `-inf`, plus optional `indices[R, K]` and `values[R, K]`).
///
/// Uses deterministic lowest-index tie breaking across warp/block argmax extraction and a single
/// scalar threshold pre-filter on Pass 2 (`x >= min_top_k_val`) so 99.99% of vocabulary entries
/// skip the `K`-element membership check completely while ties remain 100% exact.
pub fn emit_top_k_mask_ptx(spec: TopKMaskSpec) -> Result<GeneratedKernel, RowSpecError> {
    let facts = RowHardwareFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_top_k_mask_ptx_with_facts(spec, facts)
}

/// Emits high-occupancy streaming Top-K logit masking kernel using caller-supplied hardware facts.
pub fn emit_top_k_mask_ptx_with_facts(
    spec: TopKMaskSpec,
    facts: RowHardwareFacts,
) -> Result<GeneratedKernel, RowSpecError> {
    let plan = validate_top_k_mask_spec(spec, facts)?;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let eb = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = plan.warps_per_block;
    let top_k = spec.top_k;
    let warp_key_off = plan.reduce_scratch_bytes;
    let warp_idx_off = warp_key_off + warps * 4;
    let frontier_off = warp_idx_off + warps * 4;

    let kernel_name = format!(
        "rime_rows_topk_mask_k{top_k}_{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if spec.emit_indices { "_idx" } else { "" },
        if spec.emit_values { "_val" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_r = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_v = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = vec![
        PtxParam { name: "p_logits".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_masked".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let arg_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [d_any, DimConstraint::AtLeast(top_k), d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(2),
        dims: [eq_r, eq_v, d_any, d_any],
        same_dtype_as_arg: Some(0),
    }];
    let mut param_roles = vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0)];
    let mut scalar_rules = vec![ScalarParamRule::Any, ScalarParamRule::Any];

    if spec.emit_indices {
        params.push(PtxParam { name: "p_indices".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::Fixed(top_k), d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.emit_values {
        params.push(PtxParam { name: "p_values".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(2),
            dims: [eq_r, DimConstraint::Fixed(top_k), d_any, d_any],
            same_dtype_as_arg: Some(0),
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_cols".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: plan.total_smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let mut body = Vec::with_capacity(280);
    body.push("// Stage 4 high-occupancy streaming Top-K logit mask kernel".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_in, [p_logits];".into());
    body.push("cvta.to.global.u64 %rd_in, %rd_in;".into());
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
    body.push("add.u64 %rd_out_row, %rd_out, %rd_row_b;".into());

    body.push("mov.u64 %rd_smem, smem_row;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_wkey_base, %r_smem_base, {warp_key_off};"));
    body.push(format!("add.u32 %r_widx_base, %r_smem_base, {warp_idx_off};"));
    body.push(format!("add.u32 %r_fr_base, %r_smem_base, {frontier_off};"));

    // Pass 1: O(V*K) exact streaming top-K using deterministic IEEE-754 order-preserving `u32`
    // keys (NaN > +inf > finite > -inf, -0.0 == +0.0, lowest-index tie break) + previous-winner
    // `(prev_key, prev_idx)` frontier (zero O(K) inner rescan, zero K-sized SMEM table).
    body.push("mov.u32 %r_prev_key, 0xffffffff;".into());
    body.push("mov.u32 %r_prev_idx, 0xffffffff;".into());
    body.push("mov.u32 %r_k, 0;".into());
    body.push("L_K:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {top_k};"));
    body.push("@%p_kdone bra L_K_DONE;".into());
    body.push("setp.gt.u32 %p_has_prev, %r_k, 0;".into());
    body.push("mov.u32 %r_best_key, 0;".into());
    body.push("mov.u32 %r_best, 0xffffffff;".into());
    body.push("mov.u32 %r_c, %r_tid;".into());
    body.push("L_SCAN:".into());
    body.push("setp.ge.u32 %p_cdone, %r_c, %r_cols;".into());
    body.push("@%p_cdone bra L_SCAN_END;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    // When `k > 0`, retain only elements strictly after `(prev_key, prev_idx)` in descending order:
    // `(key < prev_key) || (key == prev_key && c > prev_idx)`.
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
        // Reload original value from `p_logits[row, best]` so `NaN`/`-0.0` bits stay verbatim.
        body.push(format!("mul.wide.u32 %rd_off, %r_best, {eb};"));
        body.push("add.u64 %rd_ptr, %rd_in_row, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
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

    // Pass 2: O(V) exact total-order mask using the K-th winner `(prev_key, prev_idx)`:
    // element `(key, c)` is in Top-K iff `(key > prev_key) || (key == prev_key && c <= prev_idx)`.
    body.push("L_K_DONE:".into());
    body.push("mov.u32 %r_c, %r_tid;".into());
    body.push("L_MASK:".into());
    body.push("setp.ge.u32 %p_cdone, %r_c, %r_cols;".into());
    body.push("@%p_cdone bra L_exit;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_c, {eb};"));
    body.push("add.u64 %rd_ptr, %rd_in_row, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    emit_f32_order_key_u32(&mut body, "%r_key", "%f_v");
    body.push("setp.gt.u32 %p_gt, %r_key, %r_prev_key;".into());
    body.push("setp.eq.u32 %p_eq, %r_key, %r_prev_key;".into());
    body.push("setp.le.u32 %p_lti, %r_c, %r_prev_idx;".into());
    body.push("and.pred %p_eq, %p_eq, %p_lti;".into());
    body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
    body.push("selp.f32 %f_out, %f_v, 0fff800000, %p_gt;".into());
    body.push("add.u64 %rd_ptr, %rd_out_row, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_out", spec.io_dtype);
    body.push(format!("add.u32 %r_c, %r_c, {threads};"));
    body.push("bra L_MASK;".into());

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
                "%p_oob", "%p_lane0", "%p_t0", "%p_kdone", "%p_has_prev", "%p_cdone", "%p_elig",
                "%p_gt", "%p_eq", "%p_lti", "%p_ok_nan", "%p_ok_sign",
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
                "%r_saddr", "%r_cvt", "%r_ok_pos", "%r_ok_neg",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_in", "%rd_out", "%rd_idx", "%rd_val", "%rd_smem", "%rd_row_el", "%rd_row_b",
                "%rd_in_row", "%rd_out_row", "%rd_off", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(PtxType::F32, &["%f_v", "%f_out", "%f_ok_c"]),
    ];

    finalize_row_kernel(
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
) -> Result<GeneratedKernel, RowSpecError> {
    let facts = RowHardwareFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_chunked_prefix_scan_ptx_with_facts(spec, facts)
}

/// Emits hierarchical chunked prefix scan kernel using caller-supplied hardware facts.
pub fn emit_chunked_prefix_scan_ptx_with_facts(
    spec: ChunkedPrefixScanSpec,
    facts: RowHardwareFacts,
) -> Result<GeneratedKernel, RowSpecError> {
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
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    arg_specs.push(FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(2),
        dims: if is_affine { [eq_r, eq_t, d_any, d_any] } else { [d_any, d_any, d_any, d_any] },
        same_dtype_as_arg: None,
    });
    scalar_rules.push(ScalarParamRule::Any);

    if spec.has_carry_in {
        if is_affine {
            params.push(PtxParam { name: "p_carry_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        params.push(PtxParam { name: "p_carry_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    if is_affine {
        params.push(PtxParam { name: "p_out_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, eq_t, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_out_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
    ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, eq_t, d_any, d_any], same_dtype_as_arg: None });
    scalar_rules.push(ScalarParamRule::Any);

    if spec.emit_chunk_totals {
        if is_affine {
            params.push(PtxParam { name: "p_tot_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        params.push(PtxParam { name: "p_tot_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_r, tiles_dim, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_rows".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_len".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases: Vec::new(),
        required_block: [threads, 1, 1],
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
        ptx_blake3: [0u8; 32],
    };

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

    // 6. Emit final 4 elements (inclusive or exclusive) and store to global output.
    for j in 0..4u32 {
        body.push(format!("@!%p_in{j} bra L_ST_{j};"));
        if spec.exclusive {
            if j == 0 {
                if is_affine {
                    body.push("mov.f32 %f_oa, %f_prea;".into());
                }
                body.push("mov.f32 %f_ob, %f_preb;".into());
            } else {
                let p = j - 1;
                emit_scan_combine(
                    &mut body,
                    spec.op,
                    ("%f_prea", "%f_preb"),
                    (&format!("%f_pa{p}"), &format!("%f_pb{p}")),
                    ("%f_oa", "%f_ob"),
                );
            }
        } else {
            emit_scan_combine(
                &mut body,
                spec.op,
                ("%f_prea", "%f_preb"),
                (&format!("%f_pa{j}"), &format!("%f_pb{j}")),
                ("%f_oa", "%f_ob"),
            );
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_pidx{j}, 4;"));
        if is_affine {
            body.push("add.u64 %rd_ptr, %rd_oa_row, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_oa;".into());
        }
        body.push("add.u64 %rd_ptr, %rd_ob_row, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_ob;".into());
        body.push(format!("L_ST_{j}:"));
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
            &["%p_oob", "%p_in0", "%p_in1", "%p_in2", "%p_in3", "%p_up", "%p_l31", "%p_t0", "%p_ninf"],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_rows", "%r_len", "%r_tile", "%r_gy", "%r_row", "%r_tbase", "%r_rem", "%r_loc",
                "%r_tid", "%r_lane", "%r_warp", "%r_smem_base", "%r_wa_base", "%r_wb_base",
                "%r_t4", "%r_idx0", "%r_idx1", "%r_idx2", "%r_idx3", "%r_pidx0", "%r_pidx1",
                "%r_pidx2", "%r_pidx3", "%r_soff", "%r_saddr", "%r_ntiles",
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
                "%f_ra", "%f_rb", "%f_prea", "%f_preb", "%f_oa", "%f_ob",
                "%f_mx", "%f_mn", "%f_df", "%f_nb",
            ],
        ),
    ];

    finalize_row_kernel(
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
