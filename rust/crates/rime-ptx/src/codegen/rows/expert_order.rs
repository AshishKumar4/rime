//! Single-CTA deterministic stable MoE expert ordering (`rime.expert_order`).
//!
//! Computes `(slots: S32[N], sorted_ids: S32[N], bounds: S32[E + 1], inverse: S32[N])` in one CTA:
//! 1. Parallel per-warp SMEM histogram over contiguous warp chunks (`atom.shared.add.u32`).
//! 2. Shared warp-shuffle exclusive prefix sum across `E + 1` bins -> `p_bounds` and per-warp cursors.
//! 3. Zero-CTA-barrier, zero-atomic warp-tile stable scatter via bit-sliced `vote.sync.ballot.b32`
//!    + `popc.b32` rank computation (eliminating serial 32-step SMEM scans and `wids` scratch).

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::cute::schedule::rows::check_row_facts;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType, align_up};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::RowSpecError;
use crate::codegen::rows::primitives::{
    PlainRowAbi, PlannedRowKernel, emit_row_exit, finalize_planned_row_kernel, plain_row_abi,
    plan_row_kernel,
};
use crate::codegen::tma::BufferDType;

/// Compile-time specification for deterministic single-CTA MoE expert ordering (`rime.expert_order`):
/// takes 1D `S32 [slots]` expert indices in `[0, experts]` (where `experts` is the dropped-slot
/// sentinel) and emits `(slots, sorted_ids, bounds, inverse)`. Capacity is derived strictly from
/// target hardware SMEM and thread limits (`experts + 1 <= max_threads_per_block`, zero static slot cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertOrderSpec {
    pub target_sm: rime_facts::TargetSm,
    pub experts: u32,
    pub slots: u32,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
}

/// Hardware-derived launch geometry for [`ExpertOrderSpec`]: `(threads, hist_stride, swarp_off, total_smem)`.
pub fn expert_order_layout(
    spec: ExpertOrderSpec,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32, u32), RowSpecError> {
    check_row_facts(spec.target_sm, facts)?;
    if spec.experts == 0 || spec.slots == 0 {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RowSpecError::PdlUnsupportedOnTarget);
    }
    let bins = spec
        .experts
        .checked_add(1)
        .ok_or(RowSpecError::InvalidBlockQuantConfig)?;
    if bins > facts.max_threads_per_block {
        return Err(RowSpecError::InvalidBlockQuantConfig);
    }
    let min_threads = bins
        .next_power_of_two()
        .clamp(256.min(facts.max_threads_per_block), facts.max_threads_per_block);
    let threads = if spec.threads_per_block == 0 {
        min_threads
    } else if spec.threads_per_block >= bins
        && spec.threads_per_block <= facts.max_threads_per_block
        && spec.threads_per_block.is_power_of_two()
        && spec.threads_per_block >= 32
    {
        spec.threads_per_block
    } else {
        return Err(RowSpecError::InvalidThreadsPerBlock);
    };
    let warps = threads / 32;
    let hist_stride = align_up(bins, 32);
    let hist_bytes = warps
        .checked_mul(hist_stride)
        .and_then(|n| n.checked_mul(4))
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    let swarp_off = align_up(hist_bytes, 128);
    let total_smem = swarp_off
        .checked_add(128)
        .ok_or(RowSpecError::SmemBudgetInsufficient)?;
    if total_smem > facts.max_smem_bytes {
        return Err(RowSpecError::SmemBudgetInsufficient);
    }
    Ok((threads, hist_stride, swarp_off, total_smem))
}

/// Emits an in-place warp-wide inclusive `u32` prefix sum across `lanes` (`1..=32`, power of two)
/// using `shfl.sync.up.b32`.
fn emit_warp_inclusive_scan_u32(body: &mut Vec<String>, reg: &str, lanes: u32) {
    let mut delta = 1u32;
    while delta < lanes {
        body.push(format!(
            "mov.b32 %b_shfl_in, {reg}; shfl.sync.up.b32 %b_shfl_out, %b_shfl_in, {delta}, 0, 0xffffffff; \
             mov.b32 %r_peer, %b_shfl_out; setp.ge.u32 %p_up, %r_lane, {delta}; \
             add.u32 %r_tmp, {reg}, %r_peer; selp.u32 {reg}, %r_tmp, {reg}, %p_up;"
        ));
        delta *= 2;
    }
}

/// Plans `rime.expert_order` without emitting PTX.
pub fn plan_expert_order_with_facts(
    spec: ExpertOrderSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRowKernel, RowSpecError> {
    let (threads, _, _, total_smem) = expert_order_layout(spec, facts)?;
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let fixed_n = DimConstraint::Fixed(u64::from(spec.slots));
    let fixed_b = DimConstraint::Fixed(u64::from(spec.experts + 1));

    let params = vec![
        PtxParam { name: "p_ids".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_slots".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_sorted_ids".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_bounds".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_inverse".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let arg_specs = vec![FormalBufferSpec {
        dtype_mask: s32_mask,
        rank: Some(1),
        dims: [fixed_n, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    let ret_specs = vec![
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [fixed_n, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [fixed_n, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [fixed_b, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [fixed_n, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let formal_abi = plain_row_abi(PlainRowAbi {
        param_roles: vec![
            FormalParamRole::DeviceArg(0),
            FormalParamRole::DeviceRet(0),
            FormalParamRole::DeviceRet(1),
            FormalParamRole::DeviceRet(2),
            FormalParamRole::DeviceRet(3),
        ],
        scalar_rules: vec![ScalarParamRule::Any; 5],
        arg_specs,
        ret_specs,
        threads_per_block: threads,
        grid_rules: [GridDimRule::Fixed(1), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        smem_bytes: total_smem,
    });
    plan_row_kernel(
        spec.target_sm,
        ReductionIoDType::F32,
        threads,
        1,
        spec.uses_pdl,
        facts,
        params,
        formal_abi,
    )
}

/// Emits certified PTX for `rime.expert_order`.
pub fn emit_expert_order_ptx_with_facts(
    spec: ExpertOrderSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let planned = plan_expert_order_with_facts(spec, facts)?;
    let (threads, hist_stride, swarp_off, _total_smem) = expert_order_layout(spec, facts)?;
    let warps = threads / 32;
    let bins = spec.experts + 1;
    let hist_words = warps * hist_stride;
    let tiles_per_warp = spec.slots.div_ceil(32).div_ceil(warps);
    let chunk = tiles_per_warp * 32;
    // Key values in Phase 3 span `[0..=experts]` plus sentinel `bins` for inactive lanes.
    let key_bits = (bins + 1).next_power_of_two().trailing_zeros().max(1);
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let spec_key = format!(
        "rime_rows_expert_order_v3_e{}_n{}_t{}{}_{}",
        spec.experts,
        spec.slots,
        threads,
        if spec.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_rows_expert_order", &spec_key);

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 single-CTA parallel stable MoE expert order (ballot-match scatter)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shl.b32 %r_lt_mask, 1, %r_lane; sub.u32 %r_lt_mask, %r_lt_mask, 1;".into(),
        "mov.u64 %rd_smem, smem_eo;".into(),
        "cvt.u32.u64 %r_smem, %rd_smem;".into(),
        format!("add.u32 %r_swarp, %r_smem, {swarp_off};"),
        format!("mul.lo.u32 %r_hist_off, %r_warp, {};", hist_stride * 4),
        "add.u32 %r_hist_off, %r_smem, %r_hist_off;".into(),
        format!("mul.lo.u32 %r_w_start, %r_warp, {chunk};"),
        format!("add.u32 %r_w_end, %r_w_start, {chunk}; min.u32 %r_w_end, %r_w_end, {};", spec.slots),
        "ld.param.u64 %rd_ids, [p_ids]; cvta.to.global.u64 %rd_ids, %rd_ids;".into(),
        "ld.param.u64 %rd_slots, [p_slots]; cvta.to.global.u64 %rd_slots, %rd_slots;".into(),
        "ld.param.u64 %rd_sids, [p_sorted_ids]; cvta.to.global.u64 %rd_sids, %rd_sids;".into(),
        "ld.param.u64 %rd_bounds, [p_bounds]; cvta.to.global.u64 %rd_bounds, %rd_bounds;".into(),
        "ld.param.u64 %rd_inv, [p_inverse]; cvta.to.global.u64 %rd_inv, %rd_inv;".into(),
    ]);

    // Phase 0: zero per-warp SMEM histograms `[warps, hist_stride]`.
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_eo_z:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {hist_words}; @%p_done bra L_eo_z_dn;"));
    body.push("shl.b32 %r_saddr, %r_i, 2; add.u32 %r_saddr, %r_smem, %r_saddr; st.shared.u32 [%r_saddr], 0;".into());
    body.push(format!("add.u32 %r_i, %r_i, {threads}; bra L_eo_z;"));
    body.push("L_eo_z_dn: bar.sync 0;".into());

    // Phase 1: parallel coalesced count into warp-private SMEM histogram (`tiles_per_warp` steps).
    body.push("mov.u32 %r_t, 0;".into());
    body.push("L_eo_cnt:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_t, {tiles_per_warp}; @%p_done bra L_eo_cnt_dn;"));
    body.push("shl.b32 %r_tmp, %r_t, 5; add.u32 %r_idx, %r_w_start, %r_tmp; add.u32 %r_idx, %r_idx, %r_lane;".into());
    body.push("setp.lt.u32 %p_in, %r_idx, %r_w_end; @!%p_in bra L_eo_cnt_nxt;".into());
    body.push("mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_ptr, %rd_ids, %rd_off; ld.global.u32 %r_val, [%rd_ptr];".into());
    body.push(format!("setp.ge.u32 %p_neg, %r_val, 0x80000000; selp.u32 %r_val, 0, %r_val, %p_neg; min.u32 %r_val, %r_val, {};", spec.experts));
    body.push("shl.b32 %r_saddr, %r_val, 2; add.u32 %r_saddr, %r_hist_off, %r_saddr; atom.shared.add.u32 %r_tmp, [%r_saddr], 1;".into());
    body.push("L_eo_cnt_nxt: add.u32 %r_t, %r_t, 1; bra L_eo_cnt;".into());
    body.push("L_eo_cnt_dn: bar.sync 0;".into());

    // Phase 2: per-bin warp reduction + block-wide exclusive prefix sum -> `p_bounds` & warp cursors.
    body.push("mov.u32 %r_cnt, 0;".into());
    if bins < threads {
        body.push(format!("setp.lt.u32 %p_key, %r_tid, {bins}; @!%p_key bra L_eo_wred_dn;"));
    }
    body.push("shl.b32 %r_saddr, %r_tid, 2; add.u32 %r_saddr, %r_smem, %r_saddr;".into());
    for w in 0..warps {
        let off = w * hist_stride * 4;
        body.push(format!("ld.shared.u32 %r_tmp, [%r_saddr + {off}]; st.shared.u32 [%r_saddr + {off}], %r_cnt; add.u32 %r_cnt, %r_cnt, %r_tmp;"));
    }
    body.push("L_eo_wred_dn:".into());

    body.push("mov.u32 %r_incl, %r_cnt;".into());
    emit_warp_inclusive_scan_u32(&mut body, "%r_incl", 32);
    body.push("setp.eq.u32 %p_in, %r_lane, 31; @!%p_in bra L_eo_wst_sk;".into());
    body.push("shl.b32 %r_saddr, %r_warp, 2; add.u32 %r_saddr, %r_swarp, %r_saddr; st.shared.u32 [%r_saddr], %r_incl;".into());
    body.push("L_eo_wst_sk: bar.sync 0;".into());
    body.push("setp.eq.u32 %p_in, %r_warp, 0; @!%p_in bra L_eo_wsc_dn;".into());
    body.push(format!("mov.u32 %r_wsum, 0; setp.lt.u32 %p_in, %r_lane, {warps}; @!%p_in bra L_eo_wsc_sh;"));
    body.push("shl.b32 %r_saddr, %r_lane, 2; add.u32 %r_saddr, %r_swarp, %r_saddr; ld.shared.u32 %r_wsum, [%r_saddr];".into());
    body.push("L_eo_wsc_sh: mov.u32 %r_winc, %r_wsum;".into());
    emit_warp_inclusive_scan_u32(&mut body, "%r_winc", warps);
    body.push("sub.u32 %r_wexc, %r_winc, %r_wsum; @!%p_in bra L_eo_wsc_dn; st.shared.u32 [%r_saddr], %r_wexc;".into());
    body.push("L_eo_wsc_dn: bar.sync 0;".into());
    body.push("shl.b32 %r_saddr, %r_warp, 2; add.u32 %r_saddr, %r_swarp, %r_saddr; ld.shared.u32 %r_wexc, [%r_saddr];".into());
    body.push("sub.u32 %r_pos, %r_incl, %r_cnt; add.u32 %r_pos, %r_pos, %r_wexc;".into());

    if bins < threads {
        body.push("@!%p_key bra L_eo_off_dn;".into());
    }
    body.push("mul.wide.u32 %rd_off, %r_tid, 4; add.u64 %rd_ptr, %rd_bounds, %rd_off; st.global.u32 [%rd_ptr], %r_pos;".into());
    body.push("shl.b32 %r_saddr, %r_tid, 2; add.u32 %r_saddr, %r_smem, %r_saddr;".into());
    for w in 0..warps {
        let off = w * hist_stride * 4;
        body.push(format!("ld.shared.u32 %r_tmp, [%r_saddr + {off}]; add.u32 %r_tmp, %r_tmp, %r_pos; st.shared.u32 [%r_saddr + {off}], %r_tmp;"));
    }
    body.push("L_eo_off_dn: bar.sync 0;".into());

    // Phase 3: warp-tile deterministic stable scatter with ZERO CTA barriers and ZERO SMEM rank reads.
    // Bit-sliced `vote.sync.ballot.b32` forms the exact same-key lane bitmask across warp lanes,
    // `popc.b32` derives both the stable intra-warp rank and key multiplicity, and each warp updates
    // its private SMEM cursor directly on the leader lane (`rank == 0`).
    body.push("mov.u32 %r_t, 0;".into());
    body.push("L_eo_sc:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_t, {tiles_per_warp}; @%p_done bra L_exit;"));
    body.push("shl.b32 %r_tmp, %r_t, 5; add.u32 %r_idx, %r_w_start, %r_tmp; add.u32 %r_idx, %r_idx, %r_lane;".into());
    body.push(format!("setp.lt.u32 %p_in, %r_idx, %r_w_end; mov.u32 %r_val, {bins}; @!%p_in bra L_eo_sc_ld_dn;"));
    body.push("mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_ptr, %rd_ids, %rd_off; ld.global.u32 %r_val, [%rd_ptr];".into());
    body.push(format!("setp.ge.u32 %p_neg, %r_val, 0x80000000; selp.u32 %r_val, 0, %r_val, %p_neg; min.u32 %r_val, %r_val, {};", spec.experts));
    body.push("L_eo_sc_ld_dn: bar.warp.sync 0xffffffff;".into());
    body.push("mov.b32 %r_match, 0xffffffff;".into());
    for b in 0..key_bits {
        let mask = 1u32 << b;
        body.push(format!(
            "and.b32 %r_tmp, %r_val, {mask}; setp.ne.u32 %p_bit, %r_tmp, 0; \
             vote.sync.ballot.b32 %r_ballot, %p_bit, 0xffffffff; \
             not.b32 %r_tmp, %r_ballot; selp.u32 %r_ballot, %r_ballot, %r_tmp, %p_bit; \
             and.b32 %r_match, %r_match, %r_ballot;"
        ));
    }
    body.push("popc.b32 %r_cnt, %r_match;".into());
    body.push("and.b32 %r_tmp, %r_match, %r_lt_mask; popc.b32 %r_rank, %r_tmp;".into());
    // Clamp sentinel key to 0 when computing SMEM address so `%r_saddr` is provably in-bounds for all lanes.
    body.push("selp.u32 %r_tmp, %r_val, 0, %p_in; shl.b32 %r_saddr, %r_tmp, 2; add.u32 %r_saddr, %r_hist_off, %r_saddr;".into());
    body.push("mov.u32 %r_base, 0; @%p_in ld.shared.u32 %r_base, [%r_saddr];".into());
    body.push("bar.warp.sync 0xffffffff;".into());
    body.push("setp.eq.u32 %p_lead, %r_rank, 0; and.pred %p_lead, %p_lead, %p_in;".into());
    body.push("add.u32 %r_tmp, %r_base, %r_cnt; @%p_lead st.shared.u32 [%r_saddr], %r_tmp;".into());
    body.push("bar.warp.sync 0xffffffff;".into());
    body.push("@!%p_in bra L_eo_sc_nxt;".into());
    body.push(format!("add.u32 %r_pos, %r_base, %r_rank; min.u32 %r_pclamp, %r_pos, {};", spec.slots - 1));
    body.push("mul.wide.u32 %rd_off, %r_pclamp, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_slots, %rd_off; st.global.u32 [%rd_ptr], %r_idx;".into());
    body.push("add.u64 %rd_ptr, %rd_sids, %rd_off; st.global.u32 [%rd_ptr], %r_val;".into());
    body.push("mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_ptr, %rd_inv, %rd_off; st.global.u32 [%rd_ptr], %r_pclamp;".into());
    body.push("L_eo_sc_nxt: add.u32 %r_t, %r_t, 1; bra L_eo_sc;".into());

    emit_row_exit(&mut body, spec.uses_pdl);

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_tid", "%r_lane", "%r_warp", "%r_lt_mask", "%r_smem", "%r_swarp", "%r_hist_off",
                "%r_w_start", "%r_w_end", "%r_t", "%r_idx", "%r_i", "%r_val", "%r_match",
                "%r_ballot", "%r_cnt", "%r_rank", "%r_base", "%r_incl", "%r_peer", "%r_tmp",
                "%r_pos", "%r_pclamp", "%r_saddr", "%r_wsum", "%r_winc", "%r_wexc",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &["%rd_smem", "%rd_ids", "%rd_slots", "%rd_sids", "%rd_bounds", "%rd_inv", "%rd_off", "%rd_ptr"],
        ),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_done", "%p_in", "%p_key", "%p_neg", "%p_bit", "%p_lead", "%p_up"]),
    ];

    finalize_planned_row_kernel(
        Emitter::Router,
        facts,
        planned,
        kernel_name,
        Some("smem_eo".into()),
        reg_decls,
        body,
    )
}

pub fn emit_expert_order_ptx(
    spec: ExpertOrderSpec,
) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RowSpecError::Legalize)?;
    emit_expert_order_ptx_with_facts(spec, facts)
}
