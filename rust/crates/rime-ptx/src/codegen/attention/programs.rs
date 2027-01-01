//! Declarative `TiledProgram` schedule builders for NVIDIA Blackwell & Hopper FlashAttention
//! (`#![forbid(unsafe_code)]`, zero raw PTX strings, zero shadow verifiers).
//!
//! Each builder constructs ONE typed [`rime_schedule::tile_graph::TiledProgram`] — verified via
//! `TiledProgram::prepare_access` + `validate_tiled_program_with_access_plan` — whose resolved
//! `ScheduleAccessPlan`, physical SMEM overlay slab offsets, TMEM slice placements, and derived
//! [`TmaAttentionBoxes`] directly drive BOTH `build_attention_formal_abi` AND `cute/schedule/attention`
//! PTX lowering.

use std::collections::BTreeMap;

use rime_facts::TargetSm;
use rime_schedule::ir::{
    BarrierId, BufferId, LaunchVariant, RingId, RoleId, RoleKind, ScalarDType, Scope, SwizzleMode,
};
use rime_schedule::physical_layout::{SmemRegion, SmemSlabMember, TmemColumnLayout, TmemSlicePlacement};
use rime_schedule::tile_graph::{AttentionCopyKind, AttentionStatsKind, LoopDomain, LoopWalkOrder};

use crate::codegen::attention::bwd::{
    self, GAPPED_HALF_K_128, PAIR64Q_HDR_BYTES, Pair64qTileSizes,
    blackwell_bwd_keys_first_for, blackwell_bwd_paired_keys64_for, blackwell_pair_64q_smem_for,
    blackwell_ws_dq_for, hopper_fa3_bwd_for, hopper_fa3_d256_smem, hopper_fa3_d256_smem_for,
    hopper_fa3_hdr_bytes, hopper_fa3_smem_bytes, kf_loop_mode, paired_keys64_smem_layout,
};
use crate::codegen::attention::{AttentionCodegenSpec, AttentionDirection};
use crate::codegen::cute::schedule::attention::{
    PlannedTiledSchedule, TiledAttentionHandles, TiledAttentionKind, TiledScheduleBuilder,
    VerifiedAttentionProgram,
};
use crate::codegen::cute::schedule::{AttentionViewCoordRole, BoundGmemView};
use crate::codegen::ir::align_up;
use crate::codegen::legalize::{NvidiaIsaFamily, NvidiaTargetFacts};

const fn contig(base: u32, cols: u32) -> TmemSlicePlacement {
    TmemSlicePlacement {
        alloc_id: 0,
        physical_base: base,
        logical_columns: cols,
        layout: TmemColumnLayout::Contiguous,
    }
}

const fn gapped_128(base: u32) -> TmemSlicePlacement {
    TmemSlicePlacement {
        alloc_id: 0,
        physical_base: base,
        logical_columns: 64,
        layout: GAPPED_HALF_K_128,
    }
}

/// Plans a real executable [`PlannedTiledSchedule`] lowered directly through
/// `cute::schedule::lower_tiled_schedule` (zero shadow verifier, zero parallel family emitter).
pub(super) fn plan_tiled_exec_program(
    spec: &AttentionCodegenSpec,
    family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
) -> Option<PlannedTiledSchedule> {
    match (spec.direction, family) {
        (AttentionDirection::BackwardDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
            blackwell_ws_dq_for(spec, facts.max_smem_bytes)
                .map(|_| build_blackwell_ws_dq_tiled(spec, facts.max_smem_bytes))
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
            if blackwell_bwd_paired_keys64_for(spec, facts.max_smem_bytes).is_none()
                && blackwell_pair_64q_smem_for(spec, facts.max_smem_bytes).is_none()
                && blackwell_bwd_keys_first_for(spec, facts.max_smem_bytes).is_some()
            {
                Some(build_blackwell_128x128_bwd_tiled(spec))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Plans and formally verifies the authoritative [`VerifiedAttentionProgram`] for `spec` if it
/// lowers through the unified `TiledProgram` + `cute/schedule/attention` pipeline.
pub(super) fn plan_tiled_attention_program(
    spec: &AttentionCodegenSpec,
    family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    allocated_smem: u32,
) -> Option<VerifiedAttentionProgram> {
    match (spec.direction, family) {
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
            if blackwell_bwd_paired_keys64_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_blackwell_pk64_bwd_program(spec, facts.max_smem_bytes))
            } else if blackwell_pair_64q_smem_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_blackwell_pair_64q_bwd_program(spec, facts.max_smem_bytes))
            } else {
                None
            }
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::HopperWgmmaTma) => {
            if let Some(eff_stages) = hopper_fa3_bwd_for(spec, allocated_smem) {
                Some(build_hopper_fa3_bwd_program(spec, eff_stages))
            } else if hopper_fa3_d256_smem_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_hopper_fa3_d256_bwd_program(spec))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// 1. Blackwell 1-CTA 4-WG (`512t`, `144/144/144/80`) cuDNN-matched `128Q × 128K` backward
/// (`D ∈ {64, 128}`), lowered directly through `cute::schedule::lower_tiled_schedule`.
pub(crate) fn build_blackwell_128x128_bwd_tiled(spec: &AttentionCodegenSpec) -> PlannedTiledSchedule {
    let head_cols = spec.head_cols();
    let d = u64::from(head_cols);
    let tile_bytes = 128 * d * 2;
    let ds_bytes = 128 * 128 * 2;
    let dq_half_bytes = 64 * d * 4;
    let ds_overlaps_dq = head_cols == 128;
    let (dq_p0_rel, dq_p1_rel) = if ds_overlaps_dq {
        (0u64, dq_half_bytes)
    } else {
        (ds_bytes, ds_bytes + dq_half_bytes)
    };
    let (walk_order, _, _) = kf_loop_mode(spec);
    let dom_walk = match walk_order {
        bwd::TileWalkOrder::Forward => LoopWalkOrder::Forward,
        bwd::TileWalkOrder::CyclicFull => LoopWalkOrder::CyclicFull,
        bwd::TileWalkOrder::ReverseCausal => LoopWalkOrder::ReverseCausal,
    };
    let aux_bytes = u64::from(
        crate::codegen::cute::schedule::attention::ops::AttentionAuxSmem::required_bytes(spec, 512),
    );
    let lse_stage_bytes = if spec.keeps_tail() { 1024u64 } else { 512u64 };

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), LaunchVariant::Backward, 512, 1, 1);
    let (k_g, v_g, q_g, do_g) = (
        b.gmem(ScalarDType::Bf16, vec![128, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![128, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![128, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![128, d], &["q", "d"], false),
    );
    let (dq_p0_g, dq_p1_g, dk_g, dv_g) = (
        b.gmem(ScalarDType::F32, vec![64, d], &["q", "d"], true),
        b.gmem(ScalarDType::F32, vec![64, d], &["q", "d"], true),
        b.gmem(ScalarDType::F32, vec![128, d], &["k", "d"], true),
        b.gmem(ScalarDType::F32, vec![128, d], &["k", "d"], true),
    );
    let lse_g = b.gmem(ScalarDType::F32, vec![128], &["q"], false);
    let d_row_g = b.gmem(ScalarDType::F32, vec![128], &["q"], false);
    let lse_tail_g = spec
        .keeps_tail()
        .then(|| b.gmem(ScalarDType::F32, vec![128], &["q"], false));

    let (k_s, v_s, q_s, do_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["q", "d"], SwizzleMode::B128),
    );
    let ds_s = b.smem_swizzled(ScalarDType::Bf16, vec![128, 128], &["k", "q"], SwizzleMode::B128);
    let (dq_p0_s, dq_p1_s) = (
        b.smem_swizzled(ScalarDType::F32, vec![64, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::F32, vec![64, d], &["q", "d"], SwizzleMode::B128),
    );
    let lse_s = b.smem(ScalarDType::F32, vec![128], &["q"]);
    let lse_tail_s = spec
        .keeps_tail()
        .then(|| b.smem(ScalarDType::F32, vec![128], &["q"]));
    let d_s = b.smem(ScalarDType::F32, vec![128], &["q"]);
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);

    let (t_p, t_ds) = (
        b.tmem(ScalarDType::Bf16, vec![128, 128], &["k", "q"]),
        b.tmem(ScalarDType::Bf16, vec![128, 128], &["k", "q"]),
    );
    let (t_dv, t_dk, t_dq) = (
        b.tmem(ScalarDType::F32, vec![128, d], &["k", "d"]),
        b.tmem(ScalarDType::F32, vec![128, d], &["k", "d"]),
        b.tmem(ScalarDType::F32, vec![128, d], &["q", "d"]),
    );
    let (t_s, t_dp) = (
        b.tmem(ScalarDType::F32, vec![128, 128], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![128, 128], &["k", "q"]),
    );

    let [r_comp, r_wg2, r_ld, r_mma, r_tdq, r_st] = b.roles([
        (RoleKind::Consumer, 256, Some(144)),
        (RoleKind::Consumer, 128, Some(144)),
        (RoleKind::Producer, 32, Some(80)),
        (RoleKind::Consumer, 32, Some(80)),
        (RoleKind::Producer, 32, Some(80)),
        (RoleKind::Producer, 32, Some(80)),
    ]);
    let [
        b_k_full, b_k_empty, b_v_full, b_v_empty,
        b_q_full, b_q_empty, b_do_full, b_do_empty,
        b_lse_full, b_lse_empty, b_d_full, b_d_empty,
        b_s_full, b_p_full, b_dp_full, b_ds_tmem,
        b_dk_done, b_dq_done, b_ds_smem, b_dq_full,
        b_dq_tmem_empty, b_dq_smem, b_ds_smem_empty, b_dq_smem_empty,
    ] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
    ]);
    let r_k_held = b.ring(1, tile_bytes, b_k_full, b_k_empty, r_ld, r_mma);
    let r_v_held = b.ring(1, tile_bytes, b_v_full, b_v_empty, r_ld, r_mma);
    let r_q = b.ring(2, tile_bytes, b_q_full, b_q_empty, r_ld, r_mma);
    let r_do = b.ring(1, tile_bytes, b_do_full, b_do_empty, r_ld, r_mma);
    let r_lse = b.ring(2, lse_stage_bytes, b_lse_full, b_lse_empty, r_st, r_comp);
    let r_d = b.ring(1, 512, b_d_full, b_d_empty, r_st, r_comp);

    // 1. CTA prologue: barriers + 512-col TMEM allocation.
    b.init_all_bars(r_comp);
    b.tmem_alloc(r_comp, 512);

    // 2. Stationary K & V TMA loads held across all Q tiles.
    b.ring_acquire(r_k_held, true, r_ld);
    b.bar_arrive(b_k_full, r_ld, Scope::Cta, tile_bytes);
    b.tma_transfer_load(k_g, k_s, r_k_held, tile_bytes, r_ld, None);
    b.ring_release(r_k_held, true, r_ld);
    b.ring_acquire(r_v_held, true, r_ld);
    b.bar_arrive(b_v_full, r_ld, Scope::Cta, tile_bytes);
    b.tma_transfer_load(v_g, v_s, r_v_held, tile_bytes, r_ld, None);
    b.ring_release(r_v_held, true, r_ld);

    b.bar_wait(b_k_full, r_mma, Scope::Cta);
    b.ring_acquire(r_k_held, false, r_mma);
    b.bar_wait(b_v_full, r_mma, Scope::Cta);
    b.ring_acquire(r_v_held, false, r_mma);

    // 3. Dynamic Q-tile loop: 2-stage Q + 1-stage dO + 2-stage LSE + 1-stage D + 5 MMAs + TMA dQ ReduceAdd.
    b.loop_start_domain(
        r_comp,
        2,
        LoopDomain {
            walk_order: dom_walk,
            tile_step: 128,
            runtime_bounded: true,
            sparse_bits: false,
        },
    );
    // Warp 12 (TMA Load): 2-stage Q + 1-stage dO
    b.ring_acquire_cycled(r_q, true, r_ld, 0);
    b.bar_arrive_cycled(b_q_full, r_ld, Scope::Cta, tile_bytes, 0);
    b.tma_transfer_load(q_g, q_s, r_q, tile_bytes, r_ld, Some(0));
    b.ring_release_cycled(r_q, true, r_ld, 0);
    b.ring_acquire_cycled(r_do, true, r_ld, 0);
    b.bar_arrive_cycled(b_do_full, r_ld, Scope::Cta, tile_bytes, 0);
    b.tma_transfer_load(do_g, do_s, r_do, tile_bytes, r_ld, Some(0));
    b.ring_release_cycled(r_do, true, r_ld, 0);

    // Warp 15 (Stats Stager): 2-stage LSE(+tail) + 1-stage D
    b.ring_acquire_cycled(r_lse, true, r_st, 0);
    b.bar_arrive_cycled(b_lse_full, r_st, Scope::Cta, 0, 0);
    b.attention_copy_ring(lse_g, lse_s, r_lse, 512, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Lse });
    if let (Some(lt_g), Some(lt_s)) = (lse_tail_g, lse_tail_s) {
        b.attention_copy_ring(lt_g, lt_s, r_lse, 512, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::LseTail });
    }
    b.ring_release_cycled(r_lse, true, r_st, 0);
    b.ring_acquire_cycled(r_d, true, r_st, 0);
    b.bar_arrive_cycled(b_d_full, r_st, Scope::Cta, 0, 0);
    b.attention_copy_ring(d_row_g, d_s, r_d, 512, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Delta });
    b.ring_release_cycled(r_d, true, r_st, 0);

    // Warp 13 (MMA Issuer): S^T -> dP^T -> dV -> dK -> dQ
    b.bar_wait_cycled(b_q_full, r_mma, Scope::Cta, 0);
    b.ring_acquire_cycled(r_q, false, r_mma, 0);
    b.tmem_product(k_s, q_s, t_s, (128, 128, head_cols), r_mma, None, contig(0, 128), (false, true, false, true));
    b.tcgen_commit(b_s_full, r_mma, Scope::Cta, 0);
    b.bar_wait_cycled(b_do_full, r_mma, Scope::Cta, 0);
    b.ring_acquire_cycled(r_do, false, r_mma, 0);
    b.tmem_product(v_s, do_s, t_dp, (128, 128, head_cols), r_mma, None, contig(128, 128), (false, true, false, true));
    b.tcgen_commit(b_dp_full, r_mma, Scope::Cta, 0);

    // WG0+WG1 (Compute): split S^T -> P^T then dP^T -> dS^T (or joint pass when softcap)
    b.bar_wait(b_s_full, r_comp, Scope::Cta);
    b.bar_wait_cycled(b_lse_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_lse, false, r_comp, 0);
    if !spec.softcap {
        b.reduce_bwd_probs(t_s, lse_s, lse_tail_s, t_p, true, Some(gapped_128(0)), r_comp);
        b.ring_release_cycled(r_lse, false, r_comp, 0);
        b.bar_arrive_cycled(b_lse_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_p_full, r_comp, Scope::Cta, 0);

        b.bar_wait(b_p_full, r_mma, Scope::Cta);
        b.tmem_product(t_p, do_s, t_dv, (128, head_cols, 128), r_mma, Some(gapped_128(0)), contig(256, head_cols), (false, false, true, true));
        b.ring_release_cycled(r_do, false, r_mma, 0);
        b.tcgen_commit(b_do_empty, r_mma, Scope::Cta, 0);

        b.bar_wait(b_dp_full, r_comp, Scope::Cta);
        b.bar_wait_cycled(b_d_full, r_comp, Scope::Cta, 0);
        b.ring_acquire_cycled(r_d, false, r_comp, 0);
        b.reduce_bwd_from_probs(t_dp, t_p, d_s, t_ds, true, Some(gapped_128(128)), r_comp);
        b.ring_release_cycled(r_d, false, r_comp, 0);
        b.bar_arrive_cycled(b_d_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_ds_tmem, r_comp, Scope::Cta, 0);
    } else {
        b.bar_wait(b_dp_full, r_comp, Scope::Cta);
        b.bar_wait_cycled(b_d_full, r_comp, Scope::Cta, 0);
        b.ring_acquire_cycled(r_d, false, r_comp, 0);
        b.reduce_bwd_joint(t_s, t_dp, t_p, t_ds, lse_s, d_s, lse_tail_s, true, Some(gapped_128(0)), Some(gapped_128(128)), r_comp);
        b.ring_release_cycled(r_lse, false, r_comp, 0);
        b.bar_arrive_cycled(b_lse_empty, r_comp, Scope::Cta, 0, 0);
        b.ring_release_cycled(r_d, false, r_comp, 0);
        b.bar_arrive_cycled(b_d_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_p_full, r_comp, Scope::Cta, 0);
        b.bar_arrive(b_ds_tmem, r_comp, Scope::Cta, 0);

        b.bar_wait(b_p_full, r_mma, Scope::Cta);
        b.tmem_product(t_p, do_s, t_dv, (128, head_cols, 128), r_mma, Some(gapped_128(0)), contig(256, head_cols), (false, false, true, true));
        b.ring_release_cycled(r_do, false, r_mma, 0);
        b.tcgen_commit(b_do_empty, r_mma, Scope::Cta, 0);
    }

    b.bar_wait(b_ds_tmem, r_mma, Scope::Cta);
    b.tmem_product(t_ds, q_s, t_dk, (128, head_cols, 128), r_mma, Some(gapped_128(128)), contig(256 + head_cols, head_cols), (false, false, true, true));
    b.ring_release_cycled(r_q, false, r_mma, 0);
    b.tcgen_commit(b_q_empty, r_mma, Scope::Cta, 0);

    // WG2 (dS/dQ Drainer): gapped TMEM dS^T -> B128 SMEM -> MMA dQ -> TMEM dQ -> B128 SMEM panels
    b.bar_wait(b_ds_tmem, r_wg2, Scope::Cta);
    b.attention_copy(t_ds, ds_s, ds_bytes, r_wg2, AttentionCopyKind::TmemGappedToSmemB128, Some(gapped_128(128)));
    b.proxy_fence(r_wg2);
    b.bar_arrive(b_ds_smem, r_wg2, Scope::Cta, 0);

    b.bar_wait(b_ds_smem, r_mma, Scope::Cta);
    b.tmem_product(ds_s, k_s, t_dq, (128, head_cols, 128), r_mma, None, contig(128, head_cols), (true, false, false, true));
    b.tcgen_commit(b_dq_full, r_mma, Scope::Cta, 0);

    b.bar_wait(b_dq_full, r_wg2, Scope::Cta);
    b.attention_copy(t_dq, dq_p0_s, dq_half_bytes, r_wg2, AttentionCopyKind::TmemToSmemB128Dq { panel1_dst: dq_p1_s }, Some(contig(128, head_cols)));
    b.bar_arrive(b_dq_tmem_empty, r_wg2, Scope::Cta, 0);
    b.proxy_fence(r_wg2);
    b.bar_arrive(b_dq_smem, r_wg2, Scope::Cta, 0);

    // Warp 14 (TMA dQ ReduceAdd): Panel 0 + Panel 1 -> wait_group.read 1 / 0
    b.bar_wait(b_dq_smem, r_tdq, Scope::Cta);
    b.tma_reduce_deferred(dq_p0_s, dq_p0_g, dq_half_bytes, r_tdq);
    b.tma_reduce_deferred(dq_p1_s, dq_p1_g, dq_half_bytes, r_tdq);
    b.tma_bulk_wait(r_tdq, 1);
    b.bar_arrive(b_ds_smem_empty, r_tdq, Scope::Cta, 0);
    b.tma_bulk_wait(r_tdq, 0);
    b.bar_arrive(b_dq_smem_empty, r_tdq, Scope::Cta, 0);

    // Loop-carried reuse waits (hoisted cleanly before next iteration's writes!)
    b.bar_wait_reuse(b_dq_tmem_empty, r_mma, Scope::Cta, 0, t_dp);
    b.bar_wait_reuse(b_ds_smem_empty, r_wg2, Scope::Cta, 0, ds_s);
    b.bar_wait_reuse(b_dq_smem_empty, r_wg2, Scope::Cta, 0, dq_p0_s);
    b.bar_wait_cycled(b_do_empty, r_ld, Scope::Cta, 0);
    b.bar_wait_cycled(b_q_empty, r_ld, Scope::Cta, 0);
    b.bar_wait_cycled(b_lse_empty, r_st, Scope::Cta, 0);
    b.bar_wait_cycled(b_d_empty, r_st, Scope::Cta, 0);
    b.loop_end(r_comp);

    // 4. Post-loop completion + WG0 dK/dV TMEM drain + CTA-wide TMEM dealloc.
    b.ring_release(r_k_held, false, r_mma);
    b.ring_release(r_v_held, false, r_mma);
    b.tcgen_commit(b_dk_done, r_mma, Scope::Cta, 0);
    b.bar_arrive(b_dq_done, r_tdq, Scope::Cta, 0);
    b.bar_wait(b_dk_done, r_comp, Scope::Cta);
    b.bar_wait(b_dq_done, r_comp, Scope::Cta);
    b.attention_copy(t_dk, dk_g, 128 * d * 4, r_comp, AttentionCopyKind::TmemToGmemDkv { is_v: false }, Some(contig(256 + head_cols, head_cols)));
    b.attention_copy(t_dv, dv_g, 128 * d * 4, r_comp, AttentionCopyKind::TmemToGmemDkv { is_v: true }, Some(contig(256, head_cols)));
    b.tmem_dealloc(r_comp, 512);

    let mut view_bindings = BTreeMap::new();
    view_bindings.insert(k_g, BoundGmemView { param_name: "tmap_k".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(v_g, BoundGmemView { param_name: "tmap_v".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(q_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(do_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(dq_p0_g, BoundGmemView { param_name: "tmap_dq".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::DqPanel { row_offset: 0 }) });
    view_bindings.insert(dq_p1_g, BoundGmemView { param_name: "tmap_dq".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::DqPanel { row_offset: 64 }) });
    view_bindings.insert(dk_g, BoundGmemView { param_name: "ptr_dk".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dv_g, BoundGmemView { param_name: "ptr_dv".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(lse_g, BoundGmemView { param_name: "ptr_lse".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    view_bindings.insert(d_row_g, BoundGmemView { param_name: "ptr_d_row".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    if let Some(lt_g) = lse_tail_g {
        view_bindings.insert(lt_g, BoundGmemView { param_name: "ptr_lse_tail".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    }

    let overlay_off = 5 * tile_bytes;
    b.finish_tiled_schedule(
        "bwd_128x128_layout",
        spec.target_sm,
        512,
        Some(1),
        Some(aux_s),
        view_bindings,
        (Some(q_s), Some(k_s), Some(v_s), Some(do_s), Some(dq_p0_s)),
        vec![
            SmemSlabMember { region: SmemRegion::Ring(r_k_held), byte_offset: 0, extent: tile_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_v_held), byte_offset: tile_bytes, extent: tile_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_q), byte_offset: 2 * tile_bytes, extent: 2 * tile_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_do), byte_offset: 4 * tile_bytes, extent: tile_bytes },
            SmemSlabMember { region: SmemRegion::View(ds_s), byte_offset: overlay_off, extent: ds_bytes },
            SmemSlabMember { region: SmemRegion::View(dq_p0_s), byte_offset: overlay_off + dq_p0_rel, extent: dq_half_bytes },
            SmemSlabMember { region: SmemRegion::View(dq_p1_s), byte_offset: overlay_off + dq_p1_rel, extent: dq_half_bytes },
        ],
    )
}

/// 2. Blackwell 1-CTA 2-WG (`256t`, `dO`-in-TMEM `3K+2V`) warp-specialized `BackwardDq`
/// (`D ∈ {64, 128, 256}`), lowered directly through `cute::schedule::lower_tiled_schedule`.
pub(crate) fn build_blackwell_ws_dq_tiled(
    spec: &AttentionCodegenSpec,
    max_smem_bytes: u32,
) -> PlannedTiledSchedule {
    let head_cols = spec.head_cols();
    let (total_smem, tmem_columns) =
        blackwell_ws_dq_for(spec, max_smem_bytes).expect("legalized WS BackwardDq fits");
    let two_cta_ws =
        total_smem.saturating_mul(2) <= max_smem_bytes && tmem_columns.saturating_mul(2) <= 512;
    let (prod_regs, cons_regs, minnctapersm) = if two_cta_ws {
        (40u32, 208u32, Some(2u32))
    } else {
        (48u32, 256u32, Some(1u32))
    };
    let d = u64::from(head_cols);
    let q_bytes = 128 * d * 2;
    let k_bytes = 64 * d * 2;
    let dq_ep_bytes = 128 * d * 4;
    let skip_bits = spec.surface.spans.is_some_and(|s| s.bits);
    let aux_bytes = u64::from(crate::codegen::cute::schedule::attention::ops::AttentionAuxSmem::required_bytes(spec, 256));

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), LaunchVariant::Backward, 256, 1, 1);
    let (q_g, do_g, k_g, v_g) = (
        b.gmem(ScalarDType::Bf16, vec![128, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![128, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
    );
    let dq_g = b.gmem(ScalarDType::F32, vec![128, d], &["q", "d"], true);
    let lse_g = b.gmem(ScalarDType::F32, vec![128], &["q"], false);
    let d_row_g = b.gmem(ScalarDType::F32, vec![128], &["q"], false);
    let lse_tail_g = spec
        .keeps_tail()
        .then(|| b.gmem(ScalarDType::F32, vec![128], &["q"], false));

    let (q_s, do_s, k_s, v_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, d], &["k", "d"], SwizzleMode::B128),
    );
    let dq_ep_s = b.smem(ScalarDType::F32, vec![128, d], &["q", "d"]);
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);

    let t_dq = b.tmem(ScalarDType::F32, vec![128, d], &["q", "d"]);
    let t_do = b.tmem(ScalarDType::Bf16, vec![128, d], &["q", "d"]);
    let (t_s, t_dp, t_ds) = (
        b.tmem(ScalarDType::F32, vec![128, 64], &["q", "k"]),
        b.tmem(ScalarDType::F32, vec![128, 64], &["q", "k"]),
        b.tmem(ScalarDType::Bf16, vec![128, 64], &["q", "k"]),
    );

    let [r_wg0, r_ld, r_mma, _r_idle] = b.roles([
        (RoleKind::Consumer, 128, Some(cons_regs)),
        (RoleKind::Producer, 32, Some(prod_regs)),
        (RoleKind::Consumer, 32, Some(prod_regs)),
        (RoleKind::Producer, 64, Some(prod_regs)),
    ]);
    let [
        b_q_held_full, b_q_held_empty, b_do_held_full, b_do_held_empty, b_do_tmem_ready,
        b_k_full, b_k_empty, b_v_full, b_v_empty, b_s_full, b_dp_full, b_ds_full, b_dq_done,
    ] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
    ]);
    let r_q_held = b.ring(1, q_bytes, b_q_held_full, b_q_held_empty, r_ld, r_mma);
    let r_do_held = b.ring(1, q_bytes, b_do_held_full, b_do_held_empty, r_ld, r_wg0);
    let r_k = b.ring(3, k_bytes, b_k_full, b_k_empty, r_ld, r_mma);
    let r_v = b.ring(2, k_bytes, b_v_full, b_v_empty, r_ld, r_mma);
    let s_base = head_cols + head_cols / 2;

    // 1. CTA prologue: barriers + TMEM allocation.
    b.init_all_bars(r_wg0);
    b.tmem_alloc(r_wg0, tmem_columns);

    // 2. Stationary Q & dO TMA loads -> WG0 stages dO into TMEM and frees the SMEM overlay.
    b.ring_acquire(r_q_held, true, r_ld);
    b.bar_arrive(b_q_held_full, r_ld, Scope::Cta, q_bytes);
    b.tma_transfer_load(q_g, q_s, r_q_held, q_bytes, r_ld, None);
    b.ring_release(r_q_held, true, r_ld);
    b.ring_acquire(r_do_held, true, r_ld);
    b.bar_arrive(b_do_held_full, r_ld, Scope::Cta, q_bytes);
    b.tma_transfer_load(do_g, do_s, r_do_held, q_bytes, r_ld, None);
    b.ring_release(r_do_held, true, r_ld);

    b.bar_wait(b_do_held_full, r_wg0, Scope::Cta);
    b.ring_acquire(r_do_held, false, r_wg0);
    b.attention_copy(do_s, t_do, q_bytes, r_wg0, AttentionCopyKind::SmemB128ToTmem, Some(contig(head_cols, head_cols / 2)));
    b.ring_release(r_do_held, false, r_wg0);
    b.bar_arrive(b_do_held_empty, r_wg0, Scope::Cta, 0);
    b.bar_arrive(b_do_tmem_ready, r_wg0, Scope::Cta, 0);
    b.bar_wait(b_do_held_empty, r_ld, Scope::Cta);

    b.bar_wait(b_q_held_full, r_mma, Scope::Cta);
    b.ring_acquire(r_q_held, false, r_mma);
    b.bar_wait(b_do_tmem_ready, r_mma, Scope::Cta);

    // 3. Dynamic KV loop (3K + 2V TMA rings, S/dP/dQ tcgen05 products, TMEM SoftmaxBwdDsOnly).
    b.loop_start_domain(
        r_wg0,
        2,
        LoopDomain {
            walk_order: LoopWalkOrder::Forward,
            tile_step: 64,
            runtime_bounded: true,
            sparse_bits: skip_bits,
        },
    );
    b.ring_acquire_cycled(r_k, true, r_ld, 0);
    b.bar_arrive_cycled(b_k_full, r_ld, Scope::Cta, k_bytes, 0);
    b.tma_transfer_load(k_g, k_s, r_k, k_bytes, r_ld, Some(0));
    b.ring_release_cycled(r_k, true, r_ld, 0);
    b.ring_acquire_cycled(r_v, true, r_ld, 0);
    b.bar_arrive_cycled(b_v_full, r_ld, Scope::Cta, k_bytes, 0);
    b.tma_transfer_load(v_g, v_s, r_v, k_bytes, r_ld, Some(0));
    b.ring_release_cycled(r_v, true, r_ld, 0);

    b.bar_wait_cycled(b_k_full, r_mma, Scope::Cta, 0);
    b.ring_acquire_cycled(r_k, false, r_mma, 0);
    b.tmem_product(q_s, k_s, t_s, (128, 64, head_cols), r_mma, None, contig(s_base, 64), (false, true, false, true));
    b.tcgen_commit(b_s_full, r_mma, Scope::Cta, 0);
    b.bar_wait_cycled(b_v_full, r_mma, Scope::Cta, 0);
    b.ring_acquire_cycled(r_v, false, r_mma, 0);
    b.tmem_product(t_do, v_s, t_dp, (128, 64, head_cols), r_mma, Some(contig(head_cols, head_cols / 2)), contig(s_base + 64, 64), (false, true, false, true));
    b.ring_release_cycled(r_v, false, r_mma, 0);
    b.tcgen_commit(b_v_empty, r_mma, Scope::Cta, 0);
    b.tcgen_commit(b_dp_full, r_mma, Scope::Cta, 0);

    b.bar_wait(b_s_full, r_wg0, Scope::Cta);
    b.bar_wait(b_dp_full, r_wg0, Scope::Cta);
    b.reduce_bwd_ds_only(t_s, t_dp, lse_g, d_row_g, lse_tail_g, t_ds, Some(contig(s_base, 32)), r_wg0);
    b.bar_arrive(b_ds_full, r_wg0, Scope::Cta, 0);

    b.bar_wait(b_ds_full, r_mma, Scope::Cta);
    b.tmem_product(t_ds, k_s, t_dq, (128, head_cols, 64), r_mma, Some(contig(s_base, 32)), contig(0, head_cols), (false, false, true, true));
    b.ring_release_cycled(r_k, false, r_mma, 0);
    b.tcgen_commit(b_k_empty, r_mma, Scope::Cta, 0);

    b.bar_wait_cycled(b_k_empty, r_ld, Scope::Cta, 0);
    b.bar_wait_cycled(b_v_empty, r_ld, Scope::Cta, 0);
    b.loop_end(r_wg0);

    // 4. Post-loop dQ commit -> XOR SMEM drain -> TMEM dealloc -> coalesced RoPE/GMEM store.
    b.ring_release(r_q_held, false, r_mma);
    b.tcgen_commit(b_dq_done, r_mma, Scope::Cta, 0);
    b.bar_wait(b_dq_done, r_wg0, Scope::Cta);
    b.attention_copy(t_dq, dq_ep_s, dq_ep_bytes, r_wg0, AttentionCopyKind::TmemToSmemXor, Some(contig(0, head_cols)));
    b.tmem_dealloc(r_wg0, tmem_columns);
    b.attention_copy(dq_ep_s, dq_g, dq_ep_bytes, r_wg0, AttentionCopyKind::SmemXorToGmem, None);

    let mut view_bindings = BTreeMap::new();
    view_bindings.insert(q_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(do_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(k_g, BoundGmemView { param_name: "tmap_k".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(v_g, BoundGmemView { param_name: "tmap_v".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dq_g, BoundGmemView { param_name: "ptr_dq".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(lse_g, BoundGmemView { param_name: "ptr_lse".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    view_bindings.insert(d_row_g, BoundGmemView { param_name: "ptr_d_row".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    if let Some(lt_g) = lse_tail_g {
        view_bindings.insert(lt_g, BoundGmemView { param_name: "ptr_lse_tail".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    }

    let overlay_off = q_bytes;
    let v_slots_off = overlay_off + 3 * k_bytes;
    b.finish_tiled_schedule(
        "bwd_ws_dq_overlay",
        spec.target_sm,
        tmem_columns,
        minnctapersm,
        Some(aux_s),
        view_bindings,
        (Some(q_s), Some(k_s), Some(v_s), Some(do_s), None),
        vec![
            SmemSlabMember { region: SmemRegion::Ring(r_q_held), byte_offset: 0, extent: q_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_do_held), byte_offset: overlay_off, extent: q_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_k), byte_offset: overlay_off, extent: 3 * k_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_v), byte_offset: v_slots_off, extent: 2 * k_bytes },
            SmemSlabMember { region: SmemRegion::View(dq_ep_s), byte_offset: overlay_off, extent: dq_ep_bytes },
        ],
    )
}

type CopySpan = (BufferId, BufferId, u64);

/// Shared 2-CTA (`cta_group::2`, Layout B `M=64`/CTA) core ring + 4-MMA (`S`, `dP`, `dV`, `dK`)
/// loop body shared by both `Pair64Q` (single-pass) and `Tcgen05PairedKeys64` (two-pass).
#[allow(clippy::too_many_arguments)]
fn emit_layout_b_2cta_core_loop(
    b: &mut TiledScheduleBuilder,
    (head_cols, value_cols, half_d, half_dv, s0_off): (u32, u32, u32, u32, u32),
    (r_wg0, r_ld_row, r_mma, r_ld_col): (RoleId, RoleId, RoleId, RoleId),
    (r_qr, r_qc): (RingId, RingId),
    (b_qr_full, b_qr_empty, b_qc_full, b_qc_empty, b_s_full, b_p_full, b_p_empty): (
        BarrierId, BarrierId, BarrierId, BarrierId, BarrierId, BarrierId, BarrierId,
    ),
    (k_s, v_s, q_row, do_row): (BufferId, BufferId, CopySpan, CopySpan),
    (q_col, do_col): (CopySpan, CopySpan),
    (p_t_s, ds_t_s, p_writes): (BufferId, BufferId, &[BufferId]),
    (t_dk, t_dv, t_s0, t_dp0): (BufferId, BufferId, BufferId, BufferId),
) {
    b.tma_ring_load_pair(r_qr, b_qr_full, Scope::Cluster, r_ld_row, q_row, do_row);
    b.tma_ring_load_pair(r_qc, b_qc_full, Scope::Cluster, r_ld_col, q_col, do_col);
    b.bar_wait(b_qr_full, r_mma, Scope::Cluster);
    b.ring_acquire(r_qr, false, r_mma);
    b.tmem_product(k_s, q_row.1, t_s0, (64, 64, head_cols), r_mma, None, contig(s0_off, 32), (false, true, false, true));
    b.tmem_product(v_s, do_row.1, t_dp0, (64, 64, value_cols), r_mma, None, contig(s0_off + 32, 32), (false, true, false, true));
    b.ring_release(r_qr, false, r_mma);
    b.tcgen_commit(b_qr_empty, r_mma, Scope::Cluster, 0b11);
    b.tcgen_commit(b_s_full, r_mma, Scope::Cluster, 0b11);
    b.bar_wait(b_qr_empty, r_ld_row, Scope::Cluster);
    b.bar_wait(b_s_full, r_wg0, Scope::Cluster);
    for &dst in p_writes {
        b.generic_store(dst, r_wg0);
    }
    b.proxy_fence(r_wg0);
    b.bar_arrive(b_p_full, r_wg0, Scope::Cluster, 0);
    b.bar_wait(b_p_full, r_mma, Scope::Cluster);
    b.bar_wait(b_qc_full, r_mma, Scope::Cluster);
    b.ring_acquire(r_qc, false, r_mma);
    b.tmem_product(p_t_s, do_col.1, t_dv, (64, value_cols, 64), r_mma, None, contig(half_d, half_dv), (false, false, false, true));
    b.tmem_product(ds_t_s, q_col.1, t_dk, (64, head_cols, 64), r_mma, None, contig(0, half_d), (false, false, false, true));
    b.ring_release(r_qc, false, r_mma);
    b.tcgen_commit(b_qc_empty, r_mma, Scope::Cluster, 0b11);
    b.tcgen_commit(b_p_empty, r_mma, Scope::Cluster, 0b11);
    b.bar_wait(b_qc_empty, r_ld_col, Scope::Cluster);
    b.bar_wait(b_p_empty, r_wg0, Scope::Cluster);
}

/// Blackwell 2-CTA (`cta_group::2`, `grid=[2,1,1]`, `cluster=[2,1,1]`, Layout B `M=64`/CTA)
/// 5-MMA single-pass `128K × 64Q`-turn backward (`D, Dv ∈ {128, 256}`, `384t`, `232/96/40`).
/// Derives `tmap_q`/`tmap_do` `box_rows = 32` directly from typed `Q_row[32, D]` / `dO_row[32, Dv]`.
pub(crate) fn build_blackwell_pair_64q_bwd_program(
    spec: &AttentionCodegenSpec,
    max_smem_bytes: u32,
) -> VerifiedAttentionProgram {
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let sz = Pair64qTileSizes::try_of(head_cols, value_cols, max_smem_bytes)
        .expect("legalized pair 64Q SMEM fits");
    let (d, dv, hd, hdv) = (
        u64::from(head_cols), u64::from(value_cols), u64::from(sz.half_d), u64::from(sz.half_dv),
    );
    let hdr_bytes = u64::from(PAIR64Q_HDR_BYTES);
    let k_s_off = hdr_bytes;
    let k_dq_off = k_s_off + u64::from(sz.k_s_bytes);
    let v_off = k_dq_off + u64::from(sz.k_dq_bytes);
    let q_row_slots_off = v_off + u64::from(sz.v_bytes);
    let q_col_slots_off = q_row_slots_off + 2 * u64::from(sz.row_stage_bytes);
    let p_t_slots_off = q_col_slots_off + u64::from(sz.col_stages) * u64::from(sz.col_stage_bytes);
    let ds_dq_off = p_t_slots_off + u64::from(sz.col_stages) * 16_384;

    let mut b = TiledScheduleBuilder::new(
        format!("blackwell_pair_64q_d{head_cols}_dv{value_cols}"),
        LaunchVariant::Backward,
        384,
        2,
        2,
    );
    let (k_g, k_dq_g, v_g) = (
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![128, hd], &["k", "hd"], false),
        b.gmem(ScalarDType::Bf16, vec![64, dv], &["k", "dv"], false),
    );
    let (dk_g, dv_g, dq_g) = (
        b.gmem(ScalarDType::F32, vec![64, d], &["k", "d"], true),
        b.gmem(ScalarDType::F32, vec![64, dv], &["k", "dv"], true),
        b.gmem(ScalarDType::F32, vec![64, d], &["q", "d"], true),
    );
    let (q_row_g, do_row_g, q_col_g, do_col_g) = (
        b.gmem(ScalarDType::Bf16, vec![32, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![32, dv], &["q", "dv"], false),
        b.gmem(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], false),
        b.gmem(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], false),
    );
    let hdr_s = b.smem(ScalarDType::U32, vec![hdr_bytes / 4], &["hdr"]);
    let (k_s, k_dq_s, v_s) = (
        b.smem(ScalarDType::Bf16, vec![64, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![128, hd], &["k", "hd"]),
        b.smem(ScalarDType::Bf16, vec![64, dv], &["k", "dv"]),
    );
    let (q_row_s, do_row_s, q_col_s, do_col_s) = (
        b.smem(ScalarDType::Bf16, vec![32, d], &["q", "d"]),
        b.smem(ScalarDType::Bf16, vec![32, dv], &["q", "dv"]),
        b.smem(ScalarDType::Bf16, vec![64, hd], &["q", "hd"]),
        b.smem(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"]),
    );
    let (p_t_s, ds_t_s) = (
        b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
        b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
    );
    let p_t1_pair = (sz.col_stages == 2).then(|| {
        (
            b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
            b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
        )
    });
    let ds_dq_s = b.smem(ScalarDType::Bf16, vec![128, 64], &["k", "q"]);
    let (t_dk, t_dv, t_s0, t_dp0, t_dq) = (
        b.tmem(ScalarDType::F32, vec![64, d], &["k", "d"]),
        b.tmem(ScalarDType::F32, vec![64, dv], &["k", "dv"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, d], &["q", "d"]),
    );

    let [r_wg0, r_wg1, r_ld_row, r_mma, r_ld_col, r_stats] = b.roles([
        (RoleKind::Consumer, 128, Some(232)),
        (RoleKind::Consumer, 128, Some(96)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Consumer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
    ]);
    let [b_qr_full, b_qr_empty, b_qc_full, b_qc_empty, b_s_full, b_p_full, b_p_empty, b_dq_full, b_dq_empty] = b.bars([
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false),
    ]);
    let r_qr = b.ring(2, u64::from(sz.row_stage_bytes), b_qr_full, b_qr_empty, r_ld_row, r_mma);
    let r_qc = b.ring(sz.col_stages, u64::from(sz.col_stage_bytes), b_qc_full, b_qc_empty, r_ld_col, r_mma);
    let s0_off = sz.half_d + sz.half_dv;
    let dq_off = s0_off + 128;

    b.init_all_bars(r_ld_row);
    b.tmem_alloc(r_wg0, 512);
    b.init_hdr_and_kv(hdr_s, r_stats, (k_g, k_s, u64::from(sz.k_s_bytes)), (v_g, v_s, u64::from(sz.v_bytes)), r_ld_row);
    b.tma_load(k_dq_g, k_dq_s, None, u64::from(sz.k_dq_bytes), r_ld_row);
    b.loop_start(r_wg0, 2);
    let mut p_writes = vec![p_t_s, ds_t_s];
    if let Some((p1, ds1)) = p_t1_pair {
        p_writes.extend([p1, ds1]);
    }
    p_writes.push(ds_dq_s);
    emit_layout_b_2cta_core_loop(
        &mut b,
        (head_cols, value_cols, sz.half_d, sz.half_dv, s0_off),
        (r_wg0, r_ld_row, r_mma, r_ld_col),
        (r_qr, r_qc),
        (b_qr_full, b_qr_empty, b_qc_full, b_qc_empty, b_s_full, b_p_full, b_p_empty),
        (k_s, v_s, (q_row_g, q_row_s, u64::from(sz.q_row_bytes)), (do_row_g, do_row_s, u64::from(sz.do_row_bytes))),
        ((q_col_g, q_col_s, u64::from(sz.q_col_bytes)), (do_col_g, do_col_s, u64::from(sz.do_col_bytes))),
        (p_t_s, ds_t_s, &p_writes),
        (t_dk, t_dv, t_s0, t_dp0),
    );
    b.tmem_product(ds_dq_s, k_dq_s, t_dq, (64, head_cols, 128), r_mma, None, contig(dq_off, sz.half_d), (true, false, false, true));
    b.tcgen_commit(b_dq_full, r_mma, Scope::Cluster, 0b11);
    b.bar_wait(b_dq_full, r_wg1, Scope::Cluster);
    b.bar_arrive(b_dq_empty, r_wg1, Scope::Cluster, 0);
    b.bar_wait(b_dq_empty, r_mma, Scope::Cluster);
    b.loop_end(r_wg0);
    b.gmem_store(dq_g, r_wg1);
    b.gmem_store(dk_g, r_wg0);
    b.gmem_store(dv_g, r_wg0);
    b.cluster_peer_release(r_wg0);
    b.tmem_dealloc(r_wg0, 512);

    let mut members = vec![
        SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: hdr_bytes },
        SmemSlabMember { region: SmemRegion::View(k_s), byte_offset: k_s_off, extent: u64::from(sz.k_s_bytes) },
        SmemSlabMember { region: SmemRegion::View(k_dq_s), byte_offset: k_dq_off, extent: u64::from(sz.k_dq_bytes) },
        SmemSlabMember { region: SmemRegion::View(v_s), byte_offset: v_off, extent: u64::from(sz.v_bytes) },
        SmemSlabMember { region: SmemRegion::Ring(r_qr), byte_offset: q_row_slots_off, extent: 2 * u64::from(sz.row_stage_bytes) },
        SmemSlabMember { region: SmemRegion::Ring(r_qc), byte_offset: q_col_slots_off, extent: u64::from(sz.col_stages) * u64::from(sz.col_stage_bytes) },
        SmemSlabMember { region: SmemRegion::View(p_t_s), byte_offset: p_t_slots_off, extent: 8_192 },
        SmemSlabMember { region: SmemRegion::View(ds_t_s), byte_offset: p_t_slots_off + 8_192, extent: 8_192 },
        SmemSlabMember { region: SmemRegion::View(ds_dq_s), byte_offset: ds_dq_off, extent: 16_384 },
    ];
    if let Some((p1, ds1)) = p_t1_pair {
        members.push(SmemSlabMember { region: SmemRegion::View(p1), byte_offset: p_t_slots_off + 16_384, extent: 8_192 });
        members.push(SmemSlabMember { region: SmemRegion::View(ds1), byte_offset: p_t_slots_off + 24_576, extent: 8_192 });
    }
    let handles = TiledAttentionHandles {
        q_tma_view: Some(q_row_s),
        k_tma_view: Some(k_s),
        v_tma_view: Some(v_s),
        do_tma_view: Some(do_row_s),
        k_region: Some(SmemRegion::View(k_s)),
        k_dq_region: Some(SmemRegion::View(k_dq_s)),
        v_region: Some(SmemRegion::View(v_s)),
        q_region: Some(SmemRegion::Ring(r_qr)),
        q_col_region: Some(SmemRegion::Ring(r_qc)),
        p_region: Some(SmemRegion::View(p_t_s)),
        ds_dq_region: Some(SmemRegion::View(ds_dq_s)),
        ..TiledAttentionHandles::default()
    };
    let v = b.finish_verified(
        TiledAttentionKind::BlackwellPair64qBwd { col_stages: sz.col_stages },
        "bwd_pair_64q_layout",
        spec.target_sm,
        512,
        handles,
        members,
    );
    debug_assert_eq!(v.smem_bytes, sz.total_bytes);
    v
}

/// Blackwell 2-CTA (`cta_group::2`, `grid=[2,1,1]`, `cluster=[2,1,1]`, Layout B `M=64`/CTA)
/// two-pass `dK+dV` `Tcgen05PairedKeys64` (`D, Dv ∈ {128, 256}`, `384t`, `232/232/40`).
pub(crate) fn build_blackwell_pk64_bwd_program(
    spec: &AttentionCodegenSpec,
    max_smem_bytes: u32,
) -> VerifiedAttentionProgram {
    let pk_sparse_bits = spec.pk64_sparse_bits();
    let tile_tokens = spec.tile_tokens();
    let (head_cols, value_cols, pk_stages) = (spec.head_cols(), spec.value_cols(), spec.stages);
    let lay = paired_keys64_smem_layout(
        head_cols, value_cols, pk_stages, pk_sparse_bits, tile_tokens, max_smem_bytes,
    )
    .expect("legalized Tcgen05PairedKeys64 SMEM fits");
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let (d, dv, hd, hdv) = (u64::from(head_cols), u64::from(value_cols), u64::from(half_d), u64::from(half_dv));
    let k_bytes = u64::from(align_up(64 * head_cols * 2, 1024));
    let v_bytes = u64::from(align_up(64 * value_cols * 2, 1024));
    let hdr_bytes = u64::from(lay.k_off);
    let q_row_bytes = u64::from(lay.q_row_bytes);
    let do_row_bytes = u64::from(lay.half_stage_bytes - lay.q_row_bytes);

    let mut b = TiledScheduleBuilder::new(
        format!("blackwell_pk64_d{head_cols}_dv{value_cols}_st{pk_stages}"),
        LaunchVariant::Backward,
        384,
        2,
        2,
    );
    let (k_g, v_g) = (
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, dv], &["k", "dv"], false),
    );
    let (dk_g, dv_g) = (
        b.gmem(ScalarDType::F32, vec![64, d], &["k", "d"], true),
        b.gmem(ScalarDType::F32, vec![64, dv], &["k", "dv"], true),
    );
    let (q_row_g, do_row_g, q_col_g, do_col_g) = (
        b.gmem(ScalarDType::Bf16, vec![32, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![32, dv], &["q", "dv"], false),
        b.gmem(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], false),
        b.gmem(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], false),
    );
    let hdr_s = b.smem(ScalarDType::U32, vec![hdr_bytes / 4], &["hdr"]);
    let (k_s, v_s) = (
        b.smem(ScalarDType::Bf16, vec![64, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, dv], &["k", "dv"]),
    );
    let (q_row_s, do_row_s, q_col_s, do_col_s) = (
        b.smem(ScalarDType::Bf16, vec![32, d], &["q", "d"]),
        b.smem(ScalarDType::Bf16, vec![32, dv], &["q", "dv"]),
        b.smem(ScalarDType::Bf16, vec![64, hd], &["q", "hd"]),
        b.smem(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"]),
    );
    let (p_t0_s, ds_t0_s, p_t1_s, ds_t1_s) = (
        b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
        b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
        b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
        b.smem(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
    );
    let (t_dk, t_dv, t_s0, t_dp0) = (
        b.tmem(ScalarDType::F32, vec![64, d], &["k", "d"]),
        b.tmem(ScalarDType::F32, vec![64, dv], &["k", "dv"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
    );

    let [r_wg0, _r_wg1, r_ld_row, r_mma, r_ld_col, r_stats] = b.roles([
        (RoleKind::Consumer, 128, Some(232)),
        (RoleKind::Consumer, 128, Some(232)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Consumer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
    ]);
    let [b_qr_full, b_qr_empty, b_qc_full, b_qc_empty, b_s_full, b_p_full, b_p_empty] = b.bars([
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false),
    ]);
    let r_qr = b.ring(pk_stages, u64::from(lay.half_stage_bytes), b_qr_full, b_qr_empty, r_ld_row, r_mma);
    let r_qc = b.ring(pk_stages, u64::from(lay.half_stage_bytes), b_qc_full, b_qc_empty, r_ld_col, r_mma);
    let s0_off = half_d + half_dv;
    let tmem_cols = (s0_off + 128).next_power_of_two().max(256);

    b.init_all_bars(r_ld_row);
    b.tmem_alloc(r_wg0, tmem_cols);
    b.init_hdr_and_kv(hdr_s, r_stats, (k_g, k_s, k_bytes), (v_g, v_s, v_bytes), r_ld_row);
    b.loop_start(r_wg0, 2);
    emit_layout_b_2cta_core_loop(
        &mut b,
        (head_cols, value_cols, half_d, half_dv, s0_off),
        (r_wg0, r_ld_row, r_mma, r_ld_col),
        (r_qr, r_qc),
        (b_qr_full, b_qr_empty, b_qc_full, b_qc_empty, b_s_full, b_p_full, b_p_empty),
        (k_s, v_s, (q_row_g, q_row_s, q_row_bytes), (do_row_g, do_row_s, do_row_bytes)),
        ((q_col_g, q_col_s, q_row_bytes), (do_col_g, do_col_s, do_row_bytes)),
        (p_t0_s, ds_t0_s, &[p_t0_s, ds_t0_s, p_t1_s, ds_t1_s]),
        (t_dk, t_dv, t_s0, t_dp0),
    );
    b.loop_end(r_wg0);
    b.gmem_store(dk_g, r_wg0);
    b.gmem_store(dv_g, r_wg0);
    b.cluster_peer_release(r_wg0);
    b.tmem_dealloc(r_wg0, tmem_cols);

    let ring_bytes = u64::from(pk_stages) * u64::from(lay.half_stage_bytes);
    let handles = TiledAttentionHandles {
        q_tma_view: (spec.packed_heads <= 1).then_some(q_row_s),
        k_tma_view: Some(k_s),
        v_tma_view: Some(v_s),
        do_tma_view: (spec.packed_heads <= 1).then_some(do_row_s),
        k_region: Some(SmemRegion::View(k_s)),
        v_region: Some(SmemRegion::View(v_s)),
        q_region: Some(SmemRegion::Ring(r_qr)),
        q_col_region: Some(SmemRegion::Ring(r_qc)),
        p_region: Some(SmemRegion::View(p_t0_s)),
        ..TiledAttentionHandles::default()
    };
    let v = b.finish_verified(
        TiledAttentionKind::BlackwellPk64Bwd { pk_stages, pk_sparse_bits },
        "bwd_pk64_layout",
        spec.target_sm,
        tmem_cols,
        handles,
        vec![
            SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: hdr_bytes },
            SmemSlabMember { region: SmemRegion::View(k_s), byte_offset: u64::from(lay.k_off), extent: k_bytes },
            SmemSlabMember { region: SmemRegion::View(v_s), byte_offset: u64::from(lay.v_off), extent: v_bytes },
            SmemSlabMember { region: SmemRegion::View(p_t0_s), byte_offset: u64::from(lay.p_t_off), extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(ds_t0_s), byte_offset: u64::from(lay.p_t_off) + 8_192, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(p_t1_s), byte_offset: u64::from(lay.p_t_off) + 16_384, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(ds_t1_s), byte_offset: u64::from(lay.p_t_off) + 24_576, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::Ring(r_qr), byte_offset: u64::from(lay.q_slots_off), extent: ring_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_qc), byte_offset: u64::from(lay.q_col_slots_off), extent: ring_bytes },
        ],
    );
    debug_assert_eq!(v.smem_bytes, lay.total_bytes);
    v
}

/// Shared Hopper FA3 3-WG (`384t`, `32/32/32/32` producer WG0 + `232/232` consumer WG1/WG2) roles.
fn hopper_fa3_roles(b: &mut TiledScheduleBuilder) -> [RoleId; 6] {
    b.roles([
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Consumer, 128, Some(232)),
        (RoleKind::Consumer, 128, Some(232)),
    ])
}

/// Shared Hopper FA3 `Q`/`dO` TMA ring fill, consumer acquire, mid-stage body, and empty handoff.
fn emit_hopper_q_ring_step<F: FnOnce(&mut TiledScheduleBuilder)>(
    b: &mut TiledScheduleBuilder,
    r_q: RingId,
    (b_q_full, b_q_empty): (BarrierId, BarrierId),
    (r_ld, r_wg1): (RoleId, RoleId),
    q_pair: ((BufferId, BufferId, u64), (BufferId, BufferId, u64)),
    body: F,
) {
    b.tma_ring_load_pair(r_q, b_q_full, Scope::Cta, r_ld, q_pair.0, q_pair.1);
    b.bar_wait(b_q_full, r_wg1, Scope::Cta);
    b.ring_acquire(r_q, false, r_wg1);
    body(b);
    b.ring_release(r_q, false, r_wg1);
    b.bar_arrive(b_q_empty, r_wg1, Scope::Cta, 0);
    b.bar_wait(b_q_empty, r_ld, Scope::Cta);
}

/// Shared Hopper FA3 `dQ` SMEM staging -> TMA `reduce.add` -> `TmaBulkWait(0)` handoff.
fn emit_hopper_dq_tma_handoff(
    b: &mut TiledScheduleBuilder,
    (dq_s, dq_g, dq_bytes): (BufferId, BufferId, u64),
    (writer, tma_role, next_writer): (RoleId, RoleId, RoleId),
    (b_full, b_empty): (BarrierId, BarrierId),
) {
    b.generic_store(dq_s, writer);
    b.proxy_fence(writer);
    b.bar_arrive(b_full, writer, Scope::Cta, 0);
    b.bar_wait(b_full, tma_role, Scope::Cta);
    b.tma_reduce_deferred(dq_s, dq_g, dq_bytes, tma_role);
    b.tma_bulk_wait(tma_role, 0);
    b.bar_arrive(b_empty, tma_role, Scope::Cta, 0);
    b.bar_wait(b_empty, next_writer, Scope::Cta);
}

/// 5a. Hopper FA3 backward (`D ∈ {64, 128}`, `128K` split into two typed 64-row K/V views ->
/// derives exact `box_rows = 64` for BOTH `D=64` and `D=128`, eliminating descriptor/load mismatch).
pub(crate) fn build_hopper_fa3_bwd_program(
    spec: &AttentionCodegenSpec,
    eff_stages: u32,
) -> VerifiedAttentionProgram {
    let (head_cols, block_q) = (spec.head_cols(), spec.block_q);
    let (d, bq) = (u64::from(head_cols), u64::from(block_q));
    let hdr_bytes = u64::from(hopper_fa3_hdr_bytes(block_q));
    let kv_half_bytes = 64 * d * 2;
    let q_tile_bytes = bq * d * 2;
    let stage_stride = 2 * q_tile_bytes;
    let ds_bytes = bq * 128 * 2;
    let dq_bytes = bq * d * 4;

    let mut b = TiledScheduleBuilder::new(
        format!("hopper_fa3_bwd_d{head_cols}_q{block_q}"),
        LaunchVariant::Backward,
        384,
        1,
        1,
    );
    let (k_lo_g, k_hi_g, v_lo_g, v_hi_g, q_g, do_g) = (
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![bq, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![bq, d], &["q", "d"], false),
    );
    let dq_g = b.gmem(ScalarDType::F32, vec![bq, d], &["q", "d"], true);
    let hdr_s = b.smem(ScalarDType::U32, vec![hdr_bytes / 4], &["hdr"]);
    let (k_lo_s, k_hi_s, v_lo_s, v_hi_s, q_s, do_s) = (
        b.smem(ScalarDType::Bf16, vec![64, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![bq, d], &["q", "d"]),
        b.smem(ScalarDType::Bf16, vec![bq, d], &["q", "d"]),
    );
    let ds_s = b.smem(ScalarDType::Bf16, vec![2 * bq, 128], &["q", "k"]);
    let dq_s = b.smem(ScalarDType::F32, vec![bq, d], &["q", "d"]);

    let [r_ld, r_tdq, r_st, _r_idle, r_wg1, _r_wg2] = hopper_fa3_roles(&mut b);
    let [b_q_full, b_q_empty, b_dq_full, b_dq_empty] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
    ]);
    let r_q = b.ring(eff_stages, stage_stride, b_q_full, b_q_empty, r_ld, r_wg1);

    b.init_all_bars(r_ld);
    b.init_hdr_and_kv(hdr_s, r_st, (k_lo_g, k_lo_s, kv_half_bytes), (v_lo_g, v_lo_s, kv_half_bytes), r_ld);
    b.tma_load(k_hi_g, k_hi_s, None, kv_half_bytes, r_ld);
    b.tma_load(v_hi_g, v_hi_s, None, kv_half_bytes, r_ld);
    b.loop_start(r_wg1, 2);
    emit_hopper_q_ring_step(
        &mut b, r_q, (b_q_full, b_q_empty), (r_ld, r_wg1),
        ((q_g, q_s, q_tile_bytes), (do_g, do_s, q_tile_bytes)),
        |b| {
            b.generic_store(ds_s, r_wg1);
            b.proxy_fence(r_wg1);
        },
    );
    emit_hopper_dq_tma_handoff(&mut b, (dq_s, dq_g, dq_bytes), (r_wg1, r_tdq, r_wg1), (b_dq_full, b_dq_empty));
    b.loop_end(r_wg1);

    let k_off = hdr_bytes;
    let v_off = k_off + 2 * kv_half_bytes;
    let q_slots_off = v_off + 2 * kv_half_bytes;
    let ds_off = q_slots_off + u64::from(eff_stages) * stage_stride;
    let dq_buf_off = ds_off + 2 * ds_bytes;
    let handles = TiledAttentionHandles {
        q_tma_view: Some(q_s),
        k_tma_view: Some(k_lo_s),
        v_tma_view: Some(v_lo_s),
        do_tma_view: Some(do_s),
        dq_tma_view: Some(dq_s),
        k_region: Some(SmemRegion::View(k_lo_s)),
        v_region: Some(SmemRegion::View(v_lo_s)),
        q_region: Some(SmemRegion::Ring(r_q)),
        ds_region: Some(SmemRegion::View(ds_s)),
        dq_region: Some(SmemRegion::View(dq_s)),
        ..TiledAttentionHandles::default()
    };
    let v = b.finish_verified(
        TiledAttentionKind::HopperFa3Bwd { eff_stages },
        "hopper_fa3_bwd_layout",
        spec.target_sm,
        0,
        handles,
        vec![
            SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: hdr_bytes },
            SmemSlabMember { region: SmemRegion::View(k_lo_s), byte_offset: k_off, extent: kv_half_bytes },
            SmemSlabMember { region: SmemRegion::View(k_hi_s), byte_offset: k_off + kv_half_bytes, extent: kv_half_bytes },
            SmemSlabMember { region: SmemRegion::View(v_lo_s), byte_offset: v_off, extent: kv_half_bytes },
            SmemSlabMember { region: SmemRegion::View(v_hi_s), byte_offset: v_off + kv_half_bytes, extent: kv_half_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_q), byte_offset: q_slots_off, extent: u64::from(eff_stages) * stage_stride },
            SmemSlabMember { region: SmemRegion::View(ds_s), byte_offset: ds_off, extent: 2 * ds_bytes },
            SmemSlabMember { region: SmemRegion::View(dq_s), byte_offset: dq_buf_off, extent: dq_bytes },
        ],
    );
    debug_assert_eq!(v.smem_bytes, hopper_fa3_smem_bytes(head_cols, block_q, eff_stages));
    v
}

/// 5b. Hopper `D=256` (`64Q × 64K`, `stages = 2`) WG1-`dV` / WG2-`dK` 5-MMA single-pass
/// (`231,424 B` with `32 KiB` `SmemOverlaySlab`) or 4-MMA two-pass `dKV` (`215,040 B`).
pub(crate) fn build_hopper_fa3_d256_bwd_program(spec: &AttentionCodegenSpec) -> VerifiedAttentionProgram {
    let adds_dq = bwd::walk_adds_dq(spec);
    let (hdr_bytes, kv_bytes, q_tile_bytes, stage_stride) = (2048u64, 32_768u64, 32_768u64, 65_536u64);
    let mut b = TiledScheduleBuilder::new("hopper_fa3_bwd_d256_q64", LaunchVariant::Backward, 384, 1, 1);
    let (k_g, v_g, q_g, do_g) = (
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![64, 256], &["q", "d"], false),
    );
    let (dk_g, dv_g) = (
        b.gmem(ScalarDType::F32, vec![64, 256], &["k", "d"], true),
        b.gmem(ScalarDType::F32, vec![64, 256], &["k", "d"], true),
    );
    let hdr_s = b.smem(ScalarDType::U32, vec![hdr_bytes / 4], &["hdr"]);
    let (k_s, v_s, q_s, do_s) = (
        b.smem(ScalarDType::Bf16, vec![64, 256], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, 256], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, 256], &["q", "d"]),
        b.smem(ScalarDType::Bf16, vec![64, 256], &["q", "d"]),
    );
    let p_f32_s = b.smem(ScalarDType::F32, vec![64, 64], &["k", "q"]);
    let dq_views = adds_dq.then(|| {
        (
            b.gmem(ScalarDType::F32, vec![64, 128], &["q", "d"], true),
            b.smem(ScalarDType::Bf16, vec![64, 64], &["q", "k"]),
            b.smem(ScalarDType::F32, vec![64, 128], &["q", "d"]),
        )
    });

    let [r_ld, r_tdq, r_st, _r_idle, r_wg1, r_wg2] = hopper_fa3_roles(&mut b);
    let [b_q_full, b_q_empty, b_p_ready, b_slab_free] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
    ]);
    let dq_bars = adds_dq.then(|| {
        b.bars([
            (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
            (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        ])
    });
    let r_q = b.ring(2, stage_stride, b_q_full, b_q_empty, r_ld, r_wg1);

    b.init_all_bars(r_ld);
    b.init_hdr_and_kv(hdr_s, r_st, (k_g, k_s, kv_bytes), (v_g, v_s, kv_bytes), r_ld);
    b.loop_start(r_wg1, 2);
    emit_hopper_q_ring_step(
        &mut b, r_q, (b_q_full, b_q_empty), (r_ld, r_wg1),
        ((q_g, q_s, q_tile_bytes), (do_g, do_s, q_tile_bytes)),
        |b| {
            b.generic_store(p_f32_s, r_wg1);
            b.proxy_fence(r_wg1);
            b.bar_arrive(b_p_ready, r_wg1, Scope::Cta, 0);
            b.bar_wait(b_p_ready, r_wg2, Scope::Cta);
            if let (Some((_, ds_s, _)), Some([b_ds_ready, ..])) = (dq_views, dq_bars) {
                b.generic_store(ds_s, r_wg2);
                b.proxy_fence(r_wg2);
                b.bar_arrive(b_ds_ready, r_wg2, Scope::Cta, 0);
                b.bar_wait(b_ds_ready, r_wg1, Scope::Cta);
            }
        },
    );
    b.bar_arrive(b_slab_free, r_wg2, Scope::Cta, 0);
    b.bar_wait(b_slab_free, r_wg1, Scope::Cta);
    if let (Some((dq_g, _, dq_s)), Some([_, b_dq0_full, b_dq0_empty, b_dq1_full, b_dq1_empty])) =
        (dq_views, dq_bars)
    {
        emit_hopper_dq_tma_handoff(&mut b, (dq_s, dq_g, 32_768), (r_wg1, r_tdq, r_wg2), (b_dq0_full, b_dq0_empty));
        emit_hopper_dq_tma_handoff(&mut b, (dq_s, dq_g, 32_768), (r_wg2, r_tdq, r_wg1), (b_dq1_full, b_dq1_empty));
    }
    b.loop_end(r_wg1);
    b.gmem_store(dv_g, r_wg1);
    b.gmem_store(dk_g, r_wg2);

    let (k_off, v_off, q_slots_off) = (hdr_bytes, hdr_bytes + kv_bytes, hdr_bytes + 2 * kv_bytes);
    let overlay_off = q_slots_off + 2 * stage_stride;
    let mut members = vec![
        SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: hdr_bytes },
        SmemSlabMember { region: SmemRegion::View(k_s), byte_offset: k_off, extent: kv_bytes },
        SmemSlabMember { region: SmemRegion::View(v_s), byte_offset: v_off, extent: kv_bytes },
        SmemSlabMember { region: SmemRegion::Ring(r_q), byte_offset: q_slots_off, extent: 2 * stage_stride },
        SmemSlabMember { region: SmemRegion::View(p_f32_s), byte_offset: overlay_off, extent: 16_384 },
    ];
    if let Some((_, ds_s, dq_s)) = dq_views {
        members.push(SmemSlabMember { region: SmemRegion::View(ds_s), byte_offset: overlay_off + 16_384, extent: 8_192 });
        members.push(SmemSlabMember { region: SmemRegion::View(dq_s), byte_offset: overlay_off, extent: 32_768 });
    }
    let handles = TiledAttentionHandles {
        q_tma_view: Some(q_s),
        k_tma_view: Some(k_s),
        v_tma_view: Some(v_s),
        do_tma_view: Some(do_s),
        dq_tma_view: dq_views.map(|(_, _, dq_s)| dq_s),
        k_region: Some(SmemRegion::View(k_s)),
        v_region: Some(SmemRegion::View(v_s)),
        q_region: Some(SmemRegion::Ring(r_q)),
        p_region: Some(SmemRegion::View(p_f32_s)),
        ds_region: Some(SmemRegion::View(dq_views.map_or(p_f32_s, |(_, ds_s, _)| ds_s))),
        dq_region: Some(SmemRegion::View(dq_views.map_or(p_f32_s, |(_, _, dq_s)| dq_s))),
        ..TiledAttentionHandles::default()
    };
    let v = b.finish_verified(
        TiledAttentionKind::HopperFa3D256Bwd { adds_dq },
        "hopper_fa3_d256_overlay",
        spec.target_sm,
        0,
        handles,
        members,
    );
    debug_assert_eq!(Some(v.smem_bytes), hopper_fa3_d256_smem(adds_dq, v.max_smem_bytes));
    v
}

/// Blackwell forward `Q`-SMEM coalesced `O+gate` epilogue overlay modeling ALL consumer panels
/// (`consumers ∈ {1, 2}`: `128Q` single-consumer AND `256Q` dual-consumer `256Q×128K D128`) and
/// both split (`3K+2V`) and combined (`kv_stage_stride`) KV rings.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_blackwell_fwd_overlay_program(
    target_sm: TargetSm,
    consumers: u32,
    head_cols: u32,
    value_dim: u32,
    block_kv: u32,
    hdr_bytes: u32,
    q_bytes: u32,
    split_kv_ring: bool,
    k_bytes: u32,
    v_bytes: u32,
    kv_stage_stride: u32,
    k_stages: u32,
    v_stages: u32,
    tmem_columns: u32,
) -> VerifiedAttentionProgram {
    let (d, dv, bkv) = (u64::from(head_cols), u64::from(value_dim), u64::from(block_kv));
    let q_panel_bytes = 128 * d * 2;
    let o_panel_bytes = 128 * (dv / 2) * 4;
    let k_tile_bytes = bkv * d * 2;
    let v_tile_bytes = bkv * dv * 2;
    let span = block_kv + value_dim;
    debug_assert!(u64::from(consumers) * q_panel_bytes <= u64::from(q_bytes));
    debug_assert!(o_panel_bytes <= q_panel_bytes);

    let threads = 128 * consumers + 64;
    let mut b = TiledScheduleBuilder::new(
        format!("fwd_qo_overlay_c{consumers}_d{head_cols}_dv{value_dim}"),
        LaunchVariant::Main,
        threads,
        1,
        1,
    );
    let (k_g, v_g) = (
        b.gmem(ScalarDType::Bf16, vec![bkv, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![bkv, dv], &["k", "dv"], false),
    );
    let hdr_s = b.smem(ScalarDType::U32, vec![u64::from(hdr_bytes) / 4], &["hdr"]);
    let (k_s, v_s) = (
        b.smem(ScalarDType::Bf16, vec![bkv, d], &["k", "d"]),
        b.smem(ScalarDType::Bf16, vec![bkv, dv], &["k", "dv"]),
    );
    let mut panels = Vec::with_capacity(consumers as usize);
    for _ in 0..consumers {
        let q_g = b.gmem(ScalarDType::Bf16, vec![128, d], &["q", "d"], false);
        let o_g = b.gmem(ScalarDType::F32, vec![128, dv / 2], &["q", "dv"], true);
        let q_s = b.smem(ScalarDType::Bf16, vec![128, d], &["q", "d"]);
        let o_s = b.smem(ScalarDType::F32, vec![128, dv / 2], &["q", "dv"]);
        let t_s = b.tmem(ScalarDType::F32, vec![128, bkv], &["q", "k"]);
        let t_p = b.tmem(ScalarDType::Bf16, vec![128, bkv], &["q", "k"]);
        let t_o = b.tmem(ScalarDType::F32, vec![128, dv], &["q", "dv"]);
        let r_sm = b.role(RoleKind::Consumer, 128, None);
        let [b_sf, b_pf, b_of, b_ep] = b.bars([
            (Scope::Cta, 1, false), (Scope::Cta, 1, false),
            (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        ]);
        panels.push((q_g, o_g, q_s, o_s, t_s, t_p, t_o, r_sm, b_sf, b_pf, b_of, b_ep));
    }
    let [r_ld, r_mma] = b.roles([
        (RoleKind::Producer, 32, None),
        (RoleKind::Consumer, 32, None),
    ]);
    let [b_q, b_kf, b_ke] = b.bars([
        (Scope::Cta, 1, false), (Scope::Cta, 1, true), (Scope::Cta, 1, false),
    ]);
    let (r_k, v_ring_info) = if split_kv_ring {
        let [b_vf, b_ve] = b.bars([(Scope::Cta, 1, true), (Scope::Cta, 1, false)]);
        let rk = b.ring(k_stages, u64::from(k_bytes), b_kf, b_ke, r_ld, r_mma);
        let rv = b.ring(v_stages, u64::from(v_bytes), b_vf, b_ve, r_ld, r_mma);
        (rk, Some((rv, b_vf, b_ve)))
    } else {
        (b.ring(k_stages, u64::from(kv_stage_stride), b_kf, b_ke, r_ld, r_mma), None)
    };
    let r_sm0 = panels[0].7;

    b.init_all_bars(r_sm0);
    b.tmem_alloc(r_sm0, tmem_columns);
    b.generic_store(hdr_s, r_sm0);
    b.proxy_fence(r_sm0);
    for &(q_g, _, q_s, ..) in &panels {
        b.tma_load(q_g, q_s, None, q_panel_bytes, r_ld);
    }
    b.bar_arrive(b_q, r_ld, Scope::Cta, 0);
    b.bar_wait(b_q, r_mma, Scope::Cta);
    b.loop_start(r_sm0, 2);
    if let Some((r_v, b_vf, b_ve)) = v_ring_info {
        b.ring_acquire(r_k, true, r_ld);
        b.bar_arrive(b_kf, r_ld, Scope::Cta, k_tile_bytes);
        b.tma_load(k_g, k_s, Some(r_k), k_tile_bytes, r_ld);
        b.ring_release(r_k, true, r_ld);
        b.ring_acquire(r_v, true, r_ld);
        b.bar_arrive(b_vf, r_ld, Scope::Cta, v_tile_bytes);
        b.tma_load(v_g, v_s, Some(r_v), v_tile_bytes, r_ld);
        b.ring_release(r_v, true, r_ld);
        b.bar_wait(b_kf, r_mma, Scope::Cta);
        b.ring_acquire(r_k, false, r_mma);
        for (ci, &(_, _, q_s, _, t_s, _, _, r_sm, b_sf, b_pf, _, _)) in panels.iter().enumerate() {
            let base = (ci as u32) * span;
            b.tmem_product(q_s, k_s, t_s, (128, block_kv, head_cols), r_mma, None, contig(base, block_kv), (false, true, false, true));
            b.tcgen_commit(b_sf, r_mma, Scope::Cta, 0);
            if ci + 1 == panels.len() {
                b.ring_release(r_k, false, r_mma);
                b.tcgen_commit(b_ke, r_mma, Scope::Cta, 0);
            }
            b.bar_wait(b_sf, r_sm, Scope::Cta);
            b.bar_arrive(b_pf, r_sm, Scope::Cta, 0);
            b.bar_wait(b_pf, r_mma, Scope::Cta);
        }
        b.bar_wait(b_vf, r_mma, Scope::Cta);
        b.ring_acquire(r_v, false, r_mma);
        for (ci, &(_, _, _, _, _, t_p, t_o, r_sm, _, _, b_of, _)) in panels.iter().enumerate() {
            let base = (ci as u32) * span;
            b.tmem_product(t_p, v_s, t_o, (128, value_dim, block_kv), r_mma, Some(contig(base, block_kv / 2)), contig(base + block_kv, value_dim), (false, false, false, true));
            b.tcgen_commit(b_of, r_mma, Scope::Cta, 0);
            if ci + 1 == panels.len() {
                b.ring_release(r_v, false, r_mma);
                b.tcgen_commit(b_ve, r_mma, Scope::Cta, 0);
            }
            b.bar_wait(b_of, r_sm, Scope::Cta);
        }
        b.bar_wait(b_ke, r_ld, Scope::Cta);
        b.bar_wait(b_ve, r_ld, Scope::Cta);
    } else {
        b.tma_ring_load_pair(
            r_k, b_kf, Scope::Cta, r_ld,
            (k_g, k_s, k_tile_bytes),
            (v_g, v_s, v_tile_bytes),
        );
        b.bar_wait(b_kf, r_mma, Scope::Cta);
        b.ring_acquire(r_k, false, r_mma);
        for (ci, &(_, _, q_s, _, t_s, _, _, r_sm, b_sf, b_pf, _, _)) in panels.iter().enumerate() {
            let base = (ci as u32) * span;
            b.tmem_product(q_s, k_s, t_s, (128, block_kv, head_cols), r_mma, None, contig(base, block_kv), (false, true, false, true));
            b.tcgen_commit(b_sf, r_mma, Scope::Cta, 0);
            b.bar_wait(b_sf, r_sm, Scope::Cta);
            b.bar_arrive(b_pf, r_sm, Scope::Cta, 0);
            b.bar_wait(b_pf, r_mma, Scope::Cta);
        }
        for (ci, &(_, _, _, _, _, t_p, t_o, r_sm, _, _, b_of, _)) in panels.iter().enumerate() {
            let base = (ci as u32) * span;
            b.tmem_product(t_p, v_s, t_o, (128, value_dim, block_kv), r_mma, Some(contig(base, block_kv / 2)), contig(base + block_kv, value_dim), (false, false, false, true));
            b.tcgen_commit(b_of, r_mma, Scope::Cta, 0);
            if ci + 1 == panels.len() {
                b.ring_release(r_k, false, r_mma);
                b.tcgen_commit(b_ke, r_mma, Scope::Cta, 0);
            }
            b.bar_wait(b_of, r_sm, Scope::Cta);
        }
        b.bar_wait(b_ke, r_ld, Scope::Cta);
    }
    b.loop_end(r_sm0);
    for &(_, o_g, _, o_s, _, _, _, r_sm, _, _, _, b_ep) in &panels {
        b.bar_arrive(b_ep, r_ld, Scope::Cta, 0);
        b.bar_wait(b_ep, r_sm, Scope::Cta);
        b.generic_store(o_s, r_sm);
        b.proxy_fence(r_sm);
        b.tma_load(o_s, o_g, None, o_panel_bytes, r_sm);
    }
    b.tmem_dealloc(r_sm0, tmem_columns);

    let q_off = u64::from(hdr_bytes);
    let k_off = q_off + u64::from(q_bytes);
    let mut members = vec![
        SmemSlabMember { region: SmemRegion::View(hdr_s), byte_offset: 0, extent: u64::from(hdr_bytes) },
    ];
    if let Some((r_v, _, _)) = v_ring_info {
        let v_off = k_off + u64::from(k_stages) * u64::from(k_bytes);
        members.push(SmemSlabMember { region: SmemRegion::Ring(r_k), byte_offset: k_off, extent: u64::from(k_stages) * u64::from(k_bytes) });
        members.push(SmemSlabMember { region: SmemRegion::Ring(r_v), byte_offset: v_off, extent: u64::from(v_stages) * u64::from(v_bytes) });
    } else {
        members.push(SmemSlabMember { region: SmemRegion::Ring(r_k), byte_offset: k_off, extent: u64::from(k_stages) * u64::from(kv_stage_stride) });
    }
    for (ci, &(_, _, q_s, o_s, ..)) in panels.iter().enumerate() {
        let p_off = q_off + (ci as u64) * q_panel_bytes;
        members.push(SmemSlabMember { region: SmemRegion::View(q_s), byte_offset: p_off, extent: q_panel_bytes });
        members.push(SmemSlabMember { region: SmemRegion::View(o_s), byte_offset: p_off, extent: o_panel_bytes });
    }
    let handles = TiledAttentionHandles {
        q_region: Some(SmemRegion::View(panels[0].2)),
        o_overlay_region: Some(SmemRegion::View(panels[0].3)),
        k_region: Some(SmemRegion::Ring(r_k)),
        v_region: v_ring_info.map(|(r_v, _, _)| SmemRegion::Ring(r_v)),
        ..TiledAttentionHandles::default()
    };
    b.finish_verified(
        TiledAttentionKind::BlackwellFwdOverlay,
        "fwd_q_o_overlay",
        target_sm,
        tmem_columns,
        handles,
        members,
    )
}
