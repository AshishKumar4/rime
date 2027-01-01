//! Declarative `TiledProgram` schedule builders for NVIDIA Blackwell & Hopper FlashAttention.
//!
//! Each builder constructs one typed [`rime_schedule::tile_graph::TiledProgram`] whose resolved
//! layout and [`TmaAttentionBoxes`] directly drive both `build_attention_formal_abi` and
//! `cute::schedule::lower_tiled_schedule`.

use std::collections::BTreeMap;

use rime_schedule::ir::{
    LaunchVariant, RoleId, RoleKind, ScalarDType, Scope, SwizzleMode,
};
use rime_schedule::physical_layout::{SmemRegion, SmemSlabMember, TmemColumnLayout, TmemSlicePlacement};
use rime_schedule::tile_graph::{AttentionCopyKind, AttentionStatsKind, LoopDomain, LoopWalkOrder};

use crate::codegen::attention::bwd::{
    self, GAPPED_HALF_K_128, KF_STATS_STAGE_BYTES, Pair64qTileSizes,
    blackwell_bwd_keys_first_for, blackwell_bwd_paired_keys64_for, blackwell_pair_64q_smem_for,
    blackwell_ws_dq_for, hopper_fa3_bwd_for, hopper_fa3_d256_smem_for, kf_loop_mode,
};
use crate::codegen::attention::{AttentionCodegenSpec, AttentionDirection};
use crate::codegen::cute::schedule::attention::{PlannedTiledSchedule, TiledScheduleBuilder};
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

/// Plans an executable [`PlannedTiledSchedule`] lowered directly through
/// `cute::schedule::lower_tiled_schedule`.
pub(super) fn plan_tiled_exec_program(
    spec: &AttentionCodegenSpec,
    family: NvidiaIsaFamily,
    facts: NvidiaTargetFacts,
    allocated_smem: u32,
) -> Option<PlannedTiledSchedule> {
    match (spec.direction, family) {
        (AttentionDirection::BackwardDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
            blackwell_ws_dq_for(spec, facts.max_smem_bytes)
                .map(|_| build_blackwell_ws_dq_tiled(spec, facts.max_smem_bytes))
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::BlackwellTcgen05Tmem) => {
            if blackwell_bwd_paired_keys64_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_blackwell_pk64_bwd_tiled(spec))
            } else if blackwell_pair_64q_smem_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_blackwell_pair_64q_bwd_tiled(spec, facts.max_smem_bytes))
            } else if blackwell_bwd_keys_first_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_blackwell_128x128_bwd_tiled(spec))
            } else {
                None
            }
        }
        (AttentionDirection::BackwardDkvDq, NvidiaIsaFamily::HopperWgmmaTma) => {
            if let Some(eff_stages) = hopper_fa3_bwd_for(spec, allocated_smem) {
                Some(build_hopper_fa3_bwd_tiled(spec, eff_stages))
            } else if hopper_fa3_d256_smem_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_hopper_fa3_d256_bwd_tiled(spec))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Blackwell 1-CTA 4-WG (`512t`, `144/144/144/80`) cuDNN-matched `128Q × 128K` backward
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
        b_s_full, b_p_full, b_dp_full, b_ds_tmem, b_ds_tmem_wg2,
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
        (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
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
            ping_pong_wgs: false,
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
    b.tmem_product((k_s, q_s, t_s), (128, 128, head_cols), r_mma, (None, contig(0, 128)), (false, true, false, true));
    b.tcgen_commit(b_s_full, r_mma, Scope::Cta, 0);
    b.bar_wait_cycled(b_do_full, r_mma, Scope::Cta, 0);
    b.ring_acquire_cycled(r_do, false, r_mma, 0);
    b.tmem_product((v_s, do_s, t_dp), (128, 128, head_cols), r_mma, (None, contig(128, 128)), (false, true, false, true));
    b.tcgen_commit(b_dp_full, r_mma, Scope::Cta, 0);

    // WG0+WG1 (Compute): split S^T -> P^T then dP^T -> dS^T (or joint pass when softcap)
    b.bar_wait(b_s_full, r_comp, Scope::Cta);
    b.bar_wait_cycled(b_lse_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_lse, false, r_comp, 0);
    if !spec.softcap {
        b.reduce_bwd_probs((t_s, t_p), (lse_s, lse_tail_s), true, Some(gapped_128(0)), r_comp);
        b.ring_release_cycled(r_lse, false, r_comp, 0);
        b.bar_arrive_cycled(b_lse_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_p_full, r_comp, Scope::Cta, 0);

        b.bar_wait(b_p_full, r_mma, Scope::Cta);
        b.tmem_product((t_p, do_s, t_dv), (128, head_cols, 128), r_mma, (Some(gapped_128(0)), contig(256, head_cols)), (false, false, true, true));
        b.ring_release_cycled(r_do, false, r_mma, 0);
        b.tcgen_commit(b_do_empty, r_mma, Scope::Cta, 0);

        b.bar_wait(b_dp_full, r_comp, Scope::Cta);
        b.bar_wait_cycled(b_d_full, r_comp, Scope::Cta, 0);
        b.ring_acquire_cycled(r_d, false, r_comp, 0);
        b.reduce_bwd_from_probs((t_dp, t_p, t_ds), d_s, true, Some(gapped_128(128)), r_comp);
        b.ring_release_cycled(r_d, false, r_comp, 0);
        b.bar_arrive_cycled(b_d_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_ds_tmem, r_comp, Scope::Cta, 0);
        b.bar_arrive(b_ds_tmem_wg2, r_comp, Scope::Cta, 0);
    } else {
        b.bar_wait(b_dp_full, r_comp, Scope::Cta);
        b.bar_wait_cycled(b_d_full, r_comp, Scope::Cta, 0);
        b.ring_acquire_cycled(r_d, false, r_comp, 0);
        b.reduce_bwd_joint((t_s, t_dp, t_p, t_ds), (lse_s, d_s, lse_tail_s), true, (Some(gapped_128(0)), Some(gapped_128(128))), r_comp);
        b.ring_release_cycled(r_lse, false, r_comp, 0);
        b.bar_arrive_cycled(b_lse_empty, r_comp, Scope::Cta, 0, 0);
        b.ring_release_cycled(r_d, false, r_comp, 0);
        b.bar_arrive_cycled(b_d_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_p_full, r_comp, Scope::Cta, 0);
        b.bar_arrive(b_ds_tmem, r_comp, Scope::Cta, 0);
        b.bar_arrive(b_ds_tmem_wg2, r_comp, Scope::Cta, 0);

        b.bar_wait(b_p_full, r_mma, Scope::Cta);
        b.tmem_product((t_p, do_s, t_dv), (128, head_cols, 128), r_mma, (Some(gapped_128(0)), contig(256, head_cols)), (false, false, true, true));
        b.ring_release_cycled(r_do, false, r_mma, 0);
        b.tcgen_commit(b_do_empty, r_mma, Scope::Cta, 0);
    }

    b.bar_wait(b_ds_tmem, r_mma, Scope::Cta);
    b.tmem_product((t_ds, q_s, t_dk), (128, head_cols, 128), r_mma, (Some(gapped_128(128)), contig(256 + head_cols, head_cols)), (false, false, true, true));
    b.ring_release_cycled(r_q, false, r_mma, 0);
    b.tcgen_commit(b_q_empty, r_mma, Scope::Cta, 0);

    // WG2 (dS/dQ Drainer): gapped TMEM dS^T -> B128 SMEM -> MMA dQ -> TMEM dQ -> B128 SMEM panels
    b.bar_wait(b_ds_tmem_wg2, r_wg2, Scope::Cta);
    b.attention_copy(t_ds, ds_s, ds_bytes, r_wg2, AttentionCopyKind::TmemGappedToSmemB128, Some(gapped_128(128)));
    b.proxy_fence(r_wg2);
    b.bar_arrive(b_ds_smem, r_wg2, Scope::Cta, 0);

    b.bar_wait(b_ds_smem, r_mma, Scope::Cta);
    b.tmem_product((ds_s, k_s, t_dq), (128, head_cols, 128), r_mma, (None, contig(128, head_cols)), (true, false, false, true));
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
    view_bindings.insert(dq_p0_g, BoundGmemView { param_name: "tmap_dq".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::DqPanel { row_offset: 0, col_offset: None }) });
    view_bindings.insert(dq_p1_g, BoundGmemView { param_name: "tmap_dq".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::DqPanel { row_offset: 64, col_offset: None }) });
    view_bindings.insert(dk_g, BoundGmemView { param_name: "ptr_dk".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dv_g, BoundGmemView { param_name: "ptr_dv".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(lse_g, BoundGmemView { param_name: "ptr_lse".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    view_bindings.insert(d_row_g, BoundGmemView { param_name: "ptr_d_row".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    if let Some(lt_g) = lse_tail_g {
        view_bindings.insert(lt_g, BoundGmemView { param_name: "ptr_lse_tail".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    }

    let overlay_off = 5 * tile_bytes;
    b.finish_tiled_schedule(
        ("bwd_128x128_layout", spec.target_sm, Some(1)),
        Some(aux_s),
        view_bindings,
        [Some(q_s), Some(k_s), Some(v_s), Some(do_s), Some(dq_p0_s)],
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

/// Blackwell 1-CTA 2-WG (`256t`, `dO`-in-TMEM `3K+2V`) warp-specialized `BackwardDq`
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
            ping_pong_wgs: false,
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
    b.tmem_product((q_s, k_s, t_s), (128, 64, head_cols), r_mma, (None, contig(s_base, 64)), (false, true, false, true));
    b.tcgen_commit(b_s_full, r_mma, Scope::Cta, 0);
    b.bar_wait_cycled(b_v_full, r_mma, Scope::Cta, 0);
    b.ring_acquire_cycled(r_v, false, r_mma, 0);
    b.tmem_product((t_do, v_s, t_dp), (128, 64, head_cols), r_mma, (Some(contig(head_cols, head_cols / 2)), contig(s_base + 64, 64)), (false, true, false, true));
    b.ring_release_cycled(r_v, false, r_mma, 0);
    b.tcgen_commit(b_v_empty, r_mma, Scope::Cta, 0);
    b.tcgen_commit(b_dp_full, r_mma, Scope::Cta, 0);

    b.bar_wait(b_s_full, r_wg0, Scope::Cta);
    b.bar_wait(b_dp_full, r_wg0, Scope::Cta);
    b.reduce_bwd_ds_only((t_s, t_dp), (lse_g, d_row_g, lse_tail_g), t_ds, Some(contig(s_base, 32)), r_wg0);
    b.bar_arrive(b_ds_full, r_wg0, Scope::Cta, 0);

    b.bar_wait(b_ds_full, r_mma, Scope::Cta);
    b.tmem_product((t_ds, k_s, t_dq), (128, head_cols, 64), r_mma, (Some(contig(s_base, 32)), contig(0, head_cols)), (false, false, true, true));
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
        ("bwd_ws_dq_overlay", spec.target_sm, minnctapersm),
        Some(aux_s),
        view_bindings,
        [Some(q_s), Some(k_s), Some(v_s), Some(do_s), None],
        vec![
            SmemSlabMember { region: SmemRegion::Ring(r_q_held), byte_offset: 0, extent: q_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_do_held), byte_offset: overlay_off, extent: q_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_k), byte_offset: overlay_off, extent: 3 * k_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_v), byte_offset: v_slots_off, extent: 2 * k_bytes },
            SmemSlabMember { region: SmemRegion::View(dq_ep_s), byte_offset: overlay_off, extent: dq_ep_bytes },
        ],
    )
}

/// Blackwell 2-CTA (`cta_group::2`, `grid=[2,1,1]`, `cluster=[2,1,1]`, Layout B `M=64`/CTA)
/// 5-MMA single-pass `128K × 64Q`-turn backward (`D, Dv ∈ {128, 256}`, `384t`, `232/96/40`),
/// lowered directly through `cute::schedule::lower_tiled_schedule`.
/// Derives `tmap_q`/`tmap_do` `box_rows = 32` directly from typed `Q_row[32, D]` / `dO_row[32, Dv]`.
pub(crate) fn build_blackwell_pair_64q_bwd_tiled(
    spec: &AttentionCodegenSpec,
    max_smem_bytes: u32,
) -> PlannedTiledSchedule {
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let sz = Pair64qTileSizes::try_of(head_cols, value_cols, max_smem_bytes)
        .expect("legalized pair 64Q SMEM fits");
    let (d, dv, hd, hdv) = (
        u64::from(head_cols), u64::from(value_cols), u64::from(sz.half_d), u64::from(sz.half_dv),
    );
    let stats_bytes = u64::from(KF_STATS_STAGE_BYTES);
    let aux_bytes = u64::from(
        crate::codegen::cute::schedule::attention::ops::AttentionAuxSmem::required_bytes(spec, 384),
    );

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), LaunchVariant::Backward, 384, 2, 2);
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
    let (q_row0_g, do_row0_g, q_row1_g, do_row1_g) = (
        b.gmem(ScalarDType::Bf16, vec![32, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![32, dv], &["q", "dv"], false),
        b.gmem(ScalarDType::Bf16, vec![32, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![32, dv], &["q", "dv"], false),
    );
    let (q_col0_g, do_col0_g, q_col1_g, do_col1_g) = (
        b.gmem(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], false),
        b.gmem(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], false),
        b.gmem(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], false),
        b.gmem(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], false),
    );
    let stats_g = b.gmem(ScalarDType::F32, vec![stats_bytes / 4], &["st"], false);

    let (k_s, k_dq_s, v_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![128, hd], &["k", "hd"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, dv], &["k", "dv"], SwizzleMode::B128),
    );
    let (q_row0_s, do_row0_s, q_row1_s, do_row1_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![32, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![32, dv], &["q", "dv"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![32, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![32, dv], &["q", "dv"], SwizzleMode::B128),
    );
    let (q_col0_s, do_col0_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], SwizzleMode::B128),
    );
    let col1_views = (sz.col_stages == 2).then(|| {
        (
            b.smem_swizzled(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], SwizzleMode::B128),
            b.smem_swizzled(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], SwizzleMode::B128),
        )
    });
    let (p_t0_s, ds_t0_s, p_t1_s, ds_t1_s, ds_dq_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![128, 64], &["k", "q"], SwizzleMode::B128),
    );
    let (st0_s, st1_s) = (
        b.smem(ScalarDType::F32, vec![stats_bytes / 4], &["st"]),
        b.smem(ScalarDType::F32, vec![stats_bytes / 4], &["st"]),
    );
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);

    let (t_dk, t_dv, t_s0, t_dp0, t_s1, t_dp1, t_dq) = (
        b.tmem(ScalarDType::F32, vec![64, d], &["k", "d"]),
        b.tmem(ScalarDType::F32, vec![64, dv], &["k", "dv"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, d], &["q", "d"]),
    );

    let [r_comp, r_dq, r_ld_row, r_mma, r_ld_col, r_st] = b.roles([
        (RoleKind::Consumer, 128, Some(232)),
        (RoleKind::Consumer, 128, Some(96)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Consumer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
    ]);
    let [
        b_kv_full, b_kv_empty,
        b_qr0_full, b_qr0_empty, b_qr1_full, b_qr1_empty,
        b_doc0_full, b_dv0_done, b_qc0_full, b_dk0_done,
        b_st0_full, b_st0_empty, b_st1_full, b_st1_empty,
        b_s0_full, b_s1_full, b_p0_full, b_p0_empty, b_p1_full, b_p1_empty,
        b_dq_full, b_dq_empty, b_ds_dq_empty, b_dk_done,
    ] = b.bars([
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
    ]);
    let col1_bars = (sz.col_stages == 2).then(|| {
        b.bars([
            (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
            (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        ])
    });

    let kv_total_bytes = u64::from(sz.k_s_bytes) + u64::from(sz.k_dq_bytes) + u64::from(sz.v_bytes);
    let r_kv_held = b.ring(1, kv_total_bytes, b_kv_full, b_kv_empty, r_ld_row, r_mma);
    let r_qr0 = b.ring(1, u64::from(sz.row_stage_bytes), b_qr0_full, b_qr0_empty, r_ld_row, r_mma);
    let r_qr1 = b.ring(1, u64::from(sz.row_stage_bytes), b_qr1_full, b_qr1_empty, r_ld_row, r_mma);
    let r_doc0 = b.ring(1, u64::from(sz.do_col_bytes), b_doc0_full, b_dv0_done, r_ld_col, r_mma);
    let r_qc0 = b.ring(1, u64::from(sz.q_col_bytes), b_qc0_full, b_dk0_done, r_ld_col, r_mma);
    let col1_rings = col1_bars.map(|[b_doc1_f, b_dv1_d, b_qc1_f, b_dk1_d]| {
        (
            b.ring(1, u64::from(sz.do_col_bytes), b_doc1_f, b_dv1_d, r_ld_col, r_mma),
            b.ring(1, u64::from(sz.q_col_bytes), b_qc1_f, b_dk1_d, r_ld_col, r_mma),
            b_doc1_f, b_dv1_d, b_qc1_f, b_dk1_d,
        )
    });
    let r_st0 = b.ring(1, stats_bytes, b_st0_full, b_st0_empty, r_st, r_comp);
    let r_st1 = b.ring(1, stats_bytes, b_st1_full, b_st1_empty, r_st, r_comp);

    let dv_off = sz.half_d;
    let s0_off = sz.half_d + sz.half_dv;
    let s1_off = s0_off + 64;
    let dq_off = s0_off + 128;

    // 1. Prologue: barriers + 512-col 2-CTA TMEM allocation.
    b.init_all_bars(r_comp);
    b.tmem_alloc(r_comp, 512);

    // 2. Stationary K_s, K_dq, V paired TMA loads held across all 128Q tiles.
    b.ring_acquire(r_kv_held, true, r_ld_row);
    b.bar_arrive(b_kv_full, r_ld_row, Scope::Cluster, kv_total_bytes);
    b.tma_transfer_load(k_g, k_s, r_kv_held, u64::from(sz.k_s_bytes), r_ld_row, None);
    b.tma_transfer_load(k_dq_g, k_dq_s, r_kv_held, u64::from(sz.k_dq_bytes), r_ld_row, None);
    b.tma_transfer_load(v_g, v_s, r_kv_held, u64::from(sz.v_bytes), r_ld_row, None);
    b.ring_release(r_kv_held, true, r_ld_row);
    b.bar_wait(b_kv_full, r_mma, Scope::Cluster);
    b.ring_acquire(r_kv_held, false, r_mma);

    // 3. Dynamic 128Q-tile loop (Turn 0 = q+0, Turn 1 = q+64, 5 paired MMAs + WG1 dQ drain).
    b.loop_start_domain(
        r_comp,
        2,
        LoopDomain {
            walk_order: dom_walk_order(spec),
            tile_step: 128,
            runtime_bounded: true,
            sparse_bits: false,
            ping_pong_wgs: false,
        },
    );
    // Warp 8: Turn 0 & Turn 1 Q_row/dO_row paired TMA loads.
    b.ring_acquire_cycled(r_qr0, true, r_ld_row, 0);
    b.bar_arrive_cycled(b_qr0_full, r_ld_row, Scope::Cluster, u64::from(sz.row_stage_bytes), 0);
    b.tma_transfer_load(q_row0_g, q_row0_s, r_qr0, u64::from(sz.q_row_bytes), r_ld_row, Some(0));
    b.tma_transfer_load(do_row0_g, do_row0_s, r_qr0, u64::from(sz.do_row_bytes), r_ld_row, Some(0));
    b.ring_release_cycled(r_qr0, true, r_ld_row, 0);
    b.ring_acquire_cycled(r_qr1, true, r_ld_row, 0);
    b.bar_arrive_cycled(b_qr1_full, r_ld_row, Scope::Cluster, u64::from(sz.row_stage_bytes), 0);
    b.tma_transfer_load(q_row1_g, q_row1_s, r_qr1, u64::from(sz.q_row_bytes), r_ld_row, Some(0));
    b.tma_transfer_load(do_row1_g, do_row1_s, r_qr1, u64::from(sz.do_row_bytes), r_ld_row, Some(0));
    b.ring_release_cycled(r_qr1, true, r_ld_row, 0);

    // Warp 11: Turn 0 & Turn 1 64-row stats staging.
    b.ring_acquire_cycled(r_st0, true, r_st, 0);
    b.bar_arrive_cycled(b_st0_full, r_st, Scope::Cta, 0, 0);
    b.attention_copy_ring(stats_g, st0_s, r_st0, stats_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Paired64 { q_row_offset: 0 } });
    b.ring_release_cycled(r_st0, true, r_st, 0);
    b.ring_acquire_cycled(r_st1, true, r_st, 0);
    b.bar_arrive_cycled(b_st1_full, r_st, Scope::Cta, 0, 0);
    b.attention_copy_ring(stats_g, st1_s, r_st1, stats_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Paired64 { q_row_offset: 64 } });
    b.ring_release_cycled(r_st1, true, r_st, 0);

    // Warp 9: Turn 0 S^T/dP^T -> immediately lookahead Turn 1 S^T/dP^T before waiting Turn 0 P!
    b.bar_wait_cycled(b_qr0_full, r_mma, Scope::Cluster, 0);
    b.ring_acquire_cycled(r_qr0, false, r_mma, 0);
    b.tmem_product((k_s, q_row0_s, t_s0), (64, 64, head_cols), r_mma, (None, contig(s0_off, 32)), (false, true, false, true));
    b.tmem_product((v_s, do_row0_s, t_dp0), (64, 64, value_cols), r_mma, (None, contig(s0_off + 32, 32)), (false, true, false, true));
    b.ring_release_cycled(r_qr0, false, r_mma, 0);
    b.tcgen_commit(b_qr0_empty, r_mma, Scope::Cluster, 0);
    b.tcgen_commit(b_s0_full, r_mma, Scope::Cluster, 0);

    b.bar_wait_cycled(b_qr1_full, r_mma, Scope::Cluster, 0);
    b.ring_acquire_cycled(r_qr1, false, r_mma, 0);
    b.tmem_product((k_s, q_row1_s, t_s1), (64, 64, head_cols), r_mma, (None, contig(s1_off, 32)), (false, true, false, true));
    b.tmem_product((v_s, do_row1_s, t_dp1), (64, 64, value_cols), r_mma, (None, contig(s1_off + 32, 32)), (false, true, false, true));
    b.ring_release_cycled(r_qr1, false, r_mma, 0);
    b.tcgen_commit(b_qr1_empty, r_mma, Scope::Cluster, 0);
    b.tcgen_commit(b_s1_full, r_mma, Scope::Cluster, 0);

    // WG0 Turn 0: S0/dP0 -> P0, dS0, peer ds_dq -> restricted cluster arrival on b_p0_full.
    b.bar_wait_cycled(b_st0_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_st0, false, r_comp, 0);
    b.bar_wait(b_s0_full, r_comp, Scope::Cluster);
    b.reduce_bwd_joint_smem((t_s0, t_dp0, p_t0_s, ds_t0_s), (st0_s, Some(ds_dq_s)), 0, r_comp);
    b.bar_arrive(b_p0_full, r_comp, Scope::Cluster, 0);
    b.ring_release_cycled(r_st0, false, r_comp, 0);
    b.bar_arrive_cycled(b_st0_empty, r_comp, Scope::Cta, 0, 0);

    if let (Some((q_col1_s, do_col1_s)), Some((r_doc1, r_qc1, b_doc1_f, b_dv1_d, b_qc1_f, b_dk1_d))) =
        (col1_views, col1_rings)
    {
        // col_stages == 2 (`D = 128`): independent Turn 0 & Turn 1 Q_col/dO_col rings + disjoint P/dS slabs.
        b.ring_acquire_cycled(r_doc0, true, r_ld_col, 0);
        b.bar_arrive_cycled(b_doc0_full, r_ld_col, Scope::Cluster, u64::from(sz.do_col_bytes), 0);
        b.tma_transfer_load(do_col0_g, do_col0_s, r_doc0, u64::from(sz.do_col_bytes), r_ld_col, Some(0));
        b.ring_release_cycled(r_doc0, true, r_ld_col, 0);
        b.ring_acquire_cycled(r_qc0, true, r_ld_col, 0);
        b.bar_arrive_cycled(b_qc0_full, r_ld_col, Scope::Cluster, u64::from(sz.q_col_bytes), 0);
        b.tma_transfer_load(q_col0_g, q_col0_s, r_qc0, u64::from(sz.q_col_bytes), r_ld_col, Some(0));
        b.ring_release_cycled(r_qc0, true, r_ld_col, 0);

        b.ring_acquire_cycled(r_doc1, true, r_ld_col, 0);
        b.bar_arrive_cycled(b_doc1_f, r_ld_col, Scope::Cluster, u64::from(sz.do_col_bytes), 0);
        b.tma_transfer_load(do_col1_g, do_col1_s, r_doc1, u64::from(sz.do_col_bytes), r_ld_col, Some(0));
        b.ring_release_cycled(r_doc1, true, r_ld_col, 0);
        b.ring_acquire_cycled(r_qc1, true, r_ld_col, 0);
        b.bar_arrive_cycled(b_qc1_f, r_ld_col, Scope::Cluster, u64::from(sz.q_col_bytes), 0);
        b.tma_transfer_load(q_col1_g, q_col1_s, r_qc1, u64::from(sz.q_col_bytes), r_ld_col, Some(0));
        b.ring_release_cycled(r_qc1, true, r_ld_col, 0);

        // Warp 9 Turn 0 dV0/dK0 (runs in parallel with WG0 Turn 1!).
        b.bar_wait(b_p0_full, r_mma, Scope::Cluster);
        b.bar_wait_cycled(b_doc0_full, r_mma, Scope::Cluster, 0);
        b.ring_acquire_cycled(r_doc0, false, r_mma, 0);
        b.tmem_product((p_t0_s, do_col0_s, t_dv), (64, value_cols, 64), r_mma, (None, contig(dv_off, sz.half_dv)), (false, false, true, true));
        b.ring_release_cycled(r_doc0, false, r_mma, 0);
        b.tcgen_commit(b_dv0_done, r_mma, Scope::Cluster, 0);
        b.bar_wait_cycled(b_qc0_full, r_mma, Scope::Cluster, 0);
        b.ring_acquire_cycled(r_qc0, false, r_mma, 0);
        b.tmem_product((ds_t0_s, q_col0_s, t_dk), (64, head_cols, 64), r_mma, (None, contig(0, sz.half_d)), (false, false, true, true));
        b.ring_release_cycled(r_qc0, false, r_mma, 0);
        b.tcgen_commit(b_dk0_done, r_mma, Scope::Cluster, 0);
        b.tcgen_commit(b_p0_empty, r_mma, Scope::Cluster, 0);

        // WG0 Turn 1: S1/dP1 -> P1, dS1, peer ds_dq -> cluster proxy fence -> b_p1_full.
        b.bar_wait_cycled(b_st1_full, r_comp, Scope::Cta, 0);
        b.ring_acquire_cycled(r_st1, false, r_comp, 0);
        b.bar_wait(b_s1_full, r_comp, Scope::Cluster);
        b.reduce_bwd_joint_smem((t_s1, t_dp1, p_t1_s, ds_t1_s), (st1_s, Some(ds_dq_s)), 1, r_comp);
        b.proxy_fence_scope(r_comp, Scope::Cluster);
        b.bar_arrive(b_p1_full, r_comp, Scope::Cluster, 0);
        b.ring_release_cycled(r_st1, false, r_comp, 0);
        b.bar_arrive_cycled(b_st1_empty, r_comp, Scope::Cta, 0, 0);

        // Warp 9 Turn 1 dV1/dK1.
        b.bar_wait(b_p1_full, r_mma, Scope::Cluster);
        b.bar_wait_cycled(b_doc1_f, r_mma, Scope::Cluster, 0);
        b.ring_acquire_cycled(r_doc1, false, r_mma, 0);
        b.tmem_product((p_t1_s, do_col1_s, t_dv), (64, value_cols, 64), r_mma, (None, contig(dv_off, sz.half_dv)), (false, false, true, true));
        b.ring_release_cycled(r_doc1, false, r_mma, 0);
        b.tcgen_commit(b_dv1_d, r_mma, Scope::Cluster, 0);
        b.bar_wait_cycled(b_qc1_f, r_mma, Scope::Cluster, 0);
        b.ring_acquire_cycled(r_qc1, false, r_mma, 0);
        b.tmem_product((ds_t1_s, q_col1_s, t_dk), (64, head_cols, 64), r_mma, (None, contig(0, sz.half_d)), (false, false, true, true));
        b.ring_release_cycled(r_qc1, false, r_mma, 0);
        b.tcgen_commit(b_dk1_d, r_mma, Scope::Cluster, 0);
        b.tcgen_commit(b_p1_empty, r_mma, Scope::Cluster, 0);

        b.bar_wait_reuse(b_p0_empty, r_comp, Scope::Cluster, 0, p_t0_s);
        b.bar_wait_reuse(b_p1_empty, r_comp, Scope::Cluster, 0, p_t1_s);
        b.bar_wait_cycled(b_dv0_done, r_ld_col, Scope::Cluster, 0);
        b.bar_wait_cycled(b_dk0_done, r_ld_col, Scope::Cluster, 0);
        b.bar_wait_cycled(b_dv1_d, r_ld_col, Scope::Cluster, 0);
        b.bar_wait_cycled(b_dk1_d, r_ld_col, Scope::Cluster, 0);
    } else {
        // col_stages == 1 (`D = 256`): 1-stage `r_doc0`/`r_qc0` (phase 0 Turn 0, phase 1 Turn 1) +
        // overlaid 16 KiB `p_t`/`ds_t` slab formally verified by `physical_layout.rs`.
        b.ring_acquire_phase(r_doc0, 0, true, r_ld_col);
        b.bar_arrive(b_doc0_full, r_ld_col, Scope::Cluster, u64::from(sz.do_col_bytes));
        b.tma_transfer_load(do_col0_g, do_col0_s, r_doc0, u64::from(sz.do_col_bytes), r_ld_col, None);
        b.ring_release(r_doc0, true, r_ld_col);
        b.ring_acquire_phase(r_qc0, 0, true, r_ld_col);
        b.bar_arrive(b_qc0_full, r_ld_col, Scope::Cluster, u64::from(sz.q_col_bytes));
        b.tma_transfer_load(q_col0_g, q_col0_s, r_qc0, u64::from(sz.q_col_bytes), r_ld_col, None);
        b.ring_release(r_qc0, true, r_ld_col);

        b.bar_wait(b_p0_full, r_mma, Scope::Cluster);
        b.bar_wait_phase(b_doc0_full, r_mma, Scope::Cluster, 0);
        b.ring_acquire_phase(r_doc0, 0, false, r_mma);
        b.tmem_product((p_t0_s, do_col0_s, t_dv), (64, value_cols, 64), r_mma, (None, contig(dv_off, sz.half_dv)), (false, false, true, true));
        b.ring_release(r_doc0, false, r_mma);
        b.tcgen_commit(b_dv0_done, r_mma, Scope::Cluster, 0);
        b.bar_wait_phase(b_qc0_full, r_mma, Scope::Cluster, 0);
        b.ring_acquire_phase(r_qc0, 0, false, r_mma);
        b.tmem_product((ds_t0_s, q_col0_s, t_dk), (64, head_cols, 64), r_mma, (None, contig(0, sz.half_d)), (false, false, true, true));
        b.ring_release(r_qc0, false, r_mma);
        b.tcgen_commit(b_dk0_done, r_mma, Scope::Cluster, 0);
        b.tcgen_commit(b_p0_empty, r_mma, Scope::Cluster, 0);

        b.bar_wait_phase(b_dv0_done, r_ld_col, Scope::Cluster, 0);
        b.ring_acquire_phase(r_doc0, 1, true, r_ld_col);
        b.bar_arrive(b_doc0_full, r_ld_col, Scope::Cluster, u64::from(sz.do_col_bytes));
        b.tma_transfer_load(do_col1_g, do_col0_s, r_doc0, u64::from(sz.do_col_bytes), r_ld_col, None);
        b.ring_release(r_doc0, true, r_ld_col);
        b.bar_wait_phase(b_dk0_done, r_ld_col, Scope::Cluster, 0);
        b.ring_acquire_phase(r_qc0, 1, true, r_ld_col);
        b.bar_arrive(b_qc0_full, r_ld_col, Scope::Cluster, u64::from(sz.q_col_bytes));
        b.tma_transfer_load(q_col1_g, q_col0_s, r_qc0, u64::from(sz.q_col_bytes), r_ld_col, None);
        b.ring_release(r_qc0, true, r_ld_col);

        b.bar_wait_cycled(b_st1_full, r_comp, Scope::Cta, 0);
        b.ring_acquire_cycled(r_st1, false, r_comp, 0);
        b.bar_wait(b_s1_full, r_comp, Scope::Cluster);
        b.bar_wait(b_p0_empty, r_comp, Scope::Cluster);
        b.proxy_fence(r_comp);
        b.reduce_bwd_joint_smem((t_s1, t_dp1, p_t1_s, ds_t1_s), (st1_s, Some(ds_dq_s)), 1, r_comp);
        b.proxy_fence_scope(r_comp, Scope::Cluster);
        b.bar_arrive(b_p1_full, r_comp, Scope::Cluster, 0);
        b.ring_release_cycled(r_st1, false, r_comp, 0);
        b.bar_arrive_cycled(b_st1_empty, r_comp, Scope::Cta, 0, 0);

        b.bar_wait(b_p1_full, r_mma, Scope::Cluster);
        b.bar_wait_phase(b_doc0_full, r_mma, Scope::Cluster, 1);
        b.ring_acquire_phase(r_doc0, 1, false, r_mma);
        b.tmem_product((p_t1_s, do_col0_s, t_dv), (64, value_cols, 64), r_mma, (None, contig(dv_off, sz.half_dv)), (false, false, true, true));
        b.ring_release(r_doc0, false, r_mma);
        b.tcgen_commit(b_dv0_done, r_mma, Scope::Cluster, 0);
        b.bar_wait_phase(b_qc0_full, r_mma, Scope::Cluster, 1);
        b.ring_acquire_phase(r_qc0, 1, false, r_mma);
        b.tmem_product((ds_t1_s, q_col0_s, t_dk), (64, head_cols, 64), r_mma, (None, contig(0, sz.half_d)), (false, false, true, true));
        b.ring_release(r_qc0, false, r_mma);
        b.tcgen_commit(b_dk0_done, r_mma, Scope::Cluster, 0);
        b.tcgen_commit(b_p1_empty, r_mma, Scope::Cluster, 0);

        b.bar_wait_reuse(b_p1_empty, r_comp, Scope::Cluster, 0, p_t0_s);
        b.bar_wait_phase(b_dv0_done, r_ld_col, Scope::Cluster, 1);
        b.bar_wait_phase(b_dk0_done, r_ld_col, Scope::Cluster, 1);
    }

    // 1×128Q paired dQ MMA -> WG1 TMEM drain -> restricted cluster arrival on b_dq_empty.
    b.tmem_product((ds_dq_s, k_dq_s, t_dq), (64, head_cols, 128), r_mma, (None, contig(dq_off, sz.half_d)), (true, false, false, true));
    b.tcgen_commit(b_dq_full, r_mma, Scope::Cluster, 0);
    b.tcgen_commit(b_ds_dq_empty, r_mma, Scope::Cluster, 0);
    b.bar_wait(b_dq_full, r_dq, Scope::Cluster);
    b.attention_copy(t_dq, dq_g, 64 * d * 4, r_dq, AttentionCopyKind::TmemPairToGmemDq, Some(contig(dq_off, sz.half_d)));
    b.bar_arrive(b_dq_empty, r_dq, Scope::Cluster, 0);

    b.bar_wait_reuse(b_dq_empty, r_mma, Scope::Cluster, 0, t_dq);
    b.bar_wait_reuse(b_ds_dq_empty, r_comp, Scope::Cluster, 0, ds_dq_s);
    b.bar_wait_cycled(b_qr0_empty, r_ld_row, Scope::Cluster, 0);
    b.bar_wait_cycled(b_qr1_empty, r_ld_row, Scope::Cluster, 0);
    b.bar_wait_cycled(b_st0_empty, r_st, Scope::Cta, 0);
    b.bar_wait_cycled(b_st1_empty, r_st, Scope::Cta, 0);
    b.loop_end(r_comp);

    // 4. Post-loop completion + WG0 stationary dK/dV drain + 2-CTA TMEM dealloc.
    b.ring_release(r_kv_held, false, r_mma);
    b.tcgen_commit(b_dk_done, r_mma, Scope::Cluster, 0);
    b.bar_wait(b_dk_done, r_comp, Scope::Cluster);
    b.attention_copy(t_dk, dk_g, 64 * d * 4, r_comp, AttentionCopyKind::TmemToGmemDkv { is_v: false }, Some(contig(0, sz.half_d)));
    b.attention_copy(t_dv, dv_g, 64 * dv * 4, r_comp, AttentionCopyKind::TmemToGmemDkv { is_v: true }, Some(contig(dv_off, sz.half_dv)));
    b.cluster_peer_release(r_comp);
    b.tmem_dealloc(r_comp, 512);

    let mut view_bindings = BTreeMap::new();
    view_bindings.insert(k_g, BoundGmemView { param_name: "tmap_k".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairKeyLocal) });
    view_bindings.insert(k_dq_g, BoundGmemView { param_name: "tmap_k".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairKeyDqCol) });
    view_bindings.insert(v_g, BoundGmemView { param_name: "tmap_v".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairKeyLocal) });
    view_bindings.insert(q_row0_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryRow { row_offset: 0 }) });
    view_bindings.insert(do_row0_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryRow { row_offset: 0 }) });
    view_bindings.insert(q_row1_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryRow { row_offset: 64 }) });
    view_bindings.insert(do_row1_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryRow { row_offset: 64 }) });
    view_bindings.insert(q_col0_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryCol { row_offset: 0 }) });
    view_bindings.insert(do_col0_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryCol { row_offset: 0 }) });
    view_bindings.insert(q_col1_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryCol { row_offset: 64 }) });
    view_bindings.insert(do_col1_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryCol { row_offset: 64 }) });
    view_bindings.insert(dk_g, BoundGmemView { param_name: "ptr_dk".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dv_g, BoundGmemView { param_name: "ptr_dv".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dq_g, BoundGmemView { param_name: "ptr_dq".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(stats_g, BoundGmemView { param_name: "ptr_lse".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });

    let qr0_off = kv_total_bytes;
    let qr1_off = qr0_off + u64::from(sz.row_stage_bytes);
    let col_off = qr1_off + u64::from(sz.row_stage_bytes);
    let mut members = vec![
        SmemSlabMember { region: SmemRegion::Ring(r_kv_held), byte_offset: 0, extent: kv_total_bytes },
        SmemSlabMember { region: SmemRegion::Ring(r_qr0), byte_offset: qr0_off, extent: u64::from(sz.row_stage_bytes) },
        SmemSlabMember { region: SmemRegion::Ring(r_qr1), byte_offset: qr1_off, extent: u64::from(sz.row_stage_bytes) },
        SmemSlabMember { region: SmemRegion::Ring(r_qc0), byte_offset: col_off, extent: u64::from(sz.q_col_bytes) },
        SmemSlabMember { region: SmemRegion::Ring(r_doc0), byte_offset: col_off + u64::from(sz.q_col_bytes), extent: u64::from(sz.do_col_bytes) },
    ];
    let p_t_off = if let Some((r_doc1, r_qc1, ..)) = col1_rings {
        let c1 = col_off + u64::from(sz.col_stage_bytes);
        members.push(SmemSlabMember { region: SmemRegion::Ring(r_qc1), byte_offset: c1, extent: u64::from(sz.q_col_bytes) });
        members.push(SmemSlabMember { region: SmemRegion::Ring(r_doc1), byte_offset: c1 + u64::from(sz.q_col_bytes), extent: u64::from(sz.do_col_bytes) });
        c1 + u64::from(sz.col_stage_bytes)
    } else {
        col_off + u64::from(sz.col_stage_bytes)
    };
    let ds_dq_off = if sz.col_stages == 2 {
        members.extend([
            SmemSlabMember { region: SmemRegion::View(p_t0_s), byte_offset: p_t_off, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(ds_t0_s), byte_offset: p_t_off + 8_192, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(p_t1_s), byte_offset: p_t_off + 16_384, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(ds_t1_s), byte_offset: p_t_off + 24_576, extent: 8_192 },
        ]);
        p_t_off + 32_768
    } else {
        members.extend([
            SmemSlabMember { region: SmemRegion::View(p_t0_s), byte_offset: p_t_off, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(ds_t0_s), byte_offset: p_t_off + 8_192, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(p_t1_s), byte_offset: p_t_off, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(ds_t1_s), byte_offset: p_t_off + 8_192, extent: 8_192 },
        ]);
        p_t_off + 16_384
    };
    members.push(SmemSlabMember { region: SmemRegion::View(ds_dq_s), byte_offset: ds_dq_off, extent: 16_384 });

    b.finish_tiled_schedule(
        ("bwd_pair_64q_layout", spec.target_sm, Some(1)),
        Some(aux_s),
        view_bindings,
        [Some(q_row0_s), Some(k_s), Some(v_s), Some(do_row0_s), None],
        members,
    )
}

/// Blackwell 2-CTA (`cta_group::2`, `grid=[2,1,1]`, `cluster=[2,1,1]`, Layout B `M=64`/CTA)
/// two-pass `dK+dV` `Tcgen05PairedKeys64` (`D, Dv ∈ {128, 256}`, `384t`, `232/232/40`),
/// lowered directly through `cute::schedule::lower_tiled_schedule`.
pub(crate) fn build_blackwell_pk64_bwd_tiled(spec: &AttentionCodegenSpec) -> PlannedTiledSchedule {
    let pk_sparse_bits = spec.pk64_sparse_bits();
    let tile_tokens = spec.tile_tokens();
    let (head_cols, value_cols, pk_stages) = (spec.head_cols(), spec.value_cols(), spec.stages);
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let (d, dv, hd, hdv) = (
        u64::from(head_cols), u64::from(value_cols), u64::from(half_d), u64::from(half_dv),
    );
    let k_bytes = u64::from(align_up(64 * head_cols * 2, 1024));
    let v_bytes = u64::from(align_up(64 * value_cols * 2, 1024));
    let q_row_bytes = u64::from(align_up(32 * head_cols * 2, 1024));
    let do_row_bytes = u64::from(align_up(32 * value_cols * 2, 1024));
    let half_stage_bytes = q_row_bytes + do_row_bytes;
    let stats_bytes = u64::from(KF_STATS_STAGE_BYTES);
    let aux_bytes = u64::from(if pk_sparse_bits {
        crate::codegen::cute::schedule::attention::ops::Pk64SparseAux::required_bytes(
            384, pk_stages, tile_tokens,
        )
    } else {
        crate::codegen::cute::schedule::attention::ops::AttentionAuxSmem::required_bytes(spec, 384)
    });
    let dv_off = half_d;
    let s0_off = half_d + half_dv;
    let tmem_cols = (s0_off + 128).next_power_of_two().max(256);

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), LaunchVariant::Backward, 384, 2, 2);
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
    let stats_g = b.gmem(ScalarDType::F32, vec![stats_bytes / 4], &["st"], false);

    let (k_s, v_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, dv], &["k", "dv"], SwizzleMode::B128),
    );
    let (q_row_s, do_row_s, q_col_s, do_col_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![32, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![32, dv], &["q", "dv"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], SwizzleMode::B128),
    );
    let (p_t_s, ds_t_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
    );
    let st_s = b.smem(ScalarDType::F32, vec![stats_bytes / 4], &["st"]);
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);

    let (t_dk, t_dv, t_s0, t_dp0) = (
        b.tmem(ScalarDType::F32, vec![64, d], &["k", "d"]),
        b.tmem(ScalarDType::F32, vec![64, dv], &["k", "dv"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.tmem(ScalarDType::F32, vec![64, 64], &["k", "q"]),
    );

    let [r_comp, r_ld_row, r_mma, r_ld_col, r_st] = b.roles([
        (RoleKind::Consumer, 256, Some(232)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Consumer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
        (RoleKind::Producer, 32, Some(40)),
    ]);
    let [
        b_kv_full, b_kv_empty,
        b_qr_full, b_qr_empty,
        b_qc_full, b_qc_empty,
        b_st_full, b_st_empty,
        b_s_full, b_p_full, b_p_empty, b_dk_done,
    ] = b.bars([
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
    ]);
    let r_kv_held = b.ring(1, k_bytes + v_bytes, b_kv_full, b_kv_empty, r_ld_row, r_mma);
    let r_qr = b.ring(pk_stages, half_stage_bytes, b_qr_full, b_qr_empty, r_ld_row, r_mma);
    let r_qc = b.ring(pk_stages, half_stage_bytes, b_qc_full, b_qc_empty, r_ld_col, r_mma);
    let r_stats = b.ring(pk_stages, stats_bytes, b_st_full, b_st_empty, r_st, r_comp);

    // 1. Prologue: barriers + 2-CTA TMEM allocation + stationary K/V TMA loads.
    b.init_all_bars(r_comp);
    b.tmem_alloc(r_comp, tmem_cols);
    b.ring_acquire(r_kv_held, true, r_ld_row);
    b.bar_arrive(b_kv_full, r_ld_row, Scope::Cluster, k_bytes + v_bytes);
    b.tma_transfer_load(k_g, k_s, r_kv_held, k_bytes, r_ld_row, None);
    b.tma_transfer_load(v_g, v_s, r_kv_held, v_bytes, r_ld_row, None);
    b.ring_release(r_kv_held, true, r_ld_row);
    b.bar_wait(b_kv_full, r_mma, Scope::Cluster);
    b.ring_acquire(r_kv_held, false, r_mma);

    // 2. Dynamic 64Q ping-pong loop (2-WG alternating turns + 1-tile-ahead score lookahead).
    b.loop_start_domain(
        r_comp,
        2,
        LoopDomain {
            walk_order: dom_walk_order(spec),
            tile_step: tile_tokens,
            runtime_bounded: true,
            sparse_bits: pk_sparse_bits,
            ping_pong_wgs: true,
        },
    );
    // Warp 8: Q_row/dO_row paired TMA ring (with 32-token coalesced sparse scan when enabled).
    b.ring_acquire_cycled(r_qr, true, r_ld_row, 0);
    b.bar_arrive_cycled(b_qr_full, r_ld_row, Scope::Cluster, half_stage_bytes, 0);
    b.tma_transfer_load(q_row_g, q_row_s, r_qr, q_row_bytes, r_ld_row, Some(0));
    b.tma_transfer_load(do_row_g, do_row_s, r_qr, do_row_bytes, r_ld_row, Some(0));
    b.ring_release_cycled(r_qr, true, r_ld_row, 0);

    // Warp 10: independent Q_col/dO_col paired TMA ring for dV/dK.
    b.ring_acquire_cycled(r_qc, true, r_ld_col, 0);
    b.bar_arrive_cycled(b_qc_full, r_ld_col, Scope::Cluster, half_stage_bytes, 0);
    b.tma_transfer_load(q_col_g, q_col_s, r_qc, q_row_bytes, r_ld_col, Some(0));
    b.tma_transfer_load(do_col_g, do_col_s, r_qc, do_row_bytes, r_ld_col, Some(0));
    b.ring_release_cycled(r_qc, true, r_ld_col, 0);

    // Warp 11: 64-row stats staging ring.
    b.ring_acquire_cycled(r_stats, true, r_st, 0);
    b.bar_arrive_cycled(b_st_full, r_st, Scope::Cta, 0, 0);
    b.attention_copy_ring(
        stats_g, st_s, r_stats, stats_bytes, r_st,
        AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Paired64 { q_row_offset: 0 } },
    );
    b.ring_release_cycled(r_stats, true, r_st, 0);

    // Warp 9 Phase A (software-pipelined 1 tile ahead): S^T/dP^T into alternating turn slots.
    b.bar_wait_cycled(b_qr_full, r_mma, Scope::Cluster, 0);
    b.ring_acquire_cycled(r_qr, false, r_mma, 0);
    b.tmem_product((k_s, q_row_s, t_s0), (64, 64, head_cols), r_mma, (None, contig(s0_off, 32)), (false, true, false, true));
    b.tmem_product((v_s, do_row_s, t_dp0), (64, 64, value_cols), r_mma, (None, contig(s0_off + 32, 32)), (false, true, false, true));
    b.ring_release_cycled(r_qr, false, r_mma, 0);
    b.tcgen_commit(b_qr_empty, r_mma, Scope::Cluster, 0);
    b.tcgen_commit(b_s_full, r_mma, Scope::Cluster, 0);

    // WG0 + WG1 (ping-pong): S^T/dP^T -> P^T/dS^T SMEM -> restricted cluster arrival on b_p_full.
    b.bar_wait_cycled(b_st_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_stats, false, r_comp, 0);
    b.bar_wait(b_s_full, r_comp, Scope::Cluster);
    b.reduce_bwd_joint_smem((t_s0, t_dp0, p_t_s, ds_t_s), (st_s, None), 2, r_comp);
    b.bar_arrive(b_p_full, r_comp, Scope::Cluster, 0);
    b.ring_release_cycled(r_stats, false, r_comp, 0);
    b.bar_arrive_cycled(b_st_empty, r_comp, Scope::Cta, 0, 0);

    // Warp 9 Phase B: dV = P^T @ dO_col, dK = dS^T @ Q_col.
    b.bar_wait(b_p_full, r_mma, Scope::Cluster);
    b.bar_wait_cycled(b_qc_full, r_mma, Scope::Cluster, 0);
    b.ring_acquire_cycled(r_qc, false, r_mma, 0);
    b.tmem_product((p_t_s, do_col_s, t_dv), (64, value_cols, 64), r_mma, (None, contig(dv_off, half_dv)), (false, false, true, true));
    b.tmem_product((ds_t_s, q_col_s, t_dk), (64, head_cols, 64), r_mma, (None, contig(0, half_d)), (false, false, true, true));
    b.ring_release_cycled(r_qc, false, r_mma, 0);
    b.tcgen_commit(b_qc_empty, r_mma, Scope::Cluster, 0);
    b.tcgen_commit(b_p_empty, r_mma, Scope::Cluster, 0);

    // Loop-carried reuse waits (`b_p_empty` deferred into `SoftmaxBwdJoint` before first SMEM store).
    b.bar_wait_reuse(b_p_empty, r_comp, Scope::Cluster, 0, p_t_s);
    b.bar_wait_cycled(b_qr_empty, r_ld_row, Scope::Cluster, 0);
    b.bar_wait_cycled(b_qc_empty, r_ld_col, Scope::Cluster, 0);
    b.bar_wait_cycled(b_st_empty, r_st, Scope::Cta, 0);
    b.loop_end(r_comp);

    // 3. Post-loop completion + WG0 dK/dV drain + 2-CTA TMEM dealloc.
    b.ring_release(r_kv_held, false, r_mma);
    b.tcgen_commit(b_dk_done, r_mma, Scope::Cluster, 0);
    b.bar_wait(b_dk_done, r_comp, Scope::Cluster);
    b.sub_wg_last(0);
    b.attention_copy(t_dk, dk_g, 64 * d * 4, r_comp, AttentionCopyKind::TmemToGmemDkv { is_v: false }, Some(contig(0, half_d)));
    b.sub_wg_last(0);
    b.attention_copy(t_dv, dv_g, 64 * dv * 4, r_comp, AttentionCopyKind::TmemToGmemDkv { is_v: true }, Some(contig(dv_off, half_dv)));
    b.sub_wg_last(0);
    b.cluster_peer_release(r_comp);
    b.tmem_dealloc(r_comp, tmem_cols);

    let mut view_bindings = BTreeMap::new();
    view_bindings.insert(k_g, BoundGmemView { param_name: "tmap_k".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairKeyLocal) });
    view_bindings.insert(v_g, BoundGmemView { param_name: "tmap_v".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairKeyLocal) });
    view_bindings.insert(q_row_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryRow { row_offset: 0 }) });
    view_bindings.insert(do_row_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryRow { row_offset: 0 }) });
    view_bindings.insert(q_col_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryCol { row_offset: 0 }) });
    view_bindings.insert(do_col_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::PairQueryCol { row_offset: 0 }) });
    view_bindings.insert(dk_g, BoundGmemView { param_name: "ptr_dk".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dv_g, BoundGmemView { param_name: "ptr_dv".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(stats_g, BoundGmemView { param_name: "ptr_lse".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });

    let kv_bytes = k_bytes + v_bytes;
    let p_off = kv_bytes;
    let qr_off = p_off + 32_768;
    let ring_bytes = u64::from(pk_stages) * half_stage_bytes;
    let qc_off = qr_off + ring_bytes;
    b.finish_tiled_schedule(
        ("bwd_pk64_layout", spec.target_sm, Some(1)),
        Some(aux_s),
        view_bindings,
        [
            (spec.packed_heads <= 1).then_some(q_row_s),
            Some(k_s),
            Some(v_s),
            (spec.packed_heads <= 1).then_some(do_row_s),
            None,
        ],
        vec![
            SmemSlabMember { region: SmemRegion::Ring(r_kv_held), byte_offset: 0, extent: kv_bytes },
            SmemSlabMember { region: SmemRegion::View(p_t_s), byte_offset: p_off, extent: 8_192 },
            SmemSlabMember { region: SmemRegion::View(ds_t_s), byte_offset: p_off + 8_192, extent: 24_576 },
            SmemSlabMember { region: SmemRegion::Ring(r_qr), byte_offset: qr_off, extent: ring_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_qc), byte_offset: qc_off, extent: ring_bytes },
        ],
    )
}

/// Shared Hopper FA3 3-WG (`384t`: 4×32t producer WG0 @ 32r + unified 256t consumer WG1+WG2 @ 232r).
fn hopper_fa3_exec_roles(b: &mut TiledScheduleBuilder) -> [RoleId; 5] {
    b.roles([
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Producer, 32, Some(32)),
        (RoleKind::Consumer, 256, Some(232)),
    ])
}

fn dom_walk_order(spec: &AttentionCodegenSpec) -> LoopWalkOrder {
    match kf_loop_mode(spec).0 {
        bwd::TileWalkOrder::Forward => LoopWalkOrder::Forward,
        bwd::TileWalkOrder::CyclicFull => LoopWalkOrder::CyclicFull,
        bwd::TileWalkOrder::ReverseCausal => LoopWalkOrder::ReverseCausal,
    }
}

/// 5a. Hopper FA3 (`sm_90a`, `D ∈ {64, 128}`, `128K × block_q`, `384t`, `32/232`) backward
/// lowered directly through `cute::schedule::lower_tiled_schedule`.
pub(crate) fn build_hopper_fa3_bwd_tiled(
    spec: &AttentionCodegenSpec,
    eff_stages: u32,
) -> PlannedTiledSchedule {
    let (head_cols, block_q) = (spec.head_cols(), spec.block_q);
    let (d, bq) = (u64::from(head_cols), u64::from(block_q));
    let kv_tile_bytes = 128 * d * 2;
    let q_tile_bytes = bq * d * 2;
    let stage_stride = 2 * q_tile_bytes;
    let ds_bytes = bq * 128 * 2;
    let dq_bytes = bq * d * 4;
    let stats_vec_bytes = bq * 4;
    let stats_stage_bytes = (if spec.keeps_tail() { 3 } else { 2 }) * stats_vec_bytes;
    let aux_bytes = u64::from(
        crate::codegen::cute::schedule::attention::ops::AttentionAuxSmem::required_bytes(spec, 384),
    );

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), LaunchVariant::Backward, 384, 1, 1);
    let (k_g, v_g, q_g, do_g) = (
        b.gmem(ScalarDType::Bf16, vec![128, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![128, d], &["k", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![bq, d], &["q", "d"], false),
        b.gmem(ScalarDType::Bf16, vec![bq, d], &["q", "d"], false),
    );
    let (dq_g, dk_g, dv_g) = (
        b.gmem(ScalarDType::F32, vec![bq, d], &["q", "d"], true),
        b.gmem(ScalarDType::F32, vec![128, d], &["k", "d"], true),
        b.gmem(ScalarDType::F32, vec![128, d], &["k", "d"], true),
    );
    let lse_g = b.gmem(ScalarDType::F32, vec![bq], &["q"], false);
    let d_row_g = b.gmem(ScalarDType::F32, vec![bq], &["q"], false);
    let lse_tail_g = spec
        .keeps_tail()
        .then(|| b.gmem(ScalarDType::F32, vec![bq], &["q"], false));

    let (k_s, v_s, q_s, do_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![128, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![bq, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![bq, d], &["q", "d"], SwizzleMode::B128),
    );
    let ds_s = b.smem_swizzled(ScalarDType::Bf16, vec![bq, 128], &["q", "k"], SwizzleMode::B128);
    let dq_s = b.smem_swizzled(ScalarDType::F32, vec![bq, d], &["q", "d"], SwizzleMode::B128);
    let lse_s = b.smem(ScalarDType::F32, vec![bq], &["q"]);
    let d_s = b.smem(ScalarDType::F32, vec![bq], &["q"]);
    let lse_tail_s = spec.keeps_tail().then(|| b.smem(ScalarDType::F32, vec![bq], &["q"]));
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);

    let (reg_s, reg_dp, reg_p) = (
        b.reg(ScalarDType::F32, vec![128, bq], &["k", "q"]),
        b.reg(ScalarDType::F32, vec![128, bq], &["k", "q"]),
        b.reg(ScalarDType::Bf16, vec![128, bq], &["k", "q"]),
    );
    let (reg_dv, reg_dk, reg_dq) = (
        b.reg(ScalarDType::F32, vec![128, d], &["k", "d"]),
        b.reg(ScalarDType::F32, vec![128, d], &["k", "d"]),
        b.reg(ScalarDType::F32, vec![bq, d], &["q", "d"]),
    );

    let [r_ld, r_tdq, r_st, _r_idle, r_comp] = hopper_fa3_exec_roles(&mut b);
    let [
        b_kv_full, b_kv_empty, b_q_full, b_q_empty, b_st_full, b_st_empty,
        b_ds_full, b_ds_empty, b_dq_full, b_dq_empty, b_dq_done,
    ] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false),
    ]);
    let r_kv_held = b.ring(1, 2 * kv_tile_bytes, b_kv_full, b_kv_empty, r_ld, r_comp);
    let r_q = b.ring(eff_stages, stage_stride, b_q_full, b_q_empty, r_ld, r_comp);
    let r_stats = b.ring(2, stats_stage_bytes, b_st_full, b_st_empty, r_st, r_comp);
    let r_ds = b.ring(2, ds_bytes, b_ds_full, b_ds_empty, r_comp, r_comp);

    b.init_all_bars(r_comp);

    // Stationary K + V TMA loads held across the Q loop.
    b.ring_acquire(r_kv_held, true, r_ld);
    b.bar_arrive(b_kv_full, r_ld, Scope::Cta, 2 * kv_tile_bytes);
    b.tma_transfer_load(k_g, k_s, r_kv_held, kv_tile_bytes, r_ld, None);
    b.tma_transfer_load(v_g, v_s, r_kv_held, kv_tile_bytes, r_ld, None);
    b.ring_release(r_kv_held, true, r_ld);
    b.bar_wait(b_kv_full, r_comp, Scope::Cta);
    b.ring_acquire(r_kv_held, false, r_comp);

    // Dynamic Q-tile loop.
    b.loop_start_domain(
        r_comp,
        2,
        LoopDomain {
            walk_order: dom_walk_order(spec),
            tile_step: block_q,
            runtime_bounded: true,
            sparse_bits: false,
            ping_pong_wgs: false,
        },
    );
    // Warp 0 (TMA Load): `eff_stages`-deep Q + dO ring.
    b.ring_acquire_cycled(r_q, true, r_ld, 0);
    b.bar_arrive_cycled(b_q_full, r_ld, Scope::Cta, stage_stride, 0);
    b.tma_transfer_load(q_g, q_s, r_q, q_tile_bytes, r_ld, Some(0));
    b.tma_transfer_load(do_g, do_s, r_q, q_tile_bytes, r_ld, Some(0));
    b.ring_release_cycled(r_q, true, r_ld, 0);

    // Warp 2 (Stats Stager): 2-stage LSE / D / optional lse_tail ring.
    b.ring_acquire_cycled(r_stats, true, r_st, 0);
    b.bar_arrive_cycled(b_st_full, r_st, Scope::Cta, 0, 0);
    b.attention_copy_ring(lse_g, lse_s, r_stats, stats_vec_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Lse });
    b.attention_copy_ring(d_row_g, d_s, r_stats, stats_vec_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Delta });
    if let (Some(lt_g), Some(lt_s)) = (lse_tail_g, lse_tail_s) {
        b.attention_copy_ring(lt_g, lt_s, r_stats, stats_vec_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::LseTail });
    }
    b.ring_release_cycled(r_stats, true, r_st, 0);

    // WG1 + WG2 (`r_comp`): S^T -> dP^T -> P^T -> RS dV -> dS^T -> stmatrix dS -> RS dK -> SS dQ.
    b.bar_wait_cycled(b_q_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_q, false, r_comp, 0);
    b.product_accum((k_s, q_s, reg_s), (128, block_q, head_cols), r_comp, (false, true, false, true));
    b.product_accum((v_s, do_s, reg_dp), (128, block_q, head_cols), r_comp, (false, true, false, true));
    b.bar_wait_cycled(b_st_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_stats, false, r_comp, 0);
    b.reduce_bwd_probs((reg_s, reg_p), (lse_s, lse_tail_s), true, None, r_comp);
    b.product_accum((reg_p, do_s, reg_dv), (128, head_cols, block_q), r_comp, (false, false, true, true));
    b.reduce_bwd_from_probs((reg_dp, reg_p, reg_p), d_s, true, None, r_comp);
    b.ring_acquire_cycled(r_ds, true, r_comp, 0);
    b.bar_arrive_cycled(b_ds_full, r_comp, Scope::Cta, 0, 0);
    b.attention_copy_ring(reg_p, ds_s, r_ds, ds_bytes, r_comp, AttentionCopyKind::RegToSmemStMatrixTrans);
    b.proxy_fence(r_comp);
    b.product_accum((reg_p, q_s, reg_dk), (128, head_cols, block_q), r_comp, (false, false, true, true));
    b.ring_release_cycled(r_ds, true, r_comp, 0);
    b.bar_wait_cycled(b_ds_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_ds, false, r_comp, 0);
    b.product_accum((ds_s, k_s, reg_dq), (block_q, head_cols, 128), r_comp, (false, false, false, true));
    b.ring_release_cycled(r_q, false, r_comp, 0);
    b.bar_arrive_cycled(b_q_empty, r_comp, Scope::Cta, 0, 0);
    b.ring_release_cycled(r_stats, false, r_comp, 0);
    b.bar_arrive_cycled(b_st_empty, r_comp, Scope::Cta, 0, 0);
    b.ring_release_cycled(r_ds, false, r_comp, 0);
    b.attention_copy(reg_dq, dq_s, dq_bytes, r_comp, AttentionCopyKind::RegToSmemB128Dq, None);
    b.proxy_fence(r_comp);
    b.bar_arrive(b_dq_full, r_comp, Scope::Cta, 0);

    // Warp 1 (TMA dQ ReduceAdd).
    b.bar_wait(b_dq_full, r_tdq, Scope::Cta);
    b.tma_reduce_deferred(dq_s, dq_g, dq_bytes, r_tdq);
    b.tma_bulk_wait(r_tdq, 0);
    b.bar_arrive(b_dq_empty, r_tdq, Scope::Cta, 0);

    b.bar_wait_reuse(b_dq_empty, r_comp, Scope::Cta, 0, dq_s);
    b.bar_wait_cycled(b_q_empty, r_ld, Scope::Cta, 0);
    b.bar_wait_cycled(b_st_empty, r_st, Scope::Cta, 0);
    b.loop_end(r_comp);

    // Post-loop completion & dK/dV register drains.
    b.ring_release(r_kv_held, false, r_comp);
    b.bar_arrive(b_dq_done, r_tdq, Scope::Cta, 0);
    b.bar_wait(b_dq_done, r_comp, Scope::Cta);
    b.attention_copy(reg_dk, dk_g, 128 * d * 4, r_comp, AttentionCopyKind::RegToGmemDkv { is_v: false }, None);
    b.attention_copy(reg_dv, dv_g, 128 * d * 4, r_comp, AttentionCopyKind::RegToGmemDkv { is_v: true }, None);

    let mut view_bindings = BTreeMap::new();
    view_bindings.insert(k_g, BoundGmemView { param_name: "tmap_k".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(v_g, BoundGmemView { param_name: "tmap_v".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(q_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(do_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(dq_g, BoundGmemView { param_name: "tmap_dq".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::DqPanel { row_offset: 0, col_offset: None }) });
    view_bindings.insert(dk_g, BoundGmemView { param_name: "ptr_dk".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dv_g, BoundGmemView { param_name: "ptr_dv".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(lse_g, BoundGmemView { param_name: "ptr_lse".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    view_bindings.insert(d_row_g, BoundGmemView { param_name: "ptr_d_row".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    if let Some(lt_g) = lse_tail_g {
        view_bindings.insert(lt_g, BoundGmemView { param_name: "ptr_lse_tail".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    }

    let q_off = 2 * kv_tile_bytes;
    let ds_off = q_off + u64::from(eff_stages) * stage_stride;
    let dq_off = ds_off + 2 * ds_bytes;
    b.finish_tiled_schedule(
        ("hopper_fa3_bwd_layout", spec.target_sm, Some(1)),
        Some(aux_s),
        view_bindings,
        [Some(q_s), Some(k_s), Some(v_s), Some(do_s), Some(dq_s)],
        vec![
            SmemSlabMember { region: SmemRegion::Ring(r_kv_held), byte_offset: 0, extent: 2 * kv_tile_bytes },
            SmemSlabMember { region: SmemRegion::Ring(r_q), byte_offset: q_off, extent: u64::from(eff_stages) * stage_stride },
            SmemSlabMember { region: SmemRegion::Ring(r_ds), byte_offset: ds_off, extent: 2 * ds_bytes },
            SmemSlabMember { region: SmemRegion::View(dq_s), byte_offset: dq_off, extent: dq_bytes },
        ],
    )
}

/// 5b. Hopper (`sm_90a`, `D = 256`, `64Q × 64K`, `stages = 2`, `384t`) WG1-`dV` / WG2-`dK`
/// 5-MMA single-pass (`adds_dq = true`, `32 KiB` `SmemOverlaySlab`) or 4-MMA two-pass `dKV`
/// (`adds_dq = false`), lowered directly through `cute::schedule::lower_tiled_schedule`.
pub(crate) fn build_hopper_fa3_d256_bwd_tiled(spec: &AttentionCodegenSpec) -> PlannedTiledSchedule {
    let adds_dq = bwd::walk_adds_dq(spec);
    let (kv_bytes, q_tile_bytes, stage_stride) = (32_768u64, 32_768u64, 65_536u64);
    let stats_vec_bytes = 256u64;
    let stats_stage_bytes = (if spec.keeps_tail() { 3 } else { 2 }) * stats_vec_bytes;
    let aux_bytes = u64::from(
        crate::codegen::cute::schedule::attention::ops::AttentionAuxSmem::required_bytes(spec, 384),
    );

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), LaunchVariant::Backward, 384, 1, 1);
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
    let lse_g = b.gmem(ScalarDType::F32, vec![64], &["q"], false);
    let d_row_g = b.gmem(ScalarDType::F32, vec![64], &["q"], false);
    let lse_tail_g = spec.keeps_tail().then(|| b.gmem(ScalarDType::F32, vec![64], &["q"], false));

    let (k_s, v_s, q_s, do_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 256], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 256], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 256], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 256], &["q", "d"], SwizzleMode::B128),
    );
    let p_f32_s = b.smem(ScalarDType::F32, vec![64, 64], &["k", "q"]);
    let lse_s = b.smem(ScalarDType::F32, vec![64], &["q"]);
    let d_s = b.smem(ScalarDType::F32, vec![64], &["q"]);
    let lse_tail_s = spec.keeps_tail().then(|| b.smem(ScalarDType::F32, vec![64], &["q"]));
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);

    let (reg_s, reg_dp, reg_p, reg_dkv) = (
        b.reg(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.reg(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.reg(ScalarDType::Bf16, vec![64, 64], &["k", "q"]),
        b.reg(ScalarDType::F32, vec![64, 256], &["k", "d"]),
    );
    let dq_views = adds_dq.then(|| {
        (
            b.gmem(ScalarDType::F32, vec![64, 128], &["q", "d"], true),
            b.gmem(ScalarDType::F32, vec![64, 128], &["q", "d"], true),
            b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["q", "k"], SwizzleMode::B128),
            b.smem_swizzled(ScalarDType::F32, vec![64, 128], &["q", "d"], SwizzleMode::B128),
            b.reg(ScalarDType::F32, vec![64, 256], &["q", "d"]),
        )
    });

    let [r_ld, r_tdq, r_st, _r_idle, r_comp] = hopper_fa3_exec_roles(&mut b);
    let [b_kv_full, b_kv_empty, b_q_full, b_q_empty, b_st_full, b_st_empty] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
    ]);
    let dq_bars = adds_dq.then(|| {
        b.bars([
            (Scope::Cta, 1, false), (Scope::Cta, 1, false),
            (Scope::Cta, 1, false), (Scope::Cta, 1, false),
            (Scope::Cta, 1, false),
        ])
    });
    let r_kv_held = b.ring(1, 2 * kv_bytes, b_kv_full, b_kv_empty, r_ld, r_comp);
    let r_q = b.ring(2, stage_stride, b_q_full, b_q_empty, r_ld, r_comp);
    let r_stats = b.ring(2, stats_stage_bytes, b_st_full, b_st_empty, r_st, r_comp);

    b.init_all_bars(r_comp);

    // Stationary K + V TMA loads.
    b.ring_acquire(r_kv_held, true, r_ld);
    b.bar_arrive(b_kv_full, r_ld, Scope::Cta, 2 * kv_bytes);
    b.tma_transfer_load(k_g, k_s, r_kv_held, kv_bytes, r_ld, None);
    b.tma_transfer_load(v_g, v_s, r_kv_held, kv_bytes, r_ld, None);
    b.ring_release(r_kv_held, true, r_ld);
    b.bar_wait(b_kv_full, r_comp, Scope::Cta);
    b.ring_acquire(r_kv_held, false, r_comp);

    // Dynamic Q-tile loop.
    b.loop_start_domain(
        r_comp,
        2,
        LoopDomain {
            walk_order: dom_walk_order(spec),
            tile_step: 64,
            runtime_bounded: true,
            sparse_bits: false,
            ping_pong_wgs: false,
        },
    );
    b.ring_acquire_cycled(r_q, true, r_ld, 0);
    b.bar_arrive_cycled(b_q_full, r_ld, Scope::Cta, stage_stride, 0);
    b.tma_transfer_load(q_g, q_s, r_q, q_tile_bytes, r_ld, Some(0));
    b.tma_transfer_load(do_g, do_s, r_q, q_tile_bytes, r_ld, Some(0));
    b.ring_release_cycled(r_q, true, r_ld, 0);

    b.ring_acquire_cycled(r_stats, true, r_st, 0);
    b.bar_arrive_cycled(b_st_full, r_st, Scope::Cta, 0, 0);
    b.attention_copy_ring(lse_g, lse_s, r_stats, stats_vec_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Lse });
    b.attention_copy_ring(d_row_g, d_s, r_stats, stats_vec_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Delta });
    if let (Some(lt_g), Some(lt_s)) = (lse_tail_g, lse_tail_s) {
        b.attention_copy_ring(lt_g, lt_s, r_stats, stats_vec_bytes, r_st, AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::LseTail });
    }
    b.ring_release_cycled(r_stats, true, r_st, 0);

    // Both WGs acquire Q/dO -> WG0 launches S^T, WG1 launches dP^T in parallel.
    b.bar_wait_cycled(b_q_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_q, false, r_comp, 0);
    b.product_accum((k_s, q_s, reg_s), (64, 64, 256), r_comp, (false, true, false, true));
    b.sub_wg_last(0);
    b.product_accum((v_s, do_s, reg_dp), (64, 64, 256), r_comp, (false, true, false, true));
    b.sub_wg_last(1);
    b.bar_wait_cycled(b_st_full, r_comp, Scope::Cta, 0);
    b.ring_acquire_cycled(r_stats, false, r_comp, 0);

    // WG0 computes P^T + writes FP32 P to p_f32_s -> role sync -> WG1 reads p_f32_s while WG0 runs RS dV.
    b.reduce_bwd_probs((reg_s, reg_p), (lse_s, lse_tail_s), true, None, r_comp);
    b.sub_wg_last(0);
    b.attention_copy(reg_s, p_f32_s, 16_384, r_comp, AttentionCopyKind::RegP32ToSmemXor, None);
    b.sub_wg_last(0);
    b.attention_copy(p_f32_s, reg_s, 16_384, r_comp, AttentionCopyKind::SmemXorToRegP32, None);
    b.sub_wg_last(1);
    b.product_accum((reg_p, do_s, reg_dkv), (64, 256, 64), r_comp, (false, false, true, true));
    b.sub_wg_last(0);
    b.reduce_bwd_from_probs((reg_dp, reg_s, reg_p), d_s, true, None, r_comp);
    b.sub_wg_last(1);
    if let Some((_, _, ds_s, _, _)) = dq_views {
        b.attention_copy(reg_p, ds_s, 8_192, r_comp, AttentionCopyKind::RegToSmemStMatrixTrans, None);
        b.sub_wg_last(1);
        b.proxy_fence(r_comp);
        b.sub_wg_last(1);
    }
    b.product_accum((reg_p, q_s, reg_dkv), (64, 256, 64), r_comp, (false, false, true, true));
    b.sub_wg_last(1);
    if let Some((_, _, ds_s, _, reg_dq)) = dq_views {
        b.product_accum((ds_s, k_s, reg_dq), (64, 256, 64), r_comp, (false, false, false, true));
    }
    b.ring_release_cycled(r_q, false, r_comp, 0);
    b.bar_arrive_cycled(b_q_empty, r_comp, Scope::Cta, 0, 0);
    b.ring_release_cycled(r_stats, false, r_comp, 0);
    b.bar_arrive_cycled(b_st_empty, r_comp, Scope::Cta, 0, 0);

    if let (Some((dq_h0_g, dq_h1_g, _, dq_s, reg_dq)), Some([b_dq0_full, b_dq0_empty, b_dq1_full, b_dq1_empty, _])) =
        (dq_views, dq_bars)
    {
        // Phase A: WG0 stages dQ[0..128] -> TMA ReduceAdd half 0.
        b.attention_copy(reg_dq, dq_s, 32_768, r_comp, AttentionCopyKind::RegToSmemB128Dq, None);
        b.sub_wg_last(0);
        b.proxy_fence(r_comp);
        b.sub_wg_last(0);
        b.bar_arrive(b_dq0_full, r_comp, Scope::Cta, 0);
        b.sub_wg_last(0);
        b.bar_wait(b_dq0_full, r_tdq, Scope::Cta);
        b.tma_reduce_deferred(dq_s, dq_h0_g, 32_768, r_tdq);
        b.tma_bulk_wait(r_tdq, 0);
        b.bar_arrive(b_dq0_empty, r_tdq, Scope::Cta, 0);
        // Phase B: WG1 waits half-0 empty -> stages dQ[128..256] -> TMA ReduceAdd half 1.
        b.bar_wait(b_dq0_empty, r_comp, Scope::Cta);
        b.sub_wg_last(1);
        b.attention_copy(reg_dq, dq_s, 32_768, r_comp, AttentionCopyKind::RegToSmemB128Dq, None);
        b.sub_wg_last(1);
        b.proxy_fence(r_comp);
        b.sub_wg_last(1);
        b.bar_arrive(b_dq1_full, r_comp, Scope::Cta, 0);
        b.sub_wg_last(1);
        b.bar_wait(b_dq1_full, r_tdq, Scope::Cta);
        b.tma_reduce_deferred(dq_s, dq_h1_g, 32_768, r_tdq);
        b.tma_bulk_wait(r_tdq, 0);
        b.bar_arrive(b_dq1_empty, r_tdq, Scope::Cta, 0);
        b.bar_wait_reuse(b_dq1_empty, r_comp, Scope::Cta, 0, p_f32_s);
        b.sub_wg_last(0);
    }
    b.bar_wait_cycled(b_q_empty, r_ld, Scope::Cta, 0);
    b.bar_wait_cycled(b_st_empty, r_st, Scope::Cta, 0);
    b.loop_end(r_comp);

    // Post-loop completion & WG0 dV / WG1 dK drains.
    b.ring_release(r_kv_held, false, r_comp);
    if let Some([_, _, _, _, b_dq_done]) = dq_bars {
        b.bar_arrive(b_dq_done, r_tdq, Scope::Cta, 0);
        b.bar_wait(b_dq_done, r_comp, Scope::Cta);
    }
    b.attention_copy(reg_dkv, dv_g, 64 * 256 * 4, r_comp, AttentionCopyKind::RegToGmemDkv { is_v: true }, None);
    b.sub_wg_last(0);
    b.attention_copy(reg_dkv, dk_g, 64 * 256 * 4, r_comp, AttentionCopyKind::RegToGmemDkv { is_v: false }, None);
    b.sub_wg_last(1);

    let mut view_bindings = BTreeMap::new();
    view_bindings.insert(k_g, BoundGmemView { param_name: "tmap_k".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(v_g, BoundGmemView { param_name: "tmap_v".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(q_g, BoundGmemView { param_name: "tmap_q".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(do_g, BoundGmemView { param_name: "tmap_do".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::QueryTile) });
    view_bindings.insert(dk_g, BoundGmemView { param_name: "ptr_dk".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(dv_g, BoundGmemView { param_name: "ptr_dv".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::KeyValueTile) });
    view_bindings.insert(lse_g, BoundGmemView { param_name: "ptr_lse".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    view_bindings.insert(d_row_g, BoundGmemView { param_name: "ptr_d_row".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    if let Some(lt_g) = lse_tail_g {
        view_bindings.insert(lt_g, BoundGmemView { param_name: "ptr_lse_tail".into(), is_tma: false, coord_role: Some(AttentionViewCoordRole::QueryStats) });
    }
    if let Some((dq_h0_g, dq_h1_g, ..)) = dq_views {
        view_bindings.insert(dq_h0_g, BoundGmemView { param_name: "tmap_dq".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::DqPanel { row_offset: 0, col_offset: Some(0) }) });
        view_bindings.insert(dq_h1_g, BoundGmemView { param_name: "tmap_dq".into(), is_tma: true, coord_role: Some(AttentionViewCoordRole::DqPanel { row_offset: 0, col_offset: Some(128) }) });
    }

    let q_off = 2 * kv_bytes;
    let overlay_off = q_off + 2 * stage_stride;
    let mut members = vec![
        SmemSlabMember { region: SmemRegion::Ring(r_kv_held), byte_offset: 0, extent: 2 * kv_bytes },
        SmemSlabMember { region: SmemRegion::Ring(r_q), byte_offset: q_off, extent: 2 * stage_stride },
        SmemSlabMember { region: SmemRegion::View(p_f32_s), byte_offset: overlay_off, extent: 16_384 },
    ];
    if let Some((_, _, ds_s, dq_s, _)) = dq_views {
        members.push(SmemSlabMember { region: SmemRegion::View(ds_s), byte_offset: overlay_off + 16_384, extent: 8_192 });
        members.push(SmemSlabMember { region: SmemRegion::View(dq_s), byte_offset: overlay_off, extent: 32_768 });
    }
    b.finish_tiled_schedule(
        ("hopper_fa3_d256_overlay", spec.target_sm, Some(1)),
        Some(aux_s),
        view_bindings,
        [Some(q_s), Some(k_s), Some(v_s), Some(do_s), dq_views.map(|(_, _, _, dq_s, _)| dq_s)],
        members,
    )
}
