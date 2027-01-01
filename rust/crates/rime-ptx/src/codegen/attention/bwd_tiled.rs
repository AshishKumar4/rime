//! `TiledProgram` + `rime-cute` Blackwell (`sm_100a`/`sm_103a`) backward emitters:
//! - 1-CTA 4-WG (`512t`, `144/144/144/80`) cuDNN-matched `128Q × 128K` backward (`D ∈ {64, 128}`):
//!   verified via `PhysicalSmemLayout` (`SmemOverlaySlab` + `TmaBulkWait`), `TmemColumnLayout::GappedHalfK`,
//!   1-tile-ahead `S^T` pipelining, and zero-transpose `dQ = dS @ K`.
//! - 1-CTA 2-WG (`256t`, `208/40`) warp-specialized `BackwardDq` (`dO`-in-TMEM `3K+2V` ring + overlay
//!   epilogue for `D ∈ {64, 128, 256}`), plus compact general-surface `BackwardDq` for extended surfaces.

use std::collections::BTreeMap;

use rime_facts::TargetSm;
use rime_schedule::ir::{
    BarrierSpec, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, PrecisionMode,
    RingSpec, RoleKind, RoleSpec, ScalarDType, ScheduleOp, Scope, TargetCapabilities, TensorView,
};
use rime_schedule::physical_layout::{
    PhysicalSmemLayout, SmemOverlaySlab, SmemRegion, SmemSlabMember, TmemColumnLayout,
    TmemSlicePlacement,
};
use rime_schedule::tile_graph::{
    DrainMode, GridRemap, TileOpAttachment, TiledProgram, ViewTileMap,
};

use super::super as attn;
use super::*;

// ================================================================================================
// 1. 1-CTA 4-WG (`512t`, `144/144/144/80`) `128Q × 128K` Blackwell Backward (`D ∈ {64, 128}`)
// ================================================================================================

/// Header barrier and control offsets packed into `[0..2048)` before 1024B-aligned TMA tiles.
const BWD128_HDR_BYTES: u32 = 2048;
const BWD128_KV_BAR: u32 = 0;
const BWD128_DK_DONE_BAR: u32 = 8;
const BWD128_DQ_DONE_BAR: u32 = 16;
const BWD128_Q_FULL_OFF: u32 = 24;
const BWD128_Q_EMPTY_OFF: u32 = 40;
const BWD128_DO_FULL_BAR: u32 = 56;
const BWD128_DO_EMPTY_BAR: u32 = 64;
const BWD128_STATS_FULL_BAR: u32 = 72;
const BWD128_STATS_EMPTY_BAR: u32 = 80;
const BWD128_S_FULL_BAR: u32 = 88;
const BWD128_DP_FULL_BAR: u32 = 96;
const BWD128_P_FULL_BAR: u32 = 104;
const BWD128_DS_TMEM_FULL_BAR: u32 = 112;
const BWD128_DS_SMEM_FULL_BAR: u32 = 120;
const BWD128_DQ_FULL_BAR: u32 = 128;
const BWD128_DQ_TMEM_EMPTY_BAR: u32 = 136;
const BWD128_DQ_SMEM_FULL_BAR: u32 = 144;
const BWD128_DS_SMEM_EMPTY_BAR: u32 = 152;
const BWD128_DQ_SMEM_EMPTY_BAR: u32 = 160;
const BWD128_TMEM_SLOT_OFF: u32 = 168;
const BWD128_SLOTS_OFF: u32 = 176;
const BWD128_STATS_OFF: u32 = 304;

/// Gapped half-K TMEM layout shared by `P^T` (`base = 0`) and `dS^T` (`base = 128`):
/// WG0 owns `[0..32)` (`q = 0..63`) and WG1 owns `[64..96)` (`q = 64..127`), placing K16 steps at
/// `0, 8, 16, 24, 64, 72, 80, 88` (`+128` for `dS^T`).
const GAPPED_HALF_K_128: TmemColumnLayout = TmemColumnLayout::GappedHalfK { half_cols: 32, stride: 64 };

/// Verified physical SMEM layout for 1-CTA `128Q × 128K` backward derived via `TiledProgram::prepare_access`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Bwd128SmemLayout {
    pub k_off: u32,
    pub v_off: u32,
    pub q_slots_off: u32,
    pub do_off: u32,
    pub ds_off: u32,
    pub dq_p0_off: u32,
    pub dq_p1_off: u32,
    pub k_bytes: u32,
    pub dq_half_bytes: u32,
    pub ds_overlaps_dq: bool,
}

/// Exact fast-path SMEM size for `128Q × 128K` (`D ∈ {64, 128}`) matching `verify_bwd128_tiled_layout`.
pub(crate) const fn blackwell_bwd_128x128_smem_const(head_cols: u32, max_smem_bytes: u32) -> Option<u32> {
    if !matches!(head_cols, 64 | 128) {
        return None;
    }
    let tile_bytes = 128 * head_cols * 2;
    let overlay_bytes = 65_536;
    let total = BWD128_HDR_BYTES + 5 * tile_bytes + overlay_bytes;
    if total <= max_smem_bytes { Some(total) } else { None }
}

/// Constructs and formally verifies the 1-CTA `128Q × 128K` backward `TiledProgram` (`PhysicalSmemLayout`
/// + `SmemOverlaySlab` + 2-lap `TmaBulkWait` + `TmemColumnLayout::GappedHalfK` + `TcgenCommit`), returning
/// its verified physical SMEM offsets.
fn verify_bwd128_tiled_layout(head_cols: u32, target_sm: TargetSm) -> Bwd128SmemLayout {
    let d = u64::from(head_cols);
    let tile_bytes = 128 * d * 2;
    let ds_bytes = 32_768u64;
    let dq_half_bytes = 64 * d * 4;
    let ds_overlaps_dq = head_cols == 128;

    let k_off = u64::from(BWD128_HDR_BYTES);
    let v_off = k_off + tile_bytes;
    let q_slots_off = v_off + tile_bytes;
    let do_off = q_slots_off + 2 * tile_bytes;
    let overlay_off = do_off + tile_bytes;
    let ds_rel = 0u64;
    let dq_p0_rel = if ds_overlaps_dq { 0u64 } else { ds_bytes };
    let dq_p1_rel = dq_p0_rel + dq_half_bytes;

    let views = vec![
        TensorView::row_major(0, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(1, ScalarDType::Bf16, vec![128, d], &["k", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(2, ScalarDType::Bf16, vec![128, d], &["k", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(3, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(4, ScalarDType::F32, vec![64, d], &["q", "d"], MemorySpace::Gmem, true),
        TensorView::row_major(5, ScalarDType::F32, vec![64, d], &["q", "d"], MemorySpace::Gmem, true),
        TensorView::row_major(6, ScalarDType::U32, vec![u64::from(BWD128_HDR_BYTES) / 4], &["hdr"], MemorySpace::Smem, false),
        TensorView::row_major(7, ScalarDType::Bf16, vec![128, d], &["k", "d"], MemorySpace::Smem, false),
        TensorView::row_major(8, ScalarDType::Bf16, vec![128, d], &["k", "d"], MemorySpace::Smem, false),
        TensorView::row_major(9, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Smem, false),
        TensorView::row_major(10, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Smem, false),
        TensorView::row_major(11, ScalarDType::Bf16, vec![128, 128], &["k", "q"], MemorySpace::Smem, false),
        TensorView::row_major(12, ScalarDType::F32, vec![64, d], &["q", "d"], MemorySpace::Smem, false),
        TensorView::row_major(13, ScalarDType::F32, vec![64, d], &["q", "d"], MemorySpace::Smem, false),
        TensorView::row_major(14, ScalarDType::Bf16, vec![128, 128], &["k", "q"], MemorySpace::Tmem, false),
        TensorView::row_major(15, ScalarDType::Bf16, vec![128, 128], &["k", "q"], MemorySpace::Tmem, false),
        TensorView::row_major(16, ScalarDType::F32, vec![128, d], &["k", "d"], MemorySpace::Tmem, false),
        TensorView::row_major(17, ScalarDType::F32, vec![128, d], &["k", "d"], MemorySpace::Tmem, false),
        TensorView::row_major(18, ScalarDType::F32, vec![128, d], &["q", "d"], MemorySpace::Tmem, false),
        TensorView::row_major(19, ScalarDType::F32, vec![128, 128], &["k", "q"], MemorySpace::Tmem, false),
        TensorView::row_major(20, ScalarDType::F32, vec![128, 128], &["k", "q"], MemorySpace::Tmem, false),
    ];
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: Some(144) },
        RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(144) },
        RoleSpec { id: 2, kind: RoleKind::Consumer, threads: 128, reg_target: Some(144) },
        RoleSpec { id: 3, kind: RoleKind::Producer, threads: 32, reg_target: Some(80) },
        RoleSpec { id: 4, kind: RoleKind::Consumer, threads: 32, reg_target: Some(80) },
        RoleSpec { id: 5, kind: RoleKind::Producer, threads: 32, reg_target: Some(80) },
        RoleSpec { id: 6, kind: RoleKind::Producer, threads: 32, reg_target: Some(80) },
    ];
    let barriers = vec![
        BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 4, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 5, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 6, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let rings = vec![RingSpec {
        id: 0,
        space: MemorySpace::Smem,
        stages: 2,
        bytes_per_stage: tile_bytes,
        full_barrier: 0,
        empty_barrier: 1,
        producer_role: 3,
        consumer_role: 4,
    }];
    let mut ops = Vec::new();
    let mut atts = BTreeMap::new();
    for b in 0..7u32 {
        ops.push(ScheduleOp::BarrierInit { barrier: b, role: 0 });
    }
    ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: 512, cta_group: 1, role: 0 });
    // Load stationary K, V.
    ops.push(ScheduleOp::GenericStore { dst: 6, space: MemorySpace::Smem, role: 6 });
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 6 });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 7, ring: None, slot: 0, bytes: tile_bytes, role: 3, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 2, dst: 8, ring: None, slot: 0, bytes: tile_bytes, role: 3, multicast_mask: 0 });
    // Verified 2-lap steady-state overlay lifecycle (`dS` -> `dQ` MMA -> `dQ_p0/p1` -> deferred TMA ReduceAdd -> `TmaBulkWait(1/0)`).
    ops.push(ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 });
    ops.push(ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 3 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 0, role: 3, scope: Scope::Cta, slot: 0, tx_bytes: tile_bytes, masked_drain: false });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 9, ring: Some(0), slot: 0, bytes: tile_bytes, role: 3, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 3, dst: 10, ring: None, slot: 0, bytes: tile_bytes, role: 3, multicast_mask: 0 });
    ops.push(ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 3 });
    ops.push(ScheduleOp::BarrierWait { barrier: 0, role: 4, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 4 });
    let st_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 7, rhs: 9, acc: 19, m: 128, n: 128, k: head_cols, cta_group: 1, role: 4 });
    atts.insert(
        st_idx,
        TileOpAttachment::TmemSliceSpec {
            src: None,
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 0, logical_columns: 128, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((false, true, false, true)),
        },
    );
    let dp_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 8, rhs: 10, acc: 20, m: 128, n: 128, k: head_cols, cta_group: 1, role: 4 });
    atts.insert(
        dp_idx,
        TileOpAttachment::TmemSliceSpec {
            src: None,
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 128, logical_columns: 128, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((false, true, false, true)),
        },
    );
    let dv_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 14, rhs: 10, acc: 16, m: 128, n: head_cols, k: 128, cta_group: 1, role: 4 });
    atts.insert(
        dv_idx,
        TileOpAttachment::TmemSliceSpec {
            src: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 0, logical_columns: 64, layout: GAPPED_HALF_K_128 }),
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 256, logical_columns: head_cols, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((false, false, false, true)),
        },
    );
    let dk_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 15, rhs: 9, acc: 17, m: 128, n: head_cols, k: 128, cta_group: 1, role: 4 });
    atts.insert(
        dk_idx,
        TileOpAttachment::TmemSliceSpec {
            src: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 128, logical_columns: 64, layout: GAPPED_HALF_K_128 }),
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 256 + head_cols, logical_columns: head_cols, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((false, false, false, true)),
        },
    );
    // Role 2 writes `dS` [0..32 KiB) (after prior lap's `barrier 5` Panel-0 retirement), signals `barrier 2`.
    ops.push(ScheduleOp::GenericStore { dst: 11, space: MemorySpace::Smem, role: 2 });
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 2 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 2, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    // Role 4 waits `dS` ready, runs `dQ = dS @ K`, commits `barrier 3` (`TcgenCommit` retires `dS` read), releases `Q` ring.
    ops.push(ScheduleOp::BarrierWait { barrier: 2, role: 4, scope: Scope::Cta, slot: 0, phase: 0 });
    let dq_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 11, rhs: 7, acc: 18, m: 128, n: head_cols, k: 128, cta_group: 1, role: 4 });
    atts.insert(
        dq_idx,
        TileOpAttachment::TmemSliceSpec {
            src: None,
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 128, logical_columns: head_cols, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((true, false, false, true)),
        },
    );
    let dq_com = ops.len();
    ops.push(ScheduleOp::BarrierArrive { barrier: 3, role: 4, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    atts.insert(dq_com, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 });
    ops.push(ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 4 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 1, role: 4, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    ops.push(ScheduleOp::BarrierWait { barrier: 1, role: 3, scope: Scope::Cta, slot: 0, phase: 0 });
    // Role 2 waits `dq_full` (`barrier 3`), stages `dQ_p0` & `dQ_p1`, signals `barrier 4`.
    ops.push(ScheduleOp::BarrierWait { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::GenericStore { dst: 12, space: MemorySpace::Smem, role: 2 });
    ops.push(ScheduleOp::GenericStore { dst: 13, space: MemorySpace::Smem, role: 2 });
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 2 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 4, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    // Role 5 fires deferred TMA ReduceAdd on Panels 0 & 1, retires Panel 0 (`read 1`) -> Role 2 `barrier 5`, Panel 1 (`read 0`) -> Role 2 `barrier 6`.
    ops.push(ScheduleOp::BarrierWait { barrier: 4, role: 5, scope: Scope::Cta, slot: 0, phase: 0 });
    let tma_p0 = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 12, dst: 4, ring: None, slot: 0, bytes: dq_half_bytes, role: 5, multicast_mask: 0 });
    atts.insert(tma_p0, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::ReduceAdd, defer_wait: true });
    let tma_p1 = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 13, dst: 5, ring: None, slot: 0, bytes: dq_half_bytes, role: 5, multicast_mask: 0 });
    atts.insert(tma_p1, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::ReduceAdd, defer_wait: true });
    let w1 = ops.len();
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 5 });
    atts.insert(w1, TileOpAttachment::TmaBulkWait { read_remaining: 1 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 5, role: 5, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    ops.push(ScheduleOp::BarrierWait { barrier: 5, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    let w0 = ops.len();
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 5 });
    atts.insert(w0, TileOpAttachment::TmaBulkWait { read_remaining: 0 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 6, role: 5, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    ops.push(ScheduleOp::BarrierWait { barrier: 6, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: 512, cta_group: 1, role: 0 });

    let layout = PhysicalSmemLayout {
        slabs: vec![SmemOverlaySlab {
            name: "bwd_128x128_layout".into(),
            align_bytes: 1024,
            members: vec![
                SmemSlabMember { region: SmemRegion::View(6), byte_offset: 0, extent: u64::from(BWD128_HDR_BYTES) },
                SmemSlabMember { region: SmemRegion::View(7), byte_offset: k_off, extent: tile_bytes },
                SmemSlabMember { region: SmemRegion::View(8), byte_offset: v_off, extent: tile_bytes },
                SmemSlabMember { region: SmemRegion::Ring(0), byte_offset: q_slots_off, extent: 2 * tile_bytes },
                SmemSlabMember { region: SmemRegion::View(10), byte_offset: do_off, extent: tile_bytes },
                SmemSlabMember { region: SmemRegion::View(11), byte_offset: overlay_off + ds_rel, extent: ds_bytes },
                SmemSlabMember { region: SmemRegion::View(12), byte_offset: overlay_off + dq_p0_rel, extent: dq_half_bytes },
                SmemSlabMember { region: SmemRegion::View(13), byte_offset: overlay_off + dq_p1_rel, extent: dq_half_bytes },
            ],
        }],
        compact_tail_packing: true,
    };
    let prog = TiledProgram {
        schedule: KernelSchedule {
            name: format!("bwd_128x128_d{head_cols}"),
            family: KernelFamily::Attention,
            variant: LaunchVariant::Backward,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [512, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles,
            views,
            barriers,
            rings,
            ops,
            requires_gradient_barrier: false,
        },
        grid_remap: GridRemap::Identity,
        tile_maps: vec![
            ViewTileMap { view_id: 0, global_shape: vec![128, d], mappings: vec![] },
            ViewTileMap { view_id: 1, global_shape: vec![128, d], mappings: vec![] },
            ViewTileMap { view_id: 2, global_shape: vec![128, d], mappings: vec![] },
            ViewTileMap { view_id: 3, global_shape: vec![128, d], mappings: vec![] },
            ViewTileMap { view_id: 4, global_shape: vec![64, d], mappings: vec![] },
            ViewTileMap { view_id: 5, global_shape: vec![64, d], mappings: vec![] },
        ],
        op_attachments: atts,
        physical_layout: Some(layout),
    };
    let spec_t = rime_facts::catalog::target_for_sm(target_sm).expect("known Blackwell TargetSm");
    let caps = TargetCapabilities::from_target_spec(&spec_t);
    let mut active = std::borrow::Cow::Owned(prog);
    let (_, plan) = TiledProgram::prepare_access(&mut active, caps, |e| format!("{e:?}"), |e| format!("{e:?}"))
        .expect("128Q x 128K Blackwell backward TiledProgram overlay proof must verify");
    let off = |r: SmemRegion| u32::try_from(plan.smem_slab_offsets[&r]).expect("smem offset fits u32");
    let total_bytes = u32::try_from(plan.physical_smem_bytes.expect("physical layout resolved")).expect("smem total fits u32");
    debug_assert_eq!(Some(total_bytes), blackwell_bwd_128x128_smem_const(head_cols, caps.max_smem_bytes as u32));
    Bwd128SmemLayout {
        k_off: off(SmemRegion::View(7)),
        v_off: off(SmemRegion::View(8)),
        q_slots_off: off(SmemRegion::Ring(0)),
        do_off: off(SmemRegion::View(10)),
        ds_off: off(SmemRegion::View(11)),
        dq_p0_off: off(SmemRegion::View(12)),
        dq_p1_off: off(SmemRegion::View(13)),
        k_bytes: tile_bytes as u32,
        dq_half_bytes: dq_half_bytes as u32,
        ds_overlaps_dq,
    }
}

/// Emits Warp 15's 128-query statistics load (`LSE`, `D`, `lse_tail`, all negated, into `1,536 B` SMEM).
fn emit_128_stats_stage_load(body: &mut Vec<String>, spec: &AttentionCodegenSpec, tag: &str) {
    body.extend([
        "shl.b32 %r_step_a, %r_lane, 2;".into(),
        format!("add.u32 %r_st_addr, %r_smem32, {BWD128_STATS_OFF};"),
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
    ]);
    for pair in 0..2u32 {
        let halves = [
            (pair * 2, "%f_st_lse", "%f_st_d", "0"),
            (pair * 2 + 1, "%f_st_lse1", "%f_st_d1", "1"),
        ];
        for (chunk, f_lse, f_d, tail_slot) in halves {
            body.push("add.u32 %r_q_tok, %r_q, %r_lane;".into());
            if chunk > 0 {
                body.push(format!("add.u32 %r_q_tok, %r_q_tok, {};", chunk * 32));
            }
            body.extend([
                "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
                format!("mov.f32 {f_lse}, 0f00000000;"),
                format!("mov.f32 {f_d}, 0f00000000;"),
            ]);
            surface::emit_lse_tail_zero(body, spec, tail_slot);
            body.push(format!("@!%p_in_q bra L_{tag}_ST_SK_{chunk};"));
            surface::emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
            body.extend([
                "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
                format!("ld.global.f32 {f_lse}, [%rd_ptr];"),
                "add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(),
                format!("ld.global.f32 {f_d}, [%rd_ptr];"),
            ]);
            if spec.keeps_tail() {
                body.extend([
                    "add.u64 %rd_ptr, %rd_lse_tail, %rd_off;".into(),
                    format!("ld.global.f32 %f_lse_tail{tail_slot}, [%rd_ptr];"),
                ]);
            }
            body.push(format!("L_{tag}_ST_SK_{chunk}:"));
        }
        for (chunk, f_lse, f_d, tail_slot) in halves {
            emit_normalize_lse(body, f_lse, "%p_m2");
            let off = chunk * 128;
            body.extend([
                format!("neg.f32 {f_lse}, {f_lse};"),
                format!("neg.f32 {f_d}, {f_d};"),
                format!("st.shared.f32 [%r_st_addr + {off}], {f_lse};"),
                format!("st.shared.f32 [%r_st_addr + {}], {f_d};", 512 + off),
            ]);
            if spec.keeps_tail() {
                body.extend([
                    format!("neg.f32 %f_lse_tail{tail_slot}, %f_lse_tail{tail_slot};"),
                    format!("st.shared.f32 [%r_st_addr + {}], %f_lse_tail{tail_slot};", 1024 + off),
                ]);
            }
        }
    }
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_STATS_FULL_BAR}];"),
    ]);
}

/// Builds the cuDNN-matched 1-CTA 4-WG (`512t`, `144/144/144/80`) `128Q × 128K` Blackwell backward kernel
/// (`D = Dv ∈ {64, 128}`, BF16, B128) using the `TiledProgram::prepare_access`-verified overlay layout.
pub(crate) fn build_blackwell_128x128_bwd_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    let head_cols = spec.head_cols();
    let lay = verify_bwd128_tiled_layout(head_cols, spec.target_sm);
    let (dv_tmem_off, dk_tmem_off) = (256u32, 256 + head_cols);
    let (walk_order, causal_remap, ex2) = kf_loop_mode(spec);

    let wait_cta = |body: &mut Vec<String>, bar_reg: &str, par: &str, tag: &str| {
        body.extend([
            format!("L_128_W_{tag}:"),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [{bar_reg}], {par};"),
            format!("@!%p_done bra L_128_W_{tag};"),
        ]);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, tag: &str| {
        body.push(format!("add.u32 %r_bar, %r_smem32, {off};"));
        wait_cta(body, "%r_bar", par, tag);
    };
    let arrive_warp_bar = |body: &mut Vec<String>, off: u32| {
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {off}];"),
        ]);
    };

    // MMA descriptors & `rime-cute` TiledMmas (`S^T`/`dP^T`: 128×128, `dV`/`dK`: 128×D TS GappedHalfK, `dQ`: 128×D SS MN-major).
    let (km_lbo, km_sbo) = swizzle_lbo_sbo(SwizzleMode::B128);
    let km_desc_hi = format!("{:#018x}", encode_tcgen05_smem_desc(0, km_lbo, km_sbo, 0, SwizzleMode::B128));
    let (mn128_lbo, mn128_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 128);
    let mn128_desc_hi = format!("{:#018x}", encode_tcgen05_smem_desc(0, mn128_lbo, mn128_sbo, 0, SwizzleMode::B128));
    let sq_atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, 128, 128, 16, false);
    let dkv_atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, 128, head_cols, 16, false);
    let sq_tiled = cute::TiledMma::new(sq_atom, [1, 1, 1], [1, 1, 1]).expect("valid 128x128 SQ TiledMma");
    let dkv_tiled = cute::TiledMma::new(dkv_atom, [1, 1, 1], [1, 1, 1]).expect("valid 128xD dKV/dQ TiledMma");
    let idesc_sq = cute::tcgen05_idesc(sq_atom, MmaDType::Bf16, false, false, None);
    let idesc_dkv = cute::tcgen05_idesc(dkv_atom, MmaDType::Bf16, false, true, None);
    let idesc_dq = cute::tcgen05_idesc(dkv_atom, MmaDType::Bf16, true, true, None);
    let qk_steps = head_cols / 16;

    let emit_ss_128 = |body: &mut Vec<String>, a_reg: &str, b_reg: &str, dst_tmem: &str, bar_off: u32| {
        body.push(format!("mov.u32 %r_idesc, {idesc_sq:#010x};"));
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..qk_steps {
            let off = tma_atom_subtile_offset(128, 128, 32, s);
            let acc = if s == 0 { "%p_acc_zero" } else { "%p_acc_one" };
            attn::emit_smem_desc_step(body, ("%rd_desc_a", &km_desc_hi), (a_reg, off, prev_a), ("%r_step_a", "%rd_tmp"));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &km_desc_hi), (b_reg, off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(off);
            prev_b = Some(off);
            emit_tcgen05_mma_op(body, sq_tiled, None, dst_tmem, cute::Tcgen05A::SmemDesc("%rd_desc_a"), acc, cute::Tcgen05Kind::F16);
        }
        body.push(format!("add.u32 %r_bar, %r_smem32, {bar_off};"));
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
    };
    let emit_ts_gapped_dkv = |body: &mut Vec<String>, a_base: &str, b_reg: &str, dst_tmem: &str, acc0: &str| {
        body.push(format!("mov.u32 %r_idesc, {idesc_dkv:#010x};"));
        let mut prev_b = None;
        for s in 0..8u32 {
            let col = GAPPED_HALF_K_128.physical_col(s * 8);
            let b_off = s * 2048;
            let acc = if s == 0 { acc0 } else { "%p_acc_one" };
            body.push(format!("add.u32 %r_mma_a, {a_base}, {col};"));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &mn128_desc_hi), (b_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_b = Some(b_off);
            emit_tcgen05_mma_op(body, dkv_tiled, None, dst_tmem, cute::Tcgen05A::TmemAddr("%r_mma_a"), acc, cute::Tcgen05Kind::F16);
        }
    };
    let emit_ss_mn_dq = |body: &mut Vec<String>, a_reg: &str, b_reg: &str, dst_tmem: &str, bar_off: u32| {
        body.push(format!("mov.u32 %r_idesc, {idesc_dq:#010x};"));
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..8u32 {
            let off = s * 2048;
            let acc = if s == 0 { "%p_acc_zero" } else { "%p_acc_one" };
            attn::emit_smem_desc_step(body, ("%rd_desc_a", &mn128_desc_hi), (a_reg, off, prev_a), ("%r_step_a", "%rd_tmp"));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &mn128_desc_hi), (b_reg, off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(off);
            prev_b = Some(off);
            emit_tcgen05_mma_op(body, dkv_tiled, None, dst_tmem, cute::Tcgen05A::SmemDesc("%rd_desc_a"), acc, cute::Tcgen05Kind::F16);
        }
        body.push(format!("add.u32 %r_bar, %r_smem32, {bar_off};"));
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
    };

    let mut body: Vec<String> = Vec::with_capacity(640);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "and.b32 %r_sm_tid, %r_tid, 127;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 384;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
    for &(off, cnt) in &[
        (BWD128_KV_BAR, 1u32),
        (BWD128_DK_DONE_BAR, 1),
        (BWD128_DQ_DONE_BAR, 1),
        (BWD128_Q_FULL_OFF, 1),
        (BWD128_Q_FULL_OFF + 8, 1),
        (BWD128_Q_EMPTY_OFF, 1),
        (BWD128_Q_EMPTY_OFF + 8, 1),
        (BWD128_DO_FULL_BAR, 1),
        (BWD128_DO_EMPTY_BAR, 1),
        (BWD128_STATS_FULL_BAR, 1),
        (BWD128_STATS_EMPTY_BAR, 8),
        (BWD128_S_FULL_BAR, 1),
        (BWD128_DP_FULL_BAR, 1),
        (BWD128_P_FULL_BAR, 8),
        (BWD128_DS_TMEM_FULL_BAR, 8),
        (BWD128_DS_SMEM_FULL_BAR, 4),
        (BWD128_DQ_FULL_BAR, 1),
        (BWD128_DQ_TMEM_EMPTY_BAR, 4),
        (BWD128_DQ_SMEM_FULL_BAR, 4),
        (BWD128_DS_SMEM_EMPTY_BAR, 1),
        (BWD128_DQ_SMEM_EMPTY_BAR, 1),
    ] {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], {cnt};"));
    }
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_128_AFTER_ALLOC", &format!("%r_smem32 + {BWD128_TMEM_SLOT_OFF}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_s0, [%r_smem32 + {BWD128_TMEM_SLOT_OFF}];"),
        "add.u32 %r_tmem_dp0, %r_tmem_s0, 128;".into(),
        format!("add.u32 %r_tmem_dv, %r_tmem_s0, {dv_tmem_off};"),
        format!("add.u32 %r_tmem_dk, %r_tmem_s0, {dk_tmem_off};"),
    ]);
    body.extend([
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
    ]);
    if causal_remap {
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, false, "%r_bid_kv_blk", bwd_causal_l2_band(spec, 1));
    } else {
        body.push(format!("mov.u32 %r_bid_kv_blk, {};", grid_axis(spec, 'x')));
    }
    body.push("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, 128;".into());
    if causal_remap {
        surface::emit_backward_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_backward_heads(&mut body, spec);
    }
    emit_tile_count(&mut body, spec, threads_per_block, BWD128_SLOTS_OFF);

    // 4-WG dispatch (`512t`, `144/144/144/80`): WG0+WG1 compute (`0..255`), WG2 dS/dQ (`256..383`), WG3 control (`384..511`).
    body.extend([
        "setp.lt.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_128_COMP;".into(),
        "setp.lt.u32 %p_role, %r_warp, 12;".into(),
        "@%p_role bra L_128_DSDQ;".into(),
        "setmaxnreg.dec.sync.aligned.u32 80;".into(),
        "setp.eq.u32 %p_role, %r_warp, 12;".into(),
        "@%p_role bra L_128_LOAD;".into(),
        "setp.eq.u32 %p_role, %r_warp, 13;".into(),
        "@%p_role bra L_128_MMA;".into(),
        "setp.eq.u32 %p_role, %r_warp, 14;".into(),
        "@%p_role bra L_128_TMA_DQ;".into(),
        "bra L_128_STATS;".into(),
    ]);

    // ---- Role 3: Warp 12 (TMA Load K/V once, then 2-stage Q ring + 1-stage dO) ----
    let emit_load_q_stage = |body: &mut Vec<String>, tile_reg: &str, stage_reg: &str, tag: &str| {
        emit_tile_origin_order(body, spec, tile_reg, ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        emit_elected_tma_issue(body, "%p_loads", &format!("L_128_LQ_{tag}"), true, |body| {
            body.extend([
                format!("mad.lo.u32 %r_q_addr, {stage_reg}, {}, %r_smem32;", lay.k_bytes),
                format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
                format!("mad.lo.u32 %r_bar, {stage_reg}, 8, %r_smem32;"),
                format!("add.u32 %r_bar, %r_bar, {BWD128_Q_FULL_OFF};"),
            ]);
            emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
            emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
                ("%r_q_addr", "%rd_tmap_q"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
                TmaCopy::Load("%r_bar"),
            );
        });
    };
    let emit_load_do = |body: &mut Vec<String>, tile_reg: &str, tag: &str| {
        emit_tile_origin_order(body, spec, tile_reg, ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        emit_elected_tma_issue(body, "%p_loads", &format!("L_128_LDO_{tag}"), true, |body| {
            body.extend([
                format!("add.u32 %r_do_addr, %r_smem32, {};", lay.do_off),
                format!("add.u32 %r_bar, %r_smem32, {BWD128_DO_FULL_BAR};"),
            ]);
            emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
            emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
                ("%r_do_addr", "%rd_tmap_do"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
                TmaCopy::Load("%r_bar"),
            );
        });
    };
    body.extend([
        "L_128_LOAD:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
    ]);
    emit_elected_tma_issue(&mut body, "%p_loads", "L_128_KV_DONE", true, |body| {
        body.extend([
            format!("add.u32 %r_k_addr, %r_smem32, {};", lay.k_off),
            format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_off),
            format!("add.u32 %r_bar, %r_smem32, {BWD128_KV_BAR};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", 2 * lay.k_bytes, false);
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
            ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
            ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
    });
    body.extend(["mov.u32 %r_kidx, 0;".into(), "mov.u32 %r_stage, 0;".into()]);
    emit_load_q_stage(&mut body, "%r_kidx", "%r_stage", "P0");
    emit_load_do(&mut body, "%r_kidx", "P0");
    body.extend([
        "setp.le.u32 %p_done, %r_tiles, 1;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
        "mov.u32 %r_q_load, 1;".into(),
        "mov.u32 %r_stage, 1;".into(),
    ]);
    emit_load_q_stage(&mut body, "%r_q_load", "%r_stage", "P1");
    body.extend([
        "mov.u32 %r_kidx, 1;".into(),
        "L_128_LD_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
        "sub.u32 %r_step_a, %r_kidx, 1;".into(),
        "and.b32 %r_par, %r_step_a, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DO_EMPTY_BAR, "%r_par", "LD_DOE");
    emit_load_do(&mut body, "%r_kidx", "LP");
    if spec.most_tiles() > 2 {
        body.extend([
            "add.u32 %r_q_load, %r_kidx, 1;".into(),
            "setp.ge.u32 %p_done, %r_q_load, %r_tiles;".into(),
            "@%p_done bra L_128_LD_NEXT;".into(),
            "and.b32 %r_stage, %r_q_load, 1;".into(),
            "sub.u32 %r_step_a, %r_kidx, 1;".into(),
            "shr.u32 %r_parity, %r_step_a, 1;".into(),
            "and.b32 %r_parity, %r_parity, 1;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {BWD128_Q_EMPTY_OFF};"),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_parity", "LD_QE");
        emit_load_q_stage(&mut body, "%r_q_load", "%r_stage", "LP");
    }
    body.extend([
        "L_128_LD_NEXT:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_LD_LOOP;".into(),
    ]);

    // ---- Role 6: Warp 15 (Dedicated 128-query Stats Stager) ----
    body.extend([
        "L_128_STATS:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
        "ld.param.u64 %rd_drow_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into(),
    ]);
    if spec.keeps_tail() {
        body.extend([
            "ld.param.u64 %rd_lse_tail, [ptr_lse_tail];".into(),
            "cvta.to.global.u64 %rd_lse_tail, %rd_lse_tail;".into(),
        ]);
    }
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_ST_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
        "@%p_done bra L_128_ST_GO;".into(),
        "sub.u32 %r_step_a, %r_kidx, 1;".into(),
        "and.b32 %r_par, %r_step_a, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_STATS_EMPTY_BAR, "%r_par", "ST_E");
    body.push("L_128_ST_GO:".into());
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_128_stats_stage_load(&mut body, spec, "128");
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_ST_LOOP;".into(),
    ]);

    // ---- Role 4: Warp 13 (Detached 32t MMA Issuer: S^T_0 -> dP^T_t -> dV_t -> S^T_{t+1} -> dK_t -> dQ_t) ----
    body.extend([
        "L_128_MMA:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_128_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_MMA_EMPTY;".into(),
        "setp.ne.u32 %p_acc_zero, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.ne.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {};", lay.k_off),
        format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_off),
        format!("add.u32 %r_do_addr, %r_smem32, {};", lay.do_off),
        format!("add.u32 %r_ds_addr, %r_smem32, {};", lay.ds_off),
    ]);
    wait_off(&mut body, BWD128_KV_BAR, "0", "MMA_KV");
    wait_off(&mut body, BWD128_Q_FULL_OFF, "0", "MMA_Q0");
    body.push(format!("add.u32 %r_q_addr, %r_smem32, {};", lay.q_slots_off));
    emit_ss_128(&mut body, "%r_k_addr", "%r_q_addr", "%r_tmem_s0", BWD128_S_FULL_BAR);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_MMA_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_MMA_DONE;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
        "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
        "@%p_done bra L_128_MMA_DP_GO;".into(),
        "xor.b32 %r_parity, %r_par, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DQ_TMEM_EMPTY_BAR, "%r_parity", "MMA_DQE");
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("L_128_MMA_DP_GO:".into());
    wait_off(&mut body, BWD128_DO_FULL_BAR, "%r_par", "MMA_DO");
    emit_ss_128(&mut body, "%r_v_addr", "%r_do_addr", "%r_tmem_dp0", BWD128_DP_FULL_BAR);
    wait_off(&mut body, BWD128_P_FULL_BAR, "%r_par", "MMA_PF");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_ts_gapped_dkv(&mut body, "%r_tmem_s0", "%r_do_addr", "%r_tmem_dv", "%p_acc_kv");
    body.push(format!("add.u32 %r_bar, %r_smem32, {BWD128_DO_EMPTY_BAR};"));
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    // 1-tile-ahead `S^T_{t+1}` overlaps behind `dK_t` and `dQ_t`.
    body.extend([
        "add.u32 %r_q_load, %r_kidx, 1;".into(),
        "setp.ge.u32 %p_done, %r_q_load, %r_tiles;".into(),
        "@%p_done bra L_128_MMA_NO_NEXT_S;".into(),
        "and.b32 %r_stage, %r_q_load, 1;".into(),
        "shr.u32 %r_parity, %r_q_load, 1;".into(),
        "and.b32 %r_parity, %r_parity, 1;".into(),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {BWD128_Q_FULL_OFF};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_parity", "MMA_NQ");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_stage, {}, %r_smem32;", lay.k_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
    ]);
    emit_ss_128(&mut body, "%r_k_addr", "%r_q_addr", "%r_tmem_s0", BWD128_S_FULL_BAR);
    body.push("L_128_MMA_NO_NEXT_S:".into());
    wait_off(&mut body, BWD128_DS_TMEM_FULL_BAR, "%r_par", "MMA_DST");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_q_addr, %r_par, {}, %r_smem32;", lay.k_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
    ]);
    emit_ts_gapped_dkv(&mut body, "%r_tmem_dp0", "%r_q_addr", "%r_tmem_dk", "%p_acc_kv");
    body.extend([
        "mad.lo.u32 %r_bar, %r_par, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {BWD128_Q_EMPTY_OFF};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    wait_off(&mut body, BWD128_DS_SMEM_FULL_BAR, "%r_par", "MMA_DSS");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_ss_mn_dq(&mut body, "%r_ds_addr", "%r_k_addr", "%r_tmem_dp0", BWD128_DQ_FULL_BAR);
    body.extend([
        "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_MMA_LOOP;".into(),
        "L_128_MMA_DONE:".into(),
        format!("add.u32 %r_bar, %r_smem32, {BWD128_DK_DONE_BAR};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    body.extend([
        "bra L_128_ROLE_EXIT;".into(),
        "L_128_MMA_EMPTY:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DK_DONE_BAR}];"),
        "bra L_128_ROLE_EXIT;".into(),
    ]);

    // ---- Role 5: Warp 14 (TMA dQ ReduceAdd: Panel 0 + Panel 1 -> wait_group.read 1 / 0) ----
    body.extend([
        "L_128_TMA_DQ:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_128_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_TMA_DQ_DONE;".into(),
        "mov.u64 %rd_tmap_dq, tmap_dq;".into(),
        "cvta.param.u64 %rd_tmap_dq, %rd_tmap_dq;".into(),
        format!("add.u32 %r_dq_addr, %r_smem32, {};", lay.dq_p0_off),
        format!("add.u32 %r_ds_addr, %r_smem32, {};", lay.dq_p1_off),
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_TDQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_TMA_DQ_DONE;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DQ_SMEM_FULL_BAR, "%r_par", "TDQ_F");
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Tf32, SwizzleMode::B128, head_cols, (64, 64, 64),
        "%r_dq_addr", "%rd_tmap_dq", None, "P0",
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"), TmaCopy::ReduceAdd,
    );
    body.extend([
        "cp.async.bulk.commit_group;".into(),
        "add.u32 %r_q_tok, %r_q, 64;".into(),
    ]);
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Tf32, SwizzleMode::B128, head_cols, (64, 64, 64),
        "%r_ds_addr", "%rd_tmap_dq", None, "P1",
        surface::tile_rows(spec, "%r_q_tok", "%r_bid_bh", "%r_q_head"), TmaCopy::ReduceAdd,
    );
    body.extend([
        "cp.async.bulk.commit_group;".into(),
        "cp.async.bulk.wait_group.read 1;".into(),
    ]);
    if lay.ds_overlaps_dq {
        body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DS_SMEM_EMPTY_BAR}];"));
    }
    body.extend([
        "cp.async.bulk.wait_group.read 0;".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DQ_SMEM_EMPTY_BAR}];"),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_TDQ_LOOP;".into(),
        "L_128_TMA_DQ_DONE:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DQ_DONE_BAR}];"),
        "L_128_ROLE_EXIT:".into(),
        "ret;".into(),
    ]);

    // ---- Role 2: WG2 (`warps 8..11`, 144 regs — dS^T TMEM->SMEM stager + zero-transpose dQ TMEM->SMEM drainer) ----
    let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
    let f_s64: Vec<String> = (0..64u32).map(|i| format!("%f_s{i}")).collect();
    let f_s64_ref: Vec<&str> = f_s64.iter().map(String::as_str).collect();
    let emit_b128_store_row_v4 = |body: &mut Vec<String>, base_reg: &str, atom_off: u32, reg_prefix: &str, reg_start: u32, is_f32: bool| {
        let ty = if is_f32 { "f32" } else { "b32" };
        for v in 0..8u32 {
            let off = v * 16;
            if off == 0 {
                body.push(format!("add.u32 %r_p_off, {base_reg}, %r_row_swz;"));
            } else {
                body.extend([
                    format!("xor.b32 %r_swz, %r_row_swz, {off};"),
                    format!("add.u32 %r_p_off, {base_reg}, %r_swz;"),
                ]);
            }
            let addr = if atom_off == 0 { "%r_p_off".into() } else { format!("%r_p_off + {atom_off}") };
            body.push(format!("st.shared.v4.{ty} [{addr}], {{{}}};", regs_range(reg_prefix, reg_start + v * 4, 4)));
        }
    };
    body.extend([
        "L_128_DSDQ:".into(),
        "setmaxnreg.inc.sync.aligned.u32 144;".into(),
        "setp.eq.u32 %p_is_wg1, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_EP_JOIN;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem_dp0;".into(),
        // `k = %r_sm_tid` for `dS^T` (`128K × 128Q` B128), `q = %r_sm_tid` for `dQ` (Panel 0: `0..63`, Panel 1: `64..127`).
        format!("mad.lo.u32 %r_ds_addr, %r_sm_tid, 128, %r_smem32;"),
        format!("add.u32 %r_ds_addr, %r_ds_addr, {};", lay.ds_off),
        "and.b32 %r_step_a, %r_sm_tid, 63;".into(),
        "shr.u32 %r_step_b, %r_sm_tid, 6;".into(),
        format!("mad.lo.u32 %r_dq_addr, %r_step_b, {}, %r_smem32;", lay.dq_half_bytes),
        format!("add.u32 %r_dq_addr, %r_dq_addr, {};", lay.dq_p0_off),
        "mad.lo.u32 %r_dq_addr, %r_step_a, 128, %r_dq_addr;".into(),
        "and.b32 %r_row_swz, %r_sm_tid, 7;".into(),
        "shl.b32 %r_row_swz, %r_row_swz, 4;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_DSDQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_EP_JOIN;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DS_TMEM_FULL_BAR, "%r_par", "WG2_DST");
    body.push("tcgen05.fence::after_thread_sync;".into());
    if lay.ds_overlaps_dq {
        body.extend([
            "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
            "@%p_done bra L_128_WG2_DS_GO;".into(),
            "xor.b32 %r_parity, %r_par, 1;".into(),
        ]);
        wait_off(&mut body, BWD128_DS_SMEM_EMPTY_BAR, "%r_parity", "WG2_DSE");
        body.extend(["fence.proxy.async.shared::cta;".into(), "L_128_WG2_DS_GO:".into()]);
    }
    // Load packed BF16 `dS^T` from gapped TMEM `[128..160)` and `[192..224)` -> SMEM overlay `[0..32 KiB)`.
    cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, "%r_tmem_dp_row");
    cute::emit_tcgen05_wait_ld(&mut body);
    emit_b128_store_row_v4(&mut body, "%r_ds_addr", 0, "%r_p", 0, false);
    body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
    cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, "%r_tmem_col");
    cute::emit_tcgen05_wait_ld(&mut body);
    emit_b128_store_row_v4(&mut body, "%r_ds_addr", 16_384, "%r_p", 0, false);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
    ]);
    arrive_warp_bar(&mut body, BWD128_DS_SMEM_FULL_BAR);
    wait_off(&mut body, BWD128_DQ_FULL_BAR, "%r_par", "WG2_DQF");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
        "@%p_done bra L_128_WG2_DQ_GO;".into(),
        "xor.b32 %r_parity, %r_par, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DQ_SMEM_EMPTY_BAR, "%r_parity", "WG2_DQSE");
    body.extend(["L_128_WG2_DQ_GO:".into(), "fence.proxy.async.shared::cta;".into()]);
    // Zero-transpose `dQ` drain via `LDTM.x64` with `ReleaseBeforeStore` (`dq_tmem_empty` arrives before final SMEM stores).
    cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, "%r_tmem_dp_row");
    cute::emit_tcgen05_wait_ld(&mut body);
    if head_cols == 64 {
        body.push("tcgen05.fence::before_thread_sync;".into());
        arrive_warp_bar(&mut body, BWD128_DQ_TMEM_EMPTY_BAR);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 0, "%f_s", 0, true);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 8_192, "%f_s", 32, true);
    } else {
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 0, "%f_s", 0, true);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 8_192, "%f_s", 32, true);
        body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
        cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, "%r_tmem_col");
        cute::emit_tcgen05_wait_ld(&mut body);
        body.push("tcgen05.fence::before_thread_sync;".into());
        arrive_warp_bar(&mut body, BWD128_DQ_TMEM_EMPTY_BAR);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 16_384, "%f_s", 0, true);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 24_576, "%f_s", 32, true);
    }
    body.push("fence.proxy.async.shared::cta;".into());
    arrive_warp_bar(&mut body, BWD128_DQ_SMEM_FULL_BAR);
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_DSDQ_LOOP;".into(),
    ]);

    // ---- Roles 0 & 1: WG0 (`q = 0..63`) + WG1 (`q = 64..127`), 144 regs each ----
    body.extend([
        "L_128_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 144;".into(),
        "setp.ge.u32 %p_is_wg1, %r_warp, 4;".into(),
        "selp.u32 %r_wg_q_off, 64, 0, %p_is_wg1;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_s_row, %r_wg_q_off;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem_dp0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_dp_row, %r_wg_q_off;".into(),
        "add.u32 %r_tmem_dv_row, %r_tmem_row, %r_tmem_dv;".into(),
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        "selp.u32 %r_step_a, 256, 0, %p_is_wg1;".into(),
        format!("add.u32 %r_st_addr, %r_smem32, {BWD128_STATS_OFF};"),
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
        "add.u32 %r_kv_tok, %r_kv_base, %r_sm_tid;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, 0f{:08X};", std::f32::consts::LN_2.to_bits()),
        "mov.b64 %rd_scale2, {%f_scale, %f_scale};".into(),
        "mov.b64 %rd_scale_ln2, {%f_scale_ln, %f_scale_ln};".into(),
    ]);
    emit_softcap_constants(&mut body, spec);
    if spec.surface.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
            && window_size >= 2
        {
            body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 1));
        }
    }
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_COMP_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_EPILOGUE;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
    ]);
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.push("add.u32 %r_q_tok, %r_q, %r_wg_q_off;".into());
    emit_kf_64col_vis_mask(&mut body, spec, "%r_q_tok", "%r_q_tok", false);
    wait_off(&mut body, BWD128_S_FULL_BAR, "%r_par", "COMP_S");
    wait_off(&mut body, BWD128_STATS_FULL_BAR, "%r_par", "COMP_ST");
    body.push("tcgen05.fence::after_thread_sync;".into());

    if !spec.softcap {
        // Phase 1: `S^T -> P^T` (publishes packed `P^T` BEFORE waiting for `dP^T`, overlapping `dV` behind `dP`!).
        for half in 0..2u32 {
            let p_base = half * 32;
            let col_base = half * 32;
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", col_base, 32, ("%f_p", p_base));
            cute::emit_tcgen05_wait_ld(&mut body);
            for g8 in 0..4u32 {
                let c8 = col_base + g8 * 8;
                let r0 = p_base + g8 * 8;
                body.extend([
                    format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_st_addr + {}];", c8 * 4),
                    format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_st_addr + {}];", (c8 + 4) * 4),
                ]);
                if spec.keeps_tail() {
                    body.extend([
                        format!("ld.shared.v2.b64 {{%rd_lt0, %rd_lt1}}, [%r_st_addr + {}];", 1024 + c8 * 4),
                        format!("ld.shared.v2.b64 {{%rd_lt2, %rd_lt3}}, [%r_st_addr + {}];", 1024 + (c8 + 4) * 4),
                    ]);
                }
                for p in 0..4u32 {
                    let c = r0 + p * 2;
                    body.extend([
                        format!("mov.b64 %rd_v{p}, {{%f_p{c}, %f_p{}}};", c + 1),
                        format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_scale2, %rd_l{p};"),
                    ]);
                }
                if spec.keeps_tail() {
                    for p in 0..4u32 {
                        body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_lt{p};"));
                    }
                }
                for p in 0..4u32 {
                    let c = r0 + p * 2;
                    body.push(format!("mov.b64 {{%f_p{c}, %f_p{}}}, %rd_v{p};", c + 1));
                }
                for i in 0..8u32 {
                    body.push(format!("{ex2} %f_p{}, %f_p{};", r0 + i, r0 + i));
                }
                let skip_lbl = format!("L_128_PM_{half}_{g8}");
                body.push(format!("@%p_vm bra {skip_lbl};"));
                for i in 0..8u32 {
                    let col = c8 + i;
                    let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
                    body.extend([
                        format!("and.b32 %r_vm_t, {word}, {};", 1u32 << (col & 31)),
                        "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                        format!("selp.f32 %f_p{}, %f_p{}, 0f00000000, %p_mask;", r0 + i, r0 + i),
                    ]);
                }
                body.push(format!("{skip_lbl}:"));
                for p in 0..4u32 {
                    let c = r0 + p * 2;
                    body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{c};", half * 16 + g8 * 4 + p, c + 1));
                }
            }
        }
        cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_s_row", &r_p32_ref);
        cute::emit_tcgen05_wait_st(&mut body);
        body.push("tcgen05.fence::before_thread_sync;".into());
        arrive_warp_bar(&mut body, BWD128_P_FULL_BAR);

        // Phase 2: Wait `dP^T`, compute `dS^T` against resident FP32 `%f_p0..63`, publish `dS^T` + release `stats_empty`.
        wait_off(&mut body, BWD128_DP_FULL_BAR, "%r_par", "COMP_DP");
        body.push("tcgen05.fence::after_thread_sync;".into());
        for half in 0..2u32 {
            let p_base = half * 32;
            let col_base = half * 32;
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", col_base, 32, ("%f_s", 0));
            cute::emit_tcgen05_wait_ld(&mut body);
            for g8 in 0..4u32 {
                let c8 = col_base + g8 * 8;
                let s0 = g8 * 8;
                let p0 = p_base + g8 * 8;
                body.extend([
                    format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_st_addr + {}];", 512 + c8 * 4),
                    format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_st_addr + {}];", 512 + (c8 + 4) * 4),
                ]);
                for p in 0..4u32 {
                    let c = s0 + p * 2;
                    body.extend([
                        format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1),
                        format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_l{p};"),
                    ]);
                }
                if spec.surface.output_only {
                    let skip_lbl = format!("L_128_SG_{half}_{g8}");
                    body.push(format!("@%p_vm bra {skip_lbl};"));
                    for p in 0..4u32 {
                        let c = s0 + p * 2;
                        body.push(format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        let c = s0 + i;
                        match spec.walk_mask() {
                            AttentionMask::Full => body.push(format!("@%p_any_sg mov.f32 %f_s{c}, 0f00000000;")),
                            AttentionMask::Causal => {
                                let pred = if col == 0 { "%p_any_sg" } else { "%p_kv_le1" };
                                body.push(format!("@{pred} mov.f32 %f_s{c}, 0f00000000;"));
                            }
                            AttentionMask::SlidingWindow { window_size: 1 } => body.push(format!("mov.f32 %f_s{c}, 0f00000000;")),
                            AttentionMask::SlidingWindow { .. } => body.extend([
                                format!("add.u32 %r_vm_t, %r_q_tok, {col};"),
                                "setp.eq.u32 %p_m2, %r_vm_t, 0;".into(),
                                "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                                "setp.ge.u32 %p_mask, %r_vm_t, %r_sg_cut;".into(),
                                "or.pred %p_m2, %p_m2, %p_mask;".into(),
                                format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                            ]),
                        }
                    }
                    for p in 0..4u32 {
                        let c = s0 + p * 2;
                        body.push(format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1));
                    }
                    body.push(format!("{skip_lbl}:"));
                }
                for p in 0..4u32 {
                    let pc = p0 + p * 2;
                    body.extend([
                        format!("mov.b64 %rd_l{p}, {{%f_p{pc}, %f_p{}}};", pc + 1),
                        format!("mul.rn.f32x2 %rd_l{p}, %rd_l{p}, %rd_scale_ln2;"),
                        format!("mul.rn.f32x2 %rd_v{p}, %rd_l{p}, %rd_v{p};"),
                        format!("mov.b64 {{%f_tmp, %f_t}}, %rd_l{p};"),
                        format!("mov.b64 {{%f_s{}, %f_s{}}}, %rd_v{p};", s0 + p * 2, s0 + p * 2 + 1),
                        "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                        format!("selp.f32 %f_s{}, 0f00000000, %f_s{}, %p_m2;", s0 + p * 2, s0 + p * 2),
                        "setp.eq.f32 %p_m2, %f_t, 0f00000000;".into(),
                        format!("selp.f32 %f_s{}, 0f00000000, %f_s{}, %p_m2;", s0 + p * 2 + 1, s0 + p * 2 + 1),
                        format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", half * 16 + g8 * 4 + p, s0 + p * 2 + 1, s0 + p * 2),
                    ]);
                }
            }
        }
        cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_dp_row", &r_p32_ref);
        cute::emit_tcgen05_wait_st(&mut body);
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_128_COMP_NEXT;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DS_TMEM_FULL_BAR}];"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_STATS_EMPTY_BAR}];"),
        ]);
    } else {
        // Softcap path: wait `dP^T` alongside `S^T` so `%f_dcap0..7` never spills across phases.
        wait_off(&mut body, BWD128_DP_FULL_BAR, "%r_par", "COMP_DP_SC");
        body.push("tcgen05.fence::after_thread_sync;".into());
        for ch in 0..4u32 {
            let col_base = ch * 16;
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", col_base, 16, ("%f_s", 0));
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", col_base, 16, ("%f_dp", 0));
            cute::emit_tcgen05_wait_ld(&mut body);
            for half in 0..2u32 {
                let c8 = col_base + half * 8;
                let r0 = half * 8;
                body.extend([
                    format!("ld.shared.v4.f32 {{%f_l0, %f_l1, %f_l2, %f_l3}}, [%r_st_addr + {}];", c8 * 4),
                    format!("ld.shared.v4.f32 {{%f_l4, %f_l5, %f_l6, %f_l7}}, [%r_st_addr + {}];", (c8 + 4) * 4),
                    format!("ld.shared.v4.f32 {{%f_d0, %f_d1, %f_d2, %f_d3}}, [%r_st_addr + {}];", 512 + c8 * 4),
                    format!("ld.shared.v4.f32 {{%f_d4, %f_d5, %f_d6, %f_d7}}, [%r_st_addr + {}];", 512 + (c8 + 4) * 4),
                ]);
                if spec.keeps_tail() {
                    body.extend([
                        format!("ld.shared.v4.f32 {{%f_lt0, %f_lt1, %f_lt2, %f_lt3}}, [%r_st_addr + {}];", 1024 + c8 * 4),
                        format!("ld.shared.v4.f32 {{%f_lt4, %f_lt5, %f_lt6, %f_lt7}}, [%r_st_addr + {}];", 1024 + (c8 + 4) * 4),
                    ]);
                }
                for i in 0..8u32 {
                    let c = r0 + i;
                    body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
                    attn::emit_softcap_z(&mut body, spec, &format!("%f_s{c}"), "%f_sc_z");
                    attn::emit_softcap_from_z_f32(
                        &mut body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), attn::exact_softcap(spec),
                    );
                    body.push(format!("add.f32 %f_p{i}, %f_s{c}, %f_l{i};"));
                    if spec.keeps_tail() {
                        body.push(format!("add.f32 %f_p{i}, %f_p{i}, %f_lt{i};"));
                    }
                    body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
                    body.push(format!("add.f32 %f_dp{c}, %f_dp{c}, %f_d{i};"));
                }
                let skip_lbl = format!("L_128_SCNM_{ch}_{half}");
                body.push(format!("@%p_vm bra {skip_lbl};"));
                emit_kf_mask_8col(&mut body, spec, "%r_q_tok", r0, c8);
                body.push(format!("{skip_lbl}:"));
                for i in 0..8u32 {
                    let c = r0 + i;
                    body.extend([
                        format!("mul.f32 %f_tmp, %f_p{i}, %f_dcap{i};"),
                        "mul.f32 %f_tmp, %f_tmp, %f_scale_ln;".into(),
                        "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                        format!("mul.f32 %f_s{c}, %f_tmp, %f_dp{c};"),
                        format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                    ]);
                }
                if ch > 0 && half == 0 {
                    cute::emit_tcgen05_wait_st(&mut body);
                }
                for p in 0..4u32 {
                    body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{};", half * 4 + p, p * 2 + 1, p * 2));
                    body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", 8 + half * 4 + p, r0 + p * 2 + 1, r0 + p * 2));
                }
            }
            emit_tmem_st_at(&mut body, "%r_tmem_s_row", ch * 8, 8, "%r_p");
            body.push(format!("add.u32 %r_tmem_col, %r_tmem_dp_row, {};", ch * 8));
            cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref[8..16]);
        }
        cute::emit_tcgen05_wait_st(&mut body);
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_128_COMP_NEXT;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_P_FULL_BAR}];"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DS_TMEM_FULL_BAR}];"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_STATS_EMPTY_BAR}];"),
        ]);
    }
    body.extend([
        "L_128_COMP_NEXT:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_COMP_LOOP;".into(),
    ]);

    // ---- Epilogue: WG0 drains dK/dV, WG0+WG1+WG2 sync TMEM free (`barrier.sync 1, 384`) ----
    body.extend([
        "L_128_EPILOGUE:".into(),
        "@%p_is_wg1 bra L_128_EP_JOIN;".into(),
    ]);
    wait_off(&mut body, BWD128_DK_DONE_BAR, "0", "EP_DK");
    wait_off(&mut body, BWD128_DQ_DONE_BAR, "0", "EP_DQ");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into(),
    ]);
    emit_gradient_bases(&mut body, spec);
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    if atomic_dkv {
        body.push("and.pred %p_in_kv, %p_in_kv, %p_acc_kv;".into());
    }
    let store_op = if atomic_dkv { "red.global.add.v4.f32" } else { "st.global.v4.f32" };
    let ep_bufs = [("%f_s", 0), ("%f_s", 32)];
    emit_blackwell_tmem_grad_out(
        &mut body, spec, Side::Key,
        ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base"),
        ("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head"),
        spec.head_dim, "B128_DK", 32, ep_bufs, Some("%p_acc_kv"), "%p_in_kv", store_op, false, None,
    );
    let drained = emit_blackwell_tmem_grad_out(
        &mut body, spec, Side::Key,
        ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base"),
        ("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head"),
        spec.value_dim, "B128_DV", 32, ep_bufs, Some("%p_acc_kv"), "%p_in_kv", store_op, false, None,
    );
    let free = vec![
        "L_128_EP_JOIN:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.sync 1, 384;".into(),
        "@!%p_alloc bra L_128_TMEM_FREED;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_s0, {tmem_columns};"),
        "L_128_TMEM_FREED:".into(),
        "@%p_is_wg1 bra L_128_EXIT;".into(),
    ];
    body.splice(drained..drained, free);
    body.push("L_128_EXIT:".into());
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("barrier.sync 1, 384;"));

    let mut preds = vec![
        "%p_l0", "%p_w0", "%p_alloc", "%p_role", "%p_done", "%p_loads", "%p_acc_zero",
        "%p_acc_one", "%p_acc_kv", "%p_in_q", "%p_in_kv", "%p_is_wg1", "%p_vm", "%p_mask",
        "%p_m2", "%p_cyc",
    ];
    if spec.surface.output_only {
        preds.extend(["%p_kv_le1", "%p_any_sg"]);
    }
    let mut u32s = vec![
        "%r_tid", "%r_warp", "%r_lane", "%r_sm_tid", "%r_wq", "%r_smem32", "%r_seq_q", "%r_seq_kv",
        "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok", "%r_q", "%r_q0",
        "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_q_tok", "%r_cyc_off", "%r_cyc_tmp", "%r_tiles",
        "%r_kidx", "%r_q_load", "%r_stage", "%r_par", "%r_parity", "%r_bar", "%r_k_addr",
        "%r_v_addr", "%r_q_addr", "%r_do_addr", "%r_ds_addr", "%r_dq_addr", "%r_st_addr",
        "%r_tmem_row", "%r_tmem_dk_row", "%r_tmem_dv_row", "%r_tmem_s_row", "%r_tmem_dp_row",
        "%r_tmem_col", "%r_step_a", "%r_step_b", "%r_row_swz", "%r_swz", "%r_p_off", "%r_vm_lo",
        "%r_vm_hi", "%r_vm_t", "%r_vm0", "%r_vm1", "%r_wg_q_off",
    ];
    if spec.surface.output_only && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2) {
        u32s.push("%r_sg_cut");
    }
    let mut reg_decls = surface::surface_registers(spec, &["0", "1"]);
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_s0", "%r_tmem_dp0", "%r_tmem_dk", "%r_tmem_dv", "%r_mma_a", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b", "%rd_scale2", "%rd_scale_ln2"]),
        PtxRegDecl::bank(PtxType::B64, "%rd_l", 4),
        PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
        bwd_tma_u64_regs(&["%rd_tmap_dq", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm"]),
        PtxRegDecl::bank(PtxType::F32, "%f_s", 64),
        PtxRegDecl::bank(PtxType::F32, "%f_p", if spec.softcap { 8 } else { 64 }),
        PtxRegDecl::named(PtxType::F32, &[
            "%f_st_lse", "%f_st_lse1", "%f_st_d", "%f_st_d1", "%f_scale", "%f_scale_ln",
            "%f_cap", "%f_sc_z", "%f_sc_e", "%f_sc_den", "%f_t", "%f_tmp",
        ]),
    ]);
    if spec.keeps_tail() {
        reg_decls.push(PtxRegDecl::bank(PtxType::B64, "%rd_lt", 4));
    }
    if spec.softcap {
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_dp", 16),
            PtxRegDecl::bank(PtxType::F32, "%f_dcap", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_l", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_d", 8),
        ]);
        if spec.keeps_tail() {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_lt", 8));
        }
    }
    blackwell_bwd_ptx_kernel(spec, threads_per_block, None, true, reg_decls, body)
}

// ================================================================================================
// 2. 1-CTA 2-WG (`256t`, `208/40`) Warp-Specialized `BackwardDq` (`dO`-in-TMEM `3K + 2V` ring)
//    + Compact General-Surface `BackwardDq`
// ================================================================================================

const DQWS_HDR_BYTES: u32 = 2048;
const DQWS_HELD_BAR: u32 = 0;
const DQWS_DO_READY_BAR: u32 = 8;
const DQWS_S_FULL_BAR: u32 = 16;
const DQWS_DP_FULL_BAR: u32 = 24;
const DQWS_DS_FULL_BAR: u32 = 32;
const DQWS_DQ_DONE_BAR: u32 = 40;
const DQWS_K_FULL_OFF: u32 = 48;    // 3 stages (48, 56, 64)
const DQWS_K_EMPTY_OFF: u32 = 72;   // 3 stages (72, 80, 88)
const DQWS_V_FULL_OFF: u32 = 96;    // 2 stages (96, 104)
const DQWS_V_EMPTY_OFF: u32 = 112;  // 2 stages (112, 120)
const DQWS_TMEM_SLOT_OFF: u32 = 128;
const DQWS_STAGE_KV_OFF: u32 = 132; // 3 x u32 (132, 136, 140)
const DQWS_S_KV_OFF: u32 = 144;     // 1 x u32
const DQWS_SLOTS_OFF: u32 = 152;    // 8 warps x 8 B = 64 B

/// Verified physical SMEM layout for WS `dO`-in-TMEM `3K + 2V` `BackwardDq`.
#[derive(Debug, Clone, Copy)]
pub(super) struct DqWsSmemLayout {
    pub q_off: u32,
    pub overlay_off: u32,
    pub v_ring_off: u32,
    pub k_bytes: u32,
}

/// Whether `spec` runs the warp-specialized 2-WG (`256t`, `dO`-in-TMEM, `3K+2V` ring) `BackwardDq` path.
pub(crate) fn blackwell_ws_dq_for(spec: &AttentionCodegenSpec, max_smem_bytes: u32) -> Option<(u32, u32)> {
    let Ok((family, _)) = spec.tile_family() else {
        return None;
    };
    let head_cols = spec.head_cols();
    if !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        || spec.direction != attn::AttentionDirection::BackwardDq
        || !matches!(spec.dtype, MmaDType::Bf16)
        || !matches!(spec.swizzle, SwizzleMode::B128)
        || spec.block_q != 128
        || spec.block_kv != 64
        || spec.head_dim != head_cols
        || spec.value_dim != spec.value_cols()
        || head_cols != spec.value_cols()
        || !matches!(head_cols, 64 | 128 | 256)
        || spec.surface.split_grads
        || spec.surface.bias.is_some()
        || spec.surface.dropout.is_some()
        || (spec.surface.output_only && spec.surface.spans.is_some())
        || spec.surface.fill
        || spec.surface.softcap_disallowed_ws_dq(spec.softcap)
        || spec.surface.spans.is_some_and(|s| s.runs > 1 || s.ids)
        || spec.surface.key_id_heads.is_some_and(|n| n > 1)
    {
        return None;
    }
    let q_bytes = 128 * head_cols * 2;
    let k_bytes = 64 * head_cols * 2;
    let overlay_bytes = (5 * k_bytes).max(128 * head_cols * 4);
    let total = DQWS_HDR_BYTES + q_bytes + overlay_bytes;
    let tmem_cols = (head_cols + head_cols / 2 + 128).next_power_of_two().max(32);
    (total <= max_smem_bytes && tmem_cols <= 512).then_some((total, tmem_cols))
}

trait WsDqSurfaceExt {
    fn softcap_disallowed_ws_dq(&self, softcap: bool) -> bool;
}
impl WsDqSurfaceExt for AttentionSurface {
    fn softcap_disallowed_ws_dq(&self, softcap: bool) -> bool {
        softcap
    }
}

/// Constructs and formally verifies the 2-WG (`256t`) `dO`-in-TMEM `3K+2V` `BackwardDq` `TiledProgram`
/// (`PhysicalSmemLayout` proving `dO_init` -> `K(3)+V(2)` -> `dQ_epilogue` overlay safety).
fn verify_dq_ws_tiled_layout(head_cols: u32, target_sm: TargetSm, tmem_columns: u32) -> DqWsSmemLayout {
    let d = u64::from(head_cols);
    let q_bytes = 128 * d * 2;
    let k_bytes = 64 * d * 2;
    let dq_bytes = 128 * d * 4;
    let q_off = u64::from(DQWS_HDR_BYTES);
    let overlay_off = q_off + q_bytes;
    let v_rel = 3 * k_bytes;

    let views = vec![
        TensorView::row_major(0, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(1, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(2, ScalarDType::Bf16, vec![64, d], &["k", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(3, ScalarDType::Bf16, vec![64, d], &["k", "d"], MemorySpace::Gmem, false),
        TensorView::row_major(4, ScalarDType::F32, vec![128, d], &["q", "d"], MemorySpace::Gmem, true),
        TensorView::row_major(5, ScalarDType::U32, vec![u64::from(DQWS_HDR_BYTES) / 4], &["hdr"], MemorySpace::Smem, false),
        TensorView::row_major(6, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Smem, false),
        TensorView::row_major(7, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Smem, false),
        TensorView::row_major(8, ScalarDType::Bf16, vec![64, d], &["k", "d"], MemorySpace::Smem, false),
        TensorView::row_major(9, ScalarDType::Bf16, vec![64, d], &["k", "d"], MemorySpace::Smem, false),
        TensorView::row_major(10, ScalarDType::F32, vec![128, d], &["q", "d"], MemorySpace::Smem, false),
        TensorView::row_major(11, ScalarDType::F32, vec![128, d], &["q", "d"], MemorySpace::Tmem, false),
        TensorView::row_major(12, ScalarDType::Bf16, vec![128, d], &["q", "d"], MemorySpace::Tmem, false),
        TensorView::row_major(13, ScalarDType::F32, vec![128, 64], &["q", "k"], MemorySpace::Tmem, false),
        TensorView::row_major(14, ScalarDType::F32, vec![128, 64], &["q", "k"], MemorySpace::Tmem, false),
        TensorView::row_major(15, ScalarDType::Bf16, vec![128, 64], &["q", "k"], MemorySpace::Tmem, false),
    ];
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Consumer, threads: 128, reg_target: Some(208) },
        RoleSpec { id: 1, kind: RoleKind::Producer, threads: 32, reg_target: Some(40) },
        RoleSpec { id: 2, kind: RoleKind::Consumer, threads: 32, reg_target: Some(40) },
        RoleSpec { id: 3, kind: RoleKind::Producer, threads: 64, reg_target: Some(40) },
    ];
    let barriers = vec![
        BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 4, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 5, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 6, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 7, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let rings = vec![
        RingSpec { id: 0, space: MemorySpace::Smem, stages: 3, bytes_per_stage: k_bytes, full_barrier: 0, empty_barrier: 1, producer_role: 1, consumer_role: 2 },
        RingSpec { id: 1, space: MemorySpace::Smem, stages: 2, bytes_per_stage: k_bytes, full_barrier: 2, empty_barrier: 3, producer_role: 1, consumer_role: 2 },
    ];
    let mut ops = Vec::new();
    let mut atts = BTreeMap::new();
    for b in 0..8u32 {
        ops.push(ScheduleOp::BarrierInit { barrier: b, role: 0 });
    }
    ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: tmem_columns, cta_group: 1, role: 0 });
    // Prologue: Role 1 loads Q & dO_init -> Role 0 copies dO_init SMEM -> TMEM -> signals `do_ready` (`barriers 5 & 7`).
    ops.push(ScheduleOp::GenericStore { dst: 5, space: MemorySpace::Smem, role: 0 });
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 6, ring: None, slot: 0, bytes: q_bytes, role: 1, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 7, ring: None, slot: 0, bytes: q_bytes, role: 1, multicast_mask: 0 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 4, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    ops.push(ScheduleOp::BarrierWait { barrier: 4, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    let do_cp = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 7, dst: 12, ring: None, slot: 0, bytes: q_bytes, role: 0, multicast_mask: 0 });
    atts.insert(
        do_cp,
        TileOpAttachment::TmemSliceSpec {
            src: None,
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: head_cols, logical_columns: head_cols / 2, layout: TmemColumnLayout::Contiguous }),
            product_flags: None,
        },
    );
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 5, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    ops.push(ScheduleOp::BarrierArrive { barrier: 7, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    // Mainloop: Role 1 & Role 2 wait `do_ready`, stream 3K + 2V over dead `dO_init`.
    ops.push(ScheduleOp::BarrierWait { barrier: 5, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::BarrierWait { barrier: 7, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopStart { trip_count_hint: 2, role: 0 });
    ops.push(ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 1 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: k_bytes, masked_drain: false });
    ops.push(ScheduleOp::AsyncCopy { src: 2, dst: 8, ring: Some(0), slot: 0, bytes: k_bytes, role: 1, multicast_mask: 0 });
    ops.push(ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 1 });
    ops.push(ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: true, role: 1 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: k_bytes, masked_drain: false });
    ops.push(ScheduleOp::AsyncCopy { src: 3, dst: 9, ring: Some(1), slot: 0, bytes: k_bytes, role: 1, multicast_mask: 0 });
    ops.push(ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: true, role: 1 });
    ops.push(ScheduleOp::BarrierWait { barrier: 0, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 2 });
    ops.push(ScheduleOp::BarrierWait { barrier: 2, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: false, role: 2 });
    let s_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 6, rhs: 8, acc: 13, m: 128, n: 64, k: head_cols, cta_group: 1, role: 2 });
    atts.insert(
        s_idx,
        TileOpAttachment::TmemSliceSpec {
            src: None,
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: head_cols + head_cols / 2, logical_columns: 64, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((false, true, false, true)),
        },
    );
    let dp_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 12, rhs: 9, acc: 14, m: 128, n: 64, k: head_cols, cta_group: 1, role: 2 });
    atts.insert(
        dp_idx,
        TileOpAttachment::TmemSliceSpec {
            src: Some(TmemSlicePlacement { alloc_id: 0, physical_base: head_cols, logical_columns: head_cols / 2, layout: TmemColumnLayout::Contiguous }),
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: head_cols + head_cols / 2 + 64, logical_columns: 64, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((false, true, false, true)),
        },
    );
    let dq_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 15, rhs: 8, acc: 11, m: 128, n: head_cols, k: 64, cta_group: 1, role: 2 });
    atts.insert(
        dq_idx,
        TileOpAttachment::TmemSliceSpec {
            src: Some(TmemSlicePlacement { alloc_id: 0, physical_base: head_cols + head_cols / 2, logical_columns: 32, layout: TmemColumnLayout::Contiguous }),
            dst: Some(TmemSlicePlacement { alloc_id: 0, physical_base: 0, logical_columns: head_cols, layout: TmemColumnLayout::Contiguous }),
            product_flags: Some((false, false, false, true)),
        },
    );
    ops.push(ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: false, role: 2 });
    ops.push(ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 2 });
    let k_rel_com = ops.len();
    ops.push(ScheduleOp::BarrierArrive { barrier: 1, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    atts.insert(k_rel_com, TileOpAttachment::TcgenCommit { cta_group: 1, multicast_mask: 0 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    ops.push(ScheduleOp::BarrierWait { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::BarrierWait { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    // Epilogue: Role 2 commits `dq_done` (`barrier 6`), Role 0 waits and drains `dQ` over dead `3K+2V` ring.
    ops.push(ScheduleOp::BarrierArrive { barrier: 6, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    ops.push(ScheduleOp::BarrierWait { barrier: 6, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::GenericStore { dst: 10, space: MemorySpace::Smem, role: 0 });
    ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 10, dst: 4, ring: None, slot: 0, bytes: dq_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: tmem_columns, cta_group: 1, role: 0 });

    let layout = PhysicalSmemLayout {
        slabs: vec![SmemOverlaySlab {
            name: "dq_ws_layout".into(),
            align_bytes: 1024,
            members: vec![
                SmemSlabMember { region: SmemRegion::View(5), byte_offset: 0, extent: u64::from(DQWS_HDR_BYTES) },
                SmemSlabMember { region: SmemRegion::View(6), byte_offset: q_off, extent: q_bytes },
                SmemSlabMember { region: SmemRegion::View(7), byte_offset: overlay_off, extent: q_bytes },
                SmemSlabMember { region: SmemRegion::Ring(0), byte_offset: overlay_off, extent: 3 * k_bytes },
                SmemSlabMember { region: SmemRegion::Ring(1), byte_offset: overlay_off + v_rel, extent: 2 * k_bytes },
                SmemSlabMember { region: SmemRegion::View(10), byte_offset: overlay_off, extent: dq_bytes },
            ],
        }],
        compact_tail_packing: true,
    };
    let prog = TiledProgram {
        schedule: KernelSchedule {
            name: format!("dq_ws_d{head_cols}"),
            family: KernelFamily::Attention,
            variant: LaunchVariant::Backward,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [256, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles,
            views,
            barriers,
            rings,
            ops,
            requires_gradient_barrier: false,
        },
        grid_remap: GridRemap::Identity,
        tile_maps: vec![
            ViewTileMap { view_id: 0, global_shape: vec![128, d], mappings: vec![] },
            ViewTileMap { view_id: 1, global_shape: vec![128, d], mappings: vec![] },
            ViewTileMap { view_id: 2, global_shape: vec![64, d], mappings: vec![] },
            ViewTileMap { view_id: 3, global_shape: vec![64, d], mappings: vec![] },
            ViewTileMap { view_id: 4, global_shape: vec![128, d], mappings: vec![] },
        ],
        op_attachments: atts,
        physical_layout: Some(layout),
    };
    let spec_t = rime_facts::catalog::target_for_sm(target_sm).expect("known Blackwell TargetSm");
    let caps = TargetCapabilities::from_target_spec(&spec_t);
    let mut active = std::borrow::Cow::Owned(prog);
    let (_, plan) = TiledProgram::prepare_access(&mut active, caps, |e| format!("{e:?}"), |e| format!("{e:?}"))
        .expect("WS BackwardDq TiledProgram overlay proof must verify");
    let off = |r: SmemRegion| u32::try_from(plan.smem_slab_offsets[&r]).expect("smem offset fits u32");
    DqWsSmemLayout {
        q_off: off(SmemRegion::View(6)),
        overlay_off: off(SmemRegion::Ring(0)),
        v_ring_off: off(SmemRegion::Ring(1)),
        k_bytes: k_bytes as u32,
    }
}

/// Emits Warp 4's 32-lane `spans.bits` visibility check across `tile_tokens` query rows for KV tile
/// starting at `kv_reg` (`block_kv = 64` -> `2` bitmask words/row), setting uniform predicate `%p_bt`.
fn emit_dq_ws_check_kv_tile_bits(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv_reg: &str) {
    let tokens = spec.tile_tokens();
    let q_iters = tokens.div_ceil(32);
    body.extend([
        "mov.u32 %r_bt_any, 0;".into(),
        format!("shr.u32 %r_bt_w0, {kv_reg}, 5;"),
        "mul.wide.u32 %rd_bt_wstride, %r_seq_q, 4;".into(),
    ]);
    for qi in 0..q_iters {
        let base_q = qi * 32;
        body.push("add.u32 %r_bt_q, %r_q, %r_lane;".into());
        if base_q > 0 {
            body.push(format!("add.u32 %r_bt_q, %r_bt_q, {base_q};"));
        }
        body.push("setp.lt.u32 %p_bt_qok, %r_bt_q, %r_seq_q;".into());
        if (qi + 1) * 32 > tokens {
            let rem = tokens - base_q;
            body.extend([
                format!("setp.lt.u32 %p_bt, %r_lane, {rem};"),
                "and.pred %p_bt_qok, %p_bt_qok, %p_bt;".into(),
            ]);
        }
        body.extend([
            "mul.wide.u32 %rd_bt_ptr, %r_bt_w0, %r_seq_q;".into(),
            "cvt.u64.u32 %rd_bt_tmp, %r_bt_q;".into(),
            "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_bt_tmp;".into(),
            "shl.b64 %rd_bt_ptr, %rd_bt_ptr, 2;".into(),
            "add.u64 %rd_bt_ptr, %rd_sf_bits, %rd_bt_ptr;".into(),
        ]);
        for w in 0..2u32 {
            body.extend([
                if w == 0 { "mov.u32 %r_bt_t, %r_bt_w0;".into() } else { "add.u32 %r_bt_t, %r_bt_w0, 1;".into() },
                "setp.lt.u32 %p_bt_ld, %r_bt_t, %r_sf_words;".into(),
                "and.pred %p_bt_ld, %p_bt_ld, %p_bt_qok;".into(),
                "mov.u32 %r_bt_v, 0;".into(),
                "@%p_bt_ld ld.global.u32 %r_bt_v, [%rd_bt_ptr];".into(),
                "or.b32 %r_bt_any, %r_bt_any, %r_bt_v;".into(),
            ]);
            if w == 0 {
                body.push("add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_bt_wstride;".into());
            }
        }
    }
    body.extend([
        "setp.ne.u32 %p_bt, %r_bt_any, 0;".into(),
        "vote.sync.ballot.b32 %r_bt_bal, %p_bt, 0xffffffff;".into(),
        "setp.ne.u32 %p_bt, %r_bt_bal, 0;".into(),
    ]);
}

/// Builds the 2-WG (`256t`, `208/40`) warp-specialized `dO`-in-TMEM `3K + 2V` Blackwell `BackwardDq` kernel.
fn build_blackwell_ws_dq_kernel(spec: &AttentionCodegenSpec, tmem_columns: u32, threads: u32) -> PtxKernel {
    let head_cols = spec.head_cols();
    let lay = verify_dq_ws_tiled_layout(head_cols, spec.target_sm, tmem_columns);
    let do_tmem_off = head_cols;
    let s_tmem_off = head_cols + head_cols / 2;
    let dp_tmem_off = s_tmem_off + 64;
    let skip_bits = spec.surface.spans.is_some_and(|s| s.bits);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let fast_vis = bwd_uses_fast_vis(spec);
    let dq_unmasked = fast_vis && !skip_bits;
    let dq_causal_remap = spec.walk_mask() == AttentionMask::Causal && spec.surface.spans.is_none();

    let wait_cta = |body: &mut Vec<String>, bar_reg: &str, par: &str, tag: &str| {
        body.extend([
            format!("L_DQWS_W_{tag}:"),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [{bar_reg}], {par};"),
            format!("@!%p_done bra L_DQWS_W_{tag};"),
        ]);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, tag: &str| {
        body.push(format!("add.u32 %r_bar, %r_smem32, {off};"));
        wait_cta(body, "%r_bar", par, tag);
    };

    // MMA descriptors & `rime-cute` TiledMmas (`S`: SS 128×64, `dP`: TS 128×64 from `dO` TMEM, `dQ`: TS 128×D from `dS` TMEM).
    let (km_lbo, km_sbo) = swizzle_lbo_sbo(SwizzleMode::B128);
    let km_desc_hi = format!("{:#018x}", encode_tcgen05_smem_desc(0, km_lbo, km_sbo, 0, SwizzleMode::B128));
    let (mn64_lbo, mn64_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 64);
    let mn64_desc_hi = format!("{:#018x}", encode_tcgen05_smem_desc(0, mn64_lbo, mn64_sbo, 0, SwizzleMode::B128));
    let sk_atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, 128, 64, 16, false);
    let dq_atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, 128, head_cols, 16, false);
    let sk_tiled = cute::TiledMma::new(sk_atom, [1, 1, 1], [1, 1, 1]).expect("valid WS BackwardDq SK TiledMma");
    let dq_tiled = cute::TiledMma::new(dq_atom, [1, 1, 1], [1, 1, 1]).expect("valid WS BackwardDq dQ TiledMma");
    let idesc_s = cute::tcgen05_idesc(sk_atom, MmaDType::Bf16, false, false, None);
    let idesc_dq = cute::tcgen05_idesc(dq_atom, MmaDType::Bf16, false, true, None);
    let k_steps = head_cols / 16;

    let emit_s_mma = |body: &mut Vec<String>, k_reg: &str| {
        body.push(format!("mov.u32 %r_idesc, {idesc_s:#010x};"));
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..k_steps {
            let a_off = tma_atom_subtile_offset(128, 128, 32, s);
            let b_off = tma_atom_subtile_offset(64, 128, 32, s);
            let acc = if s == 0 { "%p_acc_zero" } else { "%p_acc_one" };
            attn::emit_smem_desc_step(body, ("%rd_desc_a", &km_desc_hi), ("%r_q_addr", a_off, prev_a), ("%r_step_a", "%rd_tmp"));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &km_desc_hi), (k_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(a_off);
            prev_b = Some(b_off);
            emit_tcgen05_mma_op(body, sk_tiled, None, "%r_tmem_s0", cute::Tcgen05A::SmemDesc("%rd_desc_a"), acc, cute::Tcgen05Kind::F16);
        }
        body.push(format!("add.u32 %r_bar, %r_smem32, {DQWS_S_FULL_BAR};"));
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
    };
    let emit_dp_ts_mma = |body: &mut Vec<String>, v_reg: &str, v_st_reg: &str| {
        body.push(format!("mov.u32 %r_idesc, {idesc_s:#010x};"));
        let mut prev_b = None;
        for s in 0..k_steps {
            let b_off = tma_atom_subtile_offset(64, 128, 32, s);
            let acc = if s == 0 { "%p_acc_zero" } else { "%p_acc_one" };
            body.push(format!("add.u32 %r_mma_a, %r_tmem_do0, {};", s * 8));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &km_desc_hi), (v_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_b = Some(b_off);
            emit_tcgen05_mma_op(body, sk_tiled, None, "%r_tmem_dp0", cute::Tcgen05A::TmemAddr("%r_mma_a"), acc, cute::Tcgen05Kind::F16);
        }
        body.extend([
            format!("mad.lo.u32 %r_bar, {v_st_reg}, 8, %r_smem32;"),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_EMPTY_OFF};"),
        ]);
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
        body.push(format!("add.u32 %r_bar, %r_smem32, {DQWS_DP_FULL_BAR};"));
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
    };
    let emit_dq_ts_mma = |body: &mut Vec<String>, k_reg: &str, k_st_reg: &str| {
        body.push(format!("mov.u32 %r_idesc, {idesc_dq:#010x};"));
        let mut prev_b = None;
        for s in 0..4u32 {
            let b_off = s * 2048;
            let acc = if s == 0 { "%p_acc_dq" } else { "%p_acc_one" };
            body.push(format!("add.u32 %r_mma_a, %r_tmem_s0, {};", s * 8));
            attn::emit_smem_desc_step(body, ("%rd_desc_b", &mn64_desc_hi), (k_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_b = Some(b_off);
            emit_tcgen05_mma_op(body, dq_tiled, None, "%r_tmem_base", cute::Tcgen05A::TmemAddr("%r_mma_a"), acc, cute::Tcgen05Kind::F16);
        }
        body.extend([
            format!("mad.lo.u32 %r_bar, {k_st_reg}, 8, %r_smem32;"),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_EMPTY_OFF};"),
        ]);
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
    };

    let mut body: Vec<String> = Vec::with_capacity(512);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 128;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
    for &(off, cnt) in &[
        (DQWS_HELD_BAR, 1u32),
        (DQWS_DO_READY_BAR, 4),
        (DQWS_S_FULL_BAR, 1),
        (DQWS_DP_FULL_BAR, 1),
        (DQWS_DS_FULL_BAR, 4),
        (DQWS_DQ_DONE_BAR, 1),
        (DQWS_K_FULL_OFF, 1),
        (DQWS_K_FULL_OFF + 8, 1),
        (DQWS_K_FULL_OFF + 16, 1),
        (DQWS_K_EMPTY_OFF, 1),
        (DQWS_K_EMPTY_OFF + 8, 1),
        (DQWS_K_EMPTY_OFF + 16, 1),
        (DQWS_V_FULL_OFF, 1),
        (DQWS_V_FULL_OFF + 8, 1),
        (DQWS_V_EMPTY_OFF, 1),
        (DQWS_V_EMPTY_OFF + 8, 1),
    ] {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], {cnt};"));
    }
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_DQWS_AFTER_ALLOC", &format!("%r_smem32 + {DQWS_TMEM_SLOT_OFF}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_base, [%r_smem32 + {DQWS_TMEM_SLOT_OFF}];"),
        format!("add.u32 %r_tmem_do0, %r_tmem_base, {do_tmem_off};"),
        format!("add.u32 %r_tmem_s0, %r_tmem_base, {s_tmem_off};"),
        format!("add.u32 %r_tmem_dp0, %r_tmem_base, {dp_tmem_off};"),
    ]);
    if dq_causal_remap {
        body.push("ld.param.u32 %r_seq_kv, [seq_kv];".into());
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, true, "%r_q", dq_causal_l2_band(spec));
        body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.tile_tokens()));
    } else {
        emit_bwd_dq_q_origin(&mut body, spec);
    }
    emit_bwd_tma_params(&mut body);
    if dq_causal_remap {
        surface::emit_query_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_query_heads(&mut body, spec);
    }
    surface::emit_surface_setup(&mut body, spec);
    emit_tile_count(&mut body, spec, threads, DQWS_SLOTS_OFF);

    // 2-WG dispatch: WG0 (`warps 0..3`, 208 regs) Compute + Epilogue; WG1 (`warps 4..7`, 40 regs): Warp 4 Load, Warp 5 MMA.
    body.extend([
        "setp.lt.u32 %p_role, %r_warp, 4;".into(),
        "@%p_role bra L_DQWS_COMP;".into(),
        "setmaxnreg.dec.sync.aligned.u32 40;".into(),
        "setp.eq.u32 %p_role, %r_warp, 4;".into(),
        "@%p_role bra L_DQWS_LOAD;".into(),
        "setp.eq.u32 %p_role, %r_warp, 5;".into(),
        "@%p_role bra L_DQWS_MMA;".into(),
        "ret;".into(),
    ]);

    // ---- Role 1: Warp 4 (TMA Load Q/dO -> wait do_ready -> stream 3K + 2V ring with optional sparse-bits filter) ----
    body.extend([
        "L_DQWS_LOAD:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_DQWS_ROLE_EXIT;".into(),
    ]);
    let held_tx = 2 * 128 * head_cols * 2;
    emit_elected_tma_issue(&mut body, "%p_loads", "L_DQWS_HELD_DONE", true, |body| {
        body.extend([
            format!("add.u32 %r_bar, %r_smem32, {DQWS_HELD_BAR};"),
            format!("add.u32 %r_q_addr, %r_smem32, {};", lay.q_off),
            format!("add.u32 %r_do_addr, %r_smem32, {};", lay.overlay_off),
        ]);
        emit_tma_expect_tx(body, "%r_bar", held_tx, false);
        emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
        emit_bwd_tma_load(body, spec, true, MmaDType::Bf16, head_cols, 128, "%r_q_addr", "%rd_tmap_q", ("%r_q", "%r_bid_bh", "%r_q_head"), "%r_bar");
        emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
        emit_bwd_tma_load(body, spec, true, MmaDType::Bf16, head_cols, 128, "%r_do_addr", "%rd_tmap_do", ("%r_q", "%r_bid_bh", "%r_q_head"), "%r_bar");
    });
    wait_off(&mut body, DQWS_DO_READY_BAR, "0", "LD_DOR");
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_act_cnt, 0;".into(),
        "mov.u32 %r_k_st, 0;".into(),
        "mov.u32 %r_k_par, 0;".into(),
        "mov.u32 %r_v_st, 0;".into(),
        "mov.u32 %r_v_par, 0;".into(),
        "L_DQWS_LD_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_DQWS_LD_END;".into(),
        "mad.lo.u32 %r_kv_base, %r_kidx, 64, %r_q0;".into(),
    ]);
    if skip_bits {
        emit_dq_ws_check_kv_tile_bits(&mut body, spec, "%r_kv_base");
        body.push("@!%p_bt bra L_DQWS_LD_SKIP;".into());
    }
    let k_refills = spec.most_tiles() > 3;
    let v_refills = spec.most_tiles() > 2;
    let multi_kv = spec.most_tiles() > 1;
    if k_refills {
        body.extend([
            "setp.lt.u32 %p_done, %r_act_cnt, 3;".into(),
            "@%p_done bra L_DQWS_LD_K_GO;".into(),
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_EMPTY_OFF};"),
            "xor.b32 %r_parity, %r_k_par, 1;".into(),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_parity", "LD_KE");
        body.push("L_DQWS_LD_K_GO:".into());
    }
    if skip_bits {
        body.extend([
            "shl.b32 %r_step_a, %r_k_st, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
            format!("@%p_l0 st.shared.u32 [%r_step_a + {DQWS_STAGE_KV_OFF}], %r_kv_base;"),
            "bar.warp.sync 0xffffffff;".into(),
        ]);
    }
    emit_elected_tma_issue(&mut body, "%p_loads", "L_DQWS_LK_DONE", true, |body| {
        body.extend([
            format!("mad.lo.u32 %r_k_addr, %r_k_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_k_addr, %r_k_addr, {};", lay.overlay_off),
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_FULL_OFF};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        emit_bwd_tma_load(body, spec, false, MmaDType::Bf16, head_cols, 64, "%r_k_addr", "%rd_tmap_k", ("%r_kv_base", "%r_bid_kv", "%r_kv_head"), "%r_bar");
    });
    if v_refills {
        body.extend([
            "setp.lt.u32 %p_done, %r_act_cnt, 2;".into(),
            "@%p_done bra L_DQWS_LD_V_GO;".into(),
            "mad.lo.u32 %r_bar, %r_v_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_EMPTY_OFF};"),
            "xor.b32 %r_parity, %r_v_par, 1;".into(),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_parity", "LD_VE");
        body.push("L_DQWS_LD_V_GO:".into());
    }
    emit_elected_tma_issue(&mut body, "%p_loads", "L_DQWS_LV_DONE", true, |body| {
        body.extend([
            format!("mad.lo.u32 %r_v_addr, %r_v_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_v_addr, %r_v_addr, {};", lay.v_ring_off),
            "mad.lo.u32 %r_bar, %r_v_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_FULL_OFF};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        emit_bwd_tma_load(body, spec, false, MmaDType::Bf16, head_cols, 64, "%r_v_addr", "%rd_tmap_v", ("%r_kv_base", "%r_bid_kv", "%r_kv_head"), "%r_bar");
    });
    body.push("add.u32 %r_act_cnt, %r_act_cnt, 1;".into());
    emit_kf_advance_ring(&mut body, 3, "%r_k_st", "%r_k_par");
    emit_kf_advance_ring(&mut body, 2, "%r_v_st", "%r_v_par");
    if skip_bits {
        body.push("L_DQWS_LD_SKIP:".into());
    }
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_DQWS_LD_LOOP;".into(),
        "L_DQWS_LD_END:".into(),
    ]);
    if skip_bits {
        if spec.most_tiles() >= 3 {
            body.extend([
                "setp.lt.u32 %p_done, %r_act_cnt, 3;".into(),
                "@%p_done bra L_DQWS_LD_SENT_GO;".into(),
                "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {DQWS_K_EMPTY_OFF};"),
                "xor.b32 %r_parity, %r_k_par, 1;".into(),
            ]);
            wait_cta(&mut body, "%r_bar", "%r_parity", "LD_SE");
            body.push("L_DQWS_LD_SENT_GO:".into());
        }
        body.extend([
            "@!%p_l0 bra L_DQWS_ROLE_EXIT;".into(),
            "shl.b32 %r_step_a, %r_k_st, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
            format!("st.shared.u32 [%r_step_a + {DQWS_STAGE_KV_OFF}], 0xFFFFFFFF;"),
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_FULL_OFF};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        ]);
    }
    body.extend(["L_DQWS_ROLE_EXIT:".into(), "ret;".into()]);

    // ---- Role 2: Warp 5 (Detached 32t MMA Issuer: S_0/dP_0 -> non-stop dQ_t -> S_{t+1} -> dP_{t+1}) ----
    body.extend([
        "L_DQWS_MMA:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_DQWS_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_DQWS_MMA_EMPTY;".into(),
        "setp.ne.u32 %p_acc_zero, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.ne.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {};", lay.q_off),
    ]);
    wait_off(&mut body, DQWS_DO_READY_BAR, "0", "MMA_DOR");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_k_st, 0;".into(),
        "mov.u32 %r_k_par, 0;".into(),
        "mov.u32 %r_v_st, 0;".into(),
        "mov.u32 %r_v_par, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
    ]);
    // Prime tile 0 (`S_0` + `dP_0`).
    wait_off(&mut body, DQWS_K_FULL_OFF, "0", "MMA_K0");
    if skip_bits {
        body.extend([
            format!("ld.shared.u32 %r_kv_base, [%r_smem32 + {DQWS_STAGE_KV_OFF}];"),
            format!("st.shared.u32 [%r_smem32 + {DQWS_S_KV_OFF}], %r_kv_base;"),
            "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
            "@!%p_done bra L_DQWS_MMA_K0_GO;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_S_FULL_BAR}];"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DP_FULL_BAR}];"),
            "bra L_DQWS_MMA_EMPTY;".into(),
            "L_DQWS_MMA_K0_GO:".into(),
        ]);
    }
    body.push(format!("add.u32 %r_k_addr, %r_smem32, {};", lay.overlay_off));
    emit_s_mma(&mut body, "%r_k_addr");
    wait_off(&mut body, DQWS_V_FULL_OFF, "0", "MMA_V0");
    body.push(format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_ring_off));
    emit_dp_ts_mma(&mut body, "%r_v_addr", "%r_v_st");
    // Steady-state loop: `dQ_t -> S_{t+1} -> dP_{t+1}` back-to-back in one FIFO stream.
    body.push("L_DQWS_MMA_LOOP:".into());
    wait_off(&mut body, DQWS_DS_FULL_BAR, "%r_par", "MMA_DS");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_k_st, {}, %r_smem32;", lay.k_bytes),
        format!("add.u32 %r_k_addr, %r_k_addr, {};", lay.overlay_off),
    ]);
    emit_dq_ts_mma(&mut body, "%r_k_addr", "%r_k_st");
    body.extend([
        "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
    ]);
    emit_kf_advance_ring(&mut body, 3, "%r_k_st", "%r_k_par");
    emit_kf_advance_ring(&mut body, 2, "%r_v_st", "%r_v_par");
    if multi_kv {
        if !skip_bits {
            body.extend([
                "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
                "@%p_done bra L_DQWS_MMA_FIN;".into(),
            ]);
        }
        body.extend([
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_FULL_OFF};"),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_k_par", "MMA_KN");
        if skip_bits {
            body.extend([
                "shl.b32 %r_step_a, %r_k_st, 2;".into(),
                "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
                format!("ld.shared.u32 %r_kv_base, [%r_step_a + {DQWS_STAGE_KV_OFF}];"),
                format!("st.shared.u32 [%r_smem32 + {DQWS_S_KV_OFF}], %r_kv_base;"),
                "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
                "@!%p_done bra L_DQWS_MMA_KN_GO;".into(),
                format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_S_FULL_BAR}];"),
                format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DP_FULL_BAR}];"),
                "bra L_DQWS_MMA_FIN;".into(),
                "L_DQWS_MMA_KN_GO:".into(),
            ]);
        }
        body.extend([
            format!("mad.lo.u32 %r_k_addr, %r_k_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_k_addr, %r_k_addr, {};", lay.overlay_off),
        ]);
        emit_s_mma(&mut body, "%r_k_addr");
        body.extend([
            "mad.lo.u32 %r_bar, %r_v_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_FULL_OFF};"),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_v_par", "MMA_VN");
        body.extend([
            format!("mad.lo.u32 %r_v_addr, %r_v_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_v_addr, %r_v_addr, {};", lay.v_ring_off),
        ]);
        emit_dp_ts_mma(&mut body, "%r_v_addr", "%r_v_st");
        body.push("bra L_DQWS_MMA_LOOP;".into());
    }
    body.extend([
        "L_DQWS_MMA_FIN:".into(),
        format!("add.u32 %r_bar, %r_smem32, {DQWS_DQ_DONE_BAR};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    body.extend([
        "bra L_DQWS_ROLE_EXIT;".into(),
        "L_DQWS_MMA_EMPTY:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DQ_DONE_BAR}];"),
        "bra L_DQWS_ROLE_EXIT;".into(),
    ]);

    // ---- Role 0: WG0 (`warps 0..3`, 208 regs — copy dO->TMEM once, softmax/dS loop, XOR-swizzled dQ epilogue) ----
    body.extend([
        "L_DQWS_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 208;".into(),
        "mov.u32 %r_local_q, %r_tid;".into(),
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem_dp0;".into(),
        "add.u32 %r_tmem_do_row, %r_tmem_row, %r_tmem_do0;".into(),
        "setp.ne.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_active_q, %r_tid, %r_tid;".into(),
    ]);
    emit_d_rows_base(&mut body, spec);
    let qrow_dq = if spec.packed_heads > 1 {
        body.push("mov.u32 %r_q_row_base, %r_q;".into());
        surface::emit_query_row(&mut body, spec, "0", "%r_local_q")
    } else {
        body.push("add.u32 %r_q_tok, %r_q, %r_local_q;".into());
        surface::query_row(spec, "0")
    };
    body.extend([
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
        "and.pred %p_load_q, %p_active_q, %p_in_q;".into(),
        "mov.f32 %f_lse, 0f00000000;".into(),
        "mov.f32 %f_drow, 0f00000000;".into(),
    ]);
    surface::emit_lse_tail_zero(&mut body, spec, "0");
    body.push("@!%p_load_q bra L_DQWS_ROW_LD;".into());
    surface::emit_stats_row_offset(&mut body, (&qrow_dq.bh, &qrow_dq.tok), "%rd_tmp");
    body.extend(["add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(), "ld.global.f32 %f_lse, [%rd_ptr];".into()]);
    emit_d_row_load(&mut body, spec, "%f_drow");
    surface::emit_lse_tail_load(&mut body, spec, "0");
    body.push("L_DQWS_ROW_LD:".into());
    emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
    emit_gradient_row(&mut body, spec, "0", "%r_q_tok", "DQWS");
    body.extend([
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, 0f{:08X};", std::f32::consts::LN_2.to_bits()),
    ]);
    if spec.surface.output_only {
        match spec.walk_mask() {
            AttentionMask::Full => body.push("setp.le.u32 %p_m2, %r_seq_kv, 1;".into()),
            AttentionMask::Causal => body.extend([
                "setp.le.u32 %p_m2, %r_seq_kv, 1;".into(),
                "setp.eq.u32 %p_mask, %r_q_tok, 0;".into(),
                "or.pred %p_m2, %p_m2, %p_mask;".into(),
            ]),
            AttentionMask::SlidingWindow { window_size: 1 } => {
                body.push("setp.eq.u32 %p_m2, %r_tid, %r_tid;".into());
            }
            AttentionMask::SlidingWindow { window_size } => body.extend([
                "setp.le.u32 %p_m2, %r_seq_kv, 1;".into(),
                "setp.eq.u32 %p_mask, %r_q_tok, 0;".into(),
                "or.pred %p_m2, %p_m2, %p_mask;".into(),
                format!("add.u32 %r_step_a, %r_seq_kv, {};", window_size - 1),
                "setp.ge.u32 %p_mask, %r_q_tok, %r_step_a;".into(),
                "or.pred %p_m2, %p_m2, %p_mask;".into(),
            ]),
        }
        body.push("selp.f32 %f_scale_ln, 0f00000000, %f_scale_ln, %p_m2;".into());
    }
    body.extend([
        "neg.f32 %f_neg_lse, %f_lse;".into(),
        "mov.b64 %rd_dq_sc2, {%f_scale, %f_scale};".into(),
        "mov.b64 %rd_dq_nlse2, {%f_neg_lse, %f_neg_lse};".into(),
        "neg.f32 %f_go_x, %f_drow;".into(),
        "mov.b64 %rd_dq_nd2, {%f_go_x, %f_go_x};".into(),
        "mov.b64 %rd_dq_scln2, {%f_scale_ln, %f_scale_ln};".into(),
    ]);
    if spec.keeps_tail() {
        body.extend([
            "neg.f32 %f_go_x, %f_lse_tail0;".into(),
            "mov.b64 %rd_dq_nlt2, {%f_go_x, %f_go_x};".into(),
        ]);
    }
    body.extend([
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_DQWS_EP;".into(),
    ]);
    // Wait held Q+dO TMA -> copy stationary `dO` SMEM -> TMEM `[do_tmem_off .. +D/2)` via `STTM.x32`, then release `dO` SMEM!
    wait_off(&mut body, DQWS_HELD_BAR, "0", "COMP_HELD");
    let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
    body.extend([
        "mad.lo.u32 %r_do_addr, %r_local_q, 128, %r_smem32;".into(),
        format!("add.u32 %r_do_addr, %r_do_addr, {};", lay.overlay_off),
        "and.b32 %r_swz, %r_local_q, 7;".into(),
        "shl.b32 %r_swz, %r_swz, 4;".into(),
    ]);
    for atom in 0..(head_cols / 64) {
        if atom > 0 {
            cute::emit_tcgen05_wait_st(&mut body);
        }
        let a_off = atom * 16_384;
        for v in 0..8u32 {
            let off = v * 16;
            if off == 0 {
                body.push("add.u32 %r_p_off, %r_do_addr, %r_swz;".into());
            } else {
                body.extend([
                    format!("xor.b32 %r_step_a, %r_swz, {off};"),
                    "add.u32 %r_p_off, %r_do_addr, %r_step_a;".into(),
                ]);
            }
            let addr = if a_off == 0 { "%r_p_off".into() } else { format!("%r_p_off + {a_off}") };
            body.push(format!("ld.shared.v4.b32 {{{}}}, [{addr}];", regs_range("%r_p", v * 4, 4)));
        }
        body.push(format!("add.u32 %r_tmem_col, %r_tmem_do_row, {};", atom * 32));
        cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref);
    }
    cute::emit_tcgen05_wait_st(&mut body);
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "fence.proxy.async.shared::cta;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DO_READY_BAR}];"),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_DQWS_COMP_LOOP:".into(),
    ]);
    if !skip_bits {
        body.extend([
            "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
            "@%p_done bra L_DQWS_EP;".into(),
        ]);
    }
    wait_off(&mut body, DQWS_S_FULL_BAR, "%r_par", "COMP_S");
    wait_off(&mut body, DQWS_DP_FULL_BAR, "%r_par", "COMP_DP");
    body.push("tcgen05.fence::after_thread_sync;".into());
    if skip_bits {
        body.extend([
            format!("ld.shared.u32 %r_kv_base, [%r_smem32 + {DQWS_S_KV_OFF}];"),
            "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
            "@%p_done bra L_DQWS_EP;".into(),
        ]);
    } else {
        body.push("mad.lo.u32 %r_kv_base, %r_kidx, 64, %r_q0;".into());
    }
    surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
    emit_build_tile_vis_mask(&mut body, spec, BwdSkipSmem::of(spec, DQWS_SLOTS_OFF, 128), "DQWS");
    if dq_unmasked {
        emit_bwd_warp_all_vis(&mut body);
    }
    // 2× `LDTM.x32` + dual-FP32 `f32x2` softmax & `dS` + `STTM.x32` packed BF16 `dS` into `[s_tmem_off .. +32)`.
    for half in 0..2u32 {
        let col_base = half * 32;
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", col_base, 32, ("%f_s", 0));
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", col_base, 32, ("%f_dp", 0));
        cute::emit_tcgen05_wait_ld(&mut body);
        for g8 in 0..4u32 {
            let r0 = g8 * 8;
            let c8 = col_base + g8 * 8;
            for p in 0..4u32 {
                let c = r0 + p * 2;
                body.extend([
                    format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1),
                    format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_sc2, %rd_dq_nlse2;"),
                ]);
            }
            if spec.keeps_tail() {
                for p in 0..4u32 {
                    body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_nlt2;"));
                }
            }
            for p in 0..4u32 {
                let c = r0 + p * 2;
                body.push(format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1));
            }
            for i in 0..8u32 {
                body.push(format!("{ex2} %f_s{}, %f_s{};", r0 + i, r0 + i));
            }
            for p in 0..4u32 {
                let c = r0 + p * 2;
                body.extend([
                    format!("mov.b64 %rd_v{p}, {{%f_dp{c}, %f_dp{}}};", c + 1),
                    format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_nd2;"),
                ]);
            }
            if dq_unmasked {
                body.push(format!("@%p_vm bra L_DQWS_NM_{half}_{g8};"));
            }
            for i in 0..8u32 {
                let col = c8 + i;
                let s = format!("%f_s{}", r0 + i);
                if !fast_vis {
                    body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                }
                let stands = emit_bwd_col_vis(&mut body, spec, col, &s);
                body.push(format!("selp.f32 {s}, {s}, 0f00000000, {stands};"));
            }
            if dq_unmasked {
                body.push(format!("L_DQWS_NM_{half}_{g8}:"));
            }
            for p in 0..4u32 {
                let c0 = r0 + p * 2;
                let c1 = c0 + 1;
                body.extend([
                    format!("mov.b64 %rd_dq_t, {{%f_s{c0}, %f_s{c1}}};"),
                    format!("mul.rn.f32x2 %rd_v{p}, %rd_dq_t, %rd_v{p};"),
                    format!("mul.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_scln2;"),
                    format!("setp.eq.f32 %p_m2, %f_s{c0}, 0f00000000;"),
                    format!("setp.eq.f32 %p_mask, %f_s{c1}, 0f00000000;"),
                    format!("mov.b64 {{%f_s{c0}, %f_s{c1}}}, %rd_v{p};"),
                    format!("selp.f32 %f_s{c0}, 0f00000000, %f_s{c0}, %p_m2;"),
                    format!("selp.f32 %f_s{c1}, 0f00000000, %f_s{c1}, %p_mask;"),
                    format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{c1}, %f_s{c0};", half * 16 + g8 * 4 + p),
                ]);
            }
        }
    }
    cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_s_row", &r_p32_ref);
    cute::emit_tcgen05_wait_st(&mut body);
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DS_FULL_BAR}];"),
        "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_DQWS_COMP_LOOP;".into(),
    ]);

    // Epilogue: wait `dq_done_bar`, drain `dQ` [0..D) into XOR-swizzled overlay SMEM, free TMEM, warp-coalesced RoPE+write.
    body.push("L_DQWS_EP:".into());
    wait_off(&mut body, DQWS_DQ_DONE_BAR, "0", "COMP_DONE");
    let pitch = 4 * head_cols;
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "fence.proxy.async.shared::cta;".into(),
        "add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem_base;".into(),
        format!("add.u32 %r_go_stage, %r_smem32, {};", lay.overlay_off),
        format!("mad.lo.u32 %r_go_row0, %r_local_q, {pitch}, %r_go_stage;"),
        "and.b32 %r_swz, %r_local_q, 7;".into(),
        "shl.b32 %r_swz, %r_swz, 4;".into(),
    ]);
    let drained = emit_tmem_double_buf_drain(
        &mut body, "%r_tmem_dq_row", (0, head_cols, 32),
        [("%f_s", 0), ("%f_dp", 0)], Some("%p_acc_dq"), "DQWS_EP",
        |body, col_base, step, (bank, off), _| {
            for c in (0..step).step_by(4) {
                let byte_off = 4 * (col_base + c);
                body.extend([
                    format!("xor.b32 %r_go_t, %r_swz, {byte_off};"),
                    "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                    format!("st.shared.v4.f32 [%r_go_t], {};", lanes_of_four(bank, off + c)),
                ]);
            }
        },
        |body, _| {
            body.extend((0..4).map(|c| format!("mov.f32 %f_s{c}, 0f00000000;")));
            for col in (0..head_cols).step_by(4) {
                let byte_off = 4 * col;
                body.extend([
                    format!("xor.b32 %r_go_t, %r_swz, {byte_off};"),
                    "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                    "st.shared.v4.f32 [%r_go_t], {%f_s0, %f_s1, %f_s2, %f_s3};".into(),
                ]);
            }
        },
    );
    let drained = drained.unwrap_or(body.len());
    let free = vec![
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.sync 1, 128;".into(),
        "@!%p_alloc bra L_DQWS_FREED;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_base, {tmem_columns};"),
        "L_DQWS_FREED:".into(),
    ];
    body.splice(drained..drained, free);
    emit_dq_base(&mut body, spec);
    emit_staged_grads_bar(
        &mut body, spec, Side::Query,
        ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"),
        spec.block_q, 128, "barrier.sync 1, 128;", true,
    );
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("barrier.sync 1, 128;"));

    let mut reg_decls = surface::surface_registers(spec, &["0"]);
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(staged_grad_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(dq_causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &[
            "%p_l0", "%p_w0", "%p_alloc", "%p_role", "%p_done", "%p_loads", "%p_active_q",
            "%p_acc_zero", "%p_acc_one", "%p_acc_dq", "%p_in_q", "%p_load_q", "%p_mask", "%p_m2",
            "%p_vm", "%p_wrap", "%p_bt", "%p_bt_qok", "%p_bt_ld", "%p_kv_uni_doc",
        ]),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_base", "%r_tmem_do0", "%r_tmem_s0", "%r_tmem_dp0", "%r_mma_a", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &[
            "%r_tid", "%r_warp", "%r_lane", "%r_local_q", "%r_smem32", "%r_seq_q", "%r_seq_kv",
            "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok", "%r_q", "%r_q0", "%r_q_end",
            "%r_q_lim", "%r_q_tiles", "%r_q_tok", "%r_tiles", "%r_kidx", "%r_act_cnt",
            "%r_k_st", "%r_k_par", "%r_v_st", "%r_v_par", "%r_par", "%r_parity", "%r_bar",
            "%r_q_addr", "%r_do_addr", "%r_k_addr", "%r_v_addr", "%r_tmem_row", "%r_tmem_dq_row",
            "%r_tmem_s_row", "%r_tmem_dp_row", "%r_tmem_do_row", "%r_tmem_col", "%r_step_a",
            "%r_step_b", "%r_p_off", "%r_swz", "%r_bt_any", "%r_bt_w0", "%r_bt_q", "%r_bt_t",
            "%r_bt_v", "%r_bt_bal", "%r_kv", "%r_kv_end", "%r_q_last", "%r_q_row_base",
            "%r_vm0", "%r_vm1", "%r_vm_lo", "%r_vm_hi", "%r_vm_t", "%r_win_hi", "%r_kv_uni_doc",
        ]),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b", "%rd_dq_sc2", "%rd_dq_nlse2", "%rd_dq_nlt2", "%rd_dq_nd2", "%rd_dq_scln2", "%rd_dq_t"]),
        PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
        PtxRegDecl::named(PtxType::U64, &[
            "%rd_smem", "%rd_tmap_q", "%rd_tmap_k", "%rd_tmap_v", "%rd_tmap_do",
            "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_tmp", "%rd_off", "%rd_ptr",
            "%rd_bt_ptr", "%rd_bt_tmp", "%rd_bt_wstride", "%rd_vm",
        ]),
        PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
        PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
        bwd_blackwell_f32_regs(),
    ]);
    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, false),
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls,
        body: body.into(),
    }
}

/// Dispatches Blackwell `AttentionDirection::BackwardDq` onto the warp-specialized `TiledProgram`
/// `dO`-in-TMEM `3K + 2V` kernel when eligible, else the compact general-surface 1-WG `BackwardDq`.
pub(crate) fn build_blackwell_tiled_dq_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads: u32,
    max_smem_bytes: u32,
) -> PtxKernel {
    if blackwell_ws_dq_for(spec, max_smem_bytes).is_some() {
        return build_blackwell_ws_dq_kernel(spec, tmem_columns, threads);
    }
    build_blackwell_general_dq_kernel(spec, tmem_columns, threads)
}

/// Compact 1-WG general-surface Blackwell `BackwardDq` covering extended surfaces (`split_grads`,
/// `bias`/`bias_grads`, `dropout`, `output_only`, `fill`, `softcap`, `F16`/`F8`, `spans.ids`, `D!=Dv`,
/// `block_q=64`, or non-B128 swizzle).
fn build_blackwell_general_dq_kernel(spec: &AttentionCodegenSpec, tmem_columns: u32, threads: u32) -> PtxKernel {
    let head_cols = spec.head_cols();
    let value_cols = spec.value_cols();
    let ((ring_a, ring_b), (held_a, held_b)) = ring_slots(spec);
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, head_cols, spec.swizzle);
    let halves = spec.surface.split_grads;
    let rows = surface::bias_sums_rows(spec);
    let (held_bar, s_bar, dp_bar, dq_bar, tmem_slot) = (0u32, 8u32, 16u32, 24u32, 32u32);
    let dq_asym = is_dq_asym_staged(spec);
    let (q_bars_off, v_bar_off) = (64u32, 80u32);
    let slots_off = bwd_blackwell_slots_off(spec);
    let skip_smem = BwdSkipSmem::of(spec, slots_off, threads);
    let (held_off, q_off) = (skip_smem.k_off, skip_smem.k_off + held_a + held_b);
    let ds_off = q_off + spec.stages * (ring_a + ring_b);
    let ds_tmem = dq_packs_ds_in_tmem(NvidiaIsaFamily::BlackwellTcgen05Tmem, spec.dtype, spec.block_kv, head_cols);
    let half_tile = align_up(spec.dtype.checked_tile_bytes(spec.block_q * value_cols).unwrap_or(0), 1024);
    let x16_chunks = spec.block_kv / 16;
    let (s_tmem_off, ds_tmem_off, dq_tmem_off) = match spec.single_visit() {
        Some(one) => (0, 0, one.dq),
        None => (head_cols, head_cols + 2 * spec.block_kv, 0),
    };
    let dp_tmem_off = s_tmem_off + spec.block_kv;

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "setp.eq.u32 %p_mma, %r_tid, 32;".into(),
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_dq, %r_tid, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
    for bar in [held_bar, s_bar, dp_bar, dq_bar] {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
    }
    let stage_bars: Vec<u32> = if dq_asym {
        vec![q_bars_off, q_bars_off + 8, v_bar_off]
    } else {
        (0..spec.stages).map(|st| q_bars_off + st * 8).collect()
    };
    for bar in stage_bars {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
    }
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_DQ_AFTER_ALLOC", &format!("%r_smem32 + {tmem_slot}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_base, [%r_smem32 + {tmem_slot}];"),
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem_base;".into(),
        format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_tmem_off};"),
    ]);
    let dq_causal_remap = spec.walk_mask() == AttentionMask::Causal && spec.surface.spans.is_none();
    if dq_causal_remap {
        body.push("ld.param.u32 %r_seq_kv, [seq_kv];".into());
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, true, "%r_q", dq_causal_l2_band(spec));
        body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.tile_tokens()));
    } else {
        emit_bwd_dq_q_origin(&mut body, spec);
    }
    emit_bwd_tma_params(&mut body);
    emit_d_rows_base(&mut body, spec);
    if dq_causal_remap {
        surface::emit_query_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_query_heads(&mut body, spec);
    }
    surface::emit_surface_setup(&mut body, spec);
    emit_softcap_constants(&mut body, spec);
    emit_f16_ds_init(&mut body, spec);
    emit_tcgen05_local_row_map(&mut body, spec.block_q, "%r_tid", "%r_warp", "%r_local_q", "%p_active_q", "%r_lane");
    let qrow_dq = if spec.packed_heads > 1 {
        body.push("mov.u32 %r_q_row_base, %r_q;".into());
        surface::emit_query_row(&mut body, spec, "0", "%r_local_q")
    } else {
        body.push("add.u32 %r_q_tok, %r_q, %r_local_q;".into());
        surface::query_row(spec, "0")
    };
    body.extend([
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
        "and.pred %p_load_q, %p_active_q, %p_in_q;".into(),
        "mov.f32 %f_lse, 0f00000000;".into(),
        "mov.f32 %f_drow, 0f00000000;".into(),
    ]);
    surface::emit_lse_tail_zero(&mut body, spec, "0");
    body.push("@!%p_load_q bra L_DQ_ROW_LOADED;".into());
    surface::emit_stats_row_offset(&mut body, (&qrow_dq.bh, &qrow_dq.tok), "%rd_tmp");
    body.extend(["add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(), "ld.global.f32 %f_lse, [%rd_ptr];".into()]);
    emit_d_row_load(&mut body, spec, "%f_drow");
    surface::emit_lse_tail_load(&mut body, spec, "0");
    body.push("L_DQ_ROW_LOADED:".into());
    emit_gradient_row(&mut body, spec, "0", "%r_q_tok", "DQ");
    surface::emit_row_terms(&mut body, spec, "0");
    if rows {
        body.push("mov.f32 %f_grow0, 0f00000000;".into());
    }
    let held_do_off = held_off + held_a;
    emit_held_query_tiles(&mut body, spec, Some((held_off, held_do_off)), &format!("%r_smem32 + {held_bar}"));
    emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
    if halves {
        body.extend([
            "L_DQ_HELD_HALVES:".into(),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
            "@!%p_done bra L_DQ_HELD_HALVES;".into(),
            format!("add.u32 %r_do_addr, %r_smem32, {held_do_off};"),
            "mov.u32 %r_dhi_addr, %r_do_addr;".into(),
            format!("add.u32 {LO_HALF}, %r_do_addr, {half_tile};"),
        ]);
        emit_halves_tiles(&mut body, spec, ("%r_do_addr", "%r_dhi_addr", LO_HALF), threads, "DQH", (false, true));
    }
    let dq_dp_family = |b_off: u32| DpFamily::Tcgen05 {
        bar_off: dp_bar,
        a_off: held_do_off,
        a_lo_off: if halves { held_do_off + half_tile } else { 0 },
        b_off,
        dst_off: dp_tmem_off,
    };
    let skip = bwd_skips_bits(spec);
    let active = skip.then_some(skip_smem.active_q_off);
    let stride = ring_a + ring_b;
    let v_off = q_off + 2 * ring_a;
    let k_stages = if dq_asym { 2 } else { spec.stages };
    let k_stride = if dq_asym { ring_a } else { stride };
    emit_tile_count(&mut body, spec, threads, slots_off);
    body.extend([
        "mov.u32 %r_iter_phase, 0;".into(),
        "mov.u32 %r_load_stage, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "mov.u32 %r_v_par, 0;".into(),
        "mov.u32 %r_dq_par, 0;".into(),
        "@!%p_mma bra L_DQ_HELD;".into(),
        "L_DQ_HELD_WAIT:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
        "@!%p_done bra L_DQ_HELD_WAIT;".into(),
        "L_DQ_HELD:".into(),
    ]);
    let load_stage = |body: &mut Vec<String>, done: &str| {
        emit_elected_tma_issue(body, "%p_loads", done, false, |body| {
            body.extend([
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                format!("@!%p_loads bra {done};"),
                format!("mad.lo.u32 %r_load_slot, %r_load_stage, {k_stride}, %r_smem32;"),
                format!("add.u32 %r_load_slot, %r_load_slot, {q_off};"),
                "mad.lo.u32 %r_load_bar, %r_load_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_load_bar, %r_load_bar, {q_bars_off};"),
            ]);
            if dq_asym {
                emit_single_tile_tma(body, spec, "%r_load_tile", "%r_load_slot", "%r_load_bar", active, SingleTile::K);
            } else {
                body.push(format!("add.u32 %r_load_do, %r_load_slot, {ring_a};"));
                emit_tile_tma(body, spec, "%r_load_tile", ["%r_load_slot", "%r_load_do"], "%r_load_bar", active, None);
            }
            body.extend([
                "add.u32 %r_load_tile, %r_load_tile, 1;".into(),
                "add.u32 %r_load_stage, %r_load_stage, 1;".into(),
                format!("setp.eq.u32 %p_loads, %r_load_stage, {k_stages};"),
                "@%p_loads mov.u32 %r_load_stage, 0;".into(),
            ]);
        });
    };
    let load_v_asym = |body: &mut Vec<String>, tile_reg: &str, tag: &str| {
        emit_elected_tma_issue(body, "%p_loads", &format!("L_DQ_LV_{tag}"), false, |body| {
            body.extend([
                format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
                format!("add.u32 %r_load_bar, %r_smem32, {v_bar_off};"),
            ]);
            emit_single_tile_tma(body, spec, tile_reg, "%r_v_addr", "%r_load_bar", active, SingleTile::V);
        });
    };
    let score_tile = |body: &mut Vec<String>, tag: &str| {
        body.extend([
            "setp.lt.u32 %p_dq_next, %r_kidx, %r_tiles;".into(),
            "and.pred %p_dq_next, %p_dq_next, %p_mma;".into(),
            format!("@!%p_dq_next bra L_DQ_SCORED_{tag};"),
            format!("mad.lo.u32 %r_k_addr, %r_stage, {k_stride}, %r_smem32;"),
            format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
            "mad.lo.u32 %r_dq_nbar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_dq_nbar, %r_dq_nbar, {q_bars_off};"),
            format!("L_DQ_LANDS_{tag}:"),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_dq_nbar], %r_par;".into(),
            format!("@!%p_done bra L_DQ_LANDS_{tag};"),
        ]);
        emit_tcgen05_gemm_issue(
            body, spec.dtype, spec.block_q, spec.block_kv, head_cols,
            false, false, d_swizzle, d_swizzle,
            &[(("%r_smem32", held_off), ("%r_k_addr", 0))], ("%r_tmem_base", s_tmem_off), "%p_acc_zero", s_bar,
        );
        if dq_asym {
            body.extend([
                format!("L_DQ_WV_{tag}:"),
                format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {v_bar_off}], %r_v_par;"),
                format!("@!%p_done bra L_DQ_WV_{tag};"),
                "xor.b32 %r_v_par, %r_v_par, 1;".into(),
            ]);
            emit_dp_product(body, spec, dq_dp_family(v_off), ("%r_smem32", "%r_smem32"), "%r_tmem_base", (0, spec.block_kv));
        } else {
            body.push(format!("add.u32 %r_v_addr, %r_k_addr, {ring_a};"));
            emit_dp_product(body, spec, dq_dp_family(0), ("%r_smem32", "%r_v_addr"), "%r_tmem_base", (0, spec.block_kv));
        }
        body.push(format!("L_DQ_SCORED_{tag}:"));
    };

    let f16_ds = uses_f16_ds_scale(spec);
    let fast_vis = bwd_uses_fast_vis(spec);
    let needs_kv_tok = !fast_vis || spec.surface.bias.is_some() || spec.surface.dropout.is_some();
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let fast_logit = !spec.softcap && spec.surface.bias.is_none() && !spec.surface.fill;
    let emit_dq_tmem_ld = |body: &mut Vec<String>, col_base: u32, bank_off: u32| {
        emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 16, ("%f_s", bank_off));
        emit_tmem_ld_issue_at(body, "%r_tmem_s_row", (dp_tmem_off - s_tmem_off) + col_base, 16, ("%f_dp", bank_off));
    };
    let emit_dq_ds_16 = |body: &mut Vec<String>, col_base: u32, reg_off: u32, accumulate_rows: bool| {
        for c in 0..16u32 {
            let col = col_base + c;
            let (sv, dp) = (format!("%f_s{}", reg_off + c), format!("%f_dp{}", reg_off + c));
            if needs_kv_tok {
                body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
            }
            emit_blackwell_bwd_score_to_prob(body, spec, col, &sv, "%f_p0", fast_logit, true, ex2);
            if spec.surface.dropout.is_some() {
                surface::emit_drop(body, spec, "0", "%r_kv_tok");
                body.push(format!("mul.rn.f32 {dp}, {dp}, %f_drop;"));
            }
            emit_centered(body, spec, "0", col, (&dp, &dp, "%f_drow"));
            body.push(format!("mul.f32 {dp}, %f_p0, {dp};"));
            if accumulate_rows && rows {
                body.extend([format!("selp.f32 %f_g, {dp}, 0f00000000, %p_mask;"), "add.f32 %f_grow0, %f_grow0, %f_g;".into()]);
            }
            if spec.softcap {
                body.push(format!("mul.f32 {dp}, {dp}, %f_dcap;"));
            }
            body.extend([format!("mul.f32 {dp}, {dp}, %f_scale_ln;"), format!("selp.f32 {sv}, {dp}, 0f00000000, %p_mask;")]);
        }
    };

    if skip {
        body.extend([
            "mov.u32 %r_q_tiles_tot, %r_q_tiles;".into(),
            "mov.u32 %r_qchunk, 0;".into(),
            "L_DQ_CHUNK:".into(),
            "setp.ge.u32 %p_q_end, %r_qchunk, %r_q_tiles_tot;".into(),
            "@%p_q_end bra L_DQ_WALKED;".into(),
        ]);
        emit_scan_active_q_chunk(&mut body, spec, skip_smem, "DQ");
        body.extend([
            "setp.eq.u32 %p_q_end, %r_n_active, 0;".into(),
            "@%p_q_end bra L_DQ_CHUNK_NEXT;".into(),
            "mov.u32 %r_q_tiles, %r_n_active;".into(),
            "mov.u32 %r_tiles, %r_n_active;".into(),
        ]);
    }
    body.extend(["mov.u32 %r_load_tile, 0;".into(), "mov.u32 %r_kidx, 0;".into()]);
    for st in 0..k_stages {
        load_stage(&mut body, &format!("L_DQ_PF_{st}"));
    }
    if dq_asym {
        body.extend([
            "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
            "@%p_q_end bra L_DQ_DRAINED;".into(),
        ]);
        load_v_asym(&mut body, "%r_kidx", "P0");
    }
    score_tile(&mut body, "FIRST");
    body.extend([
        "L_DQ_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
        "@%p_q_end bra L_DQ_DRAIN;".into(),
    ]);
    if dq_asym {
        emit_mbarrier_wait_phase(&mut body, dp_bar, "%r_iter_phase", false, "DQ_DP");
        body.extend([
            "add.u32 %r_next_kidx, %r_kidx, 1;".into(),
            "setp.lt.u32 %p_has_next, %r_next_kidx, %r_tiles;".into(),
            "@!%p_has_next bra L_DQ_NOV;".into(),
        ]);
        load_v_asym(&mut body, "%r_next_kidx", "NX");
        body.push("L_DQ_NOV:".into());
    }
    if spec.most_tiles() > 1 {
        body.extend(["setp.eq.u32 %p_q_end, %r_kidx, 0;".into(), "@%p_q_end bra L_DQ_FIRST;".into()]);
        let dq_p = if dq_asym { "%r_dq_par" } else { "%r_iter_phase" };
        emit_mbarrier_wait_phase(&mut body, dq_bar, dq_p, true, "DQ_PREV");
        body.push("tcgen05.fence::after_thread_sync;".into());
        if spec.most_tiles() > k_stages {
            load_stage(&mut body, "L_DQ_REFILL");
        }
        body.push("L_DQ_FIRST:".into());
    }
    body.extend([
        format!("mad.lo.u32 %r_k_addr, %r_stage, {k_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
    ]);
    emit_tile_origin(&mut body, spec, "%r_kidx", ("%r_kv_base", "%r_load_bh", "%r_load_head"), active);
    surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
    emit_cache_tile_key_ids(&mut body, spec, skip_smem, "DQ");
    emit_build_tile_vis_mask(&mut body, spec, skip_smem, "DQ");
    emit_mbarrier_wait_phase(&mut body, s_bar, "%r_iter_phase", false, "DQ_S");
    if !dq_asym {
        emit_mbarrier_wait_phase(&mut body, dp_bar, "%r_iter_phase", false, "DQ_DP");
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
    if fast_logit {
        body.push("neg.f32 %f_neg_lse, %f_lse;".into());
    }
    if f16_ds {
        body.push("mov.f32 %f_ds_max, 0f00000000;".into());
        emit_dq_tmem_ld(&mut body, 0, 0);
        for chunk in 0..x16_chunks {
            let cur_off = (chunk % 2) * 16;
            cute::emit_tcgen05_wait_ld(&mut body);
            if chunk + 1 < x16_chunks {
                emit_dq_tmem_ld(&mut body, (chunk + 1) * 16, ((chunk + 1) % 2) * 16);
            }
            emit_dq_ds_16(&mut body, chunk * 16, cur_off, false);
            for c in 0..16u32 {
                body.extend([format!("abs.f32 %f_ds_tmp, %f_s{};", cur_off + c), "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into()]);
            }
        }
        body.extend(["selp.f32 %f_ds_max, %f_ds_max, 0f00000000, %p_load_q;".into(), format!("add.u32 %r_ds_w, %r_smem32, {slots_off};")]);
        emit_f16_ds_reduce_and_grow(&mut body, "%r_warp", threads / 32, "%r_ds_w", |b, _| b.push("bar.sync 0;".into()), "BWDQ", |b| {
            b.extend(["add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem_base;".into(), format!("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, {dq_tmem_off};")]);
            emit_tmem_rescale_f16_ds(b, "%r_tmem_dq_row", head_cols, "%p_acc_dq", "BWDQ");
        });
    }
    if !ds_tmem {
        body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
    }
    emit_dq_tmem_ld(&mut body, 0, 0);
    for chunk in 0..x16_chunks {
        let col_base = chunk * 16;
        let cur_off = (chunk % 2) * 16;
        cute::emit_tcgen05_wait_ld(&mut body);
        if chunk + 1 < x16_chunks {
            emit_dq_tmem_ld(&mut body, (chunk + 1) * 16, ((chunk + 1) % 2) * 16);
        }
        emit_dq_ds_16(&mut body, col_base, cur_off, true);
        if f16_ds {
            emit_f16_ds_scale_slice(&mut body, "%f_s", cur_off, 16, "%f_ds_inv", &format!("BWDQ_{chunk}"));
        }
        if ds_tmem {
            if chunk > 0 {
                cute::emit_tcgen05_wait_st(&mut body);
            }
            match spec.dtype {
                MmaDType::Bf16 | MmaDType::F16 => {
                    let op = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
                    for i in 0..8u32 {
                        body.push(format!("{op} %r_p{i}, %f_s{}, %f_s{};", cur_off + 2 * i + 1, cur_off + 2 * i));
                    }
                    emit_tmem_st_at(&mut body, "%r_tmem_s_row", (ds_tmem_off - s_tmem_off) + chunk * 8, 8, "%r_p");
                }
                MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
                    let op = if spec.dtype == MmaDType::F8E4M3 { "cvt.rn.satfinite.e4m3x2.f32" } else { "cvt.rn.satfinite.e5m2x2.f32" };
                    for i in 0..8u32 {
                        body.push(format!("{op} %h_p{i}, %f_s{}, %f_s{};", cur_off + 2 * i + 1, cur_off + 2 * i));
                    }
                    for k in 0..4u32 {
                        body.push(format!("mov.b32 %r_p{k}, {{%h_p{}, %h_p{}}};", 2 * k, 2 * k + 1));
                    }
                    emit_tmem_st_at(&mut body, "%r_tmem_s_row", (ds_tmem_off - s_tmem_off) + chunk * 4, 4, "%r_p");
                }
                MmaDType::Tf32 | MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
            }
        } else {
            for half in 0..2u32 {
                emit_store_8_elems_swizzled_at(
                    &mut body, spec.dtype, (true, p_swizzle), spec.block_q, spec.block_kv,
                    "%r_ds_addr", "%r_local_q", col_base + half * 8, "%f_s", cur_off + half * 8, Some("%p_active_q"),
                );
            }
        }
    }
    if ds_tmem {
        cute::emit_tcgen05_wait_st(&mut body);
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);
    if ds_tmem {
        emit_tcgen05_tmem_a_gemm_issue(
            &mut body, spec.dtype, spec.block_q, head_cols, spec.block_kv, d_swizzle,
            ("%r_tmem_base", ds_tmem_off), ("%r_k_addr", 0), ("%r_tmem_base", dq_tmem_off), "%p_acc_dq", dq_bar,
        );
    } else {
        emit_tcgen05_dq_smem_issue(
            &mut body, spec, (p_swizzle, d_swizzle),
            (("%r_smem32", ds_off), ("%r_k_addr", 0)), ("%r_tmem_base", dq_tmem_off), "%p_acc_dq", dq_bar,
        );
    }
    body.extend([
        "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "add.u32 %r_stage, %r_stage, 1;".into(),
        format!("setp.eq.u32 %p_wrap, %r_stage, {k_stages};"),
        "@%p_wrap mov.u32 %r_stage, 0;".into(),
        "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
    ]);
    if dq_asym {
        body.push("xor.b32 %r_iter_phase, %r_iter_phase, 1;".into());
    }
    if spec.most_tiles() > 1 {
        score_tile(&mut body, "NEXT");
    }
    body.extend([
        "bra L_DQ_LOOP;".into(),
        "L_DQ_DRAIN:".into(),
        "setp.eq.u32 %p_q_end, %r_kidx, 0;".into(),
        "@%p_q_end bra L_DQ_DRAINED;".into(),
    ]);
    let dq_last_p = if dq_asym { "%r_dq_par" } else { "%r_iter_phase" };
    emit_mbarrier_wait_phase(&mut body, dq_bar, dq_last_p, true, "DQ_LAST");
    body.extend(["tcgen05.fence::after_thread_sync;".into(), "L_DQ_DRAINED:".into()]);
    if skip {
        body.extend([
            "bar.sync 0;".into(),
            "L_DQ_CHUNK_NEXT:".into(),
            format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
            "bra L_DQ_CHUNK;".into(),
        ]);
    }
    body.extend([
        "L_DQ_WALKED:".into(),
        "L_DQ_HELD_LAST:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
        "@!%p_done bra L_DQ_HELD_LAST;".into(),
    ]);
    if rows {
        surface::emit_bias_grad_row(&mut body, "0", "%r_q_tok", "%f_grow0", "%p_load_q");
    }
    let pitch = query_grads_pitch(head_cols);
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem_base;".into(),
        format!("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, {dq_tmem_off};"),
        format!("add.u32 %r_go_stage, %r_smem32, {held_off};"),
        format!("mad.lo.u32 %r_go_row0, %r_local_q, {pitch}, %r_go_stage;"),
    ]);
    let drained = emit_tmem_double_buf_drain(
        &mut body, "%r_tmem_dq_row", (0, head_cols, 32),
        [("%f_s", 0), ("%f_dp", 0)], Some("%p_acc_dq"), "DQ_EP",
        |body, col_base, step, (bank, off), chunk| {
            if f16_ds {
                emit_f16_ds_scale_slice(body, bank, off, step, "%f_ds_scale", &format!("BWDQ_OUT_{chunk}"));
            }
            for c in (0..step).step_by(4) {
                body.push(format!("@%p_active_q st.shared.v4.f32 [%r_go_row0 + {}], {};", 4 * (col_base + c), lanes_of_four(bank, off + c)));
            }
        },
        |body, done_lbl| {
            body.push(format!("@!%p_active_q bra {done_lbl};"));
            body.extend((0..4).map(|c| format!("mov.f32 %f_s{c}, 0f00000000;")));
            for col in (0..head_cols).step_by(4) {
                body.push(format!("st.shared.v4.f32 [%r_go_row0 + {}], {{%f_s0, %f_s1, %f_s2, %f_s3}};", 4 * col));
            }
        },
    );
    let drained = drained.unwrap_or(body.len());
    insert_tmem_free(&mut body, drained, ("%r_tmem_base", tmem_columns), 1, "%p_alloc");
    emit_dq_base(&mut body, spec);
    emit_staged_grads_bar(
        &mut body, spec, Side::Query,
        ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"),
        spec.block_q, threads, "bar.sync 0;", false,
    );
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("bar.sync 0;"));

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, false),
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: with_query_ring([surface::surface_registers(spec, &["0"]), halves_registers(spec, threads), key_walk_registers(spec), f16_ds_registers(spec), vec![
            PtxRegDecl::named(PtxType::Pred, &[
                "%p_w0", "%p_alloc", "%p_done", "%p_active_q", "%p_acc_zero", "%p_acc_one", "%p_acc_dq",
                "%p_mma", "%p_mma_acc", "%p_mma_k", "%p_in_q", "%p_load_q", "%p_mask", "%p_m2",
                "%p_dq_next", "%p_q_end", "%p_has_next", "%p_kv_uni_doc", "%p_vm",
            ]),
            PtxRegDecl::named(PtxType::U32, &[
                "%r_dq_nbar", "%r_v_par", "%r_dq_par", "%r_next_kidx", "%r_kv_uni_doc",
                "%r_vm0", "%r_vm1", "%r_vm_lo", "%r_vm_hi", "%r_vm_t",
            ]),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 8),
            PtxRegDecl::named(PtxType::B32, &["%r_tmem_base", "%r_tmem_dst", "%r_tmem_a", "%r_idesc", "%r_cvt"]),
            PtxRegDecl::bank(PtxType::B16, "%h_p", 8),
            PtxRegDecl::named(PtxType::B16, &["%h_u0", "%h_u1"]),
            PtxRegDecl::named(PtxType::U32, &[
                "%r_tid", "%r_lane", "%r_local_q", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok",
                "%r_warp", "%r_seq_q", "%r_seq_kv", "%r_q", "%r_q_end", "%r_q_lim", "%r_q_tok",
                "%r_win_hi", "%r_smem32", "%r_k_addr", "%r_v_addr", "%r_q_addr", "%r_do_addr",
                "%r_ds_addr", "%r_tmem_row", "%r_tmem_dq_row", "%r_tmem_s_row", "%r_tmem_dp_row",
                "%r_tmem_ds_row", "%r_tmem_col", "%r_iter_phase", "%r_step_a", "%r_step_b", "%r_p_off", "%r_swz",
            ]),
            PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
            PtxRegDecl::named(PtxType::U64, &[
                "%rd_smem", "%rd_tmap_q", "%rd_tmap_k", "%rd_tmap_v", "%rd_tmap_do",
                "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_vm",
            ]),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_p", if f16_ds { 8 } else { 1 }),
            bwd_blackwell_f32_regs(),
        ], surface::causal_grid_remap_registers(dq_causal_remap)].concat()),
        body: body.into(),
    }
}
