//! Unified `TiledProgram` + `rime-cute` Attention Schedule Verifier & PTX Lowerer.
//!
//! Single source of truth connecting declarative `TiledProgram` schedules
//! (`crate::codegen::attention::programs`) directly to NVIDIA PTX codegen:
//! - Runs `TiledProgram::prepare_access` + `validate_tiled_program_with_access_plan` ONCE on the
//!   authoritative `TiledProgram`, resolving exact `PhysicalSmemLayout` (`SmemOverlaySlab`),
//!   `TmemSliceSpec`, `TcgenCommit`, `TmaTransfer { defer_wait }` + `TmaBulkWait`, and
//!   `TmaAttentionBoxes` (consumed by BOTH `build_attention_formal_abi` and PTX TMA emitters so
//!   TMA descriptor box rows can never drift from emitted loads/reductions).
//! - Lowers Blackwell (`128×128` bwd, `WS BackwardDq`, unified 2-CTA Layout B `PK64` / `5-MMA Pair64Q`)
//!   and Hopper (`FA3` `D ∈ {64, 128, 256}` bwd) directly from the verified `TiledProgram` +
//!   `ScheduleAccessPlan` via `cute::{sync, mma, copy}`.

mod blackwell_bwd;
mod hopper_bwd;

pub(crate) use blackwell_bwd::lower_blackwell_general_dq_kernel;

use std::borrow::Cow;
use std::collections::BTreeMap;

use rime_cute::CopyAtom;
use rime_facts::TargetSm;
use rime_schedule::ir::{
    BarrierId, BarrierSpec, BufferId, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace,
    PrecisionMode, RingId, RingSpec, RoleId, RoleKind, RoleSpec, ScalarDType, ScheduleAccessPlan,
    ScheduleOp, Scope, TargetCapabilities, TensorView,
};
use rime_schedule::physical_layout::{
    PhysicalSmemLayout, SmemOverlaySlab, SmemRegion, SmemSlabMember, TmemSlicePlacement,
};
use rime_schedule::tile_graph::{
    DrainMode, GridAxis, GridRemap, TileDimMap, TileIndexSource, TileOpAttachment, TiledProgram,
    ViewTileMap, validate_tiled_program_with_access_plan,
};

use crate::codegen::attention::{self as attn, AttentionCodegenSpec};
use crate::codegen::cute;
use crate::codegen::ir::{MmaDType, PtxKernel, SwizzleMode};
use crate::codegen::tma::{emit_tma_swizzle, tma_atom_bytes};

// ================================================================================================
// 1. Authoritative `TiledProgram` Builder, Single-Source TMA Box Derivation & Verified Plan
// ================================================================================================

/// TMA descriptor box row counts mechanically derived from a verified [`TiledProgram`]'s typed
/// SMEM tile views (`view.shape[0]`) and shared by BOTH `build_attention_formal_abi` and PTX codegen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct TmaAttentionBoxes {
    pub(crate) q_rows: Option<u32>,
    pub(crate) k_rows: Option<u32>,
    pub(crate) v_rows: Option<u32>,
    pub(crate) do_rows: Option<u32>,
    pub(crate) dq_rows: Option<u32>,
}

/// Physical region handles connecting declarative `TiledProgram` views/rings to the `cute/schedule`
/// attention lowerer so every SMEM offset, TMA box, and TMEM slice comes strictly from ONE plan.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TiledAttentionHandles {
    pub(crate) q_tma_view: Option<BufferId>,
    pub(crate) k_tma_view: Option<BufferId>,
    pub(crate) v_tma_view: Option<BufferId>,
    pub(crate) do_tma_view: Option<BufferId>,
    pub(crate) dq_tma_view: Option<BufferId>,
    pub(crate) k_region: Option<SmemRegion>,
    pub(crate) k_dq_region: Option<SmemRegion>,
    pub(crate) v_region: Option<SmemRegion>,
    pub(crate) q_region: Option<SmemRegion>,
    pub(crate) do_region: Option<SmemRegion>,
    pub(crate) q_col_region: Option<SmemRegion>,
    pub(crate) p_region: Option<SmemRegion>,
    pub(crate) ds_region: Option<SmemRegion>,
    pub(crate) ds_dq_region: Option<SmemRegion>,
    pub(crate) dq_region: Option<SmemRegion>,
    pub(crate) dq_p1_region: Option<SmemRegion>,
    pub(crate) o_overlay_region: Option<SmemRegion>,
}

/// Schedule family lowered by [`lower_tiled_attention_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TiledAttentionKind {
    Blackwell128x128Bwd,
    BlackwellWsDq {
        prod_regs: u32,
        cons_regs: u32,
        hdr_bytes: u32,
    },
    BlackwellPair64qBwd {
        col_stages: u32,
    },
    BlackwellPk64Bwd {
        pk_stages: u32,
        pk_sparse_bits: bool,
    },
    HopperFa3Bwd {
        eff_stages: u32,
    },
    HopperFa3D256Bwd {
        adds_dq: bool,
    },
    BlackwellFwdOverlay,
}

/// One verified, authoritative `TiledProgram` + resolved `ScheduleAccessPlan` + derived
/// `TmaAttentionBoxes` used for planning, ABI derivation, and PTX lowering.
#[derive(Debug, Clone)]
pub(crate) struct VerifiedAttentionProgram {
    pub(crate) kind: TiledAttentionKind,
    pub(crate) access_plan: ScheduleAccessPlan,
    pub(crate) handles: TiledAttentionHandles,
    pub(crate) tma_boxes: TmaAttentionBoxes,
    pub(crate) smem_bytes: u32,
    pub(crate) tmem_columns: u32,
    pub(crate) threads_per_block: u32,
    pub(crate) max_smem_bytes: u32,
}

impl VerifiedAttentionProgram {
    /// Returns the verified physical SMEM byte offset of `region`.
    pub(crate) fn offset(&self, region: SmemRegion) -> u32 {
        u32::try_from(self.access_plan.smem_slab_offsets[&region])
            .expect("verified SMEM slab offset fits u32")
    }

    /// Returns the verified physical SMEM byte offset of an optional handle.
    pub(crate) fn req_offset(&self, region: Option<SmemRegion>) -> u32 {
        self.offset(region.expect("required SMEM region handle present in TiledProgram"))
    }
}

/// Concise builder for typed, formally verified `TiledProgram` attention schedules.
/// Automatically sizes `grid = [cluster_x.max(1), 1, 1]` so cluster launches are always grid-valid.
pub(crate) struct TiledScheduleBuilder {
    name: String,
    variant: LaunchVariant,
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    cta_group: u8,
    roles: Vec<RoleSpec>,
    views: Vec<TensorView>,
    barriers: Vec<BarrierSpec>,
    rings: Vec<RingSpec>,
    ops: Vec<ScheduleOp>,
    atts: BTreeMap<usize, TileOpAttachment>,
    tile_maps: Vec<ViewTileMap>,
}

impl TiledScheduleBuilder {
    pub(crate) fn new(
        name: impl Into<String>,
        variant: LaunchVariant,
        threads: u32,
        cluster_x: u32,
        cta_group: u8,
    ) -> Self {
        let cx = cluster_x.max(1);
        Self {
            name: name.into(),
            variant,
            grid: [cx, 1, 1],
            block: [threads, 1, 1],
            cluster: [cx, 1, 1],
            cta_group,
            roles: Vec::new(),
            views: Vec::new(),
            barriers: Vec::new(),
            rings: Vec::new(),
            ops: Vec::new(),
            atts: BTreeMap::new(),
            tile_maps: Vec::new(),
        }
    }

    pub(crate) fn gmem(&mut self, dtype: ScalarDType, shape: Vec<u64>, axes: &[&str], out: bool) -> BufferId {
        let id = self.views.len() as BufferId;
        let mut global_shape = shape.clone();
        let mut mappings = Vec::new();
        if out && self.grid[0] > 1 {
            let step = shape[0];
            global_shape[0] = step * u64::from(self.grid[0]);
            mappings.push(TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step });
        }
        self.tile_maps.push(ViewTileMap { view_id: id, global_shape, mappings });
        self.views.push(TensorView::row_major(id, dtype, shape, axes, MemorySpace::Gmem, out));
        id
    }

    pub(crate) fn smem(&mut self, dtype: ScalarDType, shape: Vec<u64>, axes: &[&str]) -> BufferId {
        let id = self.views.len() as BufferId;
        self.views.push(TensorView::row_major(id, dtype, shape, axes, MemorySpace::Smem, false));
        id
    }

    pub(crate) fn tmem(&mut self, dtype: ScalarDType, shape: Vec<u64>, axes: &[&str]) -> BufferId {
        let id = self.views.len() as BufferId;
        self.views.push(TensorView::row_major(id, dtype, shape, axes, MemorySpace::Tmem, false));
        id
    }

    pub(crate) fn role(&mut self, kind: RoleKind, threads: u32, reg_target: Option<u32>) -> RoleId {
        let id = self.roles.len() as RoleId;
        self.roles.push(RoleSpec { id, kind, threads, reg_target });
        id
    }

    pub(crate) fn roles<const N: usize>(&mut self, specs: [(RoleKind, u32, Option<u32>); N]) -> [RoleId; N] {
        specs.map(|(k, t, r)| self.role(k, t, r))
    }

    pub(crate) fn bar(&mut self, scope: Scope, expected_arrivals: u32, track_tx_bytes: bool) -> BarrierId {
        let id = self.barriers.len() as BarrierId;
        self.barriers.push(BarrierSpec { id, scope, expected_arrivals, track_tx_bytes });
        id
    }

    pub(crate) fn bars<const N: usize>(&mut self, specs: [(Scope, u32, bool); N]) -> [BarrierId; N] {
        specs.map(|(s, a, tx)| self.bar(s, a, tx))
    }

    pub(crate) fn ring(
        &mut self,
        stages: u32,
        bytes_per_stage: u64,
        full_barrier: BarrierId,
        empty_barrier: BarrierId,
        producer_role: RoleId,
        consumer_role: RoleId,
    ) -> RingId {
        let id = self.rings.len() as RingId;
        self.rings.push(RingSpec {
            id,
            space: MemorySpace::Smem,
            stages,
            bytes_per_stage,
            full_barrier,
            empty_barrier,
            producer_role,
            consumer_role,
        });
        id
    }

    pub(crate) fn init_all_bars(&mut self, role: RoleId) {
        for b in 0..self.barriers.len() as BarrierId {
            self.ops.push(ScheduleOp::BarrierInit { barrier: b, role });
        }
    }

    pub(crate) fn tmem_alloc(&mut self, role: RoleId, columns: u32) {
        self.ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns, cta_group: self.cta_group, role });
    }

    pub(crate) fn tmem_dealloc(&mut self, role: RoleId, columns: u32) {
        self.ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns, cta_group: self.cta_group, role });
    }

    pub(crate) fn cluster_peer_release(&mut self, role: RoleId) {
        self.ops.push(ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role });
    }

    pub(crate) fn loop_start(&mut self, role: RoleId, trip_count_hint: u32) {
        self.ops.push(ScheduleOp::LoopStart { trip_count_hint: u64::from(trip_count_hint), role });
    }

    pub(crate) fn loop_end(&mut self, role: RoleId) {
        self.ops.push(ScheduleOp::LoopEnd { role });
    }

    pub(crate) fn ring_acquire(&mut self, ring: RingId, for_producer: bool, role: RoleId) {
        self.ops.push(ScheduleOp::RingAcquire { ring, slot: 0, phase: 0, for_producer, role });
    }

    pub(crate) fn ring_release(&mut self, ring: RingId, for_producer: bool, role: RoleId) {
        self.ops.push(ScheduleOp::RingRelease { ring, slot: 0, for_producer, role });
    }

    pub(crate) fn bar_arrive(&mut self, barrier: BarrierId, role: RoleId, scope: Scope, tx_bytes: u64) {
        self.ops.push(ScheduleOp::BarrierArrive { barrier, role, scope, slot: 0, tx_bytes, masked_drain: false });
    }

    pub(crate) fn bar_wait(&mut self, barrier: BarrierId, role: RoleId, scope: Scope) {
        self.ops.push(ScheduleOp::BarrierWait { barrier, role, scope, slot: 0, phase: 0 });
    }

    pub(crate) fn tcgen_commit(&mut self, barrier: BarrierId, role: RoleId, scope: Scope, multicast_mask: u16) {
        let idx = self.ops.len();
        self.ops.push(ScheduleOp::BarrierArrive { barrier, role, scope, slot: 0, tx_bytes: 0, masked_drain: false });
        self.atts.insert(idx, TileOpAttachment::TcgenCommit { cta_group: self.cta_group, multicast_mask });
    }

    pub(crate) fn tma_load(&mut self, src: BufferId, dst: BufferId, ring: Option<RingId>, bytes: u64, role: RoleId) {
        self.ops.push(ScheduleOp::AsyncCopy { src, dst, ring, slot: 0, bytes, role, multicast_mask: 0 });
    }

    pub(crate) fn tma_reduce_deferred(&mut self, src: BufferId, dst: BufferId, bytes: u64, role: RoleId) {
        let idx = self.ops.len();
        self.ops.push(ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role, multicast_mask: 0 });
        self.atts.insert(
            idx,
            TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::ReduceAdd, defer_wait: true },
        );
    }

    pub(crate) fn tma_bulk_wait(&mut self, role: RoleId, read_remaining: u8) {
        let idx = self.ops.len();
        self.ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role });
        self.atts.insert(idx, TileOpAttachment::TmaBulkWait { read_remaining });
    }

    pub(crate) fn tmem_copy(&mut self, src: BufferId, dst: BufferId, bytes: u64, role: RoleId, dst_slice: TmemSlicePlacement) {
        let idx = self.ops.len();
        self.ops.push(ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role, multicast_mask: 0 });
        self.atts.insert(idx, TileOpAttachment::TmemSliceSpec { src: None, dst: Some(dst_slice), product_flags: None });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tmem_product(
        &mut self,
        lhs: BufferId,
        rhs: BufferId,
        acc: BufferId,
        (m, n, k): (u32, u32, u32),
        role: RoleId,
        src_slice: Option<TmemSlicePlacement>,
        dst_slice: TmemSlicePlacement,
        flags: (bool, bool, bool, bool),
    ) {
        let idx = self.ops.len();
        self.ops.push(ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group: self.cta_group, role });
        self.atts.insert(
            idx,
            TileOpAttachment::TmemSliceSpec { src: src_slice, dst: Some(dst_slice), product_flags: Some(flags) },
        );
    }

    pub(crate) fn generic_store(&mut self, dst: BufferId, role: RoleId) {
        self.ops.push(ScheduleOp::GenericStore { dst, space: MemorySpace::Smem, role });
    }

    pub(crate) fn gmem_store(&mut self, dst: BufferId, role: RoleId) {
        self.ops.push(ScheduleOp::GenericStore { dst, space: MemorySpace::Gmem, role });
    }

    pub(crate) fn proxy_fence(&mut self, role: RoleId) {
        self.ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role });
    }

    pub(crate) fn init_hdr_and_kv(
        &mut self,
        hdr_s: BufferId,
        stats_role: RoleId,
        k: (BufferId, BufferId, u64),
        v: (BufferId, BufferId, u64),
        load_role: RoleId,
    ) {
        self.generic_store(hdr_s, stats_role);
        self.proxy_fence(stats_role);
        self.tma_load(k.0, k.1, None, k.2, load_role);
        self.tma_load(v.0, v.1, None, v.2, load_role);
    }

    pub(crate) fn tma_ring_load_pair(
        &mut self,
        ring: RingId,
        full_bar: BarrierId,
        scope: Scope,
        role: RoleId,
        q: (BufferId, BufferId, u64),
        do_t: (BufferId, BufferId, u64),
    ) {
        self.ring_acquire(ring, true, role);
        self.bar_arrive(full_bar, role, scope, q.2 + do_t.2);
        self.tma_load(q.0, q.1, Some(ring), q.2, role);
        self.tma_load(do_t.0, do_t.1, Some(ring), do_t.2, role);
        self.ring_release(ring, true, role);
    }

    /// Verifies this schedule + physical SMEM overlay slab through `TiledProgram::prepare_access`
    /// and `validate_tiled_program_with_access_plan`, returning ONE [`VerifiedAttentionProgram`]
    /// whose resolved offsets and `TmaAttentionBoxes` drive both ABI derivation and PTX emission.
    pub(crate) fn finish_verified(
        self,
        kind: TiledAttentionKind,
        slab_name: &str,
        target_sm: TargetSm,
        tmem_columns: u32,
        handles: TiledAttentionHandles,
        members: Vec<SmemSlabMember>,
    ) -> VerifiedAttentionProgram {
        let threads_per_block = self.block[0];
        let prog = TiledProgram {
            schedule: KernelSchedule {
                name: self.name,
                family: KernelFamily::Attention,
                variant: self.variant,
                precision: PrecisionMode::FastDefault,
                grid: self.grid,
                block: self.block,
                cluster: self.cluster,
                cta_group: self.cta_group,
                roles: self.roles,
                views: self.views,
                barriers: self.barriers,
                rings: self.rings,
                ops: self.ops,
                requires_gradient_barrier: false,
            },
            grid_remap: GridRemap::Identity,
            tile_maps: self.tile_maps,
            op_attachments: self.atts,
            physical_layout: Some(PhysicalSmemLayout {
                slabs: vec![SmemOverlaySlab { name: slab_name.into(), align_bytes: 1024, members }],
                compact_tail_packing: true,
            }),
        };
        let spec_t = rime_facts::catalog::target_for_sm(target_sm).expect("known NVIDIA TargetSm");
        let caps = TargetCapabilities::from_target_spec(&spec_t);
        let mut active = Cow::Owned(prog);
        let (_, access_plan) = TiledProgram::prepare_access(&mut active, caps, |e| format!("{e:?}"), |e| format!("{e:?}"))
            .expect("attention TiledProgram physical overlay proof must verify");
        validate_tiled_program_with_access_plan(active.as_ref(), Some(&access_plan))
            .expect("attention TiledProgram tile maps must verify");
        let program = active.into_owned();
        let smem_bytes = u32::try_from(access_plan.physical_smem_bytes.expect("physical layout resolved"))
            .expect("verified SMEM total fits u32");
        let view_rows = |vid: Option<BufferId>| -> Option<u32> {
            let id = vid?;
            let v = program.schedule.views.iter().find(|v| v.id == id)?;
            u32::try_from(*v.shape.first()?).ok()
        };
        let tma_boxes = TmaAttentionBoxes {
            q_rows: view_rows(handles.q_tma_view),
            k_rows: view_rows(handles.k_tma_view),
            v_rows: view_rows(handles.v_tma_view),
            do_rows: view_rows(handles.do_tma_view),
            dq_rows: view_rows(handles.dq_tma_view),
        };
        VerifiedAttentionProgram {
            kind,
            access_plan,
            handles,
            tma_boxes,
            smem_bytes,
            tmem_columns,
            threads_per_block,
            max_smem_bytes: caps.max_smem_bytes as u32,
        }
    }
}

/// Lowers one formally verified [`VerifiedAttentionProgram`] into its target `PtxKernel`.
pub(crate) fn lower_tiled_attention_kernel(
    verified: &VerifiedAttentionProgram,
    spec: &AttentionCodegenSpec,
) -> PtxKernel {
    match verified.kind {
        TiledAttentionKind::Blackwell128x128Bwd => blackwell_bwd::lower_128x128(verified, spec),
        TiledAttentionKind::BlackwellWsDq { prod_regs, cons_regs, hdr_bytes } => {
            blackwell_bwd::lower_ws_dq(verified, spec, prod_regs, cons_regs, hdr_bytes)
        }
        TiledAttentionKind::BlackwellPair64qBwd { col_stages } => {
            blackwell_bwd::lower_pair_64q(verified, spec, col_stages)
        }
        TiledAttentionKind::BlackwellPk64Bwd { pk_stages, pk_sparse_bits } => {
            blackwell_bwd::lower_pk64(verified, spec, pk_stages, pk_sparse_bits)
        }
        TiledAttentionKind::HopperFa3Bwd { eff_stages } => {
            hopper_bwd::lower_fa3_d64_d128(verified, spec, eff_stages)
        }
        TiledAttentionKind::HopperFa3D256Bwd { adds_dq } => {
            hopper_bwd::lower_fa3_d256(verified, spec, adds_dq)
        }
        TiledAttentionKind::BlackwellFwdOverlay => {
            unreachable!("BlackwellFwdOverlay is lowered inline via emit_blackwell_fwd_p64_f32x2 + Q-overlay epilogue")
        }
    }
}

// ================================================================================================
// 2. Unified `cute::{sync, mma, copy}` Attention Lowering Primitives
// ================================================================================================

/// Emits a table of CTA mbarrier initializations `[@pred] mbarrier.init.shared::cta.b64 [smem + off], cnt;`.
pub(crate) fn emit_mbar_init_table(body: &mut Vec<String>, pred: &str, smem_reg: &str, entries: &[(u32, u32)]) {
    for &(off, cnt) in entries {
        cute::emit_mbar_init(body, &format!("{smem_reg} + {off}"), &cnt.to_string(), Some(pred));
    }
}

/// Emits a spinning `mbarrier.try_wait.parity.acquire.{cta,cluster}` loop via `cute::sync`.
pub(crate) fn emit_mbar_wait(
    body: &mut Vec<String>,
    label: &str,
    wait_pred: &str,
    bar_reg: &str,
    parity: &str,
    scope: Scope,
) {
    cute::emit_mbar_try_wait_spin(body, label, wait_pred, bar_reg, parity, scope)
        .expect("CTA/Cluster mbarrier wait");
}

/// Computes `bar_reg = smem_reg + off` and emits a spinning `mbarrier.try_wait.parity` loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_mbar_wait_off(
    body: &mut Vec<String>,
    label: &str,
    wait_pred: &str,
    smem_reg: &str,
    off: u32,
    bar_reg: &str,
    parity: &str,
    scope: Scope,
) {
    body.push(format!("add.u32 {bar_reg}, {smem_reg}, {off};"));
    emit_mbar_wait(body, label, wait_pred, bar_reg, parity, scope);
}

/// Converges a warp and arrives once on CTA mbarrier `smem_reg + off` from lane 0 (`pred_l0`).
pub(crate) fn emit_mbar_arrive_warp(body: &mut Vec<String>, pred_l0: &str, smem_reg: &str, off: u32) {
    cute::emit_warp_sync(body, u32::MAX);
    cute::emit_mbar_arrive(body, &format!("{smem_reg} + {off}"), Scope::Cta, None, Some(pred_l0))
        .expect("CTA mbarrier arrive");
}

/// Emits PTX 8.6+ directional restricted `async::generic` release + `.relaxed.cluster` arrival onto
/// cluster rank 0's peer mbarrier (eliminates `MEMBAR.ALL.GPU` on Blackwell 2-CTA pairs).
pub(crate) fn emit_mbar_arrive_cluster_restricted(body: &mut Vec<String>, bar_reg: &str, peer_u64_reg: &str) {
    body.extend([
        "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;".into(),
        format!("cvt.u64.u32 {peer_u64_reg}, {bar_reg};"),
        format!("mapa.shared::cluster.u64 {peer_u64_reg}, {peer_u64_reg}, 0;"),
        format!("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [{peer_u64_reg}];"),
    ]);
}

/// Returns `(k_major_desc_hi, mn_major_desc_hi)` formatted hex descriptor templates for BF16 `B128`
/// `tcgen05.mma` operands with MN-major `K`-extent `mn_k`.
pub(crate) fn tcgen05_b128_desc_pair(mn_k: u32) -> (String, String) {
    let (km_lbo, km_sbo) = crate::codegen::ir::swizzle_lbo_sbo(SwizzleMode::B128);
    let (mn_lbo, mn_sbo) = crate::codegen::ir::swizzle_mn_major_lbo_sbo(SwizzleMode::B128, mn_k);
    (
        format!("{:#018x}", crate::codegen::ir::encode_tcgen05_smem_desc(0, km_lbo, km_sbo, 0, SwizzleMode::B128)),
        format!("{:#018x}", crate::codegen::ir::encode_tcgen05_smem_desc(0, mn_lbo, mn_sbo, 0, SwizzleMode::B128)),
    )
}

/// Builds a 1-CTA BF16 `128 × n_cols × 16` `tcgen05` `(TiledMma, idesc)` pair.
pub(crate) fn tcgen05_bf16_1cta_spec(n_cols: u32, a_mn: bool, b_mn: bool) -> (cute::TiledMma, u32) {
    let atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, 128, n_cols, 16, false);
    let tiled = cute::TiledMma::new(atom, [1, 1, 1], [1, 1, 1]).expect("valid 1-CTA tcgen05 TiledMma");
    let idesc = cute::tcgen05_idesc(atom, MmaDType::Bf16, a_mn, b_mn, None);
    (tiled, idesc)
}

/// Emits 8× B128-swizzled `v4.{f32,b32}` loads or stores for one 128-byte SMEM row (`32` 32-bit regs).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_b128_smem_v4_row_io(
    body: &mut Vec<String>,
    base_reg: &str,
    swz_reg: &str,
    tmp_swz_reg: &str,
    addr_reg: &str,
    atom_off: u32,
    reg_prefix: &str,
    reg_start: u32,
    ty: &str,
    is_load: bool,
) {
    for v in 0..8u32 {
        let off = v * 16;
        if off == 0 {
            body.push(format!("add.u32 {addr_reg}, {base_reg}, {swz_reg};"));
        } else {
            body.extend([
                format!("xor.b32 {tmp_swz_reg}, {swz_reg}, {off};"),
                format!("add.u32 {addr_reg}, {base_reg}, {tmp_swz_reg};"),
            ]);
        }
        let addr = if atom_off == 0 { addr_reg.to_string() } else { format!("{addr_reg} + {atom_off}") };
        let regs = (reg_start + v * 4..reg_start + v * 4 + 4)
            .map(|r| format!("{reg_prefix}{r}"))
            .collect::<Vec<_>>()
            .join(", ");
        if is_load {
            body.push(format!("ld.shared.v4.{ty} {{{regs}}}, [{addr}];"));
        } else {
            body.push(format!("st.shared.v4.{ty} [{addr}], {{{regs}}};"));
        }
    }
}

/// Emits packed dual-FP32 (`fma.rn.f32x2` / `add.rn.f32x2` + `ex2` + 4-way packed sum) and one
/// wide `STTM.x32` (`%r_p0..31`) for 64 BF16/F16 probabilities starting at score column `col_base`.
pub(crate) fn emit_blackwell_fwd_p64_f32x2(
    body: &mut Vec<String>,
    dtype: MmaDType,
    fused_scale: bool,
    ex2: &str,
    col_base: u32,
    tmem_dst: &str,
) {
    let cvt = if dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    for g8 in 0..8u32 {
        let r0 = col_base + g8 * 8;
        for p in 0..4u32 {
            let c = r0 + p * 2;
            body.push(format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1));
            if fused_scale {
                body.push(format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_s_eff2, %rd_tmp2;"));
            } else {
                body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_tmp2;"));
            }
            body.push(format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1));
        }
        for i in 0..8u32 {
            body.push(format!("{ex2} %f_s{}, %f_s{};", r0 + i, r0 + i));
        }
        for p in 0..4u32 {
            let c = r0 + p * 2;
            let acc = if (p & 1) == 0 { "%rd_rsum0" } else { "%rd_rsum1" };
            body.extend([
                format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1),
                format!("add.rn.f32x2 {acc}, {acc}, %rd_v{p};"),
                format!("{cvt} %r_p{}, %f_s{}, %f_s{c};", g8 * 4 + p, c + 1),
            ]);
        }
    }
    let p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let p32_ref: Vec<&str> = p32.iter().map(String::as_str).collect();
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, tmem_dst, &p32_ref);
}

/// Emits packed `mul.rn.f32x2` TMEM `O` scaling for `step` (16 or 32) registers in `bank[base..]`.
pub(crate) fn emit_f32x2_scale_regs(body: &mut Vec<String>, bank: &str, base: u32, step: u32, scale2_reg: &str) {
    debug_assert!(step.is_multiple_of(2));
    for p in 0..(step / 2) {
        let c = base + p * 2;
        body.extend([
            format!("mov.b64 %rd_v0, {{{bank}{c}, {bank}{}}};", c + 1),
            format!("mul.rn.f32x2 %rd_v0, %rd_v0, {scale2_reg};"),
            format!("mov.b64 {{{bank}{c}, {bank}{}}}, %rd_v0;", c + 1),
        ]);
    }
}

/// Emits one SS (`SMEM × SMEM -> TMEM`) Blackwell `tcgen05.mma` K-step loop via `rime-cute`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tcgen05_ss_kloop(
    body: &mut Vec<String>,
    tiled: cute::TiledMma,
    kind: cute::Tcgen05Kind,
    idesc: u32,
    (a_reg, a_desc_hi, a_offs): (&str, &str, &[u32]),
    (b_reg, b_desc_hi, b_offs): (&str, &str, &[u32]),
    dst_tmem: &str,
    acc0: &str,
    commit_bar_off: Option<u32>,
) {
    debug_assert_eq!(a_offs.len(), b_offs.len());
    body.push(format!("mov.u32 %r_idesc, {idesc:#010x};"));
    let (mut prev_a, mut prev_b) = (None, None);
    for (s, (&a_off, &b_off)) in a_offs.iter().zip(b_offs).enumerate() {
        let acc = if s == 0 { acc0 } else { "%p_acc_one" };
        attn::emit_smem_desc_step(body, ("%rd_desc_a", a_desc_hi), (a_reg, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
        attn::emit_smem_desc_step(body, ("%rd_desc_b", b_desc_hi), (b_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
        prev_a = Some(a_off);
        prev_b = Some(b_off);
        cute::emit_tcgen05_mma(
            body,
            tiled,
            cute::Tcgen05Operands {
                pred: None,
                d_tmem: dst_tmem,
                a: cute::Tcgen05A::SmemDesc("%rd_desc_a"),
                b_desc: "%rd_desc_b",
                idesc_reg: "%r_idesc",
                acc_pred: acc,
                scale_tmem: None,
                kind,
                collector: None,
            },
        );
    }
    if let Some(bar_off) = commit_bar_off {
        let cta_group = match tiled.atom.kind {
            rime_cute::MmaAtomKind::Tcgen05 { cta_group, .. } => cta_group,
            _ => 1,
        };
        body.push(format!("add.u32 %r_bar, %r_smem32, {bar_off};"));
        cute::emit_tcgen05_commit(body, cta_group, None, "%r_bar", None);
    }
}

/// Emits one TS (`TMEM × SMEM -> TMEM`) Blackwell `tcgen05.mma` K-step loop via `rime-cute`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tcgen05_ts_kloop(
    body: &mut Vec<String>,
    tiled: cute::TiledMma,
    kind: cute::Tcgen05Kind,
    idesc: u32,
    (a_tmem_base, a_cols): (&str, &[u32]),
    (b_reg, b_desc_hi, b_offs): (&str, &str, &[u32]),
    dst_tmem: &str,
    acc0: &str,
) {
    debug_assert_eq!(a_cols.len(), b_offs.len());
    body.push(format!("mov.u32 %r_idesc, {idesc:#010x};"));
    let mut prev_b = None;
    for (s, (&col, &b_off)) in a_cols.iter().zip(b_offs).enumerate() {
        let acc = if s == 0 { acc0 } else { "%p_acc_one" };
        body.push(format!("add.u32 %r_mma_a, {a_tmem_base}, {col};"));
        attn::emit_smem_desc_step(body, ("%rd_desc_b", b_desc_hi), (b_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
        prev_b = Some(b_off);
        cute::emit_tcgen05_mma(
            body,
            tiled,
            cute::Tcgen05Operands {
                pred: None,
                d_tmem: dst_tmem,
                a: cute::Tcgen05A::TmemAddr("%r_mma_a"),
                b_desc: "%rd_desc_b",
                idesc_reg: "%r_idesc",
                acc_pred: acc,
                scale_tmem: None,
                kind,
                collector: None,
            },
        );
    }
}

/// Returns whether [`emit_hopper_stmatrix_two_row_tile`] applies to a Hopper TMA-swizzled 16-bit store.
pub(crate) fn can_hopper_stmatrix_two_row(
    dtype: MmaDType,
    swizzle: SwizzleMode,
    tile_kv: u32,
    part: u32,
) -> bool {
    if !matches!(dtype, MmaDType::Bf16 | MmaDType::F16) || !part.is_multiple_of(16) {
        return false;
    }
    let atom = tma_atom_bytes(dtype, swizzle, tile_kv);
    atom >= 32 && ((part * 2).is_multiple_of(atom) || (part * 2) < atom)
}

/// Packs WGMMA Table-139 FP32 fragments into BF16/F16 and stores into TMA-swizzled SMEM via `stmatrix.m8n8.x4`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hopper_stmatrix_two_row_tile(
    body: &mut Vec<String>,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    rows: u32,
    tile_kv: u32,
    (grid_cols, part): (u32, u32),
    dst_base_reg: &str,
    val_prefix: &str,
) {
    let cvt = if dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    let atom = tma_atom_bytes(dtype, swizzle, tile_kv);
    let part_bytes = part * 2;
    let wcol_in_atom = grid_cols > 1 && part_bytes < atom;
    body.extend([
        "sub.u32 %r_fs_atom, %r_local_q, %r_group;".into(),
        "and.b32 %r_swz, %r_lane, 15;".into(),
        "add.u32 %r_fs_atom, %r_fs_atom, %r_swz;".into(),
        format!("mul.lo.u32 %r_fs_atom, %r_fs_atom, {atom};"),
        "shr.u32 %r_swz, %r_lane, 4;".into(),
        "shl.b32 %r_swz, %r_swz, 4;".into(),
        "add.u32 %r_fs_atom, %r_fs_atom, %r_swz;".into(),
    ]);
    if wcol_in_atom {
        body.push(format!("mad.lo.u32 %r_fs_atom, %r_wcol, {part_bytes}, %r_fs_atom;"));
        body.push(format!("mov.u32 %r_fs_col, {dst_base_reg};"));
    } else if grid_cols > 1 {
        let wcol_box = (part_bytes / atom) * rows * atom;
        body.push(format!("mad.lo.u32 %r_fs_col, %r_wcol, {wcol_box}, {dst_base_reg};"));
    } else {
        body.push(format!("mov.u32 %r_fs_col, {dst_base_reg};"));
    }
    let pairs = part / 16;
    for q in 0..pairs {
        let br0 = (2 * q) * 4;
        let br1 = (2 * q + 1) * 4;
        body.extend([
            format!("{cvt} %r_stm0, {val_prefix}{}, {val_prefix}{br0};", br0 + 1),
            format!("{cvt} %r_stm1, {val_prefix}{}, {val_prefix}{};", br0 + 3, br0 + 2),
            format!("{cvt} %r_stm2, {val_prefix}{}, {val_prefix}{br1};", br1 + 1),
            format!("{cvt} %r_stm3, {val_prefix}{}, {val_prefix}{};", br1 + 3, br1 + 2),
        ]);
        let byte_col = q * 32;
        let box_off = (byte_col / atom) * rows * atom;
        let in_atom = byte_col % atom;
        if in_atom == 0 {
            body.push("mov.u32 %r_p_off, %r_fs_atom;".into());
        } else {
            body.push(format!("add.u32 %r_p_off, %r_fs_atom, {in_atom};"));
        }
        emit_tma_swizzle(body, "%r_p_off", "%r_swz", swizzle);
        if box_off == 0 {
            body.push("add.u32 %r_p_off, %r_fs_col, %r_p_off;".into());
        } else {
            body.extend([
                "add.u32 %r_p_off, %r_fs_col, %r_p_off;".into(),
                format!("add.u32 %r_p_off, %r_p_off, {box_off};"),
            ]);
        }
        cute::emit_stmatrix(
            body,
            CopyAtom::StMatrix { matrices: 4, transpose: false },
            "%r_p_off",
            &["%r_stm0", "%r_stm1", "%r_stm2", "%r_stm3"],
        );
    }
}

/// Bank-conflict-free B128-swizzled Hopper WGMMA FP32 `dQ` staging into SMEM (`col0` & `len`
/// multiples of 32 floats = one 128-byte TMA box).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hopper_b128_dq_stage_slice(
    body: &mut Vec<String>,
    bank: &str,
    dq_stage_base: &str,
    block_q: u32,
    col0: u32,
    len: u32,
    reg_g0: u32,
    accumulate: bool,
    f16_ds: bool,
) {
    debug_assert!(col0.is_multiple_of(32) && len.is_multiple_of(32));
    let span = 128u32;
    body.extend([
        format!("mul.lo.u32 %r_dq_line0, %r_local_q, {span};"),
        "shr.u32 %r_dq_y, %r_dq_line0, 3;".into(),
        "and.b32 %r_dq_y, %r_dq_y, 0x70;".into(),
        "shl.b32 %r_dq_at, %r_col_lane, 3;".into(),
        "xor.b32 %r_dq_y, %r_dq_y, %r_dq_at;".into(),
        "and.b32 %r_dq_at, %r_local_q, 1;".into(),
        "setp.ne.u32 %p_dq_odd, %r_dq_at, 0;".into(),
        "shl.b32 %r_dq_at, %r_dq_at, 6;".into(),
        "xor.b32 %r_dq_y, %r_dq_y, %r_dq_at;".into(),
        "xor.b32 %r_dq_y1, %r_dq_y, 64;".into(),
        format!("add.u32 %r_dq_l0, %r_dq_line0, {dq_stage_base};"),
    ]);
    let emit_pair_op = |body: &mut Vec<String>, off: u32, even_a: &str, odd_a: &str, even_b: &str, odd_b: &str| {
        body.extend([
            format!("selp.f32 %f_dq_s0, {even_b}, {even_a}, %p_dq_odd;"),
            format!("selp.f32 %f_dq_s1, {odd_b}, {odd_a}, %p_dq_odd;"),
        ]);
        if accumulate {
            body.push(format!("ld.shared.v2.f32 {{%f_dq_add0, %f_dq_add1}}, [%r_dq_at + {off}];"));
            if f16_ds {
                body.extend([
                    "fma.rn.f32 %f_dq_add0, %f_dq_s0, %f_ds_scale, %f_dq_add0;".into(),
                    "fma.rn.f32 %f_dq_add1, %f_dq_s1, %f_ds_scale, %f_dq_add1;".into(),
                ]);
            } else {
                body.extend([
                    "add.f32 %f_dq_add0, %f_dq_s0, %f_dq_add0;".into(),
                    "add.f32 %f_dq_add1, %f_dq_s1, %f_dq_add1;".into(),
                ]);
            }
            body.push(format!("st.shared.v2.f32 [%r_dq_at + {off}], {{%f_dq_add0, %f_dq_add1}};"));
        } else if f16_ds {
            body.extend([
                "mul.f32 %f_dq_add0, %f_dq_s0, %f_ds_scale;".into(),
                "mul.f32 %f_dq_add1, %f_dq_s1, %f_ds_scale;".into(),
                format!("st.shared.v2.f32 [%r_dq_at + {off}], {{%f_dq_add0, %f_dq_add1}};"),
            ]);
        } else {
            body.push(format!("st.shared.v2.f32 [%r_dq_at + {off}], {{%f_dq_s0, %f_dq_s1}};"));
        }
    };
    for box_i in 0..(len / 32) {
        let boxed = (col0 / 32 + box_i) * block_q * span;
        let g_box = reg_g0 + box_i * 4;
        for (pair_i, (ga, gb)) in [(0u32, 2u32), (1u32, 3u32)].into_iter().enumerate() {
            let in_xor = pair_i as u32 * 32;
            for (step, y_reg) in [("%r_dq_y", 0u32), ("%r_dq_y1", 1u32)] {
                if in_xor == 0 {
                    body.push(format!("add.u32 %r_dq_at, {step}, %r_dq_l0;"));
                } else {
                    body.extend([
                        format!("xor.b32 %r_dq_at, {step}, {in_xor};"),
                        "add.u32 %r_dq_at, %r_dq_at, %r_dq_l0;".into(),
                    ]);
                }
                let (g_ev, g_od) = if y_reg == 0 { (g_box + ga, g_box + gb) } else { (g_box + gb, g_box + ga) };
                for (row_off, row) in [(0u32, 0u32), (8 * span, 2u32)] {
                    let off = boxed + row_off;
                    emit_pair_op(
                        body,
                        off,
                        &format!("{bank}{}", 4 * g_ev + row),
                        &format!("{bank}{}", 4 * g_ev + row + 1),
                        &format!("{bank}{}", 4 * g_od + row),
                        &format!("{bank}{}", 4 * g_od + row + 1),
                    );
                }
            }
        }
    }
}

/// Bank-conflict-free 2-half dead-`Q`-SMEM coalesced `O` epilogue for Hopper WGMMA forward.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hopper_fwd_coalesced_o_epilogue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    q_off: u32,
    consumer_wgs: u32,
    o_groups: u32,
    lbl_prefix: &str,
) {
    let half_cols = spec.value_dim / 2;
    let half_groups = o_groups / 2;
    let boxes = half_cols / 32;
    let warp_bytes = 16 * half_cols * 4;
    let narrow = spec.narrow_output();
    let out_elem: u32 = if narrow { 2 } else { 4 };
    let cvt_op = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };

    let row0 = attn::surface::query_row(spec, "0");
    let row1 = attn::surface::query_row(spec, "1");
    for (l, inv_l) in [("%f_l0", "%f_inv_l0"), ("%f_l1", "%f_inv_l1")] {
        body.extend([
            format!("setp.eq.f32 %p_zero_l, {l}, 0f00000000;"),
            format!("selp.f32 %f_l_safe, 0f3f800000, {l}, %p_zero_l;"),
        ]);
        attn::surface::emit_reciprocal(body, spec, inv_l, "%f_l_safe");
    }
    if attn::fused_softmax_scale(spec) {
        for m in ["%f_m0", "%f_m1"] {
            body.extend([
                format!("setp.ne.f32 %p_zero_l, {m}, 0fFF800000;"),
                format!("@%p_zero_l mul.f32 {m}, {m}, %f_s_eff;"),
            ]);
        }
    }
    body.push("setp.eq.u32 %p_lse_w, %r_col_lane, 0;".into());
    attn::emit_lse_store_regs(body, spec, &row0, "%f_m0", "%f_l0", &format!("{lbl_prefix}_SKIP_LSE0"));
    attn::emit_lse_store_regs(body, spec, &row1, "%f_m1", "%f_l1", &format!("{lbl_prefix}_SKIP_LSE1"));

    for g in 0..o_groups {
        let b = g * 4;
        body.extend([
            format!("mul.f32 %f_o{b}, %f_o{b}, %f_inv_l0;"),
            format!("mul.f32 %f_o{}, %f_o{}, %f_inv_l0;", b + 1, b + 1),
            format!("mul.f32 %f_o{}, %f_o{}, %f_inv_l1;", b + 2, b + 2),
            format!("mul.f32 %f_o{}, %f_o{}, %f_inv_l1;", b + 3, b + 3),
        ]);
    }
    body.extend([
        format!("barrier.sync 1, {};", 128 * consumer_wgs),
        "ld.param.u64 %rd_out, [ptr_o];".into(),
        "cvta.to.global.u64 %rd_out, %rd_out;".into(),
        "sub.u32 %r_step_a, %r_tid, 128;".into(),
        "shr.u32 %r_step_a, %r_step_a, 5;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_step_a, {warp_bytes}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
        "mad.lo.u32 %r_v_addr, %r_step_a, 16, %r_q_row_base;".into(),
        "shl.b32 %r_step_b, %r_group, 7;".into(),
        "add.u32 %r_col_base, %r_k_addr, %r_step_b;".into(),
        "shl.b32 %r_dq_y, %r_group, 4;".into(),
        "shl.b32 %r_step_a, %r_col_lane, 3;".into(),
        "xor.b32 %r_dq_y, %r_dq_y, %r_step_a;".into(),
        "and.b32 %r_step_a, %r_group, 1;".into(),
        "setp.ne.u32 %p_dq_odd, %r_step_a, 0;".into(),
        "shl.b32 %r_step_a, %r_step_a, 6;".into(),
        "xor.b32 %r_dq_y, %r_dq_y, %r_step_a;".into(),
        "xor.b32 %r_dq_y1, %r_dq_y, 64;".into(),
    ]);

    let lanes_per_row = if narrow { half_cols / 8 } else { half_cols / 4 };
    let rows_per_iter = 32 / lanes_per_row;
    let lpr_shift = lanes_per_row.trailing_zeros();
    let lpr_mask = lanes_per_row - 1;
    let elems_per_lane = if narrow { 8u32 } else { 4u32 };
    let row_tmpl = attn::surface::QueryRow {
        tok: "%r_q_tok".into(),
        pos: "%r_q_tok".into(),
        bh: "%r_bid_bh".into(),
        head: "%r_q_head".into(),
    };

    for half in 0..2u32 {
        if half == 1 {
            cute::emit_warp_sync(body, u32::MAX);
        }
        let col_start = half * half_cols;
        let g_start = half * half_groups;
        for box_i in 0..boxes {
            let boxed = box_i * 2048;
            let g_box = g_start + box_i * 4;
            for (pair_i, (ga, gb)) in [(0u32, 2u32), (1u32, 3u32)].into_iter().enumerate() {
                let in_xor = pair_i as u32 * 32;
                for (y_reg, swap) in [("%r_dq_y", false), ("%r_dq_y1", true)] {
                    if in_xor == 0 {
                        body.push(format!("add.u32 %r_step_a, {y_reg}, %r_col_base;"));
                    } else {
                        body.extend([
                            format!("xor.b32 %r_step_a, {y_reg}, {in_xor};"),
                            "add.u32 %r_step_a, %r_step_a, %r_col_base;".into(),
                        ]);
                    }
                    let (g_ev, g_od) = if !swap { (g_box + ga, g_box + gb) } else { (g_box + gb, g_box + ga) };
                    for (row_off, row) in [(0u32, 0u32), (1024u32, 2u32)] {
                        let off = boxed + row_off;
                        let (ea, oa) = (4 * g_ev + row, 4 * g_ev + row + 1);
                        let (eb, ob) = (4 * g_od + row, 4 * g_od + row + 1);
                        body.extend([
                            format!("selp.f32 %f_s0, %f_o{eb}, %f_o{ea}, %p_dq_odd;"),
                            format!("selp.f32 %f_s1, %f_o{ob}, %f_o{oa}, %p_dq_odd;"),
                            format!("st.shared.v2.f32 [%r_step_a + {off}], {{%f_s0, %f_s1}};"),
                        ]);
                    }
                }
            }
        }
        cute::emit_warp_sync(body, u32::MAX);

        body.extend([
            format!("and.b32 %r_col_cur, %r_lane, {lpr_mask};"),
            format!("shr.u32 %r_row_cur, %r_lane, {lpr_shift};"),
        ]);
        let col_shift = if narrow { 5 } else { 4 };
        body.extend([
            format!("shl.b32 %r_step_b, %r_col_cur, {col_shift};"),
            "shr.u32 %r_step_a, %r_step_b, 7;".into(),
            "and.b32 %r_step_b, %r_step_b, 127;".into(),
            "shl.b32 %r_step_a, %r_step_a, 11;".into(),
            "add.u32 %r_step_a, %r_k_addr, %r_step_a;".into(),
            format!("mul.lo.u32 %r_col_cur, %r_col_cur, {elems_per_lane};"),
            format!("add.u32 %r_col_cur, %r_col_cur, {col_start};"),
            format!("mul.wide.u32 %rd_off, %r_col_cur, {out_elem};"),
        ]);
        for iter in 0..(16 / rows_per_iter) {
            let r_add = iter * rows_per_iter;
            if r_add == 0 {
                body.push("mov.u32 %r_q_r0, %r_row_cur;".into());
            } else {
                body.push(format!("add.u32 %r_q_r0, %r_row_cur, {r_add};"));
            }
            body.extend([
                "add.u32 %r_q_tok, %r_v_addr, %r_q_r0;".into(),
                "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
                "and.b32 %r_q_r1, %r_q_r0, 7;".into(),
                "shl.b32 %r_q_r1, %r_q_r1, 4;".into(),
                "shl.b32 %r_q_r0, %r_q_r0, 7;".into(),
                "add.u32 %r_q_r0, %r_step_a, %r_q_r0;".into(),
                "xor.b32 %r_q_r1, %r_step_b, %r_q_r1;".into(),
                "add.u32 %r_q_r0, %r_q_r0, %r_q_r1;".into(),
            ]);
            if narrow {
                body.extend([
                    "ld.shared.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%r_q_r0];".into(),
                    "xor.b32 %r_q_r0, %r_q_r0, 16;".into(),
                    "ld.shared.v4.f32 {%f_s4, %f_s5, %f_s6, %f_s7}, [%r_q_r0];".into(),
                    format!("{cvt_op} %r_p0, %f_s1, %f_s0;"),
                    format!("{cvt_op} %r_p1, %f_s3, %f_s2;"),
                    format!("{cvt_op} %r_p2, %f_s5, %f_s4;"),
                    format!("{cvt_op} %r_p3, %f_s7, %f_s6;"),
                ]);
            } else {
                body.push("ld.shared.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%r_q_r0];".into());
            }
            let skip_lbl = format!("{lbl_prefix}_HO_SK_{half}_{iter}");
            body.push(format!("@!%p_in_q bra {skip_lbl};"));
            attn::emit_output_row_address(body, spec, &row_tmpl, "%rd_bh_off", "%rd_out");
            body.push("add.u64 %rd_bh_off, %rd_bh_off, %rd_off;".into());
            if narrow {
                body.push("st.global.v4.b32 [%rd_bh_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into());
            } else {
                body.push("st.global.v4.f32 [%rd_bh_off], {%f_s0, %f_s1, %f_s2, %f_s3};".into());
            }
            body.push(format!("{skip_lbl}:"));
        }
    }
}
