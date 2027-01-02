//! Native Hopper/Blackwell hardware TMA (`cp.async.bulk.tensor.{2d,3d,4d}`) and rolling
//! multi-stage ring cursor lowering (`TileOpAttachment::TmaTransfer` & `TileOpAttachment::RingCycle`)
//! for the unified `cute::schedule` pipeline.

use super::{TensorWindow, builder as tb};
use crate::codegen::tma::{TmaCopy, emit_elected_tma_issue, emit_tma_tile_atoms_rolled};
use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use std::collections::{BTreeMap, BTreeSet};

use rime_schedule::ir::{
    BufferId, KernelSchedule, MemorySpace, ScalarDType, ScheduleAccessPlan, ScheduleOp, Scope,
    TargetCapabilities, TensorView,
};
use rime_schedule::tile_graph::{
    DrainMode, GridAxis, TileIndexSource, TileOpAttachment, TiledProgram, ViewTileMap,
};

use super::product::{Products, tmem_drain_layout_segments};
use super::{
    RoleCtx, ScheduleLowerError, TmemSlice, emit_role_guard_enter, emit_role_local_tid,
    emit_role_sync, scalar_elem_bytes,
};
use crate::codegen::abi::{
    FormalTmaExpectation, derive_expected_head_tma_spec, derive_expected_tma_spec_with_dtype,
    swizzle_mode_to_tma_swizzle,
};
use crate::codegen::cute::copy::{TmaClusterMode, TmaCopyMode, emit_tma_copy};
use crate::codegen::cute::sync::{emit_elected_region, emit_mbar_arrive, emit_proxy_fence};
use crate::codegen::cute::{CopyAtom, Tcgen05LdShape, emit_stmatrix, emit_tcgen05_ld, emit_tcgen05_wait_ld};
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType, SwizzleMode};
use crate::codegen::tma::{TmaDataType, emit_tma_swizzle, select_inner_box_swizzle_with_override};

/// Symmetric 2-CTA peer-sliced cluster multicast mode (`cta_group == 1, multicast_mask == 0b11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PeerSliceMcast {
    None,
    /// Split even `num_atoms` across both CTA ranks (`Rank 0: 0..half`, `Rank 1: half..num_atoms`)
    /// with unchanged descriptor box, doubling TMA issue rate with zero branch divergence.
    SplitAtoms,
    /// Split `outer_rows` (`>= 16 && % 16 == 0`) in half across both CTA ranks so each half-plane
    /// preserves 8-row `B128`/`B64`/`B32` swizzle alignment while doubling TMA issue rate.
    SplitOuterRows,
}

/// Derived hardware TMA descriptor contract for one GMEM view bound via `TmaTransfer`.
#[derive(Debug, Clone)]
pub(super) struct TmaViewPlan {
    pub(super) rank: u8,
    pub(super) inner_elems: u32,
    pub(super) outer_rows: u32,
    pub(super) swizzle: SwizzleMode,
    pub(super) data_type: TmaDataType,
    pub(super) atom_bytes: u32,
    pub(super) num_atoms: u32,
    pub(super) atom_elems: u32,
    /// True when an unswizzled row-major SMEM view exceeds one TMA box width (`num_atoms > 1`),
    /// so the descriptor and issue loop emit row-wise `[1, atom_elems]` transfers preserving exact
    /// row-major SMEM row strides instead of atom-major layout.
    pub(super) row_wise: bool,
    /// True for Blackwell 4-CTA `2×2` `cta_group::2` peer-sliced A-multicast (`cluster=[2,2,1]`,
    /// `multicast_mask=0x5`): each N-pair (`npeer = rank >> 1`) loads its disjoint `outer_rows`
    /// half of the `2 * outer_rows`-row atom plane and multicasts it across both pairs.
    pub(super) paired_a_mcast: bool,
    /// Symmetric 2-CTA peer-sliced cluster multicast (`cta_group == 1, multicast_mask == 0b11`).
    pub(super) peer_slice: PeerSliceMcast,
}

impl TmaViewPlan {
    /// Loop counts of the issued copies. A sliced peer supplies
    /// the complementary atoms or rows of the destination tile.
    pub(super) fn issue_shape(&self) -> (u32, u32) {
        let rows = if self.row_wise { self.outer_rows } else { 1 };
        let atoms = if self.peer_slice == PeerSliceMcast::SplitAtoms { self.num_atoms / 2 } else { self.num_atoms };
        (rows, atoms)
    }

    /// Derives the exact `FormalTmaExpectation` matching this descriptor's PTX issue box & swizzle.
    pub(super) fn expectation(&self, param_index: u8) -> Result<FormalTmaExpectation, ScheduleLowerError> {
        let box_rows = if self.row_wise { 1 } else { self.outer_rows };
        if self.rank == 4 {
            let mma_dt = match self.data_type {
                TmaDataType::BFloat16 => MmaDType::Bf16,
                TmaDataType::Float16 => MmaDType::F16,
                TmaDataType::Float32 => MmaDType::Tf32,
                other => {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "4D TMA descriptor does not support {other:?}"
                    )));
                }
            };
            derive_expected_head_tma_spec(param_index, box_rows, self.inner_elems, mma_dt, self.swizzle)
                .map_err(ScheduleLowerError::UnsupportedFeature)
        } else {
            derive_expected_tma_spec_with_dtype(
                param_index,
                self.rank,
                box_rows,
                self.inner_elems,
                self.data_type,
                self.swizzle,
            )
            .map_err(ScheduleLowerError::UnsupportedFeature)
        }
    }
}

/// Active consumer ring binding for a staged SMEM view (either static slot or dynamic `RingCycle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RingBinding {
    pub(super) ring: u32,
    pub(super) slot: u32,
    /// Static byte offset relative to `%r_smem`:
    /// - when `dyn_cycle` is `None`: `ring_base + slot * bps + phys_off`.
    /// - when `dyn_cycle` is `Some(_)`: `ring_base + phys_off` (dynamic stage offset added at runtime).
    pub(super) static_off: u32,
    /// `(loop_depth, stages, bytes_per_stage, outer_k_tiles, tracked_cursor_idx)` when driven by
    /// `TileOpAttachment::RingCycle` (`outer_k_tiles > 0` inside a `PersistentTileLoop`).
    pub(super) dyn_cycle: Option<(u8, u32, u32, u64, Option<usize>)>,
}

impl RingBinding {
    /// Resolve both static scratch placement and a live ring through the
    /// same address. An unplaced view cannot silently point at offset zero.
    pub(super) fn address(self, body: &mut Vec<Line>, dst: &str) {
        if self.dyn_cycle.is_some() {
            emit_ring_stage_offset(body, self, "%r_rstage");
            body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op("%r_rstage"), imm(self.static_off.into())]));
            body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), vreg_op("%r_smem")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op("%r_smem"), imm(self.static_off.into())]));
        }
    }

    pub(super) const fn static_only(static_off: u32) -> Self {
        Self { ring: 0, slot: 0, static_off, dyn_cycle: None }
    }
}

/// Planned TMA descriptors and rolling ring metadata across a `TiledProgram`.
#[derive(Default)]
pub(super) struct TmaSchedulePlan {
    pub(super) views: BTreeMap<BufferId, TmaViewPlan>,
    pub(super) tma_rings: BTreeSet<u32>,
    /// Per-ring resolved `RingCycle` loop depth (shared by `RingAcquire`/`RingRelease`,
    /// `TmaTransfer`, and `TcgenCommit` arriving on that ring's `empty_barrier`).
    pub(super) ring_cycle_depths: BTreeMap<u32, u8>,
    /// Multicast full-cluster masks keyed by ring ID (`cta_group == 1`, `cluster_ctas > 1`).
    pub(super) multicast_rings: BTreeMap<u32, u16>,
    /// 2-CTA multicast rings (`cta_group == 1, multicast_mask == 0b11`) where BOTH CTA ranks
    /// peer-slice the multicast load so BOTH ranks' `empty_barrier` wait for both CTAs.
    pub(super) peer_sliced_mcast_rings: BTreeSet<u32>,
    /// Rings using Blackwell 4-CTA `2×2` `cta_group::2` peer-sliced A-multicast (`cluster=[2,2,1]`).
    pub(super) paired_a_mcast_rings: BTreeSet<u32>,
    pub(super) uses_tma: bool,
    pub(super) uses_ring_cycle: bool,
    /// Single-chunk SMEM staging bytes for direct `Tmem -> Gmem` chunked TMA stores (0 if none).
    pub(super) tmem_tma_stage_bytes: u32,
    /// Whether any `Tmem -> Gmem` TMA store has multiple atoms (eligible for 2× double-buffering).
    pub(super) tmem_tma_multi_atom: bool,
    /// Maximum `atom_elems` loaded per `tcgen05.ld` chunk across `Tmem -> Gmem` TMA stores.
    pub(super) tmem_tma_max_chunk_cols: u32,
    /// GMEM output views written via chunked `Tmem -> Gmem` TMA stores (eligible for 64-row split).
    pub(super) tmem_tma_views: BTreeSet<BufferId>,
    /// Single-chunk SMEM staging bytes for direct Hopper WGMMA `Reg -> Gmem` `stmatrix` TMA stores.
    pub(super) reg_tma_stage_bytes: u32,
    /// Distinct consumer roles owning a `Reg -> Gmem` TMA store (each gets a private staging bank).
    pub(super) reg_tma_roles: BTreeSet<u32>,
    /// Whether any `Reg -> Gmem` TMA store has multiple atoms (eligible for 2× double-buffering).
    pub(super) reg_tma_multi_atom: bool,
    /// Non-zero `k_tiles` when a `TileOpAttachment::PersistentTileLoop` encloses a `RingCycle`.
    pub(super) persistent_k_tiles: u64,
    /// Number of non-power-of-two SMEM rings using zero-div running `(%r_rs{i}, %r_rp{i})` cursors.
    pub(super) tracked_ring_cursors: usize,
    pub(super) uses_explicit_mcast: bool,
}

impl TmaSchedulePlan {
    /// Halves `[128, atom_cols]` `Tmem -> Gmem` TMA store boxes to `[64, atom_cols]` (`8 KiB`
    /// per `B128` chunk) so tight SMEM slack (e.g. `256×384 st=5`, `256×192 st=7`, or half-SMEM
    /// 2-CTA occupancy) still fits `2..=3` overlapped TMA store buffers.
    pub(super) fn downgrade_tmem_tma_to_64_rows(&mut self) {
        if self.tmem_tma_views.is_empty() {
            return;
        }
        let mut max_chunk = 0u32;
        for &vid in &self.tmem_tma_views {
            if let Some(vp) = self.views.get_mut(&vid) {
                if vp.outer_rows == 128 {
                    vp.outer_rows = 64;
                }
                max_chunk = max_chunk.max(vp.outer_rows.saturating_mul(vp.atom_bytes));
            }
        }
        self.tmem_tma_stage_bytes = max_chunk;
    }
}

/// Checks with zero allocations and no grid-size cap whether any cluster in `sched.grid` contains
/// two physical CTA ranks whose remapped grid-driven origin coordinates for `tm` disagree.
fn multicast_origin_varies(
    sched: &KernelSchedule,
    grid_remap: rime_schedule::tile_graph::GridRemap,
    tm: &ViewTileMap,
) -> bool {
    let [gx, gy, _] = sched.grid;
    let [cx, cy, _] = sched.cluster;
    let group_x = match grid_remap {
        rime_schedule::tile_graph::GridRemap::Identity => 1,
        rime_schedule::tile_graph::GridRemap::SwizzleGroup { group_x }
        | rime_schedule::tile_graph::GridRemap::CausalBandPartition { group_x, .. } => group_x.max(1),
    };
    let swizzled_2d = gx > 1 && gy > 1 && group_x > 1 && group_x < gx;
    let cx64 = u64::from(cx.max(1));
    let g64 = u64::from(group_x);
    let gy64 = u64::from(gy);
    let tail_w = u64::from(gx % group_x);
    let panel_tiles = g64 * gy64;
    let ncx = (gx / cx.max(1)).max(1);
    let ncy = (gy / cy.max(1)).max(1);

    tm.mappings.iter().any(|m| {
        let (ax, div) = match m.source {
            TileIndexSource::Grid(ga) => (ga.index(), 1u32),
            TileIndexSource::GridDiv { axis: ga, div } => (ga.index(), div),
            TileIndexSource::GridMod { axis: ga, .. } => {
                return sched.cluster[ga.index()] > 1 || swizzled_2d;
            }
            _ => return false,
        };
        if div == 0 {
            return true;
        }
        let (cdim, gdim) = (sched.cluster[ax], sched.grid[ax]);
        if div >= gdim {
            return false;
        }
        if ax == 2 || !swizzled_2d {
            return cdim > 1 && !div.is_multiple_of(cdim);
        }
        // O(1) sufficient fast path for cluster-aligned 2D swizzle panels.
        let div64 = u64::from(div);
        let fast_ok = if ax == 1 {
            let x_ok = cx <= 1
                || (panel_tiles.is_multiple_of(cx64)
                    && (div64 * g64).is_multiple_of(cx64)
                    && (tail_w == 0 || (div64 * tail_w).is_multiple_of(cx64)));
            let y_ok = cy <= 1 || u64::from(gx).is_multiple_of(panel_tiles);
            x_ok && y_ok
        } else {
            let x_ok = cx <= 1 || (group_x.is_multiple_of(cx) && div.is_multiple_of(cx));
            let y_ok = cy <= 1;
            x_ok && y_ok
        };
        if fast_ok {
            return false;
        }
        // Exact zero-allocation `GridRemap::eval` verification for remaining quotient alignments
        // (e.g. `GridDiv(X, 3)` under `SwizzleGroup(3)` or `GridDiv(Y, 4)` under `cluster=[1,2,1]`).
        let eval_one = |rx: u32, ry: u32| grid_remap.eval(sched.grid, [rx, ry, 0])[ax] / div;
        for byc in 0..ncy {
            let by0 = byc * cy;
            for bxc in 0..ncx {
                let bx0 = bxc * cx;
                let base = eval_one(bx0, by0);
                for dy in 0..cy {
                    for dx in 0..cx {
                        if (dx != 0 || dy != 0) && eval_one(bx0 + dx, by0 + dy) != base {
                            return true;
                        }
                    }
                }
            }
        }
        false
    })
}

fn scalar_dtype_to_tma(dt: ScalarDType) -> Result<TmaDataType, ScheduleLowerError> {
    match dt {
        ScalarDType::F32 => Ok(TmaDataType::Float32),
        ScalarDType::Bf16 => Ok(TmaDataType::BFloat16),
        ScalarDType::F16 => Ok(TmaDataType::Float16),
        ScalarDType::F8E4M3 | ScalarDType::F8E5M2 | ScalarDType::I8 => Ok(TmaDataType::Uint8),
        ScalarDType::I32 => Ok(TmaDataType::Int32),
        ScalarDType::U32 => Ok(TmaDataType::Uint32),
        ScalarDType::F64 => Ok(TmaDataType::Float64),
        other => Err(ScheduleLowerError::UnsupportedFeature(format!(
            "TmaTransfer does not support dtype {other:?}"
        ))),
    }
}

impl TmaSchedulePlan {
    pub(super) fn plan(
        prog: &TiledProgram,
        access_plan: &ScheduleAccessPlan,
        caps: TargetCapabilities,
        view_by_id: &BTreeMap<BufferId, &TensorView>,
        products: &Products,
    ) -> Result<Self, ScheduleLowerError> {
        let mut plan = Self::default();
        let sched = &prog.schedule;
        let mut tma_gmem_views: BTreeSet<BufferId> = BTreeSet::new();
        let mut non_tma_gmem_views: BTreeSet<BufferId> = BTreeSet::new();

        for (&op_idx, raw_att) in &prog.op_attachments {
            let Some(att) = raw_att.unwrap_wrappers() else {
                continue;
            };
            if let TileOpAttachment::PersistentTileLoop { k_tiles, .. } = att {
                plan.persistent_k_tiles = *k_tiles;
            }
            if matches!(att, TileOpAttachment::TmaBulkWait { .. }) {
                plan.uses_tma = true;
            }
            if matches!(att, TileOpAttachment::TcgenCommit { multicast_mask, .. } if *multicast_mask != 0) {
                plan.uses_explicit_mcast = true;
            }
            if matches!(
                att,
                TileOpAttachment::RingCycle { .. }
                    | TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(_), .. }
            ) {
                plan.uses_ring_cycle = true;
            }
            let TileOpAttachment::TmaTransfer { .. } = att else {
                continue;
            };
            if !caps.supports_tma {
                return Err(ScheduleLowerError::UnsupportedFeature(
                    "TileOpAttachment::TmaTransfer requires Hopper/Blackwell target with hardware TMA".into(),
                ));
            }
            plan.uses_tma = true;
            let ScheduleOp::AsyncCopy { src, dst, ring, bytes, multicast_mask, .. } = sched.ops[op_idx] else {
                return Err(ScheduleLowerError::UnsupportedFeature(
                    "TmaTransfer requires ScheduleOp::AsyncCopy".into(),
                ));
            };
            let mut is_paired_a_mcast = false;
            if multicast_mask != 0 {
                let cluster_ctas = sched.cluster[0]
                    .saturating_mul(sched.cluster[1])
                    .saturating_mul(sched.cluster[2]);
                if sched.cta_group == 2 {
                    if sched.cluster == [2, 2, 1] && multicast_mask == 0x5 {
                        let Some(rid) = ring else {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "op {op_idx}: paired 2x2 A-multicast TMA requires a GMEM -> SMEM ring"
                            )));
                        };
                        if let Some(tm) = prog.tile_maps.iter().find(|t| t.view_id == src)
                            && tm.mappings.iter().any(|m| {
                                matches!(
                                    m.source,
                                    TileIndexSource::Grid(GridAxis::Y)
                                        | TileIndexSource::GridDiv { axis: GridAxis::Y, .. }
                                        | TileIndexSource::GridMod { axis: GridAxis::Y, .. }
                                )
                            })
                        {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "op {op_idx}: paired 2x2 A-multicast view {src} must not vary across cluster Y"
                            )));
                        }
                        plan.paired_a_mcast_rings.insert(rid);
                        is_paired_a_mcast = true;
                    } else {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: TmaTransfer does not combine cta_group=2 with multicast_mask ({multicast_mask:#x}) on cluster {:?}",
                            sched.cluster
                        )));
                    }
                } else {
                    let full_mask = (1u32.checked_shl(cluster_ctas).unwrap_or(0)).saturating_sub(1);
                    if cluster_ctas <= 1 || u32::from(multicast_mask) != full_mask {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: multicast_mask ({multicast_mask:#x}) must cover full cluster ({full_mask:#x}, cluster_ctas={cluster_ctas})"
                        )));
                    }
                    // All cluster CTAs receiving a multicast tile must share the same global origin
                    // under the schedule's actual `GridRemap`.
                    if let Some(tm) = prog.tile_maps.iter().find(|t| t.view_id == src)
                        && multicast_origin_varies(sched, prog.grid_remap, tm)
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: multicast TMA view {src} varies across cluster CTA ranks"
                        )));
                    }
                    let Some(rid) = ring else {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: multicast TMA requires a GMEM -> SMEM ring"
                        )));
                    };
                    if let Some(&prev_mask) = plan.multicast_rings.get(&rid)
                        && prev_mask != multicast_mask
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: ring {rid} has conflicting multicast masks ({prev_mask:#x} vs {multicast_mask:#x})"
                        )));
                    }
                    plan.multicast_rings.insert(rid, multicast_mask);
                }
            }
            let sv = view_by_id[&src];
            let dv = view_by_id[&dst];
            let (gmem_v, smem_v, is_tmem_store, is_reg_store) = match (sv.space, dv.space) {
                (MemorySpace::Gmem, MemorySpace::Smem) => {
                    let Some(rid) = ring else {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: TmaTransfer Gmem -> Smem load requires a ring"
                        )));
                    };
                    if let Some(cp) = access_plan.ring_copies.get(&op_idx)
                        && (cp.src_byte_offset != 0 || cp.dst_view_byte_offset != 0)
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: TmaTransfer does not support partial ring copy offsets ({}, {})",
                            cp.src_byte_offset, cp.dst_view_byte_offset
                        )));
                    }
                    plan.tma_rings.insert(rid);
                    (sv, dv, false, false)
                }
                (MemorySpace::Smem, MemorySpace::Gmem) => (dv, sv, false, false),
                (MemorySpace::Tmem, MemorySpace::Gmem) => {
                    if ring.is_some() {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: TMEM -> GMEM TmaTransfer does not take a ring"
                        )));
                    }
                    if sv.dtype != ScalarDType::F32
                        || !matches!(dv.dtype, ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16)
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: TMEM -> GMEM TmaTransfer requires F32 TMEM -> F32/Bf16/F16 GMEM"
                        )));
                    }
                    (dv, sv, true, false)
                }
                (MemorySpace::Reg, MemorySpace::Gmem) => {
                    if ring.is_some() {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: Reg -> GMEM TmaTransfer does not take a ring"
                        )));
                    }
                    if sv.dtype != ScalarDType::F32
                        || !matches!(dv.dtype, ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16)
                    {
                        return Err(ScheduleLowerError::UnsupportedFeature(format!(
                            "op {op_idx}: Reg -> GMEM TmaTransfer requires F32 Reg -> F32/Bf16/F16 GMEM"
                        )));
                    }
                    (dv, sv, false, true)
                }
                _ => {
                    return Err(ScheduleLowerError::UnsupportedFeature(
                        "TmaTransfer requires GMEM <-> SMEM or TMEM/Reg -> GMEM AsyncCopy".into(),
                    ));
                }
            };
            let is_staged_store = is_tmem_store || is_reg_store;
            if is_staged_store {
                if bytes != gmem_v.bytes() {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "op {op_idx}: staged TmaTransfer bytes ({bytes}) must match GMEM view bytes ({})",
                        gmem_v.bytes()
                    )));
                }
            } else {
                if bytes != gmem_v.bytes() || smem_v.bytes() != gmem_v.bytes() {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "op {op_idx}: TmaTransfer bytes ({bytes}) must match full view size (gmem {}, smem {})",
                        gmem_v.bytes(),
                        smem_v.bytes()
                    )));
                }
                if gmem_v.dtype != smem_v.dtype {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "TmaTransfer view {} dtype {:?} != SMEM view {} dtype {:?}",
                        gmem_v.id, gmem_v.dtype, smem_v.id, smem_v.dtype
                    )));
                }
            }
            let rank = gmem_v.rank();
            if !(2..=4).contains(&rank) || (is_staged_store && rank == 4) {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TmaTransfer view {} requires rank {}, got {rank}",
                    gmem_v.id,
                    if is_staged_store { "2..=3" } else { "2..=4" }
                )));
            }
            if !gmem_v.major_to_minor.iter().copied().eq(0..rank as u32)
                || !smem_v.major_to_minor.iter().copied().eq(0..smem_v.rank() as u32)
            {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TmaTransfer view {} requires row-major storage",
                    gmem_v.id
                )));
            }
            let (outer_u64, inner_u64) = match rank {
                2 => (gmem_v.shape[0], gmem_v.shape[1]),
                3 => {
                    if gmem_v.shape[0] != 1 {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "3D TmaTransfer requires unit batch tile dim 0".into(),
                        ));
                    }
                    (gmem_v.shape[1], gmem_v.shape[2])
                }
                4 => {
                    if gmem_v.shape[0] != 1 || gmem_v.shape[2] != 1 {
                        return Err(ScheduleLowerError::UnsupportedFeature(
                            "4D TmaTransfer requires [1, rows, 1, cols] tile shape".into(),
                        ));
                    }
                    (gmem_v.shape[1], gmem_v.shape[3])
                }
                _ => unreachable!(),
            };
            let layout_b_tmem = is_tmem_store
                && sched.cta_group == 2
                && outer_u64 == 64
                && smem_v.shape == [64, inner_u64]
                && inner_u64.is_multiple_of(2);
            if is_tmem_store && !layout_b_tmem && (outer_u64 != 128 || smem_v.shape != [128, inner_u64]) {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "op {op_idx}: TMEM -> GMEM TmaTransfer requires [128, N] (or cta_group=2 Layout B [64, N]) TMEM view matching GMEM tile, got {:?}",
                    smem_v.shape
                )));
            }
            if is_reg_store
                && (!matches!(outer_u64, 64 | 128)
                    || smem_v.shape != [outer_u64, inner_u64]
                    || !inner_u64.is_multiple_of(8))
            {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "op {op_idx}: Reg -> GMEM TmaTransfer requires [64|128, N] (N % 8 == 0) WGMMA Reg view, got {:?}",
                    smem_v.shape
                )));
            }
            let outer_rows = u32::try_from(outer_u64).map_err(|_| {
                ScheduleLowerError::UnsupportedFeature("TmaTransfer outer box exceeds u32".into())
            })?;
            let outer_rows = if is_paired_a_mcast {
                if !outer_rows.is_multiple_of(2) || outer_rows < 2 {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "op {op_idx}: paired 2x2 A-multicast requires even outer_rows, got {outer_rows}"
                    )));
                }
                outer_rows / 2
            } else {
                outer_rows
            };
            let inner_elems = u32::try_from(inner_u64).map_err(|_| {
                ScheduleLowerError::UnsupportedFeature("TmaTransfer inner box exceeds u32".into())
            })?;
            let data_type = scalar_dtype_to_tma(gmem_v.dtype)?;
            let elem_bytes = u32::from(scalar_elem_bytes(gmem_v.dtype));
            let row_bytes = inner_elems.checked_mul(elem_bytes).ok_or_else(|| {
                ScheduleLowerError::UnsupportedFeature("TmaTransfer row bytes overflow".into())
            })?;
            if row_bytes == 0 || !row_bytes.is_multiple_of(16) {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TmaTransfer inner row bytes {row_bytes} must be positive multiple of 16"
                )));
            }
            // Match consumer `Matrix::swizzle` strictly for GMEM <-> SMEM transfers; for direct
            // chunked `TMEM -> GMEM` TMA stores, choose the widest bank-conflict-free TMA swizzle
            // dividing `row_bytes` (e.g. `B128` -> 16 KiB staging per chunk for BF16/F16/F32).
            let eff_inner_elems = if layout_b_tmem { inner_elems / 2 } else { inner_elems };
            let eff_row_bytes = eff_inner_elems.checked_mul(elem_bytes).ok_or_else(|| {
                ScheduleLowerError::UnsupportedFeature("TmaTransfer effective row bytes overflow".into())
            })?;
            let view_swizzle = match smem_v.swizzle {
                rime_schedule::ir::SwizzleMode::None => None,
                rime_schedule::ir::SwizzleMode::B32 => Some(SwizzleMode::B32),
                rime_schedule::ir::SwizzleMode::B64 => Some(SwizzleMode::B64),
                rime_schedule::ir::SwizzleMode::B128 => Some(SwizzleMode::B128),
            };
            let swizzle = if is_staged_store {
                if eff_row_bytes.is_multiple_of(128) {
                    SwizzleMode::B128
                } else if eff_row_bytes.is_multiple_of(64) {
                    SwizzleMode::B64
                } else if eff_row_bytes.is_multiple_of(32) {
                    SwizzleMode::B32
                } else {
                    SwizzleMode::None
                }
            } else {
                products
                    .matrices.get(&smem_v.id).map(|m| m.swizzle)
                    .or(view_swizzle)
                    .unwrap_or(SwizzleMode::None)
            };
            // Derive atom width and subtile count from the exact same descriptor selector used by
            // `FormalTmaExpectation` (`abi.rs::derive_expected_tma_spec_with_dtype`), preventing
            // any descriptor/emitter box mismatch (e.g. unswizzled F32 [8, 64] stays 1×64).
            let (atom_elems, num_atoms, _) = select_inner_box_swizzle_with_override(
                eff_inner_elems,
                data_type,
                Some(swizzle_mode_to_tma_swizzle(swizzle)),
            )
            .map_err(|e| {
                ScheduleLowerError::UnsupportedFeature(format!(
                    "op {op_idx}: TmaTransfer descriptor box/swizzle invalid: {e:?}"
                ))
            })?;
            let atom_bytes = atom_elems.checked_mul(elem_bytes).ok_or_else(|| {
                ScheduleLowerError::UnsupportedFeature("TmaTransfer atom bytes overflow".into())
            })?;
            if is_tmem_store {
                if !atom_elems.is_power_of_two() || atom_elems > 64 || !atom_bytes.is_multiple_of(16) {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "op {op_idx}: TMEM -> GMEM TmaTransfer atom ({atom_elems} elems, {atom_bytes} B) unsupported"
                    )));
                }
                let chunk_bytes = outer_rows.checked_mul(atom_bytes).ok_or_else(|| {
                    ScheduleLowerError::UnsupportedFeature("TMEM TMA chunk bytes overflow".into())
                })?;
                plan.tmem_tma_stage_bytes = plan.tmem_tma_stage_bytes.max(chunk_bytes);
                plan.tmem_tma_multi_atom |= num_atoms > 1;
                plan.tmem_tma_max_chunk_cols = plan.tmem_tma_max_chunk_cols.max(atom_elems);
                plan.tmem_tma_views.insert(gmem_v.id);
            } else if is_reg_store {
                if !atom_elems.is_multiple_of(8) || !atom_bytes.is_multiple_of(16) {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "op {op_idx}: Reg -> GMEM TmaTransfer atom ({atom_elems} elems, {atom_bytes} B) unsupported"
                    )));
                }
                let chunk_bytes = outer_rows.checked_mul(atom_bytes).ok_or_else(|| {
                    ScheduleLowerError::UnsupportedFeature("Reg TMA chunk bytes overflow".into())
                })?;
                plan.reg_tma_stage_bytes = plan.reg_tma_stage_bytes.max(chunk_bytes);
                plan.reg_tma_multi_atom |= num_atoms > 1;
                plan.reg_tma_roles.insert(sched.ops[op_idx].role());
            }
            let row_wise = !is_staged_store && swizzle == SwizzleMode::None && num_atoms > 1;
            let cluster_ctas = sched.cluster[0]
                .saturating_mul(sched.cluster[1])
                .saturating_mul(sched.cluster[2]);
            let (eff_outer_rows, peer_slice) = if is_reg_store && outer_rows == 128 {
                // 256-thread 2-WG cooperative WGMMA epilogue: each WG drains its own `[64, atom]`
                // TMA box into its own private SMEM bank with zero cross-WG barrier.
                (64u32, PeerSliceMcast::None)
            } else if !is_staged_store
                && !row_wise
                && sched.cta_group == 1
                && cluster_ctas == 2
                && multicast_mask == 0b11
                && let Some(rid) = ring
            {
                if num_atoms >= 2 && num_atoms.is_multiple_of(2) {
                    plan.peer_sliced_mcast_rings.insert(rid);
                    (outer_rows, PeerSliceMcast::SplitAtoms)
                } else if outer_rows >= 16 && outer_rows.is_multiple_of(16) {
                    plan.peer_sliced_mcast_rings.insert(rid);
                    (outer_rows / 2, PeerSliceMcast::SplitOuterRows)
                } else {
                    (outer_rows, PeerSliceMcast::None)
                }
            } else {
                (outer_rows, PeerSliceMcast::None)
            };
            let vp = TmaViewPlan {
                rank: rank as u8,
                inner_elems,
                outer_rows: eff_outer_rows,
                swizzle,
                data_type,
                atom_bytes,
                num_atoms,
                atom_elems,
                row_wise,
                paired_a_mcast: is_paired_a_mcast,
                peer_slice,
            };
            // Validate descriptor contract eagerly so unsupported ranks/boxes fail cleanly.
            let _ = vp.expectation(0)?;
            if let Some(prev) = plan.views.get(&gmem_v.id) {
                if prev.swizzle != vp.swizzle
                    || prev.outer_rows != vp.outer_rows
                    || prev.inner_elems != vp.inner_elems
                    || prev.peer_slice != vp.peer_slice
                {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "TmaTransfer view {} used with conflicting swizzle/box specs",
                        gmem_v.id
                    )));
                }
            } else {
                plan.views.insert(gmem_v.id, vp);
            }
            tma_gmem_views.insert(gmem_v.id);
        }

        // Verify no GMEM view mixes TMA descriptor binding with raw global pointer access.
        if !tma_gmem_views.is_empty() {
            for (op_idx, op) in sched.ops.iter().enumerate() {
                if matches!(prog.op_attachment(op_idx), Some(TileOpAttachment::TmaTransfer { .. })) {
                    continue;
                }
                let mut record = |vid: BufferId| {
                    if view_by_id.get(&vid).is_some_and(|v| v.space == MemorySpace::Gmem) {
                        non_tma_gmem_views.insert(vid);
                    }
                };
                match op {
                    ScheduleOp::AsyncCopy { src, dst, .. } => {
                        record(*src);
                        record(*dst);
                    }
                    ScheduleOp::GenericStore { dst, .. } => record(*dst),
                    ScheduleOp::Product { lhs, rhs, acc, .. } => {
                        record(*lhs);
                        record(*rhs);
                        record(*acc);
                    }
                    ScheduleOp::Reduce { src, dst, .. } => {
                        record(*src);
                        record(*dst);
                    }
                    ScheduleOp::ScanStep { state, input, output, .. } => {
                        record(*state);
                        record(*input);
                        record(*output);
                    }
                    ScheduleOp::Elementwise { inputs, output, .. } => {
                        for &i in inputs {
                            record(i);
                        }
                        record(*output);
                    }
                    _ => {}
                }
            }
            for &vid in &tma_gmem_views {
                if non_tma_gmem_views.contains(&vid) {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "GMEM view {vid} mixes TmaTransfer with raw global pointer access"
                    )));
                }
            }
        }

        // Validate TMA ring purity, per-generation expect_tx byte accounting, and paired 2-CTA
        // consumer ownership (in cta_group=2 TMA, both CTAs credit leader's full_barrier so only
        // leader waits on it while paired tcgen05 consumes both CTAs' SMEM and wakes follower).
        if !plan.tma_rings.is_empty() {
            let mut ring_tma_views: BTreeMap<u32, BTreeSet<BufferId>> = BTreeMap::new();
            let mut gen_tma_bytes: BTreeMap<(u32, u32), u64> = BTreeMap::new();
            let mut gen_tx_arrived: BTreeMap<(u32, u32), u64> = BTreeMap::new();
            for (op_idx, op) in sched.ops.iter().enumerate() {
                match *op {
                    ScheduleOp::RingAcquire { ring, slot, for_producer: true, .. }
                        if plan.tma_rings.contains(&ring) =>
                    {
                        gen_tma_bytes.insert((ring, slot), 0);
                        gen_tx_arrived.insert((ring, slot), 0);
                    }
                    ScheduleOp::AsyncCopy { dst, ring: Some(rid), slot, bytes, .. }
                        if plan.tma_rings.contains(&rid) =>
                    {
                        if !matches!(prog.op_attachment(op_idx), Some(TileOpAttachment::TmaTransfer { .. })) {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "op {op_idx}: ring {rid} mixes TmaTransfer with non-TMA AsyncCopy"
                            )));
                        }
                        ring_tma_views.entry(rid).or_default().insert(dst);
                        *gen_tma_bytes.entry((rid, slot)).or_insert(0) += bytes;
                    }
                    ScheduleOp::BarrierArrive { barrier, slot, tx_bytes, .. } => {
                        if let Some((rid, _, true)) = ring_for_barrier(sched, barrier)
                            && plan.tma_rings.contains(&rid)
                        {
                            *gen_tx_arrived.entry((rid, slot)).or_insert(0) += tx_bytes;
                        }
                    }
                    ScheduleOp::RingRelease { ring, slot, for_producer: true, .. }
                        if plan.tma_rings.contains(&ring) =>
                    {
                        let copied = gen_tma_bytes.get(&(ring, slot)).copied().unwrap_or(0);
                        let arrived = gen_tx_arrived.get(&(ring, slot)).copied().unwrap_or(0);
                        if copied != arrived {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "op {op_idx}: TMA ring {ring} slot {slot} expect_tx ({arrived}) != TMA bytes ({copied})"
                            )));
                        }
                    }
                    _ => {}
                }
            }
            if sched.cta_group == 2 {
                let paired_views: BTreeSet<BufferId> =
                    ring_tma_views.values().flat_map(|s| s.iter().copied()).collect();
                for (op_idx, op) in sched.ops.iter().enumerate() {
                    if matches!(op, ScheduleOp::AsyncCopy { ring: Some(r), .. } if plan.tma_rings.contains(r)) {
                        continue;
                    }
                    let touches_paired = paired_views.iter().any(|&v| {
                        super::product::op_touches_view(op, v) != (false, false)
                            || prog
                                .op_attachments
                                .get(&op_idx)
                                .is_some_and(|a| super::product::attachment_touches(a, v) != (false, false))
                    });
                    if touches_paired {
                        let is_paired_tcgen = products
                            .by_op
                            .get(&op_idx)
                            .is_some_and(|p| p.cta_group == 2 && matches!(p.atom.kind, rime_cute::MmaAtomKind::Tcgen05 { .. }));
                        if !is_paired_tcgen {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "op {op_idx}: cta_group=2 TMA ring views require paired tcgen05 Product consumer"
                            )));
                        }
                    }
                }
            }
        }

        // Validate `RingCycle` protocol endpoint consistency: every op referencing a cycled ring
        // or its full/empty barriers must carry the exact same `loop_depth`, `slot == 0`, and
        // reside inside an enclosing loop at that depth (preventing partial-tag barrier hangs).
        // `BarrierArrive` ops carrying `TileOpAttachment::TcgenCommit` on a cycled ring's
        // `empty_barrier` automatically inherit that ring's resolved cycle depth.
        if plan.uses_ring_cycle {
            struct RingEndpoint {
                op_idx: usize,
                slot: u32,
                depth: Option<u8>,
                encl_depth: usize,
                inherits_tcgen_commit: bool,
            }
            let mut endpoints: BTreeMap<u32, Vec<RingEndpoint>> = BTreeMap::new();
            let mut depth = 0usize;
            for (op_idx, op) in sched.ops.iter().enumerate() {
                match op {
                    ScheduleOp::LoopStart { .. } => depth += 1,
                    ScheduleOp::LoopEnd { .. } => depth = depth.saturating_sub(1),
                    ScheduleOp::RingAcquire { ring, slot, .. }
                    | ScheduleOp::RingRelease { ring, slot, .. }
                    | ScheduleOp::AsyncCopy { ring: Some(ring), slot, .. } => {
                        let inherits_attn_copy = matches!(op, ScheduleOp::AsyncCopy { .. })
                            && matches!(
                                prog.op_attachment(op_idx),
                                Some(TileOpAttachment::FragmentCopy { .. })
                            );
                        endpoints.entry(*ring).or_default().push(RingEndpoint {
                            op_idx,
                            slot: *slot,
                            depth: op_ring_cycle_depth(prog, op_idx),
                            encl_depth: depth,
                            inherits_tcgen_commit: inherits_attn_copy,
                        });
                    }
                    ScheduleOp::BarrierArrive { barrier, slot, .. }
                    | ScheduleOp::BarrierWait { barrier, slot, .. } => {
                        if let Some((rid, _, is_full)) = ring_for_barrier(sched, *barrier) {
                            let is_tc_empty = !is_full
                                && matches!(op, ScheduleOp::BarrierArrive { .. })
                                && matches!(
                                    prog.op_attachment(op_idx),
                                    Some(TileOpAttachment::TcgenCommit { .. })
                                );
                            endpoints.entry(rid).or_default().push(RingEndpoint {
                                op_idx,
                                slot: *slot,
                                depth: op_ring_cycle_depth(prog, op_idx),
                                encl_depth: depth,
                                inherits_tcgen_commit: is_tc_empty,
                            });
                        }
                    }
                    _ => {}
                }
            }
            for (rid, ops_for_ring) in endpoints {
                let first_cycled = ops_for_ring.iter().find_map(|e| e.depth);
                if let Some(target_depth) = first_cycled {
                    plan.ring_cycle_depths.insert(rid, target_depth);
                    for e in ops_for_ring {
                        let eff_depth = if e.inherits_tcgen_commit {
                            Some(target_depth)
                        } else {
                            e.depth
                        };
                        if eff_depth != Some(target_depth) || e.slot != 0 || usize::from(target_depth) >= e.encl_depth {
                            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                                "ring {rid} op {}: inconsistent RingCycle endpoint (depth={:?}, expected={target_depth}, slot={}, enclosing_loops={})",
                                e.op_idx, e.depth, e.slot, e.encl_depth
                            )));
                        }
                    }
                }
            }
        }
        Ok(plan)
    }

    pub(super) fn ring_cycle_depth(&self, ring: u32) -> Option<u8> {
        self.ring_cycle_depths.get(&ring).copied()
    }

    pub(super) fn ring_multicast_issuer(&self, ring: u32) -> Option<u32> {
        self.multicast_rings.get(&ring).map(|m| m.trailing_zeros())
    }

    pub(super) fn registers(&self, regs: &mut Vec<PtxRegDecl>) {
        if self.uses_ring_cycle {
            regs.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_rcur", "%r_rslot", "%r_rpar", "%r_rstage", "%r_rb_a", "%r_rb_b", "%r_rb_diff", "%r_tmem_turn"],
            ));
            regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_rskip"]));
        }
        if self.uses_tma {
            regs.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_tma_dst", "%r_tmac0", "%r_tmac1", "%r_tmac2", "%r_tmac3", "%r_tmarow"],
            ));
            regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_tma"]));
        }
        if !self.multicast_rings.is_empty() || !self.paired_a_mcast_rings.is_empty() || self.uses_explicit_mcast {
            regs.push(PtxRegDecl::named(PtxType::U16, &["%rh_tmamc"]));
        }
        if self.tmem_tma_stage_bytes > 0 || self.reg_tma_stage_bytes > 0 {
            regs.push(PtxRegDecl::named(
                PtxType::B32,
                &["%b_tmast0", "%b_tmast1", "%b_tmast2", "%b_tmast3"],
            ));
            regs.push(PtxRegDecl::named(PtxType::U32, &["%r_tmac0_cur"]));
        }
        if self.reg_tma_stage_bytes > 0 {
            regs.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_stm_base", "%r_stm_r0", "%r_stm_r1"],
            ));
        }
        if self.persistent_k_tiles > 0 {
            regs.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_pwid", "%r_ppeer", "%r_psteps", "%r_pwaves", "%r_bpar_tm"],
            ));
        }
        if self.tracked_ring_cursors > 0 {
            regs.push(PtxRegDecl::bank(PtxType::U32, "%r_rs", self.tracked_ring_cursors as u32));
            regs.push(PtxRegDecl::bank(PtxType::U32, "%r_rp", self.tracked_ring_cursors as u32));
        }
    }
}

pub(super) struct RingCursorSpec {
    pub loop_depth: u8,
    pub offset: u32,
    pub stages: u32,
    pub phase_xor: u32,
    pub sub_lap: u32,
    pub outer_k_tiles: u64,
    pub tracked_cursor: Option<usize>,
}

impl RingCursorSpec {
    pub(super) fn simple(
        loop_depth: u8,
        offset: u32,
        stages: u32,
        outer_k_tiles: u64,
        tracked_cursor: Option<usize>,
    ) -> Self {
        Self { loop_depth, offset, stages, phase_xor: 0, sub_lap: 0, outer_k_tiles, tracked_cursor }
    }
}

/// Computes rolling ring `(slot, parity)` into `(%r_rslot, %r_rpar)`.
pub(super) fn emit_ring_cursor(body: &mut Vec<Line>, spec: RingCursorSpec) {
    let RingCursorSpec {
        loop_depth,
        offset,
        stages,
        phase_xor,
        sub_lap,
        outer_k_tiles,
        tracked_cursor,
    } = spec;
    // Fast zero-div running induction path for non-power-of-two SMEM rings (`stages = 3, 5, 6, 7`):
    // eliminates 3..7 integer `div.u32`/`rem.u32` pairs per K-step on both Producer and Consumer.
    if let Some(ci) = tracked_cursor
        && stages > 1
        && !stages.is_power_of_two()
    {
        if offset == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_rslot", [vreg_op(&format!("%r_rs{ci}"))]));
            let flip = (phase_xor ^ (sub_lap & 1)) & 1;
            if flip != 0 {
                body.emit(Line::scalar(Alu::XorB32, "%r_rpar", [vreg_op(&format!("%r_rp{ci}")), imm(flip as u64)]));
            } else {
                body.emit(Line::scalar(Alu::MovU32, "%r_rpar", [vreg_op(&format!("%r_rp{ci}"))]));
            }
            return;
        }
        if offset == 1 && sub_lap == 1 {
            body.emit(Line::scalar(Alu::AddU32, "%r_rslot", [vreg_op(&format!("%r_rs{ci}")), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_rskip", [vreg_op("%r_rslot"), imm(stages as u64)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_rslot", [imm(0), vreg_op("%r_rslot"), vreg_op("%p_rskip")]));
            body.emit(Line::scalar(Alu::XorB32, "%r_rpar", [vreg_op(&format!("%r_rp{ci}")), imm(1)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_rpar", [vreg_op(&format!("%r_rp{ci}")), vreg_op("%r_rpar"), vreg_op("%p_rskip")]));
            if phase_xor != 0 {
                body.emit(Line::scalar(Alu::XorB32, "%r_rpar", [vreg_op("%r_rpar"), imm(phase_xor as u64)]));
            }
            return;
        }
    }
    // Use dedicated `%r_rcur` / `%r_rpar` scratch so callers passing `%r_tmp` (e.g. `c_last` in
    // `ChunkDecay`) into `emit_view_elem_addr` are never clobbered by dynamic ring-stage calculation.
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_rcur", [vreg_op(&format!("%rd_lp{loop_depth}"))]));
    if outer_k_tiles > 0 {
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_rpar", [vreg_op("%rd_lp0")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_rcur", [vreg_op("%r_rpar"), imm(outer_k_tiles), vreg_op("%r_rcur")]));
    }
    if offset != 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_rcur", [vreg_op("%r_rcur"), imm(offset as u64)]));
    }
    if stages == 1 {
        body.emit(Line::scalar(Alu::MovU32, "%r_rslot", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_rpar", [vreg_op("%r_rcur")]));
    } else if stages.is_power_of_two() {
        let shift = stages.trailing_zeros();
        body.emit(Line::scalar(Alu::AndB32, "%r_rslot", [vreg_op("%r_rcur"), imm((stages - 1) as u64)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_rpar", [vreg_op("%r_rcur"), imm(shift as u64)]));
    } else {
        body.emit(Line::scalar(Alu::RemU32, "%r_rslot", [vreg_op("%r_rcur"), imm(stages as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_rpar", [vreg_op("%r_rcur"), imm(stages as u64)]));
    }
    if sub_lap != 0 {
        body.emit(Line::scalar(Alu::SubU32, "%r_rpar", [vreg_op("%r_rpar"), imm(sub_lap as u64)]));
    }
    if phase_xor != 0 {
        body.emit(Line::scalar(Alu::XorB32, "%r_rpar", [vreg_op("%r_rpar"), imm(phase_xor as u64)]));
    }
    body.emit(Line::scalar(Alu::AndB32, "%r_rpar", [vreg_op("%r_rpar"), imm(1)]));
}

/// Computes dynamic ring SMEM offset `dst_reg = slot * bps` (or `%r_rslot * bps`) for a `RingBinding`.
pub(super) fn emit_ring_stage_offset(
    body: &mut Vec<Line>,
    binding: RingBinding,
    dst_reg: &str,
) {
    if let Some((depth, stages, bps, outer_k, tracked)) = binding.dyn_cycle {
        emit_ring_cursor(body, RingCursorSpec::simple(depth, binding.slot, stages, outer_k, tracked));
        body.emit(Line::scalar(Alu::MulLoU32, dst_reg, [vreg_op("%r_rslot"), imm(bps as u64)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, dst_reg, [imm(0)]));
    }
}

/// Computes per-axis `u32` tile origin coordinate for `tm` axis `axis` into `dst_u32`.
fn emit_tma_axis_coord(
    body: &mut Vec<Line>,
    tm: Option<&ViewTileMap>,
    axis: usize,
    dst_u32: &str,
    active_loop_trips: &[u64],
) -> Result<(), ScheduleLowerError> {
    body.emit(Line::scalar(Alu::MovU32, dst_u32, [imm(0)]));
    let Some(tm) = tm else {
        return Ok(());
    };
    for m in tm.mappings.iter().filter(|m| m.axis == axis) {
        let step = u32::try_from(m.step).map_err(|_| {
            ScheduleLowerError::UnsupportedFeature("TMA tile step exceeds u32".into())
        })?;
        match m.source {
            TileIndexSource::Grid(ga) => {
                let breg = match ga {
                    GridAxis::X => "%r_bx",
                    GridAxis::Y => "%r_by",
                    GridAxis::Z => "%r_bz",
                };
                body.emit(Line::scalar(Alu::MadLoU32, dst_u32, [vreg_op(breg), imm(step as u64), vreg_op(dst_u32)]));
            }
            TileIndexSource::GridDiv { axis: ga, div } => {
                let breg = match ga {
                    GridAxis::X => "%r_bx",
                    GridAxis::Y => "%r_by",
                    GridAxis::Z => "%r_bz",
                };
                body.emit(Line::scalar(Alu::DivU32, "%r_tmp", [vreg_op(breg), imm(div as u64)]));
                body.emit(Line::scalar(Alu::MadLoU32, dst_u32, [vreg_op("%r_tmp"), imm(step as u64), vreg_op(dst_u32)]));
            }
            TileIndexSource::GridMod { axis: ga, modulus } => {
                let breg = match ga {
                    GridAxis::X => "%r_bx",
                    GridAxis::Y => "%r_by",
                    GridAxis::Z => "%r_bz",
                };
                if modulus.is_power_of_two() {
                    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op(breg), imm((modulus - 1) as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::RemU32, "%r_tmp", [vreg_op(breg), imm(modulus as u64)]));
                }
                body.emit(Line::scalar(Alu::MadLoU32, dst_u32, [vreg_op("%r_tmp"), imm(step as u64), vreg_op(dst_u32)]));
            }
            TileIndexSource::Const => {
                if step != 0 {
                    body.emit(Line::scalar(Alu::AddU32, dst_u32, [vreg_op(dst_u32), imm(step as u64)]));
                }
            }
            TileIndexSource::Loop(depth) => {
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op(&format!("%rd_lp{depth}"))]));
                body.emit(Line::scalar(Alu::MadLoU32, dst_u32, [vreg_op("%r_tmp"), imm(step as u64), vreg_op(dst_u32)]));
            }
            TileIndexSource::LoopReverse(depth) => {
                let trips = active_loop_trips.get(depth as usize).copied().ok_or_else(|| {
                    ScheduleLowerError::Emit(format!("LoopReverse({depth}) outside enclosing loop"))
                })?;
                let last = u32::try_from(trips.saturating_sub(1)).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("LoopReverse trip exceeds u32".into())
                })?;
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op(&format!("%rd_lp{depth}"))]));
                body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [imm(last as u64), vreg_op("%r_tmp")]));
                body.emit(Line::scalar(Alu::MadLoU32, dst_u32, [vreg_op("%r_tmp"), imm(step as u64), vreg_op(dst_u32)]));
            }
        }
    }
    Ok(())
}

/// Executes `issue` on one elected thread of `role_ctx`, supporting subwarp (`< 32` threads),
/// single-warp (`32` threads), and multi-warp (`>= 64` threads) spans without assuming a full warp
/// for `elect.sync` / `bar.warp.sync`.
fn emit_tma_elected(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    pred: &str,
    done_label: &str,
    issue: impl FnOnce(&mut Vec<Line>),
) {
    if role_ctx.span.threads < 32 {
        body.emit(Line::scalar(Alu::SetpEqU32, pred, [vreg_op("%r_tid"), imm(role_ctx.span.start as u64)]));
        body.emit(Line::guarded(pred, true, Typed::Bra { target: done_label.to_string() }));
        issue(body);
        body.emit(Line::Label(done_label.to_string()));
    } else {
        let single_warp = role_ctx.span.threads == 32;
        let tid_reg = if single_warp {
            "%r_tid"
        } else if role_ctx.span.start != 0 {
            body.emit(Line::scalar(Alu::SubU32, "%r_i", [vreg_op("%r_tid"), imm(role_ctx.span.start as u64)]));
            "%r_i"
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
            "%r_i"
        };
        emit_elected_region(body, pred, done_label, single_warp, tid_reg, issue);
    }
}

/// Computes innermost-first TMA coordinates into `%r_tmac0..` matching `vp.rank`.
fn emit_tma_coords(
    body: &mut Vec<Line>,
    rank: u8,
    tile_map: Option<&ViewTileMap>,
    active_loop_trips: &[u64],
) -> Result<(), ScheduleLowerError> {
    let regs = ["%r_tmac0", "%r_tmac1", "%r_tmac2", "%r_tmac3"];
    for (ci, &reg) in regs[..usize::from(rank)].iter().enumerate() {
        emit_tma_axis_coord(body, tile_map, usize::from(rank) - 1 - ci, reg, active_loop_trips)?;
    }
    Ok(())
}

/// Emits TMA descriptor atoms via the shared [`emit_tma_copy`] owner across 2D/3D/4D transfers.
/// For swizzled core-matrix tiles (`!vp.row_wise`), SMEM is atom-major (`outer_rows * atom_bytes`);
/// for wide unswizzled row-major views (`vp.row_wise`, `inner_elems > TMA_MAX_BOX_DIM`), emits
/// row-wise `[1, atom_elems]` boxes stepping `row * row_bytes + atom * atom_bytes` so SMEM rows
/// never alias across atoms.
fn emit_tma_atoms(
    b: &mut Vec<Line>,
    vp: &TmaViewPlan,
    mode: TmaCopyMode<'_>,
    tma_reg: &str,
) {
    let (row_iters, emit_atoms) = vp.issue_shape();
    let row_bytes = vp.num_atoms * vp.atom_bytes;
    let plane_rows = if vp.paired_a_mcast || vp.peer_slice == PeerSliceMcast::SplitOuterRows {
        vp.outer_rows * 2
    } else {
        vp.outer_rows
    };
    let atom_stride = if vp.row_wise { vp.atom_bytes } else { plane_rows * vp.atom_bytes };
    let row_coord_idx = if vp.rank == 4 { 2usize } else { 1usize };
    let row_reg = if vp.rank == 4 { "%r_tmac2" } else { "%r_tmac1" };
    for row in 0..row_iters {
        let r_expr = if row == 0 {
            row_reg.to_owned()
        } else {
            b.emit(Line::scalar(Alu::AddU32, "%r_tmarow", [vreg_op(row_reg), imm(row as u64)]));
            "%r_tmarow".to_owned()
        };
        for atom in 0..emit_atoms {
            let smem_off = row * row_bytes + atom * atom_stride;
            let c0_expr = if atom == 0 {
                "%r_tmac0".to_owned()
            } else {
                b.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmac0"), imm((atom * vp.atom_elems) as u64)]));
                "%r_tmp".to_owned()
            };
            let mut coords: [&str; 4] = [c0_expr.as_str(), "%r_tmac1", "%r_tmac2", "%r_tmac3"];
            if vp.row_wise {
                coords[row_coord_idx] = r_expr.as_str();
            }
            emit_tma_copy(b, vp.rank, mode, ("%r_tma_dst", smem_off), tma_reg, &coords[..usize::from(vp.rank)]);
        }
    }
}

/// Emits single-lane elected `mbarrier.arrive.expect_tx` for a TMA ring's `full_barrier`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tma_expect_tx_arrive(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    guarded: bool,
    already_elected: bool,
    op_idx: usize,
    bar_base_off: u32,
    static_slot: u32,
    stages: u32,
    dyn_depth: Option<u8>,
    outer_k_tiles: u64,
    tracked_cursor: Option<usize>,
    tx_bytes: u64,
    scope: Scope,
    paired: bool,
) -> Result<(), ScheduleLowerError> {
    let skip = format!("L_TMA_TX_SKIP_{op_idx}");
    let done = format!("L_TMA_TX_DONE_{op_idx}");
    emit_role_guard_enter(body, role_ctx, guarded, &skip);
    if let Some(depth) = dyn_depth {
        emit_ring_cursor(body, RingCursorSpec::simple(depth, static_slot, stages, outer_k_tiles, tracked_cursor));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_rslot"), imm(8), imm(bar_base_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), vreg_op("%r_smem")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem"), imm((bar_base_off + static_slot * 8) as u64)]));
    }
    let total_tx = if paired { tx_bytes * 2 } else { tx_bytes };
    let mut arrive_err: Option<String> = None;
    let mut do_arrive = |b: &mut Vec<Line>| {
        let res = if paired {
            emit_mbar_arrive(b, "%r_bar", Scope::Cta, Some(imm(total_tx)), Some("%p_leader"))
        } else {
            emit_mbar_arrive(b, "%r_bar", scope, Some(imm(total_tx)), None)
        };
        if let Err(e) = res {
            arrive_err = Some(e);
        }
    };
    if already_elected {
        do_arrive(body);
    } else {
        emit_tma_elected(body, role_ctx, "%p_tma", &done, do_arrive);
    }
    if let Some(e) = arrive_err {
        return Err(ScheduleLowerError::UnsupportedFeature(e));
    }
    if guarded {
        body.emit(Line::Label(skip.to_string()));
    }
    Ok(())
}

/// Both partners credit the same full barrier on the pair leader.
pub(super) fn direct_completion_to_leader(body: &mut Vec<Line>) {
    body.emit(Line::guarded("%p_leader", true, Typed::MapaCluster { dst: "%r_bar".into(), addr: vreg_op("%r_bar"), cta: vreg_op("%r_clrank"), bits64: false }));
}

/// Emits converged single-lane elected `cp.async.bulk.tensor.{2d,3d,4d}` load targeting a ring stage.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tma_ring_load(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    already_elected: bool,
    op_idx: usize,
    tma_reg: &str,
    vp: &TmaViewPlan,
    ring_base: u32,
    bps: u32,
    view_base_in_stage: u32,
    bar_base_off: u32,
    static_slot: u32,
    stages: u32,
    dyn_depth: Option<u8>,
    outer_k_tiles: u64,
    tracked_cursor: Option<usize>,
    tile_map: Option<&ViewTileMap>,
    active_loop_trips: &[u64],
    multicast_mask: u16,
    cta_group: u8,
) -> Result<(), ScheduleLowerError> {
    if let Some(depth) = dyn_depth {
        emit_ring_cursor(body, RingCursorSpec::simple(depth, static_slot, stages, outer_k_tiles, tracked_cursor));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tma_dst", [vreg_op("%r_rslot"), imm(bps as u64), imm((ring_base + view_base_in_stage) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_tma_dst"), vreg_op("%r_smem")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_rslot"), imm(8), imm(bar_base_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), vreg_op("%r_smem")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm((ring_base + static_slot * bps + view_base_in_stage) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem"), imm((bar_base_off + static_slot * 8) as u64)]));
    }
    emit_tma_coords(body, vp.rank, tile_map, active_loop_trips)?;
    let done = format!("L_TMA_LD_DONE_{op_idx}");
    let paired = cta_group == 2;
    let cluster = if paired && vp.paired_a_mcast {
        // Peer-sliced 4-CTA `2×2` `cta_group::2` A-multicast: each N-pair (`npeer = rank >> 1`)
        // loads its disjoint `outer_rows` half of A and multicasts to `0x5 << (rank & 1)`.
        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_crank"), imm(1)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tmac1", [vreg_op("%r_tmp"), imm(vp.outer_rows as u64), vreg_op("%r_tmac1")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tma_dst", [vreg_op("%r_tmp"), imm((vp.outer_rows * vp.atom_bytes) as u64), vreg_op("%r_tma_dst")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [imm(5)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_cpeer")]));
        body.emit(Line::scalar(Alu::CvtU16U32, "%rh_tmamc", [vreg_op("%r_tmp")]));
        TmaClusterMode::Paired2CtaMulticast("%rh_tmamc")
    } else if paired {
        TmaClusterMode::Paired2Cta
    } else if multicast_mask != 0 {
        match vp.peer_slice {
            PeerSliceMcast::SplitAtoms => {
                let half_atoms = vp.num_atoms / 2;
                let atom_stride = vp.outer_rows * vp.atom_bytes;
                body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [ins::Operand::Special(ins::SpecialReg::ClusterCtaRank)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tmac0", [vreg_op("%r_tmp"), imm((half_atoms * vp.atom_elems) as u64), vreg_op("%r_tmac0")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tma_dst", [vreg_op("%r_tmp"), imm((half_atoms * atom_stride) as u64), vreg_op("%r_tma_dst")]));
            }
            PeerSliceMcast::SplitOuterRows => {
                let row_reg = if vp.rank == 4 { "%r_tmac2" } else { "%r_tmac1" };
                body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [ins::Operand::Special(ins::SpecialReg::ClusterCtaRank)]));
                body.emit(Line::scalar(Alu::MadLoU32, row_reg, [vreg_op("%r_tmp"), imm(vp.outer_rows as u64), vreg_op(row_reg)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tma_dst", [vreg_op("%r_tmp"), imm((vp.outer_rows * vp.atom_bytes) as u64), vreg_op("%r_tma_dst")]));
            }
            PeerSliceMcast::None => {}
        }
        body.emit(Line::scalar(Alu::MovU16, "%rh_tmamc", [imm(multicast_mask as u64)]));
        TmaClusterMode::Multicast("%rh_tmamc")
    } else {
        TmaClusterMode::Local
    };
    let skip_mc = (!paired && multicast_mask != 0 && vp.peer_slice == PeerSliceMcast::None)
        .then(|| format!("L_TMA_MC_SKIP_{op_idx}"));
    if let Some(ref lbl) = skip_mc {
        // Elect strictly ONE CTA per multicast recipient set so `complete_tx` is never duplicated.
        let issuer_rank = multicast_mask.trailing_zeros();
        body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [ins::Operand::Special(ins::SpecialReg::ClusterCtaRank)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_tma", [vreg_op("%r_tmp"), imm(issuer_rank as u64)]));
        body.emit(Line::guarded("%p_tma", false, Typed::Bra { target: lbl.to_string() }));
    }
    let do_load = |b: &mut Vec<Line>| {
        if paired {
            direct_completion_to_leader(b);
        }
        emit_tma_atoms(b, vp, TmaCopyMode::Load { bar: "%r_bar", cluster }, tma_reg);
    };
    if already_elected {
        do_load(body);
    } else {
        emit_tma_elected(body, role_ctx, "%p_tma", &done, do_load);
    }
    if let Some(lbl) = skip_mc {
        body.emit(Line::Label(lbl.to_string()));
    }
    Ok(())
}

/// Emits hardware TMA `Smem -> Gmem` bulk store or `ReduceAdd` via [`emit_tma_copy`].
/// When `defer_wait` is `true`, commits the bulk group without waiting so multiple independent
/// panels overlap until retired by [`emit_tma_bulk_wait`] on the same issuing elected lane.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tma_store(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    op_idx: usize,
    tma_reg: &str,
    vp: &TmaViewPlan,
    smem_base_off: u32,
    ring_dyn: Option<RingBinding>,
    tile_map: Option<&ViewTileMap>,
    active_loop_trips: &[u64],
    drain_mode: DrainMode,
    defer_wait: bool,
) -> Result<(), ScheduleLowerError> {
    let _ = swizzle_mode_to_tma_swizzle(vp.swizzle);
    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
        .map_err(ScheduleLowerError::UnsupportedFeature)?;
    emit_role_sync(body, role_ctx)?;
    if let Some(rb) = ring_dyn
        && rb.dyn_cycle.is_some()
    {
        emit_ring_stage_offset(body, rb, "%r_rstage");
        if rb.static_off != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_rstage", [vreg_op("%r_rstage"), imm(rb.static_off as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), vreg_op("%r_rstage")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm(smem_base_off as u64)]));
    }
    emit_tma_coords(body, vp.rank, tile_map, active_loop_trips)?;
    let done = format!("L_TMA_ST_DONE_{op_idx}");
    let mode = if drain_mode == DrainMode::ReduceAdd {
        TmaCopyMode::ReduceAdd
    } else {
        TmaCopyMode::Store
    };
    emit_tma_elected(body, role_ctx, "%p_tma", &done, |b| {
        emit_tma_atoms(b, vp, mode, tma_reg);
        b.emit(Line::instruction(Typed::BulkCommit));
        if !defer_wait {
            b.emit(Line::instruction(Typed::BulkWait { read: true, pending: 0 }));
        }
    });
    if !defer_wait {
        emit_role_sync(body, role_ctx)?;
    }
    Ok(())
}

/// Executes `cp.async.bulk.wait_group.read {read_remaining};` on the same issuing elected lane as
/// preceding deferred [`emit_tma_store`] calls, then synchronizes `role_ctx` so subsequent source
/// panel releases observe completion.
pub(super) fn emit_tma_bulk_wait(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    op_idx: usize,
    read_remaining: u8,
) -> Result<(), ScheduleLowerError> {
    let done = format!("L_TMA_BW_DONE_{op_idx}");
    emit_tma_elected(body, role_ctx, "%p_tma", &done, |b| {
        b.emit(Line::instruction(Typed::BulkWait { read: true, pending: read_remaining.into() }));
    });
    emit_role_sync(body, role_ctx)?;
    Ok(())
}

fn tma_store_mode_and_bounds(
    drain_mode: DrainMode,
    tile_map: Option<&ViewTileMap>,
    inner_elems: u32,
    row_extent: u32,
    force_row_check: bool,
) -> (TmaCopyMode<'static>, Option<u64>, Option<u64>) {
    let mode = if drain_mode == DrainMode::ReduceAdd {
        TmaCopyMode::ReduceAdd
    } else {
        TmaCopyMode::Store
    };
    let global_cols = tile_map
        .and_then(|tm| tm.global_shape.last().copied())
        .filter(|&gn| !gn.is_multiple_of(u64::from(inner_elems)));
    let global_rows = tile_map
        .and_then(|tm| {
            tm.global_shape
                .len()
                .checked_sub(2)
                .and_then(|ax| tm.global_shape.get(ax).copied())
        })
        .filter(|&gm| force_row_check || !gm.is_multiple_of(u64::from(row_extent)));
    (mode, global_cols, global_rows)
}

/// Emits chunked, bank-conflict-free swizzled hardware TMA `Tmem -> Gmem` bulk store (or
pub(super) struct TmemTmaStoreSpec<'a> {
    pub cta_group: u8,
    pub tmem_rows: u32,
    pub tma_reg: &'a str,
    pub vp: &'a TmaViewPlan,
    pub dst_dtype: ScalarDType,
    pub n_cols: u32,
    pub slice: &'a TmemSlice,
    pub stage_off: u32,
    pub buf_cnt: u32,
    pub tmem_turn_reg: Option<&'a str>,
    pub tile_map: Option<&'a ViewTileMap>,
    pub active_loop_trips: &'a [u64],
    pub drain_mode: DrainMode,
    pub allow_overlap_waves: bool,
}

/// Emits chunked `TMEM -> SMEM -> GMEM` hardware TMA store (`Store` or `ReduceAdd`).
pub(super) fn emit_tmem_tma_store(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    op_idx: usize,
    spec: TmemTmaStoreSpec<'_>,
) -> Result<(Option<usize>, bool), ScheduleLowerError> {
    let TmemTmaStoreSpec {
        cta_group,
        tmem_rows,
        tma_reg,
        vp,
        dst_dtype,
        n_cols,
        slice,
        stage_off,
        buf_cnt,
        tmem_turn_reg,
        tile_map,
        active_loop_trips,
        drain_mode,
        allow_overlap_waves,
    } = spec;
    if !slice.gaps.is_empty() {
        return Err(ScheduleLowerError::UnsupportedFeature(
            "chunked TMEM -> GMEM TmaTransfer requires contiguous TMEM slice".into(),
        ));
    }
    if role_ctx.span.threads != 128 || !role_ctx.span.start.is_multiple_of(128) {
        return Err(ScheduleLowerError::UnsupportedFeature(
            "TMEM -> GMEM TmaTransfer requires a 128-thread warpgroup-aligned role".into(),
        ));
    }
    let (layout_b_delta, _, segments) =
        tmem_drain_layout_segments(cta_group, tmem_rows, n_cols, !slice.gaps.is_empty());
    let is_layout_b = layout_b_delta.is_some();
    let mut atoms: Vec<(u32, u32)> = Vec::new();
    for (tmem_off, out_col, seg_w) in segments {
        if !seg_w.is_multiple_of(vp.atom_elems) {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "TMEM TMA segment width {seg_w} not divisible by atom_elems {}",
                vp.atom_elems
            )));
        }
        let mut sub = 0u32;
        while sub < seg_w {
            atoms.push((tmem_off + sub, out_col + sub));
            sub += vp.atom_elems;
        }
    }
    if atoms.is_empty() {
        return Ok((None, false));
    }
    emit_role_local_tid(body, role_ctx.span, "%r_i");
    body.emit(Line::scalar(Alu::ShrU32, "%r_row", [vreg_op("%r_i"), imm(5)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_off", [vreg_op("%r_row"), imm(21)]));
    body.emit(Line::scalar(Alu::OrB32, "%r_off", [vreg_op("%r_off"), vreg_op("%r_tmem")]));
    if let Some(tr) = tmem_turn_reg {
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), vreg_op(tr)]));
    }
    if slice.start != 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_off", [vreg_op("%r_off"), imm(slice.start as u64)]));
    }
    emit_tma_coords(body, vp.rank, tile_map, active_loop_trips)?;

    let chunk_bytes = vp.outer_rows * vp.atom_bytes;
    let row_passes = if is_layout_b { 2u32 } else { 128 / vp.outer_rows };
    if (!is_layout_b && (!matches!(row_passes, 1 | 2) || !128u32.is_multiple_of(vp.outer_rows)))
        || (is_layout_b && vp.outer_rows != 64)
    {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "TMEM -> GMEM TmaTransfer outer_rows {} incompatible with tmem_rows {tmem_rows}",
            vp.outer_rows
        )));
    }
    let vecs = vp.atom_bytes / 16;
    let reg_names: Vec<String> = (0..vp.atom_elems).map(|j| format!("%f_tld{j}")).collect();
    let reg_refs: Vec<&str> = reg_names.iter().map(String::as_str).collect();
    let (mode, global_cols, global_rows) = tma_store_mode_and_bounds(
        drain_mode,
        tile_map,
        vp.inner_elems,
        tmem_rows.saturating_mul(u32::from(cta_group)),
        false,
    );
    let mut last_tmem_wait: Option<usize> = None;

    let emit_smem_pack = |body: &mut Vec<Line>, row_reg: &str| -> Result<(), ScheduleLowerError> {
        for g in 0..vecs {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op(row_reg), imm(vp.atom_bytes as u64), imm((g * 16) as u64)]));
            emit_tma_swizzle(body, "%r_saddr", "%r_tmp", vp.swizzle);
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_tma_dst")]));
            match dst_dtype {
                ScalarDType::Bf16 | ScalarDType::F16 => {
                    let cvt = if dst_dtype == ScalarDType::Bf16 {
                        Alu::CvtBf16x2F32
                    } else {
                        Alu::CvtF16x2F32
                    };
                    let base = (g * 8) as usize;
                    for p in 0..4usize {
                        body.emit(Line::scalar(cvt, &format!("%b_tmast{p}"), [vreg_op(reg_refs[base + 2 * p + 1]), vreg_op(reg_refs[base + 2 * p])]));
                    }
                    body.emit(Line::instruction(Typed::Store {
                        space: ins::Space::Shared, ty: PtxType::B32, addr: "%r_saddr".into(),
                        src: ["%b_tmast0", "%b_tmast1", "%b_tmast2", "%b_tmast3"].map(vreg_op).to_vec(),
                    }));
                }
                ScalarDType::F32 => {
                    let base = (g * 4) as usize;
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(reg_refs[base]), vreg_op(reg_refs[base + 1]), vreg_op(reg_refs[base + 2]), vreg_op(reg_refs[base + 3])], addr: ins::Addr::from("%r_saddr") }));
                }
                other => {
                    return Err(ScheduleLowerError::UnsupportedFeature(format!(
                        "TMEM -> GMEM TmaTransfer unsupported output dtype {other:?}"
                    )));
                }
            }
        }
        Ok(())
    };
    let emit_tma_pass_issue = |b: &mut Vec<Line>,
                               dst_off_or_reg: Result<u32, &str>,
                               pass_out_col: u32,
                               pass_row_off: u32,
                               l_commit: String| {
        // Keep `cp.async.bulk.commit_group` 1-to-1 with buffer rotation even when an OOB tail
        // skips the TMA copy (empty commit group per PTX §9.7.8.24.6).
        let c1 = if pass_row_off == 0 {
            "%r_tmac1"
        } else {
            b.emit(Line::scalar(Alu::AddU32, "%r_tmarow", [vreg_op("%r_tmac1"), imm(pass_row_off as u64)]));
            "%r_tmarow"
        };
        if let Some(gm) = global_rows {
            b.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op(c1), imm(gm)]));
            b.emit(Line::guarded("%p_done", false, Typed::Bra { target: l_commit.to_string() }));
        }
        let c0 = if pass_out_col == 0 {
            "%r_tmac0"
        } else {
            b.emit(Line::scalar(Alu::AddU32, "%r_tmac0_cur", [vreg_op("%r_tmac0"), imm(pass_out_col as u64)]));
            "%r_tmac0_cur"
        };
        if let Some(gn) = global_cols {
            b.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op(c0), imm(gn)]));
            b.emit(Line::guarded("%p_done", false, Typed::Bra { target: l_commit.to_string() }));
        }
        let src_reg = match dst_off_or_reg {
            Ok(dst_off) => {
                b.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm(dst_off as u64)]));
                "%r_tma_dst"
            }
            Err(reg) => reg,
        };
        let coords = [c0, c1, "%r_tmac2"];
        emit_tma_copy(b, vp.rank, mode, src_reg, tma_reg, &coords[..usize::from(vp.rank)]);
        b.emit(Line::Label(l_commit.to_string()));
        b.emit(Line::instruction(Typed::BulkCommit));
    };
    let dual_4warp = row_passes == 2 && buf_cnt >= 3;
    let total_issues = (atoms.len() as u32) * row_passes;
    let overlap_waves = allow_overlap_waves
        && active_loop_trips.len() == 1
        && ((dual_4warp && buf_cnt >= 3) || (!dual_4warp && buf_cnt >= 2));
    let dynamic_slot_wrap = overlap_waves && !total_issues.is_multiple_of(buf_cnt);

    for (ai, &(tmem_col, out_col)) in atoms.iter().enumerate() {
        // Issue `tcgen05.ld` BEFORE waiting for prior TMA store buffer reuse so TMEM read latency
        // overlaps in-flight TMA GMEM stores.
        if tmem_col == 0 {
            emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &reg_refs, "%r_off");
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_off"), imm(tmem_col as u64)]));
            emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &reg_refs, "%r_idx");
        }
        emit_tcgen05_wait_ld(body);
        last_tmem_wait = Some(body.len());

        if dual_4warp {
            // Simultaneous 4-warp 3-buffer TMA store: warps 0..1 write `slot_lo = (c) % buf_cnt`
            // and warps 2..3 write `slot_hi = (c + 1) % buf_cnt` in ONE barrier/fence pass while
            // `(c - 1) % buf_cnt` stays in flight under `wait_group.read 1` (cutting barriers,
            // fences, and epilogue SASS size by 2× and overlapping across persistent waves).
            if ai >= 1 || overlap_waves {
                let wdone = format!("L_TMEM_TMA_W_{op_idx}_{ai}");
                emit_tma_elected(body, role_ctx, "%p_tma", &wdone, |b| {
                    b.emit(Line::instruction(Typed::BulkWait { read: true, pending: 1 }));
                });
                emit_role_sync(body, role_ctx)?;
            }
            let (lo_dst, hi_dst) = if dynamic_slot_wrap {
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_lp0")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_tmp"), imm(total_issues as u64), imm(((ai as u32) * 2) as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_lrem", [vreg_op("%r_tmp"), imm(buf_cnt as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_lcoord", [vreg_op("%r_lrem"), imm(1)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_lcoord"), imm(buf_cnt as u64)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_lcoord", [imm(0), vreg_op("%r_lcoord"), vreg_op("%p_done")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_lrem", [vreg_op("%r_lrem"), imm(chunk_bytes as u64), imm(stage_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_lrem", [vreg_op("%r_smem"), vreg_op("%r_lrem")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_lcoord", [vreg_op("%r_lcoord"), imm(chunk_bytes as u64), imm(stage_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_lcoord", [vreg_op("%r_smem"), vreg_op("%r_lcoord")]));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_row", [vreg_op("%r_i"), imm(64)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_i"), vreg_op("%p_done")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_tma_dst", [vreg_op("%r_lcoord"), vreg_op("%r_lrem"), vreg_op("%p_done")]));
                (Err("%r_lrem"), Err("%r_lcoord"))
            } else {
                let lo_off = stage_off + (((ai as u32) * 2) % buf_cnt) * chunk_bytes;
                let hi_off = stage_off + (((ai as u32) * 2 + 1) % buf_cnt) * chunk_bytes;
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_row", [vreg_op("%r_i"), imm(64)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_i"), vreg_op("%p_done")]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_tma_dst", [imm(hi_off as u64), imm(lo_off as u64), vreg_op("%p_done")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), vreg_op("%r_tma_dst")]));
                (Ok(lo_off), Ok(hi_off))
            };
            emit_smem_pack(body, "%r_row")?;
            emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                .map_err(ScheduleLowerError::UnsupportedFeature)?;
            emit_role_sync(body, role_ctx)?;
            let sdone = format!("L_TMEM_TMA_S_{op_idx}_{ai}");
            emit_tma_elected(body, role_ctx, "%p_tma", &sdone, |b| {
                emit_tma_pass_issue(b, lo_dst, out_col, 0, format!("L_TMEM_TMA_C_{op_idx}_{ai}_0"));
                let hi_col = if is_layout_b { out_col + n_cols / 2 } else { out_col };
                let hi_row = if is_layout_b { 0 } else { vp.outer_rows };
                emit_tma_pass_issue(b, hi_dst, hi_col, hi_row, format!("L_TMEM_TMA_C_{op_idx}_{ai}_1"));
            });
            continue;
        }

        for rp in 0..row_passes {
            let issue_idx = (ai as u32) * row_passes + rp;
            if issue_idx >= buf_cnt || overlap_waves {
                let wdone = format!("L_TMEM_TMA_W_{op_idx}_{ai}_{rp}");
                emit_tma_elected(body, role_ctx, "%p_tma", &wdone, |b| {
                    b.emit(Line::instruction(Typed::BulkWait { read: true, pending: buf_cnt - 1 }));
                });
                emit_role_sync(body, role_ctx)?;
            }

            let dst_arg = if dynamic_slot_wrap {
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_lp0")]));
                if buf_cnt == 2 {
                    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                    if issue_idx % 2 == 1 {
                        body.emit(Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                    }
                } else {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_tmp"), imm(total_issues as u64), imm(issue_idx as u64)]));
                    if buf_cnt.is_power_of_two() {
                        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm((buf_cnt - 1) as u64)]));
                    } else {
                        body.emit(Line::scalar(Alu::RemU32, "%r_tmp", [vreg_op("%r_tmp"), imm(buf_cnt as u64)]));
                    }
                }
                body.emit(Line::scalar(Alu::MadLoU32, "%r_lrem", [vreg_op("%r_tmp"), imm(chunk_bytes as u64), imm(stage_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_lrem", [vreg_op("%r_smem"), vreg_op("%r_lrem")]));
                body.emit(Line::scalar(Alu::MovU32, "%r_tma_dst", [vreg_op("%r_lrem")]));
                Err("%r_lrem")
            } else {
                let dst_off = stage_off + (issue_idx % buf_cnt) * chunk_bytes;
                body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm(dst_off as u64)]));
                Ok(dst_off)
            };
            let st_skip = (row_passes == 2).then(|| format!("L_TMEM_TMA_HS_{op_idx}_{ai}_{rp}"));
            let row_reg = if let Some(ref lbl) = st_skip {
                if rp == 0 {
                    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(64)]));
                    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: lbl.to_string() }));
                    "%r_i"
                } else {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_done", [vreg_op("%r_i"), imm(64)]));
                    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: lbl.to_string() }));
                    body.emit(Line::scalar(Alu::SubU32, "%r_row", [vreg_op("%r_i"), imm(64)]));
                    "%r_row"
                }
            } else {
                "%r_i"
            };
            emit_smem_pack(body, row_reg)?;
            if let Some(ref lbl) = st_skip {
                body.emit(Line::Label(lbl.to_string()));
            }
            emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
                .map_err(ScheduleLowerError::UnsupportedFeature)?;
            emit_role_sync(body, role_ctx)?;
            let sdone = format!("L_TMEM_TMA_S_{op_idx}_{ai}_{rp}");
            let pass_out_col = if is_layout_b && rp == 1 {
                out_col + n_cols / 2
            } else {
                out_col
            };
            let pass_row_off = if is_layout_b { 0 } else { rp * vp.outer_rows };
            emit_tma_elected(body, role_ctx, "%p_tma", &sdone, |b| {
                emit_tma_pass_issue(b, dst_arg, pass_out_col, pass_row_off, format!("L_TMEM_TMA_C_{op_idx}_{ai}_{rp}"));
            });
        }
    }
    if !overlap_waves {
        let fdone = format!("L_TMEM_TMA_F_{op_idx}");
        emit_tma_elected(body, role_ctx, "%p_tma", &fdone, |b| {
            b.emit(Line::instruction(Typed::BulkWait { read: true, pending: 0 }));
        });
        emit_role_sync(body, role_ctx)?;
    }
    Ok((last_tmem_wait, overlap_waves))
}

/// Emits final `cp.async.bulk.wait_group.read 0;` + role sync once after an enclosing persistent
/// loop exits so Blackwell `Tmem -> Gmem` TMA stores overlap cleanly across waves.
pub(super) fn emit_tmem_tma_exit_drain(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    tag: &str,
) -> Result<(), ScheduleLowerError> {
    let fdone = format!("L_TMEM_TMA_EXIT_{tag}");
    emit_tma_elected(body, role_ctx, "%p_tma", &fdone, |b| {
        b.emit(Line::instruction(Typed::BulkWait { read: true, pending: 0 }));
    });
    emit_role_sync(body, role_ctx)?;
    Ok(())
}

pub(super) struct WgmmaRegTmaStoreSpec<'a> {
    pub wg_bar_ids: (u32, u32),
    pub atom_n: u32,
    pub tma_reg: &'a str,
    pub vp: &'a TmaViewPlan,
    pub dst_dtype: ScalarDType,
    pub n_cols: u32,
    pub stage_off: u32,
    pub buf_cnt: u32,
    pub cluster_gt1: bool,
    pub tile_map: Option<&'a ViewTileMap>,
    pub active_loop_trips: &'a [u64],
    pub drain_mode: DrainMode,
    pub allow_overlap_waves: bool,
}

/// Emits Hopper WGMMA (`64 × N`) `stmatrix` / swizzled `st.shared.v2.f32` + TMA store.
/// Returns `true` iff persistent wave-overlap left in-flight TMA stores needing a loop-exit drain.
pub(super) fn emit_wgmma_reg_tma_store(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    op_idx: usize,
    spec: WgmmaRegTmaStoreSpec<'_>,
) -> Result<bool, ScheduleLowerError> {
    let WgmmaRegTmaStoreSpec {
        wg_bar_ids,
        atom_n,
        tma_reg,
        vp,
        dst_dtype,
        n_cols,
        stage_off,
        buf_cnt,
        cluster_gt1,
        tile_map,
        active_loop_trips,
        drain_mode,
        allow_overlap_waves,
    } = spec;
    if !matches!(role_ctx.span.threads, 128 | 256) || !role_ctx.span.start.is_multiple_of(128) {
        return Err(ScheduleLowerError::UnsupportedFeature(
            "Reg -> GMEM TmaTransfer requires a 128- or 256-thread warpgroup-aligned role".into(),
        ));
    }
    let num_wgs = role_ctx.span.threads / 128;
    let total_rows = 64 * num_wgs;
    if vp.outer_rows != 64 {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "Reg -> GMEM TmaTransfer expects 64-row per-WG TMA box, got {}",
            vp.outer_rows
        )));
    }
    if n_cols != atom_n || !n_cols.is_multiple_of(vp.atom_elems) || !vp.atom_elems.is_multiple_of(8) {
        return Err(ScheduleLowerError::UnsupportedFeature(format!(
            "Reg -> GMEM TmaTransfer requires single WGMMA atom N={atom_n} matching n_cols={n_cols} divisible by atom_elems={}",
            vp.atom_elems
        )));
    }
    let bank = format!("%f_wg{atom_n}_");
    emit_role_local_tid(body, role_ctx.span, "%r_i");
    emit_tma_coords(body, vp.rank, tile_map, active_loop_trips)?;

    let wg_chunk_bytes = 64 * vp.atom_bytes;
    if num_wgs == 2 {
        // Split 256-thread cooperative role into two independent 128-thread warpgroups, each
        // owning a private `buf_cnt × 64-row` SMEM staging bank and issuing its own `[64, atom]`
        // TMA stores with WG-local barriers (`13`/`14`), eliminating cross-WG epilogue stalls.
        body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_i"), imm(7)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_i", [vreg_op("%r_i"), imm(127)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tmac1", [vreg_op("%r_tmp"), imm(64), vreg_op("%r_tmac1")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tmarow", [vreg_op("%r_tmp"), imm((buf_cnt * wg_chunk_bytes) as u64), imm(stage_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmarow", [vreg_op("%r_smem"), vreg_op("%r_tmarow")]));
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_tmarow", [vreg_op("%r_smem"), imm(stage_off as u64)]));
    }
    let (mode, global_cols, global_rows) = tma_store_mode_and_bounds(
        drain_mode,
        tile_map,
        vp.inner_elems,
        if cluster_gt1 { total_rows.saturating_mul(2) } else { total_rows },
        false,
    );

    let emit_wg_sync = |b: &mut Vec<Line>, tag: &str| -> Result<(), ScheduleLowerError> {
        if num_wgs == 2 {
            let b1 = format!("L_REG_TMA_B1_{op_idx}_{tag}");
            let bd = format!("L_REG_TMA_BD_{op_idx}_{tag}");
            b.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_tid"), imm((role_ctx.span.start + 128) as u64)]));
            b.emit(Line::guarded("%p_done", false, Typed::Bra { target: b1.to_string() }));
            b.emit(Line::instruction(Typed::BarSync { id: wg_bar_ids.0, threads: Some(128), aligned: false }));
            b.emit(Line::instruction(Typed::Bra { target: bd.to_string() }));
            b.emit(Line::Label(b1.to_string()));
            b.emit(Line::instruction(Typed::BarSync { id: wg_bar_ids.1, threads: Some(128), aligned: false }));
            b.emit(Line::Label(bd.to_string()));
            Ok(())
        } else {
            emit_role_sync(b, role_ctx)
        }
    };
    let emit_wg_elected = |b: &mut Vec<Line>, done_lbl: &str, issue: &dyn Fn(&mut Vec<Line>)| {
        if num_wgs == 2 {
            emit_elected_region(b, "%p_tma", done_lbl, false, "%r_i", issue);
        } else {
            emit_tma_elected(b, role_ctx, "%p_tma", done_lbl, issue);
        }
    };

    match dst_dtype {
        ScalarDType::Bf16 | ScalarDType::F16 => {
            body.emit(Line::scalar(Alu::ShrU32, "%r_row", [vreg_op("%r_i"), imm(5)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_col", [vreg_op("%r_i"), imm(31)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_row", [vreg_op("%r_row"), imm(4)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_col"), imm(15)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_row", [vreg_op("%r_row"), vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_stm_base", [vreg_op("%r_row"), imm(vp.atom_bytes as u64)]));
            if vp.atom_elems >= 16 {
                body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_col"), imm(4)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_stm_base", [vreg_op("%r_stm_base"), vreg_op("%r_tmp")]));
            }
        }
        ScalarDType::F32 => {
            body.emit(Line::scalar(Alu::ShrU32, "%r_row", [vreg_op("%r_i"), imm(5)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_col", [vreg_op("%r_i"), imm(31)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_col"), imm(2)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_row", [vreg_op("%r_row"), imm(16), vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_col", [vreg_op("%r_col"), imm(3)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_col", [vreg_op("%r_col"), imm(3)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_stm_r0", [vreg_op("%r_row"), imm(vp.atom_bytes as u64), vreg_op("%r_col")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_stm_r1", [vreg_op("%r_stm_r0"), imm((8 * vp.atom_bytes) as u64)]));
        }
        other => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "Reg -> GMEM TmaTransfer unsupported output dtype {other:?}"
            )));
        }
    }

    let ep_groups = vp.atom_elems / 8;
    let overlap_waves = allow_overlap_waves && active_loop_trips.len() == 1 && buf_cnt >= 2;
    let dynamic_slot_wrap = overlap_waves && !vp.num_atoms.is_multiple_of(buf_cnt);
    for ai in 0..vp.num_atoms {
        if ai >= buf_cnt || overlap_waves {
            let wdone = format!("L_REG_TMA_W_{op_idx}_{ai}");
            emit_wg_elected(body, &wdone, &|b| {
                b.emit(Line::instruction(Typed::BulkWait { read: true, pending: buf_cnt - 1 }));
            });
            emit_wg_sync(body, &format!("W_{ai}"))?;
        }
        // When overlapping TMA stores across persistent waves with non-aligned atom counts
        // (e.g. BF16 N=192 -> 3 B128 atoms across 2 staging buffers), rotate by the cumulative
        // issue index `(wave * num_atoms + ai) % buf_cnt` so wave `w+1` never overwrites the
        // still-in-flight final buffer from wave `w`.
        if dynamic_slot_wrap {
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_lp0")]));
            if buf_cnt == 2 {
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                if ai % 2 == 1 {
                    body.emit(Line::scalar(Alu::XorB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                }
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_tmp"), imm(vp.num_atoms as u64), imm(ai as u64)]));
                if buf_cnt.is_power_of_two() {
                    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm((buf_cnt - 1) as u64)]));
                } else {
                    body.emit(Line::scalar(Alu::RemU32, "%r_tmp", [vreg_op("%r_tmp"), imm(buf_cnt as u64)]));
                }
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_tma_dst", [vreg_op("%r_tmp"), imm(wg_chunk_bytes as u64), vreg_op("%r_tmarow")]));
        } else {
            let dst_off_rel = (ai % buf_cnt) * wg_chunk_bytes;
            if dst_off_rel == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_tma_dst", [vreg_op("%r_tmarow")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_tmarow"), imm(dst_off_rel as u64)]));
            }
        }
        let g_start = ai * ep_groups;
        match dst_dtype {
            ScalarDType::Bf16 | ScalarDType::F16 => {
                let cvt = if dst_dtype == ScalarDType::Bf16 {
                    Alu::CvtBf16x2F32
                } else {
                    Alu::CvtF16x2F32
                };
                if vp.atom_elems >= 16 {
                    let pairs = vp.atom_elems / 16;
                    for q in 0..pairs {
                        let br0 = (g_start + 2 * q) * 4;
                        let br1 = (g_start + 2 * q + 1) * 4;
                        body.emit(Line::scalar(cvt, "%b_tmast0", [vreg_op(&format!("{bank}{}", br0 + 1)), vreg_op(&format!("{bank}{br0}"))]));
                        body.emit(Line::scalar(cvt, "%b_tmast1", [vreg_op(&format!("{bank}{}", br0 + 3)), vreg_op(&format!("{bank}{}", br0 + 2))]));
                        body.emit(Line::scalar(cvt, "%b_tmast2", [vreg_op(&format!("{bank}{}", br1 + 1)), vreg_op(&format!("{bank}{br1}"))]));
                        body.emit(Line::scalar(cvt, "%b_tmast3", [vreg_op(&format!("{bank}{}", br1 + 3)), vreg_op(&format!("{bank}{}", br1 + 2))]));
                        if q == 0 {
                            body.emit(Line::scalar(Alu::MovU32, "%r_saddr", [vreg_op("%r_stm_base")]));
                        } else {
                            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_stm_base"), imm((q * 32) as u64)]));
                        }
                        emit_tma_swizzle(body, "%r_saddr", "%r_tmp", vp.swizzle);
                        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tma_dst"), vreg_op("%r_saddr")]));
                        emit_stmatrix(
                            body,
                            CopyAtom::StMatrix { matrices: 4, transpose: false },
                            "%r_saddr",
                            &["%b_tmast0", "%b_tmast1", "%b_tmast2", "%b_tmast3"],
                        );
                    }
                } else {
                    let br0 = g_start * 4;
                    body.emit(Line::scalar(cvt, "%b_tmast0", [vreg_op(&format!("{bank}{}", br0 + 1)), vreg_op(&format!("{bank}{br0}"))]));
                    body.emit(Line::scalar(cvt, "%b_tmast1", [vreg_op(&format!("{bank}{}", br0 + 3)), vreg_op(&format!("{bank}{}", br0 + 2))]));
                    body.emit(Line::scalar(Alu::MovU32, "%r_saddr", [vreg_op("%r_stm_base")]));
                    emit_tma_swizzle(body, "%r_saddr", "%r_tmp", vp.swizzle);
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tma_dst"), vreg_op("%r_saddr")]));
                    emit_stmatrix(
                        body,
                        CopyAtom::StMatrix { matrices: 2, transpose: false },
                        "%r_saddr",
                        &["%b_tmast0", "%b_tmast1"],
                    );
                }
            }
            ScalarDType::F32 => {
                for lg in 0..ep_groups {
                    let br = (g_start + lg) * 4;
                    for (r_base, r_lo, r_hi) in [("%r_stm_r0", br, br + 1), ("%r_stm_r1", br + 2, br + 3)] {
                        if lg == 0 {
                            body.emit(Line::scalar(Alu::MovU32, "%r_saddr", [vreg_op(r_base)]));
                        } else {
                            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(r_base), imm((lg * 32) as u64)]));
                        }
                        emit_tma_swizzle(body, "%r_saddr", "%r_tmp", vp.swizzle);
                        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_tma_dst"), vreg_op("%r_saddr")]));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("{bank}{r_lo}")), vreg_op(&format!("{bank}{r_hi}"))], addr: ins::Addr::from("%r_saddr") }));
                    }
                }
            }
            _ => unreachable!(),
        }
        emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
            .map_err(ScheduleLowerError::UnsupportedFeature)?;
        emit_wg_sync(body, &format!("S_{ai}"))?;
        let out_col = ai * vp.atom_elems;
        let sdone = format!("L_REG_TMA_S_{op_idx}_{ai}");
        let l_commit = format!("L_REG_TMA_C_{op_idx}_{ai}");
        emit_wg_elected(body, &sdone, &|b| {
            if let Some(gm) = global_rows {
                b.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_tmac1"), imm(gm)]));
                b.emit(Line::guarded("%p_done", false, Typed::Bra { target: l_commit.to_string() }));
            }
            let c0 = if out_col == 0 {
                "%r_tmac0"
            } else {
                b.emit(Line::scalar(Alu::AddU32, "%r_tmac0_cur", [vreg_op("%r_tmac0"), imm(out_col as u64)]));
                "%r_tmac0_cur"
            };
            if let Some(gn) = global_cols {
                b.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op(c0), imm(gn)]));
                b.emit(Line::guarded("%p_done", false, Typed::Bra { target: l_commit.to_string() }));
            }
            let coords = [c0, "%r_tmac1", "%r_tmac2"];
            emit_tma_copy(b, vp.rank, mode, "%r_tma_dst", tma_reg, &coords[..usize::from(vp.rank)]);
            b.emit(Line::Label(l_commit.to_string()));
            b.emit(Line::instruction(Typed::BulkCommit));
        });
    }
    if !overlap_waves {
        let fdone = format!("L_REG_TMA_F_{op_idx}");
        emit_wg_elected(body, &fdone, &|b| {
            b.emit(Line::instruction(Typed::BulkWait { read: false, pending: 0 }));
        });
    }
    Ok(overlap_waves)
}

/// Emits final `cp.async.bulk.wait_group 0;` once after an enclosing persistent loop exits so
/// in-flight per-WG `Reg -> GMEM` TMA stores overlap across waves without blocking wave transitions.
pub(super) fn emit_wgmma_reg_tma_exit_drain(
    body: &mut Vec<Line>,
    role_ctx: RoleCtx,
    tag: &str,
) {
    let done_lbl = format!("L_REG_TMA_EXIT_{tag}");
    if role_ctx.span.threads == 256 && role_ctx.span.start.is_multiple_of(128) {
        emit_role_local_tid(body, role_ctx.span, "%r_i");
        body.emit(Line::scalar(Alu::AndB32, "%r_i", [vreg_op("%r_i"), imm(127)]));
        emit_elected_region(body, "%p_tma", &done_lbl, false, "%r_i", |b| {
            b.emit(Line::instruction(Typed::BulkWait { read: false, pending: 0 }));
        });
    } else {
        emit_tma_elected(body, role_ctx, "%p_tma", &done_lbl, |b| {
            b.emit(Line::instruction(Typed::BulkWait { read: false, pending: 0 }));
        });
    }
}

/// Checks whether a `KernelSchedule` uses any `TmaTransfer` op on `ring`.
pub(super) fn ring_is_tma(plan: &TmaSchedulePlan, ring: u32) -> bool {
    plan.tma_rings.contains(&ring)
}

/// Resolves the `RingCycle` loop depth attached to `op_idx` (from `RingCycle` or `TmaTransfer`).
pub(super) fn op_ring_cycle_depth(prog: &TiledProgram, op_idx: usize) -> Option<u8> {
    match prog.op_attachment(op_idx) {
        Some(TileOpAttachment::RingCycle { loop_depth }) => Some(*loop_depth),
        Some(TileOpAttachment::TmaTransfer { ring_cycle_depth, .. }) => *ring_cycle_depth,
        _ => None,
    }
}

/// Finds the ring whose `full_barrier` or `empty_barrier` matches `barrier`.
pub(super) fn ring_for_barrier(schedule: &KernelSchedule, barrier: u32) -> Option<(u32, u32, bool)> {
    schedule.rings.iter().find_map(|r| {
        if r.full_barrier == barrier {
            Some((r.id, r.stages, true))
        } else if r.empty_barrier == barrier {
            Some((r.id, r.stages, false))
        } else {
            None
        }
    })
}

fn emit_window(
    body: &mut Vec<Line>,
    (name, window, view): (&str, TensorWindow, &TmaViewPlan),
    copy: TmaCopy<'_>,
    dtype: MmaDType,
    layout: rime_cute::BoxLayout,
) {
    use crate::codegen::tma::TileRows;
    use rime_cute::Partition;
    tb::emit_load_tma_map(body, "%rd_tma_tmp", name);
    let origin = match window.rows {
        TileRows::Heads { row, .. } | TileRows::Tokens { row, .. } | TileRows::Pages { row, .. } => row,
    };
    let col = if window.partition == Some(Partition::Columns) {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_window_col", [vreg_op("%r_rank"), imm(view.inner_elems as u64)]));
        Some(("%r_window_col", "%r_tma_col"))
    } else if window.offset[1] != 0 {
        body.emit(Line::scalar(Alu::MovU32, "%r_window_col", [imm(window.offset[1] as u64)]));
        Some(("%r_window_col", "%r_tma_col"))
    } else {
        None
    };
    for panel in 0..layout.panels {
        let offset = window.offset[0] + panel * layout.rows;
        let mut row = origin;
        if offset != 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_window_row", [vreg_op(row), imm(offset as u64)]));
            row = "%r_window_row";
        }
        if window.partition == Some(Partition::Rows) {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_window_row", [vreg_op("%r_rank"), imm(layout.rows as u64), vreg_op(row)]));
            row = "%r_window_row";
        }
        let at = match window.rows {
            TileRows::Heads { bh, .. } => TileRows::Heads { row, bh },
            TileRows::Tokens { head, batch, .. } => TileRows::Tokens { row, head, batch },
            TileRows::Pages { page, head, .. } => TileRows::Pages { row, page, head },
        };
        let dst = if panel == 0 {
            "%r_tma_dst"
        } else {
            let bytes = panel * layout.pitch * view.atom_bytes;
            body.emit(Line::scalar(Alu::AddU32, "%r_window_dst", [vreg_op("%r_tma_dst"), imm(bytes as u64)]));
            "%r_window_dst"
        };
        emit_tma_tile_atoms_rolled(
            body, (dtype, view.swizzle), (view.inner_elems, view.outer_rows, layout.rows, layout.box_rows),
            (dst, "%rd_tma_tmp"), col, at, copy,
        );
    }
}

pub(super) fn box_layout(window: TensorWindow, view: &TmaViewPlan) -> Result<rime_cute::BoxLayout, ScheduleLowerError> {
    let height = window.box_rows.unwrap_or(view.outer_rows);
    // A packed descriptor advances in physical tokens. Its destination
    // advances in logical rows within the same swizzle atom.
    rime_cute::BoxLayout::project(view.outer_rows, height, window.packed, window.packed > 1)
        .ok_or_else(|| ScheduleLowerError::Emit(format!("invalid window {window:?} for {view:?}")))
}

pub(super) fn emit_window_load(
    body: &mut Vec<Line>,
    role: RoleCtx,
    op: usize,
    binding: (&str, TensorWindow, &TmaViewPlan),
    (base, stride, offset, bar, slot, stages, depth): (u32, u32, u32, u32, u32, u32, Option<u8>),
) -> Result<(), ScheduleLowerError> {
    let (_, window, view) = binding;
    let layout = box_layout(window, view)?;
    if let Some(depth) = depth {
        emit_slot_cursor(body, depth, slot, stages, 0, 0);
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tma_dst", [vreg_op("%r_rslot"), imm(stride as u64), imm((base + offset) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_tma_dst"), vreg_op("%r_smem")]));
        emit_rslot_bar_addr(body, bar);
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm((base + slot * stride + offset) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_smem"), imm((bar + slot * 8) as u64)]));
    }
    let dtype = match view.data_type {
        crate::codegen::tma::TmaDataType::BFloat16 => MmaDType::Bf16,
        crate::codegen::tma::TmaDataType::Float16 => MmaDType::F16,
        crate::codegen::tma::TmaDataType::Float32 => MmaDType::Tf32,
        dt => return Err(ScheduleLowerError::UnsupportedFeature(format!("window load dtype {dt:?}"))),
    };
    emit_elected_tma_issue(body, "%p_tma", &format!("L_WINDOW_{op}"), role.span.threads == 32, |b| {
        let copy = if window.partition.is_some() {
            direct_completion_to_leader(b);
            TmaCopy::PairedLoad(("%r_bar", 0))
        } else {
            TmaCopy::Load(("%r_bar", 0))
        };
        emit_window(b, binding, copy, dtype, layout);
    });
    Ok(())
}

pub(super) fn emit_window_reduce_panel(
    body: &mut Vec<Line>,
    role: RoleCtx,
    op: usize,
    binding: (&str, TensorWindow, &TmaViewPlan),
    (src, defer): (u32, bool),
) -> Result<(), ScheduleLowerError> {
    let layout = box_layout(binding.1, binding.2)?;
    body.emit(Line::scalar(Alu::AddU32, "%r_tma_dst", [vreg_op("%r_smem"), imm(src as u64)]));
    emit_elected_tma_issue(body, "%p_tma", &format!("L_WINDOW_{op}"), role.span.threads == 32, |b| {
        emit_window(b, binding, TmaCopy::ReduceAdd, MmaDType::Tf32, layout);
        b.emit(Line::instruction(Typed::BulkCommit));
        if !defer {
            b.emit(Line::instruction(Typed::BulkWait { read: true, pending: 0 }));
        }
    });
    Ok(())
}

pub(super) fn emit_slot_cursor(
    body: &mut Vec<Line>,
    loop_depth: u8,
    offset: u32,
    stages: u32,
    phase_xor: u32,
    sub_lap: u32,
) {
    emit_ring_cursor(
        body,
        RingCursorSpec {
            loop_depth,
            offset,
            stages,
            phase_xor,
            sub_lap,
            outer_k_tiles: 0,
            tracked_cursor: None,
        },
    );
}

pub(super) fn emit_rslot_bar_addr(body: &mut Vec<Line>, bar_off: u32) {
    body.emit(Line::scalar(Alu::MadLoU32, "%r_bar", [vreg_op("%r_rslot"), imm(8), imm(bar_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_bar"), vreg_op("%r_smem")]));
}

pub(super) fn emit_rslot_bar_wait(body: &mut Vec<Line>, bar_off: u32, label: &str) {
    emit_rslot_bar_addr(body, bar_off);
    tb::emit_mbar_wait(body, label, "%p_wait", "%r_bar", crate::codegen::inst::register("%r_rpar"), false);
}

pub(super) fn emit_rslot_bar_arrive(body: &mut Vec<Line>, bar_off: u32, done_lbl: &str) {
    body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: done_lbl.to_string() }));
    emit_rslot_bar_addr(body, bar_off);
    body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }));
    body.emit(Line::Label(done_lbl.to_string()));
}
