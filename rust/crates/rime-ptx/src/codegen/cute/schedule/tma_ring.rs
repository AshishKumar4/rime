//! Native Hopper/Blackwell hardware TMA (`cp.async.bulk.tensor.{2d,3d,4d}`) and rolling
//! multi-stage ring cursor lowering (`TileOpAttachment::TmaTransfer` & `TileOpAttachment::RingCycle`)
//! for the unified `cute::schedule` pipeline.

use std::collections::{BTreeMap, BTreeSet};

use rime_schedule::ir::{
    BufferId, KernelSchedule, MemorySpace, ScalarDType, ScheduleOp, Scope, TargetCapabilities,
    TensorView,
};
use rime_schedule::tile_graph::{
    DrainMode, GridAxis, TileIndexSource, TileOpAttachment, TiledProgram, ViewTileMap,
};

use super::product::Products;
use super::{
    RoleCtx, ScheduleLowerError, emit_role_guard_enter, emit_role_sync, scalar_elem_bytes,
};
use crate::codegen::abi::{
    FormalTmaExpectation, derive_expected_head_tma_spec, derive_expected_tma_spec_with_dtype,
    swizzle_mode_to_tma_swizzle,
};
use crate::codegen::cute::sync::{emit_elected_region, emit_mbar_arrive, emit_proxy_fence};
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType, SwizzleMode};
use crate::codegen::tma::{
    TmaDataType, TmaSwizzle, optimal_swizzle_for_inner_bytes, tma_atom_bytes,
};

/// Derived hardware TMA descriptor contract for one GMEM view bound via `TmaTransfer`.
#[derive(Debug, Clone)]
pub(super) struct TmaViewPlan {
    pub(super) is_output: bool,
    pub(super) rank: u8,
    pub(super) elem_bytes: u32,
    pub(super) inner_elems: u32,
    pub(super) outer_rows: u32,
    pub(super) swizzle: SwizzleMode,
    pub(super) data_type: TmaDataType,
    pub(super) atom_bytes: u32,
    pub(super) num_atoms: u32,
    pub(super) atom_elems: u32,
}

impl TmaViewPlan {
    /// Derives the exact `FormalTmaExpectation` matching this descriptor's PTX issue box & swizzle.
    pub(super) fn expectation(&self, param_index: u8) -> Result<FormalTmaExpectation, ScheduleLowerError> {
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
            derive_expected_head_tma_spec(param_index, self.outer_rows, self.inner_elems, mma_dt, self.swizzle)
                .map_err(ScheduleLowerError::UnsupportedFeature)
        } else {
            derive_expected_tma_spec_with_dtype(
                param_index,
                self.rank,
                self.outer_rows,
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
    /// `(loop_depth, stages, bytes_per_stage)` when driven by `TileOpAttachment::RingCycle`.
    pub(super) dyn_cycle: Option<(u8, u32, u32)>,
}

/// Planned TMA descriptors and rolling ring metadata across a `TiledProgram`.
#[derive(Default)]
pub(super) struct TmaSchedulePlan {
    pub(super) views: BTreeMap<BufferId, TmaViewPlan>,
    pub(super) tma_rings: BTreeSet<u32>,
    pub(super) uses_tma: bool,
    pub(super) uses_ring_cycle: bool,
}

fn scalar_dtype_to_tma(dt: ScalarDType) -> Result<TmaDataType, ScheduleLowerError> {
    match dt {
        ScalarDType::F32 => Ok(TmaDataType::Float32),
        ScalarDType::Bf16 => Ok(TmaDataType::BFloat16),
        ScalarDType::F16 => Ok(TmaDataType::Float16),
        ScalarDType::F8E4M3 | ScalarDType::F8E5M2 | ScalarDType::I8 | ScalarDType::U8 => {
            Ok(TmaDataType::Uint8)
        }
        ScalarDType::I32 => Ok(TmaDataType::Int32),
        ScalarDType::U32 => Ok(TmaDataType::Uint32),
        ScalarDType::F64 => Ok(TmaDataType::Float64),
        other => Err(ScheduleLowerError::UnsupportedFeature(format!(
            "TmaTransfer does not support dtype {other:?}"
        ))),
    }
}

fn tma_swizzle_to_mode(swz: TmaSwizzle) -> SwizzleMode {
    match swz {
        TmaSwizzle::None => SwizzleMode::None,
        TmaSwizzle::B32 => SwizzleMode::B32,
        TmaSwizzle::B64 => SwizzleMode::B64,
        TmaSwizzle::B128 | TmaSwizzle::B128Atom32B | TmaSwizzle::B128Atom32BFlip8B | TmaSwizzle::B128Atom64B => {
            SwizzleMode::B128
        }
    }
}

impl TmaSchedulePlan {
    pub(super) fn plan(
        prog: &TiledProgram,
        caps: TargetCapabilities,
        view_by_id: &BTreeMap<BufferId, &TensorView>,
        products: &Products,
    ) -> Result<Self, ScheduleLowerError> {
        let mut plan = Self::default();
        let sched = &prog.schedule;
        let mut tma_gmem_views: BTreeSet<BufferId> = BTreeSet::new();
        let mut non_tma_gmem_views: BTreeSet<BufferId> = BTreeSet::new();

        for (&op_idx, att) in &prog.op_attachments {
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
            let ScheduleOp::AsyncCopy { src, dst, ring, .. } = sched.ops[op_idx] else {
                return Err(ScheduleLowerError::UnsupportedFeature(
                    "TmaTransfer requires ScheduleOp::AsyncCopy".into(),
                ));
            };
            let sv = view_by_id[&src];
            let dv = view_by_id[&dst];
            let (gmem_v, smem_v, is_output) = match (sv.space, dv.space) {
                (MemorySpace::Gmem, MemorySpace::Smem) => {
                    if let Some(rid) = ring {
                        plan.tma_rings.insert(rid);
                    }
                    (sv, dv, false)
                }
                (MemorySpace::Smem, MemorySpace::Gmem) => (dv, sv, true),
                _ => {
                    return Err(ScheduleLowerError::UnsupportedFeature(
                        "TmaTransfer requires GMEM <-> SMEM AsyncCopy".into(),
                    ));
                }
            };
            if gmem_v.dtype != smem_v.dtype {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TmaTransfer view {} dtype {:?} != SMEM view {} dtype {:?}",
                    gmem_v.id, gmem_v.dtype, smem_v.id, smem_v.dtype
                )));
            }
            let rank = gmem_v.rank();
            if !(2..=4).contains(&rank) {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TmaTransfer view {} requires rank 2..=4, got {rank}",
                    gmem_v.id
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
            let outer_rows = u32::try_from(outer_u64).map_err(|_| {
                ScheduleLowerError::UnsupportedFeature("TmaTransfer outer box exceeds u32".into())
            })?;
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
            // Match consumer `Matrix::swizzle` when present so TMA hardware writes the exact
            // swizzled core-matrix layout consumed by WGMMA / tcgen05 (single source of truth).
            let swizzle = products
                .matrix_swizzle_for_view(sched, smem_v.id)
                .unwrap_or_else(|| {
                    if is_output {
                        SwizzleMode::None
                    } else {
                        tma_swizzle_to_mode(optimal_swizzle_for_inner_bytes(u64::from(row_bytes)))
                    }
                });
            let atom_bytes = match swizzle {
                SwizzleMode::None => row_bytes.min(128),
                SwizzleMode::B32 | SwizzleMode::B64 | SwizzleMode::B128 => {
                    let mma_dt = match gmem_v.dtype {
                        ScalarDType::Bf16 => MmaDType::Bf16,
                        ScalarDType::F16 => MmaDType::F16,
                        ScalarDType::F8E4M3 => MmaDType::Fp8E4m3,
                        ScalarDType::F8E5M2 => MmaDType::Fp8E5m2,
                        _ => MmaDType::Tf32,
                    };
                    tma_atom_bytes(mma_dt, swizzle, inner_elems)
                }
            };
            if atom_bytes == 0 || !row_bytes.is_multiple_of(atom_bytes) {
                return Err(ScheduleLowerError::UnsupportedFeature(format!(
                    "TmaTransfer row bytes {row_bytes} not divisible by swizzle atom {atom_bytes}"
                )));
            }
            let num_atoms = row_bytes / atom_bytes;
            let atom_elems = inner_elems / num_atoms;
            let vp = TmaViewPlan {
                is_output,
                rank: rank as u8,
                elem_bytes,
                inner_elems,
                outer_rows,
                swizzle,
                data_type,
                atom_bytes,
                num_atoms,
                atom_elems,
            };
            if let Some(prev) = plan.views.get(&gmem_v.id) {
                if prev.swizzle != vp.swizzle
                    || prev.outer_rows != vp.outer_rows
                    || prev.inner_elems != vp.inner_elems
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
                if matches!(prog.op_attachments.get(&op_idx), Some(TileOpAttachment::TmaTransfer { .. })) {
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
        Ok(plan)
    }

    pub(super) fn registers(&self, regs: &mut Vec<PtxRegDecl>) {
        if self.uses_ring_cycle {
            regs.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_rslot", "%r_rpar", "%r_rstage", "%r_rb_a", "%r_rb_b", "%r_rb_diff"],
            ));
            regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_rskip"]));
        }
        if self.uses_tma {
            regs.push(PtxRegDecl::named(
                PtxType::U32,
                &["%r_tma_dst", "%r_tmac0", "%r_tmac1", "%r_tmac2", "%r_tmac3"],
            ));
            regs.push(PtxRegDecl::named(PtxType::Pred, &["%p_tma"]));
        }
    }
}

/// Computes rolling ring `(slot, parity)` into `(%r_rslot, %r_rpar)` from enclosing loop `%rd_lp{depth}`:
/// - `idx = %rd_lp{depth} + offset`
/// - `%r_rslot = idx % stages` (bitmask when power of two)
/// - `%r_rpar  = ((idx / stages) ^ phase_xor) & 1` (shift when power of two)
pub(super) fn emit_ring_cursor(
    body: &mut Vec<String>,
    loop_depth: u8,
    offset: u32,
    stages: u32,
    phase_xor: u32,
    sub_lap: u32,
) {
    body.push(format!("cvt.u32.u64 %r_tmp, %rd_lp{loop_depth};"));
    if offset != 0 {
        body.push(format!("add.u32 %r_tmp, %r_tmp, {offset};"));
    }
    if stages == 1 {
        body.push("mov.u32 %r_rslot, 0;".into());
        body.push("mov.u32 %r_rpar, %r_tmp;".into());
    } else if stages.is_power_of_two() {
        let shift = stages.trailing_zeros();
        body.push(format!("and.b32 %r_rslot, %r_tmp, {};", stages - 1));
        body.push(format!("shr.u32 %r_rpar, %r_tmp, {shift};"));
    } else {
        body.push(format!("rem.u32 %r_rslot, %r_tmp, {stages};"));
        body.push(format!("div.u32 %r_rpar, %r_tmp, {stages};"));
    }
    if sub_lap != 0 {
        body.push(format!("sub.u32 %r_rpar, %r_rpar, {sub_lap};"));
    }
    if phase_xor != 0 {
        body.push(format!("xor.b32 %r_rpar, %r_rpar, {phase_xor};"));
    }
    body.push("and.b32 %r_rpar, %r_rpar, 1;".into());
}

/// Computes dynamic ring SMEM offset `dst_reg = slot * bps` (or `%r_rslot * bps`) for a `RingBinding`.
pub(super) fn emit_ring_stage_offset(
    body: &mut Vec<String>,
    binding: RingBinding,
    dst_reg: &str,
) {
    if let Some((depth, stages, bps)) = binding.dyn_cycle {
        emit_ring_cursor(body, depth, binding.slot, stages, 0, 0);
        body.push(format!("mul.lo.u32 {dst_reg}, %r_rslot, {bps};"));
    } else {
        body.push(format!("mov.u32 {dst_reg}, 0;"));
    }
}

/// Computes per-axis `u32` tile origin coordinate for `tm` axis `axis` into `dst_u32`.
fn emit_tma_axis_coord(
    body: &mut Vec<String>,
    tm: Option<&ViewTileMap>,
    axis: usize,
    dst_u32: &str,
    active_loop_trips: &[u64],
) -> Result<(), ScheduleLowerError> {
    body.push(format!("mov.u32 {dst_u32}, 0;"));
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
                body.push(format!("mad.lo.u32 {dst_u32}, {breg}, {step}, {dst_u32};"));
            }
            TileIndexSource::GridDiv { axis: ga, div } => {
                let breg = match ga {
                    GridAxis::X => "%r_bx",
                    GridAxis::Y => "%r_by",
                    GridAxis::Z => "%r_bz",
                };
                body.push(format!("div.u32 %r_tmp, {breg}, {div};"));
                body.push(format!("mad.lo.u32 {dst_u32}, %r_tmp, {step}, {dst_u32};"));
            }
            TileIndexSource::Loop(depth) => {
                body.push(format!("cvt.u32.u64 %r_tmp, %rd_lp{depth};"));
                body.push(format!("mad.lo.u32 {dst_u32}, %r_tmp, {step}, {dst_u32};"));
            }
            TileIndexSource::LoopReverse(depth) => {
                let trips = active_loop_trips.get(depth as usize).copied().ok_or_else(|| {
                    ScheduleLowerError::Emit(format!("LoopReverse({depth}) outside enclosing loop"))
                })?;
                let last = u32::try_from(trips.saturating_sub(1)).map_err(|_| {
                    ScheduleLowerError::UnsupportedFeature("LoopReverse trip exceeds u32".into())
                })?;
                body.push(format!("cvt.u32.u64 %r_tmp, %rd_lp{depth};"));
                body.push(format!("sub.u32 %r_tmp, {last}, %r_tmp;"));
                body.push(format!("mad.lo.u32 {dst_u32}, %r_tmp, {step}, {dst_u32};"));
            }
        }
    }
    Ok(())
}

/// Emits single-lane elected `mbarrier.arrive.expect_tx` for a TMA ring's `full_barrier`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tma_expect_tx_arrive(
    body: &mut Vec<String>,
    role_ctx: RoleCtx,
    guarded: bool,
    op_idx: usize,
    bar_base_off: u32,
    static_slot: u32,
    stages: u32,
    dyn_depth: Option<u8>,
    tx_bytes: u64,
    scope: Scope,
    paired: bool,
) -> Result<(), ScheduleLowerError> {
    let skip = format!("L_TMA_TX_SKIP_{op_idx}");
    let done = format!("L_TMA_TX_DONE_{op_idx}");
    emit_role_guard_enter(body, role_ctx, guarded, &skip);
    if let Some(depth) = dyn_depth {
        emit_ring_cursor(body, depth, static_slot, stages, 0, 0);
        body.push(format!("mad.lo.u32 %r_bar, %r_rslot, 8, {bar_base_off};"));
        body.push("add.u32 %r_bar, %r_bar, %r_smem;".into());
    } else {
        body.push(format!("add.u32 %r_bar, %r_smem, {};", bar_base_off + static_slot * 8));
    }
    let single_warp = role_ctx.span.threads == 32;
    if !single_warp && role_ctx.span.start != 0 {
        body.push(format!("sub.u32 %r_i, %r_tid, {};", role_ctx.span.start));
    } else if !single_warp {
        body.push("mov.u32 %r_i, %r_tid;".into());
    }
    let tid_reg = if single_warp { "%r_tid" } else { "%r_i" };
    let total_tx = if paired { tx_bytes * 2 } else { tx_bytes };
    emit_elected_region(body, "%p_tma", &done, single_warp, tid_reg, |b| {
        if paired {
            let _ = emit_mbar_arrive(b, "%r_bar", Scope::Cta, Some(&total_tx.to_string()), Some("%p_leader"));
        } else {
            let _ = emit_mbar_arrive(b, "%r_bar", scope, Some(&total_tx.to_string()), None);
        }
    });
    if guarded {
        body.push(format!("{skip}:"));
    }
    Ok(())
}

/// Emits converged single-lane elected `cp.async.bulk.tensor.{2d,3d,4d}` load targeting a ring stage.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tma_ring_load(
    body: &mut Vec<String>,
    role_ctx: RoleCtx,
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
    tile_map: Option<&ViewTileMap>,
    active_loop_trips: &[u64],
    multicast_mask: u16,
    cta_group: u8,
) -> Result<(), ScheduleLowerError> {
    if let Some(depth) = dyn_depth {
        emit_ring_cursor(body, depth, static_slot, stages, 0, 0);
        body.push(format!("mad.lo.u32 %r_tma_dst, %r_rslot, {bps}, {};", ring_base + view_base_in_stage));
        body.push("add.u32 %r_tma_dst, %r_tma_dst, %r_smem;".into());
        body.push(format!("mad.lo.u32 %r_bar, %r_rslot, 8, {bar_base_off};"));
        body.push("add.u32 %r_bar, %r_bar, %r_smem;".into());
    } else {
        body.push(format!(
            "add.u32 %r_tma_dst, %r_smem, {};",
            ring_base + static_slot * bps + view_base_in_stage
        ));
        body.push(format!("add.u32 %r_bar, %r_smem, {};", bar_base_off + static_slot * 8));
    }
    // Compute innermost-first TMA coordinates matching `ViewTileMap`.
    match vp.rank {
        2 => {
            emit_tma_axis_coord(body, tile_map, 1, "%r_tmac0", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 0, "%r_tmac1", active_loop_trips)?;
        }
        3 => {
            emit_tma_axis_coord(body, tile_map, 2, "%r_tmac0", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 1, "%r_tmac1", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 0, "%r_tmac2", active_loop_trips)?;
        }
        4 => {
            emit_tma_axis_coord(body, tile_map, 3, "%r_tmac0", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 2, "%r_tmac1", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 1, "%r_tmac2", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 0, "%r_tmac3", active_loop_trips)?;
        }
        _ => unreachable!(),
    }

    let single_warp = role_ctx.span.threads == 32;
    if !single_warp && role_ctx.span.start != 0 {
        body.push(format!("sub.u32 %r_i, %r_tid, {};", role_ctx.span.start));
    } else if !single_warp {
        body.push("mov.u32 %r_i, %r_tid;".into());
    }
    let tid_reg = if single_warp { "%r_tid" } else { "%r_i" };
    let done = format!("L_TMA_LD_DONE_{op_idx}");
    let paired = cta_group == 2;
    let atom_tile_bytes = vp.outer_rows * vp.atom_bytes;
    emit_elected_region(body, "%p_tma", &done, single_warp, tid_reg, |b| {
        if paired {
            b.push("@!%p_leader mapa.shared::cluster.u32 %r_bar, %r_bar, 0;".into());
        }
        for atom in 0..vp.num_atoms {
            let smem_off = atom * atom_tile_bytes;
            let dst_expr = if smem_off == 0 {
                "[%r_tma_dst]".to_owned()
            } else {
                format!("[%r_tma_dst + {smem_off}]")
            };
            let c0_expr = if atom == 0 {
                "%r_tmac0".to_owned()
            } else {
                b.push(format!("add.u32 %r_tmp, %r_tmac0, {};", atom * vp.atom_elems));
                "%r_tmp".to_owned()
            };
            let coords = match vp.rank {
                2 => format!("{c0_expr}, %r_tmac1"),
                3 => format!("{c0_expr}, %r_tmac1, %r_tmac2"),
                4 => format!("{c0_expr}, %r_tmac1, %r_tmac2, %r_tmac3"),
                _ => unreachable!(),
            };
            if paired {
                b.push(format!(
                    "cp.async.bulk.tensor.{}d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes {dst_expr}, [{tma_reg}, {{{coords}}}], [%r_bar];",
                    vp.rank
                ));
            } else if multicast_mask != 0 {
                b.push(format!(
                    "cp.async.bulk.tensor.{}d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster {dst_expr}, [{tma_reg}, {{{coords}}}], [%r_bar], {multicast_mask};",
                    vp.rank
                ));
            } else {
                b.push(format!(
                    "cp.async.bulk.tensor.{}d.shared::cta.global.tile.mbarrier::complete_tx::bytes {dst_expr}, [{tma_reg}, {{{coords}}}], [%r_bar];",
                    vp.rank
                ));
            }
        }
    });
    Ok(())
}

/// Emits hardware TMA `Smem -> Gmem` bulk store or `ReduceAdd` (`cp.async.bulk.tensor` / `cp.reduce.async.bulk.tensor`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tma_store(
    body: &mut Vec<String>,
    role_ctx: RoleCtx,
    op_idx: usize,
    tma_reg: &str,
    vp: &TmaViewPlan,
    smem_base_off: u32,
    tile_map: Option<&ViewTileMap>,
    active_loop_trips: &[u64],
    drain_mode: DrainMode,
) -> Result<(), ScheduleLowerError> {
    if vp.rank == 4 {
        return Err(ScheduleLowerError::UnsupportedFeature(
            "4D TMA store is not yet supported in cute::schedule".into(),
        ));
    }
    let _ = swizzle_mode_to_tma_swizzle(vp.swizzle);
    emit_proxy_fence(body, MemorySpace::Smem, Scope::Cta)
        .map_err(ScheduleLowerError::UnsupportedFeature)?;
    emit_role_sync(body, role_ctx)?;
    body.push(format!("add.u32 %r_tma_dst, %r_smem, {smem_base_off};"));
    match vp.rank {
        2 => {
            emit_tma_axis_coord(body, tile_map, 1, "%r_tmac0", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 0, "%r_tmac1", active_loop_trips)?;
        }
        3 => {
            emit_tma_axis_coord(body, tile_map, 2, "%r_tmac0", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 1, "%r_tmac1", active_loop_trips)?;
            emit_tma_axis_coord(body, tile_map, 0, "%r_tmac2", active_loop_trips)?;
        }
        _ => unreachable!(),
    }
    let single_warp = role_ctx.span.threads == 32;
    if !single_warp && role_ctx.span.start != 0 {
        body.push(format!("sub.u32 %r_i, %r_tid, {};", role_ctx.span.start));
    } else if !single_warp {
        body.push("mov.u32 %r_i, %r_tid;".into());
    }
    let tid_reg = if single_warp { "%r_tid" } else { "%r_i" };
    let done = format!("L_TMA_ST_DONE_{op_idx}");
    let atom_tile_bytes = vp.outer_rows * vp.atom_bytes;
    emit_elected_region(body, "%p_tma", &done, single_warp, tid_reg, |b| {
        for atom in 0..vp.num_atoms {
            let smem_off = atom * atom_tile_bytes;
            let src_expr = if smem_off == 0 {
                "[%r_tma_dst]".to_owned()
            } else {
                format!("[%r_tma_dst + {smem_off}]")
            };
            let c0_expr = if atom == 0 {
                "%r_tmac0".to_owned()
            } else {
                b.push(format!("add.u32 %r_tmp, %r_tmac0, {};", atom * vp.atom_elems));
                "%r_tmp".to_owned()
            };
            let coords = match vp.rank {
                2 => format!("{c0_expr}, %r_tmac1"),
                3 => format!("{c0_expr}, %r_tmac1, %r_tmac2"),
                _ => unreachable!(),
            };
            if drain_mode == DrainMode::ReduceAdd {
                b.push(format!(
                    "cp.reduce.async.bulk.tensor.{}d.global.shared::cta.add.tile.bulk_group [{tma_reg}, {{{coords}}}], {src_expr};",
                    vp.rank
                ));
            } else {
                b.push(format!(
                    "cp.async.bulk.tensor.{}d.global.shared::cta.tile.bulk_group [{tma_reg}, {{{coords}}}], {src_expr};",
                    vp.rank
                ));
            }
        }
        b.push("cp.async.bulk.commit_group;".into());
        b.push("cp.async.bulk.wait_group.read 0;".into());
    });
    emit_role_sync(body, role_ctx)?;
    Ok(())
}

/// Checks whether a `KernelSchedule` uses any `TmaTransfer` op on `ring`.
pub(super) fn ring_is_tma(plan: &TmaSchedulePlan, ring: u32) -> bool {
    plan.tma_rings.contains(&ring)
}

/// Resolves the `RingCycle` loop depth attached to `op_idx` (from `RingCycle` or `TmaTransfer`).
pub(super) fn op_ring_cycle_depth(prog: &TiledProgram, op_idx: usize) -> Option<u8> {
    match prog.op_attachments.get(&op_idx) {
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
