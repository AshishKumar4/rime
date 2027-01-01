//! Optional physical shared-memory overlay placement, explicit TMEM slice layouts, and
//! unconditional 2-lap async-read / `TcgenCommit` completion verification for
//! [`crate::tile_graph::TiledProgram`].
//!
//! Keeps Aeneas-extracted `KernelSchedule`, `RoleSpec`, and `verify.rs` untouched while enforcing:
//! - Partial-overlap SMEM overlay slabs (`SmemOverlaySlab`) with physical byte-interval ownership
//!   (catching same-role stale reads after overlapping writes as well as inter-role hazards).
//! - Unconditional deferred TMA bulk store (`TmaTransfer.defer_wait` + `TmaBulkWait`, strictly
//!   one queue entry per PTX commit) and deferred MMA / `TcgenCommit` completion-barrier safety
//!   (binding each `TcgenCommit` to issuer role, `cta_group`, cluster `multicast_mask`, and
//!   downstream `BarrierWait` before any TMEM drain or overlapping SMEM reuse).
//! - Explicit TMEM sub-column slice placements (`TmemSlicePlacement`) and gapped half-K layouts
//!   (`TmemColumnLayout::GappedHalfK`) separating logical column width from physical footprint.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ir::{
    BarrierId, BufferId, KernelSchedule, MemorySpace, RingId, RoleId, ScheduleAccessPlan,
    ScheduleContractError, ScheduleOp, Scope, TargetCapabilities, TensorView, TmemSliceBinding,
    merge_hb,
};
use crate::tile_graph::TileOpAttachment;

/// Identifies an SMEM region placed inside a [`SmemOverlaySlab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SmemRegion {
    /// Ordinary non-ring SMEM [`TensorView`].
    View(BufferId),
    /// Entire SMEM [`crate::ir::RingSpec`] (`stages * aligned_stage_bytes`).
    Ring(RingId),
}

/// One placed member inside a [`SmemOverlaySlab`] at `[slab_base + byte_offset .. +extent)`,
/// allowing partial byte-range overlaps across distinct phases or independent panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmemSlabMember {
    pub region: SmemRegion,
    pub byte_offset: u64,
    pub extent: u64,
}

/// One lifetime-checked shared-memory overlay slab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmemOverlaySlab {
    pub name: String,
    pub align_bytes: u32,
    pub members: Vec<SmemSlabMember>,
}

/// Optional explicit physical shared-memory placement attached to a [`crate::tile_graph::TiledProgram`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PhysicalSmemLayout {
    pub slabs: Vec<SmemOverlaySlab>,
    /// Packs large swizzled/slab regions first at 128B alignment, then smaller non-swizzled
    /// statistics, barriers, and TMEM control cells at natural alignments with a single final
    /// rounding so exact target budgets fit without over-padding each control cell.
    pub compact_tail_packing: bool,
}

/// Physical column mapping for a TMEM tensor slice (`logical_col -> physical_col`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TmemColumnLayout {
    /// Contiguous physical columns `physical(c) = physical_base + c`.
    #[default]
    Contiguous,
    /// Gapped half-K layout: `physical(c) = physical_base + stride * (c / half_cols) + (c % half_cols)`.
    /// For BF16 K=128 with `half_cols = 32, stride = 64`, K16 atoms land at
    /// `0, 8, 16, 24, 64, 72, 80, 88` (`base=0`) or `128, 136, 144, 152, 192, 200, 208, 216` (`base=128`).
    GappedHalfK { half_cols: u32, stride: u32 },
}

impl TmemColumnLayout {
    /// Maps a logical 32-bit TMEM column index to its relative physical column offset.
    #[inline]
    pub const fn physical_col(self, logical_col: u32) -> u32 {
        match self {
            Self::Contiguous => logical_col,
            Self::GappedHalfK { half_cols, stride } => {
                (logical_col / half_cols) * stride + (logical_col % half_cols)
            }
        }
    }

    /// Total physical column footprint (`[0..span)` relative to `physical_base`).
    #[inline]
    pub const fn physical_span(self, logical_columns: u32) -> u32 {
        if logical_columns == 0 {
            return 0;
        }
        self.physical_col(logical_columns - 1) + 1
    }

    /// Returns `(half_cols, stride)` for gapped layouts or `None` for contiguous layouts.
    #[inline]
    pub const fn gapped_params(self) -> Option<(u32, u32)> {
        match self {
            Self::Contiguous => None,
            Self::GappedHalfK { half_cols, stride } => Some((half_cols, stride)),
        }
    }
}

/// Explicit physical TMEM placement for a TMEM operand, drain, or accumulator slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TmemSlicePlacement {
    pub alloc_id: u32,
    pub physical_base: u32,
    pub logical_columns: u32,
    pub layout: TmemColumnLayout,
}

/// Resolved physical SMEM layout output stored in [`crate::ir::ScheduleAccessPlan`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ResolvedPhysicalSmem {
    pub smem_slab_offsets: BTreeMap<SmemRegion, u64>,
    pub smem_slab_extents: BTreeMap<SmemRegion, u64>,
    pub smem_slab_total_bytes: u64,
    pub physical_smem_bytes: u64,
}

fn conflict(detail: impl Into<String>) -> ScheduleContractError {
    ScheduleContractError::SmemOverlayConflict { detail: detail.into() }
}

/// Expands `schedule.ops` into a deterministic 2-lap trace for every loop with `trip_count_hint > 1`
/// (preserving loop nesting) so backedge async reads and cross-lap writes are verified identically
/// to straight-line code.
fn expand_two_lap_trace(ops: &[ScheduleOp]) -> Vec<usize> {
    fn expand_range(ops: &[ScheduleOp], start: usize, end: usize, out: &mut Vec<usize>) {
        let mut i = start;
        while i < end {
            if let ScheduleOp::LoopStart { trip_count_hint, .. } = ops[i] {
                let mut depth = 1usize;
                let mut j = i + 1;
                while j < end && depth > 0 {
                    match ops[j] {
                        ScheduleOp::LoopStart { .. } => depth += 1,
                        ScheduleOp::LoopEnd { .. } => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                let loop_end = j - 1;
                let laps = if trip_count_hint == 0 {
                    0
                } else if trip_count_hint == 1 {
                    1
                } else {
                    2
                };
                out.push(i);
                for _ in 0..laps {
                    expand_range(ops, i + 1, loop_end, out);
                }
                out.push(loop_end);
                i = j;
            } else {
                out.push(i);
                i += 1;
            }
        }
    }
    let mut trace = Vec::with_capacity(ops.len() * 2);
    expand_range(ops, 0, ops.len(), &mut trace);
    trace
}

/// Collects deduplicated `(read_regions, write_regions)` touched by `op` and its attachment.
fn op_smem_regions(
    op: &ScheduleOp,
    att: Option<&TileOpAttachment>,
    smem_views: &BTreeSet<BufferId>,
    ring_by_view_in_slot: &BTreeMap<BufferId, RingId>,
) -> (Vec<SmemRegion>, Vec<SmemRegion>) {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let push_unique = |list: &mut Vec<SmemRegion>, reg: SmemRegion| {
        if !list.contains(&reg) {
            list.push(reg);
        }
    };
    let mut add_r = |vid: BufferId| {
        if smem_views.contains(&vid) {
            let reg = match ring_by_view_in_slot.get(&vid) {
                Some(&rid) => SmemRegion::Ring(rid),
                None => SmemRegion::View(vid),
            };
            push_unique(&mut reads, reg);
        }
    };
    let mut add_w = |vid: BufferId| {
        if smem_views.contains(&vid) {
            push_unique(&mut writes, SmemRegion::View(vid));
        }
    };
    match op {
        ScheduleOp::GenericStore { dst, .. } => add_w(*dst),
        ScheduleOp::AsyncCopy { src, dst, ring, .. } => {
            add_r(*src);
            if let Some(rid) = ring {
                push_unique(&mut writes, SmemRegion::Ring(*rid));
            } else {
                add_w(*dst);
                if let Some(second) = att.and_then(TileOpAttachment::second_panel) {
                    add_w(second);
                }
            }
        }
        ScheduleOp::Product { lhs, rhs, acc, .. } => {
            add_r(*lhs);
            add_r(*rhs);
            add_w(*acc);
        }
        ScheduleOp::Reduce { src, dst, .. } => {
            add_r(*src);
            add_w(*dst);
            if let Some(TileOpAttachment::Reduce(kind)) = att {
                let _ = kind.visit_auxiliary_views(|vid, is_read| -> Result<(), ()> {
                    if is_read { add_r(vid); } else { add_w(vid); }
                    Ok(())
                });
            }
        }
        ScheduleOp::ScanStep { state, input, output, .. } => {
            add_r(*state);
            add_r(*input);
            add_w(*state);
            add_w(*output);
        }
        ScheduleOp::Elementwise { inputs, output, .. } => {
            for &id in inputs {
                add_r(id);
            }
            add_w(*output);
        }
        ScheduleOp::RingAcquire { ring, for_producer: true, .. } => {
            push_unique(&mut writes, SmemRegion::Ring(*ring));
        }
        _ => {}
    }
    (reads, writes)
}

#[derive(Debug, Clone)]
struct PendingMmaRecord {
    issuer_role: RoleId,
    smem_reads: Vec<SmemRegion>,
    lhs_tmem: Option<TmemSliceBinding>,
    acc_tmem: Option<TmemSliceBinding>,
    /// Register-resident WGMMA accumulator (`MemorySpace::Reg`); retired automatically when the
    /// matching sub-WG(s) of the same role read `acc_view` (mirroring `cute::schedule`'s `pending_wgmma_fifo`).
    reg_acc: Option<BufferId>,
    /// Bitmask of participating sub-WGs still holding an unretired deferred WGMMA.
    wg_mask: u8,
}

/// Returns whether a schedule has any async-read / deferred-completion attachment requiring the
/// 2-lap lifetime verifier even without explicit SMEM overlay slabs.
pub(crate) fn schedule_needs_async_lifetime_check(
    attachments: &BTreeMap<usize, TileOpAttachment>,
) -> bool {
    attachments.values().any(|raw| {
        matches!(
            raw.unwrap_wrappers(),
            Some(
                TileOpAttachment::TmaTransfer { defer_wait: true, .. }
                    | TileOpAttachment::TmaBulkWait { .. }
                    | TileOpAttachment::TcgenCommit { .. }
                    | TileOpAttachment::ProductAccum { defer_wait: true, .. }
                    | TileOpAttachment::TmemSliceSpec { product_flags: Some((_, _, _, true)), .. }
            )
        )
    })
}

/// Validates optional [`PhysicalSmemLayout`], proves non-overlapping lifetimes across all
/// overlapping byte ranges (both same-role and inter-role), enforces unconditional deferred TMA
/// bulk-store (`TmaBulkWait`) and `TcgenCommit` barrier-completion safety, and resolves physical
/// SMEM offsets, extents, and total capacity.
pub(crate) fn verify_and_resolve_physical_smem_layout(
    schedule: &KernelSchedule,
    attachments: &BTreeMap<usize, TileOpAttachment>,
    access_plan: &ScheduleAccessPlan,
    layout: &PhysicalSmemLayout,
    caps: Option<TargetCapabilities>,
) -> Result<ResolvedPhysicalSmem, ScheduleContractError> {
    let view_by_id: BTreeMap<BufferId, &TensorView> =
        schedule.views.iter().map(|v| (v.id, v)).collect();
    let smem_views: BTreeSet<BufferId> = schedule
        .views
        .iter()
        .filter(|v| v.space == MemorySpace::Smem)
        .map(|v| v.id)
        .collect();
    let ring_by_id: BTreeMap<RingId, &crate::ir::RingSpec> =
        schedule.rings.iter().map(|r| (r.id, r)).collect();

    // 1. Validate slab structure, member extents, alignment, and assign physical slab offsets.
    let mut slab_offsets: BTreeMap<SmemRegion, u64> = BTreeMap::new();
    let mut slab_extents: BTreeMap<SmemRegion, u64> = BTreeMap::new();
    let mut covered_views: BTreeSet<BufferId> = BTreeSet::new();
    let mut covered_rings: BTreeSet<RingId> = BTreeSet::new();
    let mut overlaps: BTreeMap<SmemRegion, BTreeSet<SmemRegion>> = BTreeMap::new();
    let mut slab_cursor: u64 = 0;

    for slab in &layout.slabs {
        if slab.align_bytes < 16 || !slab.align_bytes.is_power_of_two() {
            return Err(conflict(format!(
                "slab {:?} align_bytes {} must be power of two >= 16",
                slab.name, slab.align_bytes
            )));
        }
        let align = u64::from(slab.align_bytes);
        slab_cursor = slab_cursor
            .checked_next_multiple_of(align)
            .ok_or_else(|| conflict("slab cursor overflow"))?;
        let mut slab_end: u64 = 0;
        for m in &slab.members {
            if !m.byte_offset.is_multiple_of(16) || m.extent == 0 {
                return Err(conflict(format!(
                    "slab {:?} member {:?} requires 16B-aligned offset and positive extent",
                    slab.name, m.region
                )));
            }
            let min_bytes = match m.region {
                SmemRegion::View(vid) => {
                    let Some(v) = view_by_id.get(&vid) else {
                        return Err(ScheduleContractError::UnknownView(vid));
                    };
                    if v.space != MemorySpace::Smem {
                        return Err(conflict(format!(
                            "slab {:?} view {vid} is {:?}, expected Smem",
                            slab.name, v.space
                        )));
                    }
                    covered_views.insert(vid);
                    v.checked_bytes().ok_or_else(|| conflict("view byte size overflow"))?
                }
                SmemRegion::Ring(rid) => {
                    let Some(r) = ring_by_id.get(&rid) else {
                        return Err(ScheduleContractError::UnknownRing(rid));
                    };
                    if r.space != MemorySpace::Smem {
                        return Err(conflict(format!(
                            "slab {:?} ring {rid} is {:?}, expected Smem",
                            slab.name, r.space
                        )));
                    }
                    covered_rings.insert(rid);
                    let aligned_stage = r
                        .bytes_per_stage
                        .checked_next_multiple_of(16)
                        .ok_or_else(|| conflict("ring stage alignment overflow"))?;
                    aligned_stage
                        .checked_mul(u64::from(r.stages))
                        .ok_or_else(|| conflict("ring byte size overflow"))?
                }
            };
            if m.extent < min_bytes {
                return Err(conflict(format!(
                    "slab {:?} member {:?} extent {} B < required {} B",
                    slab.name, m.region, m.extent, min_bytes
                )));
            }
            let end = m
                .byte_offset
                .checked_add(m.extent)
                .ok_or_else(|| conflict("slab member end overflow"))?;
            slab_end = slab_end.max(end);
            let abs_off = slab_cursor
                .checked_add(m.byte_offset)
                .ok_or_else(|| conflict("slab absolute offset overflow"))?;
            if slab_offsets.insert(m.region, abs_off).is_some() {
                return Err(conflict(format!(
                    "SMEM region {:?} appears in multiple slab entries",
                    m.region
                )));
            }
            slab_extents.insert(m.region, m.extent);
        }
        // Record every distinct pair of byte-overlapping members within this slab.
        for (i, a) in slab.members.iter().enumerate() {
            let a_end = a.byte_offset + a.extent;
            for b in &slab.members[i + 1..] {
                let b_end = b.byte_offset + b.extent;
                if a.byte_offset < b_end && b.byte_offset < a_end {
                    overlaps.entry(a.region).or_default().insert(b.region);
                    overlaps.entry(b.region).or_default().insert(a.region);
                }
            }
        }
        let slab_bytes = slab_end
            .checked_next_multiple_of(align)
            .ok_or_else(|| conflict("slab aligned size overflow"))?;
        if let Some(c) = caps
            && slab_bytes > c.max_smem_bytes
        {
            return Err(conflict(format!(
                "slab {:?} size {slab_bytes} B exceeds target SMEM {} B",
                slab.name, c.max_smem_bytes
            )));
        }
        slab_cursor = slab_cursor
            .checked_add(slab_bytes)
            .ok_or_else(|| conflict("slab total bytes overflow"))?;
    }

    // Identify views written ONLY through a ring copy (never directly via non-ring SMEM storage).
    let mut ring_only_views: BTreeSet<BufferId> = schedule
        .ops
        .iter()
        .filter_map(|op| match *op {
            ScheduleOp::AsyncCopy { dst, ring: Some(_), .. } if smem_views.contains(&dst) => Some(dst),
            _ => None,
        })
        .collect();
    for op in &schedule.ops {
        if let ScheduleOp::AsyncCopy { dst, ring: None, .. }
            | ScheduleOp::GenericStore { dst, .. }
            | ScheduleOp::Product { acc: dst, .. }
            | ScheduleOp::Reduce { dst, .. }
            | ScheduleOp::ScanStep { output: dst, .. }
            | ScheduleOp::Elementwise { output: dst, .. } = *op
        {
            ring_only_views.remove(&dst);
        }
    }

    let mut total_phys = slab_cursor;
    for r in &schedule.rings {
        if r.space == MemorySpace::Smem && !covered_rings.contains(&r.id) {
            let rb = r
                .bytes_per_stage
                .checked_next_multiple_of(16)
                .and_then(|s| s.checked_mul(u64::from(r.stages)))
                .ok_or_else(|| conflict("non-slab ring size overflow"))?;
            total_phys = total_phys
                .checked_add(rb)
                .ok_or_else(|| conflict("physical SMEM total overflow"))?;
        }
    }
    for v in &schedule.views {
        if v.space == MemorySpace::Smem
            && !covered_views.contains(&v.id)
            && !ring_only_views.contains(&v.id)
        {
            let vb = v.checked_bytes().ok_or_else(|| conflict("view size overflow"))?;
            total_phys = total_phys
                .checked_add(vb)
                .ok_or_else(|| conflict("physical SMEM total overflow"))?;
        }
    }
    if let Some(c) = caps
        && total_phys > c.max_smem_bytes
    {
        return Err(conflict(format!(
            "resolved physical SMEM {total_phys} B exceeds target {} B",
            c.max_smem_bytes
        )));
    }

    // 2. Unconditional 2-lap loop-unrolled physical-byte ownership, deferred TMA bulk-store,
    //    and `TcgenCommit` completion-barrier safety verification.
    if !overlaps.is_empty() || schedule_needs_async_lifetime_check(attachments) {
        let mut role_hb: BTreeMap<RoleId, BTreeMap<RoleId, usize>> = if schedule.roles.is_empty() {
            [(0, BTreeMap::new())].into_iter().collect()
        } else {
            schedule.roles.iter().map(|r| (r.id, BTreeMap::new())).collect()
        };
        let mut bar_hb: BTreeMap<(BarrierId, u32), BTreeMap<RoleId, usize>> = BTreeMap::new();
        let mut ring_full_hb: BTreeMap<(RingId, u32), BTreeMap<RoleId, usize>> = BTreeMap::new();
        let mut ring_active_slots: BTreeMap<(RingId, u32), bool> = BTreeMap::new();
        let mut ring_view_holder: BTreeMap<BufferId, RingId> = BTreeMap::new();
        let mut ring_slot_views: BTreeMap<(RingId, u32), BTreeSet<BufferId>> = BTreeMap::new();
        let bar_expected: BTreeMap<BarrierId, u32> = schedule
            .barriers
            .iter()
            .map(|b| (b.id, b.expected_arrivals))
            .collect();
        let mut ring_by_full_bar: BTreeMap<BarrierId, RingId> = BTreeMap::new();
        let mut ring_by_empty_bar: BTreeMap<BarrierId, RingId> = BTreeMap::new();
        for r in &schedule.rings {
            ring_by_full_bar.insert(r.full_barrier, r.id);
            if bar_expected.get(&r.empty_barrier).copied() == Some(1) {
                ring_by_empty_bar.insert(r.empty_barrier, r.id);
            }
        }

        // One queue entry per PTX `cp.async.bulk.commit_group` (holding all regions touched by
        // that single transfer).
        let mut bulk_q: BTreeMap<RoleId, VecDeque<Vec<SmemRegion>>> = BTreeMap::new();
        // Hardware-faithful `tcgen05.mma` + `tcgen05.commit` completion tracking:
        // each deferred `Product` instance gets a unique `mma_id` in `all_mmas`; back-to-back
        // `TcgenCommit` ops (multi-WG fan-out) bind the SAME `mma_id`s to multiple barriers so
        // waiting on ANY barrier covering `mma_id` retires that `mma_id` for the waiting role.
        let mut all_mmas: BTreeMap<u64, PendingMmaRecord> = BTreeMap::new();
        let mut uncommitted_mma: BTreeMap<RoleId, Vec<u64>> = BTreeMap::new();
        let mut fanout_mma: BTreeMap<RoleId, Vec<u64>> = BTreeMap::new();
        let mut role_issued_mmas: BTreeMap<RoleId, Vec<u64>> = BTreeMap::new();
        let mut active_committed_mmas: BTreeSet<u64> = BTreeSet::new();
        let mut committed_by_bar: BTreeMap<(BarrierId, u32), Vec<u64>> = BTreeMap::new();
        let mut role_awaited_mmas: BTreeMap<RoleId, BTreeSet<u64>> = BTreeMap::new();
        let mut bar_awaited_mmas: BTreeMap<(BarrierId, u32), BTreeSet<u64>> = BTreeMap::new();
        let mut next_mma_id: u64 = 1;
        let mut tcgen_issuer_role: Option<RoleId> = None;

        // Physical byte ownership: tracks regions invalidated by an overlapping write (catches
        // same-role `write A -> write overlapping B -> read stale A`).
        let mut stale_regions: BTreeSet<SmemRegion> = BTreeSet::new();
        let mut last_write: BTreeMap<SmemRegion, (RoleId, usize)> = BTreeMap::new();
        let mut last_read_done: BTreeMap<SmemRegion, BTreeMap<RoleId, usize>> = BTreeMap::new();

        let cluster_ctas = schedule
            .cluster
            .iter()
            .try_fold(1u32, |a, &d| a.checked_mul(d))
            .unwrap_or(1);

        let role_all_wgs_mask = |r: RoleId| -> u8 {
            let role_threads = schedule
                .roles
                .iter()
                .find(|rs| rs.id == r)
                .map_or(schedule.block[0], |rs| rs.threads);
            let nw = (role_threads / 128).max(1) as u8;
            if nw >= 8 { u8::MAX } else { (1u8 << nw) - 1 }
        };

        let trace = expand_two_lap_trace(&schedule.ops);
        for (step, &op_idx) in trace.iter().enumerate() {
            let tick = step + 1;
            let op = &schedule.ops[op_idx];
            let raw_att = attachments.get(&op_idx);
            let op_sub_wg = raw_att.and_then(TileOpAttachment::sub_wg);
            let att = raw_att.and_then(TileOpAttachment::unwrap_wrappers);
            let role = op.role();
            let op_wg_mask = op_sub_wg.map_or_else(|| role_all_wgs_mask(role), |w| 1u8 << w);
            role_hb.entry(role).or_default().insert(role, tick);
            // Mirror `cute::schedule`'s same-role Hopper WGMMA FIFO: reading a register-resident
            // accumulator (`MemorySpace::Reg`) retires ONLY matching sub-WG bits and retires the
            // record's SMEM reads once every participating WG has drained it.
            if let Some(ids) = uncommitted_mma.get_mut(&role) {
                let mut retired = Vec::new();
                let mut kept = Vec::with_capacity(ids.len());
                for mid in ids.drain(..) {
                    let hit = all_mmas[&mid].reg_acc.is_some_and(|av| match op {
                        ScheduleOp::AsyncCopy { src, .. } | ScheduleOp::Reduce { src, .. } => *src == av,
                        ScheduleOp::Product { lhs, rhs, .. } => *lhs == av || *rhs == av,
                        ScheduleOp::Elementwise { inputs, .. } => inputs.contains(&av),
                        _ => false,
                    });
                    if hit && (all_mmas[&mid].wg_mask & op_wg_mask) != 0 {
                        let rec = all_mmas.get_mut(&mid).unwrap();
                        rec.wg_mask &= !op_wg_mask;
                        if rec.wg_mask == 0 {
                            retired.push(mid);
                        } else {
                            kept.push(mid);
                        }
                    } else {
                        kept.push(mid);
                    }
                }
                *ids = kept;
                for mid in retired {
                    for &reg in &all_mmas[&mid].smem_reads {
                        last_read_done.entry(reg).or_default().insert(role, tick);
                    }
                }
            }

            let check_write_against = |target: SmemRegion,
                                       w_role: RoleId,
                                       role_hb: &BTreeMap<RoleId, BTreeMap<RoleId, usize>>,
                                       bulk_q: &BTreeMap<RoleId, VecDeque<Vec<SmemRegion>>>,
                                       all_mmas: &BTreeMap<u64, PendingMmaRecord>,
                                       uncommitted_mma: &BTreeMap<RoleId, Vec<u64>>,
                                       active_committed_mmas: &BTreeSet<u64>,
                                       role_awaited_mmas: &BTreeMap<RoleId, BTreeSet<u64>>,
                                       ring_active_slots: &BTreeMap<(RingId, u32), bool>,
                                       last_write: &BTreeMap<SmemRegion, (RoleId, usize)>,
                                       last_read_done: &BTreeMap<SmemRegion, BTreeMap<RoleId, usize>>|
             -> Result<(), ScheduleContractError> {
                let my_clk = role_hb.get(&w_role);
                let sees = |r: RoleId, t: usize| -> bool {
                    r == w_role || my_clk.and_then(|m| m.get(&r).copied()).unwrap_or(0) >= t
                };
                let awaited = role_awaited_mmas.get(&w_role);
                for checked in std::iter::once(target)
                    .chain(overlaps.get(&target).into_iter().flatten().copied())
                {
                    for (&br, q) in bulk_q {
                        if q.iter().any(|regs| regs.contains(&checked)) {
                            return Err(conflict(format!(
                                "op {op_idx} (role {w_role}) writes {target:?} while {checked:?} has unretired TMA bulk read in role {br}"
                            )));
                        }
                    }
                    for (&mr, ids) in uncommitted_mma {
                        // Same-role uncommitted deferred MMAs auto-flush via `conflicts_pending` in
                        // `schedule.rs` right before an overlapping write; cross-role writes cannot.
                        if mr == w_role {
                            continue;
                        }
                        if ids.iter().any(|id| all_mmas[id].smem_reads.contains(&checked)) {
                            return Err(conflict(format!(
                                "op {op_idx} (role {w_role}) writes {target:?} while {checked:?} has uncommitted deferred MMA read in role {mr}"
                            )));
                        }
                    }
                    for &mid in active_committed_mmas {
                        if all_mmas[&mid].smem_reads.contains(&checked)
                            && !awaited.is_some_and(|s| s.contains(&mid))
                        {
                            return Err(conflict(format!(
                                "op {op_idx} (role {w_role}) writes {target:?} before waiting on TcgenCommit completion for deferred MMA #{mid} reading {checked:?}"
                            )));
                        }
                    }
                }
                let Some(others) = overlaps.get(&target) else {
                    return Ok(());
                };
                for &other in others {
                    if let SmemRegion::Ring(rid) = other
                        && ring_active_slots.iter().any(|(&(r, _), &live)| r == rid && live)
                    {
                        return Err(conflict(format!(
                            "op {op_idx} (role {w_role}) writes {target:?} while overlapping ring {rid} is still live"
                        )));
                    }
                    if let Some(&(wr, wt)) = last_write.get(&other)
                        && !sees(wr, wt)
                    {
                        return Err(conflict(format!(
                            "op {op_idx} (role {w_role}) writes {target:?} without happens-before after role {wr} write to overlapping {other:?}"
                        )));
                    }
                    if let Some(rmap) = last_read_done.get(&other) {
                        for (&rr, &rt) in rmap {
                            if !sees(rr, rt) {
                                return Err(conflict(format!(
                                    "op {op_idx} (role {w_role}) writes {target:?} without happens-before after role {rr} read of overlapping {other:?}"
                                )));
                            }
                        }
                    }
                }
                Ok(())
            };

            let check_read_against = |src_reg: SmemRegion,
                                      r_role: RoleId,
                                      stale_regions: &BTreeSet<SmemRegion>,
                                      role_hb: &BTreeMap<RoleId, BTreeMap<RoleId, usize>>,
                                      last_write: &BTreeMap<SmemRegion, (RoleId, usize)>|
             -> Result<(), ScheduleContractError> {
                if stale_regions.contains(&src_reg) {
                    return Err(conflict(format!(
                        "op {op_idx} (role {r_role}) reads {src_reg:?} after overlapping physical SMEM bytes were overwritten"
                    )));
                }
                let Some(others) = overlaps.get(&src_reg) else {
                    return Ok(());
                };
                let my_clk = role_hb.get(&r_role);
                let sees = |r: RoleId, t: usize| -> bool {
                    r == r_role || my_clk.and_then(|m| m.get(&r).copied()).unwrap_or(0) >= t
                };
                for &other in others {
                    if let Some(&(wr, wt)) = last_write.get(&other)
                        && !sees(wr, wt)
                    {
                        return Err(conflict(format!(
                            "op {op_idx} (role {r_role}) reads {src_reg:?} concurrently with role {wr} write to overlapping {other:?}"
                        )));
                    }
                }
                Ok(())
            };

            // Check that any TMEM access does not race an uncommitted cross-role deferred MMA or
            // an explicitly committed-but-unawaited `TcgenCommit` MMA on overlapping TMEM columns.
            let check_tmem_completion = |binding: TmemSliceBinding,
                                         is_write: bool,
                                         is_mma_op: bool,
                                         t_role: RoleId,
                                         all_mmas: &BTreeMap<u64, PendingMmaRecord>,
                                         uncommitted_mma: &BTreeMap<RoleId, Vec<u64>>,
                                         active_committed_mmas: &BTreeSet<u64>,
                                         role_awaited_mmas: &BTreeMap<RoleId, BTreeSet<u64>>|
             -> Result<(), ScheduleContractError> {
                for (&mr, ids) in uncommitted_mma {
                    if mr == t_role {
                        continue;
                    }
                    for &mid in ids {
                        let rec = &all_mmas[&mid];
                        let hits_acc = rec.acc_tmem.is_some_and(|b| b.overlaps_physical(binding));
                        let hits_lhs = is_write && rec.lhs_tmem.is_some_and(|b| b.overlaps_physical(binding));
                        if hits_acc || hits_lhs {
                            return Err(ScheduleContractError::TmemLifetimeError {
                                detail: format!(
                                    "op {op_idx} (role {t_role}) accesses TMEM alloc {} [{:?}..+{}) concurrently with uncommitted deferred MMA #{mid} in role {mr}",
                                    binding.alloc_id, binding.col_offset, binding.cols
                                ),
                            });
                        }
                    }
                }
                let awaited = role_awaited_mmas.get(&t_role);
                for &mid in active_committed_mmas {
                    if awaited.is_some_and(|s| s.contains(&mid)) {
                        continue;
                    }
                    let rec = &all_mmas[&mid];
                    // PTX §9.7.16: consecutive `tcgen05.mma` instructions from the same issuer
                    // execute in-order on the tcgen05 pipeline (hardware-interlocked on TMEM).
                    if is_mma_op && rec.issuer_role == t_role {
                        continue;
                    }
                    let hits_acc = rec.acc_tmem.is_some_and(|b| b.overlaps_physical(binding));
                    let hits_lhs = is_write && rec.lhs_tmem.is_some_and(|b| b.overlaps_physical(binding));
                    if hits_acc || hits_lhs {
                        return Err(ScheduleContractError::TmemLifetimeError {
                            detail: format!(
                                "op {op_idx} (role {t_role}) accesses TMEM alloc {} [{:?}..+{}) before BarrierWait on TcgenCommit completion for deferred MMA #{mid}",
                                binding.alloc_id, binding.col_offset, binding.cols
                            ),
                        });
                    }
                }
                Ok(())
            };

            let is_mma_op = matches!(op, ScheduleOp::Product { .. });
            if let Some(&tb) = access_plan.tmem_bindings.get(&op_idx) {
                let is_tmem_write = is_mma_op
                    || matches!(op, ScheduleOp::AsyncCopy { dst, .. } | ScheduleOp::Reduce { dst, .. } if view_by_id.get(dst).is_some_and(|v| v.space == MemorySpace::Tmem));
                check_tmem_completion(
                    tb, is_tmem_write, is_mma_op, role, &all_mmas, &uncommitted_mma,
                    &active_committed_mmas, &role_awaited_mmas,
                )?;
            }
            if let Some(&lb) = access_plan.tmem_lhs_bindings.get(&op_idx) {
                check_tmem_completion(
                    lb, false, is_mma_op, role, &all_mmas, &uncommitted_mma,
                    &active_committed_mmas, &role_awaited_mmas,
                )?;
            }

            // Handle synchronization, async read retirement, `TcgenCommit`, and ring ownership.
            match op {
                ScheduleOp::BarrierInit { .. }
                | ScheduleOp::RematBarrier { .. }
                | ScheduleOp::TmemAlloc { .. }
                | ScheduleOp::TmemDealloc { .. } => {
                    let mut merged = BTreeMap::new();
                    let mut merged_gens = BTreeSet::new();
                    for (&r, m) in &role_hb {
                        merge_hb(&mut merged, m);
                        let e = merged.entry(r).or_insert(0);
                        if tick > *e {
                            *e = tick;
                        }
                    }
                    for gs in role_awaited_mmas.values() {
                        merged_gens.extend(gs.iter().copied());
                    }
                    for m in role_hb.values_mut() {
                        *m = merged.clone();
                    }
                    for r in role_hb.keys().copied() {
                        role_awaited_mmas.entry(r).or_default().extend(merged_gens.iter().copied());
                    }
                }
                ScheduleOp::ProxyFence { .. } => {
                    if let Some(TileOpAttachment::TmaBulkWait { read_remaining }) = att {
                        let q = bulk_q.entry(role).or_default();
                        while q.len() > usize::from(*read_remaining) {
                            if let Some(regs) = q.pop_front() {
                                for reg in regs {
                                    last_read_done.entry(reg).or_default().insert(role, tick);
                                }
                            }
                        }
                    }
                }
                ScheduleOp::BarrierArrive { barrier, scope, slot, tx_bytes, .. } => {
                    if let Some(&TileOpAttachment::TcgenCommit { cta_group: cg_ov, multicast_mask }) = att {
                        let eff_cg = if cg_ov == 0 { schedule.cta_group } else { cg_ov };
                        if eff_cg != schedule.cta_group {
                            return Err(conflict(format!(
                                "TcgenCommit op {op_idx} cta_group={eff_cg} does not match schedule cta_group={}",
                                schedule.cta_group
                            )));
                        }
                        if eff_cg == 2 {
                            if cluster_ctas < 2 || !cluster_ctas.is_multiple_of(2) {
                                return Err(conflict(format!(
                                    "TcgenCommit op {op_idx} cta_group=2 requires even cluster_ctas >= 2, got {cluster_ctas}"
                                )));
                            }
                            if *scope != Scope::Cluster {
                                return Err(conflict(format!(
                                    "TcgenCommit op {op_idx} cta_group=2 requires Scope::Cluster barrier"
                                )));
                            }
                        }
                        if multicast_mask != 0 {
                            if *scope != Scope::Cluster {
                                return Err(conflict(format!(
                                    "TcgenCommit op {op_idx} non-zero multicast_mask requires Scope::Cluster"
                                )));
                            }
                            if cluster_ctas < 16 && (u32::from(multicast_mask) >> cluster_ctas) != 0 {
                                return Err(conflict(format!(
                                    "TcgenCommit op {op_idx} multicast_mask 0x{multicast_mask:x} exceeds cluster size {cluster_ctas}"
                                )));
                            }
                        }
                        // Exact per-rank completion credit accounting across every issuing CTA:
                        // - `cta_group == 2, mask == 0`: each even leader `r` targets `{r, r+1}` (`%rh_mcast`).
                        // - `mask != 0`: each issuer (`r` even for `cg=2`, all `r` for `cg=1`)
                        //   sends 1 credit to every rank set in `multicast_mask`.
                        // Every cluster rank must receive exactly `expected_arrivals` credits (no
                        // stranded peer rank and no double-credited leader pair).
                        if eff_cg == 2 || multicast_mask != 0 {
                            let want_arr = bar_expected.get(barrier).copied().unwrap_or(1);
                            let mut recv = vec![0u32; cluster_ctas as usize];
                            let step = if eff_cg == 2 { 2usize } else { 1usize };
                            for iss in (0..cluster_ctas as usize).step_by(step) {
                                if multicast_mask == 0 {
                                    recv[iss] += 1;
                                    if iss + 1 < recv.len() {
                                        recv[iss + 1] += 1;
                                    }
                                } else {
                                    for (dst_r, slot_cnt) in recv.iter_mut().enumerate() {
                                        if (u32::from(multicast_mask) & (1u32 << dst_r)) != 0 {
                                            *slot_cnt += 1;
                                        }
                                    }
                                }
                            }
                            for (dst_r, &got) in recv.iter().enumerate() {
                                if got != want_arr {
                                    return Err(conflict(format!(
                                        "TcgenCommit op {op_idx} (cta_group={eff_cg}, cluster={cluster_ctas}, mask=0x{multicast_mask:x}) delivers {got} credits to rank {dst_r}, expected {want_arr}"
                                    )));
                                }
                            }
                        }
                        if let Some(iss) = tcgen_issuer_role
                            && iss != role
                        {
                            return Err(conflict(format!(
                                "TcgenCommit op {op_idx} role {role} does not match deferred MMA issuer role {iss}"
                            )));
                        }
                        let _has_pending = if let Some(new_ids) = uncommitted_mma.remove(&role)
                            && !new_ids.is_empty()
                        {
                            fanout_mma.insert(role, new_ids);
                            true
                        } else if let Some(prev_ids) = fanout_mma.get(&role)
                            && !prev_ids.is_empty()
                        {
                            true
                        } else {
                            return Err(conflict(format!(
                                "TcgenCommit op {op_idx} (role {role}) has no pending deferred MMA to commit"
                            )));
                        };
                        // `tcgen05.commit` is a FIFO barrier on the issuer's tcgen05 queue: it
                        // certifies completion of every prior deferred MMA issued by `role`.
                        let slot_entry = committed_by_bar.entry((*barrier, *slot)).or_default();
                        if let Some(issued) = role_issued_mmas.get(&role) {
                            for &mid in issued {
                                active_committed_mmas.insert(mid);
                                if !slot_entry.contains(&mid) {
                                    slot_entry.push(mid);
                                }
                            }
                        }
                    } else if *tx_bytes == 0
                        && let Some(&rid) = ring_by_empty_bar.get(barrier)
                        && let Some(ids) = uncommitted_mma.get(&role)
                    {
                        // Mirror `schedule.rs` automatic `tcgen05.commit` handoff onto a ring's
                        // count-1 `empty_barrier`: transfer `Ring(rid)` SMEM read ownership to
                        // `(empty_barrier, slot)` while keeping TMEM accumulator ownership intact.
                        let ring_reg = SmemRegion::Ring(rid);
                        let mut moved = false;
                        for &mid in ids {
                            if let Some(rec) = all_mmas.get_mut(&mid)
                                && rec.smem_reads.contains(&ring_reg)
                            {
                                rec.smem_reads.retain(|&r| r != ring_reg);
                                moved = true;
                            }
                        }
                        if moved {
                            let ring_mid = next_mma_id;
                            next_mma_id += 1;
                            all_mmas.insert(
                                ring_mid,
                                PendingMmaRecord {
                                    issuer_role: role,
                                    smem_reads: vec![ring_reg],
                                    lhs_tmem: None,
                                    acc_tmem: None,
                                    reg_acc: None,
                                    wg_mask: 0,
                                },
                            );
                            active_committed_mmas.insert(ring_mid);
                            committed_by_bar.entry((*barrier, *slot)).or_default().push(ring_mid);
                        }
                    } else if *tx_bytes == 0
                        && let Some(&rid) = ring_by_full_bar.get(barrier)
                        && ring_by_id.get(&rid).is_some_and(|r| r.space == MemorySpace::Tmem)
                        && let Some(ids) = uncommitted_mma.remove(&role)
                        && !ids.is_empty()
                    {
                        // Mirror `schedule.rs` automatic `tcgen05.commit` handoff onto a TMEM
                        // ring's `full_barrier`: transfer deferred MMA ownership to `(full_barrier, slot)`.
                        let slot_entry = committed_by_bar.entry((*barrier, *slot)).or_default();
                        for mid in ids {
                            active_committed_mmas.insert(mid);
                            if !slot_entry.contains(&mid) {
                                slot_entry.push(mid);
                            }
                        }
                    }
                    let snap = role_hb.get(&role).cloned().unwrap_or_default();
                    merge_hb(bar_hb.entry((*barrier, *slot)).or_default(), &snap);
                    if let Some(gs) = role_awaited_mmas.get(&role).cloned() {
                        bar_awaited_mmas.entry((*barrier, *slot)).or_default().extend(gs);
                    }
                    if let Some(&rid) = ring_by_full_bar.get(barrier) {
                        merge_hb(ring_full_hb.entry((rid, *slot)).or_default(), &snap);
                    }
                }
                ScheduleOp::BarrierWait { barrier, slot, .. } => {
                    if let Some(snap) = bar_hb.get(&(*barrier, *slot)).cloned() {
                        merge_hb(role_hb.entry(role).or_default(), &snap);
                    }
                    if let Some(gs) = bar_awaited_mmas.get(&(*barrier, *slot)).cloned() {
                        role_awaited_mmas.entry(role).or_default().extend(gs);
                    }
                    if let Some(ids) = committed_by_bar.get(&(*barrier, *slot)) {
                        let awaited = role_awaited_mmas.entry(role).or_default();
                        for &mid in ids {
                            awaited.insert(mid);
                        }
                    }
                }
                ScheduleOp::RingAcquire { ring, slot, for_producer, .. } => {
                    if *for_producer {
                        // Producer `RingAcquire` waits on the ring's `empty_barrier` before refilling.
                        if let Some(r_spec) = ring_by_id.get(ring) {
                            let eb = (r_spec.empty_barrier, *slot);
                            if let Some(snap) = bar_hb.get(&eb).cloned() {
                                merge_hb(role_hb.entry(role).or_default(), &snap);
                            }
                            if let Some(gs) = bar_awaited_mmas.get(&eb).cloned() {
                                role_awaited_mmas.entry(role).or_default().extend(gs);
                            }
                            if let Some(ids) = committed_by_bar.get(&eb) {
                                let awaited = role_awaited_mmas.entry(role).or_default();
                                for &mid in ids {
                                    awaited.insert(mid);
                                }
                            }
                        }
                        check_write_against(
                            SmemRegion::Ring(*ring),
                            role,
                            &role_hb,
                            &bulk_q,
                            &all_mmas,
                            &uncommitted_mma,
                            &active_committed_mmas,
                            &role_awaited_mmas,
                            &ring_active_slots,
                            &last_write,
                            &last_read_done,
                        )?;
                        ring_active_slots.insert((*ring, *slot), true);
                        ring_slot_views.entry((*ring, *slot)).or_default().clear();
                        stale_regions.remove(&SmemRegion::Ring(*ring));
                        if let Some(others) = overlaps.get(&SmemRegion::Ring(*ring)) {
                            for &o in others {
                                stale_regions.insert(o);
                            }
                        }
                        last_write.insert(SmemRegion::Ring(*ring), (role, tick));
                    } else {
                        if let Some(snap) = ring_full_hb.get(&(*ring, *slot)).cloned() {
                            merge_hb(role_hb.entry(role).or_default(), &snap);
                        }
                        if let Some(vids) = ring_slot_views.get(&(*ring, *slot)) {
                            for &v in vids {
                                ring_view_holder.insert(v, *ring);
                            }
                        }
                    }
                }
                ScheduleOp::RingRelease { ring, slot, for_producer, .. } => {
                    if *for_producer {
                        let snap = role_hb.get(&role).cloned().unwrap_or_default();
                        merge_hb(ring_full_hb.entry((*ring, *slot)).or_default(), &snap);
                    } else {
                        ring_active_slots.insert((*ring, *slot), false);
                        last_read_done
                            .entry(SmemRegion::Ring(*ring))
                            .or_default()
                            .insert(role, tick);
                        if let Some(vids) = ring_slot_views.get(&(*ring, *slot)) {
                            for &v in vids {
                                ring_view_holder.remove(&v);
                            }
                        }
                    }
                }
                ScheduleOp::LoopEnd { .. } => {
                    // Mirror `schedule.rs`: uncommitted WGMMA entries (`reg_acc.is_some()`) always
                    // flush at `LoopEnd`, and a role's uncommitted TMEM entries flush iff any
                    // pending TMEM MMA in that role still holds unretired SMEM reads (keeping
                    // TMEM-only entries whose SMEM rings were already handed off to `empty_barrier`
                    // pending across `LoopEnd` for post-loop `TcgenCommit` or TMEM ring handoff).
                    let mma_roles: Vec<RoleId> = uncommitted_mma.keys().copied().collect();
                    for mr in mma_roles {
                        let flush_tmem = uncommitted_mma[&mr].iter().any(|mid| {
                            let rec = &all_mmas[mid];
                            rec.reg_acc.is_none() && !rec.smem_reads.is_empty()
                        });
                        let mut flushed_any = false;
                        if let Some(ids) = uncommitted_mma.get_mut(&mr) {
                            let mut kept = Vec::new();
                            for mid in ids.drain(..) {
                                if all_mmas[&mid].reg_acc.is_some() || flush_tmem {
                                    flushed_any = true;
                                    for &reg in &all_mmas[&mid].smem_reads {
                                        last_read_done.entry(reg).or_default().insert(mr, tick);
                                    }
                                } else {
                                    kept.push(mid);
                                }
                            }
                            if kept.is_empty() {
                                uncommitted_mma.remove(&mr);
                            } else {
                                *ids = kept;
                            }
                        }
                        if flushed_any {
                            fanout_mma.remove(&mr);
                        }
                    }
                }
                _ => {}
            }

            // Record ring slot contents on producer copy.
            if let ScheduleOp::AsyncCopy { dst, ring: Some(rid), slot, .. } = op
                && smem_views.contains(dst)
            {
                ring_slot_views.entry((*rid, *slot)).or_default().insert(*dst);
            }

            let is_deferred_tma_store = matches!(
                (op, att),
                (
                    ScheduleOp::AsyncCopy { src, dst, ring: None, .. },
                    Some(TileOpAttachment::TmaTransfer { defer_wait: true, .. }),
                ) if smem_views.contains(src) && view_by_id.get(dst).is_some_and(|v| v.space == MemorySpace::Gmem)
            );
            let is_deferred_mma = matches!(
                (op, att),
                (
                    ScheduleOp::Product { .. },
                    Some(TileOpAttachment::ProductAccum { defer_wait: true, .. })
                        | Some(TileOpAttachment::TmemSliceSpec {
                            product_flags: Some((_, _, _, true)),
                            ..
                        }),
                )
            );

            let (reads, writes) = op_smem_regions(op, att, &smem_views, &ring_view_holder);
            for &r in &reads {
                check_read_against(r, role, &stale_regions, &role_hb, &last_write)?;
            }
            for &w in &writes {
                check_write_against(
                    w, role, &role_hb, &bulk_q, &all_mmas, &uncommitted_mma,
                    &active_committed_mmas, &role_awaited_mmas,
                    &ring_active_slots, &last_write, &last_read_done,
                )?;
            }
            if is_deferred_tma_store {
                // Strictly ONE queue record per PTX `cp.async.bulk.commit_group`.
                bulk_q.entry(role).or_default().push_back(reads.clone());
            } else if is_deferred_mma {
                let reg_acc = match op {
                    ScheduleOp::Product { acc, .. }
                        if view_by_id.get(acc).is_some_and(|v| v.space == MemorySpace::Reg) =>
                    {
                        Some(*acc)
                    }
                    _ => None,
                };
                let is_tmem_mma = reg_acc.is_none()
                    && (access_plan.tmem_bindings.contains_key(&op_idx)
                        || access_plan.tmem_lhs_bindings.contains_key(&op_idx));
                if is_tmem_mma {
                    if let Some(prev) = tcgen_issuer_role
                        && prev != role
                    {
                        return Err(conflict(format!(
                            "deferred TMEM MMA op {op_idx} role {role} conflicts with prior issuer role {prev}"
                        )));
                    }
                    tcgen_issuer_role = Some(role);
                }
                fanout_mma.remove(&role);
                let mid = next_mma_id;
                next_mma_id += 1;
                all_mmas.insert(
                    mid,
                    PendingMmaRecord {
                        issuer_role: role,
                        smem_reads: reads.clone(),
                        lhs_tmem: access_plan.tmem_lhs_bindings.get(&op_idx).copied(),
                        acc_tmem: access_plan.tmem_bindings.get(&op_idx).copied(),
                        reg_acc,
                        wg_mask: if reg_acc.is_some() { op_wg_mask } else { 0 },
                    },
                );
                for &r in &reads {
                    last_read_done.entry(r).or_default().insert(role, tick);
                }
                uncommitted_mma.entry(role).or_default().push(mid);
                if is_tmem_mma {
                    role_issued_mmas.entry(role).or_default().push(mid);
                }
            } else {
                for &r in &reads {
                    last_read_done.entry(r).or_default().insert(role, tick);
                }
            }
            for &w in &writes {
                stale_regions.remove(&w);
                if let Some(others) = overlaps.get(&w) {
                    for &o in others {
                        stale_regions.insert(o);
                    }
                }
                last_write.insert(w, (role, tick));
            }
        }
    }

    Ok(ResolvedPhysicalSmem {
        smem_slab_offsets: slab_offsets,
        smem_slab_extents: slab_extents,
        smem_slab_total_bytes: slab_cursor,
        physical_smem_bytes: total_phys,
    })
}
