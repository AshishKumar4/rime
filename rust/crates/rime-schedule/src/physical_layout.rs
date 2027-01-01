//! Optional physical shared-memory overlay placement and explicit TMEM slice layouts for
//! [`crate::tile_graph::TiledProgram`].
//!
//! Keeps Aeneas-extracted `KernelSchedule`, `RoleSpec`, and `verify.rs` untouched while enabling:
//! - Partial-overlap SMEM overlay slabs (`SmemOverlaySlab`) verified by exact 2-lap loop-unrolled
//!   inter-role happens-before async-read lifetime analysis (including deferred TMA bulk stores
//!   retired via `TmaBulkWait`, deferred MMA operand reads, active ring stages, and cross-role
//!   barrier synchronization).
//! - Explicit TMEM sub-column slice placements (`TmemSlicePlacement`) and gapped half-K layouts
//!   (`TmemColumnLayout::GappedHalfK`) separating logical column width from physical footprint.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ir::{
    BarrierId, BufferId, KernelSchedule, MemorySpace, RingId, RoleId, ScheduleContractError,
    ScheduleOp, TargetCapabilities, TensorView,
};
use crate::tile_graph::TileOpAttachment;

/// Identifies an SMEM region placed inside a [`SmemOverlaySlab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SmemRegion {
    /// Ordinary non-ring SMEM [`TensorView`].
    View(BufferId),
    /// Entire SMEM [`crate::ir::RingSpec`] (`stages * bytes_per_stage`).
    Ring(RingId),
    /// Specific view sub-region inside a ring stage (`(RingId, BufferId)`).
    RingView(RingId, BufferId),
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
    pub smem_slab_total_bytes: u64,
    pub physical_smem_bytes: u64,
}

fn conflict(detail: impl Into<String>) -> ScheduleContractError {
    ScheduleContractError::SmemOverlayConflict { detail: detail.into() }
}

fn merge_clock(dst: &mut BTreeMap<RoleId, usize>, src: &BTreeMap<RoleId, usize>) {
    for (&r, &t) in src {
        let e = dst.entry(r).or_insert(0);
        if t > *e {
            *e = t;
        }
    }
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

/// Collects `(read_regions, write_regions)` touched by `op` and its optional attachment.
fn op_smem_regions(
    op: &ScheduleOp,
    att: Option<&TileOpAttachment>,
    smem_views: &BTreeSet<BufferId>,
    ring_by_view_in_slot: &BTreeMap<BufferId, RingId>,
) -> (Vec<SmemRegion>, Vec<SmemRegion>) {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut add_r = |vid: BufferId| {
        if smem_views.contains(&vid) {
            if let Some(&rid) = ring_by_view_in_slot.get(&vid) {
                reads.push(SmemRegion::Ring(rid));
                reads.push(SmemRegion::RingView(rid, vid));
            } else {
                reads.push(SmemRegion::View(vid));
            }
        }
    };
    let mut add_w = |vid: BufferId| {
        if smem_views.contains(&vid) {
            writes.push(SmemRegion::View(vid));
        }
    };
    match op {
        ScheduleOp::GenericStore { dst, .. } => add_w(*dst),
        ScheduleOp::AsyncCopy { src, dst, ring, .. } => {
            add_r(*src);
            if let Some(rid) = ring {
                writes.push(SmemRegion::Ring(*rid));
                if smem_views.contains(dst) {
                    writes.push(SmemRegion::RingView(*rid, *dst));
                }
            } else {
                add_w(*dst);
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
            writes.push(SmemRegion::Ring(*ring));
        }
        _ => {}
    }
    (reads, writes)
}

/// Validates [`PhysicalSmemLayout`], proves non-overlapping lifetimes across all overlapping byte
/// ranges (including deferred async TMA bulk reads, deferred MMA reads, cross-role barriers, and
/// loop backedges), and resolves physical SMEM offsets and total capacity.
pub(crate) fn verify_and_resolve_physical_smem_layout(
    schedule: &KernelSchedule,
    attachments: &BTreeMap<usize, TileOpAttachment>,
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
                    r.bytes_per_stage
                        .checked_mul(u64::from(r.stages))
                        .ok_or_else(|| conflict("ring byte size overflow"))?
                }
                SmemRegion::RingView(rid, vid) => {
                    let Some(r) = ring_by_id.get(&rid) else {
                        return Err(ScheduleContractError::UnknownRing(rid));
                    };
                    let Some(v) = view_by_id.get(&vid) else {
                        return Err(ScheduleContractError::UnknownView(vid));
                    };
                    if r.space != MemorySpace::Smem || v.space != MemorySpace::Smem {
                        return Err(conflict(format!(
                            "slab {:?} RingView({rid},{vid}) must both be Smem",
                            slab.name
                        )));
                    }
                    v.checked_bytes().ok_or_else(|| conflict("ring view byte size overflow"))?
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
                .checked_mul(u64::from(r.stages))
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

    // 2. Exact 2-lap loop-unrolled inter-role happens-before async-read lifetime proof.
    if !overlaps.is_empty() {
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
        let mut ring_by_full_bar: BTreeMap<BarrierId, RingId> = BTreeMap::new();
        for r in &schedule.rings {
            ring_by_full_bar.insert(r.full_barrier, r.id);
        }

        // Async reads currently in flight: deferred TMA bulk stores (`bulk_q[role]`) and deferred
        // MMA SMEM operand reads (`mma_in_flight[role]`).
        let mut bulk_q: BTreeMap<RoleId, VecDeque<SmemRegion>> = BTreeMap::new();
        let mut mma_in_flight: BTreeMap<RoleId, Vec<Vec<SmemRegion>>> = BTreeMap::new();
        let mut last_write: BTreeMap<SmemRegion, (RoleId, usize)> = BTreeMap::new();
        let mut last_read_done: BTreeMap<SmemRegion, BTreeMap<RoleId, usize>> = BTreeMap::new();

        let trace = expand_two_lap_trace(&schedule.ops);
        for (step, &op_idx) in trace.iter().enumerate() {
            let tick = step + 1;
            let op = &schedule.ops[op_idx];
            let att = attachments.get(&op_idx);
            let role = op.role();
            role_hb.entry(role).or_default().insert(role, tick);

            // Helper: check whether `other` has any incomplete async read or unordered write/read.
            let check_write_against = |target: SmemRegion,
                                       w_role: RoleId,
                                       role_hb: &BTreeMap<RoleId, BTreeMap<RoleId, usize>>,
                                       bulk_q: &BTreeMap<RoleId, VecDeque<SmemRegion>>,
                                       mma_in_flight: &BTreeMap<RoleId, Vec<Vec<SmemRegion>>>,
                                       ring_active_slots: &BTreeMap<(RingId, u32), bool>,
                                       last_write: &BTreeMap<SmemRegion, (RoleId, usize)>,
                                       last_read_done: &BTreeMap<SmemRegion, BTreeMap<RoleId, usize>>|
             -> Result<(), ScheduleContractError> {
                let my_clk = role_hb.get(&w_role);
                let sees = |r: RoleId, t: usize| -> bool {
                    r == w_role || my_clk.and_then(|m| m.get(&r).copied()).unwrap_or(0) >= t
                };
                // Check incomplete asynchronous reads on BOTH `target` itself (e.g. loop-wrap
                // overwrite of an unretired `dQ` panel) and every overlapping slab member.
                for checked in std::iter::once(target)
                    .chain(overlaps.get(&target).into_iter().flatten().copied())
                {
                    for (&br, q) in bulk_q {
                        if q.iter().any(|&r| r == checked) {
                            return Err(conflict(format!(
                                "op {op_idx} (role {w_role}) writes {target:?} while {checked:?} has unretired TMA bulk read in role {br}"
                            )));
                        }
                    }
                    for (&mr, list) in mma_in_flight {
                        if list.iter().any(|v| v.contains(&checked)) {
                            return Err(conflict(format!(
                                "op {op_idx} (role {w_role}) writes {target:?} while {checked:?} has incomplete deferred MMA read in role {mr}"
                            )));
                        }
                    }
                }
                let Some(others) = overlaps.get(&target) else {
                    return Ok(());
                };
                for &other in others {
                    if let SmemRegion::Ring(rid) | SmemRegion::RingView(rid, _) = other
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
                                      role_hb: &BTreeMap<RoleId, BTreeMap<RoleId, usize>>,
                                      last_write: &BTreeMap<SmemRegion, (RoleId, usize)>|
             -> Result<(), ScheduleContractError> {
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

            // Handle synchronization, async read retirement, and ring ownership updates.
            match op {
                ScheduleOp::BarrierInit { .. }
                | ScheduleOp::RematBarrier { .. }
                | ScheduleOp::TmemAlloc { .. }
                | ScheduleOp::TmemDealloc { .. } => {
                    let mut merged = BTreeMap::new();
                    for (&r, m) in &role_hb {
                        merge_clock(&mut merged, m);
                        let e = merged.entry(r).or_insert(0);
                        if tick > *e {
                            *e = tick;
                        }
                    }
                    for m in role_hb.values_mut() {
                        *m = merged.clone();
                    }
                }
                ScheduleOp::ProxyFence { .. } => {
                    if let Some(TileOpAttachment::TmaBulkWait { read_remaining }) = att {
                        let q = bulk_q.entry(role).or_default();
                        while q.len() > usize::from(*read_remaining) {
                            if let Some(reg) = q.pop_front() {
                                last_read_done.entry(reg).or_default().insert(role, tick);
                            }
                        }
                    }
                }
                ScheduleOp::BarrierArrive { barrier, slot, .. } => {
                    // `TcgenCommit` retires preceding deferred MMA operand reads in this issuer role
                    // into the signaled barrier clock.
                    if matches!(att, Some(TileOpAttachment::TcgenCommit { .. }))
                        && let Some(batches) = mma_in_flight.remove(&role)
                    {
                        for regs in batches {
                            for reg in regs {
                                last_read_done.entry(reg).or_default().insert(role, tick);
                            }
                        }
                    }
                    let snap = role_hb.get(&role).cloned().unwrap_or_default();
                    merge_clock(bar_hb.entry((*barrier, *slot)).or_default(), &snap);
                    if let Some(&rid) = ring_by_full_bar.get(barrier) {
                        merge_clock(ring_full_hb.entry((rid, *slot)).or_default(), &snap);
                    }
                }
                ScheduleOp::BarrierWait { barrier, slot, .. } => {
                    if let Some(snap) = bar_hb.get(&(*barrier, *slot)).cloned() {
                        merge_clock(role_hb.entry(role).or_default(), &snap);
                    }
                }
                ScheduleOp::RingAcquire { ring, slot, for_producer, .. } => {
                    if *for_producer {
                        check_write_against(
                            SmemRegion::Ring(*ring),
                            role,
                            &role_hb,
                            &bulk_q,
                            &mma_in_flight,
                            &ring_active_slots,
                            &last_write,
                            &last_read_done,
                        )?;
                        ring_active_slots.insert((*ring, *slot), true);
                        ring_slot_views.entry((*ring, *slot)).or_default().clear();
                        last_write.insert(SmemRegion::Ring(*ring), (role, tick));
                    } else {
                        if let Some(snap) = ring_full_hb.get(&(*ring, *slot)).cloned() {
                            merge_clock(role_hb.entry(role).or_default(), &snap);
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
                        merge_clock(ring_full_hb.entry((*ring, *slot)).or_default(), &snap);
                    } else {
                        ring_active_slots.insert((*ring, *slot), false);
                        last_read_done
                            .entry(SmemRegion::Ring(*ring))
                            .or_default()
                            .insert(role, tick);
                        if let Some(vids) = ring_slot_views.get(&(*ring, *slot)) {
                            for &v in vids {
                                ring_view_holder.remove(&v);
                                last_read_done
                                    .entry(SmemRegion::RingView(*ring, v))
                                    .or_default()
                                    .insert(role, tick);
                            }
                        }
                    }
                }
                ScheduleOp::LoopEnd { .. } => {
                    // Flush any un-committed deferred MMA batches on loop exit (matching `schedule.rs`).
                    if let Some(batches) = mma_in_flight.remove(&role) {
                        for regs in batches {
                            for reg in regs {
                                last_read_done.entry(reg).or_default().insert(role, tick);
                            }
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
                check_read_against(r, role, &role_hb, &last_write)?;
            }
            for &w in &writes {
                check_write_against(
                    w, role, &role_hb, &bulk_q, &mma_in_flight, &ring_active_slots, &last_write,
                    &last_read_done,
                )?;
            }
            if is_deferred_tma_store {
                for &r in &reads {
                    bulk_q.entry(role).or_default().push_back(r);
                }
            } else if is_deferred_mma {
                if !reads.is_empty() {
                    mma_in_flight.entry(role).or_default().push(reads.clone());
                }
            } else {
                for &r in &reads {
                    last_read_done.entry(r).or_default().insert(role, tick);
                }
            }
            for &w in &writes {
                last_write.insert(w, (role, tick));
            }
        }
    }

    Ok(ResolvedPhysicalSmem {
        smem_slab_offsets: slab_offsets,
        smem_slab_total_bytes: slab_cursor,
        physical_smem_bytes: total_phys,
    })
}
