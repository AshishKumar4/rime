//! Aeneas-extractable pure safe sequential Rust static certifying verifier for `KernelSchedule`.
//!
//! This module IS the production schedule verifier (never a parallel model). It uses only plain
//! structs, enums, slices/`Vec`, dense ID indexing, and simple structured `while` loops — zero
//! `HashMap`/`BTreeMap`, zero closures, zero nested `break`, `#![forbid(unsafe_code)]` — so
//! Charon + Aeneas can extract it directly into Lean 4 alongside `nvgpu-lean`.
//!
//! Enforces ALL 6 static invariants on EVERY `LaunchVariant` (`Main`, `Rewalk`, `ScaledRescue`,
//! `Backward`, `Hooked`) before any backend emitter can emit code:
//! 1. Masked/tail participants drain collective barriers (no collective wait inside masked region
//!    without drain, and balanced masked/loop scopes);
//! 2. Ring-slot wrap/phase-parity discipline, no reuse before release, and async proxy fence after
//!    generic SMEM writes before async/MMA reads;
//! 3. 2-CTA (`cta_group == 2`) TMEM allocation/deallocation balance, exact column match, target
//!    TMEM capacity check, and mandatory peer release before deallocation;
//! 4. Mandatory gradient-formed / remat barriers on backward/remat schedules;
//! 5. Complete mechanically derived `operand_dims` & `output_dims` provenance on every view;
//! 6. Strict `FastDefault` vs `Accurate` precision-mode isolation.

use crate::ir::{
    KernelSchedule, MemorySpace, PrecisionMode, ScheduleOp, Scope, TargetCapabilities, TensorView,
};

/// Structured verification failure code (plain enum for Aeneas extraction and exact diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyFailure {
    InvalidGeometry,
    ClusterExceedsTarget,
    ThreadsExceedTarget,
    SmemExceedsTarget,
    CtaGroup2Unsupported,
    InvalidViewLayout(u32),
    MissingOutputDims,
    DuplicateRoleId(u32),
    UnknownRole(u32),
    RoleMismatch(u32),
    DuplicateBufferId(u32),
    DuplicateBarrierId(u32),
    DuplicateRingId(u32),
    UnknownBuffer(u32),
    UnknownBarrier(u32),
    UnknownRing(u32),
    UnbalancedMaskedRegion,
    UnbalancedLoop,
    CollectiveWaitInsideMaskedRegion(u32),
    CollectiveOpInsideMaskedRegion,
    InvalidBarrierConfig(u32),
    DuplicateBarrierInit(u32),
    UninitBarrierUsed(u32),
    ProductDimensionMismatch,
    RingSlotOutOfRange(u32),
    RingPhaseInvalid(u32),
    RingSlotReacquiredBeforeRelease(u32),
    RingSlotReleasedWithoutAcquire(u32),
    RingSlotUnreleasedAtExit(u32),
    RingSlotReadBeforeFill(u32),
    RingSlotOverwrittenBeforeConsume(u32),
    RingCopyWithoutProducerAcquire(u32),
    MissingAsyncProxyFence,
    TmemExceedsTarget(u32),
    TmemInvalidColumns(u32),
    TmemDuplicateAlloc(u32),
    TmemUnmatchedDealloc(u32),
    TmemColumnMismatch(u32),
    Tmem2CtaMissingPeerRelease(u32),
    TmemLeakedAtExit(u32),
    TmemUsedWithoutAlloc(u32),
    ReduceAxisOutOfRange(u32),
    InvalidAliasedInput(u32),
    RegisterBudgetExceeded,
    MissingGradientRematBarrier,
    FastDefaultHasAccurateSubnormalLift,
    AccurateHasFastFlushApprox,
}

fn verify_view_layout(v: &TensorView) -> Result<(), VerifyFailure> {
    let rank = v.shape.len();
    if v.dim_names.len() != rank || v.major_to_minor.len() != rank {
        return Err(VerifyFailure::InvalidViewLayout(v.id));
    }
    let mut seen = vec![false; rank];
    let mut ok = true;
    let mut i = 0usize;
    while ok && i < rank {
        if v.shape[i] == 0 || v.dim_names[i].is_empty() {
            ok = false;
        } else {
            let axis = v.major_to_minor[i] as usize;
            if axis >= rank || seen[axis] {
                ok = false;
            } else {
                seen[axis] = true;
            }
        }
        i += 1;
    }
    if !ok || v.checked_bytes().is_none() {
        return Err(VerifyFailure::InvalidViewLayout(v.id));
    }
    Ok(())
}

fn find_role_index(schedule: &KernelSchedule, id: u32) -> Option<usize> {
    let mut found: Option<usize> = None;
    let mut i = 0usize;
    while found.is_none() && i < schedule.roles.len() {
        if schedule.roles[i].id == id {
            found = Some(i);
        }
        i += 1;
    }
    found
}

fn find_barrier_index(schedule: &KernelSchedule, id: u32) -> Option<usize> {
    let mut found: Option<usize> = None;
    let mut i = 0usize;
    while found.is_none() && i < schedule.barriers.len() {
        if schedule.barriers[i].id == id {
            found = Some(i);
        }
        i += 1;
    }
    found
}

fn find_ring_index(schedule: &KernelSchedule, id: u32) -> Option<usize> {
    let mut found: Option<usize> = None;
    let mut i = 0usize;
    while found.is_none() && i < schedule.rings.len() {
        if schedule.rings[i].id == id {
            found = Some(i);
        }
        i += 1;
    }
    found
}

fn find_ring_for_barrier(schedule: &KernelSchedule, barrier: u32) -> Option<(usize, bool)> {
    let mut found: Option<(usize, bool)> = None;
    let mut i = 0usize;
    while found.is_none() && i < schedule.rings.len() {
        if schedule.rings[i].full_barrier == barrier {
            found = Some((i, true));
        } else if schedule.rings[i].empty_barrier == barrier {
            found = Some((i, false));
        }
        i += 1;
    }
    found
}

fn find_view_index(schedule: &KernelSchedule, id: u32) -> Option<usize> {
    let mut found: Option<usize> = None;
    let mut i = 0usize;
    while found.is_none() && i < schedule.views.len() {
        if schedule.views[i].id == id {
            found = Some(i);
        }
        i += 1;
    }
    found
}

fn check_view_live(
    schedule: &KernelSchedule,
    id: u32,
    live_tmem_cols: u32,
) -> Result<usize, VerifyFailure> {
    let Some(idx) = find_view_index(schedule, id) else {
        return Err(VerifyFailure::UnknownBuffer(id));
    };
    if schedule.views[idx].space == MemorySpace::Tmem && live_tmem_cols == 0 {
        return Err(VerifyFailure::TmemUsedWithoutAlloc(id));
    }
    Ok(idx)
}

fn check_all_views_live(
    schedule: &KernelSchedule,
    ids: &[u32],
    live_tmem_cols: u32,
) -> Result<(), VerifyFailure> {
    let mut err: Option<VerifyFailure> = None;
    let mut ii = 0usize;
    while err.is_none() && ii < ids.len() {
        if let Err(e) = check_view_live(schedule, ids[ii], live_tmem_cols) {
            err = Some(e);
        }
        ii += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Active TMEM allocation entry tracked sequentially (zero HashMap).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveTmem {
    alloc_id: u32,
    columns: u32,
    cta_group: u8,
    loop_depth: u32,
    peer_released: bool,
    active: bool,
}

/// Per-ring static slot/phase state tracked sequentially.
#[derive(Debug, Clone)]
struct RingState {
    stages: u32,
    /// `0` = free, `1` = held by producer, `2` = held by consumer.
    slot_owner: Vec<u8>,
    /// Loop nesting depth at which each currently-owned slot was acquired.
    slot_acquire_depth: Vec<u32>,
    /// `false` = empty (ready for producer fill), `true` = filled (ready for consumer read).
    slot_filled: Vec<bool>,
    /// Whether this slot's full-barrier wait has completed for the active fill epoch.
    slot_full_waited: Vec<bool>,
    /// Per-slot arrival count on the ring's `full_barrier`.
    slot_full_arrivals: Vec<u32>,
    /// Per-slot expected async-copy bytes on the ring's `full_barrier`.
    slot_full_expected_tx: Vec<u64>,
    /// Cumulative async-copy bytes issued into each slot during the active producer fill epoch.
    slot_tx_bytes: Vec<u64>,
    /// Expected next phase parity (`0` or `1`) per slot for `full_barrier` wait.
    slot_full_phase: Vec<u8>,
    /// Per-slot arrival count on the ring's `empty_barrier`.
    slot_empty_arrivals: Vec<u32>,
    /// Expected next phase parity (`0` or `1`) per slot for `empty_barrier` wait.
    slot_empty_phase: Vec<u8>,
    /// Whether this slot is empty and ready for producer acquire (`true` initially at reset,
    /// cleared on producer acquire, restored on producer `empty_barrier` wait or same-role
    /// consumer release) — distinguishes initial empty from a retired generation.
    slot_empty_waited: Vec<bool>,
    /// Expected next phase parity (`0` or `1`) per slot for producer acquire.
    prod_phase: Vec<u8>,
    /// Expected next phase parity (`0` or `1`) per slot for consumer acquire.
    cons_phase: Vec<u8>,
}

/// Mutable certifying walk state kept separate from the outer loop for clean Aeneas extraction.
struct VerifyWalkState {
    barrier_inited: Vec<bool>,
    barrier_arrivals: Vec<u32>,
    barrier_expected_tx: Vec<u64>,
    barrier_credited_tx: Vec<u64>,
    barrier_phase: Vec<u8>,
    ring_states: Vec<RingState>,
    total_ring_slots: usize,
    masked_depth: u32,
    loop_depth: u32,
    scope_stack: Vec<u8>,
    loop_trip_stack: Vec<u64>,
    loop_filled_stack: Vec<bool>,
    smem_generic_dirty: bool,
    tmem_allocs: Vec<ActiveTmem>,
    live_tmem_cols: u32,
    peak_tmem_cols: u32,
    remat_barriers_seen: usize,
}

/// Static certification summary returned on success.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedReport {
    pub smem_bytes: u64,
    pub peak_tmem_columns: u32,
    pub num_outputs: usize,
    pub num_operands: usize,
    pub remat_barriers_seen: usize,
}

const fn is_specialized_role(kind: crate::ir::RoleKind) -> bool {
    match kind {
        crate::ir::RoleKind::Producer
        | crate::ir::RoleKind::Consumer
        | crate::ir::RoleKind::Epilogue
        | crate::ir::RoleKind::Collective => true,
        crate::ir::RoleKind::Uniform => false,
    }
}

const fn is_collective_scope(scope: Scope) -> bool {
    match scope {
        Scope::Cta | Scope::Cluster | Scope::Warpgroup | Scope::Device => true,
        Scope::Warp => false,
    }
}

fn verify_one_role(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
    threads: u32,
    role_i: usize,
    specialized_threads: &mut u32,
    specialized_regs: &mut u64,
) -> Result<(), VerifyFailure> {
    let role = &schedule.roles[role_i];
    if role.threads == 0 || role.threads > threads {
        return Err(VerifyFailure::ThreadsExceedTarget);
    }
    if let Some(reg_target) = role.reg_target {
        if reg_target == 0 || reg_target > caps.max_regs_per_thread {
            return Err(VerifyFailure::InvalidGeometry);
        }
        let reg_step = caps.register_step.max(1);
        if !reg_target.is_multiple_of(reg_step) {
            return Err(VerifyFailure::RegisterBudgetExceeded);
        }
        let Some(role_regs) = (role.threads as u64).checked_mul(reg_target as u64) else {
            return Err(VerifyFailure::RegisterBudgetExceeded);
        };
        if role_regs > caps.max_sm_registers {
            return Err(VerifyFailure::RegisterBudgetExceeded);
        }
        if is_specialized_role(role.kind) {
            let Some(next_regs) = (*specialized_regs).checked_add(role_regs) else {
                return Err(VerifyFailure::RegisterBudgetExceeded);
            };
            *specialized_regs = next_regs;
        }
    }
    if is_specialized_role(role.kind) {
        let Some(next_st) = (*specialized_threads).checked_add(role.threads) else {
            return Err(VerifyFailure::ThreadsExceedTarget);
        };
        *specialized_threads = next_st;
    }
    let mut dup = false;
    let mut role_j = 0usize;
    while !dup && role_j < role_i {
        if schedule.roles[role_j].id == role.id {
            dup = true;
        }
        role_j += 1;
    }
    if dup {
        return Err(VerifyFailure::DuplicateRoleId(role.id));
    }
    Ok(())
}

fn verify_roles(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
    threads: u32,
) -> Result<(), VerifyFailure> {
    let mut specialized_threads: u32 = 0;
    let mut specialized_regs: u64 = 0;
    let mut err: Option<VerifyFailure> = None;
    let mut role_i = 0usize;
    while err.is_none() && role_i < schedule.roles.len() {
        if let Err(e) = verify_one_role(
            schedule,
            caps,
            threads,
            role_i,
            &mut specialized_threads,
            &mut specialized_regs,
        ) {
            err = Some(e);
        }
        role_i += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    if specialized_threads > threads {
        return Err(VerifyFailure::ThreadsExceedTarget);
    }
    if specialized_regs > caps.max_sm_registers {
        return Err(VerifyFailure::RegisterBudgetExceeded);
    }
    Ok(())
}

fn verify_one_view(
    schedule: &KernelSchedule,
    vi: usize,
    num_outputs: &mut usize,
    num_operands: &mut usize,
) -> Result<(), VerifyFailure> {
    let view = &schedule.views[vi];
    verify_view_layout(view)?;
    let mut dup = false;
    let mut vj = 0usize;
    while !dup && vj < vi {
        if schedule.views[vj].id == view.id {
            dup = true;
        }
        vj += 1;
    }
    if dup {
        return Err(VerifyFailure::DuplicateBufferId(view.id));
    }
    if view.space == MemorySpace::Gmem {
        if view.is_output {
            *num_outputs += 1;
        } else {
            *num_operands += 1;
        }
    }
    Ok(())
}

fn verify_one_alias(schedule: &KernelSchedule, ai: usize) -> Result<(), VerifyFailure> {
    let view = &schedule.views[ai];
    if let Some(in_id) = view.aliased_input {
        if !view.is_output || view.space != MemorySpace::Gmem || in_id == view.id {
            return Err(VerifyFailure::InvalidAliasedInput(view.id));
        }
        let Some(in_idx) = find_view_index(schedule, in_id) else {
            return Err(VerifyFailure::InvalidAliasedInput(view.id));
        };
        let in_view = &schedule.views[in_idx];
        if in_view.is_output
            || in_view.space != MemorySpace::Gmem
            || in_view.checked_bytes() != view.checked_bytes()
        {
            return Err(VerifyFailure::InvalidAliasedInput(view.id));
        }
        let mut dup = false;
        let mut aj = 0usize;
        while !dup && aj < ai {
            if schedule.views[aj].aliased_input == Some(in_id) {
                dup = true;
            }
            aj += 1;
        }
        if dup {
            return Err(VerifyFailure::InvalidAliasedInput(view.id));
        }
    }
    Ok(())
}

fn verify_views(schedule: &KernelSchedule) -> Result<(usize, usize), VerifyFailure> {
    let mut num_outputs = 0usize;
    let mut num_operands = 0usize;
    let mut err: Option<VerifyFailure> = None;
    let mut vi = 0usize;
    while err.is_none() && vi < schedule.views.len() {
        if let Err(e) = verify_one_view(schedule, vi, &mut num_outputs, &mut num_operands) {
            err = Some(e);
        }
        vi += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    if num_outputs == 0 {
        return Err(VerifyFailure::MissingOutputDims);
    }
    let mut ai = 0usize;
    while err.is_none() && ai < schedule.views.len() {
        if let Err(e) = verify_one_alias(schedule, ai) {
            err = Some(e);
        }
        ai += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    Ok((num_outputs, num_operands))
}

fn verify_one_barrier(schedule: &KernelSchedule, bi_dup: usize) -> Result<(), VerifyFailure> {
    let bar = &schedule.barriers[bi_dup];
    if bar.expected_arrivals == 0 || bar.expected_arrivals >= (1u32 << 20) {
        return Err(VerifyFailure::InvalidBarrierConfig(bar.id));
    }
    let mut dup = false;
    let mut bj = 0usize;
    while !dup && bj < bi_dup {
        if schedule.barriers[bj].id == bar.id {
            dup = true;
        }
        bj += 1;
    }
    if dup {
        return Err(VerifyFailure::DuplicateBarrierId(bar.id));
    }
    Ok(())
}

fn verify_barriers(schedule: &KernelSchedule) -> Result<(), VerifyFailure> {
    let mut err: Option<VerifyFailure> = None;
    let mut bi_dup = 0usize;
    while err.is_none() && bi_dup < schedule.barriers.len() {
        if let Err(e) = verify_one_barrier(schedule, bi_dup) {
            err = Some(e);
        }
        bi_dup += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn verify_and_make_ring(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
    ri: usize,
) -> Result<RingState, VerifyFailure> {
    let r = &schedule.rings[ri];
    let mut dup = false;
    let mut dup_bar: Option<u32> = None;
    let mut rj = 0usize;
    while !dup && dup_bar.is_none() && rj < ri {
        if schedule.rings[rj].id == r.id {
            dup = true;
        } else if schedule.rings[rj].full_barrier == r.full_barrier
            || schedule.rings[rj].empty_barrier == r.full_barrier
        {
            dup_bar = Some(r.full_barrier);
        } else if schedule.rings[rj].full_barrier == r.empty_barrier
            || schedule.rings[rj].empty_barrier == r.empty_barrier
        {
            dup_bar = Some(r.empty_barrier);
        }
        rj += 1;
    }
    if dup {
        return Err(VerifyFailure::DuplicateRingId(r.id));
    }
    if let Some(b) = dup_bar {
        return Err(VerifyFailure::DuplicateBarrierId(b));
    }
    if r.stages == 0 || r.bytes_per_stage == 0 {
        return Err(VerifyFailure::RingSlotOutOfRange(r.id));
    }
    let Some(ring_total_bytes) = r.bytes_per_stage.checked_mul(r.stages as u64) else {
        return Err(VerifyFailure::RingSlotOutOfRange(r.id));
    };
    let space_cap: u64 = match r.space {
        MemorySpace::Smem => caps.max_smem_bytes,
        MemorySpace::Tmem => (caps.max_tmem_columns as u64).saturating_mul(128 * 4),
        MemorySpace::Reg => (caps.max_threads_per_block as u64)
            .saturating_mul(caps.max_regs_per_thread as u64)
            .saturating_mul(4),
        MemorySpace::Vmem | MemorySpace::Gmem => (schedule.ops.len() as u64)
            .max(1)
            .saturating_mul(r.bytes_per_stage),
    };
    if ring_total_bytes > space_cap {
        return Err(VerifyFailure::RingSlotOutOfRange(r.id));
    }
    if find_role_index(schedule, r.producer_role).is_none() {
        return Err(VerifyFailure::UnknownRole(r.producer_role));
    }
    if find_role_index(schedule, r.consumer_role).is_none() {
        return Err(VerifyFailure::UnknownRole(r.consumer_role));
    }
    if r.full_barrier == r.empty_barrier {
        return Err(VerifyFailure::DuplicateBarrierId(r.full_barrier));
    }
    if find_barrier_index(schedule, r.full_barrier).is_none() {
        return Err(VerifyFailure::UnknownBarrier(r.full_barrier));
    }
    if find_barrier_index(schedule, r.empty_barrier).is_none() {
        return Err(VerifyFailure::UnknownBarrier(r.empty_barrier));
    }
    Ok(RingState {
        stages: r.stages,
        slot_owner: vec![0u8; r.stages as usize],
        slot_acquire_depth: vec![0u32; r.stages as usize],
        slot_filled: vec![false; r.stages as usize],
        slot_full_waited: vec![false; r.stages as usize],
        slot_full_arrivals: vec![0u32; r.stages as usize],
        slot_full_expected_tx: vec![0u64; r.stages as usize],
        slot_tx_bytes: vec![0u64; r.stages as usize],
        slot_full_phase: vec![0u8; r.stages as usize],
        slot_empty_arrivals: vec![0u32; r.stages as usize],
        slot_empty_phase: vec![0u8; r.stages as usize],
        slot_empty_waited: vec![true; r.stages as usize],
        prod_phase: vec![0u8; r.stages as usize],
        cons_phase: vec![0u8; r.stages as usize],
    })
}

fn init_rings(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
) -> Result<Vec<RingState>, VerifyFailure> {
    let mut ring_states: Vec<RingState> = Vec::with_capacity(schedule.rings.len());
    let mut err: Option<VerifyFailure> = None;
    let mut ri = 0usize;
    while err.is_none() && ri < schedule.rings.len() {
        match verify_and_make_ring(schedule, caps, ri) {
            Ok(rs) => ring_states.push(rs),
            Err(e) => err = Some(e),
        }
        ri += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(ring_states),
    }
}

fn check_loop_end_ring(
    schedule: &KernelSchedule,
    st: &VerifyWalkState,
    r_chk: usize,
    trips: u64,
    snap_base: usize,
    flat_idx: &mut usize,
) -> Result<(), VerifyFailure> {
    let mut err: Option<VerifyFailure> = None;
    let mut s_chk = 0usize;
    while err.is_none() && s_chk < st.ring_states[r_chk].slot_owner.len() {
        if st.ring_states[r_chk].slot_owner[s_chk] != 0
            && st.ring_states[r_chk].slot_acquire_depth[s_chk] == st.loop_depth
        {
            err = Some(VerifyFailure::RingSlotUnreleasedAtExit(
                schedule.rings[r_chk].id,
            ));
        } else if trips != 1 && snap_base + *flat_idx < st.loop_filled_stack.len() {
            let entry_filled = st.loop_filled_stack[snap_base + *flat_idx];
            let exit_filled = st.ring_states[r_chk].slot_filled[s_chk];
            if !entry_filled && exit_filled {
                err = Some(VerifyFailure::RingSlotOverwrittenBeforeConsume(
                    schedule.rings[r_chk].id,
                ));
            } else if entry_filled && !exit_filled {
                err = Some(VerifyFailure::RingSlotReadBeforeFill(
                    schedule.rings[r_chk].id,
                ));
            }
        }
        *flat_idx += 1;
        s_chk += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn check_loop_end_state(
    schedule: &KernelSchedule,
    st: &mut VerifyWalkState,
) -> Result<(), VerifyFailure> {
    if st.loop_depth == 0 || st.scope_stack.pop() != Some(1) {
        return Err(VerifyFailure::UnbalancedLoop);
    }
    let trips = st.loop_trip_stack.pop().unwrap_or(0);
    let snap_base = st.loop_filled_stack.len().saturating_sub(st.total_ring_slots);
    if st.smem_generic_dirty {
        return Err(VerifyFailure::MissingAsyncProxyFence);
    }
    let mut err: Option<VerifyFailure> = None;
    let mut r_chk = 0usize;
    let mut flat_idx = 0usize;
    while err.is_none() && r_chk < st.ring_states.len() {
        if let Err(e) = check_loop_end_ring(schedule, st, r_chk, trips, snap_base, &mut flat_idx) {
            err = Some(e);
        }
        r_chk += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    st.loop_filled_stack.truncate(snap_base);
    let mut t_chk = 0usize;
    while err.is_none() && t_chk < st.tmem_allocs.len() {
        if st.tmem_allocs[t_chk].active && st.tmem_allocs[t_chk].loop_depth == st.loop_depth {
            err = Some(VerifyFailure::TmemLeakedAtExit(st.tmem_allocs[t_chk].alloc_id));
        }
        t_chk += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    st.loop_depth -= 1;
    Ok(())
}

fn verify_op_barrier_arrive(
    schedule: &KernelSchedule,
    st: &mut VerifyWalkState,
    barrier_role_slot: (u32, u32, u32),
    scope: Scope,
    tx_bytes: u64,
    masked_drain: bool,
) -> Result<(), VerifyFailure> {
    let (barrier, role, slot) = barrier_role_slot;
    let Some(bi) = find_barrier_index(schedule, barrier) else {
        return Err(VerifyFailure::UnknownBarrier(barrier));
    };
    if !st.barrier_inited[bi] {
        return Err(VerifyFailure::UninitBarrierUsed(barrier));
    }
    if scope != schedule.barriers[bi].scope
        || (tx_bytes > 0 && !schedule.barriers[bi].track_tx_bytes)
    {
        return Err(VerifyFailure::InvalidBarrierConfig(barrier));
    }
    if st.masked_depth > 0 && !masked_drain && is_collective_scope(scope) {
        return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
    }
    match find_ring_for_barrier(schedule, barrier) {
        Some((ri, true)) => {
            if role != schedule.rings[ri].producer_role {
                Err(VerifyFailure::RoleMismatch(role))
            } else if slot >= st.ring_states[ri].stages {
                Err(VerifyFailure::RingSlotOutOfRange(schedule.rings[ri].id))
            } else {
                let si = slot as usize;
                if st.ring_states[ri].slot_owner[si] != 1 {
                    Err(VerifyFailure::RingCopyWithoutProducerAcquire(
                        schedule.rings[ri].id,
                    ))
                } else if st.ring_states[ri].slot_full_arrivals[si]
                    >= schedule.barriers[bi].expected_arrivals
                {
                    Err(VerifyFailure::RingPhaseInvalid(barrier))
                } else {
                    let Some(next_arr) = st.ring_states[ri].slot_full_arrivals[si].checked_add(1)
                    else {
                        return Err(VerifyFailure::InvalidBarrierConfig(barrier));
                    };
                    let Some(next_tx) = st.ring_states[ri].slot_full_expected_tx[si]
                        .checked_add(tx_bytes)
                    else {
                        return Err(VerifyFailure::InvalidBarrierConfig(barrier));
                    };
                    if next_tx > schedule.rings[ri].bytes_per_stage {
                        Err(VerifyFailure::RingSlotOutOfRange(schedule.rings[ri].id))
                    } else {
                        st.ring_states[ri].slot_full_arrivals[si] = next_arr;
                        st.ring_states[ri].slot_full_expected_tx[si] = next_tx;
                        Ok(())
                    }
                }
            }
        }
        Some((ri, false)) => {
            if role != schedule.rings[ri].consumer_role {
                Err(VerifyFailure::RoleMismatch(role))
            } else if tx_bytes > 0 {
                Err(VerifyFailure::InvalidBarrierConfig(barrier))
            } else if slot >= st.ring_states[ri].stages {
                Err(VerifyFailure::RingSlotOutOfRange(schedule.rings[ri].id))
            } else {
                let si = slot as usize;
                if st.ring_states[ri].slot_owner[si] != 0
                    || st.ring_states[ri].slot_filled[si]
                    || st.ring_states[ri].slot_empty_waited[si]
                    || st.ring_states[ri].slot_empty_arrivals[si]
                        >= schedule.barriers[bi].expected_arrivals
                {
                    Err(VerifyFailure::RingPhaseInvalid(barrier))
                } else {
                    let Some(next_arr) = st.ring_states[ri].slot_empty_arrivals[si].checked_add(1)
                    else {
                        return Err(VerifyFailure::InvalidBarrierConfig(barrier));
                    };
                    st.ring_states[ri].slot_empty_arrivals[si] = next_arr;
                    Ok(())
                }
            }
        }
        None => {
            if slot != 0 {
                Err(VerifyFailure::InvalidBarrierConfig(barrier))
            } else if st.barrier_arrivals[bi] >= schedule.barriers[bi].expected_arrivals {
                Err(VerifyFailure::RingPhaseInvalid(barrier))
            } else {
                let Some(next_arr) = st.barrier_arrivals[bi].checked_add(1) else {
                    return Err(VerifyFailure::InvalidBarrierConfig(barrier));
                };
                let Some(next_tx) = st.barrier_expected_tx[bi].checked_add(tx_bytes) else {
                    return Err(VerifyFailure::InvalidBarrierConfig(barrier));
                };
                st.barrier_arrivals[bi] = next_arr;
                st.barrier_expected_tx[bi] = next_tx;
                Ok(())
            }
        }
    }
}

fn verify_op_barrier_wait(
    schedule: &KernelSchedule,
    st: &mut VerifyWalkState,
    barrier: u32,
    role: u32,
    scope: Scope,
    slot: u32,
    phase: u8,
) -> Result<(), VerifyFailure> {
    if !schedule.roles.is_empty() && find_role_index(schedule, role).is_none() {
        return Err(VerifyFailure::UnknownRole(role));
    }
    let Some(bi) = find_barrier_index(schedule, barrier) else {
        return Err(VerifyFailure::UnknownBarrier(barrier));
    };
    if !st.barrier_inited[bi] {
        return Err(VerifyFailure::UninitBarrierUsed(barrier));
    }
    if scope != schedule.barriers[bi].scope {
        return Err(VerifyFailure::InvalidBarrierConfig(barrier));
    }
    if phase > 1 {
        return Err(VerifyFailure::RingPhaseInvalid(barrier));
    }
    if st.masked_depth > 0 && is_collective_scope(scope) {
        return Err(VerifyFailure::CollectiveWaitInsideMaskedRegion(barrier));
    }
    match find_ring_for_barrier(schedule, barrier) {
        Some((ri, true)) => {
            if role != schedule.rings[ri].consumer_role {
                Err(VerifyFailure::RoleMismatch(role))
            } else if slot >= st.ring_states[ri].stages {
                Err(VerifyFailure::RingSlotOutOfRange(schedule.rings[ri].id))
            } else {
                let si = slot as usize;
                if phase != st.ring_states[ri].slot_full_phase[si]
                    || st.ring_states[ri].slot_full_arrivals[si]
                        != schedule.barriers[bi].expected_arrivals
                    || (schedule.barriers[bi].track_tx_bytes
                        && st.ring_states[ri].slot_tx_bytes[si]
                            != st.ring_states[ri].slot_full_expected_tx[si])
                {
                    Err(VerifyFailure::RingPhaseInvalid(barrier))
                } else {
                    st.ring_states[ri].slot_full_phase[si] ^= 1;
                    st.ring_states[ri].slot_full_arrivals[si] = 0;
                    st.ring_states[ri].slot_full_expected_tx[si] = 0;
                    st.ring_states[ri].slot_tx_bytes[si] = 0;
                    st.ring_states[ri].slot_full_waited[si] = true;
                    Ok(())
                }
            }
        }
        Some((ri, false)) => {
            if role != schedule.rings[ri].producer_role {
                Err(VerifyFailure::RoleMismatch(role))
            } else if slot >= st.ring_states[ri].stages {
                Err(VerifyFailure::RingSlotOutOfRange(schedule.rings[ri].id))
            } else {
                let si = slot as usize;
                if st.ring_states[ri].slot_owner[si] != 0
                    || st.ring_states[ri].slot_filled[si]
                    || st.ring_states[ri].slot_empty_waited[si]
                    || phase != st.ring_states[ri].slot_empty_phase[si]
                    || st.ring_states[ri].slot_empty_arrivals[si]
                        != schedule.barriers[bi].expected_arrivals
                {
                    Err(VerifyFailure::RingPhaseInvalid(barrier))
                } else {
                    st.ring_states[ri].slot_empty_phase[si] ^= 1;
                    st.ring_states[ri].slot_empty_arrivals[si] = 0;
                    st.ring_states[ri].slot_empty_waited[si] = true;
                    Ok(())
                }
            }
        }
        None => {
            if slot != 0 {
                Err(VerifyFailure::InvalidBarrierConfig(barrier))
            } else if phase != st.barrier_phase[bi]
                || st.barrier_arrivals[bi] != schedule.barriers[bi].expected_arrivals
                || (schedule.barriers[bi].track_tx_bytes
                    && st.barrier_credited_tx[bi] != st.barrier_expected_tx[bi])
            {
                Err(VerifyFailure::RingPhaseInvalid(barrier))
            } else {
                st.barrier_phase[bi] ^= 1;
                st.barrier_arrivals[bi] = 0;
                st.barrier_expected_tx[bi] = 0;
                st.barrier_credited_tx[bi] = 0;
                Ok(())
            }
        }
    }
}

fn verify_op_async_copy(
    schedule: &KernelSchedule,
    st: &mut VerifyWalkState,
    cluster_ctas: u32,
    src_dst: (u32, u32),
    ring_slot_role: (Option<u32>, u32, u32),
    bytes: u64,
    multicast_mask: u16,
) -> Result<(), VerifyFailure> {
    let (src, dst) = src_dst;
    let (ring, slot, role) = ring_slot_role;
    check_view_live(schedule, src, st.live_tmem_cols)?;
    let dst_idx = check_view_live(schedule, dst, st.live_tmem_cols)?;
    if st.smem_generic_dirty {
        return Err(VerifyFailure::MissingAsyncProxyFence);
    }
    if bytes == 0 || crate::protocol::is_invalid_multicast_mask(multicast_mask, cluster_ctas) {
        return Err(VerifyFailure::InvalidGeometry);
    }
    match ring {
        Some(ring_id) => {
            let Some(r_idx) = find_ring_index(schedule, ring_id) else {
                return Err(VerifyFailure::UnknownRing(ring_id));
            };
            if role != schedule.rings[r_idx].producer_role {
                Err(VerifyFailure::RoleMismatch(role))
            } else if slot >= st.ring_states[r_idx].stages {
                Err(VerifyFailure::RingSlotOutOfRange(ring_id))
            } else if st.ring_states[r_idx].slot_owner[slot as usize] != 1 {
                Err(VerifyFailure::RingCopyWithoutProducerAcquire(ring_id))
            } else {
                let si = slot as usize;
                let Some(next_slot_bytes) = st.ring_states[r_idx].slot_tx_bytes[si].checked_add(bytes) else {
                    return Err(VerifyFailure::RingSlotOutOfRange(ring_id));
                };
                if next_slot_bytes > schedule.rings[r_idx].bytes_per_stage {
                    return Err(VerifyFailure::RingSlotOutOfRange(ring_id));
                }
                let fb_id = schedule.rings[r_idx].full_barrier;
                if let Some(fbi) = find_barrier_index(schedule, fb_id)
                    && schedule.barriers[fbi].track_tx_bytes
                    && (st.ring_states[r_idx].slot_full_arrivals[si] == 0
                        || next_slot_bytes > st.ring_states[r_idx].slot_full_expected_tx[si])
                {
                    return Err(VerifyFailure::RingPhaseInvalid(fb_id));
                }
                st.ring_states[r_idx].slot_tx_bytes[si] = next_slot_bytes;
                Ok(())
            }
        }
        None => match schedule.views[dst_idx].checked_bytes() {
            Some(cap) if bytes <= cap => Ok(()),
            _ => Err(VerifyFailure::InvalidViewLayout(dst)),
        },
    }
}

fn verify_op_ring_acquire(
    schedule: &KernelSchedule,
    st: &mut VerifyWalkState,
    ring: u32,
    slot: u32,
    phase: u8,
    for_producer: bool,
    role: u32,
) -> Result<(), VerifyFailure> {
    if st.masked_depth > 0 {
        return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
    }
    let Some(r_idx) = find_ring_index(schedule, ring) else {
        return Err(VerifyFailure::UnknownRing(ring));
    };
    let fb_id = schedule.rings[r_idx].full_barrier;
    let eb_id = schedule.rings[r_idx].empty_barrier;
    let Some(fbi) = find_barrier_index(schedule, fb_id) else {
        return Err(VerifyFailure::UnknownBarrier(fb_id));
    };
    if !st.barrier_inited[fbi] {
        return Err(VerifyFailure::UninitBarrierUsed(fb_id));
    }
    let Some(ebi) = find_barrier_index(schedule, eb_id) else {
        return Err(VerifyFailure::UnknownBarrier(eb_id));
    };
    if !st.barrier_inited[ebi] {
        return Err(VerifyFailure::UninitBarrierUsed(eb_id));
    }
    let expected_role = if for_producer {
        schedule.rings[r_idx].producer_role
    } else {
        schedule.rings[r_idx].consumer_role
    };
    if role != expected_role {
        return Err(VerifyFailure::RoleMismatch(role));
    }
    let rs = &mut st.ring_states[r_idx];
    if slot >= rs.stages {
        return Err(VerifyFailure::RingSlotOutOfRange(ring));
    }
    if phase > 1 {
        return Err(VerifyFailure::RingPhaseInvalid(ring));
    }
    let si = slot as usize;
    let want_owner = if for_producer { 1u8 } else { 2u8 };
    if rs.slot_owner[si] != 0 {
        return Err(VerifyFailure::RingSlotReacquiredBeforeRelease(ring));
    }
    if for_producer {
        if rs.slot_filled[si] {
            return Err(VerifyFailure::RingSlotOverwrittenBeforeConsume(ring));
        }
        if !rs.slot_empty_waited[si] || rs.slot_empty_arrivals[si] != 0 {
            return Err(VerifyFailure::RingPhaseInvalid(eb_id));
        }
        if rs.prod_phase[si] != phase {
            return Err(VerifyFailure::RingPhaseInvalid(ring));
        }
        rs.prod_phase[si] ^= 1;
        rs.slot_tx_bytes[si] = 0;
        rs.slot_full_waited[si] = false;
        rs.slot_empty_waited[si] = false;
    } else {
        if !rs.slot_filled[si] {
            return Err(VerifyFailure::RingSlotReadBeforeFill(ring));
        }
        if !rs.slot_full_waited[si] {
            return Err(VerifyFailure::RingPhaseInvalid(fb_id));
        }
        if rs.cons_phase[si] != phase {
            return Err(VerifyFailure::RingPhaseInvalid(ring));
        }
        rs.cons_phase[si] ^= 1;
        rs.slot_full_waited[si] = false;
    }
    rs.slot_owner[si] = want_owner;
    rs.slot_acquire_depth[si] = st.loop_depth;
    Ok(())
}

fn verify_op_ring_release(
    schedule: &KernelSchedule,
    st: &mut VerifyWalkState,
    ring: u32,
    slot: u32,
    for_producer: bool,
    role: u32,
) -> Result<(), VerifyFailure> {
    if st.masked_depth > 0 {
        return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
    }
    let Some(r_idx) = find_ring_index(schedule, ring) else {
        return Err(VerifyFailure::UnknownRing(ring));
    };
    let fb_id = schedule.rings[r_idx].full_barrier;
    let eb_id = schedule.rings[r_idx].empty_barrier;
    let Some(fbi) = find_barrier_index(schedule, fb_id) else {
        return Err(VerifyFailure::UnknownBarrier(fb_id));
    };
    if !st.barrier_inited[fbi] {
        return Err(VerifyFailure::UninitBarrierUsed(fb_id));
    }
    let Some(ebi) = find_barrier_index(schedule, eb_id) else {
        return Err(VerifyFailure::UnknownBarrier(eb_id));
    };
    if !st.barrier_inited[ebi] {
        return Err(VerifyFailure::UninitBarrierUsed(eb_id));
    }
    let expected_role = if for_producer {
        schedule.rings[r_idx].producer_role
    } else {
        schedule.rings[r_idx].consumer_role
    };
    if role != expected_role {
        return Err(VerifyFailure::RoleMismatch(role));
    }
    let rs = &mut st.ring_states[r_idx];
    if slot >= rs.stages {
        return Err(VerifyFailure::RingSlotOutOfRange(ring));
    }
    let si = slot as usize;
    let expected_owner = if for_producer { 1u8 } else { 2u8 };
    if rs.slot_owner[si] != expected_owner || rs.slot_acquire_depth[si] != st.loop_depth {
        return Err(VerifyFailure::RingSlotReleasedWithoutAcquire(ring));
    }
    if for_producer && !rs.slot_full_waited[si] {
        let fb = &schedule.barriers[fbi];
        if rs.slot_full_arrivals[si] != fb.expected_arrivals
            || (fb.track_tx_bytes && rs.slot_tx_bytes[si] != rs.slot_full_expected_tx[si])
        {
            return Err(VerifyFailure::RingPhaseInvalid(fb_id));
        }
    }
    rs.slot_owner[si] = 0;
    rs.slot_filled[si] = for_producer;
    if !for_producer && schedule.rings[r_idx].producer_role == schedule.rings[r_idx].consumer_role {
        rs.slot_empty_waited[si] = true;
    }
    Ok(())
}

fn verify_op_tmem_alloc(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
    cluster_ctas: u32,
    st: &mut VerifyWalkState,
    alloc_id: u32,
    columns: u32,
    cta_group: u8,
) -> Result<(), VerifyFailure> {
    if st.masked_depth > 0 {
        return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
    }
    if cta_group != 1 && cta_group != 2 {
        return Err(VerifyFailure::InvalidGeometry);
    }
    if cta_group == 2
        && (schedule.cta_group != 2
            || !caps.supports_cta_group_2
            || crate::protocol::is_invalid_cta_group_2_cluster(cluster_ctas))
    {
        return Err(VerifyFailure::CtaGroup2Unsupported);
    }
    if crate::protocol::is_invalid_tmem_columns(columns) {
        return Err(VerifyFailure::TmemInvalidColumns(alloc_id));
    }
    let mut dup = false;
    let mut ti = 0usize;
    while !dup && ti < st.tmem_allocs.len() {
        if st.tmem_allocs[ti].alloc_id == alloc_id && st.tmem_allocs[ti].active {
            dup = true;
        }
        ti += 1;
    }
    if dup {
        return Err(VerifyFailure::TmemDuplicateAlloc(alloc_id));
    }
    let Some(next_live) = st.live_tmem_cols.checked_add(columns) else {
        return Err(VerifyFailure::TmemExceedsTarget(alloc_id));
    };
    st.live_tmem_cols = next_live;
    if st.live_tmem_cols > caps.max_tmem_columns {
        return Err(VerifyFailure::TmemExceedsTarget(alloc_id));
    }
    if st.live_tmem_cols > st.peak_tmem_cols {
        st.peak_tmem_cols = st.live_tmem_cols;
    }
    st.tmem_allocs.push(ActiveTmem {
        alloc_id,
        columns,
        cta_group,
        loop_depth: st.loop_depth,
        peer_released: cta_group < 2,
        active: true,
    });
    Ok(())
}

fn verify_op_tmem_dealloc(
    st: &mut VerifyWalkState,
    alloc_id: u32,
    columns: u32,
    cta_group: u8,
) -> Result<(), VerifyFailure> {
    if st.masked_depth > 0 {
        return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
    }
    let mut matched_idx: Option<usize> = None;
    let mut ti = 0usize;
    while ti < st.tmem_allocs.len() {
        if st.tmem_allocs[ti].alloc_id == alloc_id && st.tmem_allocs[ti].active {
            matched_idx = Some(ti);
        }
        ti += 1;
    }
    let Some(idx) = matched_idx else {
        return Err(VerifyFailure::TmemUnmatchedDealloc(alloc_id));
    };
    if st.tmem_allocs[idx].loop_depth != st.loop_depth {
        Err(VerifyFailure::TmemUnmatchedDealloc(alloc_id))
    } else if st.tmem_allocs[idx].columns != columns || st.tmem_allocs[idx].cta_group != cta_group {
        Err(VerifyFailure::TmemColumnMismatch(alloc_id))
    } else if cta_group == 2 && !st.tmem_allocs[idx].peer_released {
        Err(VerifyFailure::Tmem2CtaMissingPeerRelease(alloc_id))
    } else {
        st.tmem_allocs[idx].active = false;
        st.live_tmem_cols = st.live_tmem_cols.saturating_sub(columns);
        Ok(())
    }
}

fn verify_op_product(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
    cluster_ctas: u32,
    st: &VerifyWalkState,
    views: (u32, u32, u32),
    mnk: (u32, u32, u32),
    cta_group: u8,
) -> Result<(), VerifyFailure> {
    let (lhs, rhs, acc) = views;
    let (m, n, k) = mnk;
    if m == 0 || n == 0 || k == 0 {
        return Err(VerifyFailure::ProductDimensionMismatch);
    }
    if cta_group != 1 && cta_group != 2 {
        return Err(VerifyFailure::InvalidGeometry);
    }
    if cta_group == 2
        && (schedule.cta_group != 2
            || !caps.supports_cta_group_2
            || crate::protocol::is_invalid_cta_group_2_cluster(cluster_ctas))
    {
        return Err(VerifyFailure::CtaGroup2Unsupported);
    }
    if cta_group == 2 && st.masked_depth > 0 {
        return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
    }
    check_view_live(schedule, lhs, st.live_tmem_cols)?;
    check_view_live(schedule, rhs, st.live_tmem_cols)?;
    check_view_live(schedule, acc, st.live_tmem_cols)?;
    if st.smem_generic_dirty {
        Err(VerifyFailure::MissingAsyncProxyFence)
    } else {
        Ok(())
    }
}

fn verify_op_elementwise(
    schedule: &KernelSchedule,
    st: &VerifyWalkState,
    inputs: &[u32],
    output: u32,
    accurate_subnormal_lift: bool,
    fast_flush_approx: bool,
) -> Result<(), VerifyFailure> {
    check_all_views_live(schedule, inputs, st.live_tmem_cols)?;
    check_view_live(schedule, output, st.live_tmem_cols)?;
    if schedule.precision == PrecisionMode::FastDefault && accurate_subnormal_lift {
        Err(VerifyFailure::FastDefaultHasAccurateSubnormalLift)
    } else if schedule.precision == PrecisionMode::Accurate && fast_flush_approx {
        Err(VerifyFailure::AccurateHasFastFlushApprox)
    } else {
        Ok(())
    }
}

fn verify_one_op(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
    cluster_ctas: u32,
    oi: usize,
    st: &mut VerifyWalkState,
) -> Result<(), VerifyFailure> {
    let op_role = schedule.ops[oi].role();
    if find_role_index(schedule, op_role).is_none() {
        return Err(VerifyFailure::UnknownRole(op_role));
    }
    match &schedule.ops[oi] {
        ScheduleOp::MaskedStart { .. } => {
            st.masked_depth = st.masked_depth.saturating_add(1);
            st.scope_stack.push(0);
            Ok(())
        }
        ScheduleOp::MaskedEnd { .. } => {
            if st.masked_depth == 0 || st.scope_stack.pop() != Some(0) {
                Err(VerifyFailure::UnbalancedMaskedRegion)
            } else {
                st.masked_depth -= 1;
                Ok(())
            }
        }
        ScheduleOp::LoopStart { trip_count_hint, .. } => {
            let trips = *trip_count_hint;
            st.loop_depth = st.loop_depth.saturating_add(1);
            st.scope_stack.push(1);
            st.loop_trip_stack.push(trips);
            let mut r_snap = 0usize;
            while r_snap < st.ring_states.len() {
                let mut s_snap = 0usize;
                while s_snap < st.ring_states[r_snap].slot_filled.len() {
                    st.loop_filled_stack.push(st.ring_states[r_snap].slot_filled[s_snap]);
                    s_snap += 1;
                }
                r_snap += 1;
            }
            Ok(())
        }
        ScheduleOp::LoopEnd { .. } => check_loop_end_state(schedule, st),
        ScheduleOp::BarrierInit { barrier, .. } => {
            let b = *barrier;
            if st.masked_depth > 0 {
                return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
            }
            let Some(bi) = find_barrier_index(schedule, b) else {
                return Err(VerifyFailure::UnknownBarrier(b));
            };
            if st.loop_depth > 0 || st.barrier_inited[bi] {
                Err(VerifyFailure::DuplicateBarrierInit(b))
            } else {
                st.barrier_inited[bi] = true;
                Ok(())
            }
        }
        ScheduleOp::BarrierArrive {
            barrier,
            role,
            scope,
            slot,
            tx_bytes,
            masked_drain,
        } => verify_op_barrier_arrive(
            schedule,
            st,
            (*barrier, *role, *slot),
            *scope,
            *tx_bytes,
            *masked_drain,
        ),
        ScheduleOp::BarrierWait {
            barrier,
            role,
            scope,
            slot,
            phase,
        } => verify_op_barrier_wait(schedule, st, *barrier, *role, *scope, *slot, *phase),
        ScheduleOp::GenericStore { dst, space, .. } => {
            let d = *dst;
            let sp = *space;
            let dst_idx = check_view_live(schedule, d, st.live_tmem_cols)?;
            if schedule.views[dst_idx].space != sp {
                return Err(VerifyFailure::InvalidViewLayout(d));
            }
            if sp == MemorySpace::Smem {
                st.smem_generic_dirty = true;
            }
            Ok(())
        }
        ScheduleOp::ProxyFence { space, .. } => {
            let sp = *space;
            if st.masked_depth > 0 {
                return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
            }
            if sp == MemorySpace::Smem {
                st.smem_generic_dirty = false;
            }
            Ok(())
        }
        ScheduleOp::AsyncCopy {
            src,
            dst,
            ring,
            slot,
            bytes,
            role,
            multicast_mask,
        } => verify_op_async_copy(
            schedule,
            st,
            cluster_ctas,
            (*src, *dst),
            (*ring, *slot, *role),
            *bytes,
            *multicast_mask,
        ),
        ScheduleOp::RingAcquire {
            ring,
            slot,
            phase,
            for_producer,
            role,
        } => verify_op_ring_acquire(schedule, st, *ring, *slot, *phase, *for_producer, *role),
        ScheduleOp::RingRelease {
            ring,
            slot,
            for_producer,
            role,
        } => verify_op_ring_release(schedule, st, *ring, *slot, *for_producer, *role),
        ScheduleOp::TmemAlloc {
            alloc_id,
            columns,
            cta_group,
            ..
        } => verify_op_tmem_alloc(
            schedule,
            caps,
            cluster_ctas,
            st,
            *alloc_id,
            *columns,
            *cta_group,
        ),
        ScheduleOp::ClusterPeerRelease {
            alloc_id, scope, ..
        } => {
            let aid = *alloc_id;
            if *scope != Scope::Cluster {
                return Err(VerifyFailure::InvalidBarrierConfig(aid));
            }
            if st.masked_depth > 0 {
                return Err(VerifyFailure::CollectiveOpInsideMaskedRegion);
            }
            let mut found = false;
            let mut ti = 0usize;
            while ti < st.tmem_allocs.len() {
                if st.tmem_allocs[ti].alloc_id == aid && st.tmem_allocs[ti].active {
                    st.tmem_allocs[ti].peer_released = true;
                    found = true;
                }
                ti += 1;
            }
            if !found {
                Err(VerifyFailure::TmemUnmatchedDealloc(aid))
            } else {
                Ok(())
            }
        }
        ScheduleOp::TmemDealloc {
            alloc_id,
            columns,
            cta_group,
            ..
        } => verify_op_tmem_dealloc(st, *alloc_id, *columns, *cta_group),
        ScheduleOp::Product {
            lhs,
            rhs,
            acc,
            m,
            n,
            k,
            cta_group,
            ..
        } => verify_op_product(
            schedule,
            caps,
            cluster_ctas,
            st,
            (*lhs, *rhs, *acc),
            (*m, *n, *k),
            *cta_group,
        ),
        ScheduleOp::Reduce { src, dst, axis, .. } => {
            let s = *src;
            let d = *dst;
            let ax = *axis;
            let src_idx = check_view_live(schedule, s, st.live_tmem_cols)?;
            check_view_live(schedule, d, st.live_tmem_cols)?;
            if (ax as usize) >= schedule.views[src_idx].rank() {
                Err(VerifyFailure::ReduceAxisOutOfRange(s))
            } else {
                Ok(())
            }
        }
        ScheduleOp::ScanStep {
            state,
            input,
            output,
            ..
        } => {
            let s = *state;
            let inp = *input;
            let out = *output;
            check_view_live(schedule, s, st.live_tmem_cols)?;
            check_view_live(schedule, inp, st.live_tmem_cols)?;
            check_view_live(schedule, out, st.live_tmem_cols)?;
            Ok(())
        }
        ScheduleOp::Elementwise {
            inputs,
            output,
            accurate_subnormal_lift,
            fast_flush_approx,
            ..
        } => verify_op_elementwise(
            schedule,
            st,
            inputs,
            *output,
            *accurate_subnormal_lift,
            *fast_flush_approx,
        ),
        ScheduleOp::RematBarrier { buffer, .. } => {
            let buf = *buffer;
            if find_view_index(schedule, buf).is_none() {
                Err(VerifyFailure::UnknownBuffer(buf))
            } else {
                st.remat_barriers_seen += 1;
                Ok(())
            }
        }
    }
}

fn verify_exit_ring(
    ring_id: u32,
    fb_id: u32,
    eb_id: u32,
    eb_expected: u32,
    rs: &RingState,
) -> Result<(), VerifyFailure> {
    let mut err: Option<VerifyFailure> = None;
    let mut sc = 0usize;
    while err.is_none() && sc < rs.slot_owner.len() {
        if rs.slot_owner[sc] != 0 {
            err = Some(VerifyFailure::RingSlotUnreleasedAtExit(ring_id));
        } else if rs.slot_full_arrivals[sc] != 0
            || rs.slot_full_expected_tx[sc] != 0
            || rs.slot_tx_bytes[sc] != 0
            || rs.slot_full_waited[sc]
        {
            err = Some(VerifyFailure::RingPhaseInvalid(fb_id));
        } else if rs.slot_empty_arrivals[sc] != 0 && rs.slot_empty_arrivals[sc] != eb_expected {
            err = Some(VerifyFailure::RingPhaseInvalid(eb_id));
        }
        sc += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn verify_exit_barriers(
    schedule: &KernelSchedule,
    st: &VerifyWalkState,
) -> Result<(), VerifyFailure> {
    let mut err: Option<VerifyFailure> = None;
    let mut bi = 0usize;
    while err.is_none() && bi < st.barrier_arrivals.len() {
        if st.barrier_arrivals[bi] != 0
            || st.barrier_expected_tx[bi] != 0
            || st.barrier_credited_tx[bi] != 0
        {
            err = Some(VerifyFailure::RingPhaseInvalid(schedule.barriers[bi].id));
        }
        bi += 1;
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn verify_exit_state(schedule: &KernelSchedule, st: &VerifyWalkState) -> Result<(), VerifyFailure> {
    if st.masked_depth != 0 {
        return Err(VerifyFailure::UnbalancedMaskedRegion);
    }
    if st.loop_depth != 0 {
        return Err(VerifyFailure::UnbalancedLoop);
    }
    verify_exit_barriers(schedule, st)?;
    let mut err: Option<VerifyFailure> = None;
    let mut rcheck = 0usize;
    while err.is_none() && rcheck < st.ring_states.len() {
        let eb_id = schedule.rings[rcheck].empty_barrier;
        let eb_expected = match find_barrier_index(schedule, eb_id) {
            Some(ebi) => schedule.barriers[ebi].expected_arrivals,
            None => 0,
        };
        if let Err(e) = verify_exit_ring(
            schedule.rings[rcheck].id,
            schedule.rings[rcheck].full_barrier,
            eb_id,
            eb_expected,
            &st.ring_states[rcheck],
        ) {
            err = Some(e);
        }
        rcheck += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    let mut tcheck = 0usize;
    while err.is_none() && tcheck < st.tmem_allocs.len() {
        if st.tmem_allocs[tcheck].active {
            err = Some(VerifyFailure::TmemLeakedAtExit(st.tmem_allocs[tcheck].alloc_id));
        }
        tcheck += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    if schedule.requires_gradient_barrier && st.remat_barriers_seen == 0 {
        return Err(VerifyFailure::MissingGradientRematBarrier);
    }
    Ok(())
}

const fn is_grid_misaligned(grid: [u32; 3], cluster: [u32; 3]) -> bool {
    !grid[0].is_multiple_of(cluster[0])
        || !grid[1].is_multiple_of(cluster[1])
        || !grid[2].is_multiple_of(cluster[2])
}

fn verify_geometry(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
) -> Result<(u32, u32, u64), VerifyFailure> {
    if schedule.grid[0] == 0
        || schedule.grid[1] == 0
        || schedule.grid[2] == 0
        || schedule.block[0] == 0
        || schedule.block[1] == 0
        || schedule.block[2] == 0
    {
        return Err(VerifyFailure::InvalidGeometry);
    }
    let Some(threads_xy) = schedule.block[0].checked_mul(schedule.block[1]) else {
        return Err(VerifyFailure::InvalidGeometry);
    };
    let Some(threads) = threads_xy.checked_mul(schedule.block[2]) else {
        return Err(VerifyFailure::InvalidGeometry);
    };
    if threads > caps.max_threads_per_block {
        return Err(VerifyFailure::ThreadsExceedTarget);
    }
    if schedule.cluster[0] == 0 || schedule.cluster[1] == 0 || schedule.cluster[2] == 0 {
        return Err(VerifyFailure::InvalidGeometry);
    }
    let Some(cluster_xy) = schedule.cluster[0].checked_mul(schedule.cluster[1]) else {
        return Err(VerifyFailure::InvalidGeometry);
    };
    let Some(cluster_ctas) = cluster_xy.checked_mul(schedule.cluster[2]) else {
        return Err(VerifyFailure::InvalidGeometry);
    };
    if cluster_ctas > caps.max_cluster_ctas {
        Err(VerifyFailure::ClusterExceedsTarget)
    } else if is_grid_misaligned(schedule.grid, schedule.cluster)
        || (schedule.cta_group != 1 && schedule.cta_group != 2)
    {
        Err(VerifyFailure::InvalidGeometry)
    } else if schedule.cta_group == 2
        && (!caps.supports_cta_group_2
            || crate::protocol::is_invalid_cta_group_2_cluster(cluster_ctas))
    {
        Err(VerifyFailure::CtaGroup2Unsupported)
    } else {
        match schedule.checked_total_smem_bytes() {
            Some(smem_bytes) if smem_bytes <= caps.max_smem_bytes => {
                Ok((threads, cluster_ctas, smem_bytes))
            }
            _ => Err(VerifyFailure::SmemExceedsTarget),
        }
    }
}

/// Certifies `schedule` against `caps` across ALL 6 static invariants in pure safe sequential Rust.
pub fn verify_schedule(
    schedule: &KernelSchedule,
    caps: TargetCapabilities,
) -> Result<VerifiedReport, VerifyFailure> {
    let (threads, cluster_ctas, smem_bytes) = verify_geometry(schedule, caps)?;

    verify_roles(schedule, caps, threads)?;
    let (num_outputs, num_operands) = verify_views(schedule)?;
    verify_barriers(schedule)?;
    let ring_states = init_rings(schedule, caps)?;

    let mut total_ring_slots: usize = 0;
    let mut rs_count_i = 0usize;
    while rs_count_i < ring_states.len() {
        total_ring_slots =
            total_ring_slots.saturating_add(ring_states[rs_count_i].slot_filled.len());
        rs_count_i += 1;
    }

    let mut st = VerifyWalkState {
        barrier_inited: vec![false; schedule.barriers.len()],
        barrier_arrivals: vec![0u32; schedule.barriers.len()],
        barrier_expected_tx: vec![0u64; schedule.barriers.len()],
        barrier_credited_tx: vec![0u64; schedule.barriers.len()],
        barrier_phase: vec![0u8; schedule.barriers.len()],
        ring_states,
        total_ring_slots,
        masked_depth: 0,
        loop_depth: 0,
        scope_stack: Vec::new(),
        loop_trip_stack: Vec::new(),
        loop_filled_stack: Vec::new(),
        smem_generic_dirty: false,
        tmem_allocs: Vec::new(),
        live_tmem_cols: 0,
        peak_tmem_cols: 0,
        remat_barriers_seen: 0,
    };

    let mut err: Option<VerifyFailure> = None;
    let mut oi = 0usize;
    while err.is_none() && oi < schedule.ops.len() {
        if let Err(e) = verify_one_op(schedule, caps, cluster_ctas, oi, &mut st) {
            err = Some(e);
        }
        oi += 1;
    }
    if let Some(e) = err {
        return Err(e);
    }
    verify_exit_state(schedule, &st)?;

    Ok(VerifiedReport {
        smem_bytes,
        peak_tmem_columns: st.peak_tmem_cols,
        num_outputs,
        num_operands,
        remat_barriers_seen: st.remat_barriers_seen,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::*;

    fn b200_caps() -> TargetCapabilities {
        TargetCapabilities {
            max_smem_bytes: 227 * 1024,
            max_tmem_columns: 512,
            max_cluster_ctas: 8,
            max_threads_per_block: 1024,
            max_regs_per_thread: 255,
            max_sm_registers: 65_536,
            register_step: 8,
            supports_tma: true,
            supports_cta_group_2: true,
        }
    }

    fn base_gemm_schedule() -> KernelSchedule {
        KernelSchedule {
            name: "test_gemm".into(),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [8, 8, 1],
            block: [256, 1, 1],
            cluster: [2, 1, 1],
            cta_group: 2,
            roles: vec![
                RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
                RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
            ],
            views: vec![
                TensorView {
                    id: 0,
                    dtype: ScalarDType::Bf16,
                    shape: vec![128, 64],
                    dim_names: vec!["M".into(), "K".into()],
                    major_to_minor: vec![0, 1],
                    space: MemorySpace::Gmem,
                    swizzle: SwizzleMode::Bytes128,
                    is_output: false,
                    aliased_input: None,
                },
                TensorView {
                    id: 1,
                    dtype: ScalarDType::Bf16,
                    shape: vec![64, 128],
                    dim_names: vec!["K".into(), "N".into()],
                    major_to_minor: vec![0, 1],
                    space: MemorySpace::Gmem,
                    swizzle: SwizzleMode::Bytes128,
                    is_output: false,
                    aliased_input: None,
                },
                TensorView {
                    id: 2,
                    dtype: ScalarDType::Bf16,
                    shape: vec![128, 128],
                    dim_names: vec!["M".into(), "N".into()],
                    major_to_minor: vec![0, 1],
                    space: MemorySpace::Gmem,
                    swizzle: SwizzleMode::None,
                    is_output: true,
                    aliased_input: None,
                },
            ],
            barriers: vec![
                BarrierSpec { id: 0, scope: Scope::Cluster, expected_arrivals: 1, track_tx_bytes: true },
                BarrierSpec { id: 1, scope: Scope::Cluster, expected_arrivals: 2, track_tx_bytes: false },
            ],
            rings: vec![RingSpec {
                id: 0,
                space: MemorySpace::Smem,
                stages: 2,
                bytes_per_stage: 32 * 1024,
                full_barrier: 0,
                empty_barrier: 1,
                producer_role: 0,
                consumer_role: 1,
            }],
            ops: vec![
                ScheduleOp::BarrierInit { barrier: 0, role: 0 },
                ScheduleOp::BarrierInit { barrier: 1, role: 0 },
                ScheduleOp::TmemAlloc { alloc_id: 0, columns: 256, cta_group: 2, role: 1 },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierArrive {
                    barrier: 0,
                    role: 0,
                    scope: Scope::Cluster,
                    slot: 0,
                    tx_bytes: 16384,
                    masked_drain: false,
                },
                ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 16384, role: 0, multicast_mask: 0x3 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
                ScheduleOp::BarrierWait {
                    barrier: 0,
                    role: 1,
                    scope: Scope::Cluster,
                    slot: 0,
                    phase: 0,
                },
                ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 },
                ScheduleOp::Product { lhs: 0, rhs: 1, acc: 2, m: 128, n: 128, k: 64, cta_group: 2, role: 1 },
                ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
                ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: 1 },
                ScheduleOp::TmemDealloc { alloc_id: 0, columns: 256, cta_group: 2, role: 1 },
            ],
            requires_gradient_barrier: false,
        }
    }

    #[test]
    fn valid_2cta_blackwell_schedule_verifies_and_derives_dims() {
        let sched = base_gemm_schedule();
        let rep = verify_schedule(&sched, b200_caps()).unwrap();
        assert_eq!(rep.peak_tmem_columns, 256);
        assert_eq!(rep.num_operands, 2);
        assert_eq!(rep.num_outputs, 1);
        let dims = sched.derive_dims();
        assert_eq!(dims.operand_dims, vec![vec!["M", "K"], vec!["K", "N"]]);
        assert_eq!(dims.output_dims, vec![vec!["M", "N"]]);
    }

    #[test]
    fn verifier_catches_all_six_hazard_classes() {
        // 1. Missing 2-CTA peer release before TMEM dealloc
        let mut s1 = base_gemm_schedule();
        s1.ops.retain(|op| !matches!(op, ScheduleOp::ClusterPeerRelease { .. }));
        assert_eq!(
            verify_schedule(&s1, b200_caps()),
            Err(VerifyFailure::Tmem2CtaMissingPeerRelease(0))
        );

        // 2. Collective barrier wait inside masked branch
        let mut s2 = base_gemm_schedule();
        s2.ops.insert(3, ScheduleOp::MaskedStart { role: 1 });
        s2.ops.insert(4, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cluster, slot: 0, phase: 0 });
        s2.ops.insert(5, ScheduleOp::MaskedEnd { role: 1 });
        assert_eq!(
            verify_schedule(&s2, b200_caps()),
            Err(VerifyFailure::CollectiveWaitInsideMaskedRegion(0))
        );

        // 3. Generic SMEM store followed by AsyncCopy/MMA without ProxyFence
        let mut s3 = base_gemm_schedule();
        s3.views.push(TensorView {
            id: 99,
            dtype: ScalarDType::Bf16,
            shape: vec![64, 64],
            dim_names: vec!["M".into(), "K".into()],
            major_to_minor: vec![0, 1],
            space: MemorySpace::Smem,
            swizzle: SwizzleMode::Bytes128,
            is_output: false,
            aliased_input: None,
        });
        s3.ops.insert(3, ScheduleOp::GenericStore { dst: 99, space: MemorySpace::Smem, role: 0 });
        assert_eq!(
            verify_schedule(&s3, b200_caps()),
            Err(VerifyFailure::MissingAsyncProxyFence)
        );
        // 3b. GenericStore with mismatched view space is rejected (cannot hide SMEM write as GMEM)
        let mut s3b = s3.clone();
        s3b.ops[3] = ScheduleOp::GenericStore { dst: 99, space: MemorySpace::Gmem, role: 0 };
        assert_eq!(
            verify_schedule(&s3b, b200_caps()),
            Err(VerifyFailure::InvalidViewLayout(99))
        );

        // 4. Missing remat/gradient barrier on backward schedule
        let mut s4 = base_gemm_schedule();
        s4.variant = LaunchVariant::Backward;
        s4.requires_gradient_barrier = true;
        assert_eq!(
            verify_schedule(&s4, b200_caps()),
            Err(VerifyFailure::MissingGradientRematBarrier)
        );

        // 5. Default mode polluted by accurate-only subnormal lift
        let mut s5 = base_gemm_schedule();
        s5.ops.insert(
            3,
            ScheduleOp::Elementwise {
                inputs: vec![0],
                output: 2,
                role: 1,
                accurate_subnormal_lift: true,
                fast_flush_approx: false,
            },
        );
        assert_eq!(
            verify_schedule(&s5, b200_caps()),
            Err(VerifyFailure::FastDefaultHasAccurateSubnormalLift)
        );

        // 6. Accurate mode routed through fast-flushing approximation
        let mut s6 = base_gemm_schedule();
        s6.precision = PrecisionMode::Accurate;
        s6.ops.insert(
            3,
            ScheduleOp::Elementwise {
                inputs: vec![0],
                output: 2,
                role: 1,
                accurate_subnormal_lift: false,
                fast_flush_approx: true,
            },
        );
        assert_eq!(
            verify_schedule(&s6, b200_caps()),
            Err(VerifyFailure::AccurateHasFastFlushApprox)
        );

        // 7. Zero cluster dimensions rejected explicitly (zero silent coercion to [1,1,1])
        let mut s7 = base_gemm_schedule();
        s7.cluster = [0, 0, 0];
        assert_eq!(
            verify_schedule(&s7, b200_caps()),
            Err(VerifyFailure::InvalidGeometry)
        );

        // 8. AsyncCopy into a ring slot before producer RingAcquire is rejected
        let mut s8 = base_gemm_schedule();
        s8.ops.insert(
            3,
            ScheduleOp::AsyncCopy {
                src: 0,
                dst: 1,
                ring: Some(0),
                slot: 0,
                bytes: 16384,
                role: 0,
                multicast_mask: 0x3,
            },
        );
        assert_eq!(
            verify_schedule(&s8, b200_caps()),
            Err(VerifyFailure::RingCopyWithoutProducerAcquire(0))
        );

        // 9. Reduce with out-of-range axis rejected
        let mut s9 = base_gemm_schedule();
        s9.ops.insert(3, ScheduleOp::Reduce { src: 0, dst: 2, axis: 2, role: 1 });
        assert_eq!(
            verify_schedule(&s9, b200_caps()),
            Err(VerifyFailure::ReduceAxisOutOfRange(0))
        );

        // 10. Product reading TMEM buffer without live TmemAlloc rejected
        let mut s10 = base_gemm_schedule();
        s10.views.push(TensorView {
            id: 3,
            dtype: ScalarDType::F32,
            shape: vec![128, 128],
            dim_names: vec!["M".into(), "N".into()],
            major_to_minor: vec![0, 1],
            space: MemorySpace::Tmem,
            swizzle: SwizzleMode::None,
            is_output: false,
            aliased_input: None,
        });
        s10.ops.retain(|op| {
            !matches!(
                op,
                ScheduleOp::TmemAlloc { .. }
                    | ScheduleOp::ClusterPeerRelease { .. }
                    | ScheduleOp::TmemDealloc { .. }
            )
        });
        for op in &mut s10.ops {
            if let ScheduleOp::Product { acc, .. } = op {
                *acc = 3;
            }
        }
        assert_eq!(
            verify_schedule(&s10, b200_caps()),
            Err(VerifyFailure::TmemUsedWithoutAlloc(3))
        );

        // 11. Aliased output with mismatched byte size rejected
        let mut s11 = base_gemm_schedule();
        s11.views[2].aliased_input = Some(0);
        assert_eq!(
            verify_schedule(&s11, b200_caps()),
            Err(VerifyFailure::InvalidAliasedInput(2))
        );

        // 12. Warp-specialized roles exceeding 64K CTA register file rejected
        let mut s12 = base_gemm_schedule();
        s12.block = [512, 1, 1];
        s12.roles[0].threads = 256;
        s12.roles[0].reg_target = Some(160);
        s12.roles[1].threads = 256;
        s12.roles[1].reg_target = Some(160);
        assert_eq!(
            verify_schedule(&s12, b200_caps()),
            Err(VerifyFailure::RegisterBudgetExceeded)
        );

        // 13. Loop-carried GenericStore(Smem) without ProxyFence before LoopEnd rejected
        let mut s13 = base_gemm_schedule();
        s13.views.push(TensorView {
            id: 99,
            dtype: ScalarDType::Bf16,
            shape: vec![64, 64],
            dim_names: vec!["M".into(), "K".into()],
            major_to_minor: vec![0, 1],
            space: MemorySpace::Smem,
            swizzle: SwizzleMode::Bytes128,
            is_output: false,
            aliased_input: None,
        });
        s13.ops.insert(3, ScheduleOp::LoopStart { trip_count_hint: 4, role: 0 });
        s13.ops.insert(11, ScheduleOp::GenericStore { dst: 99, space: MemorySpace::Smem, role: 0 });
        s13.ops.insert(12, ScheduleOp::LoopEnd { role: 0 });
        assert_eq!(
            verify_schedule(&s13, b200_caps()),
            Err(VerifyFailure::MissingAsyncProxyFence)
        );

        // 14. Loop-carried TmemAlloc leaked across LoopEnd rejected
        let mut s14 = base_gemm_schedule();
        s14.ops.insert(2, ScheduleOp::LoopStart { trip_count_hint: 4, role: 1 });
        s14.ops.insert(4, ScheduleOp::LoopEnd { role: 1 });
        assert_eq!(
            verify_schedule(&s14, b200_caps()),
            Err(VerifyFailure::TmemLeakedAtExit(0))
        );

        // 15. Multi-trip loop filling a ring slot without consuming it before LoopEnd rejected
        let mut s15 = base_gemm_schedule();
        s15.ops.insert(3, ScheduleOp::LoopStart { trip_count_hint: 4, role: 0 });
        s15.ops.insert(9, ScheduleOp::LoopEnd { role: 0 });
        assert_eq!(
            verify_schedule(&s15, b200_caps()),
            Err(VerifyFailure::RingSlotOverwrittenBeforeConsume(0))
        );

        // 16. Zero expected_arrivals barrier and duplicate BarrierInit rejected
        let mut s16 = base_gemm_schedule();
        s16.barriers[0].expected_arrivals = 0;
        assert_eq!(
            verify_schedule(&s16, b200_caps()),
            Err(VerifyFailure::InvalidBarrierConfig(0))
        );
        let mut s17 = base_gemm_schedule();
        s17.ops.insert(1, ScheduleOp::BarrierInit { barrier: 0, role: 0 });
        assert_eq!(
            verify_schedule(&s17, b200_caps()),
            Err(VerifyFailure::DuplicateBarrierInit(0))
        );
        let mut s18 = base_gemm_schedule();
        for op in &mut s18.ops {
            if let ScheduleOp::AsyncCopy { multicast_mask, .. } = op {
                *multicast_mask = 0x7; // 3 bits set for 2-CTA cluster
            }
        }
        assert_eq!(
            verify_schedule(&s18, b200_caps()),
            Err(VerifyFailure::InvalidGeometry)
        );
        // 19. ProxyFence inside a masked region cannot clear a CTA-wide SMEM dirty state
        let mut s19 = s3.clone();
        s19.ops.insert(4, ScheduleOp::MaskedStart { role: 0 });
        s19.ops.insert(
            5,
            ScheduleOp::ProxyFence {
                space: MemorySpace::Smem,
                scope: Scope::Cta,
                role: 0,
            },
        );
        s19.ops.insert(6, ScheduleOp::MaskedEnd { role: 0 });
        assert_eq!(
            verify_schedule(&s19, b200_caps()),
            Err(VerifyFailure::CollectiveOpInsideMaskedRegion)
        );
    }

    #[test]
    fn verifier_rejects_unarrived_wait_wrong_scope_and_copy_overflow() {
        // 1. BarrierWait immediately after BarrierInit with phase 0 and 0 arrivals must fail.
        let mut s_wait = base_gemm_schedule();
        s_wait.ops.insert(
            2,
            ScheduleOp::BarrierWait {
                barrier: 0,
                role: 1,
                scope: Scope::Cluster,
                slot: 0,
                phase: 0,
            },
        );
        assert_eq!(
            verify_schedule(&s_wait, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(0))
        );

        // 2. Changing ClusterPeerRelease scope to Warp must fail.
        let mut s_peer = base_gemm_schedule();
        for op in &mut s_peer.ops {
            if let ScheduleOp::ClusterPeerRelease { scope, .. } = op {
                *scope = Scope::Warp;
            }
        }
        assert_eq!(
            verify_schedule(&s_peer, b200_caps()),
            Err(VerifyFailure::InvalidBarrierConfig(0))
        );

        // 3. AsyncCopy exceeding ring bytes_per_stage (65536 > 32768) must fail.
        let mut s_copy = base_gemm_schedule();
        for op in &mut s_copy.ops {
            if let ScheduleOp::AsyncCopy { bytes, .. } = op {
                *bytes = 65536;
            }
        }
        assert_eq!(
            verify_schedule(&s_copy, b200_caps()),
            Err(VerifyFailure::RingSlotOutOfRange(0))
        );

        // 4. BarrierArrive tx_bytes exceeding AsyncCopy credited bytes (32768 > 16384) must fail.
        let mut s_under = base_gemm_schedule();
        for op in &mut s_under.ops {
            if let ScheduleOp::BarrierArrive { tx_bytes, .. } = op {
                *tx_bytes = 32768;
            }
        }
        assert_eq!(
            verify_schedule(&s_under, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(0))
        );

        // 5. Excess AsyncCopy bytes over BarrierArrive tx_bytes (arrive 8192, copy 16384) must fail!
        let mut s_over = base_gemm_schedule();
        for op in &mut s_over.ops {
            if let ScheduleOp::BarrierArrive { tx_bytes, .. } = op {
                *tx_bytes = 8192;
            }
        }
        assert_eq!(
            verify_schedule(&s_over, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(0))
        );

        // 6. Multiple arrivals for a 1-arrival phase must fail!
        let mut s_double_arr = base_gemm_schedule();
        s_double_arr.ops.insert(
            5,
            ScheduleOp::BarrierArrive {
                barrier: 0,
                role: 0,
                scope: Scope::Cluster,
                slot: 0,
                tx_bytes: 0,
                masked_drain: false,
            },
        );
        assert_eq!(
            verify_schedule(&s_double_arr, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(0))
        );

        // 7. Consuming a tile without BarrierArrive + BarrierWait must fail!
        let mut s_no_sync = base_gemm_schedule();
        s_no_sync.ops.retain(|op| {
            !matches!(
                op,
                ScheduleOp::BarrierArrive { .. } | ScheduleOp::BarrierWait { .. }
            )
        });
        assert_eq!(
            verify_schedule(&s_no_sync, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(0))
        );

        // 8. Per-slot isolation: slot 0 expects 16384 B (copies 8192 B), slot 1 copies 8192 B ->
        // slot 0 cannot credit slot 1's bytes to satisfy its 16384 B expectation!
        let mut s_crosstalk = base_gemm_schedule();
        s_crosstalk.ops = vec![
            ScheduleOp::BarrierInit { barrier: 0, role: 0 },
            ScheduleOp::BarrierInit { barrier: 1, role: 0 },
            ScheduleOp::TmemAlloc { alloc_id: 0, columns: 256, cta_group: 2, role: 1 },
            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 },
            ScheduleOp::BarrierArrive {
                barrier: 0,
                role: 0,
                scope: Scope::Cluster,
                slot: 0,
                tx_bytes: 16384,
                masked_drain: false,
            },
            ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 8192, role: 0, multicast_mask: 0x3 },
            ScheduleOp::RingAcquire { ring: 0, slot: 1, phase: 0, for_producer: true, role: 0 },
            ScheduleOp::BarrierArrive {
                barrier: 0,
                role: 0,
                scope: Scope::Cluster,
                slot: 1,
                tx_bytes: 8192,
                masked_drain: false,
            },
            ScheduleOp::AsyncCopy { src: 0, dst: 1, ring: Some(0), slot: 1, bytes: 8192, role: 0, multicast_mask: 0x3 },
            ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cluster, slot: 0, phase: 0 },
            ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: 1 },
            ScheduleOp::TmemDealloc { alloc_id: 0, columns: 256, cta_group: 2, role: 1 },
        ];
        assert_eq!(
            verify_schedule(&s_crosstalk, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(0))
        );

        // 9. Exact per-slot tx_bytes + declared scope + arrival + wait passes cleanly.
        assert!(verify_schedule(&base_gemm_schedule(), b200_caps()).is_ok());

        // 10. Wrong barrier wait role (producer 0 waiting on full barrier instead of consumer 1) fails!
        let mut s_wrong_wait_role = base_gemm_schedule();
        for op in &mut s_wrong_wait_role.ops {
            if let ScheduleOp::BarrierWait { barrier: 0, role, .. } = op {
                *role = 0;
            }
        }
        assert_eq!(
            verify_schedule(&s_wrong_wait_role, b200_caps()),
            Err(VerifyFailure::RoleMismatch(0))
        );

        // 11. Reusing slot 0 at phase 1 with distinct producer/consumer roles and ZERO empty
        // barrier arrive/wait must fail (initial empty != retired generation)!
        let mut s_reuse_no_empty = base_gemm_schedule();
        let tail_start = s_reuse_no_empty.ops.len() - 2;
        let gen1 = vec![
            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: true, role: 0 },
            ScheduleOp::BarrierArrive {
                barrier: 0, role: 0, scope: Scope::Cluster, slot: 0, tx_bytes: 16384, masked_drain: false,
            },
            ScheduleOp::AsyncCopy {
                src: 0, dst: 1, ring: Some(0), slot: 0, bytes: 16384, role: 0, multicast_mask: 0x3,
            },
            ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 },
            ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cluster, slot: 0, phase: 1 },
            ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 1, for_producer: false, role: 1 },
            ScheduleOp::Product { lhs: 0, rhs: 1, acc: 2, m: 128, n: 128, k: 64, cta_group: 2, role: 1 },
            ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 },
        ];
        s_reuse_no_empty.ops.splice(tail_start..tail_start, gen1.clone());
        assert_eq!(
            verify_schedule(&s_reuse_no_empty, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(1))
        );

        // 12. Same slot-0 reuse WITH consumer empty-barrier arrivals + producer empty-barrier wait succeeds!
        let mut s_reuse_ok = base_gemm_schedule();
        let handoff = vec![
            ScheduleOp::BarrierArrive {
                barrier: 1, role: 1, scope: Scope::Cluster, slot: 0, tx_bytes: 0, masked_drain: false,
            },
            ScheduleOp::BarrierArrive {
                barrier: 1, role: 1, scope: Scope::Cluster, slot: 0, tx_bytes: 0, masked_drain: false,
            },
            ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cluster, slot: 0, phase: 0 },
        ];
        let mut handoff_and_gen1 = handoff.clone();
        handoff_and_gen1.extend(gen1.clone());
        s_reuse_ok.ops.splice(tail_start..tail_start, handoff_and_gen1);
        assert!(verify_schedule(&s_reuse_ok, b200_caps()).is_ok());

        // 13. Moving the empty handoff immediately after the first producer RingAcquire (while
        // producer still owns slot 0 and no consumer has read/retired it) MUST fail!
        let mut s_premature_owner = base_gemm_schedule();
        let first_prod_acq = s_premature_owner
            .ops
            .iter()
            .position(|op| matches!(op, ScheduleOp::RingAcquire { for_producer: true, .. }))
            .expect("first producer acquire");
        s_premature_owner.ops.splice(tail_start..tail_start, gen1.clone());
        s_premature_owner
            .ops
            .splice(first_prod_acq + 1..first_prod_acq + 1, handoff.clone());
        assert_eq!(
            verify_schedule(&s_premature_owner, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(1))
        );

        // 14. Moving the empty handoff immediately after producer RingRelease (while slot 0 is
        // still filled and unconsumed) MUST also fail!
        let mut s_premature_filled = base_gemm_schedule();
        let first_prod_rel = s_premature_filled
            .ops
            .iter()
            .position(|op| matches!(op, ScheduleOp::RingRelease { for_producer: true, .. }))
            .expect("first producer release");
        s_premature_filled.ops.splice(tail_start..tail_start, gen1);
        s_premature_filled
            .ops
            .splice(first_prod_rel + 1..first_prod_rel + 1, handoff);
        assert_eq!(
            verify_schedule(&s_premature_filled, b200_caps()),
            Err(VerifyFailure::RingPhaseInvalid(1))
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::ir::{KernelFamily, LaunchVariant, RoleKind, RoleSpec, ScalarDType, SwizzleMode};

    #[kani::proof]
    #[kani::unwind(8)]
    fn verify_schedule_precision_and_tmem_soundness() {
        let caps = TargetCapabilities {
            max_smem_bytes: 227 * 1024,
            max_tmem_columns: 512,
            max_cluster_ctas: 8,
            max_threads_per_block: 1024,
            max_regs_per_thread: 255,
            max_sm_registers: 65_536,
            register_step: 8,
            supports_tma: true,
            supports_cta_group_2: true,
        };
        let is_accurate: bool = kani::any();
        let subnormal_lift: bool = kani::any();
        let fast_flush: bool = kani::any();
        let cols: u32 = kani::any();
        let include_peer_release: bool = kani::any();
        let cluster_x: u32 = kani::any();
        kani::assume(cluster_x >= 1 && cluster_x <= 16);

        let mut ops = vec![
            ScheduleOp::TmemAlloc {
                alloc_id: 0,
                columns: cols,
                cta_group: 2,
                role: 0,
            },
            ScheduleOp::Elementwise {
                inputs: vec![],
                output: 0,
                role: 0,
                accurate_subnormal_lift: subnormal_lift,
                fast_flush_approx: fast_flush,
            },
        ];
        if include_peer_release {
            ops.push(ScheduleOp::ClusterPeerRelease {
                alloc_id: 0,
                scope: Scope::Cluster,
                role: 0,
            });
        }
        ops.push(ScheduleOp::TmemDealloc {
            alloc_id: 0,
            columns: cols,
            cta_group: 2,
            role: 0,
        });

        let sched = KernelSchedule {
            name: String::from("kani_gemm"),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: if is_accurate {
                PrecisionMode::Accurate
            } else {
                PrecisionMode::FastDefault
            },
            grid: [cluster_x, 1, 1],
            block: [128, 1, 1],
            cluster: [cluster_x, 1, 1],
            cta_group: 2,
            roles: vec![RoleSpec {
                id: 0,
                kind: RoleKind::Consumer,
                threads: 128,
                reg_target: None,
            }],
            views: vec![
                TensorView {
                    id: 0,
                    dtype: ScalarDType::Bf16,
                    shape: vec![64, 64],
                    dim_names: vec![String::from("M"), String::from("N")],
                    major_to_minor: vec![0, 1],
                    space: MemorySpace::Gmem,
                    swizzle: SwizzleMode::None,
                    is_output: true,
                    aliased_input: None,
                },
                TensorView {
                    id: 1,
                    dtype: ScalarDType::Bf16,
                    shape: vec![32, 32],
                    dim_names: vec![String::from("M"), String::from("N")],
                    major_to_minor: vec![0, 1],
                    space: MemorySpace::Smem,
                    swizzle: SwizzleMode::None,
                    is_output: false,
                    aliased_input: None,
                },
            ],
            barriers: vec![],
            rings: vec![],
            ops,
            requires_gradient_barrier: false,
        };

        let res = verify_schedule(&sched, caps);
        if let Ok(rep) = res {
            assert!(include_peer_release);
            assert!(cols >= 32 && cols <= 512 && cols.is_power_of_two());
            assert!(cluster_x >= 2 && cluster_x <= 8 && cluster_x % 2 == 0);
            assert_eq!(rep.peak_tmem_columns, cols);
            if !is_accurate {
                assert!(!subnormal_lift);
            } else {
                assert!(!fast_flush);
            }
        } else if include_peer_release
            && cols == 64
            && cluster_x == 2
            && !is_accurate
            && !subnormal_lift
        {
            panic!("valid 2-CTA schedule must be accepted (non-vacuity witness)");
        }
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_ring_fill_order_and_proxy_fence_soundness() {
        use crate::ir::{BarrierSpec, RingSpec};
        let caps = TargetCapabilities {
            max_smem_bytes: 227 * 1024,
            max_tmem_columns: 512,
            max_cluster_ctas: 8,
            max_threads_per_block: 1024,
            max_regs_per_thread: 255,
            max_sm_registers: 65_536,
            register_step: 8,
            supports_tma: true,
            supports_cta_group_2: true,
        };
        let first_producer: bool = kani::any();
        let insert_generic_store: bool = kani::any();
        let insert_proxy_fence: bool = kani::any();

        let mut ops = vec![
            ScheduleOp::BarrierInit { barrier: 0, role: 0 },
            ScheduleOp::BarrierInit { barrier: 1, role: 0 },
            ScheduleOp::RingAcquire {
                ring: 0,
                slot: 0,
                phase: 0,
                for_producer: first_producer,
                role: 0,
            },
        ];
        if insert_generic_store {
            ops.push(ScheduleOp::GenericStore {
                dst: 1,
                space: MemorySpace::Smem,
                role: 0,
            });
        }
        if insert_proxy_fence {
            ops.push(ScheduleOp::ProxyFence {
                space: MemorySpace::Smem,
                scope: Scope::Cta,
                role: 0,
            });
        }
        ops.push(ScheduleOp::AsyncCopy {
            src: 0,
            dst: 0,
            ring: Some(0),
            slot: 0,
            bytes: 1024,
            role: 0,
            multicast_mask: 0,
        });
        ops.push(ScheduleOp::RingRelease {
            ring: 0,
            slot: 0,
            for_producer: first_producer,
            role: 0,
        });

        let sched = KernelSchedule {
            name: String::from("kani_ring"),
            family: KernelFamily::Gemm,
            variant: LaunchVariant::Main,
            precision: PrecisionMode::FastDefault,
            grid: [1, 1, 1],
            block: [128, 1, 1],
            cluster: [1, 1, 1],
            cta_group: 1,
            roles: vec![RoleSpec {
                id: 0,
                kind: RoleKind::Uniform,
                threads: 128,
                reg_target: None,
            }],
            views: vec![
                TensorView {
                    id: 0,
                    dtype: ScalarDType::Bf16,
                    shape: vec![64, 64],
                    dim_names: vec![String::from("M"), String::from("N")],
                    major_to_minor: vec![0, 1],
                    space: MemorySpace::Gmem,
                    swizzle: SwizzleMode::None,
                    is_output: true,
                    aliased_input: None,
                },
                TensorView {
                    id: 1,
                    dtype: ScalarDType::Bf16,
                    shape: vec![32, 32],
                    dim_names: vec![String::from("M"), String::from("N")],
                    major_to_minor: vec![0, 1],
                    space: MemorySpace::Smem,
                    swizzle: SwizzleMode::None,
                    is_output: false,
                    aliased_input: None,
                },
            ],
            barriers: vec![
                BarrierSpec {
                    id: 0,
                    scope: Scope::Cta,
                    expected_arrivals: 1,
                    track_tx_bytes: true,
                },
                BarrierSpec {
                    id: 1,
                    scope: Scope::Cta,
                    expected_arrivals: 1,
                    track_tx_bytes: false,
                },
            ],
            rings: vec![RingSpec {
                id: 0,
                space: MemorySpace::Smem,
                stages: 2,
                bytes_per_stage: 4096,
                full_barrier: 0,
                empty_barrier: 1,
                producer_role: 0,
                consumer_role: 0,
            }],
            ops,
            requires_gradient_barrier: false,
        };

        let res = verify_schedule(&sched, caps);
        if res.is_ok() {
            assert!(first_producer);
            if insert_generic_store {
                assert!(insert_proxy_fence);
            }
        } else if first_producer && (!insert_generic_store || insert_proxy_fence) {
            panic!("valid producer ring+fence schedule must be accepted (non-vacuity witness)");
        }
    }
}
