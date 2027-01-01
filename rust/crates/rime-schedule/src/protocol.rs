//! The GPU async ring protocol as a labeled transition system (LTS), with an exhaustive
//! interleaving model checker.
//!
//! This is the design Rime's producer/consumer rings follow: one ring of staged slots with its
//! tensor-memory lifecycle. Lean proves the design; it says nothing about chained rings or about any
//! emitted kernel. Emitted PTX is audited by execution in `rime-ptx::codegen::protocol`.
//!
//! Design & formal verification invariants (`ARCHITECTURE.md §7.3` Rule 4):
//! 1. **Aeneas-extractable pure safe sequential Rust** (`#![forbid(unsafe_code)]`, zero
//!    `HashMap`/`BTreeMap`/closures/`break` in the LTS core): `RingLtsState::initial`,
//!    `step_ring_lts`, `is_terminal`, `next_enabled_action`, and `verify_protocol_trace` extract
//!    directly via Charon + Aeneas into Lean 4 for unbounded proofs over arbitrary ring depth
//!    `S >= 1`, consumer count `C >= 1`, pipelined depth `0 <= F < S`, trip count `N : u64`,
//!    and arbitrary causal/sliding-window tile masks.
//! 2. **Logical epochs + hardware 1-bit phase parity**: tracks unbounded logical fill/drain epochs
//!    (`full_epoch`, `empty_epoch`) alongside hardware 1-bit `mbarrier` phase parity (`epoch & 1`).
//!    Hardware transitions wait ONLY on 1-bit parity; the LTS asserts logical epoch equality and
//!    disjoint slot ownership so any phase-wrap aliasing surfaces immediately as an error.
//! 3. **Separate physical synchronization mechanisms**: models arrival/byte credits
//!    (`tx_expected_bytes`, `tx_completed_bytes`, `empty_arrivals`), cluster multicast mask,
//!    warp convergence (`warp_converged`), async DMA completion (`AsyncCopyCredit`), wait-group
//!    retirement (`ConsumerWaitGroupRetire`), shared-memory proxy visibility (`GenericSmemWrite`,
//!    `ProxyFence` = `fence.proxy.async.shared::cta`), and 1/2-CTA TMEM lifecycle (`TmemAlloc`,
//!    `TmemRelinquishPermit`, `TmemPeerRelease`, `TmemDealloc`).

use std::collections::{BTreeSet, VecDeque};

/// Hardware 1-bit `mbarrier` phase parity bit derived from a logical epoch counter.
#[inline]
pub const fn hardware_phase_bit(epoch: u64) -> u8 {
    (epoch & 1) as u8
}

/// Validated configuration for one GPU async ring + optional TMEM protocol instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RingLtsConfig {
    /// Number of staged ring slots (`S >= 1`).
    pub stages: u32,
    /// Number of independent consumer roles/warpgroups (`C >= 1`).
    pub consumers: u32,
    /// Maximum pipelined slots a consumer may hold simultaneously before releasing (`0 <= F < S`).
    pub in_flight: u32,
    /// Total logical tiles walked by producer and every consumer (`N >= 0`, must stay `< u64::MAX`).
    pub total_tiles: u64,
    /// Expected async DMA transaction byte credit per unmasked tile (`0` for non-TMA `cp.async`).
    pub tx_bytes_per_tile: u64,
    /// Cluster CTA count (`>= 1`; `>= 2` and even for `cta_group == 2`).
    pub cluster_ctas: u32,
    /// Cluster TMA multicast bitmask (`0` for unicast; strictly `< (1 << cluster_ctas)` when non-zero).
    pub multicast_mask: u16,
    /// Tensor-core CTA group size (`1` or `2`).
    pub cta_group: u8,
    /// Whether this protocol manages a Blackwell TMEM allocation lifecycle.
    pub uses_tmem: bool,
    /// TMEM column allocation size (0 when `!uses_tmem`, power-of-two `>= 32` when `uses_tmem`).
    pub tmem_columns: u32,
}

/// Structured protocol safety or precondition violation returned by `step_ring_lts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolError {
    InvalidStages,
    InvalidConsumers,
    InvalidInFlight,
    InvalidTileCount,
    InvalidClusterConfig,
    InvalidCtaGroup,
    InvalidTmemConfig,
    TmemNotReady,
    TmemAlreadyAllocated,
    TmemAlreadyRelinquished,
    TmemColumnMismatch,
    TmemMissingPeerRelease,
    TmemAlreadyDeallocated,
    TmemRingNotDrained,
    ProxyFenceRequired,
    RedundantProxyFence,
    InvalidSlot(u32),
    InvalidConsumer(u32),
    WarpNotConverged(u32),
    ProducerBusy,
    ProducerIdle,
    ProducerFinished,
    AsyncBytesInvalid,
    OverwriteBeforeRetirement(u32),
    SlotDataRace(u32),
    ReadBeforeReady(u32),
    MissingProxyFence(u32),
    ConsumerWindowFull(u32),
    ConsumerFinished(u32),
    ConsumerNothingToRetire(u32),
    ConsumerReleaseBeforeRetire(u32),
    ConsumerReleaseNotEligible(u32),
    GenericWriteConflict(u32),
    NotTerminalAtEnd,
}

pub(crate) const fn is_invalid_multicast_mask(multicast_mask: u16, cluster_ctas: u32) -> bool {
    multicast_mask != 0
        && (cluster_ctas <= 1
            || (cluster_ctas < 32 && (multicast_mask as u32) >= (1u32 << cluster_ctas)))
}

pub(crate) const fn is_invalid_cta_group_2_cluster(cluster_ctas: u32) -> bool {
    cluster_ctas < 2 || !cluster_ctas.is_multiple_of(2)
}

pub(crate) const fn is_invalid_tmem_columns(columns: u32) -> bool {
    columns < 32 || (columns & (columns - 1)) != 0
}

const fn consumer_release_eligible(held: u64, in_flight: u32, acq: u64, total_tiles: u64) -> bool {
    held > in_flight as u64 || (acq == total_tiles && held > 0)
}

impl RingLtsConfig {
    /// Checks every structural and overflow invariant on `self`.
    pub const fn validate(&self) -> Result<(), ProtocolError> {
        let bad_mcast = is_invalid_multicast_mask(self.multicast_mask, self.cluster_ctas);
        let bad_cta2 = self.cta_group == 2 && is_invalid_cta_group_2_cluster(self.cluster_ctas);
        let bad_tmem_on = self.uses_tmem && is_invalid_tmem_columns(self.tmem_columns);
        if self.stages == 0 {
            Err(ProtocolError::InvalidStages)
        } else if self.consumers == 0 {
            Err(ProtocolError::InvalidConsumers)
        } else if self.in_flight >= self.stages {
            Err(ProtocolError::InvalidInFlight)
        } else if self.total_tiles == u64::MAX {
            Err(ProtocolError::InvalidTileCount)
        } else if self.cluster_ctas == 0 || bad_mcast {
            Err(ProtocolError::InvalidClusterConfig)
        } else if self.cta_group != 1 && self.cta_group != 2 {
            Err(ProtocolError::InvalidCtaGroup)
        } else if bad_cta2 {
            Err(ProtocolError::InvalidClusterConfig)
        } else if bad_tmem_on || (!self.uses_tmem && self.tmem_columns != 0) {
            Err(ProtocolError::InvalidTmemConfig)
        } else {
            Ok(())
        }
    }
}

/// Per-slot state combining unbounded logical epochs with hardware 1-bit barrier state,
/// async TMA transaction byte credits, and async-proxy visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SlotLtsState {
    /// Logical fill generation count; hardware 1-bit `full_phase == (full_epoch & 1)`.
    pub full_epoch: u64,
    /// Logical drain generation count; hardware 1-bit `empty_phase == (empty_epoch & 1)`.
    pub empty_epoch: u64,
    /// Expected async DMA transaction bytes for the current fill.
    pub tx_expected_bytes: u64,
    /// Completed async DMA transaction bytes credited so far.
    pub tx_completed_bytes: u64,
    /// Consumer arrival count accumulated toward the current `empty_barrier` flip (`0..consumers`).
    pub empty_arrivals: u32,
    /// True while producer owns this slot for an in-flight async fill.
    pub writer_active: bool,
    /// True after a generic SMEM write until `fence.proxy.async.shared::cta` (`ProxyFence`).
    pub generic_dirty: bool,
    /// Bounds generic SMEM writes to at most one per fill epoch (strictly decreasing measure).
    pub generic_written_in_epoch: bool,
    /// Logical tile index most recently completed into this slot.
    pub written_tile: u64,
    /// True once at least one fill has completed into this slot.
    pub has_written: bool,
}

impl SlotLtsState {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            full_epoch: 0,
            empty_epoch: 0,
            tx_expected_bytes: 0,
            tx_completed_bytes: 0,
            empty_arrivals: 0,
            writer_active: false,
            generic_dirty: false,
            generic_written_in_epoch: false,
            written_tile: 0,
            has_written: false,
        }
    }
}

/// Per-consumer participant state tracking acquire, wait-group retirement, release, and warp convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ConsumerLtsState {
    pub acq_tile: u64,
    pub retired_tile: u64,
    pub released_tile: u64,
    pub warp_converged: bool,
}

impl ConsumerLtsState {
    #[inline]
    pub const fn initial() -> Self {
        Self {
            acq_tile: 0,
            retired_tile: 0,
            released_tile: 0,
            warp_converged: true,
        }
    }
}

/// Blackwell 1/2-CTA TMEM allocation lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TmemLtsState {
    pub allocated: bool,
    pub relinquished: bool,
    pub peer_released: bool,
    pub deallocated: bool,
    pub columns: u32,
}

impl TmemLtsState {
    #[inline]
    pub const fn initial() -> Self {
        Self {
            allocated: false,
            relinquished: false,
            peer_released: false,
            deallocated: false,
            columns: 0,
        }
    }
}

/// Complete production LTS state for a multi-stage producer/consumer GPU ring + TMEM protocol.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RingLtsState {
    pub cfg: RingLtsConfig,
    pub prod_tile: u64,
    pub prod_in_flight: bool,
    pub proxy_fenced: bool,
    pub slots: Vec<SlotLtsState>,
    pub consumers: Vec<ConsumerLtsState>,
    pub tmem: TmemLtsState,
}

/// Labeled transition actions of the production GPU async protocol LTS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProtocolAction {
    /// `tcgen05.alloc.cta_group::{1,2}`
    TmemAlloc { columns: u32 },
    /// `tcgen05.relinquish_alloc_permit.cta_group::{1,2}`
    TmemRelinquishPermit,
    /// `fence.proxy.async.shared::cta` (establishes mbarrier init and generic-store async visibility)
    ProxyFence,
    /// Generic SMEM write into a staged slot (requires `ProxyFence` before async MMA/TMA read).
    GenericSmemWrite { slot: u32 },
    /// Producer waits on 1-bit `empty_barrier[slot]` parity and issues TMA fill (or drains if `masked`).
    ProducerBeginFill { masked: bool },
    /// Async DMA engine credits `bytes` toward `mbarrier::complete_tx::bytes` (completes fill at full credit).
    AsyncCopyCredit { bytes: u64 },
    /// Consumer warp reconverges before executing collective `.sync.aligned` / `mbarrier` ops.
    ConsumerWarpReconverge { consumer: u32 },
    /// Consumer waits on 1-bit `full_barrier[slot]` parity and enters MMA / async read on `slot`.
    ConsumerAcquire { consumer: u32, masked: bool },
    /// Consumer retires oldest in-flight MMA (`wgmma.wait_group` / `tcgen05.wait` / mbarrier wait).
    ConsumerWaitGroupRetire { consumer: u32 },
    /// Consumer arrives on `empty_barrier[slot]` releasing its oldest retired slot.
    ConsumerRelease { consumer: u32 },
    /// Peer CTA cluster barrier arrival certifying peer finished TMEM access before 2-CTA dealloc.
    TmemPeerRelease,
    /// `tcgen05.dealloc.cta_group::{1,2}`
    TmemDealloc { columns: u32 },
}

fn any_slot_dirty(slots: &[SlotLtsState]) -> bool {
    let mut i = 0usize;
    let mut dirty = false;
    while i < slots.len() {
        if slots[i].generic_dirty {
            dirty = true;
        }
        i += 1;
    }
    dirty
}

fn all_consumers_released_at(consumers: &[ConsumerLtsState], target: u64) -> bool {
    let mut i = 0usize;
    let mut ok = true;
    while i < consumers.len() {
        if consumers[i].acq_tile != target
            || consumers[i].retired_tile != target
            || consumers[i].released_tile != target
        {
            ok = false;
        }
        i += 1;
    }
    ok
}

fn consumer_holds_slot(
    consumers: &[ConsumerLtsState],
    stages: u64,
    slot_u64: u64,
    prod_tile: u64,
) -> bool {
    let mut i = 0usize;
    let mut conflict = false;
    while i < consumers.len() {
        let rel = consumers[i].released_tile;
        let acq = consumers[i].acq_tile;
        if prod_tile >= stages && rel <= prod_tile - stages {
            conflict = true;
        }
        if acq > rel && (acq - rel) >= stages {
            conflict = true;
        }
        let mut t = rel;
        while t < acq && (t - rel) < stages {
            if (t % stages) == slot_u64 {
                conflict = true;
            }
            t += 1;
        }
        i += 1;
    }
    conflict
}

impl RingLtsState {
    /// Constructs the validated initial LTS state for `cfg` (pure safe sequential Rust).
    pub fn initial(cfg: RingLtsConfig) -> Result<Self, ProtocolError> {
        cfg.validate()?;
        let stages_usize = cfg.stages as usize;
        let consumers_usize = cfg.consumers as usize;
        let mut slots = Vec::with_capacity(stages_usize);
        let mut si = 0usize;
        while si < stages_usize {
            slots.push(SlotLtsState::empty());
            si += 1;
        }
        let mut consumers = Vec::with_capacity(consumers_usize);
        let mut ci = 0usize;
        while ci < consumers_usize {
            consumers.push(ConsumerLtsState::initial());
            ci += 1;
        }
        Ok(Self {
            cfg,
            prod_tile: 0,
            prod_in_flight: false,
            proxy_fenced: false,
            slots,
            consumers,
            tmem: TmemLtsState::initial(),
        })
    }
}

/// True iff every tile has been produced, acquired, retired, released, and TMEM (if used) is deallocated.
pub fn is_terminal(state: &RingLtsState) -> bool {
    let tmem_done = if state.cfg.uses_tmem {
        state.tmem.allocated
            && state.tmem.relinquished
            && state.tmem.deallocated
            && (state.cfg.cta_group == 1 || state.tmem.peer_released)
    } else {
        true
    };
    state.proxy_fenced
        && !any_slot_dirty(&state.slots)
        && state.prod_tile == state.cfg.total_tiles
        && !state.prod_in_flight
        && all_consumers_released_at(&state.consumers, state.cfg.total_tiles)
        && tmem_done
}

/// Executes one labeled transition of the production GPU async protocol LTS.
///
/// Hardware-facing wait guards read ONLY 1-bit barrier parity (`hardware_phase_bit`);
/// logical epochs and slot ownership are checked as explicit safety assertions so any 1-bit
/// phase-wrap aliasing or race surfaces immediately as an `Err(ProtocolError)`.
pub fn step_ring_lts(
    mut state: RingLtsState,
    action: ProtocolAction,
) -> Result<RingLtsState, ProtocolError> {
    let stages_u64 = state.cfg.stages as u64;
    if state.slots.len() != state.cfg.stages as usize {
        return Err(ProtocolError::InvalidStages);
    }
    if state.consumers.len() != state.cfg.consumers as usize {
        return Err(ProtocolError::InvalidConsumers);
    }
    match action {
        ProtocolAction::TmemAlloc { columns } => {
            if !state.cfg.uses_tmem {
                return Err(ProtocolError::InvalidTmemConfig);
            }
            if state.tmem.allocated {
                return Err(ProtocolError::TmemAlreadyAllocated);
            }
            if columns != state.cfg.tmem_columns {
                return Err(ProtocolError::TmemColumnMismatch);
            }
            state.tmem.allocated = true;
            state.tmem.columns = columns;
            Ok(state)
        }
        ProtocolAction::TmemRelinquishPermit => {
            if !state.cfg.uses_tmem || !state.tmem.allocated {
                return Err(ProtocolError::TmemNotReady);
            }
            if state.tmem.relinquished {
                return Err(ProtocolError::TmemAlreadyRelinquished);
            }
            state.tmem.relinquished = true;
            Ok(state)
        }
        ProtocolAction::ProxyFence => {
            let dirty = any_slot_dirty(&state.slots);
            if state.proxy_fenced && !dirty {
                return Err(ProtocolError::RedundantProxyFence);
            }
            state.proxy_fenced = true;
            let mut i = 0usize;
            while i < state.slots.len() {
                state.slots[i].generic_dirty = false;
                i += 1;
            }
            Ok(state)
        }
        ProtocolAction::GenericSmemWrite { slot } => {
            if !state.proxy_fenced {
                return Err(ProtocolError::ProxyFenceRequired);
            }
            if slot >= state.cfg.stages {
                return Err(ProtocolError::InvalidSlot(slot));
            }
            let si = slot as usize;
            if state.slots[si].writer_active
                || state.slots[si].generic_dirty
                || state.slots[si].generic_written_in_epoch
            {
                return Err(ProtocolError::GenericWriteConflict(slot));
            }
            state.slots[si].generic_dirty = true;
            state.slots[si].generic_written_in_epoch = true;
            Ok(state)
        }
        ProtocolAction::ProducerBeginFill { masked } => {
            let tmem_unready = state.cfg.uses_tmem
                && (!state.tmem.allocated || !state.tmem.relinquished || state.tmem.deallocated);
            if tmem_unready {
                return Err(ProtocolError::TmemNotReady);
            }
            if !state.proxy_fenced {
                return Err(ProtocolError::ProxyFenceRequired);
            }
            if state.prod_in_flight {
                return Err(ProtocolError::ProducerBusy);
            }
            if state.prod_tile >= state.cfg.total_tiles {
                return Err(ProtocolError::ProducerFinished);
            }
            let slot_u64 = state.prod_tile % stages_u64;
            let si = slot_u64 as usize;
            let wrap = state.prod_tile / stages_u64;
            // Hardware wait checks ONLY 1-bit `empty_barrier[slot]` phase parity.
            if state.prod_tile >= stages_u64
                && hardware_phase_bit(state.slots[si].empty_epoch) != hardware_phase_bit(wrap)
            {
                return Err(ProtocolError::OverwriteBeforeRetirement(slot_u64 as u32));
            }
            // Logical epoch & active-consumer safety checks catch any 1-bit phase wrap aliasing.
            if state.slots[si].empty_epoch != wrap {
                return Err(ProtocolError::OverwriteBeforeRetirement(slot_u64 as u32));
            }
            if state.slots[si].writer_active {
                return Err(ProtocolError::SlotDataRace(slot_u64 as u32));
            }
            if consumer_holds_slot(&state.consumers, stages_u64, slot_u64, state.prod_tile) {
                return Err(ProtocolError::OverwriteBeforeRetirement(slot_u64 as u32));
            }
            if state.slots[si].full_epoch == u64::MAX {
                return Err(ProtocolError::InvalidTileCount);
            }
            state.slots[si].generic_dirty = false;
            state.slots[si].generic_written_in_epoch = false;
            if masked {
                state.slots[si].full_epoch += 1;
                state.slots[si].written_tile = state.prod_tile;
                state.slots[si].has_written = true;
                state.prod_tile += 1;
            } else {
                state.prod_in_flight = true;
                state.slots[si].writer_active = true;
                state.slots[si].tx_expected_bytes = state.cfg.tx_bytes_per_tile;
                state.slots[si].tx_completed_bytes = 0;
            }
            Ok(state)
        }
        ProtocolAction::AsyncCopyCredit { bytes } => {
            if !state.prod_in_flight {
                return Err(ProtocolError::ProducerIdle);
            }
            if state.prod_tile >= state.cfg.total_tiles {
                return Err(ProtocolError::ProducerFinished);
            }
            let slot_u64 = state.prod_tile % stages_u64;
            let si = slot_u64 as usize;
            if !state.slots[si].writer_active {
                return Err(ProtocolError::ProducerIdle);
            }
            if state.slots[si].full_epoch == u64::MAX {
                return Err(ProtocolError::InvalidTileCount);
            }
            if state.slots[si].tx_expected_bytes == 0 {
                if bytes != 0 {
                    return Err(ProtocolError::AsyncBytesInvalid);
                }
                state.prod_in_flight = false;
                state.slots[si].writer_active = false;
                state.slots[si].full_epoch += 1;
                state.slots[si].written_tile = state.prod_tile;
                state.slots[si].has_written = true;
                state.prod_tile += 1;
                Ok(state)
            } else {
                if bytes == 0 {
                    return Err(ProtocolError::AsyncBytesInvalid);
                }
                let Some(next_done) = state.slots[si].tx_completed_bytes.checked_add(bytes) else {
                    return Err(ProtocolError::AsyncBytesInvalid);
                };
                if next_done > state.slots[si].tx_expected_bytes {
                    return Err(ProtocolError::AsyncBytesInvalid);
                }
                state.slots[si].tx_completed_bytes = next_done;
                if next_done == state.slots[si].tx_expected_bytes {
                    state.prod_in_flight = false;
                    state.slots[si].writer_active = false;
                    state.slots[si].full_epoch += 1;
                    state.slots[si].written_tile = state.prod_tile;
                    state.slots[si].has_written = true;
                    state.prod_tile += 1;
                }
                Ok(state)
            }
        }
        ProtocolAction::ConsumerWarpReconverge { consumer } => {
            if consumer >= state.cfg.consumers {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            if state.consumers[ci].warp_converged {
                return Err(ProtocolError::WarpNotConverged(consumer));
            }
            state.consumers[ci].warp_converged = true;
            Ok(state)
        }
        ProtocolAction::ConsumerAcquire {
            consumer,
            masked: _,
        } => {
            let tmem_unready = state.cfg.uses_tmem
                && (!state.tmem.allocated || !state.tmem.relinquished || state.tmem.deallocated);
            if tmem_unready {
                return Err(ProtocolError::TmemNotReady);
            }
            if !state.proxy_fenced {
                return Err(ProtocolError::ProxyFenceRequired);
            }
            if consumer >= state.cfg.consumers {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            if !state.consumers[ci].warp_converged {
                return Err(ProtocolError::WarpNotConverged(consumer));
            }
            let tile = state.consumers[ci].acq_tile;
            let rel = state.consumers[ci].released_tile;
            if tile >= state.cfg.total_tiles {
                return Err(ProtocolError::ConsumerFinished(consumer));
            }
            if tile < rel || (tile - rel) > state.cfg.in_flight as u64 {
                return Err(ProtocolError::ConsumerWindowFull(consumer));
            }
            let slot_u64 = tile % stages_u64;
            let si = slot_u64 as usize;
            let wrap = tile / stages_u64;
            // Hardware wait checks ONLY 1-bit `full_barrier[slot]` phase parity.
            let want_full_phase = hardware_phase_bit(wrap) ^ 1;
            if hardware_phase_bit(state.slots[si].full_epoch) != want_full_phase {
                return Err(ProtocolError::ReadBeforeReady(slot_u64 as u32));
            }
            if state.slots[si].generic_dirty {
                return Err(ProtocolError::MissingProxyFence(slot_u64 as u32));
            }
            // Logical epoch & writer safety checks catch any stale-observer or 1-bit phase wrap aliasing.
            if state.slots[si].writer_active
                || !state.slots[si].has_written
                || state.slots[si].full_epoch != wrap + 1
                || state.slots[si].written_tile != tile
            {
                return Err(ProtocolError::ReadBeforeReady(slot_u64 as u32));
            }
            state.consumers[ci].acq_tile = tile + 1;
            Ok(state)
        }
        ProtocolAction::ConsumerWaitGroupRetire { consumer } => {
            if consumer >= state.cfg.consumers {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            if !state.consumers[ci].warp_converged {
                return Err(ProtocolError::WarpNotConverged(consumer));
            }
            if state.consumers[ci].retired_tile >= state.consumers[ci].acq_tile {
                return Err(ProtocolError::ConsumerNothingToRetire(consumer));
            }
            state.consumers[ci].retired_tile += 1;
            Ok(state)
        }
        ProtocolAction::ConsumerRelease { consumer } => {
            if consumer >= state.cfg.consumers {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            if !state.consumers[ci].warp_converged {
                return Err(ProtocolError::WarpNotConverged(consumer));
            }
            let acq = state.consumers[ci].acq_tile;
            let ret = state.consumers[ci].retired_tile;
            let rel = state.consumers[ci].released_tile;
            if rel >= ret || ret > acq {
                return Err(ProtocolError::ConsumerReleaseBeforeRetire(consumer));
            }
            let held = acq - rel;
            if !consumer_release_eligible(held, state.cfg.in_flight, acq, state.cfg.total_tiles) {
                return Err(ProtocolError::ConsumerReleaseNotEligible(consumer));
            }
            let slot_u64 = rel % stages_u64;
            let si = slot_u64 as usize;
            if state.slots[si].empty_arrivals >= state.cfg.consumers {
                return Err(ProtocolError::InvalidConsumers);
            }
            if state.slots[si].empty_epoch == u64::MAX {
                return Err(ProtocolError::InvalidTileCount);
            }
            state.consumers[ci].released_tile = rel + 1;
            state.slots[si].empty_arrivals += 1;
            if state.slots[si].empty_arrivals == state.cfg.consumers {
                state.slots[si].empty_arrivals = 0;
                state.slots[si].empty_epoch += 1;
            }
            Ok(state)
        }
        ProtocolAction::TmemPeerRelease => {
            if !state.cfg.uses_tmem
                || state.cfg.cta_group != 2
                || !state.tmem.allocated
                || !state.tmem.relinquished
                || state.tmem.deallocated
            {
                return Err(ProtocolError::TmemNotReady);
            }
            if state.tmem.peer_released {
                return Err(ProtocolError::TmemAlreadyDeallocated);
            }
            if state.prod_tile != state.cfg.total_tiles
                || state.prod_in_flight
                || !all_consumers_released_at(&state.consumers, state.cfg.total_tiles)
            {
                return Err(ProtocolError::TmemRingNotDrained);
            }
            state.tmem.peer_released = true;
            Ok(state)
        }
        ProtocolAction::TmemDealloc { columns } => {
            if !state.cfg.uses_tmem || !state.tmem.allocated || !state.tmem.relinquished {
                return Err(ProtocolError::TmemNotReady);
            }
            if state.tmem.deallocated {
                return Err(ProtocolError::TmemAlreadyDeallocated);
            }
            if columns != state.tmem.columns {
                return Err(ProtocolError::TmemColumnMismatch);
            }
            if state.prod_tile != state.cfg.total_tiles
                || state.prod_in_flight
                || !all_consumers_released_at(&state.consumers, state.cfg.total_tiles)
            {
                return Err(ProtocolError::TmemRingNotDrained);
            }
            if state.cfg.cta_group == 2 && !state.tmem.peer_released {
                return Err(ProtocolError::TmemMissingPeerRelease);
            }
            state.tmem.deallocated = true;
            Ok(state)
        }
    }
}

/// Constructive deadlock-freedom witness: for ANY valid non-terminal reachable `RingLtsState` and
/// ANY next-tile mask bit `next_masked`, returns an enabled `ProtocolAction` accepted by `step_ring_lts`.
pub fn next_enabled_action(state: &RingLtsState, next_masked: bool) -> Option<ProtocolAction> {
    if state.cfg.uses_tmem && !state.tmem.allocated {
        Some(ProtocolAction::TmemAlloc {
            columns: state.cfg.tmem_columns,
        })
    } else if state.cfg.uses_tmem && !state.tmem.relinquished {
        Some(ProtocolAction::TmemRelinquishPermit)
    } else if !state.proxy_fenced || any_slot_dirty(&state.slots) {
        Some(ProtocolAction::ProxyFence)
    } else if state.prod_in_flight && state.prod_tile < state.cfg.total_tiles && state.cfg.stages > 0 {
        let stages_u64 = state.cfg.stages as u64;
        let si = (state.prod_tile % stages_u64) as usize;
        if si < state.slots.len() {
            let rem = state.slots[si]
                .tx_expected_bytes
                .saturating_sub(state.slots[si].tx_completed_bytes);
            Some(ProtocolAction::AsyncCopyCredit { bytes: rem })
        } else {
            None
        }
    } else {
        let mut chosen: Option<ProtocolAction> = None;
        let mut ci = 0usize;
        while chosen.is_none() && ci < state.consumers.len() {
            let c = state.consumers[ci];
            let c_u32 = ci as u32;
            if !c.warp_converged {
                chosen = Some(ProtocolAction::ConsumerWarpReconverge { consumer: c_u32 });
            } else if c.retired_tile < c.acq_tile {
                chosen = Some(ProtocolAction::ConsumerWaitGroupRetire { consumer: c_u32 });
            } else {
                let held = c.acq_tile.saturating_sub(c.released_tile);
                if c.released_tile < c.retired_tile
                    && (held > state.cfg.in_flight as u64
                        || (c.acq_tile == state.cfg.total_tiles && held > 0))
                {
                    chosen = Some(ProtocolAction::ConsumerRelease { consumer: c_u32 });
                } else if c.acq_tile < state.prod_tile && held <= state.cfg.in_flight as u64 {
                    chosen = Some(ProtocolAction::ConsumerAcquire {
                        consumer: c_u32,
                        masked: next_masked,
                    });
                }
            }
            ci += 1;
        }
        if let Some(act) = chosen {
            Some(act)
        } else if state.prod_tile < state.cfg.total_tiles {
            Some(ProtocolAction::ProducerBeginFill {
                masked: next_masked,
            })
        } else if state.cfg.uses_tmem && state.cfg.cta_group == 2 && !state.tmem.peer_released {
            Some(ProtocolAction::TmemPeerRelease)
        } else if state.cfg.uses_tmem && !state.tmem.deallocated {
            Some(ProtocolAction::TmemDealloc {
                columns: state.cfg.tmem_columns,
            })
        } else {
            None
        }
    }
}

/// Executes and certifies a complete trace of `ProtocolAction`s from `RingLtsState::initial(cfg)`,
/// requiring clean termination (`is_terminal == true`) at the end.
pub fn verify_protocol_trace(
    cfg: RingLtsConfig,
    actions: &[ProtocolAction],
) -> Result<RingLtsState, ProtocolError> {
    let mut res = RingLtsState::initial(cfg);
    let mut i = 0usize;
    while i < actions.len() {
        res = match res {
            Ok(state) => step_ring_lts(state, actions[i]),
            Err(e) => Err(e),
        };
        i += 1;
    }
    let state = res?;
    if !is_terminal(&state) {
        return Err(ProtocolError::NotTerminalAtEnd);
    }
    Ok(state)
}

/// Exhaustively explores ALL concurrent interleavings of the production Rule 4 `step_ring_lts`
/// state machine for `cfg`, of which the tiles `masked` are masked participants.
///
/// Certifies deadlock-freedom, zero slot data races, zero 1-bit phase-wrap aliasing, zero
/// visibility violations, and zero leaked TMEM columns directly over the production LTS.
pub fn explore_ring_lts(cfg: RingLtsConfig, masked: &BTreeSet<u64>) -> Result<usize, String> {
    if let Some(tile) = masked.last().filter(|tile| **tile >= cfg.total_tiles) {
        return Err(format!("masked tile {tile} is past the {} tiles of the trace", cfg.total_tiles));
    }
    let init = RingLtsState::initial(cfg).map_err(|e| format!("invalid LTS config: {e:?}"))?;
    let mut visited: BTreeSet<RingLtsState> = BTreeSet::new();
    let mut queue: VecDeque<RingLtsState> = VecDeque::new();
    visited.insert(init.clone());
    queue.push_back(init);

    while let Some(st) = queue.pop_front() {
        // Safety check: producer never writes a slot held by any consumer's active window.
        if st.prod_in_flight {
            let pslot = st.prod_tile % (st.cfg.stages as u64);
            for (c, cs) in st.consumers.iter().enumerate() {
                for t in cs.released_tile..cs.acq_tile {
                    if (t % (st.cfg.stages as u64)) == pslot {
                        return Err(format!(
                            "slot data race: producer tile {} (slot {}) overlaps consumer {} tile {}",
                            st.prod_tile, pslot, c, t
                        ));
                    }
                }
            }
        }
        if is_terminal(&st) {
            continue;
        }

        let mut candidates: Vec<ProtocolAction> = Vec::new();
        if st.cfg.uses_tmem && !st.tmem.allocated {
            candidates.push(ProtocolAction::TmemAlloc {
                columns: st.cfg.tmem_columns,
            });
        }
        if st.cfg.uses_tmem && st.tmem.allocated && !st.tmem.relinquished {
            candidates.push(ProtocolAction::TmemRelinquishPermit);
        }
        if !st.proxy_fenced || any_slot_dirty(&st.slots) {
            candidates.push(ProtocolAction::ProxyFence);
        }
        if st.prod_in_flight && st.prod_tile < st.cfg.total_tiles {
            let si = (st.prod_tile % (st.cfg.stages as u64)) as usize;
            let rem = st.slots[si]
                .tx_expected_bytes
                .saturating_sub(st.slots[si].tx_completed_bytes);
            if rem > 1 {
                // Model both partial async TMA progress and full completion.
                candidates.push(ProtocolAction::AsyncCopyCredit { bytes: rem / 2 });
            }
            candidates.push(ProtocolAction::AsyncCopyCredit { bytes: rem });
        } else if st.proxy_fenced
            && (!st.cfg.uses_tmem || (st.tmem.allocated && st.tmem.relinquished))
            && st.prod_tile < st.cfg.total_tiles
        {
            candidates.push(ProtocolAction::ProducerBeginFill { masked: masked.contains(&st.prod_tile) });
        }
        for c in 0..st.cfg.consumers {
            let cs = st.consumers[c as usize];
            if !cs.warp_converged {
                candidates.push(ProtocolAction::ConsumerWarpReconverge { consumer: c });
            }
            if cs.acq_tile < st.cfg.total_tiles {
                candidates.push(ProtocolAction::ConsumerAcquire {
                    consumer: c,
                    masked: masked.contains(&cs.acq_tile),
                });
            }
            if cs.retired_tile < cs.acq_tile {
                candidates.push(ProtocolAction::ConsumerWaitGroupRetire { consumer: c });
            }
            if cs.released_tile < cs.retired_tile {
                candidates.push(ProtocolAction::ConsumerRelease { consumer: c });
            }
        }
        if st.cfg.uses_tmem
            && st.cfg.cta_group == 2
            && st.tmem.allocated
            && st.tmem.relinquished
            && !st.tmem.peer_released
        {
            candidates.push(ProtocolAction::TmemPeerRelease);
        }
        if st.cfg.uses_tmem && st.tmem.allocated && st.tmem.relinquished && !st.tmem.deallocated {
            candidates.push(ProtocolAction::TmemDealloc {
                columns: st.cfg.tmem_columns,
            });
        }

        let mut nexts: Vec<RingLtsState> = Vec::new();
        for act in candidates {
            match step_ring_lts(st.clone(), act) {
                Ok(ns) => nexts.push(ns),
                Err(ProtocolError::SlotDataRace(s)) => {
                    return Err(format!("LTS slot data race on slot {s} via {act:?}"));
                }
                Err(ProtocolError::MissingProxyFence(s)) => {
                    return Err(format!("LTS missing proxy fence on slot {s} via {act:?}"));
                }
                Err(_) => {}
            }
        }
        if nexts.is_empty() {
            return Err(format!("LTS deadlock reached at state {st:?}"));
        }
        for ns in nexts {
            if visited.insert(ns.clone()) {
                queue.push_back(ns);
            }
        }
    }
    Ok(visited.len())
}

impl RingLtsConfig {
    /// One producer's and one consumer's ring of `stages` slots over `total_tiles` tiles, synchronous, of one CTA, with
    /// no transaction bytes and no tensor memory: what the model checks below vary.
    pub fn ring(stages: u8, total_tiles: u64) -> Self {
        Self {
            stages: stages.into(),
            consumers: 1,
            in_flight: 0,
            total_tiles,
            tx_bytes_per_tile: 0,
            cluster_ctas: 1,
            multicast_mask: 0,
            cta_group: 1,
            uses_tmem: false,
            tmem_columns: 0,
        }
    }
}

/// Exhaustively verifies the `stages`-deep async `mbarrier` producer/consumer ring over
/// `total_tiles` across ALL concurrent interleavings using the production Rule 4 LTS.
pub fn model_check_ring_protocol(stages: u8, total_tiles: u64) -> Result<usize, String> {
    explore_ring_lts(RingLtsConfig::ring(stages, total_tiles), &BTreeSet::new())
}

/// Exhaustively verifies Blackwell 2-CTA (`cta_group::2`) leader/peer TMEM allocation, ring
/// execution, peer release, and deallocation across ALL interleavings via the production LTS.
pub fn model_check_2cta_tmem_protocol() -> Result<usize, String> {
    let cfg = RingLtsConfig {
        tx_bytes_per_tile: 16384,
        cluster_ctas: 2,
        multicast_mask: 0x3,
        cta_group: 2,
        uses_tmem: true,
        tmem_columns: 256,
        ..RingLtsConfig::ring(2, 3)
    };
    explore_ring_lts(cfg, &BTreeSet::new())
}

/// Exhaustively verifies masked-participant barrier draining across ALL interleavings, the tiles `masked` of the
/// `total_tiles` masked.
pub fn model_check_masked_participant_drain(stages: u8, total_tiles: u64, masked: &[u64]) -> Result<usize, String> {
    explore_ring_lts(RingLtsConfig::ring(stages, total_tiles), &masked.iter().copied().collect())
}

/// Exhaustively verifies multi-consumer gradient-formed / remat barriers (1 remat producer +
/// 2 concurrent gradient consumers `dV/dK` and `dQ`) via the production Rule 4 LTS.
pub fn model_check_gradient_remat_barrier(stages: u8, total_tiles: u64) -> Result<usize, String> {
    explore_ring_lts(RingLtsConfig { consumers: 2, ..RingLtsConfig::ring(stages, total_tiles) }, &BTreeSet::new())
}

/// Exhaustively verifies the multi-consumer (`consumers >= 1`) pipelined (`0 <= in_flight < stages`)
/// ring protocol across ALL concurrent interleavings, true 1-bit `mbarrier` phase wraps,
/// wait-group retirement, and tail drains via the production Rule 4 LTS.
pub fn model_check_multi_consumer_inflight_ring(
    stages: u8,
    consumers: u8,
    in_flight: u8,
    total_tiles: u64,
) -> Result<usize, String> {
    let cfg = RingLtsConfig {
        consumers: consumers.into(),
        in_flight: in_flight.into(),
        ..RingLtsConfig::ring(stages, total_tiles)
    };
    explore_ring_lts(cfg, &BTreeSet::new())
}

// =================================================================================================
// Ordered 2-WG Ping-Pong Consumer Protocol (Hopper Clustered & Variable-Step TGMM)
// =================================================================================================

/// Configuration for an ordered 2-consumer ping-pong ring (Hopper clustered 2-CTA alternating
/// WGs and variable-step TGMM):
/// - Producer turn `t` belongs exclusively to consumer `owner = (t & 1) as u32`.
/// - Separate `full_barrier` banks per owner (`full_epoch[owner][slot]` counts that owner's prior
///   uses of `slot`); shared `empty_barrier` (`empty_epoch[slot]` counts ALL fills across owners).
/// - Two independent order barriers (`[MMA, EPI] × [WG0, WG1]`): WG0 starts with opposite parity
///   so it proceeds first; MMA order signals immediately after final issue/commit (before final
///   WGMMA drain); shared EPI order signals after TMA source reads complete (elided when
///   `private_epi_banks == true`).
/// - Cluster multicast release arrival expectations: `(2, 2)` for peer-sliced B across 2 CTAs,
///   `(2, 1)` for leader-only B, `(1, 1)` for 1-CTA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PingPongConfig {
    pub stages: u32,
    pub in_flight: u32,
    pub cluster_ctas: u32,
    pub peer_sliced_b: bool,
    pub private_epi_banks: bool,
    pub tx_bytes_per_step: u64,
}

impl PingPongConfig {
    pub const fn validate(&self) -> Result<(), ProtocolError> {
        if self.stages == 0 {
            Err(ProtocolError::InvalidStages)
        } else if self.in_flight >= self.stages {
            Err(ProtocolError::InvalidInFlight)
        } else if self.cluster_ctas == 0 || self.cluster_ctas > 2 {
            Err(ProtocolError::InvalidClusterConfig)
        } else {
            Ok(())
        }
    }

    pub const fn active_ranks(&self) -> usize {
        if self.cluster_ctas > 1 { 2 } else { 1 }
    }

    /// Expected `empty_barrier` release arrivals per rank `(leader, peer)` for cluster multicast.
    pub const fn empty_arrival_counts(&self) -> (u32, u32) {
        if self.cluster_ctas <= 1 {
            (1, 1)
        } else if self.peer_sliced_b {
            (2, 2)
        } else {
            (2, 1)
        }
    }
}

/// Per-slot state for the ordered ping-pong ring with separate per-owner full epochs and
/// per-rank empty barrier epochs/arrivals (`[leader, peer]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PingPongSlot {
    pub full_epoch: [u64; 2],
    pub empty_epoch: [u64; 2],
    pub empty_arrivals: [u32; 2],
    pub writer_active: bool,
    pub tx_expected: u64,
    pub tx_completed: u64,
    pub last_owner: u32,
    pub last_step: u64,
    pub has_written: bool,
}

impl PingPongSlot {
    pub const fn empty() -> Self {
        Self {
            full_epoch: [0, 0],
            empty_epoch: [0, 0],
            empty_arrivals: [0, 0],
            writer_active: false,
            tx_expected: 0,
            tx_completed: 0,
            last_owner: 0,
            last_step: 0,
            has_written: false,
        }
    }
}

/// Per-consumer WG state in the 2-WG ping-pong protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PingPongConsumer {
    /// Index into `turn_k_steps` of this consumer's active turn (`consumer`, `consumer + 2`, ...).
    pub turn_idx: usize,
    /// Global K-step offset of the start of `turn_idx` (`sum_{j < turn_idx} turn_k_steps[j]`).
    pub turn_start_step: u64,
    /// Steps acquired, retired, and per-rank released (`[leader, peer]`) within `turn_idx`.
    pub acq_in_turn: u32,
    pub retired_in_turn: u32,
    pub released_in_turn: [u32; 2],
    /// Order barrier state for the active turn.
    pub mma_acquired: bool,
    pub mma_signaled: bool,
    pub epi_acquired: bool,
    pub epi_signaled: bool,
    /// Expected 1-bit parity on this consumer's own MMA and EPI order barriers.
    pub mma_wait_epoch: u64,
    pub epi_wait_epoch: u64,
}

/// Complete ordered 2-WG ping-pong LTS state (pure safe sequential Rust, Aeneas-clean).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PingPongState {
    pub cfg: PingPongConfig,
    /// Variable K-step count per producer turn (supports `0`-step empty TGMM experts).
    pub turn_k_steps: Vec<u32>,
    pub prod_turn: usize,
    pub prod_step_in_turn: u32,
    pub prod_global_step: u64,
    pub prod_in_flight: bool,
    pub prod_active_slot: u32,
    pub prod_active_owner: u32,
    pub slots: Vec<PingPongSlot>,
    pub consumers: [PingPongConsumer; 2],
    /// Logical arrival epoch on `[MMA][wg]` and `[EPI][wg]` order barriers.
    /// WG0 starts pre-arrived (`epoch = 1`) so its initial parity matches `wait_epoch = 1`.
    pub mma_order_epoch: [u64; 2],
    pub epi_order_epoch: [u64; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PingPongAction {
    ProducerBeginStep,
    ProducerCredit { bytes: u64 },
    ConsumerWaitMmaOrder { consumer: u32 },
    ConsumerAcquireStep { consumer: u32 },
    ConsumerRetireStep { consumer: u32 },
    /// Signals peer's MMA order barrier immediately after final step issue/commit (or empty turn),
    /// strictly BEFORE final WGMMA drain.
    ConsumerSignalMmaOrder { consumer: u32 },
    /// Releases oldest retired slot onto `rank`'s `empty_barrier` (`0` = leader, `1` = cluster peer).
    ConsumerReleaseStep { consumer: u32, rank: u32, arrivals: u32 },
    ConsumerWaitEpiOrder { consumer: u32 },
    ConsumerSignalEpiOrder { consumer: u32 },
}

fn prefix_k_steps(turn_k_steps: &[u32], turn_idx: usize) -> u64 {
    let mut sum = 0u64;
    let mut i = 0usize;
    while i < turn_idx && i < turn_k_steps.len() {
        sum += turn_k_steps[i] as u64;
        i += 1;
    }
    sum
}

impl PingPongState {
    pub fn initial(cfg: PingPongConfig, turn_k_steps: Vec<u32>) -> Result<Self, ProtocolError> {
        cfg.validate()?;
        let mut slots = Vec::with_capacity(cfg.stages as usize);
        let mut si = 0usize;
        while si < cfg.stages as usize {
            slots.push(PingPongSlot::empty());
            si += 1;
        }
        let init_consumer = |turn_idx: usize, turn_start_step: u64| PingPongConsumer {
            turn_idx,
            turn_start_step,
            acq_in_turn: 0,
            retired_in_turn: 0,
            released_in_turn: [0, 0],
            mma_acquired: false,
            mma_signaled: false,
            epi_acquired: false,
            epi_signaled: false,
            // WG0 starts pre-signaled (epoch 1); WG1 waits for WG0's first signal (epoch 1).
            mma_wait_epoch: 1,
            epi_wait_epoch: 1,
        };
        let c0 = init_consumer(0, 0);
        let c1 = init_consumer(1, prefix_k_steps(&turn_k_steps, 1));
        // Skip leading empty producer turns cleanly on step; producer begins at turn 0.
        Ok(Self {
            cfg,
            turn_k_steps,
            prod_turn: 0,
            prod_step_in_turn: 0,
            prod_global_step: 0,
            prod_in_flight: false,
            prod_active_slot: 0,
            prod_active_owner: 0,
            slots,
            consumers: [c0, c1],
            mma_order_epoch: [1, 0],
            epi_order_epoch: [1, 0],
        })
    }
}

fn ping_pong_advance_empty_prod_turns(state: &mut PingPongState) {
    while state.prod_turn < state.turn_k_steps.len()
        && state.prod_step_in_turn >= state.turn_k_steps[state.prod_turn]
    {
        state.prod_turn += 1;
        state.prod_step_in_turn = 0;
    }
}

fn ping_pong_min_released(c: &PingPongConsumer, active_ranks: usize) -> u32 {
    if active_ranks > 1 {
        c.released_in_turn[0].min(c.released_in_turn[1])
    } else {
        c.released_in_turn[0]
    }
}

fn ping_pong_consumer_holds_slot(state: &PingPongState, slot: u32) -> bool {
    let stages = state.cfg.stages as u64;
    let active_ranks = state.cfg.active_ranks();
    let slot_u64 = slot as u64;
    let mut ci = 0usize;
    while ci < 2 {
        let c = state.consumers[ci];
        let mut s = ping_pong_min_released(&c, active_ranks);
        while s < c.acq_in_turn {
            if ((c.turn_start_step + s as u64) % stages) == slot_u64 {
                return true;
            }
            s += 1;
        }
        ci += 1;
    }
    false
}

pub fn is_ping_pong_terminal(state: &PingPongState) -> bool {
    let mut prod_done = !state.prod_in_flight;
    let mut pt = state.prod_turn;
    let mut ps = state.prod_step_in_turn;
    while pt < state.turn_k_steps.len() && ps >= state.turn_k_steps[pt] {
        pt += 1;
        ps = 0;
    }
    if pt < state.turn_k_steps.len() {
        prod_done = false;
    }
    prod_done
        && state.consumers[0].turn_idx >= state.turn_k_steps.len()
        && state.consumers[1].turn_idx >= state.turn_k_steps.len()
}

fn ping_pong_active_mma_consumer(
    state: &PingPongState,
    consumer: u32,
) -> Result<(usize, PingPongConsumer, u32), ProtocolError> {
    if consumer >= 2 {
        return Err(ProtocolError::InvalidConsumer(consumer));
    }
    let ci = consumer as usize;
    let c = state.consumers[ci];
    if c.turn_idx >= state.turn_k_steps.len() {
        return Err(ProtocolError::ConsumerFinished(consumer));
    }
    if !c.mma_acquired || c.mma_signaled {
        return Err(ProtocolError::ReadBeforeReady(consumer));
    }
    Ok((ci, c, state.turn_k_steps[c.turn_idx]))
}

pub fn step_ping_pong(
    mut state: PingPongState,
    action: PingPongAction,
) -> Result<PingPongState, ProtocolError> {
    let stages = state.cfg.stages as u64;
    let active_ranks = state.cfg.active_ranks();
    let (r0_req, r1_req) = state.cfg.empty_arrival_counts();
    let req_empty_arrivals = [r0_req, r1_req];
    match action {
        PingPongAction::ProducerBeginStep => {
            if state.prod_in_flight {
                return Err(ProtocolError::ProducerBusy);
            }
            ping_pong_advance_empty_prod_turns(&mut state);
            if state.prod_turn >= state.turn_k_steps.len() {
                return Err(ProtocolError::ProducerFinished);
            }
            let slot_idx = (state.prod_global_step % stages) as usize;
            let owner = (state.prod_turn & 1) as u32;
            let needed_empty = state.prod_global_step / stages;
            let sl = state.slots[slot_idx];
            let all_ranks_empty = (0..active_ranks).all(|r| sl.empty_epoch[r] == needed_empty);
            if sl.writer_active || !all_ranks_empty {
                return Err(ProtocolError::OverwriteBeforeRetirement(slot_idx as u32));
            }
            if ping_pong_consumer_holds_slot(&state, slot_idx as u32) {
                return Err(ProtocolError::SlotDataRace(slot_idx as u32));
            }
            let mut nsl = sl;
            nsl.writer_active = true;
            nsl.tx_expected = state.cfg.tx_bytes_per_step;
            nsl.tx_completed = 0;
            state.slots[slot_idx] = nsl;
            state.prod_in_flight = true;
            state.prod_active_slot = slot_idx as u32;
            state.prod_active_owner = owner;
            Ok(state)
        }
        PingPongAction::ProducerCredit { bytes } => {
            if !state.prod_in_flight {
                return Err(ProtocolError::ProducerIdle);
            }
            let slot_idx = state.prod_active_slot as usize;
            let owner = state.prod_active_owner as usize;
            let mut sl = state.slots[slot_idx];
            if bytes > sl.tx_expected.saturating_sub(sl.tx_completed) {
                return Err(ProtocolError::AsyncBytesInvalid);
            }
            sl.tx_completed += bytes;
            if sl.tx_completed == sl.tx_expected {
                sl.writer_active = false;
                sl.full_epoch[owner] += 1;
                sl.last_owner = owner as u32;
                sl.last_step = state.prod_global_step;
                sl.has_written = true;
                state.prod_in_flight = false;
                state.prod_global_step += 1;
                state.prod_step_in_turn += 1;
                ping_pong_advance_empty_prod_turns(&mut state);
            }
            state.slots[slot_idx] = sl;
            Ok(state)
        }
        PingPongAction::ConsumerWaitMmaOrder { consumer } => {
            if consumer >= 2 {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            let c = state.consumers[ci];
            if c.turn_idx >= state.turn_k_steps.len() {
                return Err(ProtocolError::ConsumerFinished(consumer));
            }
            if c.mma_acquired {
                return Err(ProtocolError::ConsumerWindowFull(consumer));
            }
            if hardware_phase_bit(state.mma_order_epoch[ci]) != hardware_phase_bit(c.mma_wait_epoch)
                || state.mma_order_epoch[ci] != c.mma_wait_epoch
            {
                return Err(ProtocolError::ReadBeforeReady(consumer));
            }
            state.consumers[ci].mma_acquired = true;
            state.consumers[ci].mma_wait_epoch += 1;
            Ok(state)
        }
        PingPongAction::ConsumerAcquireStep { consumer } => {
            let (ci, c, k_total) = ping_pong_active_mma_consumer(&state, consumer)?;
            if c.acq_in_turn >= k_total {
                return Err(ProtocolError::ConsumerFinished(consumer));
            }
            let min_rel = ping_pong_min_released(&c, active_ranks);
            if (c.acq_in_turn - min_rel) > state.cfg.in_flight {
                return Err(ProtocolError::ConsumerWindowFull(consumer));
            }
            let gstep = c.turn_start_step + c.acq_in_turn as u64;
            let slot_idx = (gstep % stages) as usize;
            let sl = state.slots[slot_idx];
            if sl.writer_active || !sl.has_written || sl.last_owner != consumer || sl.last_step != gstep {
                return Err(ProtocolError::ReadBeforeReady(slot_idx as u32));
            }
            // Separate full bank: owner's full_epoch must have advanced past its prior uses.
            if sl.full_epoch[ci] == 0 {
                return Err(ProtocolError::ReadBeforeReady(slot_idx as u32));
            }
            state.consumers[ci].acq_in_turn += 1;
            Ok(state)
        }
        PingPongAction::ConsumerSignalMmaOrder { consumer } => {
            let (ci, c, k_total) = ping_pong_active_mma_consumer(&state, consumer)?;
            // Must have issued all K-steps of this turn (0 for empty partition), BEFORE final drain!
            if c.acq_in_turn != k_total {
                return Err(ProtocolError::ConsumerReleaseNotEligible(consumer));
            }
            let peer = 1 - ci;
            state.consumers[ci].mma_signaled = true;
            state.mma_order_epoch[peer] += 1;
            Ok(state)
        }
        PingPongAction::ConsumerRetireStep { consumer } => {
            if consumer >= 2 {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            let c = state.consumers[ci];
            if c.retired_in_turn >= c.acq_in_turn {
                return Err(ProtocolError::ConsumerNothingToRetire(consumer));
            }
            state.consumers[ci].retired_in_turn += 1;
            Ok(state)
        }
        PingPongAction::ConsumerReleaseStep { consumer, rank, arrivals } => {
            if consumer >= 2 {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ri = rank as usize;
            if ri >= active_ranks {
                return Err(ProtocolError::InvalidClusterConfig);
            }
            let ci = consumer as usize;
            let c = state.consumers[ci];
            if c.released_in_turn[ri] >= c.retired_in_turn {
                return Err(ProtocolError::ConsumerReleaseBeforeRetire(consumer));
            }
            if arrivals == 0 {
                return Err(ProtocolError::AsyncBytesInvalid);
            }
            let gstep = c.turn_start_step + c.released_in_turn[ri] as u64;
            let slot_idx = (gstep % stages) as usize;
            let mut sl = state.slots[slot_idx];
            let next_arr = sl.empty_arrivals[ri] + arrivals;
            if next_arr > req_empty_arrivals[ri] {
                return Err(ProtocolError::AsyncBytesInvalid);
            }
            if next_arr == req_empty_arrivals[ri] {
                sl.empty_arrivals[ri] = 0;
                sl.empty_epoch[ri] += 1;
                state.consumers[ci].released_in_turn[ri] += 1;
            } else {
                sl.empty_arrivals[ri] = next_arr;
            }
            state.slots[slot_idx] = sl;
            Ok(state)
        }
        PingPongAction::ConsumerWaitEpiOrder { consumer } => {
            if consumer >= 2 {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            let c = state.consumers[ci];
            if c.turn_idx >= state.turn_k_steps.len() {
                return Err(ProtocolError::ConsumerFinished(consumer));
            }
            let k_total = state.turn_k_steps[c.turn_idx];
            // Must finish MMA signal AND drain/release all K-steps on every active rank before entering epilogue.
            let all_released = (0..active_ranks).all(|r| c.released_in_turn[r] == k_total);
            if !c.mma_signaled || !all_released || c.epi_acquired {
                return Err(ProtocolError::ConsumerReleaseBeforeRetire(consumer));
            }
            if !state.cfg.private_epi_banks
                && (hardware_phase_bit(state.epi_order_epoch[ci]) != hardware_phase_bit(c.epi_wait_epoch)
                    || state.epi_order_epoch[ci] != c.epi_wait_epoch)
            {
                return Err(ProtocolError::ReadBeforeReady(consumer));
            }
            state.consumers[ci].epi_acquired = true;
            if !state.cfg.private_epi_banks {
                state.consumers[ci].epi_wait_epoch += 1;
            }
            Ok(state)
        }
        PingPongAction::ConsumerSignalEpiOrder { consumer } => {
            if consumer >= 2 {
                return Err(ProtocolError::InvalidConsumer(consumer));
            }
            let ci = consumer as usize;
            let c = state.consumers[ci];
            if !c.epi_acquired || c.epi_signaled {
                return Err(ProtocolError::ConsumerReleaseBeforeRetire(consumer));
            }
            let peer = 1 - ci;
            if !state.cfg.private_epi_banks {
                state.epi_order_epoch[peer] += 1;
            }
            let next_turn = c.turn_idx + 2;
            state.consumers[ci] = PingPongConsumer {
                turn_idx: next_turn,
                turn_start_step: prefix_k_steps(&state.turn_k_steps, next_turn),
                acq_in_turn: 0,
                retired_in_turn: 0,
                released_in_turn: [0, 0],
                mma_acquired: false,
                mma_signaled: false,
                epi_acquired: false,
                epi_signaled: false,
                mma_wait_epoch: c.mma_wait_epoch,
                epi_wait_epoch: c.epi_wait_epoch,
            };
            Ok(state)
        }
    }
}

/// Deterministic progress witness for [`PingPongState`]: returns one enabled action whenever
/// `!is_ping_pong_terminal(state)`.
pub fn next_ping_pong_action(state: &PingPongState) -> Option<PingPongAction> {
    if is_ping_pong_terminal(state) {
        return None;
    }
    let active_ranks = state.cfg.active_ranks();
    let (r0_req, r1_req) = state.cfg.empty_arrival_counts();
    let req_arr = [r0_req, r1_req];
    let mut cands = Vec::with_capacity(20);
    if state.prod_in_flight {
        let sl = state.slots[state.prod_active_slot as usize];
        let rem_bytes = sl.tx_expected.saturating_sub(sl.tx_completed);
        if rem_bytes > 0 {
            cands.push(PingPongAction::ProducerCredit { bytes: rem_bytes });
        }
    }
    cands.push(PingPongAction::ProducerBeginStep);
    let stages = state.cfg.stages as u64;
    for c in 0..2u32 {
        let ci = c as usize;
        cands.push(PingPongAction::ConsumerWaitMmaOrder { consumer: c });
        cands.push(PingPongAction::ConsumerAcquireStep { consumer: c });
        cands.push(PingPongAction::ConsumerSignalMmaOrder { consumer: c });
        cands.push(PingPongAction::ConsumerRetireStep { consumer: c });
        for (r, &req) in req_arr.iter().enumerate().take(active_ranks) {
            let arrivals = if state.consumers[ci].released_in_turn[r]
                < state.consumers[ci].retired_in_turn
            {
                let gstep = state.consumers[ci].turn_start_step
                    + state.consumers[ci].released_in_turn[r] as u64;
                let slot_idx = (gstep % stages) as usize;
                req.saturating_sub(state.slots[slot_idx].empty_arrivals[r])
            } else {
                req
            };
            if arrivals > 0 {
                cands.push(PingPongAction::ConsumerReleaseStep {
                    consumer: c,
                    rank: r as u32,
                    arrivals,
                });
            }
        }
        cands.push(PingPongAction::ConsumerWaitEpiOrder { consumer: c });
        cands.push(PingPongAction::ConsumerSignalEpiOrder { consumer: c });
    }
    cands
        .into_iter()
        .find(|&act| step_ping_pong(state.clone(), act).is_ok())
}

/// Exhaustive BFS deadlock & race model checker for the ordered 2-WG ping-pong ring over arbitrary
/// variable-step turn sequences (including empty `0`-step turns, odd turn counts, and both cluster
/// ranks when `cluster_ctas == 2`). Returns `Err` if a deadlock is found OR if `max_states` is
/// exceeded before exhausting the reachable frontier.
pub fn model_check_ping_pong(
    cfg: PingPongConfig,
    turn_k_steps: &[u32],
    max_states: usize,
) -> Result<usize, String> {
    if max_states == 0 {
        return Err("ping-pong BFS max_states must be positive".into());
    }
    let init = PingPongState::initial(cfg, turn_k_steps.to_vec())
        .map_err(|e| format!("invalid ping-pong config: {e:?}"))?;
    let active_ranks = cfg.active_ranks();
    let (r0_req, r1_req) = cfg.empty_arrival_counts();
    let req_arr = [r0_req, r1_req];
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(init.clone());
    queue.push_back(init);

    let mut actions = Vec::with_capacity(24);
    actions.push(PingPongAction::ProducerBeginStep);
    actions.push(PingPongAction::ProducerCredit { bytes: cfg.tx_bytes_per_step });
    for c in 0..2u32 {
        actions.push(PingPongAction::ConsumerWaitMmaOrder { consumer: c });
        actions.push(PingPongAction::ConsumerAcquireStep { consumer: c });
        actions.push(PingPongAction::ConsumerSignalMmaOrder { consumer: c });
        actions.push(PingPongAction::ConsumerRetireStep { consumer: c });
        for (r, &req) in req_arr.iter().enumerate().take(active_ranks) {
            // Test split peer arrivals (`1` then `1`) on every rank expecting 2 arrivals.
            actions.push(PingPongAction::ConsumerReleaseStep {
                consumer: c,
                rank: r as u32,
                arrivals: 1,
            });
            if req > 1 {
                actions.push(PingPongAction::ConsumerReleaseStep {
                    consumer: c,
                    rank: r as u32,
                    arrivals: req,
                });
            }
        }
        actions.push(PingPongAction::ConsumerWaitEpiOrder { consumer: c });
        actions.push(PingPongAction::ConsumerSignalEpiOrder { consumer: c });
    }

    while let Some(st) = queue.pop_front() {
        if is_ping_pong_terminal(&st) {
            continue;
        }
        let mut progressed = false;
        for &act in &actions {
            if let Ok(next) = step_ping_pong(st.clone(), act) {
                progressed = true;
                if !visited.contains(&next) {
                    if visited.len() >= max_states {
                        return Err(format!(
                            "ping-pong BFS state limit ({max_states}) exceeded before exhausting frontier"
                        ));
                    }
                    visited.insert(next.clone());
                    queue.push_back(next);
                }
            }
        }
        if !progressed {
            return Err(format!("ping-pong deadlock reached at state {st:?}"));
        }
    }
    Ok(visited.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_ring_protocol_check_across_wraps() {
        for stages in 1..=4u8 {
            let tiles = 2 * u64::from(stages) + 3;
            let states = model_check_ring_protocol(stages, tiles).unwrap();
            assert!(states > stages as usize);
        }
    }

    #[test]
    fn exhaustive_multi_consumer_inflight_ring_wraps_and_drains() {
        for &(stages, consumers, in_flight, tiles) in &[
            (2u8, 2u8, 0u8, 5u64),
            (2u8, 2u8, 1u8, 5u64),
            (3u8, 2u8, 1u8, 6u64),
            (3u8, 2u8, 2u8, 6u64),
        ] {
            let states =
                model_check_multi_consumer_inflight_ring(stages, consumers, in_flight, tiles)
                    .unwrap();
            assert!(states > 20);
        }
    }

    #[test]
    fn exhaustive_2cta_tmem_protocol_with_byte_credits_is_race_and_deadlock_free() {
        let states = model_check_2cta_tmem_protocol().unwrap();
        assert!(states >= 15);
    }

    /// Every set of masked tiles of six drains. A tile past the 64th is masked as any other, which no fill is in flight
    /// for, so its trace has fewer states than the same unmasked; a tile past the trace is refused.
    #[test]
    fn exhaustive_masked_participant_barrier_drain_all_masks() {
        for stages in [2u8, 3u8] {
            for mask in 0u64..64 {
                let masked: Vec<u64> = (0..6).filter(|tile| mask >> tile & 1 == 1).collect();
                let states = model_check_masked_participant_drain(stages, 6, &masked).unwrap();
                assert!(states >= 7);
            }
        }
        let unmasked = model_check_masked_participant_drain(2, 66, &[]).unwrap();
        assert!(model_check_masked_participant_drain(2, 66, &[64]).unwrap() < unmasked);
        assert!(model_check_masked_participant_drain(2, 66, &[66]).is_err());
    }

    #[test]
    fn exhaustive_gradient_remat_barrier_multi_consumer_safe() {
        for stages in [1u8, 2u8] {
            let states = model_check_gradient_remat_barrier(stages, 4).unwrap();
            assert!(states > 20);
        }
    }

    #[test]
    fn production_lts_enforces_proxy_fence_and_constructive_progress() {
        let cfg = RingLtsConfig {
            stages: 3,
            consumers: 2,
            in_flight: 1,
            total_tiles: 10,
            tx_bytes_per_tile: 32768,
            cluster_ctas: 2,
            multicast_mask: 0x3,
            cta_group: 2,
            uses_tmem: true,
            tmem_columns: 256,
        };
        let mut st = RingLtsState::initial(cfg).unwrap();
        // Cannot begin fill before TMEM alloc + relinquish + ProxyFence.
        assert_eq!(
            step_ring_lts(st.clone(), ProtocolAction::ProducerBeginFill { masked: false }),
            Err(ProtocolError::TmemNotReady)
        );
        // Drive constructively to termination using `next_enabled_action` with alternating masks.
        let mut steps = 0usize;
        while !is_terminal(&st) {
            let act = next_enabled_action(&st, steps.is_multiple_of(3)).expect("must make progress");
            st = step_ring_lts(st, act).expect("constructive action must succeed");
            steps += 1;
            assert!(steps < 500, "progress must terminate quickly");
        }
        assert!(is_terminal(&st));
        assert!(next_enabled_action(&st, false).is_none());
    }

    #[test]
    fn production_lts_catches_generic_write_without_proxy_fence_and_missing_peer_release() {
        let cfg = RingLtsConfig {
            stages: 2,
            consumers: 1,
            in_flight: 0,
            total_tiles: 2,
            tx_bytes_per_tile: 0,
            cluster_ctas: 2,
            multicast_mask: 0x3,
            cta_group: 2,
            uses_tmem: true,
            tmem_columns: 128,
        };
        let mut st = RingLtsState::initial(cfg).unwrap();
        st = step_ring_lts(st, ProtocolAction::TmemAlloc { columns: 128 }).unwrap();
        st = step_ring_lts(st, ProtocolAction::TmemRelinquishPermit).unwrap();
        st = step_ring_lts(st, ProtocolAction::ProxyFence).unwrap();
        st = step_ring_lts(st, ProtocolAction::ProducerBeginFill { masked: false }).unwrap();
        st = step_ring_lts(st, ProtocolAction::AsyncCopyCredit { bytes: 0 }).unwrap();
        // Generic SMEM write dirties slot 0: consumer acquire MUST fail until ProxyFence!
        st = step_ring_lts(st, ProtocolAction::GenericSmemWrite { slot: 0 }).unwrap();
        assert_eq!(
            step_ring_lts(
                st.clone(),
                ProtocolAction::ConsumerAcquire {
                    consumer: 0,
                    masked: false
                }
            ),
            Err(ProtocolError::MissingProxyFence(0))
        );
        st = step_ring_lts(st, ProtocolAction::ProxyFence).unwrap();
        st = step_ring_lts(
            st,
            ProtocolAction::ConsumerAcquire {
                consumer: 0,
                masked: false,
            },
        )
        .unwrap();
        st = step_ring_lts(st, ProtocolAction::ConsumerWaitGroupRetire { consumer: 0 }).unwrap();
        st = step_ring_lts(st, ProtocolAction::ConsumerRelease { consumer: 0 }).unwrap();
        // Tile 1 masked drain.
        st = step_ring_lts(st, ProtocolAction::ProducerBeginFill { masked: true }).unwrap();
        st = step_ring_lts(
            st,
            ProtocolAction::ConsumerAcquire {
                consumer: 0,
                masked: true,
            },
        )
        .unwrap();
        st = step_ring_lts(st, ProtocolAction::ConsumerWaitGroupRetire { consumer: 0 }).unwrap();
        st = step_ring_lts(st, ProtocolAction::ConsumerRelease { consumer: 0 }).unwrap();
        // Dealloc without 2-CTA TmemPeerRelease MUST fail!
        assert_eq!(
            step_ring_lts(st.clone(), ProtocolAction::TmemDealloc { columns: 128 }),
            Err(ProtocolError::TmemMissingPeerRelease)
        );
        st = step_ring_lts(st, ProtocolAction::TmemPeerRelease).unwrap();
        st = step_ring_lts(st, ProtocolAction::TmemDealloc { columns: 128 }).unwrap();
        assert!(is_terminal(&st));
    }

    #[test]
    fn model_checker_rejects_invalid_inflight_and_zero_stages() {
        assert!(model_check_ring_protocol(0, 4).is_err());
        assert!(model_check_multi_consumer_inflight_ring(2, 2, 2, 6).is_err());
        assert!(model_check_multi_consumer_inflight_ring(2, 0, 0, 6).is_err());
    }

    #[test]
    fn ordered_ping_pong_protocol_verifies_variable_tgmm_zero_experts_odd_turns_and_multicast() {
        // 1. Odd final turns, zero-length experts, unequal adjacent splits, multiple ring wraps,
        //    both peer-sliced (2,2) and leader-only (2,1) cluster multicast, and private vs shared EPI.
        let cases: &[(&str, PingPongConfig, &[u32])] = &[
            (
                "odd_turns_shared_epi_mcast_2_2",
                PingPongConfig {
                    stages: 3,
                    in_flight: 1,
                    cluster_ctas: 2,
                    peer_sliced_b: true,
                    private_epi_banks: false,
                    tx_bytes_per_step: 16_384,
                },
                &[4, 4, 4],
            ),
            (
                "zero_length_experts_and_unequal_splits",
                PingPongConfig {
                    stages: 3,
                    in_flight: 1,
                    cluster_ctas: 2,
                    peer_sliced_b: false,
                    private_epi_banks: false,
                    tx_bytes_per_step: 8_192,
                },
                &[3, 0, 5, 0, 2],
            ),
            (
                "private_epi_banks_overlap_unequal_wraps",
                PingPongConfig {
                    stages: 3,
                    in_flight: 1,
                    cluster_ctas: 1,
                    peer_sliced_b: false,
                    private_epi_banks: true,
                    tx_bytes_per_step: 4_096,
                },
                &[1, 7, 2, 5, 3],
            ),
            (
                "leading_empty_experts",
                PingPongConfig {
                    stages: 2,
                    in_flight: 0,
                    cluster_ctas: 2,
                    peer_sliced_b: true,
                    private_epi_banks: false,
                    tx_bytes_per_step: 4_096,
                },
                &[0, 0, 3, 0],
            ),
        ];
        for &(label, cfg, turns) in cases {
            let mut st = PingPongState::initial(cfg, turns.to_vec()).expect(label);
            let mut steps = 0usize;
            while let Some(act) = next_ping_pong_action(&st) {
                st = step_ping_pong(st, act).expect(label);
                steps += 1;
                assert!(steps < 1000, "{label}: trace failed to terminate");
            }
            assert!(is_ping_pong_terminal(&st), "{label}: must reach terminal state");
        }
        // Exhaustive BFS over both cluster ranks (must explore entire reachable frontier without truncation).
        let bfs_cases: &[(&str, PingPongConfig, &[u32])] = &[
            (
                "odd_turns_mcast_2_2_exhaustive",
                PingPongConfig {
                    stages: 2,
                    in_flight: 1,
                    cluster_ctas: 2,
                    peer_sliced_b: true,
                    private_epi_banks: false,
                    tx_bytes_per_step: 16_384,
                },
                &[2, 2, 1],
            ),
            (
                "zero_experts_mcast_2_1_exhaustive",
                PingPongConfig {
                    stages: 2,
                    in_flight: 0,
                    cluster_ctas: 2,
                    peer_sliced_b: false,
                    private_epi_banks: false,
                    tx_bytes_per_step: 8_192,
                },
                &[2, 0, 2],
            ),
            (
                "private_epi_1cta_exhaustive",
                PingPongConfig {
                    stages: 3,
                    in_flight: 1,
                    cluster_ctas: 1,
                    peer_sliced_b: false,
                    private_epi_banks: true,
                    tx_bytes_per_step: 4_096,
                },
                &[1, 3, 2],
            ),
        ];
        for &(label, cfg, turns) in bfs_cases {
            let states = model_check_ping_pong(cfg, turns, 65_536).expect(label);
            assert!(states > 10, "{label}: explored state count");
        }

        // Truncated BFS MUST return Err (never silent Ok).
        let trunc = model_check_ping_pong(cases[0].1, &[1, 1], 1);
        assert!(trunc.is_err(), "truncated BFS with max_states=1 must return Err, got {trunc:?}");

        // 2. Negative safety witness: WG1 cannot enter MMA before WG0 signals MMA order, both
        //    cluster ranks must release (asymmetric (2,1) rejects extra peer arrival and blocks
        //    EPI/reuse until peer releases), and WG1 cannot enter shared EPI before WG0 signals it.
        let cfg = PingPongConfig {
            stages: 2,
            in_flight: 0,
            cluster_ctas: 2,
            peer_sliced_b: false,
            private_epi_banks: false,
            tx_bytes_per_step: 4_096,
        };
        assert_eq!(cfg.empty_arrival_counts(), (2, 1));
        let st = PingPongState::initial(cfg, vec![1, 1]).unwrap();
        assert_eq!(
            step_ping_pong(st.clone(), PingPongAction::ConsumerWaitMmaOrder { consumer: 1 }),
            Err(ProtocolError::ReadBeforeReady(1))
        );
        // WG0 completes MMA (signals MMA order BEFORE retiring/releasing its step!), enabling WG1 MMA!
        let st = step_ping_pong(st, PingPongAction::ProducerBeginStep).unwrap();
        let st = step_ping_pong(st, PingPongAction::ProducerCredit { bytes: 4_096 }).unwrap();
        let st = step_ping_pong(st, PingPongAction::ConsumerWaitMmaOrder { consumer: 0 }).unwrap();
        let st = step_ping_pong(st, PingPongAction::ConsumerAcquireStep { consumer: 0 }).unwrap();
        let st = step_ping_pong(st, PingPongAction::ConsumerSignalMmaOrder { consumer: 0 }).unwrap();
        // WG1 can now acquire MMA order while WG0 is still draining its step!
        let st = step_ping_pong(st, PingPongAction::ConsumerWaitMmaOrder { consumer: 1 }).unwrap();
        // WG0 retires and releases leader rank 0 (needs 2 arrivals) while peer rank 1 needs 1 arrival.
        let st = step_ping_pong(st, PingPongAction::ConsumerRetireStep { consumer: 0 }).unwrap();
        let st = step_ping_pong(st, PingPongAction::ConsumerReleaseStep { consumer: 0, rank: 0, arrivals: 1 }).unwrap();
        assert_eq!(st.consumers[0].released_in_turn, [0, 0]);
        let st = step_ping_pong(st, PingPongAction::ConsumerReleaseStep { consumer: 0, rank: 0, arrivals: 1 }).unwrap();
        assert_eq!(st.consumers[0].released_in_turn, [1, 0]);
        // Peer rank 1 has not released yet -> EPI order MUST still block, and over-arriving rank 1 fails!
        assert_eq!(
            step_ping_pong(st.clone(), PingPongAction::ConsumerWaitEpiOrder { consumer: 0 }),
            Err(ProtocolError::ConsumerReleaseBeforeRetire(0))
        );
        assert_eq!(
            step_ping_pong(st.clone(), PingPongAction::ConsumerReleaseStep { consumer: 0, rank: 1, arrivals: 2 }),
            Err(ProtocolError::AsyncBytesInvalid)
        );
        let st = step_ping_pong(st, PingPongAction::ConsumerReleaseStep { consumer: 0, rank: 1, arrivals: 1 }).unwrap();
        assert_eq!(st.consumers[0].released_in_turn, [1, 1]);
        // WG0 acquires EPI order; WG1 cannot acquire shared EPI until WG0 signals it.
        let st = step_ping_pong(st, PingPongAction::ConsumerWaitEpiOrder { consumer: 0 }).unwrap();
        assert_eq!(
            step_ping_pong(st, PingPongAction::ConsumerWaitEpiOrder { consumer: 1 }),
            Err(ProtocolError::ConsumerReleaseBeforeRetire(1))
        );

        // 3. Partial-credit and partial-release progress witness: `next_ping_pong_action` must
        //    offer remaining bytes/arrivals rather than stalling on full-step amounts.
        let mut p_st = PingPongState::initial(cfg, vec![1]).unwrap();
        p_st = step_ping_pong(p_st, PingPongAction::ProducerBeginStep).unwrap();
        p_st = step_ping_pong(p_st, PingPongAction::ProducerCredit { bytes: 2_048 }).unwrap();
        p_st = step_ping_pong(p_st, PingPongAction::ConsumerWaitMmaOrder { consumer: 0 }).unwrap();
        assert_eq!(
            next_ping_pong_action(&p_st),
            Some(PingPongAction::ProducerCredit { bytes: 2_048 }),
            "next_ping_pong_action must complete remaining 2048B after partial credit"
        );
        p_st = step_ping_pong(p_st, PingPongAction::ProducerCredit { bytes: 2_048 }).unwrap();
        p_st = step_ping_pong(p_st, PingPongAction::ConsumerAcquireStep { consumer: 0 }).unwrap();
        p_st = step_ping_pong(p_st, PingPongAction::ConsumerSignalMmaOrder { consumer: 0 }).unwrap();
        p_st = step_ping_pong(p_st, PingPongAction::ConsumerRetireStep { consumer: 0 }).unwrap();
        p_st = step_ping_pong(
            p_st,
            PingPongAction::ConsumerReleaseStep { consumer: 0, rank: 0, arrivals: 1 },
        )
        .unwrap();
        assert_eq!(
            next_ping_pong_action(&p_st),
            Some(PingPongAction::ConsumerReleaseStep { consumer: 0, rank: 0, arrivals: 1 }),
            "next_ping_pong_action must complete remaining 1 arrival after partial release"
        );
        while !is_ping_pong_terminal(&p_st) {
            let act = next_ping_pong_action(&p_st).expect("partial-progress state must stay live");
            p_st = step_ping_pong(p_st, act).unwrap();
        }
    }
}
