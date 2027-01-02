//! Step loops that keep a ring of operand stages loading while tensor cores use the others
//! (`#![forbid(unsafe_code)]`).
//!
//! - [`emit_split_ring`]: one thread loads, a thread of another warp multiplies, and the block waits for the
//!   last product. The loader waits only for the product that frees its stage, the multiplier only for its
//!   operands, so loads and `tcgen05` products both overlap.
//! - [`emit_producer`]: the loading half of the same on Hopper, where a warpgroup of its own loads.
//! - [`emit_shared_ring`]: all threads load and multiply (`mma.sync`, or `cp.async` operands). The first
//!   stages are loaded before the loop, and each step refills the stage it used.
//!
//! All loops keep the step in `%r_kidx`, its stage in `%r_stage` and the stage's address in `%r_sbase`;
//! the kernel declares its registers through [`with_ring_registers`].

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::cute::sync::{
    Scope, emit_bar_sync, emit_cluster_peer_mbar_arrive, emit_elect_sync, emit_elected_region,
    emit_ring_advance,
    emit_tmem_dealloc, emit_tmem_sync_barrier, emit_warp_sync,
};
use crate::codegen::gemm::epilogue::emit_slot_release;
use crate::codegen::gemm::plan::GemmLaunchPlan;
use crate::codegen::gemm::ring::{Arrival, Fetched, WsRing};
use crate::codegen::gemm::staging::{FETCH_LANES, Staging};
use crate::codegen::ir::{PtxRegDecl, PtxType};
use crate::codegen::sync_check::Ring;

/// A ring of operand stages at the start of shared memory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepRing<'a> {
    pub(crate) stages: u32,
    pub(crate) stage_stride: u32,
    /// Register holding the number of steps, at least 1.
    pub(crate) steps: &'a str,
    /// Register holding the address of the first stage.
    pub(crate) smem: &'a str,
    /// Whether there can be more steps than stages. If not, no stage is loaded a second time.
    pub(crate) refills: bool,
}

/// How a step's operands arrive.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Copies<'a> {
    /// One thread (`%p_t0`) issues TMA loads that complete the stage's barrier: the first of them at
    /// `bars`, the current stage's in `bar`.
    Tma { bars: &'a str, bar: &'a str },
    /// Elected TMA loads paired with ordinary per-thread scalar loads (e.g. tiny 256 B `[B, T, Hv]`
    /// vectors whose stride cannot satisfy 16-byte TMA alignment). `load` runs on all threads and
    /// wraps its TMA issue in `emit_elected_tma_issue`; when `async_scalar` is true, the scalar
    /// loads issue `cp.async` (committed per ring step and drained via `cp.async.wait_group` beside
    /// the mbarrier wait), eliminating synchronous HBM refill stalls.
    TmaWithScalar { bars: &'a str, bar: &'a str, async_scalar: bool },
    /// Every thread issues `cp.async`. `tensor_cores` read the stages through the asynchronous proxy.
    CpAsync { tensor_cores: bool },
    /// Every thread fills the stage with synchronous global loads and shared stores (`stages == 1`,
    /// e.g. widened mixed-IO tiles where hardware `cp.async` cannot convert element widths).
    Sync,
}

/// Barriers of an [`emit_split_ring`]: registers with the address of the first of each kind.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SplitBarriers<'a> {
    /// A stage's operands arrived; the current stage's barrier is kept in `%r_tma_bar`.
    pub(crate) loaded: &'a str,
    /// The products read a stage; the current stage's barrier is kept in `%r_mma_bar`.
    pub(crate) freed: &'a str,
    /// The last product finished.
    pub(crate) done: &'a str,
    /// Set where a pair of CTAs multiplies as one (`cta_group::2`).
    pub(crate) pair: Option<Pair<'a>>,
}

/// A cluster of two CTAs that each load half of the operands; the leader, rank 0, multiplies them all. In
/// the leader `loaded` counts two arrivals: its own loads and those of the other CTA.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pair<'a> {
    /// Predicate that holds in the leader.
    pub(crate) leads: &'a str,
    /// 16-bit register with the mask of both CTAs.
    pub(crate) both: &'a str,
}

/// Emits code given the register that holds its step and a suffix that keeps its labels apart.
pub(crate) type EmitLoad<'e, B> = &'e dyn Fn(&mut B, &str, &str);

/// Issues a ring step's loads given the register that holds its step, the slot's base and the barrier they complete.
pub(crate) type EmitIssue<'e> = &'e dyn Fn(&mut ins::PtxBody, &str, &str, &str);

/// A kernel's registers and those the loops add to them.
pub(crate) fn with_ring_registers(mut kernels: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
    kernels.extend([
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_ring_skip", "%p_ring_mma", "%p_ring_last", "%p_ring_live"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_ring_step", "%r_ring_bar", "%r_ring_next", "%r_turn", "%r_done"],
        ),
        PtxRegDecl::named(PtxType::U64, &["%rd_ring_peer"]),
    ]);
    kernels
}

fn emit_spin(body: &mut impl ins::EmitPtx, label: &str, bar: &str, parity: crate::codegen::inst::Operand, scope: Scope) {
    crate::codegen::cute::schedule::builder::emit_mbar_wait(body, label, "%p_wait", bar, parity, scope == Scope::Cluster);
}

impl StepRing<'_> {
    pub(crate) fn emit_stage_address(&self, body: &mut impl ins::EmitPtx) {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sbase", [vreg_op("%r_stage"), imm(self.stage_stride.into()), vreg_op(self.smem)]));
    }

    fn emit_stage(&self, body: &mut impl ins::EmitPtx, copies: Copies<'_>) {
        self.emit_stage_address(body);
        if let Copies::Tma { bars, bar } | Copies::TmaWithScalar { bars, bar, .. } = copies {
            body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_stage"), imm(3)]));
            body.emit(Line::scalar(Alu::AddU32, bar, [vreg_op(bars), vreg_op("%r_boff")]));
        }
    }

    /// Loads step `%r_ring_step`, if there is one, into the current stage.
    fn emit_load<B: ins::EmitPtx>(&self, body: &mut B, copies: Copies<'_>, load: EmitLoad<'_, B>, suffix: &str) {
        let done = format!("L_LOADED_{suffix}");
        let issue = |body: &mut B| {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_ring_skip", [vreg_op("%r_ring_step"), vreg_op(self.steps)]));
            body.emit(Line::guarded("%p_ring_skip", true, Typed::Bra { target: done.to_string() }));
            load(body, "%r_ring_step", suffix);
        };
        if matches!(copies, Copies::Tma { .. }) {
            body.emit(Line::scalar(Alu::MovU32, "%r_ring_next", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
            emit_elected_region(body, "%p_ring_skip", &done, false, "%r_ring_next", issue);
        } else {
            issue(body);
            body.emit(Line::Label(done.to_string()));
        }
        if matches!(copies, Copies::CpAsync { .. } | Copies::TmaWithScalar { async_scalar: true, .. }) {
            // Also where there was nothing to load, so that a count of groups is a count of steps.
            body.emit(Line::instruction(Typed::CpAsyncCommit));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_ring_step", [vreg_op("%r_ring_step"), imm(1)]));
    }

    /// Loads step `%r_ring_step` into the stage just used, where there can be one (its labels tagged `tag`).
    fn emit_refill<B: ins::EmitPtx>(&self, body: &mut B, copies: Copies<'_>, load: EmitLoad<'_, B>, tag: &str) {
        if self.refills {
            self.emit_load(body, copies, load, &format!("NEXT{tag}"));
        } else if matches!(copies, Copies::CpAsync { .. } | Copies::TmaWithScalar { async_scalar: true, .. }) {
            // Each step waits for all groups but the last ones, so each still adds one.
            body.emit(Line::instruction(Typed::CpAsyncCommit));
        }
    }

    /// Loads the first steps, one into each stage, and moves to step 0.
    fn emit_prefill<B: ins::EmitPtx>(&self, body: &mut B, copies: Copies<'_>, load: EmitLoad<'_, B>) {
        body.emit(Line::scalar(Alu::MovU32, "%r_ring_step", [imm(0)]));
        body.emit(Line::Label("L_PREFILL".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_ring_step"), imm(self.stages.into())]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_PREFILLED".into() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [vreg_op("%r_ring_step")]));
        self.emit_stage(body, copies);
        self.emit_load(body, copies, load, "PRE");
        body.emit(Line::instruction(Typed::Bra { target: "L_PREFILL".into() }));
        body.emit(Line::Label("L_PREFILLED".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
    }

    /// Moves to the next step; the parity in `%r_par` flips as the ring wraps.
    pub(crate) fn emit_next_step(&self, body: &mut impl ins::EmitPtx) {
        emit_ring_advance(body, "%r_stage", "%r_par", "%p_wrap", self.stages);
        body.emit(Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(1)]));
    }
}

/// Emits the loop of the threads that put a step's rows in their place, once they have come, from
/// `%r_sg_tid` 0 on. The barriers at `loaded` say that a stage is there, those at `freed` that the products have read
/// it, and the loop leaves through `exit`.
fn emit_settler(
    body: &mut ins::PtxBody,
    ring: StepRing<'_>,
    staging: &Staging<'_>,
    (loaded, freed): (&str, &str),
    scope: Scope,
    exit: &str,
) {
    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sg_par", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
    body.emit(Line::Label("L_SETTLER_STEP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op(ring.steps)]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: exit.to_string() }));
    ring.emit_stage_address(body);
    body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_stage"), imm(3)]));
    staging.emit_await(body, "%r_sg_par", freed, scope == Scope::Cluster);
    staging.emit_settle(body, "%r_sbase", "%r_sg_tid", None);
    body.emit(Line::scalar(Alu::AddU32, "%r_sg_bar", [vreg_op(loaded), vreg_op("%r_boff")]));
    body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: "%r_sg_bar".into(), expect_tx: None }));
    emit_ring_advance(body, "%r_stage", "%r_sg_par", "%p_wrap", ring.stages);
    body.emit(Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_SETTLER_STEP".into() }));
}

/// The barrier that says a loader may write the stage `%r_boff / 8` again: that at `freed`, or where rows are fetched
/// that of their raw slot.
fn emit_free_bar<'a>(body: &mut ins::PtxBody, staging: &Staging<'_>, freed: &'a str) -> &'a str {
    if staging.waits_for_slots() {
        staging.emit_slot_bar(body);
        "%r_sg_bar"
    } else {
        freed
    }
}

/// Emits a `tcgen05` step loop with the loads on thread 0 and the products on thread 32. `product` issues
/// the products of step `%r_kidx` from stage `%r_sbase`; the loop commits them. Past it, the whole block
/// has seen the last product finish. Where TMA cannot load the operands, `staging` has them all: warp 0 fetches
/// their rows in place of `load`, and warps 2 and 3 put them in their place.
pub(crate) fn emit_split_ring(
    body: &mut ins::PtxBody,
    ring: StepRing<'_>,
    bars: SplitBarriers<'_>,
    staging: &Staging<'_>,
    load: EmitLoad<'_, ins::PtxBody>,
    product: &dyn Fn(&mut ins::PtxBody),
) {
    let emit_stage = |body: &mut ins::PtxBody| {
        ring.emit_stage_address(body);
        body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_stage"), imm(3)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_bar", [vreg_op(bars.loaded), vreg_op("%r_boff")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_mma_bar", [vreg_op(bars.freed), vreg_op("%r_boff")]));
    };
    let start = |body: &mut ins::PtxBody, parity: u32| {
        body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(parity.into())]));
        body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
    };
    let scope = if bars.pair.is_some() { Scope::Cluster } else { Scope::Cta };
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_ring_mma", [vreg_op("%r_tid"), imm(32)]));
    if staging.is_empty() {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_ring_skip", [vreg_op("%r_tid"), imm(32)]));
        body.emit(Line::guarded("%p_ring_skip", false, Typed::Bra { target: "L_LOADER".into() }));
        body.emit(Line::guarded("%p_ring_mma", false, Typed::Bra { target: "L_MULTIPLIER".into() }));
        body.emit(Line::instruction(Typed::Bra { target: "L_RING_JOIN".into() }));
    } else {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_ring_skip", [vreg_op("%r_tid"), imm(FETCH_LANES.into())]));
        body.emit(Line::guarded("%p_ring_skip", false, Typed::Bra { target: "L_LOADER".into() }));
        body.emit(Line::guarded("%p_ring_mma", false, Typed::Bra { target: "L_MULTIPLIER".into() }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_ring_skip", [vreg_op("%r_tid"), imm(64)]));
        body.emit(Line::guarded("%p_ring_skip", false, Typed::Bra { target: "L_RING_JOIN".into() }));
        body.emit(Line::scalar(Alu::SubU32, "%r_sg_tid", [vreg_op("%r_tid"), imm(64)]));
        emit_settler(body, ring, staging, (bars.loaded, bars.freed), scope, "L_RING_JOIN");
    }

    body.emit(Line::Label("L_LOADER".into()));
    if staging.is_empty() {
        emit_elect_sync(body, "%p_ring_skip");
        body.emit(Line::guarded("%p_ring_skip", true, Typed::Bra { target: "L_RING_JOIN".into() }));
    }
    // The first lap waits for no product, and the second for the products of phase 0.
    start(body, 1);
    body.emit(Line::Label("L_LOAD_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op(ring.steps)]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_RING_JOIN".into() }));
    emit_stage(body);
    if ring.refills {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_ring_skip", [vreg_op("%r_kidx"), imm(ring.stages.into())]));
        body.emit(Line::guarded("%p_ring_skip", false, Typed::Bra { target: "L_STAGE_FREE".into() }));
        let free_bar = emit_free_bar(body, staging, "%r_mma_bar");
        let free_scope = if staging.waits_for_slots() { Scope::Cta } else { scope };
        emit_spin(body, "L_SPIN_FREE", free_bar, vreg_op("%r_par"), free_scope);
        body.emit(Line::Label("L_STAGE_FREE".into()));
    }
    if staging.is_empty() {
        load(body, "%r_kidx", "");
    } else {
        staging.emit_fetch(body, "%r_kidx", ("0", "0"), "%r_sbase", "%r_tid");
    }
    ring.emit_next_step(body);
    body.emit(Line::instruction(Typed::Bra { target: "L_LOAD_LOOP".into() }));

    body.emit(Line::Label("L_MULTIPLIER".into()));
    start(body, 0);
    body.emit(Line::Label("L_K_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op(ring.steps)]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_RING_JOIN".into() }));
    emit_stage(body);
    emit_spin(body, "L_SPIN_LOADED", "%r_tma_bar", vreg_op("%r_par"), scope);
    if let Some(pair) = bars.pair {
        body.emit(Line::guarded(pair.leads, false, Typed::Bra { target: "L_MULTIPLY".into() }));
        emit_cluster_peer_mbar_arrive(body, "%r_tma_bar", 0, "%rd_ring_peer");
        body.emit(Line::instruction(Typed::Bra { target: "L_MULTIPLIED".into() }));
        body.emit(Line::Label("L_MULTIPLY".into()));
    }
    product(body);
    body.emit(Line::scalar(Alu::AddU32, "%r_ring_step", [vreg_op("%r_kidx"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_ring_last", [vreg_op("%r_ring_step"), vreg_op(ring.steps)]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_ring_bar", [vreg_op(bars.done), vreg_op("%r_mma_bar"), vreg_op("%p_ring_last")]));
    crate::codegen::cute::emit_tcgen05_commit(
        body, if bars.pair.is_some() { 2 } else { 1 }, None, "%r_ring_bar", bars.pair.map(|pair| pair.both),
    );
    if bars.pair.is_some() {
        body.emit(Line::Label("L_MULTIPLIED".into()));
    }
    ring.emit_next_step(body);
    body.emit(Line::instruction(Typed::Bra { target: "L_K_LOOP".into() }));

    body.emit(Line::Label("L_RING_JOIN".into()));
    emit_warp_sync(body, 0xffff_ffff);
    emit_spin(body, "L_SPIN_DONE", bars.done, imm(0), scope);
}

/// Emits what the producer warpgroup of a Hopper kernel that runs one tile does, walking the ring `ws` (the engine's):
/// thread 0 issues each step's TMA loads by `load` (given the step, the slot's base and its full barrier) once the
/// consumers free the slot, completing the `bytes` of transactions it expects (`WsRing::produce`). Where TMA cannot load
/// the operands, `staging` has them all: the fetching warp copies their rows to its raw slots (`WsRing::fetch_staged`),
/// and warps 2 and 3 move them into the stages (`WsRing::settle_staged`). The sides it walked are returned for the ring
/// check. Threads that are done leave through `L_PROD_EXIT`.
pub(crate) fn emit_producer(
    body: &mut ins::PtxBody,
    staging: &Staging<'_>,
    (ws, bytes): (WsRing<'_>, u32),
    load: EmitIssue<'_>,
) -> Vec<Ring> {
    if staging.is_empty() {
        body.emit_all([
            Line::scalar(Alu::SetpLtU32, "%p_wrap", [vreg_op("%r_tid"), imm(32)]),
            Line::guarded("%p_wrap", true, Typed::Bra { target: "L_PROD_EXIT".into() }),
        ]);
        emit_elect_sync(body, "%p_wrap");
        body.emit(Line::guarded("%p_wrap", true, Typed::Bra { target: "L_PROD_EXIT".into() }));
        WsRing::start(body);
        return vec![ws.produce(body, ("PROD", "L_PROD_K", "L_PROD_EXIT"), Arrival::Transactions(bytes), load)];
    }
    let raw = staging.raw_slots();
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_wrap", [vreg_op("%r_tid"), imm(FETCH_LANES.into())]));
    body.emit(Line::guarded("%p_wrap", false, Typed::Bra { target: "L_PROD".into() }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_wrap", [vreg_op("%r_tid"), imm(64)]));
    body.emit(Line::guarded("%p_wrap", false, Typed::Bra { target: "L_PROD_EXIT".into() }));
    body.emit(Line::scalar(Alu::SubU32, "%r_sg_tid", [vreg_op("%r_tid"), imm(64)]));
    WsRing::start(body);
    let settle = ws.settle_staged(body, ("SETTLE", "L_SETTLE_K", "L_PROD_EXIT"), raw, |body: &mut ins::PtxBody, _kidx: &str, sbase: &str| {
        staging.emit_moves(body, sbase, "%r_sg_tid", None);
    });
    body.emit(Line::Label("L_PROD".into()));
    WsRing::start(body);
    let fetch = ws.fetch_staged(body, ("PROD", "L_PROD_K", "L_PROD_EXIT"), raw, Fetched::<EmitIssue<'_>>::Alone,
        |body: &mut ins::PtxBody, kidx: &str, sbase: &str| {
            staging.emit_copies(body, kidx, ("0", "0"), sbase, "%r_tid");
        });
    vec![fetch, settle]
}

/// The most groups of `cp.async` copies `cp.async.wait_group` leaves on their way.
pub(crate) const CP_ASYNC_PENDING: u32 = 7;

/// The groups of `cp.async` copies a thread may leave on their way when it waits for all but its last `pending`:
/// `cp.async.wait_group` takes at most `CP_ASYNC_PENDING`, so a deeper ring waits for more of them, its stages all held.
const fn pending_groups(pending: u32) -> u32 {
    if pending < CP_ASYNC_PENDING { pending } else { CP_ASYNC_PENDING }
}

/// Emits a step loop all threads run. `step` multiplies step `%r_kidx` from stage `%r_sbase` and must have
/// finished reading the stage, and tensor memory, when it ends; `store` then writes what need not hold either
/// up. The loop leaves through `exit`.
pub(crate) fn emit_shared_ring<B: ins::EmitPtx>(
    body: &mut B,
    ring: StepRing<'_>,
    copies: Copies<'_>,
    exit: &str,
    load: EmitLoad<'_, B>,
    step: &dyn Fn(&mut B),
    store: &dyn Fn(&mut B),
) {
    ring.emit_prefill(body, copies, load);
    emit_ring_walk(body, ring, copies, ("", ring.steps, exit), load, (step, store));
}

/// Emits the steps of a walk of a shared ring, its labels tagged `tag`, until `%r_kidx` reaches `end`, then leaves through
/// `exit`: each waits for its stage, multiplies it (`step`), frees it, loads the step a ring ahead into it, writes what
/// holds neither up (`store`) and moves on.
fn emit_ring_walk<B: ins::EmitPtx>(
    body: &mut B,
    ring: StepRing<'_>,
    copies: Copies<'_>,
    (tag, end, exit): (&str, &str, &str),
    load: EmitLoad<'_, B>,
    (step, store): (&Emit<'_, B>, &Emit<'_, B>),
) {
    body.emit(Line::Label(format!("L_K_LOOP{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op(end)]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: exit.to_string() }));
    ring.emit_stage(body, copies);
    match copies {
        Copies::Tma { bar, .. } => emit_spin(body, &format!("L_SPIN_LOADED{tag}"), bar, vreg_op("%r_par"), Scope::Cta),
        Copies::TmaWithScalar { bar, async_scalar, .. } => {
            emit_spin(body, &format!("L_SPIN_LOADED{tag}"), bar, vreg_op("%r_par"), Scope::Cta);
            if async_scalar {
                body.emit(Line::instruction(Typed::CpAsyncWait { pending: pending_groups(ring.stages - 1) }));
            }
            emit_bar_sync(body, 0);
        }
        Copies::CpAsync { tensor_cores } => {
            body.emit(Line::instruction(Typed::CpAsyncWait { pending: pending_groups(ring.stages - 1) }));
            if tensor_cores {
                body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
            }
            emit_bar_sync(body, 0);
        }
        Copies::Sync => {
            emit_bar_sync(body, 0);
        }
    }
    step(body);
    // The stage changes hands between the proxies unless both sides use the same one.
    let crosses = match copies {
        Copies::Tma { .. } | Copies::TmaWithScalar { .. } => true,
        Copies::CpAsync { tensor_cores } => tensor_cores,
        Copies::Sync => false,
    };
    emit_slot_release(body, crosses);
    ring.emit_refill(body, copies, load, tag);
    store(body);
    ring.emit_next_step(body);
    body.emit(Line::instruction(Typed::Bra { target: format!("L_K_LOOP{tag}") }));
}

/// What emits a part of a kernel's body.
pub(crate) type Emit<'e, B> = dyn Fn(&mut B) + 'e;

/// `plan` for a kernel that runs one tile and exits, which never needs a second turn of tensor memory.
pub(crate) fn one_tile(
    req: crate::codegen::gemm::plan::GemmPlanRequest,
    plan: GemmLaunchPlan,
) -> GemmLaunchPlan {
    let tmem_columns = if plan.family.uses_tmem() {
        let scale_cols = crate::codegen::gemm::plan::block_scale_tmem_cols(req, plan.tile_n, plan.tile_k);
        crate::codegen::gemm::plan::single_turn_tmem_cols(plan.tile_n, scale_cols)
            .unwrap_or(plan.tmem_columns)
    } else {
        plan.tmem_columns
    };
    GemmLaunchPlan { tmem_columns, tmem_turns: 1, ..plan }
}

/// Frees tensor memory at `at` in `body`, right after the last load from it, so that the last stores do not
/// keep the next CTA from allocating. Warp 0 (`w0`) allocated it; a pair of CTAs frees it together.
pub(crate) fn insert_tmem_free(
    body: &mut Vec<Line>,
    at: usize,
    (tmem, columns): (&str, u32),
    cta_group: u32,
    w0: &str,
) {
    let mut free = Vec::<Line>::new();
    emit_tmem_free(&mut free, (tmem, columns), cta_group, w0);
    body.splice(at..at, free);
}

pub(crate) fn emit_tmem_free(
    free: &mut impl ins::EmitPtx, (tmem, columns): (&str, u32), cta_group: u32, w0: &str,
) {
    emit_tmem_sync_barrier(free, cta_group as u8);
    free.emit(Line::guarded(w0, true, Typed::Bra { target: "L_TMEM_FREED".into() }));
    emit_tmem_dealloc(free, cta_group as u8, tmem, columns, None);
    free.emit(Line::Label("L_TMEM_FREED".into()));
}
