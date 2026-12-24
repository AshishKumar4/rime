//! Step loops that keep a ring of operand stages loading while tensor cores use the others
//! (`#![forbid(unsafe_code)]`).
//!
//! - [`emit_split_ring`]: one thread loads, a thread of another warp multiplies, and the block waits for the
//!   last product. The loader waits only for the product that frees its stage, the multiplier only for its
//!   operands, so loads and `tcgen05` products both overlap.
//! - [`emit_producer`]: the loading half of the same on Hopper, where a warpgroup of its own loads.
//! - [`emit_shared_ring`]: all threads load and multiply (`mma.sync`, or `cp.async` operands). The first
//!   stages are loaded before the loop, and each step refills the stage it used.
//! - [`emit_overlapped_ring`]: all threads copy, and each step has two dependent `tcgen05` products. The first
//!   of the next step runs beside the second of this one.
//!
//! All loops keep the step in `%r_kidx`, its stage in `%r_stage` and the stage's address in `%r_sbase`;
//! the kernel declares its registers through [`with_ring_registers`].

use crate::codegen::gemm::epilogue::{emit_slot_release, emit_tmem_barrier};
use crate::codegen::gemm::plan::GemmLaunchPlan;
use crate::codegen::gemm::ring::{Arrival, WsRing};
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
    /// Every thread issues `cp.async`. `tensor_cores` read the stages through the asynchronous proxy.
    CpAsync { tensor_cores: bool },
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
pub(crate) type EmitLoad<'e> = &'e dyn Fn(&mut Vec<String>, &str, &str);

/// Issues a ring step's loads given the register that holds its step, the slot's base and the barrier they complete.
pub(crate) type EmitIssue<'e> = &'e dyn Fn(&mut Vec<String>, &str, &str, &str);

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

fn emit_spin(body: &mut Vec<String>, label: &str, bar: &str, parity: &str) {
    body.push(format!("{label}:"));
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [{bar}], {parity};"
    ));
    body.push(format!("@!%p_wait bra {label};"));
}

impl StepRing<'_> {
    pub(crate) fn emit_stage_address(&self, body: &mut Vec<String>) {
        body.push(format!(
            "mad.lo.u32 %r_sbase, %r_stage, {}, {};",
            self.stage_stride, self.smem
        ));
    }

    fn emit_stage(&self, body: &mut Vec<String>, copies: Copies<'_>) {
        self.emit_stage_address(body);
        if let Copies::Tma { bars, bar } = copies {
            body.push("shl.b32 %r_boff, %r_stage, 3;".into());
            body.push(format!("add.u32 {bar}, {bars}, %r_boff;"));
        }
    }

    /// Loads step `%r_ring_step`, if there is one, into the current stage.
    fn emit_load(&self, body: &mut Vec<String>, copies: Copies<'_>, load: EmitLoad<'_>, suffix: &str) {
        body.push(format!("setp.lt.u32 %p_ring_skip, %r_ring_step, {};", self.steps));
        if matches!(copies, Copies::Tma { .. }) {
            body.push("and.pred %p_ring_skip, %p_ring_skip, %p_t0;".into());
        }
        body.push(format!("@!%p_ring_skip bra L_LOADED_{suffix};"));
        load(body, "%r_ring_step", suffix);
        body.push(format!("L_LOADED_{suffix}:"));
        if matches!(copies, Copies::CpAsync { .. }) {
            // Also where there was nothing to load, so that a count of groups is a count of steps.
            body.push("cp.async.commit_group;".into());
        }
        body.push("add.u32 %r_ring_step, %r_ring_step, 1;".into());
    }

    /// Loads step `%r_ring_step` into the stage just used, where there can be one.
    fn emit_refill(&self, body: &mut Vec<String>, copies: Copies<'_>, load: EmitLoad<'_>) {
        if self.refills {
            self.emit_load(body, copies, load, "NEXT");
        } else if matches!(copies, Copies::CpAsync { .. }) {
            // Each step waits for all groups but the last ones, so each still adds one.
            body.push("cp.async.commit_group;".into());
        }
    }

    /// Loads the first steps, one into each stage, and moves to step 0.
    fn emit_prefill(&self, body: &mut Vec<String>, copies: Copies<'_>, load: EmitLoad<'_>) {
        body.push("mov.u32 %r_ring_step, 0;".into());
        body.push("L_PREFILL:".into());
        body.push(format!("setp.ge.u32 %p_kdone, %r_ring_step, {};", self.stages));
        body.push("@%p_kdone bra L_PREFILLED;".into());
        body.push("mov.u32 %r_stage, %r_ring_step;".into());
        self.emit_stage(body, copies);
        self.emit_load(body, copies, load, "PRE");
        body.push("bra L_PREFILL;".into());
        body.push("L_PREFILLED:".into());
        body.push("mov.u32 %r_stage, 0;".into());
        body.push("mov.u32 %r_par, 0;".into());
        body.push("mov.u32 %r_kidx, 0;".into());
    }

    /// Moves to the next step; the parity in `%r_par` flips as the ring wraps.
    pub(crate) fn emit_next_step(&self, body: &mut Vec<String>) {
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", self.stages));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    }
}

/// Emits the loop of the threads that put a step's rows in their place, once they have come, from
/// `%r_sg_tid` 0 on. The barriers at `loaded` say that a stage is there, those at `freed` that the products have read
/// it, and the loop leaves through `exit`.
fn emit_settler(
    body: &mut Vec<String>,
    ring: StepRing<'_>,
    staging: &Staging<'_>,
    (loaded, freed): (&str, &str),
    exit: &str,
) {
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_sg_par, 0;".into());
    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_SETTLER_STEP:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {};", ring.steps));
    body.push(format!("@%p_kdone bra {exit};"));
    ring.emit_stage_address(body);
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    staging.emit_await(body, "%r_sg_par", freed, "cta");
    staging.emit_settle(body, "%r_sbase", "%r_sg_tid", None);
    body.push(format!("add.u32 %r_sg_bar, {loaded}, %r_boff;"));
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_sg_bar];".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", ring.stages));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_sg_par, %r_sg_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_SETTLER_STEP;".into());
}

/// The barrier that says a loader may write the stage `%r_boff / 8` again: that at `freed`, or where rows are fetched
/// that of their raw slot.
fn emit_free_bar<'a>(body: &mut Vec<String>, staging: &Staging<'_>, freed: &'a str) -> &'a str {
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
    body: &mut Vec<String>,
    ring: StepRing<'_>,
    bars: SplitBarriers<'_>,
    staging: &Staging<'_>,
    load: EmitLoad<'_>,
    product: &dyn Fn(&mut Vec<String>),
) {
    let emit_stage = |body: &mut Vec<String>| {
        ring.emit_stage_address(body);
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push(format!("add.u32 %r_tma_bar, {}, %r_boff;", bars.loaded));
        body.push(format!("add.u32 %r_mma_bar, {}, %r_boff;", bars.freed));
    };
    let start = |body: &mut Vec<String>, parity: u32| {
        body.push("mov.u32 %r_stage, 0;".into());
        body.push(format!("mov.u32 %r_par, {parity};"));
        body.push("mov.u32 %r_kidx, 0;".into());
    };
    body.push("setp.eq.u32 %p_ring_mma, %r_tid, 32;".into());
    if staging.is_empty() {
        body.push("@%p_t0 bra L_LOADER;".into());
        body.push("@%p_ring_mma bra L_MULTIPLIER;".into());
        body.push("bra L_RING_JOIN;".into());
    } else {
        body.push(format!("setp.lt.u32 %p_ring_skip, %r_tid, {FETCH_LANES};"));
        body.push("@%p_ring_skip bra L_LOADER;".into());
        body.push("@%p_ring_mma bra L_MULTIPLIER;".into());
        body.push("setp.lt.u32 %p_ring_skip, %r_tid, 64;".into());
        body.push("@%p_ring_skip bra L_RING_JOIN;".into());
        body.push("sub.u32 %r_sg_tid, %r_tid, 64;".into());
        emit_settler(body, ring, staging, (bars.loaded, bars.freed), "L_RING_JOIN");
    }

    body.push("L_LOADER:".into());
    // The first lap waits for no product, and the second for the products of phase 0.
    start(body, 1);
    body.push("L_LOAD_LOOP:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {};", ring.steps));
    body.push("@%p_kdone bra L_RING_JOIN;".into());
    emit_stage(body);
    body.push(format!("setp.lt.u32 %p_ring_skip, %r_kidx, {};", ring.stages));
    body.push("@%p_ring_skip bra L_STAGE_FREE;".into());
    let free_bar = emit_free_bar(body, staging, "%r_mma_bar");
    emit_spin(body, "L_SPIN_FREE", free_bar, "%r_par");
    body.push("L_STAGE_FREE:".into());
    if staging.is_empty() {
        load(body, "%r_kidx", "");
    } else {
        staging.emit_fetch(body, "%r_kidx", ("0", "0"), "%r_sbase", "%r_tid");
    }
    ring.emit_next_step(body);
    body.push("bra L_LOAD_LOOP;".into());

    body.push("L_MULTIPLIER:".into());
    start(body, 0);
    body.push("L_K_LOOP:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {};", ring.steps));
    body.push("@%p_kdone bra L_RING_JOIN;".into());
    emit_stage(body);
    emit_spin(body, "L_SPIN_LOADED", "%r_tma_bar", "%r_par");
    if let Some(pair) = bars.pair {
        body.push(format!("@{} bra L_MULTIPLY;", pair.leads));
        body.push("cvt.u64.u32 %rd_ring_peer, %r_tma_bar;".into());
        body.push("mapa.shared::cluster.u64 %rd_ring_peer, %rd_ring_peer, 0;".into());
        body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_ring_peer];".into());
        body.push("bra L_MULTIPLIED;".into());
        body.push("L_MULTIPLY:".into());
    }
    product(body);
    body.push("add.u32 %r_ring_step, %r_kidx, 1;".into());
    body.push(format!("setp.eq.u32 %p_ring_last, %r_ring_step, {};", ring.steps));
    body.push(format!("selp.u32 %r_ring_bar, {}, %r_mma_bar, %p_ring_last;", bars.done));
    if let Some(pair) = bars.pair {
        body.push(format!(
            "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_ring_bar], {};",
            pair.both
        ));
        body.push("L_MULTIPLIED:".into());
    } else {
        body.push(
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_ring_bar];"
                .into(),
        );
    }
    ring.emit_next_step(body);
    body.push("bra L_K_LOOP;".into());

    body.push("L_RING_JOIN:".into());
    body.push("bar.warp.sync 0xffffffff;".into());
    emit_spin(body, "L_SPIN_DONE", bars.done, "0");
}

/// Emits what the producer warpgroup of a Hopper kernel that runs one tile does: thread 0 walks the ring `ws` (the
/// engine's, `WsRing::produce`), each step's TMA loads issued by `load` (given the step, the slot's base and its full
/// barrier) once the consumers free the slot, completing the `bytes` of transactions it expects; the side it walked
/// is returned for the ring check. Where TMA cannot load the operands, `staging` has them all: warp 0 fetches their
/// rows, and warps 2 and 3 put them in their place, on barriers of their own (no side returned). Threads that are
/// done leave through `L_PROD_EXIT`.
pub(crate) fn emit_producer(
    body: &mut Vec<String>,
    ring: StepRing<'_>,
    staging: &Staging<'_>,
    (ws, bytes): (WsRing<'_>, u32),
    load: EmitIssue<'_>,
) -> Option<Ring> {
    if staging.is_empty() {
        body.push("@!%p_t0 bra L_PROD_EXIT;".into());
        WsRing::start(body);
        return Some(ws.produce(body, ("PROD", "L_PROD_K", "L_PROD_EXIT"), Arrival::Transactions(bytes), load));
    }
    body.push(format!("setp.lt.u32 %p_wrap, %r_tid, {FETCH_LANES};"));
    body.push("@%p_wrap bra L_PROD;".into());
    body.push("setp.lt.u32 %p_wrap, %r_tid, 64;".into());
    body.push("@%p_wrap bra L_PROD_EXIT;".into());
    body.push("sub.u32 %r_sg_tid, %r_tid, 64;".into());
    emit_settler(body, ring, staging, ("%r_full_bars", "%r_empty_bars"), "L_PROD_EXIT");
    body.push("L_PROD:".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_epar, 0;".into());
    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_PROD_K:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {};", ring.steps));
    body.push("@%p_kdone bra L_PROD_EXIT;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_fbar, %r_full_bars, %r_boff;".into());
    body.push("add.u32 %r_ebar, %r_empty_bars, %r_boff;".into());
    body.push(format!("setp.lt.u32 %p_pre, %r_kidx, {};", ring.stages));
    body.push("@%p_pre bra L_STAGE_FREE;".into());
    let free_bar = emit_free_bar(body, staging, "%r_ebar");
    emit_spin(body, "L_SPIN_EMPTY", free_bar, "%r_epar");
    body.push("L_STAGE_FREE:".into());
    ring.emit_stage_address(body);
    staging.emit_fetch(body, "%r_kidx", ("0", "0"), "%r_sbase", "%r_tid");
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", ring.stages));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push(format!("setp.ge.u32 %p_not_pre, %r_kidx, {};", ring.stages));
    body.push("and.pred %p_flip, %p_wrap, %p_not_pre;".into());
    body.push("@%p_flip xor.b32 %r_epar, %r_epar, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_PROD_K;".into());
    None
}

/// The groups of `cp.async` copies a thread may leave on their way when it waits for all but its last `pending`:
/// `cp.async.wait_group` takes at most 7, so a deeper ring waits for more of them, its stages all held.
const fn pending_groups(pending: u32) -> u32 {
    if pending < 7 { pending } else { 7 }
}

/// Emits a step loop all threads run. `step` multiplies step `%r_kidx` from stage `%r_sbase` and must have
/// finished reading the stage, and tensor memory, when it ends; `store` then writes what need not hold either
/// up. The loop leaves through `exit`.
pub(crate) fn emit_shared_ring(
    body: &mut Vec<String>,
    ring: StepRing<'_>,
    copies: Copies<'_>,
    exit: &str,
    load: EmitLoad<'_>,
    step: &dyn Fn(&mut Vec<String>),
    store: &dyn Fn(&mut Vec<String>),
) {
    ring.emit_prefill(body, copies, load);
    body.push("L_K_LOOP:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {};", ring.steps));
    body.push(format!("@%p_kdone bra {exit};"));
    ring.emit_stage(body, copies);
    match copies {
        Copies::Tma { bar, .. } => emit_spin(body, "L_SPIN_LOADED", bar, "%r_par"),
        Copies::CpAsync { tensor_cores } => {
            body.push(format!("cp.async.wait_group {};", pending_groups(ring.stages - 1)));
            if tensor_cores {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
        }
    }
    step(body);
    // The stage changes hands between the proxies unless both sides use the same one.
    let crosses = match copies {
        Copies::Tma { .. } => true,
        Copies::CpAsync { tensor_cores } => tensor_cores,
    };
    emit_slot_release(body, crosses);
    ring.emit_refill(body, copies, load);
    store(body);
    ring.emit_next_step(body);
    body.push("bra L_K_LOOP;".into());
}

/// What a walk of an [`emit_shared_ring_walks`] does: its step, as in [`emit_shared_ring`], and what it does once its
/// steps are through.
pub(crate) type Walk<'e> = (&'e Emit<'e>, &'e Emit<'e>);

/// What emits a part of a kernel's body.
pub(crate) type Emit<'e> = dyn Fn(&mut Vec<String>) + 'e;

/// Emits step loops that all threads run one after another over one ring, of `each` steps apiece (a register): walk `w`
/// (`walks[w]`) takes steps `w·each..(w+1)·each` of the ring's `steps`, which loads the next walk's first steps while the
/// last of a walk still multiply, so that no stage idles between walks. Each step behaves as [`emit_shared_ring`]'s; past
/// the last walk the threads go on.
pub(crate) fn emit_shared_ring_walks(
    body: &mut Vec<String>,
    ring: StepRing<'_>,
    copies: Copies<'_>,
    each: &str,
    load: EmitLoad<'_>,
    walks: &[Walk<'_>],
) {
    ring.emit_prefill(body, copies, load);
    let crosses = match copies {
        Copies::Tma { .. } => true,
        Copies::CpAsync { tensor_cores } => tensor_cores,
    };
    for (w, (step, done)) in walks.iter().enumerate() {
        body.push(format!("mul.lo.u32 %r_walk_end, {each}, {};", w + 1));
        body.push(format!("L_K_LOOP_W{w}:"));
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_walk_end;".into());
        body.push(format!("@%p_kdone bra L_WALKED_{w};"));
        ring.emit_stage(body, copies);
        match copies {
            Copies::Tma { bar, .. } => emit_spin(body, &format!("L_SPIN_LOADED_W{w}"), bar, "%r_par"),
            Copies::CpAsync { tensor_cores } => {
                body.push(format!("cp.async.wait_group {};", pending_groups(ring.stages - 1)));
                if tensor_cores {
                    body.push("fence.proxy.async.shared::cta;".into());
                }
                body.push("bar.sync 0;".into());
            }
        }
        step(body);
        emit_slot_release(body, crosses);
        ring.emit_load(body, copies, load, &format!("NEXT_W{w}"));
        ring.emit_next_step(body);
        body.push(format!("bra L_K_LOOP_W{w};"));
        body.push(format!("L_WALKED_{w}:"));
        done(body);
    }
}

/// Registers with the addresses of the barriers an [`emit_overlapped_ring`]'s products complete. `%r_turn` holds the
/// phase of both; it is 0 once they are initialized, and a kernel that runs the loop again leaves it alone.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TurnBarriers<'a> {
    pub(crate) scored: &'a str,
    pub(crate) valued: &'a str,
}

/// What an [`emit_overlapped_ring`] does in a step.
#[derive(Clone, Copy)]
pub(crate) struct Turn<'e> {
    /// Issues the first products of the stage at `%r_sbase`, in thread 0.
    pub(crate) scores: &'e dyn Fn(&mut Vec<String>),
    /// Reads what they left in tensor memory for step `%r_kidx`, in all threads, and writes to shared memory
    /// what the second products read.
    pub(crate) weigh: &'e dyn Fn(&mut Vec<String>),
    /// Issues the second products of the stage at `%r_sbase`, in thread 0.
    pub(crate) values: &'e dyn Fn(&mut Vec<String>),
}

/// Emits a step loop all threads run, with `cp.async` operands and two dependent `tcgen05` products a step.
/// While the second products of a step run, its successor's first do, and the stages after that keep loading.
/// That takes three stages, or one for each step; with fewer the products run one after the other. Bit `s`
/// of register `live`, if given, is what `load` last found of stage `s`: whether it has anything to multiply. The
/// loop leaves through `exit` with all products read.
pub(crate) fn emit_overlapped_ring(
    body: &mut Vec<String>,
    ring: StepRing<'_>,
    bars: TurnBarriers<'_>,
    live: Option<&str>,
    exit: &str,
    load: EmitLoad<'_>,
    turn: Turn<'_>,
) {
    let copies = Copies::CpAsync { tensor_cores: true };
    let skip_idle = |body: &mut Vec<String>, stage: &str, to: &str| {
        if let Some(live) = live {
            body.push(format!("shr.u32 %r_ring_bar, {live}, {stage};"));
            body.push("and.b32 %r_ring_bar, %r_ring_bar, 1;".into());
            body.push("setp.ne.u32 %p_ring_live, %r_ring_bar, 0;".into());
            body.push(format!("@!%p_ring_live bra {to};"));
        }
    };
    let issue = |body: &mut Vec<String>, products: &dyn Fn(&mut Vec<String>), bar: &str, to: &str| {
        body.push(format!("@!%p_t0 bra {to};"));
        body.push("tcgen05.fence::after_thread_sync;".into());
        products(body);
        body.push(format!(
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [{bar}];"
        ));
    };
    if ring.stages == 1 || (ring.stages == 2 && ring.refills) {
        let step = |body: &mut Vec<String>| {
            skip_idle(body, "%r_stage", "L_TURNED");
            issue(body, turn.scores, bars.scored, "L_SPIN_SCORED");
            emit_spin(body, "L_SPIN_SCORED", bars.scored, "%r_turn");
            body.push("tcgen05.fence::after_thread_sync;".into());
            (turn.weigh)(body);
            body.push("tcgen05.fence::before_thread_sync;".into());
            emit_slot_release(body, true);
            issue(body, turn.values, bars.valued, "L_SPIN_VALUED");
            emit_spin(body, "L_SPIN_VALUED", bars.valued, "%r_turn");
            body.push("xor.b32 %r_turn, %r_turn, 1;".into());
            body.push("L_TURNED:".into());
        };
        emit_shared_ring(body, ring, copies, exit, load, &step, &|_| {});
        return;
    }
    // Waits until `pending` or fewer of this thread's loads are on their way, and then for the block.
    let arrive = |body: &mut Vec<String>, pending: u32| {
        body.push(format!("cp.async.wait_group {};", pending_groups(pending)));
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    };

    ring.emit_prefill(body, copies, load);
    arrive(body, ring.stages - 1);
    ring.emit_stage(body, copies);
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {};", ring.steps));
    body.push("@%p_kdone bra L_K_LOOP;".into());
    skip_idle(body, "%r_stage", "L_K_LOOP");
    issue(body, turn.scores, bars.scored, "L_K_LOOP");

    body.push("L_K_LOOP:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_kidx, {};", ring.steps));
    body.push(format!("@%p_kdone bra {exit};"));
    ring.emit_stage(body, copies);
    skip_idle(body, "%r_stage", "L_VALUES_RUN");
    emit_spin(body, "L_SPIN_SCORED", bars.scored, "%r_turn");
    body.push("tcgen05.fence::after_thread_sync;".into());
    (turn.weigh)(body);
    body.push("tcgen05.fence::before_thread_sync;".into());
    emit_slot_release(body, true);
    issue(body, turn.values, bars.valued, "L_VALUES_RUN");
    body.push("L_VALUES_RUN:".into());

    // The scores of the next step, from the stage after this one.
    arrive(body, ring.stages - 2);
    body.push("add.u32 %r_ring_next, %r_kidx, 1;".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_ring_next, {};", ring.steps));
    body.push("@%p_kdone bra L_SCORES_RUN;".into());
    body.push("add.u32 %r_ring_next, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_ring_next, {};", ring.stages));
    body.push("@%p_wrap mov.u32 %r_ring_next, 0;".into());
    skip_idle(body, "%r_ring_next", "L_SCORES_RUN");
    body.push(format!(
        "mad.lo.u32 %r_sbase, %r_ring_next, {}, {};",
        ring.stage_stride, ring.smem
    ));
    issue(body, turn.scores, bars.scored, "L_SCORES_RUN");
    body.push("L_SCORES_RUN:".into());

    ring.emit_stage(body, copies);
    skip_idle(body, "%r_stage", "L_STAGE_READ");
    emit_spin(body, "L_SPIN_VALUED", bars.valued, "%r_turn");
    // The next step writes with ordinary stores what these products read.
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("xor.b32 %r_turn, %r_turn, 1;".into());
    body.push("L_STAGE_READ:".into());
    ring.emit_refill(body, copies, load);
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {};", ring.stages));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_K_LOOP;".into());
}

/// `plan` for a kernel that runs one tile and exits, which never needs a second turn of tensor memory.
pub(crate) fn one_tile(plan: GemmLaunchPlan) -> GemmLaunchPlan {
    GemmLaunchPlan { tmem_columns: plan.tmem_columns / plan.tmem_turns.max(1), tmem_turns: 1, ..plan }
}

/// Frees tensor memory at `at` in `body`, right after the last load from it, so that the last stores do not
/// keep the next CTA from allocating. Warp 0 (`w0`) allocated it; a pair of CTAs frees it together.
pub(crate) fn insert_tmem_free(
    body: &mut Vec<String>,
    at: usize,
    (tmem, columns): (&str, u32),
    cta_group: u32,
    w0: &str,
) {
    let mut free = Vec::new();
    emit_tmem_barrier(&mut free, cta_group);
    free.push(format!("@!{w0} bra L_TMEM_FREED;"));
    free.push(format!("tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32 {tmem}, {columns};"));
    free.push("L_TMEM_FREED:".into());
    body.splice(at..at, free);
}
