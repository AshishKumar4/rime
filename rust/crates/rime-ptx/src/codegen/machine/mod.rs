//! Executes a typed kernel body on every lane of a cluster and rejects what the GPU leaves
//! undefined (`#![forbid(unsafe_code)]`).
//!
//! Values are either known or unknown (tensor data). Control, addresses, barrier words and parities
//! must be known: a protocol step that depends on tensor data cannot be audited, so it is an error.
//!
//! Hazards are decided by happens-before, never by the order this run happened to take. Each warp
//! carries a vector clock of what it has provably observed (through `bar.sync`, `mbarrier` waits,
//! cluster barriers and wait groups) and every shared or tensor memory word remembers who wrote and
//! read it. An access that conflicts with one its warp has not observed is a race even when this
//! run ordered the two by luck, so a missing wait, an early release and a barrier that can complete
//! twice before its waiter polls all fail without searching interleavings.
//!
//! Three views of a clock keep the memory proxies apart: `sync` (ordinary acquire and release),
//! `proxy` (what `fence.proxy.async` made visible to TMA and tensor cores) and `tmem` (what
//! `tcgen05.fence::after_thread_sync` made visible to tensor-memory instructions).
//!
//! Granularity: a release covers every access its warp made before it, not only those of the releasing lane. Of what
//! other lanes waited for and fenced it covers only what they did before all lanes of the warp last met, or what the
//! releasing lane was told of.
//!
//! What makes it fast changes none of this: registers are kept once where lanes agree (`values`), memory
//! once where words agree (`shadow`), and clusters that do the same run once (`followers`).

mod affine;
mod alike;
mod followers;
#[cfg(test)]
pub(crate) mod launch;
pub mod numbers;
mod tally;
mod shadow;
mod stride;
mod values;

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::OnceLock;

pub(crate) use affine::{
    AffineError, AffineScope, AxisSizeBound, ScratchSizeBound, ScratchTarget, effective_dim_rule,
    only_reads_from, only_reduces_into, verify_affine_scratch_coverage,
    verify_affine_scratch_coverage_classified, verify_reduction_bounds_sound,
};
pub(crate) use followers::{Run, Watch};
use followers::{Followers, Reach};
use numbers::Numbers;
pub use tally::EmittedWork;
pub(crate) use tally::{Global, MapGeometry, SECTOR_BYTES, SharedRequest, Tally};
use shadow::{
    Access, Event, Events, Footprint, Kind, MANY_LANES, Overlap, PAGE, Part, Proxy, Queue, Seen, Shadow, TICKET,
    WHOLE, bits, parts,
};
use values::{ALL_LANES, ANYTHING, LANES, NOTHING, Out, Payload, Regs, Val, eval_val, lanes};

use crate::codegen::inst::{
    Access as Role, Addr, Axis, Elem, Guard, MemOrder, Operand, PtxInst, PtxStmt, RedOp, Reg, ScalarOp, Scope,
    ShflMode, Space, SpecialReg, Tcgen05A, Tcgen05Kind, Tcgen05LdShape, WgmmaA,
};
use crate::codegen::ir::{PtxType, SwizzleMode, decode_smem_matrix_desc, decode_tcgen05_idesc};
use crate::codegen::semantics::{self, BARRIER_MOST, Matrix, Overrun, Shuffle, Swizzle};
use crate::codegen::tma::TmaDataType;
use crate::codegen::pipeline::{
    Around, Batch, Columns, Completion, Knowledge, LaneRuns, LaunchStores, Loop, OverlapRule, OwnWaits,
    Pipelines, Queues, ScalarStore,
};

const GROUP_WARPS: usize = 4;
/// Tensor memory columns of one CTA, each split between the 4 warps of a warpgroup.
const TMEM_COLUMNS: u32 = 512;
/// `clusterlaunchcontrol.try_cancel` writes one 16-byte response.
const CLC_RESPONSE_BYTES: u32 = 16;

/// Buffers live at `(index + 1) << BUFFER_SHIFT`, so an address names its buffer.
const BUFFER_SHIFT: u32 = 40;
/// Parameter symbols live at `PARAM_BASE | index << PARAM_SHIFT`.
const PARAM_BASE: u64 = 1 << 62;
const PARAM_SHIFT: u32 = 12;

pub(crate) fn buffer_address(index: usize) -> u64 {
    (index as u64 + 1) << BUFFER_SHIFT
}

// ------------------------------------------------------------------------------------------------
// Happens-before
// ------------------------------------------------------------------------------------------------

/// What one warp has observed: per component, the latest of its events that happened before.
/// Components are warps, their queues (tensor memory, products, copies), warpgroups' WGMMA queues and
/// barriers.
#[derive(Debug, Clone, Default)]
struct Clock {
    sync: Vec<u32>,
    proxy: Vec<u32>,
    cluster_proxy: Vec<u32>,
    tmem: Vec<u32>,
    /// Unacquired CTA-local generic writes published by `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster`
    /// and carried through `.relaxed` mbarrier arrivals until a matching `.acquire.sync_restrict::shared::cluster.cluster` fence.
    async_generic: Vec<u32>,
    async_generic_lanes: Vec<(u32, [u32; LANES])>,
    /// `tmem_comp` epochs fenced by `tcgen05.fence::before_thread_sync` and released by the restricted fence pair.
    async_generic_tmem: Vec<u32>,
    /// What had happened before, observed or not: an operation that proves nothing of what came before it still came
    /// after that. It says when an arrival can happen, and orders no access.
    over: Vec<u32>,
    /// Of warps, what `over` and `proxy` have for some lanes and not for all.
    lanes: Vec<Word>,
}

/// The lane that issues an operation on tensor memory. One that several issue is several operations.
fn one_issuer(mask: u32) -> Step<usize> {
    match mask.count_ones() {
        1 => Ok(mask.trailing_zeros() as usize),
        lanes => Err(format!("{lanes} lanes each issue the operation; one lane must")),
    }
}

fn at(view: &[u32], comp: u32) -> u32 {
    view.get(comp as usize).copied().unwrap_or(0)
}

fn raise(view: &mut Vec<u32>, comp: u32, time: u32) {
    let i = comp as usize;
    if view.len() <= i {
        view.resize(i + 1, 0);
    }
    view[i] = view[i].max(time);
}

fn join(into: &mut Vec<u32>, from: &[u32]) {
    if into.len() < from.len() {
        into.resize(from.len(), 0);
    }
    for (a, b) in into.iter_mut().zip(from) {
        *a = (*a).max(*b);
    }
}

impl Clock {
    /// Takes over what a release published; the tensor-memory view needs its own fence.
    fn acquire(&mut self, from: &Self) {
        join(&mut self.sync, &from.sync);
        join(&mut self.proxy, &from.proxy);
        join(&mut self.cluster_proxy, &from.cluster_proxy);
        join(&mut self.async_generic, &from.async_generic);
        join(&mut self.async_generic_tmem, &from.async_generic_tmem);
        for &(comp, times) in &from.async_generic_lanes {
            self.hear_async_generic_lanes(comp, times);
        }
        join(&mut self.over, &from.over);
        self.lanes.retain(|word| word.says_more_than(&self.over, &self.proxy, &self.cluster_proxy));
        from.lanes.iter().for_each(|word| self.hear(word));
    }

    /// Joins per-lane unacquired `async_generic` times for `comp`, promoting the warp minimum into `async_generic`.
    fn hear_async_generic_lanes(&mut self, comp: u32, times: [u32; LANES]) {
        let mut both = self
            .async_generic_lanes
            .iter()
            .position(|(c, _)| *c == comp)
            .map_or(times, |i| {
                let mut prev = self.async_generic_lanes.swap_remove(i).1;
                for l in 0..LANES {
                    prev[l] = prev[l].max(times[l]);
                }
                prev
            });
        let whole = both.iter().copied().min().unwrap_or(0);
        raise(&mut self.async_generic, comp, whole);
        let floor = at(&self.async_generic, comp);
        if both.iter().any(|&t| t > floor) {
            for t in &mut both {
                *t = (*t).max(floor);
            }
            self.async_generic_lanes.push((comp, both));
        }
    }

    /// Takes over what `word` says, as well as what it says already.
    fn hear(&mut self, word: &Word) {
        let known = self.lanes.iter().position(|known| known.comp == word.comp);
        let mut both = known.map_or_else(|| word.clone(), |at| self.lanes.swap_remove(at));
        both.and(word);
        let whole = |lanes: &[u32; LANES]| lanes.iter().copied().min().unwrap_or(0);
        raise(&mut self.over, word.comp, whole(&both.waited));
        raise(&mut self.proxy, word.comp, whole(&both.fenced));
        raise(&mut self.cluster_proxy, word.comp, whole(&both.cluster_fenced));
        if both.says_more_than(&self.over, &self.proxy, &self.cluster_proxy) {
            self.lanes.push(both);
        }
    }

    /// The lanes among `did` that did it before what this clock is of.
    fn covers(&self, did: &Did) -> u32 {
        if at(&self.over, did.comp) >= did.time {
            return did.lanes;
        }
        let word = self.lanes.iter().find(|word| word.comp == did.comp);
        word.map_or(0, |word| lanes(did.lanes).filter(|l| word.waited[*l] >= did.time).fold(0, |m, l| m | 1 << l))
    }

    fn view(&self, view: View) -> &[u32] {
        match view {
            View::Sync => &self.sync,
            View::Proxy => &self.proxy,
            View::ClusterProxy => &self.cluster_proxy,
            View::Tmem => &self.tmem,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View {
    Sync,
    Proxy,
    ClusterProxy,
    Tmem,
}

/// An asynchronous operation: the events that each prove it finished, once something waits on it.
#[derive(Debug, Clone, Default)]
struct Ticket {
    queue: Option<Queue>,
    /// Each with the lanes whose accesses it proves finished. What one lane issued it also waits for, so such an
    /// event is of whichever lane's access is asked about.
    done: Vec<(u32, Event)>,
    /// Of `cp.async` groups: their completions in their warp's queue, each with the lanes that committed there.
    copied: Vec<(u32, Completion)>,
    /// Of copies that some `cp.async.mbarrier.arrive` came after: the first, by its warp and its number among those of
    /// its lane. Each later one of that lane proves them finished as well.
    arrived: Vec<(u32, (u32, u32))>,
    /// Tickets of the same `cp.async` group, from before some arrival in it.
    earlier: Vec<(u32, u32)>,
}

/// The copies of a lane that also makes barriers wait for them.
#[derive(Debug, Clone, Default)]
struct LaneCopies {
    /// Tickets of the group it has yet to commit, from before some arrival.
    group: Vec<u32>,
    /// Tickets that no arrival came after yet.
    fresh: Vec<u32>,
    /// The phases its arrivals count in, in order.
    arrivals: Vec<Event>,
}

/// Accesses that something waits for: their class, and the lanes that made them.
type Cause = (u32, u32);

/// Notes that `lane` belongs to what `all` has for `what`.
fn add_lane<T: PartialEq>(all: &mut Vec<(u32, T)>, lane: usize, what: T) {
    match all.iter_mut().find(|(_, known)| *known == what) {
        Some((lanes, _)) => *lanes |= 1 << lane,
        None => all.push((1 << lane, what)),
    }
}

impl Ticket {
    /// The completions that whoever waits for what `lanes` did in this operation waits for, each with whether a warp
    /// of component `warp` learns all that was known by then. Of its own copies it learns only that they arrived.
    fn shown(&self, lanes: u32, warp: u32) -> Vec<(Completion, bool)> {
        let mut shown = Vec::new();
        for (proved, done) in self.done.iter().filter(|(proved, _)| proved & lanes != 0) {
            let copied = self.copied.iter().filter(|(of, _)| done.comp == warp && of & proved & lanes != 0);
            let before = shown.len();
            shown.extend(copied.map(|(_, copied)| (*copied, false)));
            if shown.len() == before {
                shown.push(((done.comp, done.time), true));
            }
        }
        shown
    }
}

/// Arrivals at an mbarrier, or bytes it waits for.
struct Arrival<'k> {
    count: u32,
    /// Bytes the phase is to wait for besides; negative for those that came.
    tx: i64,
    /// What it proves to whoever waits for the phase, and what is over by then.
    shows: &'k Clock,
}

/// What some lanes of a warp did at one time.
#[derive(Debug, Clone, Copy)]
struct Did {
    comp: u32,
    time: u32,
    lanes: u32,
}

/// Per lane of warp `comp`, the time up to which what it waited for, and what it did in shared memory and fenced, comes
/// before some arrival.
#[derive(Debug, Clone)]
struct Word {
    comp: u32,
    waited: [u32; LANES],
    fenced: [u32; LANES],
    cluster_fenced: [u32; LANES],
}

impl Word {
    /// Both of two arrivals.
    fn and(&mut self, other: &Self) {
        for lane in 0..LANES {
            self.waited[lane] = self.waited[lane].max(other.waited[lane]);
            self.fenced[lane] = self.fenced[lane].max(other.fenced[lane]);
            self.cluster_fenced[lane] = self.cluster_fenced[lane].max(other.cluster_fenced[lane]);
        }
    }

    /// Whether it says more of some lane than these say of the whole warp.
    fn says_more_than(&self, over: &[u32], proxy: &[u32], cluster_proxy: &[u32]) -> bool {
        let (over, proxy, cproxy) = (at(over, self.comp), at(proxy, self.comp), at(cluster_proxy, self.comp));
        self.waited.iter().any(|time| *time > over)
            || self.fenced.iter().any(|time| *time > proxy)
            || self.cluster_fenced.iter().any(|time| *time > cproxy)
    }
}

/// The lanes of a warp that did something since all of them last met. Another lane does not know when they did.
#[derive(Debug, Clone)]
struct Apart {
    lanes: u32,
    /// Per such lane, the time before the first of it.
    before: [u32; LANES],
    /// When any last did.
    last: u32,
}

impl Apart {
    const NOBODY: Self = Self { lanes: 0, before: [0; LANES], last: 0 };

    fn note(&mut self, mask: u32, now: u32) {
        for lane in lanes(mask & !self.lanes) {
            self.before[lane] = now - 1;
        }
        self.lanes |= mask;
        self.last = now;
    }

    /// Up to when all that `lane` did comes before what the lanes `mask` do at time `now`.
    const fn until(&self, lane: usize, mask: u32, now: u32) -> u32 {
        if (self.lanes & !mask) >> lane & 1 == 1 { self.before[lane] } else { now }
    }
}

/// Who performs an access.
#[derive(Debug, Clone, Copy)]
struct Agent {
    cta: usize,
    warp: usize,
    lane: u8,
    proxy: Proxy,
    queue: Option<Queue>,
}

// ------------------------------------------------------------------------------------------------
// Program
// ------------------------------------------------------------------------------------------------

/// What an operand that is no register stands for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Constant {
    Bits(u64),
    Special(SpecialReg),
    /// The address of a `.param` or `.shared` symbol.
    Symbol(String),
}

/// One instruction. Lowering names every operand: a constant is a register nothing writes.
struct Op {
    guard: Option<Guard<u32>>,
    inst: PtxInst<u32>,
    /// Program index a `bra` goes to.
    target: usize,
    /// Index in [`Program::loops`] of the loop this `bra` repeats.
    repeats: Option<usize>,
    /// Whether that loop is over some time whatever it reads from memory: see [`Program::counts`].
    counts: bool,
    uses: Vec<u32>,
    defs: Vec<u32>,
    stmt: usize,
    /// Whether it concerns only the lanes that run it: it computes, loads, stores or branches.
    plain: bool,
    /// Of a scalar operation, its operands.
    srcs: Vec<u32>,
    /// Whether a run's [`Followers`] may differ in what it reads or writes.
    differs: bool,
    /// The operands, but for the guard, that all [`Followers`] have to agree on.
    decides: Vec<u32>,
    /// Of a store to global memory, the loops around it.
    around: Around,
    /// Of an atomic add, whether it draws the CTA's ticket ([`Program::find_turns`]).
    ticket: bool,
    /// Of a store into shared memory in a loop, whether it stores what global loads brought, as it came ([`as_loaded`]).
    as_loaded: bool,
    /// The second of two independent global loads, on both loads and
    /// the stores that consume the pair.
    packet: Option<usize>,
    /// A straight-line run of register instructions in a loop, on its first instruction only.
    arithmetic: Option<Box<Arithmetic>>,
}

/// At full warp width all these instructions execute together. A shuffle meets
/// the lanes. With no memory or waits in between, meeting again changes nothing.
/// Every operand read before its first definition is an input, including each
/// shuffle's member mask, limit and lane. No control or memory step is cached.
struct Arithmetic {
    slot: usize,
    len: usize,
    meets: bool,
    inputs: Vec<u32>,
    outputs: Vec<u32>,
}

/// Identify vectors whose *entire* payload was loaded together. A conversion
/// carries its load only when all its inputs are from that one instruction.
/// The two loads and conversions must run in one straight line, in the store's
/// loop, with the same predicate. At execution the warp also checks that this
/// turn issued the packet for every lane storing it.
fn mark_packets(ops: &mut [Op], loops: &[Loop], registers: usize) {
    let mut loaded = vec![None; registers];
    let mut packed = vec![None; registers];
    for pc in 0..ops.len() {
        let op = &ops[pc];
        let converted = match op.inst {
            PtxInst::Scalar { op: ScalarOp::CvtBf16x2F32 | ScalarOp::CvtF16x2F32, .. } => {
                let source = loaded[op.srcs[0] as usize];
                source.filter(|_| op.srcs.iter().all(|r| loaded[*r as usize] == source))
            }
            _ => None,
        };
        let load = matches!(op.inst, PtxInst::Load { space: Space::Global | Space::Cached(_), .. });
        for &dst in &op.defs {
            loaded[dst as usize] = load.then_some(pc);
            packed[dst as usize] = converted.map(|from| (from, pc));
        }
        let PtxInst::Store { space: Space::Shared, src, .. } = &op.inst else { continue };
        let mut first = pc;
        let mut second = 0;
        let mut last = 0;
        for part in src {
            let Some((from, made)) = packed[reg_of(part) as usize] else {
                first = pc;
                break;
            };
            first = first.min(from);
            second = second.max(from);
            last = last.max(made);
        }
        if second != first + 1 || !loops.iter().any(|l| l.contains(pc))
            || loops.iter().any(|l| l.contains(pc) != l.contains(first))
        {
            continue;
        }
        let (a, b) = (&ops[first], &ops[second]);
        if ops[first..=last].iter().enumerate().any(|(i, op)| {
            op.stmt != a.stmt + i || matches!(op.inst, PtxInst::Bra { .. } | PtxInst::Ret)
                || op.guard.as_ref().is_some_and(|p| a.guard.as_ref() != Some(p))
                || a.guard.as_ref().is_some_and(|p| op.defs.contains(&p.pred))
        }) || a.guard != b.guard || a.defs.iter().any(|r| b.uses.contains(r) || b.defs.contains(r)) {
            continue;
        }
        let (PtxInst::Load { addr: x, ty: tx, dst: dx, .. }, PtxInst::Load { addr: y, ty: ty_, dst: dy, .. })
            = (&a.inst, &b.inst) else { continue };
        let bytes = if x.offset <= y.offset { tx.bytes() * dx.len() as u32 } else { ty_.bytes() * dy.len() as u32 };
        if x.base == y.base && x.offset.abs_diff(y.offset) >= u64::from(bytes) {
            ops[pc].packet = Some(second);
            ops[first].packet = Some(second);
            ops[first].around = Around::new(loops, first);
            ops[second].packet = Some(second);
            ops[second].around = Around::new(loops, second);
        }
    }
}

/// Whether the statements of `body` that write `reg` all load it from global memory, or move into it what such
/// statements wrote, and some does: a register that only carries loaded bytes turn after turn, which a computation
/// from them never is.
fn as_loaded(ops: &[Op], body: Loop, reg: u32, seen: &mut Vec<u32>) -> bool {
    if seen.contains(&reg) {
        return true;
    }
    seen.push(reg);
    let mut writes = ops[body.first..=body.last].iter().filter(|op| op.defs.contains(&reg)).peekable();
    writes.peek().is_some()
        && writes.all(|op| match &op.inst {
            PtxInst::Load { space: Space::Global | Space::Cached(_), .. } => true,
            PtxInst::Scalar {
                op: ScalarOp::MovB16 | ScalarOp::MovU16 | ScalarOp::MovB32 | ScalarOp::MovF32 | ScalarOp::MovS32
                    | ScalarOp::MovU32 | ScalarOp::MovB64 | ScalarOp::MovU64,
                srcs,
                ..
            } => matches!(srcs.as_slice(), [Operand::Reg(from)] if as_loaded(ops, body, *from, seen)),
            _ => false,
        })
}

/// A kernel body with dense registers and resolved branch targets.
pub(crate) struct Program<'a> {
    stmts: &'a [PtxStmt],
    ops: Vec<Op>,
    loops: Vec<Loop>,
    constants: Vec<(u32, Constant)>,
    /// Whether the threads that load operands also multiply them (`mma.sync`).
    shares_threads: bool,
    /// Whether copies arrive at barriers.
    copies_arrive: bool,
    /// Whether some product needs a `wgmma.fence` after its registers were written.
    fences_registers: bool,
    /// Whether some statement reads or reduces global memory (needing uninitialized-byte tracking).
    reads_global: bool,
    /// Whether a CTA can steal a tile by cancelling a pending cluster.
    pub(crate) steals_tiles: bool,
    /// Whether some statement gives all lanes one value that is unknown.
    votes: bool,
    /// The back edges of the spins by which CTAs wait for their turns ([`Program::find_turns`]), and the rank each
    /// compares its word with.
    turn_waits: Vec<usize>,
    turn_ranks: Vec<u32>,
    n_regs: usize,
    /// By its first statement, each loop whose alike turns a warp takes at once ([`alike`]): a word a statement, which
    /// every step looks at.
    alike: Vec<Option<Box<alike::Alike>>>,
    arithmetic_runs: usize,
    /// [`stride::low_zeros`], once tensor data picked an address.
    low_zeros: OnceLock<Vec<u32>>,
    #[cfg(test)]
    reused: std::sync::atomic::AtomicBool,
}

/// Numbers for registers and constants.
#[derive(Default)]
struct Names {
    regs: HashMap<Reg, u32>,
    constants: HashMap<Constant, u32>,
    count: u32,
}

impl Names {
    fn reg(&mut self, reg: &Reg) -> u32 {
        if let Some(known) = self.regs.get(reg) {
            return *known;
        }
        self.regs.insert(reg.clone(), self.count);
        self.count += 1;
        self.count - 1
    }

    fn constant(&mut self, constant: Constant) -> u32 {
        let count = &mut self.count;
        *self.constants.entry(constant).or_insert_with(|| {
            *count += 1;
            *count - 1
        })
    }
}

/// The register an operand became.
fn reg_of(operand: &Operand<u32>) -> u32 {
    match operand {
        Operand::Reg(reg) => *reg,
        Operand::Special(_) | Operand::Imm(_) | Operand::Symbol(_) => {
            unreachable!("lowering names every operand")
        }
    }
}

/// The operands of `inst` whose values its [`Followers`] have to share: all but those that only say where in
/// global memory it reads or writes, or what it computes.
fn deciding(inst: &PtxInst<u32>, uses: &[u32]) -> Vec<u32> {
    let bases = |addrs: &[&Addr<u32>]| addrs.iter().map(|addr| reg_of(&addr.base)).collect();
    match inst {
        PtxInst::Scalar { .. }
        | PtxInst::Load { space: Space::Global | Space::Cached(_), .. }
        | PtxInst::Store { space: Space::Global | Space::Cached(_), .. }
        | PtxInst::AtomGlobalCas { .. }
        | PtxInst::RedGlobal { .. }
        | PtxInst::AtomGlobalAddU32 { .. }
        | PtxInst::LoadAcquireU32 { .. }
        | PtxInst::StoreReleaseU32 { .. } => Vec::new(),
        PtxInst::TmaLoad { dst, map, bar, peers, .. } => {
            let mut decide: Vec<u32> = bases(&[dst, bar]);
            decide.push(*map);
            decide.extend(peers.iter().map(reg_of));
            decide
        }
        PtxInst::BulkLoad { dst, bar, bytes, .. } => {
            let mut decide: Vec<u32> = bases(&[dst, bar]);
            decide.push(reg_of(bytes));
            decide
        }
        PtxInst::TmaStore { map, src, .. } => {
            let mut decide: Vec<u32> = bases(&[src]);
            decide.push(*map);
            decide
        }
        PtxInst::CpAsync { dst, src_bytes, .. } => {
            let mut decide: Vec<u32> = bases(&[dst]);
            decide.extend(src_bytes.iter().map(reg_of));
            decide
        }
        PtxInst::TmaReduceAdd { map, src, .. } => {
            let mut decide: Vec<u32> = bases(&[src]);
            decide.push(*map);
            decide
        }
        _ => uses.to_vec(),
    }
}

/// Number of concrete buffer parameters tracked per flow-sensitive provenance pass (bits 61..64
/// are reserved for [`OTHER_PTR_BIT`], [`MAY_OFFSET_BIT`], and [`UNKNOWN_PTR_BIT`]).
const PROVENANCE_CHUNK: usize = 61;
/// Buffer-provenance bit for pointer parameters outside the current chunk, so adding an unknown
/// offset to another chunk's buffer keeps definite-pointer status without smearing `UNKNOWN_PTR_BIT`.
const OTHER_PTR_BIT: u64 = 1u64 << 61;
/// Register may hold a non-pointer integer or offset (used to keep `AddU64`/`SubU64` monotone).
const MAY_OFFSET_BIT: u64 = 1u64 << 62;
/// Sentinel bit reserved in the 64-bit flow-sensitive buffer-provenance word for pointers of
/// unknown origin (8-byte global/shared loads, 8-byte `AtomGlobalCas` results, `Pack`).
const UNKNOWN_PTR_BIT: u64 = 1u64 << 63;
const KNOWN_BUF_MASK: u64 = (1u64 << PROVENANCE_CHUNK) - 1;
const PTR_PROVENANCE_MASK: u64 = KNOWN_BUF_MASK | OTHER_PTR_BIT | UNKNOWN_PTR_BIT;

/// Flow-sensitive set of buffer indices that may reach a global memory instruction's address base.
#[derive(Clone, Default)]
struct OpBufferMask {
    words: Vec<u64>,
    all: bool,
}

impl OpBufferMask {
    fn set(&mut self, idx: usize) {
        let word = idx / u64::BITS as usize;
        if self.words.len() <= word {
            self.words.resize(word + 1, 0);
        }
        self.words[word] |= 1u64 << (idx % u64::BITS as usize);
    }

    fn contains(&self, idx: usize) -> bool {
        self.all
            || self
                .words
                .get(idx / u64::BITS as usize)
                .is_some_and(|w| (w >> (idx % u64::BITS as usize)) & 1 != 0)
    }

    fn is_empty(&self) -> bool {
        !self.all && self.words.iter().all(|&w| w == 0)
    }
}

/// Instructions that propagate a base address without inspecting its value: sums, differences,
/// copies, selects between addresses, and a product added to an address.
fn ptr_goes_on(op: &Op) -> bool {
    use ScalarOp::{AddU64, CvtaGlobalU64, MadLoU64, MadWideU32, MovB64, MovU64, SelpB64, SubU64};
    matches!(
        op.inst,
        PtxInst::Scalar {
            op: AddU64 | SubU64 | MovU64 | MovB64 | CvtaGlobalU64 | MadLoU64 | MadWideU32 | SelpB64,
            ..
        }
    )
}

/// Instructions that can introduce a 64-bit pointer whose origin is not a tracked kernel parameter.
fn is_unknown_ptr_def(op: &Op) -> bool {
    matches!(
        &op.inst,
        PtxInst::Load { space: Space::Shared | Space::Global | Space::Cached(_), ty, .. }
        | PtxInst::AtomGlobalCas { ty, .. }
            if ty.bytes() == 8
    ) || matches!(op.inst, PtxInst::Pack { .. })
}

/// Returns `(base_reg, transfer_bytes)` for every global-memory-touching PTX instruction.
fn global_access_of(op: &Op) -> Option<(u32, u32)> {
    match &op.inst {
        PtxInst::Load { space: Space::Global | Space::Cached(_), ty, dst, addr } => {
            Some((reg_of(&addr.base), ty.bytes() * dst.len() as u32))
        }
        PtxInst::Store { space: Space::Global | Space::Cached(_), ty, addr, src } => {
            Some((reg_of(&addr.base), ty.bytes() * src.len() as u32))
        }
        PtxInst::RedGlobal { op, addr, src } => {
            Some((reg_of(&addr.base), op.bytes() * src.len() as u32))
        }
        PtxInst::AtomGlobalCas { ty, addr, .. } => Some((reg_of(&addr.base), ty.bytes())),
        PtxInst::AtomGlobalAddU32 { addr, .. }
        | PtxInst::LoadAcquireU32 { addr, .. }
        | PtxInst::StoreReleaseU32 { addr, .. } => Some((reg_of(&addr.base), 4)),
        PtxInst::CpAsync { src, bytes, .. } => Some((reg_of(&src.base), *bytes)),
        PtxInst::BulkLoad { src, .. } => Some((reg_of(&src.base), 16)),
        _ => None,
    }
}

impl<'a> Program<'a> {
    pub(crate) fn lower(stmts: &'a [PtxStmt]) -> Result<Self, String> {
        let mut labels = HashMap::<&str, usize>::new();
        let mut n_ops = 0usize;
        for stmt in stmts {
            match stmt {
                PtxStmt::Label(name) => {
                    labels.insert(name, n_ops);
                }
                PtxStmt::Op { .. } => n_ops += 1,
            }
        }
        let mut names = Names::default();
        // The accumulators some product writes, which no operation defines.
        let mut updated = HashSet::new();
        let mut ops: Vec<Op> = Vec::with_capacity(n_ops);
        let mut loops = Vec::new();
        for (index, stmt) in stmts.iter().enumerate() {
            let PtxStmt::Op { guard, inst } = stmt else {
                continue;
            };
            let (mut uses, mut defs) = (Vec::new(), Vec::new());
            let mut inst = inst.map_regs(&mut |role, reg| {
                let reg = names.reg(reg);
                match role {
                    Role::Def => defs.push(reg),
                    Role::Use => uses.push(reg),
                    // An accumulator is ordered by the queue that owns it.
                    Role::Update => {
                        updated.insert(reg);
                    }
                }
                reg
            });
            for operand in inst.operands_mut() {
                let constant = match operand {
                    Operand::Reg(_) => continue,
                    Operand::Special(reg) => Constant::Special(*reg),
                    Operand::Imm(imm) => Constant::Bits(imm.bits()),
                    Operand::Symbol(name) => Constant::Symbol(name.clone()),
                };
                let reg = names.constant(constant);
                uses.push(reg);
                *operand = Operand::Reg(reg);
            }
            let srcs = match &inst {
                PtxInst::Scalar { srcs, .. } => srcs.iter().map(reg_of).collect(),
                _ => Vec::new(),
            };
            let decides = deciding(&inst, &uses);
            let guard = guard.as_ref().map(|g| {
                let pred = names.reg(&g.pred);
                uses.push(pred);
                Guard { pred, negated: g.negated }
            });
            if guard.is_some()
                && matches!(
                    inst,
                    PtxInst::TmaLoad { .. }
                        | PtxInst::BulkLoad { .. }
                        | PtxInst::TmaStore { .. }
                        | PtxInst::TmaReduceAdd { .. }
                        | PtxInst::BulkCommit
                        | PtxInst::BulkWait { .. }
                )
            {
                return Err(format!(
                    "`{stmt}` carries a per-instruction predicate; wrap TMA copies in a single-lane block"
                ));
            }
            let target = match &inst {
                PtxInst::Bra { target } => *labels
                    .get(target.as_str())
                    .ok_or_else(|| format!("`{stmt}` branches to an undefined label"))?,
                _ => 0,
            };
            let pc = ops.len();
            let repeats = (matches!(inst, PtxInst::Bra { .. }) && target <= pc).then(|| {
                loops.push(Loop { first: target, last: pc });
                loops.len() - 1
            });
            let plain = inst.is_local() || matches!(inst, PtxInst::Bra { .. });
            let (differs, around) = (false, Around::default());
            ops.push(Op {
                guard, inst, target, repeats, counts: false, uses, defs, stmt: index, plain, srcs, differs, decides, around,
                ticket: false, as_loaded: false, packet: None, arithmetic: None,
            });
        }
        // A register that nothing writes holds what the GPU leaves undefined, on every path that reads it.
        let mut written = updated;
        written.extend(ops.iter().flat_map(|op| op.defs.iter().copied()));
        let unwritten: HashMap<u32, &Reg> =
            names.regs.iter().filter(|(_, reg)| !written.contains(*reg)).map(|(name, reg)| (*reg, name)).collect();
        for op in &ops {
            if let Some(name) = op.uses.iter().find_map(|reg| unwritten.get(reg)) {
                return Err(format!("`{}` reads `{name}`, which nothing writes", stmts[op.stmt]));
            }
        }
        for (pc, op) in ops.iter_mut().enumerate() {
            if let PtxInst::Store { space: Space::Global | Space::Cached(_), .. }
            | PtxInst::RedGlobal { .. }
            | PtxInst::AtomGlobalCas { .. }
            | PtxInst::AtomGlobalAddU32 { .. }
            | PtxInst::StoreReleaseU32 { .. } = op.inst
            {
                op.around = Around::new(&loops, pc);
            }
        }
        for pc in 0..ops.len() {
            let PtxInst::Store { space: Space::Shared, src, .. } = &ops[pc].inst else {
                continue;
            };
            let Some(body) = loops.iter().filter(|body| body.contains(pc)).min_by_key(|body| body.last - body.first) else {
                continue;
            };
            let regs = src.iter().filter_map(|src| if let Operand::Reg(reg) = src { Some(*reg) } else { None });
            let regs: Vec<u32> = regs.collect();
            ops[pc].as_loaded = !regs.is_empty() && regs.iter().all(|reg| as_loaded(&ops, *body, *reg, &mut Vec::new()));
        }
        let uses = |want: fn(&PtxInst<u32>) -> bool| ops.iter().any(|op| want(&op.inst));
        let shares_threads = uses(|inst| matches!(inst, PtxInst::MmaSync { .. }));
        let fences_registers = uses(|inst| matches!(inst, PtxInst::WgmmaMma { .. }));
        let reads_global = uses(|inst| {
            matches!(
                inst,
                PtxInst::Load { space: Space::Global | Space::Cached(_), .. }
                    | PtxInst::CpAsync { .. }
                    | PtxInst::BulkLoad { .. }
                    | PtxInst::RedGlobal { .. }
                    | PtxInst::AtomGlobalCas { .. }
                    | PtxInst::AtomGlobalAddU32 { .. }
                    | PtxInst::LoadAcquireU32 { .. }
            )
        });
        let copies_arrive = uses(|inst| matches!(inst, PtxInst::CpAsyncMbarArrive { .. }));
        let steals_tiles = uses(|inst| matches!(inst, PtxInst::ClcTryCancel { .. }));
        let votes = uses(|inst| matches!(inst, PtxInst::VoteBallot { .. }));
        let n_regs = names.count as usize;
        mark_packets(&mut ops, &loops, n_regs);
        let mut constants: Vec<_> = names.constants.into_iter().map(|(constant, reg)| (reg, constant)).collect();
        // As the program names them, which is how the first that is wrong is reported.
        constants.sort_unstable_by_key(|(reg, _)| *reg);
        let mut program = Self {
            stmts,
            ops,
            loops,
            constants,
            shares_threads,
            copies_arrive,
            fences_registers,
            reads_global,
            steals_tiles,
            votes,
            turn_waits: Vec::new(),
            turn_ranks: Vec::new(),
            n_regs,
            alike: Vec::new(),
            arithmetic_runs: 0,
            low_zeros: OnceLock::new(),
            #[cfg(test)]
            reused: std::sync::atomic::AtomicBool::new(false),
        };
        program.find_differences();
        program.find_turns()?;
        for Loop { first, last } in program.loops.clone() {
            program.ops[last].counts = program.counts(first..last + 1);
        }
        program.alike = alike::find(&program);
        program.lower_arithmetic();
        Ok(program)
    }

    /// How many low bits of the shared address at `pc` are 0 but for its offset, whatever tensor data its base is made of.
    fn low_zeros(&self, pc: usize) -> u32 {
        self.low_zeros.get_or_init(|| stride::low_zeros(&self.ops, &self.constants, self.n_regs))[pc]
    }

    /// A run stops at every loop header so the machine still accounts for its
    /// turns. Branches into a run simply execute the original instructions.
    fn lower_arithmetic(&mut self) {
        if self.loops.is_empty() || self.votes || self.fences_registers {
            return;
        }
        let mut ends = vec![0; self.ops.len()];
        for &Loop { first, last } in &self.loops {
            ends[first] = ends[first].max(last);
        }
        let (mut at, mut end) = (0, 0);
        while at < self.ops.len() {
            end = end.max(ends[at]);
            let start = at;
            let (mut inputs, mut outputs) = (BTreeSet::new(), BTreeSet::new());
            let mut meets = false;
            while at < end && (at == start || ends[at] == 0) {
                let op = &self.ops[at];
                if op.guard.is_some() {
                    break;
                }
                match op.inst {
                    PtxInst::Scalar { .. } => {}
                    PtxInst::Shfl { ref mask, .. } if self.constants.iter().any(|(reg, value)| {
                        *reg == reg_of(mask) && matches!(value, Constant::Bits(bits) if *bits as u32 == ALL_LANES)
                    }) => meets = true,
                    _ => break,
                }
                inputs.extend(op.uses.iter().filter(|src| !outputs.contains(*src)).copied());
                outputs.extend(op.defs.iter().copied());
                at += 1;
            }
            let len = at - start;
            if len == 0 {
                at += 1;
            } else if len > 1 {
                self.ops[start].arithmetic = Some(Box::new(Arithmetic {
                    slot: self.arithmetic_runs,
                    len,
                    meets,
                    inputs: inputs.into_iter().collect(),
                    outputs: outputs.into_iter().collect(),
                }));
                self.arithmetic_runs += 1;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn single_step(&mut self) -> bool {
        self.arithmetic_runs = 0;
        self.ops.iter_mut().for_each(|op| op.arithmetic = None);
        *self.reused.get_mut()
    }

    /// Whether the loop `turn` is over some time whatever is read from memory in it: every turn comes to one of its ends
    /// that goes by numbers which the thread itself changes each time. That these get there is not shown.
    fn counts(&self, turn: Range<usize>) -> bool {
        self.counted_ends(turn).into_iter().any(|ends| ends)
    }

    /// Of each instruction of the loop over `turn`, whether it is a branch that ends the loop on its count alone: one
    /// that leaves it (or its last), which nothing the loop reads sways, guarded by a predicate that is another each time
    /// and made of nothing read.
    fn counted_ends(&self, turn: Range<usize>) -> Vec<bool> {
        let ops = &self.ops[turn.clone()];
        let any = |of: &[bool], regs: &[u32]| regs.iter().any(|reg| of[*reg as usize]);
        // What is made of what is read, and what runs or not by that.
        let (mut read, mut swayed) = (vec![false; self.n_regs], vec![false; ops.len()]);
        let mut grew = true;
        while grew {
            grew = false;
            for (nth, op) in ops.iter().enumerate() {
                let reads = matches!(
                    op.inst,
                    PtxInst::Load { space: Space::Global | Space::Cached(_) | Space::Shared, .. }
                        | PtxInst::AtomSharedAddU32 { .. }
                        | PtxInst::AtomGlobalCas { .. }
                        | PtxInst::AtomGlobalAddU32 { .. }
                        | PtxInst::LoadAcquireU32 { .. }
                );
                if !reads && !swayed[nth] && !any(&read, &op.uses) {
                    continue;
                }
                for reg in &op.defs {
                    grew |= !std::mem::replace(&mut read[*reg as usize], true);
                }
                if matches!(op.inst, PtxInst::Bra { .. }) && turn.contains(&op.target) {
                    // It skips what is up to its target, or repeats that, or begins the next turn without the rest.
                    let to = op.target - turn.start;
                    let between = if to > nth { nth + 1..to } else if to > 0 { to..nth } else { nth + 1..ops.len() };
                    for at in between {
                        grew |= !std::mem::replace(&mut swayed[at], true);
                    }
                }
            }
        }
        // What is another each time: all that is written in the loop, but for what is made of none of that.
        let mut changes = vec![false; self.n_regs];
        ops.iter().flat_map(|op| &op.defs).for_each(|reg| changes[*reg as usize] = true);
        loop {
            let mut still = vec![false; self.n_regs];
            let changing = ops.iter().filter(|op| any(&changes, &op.uses));
            changing.flat_map(|op| &op.defs).for_each(|reg| still[*reg as usize] = true);
            if still == changes {
                break;
            }
            changes = still;
        }
        ops.iter()
            .enumerate()
            .map(|(nth, op)| {
                let is_end = matches!(op.inst, PtxInst::Bra { .. }) && (nth + 1 == ops.len() || !turn.contains(&op.target));
                let by = op.guard.as_ref().map(|guard| guard.pred as usize);
                is_end && !swayed[nth] && by.is_some_and(|pred| changes[pred] && !read[pred])
            })
            .collect()
    }

    /// Finds the instructions whose registers may differ between clusters or launches: those that a CTA's
    /// place, the grid, a parameter or an integer operand can reach.
    fn find_differences(&mut self) {
        let mut may = vec![false; self.n_regs];
        for (reg, constant) in &self.constants {
            may[*reg as usize] =
                matches!(constant, Constant::Special(SpecialReg::Ctaid(_) | SpecialReg::Nctaid(_)));
        }
        self.spread(&mut may, |op, from| match &op.inst {
            PtxInst::Scalar { .. } => from,
            PtxInst::Load { space: Space::Param, .. } => true,
            PtxInst::Load { space: Space::Global | Space::Cached(_), ty, .. } => !is_tensor(*ty),
            _ => false,
        });
        let any = |may: &[bool], regs: &[u32]| regs.iter().any(|reg| may[*reg as usize]);
        for op in &mut self.ops {
            let global = matches!(
                op.inst,
                PtxInst::Load { space: Space::Global | Space::Cached(_), .. }
                    | PtxInst::Store { space: Space::Global | Space::Cached(_), .. }
                    | PtxInst::TmaStore { .. }
                    | PtxInst::RedGlobal { .. }
                    | PtxInst::AtomGlobalCas { .. }
                    | PtxInst::AtomGlobalAddU32 { .. }
                    | PtxInst::LoadAcquireU32 { .. }
                    | PtxInst::StoreReleaseU32 { .. }
                    | PtxInst::CpAsync { .. }
                    | PtxInst::BulkLoad { .. }
            );
            op.differs = global || any(&may, &op.uses) || any(&may, &op.defs);
        }
    }

    /// Adds to `may` the registers written by instructions that `spreads` holds of, told whether `may` has an operand.
    fn spread(&self, may: &mut [bool], spreads: impl Fn(&Op, bool) -> bool) {
        let mut grew = true;
        while grew {
            grew = false;
            for op in &self.ops {
                if spreads(op, op.srcs.iter().any(|reg| may[*reg as usize])) {
                    for reg in &op.defs {
                        grew |= !std::mem::replace(&mut may[*reg as usize], true);
                    }
                }
            }
        }
    }

    /// Which of the parameters `names` hold an address that the kernel does anything else with than read and write
    /// global memory some way from it.
    pub(crate) fn looks_at(&self, names: &[&str]) -> Vec<bool> {
        self.buffer_access_profile(names).into_iter().map(|(looked, _)| looked).collect()
    }

    /// Basic-block CFG partition of `self.ops`, built once per provenance pass across all buffer chunks.
    fn provenance_blocks(&self) -> (Vec<usize>, Vec<usize>, Vec<[Option<usize>; 2]>) {
        let n_ops = self.ops.len();
        if n_ops == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let mut is_leader = vec![false; n_ops];
        is_leader[0] = true;
        for (pc, op) in self.ops.iter().enumerate() {
            match op.inst {
                PtxInst::Bra { .. } => {
                    if op.target < n_ops {
                        is_leader[op.target] = true;
                    }
                    if pc + 1 < n_ops {
                        is_leader[pc + 1] = true;
                    }
                }
                PtxInst::Ret if pc + 1 < n_ops => {
                    is_leader[pc + 1] = true;
                }
                _ => {}
            }
        }
        let mut block_start = Vec::new();
        let mut block_of_pc = vec![0usize; n_ops];
        for (pc, &leader) in is_leader.iter().enumerate() {
            if leader {
                block_start.push(pc);
            }
            block_of_pc[pc] = block_start.len() - 1;
        }
        let n_blocks = block_start.len();
        block_start.push(n_ops);
        let mut succs = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let last_pc = block_start[b + 1] - 1;
            let last = &self.ops[last_pc];
            let target = matches!(last.inst, PtxInst::Bra { .. })
                .then_some(last.target)
                .filter(|&t| t < n_ops)
                .map(|t| block_of_pc[t]);
            let ends = matches!(last.inst, PtxInst::Ret | PtxInst::Bra { .. }) && last.guard.is_none();
            let fall = (!ends && last_pc + 1 < n_ops).then(|| block_of_pc[last_pc + 1]);
            succs.push([target, fall.filter(|&f| Some(f) != target)]);
        }
        (block_start, block_of_pc, succs)
    }

    /// For each parameter in `names`: `(looked_at, max_global_bytes)`, where `looked_at` says whether any reachable
    /// instruction inspects the address beyond pointer arithmetic and global loads/stores, and `max_global_bytes` is
    /// the widest global memory transfer reachable from that parameter's address (`0` if never accessed directly).
    pub(crate) fn buffer_access_profile(&self, names: &[&str]) -> Vec<(bool, u32)> {
        let mut out = Vec::with_capacity(names.len());
        if names.is_empty() {
            return out;
        }
        let (block_start, _, succs) = self.provenance_blocks();
        for chunk_start in (0..names.len()).step_by(PROVENANCE_CHUNK) {
            let chunk_end = (chunk_start + PROVENANCE_CHUNK).min(names.len());
            let (looks, max_bytes) =
                self.buffer_access_profile_each(names, chunk_start..chunk_end, &block_start, &succs);
            for (nth, bytes) in max_bytes.into_iter().enumerate() {
                out.push(((looks >> nth) & 1 == 1, bytes));
            }
        }
        out
    }

    /// Advances flow-sensitive pointer provenance `held` across a single instruction `op`.
    ///
    /// Every bit in a register's word is a monotone may-fact (`0..61` tracked chunk buffers,
    /// `OTHER_PTR_BIT` other buffer parameters, `MAY_OFFSET_BIT` integer/offset, `UNKNOWN_PTR_BIT`
    /// unknown-origin pointer), so joins (`|`) and transfer rules (`AddU64`/`SubU64`/`SelpB64`)
    /// are strictly monotone and final block replay never drops provenance.
    fn step_provenance_op(op: &Op, symbols: &[u64], place: &[usize], held: &mut [u64]) {
        // Registers outside `mayhold` can never hold a pointer, so they are definite offsets.
        let of_one = |held: &[u64], reg: u32| {
            let slot = place[reg as usize];
            if slot != usize::MAX { held[slot] } else { MAY_OFFSET_BIT }
        };
        let named = match &op.inst {
            PtxInst::Load { space: Space::Param, addr, .. } => symbols[reg_of(&addr.base) as usize],
            _ => 0,
        };
        let carried = if named != 0 {
            named
        } else if is_unknown_ptr_def(op) {
            UNKNOWN_PTR_BIT | MAY_OFFSET_BIT
        } else {
            match &op.inst {
                PtxInst::Scalar { op: ScalarOp::SelpB64, .. } => {
                    of_one(held, op.srcs[0]) | of_one(held, op.srcs[1])
                }
                // `ptr - ptr` is an integer difference (`MAY_OFFSET_BIT`); `ptr - off` preserves
                // `lhs`'s pointer provenance whenever `rhs` may be an offset.
                PtxInst::Scalar { op: ScalarOp::SubU64, .. } => {
                    let a = of_one(held, op.srcs[0]);
                    let b = of_one(held, op.srcs[1]);
                    let a_off = (a & MAY_OFFSET_BIT) != 0;
                    let b_off = (b & MAY_OFFSET_BIT) != 0;
                    let ptr_diff = (a & PTR_PROVENANCE_MASK) != 0 && (b & PTR_PROVENANCE_MASK) != 0;
                    (if b_off { a & PTR_PROVENANCE_MASK } else { 0 })
                        | (if (a_off && b_off) || ptr_diff { MAY_OFFSET_BIT } else { 0 })
                }
                // `mad.{lo.u64,wide.u32} d, a, b, c`: `a * b` is always an offset, so provenance follows `c`.
                PtxInst::Scalar { op: ScalarOp::MadLoU64 | ScalarOp::MadWideU32, .. } => of_one(held, op.srcs[2]),
                // `ptr + ptr` is never a valid address, so an operand's pointer provenance flows
                // through `add.u64` only when the other operand may be an offset.
                PtxInst::Scalar { op: ScalarOp::AddU64, .. } => {
                    let a = of_one(held, op.srcs[0]);
                    let b = of_one(held, op.srcs[1]);
                    let a_off = (a & MAY_OFFSET_BIT) != 0;
                    let b_off = (b & MAY_OFFSET_BIT) != 0;
                    (if b_off { a & PTR_PROVENANCE_MASK } else { 0 })
                        | (if a_off { b & PTR_PROVENANCE_MASK } else { 0 })
                        | (if a_off && b_off { MAY_OFFSET_BIT } else { 0 })
                }
                _ if ptr_goes_on(op) => op.srcs.iter().fold(0, |bits, &r| bits | of_one(held, r)),
                _ => MAY_OFFSET_BIT,
            }
        };
        for def in op.defs.iter().map(|def| place[*def as usize]).filter(|at| *at != usize::MAX) {
            // A guarded statement may leave what was there.
            held[def] = carried | if op.guard.is_some() { held[def] } else { 0 };
        }
    }

    /// Flow-sensitive per-op pointer provenance over up to 63 tracked buffers (bits `0..63`), with
    /// bit 63 (`UNKNOWN_PTR_BIT`) as the absorbing unknown-origin sentinel for 8-byte global/shared
    /// loads, 8-byte `AtomGlobalCas` results, and `Pack` reconstructions. Shared single source of
    /// truth for both [`Self::buffer_access_profile`] (`static_buffer_starts`) and
    /// [`Self::global_op_buffer_masks`] (`audit_protocol`).
    ///
    /// Runs exact basic-block dataflow over cross-block-live pointer registers in ascending block
    /// order, then replays each reachable block once to invoke `visit` with the exact pre-op state
    /// without allocating an `O(|ops| * |regs|)` table.
    fn visit_buffer_provenance_chunk(
        &self,
        symbols: &[u64],
        block_start: &[usize],
        succs: &[[Option<usize>; 2]],
        mut visit: impl FnMut(usize, &Op, &[u64], &[usize]),
    ) {
        let n_blocks = succs.len();
        if n_blocks == 0 {
            return;
        }
        let named = |op: &Op| match &op.inst {
            PtxInst::Load { space: Space::Param, addr, .. } => symbols[reg_of(&addr.base) as usize],
            _ => 0,
        };
        let mut may = vec![false; self.n_regs];
        self.spread(&mut may, |op, has| {
            named(op) != 0 || is_unknown_ptr_def(op) || (has && ptr_goes_on(op))
        });
        let mut place = vec![usize::MAX; self.n_regs];
        let mut n_mayhold = 0usize;
        for (reg, &flag) in may.iter().enumerate() {
            if flag {
                place[reg] = n_mayhold;
                n_mayhold += 1;
            }
        }

        // Identify registers whose values can cross a basic-block boundary; block-local address
        // temporaries unconditionally defined before first read in one block need no boundary state.
        let mut owner_block = vec![usize::MAX; n_mayhold];
        let mut is_cross = vec![false; n_mayhold];
        for b in 0..n_blocks {
            for op in &self.ops[block_start[b]..block_start[b + 1]] {
                let mut mark_read = |reg: u32| {
                    let slot = place[reg as usize];
                    if slot != usize::MAX && owner_block[slot] != b {
                        is_cross[slot] = true;
                    }
                };
                for &r in &op.srcs {
                    mark_read(r);
                }
                for &r in &op.decides {
                    mark_read(r);
                }
                if let Some((base, _)) = global_access_of(op) {
                    mark_read(base);
                }
                if op.guard.is_some() {
                    for &r in &op.defs {
                        mark_read(r);
                    }
                } else {
                    for &r in &op.defs {
                        let slot = place[r as usize];
                        if slot != usize::MAX {
                            if owner_block[slot] == usize::MAX {
                                owner_block[slot] = b;
                            } else if owner_block[slot] != b {
                                is_cross[slot] = true;
                            }
                        }
                    }
                }
            }
        }
        let cross_regs: Vec<usize> = is_cross
            .iter()
            .enumerate()
            .filter_map(|(slot, &cross)| cross.then_some(slot))
            .collect();
        let n_cross = cross_regs.len();

        let mut block_in = vec![0u64; n_blocks * n_cross];
        let mut reached = vec![false; n_blocks];
        let mut in_queue = vec![false; n_blocks];
        let mut worklist = BinaryHeap::new();
        reached[0] = true;
        in_queue[0] = true;
        worklist.push(Reverse(0usize));

        let mut held = vec![0u64; n_mayhold];
        while let Some(Reverse(b)) = worklist.pop() {
            in_queue[b] = false;
            let row = &block_in[b * n_cross..(b + 1) * n_cross];
            for (c, &slot) in cross_regs.iter().enumerate() {
                held[slot] = row[c];
            }
            for op in &self.ops[block_start[b]..block_start[b + 1]] {
                Self::step_provenance_op(op, symbols, &place, &mut held);
            }
            for succ in succs[b].into_iter().flatten() {
                let mut grown = !std::mem::replace(&mut reached[succ], true);
                let dst = &mut block_in[succ * n_cross..(succ + 1) * n_cross];
                for (c, &slot) in cross_regs.iter().enumerate() {
                    let now = held[slot];
                    grown |= (now & !dst[c]) != 0;
                    dst[c] |= now;
                }
                if grown && !std::mem::replace(&mut in_queue[succ], true) {
                    worklist.push(Reverse(succ));
                }
            }
        }

        for b in 0..n_blocks {
            if !reached[b] {
                continue;
            }
            let row = &block_in[b * n_cross..(b + 1) * n_cross];
            for (c, &slot) in cross_regs.iter().enumerate() {
                held[slot] = row[c];
            }
            let start = block_start[b];
            for (off, op) in self.ops[start..block_start[b + 1]].iter().enumerate() {
                visit(start + off, op, &held, &place);
                Self::step_provenance_op(op, symbols, &place, &mut held);
            }
        }
    }

    /// Per-op flow-sensitive set of `launch.buffers` indices whose address may reach each global
    /// memory op's base register at that exact instruction (absorbing unknown-origin pointers to
    /// all buffers).
    fn global_op_buffer_masks(&self, launch: &Launch) -> Vec<OpBufferMask> {
        let mut out = vec![OpBufferMask::default(); self.ops.len()];
        let n_buffers = launch.buffers.len();
        if n_buffers == 0 {
            return out;
        }
        let (block_start, _, succs) = self.provenance_blocks();
        for chunk_start in (0..n_buffers).step_by(PROVENANCE_CHUNK) {
            let chunk_end = (chunk_start + PROVENANCE_CHUNK).min(n_buffers);
            let mut symbols = vec![0u64; self.n_regs];
            for (reg, constant) in &self.constants {
                if let Constant::Symbol(name) = constant
                    && let Some((_, ParamValue::Buffer { buffer, .. })) =
                        launch.params.iter().find(|(p, _)| p == name)
                {
                    if *buffer >= chunk_start && *buffer < chunk_end {
                        symbols[*reg as usize] |= 1u64 << (*buffer - chunk_start);
                    } else {
                        symbols[*reg as usize] |= OTHER_PTR_BIT;
                    }
                }
            }
            self.visit_buffer_provenance_chunk(&symbols, &block_start, &succs, |pc, op, held, place| {
                let Some((base, _)) = global_access_of(op) else {
                    return;
                };
                let slot = place[base as usize];
                if slot == usize::MAX {
                    return;
                }
                let mask = held[slot];
                if mask & UNKNOWN_PTR_BIT != 0 {
                    out[pc].all = true;
                } else {
                    let mut bits = mask & KNOWN_BUF_MASK;
                    while bits != 0 {
                        let nth = bits.trailing_zeros() as usize;
                        out[pc].set(chunk_start + nth);
                        bits &= bits - 1;
                    }
                }
            });
        }
        out
    }

    /// Of at most `PROVENANCE_CHUNK` parameters `all_names[chunk]`, the word of those whose
    /// address the kernel looks at and the widest global access bytes reachable from each, as each
    /// statement finds what its registers may hold where each path to it leaves them.
    fn buffer_access_profile_each(
        &self,
        all_names: &[&str],
        chunk: Range<usize>,
        block_start: &[usize],
        succs: &[[Option<usize>; 2]],
    ) -> (u64, Vec<u32>) {
        debug_assert!(chunk.len() <= PROVENANCE_CHUNK);
        let mut symbols = vec![0u64; self.n_regs];
        for (reg, constant) in &self.constants {
            if let Constant::Symbol(name) = constant {
                let mut bits = 0u64;
                for (idx, known) in all_names.iter().enumerate() {
                    if *known == name.as_str() {
                        if chunk.contains(&idx) {
                            bits |= 1u64 << (idx - chunk.start);
                        } else {
                            bits |= OTHER_PTR_BIT;
                        }
                    }
                }
                symbols[*reg as usize] = bits;
            }
        }
        // A product added to an address goes on from it; a product of the address looks at it, as does anything else.
        let mut looks = 0u64;
        let mut max_bytes = vec![0u32; chunk.len()];
        self.visit_buffer_provenance_chunk(&symbols, block_start, succs, |_pc, op, held, place| {
            let of = |regs: &[u32]| {
                regs.iter()
                    .filter(|reg| place[**reg as usize] != usize::MAX)
                    .fold(0, |bits, reg| bits | held[place[*reg as usize]])
            };
            looks |= match &op.inst {
                PtxInst::Scalar { op: ScalarOp::MadLoU64 | ScalarOp::MadWideU32, .. } => of(&op.srcs[..2]),
                PtxInst::Scalar { op: ScalarOp::SelpB64, .. } => of(&op.srcs[2..]),
                _ if ptr_goes_on(op) => 0,
                _ => of(&op.srcs) | of(&op.decides),
            };
            if let Some((base, bytes)) = global_access_of(op) {
                let mask = of(&[base]);
                if mask & UNKNOWN_PTR_BIT != 0 {
                    for slot in &mut max_bytes {
                        *slot = (*slot).max(bytes);
                    }
                } else {
                    let mut bits = mask & KNOWN_BUF_MASK;
                    while bits != 0 {
                        let nth = bits.trailing_zeros() as usize;
                        max_bytes[nth] = max_bytes[nth].max(bytes);
                        bits &= bits - 1;
                    }
                }
            }
        });
        (looks & KNOWN_BUF_MASK, max_bytes)
    }

    /// Every instruction the audit must witness: the synchronization itself, and the back edges of
    /// the loops around it, since a loop's defects show from its second pass on.
    pub(crate) fn protocol_ops(&self) -> impl Iterator<Item = usize> + '_ {
        let synchronizes = |op: &Op| op.inst.is_collective() || op.inst.is_protocol();
        // A spin loop repeats only its poll, and only if that ever fails.
        let spins = |op: &Op| matches!(op.inst, PtxInst::MbarTryWait { .. });
        self.ops.iter().enumerate().filter(move |(pc, op)| match &op.inst {
            PtxInst::Bra { .. } if op.target <= *pc => {
                self.ops[op.target..*pc].iter().any(|op| synchronizes(op) && !spins(op))
            }
            _ => synchronizes(op),
        })
        .map(|(pc, _)| pc)
    }

    pub(crate) fn len(&self) -> usize {
        self.ops.len()
    }

    pub(crate) fn text(&self, pc: usize) -> String {
        self.stmts[self.ops[pc].stmt].to_string()
    }

    /// The instruction at `pc` with the label it follows, which tells apart instructions of the same text.
    pub(crate) fn place(&self, pc: usize) -> String {
        let stmt = self.ops[pc].stmt;
        let label = self.stmts[..stmt].iter().rev().find_map(|stmt| match stmt {
            PtxStmt::Label(name) => Some(name.as_str()),
            PtxStmt::Op { .. } => None,
        });
        match label {
            Some(label) => format!("`{}` after `{label}`", self.text(pc)),
            None => format!("`{}`", self.text(pc)),
        }
    }

    fn origin(&self, val: Val) -> String {
        if val.by == NOTHING {
            "a value nothing wrote".into()
        } else {
            format!("tensor data from `{}`", self.text(val.by as usize - 1))
        }
    }

    /// Whether lanes may differ in taking the forward branch at `pc`: only where nothing up to its
    /// join synchronizes, exits, leaves the region or may stay in it forever. True where the region
    /// loops. A warp-uniform predicate (`vote.sync.ballot.b32` etc.) may additionally skip
    /// warp-local TMEM data ops.
    fn check_optional(&self, pc: usize, warp_uniform: bool) -> Result<bool, String> {
        let join = self.ops[pc].target;
        if join <= pc {
            return Err("a backward branch".into());
        }
        let mut loops = false;
        for (at, op) in self.ops.iter().enumerate().take(join).skip(pc + 1) {
            let inside = match &op.inst {
                PtxInst::Bra { .. } => {
                    loops |= op.target <= at;
                    if op.target <= at && !op.counts {
                        self.check_retry(at)?;
                    }
                    op.target > pc && op.target <= join
                }
                PtxInst::Tcgen05Ld { .. }
                | PtxInst::Tcgen05St { .. }
                | PtxInst::Tcgen05Wait { .. }
                    if warp_uniform =>
                {
                    true
                }
                inst => inst.is_local(),
            };
            if !inside {
                return Err(format!("whether some lanes run `{}`", self.text(at)));
            }
        }
        Ok(loops)
    }

    /// Whether the branch at `pc`, back to an instruction before it, is only taken because another thread was faster: all
    /// that is done in between and that others see is one exchange with what an element was, and it is done again with what
    /// the element is instead. One of the threads that want the same element always gets it, so none waits forever.
    fn check_retry(&self, pc: usize) -> Result<(), String> {
        let branch = &self.ops[pc];
        let between = &self.ops[branch.target..pc];
        let is_retry = || {
            let mut swaps = between.iter().filter(|op| matches!(op.inst, PtxInst::AtomGlobalCas { .. }));
            let (swap, None) = (swaps.next()?, swaps.next()) else {
                return None;
            };
            let PtxInst::AtomGlobalCas { dst: found, addr, old, .. } = &swap.inst else {
                return None;
            };
            let (found, old, guard) = (*found, reg_of(old), branch.guard.as_ref()?);
            let [.., compared, moved] = between else {
                return None;
            };
            let is_quiet = |op: &Op| {
                matches!(
                    op.inst,
                    PtxInst::Scalar { .. } | PtxInst::Unpack { .. } | PtxInst::Pack { .. } | PtxInst::AtomGlobalCas { .. }
                )
            };
            let does = |op: &Op, any: [ScalarOp; 2]| matches!(op.inst, PtxInst::Scalar { op, .. } if any.contains(&op));
            // Every turn has `reg` from `op` and from nothing else.
            let writes = |reg: u32| between.iter().filter(|op| op.defs.contains(&reg)).count();
            let gives = |op: &Op, reg: u32| op.guard.is_none() && op.defs == [reg] && writes(reg) == 1;
            let holds = between.iter().all(is_quiet)
                && writes(reg_of(&addr.base)) == 0
                && gives(swap, found)
                && does(compared, [ScalarOp::SetpNeU32, ScalarOp::SetpNeU64])
                && compared.srcs.contains(&found)
                && compared.srcs.contains(&old)
                && !guard.negated
                && gives(compared, guard.pred)
                && does(moved, [ScalarOp::MovB32, ScalarOp::MovB64])
                && moved.srcs == [found]
                && gives(moved, old);
            holds.then_some(())
        };
        if self.turn_waits.contains(&pc) {
            return Ok(());
        }
        is_retry().ok_or_else(|| "a backward branch".into())
    }

    /// Finds the turns CTAs take and the tickets they draw, and holds them to what the proof of ticket-ordered turns
    /// (`Rime/Sync/Tickets.lean`, `Rime/Sync/AttentionTurns.lean`) assumes. A ticket ([`Op::ticket`]) is a relaxed add of
    /// 1 to a word whose address every CTA makes of the parameters alone. A turn is a spin, of nothing but an acquire
    /// load of the turn's word and its comparison with the CTA's rank, back while they differ ([`Program::turn_waits`]):
    /// (a) nothing but a release of the rank plus 1 writes that word; (b) nothing the rank is made of reads the CTA's
    /// place, and the kernel draws a ticket; (c) the spin is those two instructions; (d) the release follows the spin in
    /// the loop around it, with no return between, nothing in that loop goes past the release from before the spin and
    /// nothing between them leaves the loop but for the instruction after the release. That every CTA hands on each
    /// turn it takes, the machine follows ([`Warp::turns`]).
    fn find_turns(&mut self) -> Result<(), String> {
        let constant = |reg: u32, want: &dyn Fn(&Constant) -> bool| {
            self.constants.iter().any(|(r, constant)| *r == reg && want(constant))
        };
        let one = |reg: u32| constant(reg, &|c| matches!(c, Constant::Bits(1)));
        // Registers every CTA makes alike: each of their definitions of parameters and numbers alone.
        let mut alike = vec![true; self.n_regs];
        for (reg, c) in &self.constants {
            alike[*reg as usize] = matches!(c, Constant::Bits(_) | Constant::Symbol(_));
        }
        let mut fell = true;
        while fell {
            fell = false;
            for op in &self.ops {
                let of_params = match &op.inst {
                    PtxInst::Load { space: Space::Param, .. } => op.guard.is_none(),
                    PtxInst::Scalar { .. } => op.guard.is_none() && op.uses.iter().all(|reg| alike[*reg as usize]),
                    _ => false,
                };
                if !of_params {
                    for reg in &op.defs {
                        fell |= std::mem::replace(&mut alike[*reg as usize], false);
                    }
                }
            }
        }
        let mut tickets = 0;
        for op in &mut self.ops {
            if let PtxInst::AtomGlobalAddU32 { order: MemOrder::Relaxed, addr, src, .. } = &op.inst {
                op.ticket = one(reg_of(src)) && alike[reg_of(&addr.base) as usize];
                tickets += usize::from(op.ticket);
            }
        }
        // A register is made by each of its definitions.
        let defined_by = |reg: u32| self.ops.iter().filter(move |op| op.defs.contains(&reg));
        let (mut waits, mut ranks) = (Vec::new(), Vec::new());
        for (pc, op) in self.ops.iter().enumerate() {
            let (PtxInst::Bra { .. }, Some(guard)) = (&op.inst, &op.guard) else { continue };
            let first = op.target;
            if first + 2 != pc || guard.negated {
                continue;
            }
            let (load, compare) = (&self.ops[first], &self.ops[first + 1]);
            let (PtxInst::LoadAcquireU32 { dst: seen, addr }, PtxInst::Scalar { op: ScalarOp::SetpNeU32, dst: differs, .. }) =
                (&load.inst, &compare.inst)
            else {
                continue;
            };
            let place = || format!("the turn at {}", self.place(first));
            if load.guard.is_some() || compare.guard.is_some() || *differs != guard.pred || !compare.srcs.contains(seen) {
                return Err(format!("{}: (c) a spin is an acquire load and its comparison alone", place()));
            }
            let Some(&rank) = compare.srcs.iter().find(|reg| *reg != seen) else {
                return Err(format!("{}: (c) it compares the word with the CTA's rank", place()));
            };
            let (word, load_offset) = (reg_of(&addr.base), addr.offset);
            // (b) Of the rank and the turn's word, every definition back to the start: none reads the CTA's place.
            let mut slice = vec![false; self.n_regs];
            let mut todo = vec![rank, word];
            while let Some(reg) = todo.pop() {
                if std::mem::replace(&mut slice[reg as usize], true) {
                    continue;
                }
                for def in defined_by(reg) {
                    todo.extend(def.uses.iter().copied());
                }
            }
            let at_place = (0..self.n_regs as u32).any(|reg| {
                slice[reg as usize] && constant(reg, &|c| matches!(c, Constant::Special(SpecialReg::Ctaid(_))))
            });
            if at_place || tickets == 0 {
                return Err(format!("{}: (b) the rank and the turn's word come of a drawn ticket, not of %ctaid", place()));
            }
            // (a) What writes the word: releases of the rank plus 1 alone.
            let mut release = None;
            for (at, other) in self.ops.iter().enumerate() {
                let base = match &other.inst {
                    PtxInst::Store { space: Space::Global | Space::Cached(_), addr, .. }
                    | PtxInst::RedGlobal { addr, .. }
                    | PtxInst::AtomGlobalCas { addr, .. }
                    | PtxInst::AtomGlobalAddU32 { addr, .. } => reg_of(&addr.base),
                    PtxInst::StoreReleaseU32 { addr, src } => {
                        // An add of 1 to the rank on every lane it runs on: a guarded one leaves the value as it was where
                        // its guard fails.
                        let next = |def: &Op| match &def.inst {
                            PtxInst::Scalar { op: ScalarOp::AddU32, .. } => {
                                def.guard.is_none() && def.srcs.contains(&rank) && def.srcs.iter().any(|reg| one(*reg))
                            }
                            _ => false,
                        };
                        let base = reg_of(&addr.base);
                        if base == word {
                            // A value of no statement's (a constant) is no rank plus 1.
                            let defs: Vec<usize> =
                                self.ops.iter().enumerate().filter(|(_, op)| op.defs.contains(&reg_of(src))).map(|(at, _)| at).collect();
                            if defs.is_empty() || !defs.iter().all(|&at| next(&self.ops[at])) {
                                return Err(format!("{}: (a) its release hands on the rank plus 1", place()));
                            }
                            // The rank it adds 1 to is the one the spin compared: the adds come before the release, and
                            // nothing defines the rank between the first of the spin and those adds, and the release.
                            if at > pc {
                                let from = defs.iter().copied().chain([first]).min().unwrap_or(first);
                                if defs.iter().any(|&def| def >= at) || self.ops[from + 1..at].iter().any(|op| op.defs.contains(&rank)) {
                                    return Err(format!("{}: (a) its release hands on the rank it waited with, plus 1", place()));
                                }
                            }
                            if addr.offset != load_offset {
                                return Err(format!("{}: (a) its release writes the word it waits on", place()));
                            }
                            if at > pc && release.is_none() {
                                release = Some(at);
                            }
                        }
                        continue;
                    }
                    _ => continue,
                };
                if base == word {
                    return Err(format!("{}: (a) only the release of a turn writes its word", place()));
                }
            }
            let Some(release) = release else {
                return Err(format!("{}: (d) the release of the turn follows it", place()));
            };
            // (d) In the loop around the spin and the release, nothing goes past the release from before the spin but the
            // loop's end on its count (`counted_ends`), once every turn it takes is taken; nothing between them leaves.
            let around = self.loops.iter().filter(|l| l.first <= first && l.last >= release).min_by_key(|l| l.last - l.first);
            let (start, end) = around.map_or((0, self.ops.len()), |l| (l.first, l.last + 1));
            let counted = if around.is_some() { self.counted_ends(start..end) } else { vec![false; end - start] };
            for (at, other) in self.ops.iter().enumerate().take(end).skip(start) {
                let leaves = match &other.inst {
                    PtxInst::Ret => (first..=release).contains(&at),
                    PtxInst::Bra { .. } if at < first => other.target > release + 1 && !counted[at - start],
                    PtxInst::Bra { .. } if at > pc && at < release => other.target < start || other.target > release + 1,
                    _ => false,
                };
                if leaves {
                    return Err(format!("{}: (d) every CTA that waits hands its turn on, at {}", place(), self.place(at)));
                }
            }
            waits.push(pc);
            ranks.push(rank);
        }
        self.turn_waits = waits;
        self.turn_ranks = ranks;
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------
// Launch
// ------------------------------------------------------------------------------------------------

/// The integers of a buffer, each made from its place when read: a launch of a long buffer takes no memory for them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Words {
    pub(crate) count: u64,
    pub(crate) pattern: Pattern,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Pattern {
    Constant(u32),
    Index,
    Reversed,
    Alternating,
    /// Group offsets spanning `0..=end`.
    Split { end: u64 },
    WorkPage { source: rime_schedule::dynamic_work::WorkSource, table: usize, limit: u32 },
}

impl Words {
    pub(super) fn get(self, i: u64) -> Option<u32> {
        (i < self.count).then(|| match self.pattern {
            Pattern::Constant(value) => value,
            Pattern::WorkPage { source, table, limit } => {
                use rime_schedule::dynamic_work::{DYN_FLAG_ACTIVE, OFF_FLAGS, OFF_KV_ACTIVE_SLOTS, WorkSource};
                let offset = (i * 4) as u32;
                if offset == OFF_FLAGS {
                    DYN_FLAG_ACTIVE
                } else if let Some((pointer, capacity, slot, _)) = source.table() {
                    if offset == pointer {
                        buffer_address(table) as u32
                    } else if offset == pointer + 4 {
                        (buffer_address(table) >> 32) as u32
                    } else if offset == capacity || (offset == OFF_KV_ACTIVE_SLOTS && matches!(source, WorkSource::RowReads(_))) {
                        slot.saturating_add(1)
                    } else {
                        0
                    }
                } else {
                    limit
                }
            }
            Pattern::Index => i as u32,
            Pattern::Reversed => (self.count - 1 - i) as u32,
            Pattern::Alternating => (i & 1) as u32,
            Pattern::Split { end } => (u128::from(i) * u128::from(end) / u128::from((self.count - 1).max(1))) as u32,
        })
    }

    /// Model the same launch with the selected header word instead
    /// of interpreting unrelated integer samples as device pointers.
    pub(crate) fn bind_work_page(
        &mut self, source: rime_schedule::dynamic_work::WorkSource, table: usize,
    ) -> Option<Buffer> {
        let limit = self.get(self.count - 1)?;
        self.pattern = Pattern::WorkPage { source, table, limit };
        let (_, _, slot, pitch) = source.table()?;
        let bytes = (u64::from(slot) + 1) * u64::from(pitch);
        Some(Buffer {
            bytes, first: 0, words: Some(Words { count: bytes / 4, pattern: Pattern::Constant(limit) }),
            word_bytes: 4, writable: false, initialized: true, is_scratch: false,
            unique_writes: false, async_rows: true,
        })
    }

    /// A PTX register need not have the stride of the operand. Consecutive 32-bit words can be
    /// read as a pair and the high half of an eight-byte integer is zero.
    fn load(self, stride: u32, offset: u64, bytes: u32) -> Option<u64> {
        let mut value = 0;
        let mut read = 0;
        while read < bytes {
            let at = offset + u64::from(read);
            let word = self.get(at / u64::from(stride))?;
            let first = (at % u64::from(stride)) as u32;
            let take = (stride - first).min(bytes - read);
            let part = u64::from(word) >> (first * 8);
            value |= crate::codegen::semantics::low(take * 8, part) << (read * 8);
            read += take;
        }
        Some(value)
    }
}

/// What the kernel finds in one global buffer.
#[derive(Debug, Clone)]
pub(crate) struct Buffer {
    pub(crate) bytes: u64,
    /// How far past a multiple of 16 bytes it starts.
    pub(crate) first: u64,
    /// Integer contents that steer the kernel (offsets, lengths, ids); `None` is tensor data.
    pub(crate) words: Option<Words>,
    /// Bytes per element of `words`.
    pub(crate) word_bytes: u32,
    pub(crate) writable: bool,
    /// Whether it holds values at launch (an operand, or a zeroed result) that may be added into.
    pub(crate) initialized: bool,
    /// Whether this buffer is a kernel-declared scratch workspace (strictly bounds/provenance checked).
    pub(crate) is_scratch: bool,
    /// Whether this scratch contracts that every byte is written at most once across all threads and clusters.
    pub(crate) unique_writes: bool,
    /// Whether each of its rows starts where `cp.async` copies from, at a multiple of its smallest copy, wherever the
    /// ABI lets its extents be: registers carry rows that do not.
    pub(crate) async_rows: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorMapTarget {
    /// ABI-declared read-only `TmaInput`; TMA stores through this map are forbidden.
    ReadOnlyInput,
    /// ABI-declared `TmaOutput` targeting a buffer with exact rank, dims, boxes, and strides.
    Output(MapGeometry),
    /// Numerical PTX evaluator (`machine::numbers`) map backed by `Tally::tensor_store`.
    Numerical,
}

#[derive(Debug, Clone)]
pub(crate) enum ParamValue {
    /// A scalar, as the 8 bytes `ld.param` reads.
    Word(u64),
    /// The address of the buffer with number `buffer`, `offset` bytes after its [`Buffer::first`].
    Buffer { buffer: usize, offset: u64 },
    /// A tensor map copying boxes of this shape, tagged with its read-only/output/numerical target.
    TensorMap(BoxShape, TensorMapTarget),
}

/// The rows that a copy of a tensor map's box puts into shared memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoxShape {
    pub(crate) rows: u32,
    pub(crate) row_bytes: u32,
    pub(crate) swizzle: Swizzle,
    pub(crate) rank: u8,
    pub(crate) data_type: TmaDataType,
    pub(crate) is_output: bool,
    pub(crate) writable: bool,
    pub(crate) initialized: bool,
}

impl BoxShape {
    /// What a copy of it counts as having come.
    pub(crate) const fn bytes(self) -> u32 {
        self.rows * self.row_bytes
    }

    /// The bytes of shared memory from `to` on that a copy of it writes, as `(start, bytes)` in order: rows at least a
    /// line of the swizzle apart, each 16 bytes where the swizzle has them (`semantics::box_address`, as
    /// NV.Async.TensorMap.tileBytes). What lies between rows stays as it was.
    pub(crate) fn pieces(self, to: u32) -> Vec<(u32, u32)> {
        let Self { rows, row_bytes, swizzle, .. } = self;
        // Rows of whole lines lie next to each other, and each swizzles its bytes within its own lines.
        if swizzle == Swizzle::None || row_bytes.is_multiple_of(swizzle.span()) {
            return vec![(to, rows * row_bytes)];
        }
        let mut pieces: Vec<(u32, u32)> = Vec::new();
        for row in 0..rows {
            let mut chunks: Vec<(u32, u32)> = (0..row_bytes)
                .step_by(16)
                .map(|byte| (semantics::box_address(swizzle, to, row, row_bytes, byte), (row_bytes - byte).min(16)))
                .collect();
            chunks.sort_unstable();
            for (at, bytes) in chunks {
                match pieces.last_mut() {
                    Some((from, len)) if *from + *len == at => *len += bytes,
                    _ => pieces.push((at, bytes)),
                }
            }
        }
        pieces
    }
}

/// One launch of the kernel: everything the driver passes and the hardware decides.
#[derive(Debug, Clone)]
pub(crate) struct Launch {
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) cluster: [u32; 3],
    pub(crate) smem_bytes: u32,
    pub(crate) params: Vec<(String, ParamValue)>,
    pub(crate) shared_symbol: Option<String>,
    pub(crate) buffers: Vec<Buffer>,
    /// Whether the target adds vectors to global memory.
    pub(crate) vector_reductions: bool,
    /// Check that every address stays inside its buffer: only where the integer operands do too.
    pub(crate) in_bounds: bool,
    /// Whether this launch needs per-cluster sparse scratch read/write conflict tracking
    /// (enabled only for writable scratches on small grids not already proven symbolically).
    pub(crate) track_scratch_races: bool,
    /// Tiles `clusterlaunchcontrol` still hands out, in order, before it reports none left.
    pub(crate) pending_tiles: Vec<[u32; 3]>,
    /// The most turns a thread takes around loops that walk none of the launch's memory (`GeneratedKernel::turns`).
    pub(crate) turns: u64,
}

/// Extracts element `elem` at `byte_offset + elem * ty.bytes()` of a little-endian scalar parameter
/// word for `ld.param[.v2|.v4].<ty>` (PTX ISA 9.7.10.8).
pub(crate) fn extract_param_elem(word: u64, ty: PtxType, byte_offset: i64, elem: usize) -> Option<u64> {
    let bytes = ty.bytes();
    if !matches!(bytes, 1 | 2 | 4 | 8) || byte_offset < 0 {
        return None;
    }
    let off = u32::try_from(byte_offset).ok()?.checked_add((elem as u32).checked_mul(bytes)?)?;
    if off.checked_add(bytes)? > 8 {
        return None;
    }
    let shifted = word >> (off * 8);
    let mask = if bytes == 8 { u64::MAX } else { (1u64 << (bytes * 8)) - 1 };
    Some(shifted & mask)
}

impl Launch {
    /// Steps after which one warp of the launch counts as looping forever, so that a kernel that never exits is
    /// reported: as many as its program has statements, once more than the words of memory the launch holds and the
    /// turns its kernel states (`turns`). A loop that ends walks what the launch holds, a word of it a turn or more, or
    /// is one of those its kernel counts; one that does neither never ends.
    pub(crate) fn runaway_steps(&self, statements: usize) -> u64 {
        let buffers = self.buffers.iter().map(|buffer| buffer.bytes.div_ceil(4)).fold(0u64, u64::saturating_add);
        let words = buffers.saturating_add(u64::from(self.smem_bytes.div_ceil(4)));
        (statements as u64).saturating_mul(words.saturating_add(self.turns).saturating_add(1))
    }

    /// What `ld.param` reads of parameter `index`.
    fn param_elem(&self, index: usize, ty: PtxType, byte_offset: i64, elem: usize) -> Option<u64> {
        match self.params.get(index)?.1 {
            ParamValue::Word(word) => extract_param_elem(word, ty, byte_offset, elem),
            ParamValue::Buffer { buffer, offset }
                if elem == 0 && byte_offset == 0 && ty.bytes() == 8 =>
            {
                Some(buffer_address(buffer) + self.buffers[buffer].first + offset)
            }
            _ => None,
        }
    }

    /// The buffer that `bytes` at `at` are inside of, and where: at which byte from the multiple of 16 that
    /// [`Buffer::first`] counts from.
    fn place(&self, at: u64, bytes: u32) -> Option<(usize, usize)> {
        let offset = at & ((1 << BUFFER_SHIFT) - 1);
        let index = usize::try_from((at >> BUFFER_SHIFT).checked_sub(1)?).ok()?;
        let buffer = self.buffers.get(index)?;
        let within = offset.checked_sub(buffer.first)?;
        (within + u64::from(bytes) <= buffer.bytes).then_some((index, offset as usize))
    }

    /// The `i`th integer of those `bytes` wide from `at`; `None` where the buffer holds tensor data.
    fn word(&self, at: u64, i: usize, bytes: u32) -> Option<u64> {
        let (buffer, offset) = self.place(at, 0)?;
        let buffer = &self.buffers[buffer];
        let offset = offset as u64 - buffer.first + i as u64 * u64::from(bytes);
        buffer.words?.load(buffer.word_bytes, offset, bytes)
    }
}

/// Bits of one page of [`Bytes`], a byte each.
const PAGE_WORDS: usize = 64;
const PAGE_BYTES: usize = PAGE_WORDS * 64;

/// Exactly the adjacent spans a warp touches in lane order. Repeated and nonmonotone
/// addresses stay separate. Coverage, race detection and initialization use the same spans.
fn intervals(mask: u32, at: &[u64; LANES], bytes: u32, mut visit: impl FnMut(Range<usize>) -> bool) -> bool {
    let mut active = lanes(mask);
    let Some(first) = active.next() else { return true };
    let width = bytes as usize;
    let offset = |lane: usize| (at[lane] & ((1 << BUFFER_SHIFT) - 1)) as usize;
    let mut start = offset(first);
    let mut end = start + width;
    for lane in active {
        let next = offset(lane);
        if next != end {
            if !visit(start..end) {
                return false;
            }
            start = next;
        }
        end = next + width;
    }
    visit(start..end)
}

/// A set of a buffer's bytes, in pages that exist once a byte of theirs is in it: the clusters a launch runs touch
/// little of a long buffer, and the set takes the memory of what they touched, not of the buffer.
#[derive(Debug, Clone, Default)]
struct Bytes {
    pages: BTreeMap<usize, Box<[u64; PAGE_WORDS]>>,
    len: usize,
}

impl Bytes {
    fn none_of(len: usize) -> Self {
        Self { pages: BTreeMap::new(), len }
    }

    /// None of `buffer`'s, counted as [`Launch::place`] does. What comes before it nobody has to write.
    fn none_in(buffer: &Buffer) -> Self {
        let mut bytes = Self::none_of((buffer.first + buffer.bytes) as usize);
        bytes.insert(0..buffer.first as usize);
        bytes
    }

    fn insert(&mut self, span: Range<usize>) {
        let mut at = span.start;
        while at < span.end {
            let page = self.pages.entry(at / PAGE_BYTES).or_insert_with(|| Box::new([0; PAGE_WORDS]));
            let end = span.end.min((at / PAGE_BYTES + 1) * PAGE_BYTES);
            while at < end {
                let bit = at % 64;
                let count = (64 - bit).min(end - at);
                page[at / 64 % PAGE_WORDS] |= (u64::MAX >> (64 - count)) << bit;
                at += count;
            }
        }
    }

    fn union(&mut self, other: Self) {
        for (index, theirs) in other.pages {
            let ours = self.pages.entry(index).or_insert_with(|| Box::new([0; PAGE_WORDS]));
            ours.iter_mut().zip(theirs.iter()).for_each(|(word, other)| *word |= other);
        }
    }

    /// Inserts the `bytes` from each address that a lane of `mask` has in `at`, all in this buffer.
    fn insert_lanes(&mut self, mask: u32, at: &[u64; LANES], bytes: u32) {
        intervals(mask, at, bytes, |span| { self.insert(span); true });
    }

    /// Whether all of `span` is in it: a page at a time, and of each page a word at a time, as [`Self::insert`] puts
    /// them there.
    fn has(&self, span: Range<usize>) -> bool {
        let mut at = span.start;
        while at < span.end {
            let Some(page) = self.pages.get(&(at / PAGE_BYTES)) else {
                return false;
            };
            let end = span.end.min((at / PAGE_BYTES + 1) * PAGE_BYTES);
            while at < end {
                let bit = at % 64;
                let count = (64 - bit).min(end - at);
                let all = (u64::MAX >> (64 - count)) << bit;
                if page[at / 64 % PAGE_WORDS] & all != all {
                    return false;
                }
                at += count;
            }
        }
        true
    }

    fn first_missing(&self) -> Option<usize> {
        let mut at = 0;
        for (&index, page) in &self.pages {
            if index * PAGE_BYTES != at {
                break;
            }
            if let Some(word) = page.iter().position(|word| *word != u64::MAX) {
                at += word * 64 + page[word].trailing_ones() as usize;
                break;
            }
            at += PAGE_BYTES;
        }
        (at < self.len).then_some(at)
    }
}

/// Sparse set of half-open byte intervals `[start, end)` for O(touched ranges) scratch race
/// detection without allocating full-buffer bitmaps. Also records the earliest byte written by two
/// overlapping intervals so write-once producer contracts (`Buffer::unique_writes`) catch exact
/// intra-cluster duplicate/cross-lane write overlaps.
#[derive(Debug, Clone, Default)]
struct Spans {
    ranges: Vec<(usize, usize)>,
    overlap: Option<usize>,
}

impl Spans {
    fn note_overlap(&mut self, byte: usize) {
        self.overlap = Some(self.overlap.map_or(byte, |cur| cur.min(byte)));
    }

    fn insert(&mut self, span: Range<usize>) {
        if span.start >= span.end {
            return;
        }
        if let Some(last) = self.ranges.last_mut()
            && span.start <= last.1
            && last.0 <= span.end
        {
            let lo = span.start.max(last.0);
            let hi = span.end.min(last.1);
            last.0 = last.0.min(span.start);
            last.1 = last.1.max(span.end);
            if lo < hi {
                self.note_overlap(lo);
            }
            return;
        }
        self.ranges.push((span.start, span.end));
    }

    fn insert_lanes(&mut self, mask: u32, at: &[u64; LANES], bytes: u32) {
        intervals(mask, at, bytes, |span| { self.insert(span); true });
    }

    fn normalize(&mut self) {
        if self.ranges.len() <= 1 {
            return;
        }
        self.ranges.sort_unstable_by_key(|&(s, _)| s);
        let mut write = 0usize;
        for i in 1..self.ranges.len() {
            let (s, e) = self.ranges[i];
            if s <= self.ranges[write].1 {
                if s < self.ranges[write].1 {
                    self.note_overlap(s);
                }
                self.ranges[write].1 = self.ranges[write].1.max(e);
            } else {
                write += 1;
                self.ranges[write] = (s, e);
            }
        }
        self.ranges.truncate(write + 1);
    }

    /// First overlapping byte between two normalized interval lists.
    fn first_intersection(&self, other: &Self) -> Option<usize> {
        let (mut i, mut j) = (0, 0);
        while i < self.ranges.len() && j < other.ranges.len() {
            let (a0, a1) = self.ranges[i];
            let (b0, b1) = other.ranges[j];
            let lo = a0.max(b0);
            if lo < a1.min(b1) {
                return Some(lo);
            }
            if a1 < b1 {
                i += 1;
            } else {
                j += 1;
            }
        }
        None
    }

    /// Every access was checked inside this follower's buffer with
    /// the same translation, so normalized spans stay ordered.
    fn translated(&self, by: u64) -> Self {
        let moved = |offset: usize| (offset as u64).wrapping_add(by) as usize;
        Self {
            ranges: self.ranges.iter().map(|&(start, end)| (moved(start), moved(end))).collect(),
            overlap: self.overlap.map(moved),
        }
    }

    fn union_with(&mut self, other: &Self) {
        if other.ranges.is_empty() {
            return;
        }
        self.ranges.extend_from_slice(&other.ranges);
        self.normalize();
    }
}

/// How far a launch got in its loops: the most any cluster did.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Rounds {
    /// Phases one barrier completed.
    pub(crate) phases: u32,
    /// Times the warps of a CTA met at `bar.sync`.
    pub(crate) meetings: u32,
    /// Batches in one trip.
    pub(crate) trip: usize,
}

impl Rounds {
    pub(crate) fn most(self, other: Self) -> Self {
        Self {
            phases: self.phases.max(other.phases),
            meetings: self.meetings.max(other.meetings),
            trip: self.trip.max(other.trip),
        }
    }
}

/// What a set of launches exercised.
#[derive(Debug, Clone)]
pub(crate) struct Coverage {
    /// Per program index, whether some lane executed it.
    pub(crate) executed: Vec<bool>,
    /// Of the last launch.
    pub(crate) rounds: Rounds,
    /// How all launches overlapped their asynchronous work.
    pub(crate) pipelines: Pipelines,
    /// For each buffer, each statement that moves some of it. One whose address is unknown may move some of any buffer.
    pub(crate) moves: BTreeMap<(usize, usize), Moves>,
    /// For each buffer that started past a multiple of 16 bytes: the most that a lane then moved at once elsewhere than at
    /// a multiple of so many bytes.
    pub(crate) needs: BTreeMap<usize, u32>,
    /// Per program index, the buffer it last moved some of, and in which launch.
    moved: Vec<Option<(usize, usize)>>,
    /// The launches being run, and how many there were before.
    launches: Vec<LaunchCoverage>,
    before: usize,
    /// Turns of loops that warps took at once ([`alike`]).
    pub(crate) alike_turns: u64,
}

/// How a statement moves some of a buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Moves {
    /// How many bytes a lane moves at once.
    pub(crate) bytes: u32,
    /// The first and the last launch where it does.
    pub(crate) launches: [usize; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScratchRace {
    CrossCluster(usize),
    DuplicateWrite(usize),
}

#[derive(Debug, Clone, Default)]
struct ScratchClusterAccess {
    any_written: Spans,
    any_read: Spans,
    any_added: Spans,
    race: Option<ScratchRace>,
}

/// How an instruction uses bytes of a scratch buffer: reads them, writes them, or adds to them (`red`, `atom`), which
/// reads them and writes them at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScratchUse {
    Read,
    Write,
    Add,
}

impl ScratchClusterAccess {
    /// Takes in a cluster's bytes `written`, `read` and `added` to, noting the first byte it races on with those before:
    /// one cluster's write of a byte another writes, reads or adds to, or its read of a byte another adds to. Clusters
    /// adding to the same bytes do not race, each add whole.
    fn merge(&mut self, written: &Spans, read: &Spans, added: &Spans, prior_race: Option<ScratchRace>) {
        if self.race.is_none() {
            let before = [(&self.any_written, written), (&self.any_written, read), (&self.any_read, written)];
            let adds = [(&self.any_written, added), (&self.any_read, added), (&self.any_added, written), (&self.any_added, read)];
            self.race = prior_race.or_else(|| {
                before
                    .into_iter()
                    .chain(adds)
                    .find_map(|(had, has)| had.first_intersection(has))
                    .map(ScratchRace::CrossCluster)
            });
        }
        self.any_written.union_with(written);
        self.any_read.union_with(read);
        self.any_added.union_with(added);
    }
}

#[derive(Debug, Clone, Default)]
struct LaunchCoverage {
    rounds: Rounds,
    /// Bytes written, for each buffer that it has to write all of.
    written: Vec<Option<Bytes>>,
    /// Per scratch buffer, union of all clusters' reads and writes plus any detected cross-cluster race.
    scratch_access: Vec<Option<ScratchClusterAccess>>,
    /// A store happened only for data-dependent lanes, so `written` is a lower bound.
    conditional_store: bool,
    stores: LaunchStores,
}

impl Coverage {
    pub(crate) fn new(program: &Program<'_>, smem_bytes: u32) -> Self {
        Self {
            executed: vec![false; program.len()],
            rounds: Rounds::default(),
            pipelines: Pipelines::new(smem_bytes),
            moves: BTreeMap::new(),
            needs: BTreeMap::new(),
            moved: vec![None; program.len()],
            launches: Vec::new(),
            before: 0,
            alike_turns: 0,
        }
    }

    /// Starts `launches`, each with the buffers it has to write all of. Their clusters may run in any order from here on.
    pub(crate) fn begin<'l>(&mut self, launches: impl IntoIterator<Item = (&'l Launch, Vec<usize>)>) {
        self.before += self.launches.len();
        let launches = launches.into_iter().map(|(launch, owed)| {
            let written = launch
                .buffers
                .iter()
                .enumerate()
                .map(|(i, buffer)| owed.contains(&i).then(|| Bytes::none_in(buffer)))
                .collect();
            let scratch_access = launch
                .buffers
                .iter()
                .map(|b| (launch.track_scratch_races && b.is_scratch && b.writable).then(ScratchClusterAccess::default))
                .collect();
            LaunchCoverage { written, scratch_access, ..LaunchCoverage::default() }
        });
        self.launches = launches.collect();
    }

    /// One to note other clusters of the same launches in, at the same time.
    pub(crate) fn apart(&self) -> Self {
        let written = |launch: &LaunchCoverage| -> Vec<Option<Bytes>> {
            launch.written.iter().map(|bytes| bytes.as_ref().map(|bytes| Bytes::none_of(bytes.len))).collect()
        };
        let scratch_access = |launch: &LaunchCoverage| -> Vec<Option<ScratchClusterAccess>> {
            launch
                .scratch_access
                .iter()
                .map(|slot| slot.as_ref().map(|_| ScratchClusterAccess::default()))
                .collect()
        };
        let launches = self.launches.iter();
        Self {
            executed: vec![false; self.executed.len()],
            rounds: Rounds::default(),
            pipelines: self.pipelines.apart(),
            moves: BTreeMap::new(),
            needs: BTreeMap::new(),
            moved: vec![None; self.moved.len()],
            before: self.before,
            alike_turns: 0,
            launches: launches
                .map(|l| LaunchCoverage {
                    written: written(l),
                    scratch_access: scratch_access(l),
                    ..LaunchCoverage::default()
                })
                .collect(),
        }
    }

    /// Adds what `other` saw, which [`Self::apart`] made.
    pub(crate) fn add(&mut self, other: Self) {
        self.alike_turns += other.alike_turns;
        self.executed.iter_mut().zip(other.executed).for_each(|(ran, other)| *ran |= other);
        other.moves.into_iter().for_each(|((buffer, pc), moves)| self.add_moves(buffer, pc, moves));
        other.needs.into_iter().for_each(|(buffer, bytes)| self.note_need(buffer, bytes));
        let sets = self.pipelines.add(other.pipelines);
        for (launch, other) in self.launches.iter_mut().zip(other.launches) {
            launch.rounds = launch.rounds.most(other.rounds);
            launch.conditional_store |= other.conditional_store;
            for (written, other) in launch.written.iter_mut().flatten().zip(other.written.into_iter().flatten()) {
                written.union(other);
            }
            for (slot, other_slot) in launch.scratch_access.iter_mut().zip(other.scratch_access) {
                if let (Some(acc), Some(other_acc)) = (slot, other_slot) {
                    acc.merge(&other_acc.any_written, &other_acc.any_read, &other_acc.any_added, other_acc.race);
                }
            }
            launch.stores.add(other.stores, &sets);
        }
    }

    /// Ends the launch `index` of those begun, all of whose clusters ran.
    pub(crate) fn end(&mut self, index: usize) {
        let launch = &mut self.launches[index];
        self.rounds = launch.rounds;
        self.pipelines.stores.end_launch(std::mem::take(&mut launch.stores));
    }

    /// First `(buffer_index, race)` where a scratch buffer experienced a cross-cluster or duplicate-write race.
    pub(crate) fn scratch_race(&self, index: usize) -> Option<(usize, ScratchRace)> {
        self.launches[index]
            .scratch_access
            .iter()
            .enumerate()
            .find_map(|(buf, slot)| slot.as_ref()?.race.map(|race| (buf, race)))
    }

    /// The first byte of `buffer` that nothing in launch `index` wrote, unless what it wrote depends on data.
    pub(crate) fn unwritten(&self, index: usize, buffer: usize) -> Option<usize> {
        let launch = &self.launches[index];
        launch.written[buffer].as_ref()?.first_missing().filter(|_| !launch.conditional_store)
    }

    /// The first byte of `buffer` that nothing in launch `index` unconditionally wrote
    /// (never waived by `conditional_store`).
    pub(crate) fn strict_unwritten(&self, index: usize, buffer: usize) -> Option<usize> {
        self.launches[index].written[buffer].as_ref()?.first_missing()
    }

    /// The lanes of `mask` wrote `bytes` each at `at` in `buffer` of launch `index`.
    fn mark(&mut self, index: usize, buffer: usize, mask: u32, at: &[u64; LANES], bytes: u32) {
        if let Some(written) = &mut self.launches[index].written[buffer] {
            written.insert_lanes(mask, at, bytes);
        }
    }

    fn mark_span(&mut self, index: usize, buffer: usize, span: Range<usize>) {
        if let Some(written) = &mut self.launches[index].written[buffer] {
            written.insert(span);
        }
    }

    pub(crate) fn note_need(&mut self, buffer: usize, bytes: u32) {
        let most = self.needs.entry(buffer).or_insert(bytes);
        *most = bytes.max(*most);
    }

    fn add_moves(&mut self, buffer: usize, pc: usize, more: Moves) {
        let Moves { launches: [first, last], .. } = self.moves.entry((buffer, pc)).or_insert(more);
        (*first, *last) = ((*first).min(more.launches[0]), (*last).max(more.launches[1]));
    }

    /// The lanes of `mask` store at `at` in launch `index`: `store`, if a vector could have held more of it.
    fn note_store(
        &mut self,
        index: usize,
        runs: &mut LaneRuns,
        mask: u32,
        at: &[u64; LANES],
        store: Option<ScalarStore>,
    ) {
        match store {
            Some(store) => {
                self.pipelines.stores.store(&mut self.launches[index].stores, runs, mask, at, store);
            }
            None => runs.end(mask),
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Machine state
// ------------------------------------------------------------------------------------------------

/// Why a lane stands still at its instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Park {
    /// For the rest of its warp.
    Warp,
    /// For the rest of its warpgroup.
    Group,
    /// At `bar.sync id`, for `need` lanes.
    Bar { id: u32, need: u32 },
    /// For a barrier phase or its cluster peers.
    Poll,
}

/// A register an asynchronous instruction still uses, so nothing may overwrite it.
#[derive(Debug, Clone, Copy)]
struct Busy {
    ticket: u32,
    /// Not to be read either: a `wgmma` accumulator. (Reading a `tcgen05.ld` result waits for it.)
    unreadable: bool,
}

/// Accesses remembered by [`Machine::access`].
const RECENT: usize = 64;

struct Warp {
    regs: Regs,
    /// Of the lanes that do not run right now: those that do are at [`Machine::pc`].
    pc: [u32; LANES],
    /// The lanes there are, and those that have not exited.
    own: u32,
    live: u32,
    parked: u32,
    park: [Park; LANES],
    clock: Clock,
    /// Observations of only some lanes, until the warp synchronizes.
    partial: Vec<(u32, Clock)>,
    /// Time of this warp's next event; advances whenever it publishes its clock.
    now: u32,
    /// Advances at every synchronization of all lanes of the warp.
    epoch: u32,
    /// Per lane, a time up to which a `fence.proxy.async` of its own followed whatever it did in shared memory, and the
    /// lanes that did something there since (split by CTA-local vs remote cluster-peer shared accesses).
    fenced: [u32; LANES],
    unfenced: u32,
    /// [`Self::fenced_by`] of each lane when all lanes last met.
    met: [u32; LANES],
    cluster_fenced: [u32; LANES],
    cluster_unfenced: u32,
    cluster_met: [u32; LANES],
    steps: u64,
    /// Per register, and how many there are.
    busy: Vec<Option<Busy>>,
    n_busy: usize,
    /// Step of each register's last write by an ordinary instruction, where a `wgmma.fence` has to follow it,
    /// and of the last such fence.
    last_def: Vec<u64>,
    wgmma_fence: Option<u64>,
    copies_open: [Option<u32>; LANES],
    /// Per lane, the groups it did not wait for yet, each with the number of the last group committed before it.
    copies: Vec<VecDeque<(u32, u32)>>,
    /// Per lane, where the kernel has copies arrive at barriers.
    arriving: Vec<LaneCopies>,
    /// The number of the last group that lane 0 committed.
    committed: u32,
    /// The lane that issues the warp's products, and what it had observed before the last of them.
    tracked: Option<(usize, Clock)>,
    /// `tcgen05.commit`s so far, and the products since the last one.
    commits: u32,
    products: Option<Products>,
    wgmma_open: Option<u32>,
    wgmma: VecDeque<u32>,
    /// The lane that issues the warp's bulk copies (`cp.reduce.async.bulk`), the ticket of its open bulk group, and those
    /// of the groups it committed and has not waited for, the oldest first.
    bulk_lane: Option<usize>,
    bulk_open: Option<u32>,
    bulk: VecDeque<u32>,
    tmem_reads: Option<u32>,
    tmem_writes: Option<u32>,
    tmem_time: u32,
    cluster_arrivals: usize,
    /// Whether a cluster barrier it waited on ended, so every CTA of its cluster runs.
    met_cluster: bool,
    /// The waits its lanes saw end, and what they did in shared memory.
    waits: Apart,
    touches: Apart,
    /// Per lane, its last failed barrier poll and [`Machine::completions`] at that time.
    polled: [(usize, u64); LANES],
    /// Bounded transitive per-lane visibility clock (`lane_seen[reader][writer] = max warp time
    /// observed`) populated only when partial-warp `bar.warp.sync` executes; cleared on full
    /// warp convergence.
    lane_seen: Option<Box<[[u32; LANES]; LANES]>>,
    /// What the warp knew at the end of each of its past times, from time 1.
    past: Vec<Knowledge>,
    /// Laps taken of each of the program's loops.
    laps: Vec<u32>,
    /// Of each of the program's loops, how the warp fared taking its turns at once ([`alike`]).
    alike_tries: Vec<alike::Tries>,
    arithmetic: Vec<values::Saved>,
    /// What its products so far had reason to wait for, what its loads had, and what it needed to know to
    /// read values out of shared memory that may steer it.
    product_needs: Knowledge,
    load_needs: Knowledge,
    informed: Knowledge,
    /// Lane 0's open `cp.async` group, the bytes the whole warp's brings, and groups committed.
    copy_batch: Option<Batch>,
    copy_bytes: u32,
    groups: u32,
    copies_of_lane_0: Stages,
    /// Ordinary stores into shared memory, by statement.
    fills: BTreeMap<usize, Fills>,
    /// Loads actually issued, by program location: loop turn and participating lanes.
    packets: BTreeMap<usize, (u64, u32)>,
    /// The first global store since the last load from tensor memory; `None` before any store.
    drained: Option<Drained>,
    store_runs: LaneRuns,
    /// Per page of shared memory, the words that were written and all lanes have seen, when its version was one less
    /// than the number beside them. They have for as long as nothing writes there.
    open: Vec<(u32, u64)>,
    /// The access last made by some statements, with the statement, time and epoch.
    recent: [(u32, u32, u32, Option<Access>); RECENT],
    /// The lanes that waited for a turn ([`Program::turn_waits`]) and have not handed it on, each one's word, and the
    /// rank it waited with where the machine knows it.
    turns: u32,
    turn_at: [u64; 32],
    turn_rank: [Option<u64>; 32],
}

/// Products of one warp that one `tcgen05.commit` will cover.
#[derive(Debug, Clone)]
struct Products {
    pc: usize,
    known: Knowledge,
}

/// A warp's last `tcgen05.ld` since it released, and the first global store after it.
#[derive(Debug, Clone, Copy)]
struct Drained {
    load: usize,
    store: Option<usize>,
}

/// The batches of one issuer, with the last word and the write by which each can be recognized.
#[derive(Debug, Clone, Default)]
struct Stages {
    batches: Vec<Batch>,
    last: Vec<(usize, Completion)>,
    /// Batches whose stage some issuer had not yet seen used up.
    live: Vec<usize>,
}

/// One lane's ordinary stores by one statement: a batch for each stretch without synchronization.
#[derive(Debug, Clone, Default)]
struct Fills {
    stages: Stages,
    epoch: u32,
    /// A lane that supplied data, which may follow zero-filled lanes.
    observer: usize,
    /// Whether tensor cores read any of it: otherwise it is no stage of theirs.
    feeds_products: bool,
}

impl Warp {
    /// One of the lanes `own` that is to run `program` beside `pages` pages of shared memory.
    fn new(program: &Program<'_>, pages: usize, own: u32) -> Self {
        Self {
            regs: Regs::new(program.n_regs),
            pc: [0; LANES],
            own,
            live: own,
            parked: 0,
            park: [Park::Warp; LANES],
            clock: Clock::default(),
            partial: Vec::new(),
            now: 1,
            epoch: 1,
            fenced: [0; LANES],
            unfenced: 0,
            met: [u32::MAX; LANES],
            cluster_fenced: [0; LANES],
            cluster_unfenced: 0,
            cluster_met: [u32::MAX; LANES],
            steps: 0,
            busy: vec![None; program.n_regs],
            n_busy: 0,
            last_def: vec![0; if program.fences_registers { program.n_regs } else { 0 }],
            wgmma_fence: None,
            copies_open: [None; LANES],
            copies: vec![VecDeque::new(); LANES],
            arriving: vec![LaneCopies::default(); if program.copies_arrive { LANES } else { 0 }],
            committed: 0,
            commits: 0,
            products: None,
            tracked: None,
            wgmma_open: None,
            wgmma: VecDeque::new(),
            bulk_lane: None,
            bulk_open: None,
            bulk: VecDeque::new(),
            tmem_reads: None,
            tmem_writes: None,
            tmem_time: 0,
            cluster_arrivals: 0,
            met_cluster: false,
            waits: Apart::NOBODY,
            touches: Apart::NOBODY,
            polled: [(usize::MAX, 0); LANES],
            lane_seen: None,
            past: Vec::new(),
            laps: vec![0; program.loops.len()],
            alike_tries: vec![alike::Tries::default(); program.loops.len()],
            arithmetic: (0..program.arithmetic_runs).map(|_| values::Saved::default()).collect(),
            product_needs: Vec::new(),
            load_needs: Vec::new(),
            informed: Vec::new(),
            copy_batch: None,
            copy_bytes: 0,
            groups: 0,
            copies_of_lane_0: Stages::default(),
            fills: BTreeMap::new(),
            packets: BTreeMap::new(),
            drained: None,
            store_runs: LaneRuns::default(),
            open: vec![(0, 0); pages],
            recent: [(0, 0, 0, None); RECENT],
            turns: 0,
            turn_at: [0; 32],
            turn_rank: [None; 32],
        }
    }

    fn park(&mut self, mask: u32, why: Park) {
        self.parked |= mask;
        for lane in lanes(mask) {
            self.park[lane] = why;
        }
    }

    fn advance(&mut self, mask: u32) {
        self.parked &= !mask;
        if mask == ALL_LANES {
            self.pc.iter_mut().for_each(|pc| *pc += 1);
            return;
        }
        for lane in lanes(mask) {
            self.pc[lane] += 1;
        }
    }

    fn jump(&mut self, mask: u32, pc: usize) {
        if mask == ALL_LANES {
            self.pc.fill(pc as u32);
            return;
        }
        for lane in lanes(mask) {
            self.pc[lane] = pc as u32;
        }
    }

    /// The time up to which `lane` fenced its generic accesses (`cluster`: remote `shared::cluster` accesses).
    const fn fenced_by(&self, lane: usize, cluster: bool) -> u32 {
        let (unfenced, fenced) = if cluster { (self.cluster_unfenced, &self.cluster_fenced) } else { (self.unfenced, &self.fenced) };
        if unfenced >> lane & 1 == 1 { fenced[lane] } else { u32::MAX }
    }

    /// The time up to which the lanes `mask` know `lane` (or every lane) to have fenced its generic accesses. Of a fence
    /// after all lanes last met, only the lane that made it knows.
    fn known_fenced(&self, mask: u32, lane: u8, cluster: bool) -> u32 {
        let met = if cluster { &self.cluster_met } else { &self.met };
        let until = |lane: usize| if mask >> lane & 1 == 1 { self.fenced_by(lane, cluster) } else { met[lane] };
        match lane {
            MANY_LANES => (0..LANES).map(until).fold(u32::MAX, u32::min),
            lane => until(lane.into()),
        }
    }

    /// The lanes of `mask` touch CTA-local shared memory now.
    fn touch(&mut self, mask: u32) {
        for lane in lanes(mask & !self.unfenced) {
            self.fenced[lane] = self.now - 1;
        }
        self.unfenced |= mask;
        self.touches.note(mask, self.now);
    }

    /// The lanes of `mask` touch remote peer (`shared::cluster`) shared memory now.
    fn touch_cluster(&mut self, mask: u32) {
        for lane in lanes(mask & !self.cluster_unfenced) {
            self.cluster_fenced[lane] = self.now - 1;
        }
        self.cluster_unfenced |= mask;
    }

    /// Lanes standing at `pc`.
    fn lanes_at(&self, pc: usize) -> u32 {
        lanes(self.live).filter(|&l| self.pc[l] == pc as u32).fold(0, |m, l| m | 1 << l)
    }

    /// Notes that an ordinary instruction wrote `regs`.
    fn define(&mut self, regs: &[u32]) {
        if !self.last_def.is_empty() {
            for &reg in regs {
                self.last_def[reg as usize] = self.steps;
            }
        }
    }

    /// Keeps `reg` for the operation of `ticket`.
    fn occupy(&mut self, reg: u32, busy: Busy) {
        self.n_busy += usize::from(self.busy[reg as usize].replace(busy).is_none());
    }

    /// Frees the registers the operation of `ticket` used.
    fn free(&mut self, ticket: u32) {
        if self.n_busy == 0 {
            return;
        }
        for busy in self.busy.iter_mut().filter(|busy| busy.is_some_and(|busy| busy.ticket == ticket)) {
            *busy = None;
            self.n_busy -= 1;
        }
    }

    /// Updates what the lanes of `mask` have observed.
    fn observe(&mut self, mask: u32, update: impl Fn(&mut Clock)) {
        if mask == ALL_LANES {
            update(&mut self.clock);
            for (_, clock) in &mut self.partial {
                update(clock);
            }
            return;
        }
        if let Some((_, clock)) = self.partial.iter_mut().find(|(m, _)| *m == mask) {
            update(clock);
            return;
        }
        let mut clock = self.clock.clone();
        for (lanes, wider) in &self.partial {
            if lanes & mask == mask {
                clock.acquire(wider);
                join(&mut clock.tmem, &wider.tmem);
            }
        }
        update(&mut clock);
        self.partial.push((mask, clock));
    }

    /// All lanes execute something together, so each is past what any of them waited for before.
    fn meet(&mut self) {
        if std::mem::take(&mut self.waits.lanes) != 0 && self.waits.last == self.now {
            self.close_time();
        }
    }

    /// Ends the warp's current time, keeping what it knew.
    fn close_time(&mut self) {
        self.past.push(self.known(ALL_LANES));
        self.now += 1;
    }

    /// All lanes of the warp synchronized: each now knows what any of them did.
    fn converge(&mut self) {
        self.meet();
        if std::mem::take(&mut self.touches.lanes) != 0 && self.touches.last == self.now {
            self.close_time();
        }
        for (_, clock) in std::mem::take(&mut self.partial) {
            self.clock.acquire(&clock);
            join(&mut self.clock.tmem, &clock.tmem);
        }
        self.met = std::array::from_fn(|lane| self.fenced_by(lane, false));
        self.cluster_met = std::array::from_fn(|lane| self.fenced_by(lane, true));
        self.lane_seen = None;
        self.epoch += 1;
    }

    /// The lanes of `group` synchronized via `bar.warp.sync`: joins their transitive per-lane
    /// visibility clocks and partial async clocks without exposing accesses to lanes outside
    /// `group`.
    fn converge_group(&mut self, by: u32, group: u32) {
        if group == ALL_LANES {
            self.converge();
            return;
        }
        if (self.waits.lanes & group != 0 && self.waits.last == self.now)
            || (self.touches.lanes & group != 0 && self.touches.last == self.now)
        {
            self.close_time();
        }
        let seen = self
            .lane_seen
            .get_or_insert_with(|| Box::new([[0u32; LANES]; LANES]));
        for l in lanes(group) {
            seen[l][l] = seen[l][l].max(self.now);
        }
        let mut merged = [0u32; LANES];
        for l in lanes(group) {
            for k in 0..LANES {
                merged[k] = merged[k].max(seen[l][k]);
            }
        }
        for l in lanes(group) {
            seen[l] = merged;
        }
        let mut joined = self.observed(group);
        joined.hear(&Word {
            comp: by,
            waited: std::array::from_fn(|k| merged[k].saturating_sub(1)),
            fenced: [0; LANES],
            cluster_fenced: [0; LANES],
        });
        self.observe(group, |clock| {
            clock.acquire(&joined);
            join(&mut clock.tmem, &joined.tmem);
        });
    }

    /// Everything the lanes of `mask` have observed, together.
    fn observed(&self, mask: u32) -> Clock {
        let mut clock = self.clock.clone();
        for (lanes, partial) in &self.partial {
            if lanes & mask != 0 {
                clock.acquire(partial);
                join(&mut clock.tmem, &partial.tmem);
            }
        }
        clock
    }

    /// [`Self::observed`], of the synchronization alone.
    fn known(&self, mask: u32) -> Knowledge {
        let mut known = self.clock.sync.clone();
        for (_, partial) in self.partial.iter().filter(|(lanes, _)| lanes & mask != 0) {
            join(&mut known, &partial.sync);
        }
        known
    }
}

#[derive(Debug, Clone)]
struct Barrier {
    at: u32,
    counts: semantics::Barrier,
    /// What waiting on this phase will prove: the joined clocks that its arrivals publish.
    arriving: Clock,
    /// What waiting on the completed phases proves.
    published: Clock,
    /// The waits that saw the current phase, but for lanes that some arrival in it is known to come after.
    polls: Vec<Did>,
    /// Set once `fence.mbarrier_init.release.cluster` followed the initialization.
    cluster_visible: Option<Event>,
    /// The `mbarrier.arrive.expect_tx` of the current phase.
    expected_by: Option<usize>,
    /// The lanes that had this phase wait for an arrival its count has none for (`cp.async.mbarrier.arrive`), but for
    /// those that some later arrival in it is known to come after, and how many such arrivals there are.
    added: Vec<Did>,
    n_added: u32,
    /// Whether the incomplete phase (`counts.phases`) received any remote-CTA or `cta_group::2` arrival.
    arriving_cluster: bool,
    /// Whether the latest completed phase (`counts.phases - 1`) received any remote-CTA or `cta_group::2` arrival.
    published_cluster: bool,
}

struct Tmem {
    base: u32,
    columns: u32,
    freed: bool,
    rows_per_band: usize,
}

/// The same transfer footprint drives both the numerical interpreter and
/// the shadow memory's read/write ordering.
#[derive(Clone, Copy)]
struct Transfer {
    shape: Tcgen05LdShape,
    row: u32,
    column: u32,
}

impl Transfer {
    fn new(shape: Tcgen05LdShape, warp: usize, at: u32) -> Step<Self> {
        let row = semantics::transfer_first(warp as u32, semantics::tmem_lane(at));
        let lo = (warp % GROUP_WARPS * LANES) as u32;
        let rows = Self::rows(shape);
        if row < lo || row + rows > lo + LANES as u32 {
            return Err(format!("tensor-memory transfer at row {row} leaves warp {warp}'s rows"));
        }
        Ok(Self { shape, row, column: semantics::tmem_column(at) })
    }

    fn rows(shape: Tcgen05LdShape) -> u32 {
        LANES as u32 * shape.regs_per_rep() as u32 / shape.cols_per_rep()
    }

    fn columns(self, regs: usize) -> u32 {
        (regs / self.shape.regs_per_rep()) as u32 * self.shape.cols_per_rep()
    }

    /// A store overwrites every physical word, including inactive
    /// tensor-core rows. Track the undefined rows by column only
    /// when not all the source fragments are initialized.
    fn undefined_rows(self, regs: &Regs, src: &[u32]) -> Vec<u32> {
        let mut columns = Vec::new();
        for (nth, &reg) in (0..).zip(src) {
            if regs.all_written(reg, ALL_LANES) {
                continue;
            }
            columns.resize(self.columns(src.len()) as usize, 0);
            for lane in 0..LANES {
                if regs.get(reg, lane).by == NOTHING {
                    let (row, col) = self.position(lane, nth);
                    columns[(col - self.column) as usize] |= 1 << (row - self.row);
                }
            }
        }
        columns
    }

    fn position(self, lane: usize, nth: u32) -> (u32, u32) {
        let half = matches!(self.shape, Tcgen05LdShape::S16x256b);
        let (r, c) = semantics::transfer_offset(half, lane as u32, nth);
        (self.row + r, self.column + c)
    }
}

/// Consecutive rows with identical access histories share one shadow
/// band. A transfer can split a band but never joins distinct histories.
#[derive(Debug, Clone)]
struct Cells {
    columns: Range<usize>,
    bands: Range<usize>,
    rows_per_band: usize,
    repeat_per_warp: bool,
}

impl Cells {
    fn parts(&self) -> impl Iterator<Item = Part> {
        let warps = if self.repeat_per_warp { GROUP_WARPS } else { 1 };
        (0..warps).flat_map(move |warp| {
            let offset = warp * (LANES / self.rows_per_band);
            offset + self.bands.start..offset + self.bands.end
        }).flat_map(move |band| {
            let first = band * TMEM_COLUMNS as usize;
            parts(first + self.columns.start..first + self.columns.end, WHOLE, MANY_LANES)
        })
    }
}

struct Cta {
    id: [u32; 3],
    warps: Vec<Warp>,
    smem: Shadow,
    barriers: BTreeMap<u32, usize>,
    tmem: Option<Tmem>,
    cells: Shadow,
    holds_alloc_permit: bool,
    /// Which tensor-memory columns hold live values.
    columns: Columns,
    /// TMA loads: a batch for each barrier phase they complete.
    loads: Stages,
    /// Bytes each `cp.async` group brings the whole block, by its commit and place in the warps' queues.
    copied: HashMap<(usize, u32), u32>,
    /// How often its warps met at `bar.sync`.
    meetings: u32,
    /// Whether it drew its ticket ([`Op::ticket`]).
    drew: bool,
}

/// The shared addresses some lanes name, all known.
struct Places {
    at: [u32; LANES],
    /// Whether they are all the same.
    one: bool,
}

/// One cluster running one launch.
pub(crate) struct Machine<'a> {
    program: &'a Program<'a>,
    launch: &'a Launch,
    /// Steps after which a warp counts as looping forever (`Launch::runaway_steps`).
    runaway: u64,
    /// The launch's place in `coverage`.
    index: usize,
    coverage: &'a mut Coverage,
    followers: Followers<'a>,
    ctas: Vec<Cta>,
    barriers: Vec<Barrier>,
    tickets: Vec<Ticket>,
    events: Events,
    /// Symbols the kernel names without declaring them, by the register that stands for each.
    undeclared: Vec<(u32, String)>,
    /// Joined clocks of each cluster-barrier phase.
    cluster_phases: Vec<Clock>,
    pending_tiles: VecDeque<[u32; 3]>,
    /// Times of the warpgroups' WGMMA queues.
    group_time: Vec<u32>,
    /// Per asynchronous operation, by its completion: the statement and what its issuer knew.
    issued: HashMap<Completion, (usize, Knowledge)>,
    queues: Queues,
    /// Barrier phases completed so far, over all barriers.
    completions: u64,
    /// Most phases one barrier completed.
    phases: u32,
    /// Whether a store happened only for data-dependent lanes.
    conditional_store: bool,
    /// Per result that has to be zeroed before anything is added to it, what this cluster wrote of it.
    unzeroed: Vec<Option<Bytes>>,
    /// Global loads that read a buffer whose rows may start where `cp.async` cannot copy from.
    ragged_loads: HashSet<usize>,
    /// Per writable scratch buffer, sparse byte intervals this cluster may write or read.
    scratch_writes: Vec<Option<Spans>>,
    scratch_reads: Vec<Option<Spans>>,
    scratch_adds: Vec<Option<Spans>>,
    /// Registers that may statically carry a pointer derived from any scratch buffer parameter.
    may_scratch: Vec<bool>,
    /// Per op, flow-sensitive set of `launch.buffers` indices whose base address may reach that
    /// op's global address register (with `all = true` for unknown-origin pointers), shared with
    /// `buffer_access_profile` so static and audited start alignments never diverge on reused
    /// pointer registers.
    op_buffers: Vec<OpBufferMask>,
    /// The statement being executed.
    pc: u32,
    /// Tensor data, where a run is for its numbers too.
    numbers: Option<&'a mut Numbers>,
    /// The launch's work, where a run counts it.
    tally: Option<&'a mut Tally>,
}

/// How an executed instruction leaves its lanes.
enum Next {
    Advance,
    Wait(Park),
    /// The instruction moved the lanes itself. These are done with it; others may still wait.
    Moved(u32),
}

/// Where a plain instruction leaves its lanes.
enum Went {
    To(usize),
    /// Not all at one place: [`Warp::pc`] has them.
    Apart,
}

type Step<T> = Result<T, String>;

impl<'a> Machine<'a> {
    /// Runs the cluster `lead` to completion, and with it all of `others` that do what it does, of which there are 64
    /// at most. Which of those did, a bit each; `watch` is told of the rest as soon as they do something else. `None`
    /// where it turned out that nobody needs the run. With `numbers` it computes these too, and nobody can follow it.
    pub(crate) fn run(
        program: &'a Program<'a>,
        lead: Run<'a>,
        (others, watch): (&[Run<'a>], Watch<'a>),
        coverage: &'a mut Coverage,
        (numbers, tally): (Option<&'a mut Numbers>, Option<&'a mut Tally>),
    ) -> Step<Option<u64>> {
        let launch = lead.launch;
        let threads: u32 = launch.block.iter().product();
        let warps = threads.div_ceil(LANES as u32) as usize;
        // The last may have fewer lanes than the others.
        let own = |w: usize| ALL_LANES >> (LANES - (threads as usize - w * LANES).min(LANES));
        let mut ctas = Vec::new();
        for z in 0..launch.cluster[2] {
            for y in 0..launch.cluster[1] {
                for x in 0..launch.cluster[0] {
                    let smem = Shadow::new(launch.smem_bytes.div_ceil(4) as usize);
                    ctas.push(Cta {
                        id: [lead.origin[0] + x, lead.origin[1] + y, lead.origin[2] + z],
                        warps: (0..warps).map(|w| Warp::new(program, smem.pages.len(), own(w))).collect(),
                        smem,
                        barriers: BTreeMap::new(),
                        tmem: None,
                        cells: Shadow::new(0),
                        holds_alloc_permit: false,
                        columns: Columns::default(),
                        loads: Stages::default(),
                        copied: HashMap::new(),
                        meetings: 0,
                        drew: false,
                    });
                }
            }
        }
        let groups = ctas.len() * warps.div_ceil(GROUP_WARPS);
        let unzeroed = launch.buffers.iter().map(|buffer| {
            let checked = program.reads_global && buffer.writable && !buffer.initialized;
            checked.then(|| Bytes::none_in(buffer))
        });
        let unzeroed = unzeroed.collect();
        let scratch_set: HashSet<usize> = launch
            .buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_scratch)
            .map(|(i, _)| i)
            .collect();
        let scratch_writes: Vec<Option<Spans>> = launch
            .buffers
            .iter()
            .map(|b| (launch.track_scratch_races && b.is_scratch && b.writable).then(Spans::default))
            .collect();
        let (scratch_reads, scratch_adds) = (scratch_writes.clone(), scratch_writes.clone());
        let may_scratch = if scratch_set.is_empty() {
            Vec::new()
        } else {
            affine::compute_may_point_to_scratch(program, launch, &scratch_set)
        };
        let op_buffers = program.global_op_buffer_masks(launch);
        // What it holds is of another leader, with other followers.
        coverage.moved.fill(None);
        let mut machine = Machine {
            program,
            launch,
            runaway: launch.runaway_steps(program.ops.len()),
            index: lead.index,
            coverage,
            followers: Followers::new(lead, (others, watch), ctas.len() * warps, program.n_regs),
            ctas,
            barriers: Vec::new(),
            tickets: Vec::new(),
            events: Events::default(),
            undeclared: Vec::new(),
            cluster_phases: Vec::new(),
            pending_tiles: launch.pending_tiles.iter().copied().collect(),
            group_time: vec![0; groups],
            issued: HashMap::new(),
            queues: Queues::default(),
            completions: 0,
            phases: 0,
            conditional_store: false,
            unzeroed,
            ragged_loads: HashSet::new(),
            scratch_writes,
            scratch_reads,
            scratch_adds,
            may_scratch,
            op_buffers,
            pc: 0,
            numbers,
            tally,
        };
        machine.set_constants();
        loop {
            let mut progress = false;
            for c in 0..machine.ctas.len() {
                for w in 0..warps {
                    progress |= machine.run_warp(c, w)?;
                }
                progress |= machine.release_bars(c)?;
            }
            if machine.followers.needless() {
                return Ok(None);
            }
            if machine.ctas.iter().all(|c| c.warps.iter().all(|w| w.live == 0)) {
                machine.check_exit()?;
                machine.finish();
                if let Some(tally) = machine.tally.as_deref_mut() {
                    tally.cluster_ran();
                }
                return Ok(Some(machine.followers.on));
            }
            if !progress {
                return Err(machine.deadlock());
            }
        }
    }

    /// Gives the registers that stand for constants their values.
    fn set_constants(&mut self) {
        for (reg, constant) in &self.program.constants {
            match constant {
                Constant::Bits(bits) => self.set_constant(*reg, |_, _, _| *bits),
                Constant::Symbol(name) => match self.symbol(name) {
                    Some(address) => self.set_constant(*reg, |_, _, _| address),
                    None => self.undeclared.push((*reg, name.clone())),
                },
                Constant::Special(special) => {
                    let launch = self.launch;
                    let ids: Vec<[u32; 3]> = self.ctas.iter().map(|cta| cta.id).collect();
                    self.set_constant(*reg, |c, w, lane| {
                        special_value(launch, (c, ids[c]), (w * LANES + lane) as u32, *special)
                    });
                    let axis = match special {
                        SpecialReg::Ctaid(axis) | SpecialReg::Nctaid(axis) if self.followers.on != 0 => axis.index(),
                        _ => continue,
                    };
                    let place = matches!(special, SpecialReg::Ctaid(_));
                    let of = |run: &Run<'_>| if place { run.origin[axis] } else { run.launch.grid[axis] };
                    self.followers.set_constant(*reg, |run| of(run).into());
                }
            }
        }
    }

    fn set_constant(&mut self, reg: u32, of: impl Fn(usize, usize, usize) -> u64) {
        for (c, cta) in self.ctas.iter_mut().enumerate() {
            for (w, warp) in cta.warps.iter_mut().enumerate() {
                for lane in 0..LANES {
                    warp.regs.compute(lane, Val::known(of(c, w, lane)));
                }
                warp.regs.put(reg, ALL_LANES, Out::Row);
            }
        }
    }

    fn symbol(&self, name: &str) -> Option<u64> {
        if self.launch.shared_symbol.as_deref() == Some(name) {
            return Some(0);
        }
        let index = self.launch.params.iter().position(|(param, _)| param == name)?;
        Some(PARAM_BASE | (index as u64) << PARAM_SHIFT)
    }

    // --- components ---------------------------------------------------------------------------

    fn n_warps(&self) -> usize {
        self.ctas[0].warps.len()
    }

    fn warp_comp(&self, c: usize, w: usize) -> u32 {
        (c * self.n_warps() + w) as u32
    }

    fn tmem_comp(&self, c: usize, w: usize) -> u32 {
        (self.ctas.len() * self.n_warps()) as u32 + self.warp_comp(c, w)
    }

    fn group_index(&self, c: usize, w: usize) -> usize {
        c * self.n_warps().div_ceil(GROUP_WARPS) + w / GROUP_WARPS
    }

    /// Of the warp's `tcgen05` products; time counts commits.
    fn product_comp(&self, c: usize, w: usize) -> u32 {
        2 * (self.ctas.len() * self.n_warps()) as u32 + self.warp_comp(c, w)
    }

    /// Of lane 0's `cp.async` groups.
    fn copy_comp(&self, c: usize, w: usize) -> u32 {
        3 * (self.ctas.len() * self.n_warps()) as u32 + self.warp_comp(c, w)
    }

    /// Of the stages lane 0 fills with ordinary stores, in the order products use them up. Only that lane's
    /// batches know this component; no clock does.
    fn fill_comp(&self, c: usize, w: usize) -> u32 {
        4 * (self.ctas.len() * self.n_warps()) as u32 + self.warp_comp(c, w)
    }

    fn group_comp(&self, c: usize, w: usize) -> u32 {
        (5 * self.ctas.len() * self.n_warps() + self.group_index(c, w)) as u32
    }

    fn barrier_comp(&self, index: usize) -> u32 {
        (5 * self.ctas.len() * self.n_warps() + self.group_time.len() + index) as u32
    }

    // --- diagnostics --------------------------------------------------------------------------

    fn place(&self, c: usize, w: usize, lane: usize) -> String {
        format!("CTA {:?} thread {}", self.ctas[c].id, w * LANES + lane)
    }

    fn fault(&self, c: usize, w: usize, mask: u32, pc: usize, why: &str) -> String {
        let lane = mask.trailing_zeros() as usize % LANES;
        format!("{} at `{}`: {why}", self.place(c, w, lane), self.program.text(pc))
    }

    fn deadlock(&self) -> String {
        let mut at = BTreeMap::<String, Vec<String>>::new();
        for (c, cta) in self.ctas.iter().enumerate() {
            for (w, warp) in cta.warps.iter().enumerate() {
                for lane in lanes(warp.live) {
                    let stmt = self.program.text(warp.pc[lane] as usize);
                    at.entry(stmt).or_default().push(self.place(c, w, lane));
                }
            }
        }
        let waits: Vec<String> = at
            .iter()
            .map(|(stmt, who)| format!("{} threads (first {}) wait at `{stmt}`", who.len(), who[0]))
            .collect();
        let pending: Vec<String> = self
            .barriers
            .iter()
            .filter(|b| b.counts.left != b.counts.count || b.counts.bytes != 0 || b.n_added != 0)
            .map(|b| {
                format!(
                    "barrier at shared byte {} lacks {} of {} arrivals and {} bytes",
                    b.at, b.counts.left, b.counts.count, b.counts.bytes
                )
            })
            .collect();
        format!("deadlock: {}; {}", waits.join("; "), pending.join("; "))
    }

    // --- scheduling ---------------------------------------------------------------------------

    /// Runs one warp until none of its lanes can move, lowest program index first, which rejoins
    /// lanes at the end of every branch.
    fn run_warp(&mut self, c: usize, w: usize) -> Step<bool> {
        let warp = &mut self.ctas[c].warps[w];
        for lane in lanes(warp.parked) {
            if warp.park[lane] == Park::Poll {
                warp.parked &= !(1 << lane);
            }
        }
        let mut progress = false;
        while !self.followers.needless() {
            let warp = &self.ctas[c].warps[w];
            let ready = warp.live & !warp.parked;
            if ready == ALL_LANES && warp.pc.iter().all(|pc| *pc == warp.pc[0]) {
                progress |= self.run_lanes((c, w), ready, warp.pc[0] as usize, usize::MAX)?;
                continue;
            }
            let Some(pc) = lanes(ready).map(|l| warp.pc[l]).min() else {
                return Ok(progress);
            };
            let mask = lanes(ready).filter(|&l| warp.pc[l] == pc).fold(0u32, |m, l| m | 1 << l);
            let next = lanes(ready & !mask).map(|l| warp.pc[l]).min();
            progress |= self.run_lanes((c, w), mask, pc as usize, next.map_or(usize::MAX, |pc| pc as usize))?;
        }
        Ok(progress)
    }

    /// Runs the lanes `mask` from `pc` for as long as they stay together below `next`, where others wait, and
    /// up to the first instruction that concerns more than them. Whether they moved.
    fn run_lanes(&mut self, (c, w): (usize, usize), mask: u32, mut pc: usize, next: usize) -> Step<bool> {
        let program = self.program;
        let mut moved = false;
        loop {
            if let Some(alike) = program.alike.get(pc).and_then(Option::as_ref) {
                self.take_alike_turns((c, w), mask, alike);
            }
            if let Some(run) = program.ops.get(pc).and_then(|op| op.arithmetic.as_deref())
                && mask == ALL_LANES && self.numbers.is_none() && self.tally.is_none()
                && self.followers.on == 0 && self.undeclared.is_empty()
            {
                let warp = &self.ctas[c].warps[w];
                let count = run.len;
                if warp.n_busy == 0 && count as u64 <= self.runaway.saturating_sub(warp.steps) {
                    self.arithmetic((c, w), pc, run)?;
                    self.coverage.executed[pc..pc + count].fill(true);
                    self.ctas[c].warps[w].steps += count as u64;
                    pc += count;
                    moved = true;
                    continue;
                }
            }
            self.note_visit(w, mask, pc);
            if self.tally.is_some() {
                self.note_flight((c, w), mask, pc);
            }
            let runaway = self.runaway;
            let warp = &mut self.ctas[c].warps[w];
            warp.steps += 1;
            if warp.steps > runaway {
                return Err(self.fault(c, w, mask, pc, "the warp never exits"));
            }
            let Some(op) = program.ops.get(pc) else {
                return Err(format!("{} runs past the end of the body", self.place(c, w, 0)));
            };
            self.pc = pc as u32;
            if !op.plain {
                warp.jump(mask, pc);
                let on = self.step(c, w, pc, mask).map_err(|why| self.fault(c, w, mask, pc, &why))?;
                return Ok(moved || on);
            }
            match self.plain((c, w), pc, op, mask).map_err(|why| self.fault(c, w, mask, pc, &why))? {
                Went::To(to) => pc = to,
                Went::Apart => return Ok(true),
            }
            moved = true;
            if pc >= next || op.repeats.is_some() && self.followers.needless() {
                self.ctas[c].warps[w].jump(mask, pc);
                return Ok(true);
            }
        }
    }

    /// Runs of registers alone, with no follower, tally, numerical evaluation,
    /// pending register operation, undeclared symbol or register fence. A cache
    /// hit still accounts for the shuffle rendezvous and all instruction steps.
    fn arithmetic(&mut self, (c, w): (usize, usize), start: usize, run: &Arithmetic) -> Step<()> {
        let warp = &mut self.ctas[c].warps[w];
        if warp.regs.restore(run, &mut warp.arithmetic[run.slot]) {
            if run.meets {
                warp.meet();
            }
            #[cfg(test)]
            self.program.reused.store(true, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        for pc in start..start + run.len {
            let op = &self.program.ops[pc];
            if let PtxInst::Scalar { op: scalar, dst, .. } = &op.inst {
                let regs = &mut self.ctas[c].warps[w].regs;
                let out = regs.eval(*scalar, &op.srcs, ALL_LANES, pc);
                regs.put(*dst, ALL_LANES, out);
            } else {
                self.pc = pc as u32;
                self.ctas[c].warps[w].jump(ALL_LANES, pc);
                self.shuffle(c, w, pc, ALL_LANES).map_err(|why| self.fault(c, w, ALL_LANES, pc, &why))?;
            }
        }
        let warp = &mut self.ctas[c].warps[w];
        warp.regs.remember(run, &mut warp.arithmetic[run.slot]);
        Ok(())
    }

    /// Executes the plain instruction `op` at `pc` for `mask`.
    fn plain(&mut self, (c, w): (usize, usize), pc: usize, op: &Op, mask: u32) -> Step<Went> {
        self.check_busy(c, w, op)?;
        let (mut on, mut unknown) = (mask, 0);
        if let Some(guard) = &op.guard {
            (on, unknown) = self.passes((c, w), op, guard, mask);
        }
        if unknown != 0 {
            let warp = &mut self.ctas[c].warps[w];
            warp.jump(mask, pc);
            self.either_way(c, w, pc, unknown)?;
            self.ctas[c].warps[w].advance(mask & !on & !unknown);
        }
        if on == 0 {
            return Ok(if unknown == 0 { Went::To(pc + 1) } else { Went::Apart });
        }
        self.coverage.executed[pc] = true;
        let mut to = pc + 1;
        if let PtxInst::Bra { .. } = op.inst {
            if let Some(repeated) = op.repeats {
                self.ctas[c].warps[w].laps[repeated] += 1;
            }
            to = op.target;
        } else {
            self.exec_plain((c, w), pc, op, on)?;
            self.ctas[c].warps[w].define(&op.defs);
        }
        if on == mask || (unknown == 0 && to == pc + 1) {
            return Ok(Went::To(to));
        }
        let warp = &mut self.ctas[c].warps[w];
        if unknown == 0 {
            warp.jump(mask & !on, pc + 1);
        }
        warp.jump(on, to);
        Ok(Went::Apart)
    }

    /// Of the lanes of `mask`, those `guard` lets pass, and those where tensor data decides that.
    fn passes(&mut self, (c, w): (usize, usize), op: &Op, guard: &Guard<u32>, mask: u32) -> (u32, u32) {
        if op.differs {
            let warp = self.warp_comp(c, w) as usize;
            self.followers.agree(warp, guard.pred, mask);
        }
        let (holds, unknown) = self.ctas[c].warps[w].regs.holds(guard.pred, mask);
        (if guard.negated { mask & !holds & !unknown } else { holds }, unknown)
    }

    /// Executes the instruction at `pc`, which is not plain, for `mask`. Whether some lane moved.
    fn step(&mut self, c: usize, w: usize, pc: usize, mask: u32) -> Step<bool> {
        let program = self.program;
        let op = &program.ops[pc];
        self.check_busy(c, w, op)?;
        let mut on = mask;
        if let Some(guard) = &op.guard {
            let (yes, unknown) = self.passes((c, w), op, guard, mask);
            if unknown != 0 {
                self.either_way(c, w, pc, unknown)?;
            }
            self.ctas[c].warps[w].advance(mask & !yes);
            on = yes;
            if on == 0 {
                return Ok(true);
            }
        }
        self.coverage.executed[pc] = true;
        self.check_declared(op)?;
        let warp = self.warp_comp(c, w) as usize;
        let all = if op.inst.is_collective()
            && !matches!(op.inst, PtxInst::Shfl { .. } | PtxInst::BarWarpSync { .. })
        {
            ALL_LANES
        } else {
            on
        };
        if op.differs {
            for &reg in &op.decides {
                self.followers.agree(warp, reg, all);
            }
        }
        let next = self.exec(c, w, pc, on)?;
        if op.differs {
            // Lanes that still wait hold what they did.
            let done = match next {
                Next::Advance => on,
                Next::Moved(done) => done,
                Next::Wait(_) => 0,
            };
            for &reg in op.defs.iter().filter(|_| done != 0) {
                self.followers.same(warp, reg, done);
            }
        }
        match next {
            Next::Advance => {
                let warp = &mut self.ctas[c].warps[w];
                warp.define(&op.defs);
                warp.advance(on);
                Ok(true)
            }
            Next::Wait(why) => {
                self.ctas[c].warps[w].park(on, why);
                Ok(on != mask)
            }
            Next::Moved(_) => Ok(true),
        }
    }

    /// Whether some operand of `op` is a symbol nothing declares.
    fn check_declared(&self, op: &Op) -> Step<()> {
        match self.undeclared.iter().find(|(reg, _)| op.uses.contains(reg)) {
            Some((_, name)) => Err(format!("undeclared symbol `{name}`")),
            None => Ok(()),
        }
    }

    /// Lanes that tensor data sends either way run the instructions in question for their hazards,
    /// and come out with everything those may have changed unknown.
    fn either_way(&mut self, c: usize, w: usize, pc: usize, mask: u32) -> Step<()> {
        let program = self.program;
        let op = &program.ops[pc];
        let last = LANES - 1 - mask.leading_zeros() as usize;
        let pred = op.guard.as_ref().map(|guard| self.ctas[c].warps[w].regs.get(guard.pred, last));
        let origin = pred.unwrap_or(Val::NEVER_WRITTEN);
        let decides = |what: String| format!("{} decides {what}", program.origin(origin));
        let warp_uniform = mask == ALL_LANES
            && op.guard.as_ref().is_some_and(|g| self.ctas[c].warps[w].regs.is_uniform(g.pred));
        let (region, next, loops) = match &op.inst {
            PtxInst::Bra { .. } if op.target <= pc => {
                program.check_retry(pc).map_err(decides)?;
                (op.target..pc, pc + 1, true)
            }
            PtxInst::Bra { .. } => {
                let loops = program.check_optional(pc, warp_uniform).map_err(decides)?;
                (pc + 1..op.target, op.target, loops)
            }
            inst if inst.is_local() => (pc..pc + 1, pc + 1, false),
            _ => return Err(decides("whether this synchronization happens".into())),
        };
        if loops {
            // One pass stands for all of them only if it assumes nothing of what they change.
            self.forget((c, w), region.clone(), mask, origin.by);
        }
        if matches!(&op.inst, PtxInst::Bra { .. }) && op.target > pc {
            let start = region.start;
            let join = region.end;
            let mut active = vec![0u32; region.len() + 1];
            active[0] = mask;
            let mut pending_forgets: Vec<(usize, Range<usize>, u32)> = Vec::new();
            for at in region.clone() {
                for (j, range, u) in &pending_forgets {
                    if *j == at {
                        self.forget((c, w), range.clone(), *u, origin.by);
                    }
                }
                let cur = active[at - start];
                if cur == 0 {
                    continue;
                }
                let inner = &program.ops[at];
                let (yes, no, unk) = if let Some(guard) = &inner.guard {
                    let (yes, unknown) = self.passes((c, w), inner, guard, cur);
                    (yes, cur & !(yes | unknown), unknown)
                } else {
                    (cur, 0, 0)
                };
                match &inner.inst {
                    PtxInst::Bra { .. } => {
                        if inner.target > at && inner.target <= join {
                            active[inner.target - start] |= yes | unk;
                            if unk != 0 {
                                pending_forgets.push((inner.target, at + 1..inner.target, unk));
                            }
                            active[at + 1 - start] |= no | unk;
                        } else {
                            active[at + 1 - start] |= cur;
                        }
                    }
                    PtxInst::Scalar { .. }
                    | PtxInst::Pack { .. }
                    | PtxInst::Unpack { .. }
                    | PtxInst::Load { space: Space::Shared | Space::SharedCluster | Space::Param, .. } => {
                        active[at + 1 - start] |= cur;
                        if yes != 0 {
                            self.maybe(c, w, at, yes)?;
                        }
                        if unk != 0 {
                            self.maybe(c, w, at, unk)?;
                            self.forget((c, w), at..at + 1, unk, origin.by);
                        }
                    }
                    _ => {
                        active[at + 1 - start] |= cur;
                        let run = yes | unk;
                        if run != 0 {
                            self.maybe(c, w, at, run)?;
                        }
                    }
                }
            }
        } else {
            for at in region.clone() {
                self.maybe(c, w, at, mask)?;
            }
        }
        self.pc = pc as u32;
        self.forget((c, w), region, mask, origin.by);
        self.ctas[c].warps[w].jump(mask, next);
        Ok(())
    }

    /// Makes everything the instructions of `region` write unknown in the lanes of `mask`, because of `by`.
    fn forget(&mut self, (c, w): (usize, usize), region: Range<usize>, mask: u32, by: u32) {
        let program = self.program;
        let warp = self.warp_comp(c, w) as usize;
        for reg in program.ops[region].iter().flat_map(|op| &op.defs) {
            self.ctas[c].warps[w].regs.fill(*reg, mask, Val { bits: ANYTHING, by, payload: Payload::EMPTY });
            self.followers.same(warp, *reg, mask);
        }
    }

    /// Executes one instruction that some lanes of `mask` may not reach.
    fn maybe(&mut self, c: usize, w: usize, pc: usize, mask: u32) -> Step<()> {
        self.pc = pc as u32;
        let program = self.program;
        let op = &program.ops[pc];
        self.check_busy(c, w, op)?;
        let warp = self.warp_comp(c, w) as usize;
        match &op.inst {
            PtxInst::Scalar { .. }
            | PtxInst::Pack { .. }
            | PtxInst::Unpack { .. }
            | PtxInst::Load { space: Space::Shared | Space::SharedCluster | Space::Param, .. } => {
                self.exec_plain((c, w), pc, op, mask)?;
            }
            PtxInst::Load { space: Space::Global | Space::Cached(_), ty, addr, dst } => {
                self.part_ways((c, w), mask, addr);
                let total = ty.bytes() * dst.len() as u32;
                let base_reg = reg_of(&addr.base);
                for lane in lanes(mask) {
                    let from = self.global_addr((c, w, lane), addr);
                    self.check_global_access(base_reg, from, total, total, false, false)?;
                }
                for &reg in &op.defs {
                    self.ctas[c].warps[w].regs.fill(reg, mask, Val::unknown(pc));
                    self.followers.same(warp, reg, mask);
                }
            }
            PtxInst::Store { space: Space::Shared, ty, addr, src } => {
                self.decide(op, warp, mask)?;
                let bytes = ty.bytes() * src.len() as u32;
                let access = self.access(c, w, mask);
                for lane in lanes(mask) {
                    let range = self.shared_range((c, w, lane), pc, addr, bytes)?;
                    self.scatter((c, w, lane), pc, range, bytes, access.by_lane(lane))?;
                }
            }
            PtxInst::Store { space: Space::SharedCluster, ty, addr, src } => {
                self.decide(op, warp, mask)?;
                self.shared_cluster_store((c, w), pc, mask, ty.bytes(), (addr, src), false)?;
            }
            PtxInst::AtomSharedAddU32 { dst, addr, .. } => {
                self.decide(op, warp, mask)?;
                for lane in lanes(mask) {
                    self.shared_add((c, w, lane), pc, *dst, addr, Val::unknown(pc))?;
                }
            }
            PtxInst::Store { space: Space::Param, .. } => {
                return Err("parameters are read-only".into());
            }
            PtxInst::Store { space: Space::Global | Space::Cached(_), ty, addr, src } => {
                self.conditional_store = true;
                self.part_ways((c, w), mask, addr);
                let total = ty.bytes() * src.len() as u32;
                let base_reg = reg_of(&addr.base);
                for lane in lanes(mask) {
                    let at = self.global_addr((c, w, lane), addr);
                    self.check_global_access(base_reg, at, total, total, true, false)?;
                }
            }
            PtxInst::RedGlobal { op, addr, src } => {
                self.conditional_store = true;
                self.part_ways((c, w), mask, addr);
                let total = op.bytes() * src.len() as u32;
                let base_reg = reg_of(&addr.base);
                for lane in lanes(mask) {
                    let at = self.global_addr((c, w, lane), addr);
                    self.check_global_access(base_reg, at, total, total, true, true)?;
                }
            }
            PtxInst::LoadAcquireU32 { addr, dst } => {
                self.part_ways((c, w), mask, addr);
                let base_reg = reg_of(&addr.base);
                for lane in lanes(mask) {
                    let from = self.global_addr((c, w, lane), addr);
                    self.check_global_access(base_reg, from, 4, 4, false, false)?;
                }
                self.ctas[c].warps[w].regs.fill(*dst, mask, Val::unknown(pc));
                self.followers.same(warp, *dst, mask);
            }
            PtxInst::StoreReleaseU32 { addr, .. } | PtxInst::AtomGlobalAddU32 { addr, .. } => {
                self.conditional_store = true;
                self.part_ways((c, w), mask, addr);
                let base_reg = reg_of(&addr.base);
                for lane in lanes(mask) {
                    let at = self.global_addr((c, w, lane), addr);
                    self.check_global_access(base_reg, at, 4, 4, true, true)?;
                }
                if let PtxInst::AtomGlobalAddU32 { dst, .. } = &op.inst {
                    self.ctas[c].warps[w].regs.fill(*dst, mask, Val::unknown(pc));
                    self.followers.same(warp, *dst, mask);
                }
            }
            PtxInst::AtomGlobalCas { dst, ty, addr, .. } => {
                self.conditional_store = true;
                self.part_ways((c, w), mask, addr);
                let total = ty.bytes();
                let base_reg = reg_of(&addr.base);
                for lane in lanes(mask) {
                    let at = self.global_addr((c, w, lane), addr);
                    self.check_global_access(base_reg, at, total, total, true, true)?;
                }
                self.ctas[c].warps[w].regs.fill(*dst, mask, Val::unknown(pc));
                self.followers.same(warp, *dst, mask);
            }
            PtxInst::Tcgen05Ld { .. } | PtxInst::Tcgen05St { .. } | PtxInst::Tcgen05Wait { .. }
                if mask == ALL_LANES =>
            {
                self.decide(op, warp, mask)?;
                self.coverage.executed[pc] = true;
                self.exec_warp(c, w, pc)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Lets only those followers go on that have the leader's values for all that `op` depends on.
    fn decide(&mut self, op: &Op, warp: usize, mask: u32) -> Step<()> {
        self.check_declared(op)?;
        if op.differs {
            for &reg in &op.decides {
                self.followers.agree(warp, reg, mask);
            }
        }
        Ok(())
    }

    /// Adds `add` to a shared counter, or to one of those that tensor data picks from. Which lane sees which intermediate
    /// sum is up to the hardware.
    fn shared_add(
        &mut self,
        (c, w, lane): (usize, usize, usize),
        pc: usize,
        dst: u32,
        addr: &Addr<u32>,
        add: Val,
    ) -> Step<()> {
        let (at, last) = self.shared_range((c, w, lane), pc, addr, 4)?;
        let by = self.agent(c, w, lane, Proxy::Generic);
        let access = self.access(c, w, 1 << lane).by_many();
        let reach = (at, last - at + 4);
        let words = self.shared_span(reach.0, reach.1)?;
        let smem = &self.ctas[c].smem;
        for part in parts(words.clone(), WHOLE, MANY_LANES) {
            let blank = part.words & !smem.pages[part.page].written(WHOLE);
            if let Some(word) = bits(blank).next() {
                return Err(format!("adds to shared byte {} before anything wrote it", 4 * (part.page * PAGE + word)));
            }
        }
        let sum = if at == last {
            eval_val(ScalarOp::AddU32, [smem.val(words.start), add, Val::known(0)], 2, pc)
        } else {
            Val::unknown(pc)
        };
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.record_shared(SharedRequest::Lanes { bytes_per_lane: 4, active_lanes: 1 });
        }
        self.shared_write(c, by, reach, access, Some(Overlap::Atomic), sum)?;
        self.ctas[c].warps[w].regs.set(dst, lane, Val::unknown(pc));
        Ok(())
    }

    /// A store of `bytes` that may land anywhere in `range`, or not happen.
    fn scatter(
        &mut self,
        (c, w, lane): (usize, usize, usize),
        pc: usize,
        (first, last): (u32, u32),
        bytes: u32,
        access: Access,
    ) -> Step<()> {
        let by = self.agent(c, w, lane, Proxy::Generic);
        let from = first / 4 * 4;
        let reach = (from, (last + bytes).next_multiple_of(4) - from);
        let overlap = Some(Overlap::Scatter(pc as u32));
        self.shared_write(c, by, reach, access, overlap, Val::unknown(pc))
    }

    // --- operands -----------------------------------------------------------------------------

    fn operand(&self, (c, w, lane): (usize, usize, usize), operand: &Operand<u32>) -> Val {
        self.ctas[c].warps[w].regs.get(reg_of(operand), lane)
    }

    fn known(&self, val: Val, what: &str) -> Step<u64> {
        if val.is_known() {
            Ok(val.bits)
        } else {
            Err(format!("{what} depends on {}", self.program.origin(val)))
        }
    }

    fn known_operand(&self, place: (usize, usize, usize), operand: &Operand<u32>, what: &str) -> Step<u64> {
        self.known(self.operand(place, operand), what)
    }

    fn check_written(&self, val: Val) -> Step<()> {
        if val.by == NOTHING { Err("stores a value nothing wrote".into()) } else { Ok(()) }
    }

    /// The first and last byte offset the `addr` of `pc` may name `bytes` at: the same one unless tensor data picks it. Each
    /// is a multiple of `bytes`, and all from the first to the end of the last is this CTA's shared memory.
    fn shared_range(&self, at: (usize, usize, usize), pc: usize, addr: &Addr<u32>, bytes: u32) -> Step<(u32, u32)> {
        let base = self.operand(at, &addr.base);
        let (low, high) = base.bounds();
        let [first, last] = [low, high].map(|bound| bound as i64 + addr.offset);
        // Addresses that `addr.offset` moves past either end of 32 bits, but not all of them, are no range.
        if !base.is_known() && (high == u64::from(u32::MAX) || first >> 32 != last >> 32) {
            return self.shared_addr(at, addr).map(|at| (at, at));
        }
        let (first, last) = (first as u32, last as u32);
        self.shared_span(last, bytes)?;
        if first == last {
            return self.check_aligned(first, bytes).map(|()| (first, last));
        }
        let (stride, zeros) = (bytes.next_power_of_two(), self.program.low_zeros(pc).min(addr.offset.trailing_zeros()));
        if stride.trailing_zeros() > zeros {
            return Err(format!("tensor data may pick a shared address that is not {bytes}-byte aligned"));
        }
        Ok((first.next_multiple_of(stride), last / stride * stride))
    }

    /// The byte offset in this CTA's shared memory that `addr` names.
    fn shared_addr(&self, at: (usize, usize, usize), addr: &Addr<u32>) -> Step<u32> {
        let base = self.known_operand(at, &addr.base, "a shared-memory address")?;
        Ok((base as u32).wrapping_add(addr.offset as u32))
    }

    /// The shared addresses the lanes of `mask` name, where all are known.
    fn shared_places(&self, (c, w): (usize, usize), addr: &Addr<u32>, mask: u32) -> Option<Places> {
        let (regs, base) = (&self.ctas[c].warps[w].regs, reg_of(&addr.base));
        let offset = addr.offset as u32;
        if let Some(val) = regs.same(base, mask) {
            let at = (val.bits as u32).wrapping_add(offset);
            return val.is_known().then_some(Places { at: [at; LANES], one: true });
        }
        let row = regs.known_row(base, mask)?;
        Some(Places { at: row.map(|val| (val as u32).wrapping_add(offset)), one: false })
    }

    fn check_busy(&self, c: usize, w: usize, op: &Op) -> Step<()> {
        let warp = &self.ctas[c].warps[w];
        if warp.n_busy == 0 {
            return Ok(());
        }
        let busy = |reg: &u32| warp.busy[*reg as usize];
        let read = op.uses.iter().any(|r| busy(r).is_some_and(|b| b.unreadable));
        if read || op.defs.iter().any(|r| busy(r).is_some()) {
            return Err("a register an unfinished asynchronous instruction still owns".into());
        }
        Ok(())
    }

    // --- ordering -----------------------------------------------------------------------------

    /// Whether `by` has observed `event`.
    fn observed(&self, by: Agent, event: Event, view: View) -> bool {
        if event.comp == TICKET {
            let ticket = &self.tickets[event.time as usize];
            let its = |lanes: u32| event.lane == MANY_LANES || lanes >> event.lane & 1 == 1;
            let seen = |done: &Event| {
                let lane = if done.lane == MANY_LANES { MANY_LANES } else { event.lane };
                self.observed(by, Event { proxy: event.proxy, lane, ..*done }, view)
            };
            return (ticket.queue.is_some() && ticket.queue == by.queue)
                || ticket.done.iter().any(|(lanes, done)| its(*lanes) && seen(done))
                || ticket.arrived.iter().any(|(lanes, (warp, first))| {
                    event.lane != MANY_LANES && its(*lanes) && {
                        let warp = &self.ctas[*warp as usize / self.n_warps()].warps[*warp as usize % self.n_warps()];
                        warp.arriving[usize::from(event.lane)].arrivals[*first as usize + 1..].iter().any(seen)
                    }
                });
        }
        let warp = &self.ctas[by.cta].warps[by.warp];
        let sees = |clock: &Clock| {
            let of_lane = |word: &Word| {
                let bank = if view == View::ClusterProxy { &word.cluster_fenced } else { &word.fenced };
                let fenced = bank.get(usize::from(event.lane));
                word.comp == event.comp && fenced.is_some_and(|time| *time >= event.time)
            };
            at(clock.view(view), event.comp) >= event.time
                || matches!(view, View::Proxy | View::ClusterProxy) && clock.lanes.iter().any(of_lane)
        };
        // What it was told by whoever it waited for.
        let told = || {
            let mut own = warp.partial.iter().filter(|(mask, _)| by.lane != MANY_LANES && mask >> by.lane & 1 == 1);
            sees(&warp.clock) || own.any(|(_, clock)| sees(clock))
        };
        if event.comp == self.warp_comp(by.cta, by.warp) {
            let mask = if by.lane == MANY_LANES { ALL_LANES } else { 1 << by.lane };
            let met = event.lane == by.lane
                || warp.epoch > event.epoch
                || (event.lane != MANY_LANES
                    && by.lane != MANY_LANES
                    && warp.lane_seen.as_deref().is_some_and(|seen| {
                        seen[usize::from(by.lane)][usize::from(event.lane)] > event.time
                    }));
            // Of its own warp's accesses, a clock's `sync` does not say whose they are.
            return match view {
                View::Proxy => met && warp.known_fenced(mask, event.lane, false) >= event.time || told(),
                View::ClusterProxy => met && warp.known_fenced(mask, event.lane, true) >= event.time || told(),
                View::Sync | View::Tmem => met,
            };
        }
        if event.comp == self.tmem_comp(by.cta, by.warp) {
            return true;
        }
        if by.queue == Some(Queue::Products(event.comp)) {
            return true;
        }
        told()
    }

    /// Whether `by` may touch CTA `c`'s shared memory after `earlier`: crossing between proxies takes a proxy fence
    /// whose state space covers CTA `c` (`shared::cluster` for peer CTAs, `shared::cta` or `shared::cluster` locally).
    fn shared_order(&self, c: usize, by: Agent, earlier: Access) -> bool {
        let earlier = self.events.get(earlier);
        let warps = (self.ctas.len() * self.n_warps()) as u32;
        let view = match (by.proxy, earlier.proxy) {
            (Proxy::Async | Proxy::Tensor, Proxy::Generic) => {
                let remote = earlier.comp < warps && (earlier.comp as usize) / self.n_warps() != c;
                if remote { View::ClusterProxy } else { View::Proxy }
            }
            (Proxy::Generic, Proxy::Tensor) => {
                if by.cta != c { View::ClusterProxy } else { View::Proxy }
            }
            (Proxy::Generic, Proxy::Generic | Proxy::Async)
            | (Proxy::Async | Proxy::Tensor, Proxy::Async | Proxy::Tensor) => View::Sync,
        };
        self.observed(by, earlier, view)
    }

    /// Which lanes of a warp plainly may touch shared memory, by ordinary loads and stores, after the accesses of
    /// class `class`; [`Self::shared_order`] decides the rest.
    fn seen(&self, (c, w): (usize, usize), class: u32) -> Seen {
        let event = self.events.get(Access { class, lane: 0 });
        let warp = &self.ctas[c].warps[w];
        let (own, tmem) = (self.warp_comp(c, w), self.tmem_comp(c, w));
        let open = |event: &Event| {
            if event.comp == own {
                warp.epoch > event.epoch
            } else {
                event.comp == tmem || at(&warp.clock.sync, event.comp) >= event.time
            }
        };
        if event.proxy == Proxy::Tensor {
            // Of one warp's queue of products, which every lane sees the same of, and has to fence.
            let apart = event.comp != TICKET && event.comp != own && event.comp != tmem;
            return Seen { class, open: apart && at(&warp.clock.proxy, event.comp) >= event.time, own: false };
        }
        if event.comp != TICKET {
            return Seen { class, open: open(&event), own: event.comp == own };
        }
        let done = &self.tickets[event.time as usize].done;
        let mut done = done.iter().filter(|(lanes, _)| *lanes == ALL_LANES).map(|(_, done)| done);
        Seen { class, open: done.clone().any(open), own: done.any(|done| done.comp == own && done.lane != MANY_LANES) }
    }

    fn agent(&self, c: usize, w: usize, lane: usize, proxy: Proxy) -> Agent {
        Agent { cta: c, warp: w, lane: lane as u8, proxy, queue: None }
    }

    /// The access that lane 0 of the warp makes by the statement being executed, completed as it executes, when the
    /// lanes `mask` execute it; [`Access::by_lane`] is another lane's.
    fn access(&mut self, c: usize, w: usize, mask: u32) -> Access {
        let comp = self.warp_comp(c, w);
        let warp = &mut self.ctas[c].warps[w];
        warp.touch(mask);
        let now = (self.pc, warp.now, warp.epoch);
        let recent = &mut warp.recent[self.pc as usize % RECENT];
        if let (pc, time, epoch, Some(access)) = *recent
            && (pc, time, epoch) == now
        {
            return access;
        }
        let access = self.events.add(Event {
            comp,
            time: warp.now,
            epoch: warp.epoch,
            lane: 0,
            proxy: Proxy::Generic,
            pc: self.pc,
            queue: None,
        });
        *recent = (now.0, now.1, now.2, Some(access));
        access
    }

    fn open_ticket(&mut self, queue: Option<Queue>) -> u32 {
        self.tickets.push(Ticket { queue, ..Ticket::default() });
        self.tickets.len() as u32 - 1
    }

    fn ticket_access(&mut self, ticket: u32, proxy: Proxy) -> Access {
        let queue = self.tickets[ticket as usize].queue;
        let event = Event { comp: TICKET, time: ticket, epoch: 0, lane: MANY_LANES, proxy, pc: self.pc, queue };
        self.events.add(event)
    }

    /// How far the word of the lanes `mask` goes now for their warp. Nobody else knows when a lane did what it did
    /// since all lanes last met.
    fn word(&self, (c, w): (usize, usize), mask: u32) -> Word {
        let warp = &self.ctas[c].warps[w];
        Word {
            comp: self.warp_comp(c, w),
            waited: std::array::from_fn(|lane| warp.waits.until(lane, mask, warp.now)),
            fenced: std::array::from_fn(|lane| {
                warp.touches.until(lane, mask, warp.now).min(warp.known_fenced(mask, lane as u8, false))
            }),
            cluster_fenced: std::array::from_fn(|lane| {
                warp.touches.until(lane, mask, warp.now).min(warp.known_fenced(mask, lane as u8, true))
            }),
        }
    }

    /// [`Self::word`] of an operation that arrives when it is done, and not for what its lanes did in shared memory.
    fn word_of_operation(&self, place: (usize, usize), mask: u32) -> Word {
        Word { fenced: [0; LANES], cluster_fenced: [0; LANES], ..self.word(place, mask) }
    }

    /// The clock lanes `mask` publish when they release, after which the warp's time moves on.
    fn release(&mut self, c: usize, w: usize, mask: u32) -> Clock {
        let (comp, word) = (self.warp_comp(c, w), self.word((c, w), mask));
        let Clock { over, .. } = self.before_now((c, w), mask);
        let warp = &mut self.ctas[c].warps[w];
        let known = warp.observed(mask);
        let mut clock = Clock {
            sync: known.sync,
            proxy: known.proxy,
            cluster_proxy: known.cluster_proxy,
            tmem: Vec::new(),
            async_generic: known.async_generic,
            async_generic_lanes: known.async_generic_lanes,
            async_generic_tmem: known.async_generic_tmem,
            over,
            lanes: known.lanes,
        };
        raise(&mut clock.sync, comp, warp.now);
        clock.hear(&word);
        warp.close_time();
        if let Some(Drained { load, store: Some(store) }) = warp.drained.take() {
            self.coverage.pipelines.note_break(OverlapRule::ReleaseBeforeStore, store, load);
        }
        clock
    }

    /// The clock lanes `mask` publish on a `.relaxed` `mbarrier.arrive`: carries only this
    /// warpgroup's own completed async `wgmma.wait_group` read ordering (`group_comp`) plus
    /// barrier-phase progress (`over` / `word_of_operation`), publishing NO memory writes
    /// (`warp_comp`, `copy_comp`, `barrier_comp`, `proxy`, `cluster_proxy`, or `fenced`).
    fn release_relaxed(&mut self, c: usize, w: usize, mask: u32) -> Clock {
        let own_group = self.group_comp(c, w);
        let word = self.word_of_operation((c, w), mask);
        let Clock { over, .. } = self.before_now((c, w), mask);
        let warp = &mut self.ctas[c].warps[w];
        let known = warp.observed(mask);
        let mut sync = Vec::new();
        let group_done = at(&known.sync, own_group);
        if group_done > 0 {
            raise(&mut sync, own_group, group_done);
        }
        let mut clock = Clock {
            sync,
            proxy: Vec::new(),
            cluster_proxy: Vec::new(),
            tmem: Vec::new(),
            async_generic: known.async_generic,
            async_generic_lanes: known.async_generic_lanes,
            async_generic_tmem: known.async_generic_tmem,
            over,
            lanes: Vec::new(),
        };
        for w_lane in &known.lanes {
            clock.hear(&Word { fenced: [0; LANES], cluster_fenced: [0; LANES], ..w_lane.clone() });
        }
        clock.hear(&word);
        warp.close_time();
        if let Some(Drained { load, store: Some(store) }) = warp.drained.take() {
            self.coverage.pipelines.note_break(OverlapRule::ReleaseBeforeStore, store, load);
        }
        clock
    }

    // --- shared memory ------------------------------------------------------------------------

    fn shared_span(&self, at: u32, bytes: u32) -> Step<std::ops::Range<usize>> {
        let end = u64::from(at) + u64::from(bytes);
        if end > u64::from(self.launch.smem_bytes) {
            return Err(format!(
                "shared bytes {at}..{end} exceed the {} allocated",
                self.launch.smem_bytes
            ));
        }
        Ok(at as usize / 4..(end as usize).div_ceil(4))
    }

    /// Reads `bytes` of CTA `c`'s shared memory at `at` as `by`, recording `access`.
    fn shared_read(&mut self, c: usize, by: Agent, at: u32, bytes: u32, access: Access) -> Step<()> {
        let touched = bytes_in(at, bytes);
        let span = self.shared_span(at, bytes)?;
        let smem = &self.ctas[c].smem;
        let unwritten = parts(span.clone(), touched, access.lane).find_map(|part| {
            let missing = part.words & !smem.pages[part.page].written(touched);
            bits(missing).next().map(|word| part.page * PAGE + word)
        });
        let after = |write| self.shared_order(c, by, write);
        let blocked = smem.blocked(parts(span.clone(), touched, access.lane), &[Kind::Write], None, after);
        if let Some(word) = unwritten
            && blocked.is_none_or(|(blocked, _, _)| word <= blocked)
        {
            return Err(format!("reads shared byte {} before anything wrote it", 4 * word));
        }
        if let Some((word, _, write)) = blocked {
            return Err(self.race(c, word, "reads", "a write", by, write));
        }
        for part in parts(span, touched, access.lane) {
            self.ctas[c].smem.note_read(&part, access.class, &self.events);
        }
        Ok(())
    }

    /// What the lanes of `mask` touch, `bytes` each at their place, where all of it is aligned to its size and inside
    /// shared memory.
    fn footprint(&self, mask: u32, places: &Places, bytes: u32) -> Option<Footprint> {
        let mut footprint = Footprint { parts: Vec::with_capacity(4), shared: false };
        let first = mask.trailing_zeros() as usize;
        if places.one {
            let (at, lane) = (places.at[first], if mask.is_power_of_two() { first as u8 } else { MANY_LANES });
            footprint.add_all(self.whole_span(at, bytes)?, bytes_in(at, bytes), lane);
            return Some(footprint);
        }
        for lane in lanes(mask) {
            let at = places.at[lane];
            footprint.add(self.whole_span(at, bytes)?, bytes_in(at, bytes), lane as u8);
        }
        Some(footprint)
    }

    /// Whether each lane plainly may touch its words of `part` after the accesses of `kind` there. Where this says no,
    /// [`Self::shared_order`] says for each lane whether it may, and why not.
    fn may_follow(&self, (c, w): (usize, usize), part: &Part, kind: Kind, seen: &mut Seen) -> bool {
        self.ctas[c].smem.pages[part.page].touches(kind).iter().all(|touch| {
            let on = touch.on(part.words, part.bytes);
            if on != 0 && seen.class != touch.class {
                *seen = self.seen((c, w), touch.class);
            }
            on == 0 || seen.lets(part, touch, on)
        })
    }

    /// Whether every lane plainly may read what it touches.
    fn may_read(&mut self, warp: (usize, usize), footprint: &Footprint) -> bool {
        let mut seen = Seen::NOTHING;
        footprint.parts.iter().all(|part| self.may_read_part(warp, part, &mut seen))
    }

    /// Whether each lane plainly may read its words of `part`. `seen` is of the last access asked about.
    fn may_read_part(&mut self, (c, w): (usize, usize), part: &Part, seen: &mut Seen) -> bool {
        let page = &self.ctas[c].smem.pages[part.page];
        let version = page.version + 1;
        let (known, open) = self.ctas[c].warps[w].open[part.page];
        if known == version && part.words & !open == 0 {
            return true;
        }
        if part.words & !page.written(part.bytes) != 0 || !self.may_follow((c, w), part, Kind::Write, seen) {
            return false;
        }
        // Worth knowing of the whole page only where it is not just what the lanes wrote themselves.
        if seen.open {
            let page = &self.ctas[c].smem.pages[part.page];
            let closed = page.touches(Kind::Write).iter().filter(|write| !self.seen((c, w), write.class).open);
            let open = page.written(WHOLE) & !closed.fold(0, |all, write| all | write.words);
            self.ctas[c].warps[w].open[part.page] = (version, open);
        }
        true
    }

    /// Notes that each lane of `mask` reads `bytes` at its place, and returns whether all of them plainly may. For
    /// lanes that are not side by side. Where one may not, what those before it read is noted.
    fn read_apart(
        &mut self,
        (c, w): (usize, usize),
        mask: u32,
        places: &Places,
        bytes: u32,
        access: Access,
    ) -> bool {
        let count = (bytes as usize).div_ceil(4);
        let mut seen = Seen::NOTHING;
        lanes(mask).all(|lane| {
            let at = places.at[lane];
            // Aligned to its size, it is all in one page.
            let Some(span) = self.whole_span(at, bytes).filter(|_| count <= PAGE) else {
                return false;
            };
            let words = (u64::MAX >> (PAGE - count)) << (span.start % PAGE);
            let part = Part::new(span.start / PAGE, words, bytes_in(at, bytes), lane as u8);
            let may = self.may_read_part((c, w), &part, &mut seen);
            if may {
                let page = &mut self.ctas[c].smem.pages[part.page];
                page.note_lane(words, part.bytes, lane as u8, access.class, &self.events);
            }
            may
        })
    }

    /// The words of `bytes` at `at`, where they are aligned to their size and inside shared memory.
    fn whole_span(&self, at: u32, bytes: u32) -> Option<Range<usize>> {
        let end = at.checked_add(bytes)?;
        let fits = bytes.is_power_of_two() && at & (bytes - 1) == 0 && end <= self.launch.smem_bytes;
        fits.then_some(at as usize / 4..end.div_ceil(4) as usize)
    }

    /// The lanes of `mask` read `bytes` each at the addresses `addr` names, aligned to their size. What they touched,
    /// where that is plain.
    fn shared_reads(
        &mut self,
        (c, w): (usize, usize),
        mask: u32,
        addr: &Addr<u32>,
        bytes: u32,
    ) -> Step<Option<Footprint>> {
        let access = self.access(c, w, mask);
        let places = self.shared_places((c, w), addr, mask);
        // What lanes read side by side is a few pages, which are quicker to look at as a whole.
        let apart = |places: &&Places| {
            let mut next = places.at[mask.trailing_zeros() as usize];
            let mut gaps = lanes(mask).filter(|lane| {
                let at = places.at[*lane];
                std::mem::replace(&mut next, at.wrapping_add(bytes)) != at
            });
            !places.one && gaps.next().is_some()
        };
        if let Some(places) = places.as_ref().filter(apart)
            && self.read_apart((c, w), mask, places, bytes, access)
        {
            return Ok(None);
        }
        let footprint = places.and_then(|places| self.footprint(mask, &places, bytes));
        if let Some(footprint) = footprint
            && self.may_read((c, w), &footprint)
        {
            for part in &footprint.parts {
                self.ctas[c].smem.note_read(part, access.class, &self.events);
            }
            return Ok(Some(footprint));
        }
        for lane in lanes(mask) {
            let at = self.shared_addr((c, w, lane), addr)?;
            self.check_aligned(at, bytes)?;
            let by = self.agent(c, w, lane, Proxy::Generic);
            self.shared_read(c, by, at, bytes, access.by_lane(lane))?;
        }
        Ok(None)
    }

    /// Loads by the lanes of `mask` whose addresses tensor data picks, for all from the same `bytes` at `at`. Whether they
    /// plainly may; if not, nothing is noted.
    fn read_somewhere(
        &mut self,
        (c, w): (usize, usize),
        mask: u32,
        (at, bytes): (u32, u32),
        access: Access,
    ) -> Step<bool> {
        let reader = if mask.is_power_of_two() { mask.trailing_zeros() as u8 } else { MANY_LANES };
        let (mut found, mut seen) = (Vec::new(), Seen::NOTHING);
        for (at, bytes) in pieces(at, bytes) {
            let touched = bytes_in(at, bytes);
            for part in parts(self.shared_span(at, bytes)?, touched, reader) {
                let missing = part.words & !self.ctas[c].smem.pages[part.page].written(touched);
                if missing != 0 || !self.may_follow((c, w), &part, Kind::Write, &mut seen) {
                    return Ok(false);
                }
                found.push(part);
            }
        }
        for part in &found {
            self.ctas[c].smem.note_read(part, access.class, &self.events);
        }
        Ok(true)
    }

    /// Whether `by` may write `bytes` of CTA `c`'s shared memory at `at`.
    fn check_write(&self, c: usize, by: Agent, (at, bytes): (u32, u32), overlap: Option<Overlap>) -> Step<()> {
        let span = self.shared_span(at, bytes)?;
        let parts = || parts(span.clone(), bytes_in(at, bytes), by.lane);
        let smem = &self.ctas[c].smem;
        let barrier = parts().find_map(|part| {
            let words = part.words & smem.pages[part.page].barrier;
            bits(words).next().map(|word| part.page * PAGE + word)
        });
        let after = |earlier| self.shared_order(c, by, earlier);
        // Check WAR (`Kind::Read`) directly, and WAW (`Kind::Write`) either directly or — for an
        // async overwrite of an async write — transitively via a validated completed async read
        // covering those exact bytes (`w < r < by`), without exporting barrier visibility.
        let read_blocked = smem.blocked(parts(), &[Kind::Read], overlap, after);
        let write_blocked = smem.blocked_writes(parts(), overlap, after, |page_idx, words, bmask, w| {
            if by.proxy == Proxy::Async && self.events.get(w).proxy == Proxy::Async {
                smem.pages[page_idx].first_uncovered_by_read(words, bmask, |r| {
                    self.events.get(r).proxy == Proxy::Async && after(r)
                })
            } else {
                Some(words.trailing_zeros() as usize)
            }
        });
        let blocked = match (read_blocked, write_blocked) {
            (Some(r), Some(w)) => Some(if r.0 <= w.0 { r } else { w }),
            (a, b) => a.or(b),
        };
        if let Some(word) = barrier
            && blocked.is_none_or(|(blocked, _, _)| word <= blocked)
        {
            return Err(format!("overwrites the mbarrier at shared byte {}", 4 * word / 8 * 8));
        }
        match blocked {
            Some((word, Kind::Write, earlier)) => Err(self.race(c, word, "writes", "a write", by, earlier)),
            Some((word, Kind::Read, earlier)) => Err(self.race(c, word, "writes", "a read", by, earlier)),
            None => Ok(()),
        }
    }

    /// Writes `val` to every word of `bytes` of CTA `c`'s shared memory at `at` as `by`.
    fn shared_write(
        &mut self,
        c: usize,
        by: Agent,
        (at, bytes): (u32, u32),
        access: Access,
        overlap: Option<Overlap>,
        val: Val,
    ) -> Step<()> {
        self.check_write(c, by, (at, bytes), overlap)?;
        for part in parts(self.shared_span(at, bytes)?, bytes_in(at, bytes), access.lane) {
            if overlap.is_none() && part.bytes == WHOLE {
                self.ctas[c].smem.overwrite(&part, val, access.class);
            } else if part.bytes == WHOLE {
                let page = &mut self.ctas[c].smem.pages[part.page];
                page.fill(part.words, val);
                page.note_write(&part, access.class, overlap, &self.events);
            } else {
                self.put(c, &part, access.class, overlap, |_| val);
            }
        }
        Ok(())
    }

    /// Writes the words of `part`, which was checked; `val` gives what each holds then, by its place in memory.
    fn put(
        &mut self,
        c: usize,
        part: &Part,
        class: u32,
        overlap: Option<Overlap>,
        val: impl Fn(usize) -> Val,
    ) {
        let page = &mut self.ctas[c].smem.pages[part.page];
        for word in bits(part.words) {
            let new = val(part.page * PAGE + word);
            let kept = part.bytes != WHOLE && page.bytes_of(word) & !part.bytes != 0;
            page.set_val(word, if kept { merged(page.val(word), new, part.bytes) } else { new });
        }
        page.note_write(part, class, overlap, &self.events);
    }

    /// Whether every lane plainly may write what it touches, which no other lane does.
    fn may_write(&self, warp: (usize, usize), footprint: &Footprint) -> bool {
        let mut seen = [Seen::NOTHING; 2];
        !footprint.shared
            && footprint.parts.iter().all(|part| {
                self.ctas[warp.0].smem.pages[part.page].barrier & part.words == 0
                    && self.may_follow(warp, part, Kind::Write, &mut seen[0])
                    && self.may_follow(warp, part, Kind::Read, &mut seen[1])
            })
    }

    /// Whether a lane stores into shared memory by the statement at `pc` in a loop what a global load brought, as it came,
    /// from rows `cp.async` can copy (`EmittedWork::staged_bytes`).
    fn stages_loaded(&self, pc: usize, vals: &[Val]) -> bool {
        self.program.ops[pc].as_loaded && vals.iter().flat_map(|v| v.payload.loads()).any(|at| !self.ragged_loads.contains(&at))
    }

    /// The lanes of `mask` store `src`, `bytes` each, at the shared addresses `addr` names.
    fn shared_store(
        &mut self,
        (c, w): (usize, usize),
        pc: usize,
        mask: u32,
        bytes: u32,
        (addr, src): (&Addr<u32>, &[Operand<u32>]),
    ) -> Step<()> {
        let total = bytes * src.len() as u32;
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.record_shared(SharedRequest::Lanes { bytes_per_lane: total, active_lanes: mask.count_ones() });
        }
        let access = self.access(c, w, mask);
        let places = self.shared_places((c, w), addr, mask);
        let footprint = places.as_ref().and_then(|places| self.footprint(mask, places, total));
        // Lanes that store parts of one word have to follow each other, to merge there.
        let in_order = |places: &Places| {
            let mut last = 0;
            lanes(mask).all(|lane| std::mem::replace(&mut last, places.at[lane]) <= places.at[lane])
        };
        let footprint = footprint.filter(|footprint| {
            (total >= 4 || places.as_ref().is_some_and(in_order)) && self.may_write((c, w), footprint)
        });
        // The word last stored to and the bytes of it that lanes did so far, which merge there.
        let mut merging = (usize::MAX, 0);
        let mut vals = Vec::with_capacity(src.len());
        let mut staged = false;
        let mut observed = false;
        for lane in lanes(mask) {
            let place = (c, w, lane);
            vals.clear();
            vals.extend(src.iter().map(|src| self.operand(place, src)));
            staged = staged || (self.tally.is_some() && self.stages_loaded(pc, &vals));
            let (at, last) = match &places {
                Some(places) => (places.at[lane], places.at[lane]),
                None => self.shared_range(place, pc, addr, total)?,
            };
            if at != last {
                self.scatter(place, pc, (at, last), total, access.by_lane(lane))?;
                continue;
            }
            if footprint.is_none() {
                self.check_aligned(at, total)?;
            }
            let span = self.shared_span(at, total)?;
            if !observed && vals.iter().any(|val| val.payload != Payload::EMPTY) {
                let warp = &self.ctas[c].warps[w];
                let paired = self.program.ops[pc].packet.is_some_and(|second| {
                    let turn = self.program.ops[second].around.turn(&warp.laps);
                    (second - 1..=second).all(|i| warp.packets.get(&i).is_some_and(|&(issued, participating)| {
                        issued == turn && mask & !participating == 0
                    })) && lanes(mask).all(|lane| {
                        let mut halves = [false; 2];
                        for reg in src {
                            let payload = warp.regs.get(reg_of(reg), lane).payload;
                            if payload == Payload::EMPTY {
                                return false;
                            }
                            for from in payload.loads() {
                                if from == second - 1 {
                                    halves[0] = true;
                                } else if from == second {
                                    halves[1] = true;
                                } else {
                                    return false;
                                }
                            }
                        }
                        halves == [true, true]
                    })
                });
                // The warp may pad different lanes on successive turns.
                // Identify the stage by the physical store, including that
                // padding, and follow the loaded word for consumption.
                let stage = places.as_ref().map_or(at, |p| lanes(mask).fold(at, |lo, l| lo.min(p.at[l])));
                self.note_fill((c, w, lane), pc, (stage, at, total), paired);
                observed = true;
            }
            if footprint.is_none() {
                self.check_write(c, self.agent(c, w, lane, Proxy::Generic), (at, total), None)?;
            }
            let val = |word: usize| store_word(&vals, bytes, at, word - at as usize / 4);
            let touched = bytes_in(at, total);
            if footprint.is_none() {
                for part in parts(span, touched, lane as u8) {
                    self.put(c, &part, access.class, None, val);
                }
                continue;
            }
            let smem = &mut self.ctas[c].smem;
            for word in span {
                let (page, i) = (&mut smem.pages[word / PAGE], word % PAGE);
                let mut new = val(word);
                if touched != WHOLE {
                    merging = (word, if merging.0 == word { merging.1 } else { page.bytes_of(i) });
                    new = if merging.1 & !touched == 0 { new } else { merged(page.val(i), new, touched) };
                    merging.1 |= touched;
                }
                page.set_val(i, new);
            }
        }
        for part in footprint.iter().flat_map(|footprint| &footprint.parts) {
            self.ctas[c].smem.pages[part.page].note_write(part, access.class, None, &self.events);
        }
        if let Some(tally) = self.tally.as_deref_mut().filter(|_| staged) {
            tally.staged(u64::from(total) * u64::from(mask.count_ones()));
        }
        Ok(())
    }

    /// The lanes of `mask` store `src`, `bytes` each, into cluster peer shared memory at `mapa`-mapped `addr`.
    fn shared_cluster_store(
        &mut self,
        place_cw: (usize, usize),
        pc: usize,
        mask: u32,
        bytes: u32,
        args: (&Addr<u32>, &[Operand<u32>]),
        known_vals: bool,
    ) -> Step<()> {
        let ((c, w), (addr, src)) = (place_cw, args);
        let total = bytes * src.len() as u32;
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.record_shared(SharedRequest::Lanes { bytes_per_lane: total, active_lanes: mask.count_ones() });
        }
        let access = self.access(c, w, mask);
        let mut vals = Vec::with_capacity(src.len());
        for lane in lanes(mask) {
            let place = (c, w, lane);
            let (peer, at) = self.cluster_addr(place, addr)?;
            if peer != c {
                self.ctas[c].warps[w].touch_cluster(1 << lane);
            }
            self.check_aligned(at, total)?;
            let by = self.agent(c, w, lane, Proxy::Generic);
            if known_vals {
                vals.clear();
                vals.extend(src.iter().map(|s| self.operand(place, s)));
                let span = self.shared_span(at, total)?;
                self.check_write(peer, by, (at, total), None)?;
                let val = |word: usize| store_word(&vals, bytes, at, word - at as usize / 4);
                for part in parts(span, bytes_in(at, total), lane as u8) {
                    self.put(peer, &part, access.class, None, val);
                }
            } else {
                self.shared_write(peer, by, (at, total), access.by_lane(lane), None, Val::unknown(pc))?;
            }
        }
        Ok(())
    }

    /// The lanes of `mask` load `dst`, `bytes` each, from cluster peer shared memory at `mapa`-mapped `addr`.
    fn shared_cluster_load(&mut self, place_cw: (usize, usize), pc: usize, mask: u32, bytes: u32, args: (&[u32], &Addr<u32>)) -> Step<()> {
        let ((c, w), (dst, addr)) = (place_cw, args);
        let total = bytes * dst.len() as u32;
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.record_shared(SharedRequest::Lanes { bytes_per_lane: total, active_lanes: mask.count_ones() });
        }
        let access = self.access(c, w, mask);
        for lane in lanes(mask) {
            let place = (c, w, lane);
            let (peer, at) = self.cluster_addr(place, addr)?;
            if peer != c {
                self.ctas[c].warps[w].touch_cluster(1 << lane);
            }
            self.check_aligned(at, total)?;
            let by = self.agent(c, w, lane, Proxy::Generic);
            self.shared_read(peer, by, at, total, access.by_lane(lane))?;
        }
        for &reg in dst {
            self.ctas[c].warps[w].regs.fill(reg, mask, Val::unknown(pc));
        }
        Ok(())
    }

    fn race(&self, c: usize, word: usize, does: &str, of: &str, by: Agent, access: Access) -> String {
        let event = self.events.get(access);
        let needs = if self.observed(by, event, View::Sync) {
            "has no fence.proxy.async between them"
        } else {
            "has not observed"
        };
        format!(
            "{does} shared byte {} of CTA {:?} but {needs} {of} it conflicts with, `{}`",
            4 * word,
            self.ctas[c].id,
            self.program.text(event.pc as usize)
        )
    }

    // --- memory barriers ----------------------------------------------------------------------

    fn barrier_at(&self, c: usize, at: u32) -> Step<usize> {
        self.ctas[c]
            .barriers
            .get(&at)
            .copied()
            .ok_or_else(|| format!("no mbarrier was initialized at shared byte {at}"))
    }

    /// The barrier at `at` in CTA `c`, checking that `by` has observed its initialization.
    fn visible_barrier(&self, c: usize, by: Agent, at: u32) -> Step<usize> {
        let index = self.barrier_at(c, at)?;
        let init = self.ctas[c].smem.to(at as usize / 4, Kind::Write).next();
        if c != by.cta {
            let published = self.barriers[index].cluster_visible;
            if !published.is_some_and(|event| self.observed(by, event, View::Sync)) {
                return Err(format!(
                    "the mbarrier at shared byte {at} of CTA {:?} was not published to the cluster",
                    self.ctas[c].id
                ));
            }
        } else if let Some(init) = init
            && !self.shared_order(c, by, init)
        {
            return Err(self.race(c, at as usize / 4, "uses", "the mbarrier.init", by, init));
        }
        Ok(index)
    }

    /// Counts `arrival` in the barrier's current phase, which may end it.
    fn arrive(&mut self, index: usize, arrival: &Arrival<'_>) -> Step<()> {
        let &Arrival { count, tx, shows } = arrival;
        let comp = self.barrier_comp(index);
        let barrier = &mut self.barriers[index];
        let semantics::Barrier { phases, count: of, .. } = barrier.counts;
        // PTX ISA 9.7.15.16.5.1: "For each primary phase of the mbarrier object, at least one test_wait or try_wait
        // operation must be performed which returns True for waitComplete before an arrive-on operation in the
        // subsequent primary phase." Only such a wait tells of the barrier's own time. Bytes that come by themselves
        // are no arrive-on, but have to be known to come after the phase before as well, or they may count in that one.
        if at(&shows.over, comp) < phases {
            return Err(format!(
                "the mbarrier at shared byte {} may count an arrival or bytes of phase {} before a wait has seen phase \
                 {phases} end",
                barrier.at,
                phases + 1
            ));
        }
        barrier.counts = semantics::arrive(barrier.counts, count, tx).map_err(|why| match why {
            Overrun::Arrivals => {
                format!("the mbarrier at shared byte {} gets more than its {of} arrivals in one phase", barrier.at)
            }
            Overrun::Bytes => format!(
                "the mbarrier at shared byte {} is to count {} bytes, and counts at most {BARRIER_MOST}",
                barrier.at,
                barrier.counts.bytes + tx
            ),
        })?;
        barrier.arriving.acquire(shows);
        for before in [&mut barrier.polls, &mut barrier.added] {
            before.retain_mut(|did| {
                did.lanes &= !shows.covers(did);
                did.lanes != 0
            });
        }
        if barrier.counts.phases == phases {
            return Ok(());
        }
        if !barrier.polls.is_empty() {
            return Err(format!(
                "the mbarrier at shared byte {} can complete phase {} before a waiter of phase {phases} polls it",
                barrier.at,
                phases + 1
            ));
        }
        // Added any later, an arrival would be one of the next phase.
        if !barrier.added.is_empty() {
            return Err(format!(
                "the mbarrier at shared byte {} can complete phase {} before a cp.async.mbarrier.arrive adds to it",
                barrier.at,
                phases + 1
            ));
        }
        barrier.n_added = 0;
        barrier.expected_by = None;
        barrier.published_cluster = std::mem::take(&mut barrier.arriving_cluster);
        let arriving = std::mem::take(&mut barrier.arriving);
        barrier.published.acquire(&arriving);
        raise(&mut barrier.published.sync, comp, phases + 1);
        self.completions += 1;
        self.phases = self.phases.max(phases + 1);
        let done = (comp, phases + 1);
        let mut known = arriving.sync;
        join(&mut known, &arriving.over);
        self.stand_for(done, self.pc as usize, &known);
        Ok(())
    }

    /// Whoever has reason to wait for the phase `done`, which the statement at `pc` counts towards, has it to wait for
    /// `known` too: what that statement proves or comes after.
    fn stand_for(&mut self, done: Completion, pc: usize, known: &Knowledge) {
        join(&mut self.issued.entry(done).or_insert_with(|| (pc, Knowledge::new())).1, known);
    }

    /// What had happened before whatever the lanes `mask` start now, as far as they were told. That proves nothing to
    /// anyone else: it has only `over`, and what is known of lanes to go with it.
    fn before_now(&self, (c, w): (usize, usize), mask: u32) -> Clock {
        let warp = &self.ctas[c].warps[w];
        let partial = warp.partial.iter().filter(|(lanes, _)| lanes & mask != 0);
        // Of whole warps, `sync` tells what they did in memory, whichever lane arrived.
        let warps = self.ctas.len() * self.n_warps();
        let mut before = Clock::default();
        for clock in partial.map(|(_, clock)| clock).chain([&warp.clock]) {
            join(&mut before.over, &clock.over);
            for (comp, time) in clock.sync.iter().enumerate().skip(warps) {
                raise(&mut before.over, comp as u32, *time);
            }
            clock.lanes.iter().for_each(|word| {
                before.hear(&Word { fenced: [0; LANES], cluster_fenced: [0; LANES], ..word.clone() })
            });
        }
        before
    }

    /// Has the barrier's current phase wait for one more arrival, which copies of this warp make when they are done and
    /// which `shows` is of. By itself that leaves the phase as far from its end as it was.
    fn add_arrival(&mut self, (c, w, lane): (usize, usize, usize), index: usize, shows: &Clock) -> Step<()> {
        let (by, comp) = (self.warp_comp(c, w), self.barrier_comp(index));
        let barrier = &mut self.barriers[index];
        let phases = barrier.counts.phases;
        if at(&shows.over, comp) < phases {
            return Err(format!(
                "the mbarrier at shared byte {} may be given an arrival of phase {} before a wait has seen phase {phases} \
                 end",
                barrier.at,
                phases + 1
            ));
        }
        barrier.n_added += 1;
        // All of them may be pending at once.
        if barrier.counts.left + barrier.n_added > BARRIER_MOST {
            let at = barrier.at;
            return Err(format!("the mbarrier at shared byte {at} counts at most {BARRIER_MOST} arrivals at once"));
        }
        let warp = &mut self.ctas[c].warps[w];
        warp.waits.note(1 << lane, warp.now);
        barrier.added.push(Did { comp: by, time: warp.now, lanes: 1 << lane });
        barrier.arriving.acquire(shows);
        Ok(())
    }

    /// `bytes` delivered to the barrier at `at`, whose current phase then proves the copy finished, and nothing else.
    /// PTX ISA 8.9.1.1 of the complete-tx operation: it "is ordered only with respect to the memory operations performed
    /// by the same asynchronous instruction, and in particular it does not transitively establish ordering with respect
    /// to prior instructions from the issuing thread."
    ///
    /// The manual has it reach the barrier through the generic proxy. The audit still asks for the proxy fence that its
    /// bytes need, after the barrier is made as after any store.
    fn deliver(&mut self, c: usize, by: Agent, at: u32, bytes: u32, cta_group_2: bool) -> Step<Access> {
        let index = self.visible_barrier(c, by, at)?;
        if c != by.cta || cta_group_2 {
            self.barriers[index].arriving_cluster = true;
        }
        let access = self.phase_access(index);
        let mut shows = self.before_now((by.cta, by.warp), 1 << by.lane);
        shows.hear(&self.word_of_operation((by.cta, by.warp), 1 << by.lane));
        self.arrive(index, &Arrival { count: 0, tx: -i64::from(bytes), shows: &shows })?;
        // What the warp does next comes after this was started, and not before it.
        self.ctas[by.cta].warps[by.warp].close_time();
        Ok(access)
    }

    /// The completion of the barrier's current phase.
    fn phase_event(&self, index: usize) -> Event {
        Event {
            comp: self.barrier_comp(index),
            time: self.barriers[index].counts.phases + 1,
            epoch: 0,
            lane: MANY_LANES,
            proxy: Proxy::Async,
            pc: self.pc,
            queue: None,
        }
    }

    fn phase_access(&mut self, index: usize) -> Access {
        let event = self.phase_event(index);
        self.events.add(event)
    }

    // --- tensor memory ------------------------------------------------------------------------

    fn transfer_cells(&mut self, c: usize, transfer: Transfer, regs: usize, undefined: &[u32]) -> Step<Cells> {
        let columns = transfer.columns(regs);
        let start = transfer.row as usize;
        let cuts = undefined.iter().fold(0, |all, &rows| all | (rows ^ (rows << 1)));
        self.cells(c, transfer.column, columns, start..start + Transfer::rows(transfer.shape) as usize, cuts)
    }

    fn product_cells(&mut self, c: usize, at: u32, columns: u32, half: bool) -> Step<Cells> {
        // A 64-row product occupies the same 16 lanes in each quarter.
        // A paired 128-row product instead folds both halves of N.
        if half {
            let first = semantics::tmem_lane(at) as usize;
            if first != 0 && first != LANES / 2 {
                return Err("64-row tensor operand must start at row 0 or 16".into());
            }
            let mut cells = self.cells(c, semantics::tmem_column(at), columns, first..first + LANES / 2, 0)?;
            cells.repeat_per_warp = true;
            return Ok(cells);
        }
        if semantics::tmem_lane(at) != 0 {
            return Err("full tensor-memory operand must start at row zero".into());
        }
        self.cells(c, semantics::tmem_column(at), columns, 0..GROUP_WARPS * LANES, 0)
    }

    fn cells(&mut self, c: usize, at: u32, columns: u32, rows: Range<usize>, cuts: u32) -> Step<Cells> {
        let cta = &mut self.ctas[c];
        let Some(tmem) = cta.tmem.as_mut().filter(|t| !t.freed) else {
            return Err("tensor memory is not allocated".into());
        };
        let end = u64::from(at) + u64::from(columns);
        if at < tmem.base || end > u64::from(tmem.base + tmem.columns) {
            return Err(format!(
                "tensor-memory columns {at}..{end} lie outside the {} allocated from {}",
                tmem.columns, tmem.base
            ));
        }
        // Use the largest power-of-two grid that contains both ends.
        // Preserve the history of earlier stores when a narrower move
        // first distinguishes rows in a previously uniform band.
        let previous = tmem.rows_per_band;
        let boundaries = lanes(cuts).fold(rows.start | rows.end, |all, row| all | (rows.start + row));
        let band = 1usize << (previous | boundaries).trailing_zeros();
        if band < previous {
            let pages = &mut cta.cells.pages;
            *pages = pages.as_chunks::<{ TMEM_COLUMNS as usize / PAGE }>().0.iter()
                .flat_map(|chunk| std::iter::repeat_n(chunk, previous / band).flatten().cloned())
                .collect();
            tmem.rows_per_band = band;
        }
        Ok(Cells {
            columns: at as usize..end as usize,
            bands: rows.start / band..rows.end / band,
            rows_per_band: band,
            repeat_per_warp: false,
        })
    }

    /// Whether every one of `cells` holds something, once `by` was found to come after their writes, and after
    /// their reads too where it `overwrites` them.
    fn tmem_order(&self, c: usize, by: Agent, cells: &Cells, overwrites: bool) -> Step<bool> {
        let shadow = &self.ctas[c].cells;
        let kinds = if overwrites { &[Kind::Write, Kind::Read][..] } else { &[Kind::Write] };
        let after = |earlier| self.observed(by, self.events.get(earlier), View::Tmem);
        let blocked = cells.parts().filter_map(|part| {
            let (cell, _, earlier) = shadow.blocked([part], kinds, None, after)?;
            Some((cell % TMEM_COLUMNS as usize, earlier))
        });
        let Some((column, earlier)) = blocked.min_by_key(|(column, _)| *column) else {
            return Ok(cells.parts().all(|part| part.words & !shadow.pages[part.page].written(WHOLE) == 0));
        };
        let earlier = self.events.get(earlier);
        let does = if overwrites { "writes" } else { "reads" };
        let needs = if self.observed(by, earlier, View::Sync) {
            "without tcgen05.fence::after_thread_sync since observing"
        } else {
            "without having observed"
        };
        Err(format!(
            "{does} tensor-memory column {column} {needs} the access it conflicts with, `{}`",
            self.program.text(earlier.pc as usize)
        ))
    }

    /// Reads tensor-memory cells; false where some hold nothing yet.
    fn tmem_read(&mut self, c: usize, by: Agent, cells: &Cells, access: Access) -> Step<bool> {
        let written = self.tmem_order(c, by, cells, false)?;
        let cta = &mut self.ctas[c];
        cells.parts().for_each(|part| cta.cells.note_read(&part, access.class, &self.events));
        cells.columns.clone().for_each(|column| cta.columns.used(column));
        Ok(written)
    }

    /// [`Self::tmem_read`] by a product, which uses whatever it finds.
    fn tmem_operand(&mut self, c: usize, by: Agent, cells: &Cells, access: Access) -> Step<()> {
        if self.tmem_read(c, by, cells, access)? {
            Ok(())
        } else {
            Err("takes an operand from tensor memory nothing wrote".into())
        }
    }

    fn tmem_write(&mut self, c: usize, by: Agent, cells: &Cells, access: Access) -> Step<()> {
        self.tmem_order(c, by, cells, true)?;
        let cta = &mut self.ctas[c];
        // What a cell holds is never looked at, only whether something wrote it.
        cells.parts().for_each(|part| cta.cells.overwrite(&part, Val::known(0), access.class));
        cells.columns.clone().for_each(|column| cta.columns.used(column));
        Ok(())
    }

    // --- overlap ------------------------------------------------------------------------------

    /// What `lane` has observed, over all components.
    fn knowledge(&self, (c, w, lane): (usize, usize, usize)) -> Knowledge {
        self.ctas[c].warps[w].known(1 << lane)
    }

    /// Adds to `needed` all that warp `w` of CTA `c` learns by waiting for `causes`.
    fn learn(&self, (c, w): (usize, usize), needed: &mut Knowledge, causes: &[Cause]) {
        // The copies of a stage are many accesses that complete together.
        let mut completions: Vec<Completion> = Vec::new();
        let mut complete = |completion: Completion| {
            if !completions.contains(&completion) {
                completions.push(completion);
            }
        };
        for (class, lanes) in causes {
            let event = self.events.get(Access { class: *class, lane: MANY_LANES });
            if event.comp != TICKET {
                complete((event.comp, event.time));
                continue;
            }
            for (completion, all) in self.tickets[event.time as usize].shown(*lanes, self.warp_comp(c, w)) {
                if all { complete(completion) } else { raise(needed, completion.0, completion.1) }
            }
        }
        let n_warps = self.n_warps() as u32;
        for (comp, time) in completions {
            raise(needed, comp, time);
            if comp < self.ctas.len() as u32 * n_warps {
                let warp = &self.ctas[(comp / n_warps) as usize].warps[(comp % n_warps) as usize];
                match warp.past.get(time as usize - 1) {
                    Some(known) => join(needed, known),
                    None => join(needed, &warp.known(ALL_LANES)),
                }
            } else if let Some((_, known)) = self.issued.get(&(comp, time)) {
                join(needed, known);
            }
        }
    }

    /// Adds to `causes` the accesses to `part` of `shadow` that `queue` must wait for: the writes, and
    /// the reads too where it will overwrite.
    fn add_causes(
        &self,
        causes: &mut Vec<Cause>,
        shadow: &Shadow,
        part: &Part,
        overwrites: bool,
        queue: Option<Queue>,
    ) {
        let page = &shadow.pages[part.page];
        let reads = page.touches(Kind::Read).iter().filter(|_| overwrites);
        for touch in page.touches(Kind::Write).iter().chain(reads) {
            let on = touch.on(part.words, WHOLE);
            if on == 0 {
                continue;
            }
            let event = self.events.get(Access { class: touch.class, lane: MANY_LANES });
            // Only asynchronous operations end for one lane and not for another.
            let lanes = if event.comp == TICKET { touch.lanes(on) } else { ALL_LANES };
            if let Some((_, known)) = causes.iter_mut().rev().take(4).find(|(class, _)| *class == touch.class) {
                *known |= lanes;
            } else if queue.is_none_or(|queue| queue != Queue::Products(event.comp)) {
                causes.push((touch.class, lanes));
            }
        }
    }

    fn shared_causes(
        &self,
        causes: &mut Vec<Cause>,
        c: usize,
        spans: &[(u32, u32)],
        overwrites: bool,
    ) -> Step<()> {
        for (at, bytes) in spans {
            for part in parts(self.shared_span(*at, *bytes)?, WHOLE, MANY_LANES) {
                self.add_causes(causes, &self.ctas[c].smem, &part, overwrites, None);
            }
        }
        Ok(())
    }

    fn tmem_causes(&self, causes: &mut Vec<Cause>, c: usize, cells: &Cells, overwrites: bool, queue: Queue) {
        for part in cells.parts() {
            self.add_causes(causes, &self.ctas[c].cells, &part, overwrites, Some(queue));
        }
    }

    /// Whether `by` has seen the end of every read of what `write` left in `word`, and whether tensor cores
    /// were among the readers.
    fn used_up(&self, by: (usize, usize, usize), (word, write): (usize, Completion)) -> (bool, bool) {
        let (c, w, lane) = by;
        let events = |kind| self.ctas[c].smem.to(word, kind).map(|access| self.events.get(access));
        if !events(Kind::Write).any(|event| (event.comp, event.time) == write) {
            return (true, false);
        }
        let by = self.agent(c, w, lane, Proxy::Generic);
        let (mut read, mut seen, mut fed) = (false, true, false);
        for event in events(Kind::Read) {
            read = true;
            seen &= self.observed(by, event, View::Sync);
            fed |= matches!(
                self.program.ops[event.pc as usize].inst,
                PtxInst::LdMatrix { .. } | PtxInst::WgmmaMma { .. } | PtxInst::Tcgen05Mma { .. }
            );
        }
        (read && seen, fed)
    }

    /// Of `stages`' batches, those `by` cannot know to be used up.
    fn still_live(&self, by: (usize, usize, usize), stages: &Stages) -> Vec<usize> {
        stages.live.iter().copied().filter(|i| !self.used_up(by, stages.last[*i]).0).collect()
    }

    /// What the loads of a warp may wait for, once they overwrite `spans`, each an address and a size.
    fn load_needs(&mut self, (c, w): (usize, usize), spans: &[(u32, u32)], targets: u64) -> Step<Knowledge> {
        let mut causes = Vec::new();
        // A load the cluster's CTAs take together overwrites what each of them read there.
        for target in (0..self.ctas.len()).filter(|t| targets >> t & 1 == 1) {
            self.shared_causes(&mut causes, target, spans, true)?;
        }
        let mut needed = std::mem::take(&mut self.ctas[c].warps[w].load_needs);
        self.learn((c, w), &mut needed, &causes);
        let warp = &mut self.ctas[c].warps[w];
        warp.load_needs.clone_from(&needed);
        join(&mut needed, &warp.informed);
        Ok(needed)
    }

    /// Warp `w` of CTA `c` read what the writes `causes` left in shared memory, and may act on it.
    fn inform(&mut self, (c, w): (usize, usize), causes: &[Cause]) {
        let mut informed = std::mem::take(&mut self.ctas[c].warps[w].informed);
        self.learn((c, w), &mut informed, causes);
        self.ctas[c].warps[w].informed = informed;
    }

    /// A TMA load about to write `bytes` at `at`, part of the batch that completes barrier `index`'s phase.
    fn note_load(
        &mut self,
        place: (usize, usize, usize),
        pc: usize,
        index: usize,
        pieces: &[(u32, u32)],
        (bytes, targets): (u32, u64),
    ) -> Step<()> {
        let (c, w, _) = place;
        let needed = self.load_needs((c, w), pieces, targets)?;
        let at = pieces.iter().map(|(at, _)| *at).min().unwrap_or_default();
        let end = pieces.iter().map(|(at, bytes)| at + bytes).max().unwrap_or(at);
        let barrier = &self.barriers[index];
        let done = (self.barrier_comp(index), barrier.counts.phases + 1);
        let last = ((end as usize).div_ceil(4).saturating_sub(1), done);
        let closed_by = barrier.expected_by.unwrap_or(pc);
        let loads = &mut self.ctas[c].loads;
        if let Some(i) = loads.batches.iter().rposition(|b| b.done == done) {
            let batch = &mut loads.batches[i];
            batch.stage = batch.stage.min(at);
            batch.end = batch.end.max(end);
            batch.bytes += bytes;
            join(&mut batch.needed, &needed);
            loads.last[i] = last;
            return Ok(());
        }
        let known = self.knowledge(place);
        self.queues.loads.entry(done.0).or_default().insert(done.1);
        self.issued.insert(done, (closed_by, known.clone()));
        let mut live = self.still_live(place, &self.ctas[c].loads);
        let laps = self.ctas[c].warps[w].laps.clone();
        let batch = Batch {
            closed_by,
            paired: false,
            stage: at,
            end,
            bytes,
            done,
            known,
            needed,
            live: live.clone(),
            laps,
        };
        let loads = &mut self.ctas[c].loads;
        live.push(loads.batches.len());
        loads.live = live;
        loads.batches.push(batch);
        loads.last.push(last);
        Ok(())
    }

    /// `mbarrier.arrive.expect_tx` at `pc` announces the current phase of barrier `index` of CTA `c`.
    fn note_expected(&mut self, c: usize, index: usize, pc: usize) {
        let done = (self.barrier_comp(index), self.barriers[index].counts.phases + 1);
        self.barriers[index].expected_by = Some(pc);
        if let Some(batch) = self.ctas[c].loads.batches.iter_mut().rev().find(|b| b.done == done) {
            batch.closed_by = pc;
        }
    }

    /// A `cp.async` by lane 0 about to write 16 bytes at `at`, when its warp may wait for `needed`.
    fn note_copy(&mut self, (c, w): (usize, usize), pc: usize, (at, ticket): (u32, u32), needed: Knowledge) {
        let last = (at as usize / 4, (TICKET, ticket));
        if let Some(batch) = &mut self.ctas[c].warps[w].copy_batch {
            batch.stage = batch.stage.min(at);
            batch.end = batch.end.max(at + 16);
            batch.bytes += 16;
            if let Some(end) = self.ctas[c].warps[w].copies_of_lane_0.last.last_mut() {
                *end = last;
            }
            return;
        }
        let known = self.knowledge((c, w, 0));
        let done = (self.copy_comp(c, w), self.ctas[c].warps[w].groups + 1);
        self.queues.loads.entry(done.0).or_default().insert(done.1);
        self.issued.insert(done, (pc, known.clone()));
        let live = self.still_live((c, w, 0), &self.ctas[c].warps[w].copies_of_lane_0);
        let warp = &mut self.ctas[c].warps[w];
        let laps = warp.laps.clone();
        warp.copy_batch = Some(Batch {
            closed_by: pc,
            paired: false,
            stage: at,
            end: at + 16,
            bytes: 16,
            done,
            known,
            needed,
            live,
            laps,
        });
        warp.copies_of_lane_0.last.push(last);
    }

    /// `cp.async.commit_group` at `pc` by lanes `mask`.
    fn close_copies(&mut self, (c, w): (usize, usize), pc: usize, mask: u32) {
        let cta = &mut self.ctas[c];
        let warp = &mut cta.warps[w];
        if mask & 1 == 1 {
            warp.groups += 1;
            if let Some(batch) = warp.copy_batch.take() {
                let copies = &mut warp.copies_of_lane_0;
                copies.live.clone_from(&batch.live);
                copies.live.push(copies.batches.len());
                copies.batches.push(Batch { closed_by: pc, ..batch });
            }
        }
        *cta.copied.entry((pc, warp.groups)).or_default() += std::mem::take(&mut warp.copy_bytes);
    }

    /// An ordinary store by a warp about to write `bytes` it loaded from global memory at `at`. Tensor
    /// cores may read what it fills; such a batch is complete once they have.
    fn note_fill(
        &mut self, (c, w, lane): (usize, usize, usize), pc: usize, (stage, at, bytes): (u32, u32, u32), paired: bool,
    ) {
        let last = (at as usize / 4, (self.warp_comp(c, w), self.ctas[c].warps[w].now));
        // Changing what a load brought is work on its stage, not another stage.
        let loaded = |write: Access| {
            let event = self.events.get(write);
            match event.comp {
                TICKET => event.queue.is_none(),
                comp => self.queues.loads.contains_key(&comp),
            }
        };
        if self.ctas[c].smem.to(last.0, Kind::Write).any(loaded) {
            return;
        }
        let warp = &mut self.ctas[c].warps[w];
        let epoch = warp.epoch;
        let mut fills = warp.fills.remove(&pc).unwrap_or_default();
        fills.observer = lane;
        let open = fills.epoch == epoch;
        if let Some(batch) = fills.stages.batches.last_mut().filter(|_| open) {
            batch.paired &= paired;
            batch.stage = batch.stage.min(stage);
            batch.end = batch.end.max(stage + bytes);
            batch.bytes += bytes;
            if let Some(end) = fills.stages.last.last_mut() {
                *end = last;
            }
        } else {
            let fed = |i: &usize| self.used_up((c, w, lane), fills.stages.last[*i]).1;
            fills.feeds_products |= fills.stages.live.iter().any(fed);
            let mut live = self.still_live((c, w, lane), &fills.stages);
            let nth = fills.stages.batches.len();
            let used = live.first().copied().unwrap_or(nth) as u32;
            let queue = self.fill_comp(c, w);
            let mut known = Vec::new();
            raise(&mut known, queue, used);
            fills.epoch = epoch;
            fills.stages.batches.push(Batch {
                closed_by: pc,
                paired,
                stage,
                end: stage + bytes,
                bytes,
                done: (queue, nth as u32 + 1),
                needed: known.clone(),
                known,
                live: live.clone(),
                laps: self.ctas[c].warps[w].laps.clone(),
            });
            fills.stages.last.push(last);
            live.push(nth);
            fills.stages.live = live;
        }
        self.ctas[c].warps[w].fills.insert(pc, fills);
    }

    /// A tensor product (or scale copy) of `place`'s warp that had to follow `causes`.
    fn note_product(&mut self, place: (usize, usize, usize), causes: &[Cause]) -> Step<()> {
        let (c, w, lane) = place;
        let warp = &mut self.ctas[c].warps[w];
        if let Some((other, _)) = warp.tracked.as_ref().filter(|(other, _)| *other != lane) {
            return Err(format!("lanes {other} and {lane} of one warp issue products, which the audit does not tell apart"));
        }
        warp.tracked = Some((lane, warp.observed(1 << lane)));
        let mut needed = std::mem::take(&mut self.ctas[c].warps[w].product_needs);
        self.learn((c, w), &mut needed, causes);
        self.ctas[c].warps[w].product_needs = needed;
        if self.ctas[c].warps[w].products.is_none() {
            let known = self.knowledge(place);
            let done = (self.product_comp(c, w), self.ctas[c].warps[w].commits + 1);
            let pc = self.pc as usize;
            self.queues.products.entry(done.0).or_default().insert(done.1);
            self.issued.insert(done, (pc, known.clone()));
            self.ctas[c].warps[w].products = Some(Products { pc, known });
        }
        Ok(())
    }

    /// The access of a product not yet committed, and the queue that orders it.
    fn product_access(&mut self, c: usize, w: usize) -> (Access, Queue) {
        let comp = self.product_comp(c, w);
        let time = self.ctas[c].warps[w].commits + 1;
        let (pc, queue) = (self.pc, None);
        let event = Event { comp, time, epoch: 0, lane: MANY_LANES, proxy: Proxy::Tensor, pc, queue };
        (self.events.add(event), Queue::Products(comp))
    }

    /// `cells` stop holding what they held: a product that does not accumulate starts over in them.
    fn tmem_restart(&mut self, c: usize, by: Agent, cells: &Cells) {
        let cta = &self.ctas[c];
        let mut done = [true; TMEM_COLUMNS as usize];
        let mut seen = None;
        for (at, page) in cta.cells.pages.iter().enumerate() {
            let accesses = |kind| page.accesses(kind, u64::MAX, WHOLE);
            for (cells, access) in accesses(Kind::Write).chain(accesses(Kind::Read)) {
                if seen == Some(access) || self.observed(by, self.events.get(access), View::Sync) {
                    seen = Some(access);
                    continue;
                }
                bits(cells).for_each(|cell| done[(at * PAGE + cell) % TMEM_COLUMNS as usize] = false);
            }
        }
        let finished: Vec<usize> = cta.columns.in_use().filter(|column| done[*column]).collect();
        self.ctas[c].columns.restart(cells.columns.clone(), finished);
    }

    /// Global stores of `bytes` by each lane of `mask` in statement `op`, at `at` where all their addresses are
    /// known; `scalar` if a vector could have held more of each.
    fn note_global_stores(
        &mut self,
        (c, w): (usize, usize),
        op: &Op,
        mask: u32,
        at: Option<&[u64; LANES]>,
        (bytes, scalar): (u32, bool),
    ) -> Option<ScalarStore> {
        let pc = self.pc as usize;
        let warp = &mut self.ctas[c].warps[w];
        if let Some(drained) = &mut warp.drained {
            drained.store.get_or_insert(pc);
        }
        let step_of = op.around.step(&warp.laps);
        let store = scalar.then_some(ScalarStore { pc, bytes, epoch: warp.epoch, step_of });
        match at {
            Some(at) => self.coverage.note_store(self.index, &mut warp.store_runs, mask, at, store),
            None => warp.store_runs.end(mask),
        }
        store
    }

    /// Hands what this run showed to the verdict over all launches, for each of the launches it stands for.
    fn finish(&mut self) {
        let trip = self.note_pipelines();
        let meetings = self.ctas.iter().map(|cta| cta.meetings).max().unwrap_or(0);
        let rounds = Rounds { phases: self.phases, meetings, trip };
        for index in std::iter::once(self.index).chain(self.followers.finished()) {
            let launch = &mut self.coverage.launches[index];
            launch.rounds = launch.rounds.most(rounds);
            launch.conditional_store |= self.conditional_store;
        }
        if self.launch.pending_tiles.is_empty() && self.launch.track_scratch_races {
            let uses = self.scratch_writes.iter_mut().zip(&mut self.scratch_reads).zip(&mut self.scratch_adds);
            for (buffer, access) in uses.enumerate() {
                let ((Some(w), Some(r)), Some(a)) = access else { continue };
                w.normalize();
                r.normalize();
                a.normalize();
                // For write-once producer scratches (`unique_writes`), any overlapping intra-cluster
                // write span violates the disjoint-plane contract at its earliest overlapping byte.
                let intra_race = self.launch.buffers[buffer]
                    .unique_writes
                    .then_some(w.overlap)
                    .flatten();
                let clusters = std::iter::once((self.index, 0)).chain(self.followers.offsets(buffer));
                for (index, by) in clusters {
                    let acc = self.coverage.launches[index].scratch_access[buffer].as_mut().unwrap();
                    let race = intra_race
                        .map(|b| ScratchRace::DuplicateWrite((b as u64).wrapping_add(by) as usize));
                    if by == 0 {
                        acc.merge(w, r, a, race);
                    } else {
                        acc.merge(&w.translated(by), &r.translated(by), &a.translated(by), race);
                    }
                }
            }
        }
    }

    /// Notes how the asynchronous work overlapped; the most batches in one trip.
    fn note_pipelines(&mut self) -> usize {
        let mut fed = BTreeSet::new();
        for (c, cta) in self.ctas.iter().enumerate() {
            for (w, warp) in cta.warps.iter().enumerate() {
                for (pc, fills) in &warp.fills {
                    let feeds = |i: &usize| self.used_up((c, w, fills.observer), fills.stages.last[*i]).1;
                    if fills.feeds_products || fills.stages.live.iter().any(feeds) {
                        fed.insert((c, w, *pc));
                    }
                }
            }
        }
        let copy_comps = self.copy_comp(0, 0);
        let Self { program, ctas, coverage, issued, queues, .. } = self;
        let own = if program.shares_threads { OwnWaits::Loads } else { OwnWaits::Nothing };
        let pipelines = &mut coverage.pipelines;
        let issued_by = |done: Completion| issued.get(&done).map_or(0, |(pc, _)| *pc);
        let mut longest = 0;
        let mut note = |issuer: Option<usize>, stages: &Stages, waits: &OwnWaits| {
            let trip = pipelines.note_batches(issuer, &program.loops, queues, &stages.batches, waits, issued_by);
            longest = longest.max(trip);
        };
        for (c, cta) in ctas.iter().enumerate() {
            note(None, &cta.loads, &own);
            let first = copy_comps + (c * cta.warps.len()) as u32;
            let copies = OwnWaits::Copies(first..first + cta.warps.len() as u32);
            for (w, warp) in cta.warps.iter().enumerate() {
                note(Some(w), &warp.copies_of_lane_0, &copies);
                warp.fills
                    .iter()
                    .filter(|(pc, _)| fed.contains(&(c, w, **pc)))
                    .for_each(|(_, fills)| note(Some(w), &fills.stages, &own));
            }
        }
        for cta in ctas.iter() {
            let loads = cta.loads.batches.iter().map(|batch| batch.bytes);
            for bytes in loads.chain(cta.copied.values().copied()) {
                pipelines.note_stage(bytes);
            }
            cta.smem.written().for_each(|word| pipelines.use_word(word));
            if let Some(tmem) = &cta.tmem {
                pipelines.note_tensor_memory(tmem.columns, cta.columns.most_live());
            }
        }
        longest
    }

    // --- exit ---------------------------------------------------------------------------------

    fn check_exit(&self) -> Step<()> {
        for (c, cta) in self.ctas.iter().enumerate() {
            let place = format!("CTA {:?} exits", cta.id);
            if cta.tmem.as_ref().is_some_and(|t| !t.freed) {
                return Err(format!("{place} without tcgen05.dealloc"));
            }
            if cta.holds_alloc_permit {
                return Err(format!("{place} without tcgen05.relinquish_alloc_permit"));
            }
            if cta.warps.iter().any(|w| w.products.is_some()) {
                return Err(format!("{place} before a tcgen05.commit covers its last product"));
            }
            // Its shared memory is freed once its own threads leave, whoever still reads it.
            let observes = |event: Event| {
                let mut agents = (0..cta.warps.len()).flat_map(|w| (0..LANES).map(move |lane| (w, lane)));
                agents.any(|(w, lane)| self.observed(self.agent(c, w, lane, Proxy::Generic), event, View::Sync))
            };
            let mut over = None;
            for (at, page) in cta.smem.pages.iter().enumerate() {
                let accesses = |kind| page.accesses(kind, u64::MAX, WHOLE);
                let in_use = accesses(Kind::Write).chain(accesses(Kind::Read)).filter(|(_, access)| {
                    let event = self.events.get(*access);
                    let ended = over == Some(*access) || event.proxy == Proxy::Generic || observes(event);
                    over = if ended { Some(*access) } else { over };
                    !ended
                });
                if let Some(word) = in_use.map(|(words, _)| at * PAGE + words.trailing_zeros() as usize).min() {
                    return Err(format!("{place} while shared byte {} is still in use", 4 * word));
                }
            }
        }
        Ok(())
    }

    // --- block and cluster synchronization ----------------------------------------------------

    /// Releases every `bar.sync` whose participants have all arrived.
    ///
    /// An `.aligned` one (`bar.sync`, which PTX makes `barrier.sync.aligned`) is one instruction that every thread of the
    /// block runs (PTX ISA, `barrier`), whatever count it has; `barrier.sync` is the one for some of them.
    fn release_bars(&mut self, c: usize) -> Step<bool> {
        let program = self.program;
        let aligned = |pc: u32| matches!(program.ops[pc as usize].inst, PtxInst::BarSync { aligned: true, .. });
        let mut waiting = BTreeMap::<u32, (u32, u32, Vec<(usize, u32)>)>::new();
        for (w, warp) in self.ctas[c].warps.iter().enumerate() {
            for lane in lanes(warp.live & warp.parked) {
                if let Park::Bar { id, need } = warp.park[lane] {
                    let at = warp.pc[lane];
                    let (count, first, warps) = waiting.entry(id).or_insert((need, at, Vec::new()));
                    if *count != need {
                        return Err(format!("bar.sync {id} is used with {count} and {need} threads"));
                    }
                    if *first != at && (aligned(*first) || aligned(at)) {
                        return Err(format!("the .aligned bar.sync {id} is one instruction, but threads wait at two"));
                    }
                    match warps.last_mut() {
                        Some((last, mask)) if *last == w => *mask |= 1 << lane,
                        _ => warps.push((w, 1 << lane)),
                    }
                }
            }
        }
        let block: u32 = self.launch.block.iter().product();
        let mut released = false;
        for (id, (need, at, warps)) in waiting {
            let arrived: u32 = warps.iter().map(|(_, m)| m.count_ones()).sum();
            if arrived < need {
                continue;
            }
            if arrived > need || warps.iter().any(|(w, mask)| *mask != self.ctas[c].warps[*w].own) {
                return Err(format!(
                    "bar.sync {id} expects {need} threads in whole warps but {arrived} wait"
                ));
            }
            if aligned(at) && arrived != block {
                return Err(format!("the .aligned bar.sync {id} is run by {arrived} of the block's {block} threads, not all"));
            }
            let mut joined = Clock::default();
            for &(w, _) in &warps {
                joined.acquire(&self.release(c, w, ALL_LANES));
            }
            for &(w, mask) in &warps {
                let warp = &mut self.ctas[c].warps[w];
                warp.converge();
                warp.clock.acquire(&joined);
                warp.advance(mask);
            }
            self.ctas[c].meetings += 1;
            released = true;
        }
        Ok(released)
    }

    // --- plain instructions -------------------------------------------------------------------

    /// Executes `op`, which concerns only the lanes that run it and is no branch.
    fn exec_plain(&mut self, (c, w): (usize, usize), pc: usize, op: &Op, mask: u32) -> Step<()> {
        let warp = self.warp_comp(c, w) as usize;
        self.decide(op, warp, mask)?;
        let results = self.results((c, w), mask, &op.inst)?;
        match &op.inst {
            PtxInst::Scalar { op: scalar, dst, .. } => {
                let regs = &mut self.ctas[c].warps[w].regs;
                let out = regs.eval(*scalar, &op.srcs, mask, pc);
                if op.differs && self.followers.on != 0 {
                    self.followers.scalar((warp, regs), (*scalar, *dst, &op.srcs), (mask, pc), out);
                }
                regs.put(*dst, mask, out);
                if self.program.votes && mask == ALL_LANES && op.srcs.iter().all(|src| regs.is_uniform(*src)) {
                    regs.note_uniform(*dst);
                }
            }
            PtxInst::Unpack { wide, dst, src } => {
                let regs = &mut self.ctas[c].warps[w].regs;
                let bits = (if *wide { 64 } else { 32 }) / dst.len() as u32;
                let low = (1u64 << bits) - 1;
                let same = regs.same(*src, mask);
                let vals: [Val; LANES] = std::array::from_fn(|lane| regs.get(*src, lane));
                for (i, &reg) in dst.iter().enumerate() {
                    let part = |val: Val| {
                        if val.is_known() {
                            Val::known(val.bits >> (bits * i as u32) & low)
                        } else {
                            let bytes = bits / 8;
                            let payload = val.payload.bytes(i as u32 * bytes, bytes);
                            Val { payload, ..Val::within(0, low, val.by) }
                        }
                    };
                    if let Some(val) = same {
                        regs.fill(reg, mask, part(val));
                    } else {
                        lanes(mask).for_each(|lane| regs.compute(lane, part(vals[lane])));
                        regs.put(reg, mask, Out::Row);
                    }
                    self.followers.same(warp, reg, mask);
                }
            }
            PtxInst::Pack { wide, dst, srcs } => {
                let regs = &mut self.ctas[c].warps[w].regs;
                let bits = (if *wide { 64 } else { 32 }) / srcs.len() as u32;
                let same: Option<Vec<Val>> = srcs.iter().map(|reg| regs.same(*reg, mask)).collect();
                if let Some(parts) = same {
                    regs.fill(*dst, mask, packed(parts.into_iter(), bits));
                } else {
                    for lane in lanes(mask) {
                        let out = packed(srcs.iter().map(|&reg| regs.get(reg, lane)), bits);
                        regs.compute(lane, out);
                    }
                    regs.put(*dst, mask, Out::Row);
                }
                self.followers.same(warp, *dst, mask);
            }
            PtxInst::Load { space: Space::Param, ty, dst, addr } => {
                let mut left = mask;
                while left != 0 {
                    let lane = left.trailing_zeros() as usize;
                    let same = self.ctas[c].warps[w].regs.same(reg_of(&addr.base), left).is_some();
                    let group = if same { left } else { 1 << lane };
                    let at = self.known_operand((c, w, lane), &addr.base, "a parameter address")?;
                    let index = ((at ^ PARAM_BASE) >> PARAM_SHIFT) as usize;
                    let mut vals = Vec::with_capacity(dst.len());
                    for elem in 0..dst.len() {
                        let val = self
                            .launch
                            .param_elem(index, *ty, addr.offset, elem)
                            .ok_or("reads a parameter that is not a scalar")?;
                        vals.push(val);
                    }
                    for (elem, (&d, val)) in dst.iter().zip(vals).enumerate() {
                        self.ctas[c].warps[w].regs.fill(d, group, Val::known(val));
                        if self.followers.on != 0 {
                            self.followers.load_param(warp, d, group, index, *ty, addr.offset, elem);
                        }
                    }
                    left &= !group;
                }
            }
            PtxInst::Load { space: Space::Global | Space::Cached(_), ty, dst, addr } => {
                self.global_load((c, w), pc, mask, *ty, (dst, addr))?;
            }
            PtxInst::Load { space: Space::Shared, ty, dst, addr } => {
                self.shared_load((c, w), pc, mask, ty.bytes(), (dst, addr))?;
                dst.iter().for_each(|&reg| self.followers.same(warp, reg, mask));
            }
            PtxInst::Load { space: Space::SharedCluster, ty, dst, addr } => {
                self.shared_cluster_load((c, w), pc, mask, ty.bytes(), (dst, addr))?;
                dst.iter().for_each(|&reg| self.followers.same(warp, reg, mask));
            }
            PtxInst::Store { space: Space::Global | Space::Cached(_), .. } | PtxInst::RedGlobal { .. } => {
                self.global_store((c, w), op, mask)?;
            }
            PtxInst::AtomGlobalCas { dst, .. } => {
                self.global_store((c, w), op, mask)?;
                self.ctas[c].warps[w].regs.fill(*dst, mask, Val::unknown(pc));
                self.followers.same(warp, *dst, mask);
            }
            PtxInst::AtomGlobalAddU32 { dst, .. } => {
                self.global_store((c, w), op, mask)?;
                if op.ticket {
                    // CTAs draw their tickets in the order they start, which one schedule is the order of the grid.
                    let cta = &mut self.ctas[c];
                    if mask.count_ones() != 1 || std::mem::replace(&mut cta.drew, true) {
                        return Err("draws a CTA's ticket more than once".into());
                    }
                    let [x, y, z] = cta.id;
                    let [gx, gy, _] = self.launch.grid;
                    let ticket = u64::from(x) + u64::from(gx) * (u64::from(y) + u64::from(gy) * u64::from(z));
                    cta.warps[w].regs.fill(*dst, mask, Val::known(ticket));
                    // Each CTA has its own.
                    self.followers.keep(0);
                } else {
                    self.ctas[c].warps[w].regs.fill(*dst, mask, Val::unknown(pc));
                    self.followers.same(warp, *dst, mask);
                }
            }
            PtxInst::LoadAcquireU32 { dst, addr } => {
                // Another CTA's release writes what a turn waits for: the machine knows nothing of it.
                self.part_ways((c, w), mask, addr);
                let base_reg = reg_of(&addr.base);
                for lane in lanes(mask) {
                    let from = self.global_addr((c, w, lane), addr);
                    self.check_global_access(base_reg, from, 4, 4, false, false)?;
                }
                if let Some(wait) = self.program.turn_waits.iter().position(|&at| at == pc + 2) {
                    let rank = self.program.turn_ranks[wait];
                    let words: Vec<(usize, Val, Val)> = lanes(mask)
                        .map(|lane| (lane, self.global_addr((c, w, lane), addr), self.ctas[c].warps[w].regs.get(rank, lane)))
                        .collect();
                    let warp = &mut self.ctas[c].warps[w];
                    if warp.turns & mask != 0 {
                        return Err("waits for a turn before it hands on the last".into());
                    }
                    for (lane, word, rank) in words {
                        if !word.is_known() {
                            return Err("waits for a turn at a word it cannot name".into());
                        }
                        warp.turn_at[lane] = word.bits;
                        warp.turn_rank[lane] = rank.is_known().then_some(rank.bits);
                    }
                    warp.turns |= mask;
                }
                self.ctas[c].warps[w].regs.fill(*dst, mask, Val::unknown(pc));
                self.followers.same(warp, *dst, mask);
            }
            PtxInst::StoreReleaseU32 { addr, src } => {
                self.global_store((c, w), op, mask)?;
                // A lane that holds a turn hands on that one, at the word it waited on, to the rank it waited with plus 1
                // where the machine knows both.
                let words: Vec<(usize, Val, Val)> = lanes(mask)
                    .map(|lane| (lane, self.global_addr((c, w, lane), addr), self.ctas[c].warps[w].regs.get(reg_of(src), lane)))
                    .collect();
                let warp = &mut self.ctas[c].warps[w];
                for (lane, word, value) in words {
                    if warp.turns & 1 << lane == 0 {
                        continue;
                    }
                    if !word.is_known() || word.bits != warp.turn_at[lane] {
                        return Err("hands on a turn other than the one it waited for".into());
                    }
                    if let Some(rank) = warp.turn_rank[lane].filter(|_| value.is_known())
                        && value.bits as u32 != (rank as u32).wrapping_add(1)
                    {
                        return Err("hands on its turn to other than the rank it waited with plus 1".into());
                    }
                    warp.turns &= !(1 << lane);
                }
            }
            PtxInst::Store { space: Space::Shared, ty, addr, src } => {
                self.shared_store((c, w), pc, mask, ty.bytes(), (addr, src))?;
            }
            PtxInst::Store { space: Space::SharedCluster, ty, addr, src } => {
                self.shared_cluster_store((c, w), pc, mask, ty.bytes(), (addr, src), true)?;
            }
            PtxInst::Store { space: Space::Param, .. } => return Err("parameters are read-only".into()),
            PtxInst::AtomSharedAddU32 { dst, addr, src } => {
                for lane in lanes(mask) {
                    self.shared_add((c, w, lane), pc, *dst, addr, self.operand((c, w, lane), src))?;
                }
                self.followers.same(warp, *dst, mask);
            }
            PtxInst::NoUnroll => {}
            _ => return Err("is not a plain instruction".into()),
        }
        self.put_results(c, results);
        Ok(())
    }

    // --- synchronizing instructions -----------------------------------------------------------

    fn exec(&mut self, c: usize, w: usize, pc: usize, mask: u32) -> Step<Next> {
        let program = self.program;
        let inst = &program.ops[pc].inst;
        if matches!(inst, PtxInst::Shfl { .. }) {
            return self.shuffle(c, w, pc, mask);
        }
        if matches!(inst, PtxInst::BarWarpSync { .. }) {
            return self.warp_sync(c, w, pc, mask);
        }
        if inst.is_collective() {
            let warp = &mut self.ctas[c].warps[w];
            if warp.live != ALL_LANES {
                return Err("some lanes of the warp are not there or have exited".into());
            }
            if warp.lanes_at(pc) != ALL_LANES {
                return Ok(Next::Wait(Park::Warp));
            }
            let next = self.exec_warp(c, w, pc)?;
            if let Next::Wait(why) = next {
                self.ctas[c].warps[w].park(ALL_LANES, why);
            }
            return Ok(next);
        }
        let results = self.results((c, w), mask, inst)?;
        let next = self.exec_lanes((c, w), pc, mask)?;
        self.put_results(c, results);
        Ok(next)
    }

    /// Instructions that each lane executes for itself.
    fn exec_lanes(&mut self, (c, w): (usize, usize), pc: usize, mask: u32) -> Step<Next> {
        let program = self.program;
        let inst = &program.ops[pc].inst;
        match inst {
            PtxInst::BarSync { id, threads, .. } => {
                let block: u32 = self.launch.block.iter().product();
                let need = threads.unwrap_or(block);
                if threads.is_none()
                    && self.ctas[c].warps.iter().any(|warp| warp.live != warp.own)
                {
                    return Err("some threads of the block have exited".into());
                }
                Ok(Next::Wait(Park::Bar { id: *id, need }))
            }
            PtxInst::MbarInval { addr } => {
                for lane in lanes(mask) {
                    let offset = self.shared_addr((c, w, lane), addr)?;
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let index = self.visible_barrier(c, by, offset)?;
                    let seen = self.release(c, w, 1 << lane);
                    let barrier = &self.barriers[index];
                    let counts = barrier.counts;
                    if counts.left != counts.count || counts.bytes != 0 || barrier.n_added != 0
                        || at(&seen.over, self.barrier_comp(index)) < counts.phases
                        || barrier.polls.iter().any(|poll| poll.lanes & !seen.covers(poll) != 0)
                    {
                        return Err(format!("invalidates a live mbarrier at shared byte {offset}"));
                    }
                    self.ctas[c].barriers.remove(&offset);
                    for word in offset as usize / 4..offset as usize / 4 + 2 {
                        self.ctas[c].smem.pages[word / PAGE].barrier &= !(1 << (word % PAGE));
                    }
                    let access = self.access(c, w, 1 << lane).by_lane(lane);
                    self.shared_write(c, by, (offset, 8), access, None, Val::unknown(pc))?;
                }
                Ok(Next::Advance)
            }
            PtxInst::GlobalProxyFence => {
                // No shared or tensor memory becomes visible at a global proxy fence.
                self.ctas[c].warps[w].close_time();
                Ok(Next::Advance)
            }
            PtxInst::MbarInit { addr, arrivals } => {
                for lane in lanes(mask) {
                    let at = self.shared_addr((c, w, lane), addr)?;
                    self.check_aligned(at, 8)?;
                    let count = self.known_operand((c, w, lane), arrivals, "an arrival count")?;
                    if count == 0 {
                        return Err("an mbarrier with no participants never completes".into());
                    }
                    if count > BARRIER_MOST.into() {
                        return Err(format!("an mbarrier counts at most {BARRIER_MOST} arrivals, not {count}"));
                    }
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let access = self.access(c, w, 1 << lane).by_lane(lane);
                    self.shared_write(c, by, (at, 8), access, None, Val::unknown(pc))?;
                    let index = self.barriers.len();
                    let count = count as u32;
                    self.barriers.push(Barrier {
                        at,
                        counts: semantics::Barrier { phases: 0, count, left: count, bytes: 0 },
                        arriving: Clock::default(),
                        published: Clock::default(),
                        polls: Vec::new(),
                        cluster_visible: None,
                        expected_by: None,
                        added: Vec::new(),
                        n_added: 0,
                        arriving_cluster: false,
                        published_cluster: false,
                    });
                    self.ctas[c].barriers.insert(at, index);
                    for word in at as usize / 4..at as usize / 4 + 2 {
                        self.ctas[c].smem.pages[word / PAGE].barrier |= 1 << (word % PAGE);
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::MbarArrive { scope, relaxed, addr, expect_tx } => {
                for lane in lanes(mask) {
                    let place = (c, w, lane);
                    let (cta, at) = match scope {
                        Scope::Cta | Scope::Plain => (c, self.shared_addr(place, addr)?),
                        Scope::Cluster => self.cluster_addr(place, addr)?,
                    };
                    let tx = match expect_tx {
                        Some(tx) => self.known_operand(place, tx, "a transaction byte count")?,
                        None => 0,
                    };
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let index = self.visible_barrier(cta, by, at)?;
                    if cta != c {
                        self.barriers[index].arriving_cluster = true;
                    }
                    if expect_tx.is_some() {
                        self.note_expected(cta, index, pc);
                    }
                    let clock = if *relaxed {
                        self.release_relaxed(c, w, 1 << lane)
                    } else {
                        self.release(c, w, 1 << lane)
                    };
                    self.arrive(index, &Arrival { count: 1, tx: tx as i64, shows: &clock })?;
                }
                Ok(Next::Advance)
            }
            PtxInst::MbarTryWait { scope, pred, addr, parity } => {
                let mut through = BTreeMap::<usize, u32>::new();
                let (mut waiting, mut failed) = (0u32, 0u32);
                for lane in lanes(mask) {
                    let at = self.shared_addr((c, w, lane), addr)?;
                    let parity = self.known_operand((c, w, lane), parity, "a barrier parity")?;
                    if parity > 1 {
                        return Err(format!("parity {parity} is not one bit"));
                    }
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let index = self.visible_barrier(c, by, at)?;
                    if !semantics::has_ended(self.barriers[index].counts.phases, parity as u32) {
                        // The first poll fails and returns; the next one with nothing changed in
                        // between is a spin, which stands still until some phase completes.
                        let polled = (pc, self.completions);
                        let warp = &mut self.ctas[c].warps[w];
                        if warp.polled[lane] == polled {
                            waiting |= 1 << lane;
                        } else {
                            warp.polled[lane] = polled;
                            failed |= 1 << lane;
                        }
                    } else {
                        if self.barriers[index].published_cluster && *scope != Scope::Cluster {
                            return Err(format!(
                                "the mbarrier at shared byte {at} received remote/cta_group::2 arrivals and must wait with .acquire.cluster"
                            ));
                        }
                        *through.entry(index).or_default() |= 1 << lane;
                    }
                }
                if failed != 0 {
                    self.ctas[c].warps[w].regs.fill(*pred, failed, Val::known(0));
                }
                let mut passed = failed;
                for (index, mask) in through {
                    let published = self.barriers[index].published.clone();
                    let warp = &mut self.ctas[c].warps[w];
                    warp.observe(mask, |clock| clock.acquire(&published));
                    warp.regs.fill(*pred, mask, Val::known(1));
                    let comp = self.warp_comp(c, w);
                    let warp = &mut self.ctas[c].warps[w];
                    warp.waits.note(mask, warp.now);
                    self.barriers[index].polls.push(Did { comp, time: warp.now, lanes: mask });
                    passed |= mask;
                }
                let warp = &mut self.ctas[c].warps[w];
                warp.advance(passed);
                warp.park(waiting, Park::Poll);
                if passed == 0 { Ok(Next::Wait(Park::Poll)) } else { Ok(Next::Moved(passed)) }
            }
            PtxInst::ProxyFence { cluster } => {
                // A bidirectional proxy fence "takes effect within a single thread": it covers what its
                // own lanes did and which asynchronous operations they saw finish, limited to the fence's
                // state space (`shared::cta` covers CTA-local SMEM; `shared::cluster` covers local + peer SMEM).
                let warps = (self.ctas.len() * self.n_warps()) as u32;
                let warp = &mut self.ctas[c].warps[w];
                warp.unfenced &= !mask;
                if *cluster {
                    warp.cluster_unfenced &= !mask;
                }
                warp.close_time();
                warp.observe(mask, |clock| {
                    for comp in warps..clock.sync.len() as u32 {
                        let time = at(&clock.sync, comp);
                        raise(&mut clock.proxy, comp, time);
                        if *cluster {
                            raise(&mut clock.cluster_proxy, comp, time);
                        }
                    }
                });
                Ok(Next::Advance)
            }
            PtxInst::AsyncGenericFence { acquire: false } => {
                // Directional generic->async release restricted to CTA-local `shared::cta` writes
                // and already-fenced CTA-local TMEM epochs (`tcgen05.fence::before_thread_sync`),
                // kept unacquired until a matching `.acquire.sync_restrict::shared::cluster.cluster`.
                // Preserve per-issuing-lane provenance whenever lanes have unsynchronized touches
                // or distinct partial clocks so a warp-wide release without `bar.warp.sync` never
                // leaks lanes 1..31's stores into lane 0's relaxed arrival.
                let warps = (self.ctas.len() * self.n_warps()) as u32;
                let cta_start = (c * self.n_warps()) as u32;
                let cta_end = cta_start + self.n_warps() as u32;
                let own_comp = self.warp_comp(c, w);
                let (tmem_start, tmem_end) = (warps + cta_start, warps + cta_end);
                let warp = &mut self.ctas[c].warps[w];
                let now = warp.now;
                let uniform = warp.touches.lanes == 0 && warp.partial.is_empty();
                let copy_cta_sync = |clock: &mut Clock, known: &Clock| {
                    for comp in cta_start..cta_end {
                        if comp != own_comp {
                            let time = at(&known.sync, comp);
                            if time > 0 {
                                raise(&mut clock.async_generic, comp, time);
                            }
                        }
                    }
                    for comp in tmem_start..tmem_end {
                        let time = at(&known.sync, comp);
                        if time > 0 {
                            raise(&mut clock.async_generic_tmem, comp, time);
                        }
                    }
                };
                if uniform {
                    let known = warp.observed(mask);
                    warp.close_time();
                    warp.observe(mask, |clock| {
                        raise(&mut clock.async_generic, own_comp, now);
                        copy_cta_sync(clock, &known);
                    });
                } else {
                    let per_lane: Vec<(usize, [u32; LANES], Clock)> = lanes(mask)
                        .map(|lane| {
                            let bit = 1u32 << lane;
                            let own_lanes = std::array::from_fn(|k| warp.touches.until(k, bit, now));
                            (lane, own_lanes, warp.observed(bit))
                        })
                        .collect();
                    warp.close_time();
                    for (lane, own_lanes, known) in per_lane {
                        warp.observe(1u32 << lane, |clock| {
                            clock.hear_async_generic_lanes(own_comp, own_lanes);
                            copy_cta_sync(clock, &known);
                        });
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::AsyncGenericFence { acquire: true } => {
                // Directional generic->async acquire: promotes unacquired CTA-local generic writes
                // into `proxy` (visible to async/tensor reads of each CTA's own SMEM, never generic
                // loads and never cross-CTA `st.shared::cluster`) and promotes fenced TMEM epochs
                // into `sync` (still requiring `tcgen05.fence::after_thread_sync` to reach `tmem`).
                let warp = &mut self.ctas[c].warps[w];
                warp.observe(mask, |clock| {
                    join(&mut clock.proxy, &clock.async_generic);
                    for (comp, times) in std::mem::take(&mut clock.async_generic_lanes) {
                        clock.hear(&Word {
                            comp,
                            waited: [0; LANES],
                            fenced: times,
                            cluster_fenced: [0; LANES],
                        });
                    }
                    join(&mut clock.sync, &clock.async_generic_tmem);
                });
                Ok(Next::Advance)
            }
            PtxInst::MbarInitFence => {
                let lane = mask.trailing_zeros() as usize;
                let by = self.agent(c, w, lane, Proxy::Generic);
                let access = self.access(c, w, 1 << lane).by_lane(lane);
                let event = self.events.get(access);
                for index in self.ctas[c].barriers.values().copied().collect::<Vec<_>>() {
                    let at = self.barriers[index].at as usize / 4;
                    let init = self.ctas[c].smem.to(at, Kind::Write).next();
                    if init.is_some_and(|init| self.observed(by, self.events.get(init), View::Sync)) {
                        self.barriers[index].cluster_visible = Some(event);
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::MapaCluster { dst, addr, cta, .. } => {
                for lane in lanes(mask) {
                    let at = self.known_operand((c, w, lane), addr, "a shared-memory address")?;
                    let peer = self.known_operand((c, w, lane), cta, "a cluster rank")?;
                    if peer >= self.ctas.len() as u64 {
                        return Err(format!("the cluster has no CTA {peer}"));
                    }
                    let mapped = Val::known((peer + 1) << 32 | (at & 0xffff_ffff));
                    self.ctas[c].warps[w].regs.set(*dst, lane, mapped);
                }
                Ok(Next::Advance)
            }
            PtxInst::TmaLoad { dst, map, coords, bar, peers, cta_group_2, gather4 } => {
                for lane in lanes(mask) {
                    self.tma_load(
                        (c, w, lane),
                        pc,
                        (dst, *map, coords, bar),
                        peers.as_ref(),
                        *cta_group_2,
                        *gather4,
                    )?;
                }
                Ok(Next::Advance)
            }
            PtxInst::BulkLoad { dst, src, bytes, bar, cluster } => {
                for lane in lanes(mask) {
                    self.bulk_load((c, w, lane), pc, (dst, src, bytes, bar), *cluster)?;
                }
                Ok(Next::Advance)
            }
            PtxInst::TmaStore { map, coords, src } => {
                for lane in lanes(mask) {
                    self.tma_store((c, w, lane), (*map, coords, src))?;
                }
                Ok(Next::Advance)
            }
            PtxInst::TmaReduceAdd { map, coords, src } => {
                for lane in lanes(mask) {
                    self.tma_reduce((c, w, lane), (*map, coords, src))?;
                }
                Ok(Next::Advance)
            }
            PtxInst::BulkCommit => {
                for lane in lanes(mask) {
                    self.bulk_issuer((c, w, lane))?;
                    // An empty group still counts towards `wait_group n`.
                    let warp = &mut self.ctas[c].warps[w];
                    let group = warp.bulk_open.take().unwrap_or(TICKET);
                    warp.bulk.push_back(group);
                }
                Ok(Next::Advance)
            }
            PtxInst::BulkWait { pending, .. } => {
                // A group done reading its sources has read them for whoever sees the lane after it waited. A whole
                // group (no `.read`) is done reading them too; global memory orders no later access of this kernel.
                let issuer = self.ctas[c].warps[w].bulk_lane.filter(|issuer| mask >> issuer & 1 == 1);
                if let Some(lane) = issuer {
                    let mut finished = Vec::new();
                    let warp = &mut self.ctas[c].warps[w];
                    while warp.bulk.len() > *pending as usize {
                        finished.extend(warp.bulk.pop_front().filter(|group| *group != TICKET));
                    }
                    if !finished.is_empty() {
                        let access = self.access(c, w, 1 << lane).by_lane(lane);
                        let done = self.events.get(access);
                        for group in finished {
                            self.tickets[group as usize].done.push((1 << lane, done));
                        }
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::CpAsync { dst, src, bytes, src_bytes, .. } => {
                self.copy_async((c, w), pc, mask, (dst, src, *bytes, src_bytes.as_ref()))?;
                Ok(Next::Advance)
            }
            PtxInst::CpAsyncCommit => {
                self.close_copies((c, w), pc, mask);
                let comp = self.copy_comp(c, w);
                let warp = &mut self.ctas[c].warps[w];
                for lane in lanes(mask) {
                    let own = warp.arriving.get_mut(lane);
                    let mut earlier = own.map_or_else(Vec::new, |own| std::mem::take(&mut own.group));
                    // An empty group still counts towards `wait_group n`.
                    let group = warp.copies_open[lane].take().or_else(|| earlier.pop()).unwrap_or(TICKET);
                    if group != TICKET {
                        let ticket = &mut self.tickets[group as usize];
                        add_lane(&mut ticket.copied, lane, (comp, warp.groups));
                        earlier.into_iter().for_each(|earlier| add_lane(&mut ticket.earlier, lane, earlier));
                    }
                    warp.copies[lane].push_back((group, warp.committed));
                }
                if mask & 1 == 1 {
                    warp.committed = warp.groups;
                }
                Ok(Next::Advance)
            }
            PtxInst::CpAsyncWait { pending } => {
                // The lanes that see each group finish here.
                let mut finished: Vec<(u32, u32)> = Vec::new();
                for lane in lanes(mask) {
                    let copies = &mut self.ctas[c].warps[w].copies[lane];
                    while copies.len() > *pending as usize {
                        let Some((group, _)) = copies.pop_front().filter(|(group, _)| *group != TICKET) else {
                            continue;
                        };
                        add_lane(&mut finished, lane, group);
                        let earlier = self.tickets[group as usize].earlier.iter();
                        for (_, group) in earlier.filter(|(of, _)| of >> lane & 1 == 1) {
                            add_lane(&mut finished, lane, *group);
                        }
                    }
                }
                if !finished.is_empty() {
                    let access = self.access(c, w, finished.iter().fold(0, |all, (lanes, _)| all | lanes));
                    for (lanes, group) in finished {
                        self.tickets[group as usize].done.push((lanes, self.events.get(access)));
                    }
                }
                let comp = self.copy_comp(c, w);
                let warp = &mut self.ctas[c].warps[w];
                let finished = warp.copies[0].front().map_or(warp.committed, |(_, before)| *before);
                warp.observe(mask, |clock| raise(&mut clock.sync, comp, finished));
                Ok(Next::Advance)
            }
            PtxInst::CpAsyncMbarArrive { addr, noinc } => {
                self.close_copies((c, w), pc, mask);
                // PTX ISA 8.9.1.1: the arrival "is ordered with respect to the memory operations performed by all prior
                // cp.async operations initiated by the same thread, but not to those of any other instruction issued by
                // the thread."
                let (comp, copied) = (self.copy_comp(c, w), self.ctas[c].warps[w].groups);
                for lane in lanes(mask) {
                    let at = self.shared_addr((c, w, lane), addr)?;
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let index = self.visible_barrier(c, by, at)?;
                    let (event, by) = (self.phase_event(index), self.warp_comp(c, w));
                    let warp = &mut self.ctas[c].warps[w];
                    let own = &mut warp.arriving[lane];
                    // What it copies from now on is no part of this arrival, though it may be of the same group.
                    if let Some(ticket) = warp.copies_open[lane].take() {
                        add_lane(&mut self.tickets[ticket as usize].copied, lane, (comp, copied));
                        own.group.push(ticket);
                    }
                    for ticket in own.fresh.drain(..) {
                        let ticket = &mut self.tickets[ticket as usize];
                        add_lane(&mut ticket.done, lane, event);
                        add_lane(&mut ticket.arrived, lane, (by, own.arrivals.len() as u32));
                    }
                    own.arrivals.push(event);
                    let mut shows = self.before_now((c, w), 1 << lane);
                    raise(&mut shows.sync, comp, copied);
                    if *noinc {
                        shows.hear(&self.word_of_operation((c, w), 1 << lane));
                        self.arrive(index, &Arrival { count: 1, tx: 0, shows: &shows })?;
                    } else {
                        self.add_arrival((c, w, lane), index, &shows)?;
                    }
                }
                // What the warp does next comes after these arrivals were started, and not before them.
                self.ctas[c].warps[w].close_time();
                Ok(Next::Advance)
            }
            PtxInst::Tcgen05Fence { after_sync } => {
                let warp = &mut self.ctas[c].warps[w];
                if *after_sync {
                    warp.observe(mask, |clock| {
                        let sync = std::mem::take(&mut clock.sync);
                        join(&mut clock.tmem, &sync);
                        clock.sync = sync;
                    });
                } else {
                    let time = warp.tmem_time;
                    let comp = self.tmem_comp(c, w);
                    let warp = &mut self.ctas[c].warps[w];
                    warp.observe(mask, |clock| raise(&mut clock.sync, comp, time));
                }
                Ok(Next::Advance)
            }
            PtxInst::Tcgen05Mma { .. } => {
                self.tensor_product((c, w, one_issuer(mask)?), inst)?;
                Ok(Next::Advance)
            }
            PtxInst::Tcgen05Cp { group, dst, src } => {
                self.copy_scales((c, w, one_issuer(mask)?), *group, dst, *src)?;
                Ok(Next::Advance)
            }
            PtxInst::Tcgen05Commit { group, bar, peers } => {
                for lane in lanes(mask) {
                    self.commit_products((c, w, lane), *group, bar, peers.as_ref())?;
                }
                Ok(Next::Advance)
            }
            PtxInst::DependencyWait | PtxInst::LaunchDependents => Ok(Next::Advance),
            PtxInst::ClcTryCancel { cluster, dst, bar } => {
                for lane in lanes(mask) {
                    let place = (c, w, lane);
                    let to = self.shared_addr(place, dst)?;
                    let bar = self.shared_addr(place, bar)?;
                    self.check_aligned(to, CLC_RESPONSE_BYTES)?;
                    let response = match self.pending_tiles.pop_front() {
                        Some([x, y, z]) => {
                            1u64 << 63 | u64::from(z) << 42 | u64::from(y) << 21 | u64::from(x)
                        }
                        None => 0,
                    };
                    let known = self.knowledge(place);
                    let by = self.agent(c, w, lane, Proxy::Async);
                    let peers = if *cluster { 0..self.ctas.len() } else { c..c + 1 };
                    for peer in peers {
                        let access = self.deliver(peer, by, bar, CLC_RESPONSE_BYTES, false)?;
                        let event = self.events.get(access);
                        self.stand_for((event.comp, event.time), pc, &known);
                        for (at, word) in (to..).step_by(4).zip([response & 0xffff_ffff, response >> 32, 0, 0]) {
                            self.shared_write(peer, by, (at, 4), access, None, Val::known(word))?;
                        }
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::ClcIsCanceled { pred, query } => {
                let regs = &mut self.ctas[c].warps[w].regs;
                for lane in lanes(mask) {
                    let q = regs.get(*query, lane);
                    let canceled = if q.is_known() { Val::known(q.bits >> 63) } else { q };
                    regs.set(*pred, lane, canceled);
                }
                Ok(Next::Advance)
            }
            PtxInst::ClcFirstCtaid { axis, dst, query } => {
                let regs = &mut self.ctas[c].warps[w].regs;
                for lane in lanes(mask) {
                    let q = regs.get(*query, lane);
                    let id = if q.is_known() {
                        Val::known(q.bits >> (21 * axis.index()) & 0x1f_ffff)
                    } else {
                        q
                    };
                    regs.set(*dst, lane, id);
                }
                Ok(Next::Advance)
            }
            PtxInst::Ret => {
                let warp = &mut self.ctas[c].warps[w];
                if warp.turns & mask != 0 {
                    return Err("exits with a turn it did not hand on".into());
                }
                let issuer = warp.bulk_lane.filter(|issuer| mask >> issuer & 1 == 1);
                if issuer.is_some() && (warp.bulk_open.is_some() || warp.bulk.iter().any(|group| *group != TICKET)) {
                    return Err("exits before its bulk copies are done reading shared memory".into());
                }
                warp.live &= !mask;
                // A masked shuffle waits only for named non-exited lanes.
                // Re-evaluate its rendezvous when a peer leaves the warp.
                for lane in lanes(warp.parked) {
                    if warp.park[lane] == Park::Warp {
                        warp.parked &= !(1 << lane);
                    }
                }
                Ok(Next::Moved(mask))
            }
            PtxInst::Scalar { .. }
            | PtxInst::Unpack { .. }
            | PtxInst::Pack { .. }
            | PtxInst::Load { .. }
            | PtxInst::Store { .. }
            | PtxInst::AtomSharedAddU32 { .. }
            | PtxInst::RedGlobal { .. }
            | PtxInst::AtomGlobalCas { .. }
            | PtxInst::AtomGlobalAddU32 { .. }
            | PtxInst::LoadAcquireU32 { .. }
            | PtxInst::StoreReleaseU32 { .. }
            | PtxInst::NoUnroll
            | PtxInst::Bra { .. }
            | PtxInst::Shfl { .. }
            | PtxInst::VoteBallot { .. }
            | PtxInst::ElectSync { .. }
            | PtxInst::BarWarpSync { .. }
            | PtxInst::LdMatrix { .. }
            | PtxInst::StMatrix { .. }
            | PtxInst::MmaSync { .. }
            | PtxInst::ClusterArrive
            | PtxInst::ClusterWait
            | PtxInst::WgmmaFence
            | PtxInst::WgmmaMma { .. }
            | PtxInst::WgmmaCommit
            | PtxInst::WgmmaWait { .. }
            | PtxInst::SetMaxNReg { .. }
            | PtxInst::Tcgen05Alloc { .. }
            | PtxInst::Tcgen05Relinquish { .. }
            | PtxInst::Tcgen05Dealloc { .. }
            | PtxInst::Tcgen05Ld { .. }
            | PtxInst::Tcgen05St { .. }
            | PtxInst::Tcgen05Wait { .. } => Err("reached the executor out of turn".into()),
        }
    }

    /// Resolves and validates the next consistent non-overlapping warp lane group from `unexamined`.
    fn warp_lane_group(
        &self,
        c: usize,
        w: usize,
        unexamined: u32,
        here: u32,
        mask: &Operand<u32>,
        op_name: &str,
    ) -> Step<(u32, u32)> {
        let warp = &self.ctas[c].warps[w];
        let leader = unexamined.trailing_zeros() as usize;
        let group = self.known_operand((c, w, leader), mask, "a member mask")? as u32;
        let arrived = group & here;
        let same = warp.regs.same(reg_of(mask), arrived).is_some()
            || lanes(arrived).all(|lane| {
                let named = warp.regs.get(reg_of(mask), lane);
                named.is_known() && named.bits as u32 == group
            });
        if group & (1 << leader) == 0 || arrived & !unexamined != 0 || !same {
            return Err(format!("{op_name} lane {leader} names inconsistent members {group:#x}"));
        }
        Ok((group, arrived))
    }

    /// Rendezvous each shuffle's named lanes. Different non-overlapping
    /// groups can reach this instruction independently. The source belongs
    /// to the receiver's group, even for a uniform input.
    fn shuffle(&mut self, c: usize, w: usize, pc: usize, on: u32) -> Step<Next> {
        let op = &self.program.ops[pc];
        let PtxInst::Shfl { mode, dst, src, lane: delta, limit, mask } = &op.inst else {
            unreachable!()
        };
        let shuffle = match mode {
            ShflMode::Up => Shuffle::Up,
            ShflMode::Down => Shuffle::Down,
            ShflMode::Bfly => Shuffle::Butterfly,
            ShflMode::Idx => Shuffle::Index,
        };
        let warp = &self.ctas[c].warps[w];
        let here = on | (warp.parked & warp.lanes_at(pc));
        let mut unexamined = here;
        let mut sources = [0; LANES];
        let mut done = 0;
        while unexamined != 0 {
            let (group, arrived) = self.warp_lane_group(c, w, unexamined, here, mask, "shuffle")?;
            unexamined &= !arrived;
            if group & warp.live != arrived {
                continue;
            }
            done |= arrived;
            if arrived == ALL_LANES && warp.regs.same(*src, arrived).is_some()
                && [delta, limit].iter().all(|x| warp.regs.same(reg_of(x), arrived).is_some_and(Val::is_known))
            {
                break;
            }
            for lane in lanes(arrived) {
                let by = self.known_operand((c, w, lane), delta, "a shuffle lane")? as u32;
                let clamp = self.known_operand((c, w, lane), limit, "a shuffle limit")? as u32;
                let (from, _) = semantics::shuffle_source(shuffle, lane as u32, by, clamp);
                if arrived & (1 << from) == 0 {
                    return Err(format!("shuffle lane {lane} reads inactive lane {from}"));
                }
                sources[lane] = from as usize;
            }
        }
        if done == 0 {
            return Ok(Next::Wait(Park::Warp));
        }
        let warp = &mut self.ctas[c].warps[w];
        warp.park(on & !done, Park::Warp);
        if done == ALL_LANES && warp.regs.get(reg_of(mask), 0).bits as u32 == ALL_LANES {
            warp.meet();
        }
        let regs = &mut warp.regs;
        if let Some(value) = regs.same(*src, done) {
            regs.fill(*dst, done, value);
        } else {
            for lane in lanes(done) {
                regs.compute(lane, regs.get(*src, sources[lane]));
            }
            regs.put(*dst, done, Out::Row);
        }
        warp.define(&op.defs);
        warp.advance(done);
        Ok(Next::Moved(done))
    }

    /// Rendezvous each `bar.warp.sync`'s named lane group (`0xffffffff` or any consistent
    /// non-overlapping sub-warp mask).
    fn warp_sync(&mut self, c: usize, w: usize, pc: usize, on: u32) -> Step<Next> {
        let PtxInst::BarWarpSync { mask } = &self.program.ops[pc].inst else {
            unreachable!()
        };
        let warp = &self.ctas[c].warps[w];
        let here = on | (warp.parked & warp.lanes_at(pc));
        let mut unexamined = here;
        let mut groups = Vec::new();
        let mut done = 0u32;
        while unexamined != 0 {
            let (group, arrived) =
                self.warp_lane_group(c, w, unexamined, here, mask, "bar.warp.sync")?;
            if group & !warp.live != 0 {
                return Err(format!("bar.warp.sync mask {group:#x} includes exited lanes"));
            }
            unexamined &= !arrived;
            if arrived != group {
                continue;
            }
            done |= arrived;
            groups.push(group);
        }
        if done == 0 {
            self.ctas[c].warps[w].park(on, Park::Warp);
            return Ok(Next::Wait(Park::Warp));
        }
        let by = self.warp_comp(c, w);
        let warp = &mut self.ctas[c].warps[w];
        warp.park(on & !done, Park::Warp);
        for group in groups {
            warp.converge_group(by, group);
        }
        warp.advance(done);
        Ok(Next::Moved(done))
    }

    /// Instructions all 32 lanes execute together.
    fn exec_warp(&mut self, c: usize, w: usize, pc: usize) -> Step<Next> {
        let program = self.program;
        let inst = &program.ops[pc].inst;
        let leader = self.agent(c, w, 0, Proxy::Generic);
        self.ctas[c].warps[w].meet();
        if matches!(
            inst,
            PtxInst::WgmmaFence
                | PtxInst::WgmmaMma { .. }
                | PtxInst::WgmmaCommit
                | PtxInst::WgmmaWait { .. }
                | PtxInst::SetMaxNReg { .. }
        ) {
            return self.exec_group(c, w, pc);
        }
        if let PtxInst::StMatrix { src, .. } = inst {
            let regs = &self.ctas[c].warps[w].regs;
            if !src.iter().all(|&reg| regs.all_written(reg, ALL_LANES)) {
                return Err("warp store takes a register that some lanes never initialized".into());
            }
        }
        let results = self.results((c, w), ALL_LANES, inst)?;
        match inst {
            PtxInst::VoteBallot { dst, pred, mask } => {
                self.full_mask(c, w, mask)?;
                let regs = &mut self.ctas[c].warps[w].regs;
                let out = packed((0..LANES).map(|lane| regs.get(*pred, lane)), 1);
                regs.fill(*dst, ALL_LANES, out);
                regs.note_uniform(*dst);
            }
            PtxInst::ElectSync { dst, pred, mask } => {
                self.full_mask(c, w, mask)?;
                let regs = &mut self.ctas[c].warps[w].regs;
                if let Some(d) = dst {
                    regs.fill(*d, ALL_LANES, Val::known(0));
                    regs.note_uniform(*d);
                }
                regs.put(*pred, ALL_LANES, Out::Bits(1));
            }
            PtxInst::BarWarpSync { .. } => unreachable!("routed via warp_sync"),
            PtxInst::LdMatrix { dst, addr, .. } => {
                // Each matrix is 8 rows of 16 bytes.
                if let Some(tally) = self.tally.as_deref_mut() {
                    tally.record_shared(SharedRequest::Matrix8x8 { matrices: dst.len() as u32 });
                }
                self.shared_reads((c, w), ALL_LANES, addr, 16)?;
                for &reg in dst {
                    self.ctas[c].warps[w].regs.fill(reg, ALL_LANES, Val::unknown(pc));
                }
            }
            PtxInst::StMatrix { addr, src, .. } => {
                let n = src.len();
                if !matches!(n, 1 | 2 | 4) {
                    return Err(format!("stmatrix.m8n8 expects 1, 2 or 4 matrices, got {n}"));
                }
                if let Some(tally) = self.tally.as_deref_mut() {
                    tally.record_shared(SharedRequest::Matrix8x8 { matrices: n as u32 });
                }
                let access = self.access(c, w, ALL_LANES);
                let addr_mask = if n == 4 { ALL_LANES } else { (1u32 << (8 * n)) - 1 };
                for lane in lanes(addr_mask) {
                    let at = self.shared_addr((c, w, lane), addr)?;
                    self.check_aligned(at, 16)?;
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    self.shared_write(c, by, (at, 16), access.by_lane(lane), None, Val::unknown(pc))?;
                }
            }
            PtxInst::MmaSync { d, k, a_elem, .. } => {
                // `m16n8k*`, a warp's.
                if let Some(tally) = self.tally.as_deref_mut() {
                    tally.products(elem_bits(*a_elem), *k, 16 * 8 * u64::from(*k));
                }
                for &reg in d {
                    self.ctas[c].warps[w].regs.fill(reg, ALL_LANES, Val::unknown(pc));
                }
            }
            PtxInst::ClusterArrive => {
                let clock = self.release(c, w, ALL_LANES);
                let warp = &mut self.ctas[c].warps[w];
                let phase = warp.cluster_arrivals;
                warp.cluster_arrivals += 1;
                if self.cluster_phases.len() <= phase {
                    self.cluster_phases.push(Clock::default());
                }
                self.cluster_phases[phase].acquire(&clock);
            }
            PtxInst::ClusterWait => {
                let phase = self.ctas[c].warps[w].cluster_arrivals;
                if phase == 0 {
                    return Err("waits on a cluster barrier it never arrived at".into());
                }
                let all = self
                    .ctas
                    .iter()
                    .all(|cta| cta.warps.iter().all(|warp| warp.cluster_arrivals >= phase));
                if !all {
                    return Ok(Next::Wait(Park::Poll));
                }
                let joined = self.cluster_phases[phase - 1].clone();
                let warp = &mut self.ctas[c].warps[w];
                warp.converge();
                warp.clock.acquire(&joined);
                warp.met_cluster = true;
            }
            PtxInst::Tcgen05Alloc { group, dst, columns } => {
                // The pair's exchange inside it is lost on a CTA that has not started.
                if *group == 2 && !self.ctas[c].warps[w].met_cluster {
                    return Err("a pair allocates tensor memory before both its CTAs are known to run".into());
                }
                if self.ctas[c].tmem.is_some() {
                    return Err("the CTA already allocated tensor memory".into());
                }
                if *columns == 0 || *columns > TMEM_COLUMNS {
                    return Err(format!("a CTA has {TMEM_COLUMNS} tensor-memory columns"));
                }
                let at = self.shared_addr((c, w, 0), dst)?;
                self.check_aligned(at, 4)?;
                // Any base the hardware may hand out but 0, so that code assuming 0 fails.
                let base = TMEM_COLUMNS - columns;
                let access = self.access(c, w, ALL_LANES);
                if let Some(tally) = self.tally.as_deref_mut() {
                    tally.record_shared(SharedRequest::Lanes { bytes_per_lane: 4, active_lanes: 1 });
                }
                self.shared_write(c, leader, (at, 4), access, None, Val::known(base.into()))?;
                let cta = &mut self.ctas[c];
                cta.tmem = Some(Tmem { base, columns: *columns, freed: false, rows_per_band: LANES });
                cta.cells = Shadow::new(TMEM_COLUMNS as usize * GROUP_WARPS);
                cta.holds_alloc_permit = true;
            }
            PtxInst::Tcgen05Relinquish { .. } => self.ctas[c].holds_alloc_permit = false,
            PtxInst::Tcgen05Dealloc { base, columns, .. } => {
                let base = self.known_operand((c, w, 0), base, "a tensor-memory address")? as u32;
                match &self.ctas[c].tmem {
                    Some(t) if !t.freed && t.base == base && t.columns == *columns => {}
                    Some(t) if t.freed => return Err("tensor memory is already freed".into()),
                    _ => return Err("frees tensor memory the CTA did not allocate".into()),
                }
                let unseen = |access: Access| !self.observed(leader, self.events.get(access), View::Sync);
                let pages = self.ctas[c].cells.pages.iter().enumerate();
                let used = pages.flat_map(|(at, page)| {
                    let accesses = |kind| page.accesses(kind, u64::MAX, WHOLE);
                    accesses(Kind::Write).chain(accesses(Kind::Read)).map(move |(cells, access)| (at, cells, access))
                });
                let used = used.filter(|(_, _, access)| unseen(*access));
                let column = used.flat_map(|(at, cells, _)| bits(cells).map(move |cell| at * PAGE + cell));
                if let Some(column) = column.map(|cell| cell % TMEM_COLUMNS as usize).min() {
                    return Err(format!(
                        "frees tensor-memory column {column} without having observed its last access"
                    ));
                }
                if let Some(tmem) = &mut self.ctas[c].tmem {
                    tmem.freed = true;
                }
            }
            PtxInst::Tcgen05Ld { shape, dst, addr } => {
                let at = self.warp_uniform(c, w, addr)?;
                let ticket = match self.ctas[c].warps[w].tmem_reads {
                    Some(ticket) => ticket,
                    None => self.open_ticket(Some(Queue::TensorMemory(self.warp_comp(c, w)))),
                };
                let transfer = Transfer::new(*shape, w, at)?;
                let cells = self.transfer_cells(c, transfer, dst.len(), &[])?;
                let by = Agent {
                    queue: Some(Queue::TensorMemory(self.warp_comp(c, w))),
                    ..leader
                };
                let access = self.ticket_access(ticket, Proxy::Async);
                let written = self.tmem_read(c, by, &cells, access)?;
                let cta = &mut self.ctas[c];
                let warp = &mut cta.warps[w];
                warp.tmem_reads = Some(ticket);
                warp.drained = Some(Drained { load: pc, store: None });
                for (nth, &reg) in (0..).zip(dst) {
                    warp.occupy(reg, Busy { ticket, unreadable: false });
                    warp.regs.fill(reg, ALL_LANES, Val::unknown(pc));
                    if !written {
                        // Only the lanes consuming an unwritten word are
                        // undefined, even within one transfer register.
                        for lane in 0..LANES {
                            let (row, col) = transfer.position(lane, nth);
                            let word = row as usize / cells.rows_per_band * TMEM_COLUMNS as usize + col as usize;
                            let page = &cta.cells.pages[word / PAGE];
                            if page.written(WHOLE) & (1 << (word % PAGE)) == 0 {
                                warp.regs.set(reg, lane, Val::NEVER_WRITTEN);
                            }
                        }
                    }
                }
            }
            PtxInst::Tcgen05St { shape, addr, src } => {
                let at = self.warp_uniform(c, w, addr)?;
                let ticket = match self.ctas[c].warps[w].tmem_writes {
                    Some(ticket) => ticket,
                    None => self.open_ticket(Some(Queue::TensorMemory(self.warp_comp(c, w)))),
                };
                let transfer = Transfer::new(*shape, w, at)?;
                let undefined = transfer.undefined_rows(&self.ctas[c].warps[w].regs, src);
                let cells = self.transfer_cells(c, transfer, src.len(), &undefined)?;
                let by = Agent {
                    queue: Some(Queue::TensorMemory(self.warp_comp(c, w))),
                    ..leader
                };
                let access = self.ticket_access(ticket, Proxy::Async);
                self.tmem_write(c, by, &cells, access)?;
                let cta = &mut self.ctas[c];
                for (col, rows) in cells.columns.clone().zip(undefined) {
                    for row in lanes(rows).filter(|r| r.is_multiple_of(cells.rows_per_band)) {
                        let band = cells.bands.start + row / cells.rows_per_band;
                        cta.cells.undefine(band * TMEM_COLUMNS as usize + col);
                    }
                }
                let warp = &mut cta.warps[w];
                warp.tmem_writes = Some(ticket);
                for &reg in src {
                    warp.occupy(reg, Busy { ticket, unreadable: false });
                }
            }
            PtxInst::Tcgen05Wait { store } => {
                let comp = self.tmem_comp(c, w);
                let warp = &mut self.ctas[c].warps[w];
                let ticket =
                    if *store { warp.tmem_writes.take() } else { warp.tmem_reads.take() };
                warp.tmem_time += 1;
                let done = Event {
                    comp,
                    time: warp.tmem_time,
                    epoch: warp.epoch,
                    lane: MANY_LANES,
                    proxy: Proxy::Async,
                    pc: self.pc,
                    queue: None,
                };
                if let Some(ticket) = ticket {
                    warp.free(ticket);
                    self.tickets[ticket as usize].done.push((ALL_LANES, done));
                }
                let known = self.knowledge((c, w, 0));
                self.issued.insert((comp, done.time), (pc, known));
            }
            _ => return Err("is not a warp-wide instruction".into()),
        }
        self.put_results(c, results);
        let warp = &mut self.ctas[c].warps[w];
        warp.define(&program.ops[pc].defs);
        warp.advance(ALL_LANES);
        Ok(Next::Moved(ALL_LANES))
    }

    /// Instructions the 4 warps of a warpgroup execute together; the last to arrive runs them.
    fn exec_group(&mut self, c: usize, w: usize, pc: usize) -> Step<Next> {
        let first = w / GROUP_WARPS * GROUP_WARPS;
        let group = first..first + GROUP_WARPS;
        if group.end > self.n_warps() {
            return Err("needs a full warpgroup of 128 threads".into());
        }
        for peer in group.clone() {
            let warp = &self.ctas[c].warps[peer];
            if warp.live != ALL_LANES {
                return Err("some lanes of the warpgroup have exited".into());
            }
            if warp.lanes_at(pc) != ALL_LANES {
                return Ok(Next::Wait(Park::Group));
            }
        }
        let program = self.program;
        let op = &program.ops[pc];
        // The others may be here without having looked at what they have to do and to hold for it.
        for peer in group.clone().filter(|peer| *peer != w) {
            self.check_busy(c, peer, op)?;
            if let Some(guard) = &op.guard
                && self.passes((c, peer), op, guard, ALL_LANES) != (ALL_LANES, 0)
            {
                return Ok(Next::Wait(Park::Group));
            }
            if op.differs {
                let warp = self.warp_comp(c, peer) as usize;
                for &reg in &op.decides {
                    self.followers.agree(warp, reg, ALL_LANES);
                }
            }
        }
        let results = self.results((c, first), ALL_LANES, &op.inst)?;
        match &op.inst {
            PtxInst::SetMaxNReg { .. } => {}
            PtxInst::WgmmaFence => {
                // `wgmma.fence.sync.aligned` lowers to a warpgroup execution rendezvous across all 4 warps
                // (`WARPGROUP.ARRIVE` + `WARPGROUP.WAIT`), ordering prior waits (`over`) without ordering
                // generic shared memory accesses (`sync` / `proxy` stay untouched).
                let mut group_over = Clock::default();
                for peer in group.clone() {
                    let before = self.before_now((c, peer), ALL_LANES);
                    join(&mut group_over.over, &before.over);
                    group_over.hear(&self.word_of_operation((c, peer), ALL_LANES));
                }
                for peer in group.clone() {
                    let warp = &mut self.ctas[c].warps[peer];
                    join(&mut warp.clock.over, &group_over.over);
                    for word in &group_over.lanes {
                        warp.clock.hear(word);
                    }
                    warp.close_time();
                    warp.wgmma_fence = Some(warp.steps);
                }
            }
            PtxInst::WgmmaMma { n, k, a_elem, b_elem, acc, a, b, flags } => {
                let queue = Queue::Wgmma(self.group_comp(c, w));
                let ticket = match self.ctas[c].warps[first].wgmma_open {
                    Some(ticket) => ticket,
                    None => self.open_ticket(Some(queue)),
                };
                self.ctas[c].warps[first].wgmma_open = Some(ticket);
                let by = Agent { queue: Some(queue), ..self.agent(c, first, 0, Proxy::Async) };
                let access = self.ticket_access(ticket, Proxy::Async);
                let [trans_a, trans_b] = self.wgmma_majors((c, first), a, flags)?;
                let mut spans = Vec::new();
                if let WgmmaA::Desc(desc) = a {
                    let desc = self.group_uniform(c, group.clone(), *desc, "a matrix descriptor")?;
                    spans.extend(matrix_spans(matrix(desc), (64, *k), elem_bits(*a_elem), !trans_a));
                }
                let desc = self.group_uniform(c, group.clone(), *b, "a matrix descriptor")?;
                spans.extend(matrix_spans(matrix(desc), (*n, *k), elem_bits(*b_elem), !trans_b));
                if let Some(tally) = self.tally.as_deref_mut() {
                    tally.products(elem_bits(*a_elem), *k, 64 * u64::from(*n) * u64::from(*k));
                    let read: u64 = spans.iter().map(|(_, bytes)| u64::from(*bytes)).sum();
                    tally.record_shared(SharedRequest::TensorOperands { span_bytes: read, ctas: 1 });
                }
                for (at, bytes) in spans {
                    self.shared_read(c, by, at, bytes, access)?;
                }
                for peer in group.clone() {
                    let warp = &mut self.ctas[c].warps[peer];
                    let operands: &[u32] = match a {
                        WgmmaA::Desc(_) => &[],
                        WgmmaA::Regs(regs) => regs,
                    };
                    let fence = warp.wgmma_fence;
                    let stale = |reg: &u32| fence.is_none_or(|f| warp.last_def[*reg as usize] > f);
                    if acc.iter().chain(operands).any(stale) {
                        return Err("no wgmma.fence since its registers were written".into());
                    }
                    for &reg in operands {
                        let unreadable = warp.busy[reg as usize].is_some_and(|busy| busy.unreadable);
                        warp.occupy(reg, Busy { ticket, unreadable });
                    }
                    for &reg in acc {
                        warp.occupy(reg, Busy { ticket, unreadable: true });
                        warp.regs.fill(reg, ALL_LANES, Val::unknown(pc));
                    }
                }
            }
            PtxInst::WgmmaCommit => {
                let warp = &mut self.ctas[c].warps[first];
                let open = warp.wgmma_open.take().unwrap_or(TICKET);
                warp.wgmma.push_back(open);
            }
            PtxInst::WgmmaWait { pending } => {
                let comp = self.group_comp(c, w);
                let index = self.group_index(c, w);
                while self.ctas[c].warps[first].wgmma.len() > *pending as usize {
                    self.group_time[index] += 1;
                    let done = Event {
                        comp,
                        time: self.group_time[index],
                        epoch: 0,
                        lane: MANY_LANES,
                        proxy: Proxy::Async,
                        pc: self.pc,
                        queue: None,
                    };
                    let known = self.knowledge((c, first, 0));
                    self.issued.insert((comp, done.time), (pc, known));
                    let ticket = self.ctas[c].warps[first].wgmma.pop_front();
                    for warp in &mut self.ctas[c].warps[group.clone()] {
                        raise(&mut warp.clock.sync, comp, done.time);
                        if let Some(ticket) = ticket {
                            warp.free(ticket);
                        }
                    }
                    if let Some(ticket) = ticket.filter(|t| *t != TICKET) {
                        self.tickets[ticket as usize].done.push((ALL_LANES, done));
                    }
                }
            }
            _ => return Err("is not a warpgroup-wide instruction".into()),
        }
        self.put_results(c, results);
        for warp in &mut self.ctas[c].warps[group] {
            warp.advance(ALL_LANES);
        }
        Ok(Next::Moved(ALL_LANES))
    }

    fn full_mask(&self, c: usize, w: usize, mask: &Operand<u32>) -> Step<()> {
        let regs = &self.ctas[c].warps[w].regs;
        let check = |val| {
            let value = self.known(val, "a member mask")?;
            if value as u32 != ALL_LANES {
                return Err(format!("member mask {value:#x} leaves out lanes that execute it"));
            }
            Ok(())
        };
        let reg = reg_of(mask);
        if let Some(common) = regs.same(reg, ALL_LANES) {
            return check(common);
        }
        (0..LANES).try_for_each(|lane| check(regs.get(reg, lane)))
    }

    /// An address every lane of the warp must agree on.
    fn warp_uniform(&self, c: usize, w: usize, addr: &Addr<u32>) -> Step<u32> {
        let first = self.shared_addr((c, w, 0), addr)?;
        if self.ctas[c].warps[w].regs.same(reg_of(&addr.base), ALL_LANES).is_some() {
            return Ok(first);
        }
        for lane in 1..LANES {
            if self.shared_addr((c, w, lane), addr)? != first {
                return Err("lanes name different tensor-memory addresses".into());
            }
        }
        Ok(first)
    }

    fn group_uniform(&self, c: usize, group: Range<usize>, reg: u32, what: &str) -> Step<u64> {
        let first = self.known(self.ctas[c].warps[group.start].regs.get(reg, 0), what)?;
        for w in group {
            let regs = &self.ctas[c].warps[w].regs;
            let each = if regs.same(reg, ALL_LANES).is_some() { 1 } else { ALL_LANES };
            for lane in lanes(each) {
                if self.known(regs.get(reg, lane), what)? != first {
                    return Err(format!("lanes of the warpgroup disagree on {what}"));
                }
            }
        }
        Ok(first)
    }

    fn check_aligned(&self, at: u32, bytes: u32) -> Step<()> {
        if at.is_multiple_of(bytes) {
            Ok(())
        } else {
            Err(format!("shared byte {at} is not {bytes}-byte aligned"))
        }
    }

    /// The `(CTA, offset)` a `mapa` address names.
    fn cluster_addr(&self, place: (usize, usize, usize), addr: &Addr<u32>) -> Step<(usize, u32)> {
        let mapped = self.known_operand(place, &addr.base, "a cluster address")?;
        let peer = (mapped >> 32)
            .checked_sub(1)
            .filter(|p| *p < self.ctas.len() as u64)
            .ok_or("the address does not come from mapa")?;
        Ok((peer as usize, (mapped as u32).wrapping_add(addr.offset as u32)))
    }

    // --- global memory ------------------------------------------------------------------------

    fn global_addr(&self, place: (usize, usize, usize), addr: &Addr<u32>) -> Val {
        let base = self.operand(place, &addr.base);
        if base.is_known() { Val::known(base.bits.wrapping_add(addr.offset as u64)) } else { base }
    }

    /// Where the lanes of `mask` touch `bytes` each of global memory, if they plainly may: all at known
    /// addresses, multiples of `align`, and inside of one buffer.
    fn reach(
        &self,
        (c, w): (usize, usize),
        mask: u32,
        addr: &Addr<u32>,
        (align, bytes): (u32, u32),
    ) -> Option<Reach> {
        let base = self.ctas[c].warps[w].regs.known_row(reg_of(&addr.base), mask)?;
        let at = base.map(|at| at.wrapping_add(addr.offset as u64));
        let (mut low, mut high, mut apart) = (u64::MAX, 0, 0);
        let one = at[mask.trailing_zeros() as usize];
        for lane in lanes(mask) {
            (low, high, apart) = (low.min(at[lane]), high.max(at[lane]), apart | at[lane].wrapping_sub(one));
        }
        let (first, _) = self.launch.place(low, bytes)?;
        let (last, _) = self.launch.place(high, bytes)?;
        let aligned = align.is_power_of_two() && (apart | one) & u64::from(align - 1) == 0;
        (first == last && aligned).then_some(Reach { at, low, high, buffer: first })
    }

    /// Followers cannot tell from the leader's accesses at `addr` whether theirs are allowed, so they leave,
    /// unless no address is known.
    fn part_ways(&mut self, (c, w): (usize, usize), mask: u32, addr: &Addr<u32>) {
        if self.followers.on != 0 && lanes(mask).any(|lane| self.operand((c, w, lane), &addr.base).is_known()) {
            self.followers.keep(0);
        }
    }

    /// Notes that lanes move `bytes` of `buffer` at once, and those of all that follow with them.
    fn note_move(&mut self, buffer: usize, bytes: u32) {
        let pc = self.pc as usize;
        if self.coverage.moved[pc].replace((buffer, self.index)) == Some((buffer, self.index)) {
            return;
        }
        let with = self.followers.runs().map(|run| run.index);
        let [first, last] = with.fold([self.index; 2], |[first, last], i| [first.min(i), last.max(i)]);
        let launches = [first, last].map(|index| self.coverage.before + index);
        self.coverage.add_moves(buffer, pc, Moves { bytes, launches });
    }

    /// Checks that a lane that moves `bytes` at once does so at a multiple of them, or in a buffer that does not start at
    /// one. An address that is not known is attributed to the buffers that may statically reach this op's address register
    /// (or all buffers if its static provenance is empty or unknown-origin).
    fn check_global_aligned(&mut self, at: Val, bytes: u32) -> Step<()> {
        let launch = self.launch;
        let fits = |buffer: &Buffer| buffer.first.is_multiple_of(bytes.into());
        if !at.is_known() {
            let pc = self.pc as usize;
            let empty = self.op_buffers.get(pc).is_none_or(OpBufferMask::is_empty);
            for (i, buffer) in launch.buffers.iter().enumerate() {
                if !empty && !self.op_buffers[pc].contains(i) {
                    continue;
                }
                self.note_move(i, bytes);
                if !fits(buffer) || !self.followers.runs().all(|run| fits(&run.launch.buffers[i])) {
                    self.coverage.note_need(i, bytes);
                }
            }
            return Ok(());
        }
        let aligned = at.bits.is_multiple_of(bytes.into());
        let index = (at.bits >> BUFFER_SHIFT).wrapping_sub(1) as usize;
        match launch.buffers.get(index) {
            Some(_) if aligned => self.note_move(index, bytes),
            Some(buffer) if !fits(buffer) => self.coverage.note_need(index, bytes),
            None if aligned => {}
            _ => return Err(format!("moves {bytes} bytes at the unaligned address {:#x}", at.bits)),
        }
        Ok(())
    }

    /// The buffer and byte offset of a known address; `None` where the launch does not check them.
    fn global_place(&self, at: Val, bytes: u32) -> Step<Option<(usize, usize)>> {
        if !at.is_known() {
            return Ok(None);
        }
        let place = self.launch.place(at.bits, bytes);
        if place.is_some() {
            return Ok(place);
        }
        let offset = at.bits & ((1 << BUFFER_SHIFT) - 1);
        let index = (at.bits >> BUFFER_SHIFT).wrapping_sub(1) as usize;
        let is_scratch = self.launch.buffers.get(index).is_some_and(|b| b.is_scratch);
        if !self.launch.in_bounds && !is_scratch {
            return Ok(None);
        }
        Err(match self.launch.buffers.get(index) {
            Some(buffer) => format!(
                "touches bytes {offset}..{} of buffer {index}, which holds {}",
                offset + u64::from(bytes),
                buffer.bytes
            ),
            None => format!("address {:#x} is in no buffer", at.bits),
        })
    }

    /// The spans of a scratch buffer's bytes this cluster uses as `used` does (`ScratchUse`), where its races are tracked.
    fn scratch_spans(&mut self, buffer: usize, used: ScratchUse) -> Option<&mut Spans> {
        let spans = match used {
            ScratchUse::Read => &mut self.scratch_reads,
            ScratchUse::Write => &mut self.scratch_writes,
            ScratchUse::Add => &mut self.scratch_adds,
        };
        spans[buffer].as_mut()
    }

    fn note_scratch_span(&mut self, buffer: usize, offset: usize, bytes: u32, used: ScratchUse) {
        if let Some(spans) = self.scratch_spans(buffer, used) {
            spans.insert(offset..offset + bytes as usize);
        }
    }

    fn note_scratch_reach(&mut self, buffer: usize, mask: u32, at: &[u64; LANES], bytes: u32, used: ScratchUse) {
        if let Some(spans) = self.scratch_spans(buffer, used) {
            spans.insert_lanes(mask, at, bytes);
        }
    }

    /// Checks alignment (`check_global_aligned` + `note_move`), bounds (`global_place`),
    /// writability (`write`), initialization (`!write || adds`), and rejects unresolved
    /// scratch-derived addresses. Records per-cluster scratch reads/writes for cross-cluster
    /// race detection. Does not credit coverage; unconditional writes call [`Self::global_must_write`].
    fn check_global_access(
        &mut self,
        base_reg: u32,
        at: Val,
        align: u32,
        bytes: u32,
        write: bool,
        adds: bool,
    ) -> Step<Option<(usize, usize)>> {
        if !at.is_known() && self.may_scratch.get(base_reg as usize) == Some(&true) {
            return Err(format!(
                "unresolved scratch access at `{}`",
                self.program.text(self.pc as usize)
            ));
        }
        if align > 0 {
            self.check_global_aligned(at, align)?;
        }
        let place = self.global_place(at, bytes)?;
        if let Some((buffer, offset)) = place {
            if write && !self.launch.buffers[buffer].writable {
                return Err(format!("writes operand {buffer}"));
            }
            if !write || adds {
                self.check_initialized(buffer, offset, bytes, adds)?;
            }
            if self.launch.buffers[buffer].is_scratch {
                let used = match (write, adds) {
                    (false, _) => ScratchUse::Read,
                    (true, false) => ScratchUse::Write,
                    (true, true) => ScratchUse::Add,
                };
                self.note_scratch_span(buffer, offset, bytes, used);
            }
        }
        Ok(place)
    }

    fn global_must_write(
        &mut self,
        base_reg: u32,
        at: Val,
        align: u32,
        bytes: u32,
        adds: bool,
    ) -> Step<()> {
        match self.check_global_access(base_reg, at, align, bytes, true, adds)? {
            Some((buffer, _)) => self.mark(buffer, 1, &[at.bits; LANES], bytes),
            None => self.conditional_store = true,
        }
        Ok(())
    }

    /// The lanes of `mask` wrote `bytes` each at `at` in `buffer`.
    fn mark(&mut self, buffer: usize, mask: u32, at: &[u64; LANES], bytes: u32) {
        self.coverage.mark(self.index, buffer, mask, at, bytes);
        if let Some(own) = &mut self.unzeroed[buffer] {
            own.insert_lanes(mask, at, bytes);
        }
    }

    fn mark_span(&mut self, buffer: usize, span: Range<usize>) {
        self.coverage.mark_span(self.index, buffer, span.clone());
        if let Some(own) = &mut self.unzeroed[buffer] {
            own.insert(span);
        }
    }

    fn check_initialized(&self, buffer: usize, offset: usize, bytes: u32, adds: bool) -> Step<()> {
        if self.unzeroed[buffer]
            .as_ref()
            .is_some_and(|own| !own.has(offset..offset + bytes as usize))
        {
            return Err(if adds {
                format!("adds into result {buffer}, which nothing zeroed")
            } else {
                format!(
                    "reads uninitialized bytes {offset}..{} of buffer {buffer}",
                    offset + bytes as usize
                )
            });
        }
        Ok(())
    }

    /// The lanes `mask` of warp `(c, w)` come to the instruction at `pc`: each plain global load whose register it reads
    /// has landed (`Tally::load_read`).
    fn note_flight(&mut self, (c, w): (usize, usize), mask: u32, pc: usize) {
        let program = self.program;
        let op = &program.ops[pc];
        let lane = mask.trailing_zeros() as usize;
        let read: Vec<usize> = op
            .uses
            .iter()
            .map(|reg| self.ctas[c].warps[w].regs.get(*reg, lane))
            .flat_map(|val| val.payload.loads())
            .collect();
        let Some(tally) = self.tally.as_deref_mut() else { return };
        for load in read {
            tally.load_read((c, w), load);
        }
    }

    fn global_load(
        &mut self,
        (c, w): (usize, usize),
        pc: usize,
        mask: u32,
        ty: PtxType,
        (dst, addr): (&[u32], &Addr<u32>),
    ) -> Step<()> {
        if self.program.ops[pc].packet.is_some() {
            let warp = &mut self.ctas[c].warps[w];
            let turn = self.program.ops[pc].around.turn(&warp.laps);
            warp.packets.insert(pc, (turn, mask));
        }
        let warp = self.warp_comp(c, w) as usize;
        let bytes = ty.bytes();
        let total = bytes * dst.len() as u32;
        let mut at = [None; LANES];
        let mut words = true;
        let ragged = |machine: &mut Self, buffer: usize| {
            if !machine.launch.buffers[buffer].async_rows {
                machine.ragged_loads.insert(pc);
            }
        };
        if let Some(reach) = self
            .reach((c, w), mask, addr, (total, total))
            .filter(|reach| self.unzeroed[reach.buffer].as_ref().is_none_or(|written| {
                // Followers::access keeps only clusters whose entire
                // initialization history is this one's translated intact.
                intervals(mask, &reach.at, total, |span| written.has(span))
            }))
        {
            ragged(self, reach.buffer);
            if let Some(tally) = self.tally.as_deref_mut() {
                let at: Vec<u64> = lanes(mask).map(|lane| reach.at[lane]).collect();
                tally.plain_load((c, w), pc, &at, total.into());
            }
            self.note_move(reach.buffer, total);
            if self.launch.buffers[reach.buffer].is_scratch {
                self.note_scratch_reach(reach.buffer, mask, &reach.at, total, ScratchUse::Read);
            }
            let base = reg_of(&addr.base);
            self.followers.access(warp, base, mask, &reach, (total, total), ScratchUse::Read);
            words = self.launch.buffers[reach.buffer].words.is_some();
            if words {
                if is_tensor(ty) {
                    // Nothing expects these to differ (`Program::find_differences`).
                    self.followers.keep(0);
                }
                self.followers.load_words(warp, base, mask, &reach, (dst, bytes));
                at = reach.at.map(Some);
            }
        } else {
            self.part_ways((c, w), mask, addr);
            let base_reg = reg_of(&addr.base);
            let mut loaded_at = Vec::new();
            for lane in lanes(mask) {
                let from = self.global_addr((c, w, lane), addr);
                let place = self.check_global_access(base_reg, from, total, total, false, false)?;
                if let Some((buffer, _)) = place {
                    ragged(self, buffer);
                    loaded_at.push(from.bits);
                }
                at[lane] = place.map(|_| from.bits);
            }
            if let Some(tally) = self.tally.as_deref_mut() {
                tally.plain_load((c, w), pc, &loaded_at, total.into());
            }
        }
        let tensor = Val { payload: Payload::loaded(pc, bytes), ..loaded(pc, bytes) };
        if !words || lanes(mask).all(|lane| at[lane].is_none()) {
            for &reg in dst {
                self.ctas[c].warps[w].regs.fill(reg, mask, tensor);
                self.followers.same(warp, reg, mask);
            }
            return Ok(());
        }
        let regs = &mut self.ctas[c].warps[w].regs;
        for (i, &reg) in dst.iter().enumerate() {
            for lane in lanes(mask) {
                let word = at[lane].and_then(|at| self.launch.word(at, i, bytes));
                regs.compute(lane, word.map_or(tensor, Val::known));
            }
            regs.put(reg, mask, Out::Row);
        }
        Ok(())
    }

    /// A store or reduction into global memory.
    fn global_store(&mut self, (c, w): (usize, usize), op: &Op, mask: u32) -> Step<()> {
        let (addr, src, bytes, adds) = match &op.inst {
            PtxInst::Store { ty, addr, src, .. } => (addr, &src[..], ty.bytes(), false),
            PtxInst::RedGlobal { op, addr, src } => (addr, &src[..], op.bytes(), true),
            PtxInst::AtomGlobalCas { ty, addr, new, .. } => (addr, std::slice::from_ref(new), ty.bytes(), true),
            PtxInst::AtomGlobalAddU32 { addr, src, .. } => (addr, std::slice::from_ref(src), 4, true),
            PtxInst::StoreReleaseU32 { addr, src } => (addr, std::slice::from_ref(src), 4, false),
            _ => return Err("is no store".into()),
        };
        let total = bytes * src.len() as u32;
        let how = match op.inst {
            PtxInst::AtomGlobalCas { .. } | PtxInst::AtomGlobalAddU32 { .. } => Global::Atomic,
            _ => Global::Store,
        };
        // Of reductions, only floating-point sums (F32 and sm_90+ BF16/F16) have vectors.
        let vectors = !adds
            || self.launch.vector_reductions
                && matches!(
                    op.inst,
                    PtxInst::RedGlobal {
                        op: RedOp::AddF32 | RedOp::AddBf16 | RedOp::AddBf16x2 | RedOp::AddF16 | RedOp::AddF16x2,
                        ..
                    }
                );
        let scalar = src.len() == 1 && vectors;
        let warp = self.warp_comp(c, w) as usize;
        let regs = &self.ctas[c].warps[w].regs;
        let written = src.iter().all(|src| regs.all_written(reg_of(src), mask));
        let reach = self.reach((c, w), mask, addr, (total, total)).filter(|reach| {
            let writable = self.launch.buffers[reach.buffer].writable;
            written && writable && !(adds && self.unzeroed[reach.buffer].is_some())
        });
        if let Some(reach) = reach {
            if let Some(tally) = self.tally.as_deref_mut() {
                tally.requests(mask, &reach.at, total.into(), how);
            }
            self.note_move(reach.buffer, total);
            let used = if adds { ScratchUse::Add } else { ScratchUse::Write };
            if self.launch.buffers[reach.buffer].is_scratch {
                self.note_scratch_reach(reach.buffer, mask, &reach.at, total, used);
            }
            let base = reg_of(&addr.base);
            self.followers.access(warp, base, mask, &reach, (total, total), used);
            self.mark(reach.buffer, mask, &reach.at, total);
            let store = self.note_global_stores((c, w), op, mask, Some(&reach.at), (total, scalar));
            self.followers.store(self.coverage, (warp, base, mask), &reach, total, store);
            return Ok(());
        }
        self.part_ways((c, w), mask, addr);
        self.followers.end_stores(warp, mask);
        let base_reg = reg_of(&addr.base);
        for lane in lanes(mask) {
            let place = (c, w, lane);
            if !adds {
                for value in src {
                    self.check_written(self.operand(place, value))?;
                }
            }
            let at = self.global_addr(place, addr);
            if let Some(tally) = self.tally.as_deref_mut().filter(|_| at.is_known()) {
                tally.global(at.bits, total.into(), how);
            }
            if adds {
                self.check_global_aligned(at, total)?;
                for (i, value) in src.iter().enumerate() {
                    self.check_written(self.operand(place, value))?;
                    let elem = Val { bits: at.bits.wrapping_add(u64::from(bytes) * i as u64), ..at };
                    self.global_must_write(base_reg, elem, 0, bytes, true)?;
                }
            } else {
                self.global_must_write(base_reg, at, total, total, false)?;
            }
            let known = [at.bits; LANES];
            let known = at.is_known().then_some(&known);
            self.note_global_stores((c, w), op, 1 << lane, known, (total, scalar));
        }
        Ok(())
    }

    // --- loads from shared memory -------------------------------------------------------------

    fn shared_load(
        &mut self,
        (c, w): (usize, usize),
        pc: usize,
        mask: u32,
        bytes: u32,
        (dst, addr): (&[u32], &Addr<u32>),
    ) -> Step<()> {
        let total = bytes * dst.len() as u32;
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.record_shared(SharedRequest::Lanes { bytes_per_lane: total, active_lanes: mask.count_ones() });
        }
        let mut causes = Vec::new();
        if let Some(places) = self.shared_places((c, w), addr, mask) {
            let footprint = self.shared_reads((c, w), mask, addr, total)?;
            let each = if places.one { mask.isolate_lowest_one() } else { mask };
            let mut steers = 0;
            let Cta { smem, warps, .. } = &mut self.ctas[c];
            let regs = &mut warps[w].regs;
            // Tensor data is one value wherever one statement brought it.
            let only = footprint.as_ref().and_then(|footprint| {
                let mut vals = footprint.parts.iter().map(|part| smem.pages[part.page].only_val());
                let first = vals.next().flatten().filter(|val| bytes == 4 && !val.is_known())?;
                vals.all(|val| val == Some(first)).then_some(first)
            });
            if let Some(val) = only {
                dst.iter().for_each(|&reg| regs.fill(reg, mask, val));
                return Ok(());
            }
            for (i, &reg) in dst.iter().enumerate() {
                for lane in lanes(each) {
                    let val = load_word(smem, places.at[lane] + i as u32 * bytes, bytes);
                    steers |= u32::from(val.is_known()) << lane;
                    if places.one {
                        regs.fill(reg, mask, val);
                    } else {
                        regs.compute(lane, val);
                    }
                }
                if !places.one {
                    regs.put(reg, mask, Out::Row);
                }
            }
            // A known value may become an address or a predicate.
            if let Some(footprint) = footprint.filter(|_| steers == each) {
                for part in &footprint.parts {
                    self.add_causes(&mut causes, &self.ctas[c].smem, part, false, None);
                }
            } else {
                for lane in lanes(steers) {
                    self.shared_causes(&mut causes, c, &[(places.at[lane], total)], false)?;
                }
            }
            if steers != 0 {
                self.inform((c, w), &causes);
            }
            return Ok(());
        }
        let access = self.access(c, w, mask);
        let base = self.ctas[c].warps[w].regs.same(reg_of(&addr.base), mask);
        if base.is_some_and(|val| !val.is_known()) {
            let (at, last) = self.shared_range((c, w, mask.trailing_zeros() as usize), pc, addr, total)?;
            // Data that picks one place picks none: what is there and whether it is aligned are known.
            if at != last && self.read_somewhere((c, w), mask, (at, last - at + total), access)? {
                for &reg in dst {
                    self.ctas[c].warps[w].regs.fill(reg, mask, loaded(pc, bytes));
                }
                return Ok(());
            }
        }
        for lane in lanes(mask) {
            let place = (c, w, lane);
            let (at, last) = self.shared_range(place, pc, addr, total)?;
            let by = self.agent(c, w, lane, Proxy::Generic);
            for (at, bytes) in pieces(at, last - at + total) {
                self.shared_read(c, by, at, bytes, access.by_lane(lane))?;
            }
            if at != last {
                for &reg in dst {
                    self.ctas[c].warps[w].regs.set(reg, lane, loaded(pc, bytes));
                }
                continue;
            }
            let vals: Vec<Val> =
                (0..dst.len() as u32).map(|i| load_word(&self.ctas[c].smem, at + i * bytes, bytes)).collect();
            if vals.iter().any(|val| val.is_known()) {
                self.shared_causes(&mut causes, c, &[(at, total)], false)?;
            }
            for (&reg, val) in dst.iter().zip(vals) {
                self.ctas[c].warps[w].regs.set(reg, lane, val);
            }
        }
        if !causes.is_empty() {
            self.inform((c, w), &causes);
        }
        Ok(())
    }

    // --- asynchronous engines -----------------------------------------------------------------

    /// `cp.async` of `cp_bytes` (4, 8, or 16) bytes by each lane of `mask`.
    fn copy_async(
        &mut self,
        (c, w): (usize, usize),
        pc: usize,
        mask: u32,
        (dst, src, cp_bytes, src_bytes): (&Addr<u32>, &Addr<u32>, u32, Option<&Operand<u32>>),
    ) -> Step<()> {
        let warp = self.warp_comp(c, w) as usize;
        let size = match src_bytes {
            Some(size) => self.ctas[c].warps[w].regs.same(reg_of(size), mask),
            None => Some(Val::known(u64::from(cp_bytes))),
        };
        let size = size.filter(|size| size.is_known() && size.bits > 0).map(|size| (cp_bytes, size.bits as u32));
        let reach = size
            .and_then(|size| self.reach((c, w), mask, src, size))
            .filter(|reach| self.unzeroed[reach.buffer].is_none());
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.record_shared(SharedRequest::Lanes { bytes_per_lane: cp_bytes, active_lanes: mask.count_ones() });
        }
        if let (Some(reach), Some(size)) = (&reach, size) {
            if let Some(tally) = self.tally.as_deref_mut() {
                tally.requests(mask, &reach.at, size.1.into(), Global::Copy);
            }
            self.note_move(reach.buffer, cp_bytes);
            if self.launch.buffers[reach.buffer].is_scratch {
                self.note_scratch_reach(reach.buffer, mask, &reach.at, size.1, ScratchUse::Read);
            }
            self.followers.access(warp, reg_of(&src.base), mask, reach, size, ScratchUse::Read);
        } else {
            self.part_ways((c, w), mask, src);
        }
        let mut spans = Vec::with_capacity(LANES);
        let src_base_reg = reg_of(&src.base);
        for lane in lanes(mask) {
            let place = (c, w, lane);
            if reach.is_none() {
                let from = self.global_addr(place, src);
                let bytes = src_bytes.map_or(Val::known(u64::from(cp_bytes)), |bytes| self.operand(place, bytes));
                if bytes.is_known() && bytes.bits > 0 {
                    self.check_global_access(src_base_reg, from, cp_bytes, bytes.bits as u32, false, false)?;
                    if let Some(tally) = self.tally.as_deref_mut().filter(|_| from.is_known()) {
                        tally.global(from.bits, bytes.bits, Global::Copy);
                    }
                } else if !bytes.is_known() {
                    if self.may_scratch.get(src_base_reg as usize) == Some(&true) {
                        self.check_global_access(src_base_reg, from, cp_bytes, cp_bytes, false, false)?;
                    } else {
                        self.check_global_aligned(from, cp_bytes)?;
                    }
                }
            }
            let at = self.shared_addr(place, dst)?;
            self.check_aligned(at, cp_bytes)?;
            spans.push((at, cp_bytes));
        }
        // The lanes wait together, so each may wait for what any of them needs.
        let needed = self.load_needs((c, w), &spans, 1 << c)?;
        if let Some(batch) = &mut self.ctas[c].warps[w].copy_batch {
            join(&mut batch.needed, &needed);
        }
        self.ctas[c].warps[w].copy_bytes += cp_bytes * mask.count_ones();
        let mut left = mask;
        while left != 0 {
            // Lanes whose open groups are one, or that have none yet, copy under one ticket.
            let open = self.ctas[c].warps[w].copies_open;
            let first = open[left.trailing_zeros() as usize];
            let group = lanes(left).filter(|lane| open[*lane] == first).fold(0, |all, lane| all | 1 << lane);
            let ticket = first.unwrap_or_else(|| self.open_ticket(None));
            let warp = &mut self.ctas[c].warps[w];
            lanes(group).for_each(|lane| warp.copies_open[lane] = Some(ticket));
            if first.is_none() && self.program.copies_arrive {
                lanes(group).for_each(|lane| warp.arriving[lane].fresh.push(ticket));
            }
            if group & 1 == 1 {
                self.note_copy((c, w), pc, (spans[0].0, ticket), needed.clone());
            }
            let access = self.ticket_access(ticket, Proxy::Generic);
            let footprint = self.shared_places((c, w), dst, group).and_then(|at| self.footprint(group, &at, cp_bytes));
            if let Some(footprint) = footprint.filter(|footprint| self.may_write((c, w), footprint)) {
                for part in &footprint.parts {
                    self.ctas[c].smem.overwrite(part, Val::unknown(pc), access.class);
                }
            } else {
                for lane in lanes(group) {
                    let at = self.shared_addr((c, w, lane), dst)?;
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    self.shared_write(c, by, (at, cp_bytes), access.by_lane(lane), None, Val::unknown(pc))?;
                }
            }
            left &= !group;
        }
        Ok(())
    }

    /// Whether the operands of a `wgmma` lie with M or N next to each other, by its transpose flags: K does where a flag
    /// is not given, and A in registers has none.
    pub(super) fn wgmma_majors(&self, (c, first): (usize, usize), a: &WgmmaA<u32>, flags: &[Operand<u32>]) -> Step<[bool; 2]> {
        let mn_major = |flag: Option<&Operand<u32>>| -> Step<bool> { match flag {
            Some(flag) => Ok(self.known_operand((c, first, 0), flag, "a transpose flag")? != 0),
            None => Ok(false),
        } };
        let from_regs = matches!(a, WgmmaA::Regs(_));
        Ok([!from_regs && mn_major(flags.get(3))?, mn_major(flags.get(if from_regs { 3 } else { 4 }))?])
    }

    fn tma_load(
        &mut self,
        place: (usize, usize, usize),
        pc: usize,
        (dst, map, coords, bar): (&Addr<u32>, u32, &[Operand<u32>], &Addr<u32>),
        peers: Option<&Operand<u32>>,
        cta_group_2: bool,
        gather4: bool,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let map = self.known(self.ctas[c].warps[w].regs.get(map, lane), "a tensor map")?;
        let index = (map ^ PARAM_BASE) >> PARAM_SHIFT;
        let shape = match self.launch.params.get(index as usize) {
            Some((_, ParamValue::TensorMap(shape, _))) => *shape,
            _ => return Err("the tensor map is not a tensor-map parameter".into()),
        };
        if shape.is_output {
            return Err("TMA load reads from an output tensor map".into());
        }
        if gather4 {
            if shape.rank != 2 || shape.rows != 1 || coords.len() != 5 {
                return Err(format!(
                    "TMA gather4 requires rank-2 box_rows=1 and 5 coordinates, got rank={}, rows={}, coords={}",
                    shape.rank,
                    shape.rows,
                    coords.len()
                ));
            }
        } else if coords.len() != usize::from(shape.rank) {
            return Err(format!(
                "TMA load has {} coordinates for a rank-{} tensor map",
                coords.len(),
                shape.rank
            ));
        }
        let targets = self.cta_mask(place, peers)?;
        let eff_shape = if gather4 { BoxShape { rows: 4, ..shape } } else { shape };
        if self.tally.is_some() {
            let mut at_coords = Vec::with_capacity(coords.len());
            for coord in coords {
                // Coordinates are signed: a box may start before a dimension's first element.
                at_coords.push(i64::from(self.known_operand(place, coord, "a tile coordinate")? as u32 as i32));
            }
            let target_ctas = targets.count_ones();
            if let Some(tally) = self.tally.as_deref_mut() {
                if gather4 {
                    for &y in &at_coords[1..5] {
                        tally.tensor_copy(index as usize, &[at_coords[0], y], shape.bytes().into(), target_ctas, Global::Copy)?;
                    }
                } else {
                    tally.tensor_copy(index as usize, &at_coords, shape.bytes().into(), target_ctas, Global::Copy)?;
                }
            }
        } else if !gather4 {
            for coord in coords {
                self.known_operand(place, coord, "a tile coordinate")?;
            }
        } else {
            // `tile::gather4` column coordinate is tile/K-derived; dynamic row indices from global
            // gather tables remain symbolic when running without concrete buffers.
            self.known_operand(place, &coords[0], "a tile coordinate")?;
        }
        let at = self.shared_addr(place, dst)?;
        self.check_aligned(at, 128)?;
        let by = self.agent(c, w, lane, Proxy::Async);
        let pieces = eff_shape.pieces(at);
        // PTX §9.7.10.28.5.3: `.cta_group::2.shared::cluster` writes into each destination CTA's
        // local shared memory while delivering `complete_tx` onto the `mapa`-selected partner rank
        // (non-multicast: `bar_cta`; multicast: `(target / 2) * 2 + (bar_cta % 2)`). Standard TMA
        // delivers onto each destination CTA's own barrier at `bar`.
        let (bar_cta, bar_off) = if cta_group_2 {
            self.resolve_cluster_or_local_addr(place, bar, "a barrier address")?
        } else {
            (c, self.shared_addr(place, bar)?)
        };
        let sig_for = |target: usize| {
            if cta_group_2 {
                if peers.is_some() { (target & !1) | (bar_cta & 1) } else { bar_cta }
            } else {
                target
            }
        };
        // Record overlap needs across all destination CTAs before any `shared_write` overwrites
        // lower-ranked peers' prior readers (e.g. Rank 1 issuing multicast TMA onto CTA 0 & CTA 1).
        if (targets >> c) & 1 == 1 {
            let sig_cta = sig_for(c);
            if sig_cta != c {
                self.ctas[c].warps[w].touch_cluster(1 << lane);
            }
            let index = self.visible_barrier(sig_cta, by, bar_off)?;
            self.note_load(place, pc, index, &pieces, (eff_shape.bytes(), targets))?;
        }
        for target in (0..self.ctas.len()).filter(|t| (targets >> t) & 1 == 1) {
            let sig_cta = sig_for(target);
            if sig_cta != c || target != c {
                self.ctas[c].warps[w].touch_cluster(1 << lane);
            }
            let index = self.visible_barrier(sig_cta, by, bar_off)?;
            let access = self.phase_access(index);
            for &piece in &pieces {
                self.shared_write(target, by, piece, access, None, Val::unknown(pc))?;
            }
            self.deliver(sig_cta, by, bar_off, eff_shape.bytes(), cta_group_2)?;
        }
        Ok(())
    }

    /// Resolves a `.shared::cluster` operand that may hold either a `mapa`-tagged cluster address
    /// (upper 32 bits nonzero) or an ordinary CTA-local shared offset (upper 32 bits zero, targeting
    /// the issuing CTA).
    pub(super) fn resolve_cluster_or_local_addr(
        &self,
        place: (usize, usize, usize),
        addr: &Addr<u32>,
        what: &str,
    ) -> Step<(usize, u32)> {
        let raw = self.known_operand(place, &addr.base, what)?;
        if (raw >> 32) > 0 {
            self.cluster_addr(place, addr)
        } else {
            Ok((place.0, (raw as u32).wrapping_add(addr.offset as u32)))
        }
    }

    /// 1D TMA bulk copy (`cp.async.bulk.shared::{cta,cluster}.global.mbarrier::complete_tx::bytes`):
    /// copies `bytes` (positive multiple of 16) from global `src` into CTA/cluster shared `dst`
    /// and delivers `bytes` of `complete_tx` onto `bar`.
    fn bulk_load(
        &mut self,
        place: (usize, usize, usize),
        pc: usize,
        (dst, src, bytes, bar): (&Addr<u32>, &Addr<u32>, &Operand<u32>, &Addr<u32>),
        cluster: bool,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let nbytes_u64 = self.known_operand(place, bytes, "a bulk copy byte count")?;
        let nbytes = u32::try_from(nbytes_u64)
            .map_err(|_| "bulk copy byte count overflows u32".to_string())?;
        if nbytes == 0 || !nbytes.is_multiple_of(16) {
            return Err(format!(
                "cp.async.bulk byte count {nbytes} must be a positive multiple of 16"
            ));
        }
        let from = self.global_addr(place, src);
        let src_base_reg = reg_of(&src.base);
        self.check_global_access(src_base_reg, from, 16, nbytes, false, false)?;
        if let Some(tally) = self.tally.as_deref_mut() {
            if from.is_known() {
                tally.global(from.bits, u64::from(nbytes), Global::Copy);
            }
            tally.record_shared(SharedRequest::BulkCopy { bytes: u64::from(nbytes), ctas: 1 });
        }
        let (dst_cta, at) = if cluster {
            self.resolve_cluster_or_local_addr(place, dst, "a bulk destination address")?
        } else {
            (c, self.shared_addr(place, dst)?)
        };
        self.check_aligned(at, 16)?;
        let (bar_cta, bar_off) = if cluster {
            self.resolve_cluster_or_local_addr(place, bar, "a bulk barrier address")?
        } else {
            (c, self.shared_addr(place, bar)?)
        };
        if cluster && dst_cta != bar_cta {
            return Err(format!(
                "1D cp.async.bulk requires dst (CTA {dst_cta}) and mbarrier (CTA {bar_cta}) in the same CTA (PTX ISA §9.7.8.24.5)"
            ));
        }
        if dst_cta != c || bar_cta != c {
            self.ctas[c].warps[w].touch_cluster(1 << lane);
        }
        let by = self.agent(c, w, lane, Proxy::Async);
        let index = self.visible_barrier(bar_cta, by, bar_off)?;
        let pieces = [(at, nbytes)];
        self.note_load(place, pc, index, &pieces, (nbytes, 1 << dst_cta))?;
        let access = self.phase_access(index);
        self.shared_write(dst_cta, by, (at, nbytes), access, None, Val::unknown(pc))?;
        self.deliver(bar_cta, by, bar_off, nbytes, false)?;
        Ok(())
    }

    /// Makes the lane at `place` its warp's one lane of bulk copies and groups: the first that issues or commits one.
    /// Each thread's bulk groups are its own, which no other lane's wait sees finish.
    fn bulk_issuer(&mut self, (c, w, lane): (usize, usize, usize)) -> Step<()> {
        let warp = &mut self.ctas[c].warps[w];
        match warp.bulk_lane {
            Some(issuer) if issuer != lane => Err(format!("lane {lane} copies in bulk beside lane {issuer}")),
            _ => {
                warp.bulk_lane = Some(lane);
                Ok(())
            }
        }
    }

    fn tma_store(
        &mut self,
        place: (usize, usize, usize),
        (map, coords, src): (u32, &[Operand<u32>], &Addr<u32>),
    ) -> Step<()> {
        let (c, w, lane) = place;
        self.bulk_issuer(place)?;
        let map = self.known(self.ctas[c].warps[w].regs.get(map, lane), "a tensor map")?;
        let index = (map ^ PARAM_BASE) >> PARAM_SHIFT;
        let (shape, target) = match self.launch.params.get(index as usize) {
            Some((_, ParamValue::TensorMap(shape, target))) => (*shape, *target),
            _ => return Err("the tensor map is not a tensor-map parameter".into()),
        };
        let mut at_coords = Vec::with_capacity(coords.len());
        for coord in coords {
            at_coords.push(i64::from(self.known_operand(place, coord, "a tile coordinate")? as u32 as i32));
        }
        match target {
            TensorMapTarget::ReadOnlyInput => {
                return Err(format!("TMA store writes read-only input tensor map parameter {index}"));
            }
            TensorMapTarget::Output(geom) => {
                if !shape.is_output || !shape.writable || !self.launch.buffers[geom.buffer].writable {
                    return Err(format!("TMA store writes read-only buffer {}", geom.buffer));
                }
                if at_coords.len() != geom.rank || at_coords.len() != usize::from(shape.rank) {
                    return Err(format!(
                        "TMA store coordinate rank {} != tensor map rank {}",
                        at_coords.len(),
                        geom.rank
                    ));
                }
            }
            TensorMapTarget::Numerical => {}
        }
        let at = self.shared_addr(place, src)?;
        self.check_aligned(at, 128)?;
        let ticket = match self.ctas[c].warps[w].bulk_open {
            Some(ticket) => ticket,
            None => self.open_ticket(None),
        };
        self.ctas[c].warps[w].bulk_open = Some(ticket);
        let by = self.agent(c, w, lane, Proxy::Async);
        let access = self.ticket_access(ticket, Proxy::Async).by_lane(lane);
        for &(off, bytes) in &shape.pieces(at) {
            self.shared_read(c, by, off, bytes, access)?;
        }
        if let TensorMapTarget::Output(geom) = target {
            if self.followers.on != 0 {
                self.followers.keep(0);
            }
            geom.visit_spans(&at_coords, |span| {
                self.mark_span(geom.buffer, span.start as usize..span.end as usize);
            })?;
        }
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.tensor_copy(index as usize, &at_coords, shape.bytes().into(), 1, Global::Store)?;
        }
        Ok(())
    }

    /// `cp.reduce.async.bulk.tensor ... .add`: the box at `src`, read through the async proxy as a load of it lands, added
    /// into the tensor of `map` at `coords`, in the open bulk group of the warp's one issuing lane, which finishes reading
    /// once that lane waits for it (`cp.async.bulk.wait_group.read`). The tensor map drops what lies past the tensor.
    fn tma_reduce(&mut self, place: (usize, usize, usize), (map, coords, src): (u32, &[Operand<u32>], &Addr<u32>)) -> Step<()> {
        let (c, w, lane) = place;
        self.bulk_issuer(place)?;
        let map = self.known(self.ctas[c].warps[w].regs.get(map, lane), "a tensor map")?;
        let index = (map ^ PARAM_BASE) >> PARAM_SHIFT;
        let shape = match self.launch.params.get(index as usize) {
            Some((_, ParamValue::TensorMap(shape, _))) => *shape,
            _ => return Err("the tensor map is not a tensor-map parameter".into()),
        };
        if !shape.is_output || !shape.writable {
            return Err("TMA reduction requires a writable output tensor map".into());
        }
        if !shape.initialized {
            return Err("TMA reduction requires an initialized output tensor map".into());
        }
        if shape.data_type != TmaDataType::Float32 {
            return Err(format!(
                "FP32 TMA reduction requires a Float32 tensor map, got {:?}",
                shape.data_type
            ));
        }
        if coords.len() != usize::from(shape.rank) {
            return Err(format!(
                "TMA reduction has {} coordinates for a rank-{} tensor map",
                coords.len(),
                shape.rank
            ));
        }
        let mut at_coords = Vec::with_capacity(coords.len());
        for coord in coords {
            at_coords.push(i64::from(self.known_operand(place, coord, "a tile coordinate")? as u32 as i32));
        }
        if let Some(tally) = self.tally.as_deref_mut() {
            // `NV.Bounds.Ptx` counts TMA `.red` as write-only, matching `NV.Async.storeCopy`.
            tally.tensor_copy(index as usize, &at_coords, shape.bytes().into(), 1, Global::Store)?;
        }
        let at = self.shared_addr(place, src)?;
        self.check_aligned(at, 128)?;
        let ticket = match self.ctas[c].warps[w].bulk_open {
            Some(ticket) => ticket,
            None => self.open_ticket(None),
        };
        self.ctas[c].warps[w].bulk_open = Some(ticket);
        // The reads are the issuing lane's: they finish for it where it waits, and for others as they hear of that.
        let access = self.ticket_access(ticket, Proxy::Async).by_lane(lane);
        let by = self.agent(c, w, lane, Proxy::Async);
        for (at, bytes) in shape.pieces(at) {
            self.shared_read(c, by, at, bytes, access)?;
        }
        Ok(())
    }

    /// The CTAs of the cluster an asynchronous operation of the thread at `place` names: those of the mask `peers`,
    /// else its own.
    fn cta_mask(&self, place: (usize, usize, usize), peers: Option<&Operand<u32>>) -> Step<u64> {
        let mask = match peers {
            Some(mask) => self.known_operand(place, mask, "a CTA mask")?,
            None => 1 << place.0,
        };
        if mask == 0 || mask >> self.ctas.len() != 0 {
            return Err(format!("CTA mask {mask:#x} names CTAs outside the cluster of {}", self.ctas.len()));
        }
        Ok(mask)
    }

    /// CTAs taking part in a `tcgen05` `cta_group::{1,2}` operation issued by CTA `c`: CTA `c` alone
    /// for group 1, or the aligned CTA pair `(c & !1)..(c & !1) + 2` in any even-sized cluster for group 2.
    pub(super) fn product_ctas(&self, c: usize, group: u32) -> Step<Range<usize>> {
        match group {
            1 => Ok(c..c + 1),
            2 if self.ctas.len().is_multiple_of(2) => {
                let pair = c & !1;
                Ok(pair..pair + 2)
            }
            _ => Err("cta_group::2 needs an even cluster of CTAs".into()),
        }
    }

    /// `tcgen05.mma`: B out of the shared memory of every CTA in the group, A out of it too or out of their tensor
    /// memory, the product into their tensor memory.
    fn tensor_product(
        &mut self,
        place: (usize, usize, usize),
        inst: &PtxInst<u32>,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let PtxInst::Tcgen05Mma { group, kind, dst, a, b, idesc, scales, accumulate, .. } = inst else {
            return Err("is not a tensor product".into());
        };
        let ctas = self.product_ctas(c, *group)?;
        let regs = &self.ctas[c].warps[w].regs;
        let idesc = self.known(regs.get(*idesc, lane), "an instruction descriptor")?;
        let a = match a {
            Tcgen05A::Desc(desc) => Ok(self.known(regs.get(*desc, lane), "a matrix descriptor")?),
            Tcgen05A::Tmem(at) => Err(at),
        };
        let b = self.known(regs.get(*b, lane), "a matrix descriptor")?;
        let Product { rows: m, columns: n, k, bits, by_row } = Product::of(*kind, idesc)?;
        let check_tc_desc = |desc: u64, is_k_major: bool| -> Step<Matrix> {
            let mode3 = (desc >> 61) & 0x7;
            if matches!(mode3, 3 | 5 | 7) {
                return Err(format!("tcgen05.mma: invalid 3-bit swizzling mode {mode3}"));
            }
            let mat = matrix(desc);
            if mat.atom32b && is_k_major {
                return Err("tcgen05.mma: K-major operand with B128_ATOM32B is unsupported".into());
            }
            if matches!(kind, Tcgen05Kind::Tf32) && !is_k_major && !mat.atom32b {
                return Err(
                    "tcgen05.mma.kind::tf32 MN-major operand requires B128_ATOM32B swizzling (PTX ISA §9.7.18.10.1)"
                        .into(),
                );
            }
            Ok(mat)
        };
        let (access, queue) = self.product_access(c, w);
        let by = Agent { queue: Some(queue), ..self.agent(c, w, lane, Proxy::Tensor) };
        let mut spans = match a {
            Ok(desc) => matrix_spans(check_tc_desc(desc, by_row[0])?, (m / group, k), bits, by_row[0]),
            Err(_) => Vec::new(),
        };
        spans.extend(matrix_spans(check_tc_desc(b, by_row[1])?, (n / group, k), bits, by_row[1]));
        // A in tensor memory holds the 32 bytes of K a product consumes in 8 columns of D's lanes.
        let a_tmem = match a {
            Err(at) => Some(self.shared_addr(place, at)?),
            Ok(_) => None,
        };
        if *group == 2 && m == 128 && a_tmem.is_some() {
            return Err("tcgen05.mma.cta_group::2 M=128 requires A in shared memory".into());
        }
        let accumulates = self.operand(place, accumulate);
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.products(bits, k, u64::from(m) * u64::from(n) * u64::from(k));
            let read: u64 = spans.iter().map(|(_, bytes)| u64::from(*bytes)).sum();
            tally.record_shared(SharedRequest::TensorOperands { span_bytes: read, ctas: ctas.len() as u32 });
        }
        let to = self.shared_addr(place, dst)?;
        let mut causes = Vec::new();
        for cta in ctas {
            for &(at, bytes) in &spans {
                self.shared_causes(&mut causes, cta, &[(at, bytes)], false)?;
                self.shared_read(cta, by, at, bytes, access)?;
            }
            if let Some(at) = a_tmem {
                if semantics::tmem_lane(at) != semantics::tmem_lane(to) {
                    return Err("tensor-memory A and D must start at the same lane".into());
                }
                let cells = self.product_cells(cta, at, 8, m == 64)?;
                self.tmem_causes(&mut causes, cta, &cells, false, queue);
                self.tmem_operand(cta, by, &cells, access)?;
            }
            if let Some(at) = scales {
                let [a, b] = [self.shared_addr(place, &at[0])?, self.shared_addr(place, &at[1])?];
                // The columns of the rows of A and of the columns of B that the product reads their scales from.
                // K=96 reads 6 scale bytes spanning two consecutive scale quartets (`+4` cols for A,
                // `+4 * ceil(N/128)` cols for B).
                let extra_a = if k == 96 { 4 } else { 0 };
                let extra_b = if k == 96 { 4 * n.div_ceil(128) } else { 0 };
                let last = [
                    (semantics::row_scale(a, m / group - 1).1 + extra_a),
                    (semantics::column_scale(b, 0, n - 1).1 + extra_b),
                ];
                for (at, last_col) in [a, b].into_iter().zip(last) {
                    let cells = self.product_cells(cta, at, last_col + 1 - semantics::tmem_column(at), false)?;
                    self.tmem_causes(&mut causes, cta, &cells, false, queue);
                    self.tmem_operand(cta, by, &cells, access)?;
                }
            }
            // Layout B (`cta_group::2`, `M=128`) folds columns `0..N/2` into lanes `0..63` and
            // `N/2..N` into lanes `64..127`, occupying `N / 2` TMEM columns per CTA (`NV/Async/Tcgen05.lean`).
            let dst_cols = if *group == 2 && m == 128 { n / 2 } else { n };
            let cells = self.product_cells(cta, to, dst_cols, m == 64)?;
            let restarts = accumulates == Val::known(0);
            self.tmem_causes(&mut causes, cta, &cells, restarts, queue);
            if restarts {
                self.tmem_restart(cta, by, &cells);
            } else {
                self.tmem_operand(cta, by, &cells, access)?;
            }
            self.tmem_write(cta, by, &cells, access)?;
        }
        self.note_product(place, &causes)
    }

    /// `tcgen05.cp` of one 32x128b block of scales: deduplicates 16-byte shared-memory chunks
    /// through the decoded matrix descriptor (`NV.Async.Tcgen05.Cp.op` + `NV.Async.Wgmma.chunks`).
    fn copy_scales(
        &mut self,
        place: (usize, usize, usize),
        group: u32,
        dst: &Addr<u32>,
        src: u32,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let desc = self.known(self.ctas[c].warps[w].regs.get(src, lane), "a matrix descriptor")?;
        let (access, queue) = self.product_access(c, w);
        let by = Agent { queue: Some(queue), ..self.agent(c, w, lane, Proxy::Tensor) };
        let d = decode_smem_matrix_desc(desc);
        let span = d.swizzle.span();
        let shift = 128u32 * ((8 - u32::from(d.base_offset % 8)) % 8);
        let mut seen = BTreeSet::new();
        let mut chunks: Vec<(u32, u32)> = Vec::with_capacity(32);
        for r in 0..32u32 {
            let off = if span == 0 {
                (r % 8) * 16 + (r / 8) * d.sbo
            } else {
                (r % 8) * span + (r / 8) * d.sbo
            };
            let addr = d.swizzle.apply(d.start.wrapping_add(off).wrapping_add(shift)).wrapping_sub(shift);
            let chunk = addr & !15;
            if seen.insert(chunk) {
                chunks.push((chunk, 16));
            }
        }
        let bytes_per_cta = (chunks.len() as u64) * 16;
        let to = self.shared_addr(place, dst)?;
        let ctas = self.product_ctas(c, group)?;
        if let Some(tally) = self.tally.as_deref_mut() {
            tally.record_shared(SharedRequest::Tcgen05ScaleCopy {
                bytes_per_cta,
                ctas: ctas.len() as u32,
            });
        }
        let mut causes = Vec::new();
        for cta in ctas {
            self.shared_causes(&mut causes, cta, &chunks, false)?;
            for &(at, bytes) in &chunks {
                self.shared_read(cta, by, at, bytes, access)?;
            }
            let cells = self.product_cells(cta, to, 4, false)?;
            self.tmem_causes(&mut causes, cta, &cells, true, queue);
            self.tmem_write(cta, by, &cells, access)?;
        }
        self.note_product(place, &causes)
    }

    /// `tcgen05.commit`: each named barrier's current phase now proves all products done that "the executing thread" has
    /// issued so far (PTX ISA, tcgen05.commit). They came after what the thread had observed by then, so that is proved
    /// too, but not what it did or observed besides: the arrival is that of the products, not of the thread.
    fn commit_products(
        &mut self,
        place: (usize, usize, usize),
        group: u32,
        bar: &Addr<u32>,
        peers: Option<&Operand<u32>>,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let at = self.shared_addr(place, bar)?;
        let peers = self.cta_mask(place, peers)?;
        let by = self.agent(c, w, lane, Proxy::Async);
        let mut shows = match &self.ctas[c].warps[w].tracked {
            Some((issuer, _)) if *issuer != lane => {
                return Err(format!("lane {lane} commits, which proves nothing of the products that lane {issuer} issued"));
            }
            Some((_, before)) => before.clone(),
            None => Clock::default(),
        };
        shows.tmem.clear();
        let mut before = self.before_now((c, w), 1 << lane);
        before.hear(&self.word_of_operation((c, w), 1 << lane));
        shows.acquire(&before);
        self.release(c, w, 1 << lane);
        let comp = self.product_comp(c, w);
        let warp = &mut self.ctas[c].warps[w];
        if let Some(products) = warp.products.take() {
            warp.commits += 1;
            let mut needed = warp.product_needs.clone();
            join(&mut needed, &warp.informed);
            if let Some(completion) = self.queues.beyond(&products.known, &needed).next() {
                let because = self.issued.get(&completion).map_or(products.pc, |(pc, _)| *pc);
                let pipelines = &mut self.coverage.pipelines;
                pipelines.note_break(OverlapRule::NeededWaits, products.pc, because);
            }
            // Record the full genuine dependency closure of all products in this committed batch
            // (later ops in a multi-stage batch such as SM103a K=96 may wait on subsequent stages).
            self.issued.insert((comp, warp.commits), (products.pc, needed));
        }
        raise(&mut shows.sync, comp, self.ctas[c].warps[w].commits);
        for cta in (0..self.ctas.len()).filter(|cta| peers >> cta & 1 == 1) {
            let index = self.visible_barrier(cta, by, at)?;
            if group == 2 || cta != c {
                self.barriers[index].arriving_cluster = true;
            }
            self.arrive(index, &Arrival { count: 1, tx: 0, shows: &shows })?;
        }
        Ok(())
    }
}

fn special_value(launch: &Launch, (c, id): (usize, [u32; 3]), tid: u32, reg: SpecialReg) -> u64 {
    let along = |v: [u32; 3], axis: Axis| u64::from(v[axis.index()]);
    let [bx, by, _] = launch.block;
    match reg {
        SpecialReg::Tid(axis) => along([tid % bx, tid / bx % by, tid / (bx * by)], axis),
        SpecialReg::Ntid(axis) => along(launch.block, axis),
        SpecialReg::Ctaid(axis) => along(id, axis),
        SpecialReg::Nctaid(axis) => along(launch.grid, axis),
        SpecialReg::LaneId => u64::from(tid) % LANES as u64,
        SpecialReg::ClusterCtaRank => c as u64,
    }
}

/// Whether a load of `ty` brings in tensor data, never integers that steer a kernel.
const fn is_tensor(ty: PtxType) -> bool {
    matches!(ty, PtxType::F16 | PtxType::Bf16 | PtxType::F32 | PtxType::F64)
}

/// Values of `bits` bits each side by side, the first lowest.
fn packed(parts: impl Iterator<Item = Val>, bits: u32) -> Val {
    let mut out = Val::known(0);
    for (i, part) in parts.enumerate() {
        out.bits |= (part.bits & ((1u64 << bits) - 1)) << (bits * i as u32);
        out.by = out.by.max(part.by);
        let bytes = bits / 8;
        out.payload.insert(i as u32 * bytes, part.payload, 0, bytes);
    }
    if out.is_known() { out } else { Val { bits: ANYTHING, ..out } }
}

/// Word `word` of a store of `vals`, `bytes` each, at shared byte `at`, in its place in the word.
fn store_word(vals: &[Val], bytes: u32, at: u32, word: usize) -> Val {
    let shifted = |val: Val, by: u32| {
        if val.is_known() { return Val::known(val.bits << by & 0xffff_ffff); }
        let mut payload = Payload::EMPTY;
        payload.insert(by / 8, val.payload, 0, 4 - by / 8);
        Val { payload, ..val }
    };
    match bytes {
        4 => vals[word],
        8 | 16 => {
            let words = bytes as usize / 4;
            let val = vals[word / words];
            match (val.is_known(), word % words) {
                (true, at @ (0 | 1)) => Val::known(val.bits >> (32 * at) & 0xffff_ffff),
                (true, _) => Val::known(0),
                (false, at) => {
                    let payload = val.payload.bytes((at % 2) as u32 * 4, 4);
                    Val { bits: ANYTHING, payload, ..val }
                }
            }
        }
        _ => {
            let per_word = 4 / bytes as usize;
            let parts = vals.iter().skip(word * per_word).take(per_word).copied();
            shifted(packed(parts, 8 * bytes), 8 * (at % 4))
        }
    }
}

/// The `bytes`-wide value at shared byte `at`; 128-bit registers keep their low 64 bits, which hold
/// all a `clusterlaunchcontrol` response needs.
fn load_word(smem: &Shadow, at: u32, bytes: u32) -> Val {
    let low = smem.val(at as usize / 4);
    match bytes {
        4 => low,
        1 | 2 => {
            let mask = (1u64 << (8 * bytes)) - 1;
            if low.is_known() {
                Val::known(low.bits >> (8 * (at % 4)) & mask)
            } else {
                Val { payload: low.payload.bytes(at % 4, bytes), ..Val::within(0, mask, low.by) }
            }
        }
        _ => packed([low, smem.val(at as usize / 4 + 1)].into_iter(), 32),
    }
}

/// Whatever a `bytes`-wide load at `pc` finds.
fn loaded(pc: usize, bytes: u32) -> Val {
    match bytes {
        1 | 2 => Val::within(0, (1 << (8 * bytes)) - 1, pc as u32 + 1),
        _ => Val::unknown(pc),
    }
}

/// `old` with the bytes `touched` names taken from `new`.
fn merged(old: Val, new: Val, touched: u8) -> Val {
    let by = old.by.max(new.by);
    if by != 0 {
        return Val { bits: ANYTHING, by, payload: old.payload.replace(new.payload, touched) };
    }
    let mask = (0..4).filter(|b| touched >> b & 1 == 1).fold(0u64, |m, b| m | 0xff << (8 * b));
    Val::known(old.bits & !mask | new.bits & mask)
}

/// The `bytes` bytes from `at` on as some of one word, then whole words, then some of another: each where it starts, and
/// how many bytes it has.
fn pieces(at: u32, bytes: u32) -> impl Iterator<Item = (u32, u32)> {
    let end = at.saturating_add(bytes);
    let first = at.next_multiple_of(4).min(end);
    let last = (end / 4 * 4).max(first);
    let ends = [(at, first), (first, last), (last, end)];
    ends.into_iter().filter(|(from, to)| from < to).map(|(from, to)| (from, to - from))
}

/// The bytes of each word that `bytes` bytes from `at` cover.
fn bytes_in(at: u32, bytes: u32) -> u8 {
    if bytes < 4 { ((1u8 << bytes) - 1) << (at % 4) } else { WHOLE }
}

const fn elem_bits(elem: Elem) -> u32 {
    match elem {
        Elem::Tf32 => 32,
        Elem::Bf16 | Elem::F16 => 16,
        Elem::E4m3 | Elem::E5m2 => 8,
        Elem::E2m1 => 4,
    }
}

/// What the instruction descriptor of a `tcgen05.mma` says of a product.
struct Product {
    /// Of all CTAs that take part.
    rows: u32,
    columns: u32,
    k: u32,
    bits: u32,
    /// Whether elements of A and of B that lie next to each other are of one row, and not of one `k`.
    by_row: [bool; 2],
}

impl Product {
    /// As nvgpu-lean's `IDesc.decode` and `IDesc.decodeScaled` read it ([`decode_tcgen05_idesc`]), where it has rows and
    /// columns at all.
    fn of(kind: Tcgen05Kind, idesc: u64) -> Step<Self> {
        let (k, bits, scaled) = match kind {
            Tcgen05Kind::Tf32 => (8, 32, false),
            Tcgen05Kind::F16 => (16, 16, false),
            Tcgen05Kind::F8f6f4 => (32, 8, false),
            Tcgen05Kind::Mxf8f6f4 => (32, 8, true),
            Tcgen05Kind::Mxf4 | Tcgen05Kind::Mxf4Nvf4 => (64, 4, true),
            Tcgen05Kind::Mxf4Nvf4Block16 => (if (idesc >> 31) & 1 != 0 { 96 } else { 64 }, 4, true),
        };
        let shape = decode_tcgen05_idesc(idesc as u32, scaled);
        if shape.m == 0 || shape.n == 0 {
            return Err(format!("an instruction descriptor of {} rows and {} columns", shape.m, shape.n));
        }
        Ok(Self { rows: shape.m, columns: shape.n, k, bits, by_row: [!shape.a_mn_major, !shape.b_mn_major] })
    }
}

/// What a matrix descriptor says, as nvgpu-lean reads it ([`decode_smem_matrix_desc`] + `Tcgen05.sdesc`).
fn matrix(desc: u64) -> Matrix {
    let of = decode_smem_matrix_desc(desc);
    let atom32b = ((desc >> 61) & 0x7) == 1;
    let swizzle = if atom32b {
        Swizzle::B128
    } else {
        match of.swizzle {
            SwizzleMode::None => Swizzle::None,
            SwizzleMode::B32 => Swizzle::B32,
            SwizzleMode::B64 => Swizzle::B64,
            SwizzleMode::B128 => Swizzle::B128,
        }
    };
    Matrix {
        start: of.start,
        leading: of.lbo,
        stride: of.sbo,
        first_line: of.base_offset.into(),
        swizzle,
        abs_lbo: (desc >> 52) & 1 != 0,
        atom32b,
    }
}

/// The shared-memory `(start, bytes)` spans that the `rows` rows of an operand cover, `k` elements of `bits` bits each.
/// Swizzling permutes bytes only inside 8 rows of one atom (or 4 K-lines for MN-major `B128_ATOM32B`),
/// so each span is a whole number of those.
fn matrix_spans(of: Matrix, (rows, k): (u32, u32), bits: u32, by_row: bool) -> Vec<(u32, u32)> {
    let width = of.swizzle.span().max(16);
    if of.abs_lbo && by_row {
        let start_in_panel = of.start % width;
        let panel0 = of.start - start_in_panel;
        let line_bytes = k * bits / 8;
        let mut spans = Vec::new();
        let mut push_panel = |base: u32| {
            for block in 0..rows.div_ceil(8) {
                let at = base + block * of.stride;
                match spans.last_mut() {
                    Some((from, bytes)) if *from + *bytes == at => *bytes += 8 * width,
                    _ => spans.push((at, 8 * width)),
                }
            }
        };
        push_panel(panel0);
        if start_in_panel + line_bytes > width {
            push_panel(of.leading);
        }
        return spans;
    }
    // From an atom of a row to the next, and from 8 rows (or 4 K-lines for `B128_ATOM32B`) to the next:
    // the leading offset is the step along K without a swizzle, and along the rows with one.
    let is_plain = of.swizzle == Swizzle::None;
    let block_lines = if !by_row && of.atom32b { 4 } else { 8 };
    let (along, down) = if !by_row && is_plain { (of.stride, of.leading) } else { (of.leading, of.stride) };
    let (lines, line_bytes) = if by_row { (rows, k * bits / 8) } else { (k, rows * bits / 8) };
    let start = of.start / width * width;
    let mut spans = Vec::new();
    for column in 0..line_bytes.div_ceil(width) {
        for block in 0..lines.div_ceil(block_lines) {
            let at = start + column * along + block * down;
            match spans.last_mut() {
                Some((from, bytes)) if *from + *bytes == at => *bytes += block_lines * width,
                _ => spans.push((at, block_lines * width)),
            }
        }
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steering_loads_at_wide_offsets_observe_the_operand_stride() {
        let count = (1u64 << 32) + 3;
        let indices = Words { count, pattern: Pattern::Index };
        let last_pair = (count - 2) * 4;
        assert_eq!(indices.load(4, last_pair, 8), Some(2 << 32 | 1));
        assert_eq!(indices.load(4, last_pair + 4, 8), None);
        let groups = Words { count, pattern: Pattern::Split { end: count * 3 } };
        assert_eq!(groups.load(8, (count - 1) * 8, 8), Some(9));
        assert_eq!(groups.load(8, (count - 1) * 8 + 4, 4), Some(0));
    }

    /// Every byte that a tensor core reads of an operand is one the audit asks about, and no more than 8 rows' worth of an
    /// atom besides.
    #[test]
    fn spans_cover_the_elements_of_an_operand() {
        for (mode, span) in [(0u64, 16u32), (6, 32), (4, 64), (2, 128)] {
            for (bits, k, by_row) in [(16u32, 16u32, true), (16, 16, false), (8, 32, true), (32, 8, false)] {
                let line = if by_row { k * bits / 8 } else { 64 * bits / 8 };
                let lines = if by_row { 64 } else { k };
                let atoms = line.div_ceil(span);
                // Atoms next to each other, 8 lines of one after 8 of the other.
                let (along, down) = (8 * span, 8 * span * atoms);
                let (leading, stride) = if mode == 0 && !by_row { (down, along) } else { (along, down) };
                let of = |bytes: u32| u64::from(bytes / 16);
                let desc = of(4096) | of(leading) << 16 | of(stride) << 32 | mode << 61;
                let of = matrix(desc);
                let spans = matrix_spans(of, (64, k), bits, by_row);
                assert_eq!(spans.iter().map(|(_, bytes)| bytes).sum::<u32>(), lines.div_ceil(8) * 8 * atoms * span);
                for (row, k) in (0..64).flat_map(|row| (0..k).map(move |k| (row, k))) {
                    let at = semantics::operand_address(of, bits / 8, by_row, row, k);
                    let is_in = |(from, bytes): &(u32, u32)| (*from..from + bytes).contains(&at);
                    assert!(spans.iter().any(is_in), "{mode} {bits} {by_row} {row} {k}: {at} in {spans:?}");
                }
            }
        }
        // So it is of a box that a tensor map copies, exactly: rows narrower than a line of the swizzle leave the rest
        // of the line as it was, and still count as their own bytes.
        for swizzle in [Swizzle::None, Swizzle::B32, Swizzle::B64, Swizzle::B128] {
            for (rows, row_bytes) in [(2, 64), (8, 16), (3, 128), (5, 256)] {
                let shape = BoxShape {
                    rows,
                    row_bytes,
                    swizzle,
                    rank: 2,
                    data_type: TmaDataType::BFloat16,
                    is_output: false,
                    writable: false,
                    initialized: true,
                };
                let pieces = shape.pieces(1024);
                let mut written: Vec<u32> = (0..rows)
                    .flat_map(|row| (0..row_bytes).map(move |byte| semantics::box_address(swizzle, 1024, row, row_bytes, byte)))
                    .collect();
                written.sort_unstable();
                let marked: Vec<u32> = pieces.iter().flat_map(|(at, bytes)| *at..at + bytes).collect();
                assert_eq!((marked, shape.bytes()), (written, rows * row_bytes), "{swizzle:?} {rows} x {row_bytes}");
            }
        }
        let narrow = BoxShape {
            rows: 2,
            row_bytes: 64,
            swizzle: Swizzle::B128,
            rank: 2,
            data_type: TmaDataType::BFloat16,
            is_output: false,
            writable: false,
            initialized: true,
        };
        assert_eq!(narrow.pieces(0), [(0, 64), (128, 64)]);
    }

    /// Lanes that copied together but committed apart wait each for their own.
    #[test]
    fn a_copy_is_waited_for_where_its_lane_committed_it() {
        let wait = |comp, time| Event { comp, time, epoch: 1, lane: 0, proxy: Proxy::Generic, pc: 0, queue: None };
        let ticket = Ticket {
            queue: None,
            done: vec![(0b01, wait(3, 8)), (0b10, wait(3, 9)), (0b11, wait(5, 2))],
            copied: vec![(0b01, (40, 1)), (0b10, (40, 2))],
            ..Ticket::default()
        };
        assert_eq!(ticket.shown(0b01, 3), [((40, 1), false), ((5, 2), true)]);
        assert_eq!(ticket.shown(0b10, 3), [((40, 2), false), ((5, 2), true)]);
        // Another warp learns what whoever waited knew.
        assert_eq!(ticket.shown(0b01, 4), [((3, 8), true), ((5, 2), true)]);
        assert_eq!(ticket.shown(0b11, 3), [((40, 1), false), ((40, 2), false), ((5, 2), true)]);
    }

    /// 1D `cp.async.bulk.shared::cluster` accepts ordinary untagged local shared offsets (resolving
    /// to the issuing CTA) and rejects cross-CTA `dst != bar` (PTX ISA §9.7.8.24.5).
    #[test]
    fn bulk_load_cluster_accepts_local_untagged_and_rejects_cross_cta_mismatch() {
        use crate::codegen::machine::launch::{ParamVal, parse_ptx_kernel_body, try_run_ptx_stmts};
        let local_ptx = r#"
.version 8.7
.target sm_100a
.address_size 64
.visible .entry bulk_local(.param .u64 p_src, .param .u64 p_dst)
.reqnctapercluster 2, 1, 1
{
    .extern .shared .align 128 .b8 smem[];
    .reg .u64 %rd_src, %rd_dst, %rd_smem, %rd_off;
    .reg .u32 %r_tid, %r_rank, %r_smem, %r_bar, %r_v0, %r_v1, %r_v2, %r_v3;
    .reg .pred %p0, %p_wait;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_rank, %cluster_ctarank;
    ld.param.u64 %rd_src, [p_src];
    cvta.to.global.u64 %rd_src, %rd_src;
    ld.param.u64 %rd_dst, [p_dst];
    cvta.to.global.u64 %rd_dst, %rd_dst;
    mul.wide.u32 %rd_off, %r_rank, 16;
    add.u64 %rd_dst, %rd_dst, %rd_off;
    mov.u64 %rd_smem, smem;
    cvt.u32.u64 %r_smem, %rd_smem;
    add.u32 %r_bar, %r_smem, 64;
    setp.eq.u32 %p0, %r_tid, 0;
    @%p0 mbarrier.init.shared::cta.b64 [%r_bar], 1;
    fence.proxy.async.shared::cta;
    fence.mbarrier_init.release.cluster;
    bar.sync 0;
    @!%p0 bra L_LOCAL_SKIP;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], 16;
    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r_smem], [%rd_src], 16, [%r_bar];
L_LOCAL_SKIP:
L_WAIT:
    mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], 0;
    @!%p_wait bra L_WAIT;
    @%p0 ld.shared.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%r_smem];
    @%p0 st.global.v4.b32 [%rd_dst], {%r_v0, %r_v1, %r_v2, %r_v3};
    ret;
}
"#;
        let src_bytes: Vec<u8> = (1u8..=16u8).collect();
        let parsed = parse_ptx_kernel_body(local_ptx).unwrap();
        let res = try_run_ptx_stmts(
            &parsed.stmts,
            parsed.shared,
            [2, 1, 1],
            parsed.cluster,
            32,
            128,
            &[("p_src", ParamVal::Buf(0)), ("p_dst", ParamVal::Buf(1))],
            vec![src_bytes.clone(), vec![0u8; 32]],
        )
        .expect("local untagged .shared::cluster bulk load must succeed");
        assert_eq!(&res.buffers[1][..16], src_bytes.as_slice());
        assert_eq!(&res.buffers[1][16..32], src_bytes.as_slice());

        let cross_ptx = r#"
.version 8.7
.target sm_100a
.address_size 64
.visible .entry bulk_cross(.param .u64 p_src)
.reqnctapercluster 2, 1, 1
{
    .extern .shared .align 128 .b8 smem[];
    .reg .u64 %rd_src, %rd_smem;
    .reg .u32 %r_tid, %r_smem, %r_bar, %r_peer_bar, %r_rank, %r_peer;
    .reg .pred %p0;
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_rank, %cluster_ctarank;
    xor.b32 %r_peer, %r_rank, 1;
    ld.param.u64 %rd_src, [p_src];
    cvta.to.global.u64 %rd_src, %rd_src;
    mov.u64 %rd_smem, smem;
    cvt.u32.u64 %r_smem, %rd_smem;
    add.u32 %r_bar, %r_smem, 64;
    setp.eq.u32 %p0, %r_tid, 0;
    @%p0 mbarrier.init.shared::cta.b64 [%r_bar], 1;
    fence.proxy.async.shared::cta;
    fence.mbarrier_init.release.cluster;
    barrier.cluster.arrive.release.aligned;
    barrier.cluster.wait.acquire.aligned;
    mapa.shared::cluster.u32 %r_peer_bar, %r_bar, %r_peer;
    @!%p0 bra L_CROSS_SKIP;
    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r_smem], [%rd_src], 16, [%r_peer_bar];
L_CROSS_SKIP:
    ret;
}
"#;
        let parsed_cross = parse_ptx_kernel_body(cross_ptx).unwrap();
        let Err(err) = try_run_ptx_stmts(
            &parsed_cross.stmts,
            parsed_cross.shared,
            [2, 1, 1],
            parsed_cross.cluster,
            32,
            128,
            &[("p_src", ParamVal::Buf(0))],
            vec![src_bytes],
        ) else {
            panic!("cross-CTA dst != bar on 1D cp.async.bulk must be rejected");
        };
        assert!(err.contains("9.7.8.24.5"), "unexpected error: {err}");
    }

    /// An `.aligned` barrier is one instruction that every thread of the block runs, a count or not: two of a block's
    /// four warps meeting at `bar.sync 1, 64`, or its threads meeting at two `bar.sync 1`, is refused, where the same
    /// with `barrier.sync` runs.
    #[test]
    fn an_aligned_barrier_is_one_instruction_of_the_whole_block() {
        const SPLIT: [&str; 2] = ["mov.u32 %r_tid, %tid.x;", "setp.lt.u32 %p_low, %r_tid, 64;"];
        fn run(lines: &[&str]) -> Result<(), String> {
            let body = crate::codegen::inst::parse_ptx_body(lines).unwrap();
            let shape = numbers::Shape { grid: [1, 1, 1], block: [128, 1, 1], cluster: [1, 1, 1], shared_bytes: 0, turns: 0 };
            numbers::run(&body, None, shape, &[], Vec::new()).map(|_| ())
        }
        // The low two warps run `bar`; the others go past it.
        let some = |bar: &'static str| {
            let mut lines = SPLIT.to_vec();
            lines.extend(["@!%p_low bra L_DONE;", bar, "L_DONE:", "ret;"]);
            lines
        };
        // The low two warps run one `bar`, the others another.
        let apart = |bar: &'static str| {
            let mut lines = SPLIT.to_vec();
            lines.extend(["@%p_low bra L_LOW;", bar, "bra L_DONE;", "L_LOW:", bar, "L_DONE:", "ret;"]);
            lines
        };
        run(&["bar.sync 0;", "bar.sync 1, 128;", "ret;"]).unwrap();
        run(&some("barrier.sync 1, 64;")).unwrap();
        assert!(run(&some("bar.sync 1, 64;")).is_err(), "two of four warps met at an aligned bar.sync");
        run(&apart("barrier.sync 1;")).unwrap();
        assert!(run(&apart("bar.sync 1;")).is_err(), "the block met at two aligned bar.sync");
    }
}
