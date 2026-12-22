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
//! Granularity: a release covers everything its warp did before it, not only the releasing lane.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::{Index, IndexMut};

use crate::codegen::inst::{
    Access, Addr, Axis, Elem, Guard, Operand, PtxInst, PtxStmt, Reg, ScalarOp, Scope, ShflMode,
    Space, SpecialReg, Tcgen05Kind, WgmmaA,
};
use crate::codegen::ir::PtxType;
use crate::codegen::pipeline::{
    Batch, Columns, Completion, Knowledge, LaneRun, Loop, OverlapRule, OwnWaits, Pipelines, Queues,
    ScalarStore, step_of,
};

const LANES: usize = 32;
const ALL_LANES: u32 = u32::MAX;
const GROUP_WARPS: usize = 4;
/// Tensor memory columns of one CTA, each split between the 4 warps of a warpgroup.
const TMEM_COLUMNS: u32 = 512;
/// `clusterlaunchcontrol.try_cancel` writes one 16-byte response.
const CLC_RESPONSE_BYTES: u32 = 16;
/// Steps after which one warp counts as looping forever: far above any audited launch, whose
/// extents are a few tiles, and only there so that a kernel that never exits is reported.
const RUNAWAY_STEPS: u64 = 1 << 24;

/// Buffers live at `(index + 1) << BUFFER_SHIFT`, so an address names its buffer.
const BUFFER_SHIFT: u32 = 40;
/// Parameter symbols live at `PARAM_BASE | index << PARAM_SHIFT`.
const PARAM_BASE: u64 = 1 << 62;
const PARAM_SHIFT: u32 = 12;

pub(crate) fn buffer_address(index: usize) -> u64 {
    (index as u64 + 1) << BUFFER_SHIFT
}

// ------------------------------------------------------------------------------------------------
// Values
// ------------------------------------------------------------------------------------------------

/// A register or memory value: its bits, or the statement that made it unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Val {
    /// The value; for an unknown one, the range its low 32 bits lie in (`high << 32 | low`), which
    /// bounds the addresses that data-dependent indexing can reach.
    bits: u64,
    /// 0 when known, else 1 + the statement the unknown came from.
    by: u32,
}

/// The range of an unknown 32-bit value nothing bounds.
const ANYTHING: u64 = (u32::MAX as u64) << 32;
/// `Val::by` of a value nothing ever wrote.
const NOTHING: u32 = u32::MAX;

impl Val {
    const NEVER_WRITTEN: Self = Self { bits: ANYTHING, by: NOTHING };

    const fn known(bits: u64) -> Self {
        Self { bits, by: 0 }
    }

    const fn unknown(pc: usize) -> Self {
        Self { bits: ANYTHING, by: pc as u32 + 1 }
    }

    /// An unknown value from the same source as `by`, within `low..=high`.
    const fn within(low: u64, high: u64, by: u32) -> Self {
        if high > u32::MAX as u64 {
            return Self { bits: ANYTHING, by };
        }
        Self { bits: high << 32 | low, by }
    }

    const fn is_known(self) -> bool {
        self.by == 0
    }

    /// The range of the low 32 bits.
    const fn bounds(self) -> (u64, u64) {
        let low = self.bits & 0xffff_ffff;
        if self.is_known() { (low, low) } else { (low, self.bits >> 32) }
    }
}

/// `op` on known operands; `None` where the result is only ever tensor data (narrow float
/// conversions and hardware approximations), which the audit keeps unknown.
fn eval_scalar(op: ScalarOp, s: [u64; 3]) -> Option<u64> {
    let [a, b, c] = s;
    let (a32, b32, c32) = (a as u32, b as u32, c as u32);
    let (fa, fb, fc) = (f32::from_bits(a32), f32::from_bits(b32), f32::from_bits(c32));
    let f = |v: f32| u64::from(v.to_bits());
    Some(match op {
        ScalarOp::AbsF32 => f(fa.abs()),
        ScalarOp::AddF32 => f(fa + fb),
        ScalarOp::AddU32 => a32.wrapping_add(b32).into(),
        ScalarOp::AddU64 => a.wrapping_add(b),
        ScalarOp::AndB32 => (a32 & b32).into(),
        ScalarOp::AndPred => a & b,
        ScalarOp::CvtF32U32 => f(a32 as f32),
        ScalarOp::CvtS32U32 | ScalarOp::CvtU32S32 | ScalarOp::CvtU32U64 => a32.into(),
        ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => a & 0xffff,
        ScalarOp::CvtU64U32 => a32.into(),
        ScalarOp::CvtaParamU64 | ScalarOp::CvtaGlobalU64 | ScalarOp::MovU64 => a,
        ScalarOp::DivF32 => f(fa / fb),
        ScalarOp::DivU32 => a32.checked_div(b32).unwrap_or(u32::MAX).into(),
        ScalarOp::FmaF32 => f(fa.mul_add(fb, fc)),
        ScalarOp::MadLoU32 => a32.wrapping_mul(b32).wrapping_add(c32).into(),
        ScalarOp::MaxF32 => f(fa.max(fb)),
        ScalarOp::MaxS32 => ((a32 as i32).max(b32 as i32) as u32).into(),
        ScalarOp::MaxU32 => a32.max(b32).into(),
        ScalarOp::MinF32 => f(fa.min(fb)),
        ScalarOp::MinS32 => ((a32 as i32).min(b32 as i32) as u32).into(),
        ScalarOp::MinU32 => a32.min(b32).into(),
        ScalarOp::MovB16 | ScalarOp::MovU16 => a & 0xffff,
        ScalarOp::MovB32 | ScalarOp::MovF32 | ScalarOp::MovS32 | ScalarOp::MovU32 => a32.into(),
        ScalarOp::MovPred => a & 1,
        ScalarOp::MulF32 | ScalarOp::MulRnF32 => f(fa * fb),
        ScalarOp::MulLoU32 => a32.wrapping_mul(b32).into(),
        ScalarOp::MulLoU64 => a.wrapping_mul(b),
        ScalarOp::MulWideU32 => u64::from(a32) * u64::from(b32),
        ScalarOp::NegF32 => f(-fa),
        ScalarOp::NotPred => a ^ 1,
        ScalarOp::OrB32 => (a32 | b32).into(),
        ScalarOp::OrB64 => a | b,
        ScalarOp::OrPred => a | b,
        ScalarOp::PopcB32 => a32.count_ones().into(),
        ScalarOp::RemU32 => a32.checked_rem(b32).unwrap_or(a32).into(),
        ScalarOp::SelpF32 | ScalarOp::SelpU32 => (if c != 0 { a32 } else { b32 }).into(),
        ScalarOp::SelpU16 => (if c != 0 { a } else { b }) & 0xffff,
        ScalarOp::SetpEqF32 => (fa == fb).into(),
        ScalarOp::SetpGeF32 => (fa >= fb).into(),
        ScalarOp::SetpGtF32 => (fa > fb).into(),
        ScalarOp::SetpLeF32 => (fa <= fb).into(),
        ScalarOp::SetpLtF32 => (fa < fb).into(),
        ScalarOp::SetpNeF32 => (fa != fb).into(),
        ScalarOp::SetpNanF32 => (fa.is_nan() || fb.is_nan()).into(),
        ScalarOp::SetpEqS32 | ScalarOp::SetpEqU32 => (a32 == b32).into(),
        ScalarOp::SetpGeS32 => (a32 as i32 >= b32 as i32).into(),
        ScalarOp::SetpLtS32 => ((a32 as i32) < b32 as i32).into(),
        ScalarOp::SetpGeU32 => (a32 >= b32).into(),
        ScalarOp::SetpGtU32 => (a32 > b32).into(),
        ScalarOp::SetpLeU32 => (a32 <= b32).into(),
        ScalarOp::SetpLtU32 => (a32 < b32).into(),
        ScalarOp::SetpNeU32 => (a32 != b32).into(),
        ScalarOp::SetpEqU64 => (a == b).into(),
        ScalarOp::ShlB32 => a32.checked_shl(b32).unwrap_or(0).into(),
        ScalarOp::ShlB64 => a.checked_shl(b32).unwrap_or(0),
        ScalarOp::ShrU32 => a32.checked_shr(b32).unwrap_or(0).into(),
        ScalarOp::ShrU64 => a.checked_shr(b32).unwrap_or(0),
        ScalarOp::SqrtF32 => f(fa.sqrt()),
        ScalarOp::SubF32 => f(fa - fb),
        ScalarOp::SubU32 => a32.wrapping_sub(b32).into(),
        ScalarOp::SubU64 => a.wrapping_sub(b),
        ScalarOp::XorB32 => (a32 ^ b32).into(),
        ScalarOp::CvtF32Bf16
        | ScalarOp::CvtF32F16
        | ScalarOp::CvtBf16F32
        | ScalarOp::CvtBf16x2F32
        | ScalarOp::CvtF16F32
        | ScalarOp::CvtF16x2E4m3x2
        | ScalarOp::CvtF16x2F32
        | ScalarOp::CvtE2m1x2F32
        | ScalarOp::CvtE4m3x2F32
        | ScalarOp::CvtE5m2x2F32
        | ScalarOp::DivApproxF32
        | ScalarOp::Ex2F32
        | ScalarOp::Ex2FtzF32
        | ScalarOp::Lg2F32
        | ScalarOp::Lg2FtzF32
        | ScalarOp::RcpF32
        | ScalarOp::RcpFtzF32
        | ScalarOp::RsqrtFtzF32
        | ScalarOp::TanhF32 => return None,
    })
}

/// `op` on values, some unknown: known where the known operands or the unknowns' ranges alone
/// decide the result, else as tight a range as they give.
fn eval_val(op: ScalarOp, s: [Val; 3], arity: usize, pc: usize) -> Val {
    let sources = &s[..arity];
    let Some(by) = sources.iter().filter(|v| !v.is_known()).map(|v| v.by).max() else {
        return match eval_scalar(op, s.map(|v| v.bits)) {
            Some(bits) => Val::known(bits),
            None => Val::unknown(pc),
        };
    };
    let has = |bits: u64| sources.contains(&Val::known(bits));
    let [a, b, c] = s;
    let ((a0, a1), (b0, b1)) = (a.bounds(), b.bounds());
    let within = |low, high| Val::within(low, high, by);
    let decided = |always: bool, never: bool| match (always, never) {
        (true, _) => Val::known(1),
        (_, true) => Val::known(0),
        _ => within(0, 1),
    };
    // Below 2^31 signed and unsigned order agree.
    let signless = a1 < 1 << 31 && b1 < 1 << 31;
    match op {
        ScalarOp::AndB32 => {
            let high = a1.min(b1);
            if high == 0 { Val::known(0) } else { within(0, high) }
        }
        ScalarOp::AndPred | ScalarOp::MulLoU64 | ScalarOp::MulWideU32 if has(0) => Val::known(0),
        ScalarOp::OrPred if has(1) => Val::known(1),
        ScalarOp::OrB32 | ScalarOp::XorB32 => within(0, (a1.max(b1) + 1).next_power_of_two() - 1),
        ScalarOp::AddU32 => within(a0 + b0, a1 + b1),
        ScalarOp::SubU32 if a0 >= b1 => within(a0 - b1, a1 - b0),
        ScalarOp::MulLoU32 if has(0) => Val::known(0),
        ScalarOp::MulLoU32 => within(a0 * b0, a1 * b1),
        ScalarOp::MadLoU32 => {
            let (c0, c1) = c.bounds();
            within((a0 * b0).saturating_add(c0), (a1 * b1).saturating_add(c1))
        }
        ScalarOp::ShlB32 if b1 < 32 => within(a0 << b0, a1 << b1),
        ScalarOp::ShrU32 if b1 < 32 => within(a0 >> b1, a1 >> b0),
        ScalarOp::DivU32 if b0 > 0 => within(a0 / b1, a1 / b0),
        ScalarOp::RemU32 if b0 > 0 => within(0, a1.min(b1 - 1)),
        ScalarOp::MinU32 => within(a0.min(b0), a1.min(b1)),
        ScalarOp::MaxU32 => within(a0.max(b0), a1.max(b1)),
        ScalarOp::MinS32 if signless => within(a0.min(b0), a1.min(b1)),
        ScalarOp::MaxS32 if signless => within(a0.max(b0), a1.max(b1)),
        // Clamping to a nonnegative bound removes every negative value.
        ScalarOp::MaxS32 if b1 < 1 << 31 => within(b0, i32::MAX as u64),
        ScalarOp::MaxS32 if a1 < 1 << 31 => within(a0, i32::MAX as u64),
        ScalarOp::PopcB32 => within(0, 32),
        ScalarOp::MovB32
        | ScalarOp::MovF32
        | ScalarOp::MovS32
        | ScalarOp::MovU32
        | ScalarOp::CvtS32U32
        | ScalarOp::CvtU32S32
        | ScalarOp::CvtU32U64
        | ScalarOp::CvtU64U32 => within(a0, a1),
        ScalarOp::MovB16 | ScalarOp::MovU16 | ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => {
            if a1 <= 0xffff { within(a0, a1) } else { within(0, 0xffff) }
        }
        ScalarOp::SelpF32 | ScalarOp::SelpU16 | ScalarOp::SelpU32 => {
            match (c.is_known(), c.bits != 0) {
                (true, true) => a,
                (true, false) => b,
                (false, _) if a.is_known() && a == b => a,
                _ => within(a0.min(b0), a1.max(b1)),
            }
        }
        ScalarOp::SetpEqU32 => decided(false, a1 < b0 || b1 < a0),
        ScalarOp::SetpNeU32 => decided(a1 < b0 || b1 < a0, false),
        ScalarOp::SetpLtU32 => decided(a1 < b0, a0 >= b1),
        ScalarOp::SetpLeU32 => decided(a1 <= b0, a0 > b1),
        ScalarOp::SetpGtU32 => decided(a0 > b1, a1 <= b0),
        ScalarOp::SetpGeU32 => decided(a0 >= b1, a1 < b0),
        ScalarOp::SetpLtS32 if signless => decided(a1 < b0, a0 >= b1),
        ScalarOp::SetpGeS32 if signless => decided(a0 >= b1, a1 < b0),
        // Floating-point transcendentals produce computed values (e.g. softmax `P = ex2(S - m)`),
        // not raw global-to-shared staging copies tracked by `note_fill`.
        ScalarOp::Ex2F32
        | ScalarOp::Ex2FtzF32
        | ScalarOp::Lg2F32
        | ScalarOp::Lg2FtzF32
        | ScalarOp::TanhF32
        | ScalarOp::RcpF32
        | ScalarOp::RcpFtzF32
        | ScalarOp::RsqrtFtzF32
        | ScalarOp::SqrtF32 => Val::unknown(pc),
        _ => Val { bits: ANYTHING, by },
    }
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
    tmem: Vec<u32>,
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
    }

    fn view(&self, view: View) -> &[u32] {
        match view {
            View::Sync => &self.sync,
            View::Proxy => &self.proxy,
            View::Tmem => &self.tmem,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View {
    Sync,
    Proxy,
    Tmem,
}

/// Which path an access takes to shared memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Proxy {
    /// Loads, stores, `cp.async`, `ldmatrix`.
    Generic,
    /// TMA, `clusterlaunchcontrol` responses and `wgmma` operands, whose completion includes a fence
    /// towards the generic proxy.
    Async,
    /// `tcgen05` operands: the async proxy without that implicit fence.
    Tensor,
}

/// A completed access, or a ticket for one still in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Event {
    comp: u32,
    time: u32,
    /// Warp epoch and lane, which order lanes of one warp.
    epoch: u32,
    lane: u8,
    proxy: Proxy,
    /// The statement that made the access.
    pc: u32,
}

/// `Event::comp` of an access whose ticket is `Event::time`.
const TICKET: u32 = u32::MAX;
/// `Event::lane` of an access by several lanes: no single lane has observed all of it.
const MANY_LANES: u8 = u8::MAX;

/// An engine that runs the operations one warp (or warpgroup) issues to it in issue order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Queue {
    /// Of `tcgen05` products, by their clock component.
    Products(u32),
    TensorMemory(u32),
    Wgmma(u32),
}

/// An asynchronous operation: the events that each prove it finished, once something waits on it.
#[derive(Debug, Clone, Default)]
struct Ticket {
    queue: Option<Queue>,
    done: Vec<Event>,
    /// Of a `cp.async` group: its completion in its warp's queue.
    copied: Option<Completion>,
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

/// Accesses with the bytes each touched. Nearly always one, which is therefore held inline.
#[derive(Debug, Clone, Default)]
struct Accesses {
    first: Option<(u8, Event)>,
    rest: Vec<(u8, Event)>,
}

impl Accesses {
    fn iter(&self) -> impl Iterator<Item = &(u8, Event)> {
        self.first.iter().chain(&self.rest)
    }

    /// Those touching any of `bytes`.
    fn to(&self, bytes: u8) -> impl Iterator<Item = Event> + '_ {
        self.iter().filter(move |(b, _)| b & bytes != 0).map(|(_, event)| *event)
    }

    /// Adds an access, in place of an earlier one that whoever observes the new one observed too: the same
    /// lane's, or one at the same time by another lane, which then stand for both. Another lane's from an
    /// earlier epoch stays apart: this lane has observed it, but only that lane can fence it.
    fn note(&mut self, bytes: u8, event: Event) {
        for (seen_bytes, seen) in self.first.iter_mut().chain(&mut self.rest) {
            let same_agent = seen.comp == event.comp
                && seen.proxy == event.proxy
                && (seen.comp != TICKET || seen.time == event.time);
            let covered = *seen_bytes & !bytes == 0;
            if same_agent && covered && seen.lane == event.lane {
                (*seen_bytes, *seen) = (bytes, event);
                return;
            }
            if same_agent && *seen_bytes == bytes && seen.epoch == event.epoch {
                *seen = Event { lane: MANY_LANES, ..event };
                return;
            }
        }
        if self.first.is_none() {
            self.first = Some((bytes, event));
        } else {
            self.rest.push((bytes, event));
        }
    }

    fn forget(&mut self, bytes: u8) {
        if let Some((seen, _)) = &mut self.first {
            *seen &= !bytes;
            if *seen == 0 {
                self.first = None;
            }
        }
        self.rest.retain_mut(|(seen, _)| {
            *seen &= !bytes;
            *seen != 0
        });
        if self.first.is_none() {
            self.first = self.rest.pop();
        }
    }
}

/// The accesses to one memory word (or tensor-memory cell) that a later one must be ordered after.
#[derive(Debug, Clone, Default)]
struct Track {
    writes: Accesses,
    reads: Accesses,
}

impl Track {
    fn note_write(&mut self, bytes: u8, write: Event) {
        self.writes.forget(bytes);
        self.reads.forget(bytes);
        self.writes.note(bytes, write);
    }

    fn all(&self) -> impl Iterator<Item = Event> + '_ {
        self.writes.iter().chain(self.reads.iter()).map(|(_, event)| *event)
    }
}

/// Every byte of a word or cell.
const WHOLE: u8 = 0xf;

// ------------------------------------------------------------------------------------------------
// Program
// ------------------------------------------------------------------------------------------------

struct Op {
    guard: Option<Guard<u32>>,
    inst: PtxInst<u32>,
    /// Program index a `bra` goes to.
    target: usize,
    /// Index in [`Program::loops`] of the loop this `bra` repeats.
    repeats: Option<usize>,
    uses: Vec<u32>,
    defs: Vec<u32>,
    stmt: usize,
}

/// A kernel body with dense registers and resolved branch targets.
pub(crate) struct Program<'a> {
    stmts: &'a [PtxStmt],
    ops: Vec<Op>,
    loops: Vec<Loop>,
    /// Whether the threads that load operands also multiply them (`mma.sync`).
    shares_threads: bool,
    n_regs: usize,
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
        let mut names = HashMap::<Reg, u32>::new();
        let mut ops = Vec::with_capacity(n_ops);
        let mut loops = Vec::new();
        for (index, stmt) in stmts.iter().enumerate() {
            let PtxStmt::Op { guard, inst } = stmt else {
                continue;
            };
            let mut index_of = |reg: &Reg| {
                let next = names.len() as u32;
                *names.entry(reg.clone()).or_insert(next)
            };
            let (mut uses, mut defs) = (Vec::new(), Vec::new());
            let guard = guard.as_ref().map(|g| {
                let pred = index_of(&g.pred);
                uses.push(pred);
                Guard { pred, negated: g.negated }
            });
            let inst = inst.map_regs(&mut |access, reg| {
                let reg = index_of(reg);
                match access {
                    Access::Def => defs.push(reg),
                    Access::Use => uses.push(reg),
                    // An accumulator is ordered by the queue that owns it.
                    Access::Update => {}
                }
                reg
            });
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
            ops.push(Op { guard, inst, target, repeats, uses, defs, stmt: index });
        }
        let shares_threads = ops.iter().any(|op| matches!(op.inst, PtxInst::MmaSync { .. }));
        Ok(Self { stmts, n_regs: names.len(), ops, loops, shares_threads })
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

    /// Whether an unknown value came from global memory.
    fn is_loaded(&self, val: Val) -> bool {
        let by = (!val.is_known() && val.by != NOTHING).then(|| &self.ops[val.by as usize - 1].inst);
        matches!(by, Some(PtxInst::Load { space: Space::Global, .. }))
    }

    fn origin(&self, val: Val) -> String {
        if val.by == NOTHING {
            "a value nothing wrote".into()
        } else {
            format!("tensor data from `{}`", self.text(val.by as usize - 1))
        }
    }

    /// Whether lanes may differ in taking the forward branch at `pc`: only where nothing up to its
    /// join synchronizes, exits or leaves the region. True where the region loops. A warp-uniform
    /// predicate (`vote.sync.ballot.b32` etc.) may additionally skip warp-local TMEM data ops.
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
}

// ------------------------------------------------------------------------------------------------
// Launch
// ------------------------------------------------------------------------------------------------

/// What the kernel finds in one global buffer.
#[derive(Debug, Clone)]
pub(crate) struct Buffer {
    pub(crate) bytes: u64,
    /// Integer contents that steer the kernel (offsets, lengths, ids); `None` is tensor data.
    pub(crate) words: Option<Vec<u32>>,
    /// Bytes per element of `words`.
    pub(crate) word_bytes: u32,
    pub(crate) writable: bool,
    /// Whether it holds values at launch (an operand, or a zeroed result) that may be added into.
    pub(crate) initialized: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum ParamValue {
    /// A scalar or a buffer address, as the 8 bytes `ld.param` reads.
    Word(u64),
    /// A tensor map copying boxes of `box_bytes` out of (or into) `buffer`.
    TensorMap { box_bytes: u32 },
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
    /// Tiles `clusterlaunchcontrol` still hands out, in order, before it reports none left.
    pub(crate) pending_tiles: Vec<[u32; 3]>,
}

/// What a set of launches exercised.
#[derive(Debug, Clone)]
pub(crate) struct Coverage {
    /// Per program index, whether some lane executed it.
    pub(crate) executed: Vec<bool>,
    /// Most phases any barrier completed.
    pub(crate) phases: u32,
    /// Bytes written per buffer, for the launch being run.
    pub(crate) written: Vec<Vec<bool>>,
    /// A store happened only for data-dependent lanes, so `written` is a lower bound.
    pub(crate) conditional_store: bool,
    /// How all launches overlapped their asynchronous work.
    pub(crate) pipelines: Pipelines,
}

impl Coverage {
    pub(crate) fn new(program: &Program<'_>, smem_bytes: u32) -> Self {
        Self {
            executed: vec![false; program.len()],
            phases: 0,
            written: Vec::new(),
            conditional_store: false,
            pipelines: Pipelines::new(smem_bytes),
        }
    }

    pub(crate) fn begin(&mut self, launch: &Launch) {
        self.phases = 0;
        self.pipelines.longest_trip = 0;
        self.conditional_store = false;
        self.written = launch
            .buffers
            .iter()
            .map(|b| vec![false; if b.writable { b.bytes as usize } else { 0 }])
            .collect();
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

/// One register across the warp. Loop counters, shared addresses and tensor data are the same in every
/// lane, so they are kept, and computed, once.
#[derive(Debug, Clone)]
enum Lanes {
    Same(Val),
    Each(Box<[Val; LANES]>),
}

struct Warp {
    regs: Vec<Lanes>,
    pc: [u32; LANES],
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
    /// Per lane, the time of its last `fence.proxy.async`.
    fenced: [u32; LANES],
    steps: u64,
    busy: HashMap<u32, Busy>,
    /// Step of each register's last write by an ordinary instruction, and of the last
    /// `wgmma.fence`.
    last_def: Vec<u64>,
    wgmma_fence: Option<u64>,
    copies_open: [Option<u32>; LANES],
    copies: Vec<VecDeque<u32>>,
    /// `tcgen05.commit`s so far, and the products since the last one.
    commits: u32,
    products: Option<Products>,
    wgmma_open: Option<u32>,
    wgmma: VecDeque<u32>,
    tmem_reads: Option<u32>,
    tmem_writes: Option<u32>,
    tmem_time: u32,
    cluster_arrivals: usize,
    /// Per lane, its last failed barrier poll and [`Machine::completions`] at that time.
    polled: [(usize, u64); LANES],
    /// What the warp knew at the end of each of its past times, from time 1.
    past: Vec<Knowledge>,
    /// Laps taken of each of the program's loops.
    laps: Vec<u32>,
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
    /// Lane 0's ordinary stores into shared memory, by statement.
    fills: BTreeMap<usize, Fills>,
    /// The first global store since the last load from tensor memory; `None` before any store.
    drained: Option<Drained>,
    store_runs: [LaneRun; LANES],
    /// Registers proved warp-uniform (identical runtime value across all 32 lanes, e.g. `vote.sync.ballot`).
    uniform: Vec<bool>,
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
    /// Whether tensor cores read any of it: otherwise it is no stage of theirs.
    feeds_products: bool,
}

impl Warp {
    fn new(n_regs: usize, n_loops: usize) -> Self {
        Self {
            regs: vec![Lanes::Same(Val::NEVER_WRITTEN); n_regs],
            pc: [0; LANES],
            live: ALL_LANES,
            parked: 0,
            park: [Park::Warp; LANES],
            clock: Clock::default(),
            partial: Vec::new(),
            now: 1,
            epoch: 1,
            fenced: [0; LANES],
            steps: 0,
            busy: HashMap::new(),
            last_def: vec![0; n_regs],
            wgmma_fence: None,
            copies_open: [None; LANES],
            copies: vec![VecDeque::new(); LANES],
            commits: 0,
            products: None,
            wgmma_open: None,
            wgmma: VecDeque::new(),
            tmem_reads: None,
            tmem_writes: None,
            tmem_time: 0,
            cluster_arrivals: 0,
            polled: [(usize::MAX, 0); LANES],
            past: Vec::new(),
            laps: vec![0; n_loops],
            product_needs: Vec::new(),
            load_needs: Vec::new(),
            informed: Vec::new(),
            copy_batch: None,
            copy_bytes: 0,
            groups: 0,
            copies_of_lane_0: Stages::default(),
            fills: BTreeMap::new(),
            drained: None,
            store_runs: std::array::from_fn(|_| LaneRun::default()),
            uniform: vec![false; n_regs],
        }
    }

    fn get(&self, reg: u32, lane: usize) -> Val {
        match &self.regs[reg as usize] {
            Lanes::Same(val) => *val,
            Lanes::Each(vals) => vals[lane],
        }
    }

    /// The value every lane holds, where they agree.
    fn same(&self, reg: u32) -> Option<Val> {
        match &self.regs[reg as usize] {
            Lanes::Same(val) => Some(*val),
            Lanes::Each(_) => None,
        }
    }

    fn set(&mut self, reg: u32, lane: usize, val: Val) {
        self.uniform[reg as usize] = false;
        let slot = &mut self.regs[reg as usize];
        match slot {
            Lanes::Same(old) if *old == val => {}
            Lanes::Same(old) => {
                let mut vals = Box::new([*old; LANES]);
                vals[lane] = val;
                *slot = Lanes::Each(vals);
            }
            Lanes::Each(vals) => vals[lane] = val,
        }
    }

    /// Writes `val` in the lanes of `mask`.
    fn fill(&mut self, reg: u32, mask: u32, val: Val) {
        if mask == ALL_LANES {
            self.regs[reg as usize] = Lanes::Same(val);
            self.uniform[reg as usize] = val.is_known();
        } else {
            for lane in lanes(mask) {
                self.set(reg, lane, val);
            }
        }
    }

    /// Notices that every lane ended up with the same value.
    fn settle(&mut self, reg: u32) {
        if let Lanes::Each(vals) = &self.regs[reg as usize]
            && vals.iter().all(|val| *val == vals[0])
        {
            self.uniform[reg as usize] = vals[0].is_known();
            self.regs[reg as usize] = Lanes::Same(vals[0]);
        }
    }

    /// Whether the lanes of `mask`, some of which skipped an instruction, are together again.
    fn rejoined(&self, mask: u32) -> Moved {
        let first = self.pc[mask.trailing_zeros() as usize % LANES];
        if lanes(mask).all(|lane| self.pc[lane] == first) { Moved::Together } else { Moved::Apart }
    }

    /// Writes each lane of `mask` its own value.
    fn write(&mut self, reg: u32, mask: u32, vals: &[Val; LANES]) {
        let first = vals[mask.trailing_zeros() as usize % LANES];
        if lanes(mask).all(|lane| vals[lane] == first) {
            self.fill(reg, mask, first);
        } else if let (Lanes::Each(old), ALL_LANES) = (&mut self.regs[reg as usize], mask) {
            **old = *vals;
        } else {
            for lane in lanes(mask) {
                self.set(reg, lane, vals[lane]);
            }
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
        for lane in lanes(mask) {
            self.pc[lane] += 1;
        }
    }

    fn jump(&mut self, mask: u32, pc: usize) {
        for lane in lanes(mask) {
            self.pc[lane] = pc as u32;
        }
    }

    /// The time up to which `lane` (or every lane) fenced its generic accesses.
    fn fenced_since(&self, lane: u8) -> u32 {
        match self.fenced.get(usize::from(lane)) {
            Some(time) => *time,
            None => self.fenced.iter().copied().min().unwrap_or(0),
        }
    }

    /// Lanes standing at `pc`.
    fn lanes_at(&self, pc: usize) -> u32 {
        lanes(self.live)
            .filter(|&l| self.pc[l] == pc as u32)
            .fold(0, |m, l| m | 1 << l)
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

    /// Ends the warp's current time, keeping what it knew.
    fn close_time(&mut self) {
        self.past.push(self.observed(ALL_LANES).sync);
        self.now += 1;
    }

    /// All lanes of the warp synchronized: each now knows what any of them did.
    fn converge(&mut self) {
        for (_, clock) in std::mem::take(&mut self.partial) {
            self.clock.acquire(&clock);
            join(&mut self.clock.tmem, &clock.tmem);
        }
        self.epoch += 1;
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
}

#[derive(Debug, Clone)]
struct Barrier {
    at: u32,
    count: u32,
    left: u32,
    /// Transaction bytes announced but not yet delivered.
    tx: i64,
    phases: u32,
    /// Joined clocks of this phase's arrivals.
    arriving: Clock,
    /// What waiting on the completed phases proves.
    published: Clock,
    /// `(warp component, time)` of every wait that saw the current phase.
    waiters: Vec<(u32, u32)>,
    /// Set once `fence.mbarrier_init.release.cluster` followed the initialization.
    cluster_visible: Option<Event>,
    /// The `mbarrier.arrive.expect_tx` of the current phase.
    expected_by: Option<usize>,
}

#[derive(Debug, Clone)]
struct Word {
    val: Val,
    /// Bytes something wrote.
    written: u8,
    /// The mbarrier this word belongs to.
    barrier: Option<u32>,
    /// How its last writes may overlap each other: see [`Overlap`].
    overlap: Option<Overlap>,
    track: Track,
}

impl Word {
    const fn untouched() -> Self {
        const NONE: Accesses = Accesses { first: None, rest: Vec::new() };
        Self {
            val: Val::NEVER_WRITTEN,
            written: 0,
            barrier: None,
            overlap: None,
            track: Track { writes: NONE, reads: NONE },
        }
    }
}

/// Writes to one word that do not race with each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Overlap {
    Atomic,
    /// Stores of one statement at addresses tensor data decides: the audit cannot tell their
    /// targets apart, so it does not judge them against each other.
    Scatter(usize),
}

/// The shared memory of one CTA, holding only the pages something wrote: a CTA without work costs
/// nothing.
struct Memory {
    pages: Vec<Option<Box<[Word]>>>,
}

const PAGE_WORDS: usize = 256;

impl Memory {
    fn new(bytes: u32) -> Self {
        let pages = (bytes as usize).div_ceil(4 * PAGE_WORDS);
        Self { pages: (0..pages).map(|_| None).collect() }
    }

    /// Words of the pages something wrote, with their indices.
    fn iter(&self) -> impl Iterator<Item = (usize, &Word)> {
        self.pages.iter().enumerate().flat_map(|(page, words)| {
            let words = words.iter().flat_map(|words| words.iter());
            words.enumerate().map(move |(i, word)| (page * PAGE_WORDS + i, word))
        })
    }
}

impl Index<usize> for Memory {
    type Output = Word;

    fn index(&self, word: usize) -> &Word {
        static UNTOUCHED: Word = Word::untouched();
        match &self.pages[word / PAGE_WORDS] {
            Some(words) => &words[word % PAGE_WORDS],
            None => &UNTOUCHED,
        }
    }
}

impl IndexMut<usize> for Memory {
    fn index_mut(&mut self, word: usize) -> &mut Word {
        let page = self.pages[word / PAGE_WORDS]
            .get_or_insert_with(|| (0..PAGE_WORDS).map(|_| Word::untouched()).collect());
        &mut page[word % PAGE_WORDS]
    }
}

#[derive(Debug, Clone, Default)]
struct Cell {
    written: bool,
    track: Track,
}

struct Tmem {
    base: u32,
    columns: u32,
    freed: bool,
}

struct Cta {
    id: [u32; 3],
    warps: Vec<Warp>,
    smem: Memory,
    barriers: BTreeMap<u32, usize>,
    tmem: Option<Tmem>,
    cells: Vec<Cell>,
    holds_alloc_permit: bool,
    /// Which tensor-memory columns hold live values.
    columns: Columns,
    /// TMA loads: a batch for each barrier phase they complete.
    loads: Stages,
    /// Bytes each `cp.async` group brings the whole block, by its commit and place in the warps' queues.
    copied: HashMap<(usize, u32), u32>,
}

/// One cluster running one launch.
pub(crate) struct Machine<'a> {
    program: &'a Program<'a>,
    launch: &'a Launch,
    coverage: &'a mut Coverage,
    ctas: Vec<Cta>,
    barriers: Vec<Barrier>,
    tickets: Vec<Ticket>,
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
    /// The statement being executed.
    pc: u32,
}

fn lanes(mask: u32) -> impl Iterator<Item = usize> {
    (0..LANES).filter(move |l| mask >> l & 1 == 1)
}

/// Where one step left its lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Moved {
    No,
    /// All at the same next instruction.
    Together,
    Apart,
}

/// How an executed instruction leaves its lanes.
enum Next {
    Advance,
    Wait(Park),
    /// The instruction moved the lanes itself.
    Moved,
}

type Step<T> = Result<T, String>;

impl<'a> Machine<'a> {
    /// Runs the cluster whose first CTA is `origin` to completion.
    pub(crate) fn run(
        program: &'a Program<'a>,
        launch: &'a Launch,
        origin: [u32; 3],
        coverage: &'a mut Coverage,
    ) -> Step<()> {
        let threads: u32 = launch.block.iter().product();
        if !threads.is_multiple_of(LANES as u32) {
            return Err(format!("block of {threads} threads is not a whole number of warps"));
        }
        let warps = threads as usize / LANES;
        let mut ctas = Vec::new();
        for z in 0..launch.cluster[2] {
            for y in 0..launch.cluster[1] {
                for x in 0..launch.cluster[0] {
                    ctas.push(Cta {
                        id: [origin[0] + x, origin[1] + y, origin[2] + z],
                        warps: (0..warps).map(|_| Warp::new(program.n_regs, program.loops.len())).collect(),
                        smem: Memory::new(launch.smem_bytes),
                        barriers: BTreeMap::new(),
                        tmem: None,
                        cells: Vec::new(),
                        holds_alloc_permit: false,
                        columns: Columns::default(),
                        loads: Stages::default(),
                        copied: HashMap::new(),
                    });
                }
            }
        }
        let groups = ctas.len() * warps.div_ceil(GROUP_WARPS);
        let mut machine = Machine {
            program,
            launch,
            coverage,
            ctas,
            barriers: Vec::new(),
            tickets: Vec::new(),
            cluster_phases: Vec::new(),
            pending_tiles: launch.pending_tiles.iter().copied().collect(),
            group_time: vec![0; groups],
            issued: HashMap::new(),
            queues: Queues::default(),
            completions: 0,
            pc: 0,
        };
        loop {
            let mut progress = false;
            for c in 0..machine.ctas.len() {
                for w in 0..warps {
                    progress |= machine.run_warp(c, w)?;
                }
                progress |= machine.release_bars(c)?;
            }
            if machine.ctas.iter().all(|c| c.warps.iter().all(|w| w.live == 0)) {
                machine.check_exit()?;
                machine.note_pipelines();
                return Ok(());
            }
            if !progress {
                return Err(machine.deadlock());
            }
        }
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
            .filter(|b| b.left != b.count || b.tx != 0)
            .map(|b| {
                format!(
                    "barrier at shared byte {} lacks {} of {} arrivals and {} bytes",
                    b.at, b.left, b.count, b.tx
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
        // The lanes to run next, while all that are ready stay together.
        let mut together = None;
        loop {
            let warp = &mut self.ctas[c].warps[w];
            let ready = warp.live & !warp.parked;
            let mask = match together {
                Some(mask) => mask,
                None => {
                    let Some(pc) = lanes(ready).map(|l| warp.pc[l]).min() else {
                        return Ok(progress);
                    };
                    lanes(ready).filter(|&l| warp.pc[l] == pc).fold(0u32, |m, l| m | 1 << l)
                }
            };
            let pc = warp.pc[mask.trailing_zeros() as usize] as usize;
            warp.steps += 1;
            if warp.steps > RUNAWAY_STEPS {
                return Err(self.fault(c, w, mask, pc, "the warp never exits"));
            }
            if pc >= self.program.len() {
                return Err(format!("{} runs past the end of the body", self.place(c, w, 0)));
            }
            let moved =
                self.step(c, w, pc, mask).map_err(|why| self.fault(c, w, mask, pc, &why))?;
            progress |= moved != Moved::No;
            together = (moved == Moved::Together && mask == ready).then_some(mask);
        }
    }

    /// Executes the instruction at `pc` for `mask`.
    fn step(&mut self, c: usize, w: usize, pc: usize, mask: u32) -> Step<Moved> {
        self.pc = pc as u32;
        let program = self.program;
        let op = &program.ops[pc];
        self.check_busy(c, w, op)?;
        let mut on = mask;
        if let Some(guard) = &op.guard {
            let warp = &self.ctas[c].warps[w];
            let (mut yes, mut unknown, mut origin) = (0u32, 0u32, None);
            for lane in lanes(mask) {
                let val = warp.get(guard.pred, lane);
                if !val.is_known() {
                    unknown |= 1 << lane;
                    origin = Some(val);
                } else if (val.bits != 0) != guard.negated {
                    yes |= 1 << lane;
                }
            }
            if let Some(origin) = origin {
                self.either_way(c, w, pc, unknown, origin)?;
            }
            self.ctas[c].warps[w].advance(mask & !yes & !unknown);
            on = yes;
            if on == 0 {
                return Ok(if unknown == 0 { Moved::Together } else { Moved::Apart });
            }
        }
        self.coverage.executed[pc] = true;
        let moved = if on == mask { Moved::Together } else { Moved::Apart };
        if let PtxInst::Bra { .. } = op.inst {
            let warp = &mut self.ctas[c].warps[w];
            if let Some(repeated) = op.repeats {
                warp.laps[repeated] += 1;
            }
            warp.jump(on, op.target);
            return Ok(moved);
        }
        match self.exec(c, w, pc, on)? {
            Next::Advance => {
                let warp = &mut self.ctas[c].warps[w];
                for &reg in &op.defs {
                    warp.last_def[reg as usize] = warp.steps;
                    warp.settle(reg);
                }
                warp.advance(on);
                Ok(if op.guard.is_some() { warp.rejoined(mask) } else { moved })
            }
            Next::Wait(why) => {
                self.ctas[c].warps[w].park(on, why);
                Ok(if on == mask { Moved::No } else { Moved::Apart })
            }
            Next::Moved => Ok(Moved::Apart),
        }
    }

    /// Lanes that tensor data sends either way run the instructions in question for their hazards,
    /// and come out with everything those may have changed unknown.
    fn either_way(&mut self, c: usize, w: usize, pc: usize, mask: u32, origin: Val) -> Step<()> {
        let program = self.program;
        let op = &program.ops[pc];
        let decides = |what: String| format!("{} decides {what}", program.origin(origin));
        let warp_uniform = mask == ALL_LANES
            && op.guard.as_ref().is_some_and(|g| self.ctas[c].warps[w].uniform[g.pred as usize]);
        let (region, next, loops) = match &op.inst {
            PtxInst::Bra { .. } => {
                let loops = program.check_optional(pc, warp_uniform).map_err(decides)?;
                (pc + 1..op.target, op.target, loops)
            }
            inst if inst.is_local() => (pc..pc + 1, pc + 1, false),
            _ => return Err(decides("whether this synchronization happens".into())),
        };
        let forget = |warp: &mut Warp| {
            for op in &program.ops[region.clone()] {
                for &reg in &op.defs {
                    warp.fill(reg, mask, Val { bits: ANYTHING, by: origin.by });
                }
            }
        };
        if loops {
            // One pass stands for all of them only if it assumes nothing of what they change.
            forget(&mut self.ctas[c].warps[w]);
        }
        for at in region.clone() {
            self.maybe(c, w, at, mask)?;
        }
        let warp = &mut self.ctas[c].warps[w];
        forget(warp);
        warp.jump(mask, next);
        Ok(())
    }

    /// Executes one instruction that some lanes of `mask` may not reach.
    fn maybe(&mut self, c: usize, w: usize, pc: usize, mask: u32) -> Step<()> {
        self.pc = pc as u32;
        let program = self.program;
        let op = &program.ops[pc];
        self.check_busy(c, w, op)?;
        match &op.inst {
            PtxInst::Scalar { .. }
            | PtxInst::Pack { .. }
            | PtxInst::Unpack { .. }
            | PtxInst::Load { space: Space::Shared | Space::Param, .. } => {
                self.exec(c, w, pc, mask)?;
            }
            // Whether the address is in range may be what the data decides.
            PtxInst::Load { space: Space::Global, .. } => {
                for &reg in &op.defs {
                    self.ctas[c].warps[w].fill(reg, mask, Val::unknown(pc));
                }
            }
            PtxInst::Store { space: Space::Shared, ty, addr, src } => {
                let bytes = ty.bytes() * src.len() as u32;
                for lane in lanes(mask) {
                    let range = self.shared_range((c, w, lane), addr)?;
                    self.scatter((c, w, lane), pc, range, bytes)?;
                }
            }
            PtxInst::AtomSharedAddU32 { dst, addr, .. } => {
                for lane in lanes(mask) {
                    self.shared_add((c, w, lane), pc, *dst, addr, Val::unknown(pc))?;
                }
            }
            PtxInst::Store { .. } | PtxInst::RedGlobalAddF32 { .. } => {
                self.coverage.conditional_store = true;
            }
            PtxInst::Tcgen05Ld { .. }
            | PtxInst::Tcgen05St { .. }
            | PtxInst::Tcgen05Wait { .. }
                if mask == ALL_LANES =>
            {
                self.coverage.executed[pc] = true;
                self.exec_warp(c, w, pc)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Adds `add` to a shared counter. Which lane sees which intermediate sum is up to the hardware.
    fn shared_add(
        &mut self,
        (c, w, lane): (usize, usize, usize),
        pc: usize,
        dst: u32,
        addr: &Addr<u32>,
        add: Val,
    ) -> Step<()> {
        let (at, last) = self.shared_range((c, w, lane), addr)?;
        self.check_aligned(at, 4)?;
        let by = self.agent(c, w, lane, Proxy::Generic);
        let event = Event { lane: MANY_LANES, ..self.event(c, w, lane as u8) };
        for at in (at..=last).step_by(4) {
            let word = self.shared_span(at, 4)?.start;
            let old = &self.ctas[c].smem[word];
            if old.written != WHOLE {
                return Err(format!("adds to shared byte {at} before anything wrote it"));
            }
            let sum = eval_val(ScalarOp::AddU32, [old.val, add, Val::known(0)], 2, pc);
            let sum = if at == last { sum } else { Val::unknown(pc) };
            self.shared_write(c, by, (at, 4), event, Some(Overlap::Atomic), |_| sum)?;
        }
        self.ctas[c].warps[w].set(dst, lane, Val::unknown(pc));
        Ok(())
    }

    /// A store of `bytes` that may land anywhere in `range`, or not happen.
    fn scatter(
        &mut self,
        (c, w, lane): (usize, usize, usize),
        pc: usize,
        (first, last): (u32, u32),
        bytes: u32,
    ) -> Step<()> {
        let by = self.agent(c, w, lane, Proxy::Generic);
        let event = self.event(c, w, lane as u8);
        let from = first / 4 * 4;
        let reach = (from, (last + bytes).next_multiple_of(4) - from);
        let overlap = Some(Overlap::Scatter(pc));
        self.shared_write(c, by, reach, event, overlap, |_| Val::unknown(pc))
    }

    // --- operands -----------------------------------------------------------------------------

    fn special(&self, c: usize, w: usize, lane: usize, reg: SpecialReg) -> u64 {
        let along = |v: [u32; 3], axis: Axis| u64::from(v[axis.index()]);
        let [bx, by, _] = self.launch.block;
        let tid = (w * LANES + lane) as u32;
        match reg {
            SpecialReg::Tid(axis) => along([tid % bx, tid / bx % by, tid / (bx * by)], axis),
            SpecialReg::Ntid(axis) => along(self.launch.block, axis),
            SpecialReg::Ctaid(axis) => along(self.ctas[c].id, axis),
            SpecialReg::Nctaid(axis) => along(self.launch.grid, axis),
            SpecialReg::LaneId => lane as u64,
            SpecialReg::ClusterCtaRank => c as u64,
        }
    }

    fn symbol(&self, name: &str) -> Step<u64> {
        if self.launch.shared_symbol.as_deref() == Some(name) {
            return Ok(0);
        }
        self.launch
            .params
            .iter()
            .position(|(param, _)| param == name)
            .map(|i| PARAM_BASE | (i as u64) << PARAM_SHIFT)
            .ok_or_else(|| format!("undeclared symbol `{name}`"))
    }

    fn operand(&self, c: usize, w: usize, lane: usize, operand: &Operand<u32>) -> Step<Val> {
        Ok(match operand {
            Operand::Reg(reg) => self.ctas[c].warps[w].get(*reg, lane),
            Operand::Special(reg) => Val::known(self.special(c, w, lane, *reg)),
            Operand::Imm(imm) => Val::known(imm.bits()),
            Operand::Symbol(name) => Val::known(self.symbol(name)?),
        })
    }

    /// Whether all lanes read the same value from `operand`.
    fn is_same(&self, c: usize, w: usize, operand: &Operand<u32>) -> bool {
        match operand {
            Operand::Reg(reg) => self.ctas[c].warps[w].same(*reg).is_some(),
            Operand::Special(reg) => !matches!(reg, SpecialReg::Tid(_) | SpecialReg::LaneId),
            Operand::Imm(_) | Operand::Symbol(_) => true,
        }
    }

    fn is_uniform(&self, c: usize, w: usize, operand: &Operand<u32>) -> bool {
        match operand {
            Operand::Reg(reg) => self.ctas[c].warps[w].uniform[*reg as usize],
            Operand::Special(reg) => !matches!(reg, SpecialReg::Tid(_) | SpecialReg::LaneId),
            Operand::Imm(_) | Operand::Symbol(_) => true,
        }
    }

    fn known(&self, val: Val, what: &str) -> Step<u64> {
        if val.is_known() {
            Ok(val.bits)
        } else {
            Err(format!("{what} depends on {}", self.program.origin(val)))
        }
    }

    fn known_operand(
        &self,
        (c, w, lane): (usize, usize, usize),
        operand: &Operand<u32>,
        what: &str,
    ) -> Step<u64> {
        self.known(self.operand(c, w, lane, operand)?, what)
    }

    fn check_written(&self, val: Val) -> Step<()> {
        if val.by == NOTHING { Err("stores a value nothing wrote".into()) } else { Ok(()) }
    }

    /// The first and last byte offset `addr` may name: the same one unless tensor data picks it.
    fn shared_range(&self, at: (usize, usize, usize), addr: &Addr<u32>) -> Step<(u32, u32)> {
        let (c, w, lane) = at;
        let base = self.operand(c, w, lane, &addr.base)?;
        let (low, high) = base.bounds();
        if !base.is_known() && high == u64::from(u32::MAX) {
            return self.shared_addr(at, addr).map(|at| (at, at));
        }
        let moved = |bound: u64| (bound as u32).wrapping_add(addr.offset as u32);
        Ok((moved(low), moved(high)))
    }

    /// The byte offset in this CTA's shared memory that `addr` names.
    fn shared_addr(&self, at: (usize, usize, usize), addr: &Addr<u32>) -> Step<u32> {
        let base = self.known_operand(at, &addr.base, "a shared-memory address")?;
        Ok((base as u32).wrapping_add(addr.offset as u32))
    }

    fn check_busy(&self, c: usize, w: usize, op: &Op) -> Step<()> {
        let busy = &self.ctas[c].warps[w].busy;
        if busy.is_empty() {
            return Ok(());
        }
        let read = op.uses.iter().any(|r| busy.get(r).is_some_and(|b| b.unreadable));
        if read || op.defs.iter().any(|r| busy.contains_key(r)) {
            return Err("a register an unfinished asynchronous instruction still owns".into());
        }
        Ok(())
    }

    // --- ordering -----------------------------------------------------------------------------

    /// Whether `by` has observed `event`.
    fn observed(&self, by: Agent, event: Event, view: View) -> bool {
        if event.comp == TICKET {
            let ticket = &self.tickets[event.time as usize];
            return (ticket.queue.is_some() && ticket.queue == by.queue)
                || ticket.done.iter().any(|done| {
                    self.observed(by, Event { proxy: event.proxy, ..*done }, view)
                });
        }
        let warp = &self.ctas[by.cta].warps[by.warp];
        if event.comp == self.warp_comp(by.cta, by.warp) {
            if event.lane != by.lane && warp.epoch <= event.epoch {
                return false;
            }
            return view != View::Proxy || warp.fenced_since(event.lane) >= event.time;
        }
        if event.comp == self.tmem_comp(by.cta, by.warp) {
            return true;
        }
        if by.queue == Some(Queue::Products(event.comp)) {
            return true;
        }
        let sees = |clock: &Clock| at(clock.view(view), event.comp) >= event.time;
        sees(&warp.clock)
            || warp
                .partial
                .iter()
                .any(|(mask, clock)| by.lane != MANY_LANES && mask >> by.lane & 1 == 1 && sees(clock))
    }

    /// Whether `by` may touch shared memory after `earlier`: crossing between proxies also takes a
    /// proxy fence, unless the completion `by` observed implies it.
    fn shared_order(&self, by: Agent, earlier: Event) -> bool {
        let view = match (by.proxy, earlier.proxy) {
            (Proxy::Async | Proxy::Tensor, Proxy::Generic)
            | (Proxy::Generic, Proxy::Tensor) => View::Proxy,
            (Proxy::Generic, Proxy::Generic | Proxy::Async)
            | (Proxy::Async | Proxy::Tensor, Proxy::Async | Proxy::Tensor) => View::Sync,
        };
        self.observed(by, earlier, view)
    }

    fn agent(&self, c: usize, w: usize, lane: usize, proxy: Proxy) -> Agent {
        Agent { cta: c, warp: w, lane: lane as u8, proxy, queue: None }
    }

    /// An event of lane `lane`, completed as it executes.
    fn event(&self, c: usize, w: usize, lane: u8) -> Event {
        let warp = &self.ctas[c].warps[w];
        Event {
            comp: self.warp_comp(c, w),
            time: warp.now,
            epoch: warp.epoch,
            lane,
            proxy: Proxy::Generic,
            pc: self.pc,
        }
    }

    fn open_ticket(&mut self, queue: Option<Queue>) -> u32 {
        self.tickets.push(Ticket { queue, ..Ticket::default() });
        self.tickets.len() as u32 - 1
    }

    fn ticket_event(&self, ticket: u32, proxy: Proxy) -> Event {
        Event { comp: TICKET, time: ticket, epoch: 0, lane: MANY_LANES, proxy, pc: self.pc }
    }

    /// The clock lanes `mask` publish when they release, after which the warp's time moves on.
    fn release(&mut self, c: usize, w: usize, mask: u32) -> Clock {
        let comp = self.warp_comp(c, w);
        let warp = &mut self.ctas[c].warps[w];
        let mut clock = warp.observed(mask);
        clock.tmem.clear();
        raise(&mut clock.sync, comp, warp.now);
        raise(&mut clock.proxy, comp, warp.fenced_since(MANY_LANES));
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

    /// Reads `bytes` of CTA `c`'s shared memory at `at` as `by`, recording `event`.
    fn shared_read(&mut self, c: usize, by: Agent, at: u32, bytes: u32, event: Event) -> Step<()> {
        let touched = bytes_in(at, bytes);
        for i in self.shared_span(at, bytes)? {
            let word = &self.ctas[c].smem[i];
            if word.written & touched != touched {
                return Err(format!("reads shared byte {} before anything wrote it", 4 * i));
            }
            let write = word.track.writes.to(touched).find(|write| !self.shared_order(by, *write));
            if let Some(write) = write {
                return Err(self.race(c, i, "reads", "a write", by, write));
            }
            self.ctas[c].smem[i].track.reads.note(touched, event);
        }
        Ok(())
    }

    /// A load whose address tensor data picks without a bound: it may read any word written so far.
    fn read_anywhere(&mut self, c: usize, by: Agent, event: Event) -> Step<()> {
        let written: Vec<usize> = self.ctas[c]
            .smem
            .iter()
            .filter(|(_, word)| word.written != 0 && word.barrier.is_none())
            .map(|(i, _)| i)
            .collect();
        for i in written {
            let writes = &self.ctas[c].smem[i].track.writes;
            if let Some(write) = writes.to(WHOLE).find(|write| !self.shared_order(by, *write)) {
                return Err(self.race(c, i, "may read", "a write", by, write));
            }
            self.ctas[c].smem[i].track.reads.note(WHOLE, event);
        }
        Ok(())
    }

    /// Writes `bytes` of CTA `c`'s shared memory at `at` as `by`; `val` gives each word's value.
    fn shared_write(
        &mut self,
        c: usize,
        by: Agent,
        (at, bytes): (u32, u32),
        event: Event,
        overlap: Option<Overlap>,
        val: impl Fn(usize) -> Val,
    ) -> Step<()> {
        let span = self.shared_span(at, bytes)?;
        let touched = bytes_in(at, bytes);
        for (nth, i) in span.enumerate() {
            let word = &self.ctas[c].smem[i];
            if word.barrier.is_some() {
                return Err(format!("overwrites the mbarrier at shared byte {}", 4 * i / 8 * 8));
            }
            let together = overlap.is_some() && word.overlap == overlap;
            let races = |event: &Event| !self.shared_order(by, *event);
            let write = word.track.writes.to(touched).find(|write| !together && races(write));
            if let Some(write) = write {
                return Err(self.race(c, i, "writes", "a write", by, write));
            }
            let read = word.track.reads.to(touched).find(|read| !self.shared_order(by, *read));
            if let Some(read) = read {
                return Err(self.race(c, i, "writes", "a read", by, read));
            }
            let word = &mut self.ctas[c].smem[i];
            let new = val(nth);
            let kept = word.written & !touched;
            word.val = if kept == 0 { new } else { merged(word.val, new, touched) };
            word.written |= touched;
            word.overlap = overlap;
            if together {
                word.track.writes.note(touched, event);
            } else {
                word.track.note_write(touched, event);
            }
        }
        Ok(())
    }

    fn race(&self, c: usize, word: usize, does: &str, of: &str, by: Agent, e: Event) -> String {
        let needs = if self.observed(by, e, View::Sync) {
            "has no fence.proxy.async between them"
        } else {
            "has not observed"
        };
        format!(
            "{does} shared byte {} of CTA {:?} but {needs} {of} it conflicts with, `{}`",
            4 * word,
            self.ctas[c].id,
            self.program.text(e.pc as usize)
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
        let init = self.ctas[c].smem[at as usize / 4].track.writes.to(WHOLE).next();
        if c != by.cta {
            let published = self.barriers[index].cluster_visible;
            if !published.is_some_and(|event| self.observed(by, event, View::Sync)) {
                return Err(format!(
                    "the mbarrier at shared byte {at} of CTA {:?} was not published to the cluster",
                    self.ctas[c].id
                ));
            }
        } else if let Some(init) = init
            && !self.shared_order(by, init)
        {
            return Err(self.race(c, at as usize / 4, "uses", "the mbarrier.init", by, init));
        }
        Ok(index)
    }

    /// `arrivals` arrivals and `tx` more expected bytes, by a participant that observed `clock`.
    fn arrive(&mut self, index: usize, arrivals: u32, tx: i64, clock: &Clock) -> Step<()> {
        let comp = self.barrier_comp(index);
        let barrier = &mut self.barriers[index];
        barrier.left = barrier.left.checked_sub(arrivals).ok_or_else(|| {
            format!(
                "the mbarrier at shared byte {} gets more than its {} arrivals in one phase",
                barrier.at, barrier.count
            )
        })?;
        barrier.tx += tx;
        barrier.arriving.acquire(clock);
        if barrier.left != 0 || barrier.tx != 0 {
            return Ok(());
        }
        for &(warp, time) in &barrier.waiters {
            if at(&barrier.arriving.sync, warp) < time {
                return Err(format!(
                    "the mbarrier at shared byte {} can complete phase {} before a waiter of phase {} polls it",
                    barrier.at,
                    barrier.phases + 1,
                    barrier.phases
                ));
            }
        }
        barrier.waiters.clear();
        barrier.phases += 1;
        barrier.expected_by = None;
        barrier.left = barrier.count;
        let arriving = std::mem::take(&mut barrier.arriving);
        barrier.published.acquire(&arriving);
        raise(&mut barrier.published.sync, comp, barrier.phases);
        // Record the exact arriving clock on the completed barrier phase so consumers learning
        // from this phase (e.g. `cp.async.mbarrier.arrive` across aux producer warps) inherit
        // every copy queue that completed it.
        self.issued
            .entry((comp, barrier.phases))
            .and_modify(|(_, known)| join(known, &arriving.sync))
            .or_insert_with(|| (self.pc as usize, arriving.sync));
        self.completions += 1;
        self.coverage.phases = self.coverage.phases.max(barrier.phases);
        Ok(())
    }

    /// `bytes` delivered to the barrier at `at`, whose current phase then proves the copy finished.
    fn deliver(&mut self, c: usize, by: Agent, at: u32, bytes: u32) -> Step<Event> {
        let index = self.visible_barrier(c, by, at)?;
        let event = self.phase_event(index);
        let clock = self.ctas[by.cta].warps[by.warp].observed(1 << by.lane);
        self.arrive(index, 0, -i64::from(bytes), &clock)?;
        Ok(event)
    }

    /// The completion of the barrier's current phase.
    fn phase_event(&self, index: usize) -> Event {
        Event {
            comp: self.barrier_comp(index),
            time: self.barriers[index].phases + 1,
            epoch: 0,
            lane: MANY_LANES,
            proxy: Proxy::Async,
            pc: self.pc,
        }
    }

    // --- tensor memory ------------------------------------------------------------------------

    /// Cells of `columns` columns from address `at` (row in the high half, column in the low): all
    /// rows for a product, or the 32 rows that a load or store by warp `slot` may name.
    fn cells(&self, c: usize, at: u32, columns: u32, slot: Option<usize>) -> Step<Vec<usize>> {
        let Some(tmem) = self.ctas[c].tmem.as_ref().filter(|t| !t.freed) else {
            return Err("tensor memory is not allocated".into());
        };
        let (row, at) = (at >> 16, at & 0xffff);
        let expected = slot.unwrap_or(0) * LANES;
        if row as usize != expected {
            return Err(format!("names tensor-memory row {row}, not {expected}"));
        }
        let end = u64::from(at) + u64::from(columns);
        if at < tmem.base || end > u64::from(tmem.base + tmem.columns) {
            return Err(format!(
                "tensor-memory columns {at}..{end} lie outside the {} allocated from {}",
                tmem.columns, tmem.base
            ));
        }
        let slots = match slot {
            Some(slot) => slot..slot + 1,
            None => 0..GROUP_WARPS,
        };
        Ok((at..at + columns)
            .flat_map(|col| slots.clone().map(move |s| col as usize * GROUP_WARPS + s))
            .collect())
    }

    /// Reads tensor-memory cells; false where some hold nothing yet.
    fn tmem_read(&mut self, c: usize, by: Agent, cells: &[usize], event: Event) -> Step<bool> {
        let mut written = true;
        for &i in cells {
            let cell = &self.ctas[c].cells[i];
            written &= cell.written;
            let write = cell.track.writes.to(WHOLE).find(|write| !self.observed(by, *write, View::Tmem));
            if let Some(write) = write {
                return Err(self.tmem_race("reads", by, i, write));
            }
            self.ctas[c].cells[i].track.reads.note(WHOLE, event);
            self.ctas[c].columns.used(i / GROUP_WARPS);
        }
        Ok(written)
    }

    /// [`Self::tmem_read`] by a product, which uses whatever it finds.
    fn tmem_operand(&mut self, c: usize, by: Agent, cells: &[usize], event: Event) -> Step<()> {
        if self.tmem_read(c, by, cells, event)? {
            Ok(())
        } else {
            Err("takes an operand from tensor memory nothing wrote".into())
        }
    }

    fn tmem_write(&mut self, c: usize, by: Agent, cells: &[usize], event: Event) -> Step<()> {
        for &i in cells {
            let cell = &self.ctas[c].cells[i];
            let earlier = cell.track.all().find(|e| !self.observed(by, *e, View::Tmem));
            if let Some(earlier) = earlier {
                return Err(self.tmem_race("writes", by, i, earlier));
            }
            let cell = &mut self.ctas[c].cells[i];
            cell.written = true;
            cell.track.note_write(WHOLE, event);
            self.ctas[c].columns.used(i / GROUP_WARPS);
        }
        Ok(())
    }

    fn tmem_race(&self, does: &str, by: Agent, cell: usize, earlier: Event) -> String {
        let needs = if self.observed(by, earlier, View::Sync) {
            "without tcgen05.fence::after_thread_sync since observing"
        } else {
            "without having observed"
        };
        format!(
            "{does} tensor-memory column {} {needs} the access it conflicts with, `{}`",
            cell / GROUP_WARPS,
            self.program.text(earlier.pc as usize)
        )
    }

    // --- overlap ------------------------------------------------------------------------------

    /// What `lane` has observed, over all components.
    fn knowledge(&self, (c, w, lane): (usize, usize, usize)) -> Knowledge {
        self.ctas[c].warps[w].observed(1 << lane).sync
    }

    /// Adds to `needed` all that warp `w` of CTA `c` learns by waiting for `event`.
    fn learn(&self, (c, w): (usize, usize), needed: &mut Knowledge, event: Event) {
        if event.comp == TICKET {
            let ticket = &self.tickets[event.time as usize];
            for done in &ticket.done {
                match ticket.copied {
                    // A warp that waits for its own copies learns only that they arrived, whatever else it
                    // knew by then.
                    Some((queue, group)) if done.comp == self.warp_comp(c, w) => raise(needed, queue, group),
                    _ => self.learn((c, w), needed, *done),
                }
            }
            return;
        }
        raise(needed, event.comp, event.time);
        let n_warps = self.n_warps() as u32;
        if event.comp < self.ctas.len() as u32 * n_warps {
            let (c, w) = ((event.comp / n_warps) as usize, (event.comp % n_warps) as usize);
            let warp = &self.ctas[c].warps[w];
            match warp.past.get(event.time as usize - 1) {
                Some(known) => join(needed, known),
                None => join(needed, &warp.observed(ALL_LANES).sync),
            }
        } else if let Some((_, known)) = self.issued.get(&(event.comp, event.time)) {
            join(needed, known);
        }
    }

    /// The distinct accesses in `tracks` that `queue` must wait for: the writes, and the reads too where
    /// it will overwrite.
    fn causes<'t>(
        tracks: impl Iterator<Item = &'t Track>,
        overwrites: bool,
        queue: Option<Queue>,
    ) -> Vec<Event> {
        let mut found = Vec::<Event>::new();
        for track in tracks {
            let reads = track.reads.iter().filter(|_| overwrites);
            for (_, event) in track.writes.iter().chain(reads) {
                let known = |e: &Event| (e.comp, e.time) == (event.comp, event.time);
                if queue != Some(Queue::Products(event.comp)) && !found.iter().any(known) {
                    found.push(*event);
                }
            }
        }
        found
    }

    fn shared_causes(&self, c: usize, spans: &[(u32, u32)], overwrites: bool) -> Step<Vec<Event>> {
        let words = &self.ctas[c].smem;
        let spans: Step<Vec<_>> = spans.iter().map(|(at, bytes)| self.shared_span(*at, *bytes)).collect();
        let tracks = spans?.into_iter().flatten().map(|i| &words[i].track);
        Ok(Self::causes(tracks, overwrites, None))
    }

    fn tmem_causes(&self, c: usize, cells: &[usize], overwrites: bool, queue: Queue) -> Vec<Event> {
        let tracks = cells.iter().map(|i| &self.ctas[c].cells[*i].track);
        Self::causes(tracks, overwrites, Some(queue))
    }

    /// Whether `by` has seen the end of every read of what `write` left in `word`, and whether tensor cores
    /// were among the readers.
    fn used_up(&self, by: (usize, usize, usize), (word, write): (usize, Completion)) -> (bool, bool) {
        let (c, w, lane) = by;
        let track = &self.ctas[c].smem[word].track;
        if !track.writes.iter().any(|(_, event)| (event.comp, event.time) == write) {
            return (true, false);
        }
        let by = self.agent(c, w, lane, Proxy::Generic);
        let (mut read, mut seen, mut fed) = (false, true, false);
        for (_, event) in track.reads.iter() {
            read = true;
            seen &= self.observed(by, *event, View::Sync);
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
    fn load_needs(&mut self, (c, w): (usize, usize), spans: &[(u32, u32)]) -> Step<Knowledge> {
        let mut needed = std::mem::take(&mut self.ctas[c].warps[w].load_needs);
        for cause in self.shared_causes(c, spans, true)? {
            self.learn((c, w), &mut needed, cause);
        }
        self.ctas[c].warps[w].load_needs = needed.clone();
        join(&mut needed, &self.ctas[c].warps[w].informed);
        Ok(needed)
    }

    /// A TMA load about to write `bytes` at `at`, part of the batch that completes barrier `index`'s phase.
    fn note_load(
        &mut self,
        place: (usize, usize, usize),
        pc: usize,
        index: usize,
        (at, bytes): (u32, u32),
    ) -> Step<()> {
        let (c, w, _) = place;
        let needed = self.load_needs((c, w), &[(at, bytes)])?;
        let barrier = &self.barriers[index];
        let done = (self.barrier_comp(index), barrier.phases + 1);
        let last = ((at + bytes) as usize / 4 - 1, done);
        let closed_by = barrier.expected_by.unwrap_or(pc);
        let loads = &mut self.ctas[c].loads;
        if let Some(i) = loads.batches.iter().rposition(|b| b.done == done) {
            let batch = &mut loads.batches[i];
            batch.stage = batch.stage.min(at);
            batch.end = batch.end.max(at + bytes);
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
            stage: at,
            end: at + bytes,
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
        let done = (self.barrier_comp(index), self.barriers[index].phases + 1);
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

    /// An ordinary store by lane 0 of a warp about to write `bytes` it loaded from global memory at `at`. Tensor
    /// cores may read what it fills; such a batch is complete once they have.
    fn note_fill(&mut self, (c, w): (usize, usize), pc: usize, (at, bytes): (u32, u32), write: Event) {
        let last = (at as usize / 4, (write.comp, write.time));
        // Changing what a load brought is work on its stage, not another stage.
        let loaded = |event: &Event| match event.comp {
            TICKET => self.tickets[event.time as usize].queue.is_none(),
            comp => self.queues.loads.contains_key(&comp),
        };
        if self.ctas[c].smem[last.0].track.writes.iter().any(|(_, event)| loaded(event)) {
            return;
        }
        let warp = &mut self.ctas[c].warps[w];
        let (epoch, laps) = (warp.epoch, warp.laps.clone());
        let mut fills = warp.fills.remove(&pc).unwrap_or_default();
        let open = fills.epoch == epoch;
        if let Some(batch) = fills.stages.batches.last_mut().filter(|_| open) {
            batch.stage = batch.stage.min(at);
            batch.end = batch.end.max(at + bytes);
            batch.bytes += bytes;
            if let Some(end) = fills.stages.last.last_mut() {
                *end = last;
            }
        } else {
            let fed = |i: &usize| self.used_up((c, w, 0), fills.stages.last[*i]).1;
            fills.feeds_products |= fills.stages.live.iter().any(fed);
            let mut live = self.still_live((c, w, 0), &fills.stages);
            let nth = fills.stages.batches.len();
            let used = live.first().copied().unwrap_or(nth) as u32;
            let queue = self.fill_comp(c, w);
            let mut known = Vec::new();
            raise(&mut known, queue, used);
            fills.epoch = epoch;
            fills.stages.batches.push(Batch {
                closed_by: pc,
                stage: at,
                end: at + bytes,
                bytes,
                done: (queue, nth as u32 + 1),
                needed: known.clone(),
                known,
                live: live.clone(),
                laps,
            });
            fills.stages.last.push(last);
            live.push(nth);
            fills.stages.live = live;
        }
        self.ctas[c].warps[w].fills.insert(pc, fills);
    }

    /// A tensor product (or scale copy) of `place`'s warp that had to follow `causes`.
    fn note_product(&mut self, place: (usize, usize, usize), causes: &[Event]) {
        let (c, w, _) = place;
        let mut needed = std::mem::take(&mut self.ctas[c].warps[w].product_needs);
        for cause in causes {
            self.learn((c, w), &mut needed, *cause);
        }
        self.ctas[c].warps[w].product_needs = needed;
        if self.ctas[c].warps[w].products.is_none() {
            let known = self.knowledge(place);
            let done = (self.product_comp(c, w), self.ctas[c].warps[w].commits + 1);
            let pc = self.pc as usize;
            self.queues.products.entry(done.0).or_default().insert(done.1);
            self.issued.insert(done, (pc, known.clone()));
            self.ctas[c].warps[w].products = Some(Products { pc, known });
        }
    }

    /// The event of a product not yet committed, and the queue that orders it.
    fn product_event(&self, c: usize, w: usize) -> (Event, Queue) {
        let comp = self.product_comp(c, w);
        let time = self.ctas[c].warps[w].commits + 1;
        let event =
            Event { comp, time, epoch: 0, lane: MANY_LANES, proxy: Proxy::Tensor, pc: self.pc };
        (event, Queue::Products(comp))
    }

    /// `cells` stop holding what they held: a product that does not accumulate starts over in them.
    fn tmem_restart(&mut self, c: usize, by: Agent, cells: &[usize]) {
        let cta = &self.ctas[c];
        let done = |column: usize| {
            cta.cells[column * GROUP_WARPS..][..GROUP_WARPS]
                .iter()
                .flat_map(|cell| cell.track.all())
                .all(|event| self.observed(by, event, View::Sync))
        };
        let finished = cta.columns.in_use().filter(|column| done(*column)).collect();
        let columns = cells.iter().map(|i| i / GROUP_WARPS).collect();
        self.ctas[c].columns.restart(columns, finished);
    }

    /// A global store of `bytes` to `at` by one lane, `scalar` if a vector could have held more of it.
    fn note_global_store(
        &mut self,
        (c, w, lane): (usize, usize, usize),
        at: Val,
        bytes: u32,
        scalar: bool,
    ) {
        let pc = self.pc as usize;
        let warp = &mut self.ctas[c].warps[w];
        if let Some(drained) = &mut warp.drained {
            drained.store.get_or_insert(pc);
        }
        let run = &mut warp.store_runs[lane];
        if !scalar || !at.is_known() {
            run.end();
            return;
        }
        let step_of = step_of(&self.program.loops, &warp.laps, pc);
        let store = ScalarStore { pc, at: at.bits, bytes, epoch: warp.epoch, step_of };
        self.coverage.pipelines.stores.store(run, store);
    }

    /// Hands what this launch overlapped to the verdict over all launches.
    fn note_pipelines(&mut self) {
        let mut fed = BTreeSet::new();
        for (c, cta) in self.ctas.iter().enumerate() {
            for (w, warp) in cta.warps.iter().enumerate() {
                for (pc, fills) in &warp.fills {
                    let feeds = |i: &usize| self.used_up((c, w, 0), fills.stages.last[*i]).1;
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
        let mut note = |stages: &Stages, waits: &OwnWaits| {
            pipelines.note_batches(
                &program.loops,
                queues,
                &stages.batches,
                waits,
                issued_by,
            );
        };
        for (c, cta) in ctas.iter().enumerate() {
            note(&cta.loads, &own);
            let first = copy_comps + (c * cta.warps.len()) as u32;
            let copies = OwnWaits::Copies(first..first + cta.warps.len() as u32);
            for (w, warp) in cta.warps.iter().enumerate() {
                note(&warp.copies_of_lane_0, &copies);
                warp.fills
                    .iter()
                    .filter(|(pc, _)| fed.contains(&(c, w, **pc)))
                    .for_each(|(_, fills)| note(&fills.stages, &own));
            }
        }
        for cta in ctas.iter() {
            let loads = cta.loads.batches.iter().map(|batch| batch.bytes);
            for bytes in loads.chain(cta.copied.values().copied()) {
                pipelines.note_stage(bytes);
            }
            for (i, word) in cta.smem.iter() {
                if word.written != 0 || word.barrier.is_some() {
                    pipelines.use_word(i);
                }
            }
            if let Some(tmem) = &cta.tmem {
                pipelines.note_tensor_memory(tmem.columns, cta.columns.most_live());
            }
        }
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
            for (i, word) in cta.smem.iter() {
                let pending = word.track.all().any(|event| {
                    event.proxy != Proxy::Generic
                        && !(0..cta.warps.len()).any(|w| {
                            (0..LANES).any(|lane| {
                                self.observed(self.agent(c, w, lane, Proxy::Generic), event, View::Sync)
                            })
                        })
                });
                if pending {
                    return Err(format!("{place} while shared byte {} is still in use", 4 * i));
                }
            }
        }
        Ok(())
    }

    // --- block and cluster synchronization ----------------------------------------------------

    /// Releases every `bar.sync` whose participants have all arrived.
    fn release_bars(&mut self, c: usize) -> Step<bool> {
        let mut waiting = BTreeMap::<u32, (u32, Vec<(usize, u32)>)>::new();
        for (w, warp) in self.ctas[c].warps.iter().enumerate() {
            for lane in lanes(warp.live & warp.parked) {
                if let Park::Bar { id, need } = warp.park[lane] {
                    let (count, warps) = waiting.entry(id).or_insert((need, Vec::new()));
                    if *count != need {
                        return Err(format!("bar.sync {id} is used with {count} and {need} threads"));
                    }
                    match warps.last_mut() {
                        Some((last, mask)) if *last == w => *mask |= 1 << lane,
                        _ => warps.push((w, 1 << lane)),
                    }
                }
            }
        }
        let mut released = false;
        for (id, (need, warps)) in waiting {
            let arrived: u32 = warps.iter().map(|(_, m)| m.count_ones()).sum();
            if arrived < need {
                continue;
            }
            if arrived > need || warps.iter().any(|(_, m)| *m != ALL_LANES) {
                return Err(format!(
                    "bar.sync {id} expects {need} threads in whole warps but {arrived} wait"
                ));
            }
            let mut joined = Clock::default();
            for &(w, mask) in &warps {
                joined.acquire(&self.release(c, w, mask));
            }
            for &(w, mask) in &warps {
                let warp = &mut self.ctas[c].warps[w];
                warp.converge();
                warp.clock.acquire(&joined);
                warp.advance(mask);
            }
            released = true;
        }
        Ok(released)
    }

    // --- instructions -------------------------------------------------------------------------

    fn exec(&mut self, c: usize, w: usize, pc: usize, mask: u32) -> Step<Next> {
        let program = self.program;
        let inst = &program.ops[pc].inst;
        if inst.is_collective() {
            let warp = &mut self.ctas[c].warps[w];
            if warp.live != ALL_LANES {
                return Err("some lanes of the warp have exited".into());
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
        match inst {
            PtxInst::Scalar { op, dst, srcs } => {
                let mut vals = [Val::known(0); 3];
                if srcs.iter().all(|src| self.is_same(c, w, src)) {
                    let lane = mask.trailing_zeros() as usize;
                    for (val, src) in vals.iter_mut().zip(srcs) {
                        *val = self.operand(c, w, lane, src)?;
                    }
                    let out = eval_val(*op, vals, srcs.len(), pc);
                    let uniform =
                        mask == ALL_LANES && srcs.iter().all(|src| self.is_uniform(c, w, src));
                    self.ctas[c].warps[w].fill(*dst, mask, out);
                    if uniform {
                        self.ctas[c].warps[w].uniform[*dst as usize] = true;
                    }
                    return Ok(Next::Advance);
                }
                let mut out = [Val::known(0); LANES];
                for lane in lanes(mask) {
                    for (val, src) in vals.iter_mut().zip(srcs) {
                        *val = self.operand(c, w, lane, src)?;
                    }
                    out[lane] = eval_val(*op, vals, srcs.len(), pc);
                }
                self.ctas[c].warps[w].write(*dst, mask, &out);
                Ok(Next::Advance)
            }
            PtxInst::Unpack { dst, src } => {
                let warp = &mut self.ctas[c].warps[w];
                let bits = 32 / dst.len() as u32;
                for lane in lanes(mask) {
                    let val = warp.get(*src, lane);
                    let low = (1u64 << bits) - 1;
                    for (i, &reg) in dst.iter().enumerate() {
                        let part = if val.is_known() {
                            Val::known(val.bits >> (bits * i as u32) & low)
                        } else {
                            Val::within(0, low, val.by)
                        };
                        warp.set(reg, lane, part);
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::Pack { dst, srcs } => {
                let warp = &mut self.ctas[c].warps[w];
                let bits = 32 / srcs.len() as u32;
                for lane in lanes(mask) {
                    let parts = srcs.iter().map(|&reg| warp.get(reg, lane));
                    let out = packed(parts, bits);
                    warp.set(*dst, lane, out);
                }
                Ok(Next::Advance)
            }
            PtxInst::Load { space, ty, dst, addr } => {
                for lane in lanes(mask) {
                    self.load((c, w, lane), pc, (*space, *ty), dst, addr)?;
                }
                Ok(Next::Advance)
            }
            PtxInst::Store { space: Space::Global, ty, addr, src } => {
                let bytes = ty.bytes() * src.len() as u32;
                for lane in lanes(mask) {
                    for value in src {
                        self.check_written(self.operand(c, w, lane, value)?)?;
                    }
                    let at = self.global_addr((c, w, lane), addr)?;
                    Self::check_global_aligned(at, bytes)?;
                    self.global_write(at, bytes)?;
                    self.note_global_store((c, w, lane), at, bytes, src.len() == 1);
                }
                Ok(Next::Advance)
            }
            PtxInst::Store { space: Space::Shared, ty, addr, src } => {
                let bytes = ty.bytes();
                for lane in lanes(mask) {
                    let total = bytes * src.len() as u32;
                    let (at, last) = self.shared_range((c, w, lane), addr)?;
                    let vals = src
                        .iter()
                        .map(|s| self.operand(c, w, lane, s))
                        .collect::<Step<Vec<_>>>()?;
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let event = self.event(c, w, lane as u8);
                    if at == last {
                        self.check_aligned(at, total)?;
                        if lane == 0 && vals.iter().any(|val| self.program.is_loaded(*val)) {
                            self.note_fill((c, w), pc, (at, total), event);
                        }
                        self.shared_write(c, by, (at, total), event, None, |word| {
                            store_word(&vals, bytes, at, word)
                        })?;
                    } else {
                        self.scatter((c, w, lane), pc, (at, last), total)?;
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::Store { space: Space::Param, .. } => Err("parameters are read-only".into()),
            PtxInst::AtomSharedAddU32 { dst, addr, src } => {
                for lane in lanes(mask) {
                    let add = self.operand(c, w, lane, src)?;
                    self.shared_add((c, w, lane), pc, *dst, addr, add)?;
                }
                Ok(Next::Advance)
            }
            PtxInst::RedGlobalAddF32 { addr, src } => {
                for lane in lanes(mask) {
                    let first = self.global_addr((c, w, lane), addr)?;
                    Self::check_global_aligned(first, 4 * src.len() as u32)?;
                    for (i, part) in src.iter().enumerate() {
                        self.check_written(self.operand(c, w, lane, part)?)?;
                        let at = Val { bits: first.bits.wrapping_add(4 * i as u64), ..first };
                        self.global_add(at, 4)?;
                    }
                    let coalesces = self.launch.vector_reductions && src.len() == 1;
                    self.note_global_store((c, w, lane), first, 4 * src.len() as u32, coalesces);
                }
                Ok(Next::Advance)
            }
            PtxInst::BarSync { id, threads } => {
                let block: u32 = self.launch.block.iter().product();
                let need = threads.unwrap_or(block);
                if threads.is_none()
                    && self.ctas[c].warps.iter().any(|warp| warp.live != ALL_LANES)
                {
                    return Err("some threads of the block have exited".into());
                }
                Ok(Next::Wait(Park::Bar { id: *id, need }))
            }
            PtxInst::MbarInit { addr, arrivals } => {
                for lane in lanes(mask) {
                    let at = self.shared_addr((c, w, lane), addr)?;
                    self.check_aligned(at, 8)?;
                    let count = self.known_operand((c, w, lane), arrivals, "an arrival count")?;
                    if count == 0 {
                        return Err("an mbarrier with no participants never completes".into());
                    }
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let event = self.event(c, w, lane as u8);
                    self.shared_write(c, by, (at, 8), event, None, |_| Val::unknown(pc))?;
                    let index = self.barriers.len();
                    self.barriers.push(Barrier {
                        at,
                        count: count as u32,
                        left: count as u32,
                        tx: 0,
                        phases: 0,
                        arriving: Clock::default(),
                        published: Clock::default(),
                        waiters: Vec::new(),
                        cluster_visible: None,
                        expected_by: None,
                    });
                    self.ctas[c].barriers.insert(at, index);
                    for word in at as usize / 4..at as usize / 4 + 2 {
                        self.ctas[c].smem[word].barrier = Some(index as u32);
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::MbarArrive { scope, addr, expect_tx } => {
                for lane in lanes(mask) {
                    let place = (c, w, lane);
                    let (cta, at) = match scope {
                        Scope::Cta => (c, self.shared_addr(place, addr)?),
                        Scope::Cluster => self.cluster_addr(place, addr)?,
                    };
                    let tx = match expect_tx {
                        Some(tx) => self.known_operand(place, tx, "a transaction byte count")?,
                        None => 0,
                    };
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let index = self.visible_barrier(cta, by, at)?;
                    if expect_tx.is_some() {
                        self.note_expected(cta, index, pc);
                    }
                    let clock = self.release(c, w, 1 << lane);
                    self.arrive(index, 1, tx as i64, &clock)?;
                }
                Ok(Next::Advance)
            }
            PtxInst::MbarTryWait { pred, addr, parity, .. } => {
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
                    if u64::from(self.barriers[index].phases & 1) == parity {
                        // The first poll fails and returns; the next one with nothing changed in
                        // between is a spin, which stands still until some phase completes.
                        let polled = (pc, self.completions);
                        let warp = &mut self.ctas[c].warps[w];
                        if warp.polled[lane] == polled {
                            waiting |= 1 << lane;
                        } else {
                            warp.polled[lane] = polled;
                            warp.set(*pred, lane, Val::known(0));
                            failed |= 1 << lane;
                        }
                    } else {
                        *through.entry(index).or_default() |= 1 << lane;
                    }
                }
                let comp = self.warp_comp(c, w);
                let mut passed = failed;
                for (index, mask) in through {
                    let published = self.barriers[index].published.clone();
                    let warp = &mut self.ctas[c].warps[w];
                    warp.observe(mask, |clock| clock.acquire(&published));
                    for lane in lanes(mask) {
                        warp.set(*pred, lane, Val::known(1));
                    }
                    let now = warp.now;
                    self.barriers[index].waiters.push((comp, now));
                    passed |= mask;
                }
                let warp = &mut self.ctas[c].warps[w];
                warp.advance(passed);
                warp.park(waiting, Park::Poll);
                if passed == 0 { Ok(Next::Wait(Park::Poll)) } else { Ok(Next::Moved) }
            }
            PtxInst::ProxyFence => {
                // A bidirectional proxy fence "takes effect within a single thread": it covers what its
                // own lanes did and which asynchronous operations they saw finish, not what other
                // warps did before a barrier.
                let warps = (self.ctas.len() * self.n_warps()) as u32;
                let warp = &mut self.ctas[c].warps[w];
                for lane in lanes(mask) {
                    warp.fenced[lane] = warp.now;
                }
                warp.close_time();
                warp.observe(mask, |clock| {
                    for comp in warps..clock.sync.len() as u32 {
                        let time = at(&clock.sync, comp);
                        raise(&mut clock.proxy, comp, time);
                    }
                });
                Ok(Next::Advance)
            }
            PtxInst::MbarInitFence => {
                let lane = mask.trailing_zeros() as usize;
                let by = self.agent(c, w, lane, Proxy::Generic);
                let event = self.event(c, w, by.lane);
                for index in self.ctas[c].barriers.values().copied().collect::<Vec<_>>() {
                    let at = self.barriers[index].at as usize / 4;
                    let init = self.ctas[c].smem[at].track.writes.to(WHOLE).next();
                    if init.is_some_and(|init| self.observed(by, init, View::Sync)) {
                        self.barriers[index].cluster_visible = Some(event);
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::MapaCluster { dst, addr, cta } => {
                for lane in lanes(mask) {
                    let at = self.known_operand((c, w, lane), addr, "a shared-memory address")?;
                    let peer = self.known_operand((c, w, lane), cta, "a cluster rank")?;
                    if peer >= self.ctas.len() as u64 {
                        return Err(format!("the cluster has no CTA {peer}"));
                    }
                    let mapped = Val::known((peer + 1) << 32 | (at & 0xffff_ffff));
                    self.ctas[c].warps[w].set(*dst, lane, mapped);
                }
                Ok(Next::Advance)
            }
            PtxInst::TmaLoad { dst, map, coords, bar } => {
                for lane in lanes(mask) {
                    self.tma_load((c, w, lane), pc, dst, *map, coords, bar)?;
                }
                Ok(Next::Advance)
            }
            PtxInst::CpAsync { dst, src, src_bytes } => {
                let mut spans = Vec::with_capacity(32);
                for lane in lanes(mask) {
                    let place = (c, w, lane);
                    let from = self.global_addr(place, src)?;
                    let bytes = match src_bytes {
                        Some(bytes) => self.operand(c, w, lane, bytes)?,
                        None => Val::known(16),
                    };
                    if bytes.is_known() && bytes.bits > 0 {
                        Self::check_global_aligned(from, 16)?;
                        self.global_read(from, bytes.bits as u32)?;
                    }
                    let at = self.shared_addr(place, dst)?;
                    self.check_aligned(at, 16)?;
                    spans.push((at, 16));
                }
                // The lanes wait together, so each may wait for what any of them needs.
                let needed = self.load_needs((c, w), &spans)?;
                if let Some(batch) = &mut self.ctas[c].warps[w].copy_batch {
                    join(&mut batch.needed, &needed);
                }
                for (lane, (at, _)) in lanes(mask).zip(spans) {
                    let ticket = match self.ctas[c].warps[w].copies_open[lane] {
                        Some(ticket) => ticket,
                        None => self.open_ticket(None),
                    };
                    self.ctas[c].warps[w].copies_open[lane] = Some(ticket);
                    self.ctas[c].warps[w].copy_bytes += 16;
                    if lane == 0 {
                        self.note_copy((c, w), pc, (at, ticket), needed.clone());
                    }
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let event = self.ticket_event(ticket, Proxy::Generic);
                    self.shared_write(c, by, (at, 16), event, None, |_| Val::unknown(pc))?;
                }
                Ok(Next::Advance)
            }
            PtxInst::CpAsyncCommit => {
                self.close_copies((c, w), pc, mask);
                let comp = self.copy_comp(c, w);
                let warp = &mut self.ctas[c].warps[w];
                for lane in lanes(mask) {
                    // An empty group still counts towards `wait_group n`.
                    let group = warp.copies_open[lane].take().unwrap_or(TICKET);
                    if group != TICKET {
                        self.tickets[group as usize].copied = Some((comp, warp.groups));
                    }
                    warp.copies[lane].push_back(group);
                }
                Ok(Next::Advance)
            }
            PtxInst::CpAsyncWait { pending } => {
                for lane in lanes(mask) {
                    let event = self.event(c, w, lane as u8);
                    while self.ctas[c].warps[w].copies[lane].len() > *pending as usize {
                        let group = self.ctas[c].warps[w].copies[lane].pop_front();
                        if let Some(group) = group.filter(|g| *g != TICKET) {
                            self.tickets[group as usize].done.push(event);
                        }
                    }
                }
                let comp = self.copy_comp(c, w);
                let warp = &mut self.ctas[c].warps[w];
                let finished = warp.groups - warp.copies[0].len() as u32;
                warp.observe(mask, |clock| raise(&mut clock.sync, comp, finished));
                Ok(Next::Advance)
            }
            PtxInst::CpAsyncMbarArrive { addr } => {
                self.close_copies((c, w), pc, mask);
                let comp = self.copy_comp(c, w);
                let finished = self.ctas[c].warps[w].groups;
                for lane in lanes(mask) {
                    let place = (c, w, lane);
                    let at = self.shared_addr(place, addr)?;
                    let by = self.agent(c, w, lane, Proxy::Async);
                    let index = self.visible_barrier(c, by, at)?;
                    let event = self.phase_event(index);
                    if let Some(ticket) = self.ctas[c].warps[w].copies_open[lane].take() {
                        self.tickets[ticket as usize].copied = Some((comp, finished));
                        self.tickets[ticket as usize].done.push(event);
                    }
                    let mut clock = self.release(c, w, 1 << lane);
                    raise(&mut clock.sync, comp, finished);
                    self.arrive(index, 1, 0, &clock)?;
                }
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
                if mask.count_ones() != 1 {
                    return Err(format!(
                        "{} lanes each issue the product; one lane must",
                        mask.count_ones()
                    ));
                }
                self.tensor_product((c, w, mask.trailing_zeros() as usize), inst)?;
                Ok(Next::Advance)
            }
            PtxInst::Tcgen05Cp { group, dst, src } => {
                let lane = mask.trailing_zeros() as usize;
                self.copy_scales((c, w, lane), *group, dst, *src)?;
                Ok(Next::Advance)
            }
            PtxInst::Tcgen05Commit { bar, peers, .. } => {
                for lane in lanes(mask) {
                    self.commit_products((c, w, lane), bar, peers.as_ref())?;
                }
                Ok(Next::Advance)
            }
            PtxInst::DependencyWait | PtxInst::LaunchDependents | PtxInst::NoUnroll => {
                Ok(Next::Advance)
            }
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
                        let event = self.deliver(peer, by, bar, CLC_RESPONSE_BYTES)?;
                        self.issued.insert((event.comp, event.time), (pc, known.clone()));
                        self.shared_write(peer, by, (to, CLC_RESPONSE_BYTES), event, None, |word| {
                            Val::known(match word {
                                0 => response & 0xffff_ffff,
                                1 => response >> 32,
                                _ => 0,
                            })
                        })?;
                    }
                }
                Ok(Next::Advance)
            }
            PtxInst::ClcIsCanceled { pred, query } => {
                let warp = &mut self.ctas[c].warps[w];
                for lane in lanes(mask) {
                    let q = warp.get(*query, lane);
                    let canceled = if q.is_known() { Val::known(q.bits >> 63) } else { q };
                    warp.set(*pred, lane, canceled);
                }
                Ok(Next::Advance)
            }
            PtxInst::ClcFirstCtaid { axis, dst, query } => {
                let warp = &mut self.ctas[c].warps[w];
                for lane in lanes(mask) {
                    let q = warp.get(*query, lane);
                    let id = if q.is_known() {
                        Val::known(q.bits >> (21 * axis.index()) & 0x1f_ffff)
                    } else {
                        q
                    };
                    warp.set(*dst, lane, id);
                }
                Ok(Next::Advance)
            }
            PtxInst::Ret => {
                let warp = &mut self.ctas[c].warps[w];
                warp.live &= !mask;
                Ok(Next::Moved)
            }
            PtxInst::Bra { .. }
            | PtxInst::Shfl { .. }
            | PtxInst::VoteBallot { .. }
            | PtxInst::BarWarpSync { .. }
            | PtxInst::LdMatrix { .. }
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

    /// Instructions all 32 lanes execute together.
    fn exec_warp(&mut self, c: usize, w: usize, pc: usize) -> Step<Next> {
        let program = self.program;
        let inst = &program.ops[pc].inst;
        let leader = self.agent(c, w, 0, Proxy::Generic);
        match inst {
            PtxInst::Shfl { mode, dst, src, lane: delta, limit, mask } => {
                self.full_mask(c, w, mask)?;
                let limit = self.known_operand((c, w, 0), limit, "a shuffle limit")? as usize;
                let (bound, split) = (limit & 31, limit >> 8 & 31);
                let mut out = [Val::known(0); LANES];
                for (lane, slot) in out.iter_mut().enumerate() {
                    let delta = self.known_operand((c, w, lane), delta, "a shuffle lane")?;
                    let delta = delta as usize & 31;
                    let (low, high) = (lane & split, (lane & split) | (bound & !split));
                    let from = match mode {
                        ShflMode::Up => lane.checked_sub(delta).filter(|from| *from >= high),
                        ShflMode::Down => Some(lane + delta).filter(|from| *from <= high),
                        ShflMode::Bfly => Some(lane ^ delta).filter(|from| *from <= high),
                        ShflMode::Idx => Some(low | (delta & !split)).filter(|from| *from <= high),
                    };
                    *slot = self.ctas[c].warps[w].get(*src, from.unwrap_or(lane));
                }
                self.ctas[c].warps[w].write(*dst, ALL_LANES, &out);
            }
            PtxInst::VoteBallot { dst, pred, mask } => {
                self.full_mask(c, w, mask)?;
                let warp = &mut self.ctas[c].warps[w];
                let out = packed((0..LANES).map(|lane| warp.get(*pred, lane)), 1);
                warp.fill(*dst, ALL_LANES, out);
                warp.uniform[*dst as usize] = true;
            }
            PtxInst::BarWarpSync { mask } => {
                self.full_mask(c, w, mask)?;
                self.ctas[c].warps[w].converge();
            }
            PtxInst::LdMatrix { dst, addr, .. } => {
                for lane in 0..LANES {
                    let at = self.shared_addr((c, w, lane), addr)?;
                    self.check_aligned(at, 16)?;
                    let by = self.agent(c, w, lane, Proxy::Generic);
                    let event = self.event(c, w, lane as u8);
                    self.shared_read(c, by, at, 16, event)?;
                }
                for &reg in dst {
                    self.ctas[c].warps[w].fill(reg, ALL_LANES, Val::unknown(pc));
                }
            }
            PtxInst::MmaSync { d, .. } => {
                for &reg in d {
                    self.ctas[c].warps[w].fill(reg, ALL_LANES, Val::unknown(pc));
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
            }
            PtxInst::Tcgen05Alloc { dst, columns, .. } => {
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
                let event = self.event(c, w, 0);
                self.shared_write(c, leader, (at, 4), event, None, |_| Val::known(base.into()))?;
                let cta = &mut self.ctas[c];
                cta.tmem = Some(Tmem { base, columns: *columns, freed: false });
                cta.cells = vec![Cell::default(); TMEM_COLUMNS as usize * GROUP_WARPS];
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
                for (i, cell) in self.ctas[c].cells.iter().enumerate() {
                    if cell.track.all().any(|e| !self.observed(leader, e, View::Sync)) {
                        return Err(format!(
                            "frees tensor-memory column {} without having observed its last access",
                            i / GROUP_WARPS
                        ));
                    }
                }
                if let Some(tmem) = &mut self.ctas[c].tmem {
                    tmem.freed = true;
                }
            }
            PtxInst::Tcgen05Ld { dst, addr } => {
                let at = self.warp_uniform(c, w, addr)?;
                let ticket = match self.ctas[c].warps[w].tmem_reads {
                    Some(ticket) => ticket,
                    None => self.open_ticket(Some(Queue::TensorMemory(self.warp_comp(c, w)))),
                };
                let cells = self.cells(c, at, dst.len() as u32, Some(w % GROUP_WARPS))?;
                let by = Agent {
                    queue: Some(Queue::TensorMemory(self.warp_comp(c, w))),
                    ..leader
                };
                let event = self.ticket_event(ticket, Proxy::Async);
                let written = self.tmem_read(c, by, &cells, event)?;
                let val = if written { Val::unknown(pc) } else { Val::NEVER_WRITTEN };
                let warp = &mut self.ctas[c].warps[w];
                warp.tmem_reads = Some(ticket);
                warp.drained = Some(Drained { load: pc, store: None });
                for &reg in dst {
                    warp.busy.insert(reg, Busy { ticket, unreadable: false });
                    warp.fill(reg, ALL_LANES, val);
                }
            }
            PtxInst::Tcgen05St { addr, src } => {
                let at = self.warp_uniform(c, w, addr)?;
                let ticket = match self.ctas[c].warps[w].tmem_writes {
                    Some(ticket) => ticket,
                    None => self.open_ticket(Some(Queue::TensorMemory(self.warp_comp(c, w)))),
                };
                let cells = self.cells(c, at, src.len() as u32, Some(w % GROUP_WARPS))?;
                let by = Agent {
                    queue: Some(Queue::TensorMemory(self.warp_comp(c, w))),
                    ..leader
                };
                self.tmem_write(c, by, &cells, self.ticket_event(ticket, Proxy::Async))?;
                let warp = &mut self.ctas[c].warps[w];
                warp.tmem_writes = Some(ticket);
                for &reg in src {
                    warp.busy.insert(reg, Busy { ticket, unreadable: false });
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
                };
                if let Some(ticket) = ticket {
                    warp.busy.retain(|_, busy| busy.ticket != ticket);
                    self.tickets[ticket as usize].done.push(done);
                }
                let known = self.knowledge((c, w, 0));
                self.issued.insert((comp, done.time), (pc, known));
            }
            PtxInst::WgmmaFence
            | PtxInst::WgmmaMma { .. }
            | PtxInst::WgmmaCommit
            | PtxInst::WgmmaWait { .. }
            | PtxInst::SetMaxNReg { .. } => return self.exec_group(c, w, pc),
            _ => return Err("is not a warp-wide instruction".into()),
        }
        let defs = &program.ops[pc].defs;
        let warp = &mut self.ctas[c].warps[w];
        for &reg in defs {
            warp.last_def[reg as usize] = warp.steps;
        }
        warp.advance(ALL_LANES);
        Ok(Next::Moved)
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
        match &program.ops[pc].inst {
            PtxInst::SetMaxNReg { .. } => {}
            PtxInst::WgmmaFence => {
                for warp in &mut self.ctas[c].warps[group.clone()] {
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
                let event = self.ticket_event(ticket, Proxy::Async);
                let mn_major = |flag: Option<&Operand<u32>>| -> Step<bool> {
                    match flag {
                        Some(flag) => {
                            Ok(self.known_operand((c, first, 0), flag, "a transpose flag")? != 0)
                        }
                        None => Ok(false),
                    }
                };
                let from_regs = matches!(a, WgmmaA::Regs(_));
                let trans_a = !from_regs && mn_major(flags.get(3))?;
                let trans_b = mn_major(flags.get(if from_regs { 3 } else { 4 }))?;
                let mut spans = Vec::new();
                if let WgmmaA::Desc(desc) = a {
                    let desc = self.group_uniform(c, group.clone(), *desc, "a matrix descriptor")?;
                    spans.extend(matrix_spans(desc, 64, *k, elem_bits(*a_elem), trans_a));
                }
                let desc = self.group_uniform(c, group.clone(), *b, "a matrix descriptor")?;
                spans.extend(matrix_spans(desc, *n, *k, elem_bits(*b_elem), trans_b));
                for (at, bytes) in spans {
                    self.shared_read(c, by, at, bytes, event)?;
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
                        warp.busy.entry(reg).or_insert(Busy { ticket, unreadable: false }).ticket =
                            ticket;
                    }
                    for &reg in acc {
                        warp.busy.insert(reg, Busy { ticket, unreadable: true });
                        warp.fill(reg, ALL_LANES, Val::unknown(pc));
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
                    };
                    let known = self.knowledge((c, first, 0));
                    self.issued.insert((comp, done.time), (pc, known));
                    let ticket = self.ctas[c].warps[first].wgmma.pop_front();
                    for warp in &mut self.ctas[c].warps[group.clone()] {
                        raise(&mut warp.clock.sync, comp, done.time);
                        warp.busy.retain(|_, busy| Some(busy.ticket) != ticket);
                    }
                    if let Some(ticket) = ticket.filter(|t| *t != TICKET) {
                        self.tickets[ticket as usize].done.push(done);
                    }
                }
            }
            _ => return Err("is not a warpgroup-wide instruction".into()),
        }
        for warp in &mut self.ctas[c].warps[group] {
            warp.advance(ALL_LANES);
        }
        Ok(Next::Moved)
    }

    fn full_mask(&self, c: usize, w: usize, mask: &Operand<u32>) -> Step<()> {
        let mask = self.known_operand((c, w, 0), mask, "a member mask")?;
        if mask as u32 == ALL_LANES {
            Ok(())
        } else {
            Err(format!("member mask {mask:#x} leaves out lanes that execute it"))
        }
    }

    /// An address every lane of the warp must agree on.
    fn warp_uniform(&self, c: usize, w: usize, addr: &Addr<u32>) -> Step<u32> {
        let first = self.shared_addr((c, w, 0), addr)?;
        for lane in 1..LANES {
            if self.shared_addr((c, w, lane), addr)? != first {
                return Err("lanes name different tensor-memory addresses".into());
            }
        }
        Ok(first)
    }

    fn group_uniform(
        &self,
        c: usize,
        group: std::ops::Range<usize>,
        reg: u32,
        what: &str,
    ) -> Step<u64> {
        let first = self.known(self.ctas[c].warps[group.start].get(reg, 0), what)?;
        for w in group {
            for lane in 0..LANES {
                if self.known(self.ctas[c].warps[w].get(reg, lane), what)? != first {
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

    fn global_addr(&self, (c, w, lane): (usize, usize, usize), addr: &Addr<u32>) -> Step<Val> {
        let base = self.operand(c, w, lane, &addr.base)?;
        if !base.is_known() {
            return Ok(base);
        }
        Ok(Val::known(base.bits.wrapping_add(addr.offset as u64)))
    }

    /// Checks that a global address, where known, is a multiple of the `bytes` one instruction moves there.
    fn check_global_aligned(at: Val, bytes: u32) -> Step<()> {
        if at.is_known() && !at.bits.is_multiple_of(bytes.into()) {
            return Err(format!("moves {bytes} bytes at the unaligned address {:#x}", at.bits));
        }
        Ok(())
    }

    /// The buffer and byte offset of a known address; `None` where the launch does not check them.
    fn global_place(&self, at: Val, bytes: u32) -> Step<Option<(usize, usize)>> {
        if !at.is_known() {
            return Ok(None);
        }
        let offset = at.bits & ((1 << BUFFER_SHIFT) - 1);
        let index = (at.bits >> BUFFER_SHIFT)
            .checked_sub(1)
            .filter(|i| *i < self.launch.buffers.len() as u64);
        let inside = index.filter(|i| {
            offset + u64::from(bytes) <= self.launch.buffers[*i as usize].bytes
        });
        match inside {
            Some(index) => Ok(Some((index as usize, offset as usize))),
            None if self.launch.in_bounds => Err(match index {
                Some(i) => format!(
                    "touches bytes {offset}..{} of buffer {i}, which holds {}",
                    offset + u64::from(bytes),
                    self.launch.buffers[i as usize].bytes
                ),
                None => format!("address {:#x} is in no buffer", at.bits),
            }),
            None => Ok(None),
        }
    }

    fn global_read(&self, at: Val, bytes: u32) -> Step<Option<(usize, usize)>> {
        self.global_place(at, bytes)
    }

    fn global_write(&mut self, at: Val, bytes: u32) -> Step<()> {
        match self.global_place(at, bytes)? {
            Some((buffer, _)) if !self.launch.buffers[buffer].writable => {
                return Err(format!("writes operand {buffer}"));
            }
            Some((buffer, offset)) => {
                self.coverage.written[buffer][offset..offset + bytes as usize].fill(true);
            }
            None => self.coverage.conditional_store = true,
        }
        Ok(())
    }

    fn global_add(&mut self, at: Val, bytes: u32) -> Step<()> {
        if let Some((buffer, offset)) = self.global_place(at, bytes)?
            && self.launch.buffers[buffer].writable
            && !self.launch.buffers[buffer].initialized
            && !self.coverage.written[buffer][offset]
        {
            return Err(format!("adds into result {buffer}, which nothing zeroed"));
        }
        self.global_write(at, bytes)
    }

    fn load(
        &mut self,
        place: (usize, usize, usize),
        pc: usize,
        (space, ty): (Space, PtxType),
        dst: &[u32],
        addr: &Addr<u32>,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let bytes = ty.bytes();
        let total = bytes * dst.len() as u32;
        match space {
            Space::Param => {
                let at = self.known_operand(place, &addr.base, "a parameter address")?;
                let index = (at ^ PARAM_BASE) >> PARAM_SHIFT;
                let val = match self.launch.params.get(index as usize) {
                    Some((_, ParamValue::Word(word))) if addr.offset == 0 => *word,
                    _ => return Err("reads a parameter that is not a scalar".into()),
                };
                self.ctas[c].warps[w].set(dst[0], lane, Val::known(val));
            }
            Space::Global => {
                let at = self.global_addr(place, addr)?;
                Self::check_global_aligned(at, total)?;
                let found = self.global_read(at, total)?;
                for (i, &reg) in dst.iter().enumerate() {
                    let val = found.and_then(|(buffer, offset)| {
                        let buffer = &self.launch.buffers[buffer];
                        let words = buffer.words.as_ref()?;
                        let element = (offset + i * bytes as usize) / buffer.word_bytes as usize;
                        words.get(element).copied()
                    });
                    let val = match val {
                        Some(word) => Val::known(word.into()),
                        None => loaded(pc, bytes),
                    };
                    self.ctas[c].warps[w].set(reg, lane, val);
                }
            }
            Space::Shared => {
                let by = self.agent(c, w, lane, Proxy::Generic);
                let event = self.event(c, w, lane as u8);
                let base = self.operand(c, w, lane, &addr.base)?;
                if !base.is_known() && base.bounds().1 == u64::from(u32::MAX) {
                    self.read_anywhere(c, by, event)?;
                    for &reg in dst {
                        self.ctas[c].warps[w].set(reg, lane, loaded(pc, bytes));
                    }
                    return Ok(());
                }
                let (at, last) = self.shared_range(place, addr)?;
                if at == last {
                    self.check_aligned(at, total)?;
                }
                self.shared_read(c, by, at, last - at + total, event)?;
                let mut steers = false;
                for (i, &reg) in dst.iter().enumerate() {
                    let val = if at == last {
                        load_word(&self.ctas[c].smem, at + i as u32 * bytes, bytes)
                    } else {
                        loaded(pc, bytes)
                    };
                    steers |= val.is_known();
                    self.ctas[c].warps[w].set(reg, lane, val);
                }
                if steers {
                    // A known value may become an address or a predicate.
                    let mut informed = std::mem::take(&mut self.ctas[c].warps[w].informed);
                    for cause in self.shared_causes(c, &[(at, total)], false)? {
                        self.learn((c, w), &mut informed, cause);
                    }
                    self.ctas[c].warps[w].informed = informed;
                }
            }
        }
        Ok(())
    }

    // --- asynchronous engines -----------------------------------------------------------------

    fn tma_load(
        &mut self,
        place: (usize, usize, usize),
        pc: usize,
        dst: &Addr<u32>,
        map: u32,
        coords: &[Operand<u32>],
        bar: &Addr<u32>,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let map = self.known(self.ctas[c].warps[w].get(map, lane), "a tensor map")?;
        let index = (map ^ PARAM_BASE) >> PARAM_SHIFT;
        let box_bytes = match self.launch.params.get(index as usize) {
            Some((_, ParamValue::TensorMap { box_bytes })) => *box_bytes,
            _ => return Err("the tensor map is not a tensor-map parameter".into()),
        };
        for coord in coords {
            self.known_operand(place, coord, "a tile coordinate")?;
        }
        let at = self.shared_addr(place, dst)?;
        self.check_aligned(at, 128)?;
        let bar = self.shared_addr(place, bar)?;
        let by = self.agent(c, w, lane, Proxy::Async);
        let index = self.visible_barrier(c, by, bar)?;
        self.note_load(place, pc, index, (at, box_bytes))?;
        let event = self.phase_event(index);
        self.shared_write(c, by, (at, box_bytes), event, None, |_| Val::unknown(pc))?;
        self.deliver(c, by, bar, box_bytes)?;
        Ok(())
    }

    /// `tcgen05.mma`: both factors out of the shared memory of every CTA in the group, the product
    /// into their tensor memory.
    fn tensor_product(
        &mut self,
        place: (usize, usize, usize),
        inst: &PtxInst<u32>,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let PtxInst::Tcgen05Mma { group, kind, dst, a, b, idesc, scales, accumulate } = inst else {
            return Err("is not a tensor product".into());
        };
        let ctas = match group {
            1 => c..c + 1,
            _ if self.ctas.len() == 2 => 0..2,
            _ => return Err("cta_group::2 needs a cluster of 2 CTAs".into()),
        };
        let warp = &self.ctas[c].warps[w];
        let idesc = self.known(warp.get(*idesc, lane), "an instruction descriptor")?;
        let a = self.known(warp.get(*a, lane), "a matrix descriptor")?;
        let b = self.known(warp.get(*b, lane), "a matrix descriptor")?;
        let (bits, rows) = match kind {
            Tcgen05Kind::F16 => (16, idesc >> 24 & 0x1f),
            Tcgen05Kind::Tf32 => (32, idesc >> 24 & 0x1f),
            Tcgen05Kind::F8f6f4 => (8, idesc >> 24 & 0x1f),
            Tcgen05Kind::Mxf8f6f4 => (8, (idesc >> 27 & 3) * 8),
            Tcgen05Kind::Mxf4 | Tcgen05Kind::Mxf4Nvf4 => (4, (idesc >> 27 & 3) * 8),
        };
        let m = rows as u32 * 16;
        let n = (idesc >> 17 & 0x3f) as u32 * 8;
        // Every product consumes 32 bytes of K; a pair of CTAs supplies half of M and N each.
        let k = 256 / bits;
        let (event, queue) = self.product_event(c, w);
        let by = Agent { queue: Some(queue), ..self.agent(c, w, lane, Proxy::Tensor) };
        let mut spans = matrix_spans(a, m / group, k, bits, idesc >> 15 & 1 == 1);
        spans.extend(matrix_spans(b, n / group, k, bits, idesc >> 16 & 1 == 1));
        let accumulates = self.operand(c, w, lane, accumulate)?;
        let to = self.shared_addr(place, dst)?;
        let mut causes = Vec::new();
        for cta in ctas {
            for &(at, bytes) in &spans {
                causes.extend(self.shared_causes(cta, &[(at, bytes)], false)?);
                self.shared_read(cta, by, at, bytes, event)?;
            }
            for scale in scales.iter().flat_map(|s| s.iter()) {
                let at = self.shared_addr(place, scale)?;
                let cells = self.cells(cta, at, 1, None)?;
                causes.extend(self.tmem_causes(cta, &cells, false, queue));
                self.tmem_operand(cta, by, &cells, event)?;
            }
            let cells = self.cells(cta, to, n, None)?;
            let restarts = accumulates == Val::known(0);
            causes.extend(self.tmem_causes(cta, &cells, restarts, queue));
            if restarts {
                self.tmem_restart(cta, by, &cells);
            } else {
                self.tmem_operand(cta, by, &cells, event)?;
            }
            self.tmem_write(cta, by, &cells, event)?;
        }
        self.note_product(place, &causes);
        Ok(())
    }

    /// `tcgen05.cp` of one 32x128b block of scales: 512 bytes into 4 columns (both CTAs on `cta_group::2`).
    fn copy_scales(
        &mut self,
        place: (usize, usize, usize),
        group: u32,
        dst: &Addr<u32>,
        src: u32,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let ctas = match group {
            1 => c..c + 1,
            _ if self.ctas.len() == 2 => 0..2,
            _ => return Err("cta_group::2 needs a cluster of 2 CTAs".into()),
        };
        let desc = self.known(self.ctas[c].warps[w].get(src, lane), "a matrix descriptor")?;
        let (event, queue) = self.product_event(c, w);
        let by = Agent { queue: Some(queue), ..self.agent(c, w, lane, Proxy::Tensor) };
        let from = ((desc & 0x3fff) << 4) as u32;
        let dst_at = self.shared_addr(place, dst)?;
        let mut causes = Vec::new();
        for cta in ctas {
            causes.extend(self.shared_causes(cta, &[(from, 512)], false)?);
            self.shared_read(cta, by, from, 512, event)?;
            let cells = self.cells(cta, dst_at, 4, None)?;
            causes.extend(self.tmem_causes(cta, &cells, true, queue));
            self.tmem_write(cta, by, &cells, event)?;
        }
        self.note_product(place, &causes);
        Ok(())
    }

    /// `tcgen05.commit`: each named barrier's current phase now proves all the lane's products so far done.
    fn commit_products(
        &mut self,
        place: (usize, usize, usize),
        bar: &Addr<u32>,
        peers: Option<&Operand<u32>>,
    ) -> Step<()> {
        let (c, w, lane) = place;
        let at = self.shared_addr(place, bar)?;
        let peers = match peers {
            Some(mask) => self.known_operand(place, mask, "a CTA mask")?,
            None => 1 << c,
        };
        if peers == 0 || peers >> self.ctas.len() != 0 {
            return Err(format!(
                "CTA mask {peers:#x} names CTAs outside the cluster of {}",
                self.ctas.len()
            ));
        }
        let by = self.agent(c, w, lane, Proxy::Async);
        let mut clock = self.release(c, w, 1 << lane);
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
        }
        raise(&mut clock.sync, comp, self.ctas[c].warps[w].commits);
        for cta in (0..self.ctas.len()).filter(|cta| peers >> cta & 1 == 1) {
            let index = self.visible_barrier(cta, by, at)?;
            self.arrive(index, 1, 0, &clock)?;
        }
        Ok(())
    }
}

/// Values of `bits` bits each side by side, the first lowest.
fn packed(parts: impl Iterator<Item = Val>, bits: u32) -> Val {
    let mut out = Val::known(0);
    for (i, part) in parts.enumerate() {
        out.bits |= (part.bits & ((1u64 << bits) - 1)) << (bits * i as u32);
        out.by = out.by.max(part.by);
    }
    if out.is_known() { out } else { Val { bits: ANYTHING, by: out.by } }
}

/// Word `word` of a store of `vals`, `bytes` each, at shared byte `at`, in its place in the word.
fn store_word(vals: &[Val], bytes: u32, at: u32, word: usize) -> Val {
    let shifted = |val: Val, by: u32| {
        if val.is_known() { Val::known(val.bits << by & 0xffff_ffff) } else { val }
    };
    match bytes {
        4 => vals[word],
        8 | 16 => {
            let words = bytes as usize / 4;
            let val = vals[word / words];
            match (val.is_known(), word % words) {
                (true, at @ (0 | 1)) => Val::known(val.bits >> (32 * at) & 0xffff_ffff),
                (true, _) => Val::known(0),
                (false, _) => Val { bits: ANYTHING, by: val.by },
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
fn load_word(smem: &Memory, at: u32, bytes: u32) -> Val {
    let low = smem[at as usize / 4].val;
    match bytes {
        4 => low,
        1 | 2 => {
            let mask = (1u64 << (8 * bytes)) - 1;
            if low.is_known() {
                Val::known(low.bits >> (8 * (at % 4)) & mask)
            } else {
                Val::within(0, mask, low.by)
            }
        }
        _ => packed([low, smem[at as usize / 4 + 1].val].into_iter(), 32),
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
        return Val { bits: ANYTHING, by };
    }
    let mask = (0..4).filter(|b| touched >> b & 1 == 1).fold(0u64, |m, b| m | 0xff << (8 * b));
    Val::known(old.bits & !mask | new.bits & mask)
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

/// The shared-memory `(start, bytes)` spans a matrix descriptor covers for `mn` rows (of M or N) by
/// `k` elements. Swizzling permutes bytes only inside 8 rows of one atom, so each span is a whole
/// number of those.
fn matrix_spans(desc: u64, mn: u32, k: u32, bits: u32, mn_major: bool) -> Vec<(u32, u32)> {
    let field = |low: u32| ((desc >> low & 0x3fff) << 4) as u32;
    let (start, leading, stride) = (field(0), field(16), field(32));
    let width = match desc >> 62 {
        0 => 16u32,
        1 => 128,
        2 => 64,
        _ => 32,
    };
    let (rows, row_bytes) = if mn_major { (k, mn * bits / 8) } else { (mn, k * bits / 8) };
    let start = if width == 16 { start } else { start / width * width };
    let mut spans = Vec::new();
    for column in 0..row_bytes.div_ceil(width) {
        for block in 0..rows.div_ceil(8) {
            let at = start + column * leading + block * stride;
            match spans.last_mut() {
                Some((from, bytes)) if *from + *bytes == at => *bytes += 8 * width,
                _ => spans.push((at, 8 * width)),
            }
        }
    }
    spans
}
