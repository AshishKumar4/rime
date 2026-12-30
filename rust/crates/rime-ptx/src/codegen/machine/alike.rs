//! Turns of a loop that do what the turn before them did, at places moved by as much, taken at once
//! (`#![forbid(unsafe_code)]`).
//!
//! An innermost loop, its branch back its last statement and none before it but branches out of it, that computes,
//! loads from global memory and stores to it and nothing else, and whose guards and addresses are made of what each
//! turn moves by as much as the one before (sums, and products by numbers that stay as they are) and of nothing it
//! loads, does in every turn what the last did until a comparison it decides by turns, or a number it decides by passes
//! its type's end. The turns up to there are taken at once ([`Machine::take_alike_turns`]): what decides in each is
//! where the first two put it, which a turn computed at the last of them shows; each load or store reaches one buffer
//! from the first of its places to the last, which are checked; what it reads of scratch, and what a store writes, is
//! noted turn by turn as a run of each turn would; and what the loop computes of data, which nothing anywhere decides
//! by, is some written value. A follower, whose registers are each the leader's but for one number, is as far from
//! it in what each statement of a turn makes as the leader's turn computed again with its numbers shows; where that is
//! so alike in the first two turns, and its truths are the leader's, its turns are the leader's moved by as much, and
//! where none of its comparisons comes out otherwise in them and each of its loads and stores reaches the buffer the
//! leader's does, it follows. The turn that differs runs as any, and the turns after it are taken again where they are
//! alike.

use super::values::{LANES, Out, Regs, Val, lanes};
use super::{Launch, Machine, Program, ScratchUse, loaded, reg_of};
use crate::codegen::inst::{PtxInst, ScalarOp, Space};
use crate::codegen::pipeline::Loop;

/// A statement of a loop, as a turn of it is computed, by the registers it names.
enum Step {
    /// It makes what decides in `dst`, of `bits` (1 for a truth); a comparison reads its operands as numbers of `compared`.
    /// What it makes is row `made` of a turn's, and what a comparison compares row `compares`.
    Decides { op: ScalarOp, dst: u32, srcs: Vec<u32>, bits: u32, compared: Option<(u32, bool)>, made: usize, compares: Option<usize> },
    /// It makes data in `dst`, which is written where all it reads is.
    Data { dst: u32, srcs: Vec<u32> },
    /// It loads data from global memory, at the places of row `at` of a turn's.
    Load { dst: Vec<u32>, base: u32, offset: i64, bytes: u32, at: usize },
    /// It stores `srcs` to global memory, `bytes` in all, at the places of row `at`.
    Store { srcs: Vec<u32>, base: u32, offset: i64, bytes: u32, at: usize },
    /// A branch out of the loop, which no lane takes in a turn alike the others.
    Leave,
    /// The branch back.
    Back,
}

/// A loop whose alike turns can be taken at once.
pub(super) struct Alike {
    /// Its place among [`Program::loops`].
    nth: usize,
    first: usize,
    last: usize,
    /// The registers it writes.
    made: Vec<u32>,
    /// Of those, the ones that decide which turn it is as each begins: what decides that a turn reads before it writes
    /// in every lane.
    carried: Vec<u32>,
    /// Of `made`, those that nothing decides by, anywhere.
    data: Vec<u32>,
    /// What it reads and does not write.
    stays: Vec<u32>,
    /// Its statements, and the guard of each.
    steps: Vec<(Step, Option<(u32, bool)>)>,
    /// How many rows a turn has of what statements make, of what comparisons compare, and of places reached.
    rows: [usize; 3],
}

/// What decides in a turn: of each statement of the loop, the lanes its guard lets pass; of each that makes what decides,
/// what it makes; of each comparison, what it compares; of each load and store, the places it reaches; what decides as
/// the next turn begins; and what each register the loop makes that decides holds as it ends, where that is known.
struct Turn {
    passes: Vec<u32>,
    made: Vec<Option<[u64; LANES]>>,
    compared: Vec<Option<[[u64; LANES]; 2]>>,
    at: Vec<Option<[u64; LANES]>>,
    next: Vec<[u64; LANES]>,
    end: Vec<Option<[u64; LANES]>>,
}

/// How far a follower is from the leader in a turn, in each lane, in all of [`Turn`] but its truths.
struct Apart {
    made: Vec<Option<[u64; LANES]>>,
    compared: Vec<Option<[[u64; LANES]; 2]>>,
    at: Vec<Option<[u64; LANES]>>,
    next: Vec<[u64; LANES]>,
    end: Vec<Option<[u64; LANES]>>,
}

/// `a` less `b`, and plus, in each lane.
fn less(a: &[u64; LANES], b: &[u64; LANES]) -> [u64; LANES] {
    std::array::from_fn(|lane| a[lane].wrapping_sub(b[lane]))
}
fn plus(a: &[u64; LANES], b: &[u64; LANES]) -> [u64; LANES] {
    std::array::from_fn(|lane| a[lane].wrapping_add(b[lane]))
}

impl Apart {
    /// How far `theirs` is from `ours`, the same turn of two runs that pass the same statements in it.
    fn between(theirs: &Turn, ours: &Turn) -> Option<Self> {
        let rows = |theirs: &[Option<[u64; LANES]>], ours: &[Option<[u64; LANES]>]| -> Option<Vec<Option<[u64; LANES]>>> {
            let each = theirs.iter().zip(ours).map(|pair| match pair {
                (Some(theirs), Some(ours)) => Some(Some(less(theirs, ours))),
                (None, None) => Some(None),
                _ => None,
            });
            each.collect()
        };
        let compared = theirs.compared.iter().zip(&ours.compared).map(|pair| match pair {
            (Some([a, b]), Some([c, d])) => Some(Some([less(a, c), less(b, d)])),
            (None, None) => Some(None),
            _ => None,
        });
        Some(Self {
            made: rows(&theirs.made, &ours.made)?,
            compared: compared.collect::<Option<_>>()?,
            at: rows(&theirs.at, &ours.at)?,
            next: theirs.next.iter().zip(&ours.next).map(|(theirs, ours)| less(theirs, ours)).collect(),
            end: theirs.end.iter().zip(&ours.end).map(|(&theirs, &ours)| theirs.zip(ours).map(|(theirs, ours)| less(&theirs, &ours))).collect(),
        })
    }

    /// No further in anything than `ours`, of which turn it is.
    fn none(ours: &Turn) -> Self {
        let zero = |rows: &[Option<[u64; LANES]>]| rows.iter().map(|&row| row.map(|_| [0; LANES])).collect();
        Self {
            made: zero(&ours.made),
            compared: ours.compared.iter().map(|&compared| compared.map(|_| [[0; LANES]; 2])).collect(),
            at: zero(&ours.at),
            next: vec![[0; LANES]; ours.next.len()],
            end: zero(&ours.end),
        }
    }
}

/// How a warp fared taking a loop's turns at once.
#[derive(Clone, Copy, Default)]
pub(super) struct Tries {
    /// Its turns are never alike in this warp.
    refused: bool,
    /// The arrivals at its start to let pass before trying again, and the tries in a row that came to nothing: each
    /// such waits twice as long as the one before, so that what tries cost stays the log of the turns.
    wait: u32,
    misses: u32,
}

/// The turns a try computes: the first two, and the last.
const COMPUTED: u64 = 3;

/// Where a load or store of a loop reaches: statement `nth`, whose places are row `at`, of `bytes` at once in `buffer`;
/// a store says whether it stores one value.
#[derive(Clone, Copy, PartialEq)]
struct Reached {
    nth: usize,
    at: usize,
    buffer: usize,
    bytes: u32,
    store: Option<bool>,
}

/// The place a lane reaches at `turn`, of those at the first two.
fn at_turn(first: &[u64; LANES], second: &[u64; LANES], turn: u64) -> [u64; LANES] {
    std::array::from_fn(|lane| first[lane].wrapping_add(second[lane].wrapping_sub(first[lane]).wrapping_mul(turn)))
}

/// Why turns are not taken at once: for now, or ever.
enum Refused {
    Now,
    Ever,
}

/// Of each register, whether some guard, branch, address, lane read from, or statement other than one that moves
/// values reads it, or reads what is made of it. Values computed, packed, shuffled, multiplied as matrices, stored or
/// added to memory decide nothing by being so: only where what is made of them does.
fn deciding(program: &Program<'_>) -> Vec<bool> {
    let mut decides = vec![false; program.n_regs];
    let mut todo: Vec<u32> = Vec::new();
    let mut writers: Vec<Vec<usize>> = vec![Vec::new(); program.n_regs];
    for (pc, op) in program.ops.iter().enumerate() {
        op.defs.iter().for_each(|reg| writers[*reg as usize].push(pc));
        todo.extend(op.guard.as_ref().map(|guard| guard.pred));
        match &op.inst {
            PtxInst::Scalar { .. } | PtxInst::Pack { .. } | PtxInst::Unpack { .. } | PtxInst::MmaSync { scales: None, .. } => {}
            PtxInst::Load { addr, .. }
            | PtxInst::Store { addr, .. }
            | PtxInst::LdMatrix { addr, .. }
            | PtxInst::StMatrix { addr, .. }
            | PtxInst::RedGlobal { addr, .. }
            | PtxInst::AtomSharedAddU32 { addr, .. }
            | PtxInst::AtomGlobalAddU32 { addr, .. }
            | PtxInst::AtomGlobalCas { addr, .. } => todo.push(reg_of(&addr.base)),
            PtxInst::Shfl { lane, limit, mask, .. } => todo.extend([lane, limit, mask].map(reg_of)),
            _ => todo.extend(&op.uses),
        }
    }
    while let Some(reg) = todo.pop() {
        if std::mem::replace(&mut decides[reg as usize], true) {
            continue;
        }
        for &pc in &writers[reg as usize] {
            let op = &program.ops[pc];
            todo.extend(&op.uses);
            todo.extend(op.guard.as_ref().map(|guard| guard.pred));
        }
    }
    decides
}

/// The bits of what `op` makes, of a register that decides: of those whose turns move it by as much as the turn
/// before, sums and copies, choices between such, comparisons and their truths, and products by a number that stays
/// as it is (`stays`); nothing else.
fn width(op: ScalarOp, srcs: &[u32], stays: &dyn Fn(u32) -> bool) -> Option<u32> {
    use ScalarOp::*;
    let one_moves = || srcs.iter().take(2).filter(|reg| !stays(**reg)).count() <= 1;
    match op {
        MovPred | AndPred | OrPred | NotPred | XorPred => Some(1),
        _ if compared(op).is_some() => Some(1),
        MovB32 | MovS32 | MovU32 | AddU32 | SubU32 | SelpB32 | SelpU32 | CvtU32U64 => Some(32),
        MovB64 | MovU64 | AddU64 | SubU64 | SelpB64 | CvtU64U32 | CvtaGlobalU64 => Some(64),
        MulLoU32 | MadLoU32 if one_moves() => Some(32),
        MulLoU64 | MadLoU64 | MulWideU32 | MadWideU32 if one_moves() => Some(64),
        ShlB32 if stays(srcs[1]) => Some(32),
        ShlB64 if stays(srcs[1]) => Some(64),
        _ => None,
    }
}

/// How a comparison reads its operands: their bits, and whether as signed numbers.
fn compared(op: ScalarOp) -> Option<(u32, bool)> {
    use ScalarOp::*;
    match op {
        SetpEqU32 | SetpGeU32 | SetpGtU32 | SetpLeU32 | SetpLtU32 | SetpNeU32 => Some((32, false)),
        SetpEqS32 | SetpGeS32 | SetpGtS32 | SetpLeS32 | SetpLtS32 => Some((32, true)),
        SetpEqU64 | SetpGeU64 | SetpGtU64 | SetpLeU64 | SetpLtU64 | SetpNeU64 => Some((64, false)),
        SetpGeS64 | SetpGtS64 | SetpLeS64 | SetpLtS64 => Some((64, true)),
        _ => None,
    }
}

/// What a comparison `op` is of the difference of its operands.
fn holds(op: ScalarOp) -> fn(i128) -> bool {
    use ScalarOp::*;
    match op {
        SetpEqS32 | SetpEqU32 | SetpEqU64 => |d| d == 0,
        SetpNeU32 | SetpNeU64 => |d| d != 0,
        SetpLtS32 | SetpLtU32 | SetpLtS64 | SetpLtU64 => |d| d < 0,
        SetpLeS32 | SetpLeU32 | SetpLeS64 | SetpLeU64 => |d| d <= 0,
        SetpGtS32 | SetpGtU32 | SetpGtS64 | SetpGtU64 => |d| d > 0,
        _ => |d| d >= 0,
    }
}

/// The loops of `program` whose alike turns can be taken at once, by their first statement.
pub(super) fn find(program: &Program<'_>) -> Vec<Option<Box<Alike>>> {
    let mut found: Vec<Option<Box<Alike>>> = (0..program.ops.len()).map(|_| None).collect();
    if program.loops.is_empty() {
        return found;
    }
    let decides = deciding(program);
    for (nth, &Loop { first, last }) in program.loops.iter().enumerate() {
        if let Some(alike) = of_loop(program, &decides, nth, Loop { first, last }) {
            found[first] = Some(Box::new(alike));
        }
    }
    found
}

/// The loop `nth` of `program`, where its alike turns can be taken at once.
fn of_loop(program: &Program<'_>, decides: &[bool], nth: usize, this: Loop) -> Option<Alike> {
    let Loop { first, last } = this;
    let inner = program.loops.iter().any(|other| *other != this && first <= other.first && other.last <= last);
    let latch = &program.ops[last];
    let back = matches!(latch.inst, PtxInst::Bra { .. }) && latch.target == first;
    if inner || !back || latch.repeats != Some(nth) {
        return None;
    }
    let ops = &program.ops[first..=last];
    let mut made: Vec<u32> = ops.iter().flat_map(|op| op.defs.iter().copied()).collect();
    made.sort_unstable();
    made.dedup();
    let is_made = |reg: u32| made.binary_search(&reg).is_ok();
    let mut steps = Vec::with_capacity(ops.len());
    let mut rows = [0usize; 3];
    let mut row = |kind: usize| {
        rows[kind] += 1;
        rows[kind] - 1
    };
    for (at, op) in ops.iter().enumerate() {
        let guard = op.guard.as_ref().map(|guard| (guard.pred, guard.negated));
        let step = match &op.inst {
            _ if at + 1 == ops.len() => Step::Back,
            PtxInst::Bra { .. } if op.target > last && op.guard.is_some() => Step::Leave,
            PtxInst::Scalar { op: scalar, dst, .. } if op.plain && op.repeats.is_none() => {
                if decides[*dst as usize] {
                    let bits = width(*scalar, &op.srcs, &|reg| !is_made(reg))?;
                    let compares = compared(*scalar).map(|_| row(1));
                    Step::Decides { op: *scalar, dst: *dst, srcs: op.srcs.clone(), bits, compared: compared(*scalar), made: row(0), compares }
                } else {
                    Step::Data { dst: *dst, srcs: op.srcs.clone() }
                }
            }
            // What decides is made of nothing loaded.
            PtxInst::Load { space: Space::Global, ty, dst, addr } if op.plain && op.repeats.is_none() => {
                if dst.iter().any(|reg| decides[*reg as usize]) {
                    return None;
                }
                Step::Load { dst: dst.clone(), base: reg_of(&addr.base), offset: addr.offset, bytes: ty.bytes(), at: row(2) }
            }
            PtxInst::Store { space: Space::Global, ty, addr, src: values } if op.plain => Step::Store {
                srcs: values.iter().map(reg_of).collect(),
                base: reg_of(&addr.base),
                offset: addr.offset,
                bytes: ty.bytes() * values.len() as u32,
                at: row(2),
            },
            _ => return None,
        };
        steps.push((step, guard));
    }
    // A loop that never ends is no loop of alike turns.
    if latch.guard.is_none() && !steps.iter().any(|(step, _)| matches!(step, Step::Leave)) {
        return None;
    }
    // What decides that a turn reads before it writes it in every lane.
    let (mut carried, mut whole) = (Vec::new(), Vec::new());
    for op in ops {
        for &reg in op.uses.iter().chain(op.guard.as_ref().map(|guard| &guard.pred)) {
            if is_made(reg) && decides[reg as usize] && !whole.contains(&reg) && !carried.contains(&reg) {
                carried.push(reg);
            }
        }
        if op.guard.is_none() {
            whole.extend(op.defs.iter().copied());
        }
    }
    // A lane not covered by a write retains its incoming value, even
    // when the first read of that value occurs after the loop.
    for &reg in &made {
        if decides[reg as usize] && !whole.contains(&reg) && !carried.contains(&reg) {
            carried.push(reg);
        }
    }
    let data = made.iter().copied().filter(|reg| !decides[*reg as usize]).collect();
    let mut stays: Vec<u32> = ops.iter()
        .flat_map(|op| op.uses.iter().copied().chain(op.guard.as_ref().map(|g| g.pred)))
        .filter(|reg| !is_made(*reg))
        .collect();
    stays.sort_unstable();
    stays.dedup();
    Some(Alike { nth, first, last, made, carried, data, stays, steps, rows })
}

/// What `val` is as a number of `bits`, as signed or not.
fn number(val: u64, bits: u32, signed: bool) -> i128 {
    let low = if bits == 64 { val } else { val & ((1 << bits) - 1) };
    if signed && low >> (bits - 1) & 1 == 1 { i128::from(low) - (1i128 << bits) } else { i128::from(low) }
}

/// The first turn from 0 at which `from + turn * by` leaves `low..high`, if it does.
fn leaves(from: i128, by: i128, (low, high): (i128, i128)) -> Option<u64> {
    let turns = match by.signum() {
        1 => (high - from + by - 1) / by,
        -1 => (from - low) / -by + 1,
        _ => return None,
    };
    u64::try_from(turns.max(0)).ok()
}

/// The first turn from 0 at which `holds` of `from + turn * by` comes out otherwise than at turn 0. The difference
/// passes 0 once and is 0 at most once, and at those places alone can a comparison of it with 0 turn.
fn flips(from: i128, by: i128, holds: fn(i128) -> bool) -> Option<u64> {
    if by == 0 {
        return None;
    }
    let now = holds(from);
    let flipped = |turn: u64| (turn > 0 && holds(from + i128::from(turn) * by) != now).then_some(turn);
    let earlier = |a: Option<u64>, b: Option<u64>| match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let mut first = flipped(1);
    if (from > 0 && by < 0) || (from < 0 && by > 0) {
        let to_zero = from.unsigned_abs().div_ceil(by.unsigned_abs());
        for turn in [to_zero.saturating_sub(1), to_zero, to_zero + 1] {
            first = earlier(first, u64::try_from(turn).ok().and_then(flipped));
        }
    }
    first
}

impl Machine<'_> {
    /// Takes at once, where the lanes `mask` of warp `w` of CTA `c` are all of it and stand at the start of `alike`,
    /// the turns from there that do what the first does: see the module's comment. Nothing changes where they cannot be.
    pub(super) fn take_alike_turns(&mut self, (c, w): (usize, usize), mask: u32, alike: &Alike) {
        let counting = self.tally.is_some() || self.numbers.is_some();
        let warp = &mut self.ctas[c].warps[w];
        let busy = mask != warp.live || warp.parked != 0 || warp.n_busy != 0;
        let tries = &mut warp.alike_tries[alike.nth];
        if tries.refused || counting || busy {
            return;
        }
        if tries.wait > 0 {
            tries.wait -= 1;
            return;
        }
        let tried = self.alike_turns((c, w), mask, alike);
        let tries = &mut self.ctas[c].warps[w].alike_tries[alike.nth];
        match tried {
            Ok(()) => tries.misses = 0,
            Err(Refused::Now) => {
                tries.misses = tries.misses.saturating_add(1);
                tries.wait = 2u32.saturating_pow(tries.misses) - 1;
            }
            Err(Refused::Ever) => tries.refused = true,
        }
    }

    fn alike_turns(&mut self, (c, w): (usize, usize), mask: u32, alike: &Alike) -> Result<(), Refused> {
        let program = self.program;
        if program.ops[alike.first..=alike.last].iter().any(|op| self.check_declared(op).is_err()) {
            return Err(Refused::Ever);
        }
        let ours = &self.ctas[c].warps[w].regs;
        let start: Vec<[u64; LANES]> = alike.carried.iter().map(|reg| ours.known_row(*reg, mask)).collect::<Option<_>>().ok_or(Refused::Ever)?;
        // The turns are computed in registers of their own, which hold where the last of them leaves the warp.
        let mut regs = ours.clone();
        // Followers are as far from the leader in what each register holds as the first turn ends.
        let followed = self.followers.on != 0;
        let first = turn(&mut regs, mask, alike, &start, followed)?;
        let second = turn(&mut regs, mask, alike, &first.next, false)?;
        let latch = alike.last - alike.first;
        if first.passes != second.passes || first.passes[latch] != mask {
            return Err(Refused::Now);
        }
        // How far each number that decides moves in a turn, which the second turn moves it by again.
        let by: Vec<[u64; LANES]> = first.next.iter().zip(&start).map(|(next, from)| less(next, from)).collect();
        if second.next.iter().zip(&first.next).zip(&by).any(|((next, from), by)| less(next, from) != *by) {
            return Err(Refused::Ever);
        }
        let runaway = self.runaway.saturating_sub(self.ctas[c].warps[w].steps) / (latch as u64 + 1);
        let turns = Self::alike_for(alike, (&first, &second), None).min(runaway);
        // Fewer than it computes cost more taken at once than run.
        if turns <= COMPUTED {
            return Err(Refused::Now);
        }
        // The last of them, computed: what decides is where the first two put it.
        let before_last: Vec<[u64; LANES]> = start
            .iter()
            .zip(&by)
            .map(|(start, by)| std::array::from_fn(|lane| start[lane].wrapping_add(by[lane].wrapping_mul(turns - 1))))
            .collect();
        let last = turn(&mut regs, mask, alike, &before_last, false)?;
        if last.passes != first.passes || !moved_alike((&first, &second, &last), turns - 1, mask) {
            return Err(Refused::Ever);
        }
        let reaches = self.reaches_alike(alike, (&first, &second, &last), (self.launch, None)).ok_or(Refused::Ever)?;
        // Followers whose turns are the leader's moved by as much, alike as long and reaching what the leader's reach,
        // follow on; the rest leave.
        let comp = self.warp_comp(c, w) as usize;
        let ours = &self.ctas[c].warps[w].regs;
        let mut follow = Vec::new();
        for run in self.followers.following() {
            let apart = |reg: u32| self.followers.apart(comp, reg, mask, run);
            let launch = self.followers.launch_of(run);
            let theirs = Self::apart_in(ours, mask, alike, (&start, &first), &apart).filter(|by| {
                let turns3 = (&first, &second, &last);
                let reached = self.reaches_alike(alike, turns3, (launch, Some(by))).is_some_and(|theirs| theirs == reaches);
                // As far in each register that decides as one number, which is all the follower can be.
                let one_each = alike.made.iter().zip(&by.end).all(|(reg, shift)| {
                    alike.data.binary_search(reg).is_ok() || shift.is_some_and(|apart| {
                        lanes(mask).all(|lane| apart[lane] == apart[mask.trailing_zeros() as usize])
                    })
                });
                one_each && reached && Self::alike_for(alike, (&first, &second), Some(by)) >= turns
            });
            match theirs {
                Some(by) if reaches.iter().all(|reach| {
                    let mask = first.passes[reach.nth];
                    by.at[reach.at].is_some_and(|shifts| {
                        let used = if reach.store.is_some() { ScratchUse::Write } else { ScratchUse::Read };
                        lanes(mask).all(|lane| self.followers.translated(run, reach.buffer, shifts[lane], used))
                    })
                }) => follow.push((run, by)),
                _ => self.followers.keep(self.followers.on & !(1 << run)),
            }
        }
        // What a run of all of them would have noted: of loads, the buffers they move; of scratch they read, and of
        // stores, each turn's places.
        let mut moves = Vec::with_capacity(reaches.len());
        for &reached in &reaches {
            moves.push((reached, first.at[reached.at].zip(second.at[reached.at]).ok_or(Refused::Ever)?));
        }
        for &(Reached { nth, buffer, bytes, store, .. }, (from, then)) in &moves {
            let pc = alike.first + nth;
            if store.is_none() && !self.launch.buffers[buffer].async_rows {
                self.ragged_loads.insert(pc);
            }
            self.pc = pc as u32;
            self.note_move(buffer, bytes);
            if store.is_none() && self.launch.buffers[buffer].is_scratch {
                for turn in 0..turns {
                    self.note_scratch_reach(buffer, first.passes[nth], &at_turn(&from, &then, turn), bytes, ScratchUse::Read);
                }
            }
        }
        let stores: Vec<_> = moves.iter().filter(|(reached, _)| reached.store.is_some()).collect();
        let laps = self.ctas[c].warps[w].laps[alike.nth];
        for turn in 0..if stores.is_empty() { 0 } else { turns } {
            self.ctas[c].warps[w].laps[alike.nth] = laps + turn as u32;
            for &&(Reached { nth, at: row, buffer, bytes, store }, (from, then)) in &stores {
                let (pc, passes, at) = (alike.first + nth, first.passes[nth], at_turn(&from, &then, turn));
                self.pc = pc as u32;
                if self.launch.buffers[buffer].is_scratch {
                    self.note_scratch_reach(buffer, passes, &at, bytes, ScratchUse::Write);
                }
                self.mark(buffer, passes, &at, bytes);
                let stored = self.note_global_stores((c, w), &program.ops[pc], passes, Some(&at), (bytes, store == Some(true)));
                for (run, by) in &follow {
                    let Some(apart) = &by.at[row] else { continue };
                    self.followers.stored(self.coverage, (*run, comp, passes), (buffer, bytes), (&plus(&at, apart), &at), stored);
                }
            }
        }
        self.ctas[c].warps[w].laps[alike.nth] = laps;
        for (nth, passes) in first.passes.iter().enumerate() {
            if *passes != 0 {
                self.coverage.executed[alike.first + nth] = true;
            }
        }
        self.coverage.alike_turns += turns;
        // The warp's registers are where the last of the turns left them; each follower, as far from them in each that
        // decides as in the first turn, and in data, holds what the leader does.
        let warp = &mut self.ctas[c].warps[w];
        warp.regs = regs;
        warp.laps[alike.nth] += turns as u32;
        warp.steps += turns * (latch as u64 + 1);
        warp.define(&alike.made);
        for (at, &reg) in alike.made.iter().enumerate() {
            if alike.data.binary_search(&reg).is_ok() {
                self.followers.same(comp, reg, mask);
                continue;
            }
            let mut runs = [0u64; u64::BITS as usize];
            for (run, by) in &follow {
                runs[*run] = by.end[at].as_ref().expect("a known difference for each deciding register")
                    [mask.trailing_zeros() as usize];
            }
            self.followers.wrote_apart(comp, reg, mask, |run| runs[run]);
        }
        Ok(())
    }

    /// How far a follower, whose registers are as far from the leader's, `ours`, as `apart` says, is from it in the
    /// leader's turns from `start` on, of which `first` is the first: its own first turn, computed in registers of its
    /// own, where it passes the same statements, holds the leader's truths and the factors that moving numbers are
    /// multiplied by, and ends it as far in what decides which turn it is as it began. Then sums, copies and choices made
    /// alike keep it as far in every turn as in the first. One that holds what the leader does in all the loop reads is
    /// no further in any.
    fn apart_in(
        ours: &Regs,
        mask: u32,
        alike: &Alike,
        (start, first): (&[[u64; LANES]], &Turn),
        apart: &dyn Fn(u32) -> Option<u64>,
    ) -> Option<Apart> {
        let moved: Vec<(u32, u64)> = alike.stays.iter().chain(&alike.carried).map(|reg| apart(*reg).map(|by| (*reg, by))).collect::<Option<_>>()?;
        if moved.iter().all(|(_, by)| *by == 0) {
            return Some(Apart::none(first));
        }
        let made = |reg: u32| alike.made.binary_search(&reg).is_ok();
        let none = |reg: u32| apart(reg) == Some(0);
        // A predicate that can still be live on entry must agree even
        // when some lanes write it conditionally later in the turn.
        let truth = |reg: u32| made(reg) && !alike.carried.contains(&reg) || none(reg);
        if !alike.steps.iter().all(|(step, guard)| Self::factors_alike(step, *guard, (&made, &none), &truth)) {
            return None;
        }
        let mut theirs = ours.clone();
        for &(reg, by) in moved.iter().filter(|(_, by)| *by != 0) {
            let row = theirs.known_row(reg, mask)?;
            lanes(mask).for_each(|lane| theirs.compute(lane, Val::known(row[lane].wrapping_add(by))));
            theirs.put(reg, mask, Out::Row);
        }
        let from: Vec<[u64; LANES]> = alike.carried.iter().map(|reg| theirs.known_row(*reg, mask)).collect::<Option<_>>()?;
        let one = turn(&mut theirs, mask, alike, &from, true).ok()?;
        if one.passes != first.passes {
            return None;
        }
        let by = Apart::between(&one, first)?;
        // Each truth that decides is the leader's.
        let truths = alike.steps.iter().enumerate().all(|(nth, (step, _))| match step {
            Step::Decides { bits: 1, made, .. } => {
                by.made[*made].is_none_or(|apart| lanes(first.passes[nth]).all(|lane| apart[lane] == 0))
            }
            _ => true,
        });
        let began: Vec<[u64; LANES]> = from.iter().zip(start).map(|(from, start)| less(from, start)).collect();
        (truths && by.next == began).then_some(by)
    }

    /// Whether `step`, guarded by `guard`, makes in each turn of a follower what the leader's does but for the same
    /// number, where the follower holds the leader's numbers in the registers `none` says: a truth its guard or choice
    /// reads that the loop does not make (one it makes is checked where it is made) is the leader's, and so is what
    /// multiplies or shifts a number the loop makes.
    fn factors_alike(
        step: &Step, guard: Option<(u32, bool)>, (made, none): (&dyn Fn(u32) -> bool, &dyn Fn(u32) -> bool),
        truth: &dyn Fn(u32) -> bool,
    ) -> bool {
        use ScalarOp::*;
        let guarded = guard.is_none_or(|(pred, _)| truth(pred));
        let Step::Decides { op, srcs, .. } = step else { return guarded };
        let pair = &srcs[..srcs.len().min(2)];
        guarded
            && match op {
                ShlB32 | ShlB64 => !made(srcs[0]) || none(srcs[1]),
                MulLoU32 | MadLoU32 | MulLoU64 | MadLoU64 | MulWideU32 | MadWideU32 => {
                    !pair.iter().any(|src| made(*src)) || pair.iter().filter(|src| !made(**src)).all(|src| none(*src))
                }
                SelpB32 | SelpU32 | SelpB64 => srcs.get(2).is_none_or(|pred| truth(*pred)),
                _ => true,
            }
    }

    /// How many turns from `first` do what it does, of a run as far from it as `by` says: until a comparison that decides
    /// comes out otherwise, a number that decides passes its type's end, or the loop ends. A run differs from these
    /// turns' only where it is somewhere else in them, and lanes that hold alike numbers turn alike.
    fn alike_for(alike: &Alike, (first, second): (&Turn, &Turn), by: Option<&Apart>) -> u64 {
        let zero = [0u64; LANES];
        let mut most = u64::MAX;
        for (nth, (step, _)) in alike.steps.iter().enumerate() {
            let Step::Decides { op, bits, compared, made, compares, .. } = step else { continue };
            let (Some(made0), Some(made1)) = (first.made[*made], second.made[*made]) else { continue };
            let made_by = by.and_then(|by| by.made[*made]);
            let compared_by = by.and_then(|by| compares.and_then(|row| by.compared[row]));
            let none = |row: &Option<[u64; LANES]>| row.is_none_or(|row| row == zero);
            if by.is_some() && none(&made_by) && compared_by.is_none_or(|[a, b]| a == zero && b == zero) {
                continue;
            }
            let made_by = made_by.unwrap_or(zero);
            let [a_by, b_by] = compared_by.unwrap_or([zero, zero]);
            let mut seen = None;
            for lane in lanes(first.passes[nth]) {
                let made = (made0[lane].wrapping_add(made_by[lane]), made1[lane].wrapping_sub(made0[lane]));
                let operands = |turn: &Turn| compares.and_then(|row| turn.compared[row]).map(|[a, b]| (a[lane], b[lane]));
                let pairs = (operands(first), operands(second));
                let shifted = pairs.0.map(|(a, b)| (a.wrapping_add(a_by[lane]), b.wrapping_add(b_by[lane])));
                let key = (made, shifted, pairs.1.zip(pairs.0).map(|((a1, b1), (a0, b0))| (a1.wrapping_sub(a0), b1.wrapping_sub(b0))));
                if seen == Some(key) {
                    continue;
                }
                seen = Some(key);
                // Where what it makes passes its type's end.
                if *bits > 1 {
                    let (from, by) = (number(made.0, *bits, false), number(made.1, *bits, true));
                    if let Some(turn) = leaves(from, by, (0, 1i128 << bits)) {
                        most = most.min(turn);
                    }
                }
                // Where a comparison comes out otherwise, or an operand passes the end of the numbers it reads them as.
                let (Some((bits, signed)), (Some((a0, b0)), Some((a_by, b_by)))) = (compared, (key.1, key.2)) else {
                    continue;
                };
                let range = if *signed { (-(1i128 << (bits - 1)), 1i128 << (bits - 1)) } else { (0, 1i128 << bits) };
                let mut moves = [(0i128, 0i128); 2];
                for (moved, (from, by)) in moves.iter_mut().zip([(a0, a_by), (b0, b_by)]) {
                    let (from, by) = (number(from, *bits, *signed), number(by, *bits, true));
                    if let Some(turn) = leaves(from, by, range) {
                        most = most.min(turn);
                    }
                    *moved = (from, by);
                }
                if let Some(turn) = flips(moves[0].0 - moves[1].0, moves[0].1 - moves[1].1, holds(*op)) {
                    most = most.min(turn);
                }
            }
        }
        most
    }

    /// Of each load and store that some lane takes in the turns from `first` to `last` of a run of `launch` as far from
    /// them as `by` says, its place in the loop, buffer and bytes, where each reaches one buffer, that it may write or
    /// that is not waiting to be zeroed, at places aligned to what it moves: else none.
    fn reaches_alike(
        &self,
        alike: &Alike,
        (first, second, last): (&Turn, &Turn, &Turn),
        (launch, by): (&Launch, Option<&Apart>),
    ) -> Option<Vec<Reached>> {
        let mut reaches = Vec::new();
        for (nth, (step, _)) in alike.steps.iter().enumerate() {
            let (bytes, store, at) = match step {
                Step::Load { dst, bytes, at, .. } => (bytes * dst.len() as u32, None, *at),
                Step::Store { srcs, bytes, at, .. } => (*bytes, Some(srcs.len() == 1), *at),
                _ => continue,
            };
            let passes = first.passes[nth];
            if passes == 0 {
                continue;
            }
            let shift = by.map_or(Some([0; LANES]), |by| by.at[at])?;
            let (from, then, to) = (plus(&first.at[at]?, &shift), plus(&second.at[at]?, &shift), plus(&last.at[at]?, &shift));
            let (mut low, mut high, mut apart) = (u64::MAX, 0u64, 0u64);
            let one = from[passes.trailing_zeros() as usize];
            // The first and last places bound each lane's, and where it is in the second, each turn's moves by.
            for lane in lanes(passes) {
                for at in [from[lane], then[lane], to[lane]] {
                    (low, high, apart) = (low.min(at), high.max(at), apart | at.wrapping_sub(one));
                }
            }
            let (buffer, _) = launch.place(low, bytes)?;
            let (end, _) = launch.place(high, bytes)?;
            let aligned = bytes.is_power_of_two() && (apart | one) & u64::from(bytes - 1) == 0;
            // A load of what this launch zeroes, or a store where it may not write, runs as any.
            let reachable = match store {
                None => self.unzeroed[buffer].is_none(),
                Some(_) => launch.buffers[buffer].writable,
            };
            if buffer != end || !aligned || !reachable {
                return None;
            }
            reaches.push(Reached { nth, at, buffer, bytes, store });
        }
        Some(reaches)
    }
}

/// The turn of `alike` that `regs`, a warp's, take from where they are, with what decides which turn it is set to
/// `start`: computed by the machine's own arithmetic, data unknown, and with `ends` what each register that decides
/// holds as it ends. None where what decides in it is unknown, or something it reads was never written.
fn turn(regs: &mut Regs, mask: u32, alike: &Alike, start: &[[u64; LANES]], ends: bool) -> Result<Turn, Refused> {
    for (&reg, row) in alike.carried.iter().zip(start) {
        lanes(mask).for_each(|lane| regs.compute(lane, Val::known(row[lane])));
        regs.put(reg, mask, Out::Row);
    }
    let [made, compared, reached] = alike.rows;
    let mut turn = Turn {
        passes: vec![0; alike.steps.len()],
        made: vec![None; made],
        compared: vec![None; compared],
        at: vec![None; reached],
        next: Vec::new(),
        end: Vec::new(),
    };
    let written = |regs: &Regs, srcs: &[u32], passes: u32| srcs.iter().all(|src| regs.all_written(*src, passes));
    for (nth, (step, guard)) in alike.steps.iter().enumerate() {
        let pc = alike.first + nth;
        let passes = match guard {
            Some((pred, negated)) => {
                let (holds, unknown) = regs.holds(*pred, mask);
                if unknown != 0 {
                    return Err(Refused::Ever);
                }
                if *negated { mask & !holds } else { holds }
            }
            None => mask,
        };
        turn.passes[nth] = passes;
        if passes == 0 {
            continue;
        }
        match step {
            Step::Decides { op, dst, srcs, made, compares, .. } => {
                if let Some(row) = compares {
                    let operand = |nth: usize| srcs.get(nth).and_then(|src| regs.known_row(*src, passes)).ok_or(Refused::Ever);
                    turn.compared[*row] = Some([operand(0)?, operand(1)?]);
                }
                let out = regs.eval(*op, srcs, passes, pc);
                regs.put(*dst, passes, out);
                turn.made[*made] = Some(regs.known_row(*dst, passes).ok_or(Refused::Ever)?);
            }
            Step::Data { dst, srcs } => {
                if !written(regs, srcs, passes) {
                    return Err(Refused::Ever);
                }
                regs.fill(*dst, passes, Val::unknown(pc));
            }
            Step::Load { base, offset, at, .. } | Step::Store { base, offset, at, .. } => {
                let base = regs.known_row(*base, passes).ok_or(Refused::Ever)?;
                turn.at[*at] = Some(base.map(|base| base.wrapping_add(*offset as u64)));
                match step {
                    Step::Load { dst, bytes, .. } => dst.iter().for_each(|reg| regs.fill(*reg, passes, loaded(pc, *bytes))),
                    Step::Store { srcs, .. } if !written(regs, srcs, passes) => return Err(Refused::Ever),
                    _ => {}
                }
            }
            Step::Leave => return Err(Refused::Now),
            Step::Back => {}
        }
    }
    turn.next = alike.carried.iter().map(|reg| regs.known_row(*reg, mask)).collect::<Option<_>>().ok_or(Refused::Ever)?;
    if ends {
        turn.end = alike.made.iter().map(|reg| alike.data.binary_search(reg).is_err().then(|| regs.known_row(*reg, mask)).flatten()).collect();
    }
    Ok(turn)
}

/// Whether every number that decides in `last`, the turn `turns` after `first`, is where `first` and `second` put it:
/// then none passed its type's end between them, and every comparison came out alike.
fn moved_alike((first, second, last): (&Turn, &Turn, &Turn), turns: u64, mask: u32) -> bool {
    let on = |a: &[u64; LANES], b: &[u64; LANES], z: &[u64; LANES]| {
        lanes(mask).all(|lane| a[lane].wrapping_add(b[lane].wrapping_sub(a[lane]).wrapping_mul(turns)) == z[lane])
    };
    let alike = |a: &Option<[u64; LANES]>, b: &Option<[u64; LANES]>, z: &Option<[u64; LANES]>| match (a, b, z) {
        (Some(a), Some(b), Some(z)) => on(a, b, z),
        (None, None, None) => true,
        _ => false,
    };
    let made = first.made.iter().zip(&second.made).zip(&last.made).all(|((a, b), z)| alike(a, b, z));
    let at = first.at.iter().zip(&second.at).zip(&last.at).all(|((a, b), z)| alike(a, b, z));
    made && at
}
