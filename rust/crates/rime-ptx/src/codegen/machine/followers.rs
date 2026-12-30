//! Audits several clusters by running one, for as long as they do the same (`#![forbid(unsafe_code)]`).
//!
//! The clusters of a launch, and those of launches that differ in extents or operand values, mostly take the
//! same branches, touch the same shared memory and synchronize alike: what differs is where in global memory
//! they read and write. So one cluster, the leader, runs, and for each of its followers only the differences
//! between its registers and the leader's are kept ([`Followers`]).
//!
//! As long as a follower's every branch, shared address, stored value and barrier word equals the leader's,
//! its run is the leader's step by step, and so is its verdict. Its global accesses are its own: they are
//! checked against its own buffers and marked in its own launch, where the leader makes them. A follower that
//! would decide anything otherwise, or whose access the leader's does not vouch for, leaves. Nothing is
//! concluded about it: it has to be run itself.

use std::sync::atomic::{AtomicBool, Ordering};

use super::values::{ALL_LANES, LANES, Out, Regs, lanes};
use super::{Coverage, Launch, ParamValue, ScratchUse};
use crate::codegen::inst::ScalarOp;
use crate::codegen::pipeline::{LaneRuns, ScalarStore};

/// One cluster to run.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Run<'a> {
    pub(crate) launch: &'a Launch,
    /// The launch's place among those [`Coverage::begin`] was given.
    pub(crate) index: usize,
    /// Its first CTA.
    pub(crate) origin: [u32; 3],
}

/// How a run and those who wait for it hear of each other.
#[derive(Clone, Copy)]
pub(crate) struct Watch<'a> {
    /// Told of the followers that leave, a bit each, as they do.
    pub(crate) left: &'a dyn Fn(u64),
    /// Set once nobody needs the run any more.
    pub(crate) needless: &'a AtomicBool,
}

impl Run<'_> {
    /// Whether `other` could follow this one: a launch of the same shape of parameters and buffers.
    fn admits(&self, other: &Run<'_>) -> bool {
        let (ours, theirs) = (self.launch, other.launch);
        let mut params = ours.params.iter().zip(&theirs.params);
        let mut buffers = ours.buffers.iter().zip(&theirs.buffers);
        ours.block == theirs.block
            && ours.cluster == theirs.cluster
            && ours.smem_bytes == theirs.smem_bytes
            && ours.vector_reductions == theirs.vector_reductions
            && ours.track_scratch_races == theirs.track_scratch_races
            && ours.pending_tiles.is_empty()
            && theirs.pending_tiles.is_empty()
            && ours.params.len() == theirs.params.len()
            && params.all(|((_, a), (_, b))| match (a, b) {
                (ParamValue::Word(_), ParamValue::Word(_)) => true,
                (ParamValue::Buffer { buffer: a, offset: x }, ParamValue::Buffer { buffer: b, offset: y }) => (a, x) == (b, y),
                (ParamValue::TensorMap(a, ga), ParamValue::TensorMap(b, gb)) => a == b && ga == gb,
                _ => false,
            })
            && ours.buffers.len() == theirs.buffers.len()
            && buffers.all(|(a, b)| {
                (a.writable, a.initialized, a.is_scratch, a.unique_writes, a.words.is_some(), a.word_bytes)
                    == (b.writable, b.initialized, b.is_scratch, b.unique_writes, b.words.is_some(), b.word_bytes)
            })
    }
}

/// What the followers' global accesses share with the leader's: its lanes' addresses, the lowest and highest
/// of them, and the buffer all lie in.
#[derive(Debug, Clone)]
pub(super) struct Reach {
    pub(super) at: [u64; LANES],
    pub(super) low: u64,
    pub(super) high: u64,
    pub(super) buffer: usize,
}

/// A follower's first displacement per buffer. A result it only
/// writes can later have a different one, since each store is checked
/// and counted at its own address. Such a history cannot certify a load.
struct Translations {
    first: Vec<Option<u64>>,
    varied: u64,
    track_races: bool,
}

pub(super) struct Followers<'a> {
    lead: Run<'a>,
    runs: Vec<Run<'a>>,
    /// Those that have done all the leader has, a bit each.
    pub(super) on: u64,
    watch: Watch<'a>,
    regs: usize,
    warps: usize,
    /// Per warp and register, the lanes whose difference `by` holds; what the others hold is lost. 0 where no
    /// lane differs, which is nearly everywhere.
    known: Vec<u32>,
    /// Per warp, register and follower: its value less the leader's, in each lane that holds a known one.
    by: Vec<u64>,
    /// The differences about to be written.
    new: Vec<u64>,
    /// Per follower and warp.
    stores: Vec<LaneRuns>,
    translations: Vec<Translations>,
}

/// The followers of `on`.
fn each(mut on: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let run = (on != 0).then_some(on.trailing_zeros() as usize);
        on &= on.wrapping_sub(1);
        run
    })
}

impl<'a> Followers<'a> {
    /// Of the first 64 of `runs`, those that can follow `lead` through `warps` warps of `regs` registers.
    pub(super) fn new(
        lead: Run<'a>,
        (runs, watch): (&[Run<'a>], Watch<'a>),
        warps: usize,
        regs: usize,
    ) -> Self {
        let runs = runs[..runs.len().min(u64::BITS as usize)].to_vec();
        let on = runs.iter().rev().fold(0, |on, run| on << 1 | u64::from(lead.admits(run)));
        let others = runs.iter().fold(0, |all, _| all << 1 | 1) & !on;
        if others != 0 {
            (watch.left)(others);
        }
        let count = if on == 0 { 0 } else { runs.len() };
        Self {
            lead,
            on,
            watch,
            regs,
            warps,
            known: vec![0; if on == 0 { 0 } else { warps * regs }],
            by: vec![0; warps * regs * count],
            new: vec![0; count],
            stores: vec![LaneRuns::default(); warps * count],
            translations: lead.launch.buffers.iter().map(|buffer| {
                let track_races = buffer.is_scratch && lead.launch.track_scratch_races;
                let tracked = buffer.writable && (!buffer.initialized || track_races);
                Translations { first: vec![None; if tracked { count } else { 0 }], varied: 0, track_races }
            }).collect(),
            runs,
        }
    }

    const fn slot(&self, warp: usize, reg: u32) -> usize {
        warp * self.regs + reg as usize
    }

    fn differences(&self, slot: usize) -> &[u64] {
        &self.by[slot * self.new.len()..][..self.new.len()]
    }

    /// The runs that follow.
    pub(super) fn runs(&self) -> impl Iterator<Item = &Run<'a>> {
        each(self.on).map(|run| &self.runs[run])
    }

    /// Whether nobody needs the run any more.
    pub(super) fn needless(&self) -> bool {
        self.watch.needless.load(Ordering::Relaxed)
    }

    fn leave(&mut self, run: usize) {
        self.keep(!(1 << run));
    }

    /// Of the followers, those not among `on` leave.
    pub(super) fn keep(&mut self, on: u64) {
        let gone = self.on & !on;
        if gone != 0 {
            self.on &= on;
            (self.watch.left)(gone);
        }
    }

    /// Sets a register that every warp holds from the start to `of` each cluster.
    pub(super) fn set_constant(&mut self, reg: u32, of: impl Fn(&Run<'_>) -> u64) {
        let ours = of(&self.lead);
        for (new, run) in self.new.iter_mut().zip(&self.runs) {
            *new = of(run).wrapping_sub(ours);
        }
        for warp in 0..self.warps {
            self.write(warp, reg, ALL_LANES);
        }
    }

    /// Writes the differences in `new`.
    fn write(&mut self, warp: usize, reg: u32, mask: u32) {
        let slot = self.slot(warp, reg);
        let on = self.on;
        let differ = |(run, by): (usize, &u64)| *by != 0 && on >> run & 1 == 1;
        let known = self.known[slot];
        if (mask == ALL_LANES || known == 0) && !self.new.iter().enumerate().any(differ) {
            self.known[slot] = 0;
            return;
        }
        let old = &mut self.by[slot * self.new.len()..][..self.new.len()];
        let mut pairs = old.iter().zip(&self.new).enumerate();
        let alike = known != 0 && pairs.all(|(run, (old, new))| old == new || on >> run & 1 == 0);
        self.known[slot] = if alike { known | mask } else { mask };
        old.copy_from_slice(&self.new);
    }

    /// The followers that are on, by their places among the runs.
    pub(super) fn following(&self) -> Vec<usize> {
        each(self.on).collect()
    }

    /// The launch of follower `run`.
    pub(super) fn launch_of(&self, run: usize) -> &Launch {
        self.runs[run].launch
    }

    /// How far follower `run`'s `reg` is from the leader's in the lanes of `mask`, where that is known.
    pub(super) fn apart(&self, warp: usize, reg: u32, mask: u32, run: usize) -> Option<u64> {
        (self.on == 0 || !self.lost(warp, reg, mask)).then(|| if self.on == 0 { 0 } else { self.difference(warp, reg, run) })
    }

    /// The lanes of `mask` wrote `reg`, in each follower as far from the leader's as `by` says of it.
    pub(super) fn wrote_apart(&mut self, warp: usize, reg: u32, mask: u32, by: impl Fn(usize) -> u64) {
        if self.on == 0 {
            return;
        }
        for (run, new) in self.new.iter_mut().enumerate() {
            *new = by(run);
        }
        self.write(warp, reg, mask);
    }

    /// The lanes of `mask` wrote the leader's value to `reg` in every follower too.
    pub(super) fn same(&mut self, warp: usize, reg: u32, mask: u32) {
        if self.on != 0 && self.known[self.slot(warp, reg)] != 0 {
            self.new.fill(0);
            self.write(warp, reg, mask);
        }
    }

    /// The run depends on what `reg` holds in the lanes of `mask`: followers that hold something else leave.
    pub(super) fn agree(&mut self, warp: usize, reg: u32, mask: u32) {
        if self.on == 0 {
            return;
        }
        let slot = self.slot(warp, reg);
        let known = self.known[slot];
        if known == 0 {
            return;
        }
        if mask & !known != 0 {
            self.keep(0);
            return;
        }
        let differ = self.differences(slot).iter().enumerate().filter(|(_, by)| **by != 0);
        self.keep(!differ.fold(0, |all, (run, _)| all | 1 << run));
    }

    /// How far follower `run`'s `reg` is from the leader's.
    fn difference(&self, warp: usize, reg: u32, run: usize) -> u64 {
        let slot = self.slot(warp, reg);
        if self.known[slot] == 0 { 0 } else { self.differences(slot)[run] }
    }

    /// Whether some lane of `mask` holds a value in `reg` whose difference is lost.
    fn lost(&self, warp: usize, reg: u32, mask: u32) -> bool {
        let known = self.known[self.slot(warp, reg)];
        known != 0 && mask & !known != 0
    }

    /// The lanes of `mask` loaded element `elem` of parameter `index` at `offset` as `ty` into `reg`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_param(
        &mut self,
        warp: usize,
        reg: u32,
        mask: u32,
        index: usize,
        ty: crate::codegen::ir::PtxType,
        offset: i64,
        elem: usize,
    ) {
        let word = |run: &Run<'_>| run.launch.param_elem(index, ty, offset, elem).unwrap_or(0);
        let ours = word(&self.lead);
        for (new, run) in self.new.iter_mut().zip(&self.runs) {
            *new = word(run).wrapping_sub(ours);
        }
        self.write(warp, reg, mask);
    }

    /// The lanes of `mask` computed `out` by `op` of `srcs` at `pc`, about to be written to `dst`.
    pub(super) fn scalar(
        &mut self,
        (warp, regs): (usize, &Regs),
        (op, dst, srcs): (ScalarOp, u32, &[u32]),
        (mask, pc): (u32, usize),
        out: Out,
    ) {
        if srcs.iter().all(|src| self.known[self.slot(warp, *src)] == 0) {
            return self.same(warp, dst, mask);
        }
        if srcs.iter().any(|src| self.lost(warp, *src, mask)) {
            self.keep(0);
            return;
        }
        let linear = self.linear(warp, regs, op, srcs, mask);
        // What a follower's result is apart by depends only on how far apart its operands are: followers as far apart
        // in all of them are computed once, and those as far as none, not at all.
        let mut computed: Vec<([u64; 3], Option<u64>)> = Vec::new();
        let mut operands = None;
        for run in each(self.on) {
            let moved = linear.as_ref().and_then(|linear| {
                let terms = srcs.iter().zip(linear.factors);
                let by = terms.fold(0u64, |sum, (src, factor)| {
                    sum.wrapping_add(self.difference(warp, *src, run).wrapping_mul(factor))
                });
                let holds = match linear.range {
                    Range::Any => true,
                    Range::Known => regs.knows(out, mask),
                    Range::Narrow => regs.stays_narrow(out, mask, by),
                    Range::NarrowSource(i) => {
                        let source = self.difference(warp, srcs[i], run);
                        regs.knows(out, mask) && regs.reg_stays_narrow(srcs[i], mask, source)
                    }
                };
                holds.then_some(by)
            });
            let by = moved.or_else(|| {
                let apart: [u64; 3] = std::array::from_fn(|nth| srcs.get(nth).map_or(0, |src| self.difference(warp, *src, run)));
                if apart == [0; 3] {
                    return Some(0);
                }
                if let Some((_, by)) = computed.iter().find(|(seen, _)| *seen == apart) {
                    return *by;
                }
                let operands = operands.get_or_insert_with(|| regs.operands(srcs, mask));
                let by = regs.moved(op, (operands, apart), (mask, pc), out);
                computed.push((apart, by));
                by
            });
            match by {
                Some(by) => self.new[run] = by,
                None => self.leave(run),
            }
        }
        self.write(warp, dst, mask);
    }

    /// How `op`'s result moves with its operands, where that is plain.
    fn linear(&self, warp: usize, regs: &Regs, op: ScalarOp, srcs: &[u32], mask: u32) -> Option<Linear> {
        let shared = |i: usize| self.known[self.slot(warp, srcs[i])] == 0;
        // The value of an operand that every lane and every follower has the same of.
        let fixed = |i: usize| {
            regs.same(srcs[i], mask).filter(|val| shared(i) && val.is_known()).map(|val| val.bits)
        };
        // Which of two factors moves the product, and by what each does.
        let product = |narrow: bool| {
            let factor = |val: u64| if narrow { val & u64::from(u32::MAX) } else { val };
            if shared(0) && shared(1) {
                return Some((0, [0, 0]));
            }
            fixed(1).map(|b| (0, [factor(b), 0])).or_else(|| fixed(0).map(|a| (1, [0, factor(a)])))
        };
        let (factors, range) = match op {
            ScalarOp::AddU64 => ([1, 1, 0], Range::Any),
            ScalarOp::SubU64 => ([1, u64::MAX, 0], Range::Any),
            ScalarOp::MovU64 | ScalarOp::MovB64 | ScalarOp::CvtaParamU64 | ScalarOp::CvtaGlobalU64 => ([1, 0, 0], Range::Any),
            ScalarOp::ShlB64 => {
                let by = fixed(1).filter(|by| (*by as u32) < u64::BITS)?;
                ([1 << (by as u32), 0, 0], Range::Any)
            }
            ScalarOp::AddU32 => ([1, 1, 0], Range::Narrow),
            ScalarOp::SubU32 => ([1, u64::MAX, 0], Range::Narrow),
            ScalarOp::MovB32
            | ScalarOp::MovF32
            | ScalarOp::MovS32
            | ScalarOp::MovU32
            | ScalarOp::CvtS32U32
            | ScalarOp::CvtU32S32
            | ScalarOp::CvtU32U64
            | ScalarOp::CvtU64U32 => ([1, 0, 0], Range::Narrow),
            ScalarOp::ShlB32 => {
                let by = fixed(1).filter(|by| (*by as u32) < u32::BITS)?;
                ([1 << (by as u32), 0, 0], Range::Narrow)
            }
            ScalarOp::MulLoU64 => {
                let (_, [a, b]) = product(false)?;
                ([a, b, 0], Range::Known)
            }
            ScalarOp::MadLoU64 => {
                let (_, [a, b]) = product(false)?;
                ([a, b, 1], Range::Known)
            }
            ScalarOp::MulLoU32 => {
                let (_, [a, b]) = product(true)?;
                ([a, b, 0], Range::Narrow)
            }
            ScalarOp::MadLoU32 => {
                let (_, [a, b]) = product(true)?;
                ([a, b, 1], Range::Narrow)
            }
            ScalarOp::MulWideU32 => {
                let (moving, [a, b]) = product(true)?;
                ([a, b, 0], Range::NarrowSource(moving))
            }
            ScalarOp::MadWideU32 => {
                let (moving, [a, b]) = product(true)?;
                ([a, b, 1], Range::NarrowSource(moving))
            }
            _ => return None,
        };
        Some(Linear { factors, range })
    }

    /// A load of an uninitialized buffer may reuse the leader's proof
    /// only if every earlier write used this translation. A scratch
    /// race check also needs the translation of the entire footprint.
    pub(super) fn translated(&mut self, run: usize, buffer: usize, by: u64, access: ScratchUse) -> bool {
        let history = &mut self.translations[buffer];
        if history.first.is_empty() {
            return true;
        }
        let bit = 1 << run;
        if *history.first[run].get_or_insert(by) != by {
            history.varied |= bit;
        }
        history.varied & bit == 0 || (!history.track_races && access == ScratchUse::Write)
    }

    /// Each follower still on, with its displacement in `buffer`. A
    /// buffer never touched contributes empty spans at every offset.
    pub(super) fn offsets(&self, buffer: usize) -> impl Iterator<Item = (usize, u64)> + '_ {
        each(self.on).map(move |run| (self.runs[run].index, self.translations[buffer].first[run].unwrap_or(0)))
    }

    /// The lanes of `mask` access `bytes` each, aligned to `align`, where `reach` says the leader does, from
    /// the address in `base`. Followers whose accesses are not inside the same buffer of theirs leave.
    pub(super) fn access(
        &mut self, warp: usize, base: u32, mask: u32, reach: &Reach, (align, bytes): (u32, u32), access: ScratchUse,
    ) {
        if self.on == 0 {
            return;
        }
        if self.lost(warp, base, mask) {
            self.keep(0);
            return;
        }
        for run in each(self.on) {
            let by = self.difference(warp, base, run);
            if !self.translated(run, reach.buffer, by, access) {
                self.leave(run);
                continue;
            }
            if by == 0 && self.runs[run].index == self.lead.index {
                continue;
            }
            let inside = |at: u64| {
                let place = self.runs[run].launch.place(at.wrapping_add(by), bytes);
                place.is_some_and(|(buffer, _)| buffer == reach.buffer)
            };
            if !by.is_multiple_of(align.into()) || !inside(reach.low) || !inside(reach.high) {
                self.leave(run);
            }
        }
    }

    /// After [`Self::access`], the lanes of `mask` load integers, each lane `count` of `bytes`: `ours` are
    /// the leader's.
    pub(super) fn load_words(
        &mut self,
        warp: usize,
        base: u32,
        mask: u32,
        reach: &Reach,
        (dst, bytes): (&[u32], u32),
    ) {
        if self.on == 0 {
            return;
        }
        let mut loaded = vec![0; dst.len() * self.new.len()];
        for run in each(self.on) {
            let by = self.difference(warp, base, run);
            if by == 0 && self.runs[run].index == self.lead.index {
                continue;
            }
            for (i, _) in dst.iter().enumerate() {
                let mut found = None;
                let mut same = true;
                for lane in lanes(mask) {
                    let word = |run: &Run<'_>, by: u64| run.launch.word(reach.at[lane].wrapping_add(by), i, bytes);
                    match (word(&self.lead, 0), word(&self.runs[run], by)) {
                        (Some(ours), Some(theirs)) => {
                            let by = theirs.wrapping_sub(ours);
                            same &= *found.get_or_insert(by) == by;
                        }
                        (ours, theirs) => same &= ours == theirs,
                    }
                }
                loaded[i * self.new.len() + run] = found.unwrap_or(0);
                if !same {
                    self.leave(run);
                }
            }
        }
        for (i, reg) in dst.iter().enumerate() {
            let count = self.new.len();
            self.new.copy_from_slice(&loaded[i * count..][..count]);
            self.write(warp, *reg, mask);
        }
    }

    /// After [`Self::access`], the lanes of `mask` store `bytes` each; `scalar` as in
    /// [`StoreRuns`](crate::codegen::pipeline::StoreRuns), or `None` for a vector.
    pub(super) fn store(
        &mut self,
        coverage: &mut Coverage,
        (warp, base, mask): (usize, u32, u32),
        reach: &Reach,
        bytes: u32,
        scalar: Option<ScalarStore>,
    ) {
        for run in each(self.on) {
            let by = self.difference(warp, base, run);
            let at = reach.at.map(|at| at.wrapping_add(by));
            self.stored(coverage, (run, warp, mask), (reach.buffer, bytes), (&at, &reach.at), scalar);
        }
    }

    /// The lanes of `mask` of warp `warp` of follower `run` stored `bytes` each at `at` in `buffer`, where the leader's
    /// stored at `ours`.
    pub(super) fn stored(
        &mut self,
        coverage: &mut Coverage,
        (run, warp, mask): (usize, usize, u32),
        (buffer, bytes): (usize, u32),
        (at, ours): (&[u64; LANES], &[u64; LANES]),
        scalar: Option<ScalarStore>,
    ) {
        let index = self.runs[run].index;
        if at != ours || index != self.lead.index {
            coverage.mark(index, buffer, mask, at, bytes);
        }
        coverage.note_store(index, &mut self.stores[run * self.warps + warp], mask, at, scalar);
    }

    /// The lanes of `mask` stored where the audit cannot tell.
    pub(super) fn end_stores(&mut self, warp: usize, mask: u32) {
        for run in each(self.on) {
            self.stores[run * self.warps + warp].end(mask);
        }
    }

    /// The followers that did all the leader did, with the launches they are of.
    pub(super) fn finished(&self) -> impl Iterator<Item = usize> {
        self.runs().map(|run| run.index)
    }
}

/// `factors` times the differences of the operands is the difference of the result, if `range` holds.
struct Linear {
    factors: [u64; 3],
    range: Range,
}

enum Range {
    /// 64-bit arithmetic wraps the same way for everyone.
    Any,
    /// The result is known: a product with an unknown factor is, if the other is 0.
    Known,
    /// The result, moved, is still a 32-bit value.
    Narrow,
    /// The operand of this index, moved, is still a 32-bit value.
    NarrowSource(usize),
}
