//! Judges whether a kernel's asynchronous work overlaps (`#![forbid(unsafe_code)]`).
//!
//! A kernel that waits for each copy right after issuing it is correct and slow, so no other check notices
//! it. The executor reports every asynchronous operation here with what its issuer had observed by then, and
//! what the operation depends on. The verdict follows from that order of events, not from the interleaving
//! that happened to run, and needs nothing declared by the emitter. [`OverlapRule`] lists the rules.
//!
//! - A *batch* is what one `mbarrier` phase, or one `cp.async` group of a lane, brings in, closed by its
//!   `mbarrier.arrive.expect_tx` or `cp.async.commit_group`. A lane's ordinary stores for tensor cores to
//!   read are a batch too, complete once the products have read them: ordinary code cannot overlap them any
//!   other way.
//! - A *ring* is the batches that share a closing statement or a destination. Its stages are its distinct
//!   destinations.
//! - A *trip* is a run of a ring's batches with no lap of an outer loop between them: the steps of one tile.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

/// A way for a kernel to waste what it allocated or could overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OverlapRule {
    /// A load or a tensor product may only have waited for what frees the memory it writes, makes what it
    /// reads or gives its address, and for what the operations before it in its queue may.
    NeededWaits,
    /// A loop of loads keeps two in flight, unless a second stage does not fit in shared memory.
    LoadsInFlight,
    /// Every stage, and every tensor-memory column up to the size `tcgen05.alloc` rounds to, holds values
    /// at the same time as all others at some point.
    LiveBuffers,
    /// Nothing is stored between a warp's last load of a tile from tensor memory and its release.
    ReleaseBeforeStore,
    /// A lane does not fill 16 aligned bytes with scalar stores in a row that a vector store could replace, nor
    /// with scalar reductions where the target has vector ones.
    CoalescedStores,
}

impl fmt::Display for OverlapRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NeededWaits => "needed-waits",
            Self::LoadsInFlight => "loads-in-flight",
            Self::LiveBuffers => "live-buffers",
            Self::ReleaseBeforeStore => "release-before-store",
            Self::CoalescedStores => "coalesced-stores",
        })
    }
}

/// One rule a kernel breaks, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Defect {
    pub rule: OverlapRule,
    pub what: String,
}

/// The body of a loop: the program indices from its first instruction to its back edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Loop {
    pub(crate) first: usize,
    pub(crate) last: usize,
}

impl Loop {
    const fn contains(self, pc: usize) -> bool {
        self.first <= pc && pc <= self.last
    }
}

/// A place in the order of one queue: the queue's clock component, and the time there.
pub(crate) type Completion = (u32, u32);

/// The widest global store, and its alignment.
const VECTOR_BYTES: u64 = 16;

/// Per clock component, the latest time known.
pub(crate) type Knowledge = Vec<u32>;

/// Copies that complete together.
#[derive(Debug, Clone)]
pub(crate) struct Batch {
    /// The statement that closes it.
    pub(crate) closed_by: usize,
    /// The lowest shared address it fills, and the end of the highest.
    pub(crate) stage: u32,
    pub(crate) end: u32,
    pub(crate) bytes: u32,
    pub(crate) done: Completion,
    /// What its issuer had observed.
    pub(crate) known: Knowledge,
    /// What its issuer had reason to wait for.
    pub(crate) needed: Knowledge,
    /// Earlier batches of the same issuer whose stage was still in use, as far as the issuer knew.
    pub(crate) live: Vec<usize>,
    /// Per loop, the laps its issuer had taken.
    pub(crate) laps: Vec<u32>,
}

impl Batch {
    /// Whether whoever issued this batch had seen `earlier` complete.
    fn follows(&self, earlier: &Self) -> bool {
        time(&self.known, earlier.done.0) >= earlier.done.1
    }
}

fn time(known: &[u32], component: u32) -> u32 {
    known.get(component as usize).copied().unwrap_or(0)
}

/// Whose loads an issuer waits for itself, before what they bring in is used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OwnWaits {
    /// Nobody's: other threads multiply.
    Nothing,
    /// Its own, since its thread multiplies too (`mma.sync`).
    Loads,
    /// `cp.async`, which only the lane that copies can wait for. All warps copy a step together, so once the block
    /// has met, each knows the same number of groups of these queues.
    Copies(Range<u32>),
}

/// The work whose completion a kernel can wait for without need: loads and tensor products, each as the
/// times at which its queue, by clock component, completes some. A group of no copies is not among them.
#[derive(Debug, Clone, Default)]
pub(crate) struct Queues {
    /// Of barriers TMA loads complete, and of lanes' `cp.async` groups.
    pub(crate) loads: BTreeMap<u32, BTreeSet<u32>>,
    /// Of `tcgen05` products.
    pub(crate) products: BTreeMap<u32, BTreeSet<u32>>,
}

impl Queues {
    /// Per queue, the last completion in `known` that `needed` does not cover.
    pub(crate) fn beyond<'a>(
        &'a self,
        known: &'a [u32],
        needed: &'a [u32],
    ) -> impl Iterator<Item = Completion> + 'a {
        self.loads.iter().chain(&self.products).filter_map(|(component, times)| {
            let (seen, needs) = (time(known, *component), time(needed, *component));
            let last = times.range(..=seen).next_back().filter(|last| **last > needs)?;
            Some((*component, *last))
        })
    }
}

#[derive(Debug, Clone, Default)]
struct Ring {
    closed_by: BTreeSet<usize>,
    stages: usize,
    /// Most stages in use at once.
    live: usize,
    /// By the closing statements a launch ran: per number of batches in a trip, the fewest in flight when one
    /// after the first was issued. A short launch may show only some of a ring's batches, and those out of
    /// context, so only the launches that ran most of the statements count.
    trips: BTreeMap<BTreeSet<usize>, BTreeMap<usize, usize>>,
}

/// What the audited launches of one kernel did with its buffers.
#[derive(Debug, Clone, Default)]
pub(crate) struct Pipelines {
    rings: Vec<Ring>,
    /// Bytes of the largest batch of one CTA.
    stage_bytes: u32,
    /// Per word of shared memory, whether some launch used it.
    used_words: Vec<bool>,
    /// Tensor-memory columns allocated, and the most that any launch held values in at once.
    tmem: (u32, u32),
    /// Most batches in one trip of the launch being run.
    pub(crate) longest_trip: usize,
    pub(crate) stores: StoreRuns,
    /// The first break of each rule that a single event decides: where, and what it conflicts with.
    broken: BTreeMap<OverlapRule, (usize, usize)>,
}

impl Pipelines {
    pub(crate) fn new(smem_bytes: u32) -> Self {
        Self { used_words: vec![false; smem_bytes as usize / 4], ..Self::default() }
    }

    /// Whether some stage was loaded three times for one tile, or nothing is loaded. By then every stage was
    /// refilled, which shows the stages of a ring whose first loads are statements of their own.
    pub(crate) fn turned_over(&self) -> bool {
        let trips = self.rings.iter().flat_map(|ring| ring.trips.values().flat_map(BTreeMap::keys));
        let stages = self.rings.iter().map(|ring| ring.stages).max();
        stages.is_none_or(|stages| trips.max().is_some_and(|trip| *trip > 2 * stages))
    }

    pub(crate) fn use_word(&mut self, word: usize) {
        if let Some(used) = self.used_words.get_mut(word) {
            *used = true;
        }
    }

    pub(crate) fn note_tensor_memory(&mut self, allocated: u32, live: u32) {
        self.tmem = (self.tmem.0.max(allocated), self.tmem.1.max(live));
    }

    pub(crate) fn note_stage(&mut self, bytes: u32) {
        self.stage_bytes = self.stage_bytes.max(bytes);
    }

    /// `rule` broken by the statement at `at`, because of the one at `because`.
    pub(crate) fn note_break(&mut self, rule: OverlapRule, at: usize, because: usize) {
        self.broken.entry(rule).or_insert((at, because));
    }

    /// Adds the batches one issuer (a CTA's TMA loads, or a lane's copies) ran, in order. `issued_by` finds
    /// the statement of a completion. `waits` tells which loads the issuer cannot help seeing arrive before it
    /// refills a stage: those up to the step whose stage was freed last.
    pub(crate) fn note_batches(
        &mut self,
        loops: &[Loop],
        queues: &Queues,
        batches: &[Batch],
        waits: &OwnWaits,
        issued_by: impl Fn(Completion) -> usize,
    ) {
        for members in rings_of(batches) {
            let ring: Vec<&Batch> = members.iter().map(|i| &batches[*i]).collect();
            let closed_by: BTreeSet<usize> = ring.iter().map(|b| b.closed_by).collect();
            let all: BTreeSet<u32> = ring.iter().map(|b| b.stage).collect();
            let stages = all.len();
            for (j, batch) in ring.iter().enumerate() {
                let without_need = queues.beyond(&batch.known, &batch.needed).find(|(queue, seen)| {
                    let together = matches!(waits, OwnWaits::Copies(block) if block.contains(queue));
                    let same_queue = |b: &Batch| b.done.0 == *queue || together;
                    let latest = ring[..j].iter().rposition(|b| same_queue(b) && b.done.1 <= *seen);
                    *waits == OwnWaits::Nothing || latest.is_none_or(|i| i + stages > j + 1)
                });
                if let Some(completion) = without_need {
                    self.note_break(OverlapRule::NeededWaits, batch.closed_by, issued_by(completion));
                }
            }
            let live = |b: &&Batch| {
                let earlier = b.live.iter().filter(|i| members.contains(i)).map(|i| &batches[*i]);
                let held = earlier.chain([*b]).flat_map(|b| all.range(b.stage..b.end));
                held.collect::<BTreeSet<_>>().len()
            };
            let mut trips = BTreeMap::new();
            let turn = |i: &usize| lap(loops, &closed_by, &batches[*i]);
            for trip in members.chunk_by(|a, b| turn(a) == turn(b)) {
                self.longest_trip = self.longest_trip.max(trip.len());
                note_trip(&mut trips, trip.len(), in_flight(trip, batches));
            }
            self.merge(Ring {
                stages,
                live: ring.iter().map(live).max().unwrap_or(0),
                trips: BTreeMap::from([(closed_by.clone(), trips)]),
                closed_by,
            });
        }
    }

    fn merge(&mut self, mut ring: Ring) {
        let (same, others): (Vec<Ring>, Vec<Ring>) =
            self.rings.drain(..).partition(|known| !known.closed_by.is_disjoint(&ring.closed_by));
        self.rings = others;
        for known in same {
            ring.closed_by.extend(known.closed_by);
            ring.stages = ring.stages.max(known.stages);
            ring.live = ring.live.max(known.live);
            for (statements, trips) in known.trips {
                let same = ring.trips.entry(statements).or_default();
                for (batches, in_flight) in trips {
                    note_trip(same, batches, in_flight);
                }
            }
        }
        self.rings.push(ring);
    }

    /// The largest stretch of shared memory, in bytes, that nothing used.
    fn idle_span(&self) -> (usize, usize) {
        let mut largest = (0, 0);
        let mut start = 0;
        for used in self.used_words.split(|used| *used) {
            if used.len() > largest.1 {
                largest = (start, used.len());
            }
            start += used.len() + 1;
        }
        (4 * largest.0, 4 * largest.1)
    }

    /// Every rule broken. `smem_bytes` of the `smem_room` a CTA can have are allocated; `text` names a
    /// statement.
    pub(crate) fn defects(
        &self,
        smem_bytes: u32,
        smem_room: u32,
        text: impl Fn(usize) -> String,
    ) -> Vec<Defect> {
        let mut found: BTreeMap<OverlapRule, String> = BTreeMap::new();
        if let Some((first, last)) = self.stores.vector() {
            let what = format!("one vector store covers those from `{}` to `{}`", text(first), text(last));
            found.insert(OverlapRule::CoalescedStores, what);
        }
        for (rule, (at, because)) in &self.broken {
            let (at, because) = (text(*at), text(*because));
            let what = match rule {
                OverlapRule::NeededWaits => {
                    format!("`{at}` waits for `{because}`, which it does not depend on")
                }
                _ => {
                    format!("`{at}` stores results before the tensor memory of `{because}` is released")
                }
            };
            found.insert(*rule, what);
        }
        for ring in &self.rings {
            let at = ring.closed_by.iter().map(|pc| format!("`{}`", text(*pc))).collect::<Vec<_>>();
            let at = at.join(", ");
            // One stage is no defect where shared memory has no room for a second.
            let fits = ring.stages > 1 || smem_room.saturating_sub(smem_bytes) >= self.stage_bytes;
            let whole = |statements: &&BTreeSet<usize>| {
                !ring.trips.keys().any(|more| more != *statements && more.is_superset(statements))
            };
            let mut trips = ring.trips.keys().filter(whole).flat_map(|statements| &ring.trips[statements]);
            let serial = trips.find(|(_, in_flight)| **in_flight < 2);
            if let Some((batches, _)) = serial.filter(|_| fits) {
                found.entry(OverlapRule::LoadsInFlight).or_insert(format!(
                    "{batches} loads of one tile run one at a time over {} stages: {at}",
                    ring.stages
                ));
            }
            if ring.live < ring.stages {
                found.entry(OverlapRule::LiveBuffers).or_insert(format!(
                    "{} stages are allocated and at most {} in use at once: {at}",
                    ring.stages, ring.live
                ));
            }
        }
        if let Some(idle) = self.idle_buffer() {
            found.entry(OverlapRule::LiveBuffers).or_insert(idle);
        }
        found.into_iter().map(|(rule, what)| Defect { rule, what }).collect()
    }

    /// A buffer the kernel allocates that no launch so far needed.
    fn idle_buffer(&self) -> Option<String> {
        let (at, bytes) = self.idle_span();
        if self.stage_bytes > 0 && bytes >= self.stage_bytes as usize {
            return Some(format!(
                "shared bytes {at}..{} are allocated and never used: room for another stage of {} bytes",
                at + bytes,
                self.stage_bytes
            ));
        }
        let (allocated, live) = self.tmem;
        // `tcgen05.alloc` takes a power of two from 32 up.
        if allocated > live.next_power_of_two().max(32) {
            return Some(format!(
                "{allocated} tensor-memory columns are allocated, and never more than {live} hold values \
                 at once"
            ));
        }
        None
    }
}

/// Which tensor-memory columns of one CTA hold values that something still reads.
///
/// Time advances at each restart: a product that starts over in columns rather than adding to them.
#[derive(Debug, Clone, Default)]
pub(crate) struct Columns {
    /// Per restart, the columns whose accesses its issuer had all observed.
    finished: Vec<BTreeSet<usize>>,
    current: BTreeMap<usize, Held>,
    past: Vec<(usize, Held)>,
}

/// When a column got its value and when that was last used, both in restarts so far.
#[derive(Debug, Clone, Copy)]
struct Held {
    since: usize,
    last_used: usize,
}

impl Columns {
    pub(crate) fn in_use(&self) -> impl Iterator<Item = usize> + '_ {
        self.current.keys().copied()
    }

    pub(crate) fn used(&mut self, column: usize) {
        let now = self.finished.len();
        self.current.entry(column).or_insert(Held { since: now, last_used: now }).last_used = now;
    }

    pub(crate) fn restart(&mut self, columns: BTreeSet<usize>, finished: BTreeSet<usize>) {
        let now = self.finished.len();
        for column in columns {
            let held = self.current.insert(column, Held { since: now, last_used: now });
            self.past.extend(held.filter(|held| held.since < now).map(|held| (column, held)));
        }
        self.finished.push(finished);
    }

    /// The most columns that held a value at one restart, counting those it starts. A value lives while
    /// something still uses it, or while whoever restarts cannot know that the last use is over.
    pub(crate) fn most_live(&self) -> u32 {
        let held = || self.past.iter().copied().chain(self.current.iter().map(|(c, h)| (*c, *h)));
        let live_at = |now: usize| {
            held()
                .filter(|(column, held)| {
                    held.since == now
                        || held.since < now
                            && (held.last_used > now || !self.finished[now].contains(column))
                })
                .map(|(column, _)| column)
                .collect::<BTreeSet<_>>()
                .len() as u32
        };
        (0..self.finished.len()).map(live_at).max().unwrap_or(0)
    }
}

/// A scalar store to global memory by one lane.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScalarStore {
    pub(crate) pc: usize,
    pub(crate) at: u64,
    pub(crate) bytes: u32,
    /// Synchronizations of its warp so far.
    pub(crate) epoch: u32,
    /// The innermost loop around the statement, and the laps taken of the loops around that one.
    pub(crate) step_of: (Option<usize>, u32),
}

/// One lane's scalar stores in a row, each where the last one ended and none past a synchronization.
#[derive(Debug, Clone, Default)]
pub(crate) struct LaneRun {
    stores: Option<(ScalarStore, ScalarStore)>,
    /// Statements that stored one after the other, until the run filled a vector.
    pairs: BTreeSet<(usize, usize)>,
    filled: bool,
}

impl LaneRun {
    pub(crate) fn end(&mut self) {
        *self = Self::default();
    }
}

/// Which runs of scalar stores one vector store could replace, over all launches. The extents of a launch may
/// put stores side by side that a stride keeps apart elsewhere (a single channel), or line up rows that
/// are not (a single row), and neither makes a vector.
#[derive(Debug, Clone, Default)]
pub(crate) struct StoreRuns {
    /// Statements that stored one after the other in one step of their loop, but not side by side.
    apart: BTreeSet<(usize, usize)>,
    /// Pairs of each run that filled 16 bytes in a launch whose runs from that statement all start aligned,
    /// and the statement.
    filled: BTreeMap<BTreeSet<(usize, usize)>, usize>,
    /// The same for the launch being run, aligned or not.
    filling: BTreeMap<BTreeSet<(usize, usize)>, usize>,
    /// Per statement that started a run in this launch: where it first did, whether it did anywhere else,
    /// and whether always on 16 bytes.
    starts: BTreeMap<usize, (u64, bool, bool)>,
}

impl StoreRuns {
    pub(crate) fn store(&mut self, run: &mut LaneRun, next: ScalarStore) {
        let follows = run.stores.filter(|(_, last)| last.epoch == next.epoch);
        let first = match follows {
            Some((first, last)) if last.at + u64::from(last.bytes) == next.at => {
                if !run.filled {
                    run.pairs.insert((last.pc, next.pc));
                }
                first
            }
            _ => {
                if let Some((_, last)) = follows.filter(|(_, last)| last.step_of == next.step_of) {
                    self.apart.insert((last.pc, next.pc));
                }
                let aligned = next.at.is_multiple_of(VECTOR_BYTES);
                let (at, elsewhere, all_aligned) =
                    self.starts.entry(next.pc).or_insert((next.at, false, true));
                *elsewhere |= *at != next.at;
                *all_aligned &= aligned;
                run.end();
                next
            }
        };
        run.stores = Some((first, next));
        if !run.filled && next.at + u64::from(next.bytes) - first.at >= VECTOR_BYTES {
            run.filled = true;
            self.filling.insert(std::mem::take(&mut run.pairs), first.pc);
        }
    }

    /// Ends the launch being run.
    pub(crate) fn end_launch(&mut self) {
        let starts = std::mem::take(&mut self.starts);
        let aligned = |first: &usize| matches!(starts.get(first), Some((_, true, true)));
        self.filled.extend(std::mem::take(&mut self.filling).into_iter().filter(|(_, first)| aligned(first)));
    }

    /// The first and last statement of a run that a vector store could replace.
    fn vector(&self) -> Option<(usize, usize)> {
        let (pairs, first) = self.filled.iter().find(|(pairs, _)| pairs.is_disjoint(&self.apart))?;
        Some((*first, pairs.last().map_or(*first, |(_, last)| *last)))
    }
}

fn note_trip(trips: &mut BTreeMap<usize, usize>, batches: usize, in_flight: usize) {
    let least = trips.entry(batches).or_insert(in_flight);
    *least = (*least).min(in_flight);
}

/// The fewest batches in flight, itself included, when a batch of `trip` after the first was issued: those of the
/// trip, and all that their issuer issued since the one before. Loads ahead of a loop may be statements of
/// their own, which only a longer loop shows to be part of the ring. A trip of one batch has nothing to
/// overlap with.
fn in_flight(trip: &[usize], issued: &[Batch]) -> usize {
    let mut least = usize::MAX;
    let mut pending: Vec<usize> = Vec::new();
    for (nth, &i) in trip.iter().enumerate() {
        let arrived = |earlier: &usize| issued[i].follows(&issued[*earlier]);
        pending.retain(|earlier| !arrived(earlier));
        pending.push(i);
        if nth > 0 {
            let others = (trip[nth - 1] + 1..i).filter(|k| !arrived(k));
            least = least.min(pending.len() + others.count());
        }
    }
    least
}

/// The innermost loop around `pc`, and the laps taken of the loops around that one.
pub(crate) fn step_of(loops: &[Loop], laps: &[u32], pc: usize) -> (Option<usize>, u32) {
    let around = |l: &usize| loops[*l].contains(pc);
    let innermost = (0..loops.len()).filter(around).min_by_key(|l| loops[*l].last - loops[*l].first);
    let outer = (0..loops.len()).filter(around).filter(|l| Some(*l) != innermost);
    (innermost, outer.map(|l| laps[l]).sum())
}

/// Laps the issuer of `batch` had taken of the loops outside its ring's own. Those are the loops around
/// every statement that closes a batch of the ring, but for the loop such statements are the direct body
/// of: that one steps the ring.
fn lap(loops: &[Loop], closed_by: &BTreeSet<usize>, batch: &Batch) -> u32 {
    let innermost = |pc: usize| {
        (0..loops.len())
            .filter(|l| loops[*l].contains(pc))
            .min_by_key(|l| loops[*l].last - loops[*l].first)
    };
    let steps: BTreeSet<Option<usize>> = closed_by.iter().map(|pc| innermost(*pc)).collect();
    let stepped = if steps.len() == 1 { steps.first().copied().flatten() } else { None };
    (0..loops.len())
        .filter(|l| Some(*l) != stepped && closed_by.iter().all(|pc| loops[*l].contains(*pc)))
        .map(|l| batch.laps[l])
        .sum()
}

/// Groups batches that share a closing statement or a stage, each group in issue order.
fn rings_of(batches: &[Batch]) -> Vec<Vec<usize>> {
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    let mut parents: Vec<usize> = (0..batches.len()).collect();
    let (mut by_stage, mut by_statement) = (BTreeMap::new(), BTreeMap::new());
    for (i, batch) in batches.iter().enumerate() {
        let same_stage = *by_stage.entry(batch.stage).or_insert(i);
        let same_statement = *by_statement.entry(batch.closed_by).or_insert(i);
        for other in [same_stage, same_statement] {
            let (a, b) = (root(&mut parents, other), root(&mut parents, i));
            parents[a.max(b)] = a.min(b);
        }
    }
    let mut rings = BTreeMap::<usize, Vec<usize>>::new();
    for i in 0..batches.len() {
        rings.entry(root(&mut parents, i)).or_default().push(i);
    }
    rings.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A store's statement, address, bytes and synchronizations before it.
    type Store = (usize, u64, u32, u32);

    /// Whether a vector store could replace scalar ones of `launches`, given per launch and lane.
    fn coalesces(launches: &[&[&[Store]]]) -> bool {
        let mut runs = StoreRuns::default();
        for launch in launches {
            for lane in *launch {
                let mut run = LaneRun::default();
                for &(pc, at, bytes, epoch) in *lane {
                    runs.store(&mut run, ScalarStore { pc, at, bytes, epoch, step_of: (Some(0), 0) });
                }
            }
            runs.end_launch();
        }
        runs.vector().is_some()
    }

    /// `count` stores of `bytes` each by as many statements, side by side from `start`.
    fn row(start: u64, count: usize, bytes: u32) -> Vec<Store> {
        (0..count).map(|i| (i, start + i as u64 * u64::from(bytes), bytes, 0)).collect()
    }

    #[test]
    fn scalar_stores_that_fill_aligned_vectors_in_every_row_coalesce() {
        assert!(coalesces(&[&[&row(0, 4, 4), &row(64, 4, 4)]]));
        // Eight halves fill 16 bytes too, three floats do not.
        assert!(coalesces(&[&[&row(0, 8, 2), &row(32, 8, 2)]]));
        assert!(!coalesces(&[&[&row(0, 3, 4), &row(64, 3, 4)]]));
        // Rows of 28 bytes start aligned only now and then, and one row shows nothing.
        assert!(!coalesces(&[&[&row(0, 7, 4), &row(28, 7, 4)]]));
        assert!(!coalesces(&[&[&row(0, 4, 4)]]));
        // Where some launch has aligned rows, that launch wants vectors.
        assert!(coalesces(&[&[&row(0, 4, 4), &row(20, 4, 4)], &[&row(0, 4, 4), &row(16, 4, 4)]]));
        // A synchronization ends the run.
        let split = |start: u64| [(0, start, 4, 0), (1, start + 4, 4, 0), (2, start + 8, 4, 1), (3, start + 12, 4, 1)];
        assert!(!coalesces(&[&[&split(0), &split(64)]]));
    }

    #[test]
    fn stores_a_stride_keeps_apart_do_not_coalesce_for_a_stride_of_one() {
        let channel = |start: u64, stride: u64| -> Vec<Store> {
            (0..8).map(|step| (0, start + step * stride * 4, 4, 0)).collect()
        };
        let alone = [channel(0, 1), channel(64, 1)];
        let among_others = [channel(0, 5), channel(4, 5)];
        assert!(coalesces(&[&[&alone[0], &alone[1]]]));
        assert!(!coalesces(&[&[&alone[0], &alone[1]], &[&among_others[0], &among_others[1]]]));
    }

    #[test]
    fn columns_are_live_until_whoever_restarts_knows_they_are_done() {
        let turn = |first: usize| (first..first + 4).collect::<BTreeSet<usize>>();
        // Two turns that alternate, each drained before the other starts.
        let mut serial = Columns::default();
        // The same turns, the second started before the first is known to be drained.
        let mut overlapped = Columns::default();
        for (columns, known) in [(&mut serial, true), (&mut overlapped, false)] {
            columns.restart(turn(0), BTreeSet::new());
            turn(0).into_iter().for_each(|column| columns.used(column));
            columns.restart(turn(4), if known { turn(0) } else { BTreeSet::new() });
            turn(4).into_iter().for_each(|column| columns.used(column));
        }
        assert_eq!(serial.most_live(), 4);
        assert_eq!(overlapped.most_live(), 8);
    }
}
