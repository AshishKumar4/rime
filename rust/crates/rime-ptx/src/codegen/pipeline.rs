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
    pub(crate) const fn contains(self, pc: usize) -> bool {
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
    /// Every vector stored in this batch combines independently issued global loads.
    pub(crate) paired: bool,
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
    /// Distinct shared-memory start offsets observed per issuer (`None` = CTA-wide TMA, `Some(w)` =
    /// warp `w`'s copies/fills) across all clusters, merged by per-issuer set union so multiple
    /// warps writing distinct sub-ranges of the same stage never collapse the ring's stage stride.
    stage_starts: BTreeMap<Option<usize>, BTreeSet<u32>>,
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
    pub(crate) stores: StoreRuns,
    /// The first break of each rule that a single event decides: in which cluster, where, and what it conflicts with.
    broken: BTreeMap<OverlapRule, (usize, usize, usize)>,
    /// The cluster being run, by its place in the audit.
    cluster: usize,
}

impl Pipelines {
    pub(crate) fn new(smem_bytes: u32) -> Self {
        Self { used_words: vec![false; smem_bytes as usize / 4], ..Self::default() }
    }

    /// One that saw nothing yet, for the same kernel.
    pub(crate) fn apart(&self) -> Self {
        Self::new(4 * self.used_words.len() as u32)
    }

    /// Whether some stage was loaded three times for one tile, or nothing is loaded. By then every stage was
    /// refilled, which shows the stages of a ring whose first loads are statements of their own.
    pub(crate) fn turned_over(&self) -> bool {
        let trips = self.rings.iter().flat_map(|ring| ring.trips.values().flat_map(BTreeMap::keys));
        let stages = self.rings.iter().map(|ring| ring.stages).max();
        stages.is_none_or(|stages| trips.max().is_some_and(|trip| *trip > 2 * stages))
    }

    /// Whether a ring may have more stages than a run of `tiles` tiles turns over (`turned_over`): one seen with half as
    /// many or more, as a run shows no more stages than it has tiles.
    pub(crate) fn may_outrun(&self, tiles: u64) -> bool {
        self.rings.iter().any(|ring| 2 * ring.stages as u64 >= tiles)
    }

    pub(crate) fn use_word(&mut self, word: usize) {
        if let Some(used) = self.used_words.get_mut(word) {
            *used = true;
        }
    }

    pub(crate) fn note_tensor_memory(&mut self, allocated: u32, live: u32) {
        self.tmem = (self.tmem.0.max(allocated), self.tmem.1.max(live));
    }

    /// Whether allocated tensor memory still exceeds what any launch so far held live at once.
    pub(crate) fn idle_tmem(&self) -> bool {
        let (allocated, live) = self.tmem;
        allocated > live.next_power_of_two().max(32)
    }

    pub(crate) fn note_stage(&mut self, bytes: u32) {
        self.stage_bytes = self.stage_bytes.max(bytes);
    }

    /// `rule` broken by the statement at `at`, because of the one at `because`.
    pub(crate) fn note_break(&mut self, rule: OverlapRule, at: usize, because: usize) {
        let first = self.broken.entry(rule).or_insert((self.cluster, at, because));
        if self.cluster < first.0 {
            *first = (self.cluster, at, because);
        }
    }

    /// Notes what follows as done by the cluster in place `cluster` of the audit.
    pub(crate) fn start(&mut self, cluster: usize) {
        self.cluster = cluster;
    }

    /// Adds what `other` saw of the same kernel. The result is the same in whichever order clusters are added up.
    /// Returns what the sets of [`Self::stores`] that `other` numbered are here.
    pub(crate) fn add(&mut self, other: Self) -> Vec<u32> {
        other.rings.into_iter().for_each(|ring| self.merge(ring));
        self.stage_bytes = self.stage_bytes.max(other.stage_bytes);
        self.note_tensor_memory(other.tmem.0, other.tmem.1);
        for (used, other) in self.used_words.iter_mut().zip(other.used_words) {
            *used |= other;
        }
        for (rule, found) in other.broken {
            let first = self.broken.entry(rule).or_insert(found);
            *first = found.min(*first);
        }
        self.stores.add(other.stores)
    }

    /// Adds the batches one issuer (a CTA's TMA loads, or a lane's copies) ran, in order. `issued_by` finds
    /// the statement of a completion. `waits` tells which loads the issuer cannot help seeing arrive before it
    /// refills a stage: those up to the step whose stage was freed last. The most batches in one trip.
    pub(crate) fn note_batches(
        &mut self,
        issuer: Option<usize>,
        loops: &[Loop],
        queues: &Queues,
        batches: &[Batch],
        waits: &OwnWaits,
        issued_by: impl Fn(Completion) -> usize,
    ) -> usize {
        let mut longest = 0;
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
                longest = longest.max(trip.len());
                note_trip(&mut trips, trip.len(), in_flight(trip, batches));
            }
            let live_max = ring.iter().map(live).max().unwrap_or(0);
            self.merge(Ring {
                stages,
                stage_starts: BTreeMap::from([(issuer, all)]),
                live: live_max,
                trips: BTreeMap::from([(closed_by.clone(), trips)]),
                closed_by,
            });
        }
        longest
    }

    fn merge(&mut self, mut ring: Ring) {
        let (same, others): (Vec<Ring>, Vec<Ring>) =
            self.rings.drain(..).partition(|known| !known.closed_by.is_disjoint(&ring.closed_by));
        self.rings = others;
        for known in same {
            ring.closed_by.extend(known.closed_by);
            ring.stages = ring.stages.max(known.stages);
            for (issuer, starts) in known.stage_starts {
                ring.stage_starts.entry(issuer).or_default().extend(starts);
            }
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
        for (rule, (_, at, because)) in &self.broken {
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
        // The first to break a rule is reported, whichever cluster ran first.
        let mut rings: Vec<&Ring> = self.rings.iter().collect();
        rings.sort_by(|a, b| a.closed_by.cmp(&b.closed_by));
        for ring in rings {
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
        let mut stage_bytes = self.stage_bytes as usize;
        if stage_bytes > 0 {
            for ring in &self.rings {
                for issuer_starts in ring.stage_starts.values() {
                    let starts: Vec<u32> = issuer_starts.iter().copied().collect();
                    if starts.len() >= 2 {
                        let stride_words = starts
                            .windows(2)
                            .map(|w| ((w[1] - w[0]) as usize) / 4)
                            .min()
                            .unwrap_or(0);
                        // Count words written in EVERY stage of the ring (whether placed after the
                        // issuer's anchor at `s + off` or before it at `s - (stride - off)`, e.g.
                        // copied A before TMA/cp.async B), excluding one-off workspace in gaps.
                        let common_words = (0..stride_words)
                            .filter(|&off| {
                                let fwd = starts.iter().all(|&s| {
                                    self.used_words.get((s as usize) / 4 + off).copied().unwrap_or(false)
                                });
                                let back = stride_words - off;
                                let bwd = starts.iter().all(|&s| {
                                    let w = (s as usize) / 4;
                                    w >= back && self.used_words.get(w - back).copied().unwrap_or(false)
                                });
                                fwd || bwd
                            })
                            .count();
                        stage_bytes = stage_bytes.max(4 * common_words);
                    }
                }
            }
        }
        if stage_bytes > 0 && bytes >= stage_bytes {
            return Some(format!(
                "shared bytes {at}..{} are allocated and never used: room for another stage of {stage_bytes} bytes",
                at + bytes,
            ));
        }
        // `tcgen05.alloc` takes a power of two from 32 up.
        if self.idle_tmem() {
            let (allocated, live) = self.tmem;
            return Some(format!(
                "{allocated} tensor-memory columns are allocated, and never more than {live} hold values \
                 at once"
            ));
        }
        None
    }
}

/// A set of tensor-memory columns.
#[derive(Debug, Clone, Copy, Default)]
struct ColumnSet([u64; 8]);

impl ColumnSet {
    const COLUMNS: usize = 8 * u64::BITS as usize;

    const fn insert(&mut self, column: usize) {
        self.0[column / 64] |= 1 << (column % 64);
    }

    const fn has(&self, column: usize) -> bool {
        self.0[column / 64] >> (column % 64) & 1 == 1
    }
}

/// Which tensor-memory columns of one CTA hold values that something still reads.
///
/// Time advances at each restart: a product that starts over in columns rather than adding to them.
#[derive(Debug, Clone)]
pub(crate) struct Columns {
    /// Per restart, the columns whose accesses its issuer had all observed.
    finished: Vec<ColumnSet>,
    current: Vec<Option<Held>>,
    past: Vec<(usize, Held)>,
}

impl Default for Columns {
    fn default() -> Self {
        Self { finished: Vec::new(), current: vec![None; ColumnSet::COLUMNS], past: Vec::new() }
    }
}

/// When a column got its value and when that was last used, both in restarts so far.
#[derive(Debug, Clone, Copy)]
struct Held {
    since: usize,
    last_used: usize,
}

impl Columns {
    pub(crate) fn in_use(&self) -> impl Iterator<Item = usize> + '_ {
        self.current.iter().enumerate().filter(|(_, held)| held.is_some()).map(|(column, _)| column)
    }

    pub(crate) fn used(&mut self, column: usize) {
        let now = self.finished.len();
        self.current[column].get_or_insert(Held { since: now, last_used: now }).last_used = now;
    }

    pub(crate) fn restart(
        &mut self,
        columns: impl IntoIterator<Item = usize>,
        finished: impl IntoIterator<Item = usize>,
    ) {
        let now = self.finished.len();
        for column in columns {
            let held = self.current[column].replace(Held { since: now, last_used: now });
            self.past.extend(held.filter(|held| held.since < now).map(|held| (column, held)));
        }
        let mut done = ColumnSet::default();
        finished.into_iter().for_each(|column| done.insert(column));
        self.finished.push(done);
    }

    /// The most columns that held a value at one restart, counting those it starts. A value lives while
    /// something still uses it, or while whoever restarts cannot know that the last use is over.
    pub(crate) fn most_live(&self) -> u32 {
        let current = self.current.iter().enumerate().filter_map(|(c, held)| held.map(|held| (c, held)));
        let mut live = vec![ColumnSet::default(); self.finished.len()];
        let mut first = vec![usize::MAX; ColumnSet::COLUMNS];
        for (column, held) in self.past.iter().copied().chain(current) {
            for at in live.iter_mut().take(held.last_used.max(held.since + 1)).skip(held.since) {
                at.insert(column);
            }
            first[column] = first[column].min(held.since);
        }
        for (now, (live, finished)) in live.iter_mut().zip(&self.finished).enumerate() {
            for (column, since) in first.iter().enumerate() {
                if *since < now && !finished.has(column) {
                    live.insert(column);
                }
            }
        }
        live.iter().map(|live| live.0.iter().map(|word| word.count_ones()).sum::<u32>()).max().unwrap_or(0)
    }
}

/// A scalar store to global memory, but for where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScalarStore {
    pub(crate) pc: usize,
    pub(crate) bytes: u32,
    /// Synchronizations of its warp so far.
    pub(crate) epoch: u32,
    /// The innermost loop around the statement, and the laps taken of the loops around that one.
    pub(crate) step_of: (Option<usize>, u32),
}

/// Scalar stores in a row, each where the last one ended and none past a synchronization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Run {
    last: Option<ScalarStore>,
    /// The statement that started it.
    first: usize,
    bytes: u64,
    /// Statements that stored one after the other, until the run filled a vector: a set of [`Pairs`].
    pairs: u32,
    filled: bool,
}

const LANES: usize = 32;

/// The runs of a warp's lanes.
#[derive(Debug, Clone)]
pub(crate) struct LaneRuns {
    /// Where each lane's last store ended.
    ends: [u64; LANES],
    /// Runs that are the same but for where, each with its lanes. Every lane is in one.
    alike: Vec<(u32, Run)>,
}

impl Default for LaneRuns {
    fn default() -> Self {
        Self { ends: [0; LANES], alike: vec![(u32::MAX, Run::default())] }
    }
}

impl LaneRuns {
    /// Ends the runs of the lanes of `mask`.
    pub(crate) fn end(&mut self, mask: u32) {
        self.replace(mask, |_, lanes, next| next.push((lanes, Run::default())));
    }

    /// Gives the lanes of `mask` the runs `then` puts in place of each group of them.
    fn replace(&mut self, mask: u32, mut then: impl FnMut(Run, u32, &mut Vec<(u32, Run)>)) {
        let mut next = Vec::with_capacity(self.alike.len() + 1);
        for (lanes, run) in std::mem::take(&mut self.alike) {
            if lanes & !mask != 0 {
                next.push((lanes & !mask, run));
            }
            if lanes & mask != 0 {
                then(run, lanes & mask, &mut next);
            }
        }
        for (lanes, run) in next {
            match self.alike.iter_mut().find(|(_, known)| *known == run) {
                Some((known, _)) => *known |= lanes,
                None => self.alike.push((lanes, run)),
            }
        }
    }
}

/// A pair of statements that stored one after the other.
type Pair = (usize, usize);

/// Sets of pairs, each by a number; 0 is the empty one.
#[derive(Debug, Clone)]
struct Pairs {
    sets: Vec<BTreeSet<Pair>>,
    /// The last set and pair asked for, and the set they make: a loop asks for the same ones every time.
    last: (u32, Pair, u32),
}

impl Default for Pairs {
    fn default() -> Self {
        Self { sets: vec![BTreeSet::new()], last: (u32::MAX, (0, 0), 0) }
    }
}

impl Pairs {
    /// The set of `set` and `pair`.
    fn with(&mut self, set: u32, pair: Pair) -> u32 {
        if (self.last.0, self.last.1) != (set, pair) {
            let mut more = self.sets[set as usize].clone();
            more.insert(pair);
            self.last = (set, pair, self.number(more));
        }
        self.last.2
    }

    fn number(&mut self, set: BTreeSet<Pair>) -> u32 {
        let known = self.sets.iter().position(|known| *known == set);
        known.unwrap_or_else(|| {
            self.sets.push(set);
            self.sets.len() - 1
        }) as u32
    }
}

/// What the scalar stores of one launch show.
#[derive(Debug, Clone, Default)]
pub(crate) struct LaunchStores {
    /// Pairs of each run that filled 16 bytes, aligned or not, and the first and last statements.
    filling: BTreeSet<(u32, usize, usize)>,
    /// Per statement that started a run: where it first did, whether it did anywhere else, and whether always
    /// on 16 bytes.
    starts: BTreeMap<usize, (u64, bool, bool)>,
}

impl LaunchStores {
    /// Adds what other clusters of the launch showed, whose sets `sets` gives the numbers of here.
    pub(crate) fn add(&mut self, other: Self, sets: &[u32]) {
        self.filling.extend(
            other
                .filling
                .into_iter()
                .map(|(set, first, last)| (sets[set as usize], first, last)),
        );
        for (pc, (at, elsewhere, all_aligned)) in other.starts {
            let known = self.starts.entry(pc).or_insert((at, elsewhere, all_aligned));
            known.1 |= elsewhere || known.0 != at;
            known.2 &= all_aligned;
        }
    }
}

/// Which runs of scalar stores one vector store could replace, over all launches. The extents of a launch may
/// put stores side by side that a stride keeps apart elsewhere (a single channel), or line up rows that
/// are not (a single row), and neither makes a vector.
#[derive(Debug, Clone, Default)]
pub(crate) struct StoreRuns {
    pairs: Pairs,
    /// Statements that stored one after the other in one step of their loop, but not side by side.
    apart: BTreeSet<Pair>,
    /// Pairs of each run that filled 16 bytes in a launch whose runs from that statement all start aligned,
    /// and its first and last statements at that crossing.
    filled: BTreeSet<(BTreeSet<Pair>, usize, usize)>,
}

impl StoreRuns {
    /// The lanes of `mask` store `next`, each at its place in `at`.
    pub(crate) fn store(
        &mut self,
        launch: &mut LaunchStores,
        runs: &mut LaneRuns,
        mask: u32,
        at: &[u64; LANES],
        next: ScalarStore,
    ) {
        let mut beside = 0u32;
        for (lane, (end, at)) in runs.ends.iter().zip(at).enumerate() {
            beside |= u32::from(end == at) << lane;
        }
        let mut started = 0u32;
        runs.replace(mask, |run, lanes, then| {
            let follows = run.last.filter(|last| last.epoch == next.epoch);
            let on = if follows.is_some() { lanes & beside } else { 0 };
            if let Some(last) = follows.filter(|_| on != 0) {
                let pairs = if run.filled { 0 } else { self.pairs.with(run.pairs, (last.pc, next.pc)) };
                then.push((on, Run { last: Some(next), pairs, bytes: run.bytes + u64::from(next.bytes), ..run }));
            }
            if lanes & !on != 0 {
                started |= lanes & !on;
                if let Some(last) = follows.filter(|last| last.step_of == next.step_of) {
                    self.apart.insert((last.pc, next.pc));
                }
                let bytes = next.bytes.into();
                then.push((lanes & !on, Run { last: Some(next), first: next.pc, bytes, ..Run::default() }));
            }
            for (_, run) in then.iter_mut().filter(|(lanes, _)| lanes & mask != 0) {
                if !run.filled && run.bytes >= VECTOR_BYTES {
                    launch.filling.insert((std::mem::take(&mut run.pairs), run.first, next.pc));
                    run.filled = true;
                }
            }
        });
        if started != 0 {
            let first = at[started.trailing_zeros() as usize];
            let (known, elsewhere, all_aligned) = launch.starts.entry(next.pc).or_insert((first, false, true));
            for (_, at) in at.iter().enumerate().filter(|(lane, _)| started >> lane & 1 == 1) {
                *elsewhere |= *at != *known;
                *all_aligned &= at.is_multiple_of(VECTOR_BYTES);
            }
        }
        for (lane, (end, at)) in runs.ends.iter_mut().zip(at).enumerate() {
            *end = if mask >> lane & 1 == 1 { at.wrapping_add(next.bytes.into()) } else { *end };
        }
    }

    /// Adds what `other` saw; what its sets are here, by their numbers there.
    fn add(&mut self, other: Self) -> Vec<u32> {
        self.apart.extend(other.apart);
        self.filled.extend(other.filled);
        other.pairs.sets.into_iter().map(|set| self.pairs.number(set)).collect()
    }

    /// Takes over what a launch that ended showed.
    pub(crate) fn end_launch(&mut self, launch: LaunchStores) {
        for (pairs, first, last) in launch.filling {
            if matches!(launch.starts.get(&first), Some((_, true, true))) {
                self.filled.insert((self.pairs.sets[pairs as usize].clone(), first, last));
            }
        }
    }

    /// The first and last statement of a run that a vector store could replace.
    fn vector(&self) -> Option<(usize, usize)> {
        let (_, first, last) = self.filled.iter().find(|(pairs, _, _)| pairs.is_disjoint(&self.apart))?;
        Some((*first, *last))
    }
}

fn note_trip(trips: &mut BTreeMap<usize, usize>, batches: usize, in_flight: usize) {
    let least = trips.entry(batches).or_insert(in_flight);
    *least = (*least).min(in_flight);
}

/// The fewest batches in flight, itself included, when a batch of `trip` after the first was issued: those of the
/// trip, and all that their issuer issued since the one before. Loads ahead of a loop may be statements of
/// their own, which only a longer loop shows to be part of the ring. A trip of one batch has nothing to
/// overlap with. Plain loads can also overlap within a fill, when every
/// store combines two reads issued before either result was consumed.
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
    if trip.iter().all(|i| issued[*i].paired) { least.max(2) } else { least }
}

/// The loops around a statement: the innermost, and those around that one.
#[derive(Debug, Clone, Default)]
pub(crate) struct Around {
    innermost: Option<usize>,
    outer: Vec<usize>,
}

impl Around {
    pub(crate) fn new(loops: &[Loop], pc: usize) -> Self {
        let around = |l: &usize| loops[*l].contains(pc);
        let innermost = (0..loops.len()).filter(around).min_by_key(|l| loops[*l].last - loops[*l].first);
        let outer = (0..loops.len()).filter(around).filter(|l| Some(*l) != innermost).collect();
        Self { innermost, outer }
    }

    /// A new turn begins whenever any enclosing loop takes its back edge.
    pub(crate) fn turn(&self, laps: &[u32]) -> u64 {
        self.innermost.iter().chain(&self.outer).map(|i| u64::from(laps[*i])).sum()
    }

    /// The innermost loop, and the laps taken of the others, of the `laps` taken of each loop.
    pub(crate) fn step(&self, laps: &[u32]) -> (Option<usize>, u32) {
        (self.innermost, self.outer.iter().map(|l| laps[*l]).sum())
    }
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

/// Group by closing instruction or the entire physical stage. A tile can
/// overlay a different, shorter transfer beginning at the same SMEM address.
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
        let same_stage = *by_stage.entry((batch.stage, batch.end)).or_insert(i);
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

    #[test]
    fn unrelated_panels_can_reuse_the_same_base_before_a_rotating_load() {
        let transient = 49_152;
        let visit = |site, stage, bytes, time| Batch {
            closed_by: site, paired: false, stage, end: stage + bytes, bytes,
            done: (0, time), known: vec![time - 1], needed: vec![time - 1],
            live: Vec::new(), laps: Vec::new(),
        };
        let check = |prologue, loop_body| {
            let mut seen = Pipelines::new(98_304);
            seen.note_batches(None, &[], &Queues::default(), &[prologue, loop_body],
                &OwnWaits::Nothing, |_| unreachable!());
            seen.defects(98_304, 232_448, |pc| pc.to_string())
                .into_iter().any(|d| d.rule == OverlapRule::LoadsInFlight)
        };
        let fill = visit(2, transient, 16_384, 2);
        // A prologue that fills two panels once is a different transfer.
        assert!(!check(visit(1, transient, 32_768, 1), fill.clone()));
        // Separate prologue and steady-state instructions with one physical
        // stage must still expose serialization.
        assert!(check(visit(1, transient, 16_384, 1), fill.clone()));
        // A single copy site rotating between stages remains one stream.
        assert!(check(visit(2, 32_768, 16_384, 1), fill));
    }

    /// A store's statement, address, bytes and synchronizations before it.
    type Store = (usize, u64, u32, u32);

    /// The first and last statements of a run a vector store could replace across `launches`.
    fn coalesced_span(launches: &[&[&[Store]]]) -> Option<(usize, usize)> {
        let mut runs = StoreRuns::default();
        for launch in launches {
            let mut shown = LaunchStores::default();
            for lane in *launch {
                let mut run = LaneRuns::default();
                for &(pc, at, bytes, epoch) in *lane {
                    let store = ScalarStore { pc, bytes, epoch, step_of: (Some(0), 0) };
                    runs.store(&mut shown, &mut run, 1, &[at; LANES], store);
                }
            }
            runs.end_launch(shown);
        }
        runs.vector()
    }

    /// Whether a vector store could replace scalar ones of `launches`, given per launch and lane.
    fn coalesces(launches: &[&[&[Store]]]) -> bool {
        coalesced_span(launches).is_some()
    }

    /// Three clusters that each break the same rules in places of their own, in every order and on one to three
    /// threads.
    #[test]
    fn what_is_reported_does_not_depend_on_who_ran_when() {
        let report = |threads: &[&[usize]]| {
            let mut all = Pipelines::new(64);
            for clusters in threads {
                let mut seen = all.apart();
                for &cluster in *clusters {
                    seen.start(cluster);
                    seen.note_break(OverlapRule::NeededWaits, 50 - cluster, 40);
                    seen.note_break(OverlapRule::NeededWaits, 60, 40);
                    let closed_by = BTreeSet::from([[20, 30, 10][cluster]]);
                    seen.merge(Ring { closed_by, stages: 2, live: 1, trips: BTreeMap::new(), stage_starts: BTreeMap::new() });
                }
                all.add(seen);
            }
            format!("{:?}", all.defects(64, 64, |pc| pc.to_string()))
        };
        let first = report(&[&[0, 1, 2]]);
        assert!(first.contains("`50` waits for `40`") && first.contains("once: `10`"), "{first}");
        let others: [&[&[usize]]; 6] =
            [&[&[2, 1, 0]], &[&[1, 0, 2]], &[&[2, 1], &[0]], &[&[0], &[2, 1]], &[&[1], &[2], &[0]], &[&[2], &[0, 1]]];
        for threads in others {
            assert_eq!(report(threads), first, "{threads:?}");
        }
    }

    #[test]
    fn mixed_writer_stage_footprint_is_order_independent_and_excludes_one_off_workspace() {
        let mark_range = |p: &mut Pipelines, lo: usize, hi: usize| {
            for w in (lo / 4)..(hi / 4) {
                p.use_word(w);
            }
        };

        // 1. Order independence: two clusters share `closed_by`, observing `{0, 32}` vs `{0, 64}`,
        //    batch=16, used 0..96 in a 128-byte allocation, live=stages. Both merge orders must agree
        //    and catch the 32-byte idle tail (96..128 >= min stride 32).
        let single = |starts: &[u32]| BTreeMap::from([(None, starts.iter().copied().collect())]);
        let run_order = |first_starts: &[u32], second_starts: &[u32]| {
            let mut a = Pipelines::new(128);
            a.note_stage(16);
            mark_range(&mut a, 0, 96);
            a.merge(Ring {
                closed_by: BTreeSet::from([10]),
                stages: 2,
                stage_starts: single(first_starts),
                live: 2,
                trips: BTreeMap::new(),
            });
            let mut b = Pipelines::new(128);
            b.note_stage(16);
            mark_range(&mut b, 0, 96);
            b.merge(Ring {
                closed_by: BTreeSet::from([10]),
                stages: 2,
                stage_starts: single(second_starts),
                live: 2,
                trips: BTreeMap::new(),
            });
            a.add(b);
            a.defects(128, 128, |pc| pc.to_string())
        };
        let ab = run_order(&[0, 32], &[0, 64]);
        let ba = run_order(&[0, 64], &[0, 32]);
        assert_eq!(ab, ba, "LiveBuffers defect must not depend on cluster merge order");
        assert!(
            ab.iter().any(|d| d.rule == OverlapRule::LiveBuffers && d.what.contains("96..128")),
            "expected LiveBuffers for 96..128 idle room, got {ab:?}"
        );

        // 2. Mixed-writer stage (batch=16 TMA + 48 B staging/zero-fill = 64 B/stage across 3 stages
        //    at 0, 64, 128): 32 B trailer slack is clean, while a 64 B extra idle stage is caught.
        let mk_mixed = |smem: u32| {
            let mut p = Pipelines::new(smem);
            p.note_stage(16);
            mark_range(&mut p, 0, 192);
            p.merge(Ring {
                closed_by: BTreeSet::from([20]),
                stages: 3,
                stage_starts: single(&[0, 64, 128]),
                live: 3,
                trips: BTreeMap::new(),
            });
            p.defects(smem, smem, |pc| pc.to_string())
        };
        assert!(mk_mixed(224).is_empty(), "32 B trailer slack < 64 B stage must be clean");
        let extra = mk_mixed(256);
        assert!(
            extra.iter().any(|d| d.rule == OverlapRule::LiveBuffers && d.what.contains("192..256")),
            "64 B extra idle stage must be caught, got {extra:?}"
        );

        // 3. One-off shared workspace sitting in a gap between stage starts (stages at 0 and 64 each
        //    write 32 B; unrelated workspace writes 32..64 once; 96..128 is idle): common per-stage
        //    footprint is 32 B (excluding 32..64), so 96..128 (32 B) is still reported as idle!
        let mut gap = Pipelines::new(128);
        gap.note_stage(16);
        mark_range(&mut gap, 0, 32);   // stage 0
        mark_range(&mut gap, 32, 64);  // one-off workspace in gap
        mark_range(&mut gap, 64, 96);  // stage 1
        gap.merge(Ring {
            closed_by: BTreeSet::from([30]),
            stages: 2,
            stage_starts: single(&[0, 64]),
            live: 2,
            trips: BTreeMap::new(),
        });
        let gap_defects = gap.defects(128, 128, |pc| pc.to_string());
        assert!(
            gap_defects.iter().any(|d| d.rule == OverlapRule::LiveBuffers && d.what.contains("96..128")),
            "one-off workspace in gap must not inflate stage footprint to hide 96..128: {gap_defects:?}"
        );

        // 4. Multi-warp mixed-writer stage (`[A: 48B generic, B: 16B cp.async]` split across warps 0
        //    and 1 at offsets +48 and +56 within each 64 B stage): separating starts per issuer keeps
        //    the 64 B stage stride intact instead of collapsing to the 8 B intra-stage warp offset.
        let mk_a_before_b = |smem: u32| {
            let mut p = Pipelines::new(smem);
            p.note_stage(16);
            mark_range(&mut p, 0, 192);
            p.merge(Ring {
                closed_by: BTreeSet::from([35]),
                stages: 3,
                stage_starts: BTreeMap::from([(Some(0), BTreeSet::from([48, 112, 176]))]),
                live: 3,
                trips: BTreeMap::new(),
            });
            p.merge(Ring {
                closed_by: BTreeSet::from([35]),
                stages: 3,
                stage_starts: BTreeMap::from([(Some(1), BTreeSet::from([56, 120, 184]))]),
                live: 3,
                trips: BTreeMap::new(),
            });
            p.defects(smem, smem, |pc| pc.to_string())
        };
        assert!(mk_a_before_b(224).is_empty(), "32 B trailer slack < 64 B [A, B] stage must be clean");
        assert!(
            mk_a_before_b(256).iter().any(|d| d.rule == OverlapRule::LiveBuffers && d.what.contains("192..256")),
            "64 B idle tail after [A, B] stages must still be caught"
        );

        // 5. Scalar-shared kernels with no TMA/cp.async ring (`stage_bytes == 0`, e.g. recurrence fills)
        //    must not invent a stage size from `stage_starts` and flag unused workspace.
        let mut no_ring = Pipelines::new(128);
        mark_range(&mut no_ring, 0, 64);
        no_ring.merge(Ring {
            closed_by: BTreeSet::from([40]),
            stages: 2,
            stage_starts: single(&[0, 32]),
            live: 2,
            trips: BTreeMap::new(),
        });
        assert!(no_ring.defects(128, 128, |pc| pc.to_string()).is_empty());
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

    /// Runs of the same statements may start at either. That those from one are not aligned says nothing of the other.
    #[test]
    fn a_run_is_judged_by_the_statement_it_starts_at() {
        let alternating = |first: usize, start: u64| -> Vec<Store> {
            (0..4).map(|i| (1 + (first - 1 + i) % 2, start + 4 * i as u64, 4, 0)).collect()
        };
        let (skewed, low, high) = (alternating(1, 4), alternating(2, 32), alternating(2, 64));
        assert_eq!(coalesced_span(&[&[&skewed, &low, &high]]), Some((2, 1)));
        assert_eq!(coalesced_span(&[&[&low, &skewed, &high]]), Some((2, 1)));
        assert_eq!(coalesced_span(&[&[&low, &high, &skewed]]), Some((2, 1)));
        assert!(!coalesces(&[&[&skewed, &low]]));
        // Alternating `A, B, A, B` (`1, 2, 1, 2`) at two aligned bases must report `(1, 2)` rather
        // than `(1, 1)` from the BTreeSet maximum pair `(2, 1)`.
        assert_eq!(coalesced_span(&[&[&alternating(1, 0), &alternating(1, 32)]]), Some((1, 2)));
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
