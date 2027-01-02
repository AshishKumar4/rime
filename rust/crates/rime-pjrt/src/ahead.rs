//! Memory for what a program makes of its arguments long before it needs it, as weights that are gathered from other
//! devices or become another type.
//!
//! Such work waits for nothing, so all of it starts at once, and what it makes is held until it is used: every layer's
//! weights, where a model is written out layer by layer. All a program does is made of its arguments in the end. This is
//! what could as well begin much later, as the layers' own work, each of which waits for the last, could not.
//!
//! Here such work takes over the memory of tensors of as many bytes whose use is over by then. It then waits for all that
//! used what was there, as the plan sees by itself.
//!
//! What is used again long after, as weights are on the way back, is held until then, unless the program does not fit the
//! device's memory so. Then it is made again, what would be held the longest first, and no more of it than it takes to fit.
//!
//! To share is to cost no time. So the steps are gone through as if each took as long as the device's speeds say, one
//! exchange after the other on the link, beside one kernel after the other. Then each step like these is put as late as
//! is early enough for whatever uses it, and a tensor is used again if nothing needs what it holds by then. Exchanges are
//! so hidden behind the kernels before those that need them, as far as these take long enough, whether there is anything
//! to share or not.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};

use rime_graph::Memory;

use crate::compile::{Action, Step, Tensor, Until};
use crate::partition::Speeds;

mod activations;
pub(super) use activations::Releases;

/// Re-execution must produce the same bits for the old and new readers,
/// independently of the caller's policy about *different* runs.
fn repeatable(action: &Action) -> bool {
    match action {
        Action::Launch(kernel) => kernel.repeatable(),
        Action::Copy | Action::Zero | Action::Peer(..) | Action::Land { .. } => true,
        Action::Exchange(what, shapes) => {
            use crate::exchange::Kind;
            !matches!(what.kind, Kind::AllReduce(_) | Kind::ReduceScatter { .. })
                || shapes.iter().all(|shape| shape.element.is_integer())
        }
        Action::Define(_)
        | Action::Loop { .. }
        | Action::Transfer { .. }
        | Action::CustomCall(_)
        | Action::Barrier => false,
    }
}

/// Policy bounding workspace peak growth during [`share`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OverlapBudget {
    /// Unbounded memory: overlap independent compute with collectives and double-buffer prefetches.
    Unbounded,
    /// Hard workspace peak cap (`pre_times_peak.max(limit)`) enforced on final post-sharing lifetimes.
    Limit(u64),
    /// Memory-pressure rematerialization: skip speculative compute-overlap hoisting while retaining
    /// baseline `Times::of` FSDP prefetching and buffer sharing.
    PrefetchOnly,
}

/// Computes `tensor -> reused_root` buffer sharing renames for `order` under timeline `times`.
fn share_names(
    steps: &[Step],
    is_own: &dyn Fn(&usize) -> bool,
    uses: &Uses<'_>,
    registered: &HashMap<usize, BTreeSet<u32>>,
    speeds: &Speeds,
    order: &[usize],
    times: &Times,
) -> HashMap<usize, usize> {
    let mut places = vec![0; order.len()];
    order.iter().enumerate().for_each(|(place, nth)| places[*nth] = place);
    // The last access includes every write. In particular, the final
    // write of a loop-carried value may outlive its last reader.
    let over = |tensor: usize| {
        let users = uses.read(tensor).iter().chain(uses.wrote(tensor));
        users.fold((0.0f64, 0), |(end, last), &i| (end.max(times.ends[i]), last.max(places[i])))
    };
    // A whole workspace buffer needs one place from its first write
    // through its final access. A later update does not prevent sharing
    // before or after that interval.
    let initializes = |tensor: usize, by: usize| {
        is_own(&tensor)
            && uses.wrote(tensor).first() == Some(&by)
            && uses.read(tensor).iter().all(|&nth| places[nth] > places[by])
    };
    // Renaming unites the entire lifetimes. An ordinary tensor must
    // never prolong an exchange's registration (or vice versa). The
    // graph can still lend gaps between disjoint lifetimes across arenas.
    let mut held = HashMap::new();
    let mut names: HashMap<usize, usize> = HashMap::new();
    for nth in order.iter().copied() {
        let step = &steps[nth];
        for (index, &tensor) in step.writes.iter().enumerate() {
            let bytes = uses.tensors[tensor].shape.bytes();
            if bytes == 0 || !initializes(tensor, nth) {
                continue;
            }
            // A split product needs its inputs at launch, but its
            // independent clear can start as soon as the destination
            // is free. Leave it time to finish beside earlier work.
            let cleared = match &step.action {
                Action::Launch(kernel) => kernel.cleared_bytes(index, step.writes.len(), bytes),
                _ => 0,
            };
            let may_wait = cleared > 0 || times.early[nth] || matches!(step.action, Action::Zero | Action::Copy);
            let available = times.begins[nth] - cleared as f64 / speeds.memory;
            let all: &mut Vec<(usize, End)> = held.entry((bytes, registered.get(&tensor))).or_default();
            // The one that has been free for the shortest time, so that others stay free for what starts sooner.
            let is_free = |over: f64, last: usize| may_wait && over <= available && last < places[nth];
            let free = all.iter_mut().filter(|(_, (over, last))| is_free(*over, *last));
            match free.max_by(|(_, (a, _)), (_, (b, _))| a.total_cmp(b)) {
                Some((known, until)) => {
                    names.insert(tensor, *known);
                    *until = over(tensor);
                }
                None => all.push((tensor, over(tensor))),
            }
        }
    }
    names
}

/// Exact aligned workspace peak for `order` after applying `names` buffer-sharing renames.
fn post_sharing_peak(
    steps: &[Step],
    is_own: &dyn Fn(&usize) -> bool,
    uses: &Uses<'_>,
    tensors: &[Tensor],
    order: &[usize],
    names: &HashMap<usize, usize>,
) -> u64 {
    let n = order.len();
    let mut span: HashMap<usize, (usize, usize)> = HashMap::new();
    for (pos, &nth) in order.iter().enumerate() {
        for &id in steps[nth].reads.iter().chain(&steps[nth].writes) {
            let raw = Tensor::root(tensors, id);
            let root = *names.get(&raw).unwrap_or(&raw);
            if !is_own(&root) || uses.wrote(root).is_empty() || tensors[root].shape.bytes() == 0 {
                continue;
            }
            span.entry(root)
                .and_modify(|(lo, hi)| {
                    *lo = (*lo).min(pos);
                    *hi = (*hi).max(pos);
                })
                .or_insert((pos, pos));
        }
    }
    let mut alloc = vec![0u64; n];
    let mut freed = vec![0u64; n];
    for (root, (lo, hi)) in span {
        let bytes = (tensors[root].shape.bytes() as u64).next_multiple_of(rime_graph::ALIGN);
        alloc[lo] = alloc[lo].saturating_add(bytes);
        freed[hi] = freed[hi].saturating_add(bytes);
    }
    let (mut live, mut peak) = (0u64, 0u64);
    for p in 0..n {
        live = live.saturating_add(alloc[p]);
        peak = peak.max(live);
        live = live.saturating_sub(freed[p]);
    }
    peak
}

/// Has `steps` hold what they make ahead only as long as it takes. What they share is of the `memory` that the program
/// alone sees, and where they are the turn of a loop, of its `own`. `budget` governs workspace peak bounds during
/// collective overlap and timeline placement.
pub(crate) fn share(
    steps: &mut Vec<Step>,
    tensors: &mut Vec<Tensor>,
    memory: &mut Vec<Memory>,
    speeds: &Speeds,
    budget: OverlapBudget,
) {
    let registered = crate::placement::registrations(steps, tensors);
    share_frame(steps, None, tensors, memory, speeds, budget, &registered);
}

fn share_frame(
    steps: &mut Vec<Step>,
    own: Option<&mut Vec<usize>>,
    tensors: &mut Vec<Tensor>,
    memory: &mut Vec<Memory>,
    speeds: &Speeds,
    budget: OverlapBudget,
    registered: &HashMap<usize, BTreeSet<u32>>,
) {
    for step in steps.iter_mut() {
        match &mut step.action {
            Action::Loop { until: Until::Choice | Until::Select(_), steps: arms, .. } => {
                // Keep arm order fixed (`Until::Select` indexes arms by position `0..N` and
                // `abi/ffi.rs` walks custom calls in pre-order); schedule inside each arm body.
                for arm in arms {
                    if let Action::Loop { own, steps, .. } = &mut arm.action {
                        share_frame(steps, Some(own), tensors, memory, speeds, budget, registered);
                    }
                }
            }
            Action::Loop { own, steps, .. } => {
                share_frame(steps, Some(own), tensors, memory, speeds, budget, registered);
            }
            _ => {}
        }
    }
    let is_own = |tensor: &usize| match &own {
        Some(own) => own.contains(tensor),
        None => matches!(memory[*tensor], Memory::Workspace { .. }),
    };
    let mut uses = Uses::build(steps, tensors, false);
    // Keep hard control/host boundaries (`Loop`, `Transfer`, `CustomCall`) fenced across all passes,
    // while allowing `order_for_memory` to delay unused producers past `Action::Barrier` (e.g.
    // checkpoint boundaries); add `Action::Barrier` epoch edges before collective/overlap passes.
    uses.add_fence_edges(steps, false);
    let mut takes: Vec<f64> = steps.iter().map(|step| seconds(step, tensors, speeds)).collect();
    if let Some(order) = order_for_memory(steps, &is_own, &uses) {
        apply_order(steps, &mut takes, &mut uses, &order);
    }
    uses.add_fence_edges(steps, true);
    if let Some(order) = order_exchanges(steps, &is_own, &uses, &takes) {
        apply_order(steps, &mut takes, &mut uses, &order);
    }
    uses.add_link_edges();
    let mut overlap_pinned = Vec::new();
    let overlap_limit = match budget {
        OverlapBudget::Unbounded => Some(None),
        OverlapBudget::Limit(limit) => Some(Some(limit)),
        OverlapBudget::PrefetchOnly => None,
    };
    if let Some(ws_limit) = overlap_limit
        && let Some((order, pinned)) =
            overlap_compute_with_exchanges(steps, &is_own, &uses, &takes, ws_limit)
    {
        apply_order(steps, &mut takes, &mut uses, &order);
        overlap_pinned = pinned;
    }
    let hard_limit = match budget {
        OverlapBudget::Limit(limit) => {
            let pre_ws = WorkspaceTracks::build(steps.len(), &is_own, &uses);
            Some(pre_ws.peak_live(0..steps.len(), &pre_ws.freed_static).max(limit))
        }
        OverlapBudget::Unbounded | OverlapBudget::PrefetchOnly => None,
    };
    let try_timeline = |anchor_non_early: bool| {
        let times = Times::of(steps, &is_own, &uses, &takes, &overlap_pinned, anchor_non_early);
        let order = times.order(&uses.waits);
        let names = share_names(steps, &is_own, &uses, registered, speeds, &order, &times);
        (order, names)
    };
    let fits_limit = |order: &[usize], names: &HashMap<usize, usize>| {
        hard_limit.is_none_or(|cap| post_sharing_peak(steps, &is_own, &uses, tensors, order, names) <= cap)
    };
    let (mut order, mut names) = try_timeline(false);
    if !fits_limit(&order, &names) {
        // Anchor non-early exchanges at their budget-checked compute slot so `Times::of` cannot
        // pull an exchange back ahead of a workspace-releasing step, while still testing whether
        // post-sharing lifetimes fit the bound.
        (order, names) = try_timeline(true);
        if !fits_limit(&order, &names) {
            let identity: Vec<usize> = (0..steps.len()).collect();
            let fallback_times = Times::in_order(steps, &uses, &takes);
            let mut fallback_names = share_names(steps, &is_own, &uses, registered, speeds, &identity, &fallback_times);
            if !fits_limit(&identity, &fallback_names) {
                fallback_names.clear();
            }
            order = identity;
            names = fallback_names;
        }
    }
    let mut old: Vec<Option<Step>> = std::mem::take(steps).into_iter().map(Some).collect();
    steps.extend(order.drain(..).filter_map(|nth| old[nth].take()));
    for step in steps {
        rename(step, &mut names, tensors, memory);
    }
    if let Some(own) = own {
        own.retain(|tensor| !names.contains_key(tensor));
    }
}

/// What an early step of some steps makes, and the later steps that use it, which could have it made again first.
pub(crate) struct Made {
    /// The early step.
    made: usize,
    /// The steps it takes to make what it makes, itself among them.
    from: BTreeSet<usize>,
    /// Each later step that uses what it makes, in their order, with how many times longer than it takes to make that it
    /// would be held for this use since the one before; `None` where what it is made of is not there any more by then.
    uses: Vec<(usize, Option<f64>)>,
}

/// Each `least` for [`remake`] that makes again less than the one before: one, then how many times longer than it takes to
/// make it each use of `all` would hold what it uses, of those that would hold it longer than it takes, from the shortest.
/// At the last, nothing is made again.
pub(crate) fn cuts(all: &[Made]) -> Vec<f64> {
    let longer = all.iter().flat_map(|made| made.uses.iter().filter_map(|(_, longer)| *longer));
    let mut cuts: Vec<f64> = [1.0].into_iter().chain(longer.filter(|longer| *longer > 1.0)).collect();
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    cuts
}

/// What `steps` make ahead of the steps that use it: what they could make again where it would else be held for longer
/// than it takes to make.
pub(crate) fn made(steps: &[Step], tensors: &[Tensor], memory: &[Memory], speeds: &Speeds) -> Vec<Made> {
    let is_own = |tensor: &usize| matches!(memory[*tensor], Memory::Workspace { .. });
    let accesses = Uses::of(steps, tensors);
    let takes: Vec<f64> = steps.iter().map(|step| seconds(step, tensors, speeds)).collect();
    let Times { early, begins, ends } = Times::of(steps, &is_own, &accesses, &takes, &[], false);
    let wrote = |tensor: &usize| accesses.wrote(*tensor);
    let mut all = Vec::new();
    for made in (0..steps.len()).filter(|nth| early[*nth]) {
        let used = steps[made].writes.iter().flat_map(|tensor| accesses.read(*tensor));
        let used: BTreeSet<usize> = used.copied().filter(|nth| !early[*nth]).collect();
        let mut from = BTreeSet::from([made]);
        let mut left = vec![made];
        while let Some(nth) = left.pop() {
            let before = steps[nth].reads.iter().flat_map(&wrote).filter(|by| **by < nth);
            left.extend(before.filter(|by| from.insert(**by)));
        }
        if from.iter().any(|&nth| !repeatable(&steps[nth].action)) { continue; }
        let takes: f64 = from.iter().map(|nth| ends[*nth] - begins[*nth]).sum();
        // The first use is of what the early step made.
        let mut over = f64::INFINITY;
        let mut uses = Vec::with_capacity(used.len());
        for user in used {
            // What it is made of has to be there still.
            let given = from.iter().flat_map(|nth| &steps[*nth].reads);
            let is_there = given.flat_map(wrote).all(|by| from.contains(by) || *by >= user);
            uses.push((user, is_there.then(|| (begins[user] - over) / takes)));
            over = if over.is_finite() { over.max(ends[user]) } else { ends[user] };
        }
        all.push(Made { made, from, uses });
    }
    all
}

/// Has `steps` make again what they make ahead, as `all` has it, for each use for which it would else be held more than
/// `least` times as long as it takes to make, `least` being one at least. Later uses take what is made again for the one
/// before. That takes less memory, and more exchanges. Whether there is any such use.
pub(crate) fn remake(steps: &mut Vec<Step>, tensors: &mut Vec<Tensor>, memory: &mut Vec<Memory>, all: &[Made], least: f64) -> bool {
    // What goes before a step, and what that step reads instead.
    let mut more = Insertions::new();
    for Made { made, from, uses } in all {
        let mut names = HashMap::new();
        for (user, longer) in uses {
            if longer.is_some_and(|longer| longer > least) {
                names.clear();
                let own = &mut more.entry(*user).or_default().0;
                for nth in from {
                    own.push(replay(&steps[*nth], &mut names, tensors, memory));
                }
            }
            if !names.is_empty() {
                more.entry(*user).or_default().1.extend(steps[*made].writes.iter().map(|tensor| (*tensor, names[tensor])));
            }
        }
    }
    splice(steps, more, tensors, memory)
}

type Insertions = HashMap<usize, (Vec<Step>, HashMap<usize, usize>)>;

fn mark_recomputed(step: &mut Step) {
    step.recomputed = true;
    if let Action::Loop { steps, .. } = &mut step.action {
        steps.iter_mut().for_each(mark_recomputed);
    }
}

/// Each replay has its own outputs, including every scratch allocation.
fn replay(
    step: &Step, names: &mut HashMap<usize, usize>, tensors: &mut Vec<Tensor>, memory: &mut Vec<Memory>,
) -> Step {
    let mut again = step.clone();
    mark_recomputed(&mut again);
    for &tensor in &step.writes {
        tensors.push(tensors[tensor].clone());
        memory.push(memory[tensor]);
        names.insert(tensor, tensors.len() - 1);
    }
    rename(&mut again, names, tensors, memory);
    again
}

fn splice(steps: &mut Vec<Step>, more: Insertions, tensors: &mut Vec<Tensor>, memory: &mut Vec<Memory>) -> bool {
    splice_with_removed(steps, more, &HashSet::new(), tensors, memory)
}

fn splice_with_removed(
    steps: &mut Vec<Step>,
    mut more: Insertions,
    removed: &HashSet<usize>,
    tensors: &mut Vec<Tensor>,
    memory: &mut Vec<Memory>,
) -> bool {
    let is_any = !more.is_empty() || !removed.is_empty();
    for (nth, mut step) in std::mem::take(steps).into_iter().enumerate() {
        if let Some((again, mut names)) = more.remove(&nth) {
            steps.extend(again);
            if !removed.contains(&nth) {
                rename(&mut step, &mut names, tensors, memory);
            }
        }
        if !removed.contains(&nth) {
            steps.push(step);
        }
    }
    is_any
}

/// Rebinds a tensor (or a `within` view of a rebound root) through `names`, minting and
/// caching a matching view on the new root when needed.
fn remap_tensor(tensor: &mut usize, names: &mut HashMap<usize, usize>, tensors: &mut Vec<Tensor>, memory: &mut Vec<Memory>) {
    if let Some(&id) = names.get(tensor) {
        *tensor = id;
    } else if let Some((root, from)) = tensors[*tensor].within
        && let Some(&base) = names.get(&root)
    {
        let id = tensors.len();
        let mut view = tensors[*tensor].clone();
        view.within = Some((base, from));
        tensors.push(view);
        memory.push(Memory::Elsewhere);
        names.insert(*tensor, id);
        *tensor = id;
    }
}

/// A new version of a root also gives each of its views a new binding.
/// Earlier readers still need the original binding, including across turns.
fn rename(step: &mut Step, names: &mut HashMap<usize, usize>, tensors: &mut Vec<Tensor>, memory: &mut Vec<Memory>) {
    if names.is_empty() { return; }
    for tensor in step.reads.iter_mut().chain(&mut step.writes) {
        remap_tensor(tensor, names, tensors, memory);
    }
    for (tensor, _) in &mut step.assembling {
        remap_tensor(tensor, names, tensors, memory);
    }
    if let Action::Loop { until, steps, stacks, .. } = &mut step.action {
        for stack in stacks {
            remap_tensor(&mut stack.tensor, names, tensors, memory);
        }
        if let Until::Zero(flag) | Until::Select(flag) | Until::Extent(flag) = until {
            remap_tensor(flag, names, tensors, memory);
        }
        steps.iter_mut().for_each(|step| rename(step, names, tensors, memory));
    }
}

/// When the last step that needs a tensor is over, and its place among all.
type End = (f64, usize);

/// When steps are done, if each takes as long as it is thought to.
struct Times {
    /// Whether a step is of what was there before all steps alone, makes only what the program sees, and could wait.
    early: Vec<bool>,
    begins: Vec<f64>,
    ends: Vec<f64>,
}

/// Versions belong to storage. A view has its own launch parameter, but a write through it
/// changes its root for scheduling, sharing and rematerialization alike.
struct Uses<'a> {
    tensors: &'a [Tensor],
    writers: HashMap<usize, Vec<usize>>,
    readers: HashMap<usize, Vec<usize>>,
    waits: Vec<Vec<usize>>,
    /// Collectives with a shared rank retain issue order. Each rank has
    /// its own CUDA graph and a single ordered NCCL stream in that graph.
    links: Vec<Vec<u32>>,
}

impl<'a> Uses<'a> {
    fn of(steps: &[Step], tensors: &'a [Tensor]) -> Self {
        Self::build(steps, tensors, true)
    }

    fn build(steps: &[Step], tensors: &'a [Tensor], order_links: bool) -> Self {
        let mut writers: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut readers: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut waits = Vec::with_capacity(steps.len());
        let mut links = Vec::with_capacity(steps.len());
        let mut previous = HashMap::new();
        let mut prev_transfer: Option<usize> = None;
        let root = |id: &usize| Tensor::root(tensors, *id);
        for (nth, step) in steps.iter().enumerate() {
            let made = step.reads.iter().chain(&step.writes).filter_map(|id| writers.get(&root(id)));
            let needed = step.writes.iter().filter_map(|id| readers.get(&root(id)));
            let ranks = match &step.action {
                Action::Exchange(what, _) | Action::Peer(what, _) => what.groups.iter().filter(|group| group.len() > 1)
                    .flatten().copied().collect::<Vec<_>>(),
                _ => Vec::new(),
            };
            let mut before: Vec<usize> = made.chain(needed).flatten().copied().collect();
            if order_links {
                before.extend(ranks.iter().filter_map(|rank| previous.insert(*rank, nth)));
            }
            if has_transfer(step)
                && let Some(prev) = prev_transfer.replace(nth)
            {
                before.push(prev);
            }
            before.sort_unstable();
            before.dedup();
            waits.push(before);
            links.push(ranks);
            for (ids, uses) in [(&step.writes, &mut writers), (&step.reads, &mut readers)] {
                for id in ids {
                    let places = uses.entry(root(id)).or_default();
                    if places.last() != Some(&nth) {
                        places.push(nth);
                    }
                }
            }
        }
        Self { tensors, writers, readers, waits, links }
    }

    fn wrote(&self, id: usize) -> &[usize] {
        self.writers.get(&Tensor::root(self.tensors, id)).map_or(&[], Vec::as_slice)
    }

    fn read(&self, id: usize) -> &[usize] {
        self.readers.get(&Tensor::root(self.tensors, id)).map_or(&[], Vec::as_slice)
    }

    /// Adds O(N) epoch fence edges around `Loop`/`Transfer`/non-capturable `CustomCall`
    /// (and optionally `Barrier`) so subsequent passes never hoist steps across host cuts,
    /// while allowing registered `COMMAND_BUFFER_COMPATIBLE` GPU FFI calls to overlap collectives.
    fn add_fence_edges(&mut self, steps: &[Step], include_barriers: bool) {
        let fence = |step: &Step| match &step.action {
            Action::Loop { .. } | Action::Transfer { .. } => true,
            Action::CustomCall(call) => !crate::ffi::is_capturable_gpu_custom_call(call),
            Action::Barrier => include_barriers,
            _ => false,
        };
        let mut last_fence: Option<usize> = None;
        let mut changed = false;
        for (nth, step) in steps.iter().enumerate() {
            if let Some(f) = last_fence {
                self.waits[nth].push(f);
                changed = true;
            }
            if fence(step) {
                last_fence = Some(nth);
            }
        }
        let mut next_fence: Option<usize> = None;
        for (nth, step) in steps.iter().enumerate().rev() {
            if let Some(f) = next_fence {
                self.waits[f].push(nth);
                changed = true;
            }
            if fence(step) {
                next_fence = Some(nth);
            }
        }
        if changed {
            for deps in &mut self.waits {
                deps.sort_unstable();
                deps.dedup();
            }
        }
    }

    /// Adds rank-order edges between collectives sharing a rank onto the existing data/transfer graph.
    fn add_link_edges(&mut self) {
        let mut previous = HashMap::new();
        for (nth, ranks) in self.links.iter().enumerate() {
            if ranks.is_empty() {
                continue;
            }
            let before = &mut self.waits[nth];
            let prior_len = before.len();
            before.extend(ranks.iter().filter_map(|&rank| previous.insert(rank, nth)));
            if before.len() != prior_len {
                before.sort_unstable();
                before.dedup();
            }
        }
    }

    /// Remaps all stored step indices according to `order` (`order[new] == old`), keeping one
    /// graph across memory ordering, EDF collective ordering, and lifetime placement.
    fn reorder(&mut self, order: &[usize]) {
        let n = order.len();
        let mut pos = vec![0usize; n];
        for (new, &old) in order.iter().enumerate() {
            pos[old] = new;
        }
        for list in self.writers.values_mut().chain(self.readers.values_mut()) {
            for idx in list.iter_mut() {
                *idx = pos[*idx];
            }
            list.sort_unstable();
        }
        let mut new_waits = vec![Vec::new(); n];
        let mut new_links = vec![Vec::new(); n];
        for (new, &old) in order.iter().enumerate() {
            let mut w = std::mem::take(&mut self.waits[old]);
            for dep in &mut w {
                *dep = pos[*dep];
            }
            w.sort_unstable();
            new_waits[new] = w;
            new_links[new] = std::mem::take(&mut self.links[old]);
        }
        self.waits = new_waits;
        self.links = new_links;
    }
}

fn apply_order(steps: &mut Vec<Step>, takes: &mut Vec<f64>, accesses: &mut Uses<'_>, order: &[usize]) {
    let mut old_steps: Vec<Option<Step>> = std::mem::take(steps).into_iter().map(Some).collect();
    steps.extend(order.iter().filter_map(|&nth| old_steps[nth].take()));
    let old_takes = std::mem::take(takes);
    takes.extend(order.iter().map(|&nth| old_takes[nth]));
    accesses.reorder(order);
}

#[derive(Clone, Copy, PartialEq)]
struct OrdF64(f64);
impl Eq for OrdF64 {}
impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

struct RootTrack {
    bytes: u64,
    remaining: usize,
    xor_users: usize,
}

/// Shared aligned workspace lifetime tracker used by both [`order_for_memory`] and
/// [`overlap_compute_with_exchanges`] so peak memory accounting has one source of truth.
struct WorkspaceTracks {
    tracks: Vec<RootTrack>,
    step_roots: Vec<Vec<usize>>,
    alloc: Vec<u64>,
    freed_static: Vec<u64>,
    freed: Vec<u64>,
}

impl WorkspaceTracks {
    fn build(n: usize, is_own: &dyn Fn(&usize) -> bool, accesses: &Uses<'_>) -> Self {
        let tensors = accesses.tensors;
        let mut tracks = Vec::new();
        let mut step_roots = vec![Vec::new(); n];
        let mut alloc = vec![0u64; n];
        let mut freed_static = vec![0u64; n];
        let mut freed = vec![0u64; n];
        for (&r, writers) in &accesses.writers {
            if !is_own(&r) {
                continue;
            }
            let raw_bytes = tensors[r].shape.bytes() as u64;
            if raw_bytes == 0 || writers.is_empty() {
                continue;
            }
            let bytes = raw_bytes.next_multiple_of(rime_graph::ALIGN);
            let mut users: Vec<usize> = writers.clone();
            users.extend_from_slice(accesses.read(r));
            users.sort_unstable();
            users.dedup();
            let first = writers[0];
            let last_static = *users.last().expect("non-empty users");
            alloc[first] = alloc[first].saturating_add(bytes);
            freed_static[last_static] = freed_static[last_static].saturating_add(bytes);
            if users.len() == 1 {
                freed[first] = freed[first].saturating_add(bytes);
                continue;
            }
            let track_id = tracks.len();
            let xor_users = users.iter().fold(0usize, |acc, &u| acc ^ u);
            tracks.push(RootTrack { bytes, remaining: users.len(), xor_users });
            for u in users {
                step_roots[u].push(track_id);
            }
        }
        Self { tracks, step_roots, alloc, freed_static, freed }
    }

    /// Marks `nth` scheduled and invokes `on_last(last)` for every tensor whose final remaining
    /// user becomes `last`.
    fn advance(&mut self, nth: usize, mut on_last: impl FnMut(usize)) {
        for &tid in &self.step_roots[nth] {
            let track = &mut self.tracks[tid];
            track.remaining -= 1;
            track.xor_users ^= nth;
            if track.remaining == 1 {
                let last = track.xor_users;
                self.freed[last] = self.freed[last].saturating_add(track.bytes);
                on_last(last);
            }
        }
    }

    fn peak_live(&self, seq: impl Iterator<Item = usize>, releases: &[u64]) -> u64 {
        let (mut live, mut peak) = (0u64, 0u64);
        for i in seq {
            live = live.saturating_add(self.alloc[i]);
            peak = peak.max(live);
            live = live.saturating_sub(releases[i]);
        }
        peak
    }
}

fn is_schedule_fence(step: &Step) -> bool {
    match &step.action {
        Action::Loop { .. } | Action::Transfer { .. } | Action::Barrier => true,
        Action::CustomCall(call) => !crate::ffi::is_capturable_gpu_custom_call(call),
        _ => false,
    }
}

/// Orders independent steps in one frame to minimize peak live workspace memory:
/// - Ready steps that strictly release workspace (`alloc < freed`) run immediately (largest release first).
/// - Memory-expanding producers (`alloc > freed`) inherit the earliest consumer demand so premature
///   setup kernels stay adjacent to their consuming layer instead of piling up across layers.
fn order_for_memory(
    steps: &[Step],
    is_own: &dyn Fn(&usize) -> bool,
    accesses: &Uses<'_>,
) -> Option<Vec<usize>> {
    let n = steps.len();
    if n < 2 {
        return None;
    }
    let tensors = accesses.tensors;
    let root = |id: usize| Tensor::root(tensors, id);
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (nth, before) in accesses.waits.iter().enumerate() {
        for &b in before {
            succs[b].push(nth);
        }
    }

    let mut ws = WorkspaceTracks::build(n, is_own, accesses);
    if ws.tracks.is_empty() {
        return None;
    }

    // Propagate earliest anchored consumer demand backward through memory-expanding compute steps.
    let mut demand: Vec<usize> = (0..n).collect();
    for nth in (0..n).rev() {
        let is_exchange = !accesses.links[nth].is_empty();
        let expanding = ws.alloc[nth] > ws.freed_static[nth]
            && !is_exchange
            && !is_schedule_fence(&steps[nth])
            && steps[nth].writes.iter().all(|&t| is_own(&root(t)));
        if expanding
            && let Some(earliest) = succs[nth].iter().map(|&s| demand[s]).min()
        {
            demand[nth] = earliest;
        }
    }

    let mut indeg: Vec<usize> = accesses.waits.iter().map(Vec::len).collect();
    let mut scheduled = vec![false; n];
    // Min-heap key:
    // - bucket 0 (`delta < 0`): strictly frees workspace -> Johnson-optimal order by smallest
    //   transient `alloc` spike first (zero-alloc releases first), then largest net release
    //   (`delta` ascending), then `nth`.
    // - bucket 1 (`delta >= 0`): ordered by earliest consumer `demand`, then smallest `delta`,
    //   then smallest transient `alloc` spike, then `nth`.
    type MemKey = (u8, usize, i128, i128, usize);
    let key_of = |nth: usize, alloc: &[u64], freed: &[u64]| -> MemKey {
        let delta = i128::from(alloc[nth]) - i128::from(freed[nth]);
        if delta < 0 {
            (0, 0, i128::from(alloc[nth]), delta, nth)
        } else {
            (1, demand[nth], delta, i128::from(alloc[nth]), nth)
        }
    };
    let mut ready: BinaryHeap<Reverse<(MemKey, usize)>> = BinaryHeap::new();
    for (nth, &deg) in indeg.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse((key_of(nth, &ws.alloc, &ws.freed), nth)));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((_, nth))) = ready.pop() {
        if scheduled[nth] {
            continue;
        }
        scheduled[nth] = true;
        order.push(nth);
        let mut newly_freed = Vec::new();
        ws.advance(nth, |last| {
            if indeg[last] == 0 && !scheduled[last] {
                newly_freed.push(last);
            }
        });
        for last in newly_freed {
            ready.push(Reverse((key_of(last, &ws.alloc, &ws.freed), last)));
        }
        for &s in &succs[nth] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(Reverse((key_of(s, &ws.alloc, &ws.freed), s)));
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    if order.len() != n || order.iter().enumerate().all(|(i, &o)| i == o) {
        return None;
    }
    (ws.peak_live(order.iter().copied(), &ws.freed) < ws.peak_live(0..n, &ws.freed_static)).then_some(order)
}

fn has_transfer(step: &Step) -> bool {
    match &step.action {
        Action::Transfer { .. } | Action::CustomCall(_) => true,
        Action::Loop { steps, .. } => steps.iter().any(has_transfer),
        _ => false,
    }
}

fn loop_ranks(step: &Step, out: &mut BTreeSet<u32>) {
    match &step.action {
        Action::Exchange(what, _) | Action::Peer(what, _) => {
            out.extend(what.groups.iter().filter(|g| g.len() > 1).flatten().copied());
        }
        Action::Loop { steps, .. } => {
            for inner in steps {
                loop_ranks(inner, out);
            }
        }
        _ => {}
    }
}

/// Marks single-write workspace steps whose sole dependents in the DAG are `target_exchanges`
/// (or other marked prefetch producers), e.g. NCCL registration copies and weight casts.
fn exchange_prefetch_producers(
    steps: &[Step],
    is_own: &dyn Fn(&usize) -> bool,
    accesses: &Uses<'_>,
    is_exchange: &[bool],
    target_exchanges: &[bool],
    succs: &[Vec<usize>],
) -> Vec<bool> {
    let n = steps.len();
    let mut prefetch_only = vec![false; n];
    for nth in (0..n).rev() {
        if is_exchange[nth] || is_schedule_fence(&steps[nth]) || succs[nth].is_empty() {
            continue;
        }
        let own_writes = steps[nth].writes.iter().all(|t| {
            is_own(t) && accesses.wrote(*t).len() == 1 && !accesses.read(*t).contains(&nth)
        });
        if own_writes && succs[nth].iter().all(|&s| target_exchanges[s] || prefetch_only[s]) {
            prefetch_only[nth] = true;
        }
    }
    prefetch_only
}

/// Orders independent collectives (and their private prefetch producers such as weight casts) in
/// Earliest-Deadline-First order using true data dependencies alone, eliminating head-of-line
/// blocking where future-layer `AllGather`s stall urgent small collectives on the same rank link.
/// Every rank compiles the same `steps` with the same deterministic key, so the resulting global
/// collective order stays identical and deadlock-free across all ranks.
fn order_exchanges(
    steps: &[Step],
    is_own: &dyn Fn(&usize) -> bool,
    accesses: &Uses<'_>,
    takes: &[f64],
) -> Option<Vec<usize>> {
    let n = steps.len();
    if n < 2 {
        return None;
    }
    let is_exchange: Vec<bool> = accesses.links.iter().map(|ranks| !ranks.is_empty()).collect();
    if is_exchange.iter().filter(|&&e| e).count() < 2 {
        return None;
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (nth, before) in accesses.waits.iter().enumerate() {
        for &b in before {
            succs[b].push(nth);
        }
    }

    // Steps that solely feed collectives (e.g. NCCL registration copies and weight casts) float
    // with their consumer collective instead of pinning compute time or holding buffers early.
    let prefetch_only =
        exchange_prefetch_producers(steps, is_own, accesses, &is_exchange, &is_exchange, &succs);

    // Approximate compute stream timeline for non-prefetch compute steps, keeping their order.
    let mut comp_start = vec![0.0f64; n];
    let mut comp_end = vec![0.0f64; n];
    let mut comm_loops: Vec<(f64, f64, BTreeSet<u32>)> = Vec::new();
    let mut compute = 0.0f64;
    for nth in 0..n {
        if is_exchange[nth] || prefetch_only[nth] {
            let ready = accesses.waits[nth].iter().map(|&b| comp_end[b]).fold(0.0f64, f64::max);
            comp_start[nth] = ready;
            comp_end[nth] = ready + takes[nth];
        } else {
            comp_start[nth] = compute;
            compute += takes[nth];
            comp_end[nth] = compute;
            if matches!(steps[nth].action, Action::Loop { .. }) {
                let mut ranks = BTreeSet::new();
                loop_ranks(&steps[nth], &mut ranks);
                if !ranks.is_empty() {
                    comm_loops.push((comp_start[nth], comp_end[nth], ranks));
                }
            }
        }
    }

    // True compute deadline: latest finish time before any non-prefetch compute consumer needs the result.
    let mut deadline = vec![f64::INFINITY; n];
    for nth in (0..n).rev() {
        if !is_exchange[nth] && !prefetch_only[nth] {
            deadline[nth] = deadline[nth].min(comp_start[nth]);
        }
        let must_start = if is_exchange[nth] || prefetch_only[nth] {
            deadline[nth] - takes[nth]
        } else {
            deadline[nth]
        };
        for &b in &accesses.waits[nth] {
            deadline[b] = deadline[b].min(must_start);
        }
    }

    // Earliest time each collective's non-prefetch compute data operands are ready (`0.0` for
    // collectives depending only on program inputs and private prefetch producers).
    let mut data_ready = vec![0.0f64; n];
    for nth in 0..n {
        data_ready[nth] = accesses.waits[nth]
            .iter()
            .map(|&b| {
                if is_exchange[b] {
                    data_ready[b] + takes[b]
                } else if prefetch_only[b] {
                    data_ready[b]
                } else {
                    comp_end[b]
                }
            })
            .fold(0.0f64, f64::max);
    }

    // Sort all collectives Earliest-Deadline-First (`deadline`, then `data_ready`, then `nth`).
    let mut exchanges: Vec<usize> = (0..n).filter(|&nth| is_exchange[nth]).collect();
    exchanges.sort_by(|&a, &b| {
        deadline[a]
            .total_cmp(&deadline[b])
            .then(data_ready[a].total_cmp(&data_ready[b]))
            .then(a.cmp(&b))
    });

    // Backward EDF link pass: delay only input-only prefetches (`data_ready == 0` with an
    // in-frame consumer) toward `deadline - 2*takes` so they neither bloat memory early nor
    // head-of-line block urgent collectives. Data-dependent collectives (`data_ready > 0`, e.g.
    // `RaggedAllToAll` / gradient `ReduceScatter`) and frame-escaping outputs (`!deadline.is_finite()`,
    // e.g. next-turn loop prefetches) fire ASAP at `data_ready` to overlap with sibling compute.
    let mut target_start = vec![0.0f64; n];
    let mut link_due: HashMap<u32, f64> = HashMap::new();
    for &e in exchanges.iter().rev() {
        let is_in_frame_prefetch = data_ready[e] == 0.0 && deadline[e].is_finite();
        let start = if is_in_frame_prefetch {
            let next_due = accesses.links[e]
                .iter()
                .filter_map(|r| link_due.get(r).copied())
                .fold(f64::INFINITY, f64::min);
            let must_finish = deadline[e].min(next_due);
            let mut s = (must_finish - 2.0 * takes[e]).max(0.0);
            // Avoid scheduling a top-level prefetch inside an opaque loop that holds the same rank link.
            if let Some(&(lo, _, _)) = comm_loops
                .iter()
                .find(|(lo, hi, ranks)| *lo < s && s < *hi && accesses.links[e].iter().any(|r| ranks.contains(r)))
            {
                s = lo;
            }
            s
        } else {
            data_ready[e]
        };
        target_start[e] = start;
        for &r in &accesses.links[e] {
            let prev = link_due.get(&r).copied().unwrap_or(f64::INFINITY);
            link_due.insert(r, prev.min(start));
        }
    }
    // Forward pass in EDF order: ensure no later-deadline prefetch starts before an earlier-deadline
    // collective finishes on a shared rank.
    let mut rank_busy_until: HashMap<u32, f64> = HashMap::new();
    for &e in &exchanges {
        let busy = accesses.links[e]
            .iter()
            .filter_map(|r| rank_busy_until.get(r).copied())
            .fold(0.0f64, f64::max);
        let start = target_start[e].max(busy).max(data_ready[e]);
        target_start[e] = start;
        let finish = start + takes[e];
        for &r in &accesses.links[e] {
            rank_busy_until.insert(r, finish);
        }
    }

    // Propagate collective target starts back to their private prefetch producers (`f32 -> bf16` casts).
    for nth in (0..n).rev() {
        if prefetch_only[nth] {
            let need = succs[nth]
                .iter()
                .map(|&s| target_start[s])
                .fold(f64::INFINITY, f64::min);
            target_start[nth] = if need.is_finite() { (need - takes[nth]).max(0.0) } else { compute };
        }
    }

    // Topological list schedule over `accesses.waits` (true data + transfer order only).
    // Preserve non-prefetch compute order so independent future-layer work never jumps ahead of
    // an earlier compute step waiting on a collective and bloats live activation memory.
    let mut indeg: Vec<usize> = accesses.waits.iter().map(Vec::len).collect();
    let mut prev_compute: Option<usize> = None;
    for nth in 0..n {
        if !is_exchange[nth] && !prefetch_only[nth] {
            if let Some(prev) = prev_compute
                && !accesses.waits[nth].contains(&prev)
            {
                succs[prev].push(nth);
                indeg[nth] += 1;
            }
            prev_compute = Some(nth);
        }
    }
    // Break equal-timestamp ties by emitting collectives and their prefetch producers BEFORE
    // non-prefetch compute steps (matching `Times::order`), so a turn's next-iteration gather
    // launches ahead of the compute it overlaps with.
    let key_of = |nth: usize| -> (OrdF64, bool, OrdF64, usize) {
        let is_comm_side = is_exchange[nth] || prefetch_only[nth];
        let t = if is_comm_side {
            target_start[nth]
        } else {
            comp_start[nth]
        };
        let d = if deadline[nth].is_finite() { deadline[nth] } else { f64::MAX };
        (OrdF64(t), !is_comm_side, OrdF64(d), nth)
    };
    let mut ready: BinaryHeap<Reverse<(OrdF64, bool, OrdF64, usize)>> = BinaryHeap::new();
    for (nth, &deg) in indeg.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(key_of(nth)));
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((_, _, _, nth))) = ready.pop() {
        order.push(nth);
        for &s in &succs[nth] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(Reverse(key_of(s)));
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    (order.len() == n && order.iter().enumerate().any(|(i, &o)| i != o)).then_some(order)
}

/// Exposed communication time under `Step::serial_compute()` (compute steps serialize in `order`,
/// while multi-rank collectives overlap concurrently on per-rank links subject to `waits`).
fn serial_exposed(waits: &[Vec<usize>], links: &[Vec<u32>], takes: &[f64], order: &[usize]) -> f64 {
    let n = order.len();
    let mut end = vec![0.0f64; n];
    let mut compute = 0.0f64;
    let mut link_end: HashMap<u32, f64> = HashMap::new();
    let mut compute_total = 0.0f64;
    let mut makespan = 0.0f64;
    for &nth in order {
        let dep_ready = waits[nth].iter().map(|&b| end[b]).fold(0.0f64, f64::max);
        let start = if links[nth].is_empty() {
            compute.max(dep_ready)
        } else {
            let link_ready = links[nth]
                .iter()
                .filter_map(|r| link_end.get(r).copied())
                .fold(0.0f64, f64::max);
            link_ready.max(dep_ready)
        };
        let finish = start + takes[nth];
        end[nth] = finish;
        makespan = makespan.max(finish);
        if links[nth].is_empty() {
            compute = finish;
            compute_total += takes[nth];
        } else {
            for &r in &links[nth] {
                link_end.insert(r, finish);
            }
        }
    }
    (makespan - compute_total).max(0.0)
}

/// Overlaps independent compute steps with in-flight collectives inside a monolithic `CUgraphExec`
/// under `Step::serial_compute()`:
/// 1. Pulls ready collective producer chains ahead of unrelated compute so collectives launch early.
/// 2. Whenever the earliest ready compute step is stalled waiting on an in-flight collective,
///    fills that stall shadow with ready independent compute (e.g., backward `dW` or MoE shared
///    experts while `AllReduce`/`RaggedAllToAll` runs).
///
/// Just-in-time `early` prefetch chains (`early` exchanges and their private producers such as
/// NCCL registration copies) are left for `Times::of` so FSDP weight prefetches keep their
/// bounded double-buffered reuse instead of hoisting all layers to step 0. Global collective link
/// order (`uses.add_link_edges()`) and control/host/barrier epoch fences remain strictly unchanged
/// across all ranks (zero deadlock risk), and peak workspace memory never exceeds
/// `baseline_peak.max(workspace_budget)`.
fn overlap_compute_with_exchanges(
    steps: &[Step],
    is_own: &dyn Fn(&usize) -> bool,
    accesses: &Uses<'_>,
    takes: &[f64],
    workspace_budget: Option<u64>,
) -> Option<(Vec<usize>, Vec<bool>)> {
    let n = steps.len();
    if n < 2 {
        return None;
    }
    let is_exchange: Vec<bool> = accesses.links.iter().map(|ranks| !ranks.is_empty()).collect();
    if !is_exchange.iter().any(|&e| e) {
        return None;
    }
    let waits = &accesses.waits;
    let identity: Vec<usize> = (0..n).collect();
    let baseline_exposed = serial_exposed(waits, &accesses.links, takes, &identity);
    if baseline_exposed <= 1e-12 {
        return None;
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for (nth, before) in waits.iter().enumerate() {
        indeg[nth] = before.len();
        for &b in before {
            succs[b].push(nth);
        }
    }

    let early = Times::early_flags(steps, is_own, accesses, takes, &[]);
    let early_exchanges: Vec<bool> = (0..n).map(|i| early[i] && is_exchange[i]).collect();
    let early_producers =
        exchange_prefetch_producers(steps, is_own, accesses, &is_exchange, &early_exchanges, &succs);
    let is_early_prefetch: Vec<bool> = (0..n)
        .map(|i| early_exchanges[i] || (early[i] && early_producers[i]))
        .collect();

    // Earliest non-early collective reachable within the same fence-free epoch.
    let mut feeds_exchange: Vec<Option<usize>> = vec![None; n];
    for nth in (0..n).rev() {
        if is_schedule_fence(&steps[nth]) {
            continue;
        }
        let mut best: Option<usize> = None;
        for &s in &succs[nth] {
            if is_schedule_fence(&steps[s]) {
                continue;
            }
            let cand = if is_exchange[s] && !is_early_prefetch[s] {
                Some(s)
            } else {
                feeds_exchange[s]
            };
            best = match (best, cand) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
        feeds_exchange[nth] = best;
    }

    let mut ws = WorkspaceTracks::build(n, is_own, accesses);
    let baseline_peak = ws.peak_live(0..n, &ws.freed_static);
    let allowed_peak = workspace_budget.map_or(u64::MAX, |limit| baseline_peak.max(limit));

    let mut ready_exchanges = BTreeSet::new();
    let mut ready_compute = BTreeSet::new();
    for (nth, &deg) in indeg.iter().enumerate() {
        if deg == 0 {
            if is_exchange[nth] {
                ready_exchanges.insert(nth);
            } else {
                ready_compute.insert(nth);
            }
        }
    }

    let mut order = Vec::with_capacity(n);
    let mut overlapped = vec![false; n];
    let mut end_time = vec![0.0f64; n];
    let mut compute_clock = 0.0f64;
    let mut link_clock: HashMap<u32, f64> = HashMap::new();
    let mut max_comm_end = 0.0f64;
    let mut live = 0u64;
    let mut new_peak = 0u64;

    while order.len() < n {
        let next_non_prefetch = ready_compute.iter().copied().find(|&i| !is_early_prefetch[i]);
        let nth = if let Some(ex) = ready_exchanges.iter().copied().find(|&e| {
            let allow_order = !is_early_prefetch[e] || next_non_prefetch.is_none_or(|c| e < c);
            allow_order && (live.saturating_add(ws.alloc[e]) <= allowed_peak || ready_compute.is_empty())
        }) {
            ready_exchanges.remove(&ex);
            let dep_ready = waits[ex].iter().map(|&b| end_time[b]).fold(0.0f64, f64::max);
            let link_ready = accesses.links[ex]
                .iter()
                .filter_map(|r| link_clock.get(r).copied())
                .fold(0.0f64, f64::max);
            let finish = dep_ready.max(link_ready) + takes[ex];
            end_time[ex] = finish;
            max_comm_end = max_comm_end.max(finish);
            for &r in &accesses.links[ex] {
                link_clock.insert(r, finish);
            }
            ex
        } else {
            let data_ready = |i: usize| waits[i].iter().map(|&b| end_time[b]).fold(0.0f64, f64::max);
            let head = *ready_compute.first().expect("DAG has a ready compute step");
            let head_ready = data_ready(head);
            let fits_peak = |i: usize| live.saturating_add(ws.alloc[i]) <= allowed_peak;
            let chosen = if let Some(prod) = ready_compute
                .iter()
                .copied()
                .filter(|&i| {
                    !is_early_prefetch[i]
                        && feeds_exchange[i].is_some()
                        && data_ready(i) <= compute_clock + 1e-12
                        && fits_peak(i)
                })
                .min_by_key(|&i| {
                    (
                        feeds_exchange[i].unwrap_or(usize::MAX),
                        live.saturating_add(ws.alloc[i]) > baseline_peak,
                        i,
                    )
                })
            {
                prod
            } else if head_ready > compute_clock + 1e-12
                && let Some(fill) = ready_compute
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !is_early_prefetch[i] && data_ready(i) <= compute_clock + 1e-12 && fits_peak(i)
                    })
                    .min_by_key(|&i| {
                        (
                            live.saturating_add(ws.alloc[i]) > baseline_peak,
                            i128::from(ws.alloc[i]) - i128::from(ws.freed[i]),
                            i,
                        )
                    })
            {
                fill
            } else if head_ready <= compute_clock + 1e-12 {
                head
            } else {
                ready_compute
                    .iter()
                    .copied()
                    .filter(|&i| !is_early_prefetch[i] && fits_peak(i))
                    .min_by_key(|&i| (OrdF64(data_ready(i)), feeds_exchange[i].unwrap_or(usize::MAX), i))
                    .unwrap_or(head)
            };
            ready_compute.remove(&chosen);
            let start = compute_clock.max(data_ready(chosen));
            let finish = start + takes[chosen];
            end_time[chosen] = finish;
            compute_clock = finish;
            if !is_early_prefetch[chosen] && start < max_comm_end - 1e-12 {
                overlapped[order.len()] = true;
            }
            chosen
        };

        live = live.saturating_add(ws.alloc[nth]);
        new_peak = new_peak.max(live);
        ws.advance(nth, |_| {});
        live = live.saturating_sub(ws.freed[nth]);
        order.push(nth);
        for &s in &succs[nth] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                if is_exchange[s] {
                    ready_exchanges.insert(s);
                } else {
                    ready_compute.insert(s);
                }
            }
        }
    }

    if order.len() != n || order.iter().enumerate().all(|(i, &o)| i == o) {
        return None;
    }
    let new_exposed = serial_exposed(waits, &accesses.links, takes, &order);
    (new_exposed < baseline_exposed - 1e-12 && new_peak <= allowed_peak).then_some((order, overlapped))
}

impl Times {
    /// Timeline preserving exact `0..steps.len()` order when `Times::order()` would violate
    /// dependency order or peak workspace budget.
    fn in_order(steps: &[Step], accesses: &Uses<'_>, takes: &[f64]) -> Self {
        let waits = &accesses.waits;
        let is_exchange: Vec<bool> = accesses.links.iter().map(|ranks| !ranks.is_empty()).collect();
        let (mut begins, mut ends) = (vec![0.0f64; steps.len()], vec![0.0f64; steps.len()]);
        let mut compute = 0.0f64;
        for nth in 0..steps.len() {
            let first = if is_exchange[nth] { 0.0 } else { compute };
            begins[nth] = waits[nth].iter().fold(first, |ready, by| ready.max(ends[*by]));
            ends[nth] = begins[nth] + takes[nth];
            if !is_exchange[nth] {
                compute = ends[nth];
            }
        }
        Self { early: vec![false; steps.len()], begins, ends }
    }

    fn early_flags(
        steps: &[Step],
        is_own: &dyn Fn(&usize) -> bool,
        accesses: &Uses<'_>,
        takes: &[f64],
        overlap_pinned: &[bool],
    ) -> Vec<bool> {
        let waits = &accesses.waits;
        let wrote = |tensor: &usize| accesses.wrote(*tensor);
        // How much later each could begin than what it waits for lets it, if all that waits for nothing went on at once, and
        // still hold nothing up. Of the steps that take the longest one after the other, that is none.
        let mut soonest = vec![0.0f64; steps.len()];
        for nth in 0..steps.len() {
            soonest[nth] = waits[nth].iter().map(|by| soonest[*by] + takes[*by]).fold(0.0, f64::max);
        }
        let all = soonest.iter().zip(takes).map(|(begin, takes)| begin + takes).fold(0.0, f64::max);
        let mut latest: Vec<f64> = takes.iter().map(|takes| all - takes).collect();
        for nth in (0..steps.len()).rev() {
            waits[nth].iter().for_each(|by| latest[*by] = latest[*by].min(latest[nth] - takes[*by]));
        }
        let mut early = vec![false; steps.len()];
        for (nth, step) in steps.iter().enumerate() {
            let made = |tensor: &usize| is_own(tensor) && wrote(tensor).len() == 1 && !accesses.read(*tensor).contains(&nth);
            // A receive consumes the next message even if its value is used
            // twice. Its send and every step that depends on it stay ordered.
            early[nth] = !overlap_pinned.get(nth).copied().unwrap_or(false)
                && !is_schedule_fence(step)
                && latest[nth] - soonest[nth] > 2.0 * takes[nth]
                && step.writes.iter().all(made)
                && step.reads.iter().all(|tensor| wrote(tensor).iter().filter(|by| **by < nth).all(|by| early[*by]));
        }
        early
    }

    fn of(
        steps: &[Step],
        is_own: &dyn Fn(&usize) -> bool,
        accesses: &Uses<'_>,
        takes: &[f64],
        overlap_pinned: &[bool],
        anchor_non_early_exchanges: bool,
    ) -> Self {
        let waits = &accesses.waits;
        let early = Self::early_flags(steps, is_own, accesses, takes, overlap_pinned);

        // Intersecting groups already have a wait. Two disjoint groups
        // can start at the same time as each other and a compute kernel.
        let is_exchange: Vec<bool> = accesses.links.iter().map(|ranks| !ranks.is_empty()).collect();
        let is_beside = |nth: usize| early[nth] && !is_exchange[nth];
        let (mut begins, mut ends) = (vec![0.0f64; steps.len()], vec![0.0f64; steps.len()]);
        let mut compute = 0.0f64;
        for nth in 0..steps.len() {
            let beside = (is_exchange[nth] && (!anchor_non_early_exchanges || early[nth])) || is_beside(nth);
            let first = if beside { 0.0 } else { compute };
            begins[nth] = waits[nth].iter().fold(first, |ready, by| ready.max(ends[*by]));
            ends[nth] = begins[nth] + takes[nth];
            if !is_exchange[nth] && !is_beside(nth) {
                compute = ends[nth];
            }
        }
        // Then what is early as late as it can be: over before whatever has to wait for it, and an exchange before the next.
        // An exchange may take twice as long as it is thought to, as it seldom has all of a link; compute steps run
        // serially on the compute stream so pulling them back by 2x would only hoist them across prior compute and bloat peak memory.
        let kernels: Vec<usize> = (0..steps.len()).filter(|nth| !early[*nth] && !is_exchange[*nth]).collect();
        let mut needed = vec![f64::INFINITY; steps.len()];
        for nth in (0..steps.len()).rev() {
            let mut last = if is_exchange[nth] {
                needed[nth] - 2.0 * takes[nth]
            } else {
                needed[nth]
            };
            if is_beside(nth) {
                // The kernel that runs by then may have all of the device until it is over, so this one goes before it.
                let begun = kernels.partition_point(|kernel| begins[*kernel] <= last);
                let running = kernels[..begun].last().filter(|kernel| last < ends[**kernel]);
                last = running.map_or(last, |kernel| begins[*kernel]);
            }
            // What nothing waits for stays where it is.
            if early[nth] && last.is_finite() {
                begins[nth] = begins[nth].max(last);
                ends[nth] = begins[nth] + takes[nth];
            }
            waits[nth].iter().for_each(|by| needed[*by] = needed[*by].min(begins[nth]));
        }
        Self { early, begins, ends }
    }

    /// Topological order keyed by `(begins, !early, idx)`, guaranteeing every `waits` edge holds
    /// even when a zero-duration fence (such as `Action::Barrier`) ties with an `early` successor.
    fn order(&self, waits: &[Vec<usize>]) -> Vec<usize> {
        let n = self.early.len();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indeg = vec![0usize; n];
        for (nth, deps) in waits.iter().enumerate() {
            indeg[nth] = deps.len();
            for &b in deps {
                succs[b].push(nth);
            }
        }
        let key_of = |i: usize| (OrdF64(self.begins[i]), !self.early[i], i);
        let mut ready: BinaryHeap<Reverse<(OrdF64, bool, usize)>> = BinaryHeap::new();
        for (nth, &deg) in indeg.iter().enumerate() {
            if deg == 0 {
                ready.push(Reverse(key_of(nth)));
            }
        }
        let mut order = Vec::with_capacity(n);
        while let Some(Reverse((_, _, nth))) = ready.pop() {
            order.push(nth);
            for &s in &succs[nth] {
                indeg[s] -= 1;
                if indeg[s] == 0 {
                    ready.push(Reverse(key_of(s)));
                }
            }
        }
        debug_assert_eq!(order.len(), n);
        order
    }
}

/// How long `step` takes, or somewhat less: a kernel for its memory, for its products where it multiplies matrices, or
/// for the turns of its folds where loops take many.
fn seconds(step: &Step, tensors: &[Tensor], speeds: &Speeds) -> f64 {
    let bytes = |of: &[usize]| of.iter().map(|tensor| tensors[*tensor].shape.bytes() as f64).sum::<f64>();
    let (read, written) = (bytes(&step.reads), bytes(&step.writes));
    let all = read + written;
    match &step.action {
        Action::Barrier => 0.0,
        Action::Peer(what, _) => {
            // One rendezvous covers all pieces. Model exact remote payload per rank:
            // - AllReduce / ReduceScatter read `(ranks - 1)` remote slices of size `written`
            // - Permute reads up to 1 full remote slice of size `written`
            // - AllGather / AllToAll read `written * (ranks - 1) / ranks` remote bytes.
            let ranks = what.groups.iter().map(Vec::len).max().unwrap_or(1);
            if ranks == 1 { return all / speeds.memory; }
            let payload = match what.kind {
                crate::exchange::Kind::AllReduce(_) | crate::exchange::Kind::ReduceScatter { .. } => {
                    written * (ranks - 1) as f64
                }
                crate::exchange::Kind::Permute(_) => written,
                _ => written * Speeds::remote(ranks as f64),
            };
            speeds.start + (payload / speeds.link_rate(&what.groups)).max(all / speeds.memory)
        }
        Action::Exchange(what, _) if what.groups.iter().any(|group| group.len() > 1) => {
            speeds.start + read.max(written) / speeds.link_rate(&what.groups)
        }
        Action::Loop { until: Until::Choice | Until::Select(_), steps, .. } => {
            steps.iter().map(|arm| match &arm.action {
                Action::Loop { steps, .. } => steps.iter().map(|step| seconds(step, tensors, speeds)).sum(),
                _ => unreachable!("a choice consists of conditional arms"),
            }).fold(0.0, f64::max)
        }
        Action::Loop { until, steps, .. } => {
            let turn: f64 = steps.iter().map(|step| seconds(step, tensors, speeds)).sum();
            let trips = match until {
                Until::Count(count) => f64::from(*count),
                Until::Arm => 1.0,
                Until::Zero(_) | Until::Extent(_) => crate::partition::SOME,
                Until::Choice | Until::Select(_) => unreachable!("handled above"),
            };
            turn * trips
        }
        Action::Launch(kernel) => {
            if let Some(secs) = kernel.estimated_seconds.filter(|s| s.is_finite() && *s > 0.0) {
                return secs;
            }
            let data_read = if kernel.fill_inputs.is_empty() {
                read
            } else {
                step.reads
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| !kernel.fill_inputs.contains(&i))
                    .map(|(_, &tensor)| tensors[tensor].shape.bytes() as f64)
                    .sum::<f64>()
            };
            let traffic = data_read + written;
            let fill = kernel.launches.iter().map(|launch| {
                let results = launch.cleared_results().map(|i| tensors[step.writes[i]].shape.bytes() as f64);
                let scratch = launch.zeroed_scratch.iter().map(|region| region.size_bytes as f64);
                results.chain(scratch).sum::<f64>()
            }).sum::<f64>();
            fill / speeds.memory + (traffic / speeds.memory).max(kernel.products / speeds.products).max(kernel.turns / speeds.cores)
        }
        _ => all / speeds.memory,
    }
}

/// Price the complete order, including the part of communication that
/// cannot run beside compute. Per-step prices include nested turns.
pub(crate) fn elapsed(steps: &[Step], tensors: &[Tensor], speeds: &Speeds) -> f64 {
    let uses = Uses::of(steps, tensors);
    let takes: Vec<_> = steps.iter().map(|s| seconds(s, tensors, speeds)).collect();
    Times::in_order(steps, &uses, &takes).ends.into_iter().fold(0.0, f64::max)
}

/// How much longer `steps` take than all of their kernels, where the device does one after the other and beside them one
/// exchange after the other, each time the first that is ready: the time for which it has nothing to do but to wait for
/// others. Then how long the longest exchange takes.
#[cfg(test)]
pub(crate) fn exposed(steps: &[Step], tensors: &[Tensor], speeds: &Speeds) -> (f64, f64) {
    let uses = Uses::of(steps, tensors);
    let waits = &uses.waits;
    let takes: Vec<f64> = steps.iter().map(|step| seconds(step, tensors, speeds)).collect();
    let is_exchange: Vec<bool> = uses.links.iter().map(|ranks| !ranks.is_empty()).collect();
    let mut ends: Vec<Option<f64>> = vec![None; steps.len()];
    let mut compute = 0.0f64;
    for _ in 0..steps.len() {
        let ready = |nth: usize| -> Option<(f64, usize)> {
            let over = waits[nth].iter().map(|by| ends[*by]).collect::<Option<Vec<f64>>>()?;
            Some((over.into_iter().fold(if is_exchange[nth] { 0.0 } else { compute }, f64::max), nth))
        };
        let open = (0..steps.len()).filter(|nth| ends[*nth].is_none()).filter_map(ready);
        let (begin, nth) = open.min_by(|(a, _), (b, _)| a.total_cmp(b)).expect("a step that waits for none that is left");
        ends[nth] = Some(begin + takes[nth]);
        if !is_exchange[nth] { compute = begin + takes[nth]; }
    }
    let of = |exchanges: bool| takes.iter().zip(&is_exchange).filter(move |(_, is)| **is == exchanges).map(|(takes, _)| *takes);
    (ends.into_iter().flatten().fold(0.0, f64::max) - of(false).sum::<f64>(), of(true).fold(0.0, f64::max))
}

/// Two ordered collectives can use one registered interval. The last
/// copy also fits there, but only *after* the second collective. Binding
/// it directly to the first result would extend that result across both.
#[test]
fn late_private_writes_borrow_registered_space_without_extending_its_lifetime() {
    use crate::exchange::{Exchange, Kind};
    use crate::number::Element;
    use crate::program::{Binary, Shape, Space};
    let speeds = Speeds::of(&crate::compile::Target::default(), &[]);
    let block = 4 * rime_graph::ALIGN;
    let shape = |n: u64| Shape { element: Element::F32, dims: vec![n * block / 4] };
    let edge = |action, from, to| Step {
        action, reads: vec![from], writes: vec![to],
        definitions: Vec::new(), assembling: Vec::new(), recomputed: false,
    };
    let collective = |kind, n| Action::Exchange(Exchange { kind, groups: vec![vec![0, 1]] }, vec![shape(n)]);
    for view in [false, true] {
        let mut steps = vec![
            edge(collective(Kind::AllReduce(Binary::Add), 1), 0, if view { 7 } else { 1 }),
            edge(Action::Copy, 1, 2),
            edge(collective(Kind::AllGather { dim: 0 }, 1), 2, 3),
            edge(collective(Kind::ReduceScatter { by: Binary::Add, dim: 0 }, 2), 3, 4),
            edge(Action::Copy, 4, 5),
            edge(Action::Copy, 5, 6),
        ];
        let mut tensors: Vec<_> = (0..8).map(|id| Tensor {
            shape: shape(if id == 3 { 2 } else { 1 }),
            constant: None, space: Space::Device, origin: None,
            in_workspace: matches!(id, 1 | 3 | 5),
            within: (id == 7).then_some((1, 0)),
        }).collect();
        let mut memory = tensors.iter().map(|t| {
            let bytes = t.shape.bytes() as u64;
            if t.in_workspace { Memory::Workspace { bytes, least: bytes } } else { Memory::Elsewhere }
        }).collect();
        share(&mut steps, &mut tensors, &mut memory, &speeds, OverlapBudget::Unbounded);
        let schedule = crate::placement::device(&steps, &tensors, &memory, 2).unwrap();
        for rank in 0..2 {
            let plan = schedule.for_rank(rank).unwrap().last().unwrap();
            assert_eq!(plan.exchanged.bound.bytes, 2 * block);
            assert_eq!(plan.bytes().unwrap(), 2 * block);
        }
    }
}

#[test]
fn disjoint_exchanges_overlap_and_a_shared_rank_orders_them() {
    use crate::exchange::{Exchange, Kind};
    use crate::number::Element;
    use crate::program::{Shape, Space};
    let shape = Shape { element: Element::U8, dims: vec![1024] };
    let tensor = Tensor { shape: shape.clone(), constant: None, space: Space::Device, in_workspace: true, origin: None, within: None };
    let tensors = vec![tensor; 6];
    let exchange = |i, pairs: Vec<(u32, u32)>| {
        let joined: Vec<_> = pairs.iter().map(|&(a, b)| [a, b]).collect();
        let groups = crate::exchange::together(4, joined.iter().map(|pair| &pair[..]));
        Step {
            action: Action::Exchange(Exchange { kind: Kind::Permute(pairs), groups }, vec![shape.clone()]),
            reads: vec![i], writes: vec![i + 1], definitions: Vec::new(), assembling: Vec::new(), recomputed: false,
        }
    };
    let steps = [
        exchange(0, vec![(0, 1)]),
        exchange(2, vec![(2, 3)]),
        exchange(4, vec![(0, 2), (1, 3)]),
    ];
    let speeds = Speeds::of(&crate::compile::Target::default(), &[]);
    let uses = Uses::of(&steps, &tensors);
    let takes: Vec<f64> = steps.iter().map(|step| seconds(step, &tensors, &speeds)).collect();
    let times = Times::of(&steps, &|_| false, &uses, &takes, &[], false);
    assert_eq!(times.begins[0], times.begins[1]);
    assert!(times.begins[2] >= times.ends[0] && times.begins[2] >= times.ends[1]);
    assert_eq!(exposed(&steps, &tensors, &speeds).0, times.ends[2]);
}

#[test]
fn order_for_memory_prefers_smaller_alloc_spike_and_seconds_excludes_fill_inputs() {
    use std::sync::Arc;
    use crate::kernel::{Kernel, KernelCost};
    use crate::number::Element;
    use crate::program::{Shape, Space};

    let make_tensor = |bytes: u64, in_workspace: bool| Tensor {
        shape: Shape { element: Element::U8, dims: vec![bytes] },
        constant: None,
        space: Space::Device,
        in_workspace,
        origin: None,
        within: None,
    };
    let make_kernel = |fill_inputs: Vec<usize>| {
        Arc::new(Kernel {
            name: "loops".into(),
            launches: Vec::new(),
            scratch: Vec::new(),
            products: 0.0,
            turns: 0.0,
            cost: KernelCost::default(),
            updates: if fill_inputs.is_empty() { Vec::new() } else { vec![(0, 0)] },
            optional_updates: Vec::new(),
            fill_inputs,
            estimated_seconds: None,
        })
    };
    let step = |reads: Vec<usize>, writes: Vec<usize>, fill_inputs: Vec<usize>| Step {
        action: Action::Launch(make_kernel(fill_inputs)),
        reads,
        writes,
        definitions: Vec::new(),
        assembling: Vec::new(),
        recomputed: false,
    };

    // Johnson-optimal bucket-0 releasing order:
    // Step 0 writes t0 (4 KiB) + t1 (10 KiB) -> live = 14 KiB.
    // Step 1 reads t1 (10 KiB), writes t2 (4 KiB) -> alloc=4 KiB, freed=10 KiB, delta=-6 KiB.
    // Step 2 reads t0 (4 KiB), writes external t3 -> alloc=0, freed=4 KiB, delta=-4 KiB.
    // Step 3 reads t2 (4 KiB), writes external t4 -> alloc=0, freed=4 KiB.
    // Static order [0, 1, 2, 3] spikes to 14 + 4 = 18 KiB; Johnson-optimal [0, 2, 1, 3] stays at 14 KiB.
    let tensors = vec![
        make_tensor(4096, true),
        make_tensor(10240, true),
        make_tensor(4096, true),
        make_tensor(4096, false),
        make_tensor(4096, false),
    ];
    let steps = vec![
        step(vec![], vec![0, 1], vec![]),
        step(vec![1], vec![2], vec![]),
        step(vec![0], vec![3], vec![]),
        step(vec![2], vec![4], vec![]),
    ];
    let uses = Uses::build(&steps, &tensors, false);
    let is_own = |t: &usize| tensors[*t].in_workspace;
    let order = order_for_memory(&steps, &is_own, &uses).expect("Johnson order lowers peak from 18 to 14 KiB");
    assert_eq!(order, vec![0, 2, 1, 3]);

    // `seconds` excludes write-only `fill_inputs` from read traffic so in-place DUS/Scatter
    // storage pass-throughs are not double-counted as HBM reads.
    let speeds = Speeds::of(&crate::compile::Target::default(), &[]);
    let bank_tensors = vec![make_tensor(1 << 20, true), make_tensor(4096, true)];
    let with_fill = step(vec![0, 1], vec![0], vec![0]);
    let without_fill = step(vec![0, 1], vec![0], vec![]);
    let t_fill = seconds(&with_fill, &bank_tensors, &speeds);
    let t_plain = seconds(&without_fill, &bank_tensors, &speeds);
    let expected_fill = ((4096 + (1usize << 20)) as f64) / speeds.memory;
    let expected_plain = (((1usize << 20) + 4096 + (1usize << 20)) as f64) / speeds.memory;
    assert!((t_fill - expected_fill).abs() <= 1e-12, "got {t_fill}, want {expected_fill}");
    assert!((t_plain - expected_plain).abs() <= 1e-12, "got {t_plain}, want {expected_plain}");
    assert!(t_fill < t_plain);
}

#[test]
fn overlap_compute_with_exchanges_hides_stall_shadow_pulls_producers_and_honors_cm02_seconds() {
    use std::sync::Arc;
    use crate::exchange::{Exchange, Kind};
    use crate::fuse::tests::Maker;
    use crate::kernel::{Found, Kernel};
    use crate::number::Element;
    use crate::program::{Dot, Op, Shape, Space};
    use rime_xla::wire::{ArchSuffix, DeviceTarget};

    let shape = Shape { element: Element::U8, dims: vec![4096] };
    let mk_tensor = |in_workspace: bool| Tensor {
        shape: shape.clone(),
        constant: None,
        space: Space::Device,
        in_workspace,
        origin: None,
        within: None,
    };
    let mk_launch = |name: &str, est_s: f64, reads: Vec<usize>, writes: Vec<usize>| Step {
        action: Action::Launch(Arc::new(Kernel {
            estimated_seconds: Some(est_s),
            ..Kernel::empty(name)
        })),
        reads,
        writes,
        definitions: Vec::new(),
        assembling: Vec::new(),
        recomputed: false,
    };
    let mk_allreduce = |read: usize, write: usize| Step {
        action: Action::Exchange(
            Exchange { kind: Kind::AllReduce(crate::program::Binary::Add), groups: vec![vec![0, 1]] },
            vec![shape.clone()],
        ),
        reads: vec![read],
        writes: vec![write],
        definitions: Vec::new(),
        assembling: Vec::new(),
        recomputed: false,
    };
    let speeds = Speeds::of(&crate::compile::Target::default(), &[]);
    let comm_s = speeds.start + 4096.0 / speeds.link_rate(&[vec![0, 1]]);
    let small_s = comm_s * 0.2;
    let shadow_s = comm_s * 0.8;
    let mk_memory = |ts: &[Tensor]| -> Vec<Memory> {
        ts.iter()
            .map(|t| {
                if t.in_workspace {
                    let bytes = t.shape.bytes() as u64;
                    Memory::Workspace { bytes, least: bytes }
                } else {
                    Memory::Elsewhere
                }
            })
            .collect()
    };

    // 1. Post-collective stall shadow: `[A, C, B, D]` where `A -> C -> B` and independent `D`
    //    (e.g., backward `dW` / MoE shared expert writing a non-workspace result) must reorder to
    //    `[A, C, D, B]`, cutting exposed communication under `serial_compute` even with `budget = Some(0)`.
    let mut tensors = vec![
        mk_tensor(false), // 0: input x
        mk_tensor(true),  // 1: A -> C
        mk_tensor(true),  // 2: C -> B
        mk_tensor(false), // 3: B output
        mk_tensor(false), // 4: D output (zero extra workspace)
    ];
    let mut memory = mk_memory(&tensors);
    let mut steps = vec![
        mk_launch("A", small_s, vec![0], vec![1]),
        mk_allreduce(1, 2),
        mk_launch("B", small_s, vec![2], vec![3]),
        mk_launch("D", shadow_s, vec![0], vec![4]),
    ];
    // `seconds` honors calibrated `Kernel.estimated_seconds` directly.
    assert_eq!(seconds(&steps[0], &tensors, &speeds), small_s);
    let uses_before = Uses::of(&steps, &tensors);
    let takes_before: Vec<f64> = steps.iter().map(|s| seconds(s, &tensors, &speeds)).collect();
    let exp_before = serial_exposed(&uses_before.waits, &uses_before.links, &takes_before, &[0, 1, 2, 3]);
    assert!((exp_before - comm_s).abs() <= 1e-12);

    share(&mut steps, &mut tensors, &mut memory, &speeds, OverlapBudget::Limit(0));
    let names: Vec<&str> = steps
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            _ => "?",
        })
        .collect();
    assert_eq!(names, vec!["A", "C", "D", "B"], "independent D must fill C's stall shadow");
    let uses_after = Uses::of(&steps, &tensors);
    let takes_after: Vec<f64> = steps.iter().map(|s| seconds(s, &tensors, &speeds)).collect();
    let exp_after = serial_exposed(&uses_after.waits, &uses_after.links, &takes_after, &[0, 1, 2, 3]);
    assert!(
        exp_after < exp_before * 0.25,
        "overlap schedule must cut exposed comm from {exp_before} to ~20%, got {exp_after}"
    );

    // 2. Pre-collective producer pull-up: `[X, A, C, B]` -> `[A, C, X, B]`.
    let mut t2 = tensors.clone();
    let mut m2 = memory.clone();
    let mut steps2 = vec![
        mk_launch("X", shadow_s, vec![0], vec![4]),
        mk_launch("A", small_s, vec![0], vec![1]),
        mk_allreduce(1, 2),
        mk_launch("B", small_s, vec![2], vec![3]),
    ];
    share(&mut steps2, &mut t2, &mut m2, &speeds, OverlapBudget::Limit(0));
    let names2: Vec<&str> = steps2
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            _ => "?",
        })
        .collect();
    assert_eq!(names2, vec!["A", "C", "X", "B"], "collective producer A must pull ahead of X");

    // 3. Tight `workspace_budget = Some(0)` prevents workspace-peak-expanding `D_ws` (8 KiB) from
    //    growing peak workspace above baseline (8 KiB -> 12 KiB), while unbounded `None` overlaps it.
    let mk_sized = |bytes: u64, in_workspace: bool| Tensor {
        shape: Shape { element: Element::U8, dims: vec![bytes] },
        constant: None,
        space: Space::Device,
        in_workspace,
        origin: None,
        within: None,
    };
    let ws_tensors = vec![
        mk_sized(4096, false), // 0: input
        mk_sized(4096, true),  // 1: A -> C (4 KiB)
        mk_sized(4096, true),  // 2: C -> B (4 KiB)
        mk_sized(4096, false), // 3: B output
        mk_sized(8192, true),  // 4: D_ws workspace (8 KiB, consumed by E after B)
        mk_sized(4096, false), // 5: E output
    ];
    let ws_memory = mk_memory(&ws_tensors);
    let mk_ws_steps = || {
        vec![
            mk_launch("A", small_s, vec![0], vec![1]),
            mk_allreduce(1, 2),
            mk_launch("B", small_s, vec![2], vec![3]),
            mk_launch("D_ws", shadow_s, vec![0], vec![4]),
            mk_launch("E", small_s, vec![3, 4], vec![5]),
        ]
    };
    let mut s_tight = mk_ws_steps();
    let (mut tt, mut mt) = (ws_tensors.clone(), ws_memory.clone());
    share(&mut s_tight, &mut tt, &mut mt, &speeds, OverlapBudget::Limit(0));
    let names_tight: Vec<&str> = s_tight
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            _ => "?",
        })
        .collect();
    assert_eq!(names_tight, vec!["A", "C", "B", "D_ws", "E"], "tight budget must not grow peak workspace");

    let mut s_open = mk_ws_steps();
    let (mut to, mut mo) = (ws_tensors, ws_memory);
    share(&mut s_open, &mut to, &mut mo, &speeds, OverlapBudget::Unbounded);
    let names_open: Vec<&str> = s_open
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            _ => "?",
        })
        .collect();
    assert_eq!(names_open, vec!["A", "C", "D_ws", "B", "E"], "unbounded budget overlaps D_ws behind C");

    // 4. Real Stage 4 GEMM kernel carries CM02 / `nvgpu-lean` calibrated `estimated_seconds`.
    let b200 = DeviceTarget {
        sm_major: 10,
        sm_minor: 0,
        arch_suffix: ArchSuffix::Accelerated,
        sm_count: 148,
        clock_mhz: 1965,
        smem_per_block_optin: 227 * 1024,
        l2_bytes: 132_644_864,
        driver_ptx_major: 9,
        driver_ptx_minor: 0,
    };
    let mut maker = Maker::new(1);
    let a = maker.param(Element::Bf16, &[512, 512]);
    let b = maker.param(Element::Bf16, &[512, 512]);
    let out = maker.op(
        0,
        Op::Dot(Dot { contract: vec![(1, 0)], ..Dot::default() }),
        &[a, b],
        (Element::Bf16, &[512, 512]),
    );
    let prog = maker.returns(&[out]);
    let dot = &prog.bodies[prog.main().body].nodes[0];
    let found = Kernel::for_node(&prog, dot, (&b200, false), &crate::kernel::Kernels::default())
        .expect("plan B200 bf16 GEMM");
    let Found::Kernel(gemm_k) = found else {
        panic!("expected admitted Stage 4 GEMM kernel, got {found:?}");
    };
    assert!(
        gemm_k.estimated_seconds.is_some_and(|s| s.is_finite() && s > 0.0),
        "Stage 4 GEMM kernel must retain calibrated plan_seconds(), got {:?}",
        gemm_k.estimated_seconds
    );

    // 5. Fence epoch & peak-workspace preservation across `Times::of`:
    //    `[A(0.4)->A2(0.1), Barrier, C(1.0)->B(0.1), D(0.4)]` with `A->A2` and `C->B` each on a
    //    4 KiB workspace buffer and `C` independent of `Barrier`. Both `overlap_compute_with_exchanges`
    //    and `Times::of` share `fenced_waits`, so `C` stays after `Barrier` (peak stays 4 KiB,
    //    not 8 KiB) while `D` overlaps `C` in the post-barrier epoch.
    let mut ft = vec![
        mk_sized(4096, false), // 0: external input
        mk_sized(4096, true),  // 1: A -> A2 (4 KiB workspace)
        mk_sized(4096, false), // 2: A2 output
        mk_sized(4096, true),  // 3: C -> B (4 KiB workspace)
        mk_sized(4096, false), // 4: B output
        mk_sized(4096, false), // 5: D output
    ];
    let mut fm = mk_memory(&ft);
    let mut fsteps = vec![
        mk_launch("A", comm_s * 0.4, vec![0], vec![1]),
        mk_launch("A2", comm_s * 0.1, vec![1], vec![2]),
        Step {
            action: Action::Barrier,
            reads: vec![2],
            writes: Vec::new(),
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        },
        mk_allreduce(0, 3),
        mk_launch("B", comm_s * 0.1, vec![3], vec![4]),
        mk_launch("D", comm_s * 0.4, vec![0], vec![5]),
    ];
    share(&mut fsteps, &mut ft, &mut fm, &speeds, OverlapBudget::Limit(0));
    let fnames: Vec<&str> = fsteps
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            Action::Barrier => "Bar",
            _ => "?",
        })
        .collect();
    assert_eq!(
        fnames,
        vec!["A", "A2", "Bar", "C", "D", "B"],
        "shared fenced_waits must keep C after Barrier while overlapping D behind C"
    );
    let fuses = Uses::of(&fsteps, &ft);
    let is_own_f = |t: &usize| matches!(fm[*t], Memory::Workspace { .. });
    let fws = WorkspaceTracks::build(fsteps.len(), &is_own_f, &fuses);
    assert_eq!(
        fws.peak_live(0..fsteps.len(), &fws.freed_static),
        4096,
        "peak workspace must remain 4 KiB (A->A2 and C->B never overlap across Barrier)"
    );

    // 6. No-fence peak-budget preservation across `Times::of`:
    //    `[A(.2) writes W + fixed X, A2(.2) reads W, A3(.1) reads W, C(1.0) reads X writes W2,
    //     B(.1) reads W2, D(.4)]` with `W`/`W2` = 4 KiB each and `workspace_budget = Some(0)`.
    //    `overlap_compute_with_exchanges` keeps C after A3 (peak 4 KiB) and pulls D before B;
    //    `Times::of` would sort C before A3 (peak 8 KiB), so `share` validates final order peak
    //    and retains `[A, A2, A3, C, D, B]` at 4 KiB peak.
    let mut nt = vec![
        mk_sized(4096, false), // 0: external input
        mk_sized(4096, true),  // 1: W (4 KiB workspace, A -> A2, A3)
        mk_sized(4096, false), // 2: X (fixed/external, A -> C)
        mk_sized(4096, false), // 3: A2 out
        mk_sized(4096, false), // 4: A3 out
        mk_sized(4096, true),  // 5: W2 (4 KiB workspace, C -> B)
        mk_sized(4096, false), // 6: B out
        mk_sized(4096, false), // 7: D out
    ];
    let mut nm = mk_memory(&nt);
    let mut nsteps = vec![
        mk_launch("A", comm_s * 0.2, vec![0], vec![1, 2]),
        mk_launch("A2", comm_s * 0.2, vec![1], vec![3]),
        mk_launch("A3", comm_s * 0.1, vec![1], vec![4]),
        mk_allreduce(2, 5),
        mk_launch("B", comm_s * 0.1, vec![5], vec![6]),
        mk_launch("D", comm_s * 0.4, vec![0], vec![7]),
    ];
    share(&mut nsteps, &mut nt, &mut nm, &speeds, OverlapBudget::Limit(0));
    let nnames: Vec<&str> = nsteps
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            _ => "?",
        })
        .collect();
    assert_eq!(
        nnames,
        vec!["A", "A2", "A3", "C", "D", "B"],
        "final sorted peak check must retain [A, A2, A3, C, D, B] instead of letting Times::of pull C before A3"
    );
    let nuses = Uses::of(&nsteps, &nt);
    let is_own_n = |t: &usize| matches!(nm[*t], Memory::Workspace { .. });
    let nws = WorkspaceTracks::build(nsteps.len(), &is_own_n, &nuses);
    assert_eq!(
        nws.peak_live(0..nsteps.len(), &nws.freed_static),
        4096,
        "final workspace peak must remain 4 KiB under workspace_budget = Some(0)"
    );

    // 6b. Same peak guard without independent `D` (`overlap_compute_with_exchanges` returns `None`):
    //     non-early exchange anchoring still keeps `C` after `A3` at 4 KiB peak under `Some(0)`.
    let mut nt2 = nt[..7].to_vec();
    let mut nm2 = nm[..7].to_vec();
    let mut nsteps2 = vec![
        mk_launch("A", comm_s * 0.2, vec![0], vec![1, 2]),
        mk_launch("A2", comm_s * 0.2, vec![1], vec![3]),
        mk_launch("A3", comm_s * 0.1, vec![1], vec![4]),
        mk_allreduce(2, 5),
        mk_launch("B", comm_s * 0.1, vec![5], vec![6]),
    ];
    share(&mut nsteps2, &mut nt2, &mut nm2, &speeds, OverlapBudget::Limit(0));
    let nnames2: Vec<&str> = nsteps2
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            _ => "?",
        })
        .collect();
    assert_eq!(
        nnames2,
        vec!["A", "A2", "A3", "C", "B"],
        "anchored non-early exchanges must keep C after A3 even when overlap returns None"
    );
    let nuses2 = Uses::of(&nsteps2, &nt2);
    let is_own_n2 = |t: &usize| matches!(nm2[*t], Memory::Workspace { .. });
    let nws2 = WorkspaceTracks::build(nsteps2.len(), &is_own_n2, &nuses2);
    assert_eq!(
        nws2.peak_live(0..nsteps2.len(), &nws2.freed_static),
        4096,
        "workspace peak without D must remain 4 KiB under workspace_budget = Some(0)"
    );

    // 6c. Early-flagged exchange with independent input under `OverlapBudget::Limit(0)`:
    //     `[F(4), A(.2)->{W,X}, A2(.2)<-W, C(1)->W2, B(.1)<-W2]` (W/W2 4 KiB each).
    //     `C` is `early` (slack 2.9 > 2.0) and both `Times::of` variants would hoist `C` to t=2.4
    //     before `A`, doubling post-sharing peak from 4 KiB to 8 KiB; strict post-sharing peak
    //     enforcement retains `[F, A, A2, C, B]` at 4 KiB.
    let mut et = vec![
        mk_sized(4096, false), // 0: external input
        mk_sized(4096, false), // 1: F output
        mk_sized(4096, true),  // 2: W (4 KiB workspace, A -> A2)
        mk_sized(4096, false), // 3: X (fixed/external)
        mk_sized(4096, false), // 4: A2 output
        mk_sized(4096, true),  // 5: W2 (4 KiB workspace, C -> B)
        mk_sized(4096, false), // 6: B output
    ];
    let mut em = mk_memory(&et);
    let mut esteps = vec![
        mk_launch("F", comm_s * 4.0, vec![0], vec![1]),
        mk_launch("A", comm_s * 0.2, vec![0], vec![2, 3]),
        mk_launch("A2", comm_s * 0.2, vec![2], vec![4]),
        mk_allreduce(0, 5),
        mk_launch("B", comm_s * 0.1, vec![5], vec![6]),
    ];
    share(&mut esteps, &mut et, &mut em, &speeds, OverlapBudget::Limit(0));
    let enames: Vec<&str> = esteps
        .iter()
        .map(|s| match &s.action {
            Action::Launch(k) => k.name.as_str(),
            Action::Exchange(..) => "C",
            _ => "?",
        })
        .collect();
    assert_eq!(
        enames,
        vec!["F", "A", "A2", "C", "B"],
        "strict post-sharing peak bound must keep early C after A2 when hoisting doubles peak"
    );
    let euses = Uses::of(&esteps, &et);
    let is_own_e = |t: &usize| matches!(em[*t], Memory::Workspace { .. });
    let ews = WorkspaceTracks::build(esteps.len(), &is_own_e, &euses);
    assert_eq!(
        ews.peak_live(0..esteps.len(), &ews.freed_static),
        4096,
        "post-sharing peak must remain 4 KiB under OverlapBudget::Limit(0)"
    );

    // 7. Mixed FSDP registration-copy prefetch chain (`Copy_k -> AllGather_k -> L_k`, 2-rank
    //    32 KiB -> 64 KiB) + trailing data-dependent AllReduce (`Grad -> AR -> Out`) with sibling
    //    `dW`: `Copy_1..7` and `AG_1..7` stay just-in-time (not hoisted or pinned by overlap) so
    //    the 8 gathered weight buffers share into <= 4 workspace tensors while `dW` overlaps `AR`.
    let gather_shape = Shape { element: Element::U8, dims: vec![64 * 1024] };
    let mut pt = vec![mk_sized(4096, false)]; // 0: initial activation x_0
    let mut psteps = Vec::new();
    let mut cur_x = 0usize;
    let ag_comm_s = speeds.start + (64.0 * 1024.0) / speeds.link_rate(&[vec![0, 1]]);
    for layer in 0..8usize {
        let shard = pt.len();
        pt.push(mk_sized(32 * 1024, false));
        let reg = pt.len();
        pt.push(mk_sized(32 * 1024, true));
        let full_w = pt.len();
        pt.push(mk_sized(64 * 1024, true));
        let next_x = pt.len();
        pt.push(mk_sized(4096, true));
        psteps.push(Step {
            action: Action::Copy,
            reads: vec![shard],
            writes: vec![reg],
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        });
        psteps.push(Step {
            action: Action::Exchange(
                Exchange { kind: Kind::AllGather { dim: 0 }, groups: vec![vec![0, 1]] },
                vec![gather_shape.clone()],
            ),
            reads: vec![reg],
            writes: vec![full_w],
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        });
        psteps.push(mk_launch(&format!("L{layer}"), ag_comm_s * 10.0, vec![cur_x, full_w], vec![next_x]));
        cur_x = next_x;
    }
    let g_ws = pt.len();
    pt.push(mk_sized(4096, true));
    let ar_ws = pt.len();
    pt.push(mk_sized(4096, true));
    let out_ext = pt.len();
    pt.push(mk_sized(4096, false));
    let dw_ext = pt.len();
    pt.push(mk_sized(4096, false));
    psteps.push(mk_launch("Grad", small_s, vec![cur_x], vec![g_ws]));
    psteps.push(mk_allreduce(g_ws, ar_ws));
    psteps.push(mk_launch("Out", small_s, vec![ar_ws], vec![out_ext]));
    psteps.push(mk_launch("dW", shadow_s, vec![cur_x], vec![dw_ext]));
    let mut pm = mk_memory(&pt);
    share(&mut psteps, &mut pt, &mut pm, &speeds, OverlapBudget::Unbounded);
    let ag_tensors: BTreeSet<usize> = psteps
        .iter()
        .filter(|s| matches!(&s.action, Action::Exchange(w, _) if matches!(w.kind, Kind::AllGather { .. })))
        .flat_map(|s| s.writes.iter().copied())
        .collect();
    assert!(
        ag_tensors.len() <= 4,
        "FSDP registration-copy prefetches must share weight buffers (<= 4 tensors), got {}",
        ag_tensors.len()
    );
    let tail_names: Vec<&str> = psteps
        .iter()
        .filter_map(|s| match &s.action {
            Action::Launch(k) if matches!(k.name.as_str(), "Grad" | "Out" | "dW") => Some(k.name.as_str()),
            Action::Exchange(w, _) if matches!(w.kind, Kind::AllReduce(_)) => Some("AR"),
            _ => None,
        })
        .collect();
    assert_eq!(
        tail_names,
        vec!["Grad", "AR", "dW", "Out"],
        "sibling dW must still overlap trailing AllReduce alongside FSDP prefetches"
    );

    // 8. Only registered `COMMAND_BUFFER_COMPATIBLE` `!has_side_effect` GPU FFI v4 custom calls
    //    drop the host overlap fence; BOTH `has_side_effect: true` AND pure `!has_side_effect`
    //    non-compatible handlers remain hard scheduling fences matching `device.rs` capture rules.
    crate::ffi::register_noop_gpu_handler_for_test(
        "pure_gpu_ffi_cb_ahead_test",
        crate::ffi::COMMAND_BUFFER_COMPATIBLE,
    );
    crate::ffi::register_noop_gpu_handler_for_test("pure_gpu_ffi_uncap_ahead_test", 0);
    let run_custom_overlap = |target: &str, has_side_effect: bool| -> Vec<&'static str> {
        let mut ct = vec![
            mk_sized(4096, false), // 0: x_in
            mk_sized(4096, true),  // 1: A -> AR
            mk_sized(4096, true),  // 2: AR -> B
            mk_sized(4096, false), // 3: B out
            mk_sized(4096, false), // 4: FFI out
            mk_sized(4096, false), // 5: D out
        ];
        let mut cm = mk_memory(&ct);
        let mut csteps = vec![
            mk_launch("A", small_s, vec![0], vec![1]),
            mk_allreduce(1, 2),
            mk_launch("B", small_s, vec![2], vec![3]),
            Step {
                action: Action::CustomCall(Box::new(crate::program::CustomCall {
                    target: target.to_string(),
                    api_version: 4,
                    has_side_effect,
                    config: crate::program::CustomConfig::Attrs(Vec::new()),
                    operand_logical_dims: Vec::new(),
                    result_logical_dims: Vec::new(),
                    aliases: Vec::new(),
                })),
                reads: vec![0],
                writes: vec![4],
                definitions: Vec::new(),
                assembling: Vec::new(),
                recomputed: false,
            },
            mk_launch("D", shadow_s, vec![0], vec![5]),
        ];
        share(&mut csteps, &mut ct, &mut cm, &speeds, OverlapBudget::Unbounded);
        csteps
            .iter()
            .map(|s| match &s.action {
                Action::Launch(k) if k.name == "A" => "A",
                Action::Launch(k) if k.name == "B" => "B",
                Action::Launch(k) if k.name == "D" => "D",
                Action::Exchange(..) => "AR",
                Action::CustomCall(_) => "FFI",
                _ => "?",
            })
            .collect()
    };
    let pure_order = run_custom_overlap("pure_gpu_ffi_cb_ahead_test", false);
    let ar_pos = pure_order.iter().position(|&n| n == "AR").unwrap();
    let b_pos = pure_order.iter().position(|&n| n == "B").unwrap();
    let d_pos = pure_order.iter().position(|&n| n == "D").unwrap();
    assert!(
        ar_pos < d_pos && d_pos < b_pos,
        "COMMAND_BUFFER_COMPATIBLE GPU FFI must allow D to hoist past FFI/B and overlap AR, got {pure_order:?}"
    );
    for (label, target, side_effect) in [
        ("pure_non_compatible", "pure_gpu_ffi_uncap_ahead_test", false),
        ("side_effectful", "pure_gpu_ffi_cb_ahead_test", true),
    ] {
        let fenced_order = run_custom_overlap(target, side_effect);
        let f_b_pos = fenced_order.iter().position(|&n| n == "B").unwrap();
        let f_ffi_pos = fenced_order.iter().position(|&n| n == "FFI").unwrap();
        let f_d_pos = fenced_order.iter().position(|&n| n == "D").unwrap();
        assert!(
            f_b_pos < f_ffi_pos && f_ffi_pos < f_d_pos,
            "{label} CustomCall must remain a hard fence keeping D after B and FFI, got {fenced_order:?}"
        );
    }
}
