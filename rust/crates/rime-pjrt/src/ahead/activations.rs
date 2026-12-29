//! Split the lifetime of a saved activation by replaying its producer.
//! Scheduling uses storage roots, so a read through a view or a nested
//! loop is a use of the same bytes. A replay is a whole launch: even
//! unused sibling results and scratch have to fit at its new location.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use rime_algebra::remat::{LiveSpan, RematProblem, RematUnit, evaluate_peak};
use rime_graph::{ALIGN, Memory};

use super::{Insertions, Uses, remap_tensor, rename, replay, seconds, splice_with_removed};
use crate::compile::{Action, Step, Tensor, Until};
use crate::partition::Speeds;
use crate::Error;

struct Cut {
    producer: usize,
    /// Ordered step indices executed at `resume` (ancestors followed by `producer`).
    chain: Vec<usize>,
    /// Subset of `chain` moved from their original positions (zero recompute cost).
    moved: HashSet<usize>,
    resume: usize,
    anchor: usize,
    readers: Vec<usize>,
    /// Proposal in which this cut first contributes to a live peak.
    proposal: Option<usize>,
}

pub(crate) struct Releases {
    problem: RematProblem,
    cuts: Vec<Cut>,
    children: Vec<(usize, Self)>,
}

fn position(index: usize) -> Result<u32, Error> {
    u32::try_from(index).map_err(|_| Error::exhausted("activation schedule exceeds the rematerializer's index range"))
}

/// One time for the original operation and one just before it for replay.
fn at(index: usize) -> Result<u32, Error> {
    position(index)?.checked_mul(2).and_then(|n| n.checked_add(1))
        .ok_or_else(|| Error::exhausted("activation schedule exceeds the rematerializer's time range"))
}

impl Releases {
    pub(crate) fn new(steps: &[Step], tensors: &[Tensor], memory: &[Memory], speeds: &Speeds) -> Result<Self, Error> {
        Self::of(steps, None, tensors, memory, speeds)
    }

    fn of(
        steps: &[Step], own: Option<&[usize]>, tensors: &[Tensor], memory: &[Memory], speeds: &Speeds,
    ) -> Result<Self, Error> {
        let uses = Uses::of(steps, tensors);
        let root = |id| Tensor::root(tensors, id);
        let owned = own.map(|slots| slots.iter().copied().collect::<HashSet<_>>());
        let mut spans = Vec::new();
        let mut by_root = HashMap::new();
        let mut writers: Vec<(usize, &Vec<usize>)> = uses.writers.iter().map(|(&id, w)| (id, w)).collect();
        writers.sort_unstable_by_key(|&(id, _)| id);
        for (id, writes) in writers {
            if owned.as_ref().is_some_and(|set| !set.contains(&id)) { continue; }
            let Memory::Workspace { bytes, .. } = memory[id] else { continue };
            if bytes == 0 { continue; }
            let last = writes.last().into_iter().chain(uses.read(id).last()).copied().max().unwrap();
            let end = at(last + 1)? - 1;
            by_root.insert(id, spans.len());
            spans.push(LiveSpan {
                storage_group: position(id)?, start: at(writes[0])?, end,
                bytes: bytes.next_multiple_of(ALIGN),
                remat_unit: None, forward_end: end, recompute_start: end,
                stack_group: None, is_stack_fill: false,
            });
        }

        // Baseline live-byte curve over `[0, 2 * steps.len() + 2)` so multi-reader producers pick
        // the gap spanning the highest live memory peak rather than raw step distance alone.
        let mut diff = vec![0i128; 2 * steps.len() + 2];
        for span in &spans {
            diff[span.start as usize] += i128::from(span.bytes);
            diff[span.end as usize] -= i128::from(span.bytes);
        }
        let mut baseline_live = Vec::with_capacity(diff.len());
        let mut cur_live = 0i128;
        for d in diff {
            cur_live += d;
            baseline_live.push(cur_live.max(0) as u64);
        }

        // Captured communication, reads from a host channel, assembly starts, writes through
        // aliases and in-place updates are not pure producers. Zero-read `Launch` steps (e.g.
        // `Broadcast`/`Iota` masks) are eligible when gated on a compute anchor.
        let is_pure_producer = |idx: usize| -> bool {
            let step = &steps[idx];
            let pure_launch = matches!(step.action, Action::Launch(_));
            if !matches!(step.action, Action::Launch(_) | Action::Copy)
                || !super::repeatable(&step.action)
                || !step.assembling.is_empty()
                || (step.reads.is_empty() && !pure_launch)
            {
                return false;
            }
            let mut has_ws_write = false;
            for &id in &step.writes {
                if tensors[id].shape.bytes() == 0 {
                    continue;
                }
                if tensors[id].within.is_some()
                    || !by_root.contains_key(&id)
                    || uses.wrote(id) != [idx]
                    || uses.read(id).contains(&idx)
                {
                    return false;
                }
                has_ws_write = true;
            }
            has_ws_write
        };

        let is_compute_anchor = |step_idx: usize| {
            matches!(steps[step_idx].action, Action::Launch(_) | Action::Copy | Action::Zero)
        };

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct Gap {
            peak: u64,
            width: usize,
            defer: bool,
            resume: usize,
            anchor: usize,
            anchor_is_compute: bool,
        }

        struct Candidate {
            producer: usize,
            gap: Gap,
            readers: Vec<usize>,
        }

        let mut candidates = Vec::new();
        for producer in 0..steps.len() {
            if !is_pure_producer(producer) {
                continue;
            }
            let step = &steps[producer];
            let readers: BTreeSet<_> = step.writes.iter().flat_map(|&id| uses.read(id)).copied().collect();
            let readers: Vec<_> = readers.into_iter().collect();
            if readers.is_empty() { continue; }
            let inputs: BTreeSet<_> = step.reads.iter().map(|&id| root(id)).collect();
            // A later write invalidates the version that produced this
            // activation, even if the write is through a nested view.
            let invalidated = inputs.iter().flat_map(|&id| uses.wrote(id)).copied().filter(|&i| i > producer).min();
            let zero_reads = step.reads.is_empty();
            let find_gap = |left: usize, right: usize, defer: bool| -> Result<Option<Gap>, Error> {
                if right <= left + 1 || invalidated.is_some_and(|i| i < right) { return Ok(None); }
                // Gate the moved/replayed execution on the consumer's newest input from inside
                // the gap. Zero-read launches require a compute-step anchor so device placement's
                // serial compute token strictly orders them after the anchor's producer.
                let Some((birth, anchor_is_compute, anchor)) = steps[right].reads.iter().filter_map(|&id| {
                    let last = *uses.wrote(id).iter().rev().find(|&&i| i < right)?;
                    let comp = is_compute_anchor(last);
                    let compute_ok = !zero_reads || comp;
                    (last > left && compute_ok && tensors[id].shape.bytes() > 0).then_some((last, comp, id))
                }).max() else {
                    return Ok(None);
                };
                let gap_start = (at(left + 1)? - 1) as usize;
                let gap_end = (at(right)? - 1) as usize;
                let peak = baseline_live[gap_start..gap_end].iter().copied().max().unwrap_or(0);
                Ok(Some(Gap { peak, width: birth - left, defer, resume: right, anchor, anchor_is_compute }))
            };
            let mut best_gap = find_gap(producer, readers[0], true)?;
            for pair in readers.windows(2) {
                if let Some(gap) = find_gap(pair[0], pair[1], false)?
                    && best_gap.is_none_or(|cur| gap > cur)
                {
                    best_gap = Some(gap);
                }
            }
            let Some(gap) = best_gap else {
                continue;
            };
            candidates.push(Candidate { producer, gap, readers });
        }

        let cut_producers: HashSet<usize> = candidates.iter().map(|c| c.producer).collect();
        let mut units = Vec::new();
        let mut cuts = Vec::new();
        for cand in candidates {
            let Candidate {
                producer,
                gap: Gap { defer, resume, anchor, anchor_is_compute, .. },
                readers,
            } = cand;
            let replay_at = at(resume)? - 1;

            // Expand backward through pure workspace ancestors whose outputs die before `replay_at`
            // whenever replacing an extended boundary input with its ancestor's unextended inputs
            // stays non-increasing and reaches a strictly smaller extended boundary (e.g. a live
            // checkpoint or external parameter).
            let mut trial: BTreeSet<usize> = BTreeSet::from([producer]);
            let mut trial_writes: HashSet<usize> = steps[producer]
                .writes
                .iter()
                .copied()
                .filter(|&id| tensors[id].shape.bytes() > 0)
                .collect();
            let mut trial_ext: BTreeMap<usize, u64> = BTreeMap::new();
            for &r in &steps[producer].reads {
                let rid = root(r);
                if !trial_writes.contains(&rid)
                    && let Some(&si) = by_root.get(&rid)
                    && spans[si].end < replay_at
                {
                    trial_ext.insert(rid, spans[si].bytes);
                }
            }
            let mut best_ext_bytes: u64 = trial_ext.values().copied().fold(0u64, u64::saturating_add);
            let mut best_chain: BTreeSet<usize> = trial.clone();
            let mut visited: HashSet<usize> = HashSet::from([producer]);

            while !trial_ext.is_empty() {
                let next_anc = trial_ext
                    .iter()
                    .filter_map(|(&rid, &bytes)| {
                        let [anc] = uses.wrote(rid) else { return None };
                        if *anc >= producer
                            || visited.contains(anc)
                            || !is_pure_producer(*anc)
                            || (steps[*anc].reads.is_empty() && !anchor_is_compute)
                        {
                            return None;
                        }
                        let anc_inputs: BTreeSet<usize> = steps[*anc].reads.iter().map(|&r| root(r)).collect();
                        if anc_inputs
                            .iter()
                            .any(|&inp| uses.wrote(inp).iter().any(|&i| i > *anc && i < resume))
                        {
                            return None;
                        }
                        let anc_writes: BTreeSet<usize> = steps[*anc].writes.iter().copied().collect();
                        let freed: u64 = anc_writes
                            .iter()
                            .filter_map(|w| trial_ext.get(w).copied())
                            .fold(0u64, u64::saturating_add);
                        let added: u64 = anc_inputs
                            .iter()
                            .filter(|&&inp| !trial_writes.contains(&inp) && !trial_ext.contains_key(&inp))
                            .filter_map(|&inp| by_root.get(&inp).map(|&si| &spans[si]))
                            .filter(|span| span.end < replay_at)
                            .map(|span| span.bytes)
                            .fold(0u64, u64::saturating_add);
                        (added <= freed).then_some((bytes, *anc, anc_inputs))
                    })
                    .max_by_key(|&(bytes, anc, _)| (bytes, anc));
                let Some((_, anc, anc_inputs)) = next_anc else {
                    break;
                };
                visited.insert(anc);
                trial.insert(anc);
                for &w in &steps[anc].writes {
                    if tensors[w].shape.bytes() > 0 {
                        trial_writes.insert(w);
                        trial_ext.remove(&w);
                    }
                }
                for inp in anc_inputs {
                    if !trial_writes.contains(&inp)
                        && let Some(&si) = by_root.get(&inp)
                        && spans[si].end < replay_at
                    {
                        trial_ext.insert(inp, spans[si].bytes);
                    }
                }
                let ext_bytes: u64 = trial_ext.values().copied().fold(0u64, u64::saturating_add);
                if ext_bytes < best_ext_bytes {
                    best_ext_bytes = ext_bytes;
                    best_chain = trial.clone();
                }
            }

            let chain: Vec<usize> = best_chain.into_iter().collect();
            let mut moved = HashSet::new();
            if defer {
                moved.insert(producer);
                // Move single-chain-only ancestors backward from `producer` when they own no cut
                // of their own (guaranteeing pairwise disjoint `moved` sets across all cuts).
                for &anc in chain.iter().rev().skip(1) {
                    if cut_producers.contains(&anc) {
                        continue;
                    }
                    let all_readers_moved = steps[anc]
                        .writes
                        .iter()
                        .flat_map(|&w| uses.read(w))
                        .all(|r| moved.contains(r));
                    if all_readers_moved {
                        moved.insert(anc);
                    }
                }
            }

            let chain_writes: HashSet<usize> = chain
                .iter()
                .flat_map(|&s| steps[s].writes.iter().copied())
                .filter(|&id| tensors[id].shape.bytes() > 0)
                .collect();
            let boundary_inputs: BTreeSet<usize> = chain
                .iter()
                .flat_map(|&s| steps[s].reads.iter().map(|&r| root(r)))
                .filter(|rid| !chain_writes.contains(rid))
                .collect();

            let unit = position(units.len())?;
            let mut scratch = 0u64;
            for &output in &steps[producer].writes {
                if tensors[output].shape.bytes() == 0 {
                    continue;
                }
                let span = &mut spans[by_root[&output]];
                if span.end > replay_at {
                    // A sibling may have had an earlier last use, or
                    // none before the gap except its initial write.
                    let last = uses.read(output).iter().rev().copied().find(|&i| i < resume).unwrap_or(producer);
                    span.forward_end = at(last + 1)? - 1;
                    span.recompute_start = replay_at;
                    span.remat_unit = Some(unit);
                } else {
                    scratch = scratch.saturating_add(span.bytes);
                }
            }
            for &anc in &chain {
                if anc == producer {
                    continue;
                }
                for &output in &steps[anc].writes {
                    if tensors[output].shape.bytes() == 0 {
                        continue;
                    }
                    scratch = scratch.saturating_add(spans[by_root[&output]].bytes);
                }
            }
            let required_when_dropped = boundary_inputs
                .into_iter()
                .filter_map(|id| {
                    let span = &spans[*by_root.get(&id)?];
                    // A dependency which is itself recomputed must keep the
                    // original version for this replay as well.
                    Some((span.storage_group, span.start, replay_at + 1, span.bytes))
                })
                .collect();
            let recompute_cost: f64 = chain
                .iter()
                .filter(|s| !moved.contains(s))
                .map(|&s| seconds(&steps[s], tensors, speeds))
                .sum();
            units.push(RematUnit {
                recompute_cost,
                recompute_scratch: (scratch > 0).then_some((replay_at, replay_at + 1, scratch)),
                required_when_dropped,
            });
            cuts.push(Cut { producer, chain, moved, resume, anchor, readers, proposal: None });
        }
        let problem = RematProblem { spans, units, dependencies: Vec::new(), memory_budget_bytes: 0 };
        let mut children = Vec::new();
        for (nth, step) in steps.iter().enumerate() {
            if let Action::Loop { own, steps, until, .. } = &step.action && !matches!(until, Until::Count(0)) {
                let child = Self::of(steps, Some(own), tensors, memory, speeds)?;
                if !child.cuts.is_empty() || !child.children.is_empty() { children.push((nth, child)); }
            }
        }
        Ok(Self { problem, cuts, children })
    }

    /// At each live peak solve the covering knapsack, retaining the least
    /// work for each distinct byte total and discarding dominated choices.
    /// Shared producer-input extensions are charged once by the same
    /// verified sweep used for the original and the proposed schedule.
    pub(crate) fn advance(&mut self, short: u64, proposal: usize) -> Result<bool, Error> {
        let p = &self.problem;
        let mut changed = false;
        if !self.cuts.is_empty() {
            let mut dropped: Vec<_> = self.cuts.iter().map(|cut| cut.proposal.is_some()).collect();
            let profile = |choices: &[bool]| evaluate_peak(p, choices)
                .map_err(|why| Error::internal(format!("invalid activation schedule: {why}")));
            let mut peak = profile(&dropped)?;
            let target = peak.peak_bytes.saturating_sub(short);
            while peak.peak_bytes > target {
                let selected = cover(p, &dropped, peak.peak_time, peak.peak_bytes - target);
                if selected.is_empty() { break; }
                for i in selected {
                    dropped[i] = true;
                    self.cuts[i].proposal = Some(proposal);
                }
                changed = true;
                peak = profile(&dropped)?;
            }
        }
        if !changed {
            for (_, child) in &mut self.children { changed |= child.advance(short, proposal)?; }
        }
        Ok(changed)
    }

    /// Always materialize from the original frame and its original
    /// names. A rejected packing must never feed a later proposal.
    pub(crate) fn install(
        &self, steps: &mut Vec<Step>, tensors: &mut Vec<Tensor>, memory: &mut Vec<Memory>, since: usize,
    ) -> std::ops::Range<usize> {
        for (index, child) in &self.children {
            let Action::Loop { own, steps, .. } = &mut steps[*index].action else { unreachable!("child frame") };
            let added = child.install(steps, tensors, memory, since);
            own.extend(added.filter(|&i| matches!(memory[i], Memory::Workspace { .. })));
        }
        let first = tensors.len();
        let active: Vec<&Cut> = self
            .cuts
            .iter()
            .filter(|cut| cut.proposal.is_some_and(|p| p >= since))
            .collect();
        if active.is_empty() {
            return first..tensors.len();
        }
        let mut more = Insertions::new();
        let mut removed = HashSet::new();
        let mut emitted_chains: HashMap<usize, Vec<(usize, Step)>> = HashMap::new();
        let mut rebind_for: HashMap<usize, HashMap<usize, usize>> = HashMap::new();
        let mut by_resume: BTreeMap<usize, Vec<&Cut>> = BTreeMap::new();

        // Phase A: materialize fresh outputs and consumer renamings for every active chain first
        // so moved/deferred steps and anchors observe any upstream replay rebindings.
        for &cut in &active {
            by_resume.entry(cut.resume).or_default().push(cut);
            let mut local_names = HashMap::new();
            let mut chain_steps = Vec::with_capacity(cut.chain.len());
            for &orig_idx in &cut.chain {
                if cut.moved.contains(&orig_idx) {
                    removed.insert(orig_idx);
                    let mut moved_step = steps[orig_idx].clone();
                    rename(&mut moved_step, &mut local_names, tensors, memory);
                    chain_steps.push((orig_idx, moved_step));
                } else {
                    let again = replay(&steps[orig_idx], &mut local_names, tensors, memory);
                    chain_steps.push((orig_idx, again));
                }
            }
            if !cut.moved.contains(&cut.producer) {
                let prod_rebinds: Vec<(usize, usize)> = steps[cut.producer]
                    .writes
                    .iter()
                    .filter_map(|w| Some((*w, *local_names.get(w)?)))
                    .collect();
                for user in cut.readers.iter().copied().filter(|&nth| nth >= cut.resume) {
                    rebind_for.entry(user).or_default().extend(prod_rebinds.iter().copied());
                    more.entry(user).or_default().1.extend(prod_rebinds.iter().copied());
                }
            }
            emitted_chains.insert(cut.producer, chain_steps);
        }

        // Phase B: emit cuts at each `resume` in descending `producer` order so any cut whose
        // output serves as another cut's `anchor` at the same `resume` (`anchor_birth > producer`)
        // runs strictly before its anchor consumer.
        for (resume, mut group) in by_resume {
            group.sort_by_key(|cut| Reverse(cut.producer));
            let (before, resume_rebind) = more.entry(resume).or_default();
            for cut in group {
                let mut chain_steps = emitted_chains.remove(&cut.producer).expect("emitted chain materialized");
                let internal_roots: HashSet<usize> = chain_steps
                    .iter()
                    .flat_map(|(_, s)| s.writes.iter().map(|&w| Tensor::root(tensors, w)))
                    .collect();
                for (orig_idx, step) in &mut chain_steps {
                    if let Some(ext_rebind) = rebind_for.get(orig_idx) {
                        let mut filtered: HashMap<usize, usize> = ext_rebind
                            .iter()
                            .filter(|&(&k, _)| !internal_roots.contains(&Tensor::root(tensors, k)))
                            .map(|(&k, &v)| (k, v))
                            .collect();
                        rename(step, &mut filtered, tensors, memory);
                    }
                }
                let mut joined = Vec::new();
                let mut seen_joined = HashSet::new();
                for (_, step) in &chain_steps {
                    for &r in &step.reads {
                        if !internal_roots.contains(&Tensor::root(tensors, r)) && seen_joined.insert(r) {
                            joined.push(r);
                        }
                    }
                }
                let mut anchor = cut.anchor;
                remap_tensor(&mut anchor, resume_rebind, tensors, memory);
                if seen_joined.insert(anchor) {
                    joined.push(anchor);
                }
                before.push(Step {
                    action: Action::Barrier,
                    reads: joined.clone(),
                    writes: joined,
                    definitions: Vec::new(),
                    assembling: Vec::new(),
                    recomputed: false,
                });
                before.extend(chain_steps.into_iter().map(|(_, s)| s));
            }
        }
        splice_with_removed(steps, more, &removed, tensors, memory);
        first..tensors.len()
    }
}

/// A pending slot is either freed (false) or required by a replay
/// (true). Multiple readers of a saved input pay only once to extend it.
/// Only slots touched by two or more candidate units enter `Pending`, and
/// each leaves the key as soon as its last decision has been processed.
type Pending = BTreeMap<u32, bool>;
type Choices = BTreeMap<i128, (f64, Vec<usize>)>;
type Affected = Vec<(u32, bool)>;

fn order_cover_units(changes: BTreeMap<usize, Affected>, touches: &HashMap<u32, usize>) -> Vec<(usize, Affected)> {
    let mut indep = Vec::new();
    let mut shared_units: Vec<(usize, Affected)> = Vec::new();
    for (unit, affected) in changes {
        if affected.iter().any(|(id, _)| touches[id] > 1) {
            shared_units.push((unit, affected));
        } else {
            indep.push((unit, affected));
        }
    }
    if shared_units.len() <= 2 {
        indep.extend(shared_units);
        return indep;
    }
    let mut by_slot: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, (_, affected)) in shared_units.iter().enumerate() {
        for &(id, _) in affected {
            if touches[&id] > 1 {
                by_slot.entry(id).or_default().push(idx);
            }
        }
    }
    let mut visited = vec![false; shared_units.len()];
    let mut order = Vec::with_capacity(shared_units.len());
    let mut queue = VecDeque::new();
    for start in 0..shared_units.len() {
        if visited[start] { continue; }
        visited[start] = true;
        queue.push_back(start);
        while let Some(idx) = queue.pop_front() {
            order.push(idx);
            for &(id, _) in &shared_units[idx].1 {
                if let Some(peers) = by_slot.remove(&id) {
                    for peer in peers {
                        if !visited[peer] {
                            visited[peer] = true;
                            queue.push_back(peer);
                        }
                    }
                }
            }
        }
    }
    let mut slots: Vec<Option<(usize, Affected)>> = shared_units.into_iter().map(Some).collect();
    indep.extend(order.into_iter().filter_map(|i| slots[i].take()));
    indep
}

fn cover(problem: &RematProblem, dropped: &[bool], at: u32, short: u64) -> Vec<usize> {
    let needed = i128::from(short);
    let extended: HashSet<_> = problem.units.iter().zip(dropped).filter(|(_, selected)| **selected)
        .flat_map(|(unit, _)| &unit.required_when_dropped)
        .filter_map(|&(id, start, end, _)| (start <= at && at < end).then_some(id)).collect();
    let mut live = HashSet::new();
    let mut bytes = HashMap::new();
    let mut released = HashSet::new();
    let mut changes = BTreeMap::<usize, Vec<(u32, bool)>>::new();
    for span in &problem.spans {
        let id = span.storage_group;
        if extended.contains(&id) { continue; }
        bytes.insert(id, i128::from(span.bytes));
        if span.start > at || at >= span.end { continue; }
        if let Some(i) = span.remat_unit.filter(|_| span.forward_end <= at && at < span.recompute_start) {
            if dropped[i as usize] { continue; }
            changes.entry(i as usize).or_default().push((id, false));
            released.insert(id);
        }
        live.insert(id);
    }
    let mut touches: HashMap<u32, usize> = HashMap::new();
    for (&unit, affected) in &mut changes {
        for &(id, start, end, _) in &problem.units[unit].required_when_dropped {
            if start <= at && at < end && !extended.contains(&id) && (!live.contains(&id) || released.contains(&id)) {
                affected.push((id, true));
            }
        }
        let mut unit_slots = HashSet::with_capacity(affected.len());
        for &(id, _) in affected.iter() {
            if unit_slots.insert(id) {
                *touches.entry(id).or_default() += 1;
            }
        }
    }
    let ordered = order_cover_units(changes, &touches);
    let mut last = HashMap::new();
    for (pos, (_, affected)) in ordered.iter().enumerate() {
        for &(id, _) in affected {
            if touches[&id] > 1 {
                last.insert(id, pos);
            }
        }
    }

    let mut frontier = BTreeMap::from([(Pending::new(), Choices::from([(0, (0.0, Vec::new()))]))]);
    for (pos, (unit, affected)) in ordered.into_iter().enumerate() {
        // Precompute single-unit immediate byte delta and deduplicated shared-slot updates.
        let mut single_keep: HashMap<u32, bool> = HashMap::new();
        let mut shared_keep: BTreeMap<u32, bool> = BTreeMap::new();
        for (id, keep) in affected {
            if touches[&id] > 1 {
                *shared_keep.entry(id).or_default() |= keep;
            } else {
                *single_keep.entry(id).or_default() |= keep;
            }
        }
        let shared: Vec<(u32, bool)> = shared_keep.into_iter().collect();
        let immediate_delta: i128 = single_keep
            .into_iter()
            .map(|(id, kept)| (i128::from(live.contains(&id)) - i128::from(kept)) * bytes[&id])
            .sum();

        let mut next = BTreeMap::<Pending, Choices>::new();
        for (prior, costs) in frontier {
            for take in [false, true] {
                let mut state = prior.clone();
                let mut change = if take { immediate_delta } else { 0 };
                for &(id, keep) in &shared {
                    if take { *state.entry(id).or_default() |= keep; }
                    if last[&id] == pos && let Some(kept) = state.remove(&id) {
                        change += (i128::from(live.contains(&id)) - i128::from(kept)) * bytes[&id];
                    }
                }
                // Any plan reaching `needed + drop_if_none_after` already guarantees `final_saved >= needed`
                // with zero extra work if all later units are skipped; collapse the tail above that cap.
                let drop_if_none_after: i128 = state
                    .iter()
                    .filter(|&(&id, &kept)| kept && !live.contains(&id))
                    .map(|(&id, _)| bytes[&id])
                    .sum();
                let cap = needed.saturating_add(drop_if_none_after);
                let choices = next.entry(state).or_default();
                for (&saved, (prior_cost, prior_set)) in &costs {
                    let cost = prior_cost + if take { problem.units[unit].recompute_cost } else { 0.0 };
                    let total = (saved + change).min(cap);
                    if choices.get(&total).is_some_and(|(known, _)| *known <= cost) { continue; }
                    let mut selected = prior_set.clone();
                    if take { selected.push(unit); }
                    choices.insert(total, (cost, selected));
                }
            }
        }
        // With identical pending obligations, any plan saving at least
        // as many bytes for no more work dominates its alternatives.
        for choices in next.values_mut() {
            let mut best = f64::INFINITY;
            let remove: Vec<_> = choices.iter().rev().filter_map(|(&n, (cost, _))| {
                if *cost >= best { Some(n) } else { best = *cost; None }
            }).collect();
            for n in remove { choices.remove(&n); }
        }
        frontier = next;
    }
    let mut choices = frontier.remove(&Pending::new()).expect("all replay inputs have been priced");
    let saving = choices.range(needed..).next().or_else(|| choices.last_key_value()).map(|(&n, _)| n);
    saving.and_then(|n| choices.remove(&n)).map_or_else(Vec::new, |(_, selected)| selected)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::kernel::{Kernel, KernelCost};
    use crate::number::Element;
    use crate::program::{Shape, Space};

    fn make_tensor(bytes: u64, ws: bool) -> (Tensor, Memory) {
        let mem = if ws { Memory::Workspace { bytes, least: bytes } } else { Memory::Elsewhere };
        let tensor = Tensor {
            shape: Shape { element: Element::U8, dims: vec![bytes] },
            constant: None,
            space: Space::Device,
            in_workspace: ws,
            origin: None,
            within: None,
        };
        (tensor, mem)
    }

    fn launch_step(name: &str, reads: Vec<usize>, writes: Vec<usize>) -> Step {
        Step {
            action: Action::Launch(Arc::new(Kernel {
                name: name.into(),
                launches: Vec::new(),
                scratch: Vec::new(),
                products: 0.0,
                turns: 0.0,
                cost: KernelCost::default(),
                updates: Vec::new(),
                optional_updates: Vec::new(),
                fill_inputs: Vec::new(),
            })),
            reads,
            writes,
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        }
    }

    fn assert_no_use_before_def(steps: &[Step], tensors: &[Tensor], external: &[usize]) {
        let mut written: HashSet<usize> = external.iter().copied().collect();
        for s in steps {
            for &r in &s.reads {
                let root = Tensor::root(tensors, r);
                assert!(written.contains(&root), "use before def of tensor {r} (root {root}) in {:?}", s.action);
            }
            if !matches!(s.action, Action::Barrier) {
                for &w in &s.writes {
                    written.insert(Tensor::root(tensors, w));
                }
            }
        }
    }

    #[test]
    fn single_consumer_and_chained_anchor_deferral_and_exact_cover_dp() {
        let speeds = Speeds::of(&crate::compile::Target::default(), &[]);
        // 1. Single-consumer long-lived activation + zero-read launch deferral cutting peak memory:
        //    - t0: external input (4 KiB)
        //    - step 0: produces t1 (1 MiB) from t0, read ONCE at step 4 (deferred, cost 0.0)
        //    - step 1: zero-read mask launch producing t2 (1 MiB), read ONCE at step 4 (deferred, cost 0.0)
        //    - step 2: produces t3 (4 MiB) from t0, read ONLY at step 3 (dies at peak_t4)
        //    - step 3: produces t4 (64 KiB) from t3 (peak: t1+t2+t3+t4 = 6 MiB + 64 KiB; anchor for t1 & t2)
        //    - step 4: consumes t1, t2, t4 -> external output t5 (4 KiB; live = 2 MiB + 64 KiB)
        let specs = [
            (4096, false),
            (1 << 20, true),
            (1 << 20, true),
            (4 << 20, true),
            (64 << 10, true),
            (4096, false),
        ];
        let (mut tensors, mut memory): (Vec<_>, Vec<_>) = specs.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let mut steps = vec![
            launch_step("prod_t1", vec![0], vec![1]),
            launch_step("zero_read_t2", vec![], vec![2]),
            launch_step("prod_t3", vec![0], vec![3]),
            launch_step("peak_t4", vec![3], vec![4]),
            launch_step("consume", vec![1, 2, 4], vec![5]),
        ];
        let mut releases = Releases::new(&steps, &tensors, &memory, &speeds).expect("build releases");
        let before_peak = evaluate_peak(&releases.problem, &vec![false; releases.cuts.len()]).expect("before peak");
        assert_eq!(before_peak.peak_bytes, (6 << 20) + (64 << 10));
        // Both t1 (step 0) and zero-read t2 (step 1) must be zero-cost deferred cuts.
        let deferred: Vec<usize> = releases
            .cuts
            .iter()
            .filter(|c| c.moved.contains(&c.producer))
            .map(|c| c.producer)
            .collect();
        assert_eq!(deferred, vec![0, 1], "both single-consumer t1 and zero-read t2 must be deferred");
        for (idx, cut) in releases.cuts.iter().enumerate() {
            if cut.moved.contains(&cut.producer) {
                assert_eq!(releases.problem.units[idx].recompute_cost, 0.0);
            }
        }
        // Cutting 2 MiB picks both 0-cost deferrals and reduces the realized live peak by 2 MiB.
        assert!(releases.advance(2 << 20, 0).expect("advance releases"));
        let orig_tensors = tensors.len();
        releases.install(&mut steps, &mut tensors, &mut memory, 0);
        // Deferred moves keep original tensor IDs (no new workspace tensors allocated) and
        // preserve `recomputed == false` while removing original producers at steps 0 and 1.
        assert_eq!(tensors.len(), orig_tensors, "deferred moves must reuse original tensor IDs");
        assert!(steps.iter().all(|s| !s.recomputed), "deferred moves must not mark recomputed=true");
        let pos = |name: &str| {
            steps
                .iter()
                .position(|s| matches!(&s.action, Action::Launch(k) if k.name == name))
                .expect("step present")
        };
        assert_eq!(
            steps.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "prod_t1")).count(),
            1,
            "original prod_t1 must be removed when deferred"
        );
        assert!(
            pos("peak_t4") < pos("zero_read_t2") && pos("peak_t4") < pos("prod_t1") && pos("prod_t1") < pos("consume"),
            "deferred steps must run after peak_t4 and before consume"
        );
        assert_no_use_before_def(&steps, &tensors, &[0]);
        let after_rel = Releases::new(&steps, &tensors, &memory, &speeds).expect("after releases");
        let after_peak = evaluate_peak(&after_rel.problem, &vec![false; after_rel.cuts.len()]).expect("after peak");
        assert_eq!(
            after_peak.peak_bytes,
            (4 << 20) + (64 << 10),
            "deferral must strictly reduce realized live peak from 6 MiB + 64 KiB to 4 MiB + 64 KiB"
        );

        // 2. Non-deferred replay feeding a deferred consumer (`rebind_for` updates moved step's read):
        //    - step 0: zero-fill t_seed [2 MiB] (non-pure producer so p3_defer cannot pull p0 into
        //      its chain: added 2 MiB > freed 1 MiB, ensuring `rebind_for` is genuinely exercised)
        //    - step 1: t1 = p0(t_seed) [1 MiB], read at step 2 and step 4 -> non-deferred replay at step 4
        //    - step 2: t2 = p1(t1) [4 KiB], read at step 3
        //    - step 3: t3 = p2(t2) [2 MiB], read at step 4 and step 5 (anchor for step 4)
        //    - step 4: t4 = p3_defer(t1, t3) [1 MiB], read ONCE at step 6 -> deferred to step 6!
        //    - step 5: t5 = p4_peak(t3) [2 MiB], read at step 6 (anchor for step 4->6)
        //    - step 6: t6 = p5_out(t4, t5)
        let specs2 = [
            (2 << 20, true),
            (1 << 20, true),
            (4096, true),
            (2 << 20, true),
            (1 << 20, true),
            (2 << 20, true),
            (4096, false),
        ];
        let (mut t2, mut m2): (Vec<_>, Vec<_>) = specs2.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let mut s2 = vec![
            Step {
                action: Action::Zero,
                reads: Vec::new(),
                writes: vec![0],
                definitions: Vec::new(),
                assembling: Vec::new(),
                recomputed: false,
            },
            launch_step("p0", vec![0], vec![1]),
            launch_step("p1", vec![1], vec![2]),
            launch_step("p2", vec![2], vec![3]),
            launch_step("p3_defer", vec![1, 3], vec![4]),
            launch_step("p4_peak", vec![3], vec![5]),
            launch_step("p5_out", vec![4, 5], vec![6]),
        ];
        let mut rel2 = Releases::new(&s2, &t2, &m2, &speeds).expect("build releases 2");
        let p3_cut = rel2.cuts.iter().find(|c| c.producer == 4).expect("p3_defer cut");
        assert_eq!(p3_cut.chain, vec![4], "p3_defer must not expand through larger unrepeatable t_seed");
        for cut in &mut rel2.cuts {
            cut.proposal = Some(0);
        }
        rel2.install(&mut s2, &mut t2, &mut m2, 0);
        let p3_moved = s2
            .iter()
            .find(|s| matches!(&s.action, Action::Launch(k) if k.name == "p3_defer"))
            .expect("p3_defer moved");
        assert_ne!(p3_moved.reads[0], 1, "deferred p3 must rebind read of replayed t1 to fresh replay slot");
        assert_no_use_before_def(&s2, &t2, &[]);

        // 2b. View anchor of a replayed root: when `p1`'s output `t2` is replayed at step 4 (for
        //     consumers 4 and 5) and deferred `p0` at step 5 uses a `within` view `t2_view` of
        //     `t2` as its anchor, `install()` must mint one rebound view on the replayed root and
        //     share it between the inserted `Barrier` and `p5` so old `t2` dies at step 2.
        let specs_v = [
            (4096, false),
            (1 << 20, true),
            (1 << 20, true),
            (2 << 20, true),
            (64 << 10, true),
            (4096, false),
            (4096, false),
        ];
        let (mut tv, mut mv): (Vec<_>, Vec<_>) = specs_v.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let (mut t2_view, t2_view_mem) = make_tensor(512 << 10, false);
        t2_view.within = Some((2, 0));
        tv.push(t2_view); // tensor 7 = view of root 2
        mv.push(t2_view_mem);
        let mut sv = vec![
            launch_step("p0", vec![0], vec![1]),
            launch_step("p1", vec![0], vec![2]),
            launch_step("p2", vec![2], vec![3]),
            launch_step("p3", vec![3], vec![4]),
            launch_step("p4", vec![2, 4], vec![5]),
            launch_step("p5", vec![1, 7], vec![6]),
        ];
        let mut relv = Releases::new(&sv, &tv, &mv, &speeds).expect("build releases view anchor");
        assert_eq!(relv.cuts.len(), 2, "expected deferred p0 and replayed p1");
        assert_eq!(relv.cuts[0].anchor, 7, "p0 must select within-view tensor 7 as its anchor");
        let before_v = evaluate_peak(&relv.problem, &vec![false; relv.cuts.len()]).expect("before view-anchor peak");
        assert_eq!(before_v.peak_bytes, (4 << 20) + (64 << 10));
        assert!(relv.advance((1 << 20) + (64 << 10), 0).expect("advance view-anchor cuts"));
        assert!(
            relv.cuts.iter().all(|c| c.proposal == Some(0)),
            "advance must select both deferred p0 and replayed p1 without falsely pinning anchor t2"
        );
        relv.install(&mut sv, &mut tv, &mut mv, 0);
        assert_no_use_before_def(&sv, &tv, &[0]);
        let p2_pos = sv.iter().position(|s| matches!(&s.action, Action::Launch(k) if k.name == "p2")).unwrap();
        let p0_pos = sv.iter().position(|s| matches!(&s.action, Action::Launch(k) if k.name == "p0")).unwrap();
        let p5_pos = sv.iter().position(|s| matches!(&s.action, Action::Launch(k) if k.name == "p5")).unwrap();
        let bar_anchor = sv[p0_pos - 1].reads[1];
        let p5_view = sv[p5_pos].reads[1];
        assert_eq!(bar_anchor, p5_view, "Barrier and p5 must share one rebound view ID");
        assert_ne!(bar_anchor, 7, "view anchor must be rebound off old view 7");
        let (replayed_root, off) = tv[bar_anchor].within.expect("rebound anchor stays a view");
        assert_ne!(replayed_root, 2, "rebound view must point to the replayed root, not old root 2");
        assert_eq!(off, 0);
        assert!(
            sv[p2_pos + 1..].iter().all(|s| !s.reads.contains(&2) && !s.reads.contains(&7)),
            "old root 2 and old view 7 must have zero post-p2 uses so old storage dies before peak"
        );
        let after_v_rel = Releases::new(&sv, &tv, &mv, &speeds).expect("after view-anchor releases");
        let after_v = evaluate_peak(&after_v_rel.problem, &vec![false; after_v_rel.cuts.len()]).expect("after view-anchor peak");
        assert_eq!(
            after_v.peak_bytes,
            3 << 20,
            "selecting both cuts must reduce realized live peak from 4 MiB + 64 KiB to 3 MiB"
        );

        // 3. Exact brute-force oracle verification of `cover()` at `at = 10` across shared inputs,
        //    independent units, and over-budget clamping (including duplicate `required_when_dropped`).
        let problem = RematProblem {
            spans: vec![
                // Shared non-live inputs (0, 1) extended when units drop.
                LiveSpan { storage_group: 0, start: 1, end: 5, bytes: 4096, remat_unit: None, forward_end: 5, recompute_start: 5, stack_group: None, is_stack_fill: false },
                LiveSpan { storage_group: 1, start: 1, end: 5, bytes: 8192, remat_unit: None, forward_end: 5, recompute_start: 5, stack_group: None, is_stack_fill: false },
                // 6 rematerializable live activations at `at = 10` (mixing independent & shared-input units).
                LiveSpan { storage_group: 10, start: 1, end: 20, bytes: 12288, remat_unit: Some(0), forward_end: 4, recompute_start: 16, stack_group: None, is_stack_fill: false },
                LiveSpan { storage_group: 11, start: 1, end: 20, bytes: 16384, remat_unit: Some(1), forward_end: 4, recompute_start: 16, stack_group: None, is_stack_fill: false },
                LiveSpan { storage_group: 12, start: 1, end: 20, bytes: 20480, remat_unit: Some(2), forward_end: 4, recompute_start: 16, stack_group: None, is_stack_fill: false },
                LiveSpan { storage_group: 13, start: 1, end: 20, bytes: 24576, remat_unit: Some(3), forward_end: 4, recompute_start: 16, stack_group: None, is_stack_fill: false },
                LiveSpan { storage_group: 14, start: 1, end: 20, bytes: 16384, remat_unit: Some(4), forward_end: 4, recompute_start: 16, stack_group: None, is_stack_fill: false },
                LiveSpan { storage_group: 15, start: 1, end: 20, bytes: 12288, remat_unit: Some(5), forward_end: 4, recompute_start: 16, stack_group: None, is_stack_fill: false },
            ],
            units: vec![
                // Units 0 and 1 share input 0 (unit 0 also repeats input 0 to verify dedup).
                RematUnit { recompute_cost: 2.5, recompute_scratch: None, required_when_dropped: vec![(0, 1, 17, 4096), (0, 1, 17, 4096)] },
                RematUnit { recompute_cost: 3.0, recompute_scratch: None, required_when_dropped: vec![(0, 1, 17, 4096)] },
                // Unit 2 is independent (no shared inputs).
                RematUnit { recompute_cost: 7.0, recompute_scratch: None, required_when_dropped: vec![] },
                // Units 3 and 4 share input 1; unit 4 also requires unit 0's live output 10!
                RematUnit { recompute_cost: 5.5, recompute_scratch: None, required_when_dropped: vec![(1, 1, 17, 8192)] },
                RematUnit { recompute_cost: 1.0, recompute_scratch: None, required_when_dropped: vec![(1, 1, 17, 8192), (10, 1, 17, 12288)] },
                // Unit 5 is zero-cost independent (deferred).
                RematUnit { recompute_cost: 0.0, recompute_scratch: None, required_when_dropped: vec![] },
            ],
            dependencies: Vec::new(),
            memory_budget_bytes: 0,
        };
        let live_at_10 = |dropped: &[bool]| -> (u64, f64) {
            let mut active: HashMap<u32, u64> = HashMap::new();
            for span in &problem.spans {
                if span.start <= 10 && 10 < span.end {
                    let omitted = span.remat_unit.is_some_and(|u| {
                        dropped[u as usize] && span.forward_end <= 10 && 10 < span.recompute_start
                    });
                    if !omitted {
                        active
                            .entry(span.storage_group)
                            .and_modify(|b| *b = (*b).max(span.bytes))
                            .or_insert(span.bytes);
                    }
                }
            }
            let mut cost = 0.0;
            for (unit, &drop_it) in problem.units.iter().zip(dropped) {
                if drop_it {
                    cost += unit.recompute_cost;
                    for &(g, s, e, b) in &unit.required_when_dropped {
                        if s <= 10 && 10 < e {
                            active.entry(g).and_modify(|cur| *cur = (*cur).max(b)).or_insert(b);
                        }
                    }
                }
            }
            (active.values().sum(), cost)
        };
        let (base_at_10, _) = live_at_10(&[false; 6]);
        assert_eq!(base_at_10, 102_400);
        for short in [4096u64, 16384, 32768, 49152, 65536, 90112] {
            let picked = cover(&problem, &[false; 6], 10, short);
            let mut chosen = [false; 6];
            for &u in &picked { chosen[u] = true; }
            let (got_live, got_cost) = live_at_10(&chosen);
            let got_saved = base_at_10.saturating_sub(got_live);
            assert!(got_saved > 0, "short={short}: must achieve positive savings at at=10");
            // Independent exhaustive 2^6 slot-liveness oracle at `at = 10`.
            let mut best_fit: Option<(f64, u64)> = None;
            let mut best_max: Option<(u64, f64)> = None;
            for mask in 0usize..(1 << 6) {
                let mut d = [false; 6];
                for (u, slot) in d.iter_mut().enumerate() { *slot = (mask >> u) & 1 != 0; }
                let (live, cost) = live_at_10(&d);
                let saved = base_at_10.saturating_sub(live);
                if saved >= short && best_fit.is_none_or(|(c, _)| cost < c) {
                    best_fit = Some((cost, saved));
                }
                if best_max.is_none_or(|(s, c)| saved > s || (saved == s && cost < c)) {
                    best_max = Some((saved, cost));
                }
            }
            if let Some((opt_cost, _)) = best_fit {
                assert!(got_saved >= short, "short={short}: saved {got_saved} < {short}");
                assert!(
                    (got_cost - opt_cost).abs() <= 1e-12,
                    "short={short}: got cost {got_cost} want optimal {opt_cost}"
                );
            } else {
                let (max_saved, opt_cost) = best_max.unwrap();
                assert_eq!(got_saved, max_saved, "short={short}: infeasible must hit max saving");
                assert!((got_cost - opt_cost).abs() <= 1e-12);
            }
        }

        // 4. Multi-step chained replay through dead-in-gap intermediates back to an already-live
        //    checkpoint: `t0 (ext) -> p1 (t1, 1 MiB) -> p2 (t2, 1 MiB) -> p3 (t3, 1 MiB)` where
        //    `t3` is read at `fwd_use` (step 3) and `bwd_use` (step 6) across a 4 MiB peak at
        //    steps 4..5. Single-step remat of `p3` extends `t2` (+1 MiB, 0 net savings); chained
        //    remat replays `[p1, p2, p3]` from `t0` and cuts realized peak by 1 MiB.
        let specs_c = [
            (4096, false),
            (1 << 20, true),
            (1 << 20, true),
            (1 << 20, true),
            (64 << 10, true),
            (4 << 20, true),
            (64 << 10, true),
            (4096, false),
        ];
        let (mut tc, mut mc): (Vec<_>, Vec<_>) = specs_c.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let mut sc = vec![
            launch_step("c_p1", vec![0], vec![1]),
            launch_step("c_p2", vec![1], vec![2]),
            launch_step("c_p3", vec![2], vec![3]),
            launch_step("c_fwd", vec![3], vec![4]),
            launch_step("c_peak_big", vec![4], vec![5]),
            launch_step("c_peak_anchor", vec![5], vec![6]),
            launch_step("c_bwd", vec![3, 6], vec![7]),
        ];
        let mut relc = Releases::new(&sc, &tc, &mc, &speeds).expect("chained replay releases");
        let p3_c = relc.cuts.iter().find(|c| c.producer == 2).expect("p3 cut");
        assert_eq!(p3_c.chain, vec![0, 1, 2], "p3 must expand backward through p2 and p1 to external t0");
        assert!(p3_c.moved.is_empty(), "non-deferred chain replays all three steps");
        let before_c = evaluate_peak(&relc.problem, &vec![false; relc.cuts.len()]).expect("before chained peak");
        assert_eq!(before_c.peak_bytes, (5 << 20) + (64 << 10));
        assert!(relc.advance(1 << 20, 0).expect("advance chained replay"));
        relc.install(&mut sc, &mut tc, &mut mc, 0);
        assert_no_use_before_def(&sc, &tc, &[0]);
        assert_eq!(
            sc.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "c_p1")).count(),
            2,
            "c_p1 must stay for original c_p2 and also replay at c_bwd"
        );
        assert_eq!(
            sc.iter().filter(|s| s.recomputed).count(),
            3,
            "all three replayed chain steps must carry recomputed=true"
        );
        let after_relc = Releases::new(&sc, &tc, &mc, &speeds).expect("after chained releases");
        let after_c = evaluate_peak(&after_relc.problem, &vec![false; after_relc.cuts.len()]).expect("after chained peak");
        assert_eq!(
            after_c.peak_bytes,
            (4 << 20) + (64 << 10),
            "chained replay must cut realized peak from 5 MiB + 64 KiB to 4 MiB + 64 KiB"
        );

        // 5. Zero-cost multi-step deferral: `t0 (ext) -> d_p1 (t1, 1 MiB, sole reader d_p2) ->
        //    d_p2 (t2, 1 MiB, sole reader d_consume)` moves BOTH `d_p1` and `d_p2` to `d_consume`
        //    with `recompute_cost == 0.0`, zero duplicate launches, and `-1 MiB` realized peak.
        let specs_d = [
            (4096, false),
            (1 << 20, true),
            (1 << 20, true),
            (4 << 20, true),
            (64 << 10, true),
            (4096, false),
        ];
        let (mut td, mut md): (Vec<_>, Vec<_>) = specs_d.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let mut sd = vec![
            launch_step("d_p1", vec![0], vec![1]),
            launch_step("d_p2", vec![1], vec![2]),
            launch_step("d_peak_big", vec![0], vec![3]),
            launch_step("d_peak_anchor", vec![3], vec![4]),
            launch_step("d_consume", vec![2, 4], vec![5]),
        ];
        let mut reld = Releases::new(&sd, &td, &md, &speeds).expect("chained defer releases");
        let d_cut_idx = reld.cuts.iter().position(|c| c.producer == 1).expect("d_p2 cut");
        assert_eq!(reld.cuts[d_cut_idx].chain, vec![0, 1]);
        assert_eq!(reld.cuts[d_cut_idx].moved, HashSet::from([0, 1]));
        assert_eq!(reld.problem.units[d_cut_idx].recompute_cost, 0.0);
        let orig_td_len = td.len();
        assert!(reld.advance(1 << 20, 0).expect("advance chained defer"));
        reld.install(&mut sd, &mut td, &mut md, 0);
        assert_no_use_before_def(&sd, &td, &[0]);
        assert_eq!(td.len(), orig_td_len, "deferred chain reuses original tensor IDs");
        assert!(sd.iter().all(|s| !s.recomputed), "deferred chain sets recomputed=false");
        assert_eq!(
            sd.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == "d_p1")).count(),
            1,
            "d_p1 must be moved once, not duplicated"
        );
        let after_reld = Releases::new(&sd, &td, &md, &speeds).expect("after chained defer releases");
        let after_d = evaluate_peak(&after_reld.problem, &vec![false; after_reld.cuts.len()]).expect("after chained defer peak");
        assert_eq!(after_d.peak_bytes, (4 << 20) + (64 << 10));

        // 6. Peak-aware gap selection: `t1` (2 MiB) is read at steps 1, 4, and 8. Gap (1, 4) spans
        //    the 6 MiB peak at steps 2..3 (width 2), while gap (4, 8) spans only 64 KiB (width 3).
        //    `Releases::of` must pick gap (1, 4) over the wider low-memory gap (4, 8) and cut 2 MiB.
        let specs_g = [
            (4096, false),
            (2 << 20, true), // t1: multi-reader activation
            (64 << 10, true),
            (6 << 20, true), // t3: peak tensor inside shorter gap (1, 4)
            (64 << 10, true),
            (64 << 10, true),
            (64 << 10, true),
            (64 << 10, true),
            (64 << 10, true),
            (4096, false),
        ];
        let (mut tg, mut mg): (Vec<_>, Vec<_>) = specs_g.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let mut sg = vec![
            launch_step("g_prod", vec![0], vec![1]),
            launch_step("g_use1", vec![1], vec![2]),
            launch_step("g_peak_hi", vec![2], vec![3]),
            launch_step("g_peak_anc", vec![3], vec![4]),
            launch_step("g_use2", vec![1, 4], vec![5]),
            launch_step("g_low1", vec![5], vec![6]),
            launch_step("g_low2", vec![6], vec![7]),
            launch_step("g_low3", vec![7], vec![8]),
            launch_step("g_use3", vec![1, 8], vec![9]),
        ];
        let mut relg = Releases::new(&sg, &tg, &mg, &speeds).expect("peak-aware gap releases");
        let g_cut = relg.cuts.iter().find(|c| c.producer == 0).expect("g_prod cut");
        assert_eq!(g_cut.resume, 4, "must select gap (1, 4) covering 6 MiB peak instead of wider low-memory gap (4, 8)");
        let before_g = evaluate_peak(&relg.problem, &vec![false; relg.cuts.len()]).expect("before gap peak");
        assert_eq!(before_g.peak_bytes, (8 << 20) + (64 << 10));
        assert!(relg.advance(2 << 20, 0).expect("advance peak-aware gap"));
        relg.install(&mut sg, &mut tg, &mut mg, 0);
        assert_no_use_before_def(&sg, &tg, &[0]);
        let after_relg = Releases::new(&sg, &tg, &mg, &speeds).expect("after peak-aware gap releases");
        let after_g = evaluate_peak(&after_relg.problem, &vec![false; after_relg.cuts.len()]).expect("after gap peak");
        assert_eq!(after_g.peak_bytes, (6 << 20) + (64 << 10));
    }
}
