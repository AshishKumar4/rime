//! Split the lifetime of a saved activation by replaying its producer.
//! Scheduling uses storage roots, so a read through a view or a nested
//! loop is a use of the same bytes. A replay is a whole launch: even
//! unused sibling results and scratch have to fit at its new location.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rime_algebra::remat::{LiveSpan, RematProblem, RematUnit, evaluate_peak};
use rime_graph::{ALIGN, Memory};

use super::{Insertions, Uses, replay, seconds, splice};
use crate::compile::{Action, Step, Tensor, Until};
use crate::partition::Speeds;
use crate::Error;

struct Cut {
    producer: usize,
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
        for (&id, writes) in &uses.writers {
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

        let mut units = Vec::new();
        let mut cuts = Vec::new();
        for (producer, step) in steps.iter().enumerate() {
            // Captured communication, reads from a host channel, writes
            // through aliases and in-place updates are not pure producers.
            if !matches!(step.action, Action::Launch(_) | Action::Copy)
                || !super::repeatable(&step.action)
                || step.reads.is_empty() || step.writes.is_empty()
                || step.writes.iter().any(|&id| !by_root.contains_key(&id)
                    || uses.wrote(id) != [producer] || uses.read(id).contains(&producer))
            {
                continue;
            }
            let readers: BTreeSet<_> = step.writes.iter().flat_map(|&id| uses.read(id)).copied().collect();
            let readers: Vec<_> = readers.into_iter().collect();
            let inputs: BTreeSet<_> = step.reads.iter().map(|&id| root(id)).collect();
            // A later write invalidates the version that produced this
            // activation, even if the write is through a nested view.
            let invalidated = inputs.iter().flat_map(|&id| uses.wrote(id)).copied().filter(|&i| i > producer).min();
            let gaps = readers.windows(2).filter_map(|pair| {
                let (left, right) = (pair[0], pair[1]);
                if right <= left + 1 || invalidated.is_some_and(|i| i < right) { return None; }
                // Gate the re-execution on the consumer's newest input
                // from inside the gap. This adds no data copy and imposes
                // no wait on the work in the gap.
                let (birth, anchor) = steps[right].reads.iter().filter_map(|&id| {
                    let last = uses.wrote(id).iter().rev().find(|&&i| i < right)?;
                    (*last > left && tensors[id].shape.bytes() > 0).then_some((*last, id))
                }).max()?;
                Some((birth - left, left, right, anchor))
            });
            let Some((_, _, resume, anchor)) = gaps.max() else { continue };
            let replay_at = at(resume)? - 1;
            let unit = position(units.len())?;
            let mut scratch = 0;
            for &output in &step.writes {
                let span = &mut spans[by_root[&output]];
                if span.end > replay_at {
                    // A sibling may have had an earlier last use, or
                    // none before the gap except its initial write.
                    let last = uses.read(output).iter().rev().copied().find(|&i| i < resume).unwrap_or(producer);
                    span.forward_end = at(last + 1)? - 1;
                    span.recompute_start = replay_at;
                    span.remat_unit = Some(unit);
                } else {
                    scratch += span.bytes;
                }
            }
            let required_when_dropped = inputs.into_iter().chain([root(anchor)]).filter_map(|id| {
                let span = &spans[*by_root.get(&id)?];
                // A dependency which is itself recomputed must keep the
                // original version for this replay as well.
                Some((span.storage_group, span.start, replay_at + 1, span.bytes))
            }).collect();
            units.push(RematUnit {
                recompute_cost: seconds(step, tensors, speeds),
                recompute_scratch: (scratch > 0).then_some((replay_at, replay_at + 1, scratch)),
                required_when_dropped,
            });
            cuts.push(Cut { producer, resume, anchor, readers, proposal: None });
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
        let mut more = Insertions::new();
        for cut in self.cuts.iter().filter(|cut| cut.proposal.is_some_and(|p| p >= since)) {
            let step = &steps[cut.producer];
            let before = &mut more.entry(cut.resume).or_default().0;
            let mut joined = step.reads.clone();
            joined.push(cut.anchor);
            before.push(Step {
                action: Action::Barrier,
                reads: joined.clone(),
                writes: joined,
                definitions: Vec::new(),
                assembling: Vec::new(),
                recomputed: false,
            });
            let mut names = HashMap::new();
            before.push(replay(step, &mut names, tensors, memory));
            for user in cut.readers.iter().copied().filter(|&nth| nth >= cut.resume) {
                more.entry(user).or_default().1.extend(names.iter().map(|(&a, &b)| (a, b)));
            }
        }
        if !more.is_empty() { splice(steps, more, tensors, memory); }
        first..tensors.len()
    }
}

/// A pending slot is either freed (false) or required by a replay
/// (true). Multiple readers of a saved input pay only once to extend it.
/// A slot leaves the key as soon as its last decision has been processed.
type Pending = BTreeMap<u32, bool>;
type Choices = BTreeMap<i128, (f64, Vec<usize>)>;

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
    let mut last = HashMap::new();
    for (&unit, affected) in &mut changes {
        for &(id, start, end, _) in &problem.units[unit].required_when_dropped {
            if start <= at && at < end && !extended.contains(&id) && (!live.contains(&id) || released.contains(&id)) {
                affected.push((id, true));
            }
        }
        for &(id, _) in affected.iter() { last.insert(id, unit); }
    }

    let mut frontier = BTreeMap::from([(Pending::new(), Choices::from([(0, (0.0, Vec::new()))]))]);
    for (unit, affected) in changes {
        let mut next = BTreeMap::<Pending, Choices>::new();
        for (prior, costs) in frontier {
            for take in [false, true] {
                let mut state = prior.clone();
                let mut change = 0;
                for &(id, keep) in &affected {
                    if take { *state.entry(id).or_default() |= keep; }
                    if last[&id] == unit && let Some(kept) = state.remove(&id) {
                        change += (i128::from(live.contains(&id)) - i128::from(kept)) * bytes[&id];
                    }
                }
                let choices = next.entry(state).or_default();
                for (&saved, (prior_cost, prior_set)) in &costs {
                    let cost = prior_cost + if take { problem.units[unit].recompute_cost } else { 0.0 };
                    let total = saved + change;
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
