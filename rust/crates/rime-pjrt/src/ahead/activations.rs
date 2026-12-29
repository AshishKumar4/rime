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

struct ChainVariant {
    /// Ordered step indices executed at `resume` (ancestors followed by `producer`).
    chain: Vec<usize>,
    /// Subset of `chain` moved from their original positions (zero recompute cost).
    moved: HashSet<usize>,
    /// Exact per-step live bytes of internal (non-kept) chain buffers at `k in 0..chain.len()`.
    internal_live: Vec<u64>,
    /// Workspace boundary inputs `(storage_group, last_use_k_in_chain, bytes)`.
    boundary_uses: Vec<(u32, usize, u64)>,
    /// Exact `RematUnit` for this chain alternative (per-step ticks & boundary deaths).
    unit: RematUnit,
    /// Non-kept workspace spans of steps in `moved` removed when this variant commits.
    moved_spans: Vec<usize>,
    /// Earlier cuts whose producers are inside `moved` (subsumed when this variant commits).
    subsumed_cuts: Vec<usize>,
}

struct Cut {
    producer: usize,
    /// True when `producer` itself is moved to `resume` (absent at its original birth once cut).
    defer: bool,
    /// Pareto chain alternatives in ascending length order (`variants[0]` is `[producer]`).
    variants: Vec<ChainVariant>,
    /// Active variant currently reflected in `problem.units[cut_idx]`.
    active_variant: usize,
    resume: usize,
    replay_start: u32,
    replay_finish: u32,
    kept_spans: Vec<usize>,
    kept_groups: Vec<(u32, u64)>,
    anchor: usize,
    readers: Vec<usize>,
    /// Proposal in which this cut first contributes to a live peak.
    proposal: Option<usize>,
}

impl Cut {
    fn active(&self) -> &ChainVariant {
        &self.variants[self.active_variant]
    }
}

pub(crate) struct Releases {
    base_spans: Vec<LiveSpan>,
    problem: RematProblem,
    cuts: Vec<Cut>,
    children: Vec<(usize, Self)>,
}

fn position(index: usize) -> Result<u32, Error> {
    u32::try_from(index).map_err(|_| Error::exhausted("activation schedule exceeds the rematerializer's index range"))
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
        let mut ws_entries: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut by_root = HashMap::new();
        let mut writers: Vec<(usize, &Vec<usize>)> = uses.writers.iter().map(|(&id, w)| (id, w)).collect();
        writers.sort_unstable_by_key(|&(id, _)| id);
        for (id, writes) in writers {
            if owned.as_ref().is_some_and(|set| !set.contains(&id)) { continue; }
            let Memory::Workspace { bytes, .. } = memory[id] else { continue };
            if bytes == 0 { continue; }
            let last = writes.last().into_iter().chain(uses.read(id).last()).copied().max().unwrap();
            by_root.insert(id, ws_entries.len());
            ws_entries.push((id, writes[0], last, bytes.next_multiple_of(ALIGN)));
        }

        // Baseline live-byte curve over `[0, steps.len()]` so multi-reader producers pick the gap
        // spanning the highest live memory peak rather than raw step distance alone.
        let mut diff = vec![0i128; steps.len() + 1];
        for &(_, first, last, bytes) in &ws_entries {
            diff[first] += i128::from(bytes);
            diff[last + 1] -= i128::from(bytes);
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
            raw_chains: Vec<Vec<usize>>,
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
            let find_gap = |left: usize, right: usize, defer: bool| -> Option<Gap> {
                if right <= left + 1 || invalidated.is_some_and(|i| i < right) { return None; }
                // Gate the moved/replayed execution on the consumer's newest input from inside
                // the gap. Zero-read launches require a compute-step anchor so device placement's
                // serial compute token strictly orders them after the anchor's producer.
                let (birth, anchor_is_compute, anchor) = steps[right].reads.iter().filter_map(|&id| {
                    let last = *uses.wrote(id).iter().rev().find(|&&i| i < right)?;
                    let comp = is_compute_anchor(last);
                    let compute_ok = !zero_reads || comp;
                    (last > left && compute_ok && tensors[id].shape.bytes() > 0).then_some((last, comp, id))
                }).max()?;
                // A deferred producer is absent at its original birth `left` as well.
                let peak_start = if defer { left } else { left + 1 };
                let peak = baseline_live[peak_start..right].iter().copied().max().unwrap_or(0);
                Some(Gap { peak, width: birth - left, defer, resume: right, anchor, anchor_is_compute })
            };
            let mut best_gap = find_gap(producer, readers[0], true);
            for pair in readers.windows(2) {
                if let Some(gap) = find_gap(pair[0], pair[1], false)
                    && best_gap.is_none_or(|cur| gap > cur)
                {
                    best_gap = Some(gap);
                }
            }
            let Some(gap) = best_gap else {
                continue;
            };
            let resume = gap.resume;
            let anchor_is_compute = gap.anchor_is_compute;

            // Expand backward through pure workspace ancestors whose outputs die before `resume`
            // whenever replacing an extended boundary input with its ancestor's unextended inputs
            // stays non-increasing and reaches a strictly smaller extended boundary (e.g. a live
            // checkpoint or external parameter). Retain every Pareto chain prefix.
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
                    && ws_entries[si].2 + 1 < resume
                {
                    trial_ext.insert(rid, ws_entries[si].3);
                }
            }
            let mut best_ext_bytes: u64 = trial_ext.values().copied().fold(0u64, u64::saturating_add);
            let mut raw_chains: Vec<Vec<usize>> = vec![vec![producer]];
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
                            .filter_map(|&inp| by_root.get(&inp).map(|&si| &ws_entries[si]))
                            .filter(|&&(_, _, last, _)| last + 1 < resume)
                            .map(|&(_, _, _, b)| b)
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
                        && ws_entries[si].2 + 1 < resume
                    {
                        trial_ext.insert(inp, ws_entries[si].3);
                    }
                }
                let ext_bytes: u64 = trial_ext.values().copied().fold(0u64, u64::saturating_add);
                if ext_bytes < best_ext_bytes {
                    best_ext_bytes = ext_bytes;
                    raw_chains.push(trial.iter().copied().collect());
                }
            }
            candidates.push(Candidate { producer, gap, readers, raw_chains });
        }

        // Assign each step a logical tick, reserving one tick per step of each cut's longest
        // variant before `resume` in descending `producer` order (matching `install()` Phase B).
        // Per-step replay ticks separate sequential replays and let boundary inputs die right
        // after their last chain consumer instead of overlapping later intermediates/outputs.
        let mut at_resume: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut cut_producer = Vec::with_capacity(candidates.len());
        let mut cut_by_producer: HashMap<usize, usize> = HashMap::new();
        let mut anchor_cuts: HashMap<usize, Vec<usize>> = HashMap::new();
        for (ci, cand) in candidates.iter().enumerate() {
            cut_producer.push(cand.producer);
            cut_by_producer.insert(cand.producer, ci);
            at_resume.entry(cand.gap.resume).or_default().push(ci);
            let anchor_root = root(cand.gap.anchor);
            if let Some(&writer) = uses.wrote(anchor_root).iter().rev().find(|&&i| i < cand.gap.resume) {
                anchor_cuts.entry(writer).or_default().push(ci);
            }
        }
        for group in at_resume.values_mut() {
            group.sort_by_key(|&ci| Reverse(candidates[ci].producer));
        }
        let mut step_time = Vec::with_capacity(steps.len());
        let mut cand_replay_window = vec![(0u32, 0u32); candidates.len()];
        let mut clock = 0u32;
        let next_tick = |clock: &mut u32| -> Result<u32, Error> {
            let t = *clock;
            *clock = t
                .checked_add(1)
                .ok_or_else(|| Error::exhausted("activation schedule exceeds the rematerializer's time range"))?;
            Ok(t)
        };
        for s in 0..steps.len() {
            if let Some(group) = at_resume.get(&s) {
                for &ci in group {
                    let max_len = candidates[ci].raw_chains.iter().map(Vec::len).max().unwrap_or(1);
                    let start = clock;
                    for _ in 0..max_len {
                        next_tick(&mut clock)?;
                    }
                    cand_replay_window[ci] = (start, clock);
                }
            }
            step_time.push(next_tick(&mut clock)?);
        }

        let mut spans = Vec::with_capacity(ws_entries.len());
        for (id, first, last, bytes) in ws_entries {
            let end = step_time[last] + 1;
            spans.push(LiveSpan {
                storage_group: position(id)?,
                start: step_time[first],
                end,
                bytes,
                remat_unit: None,
                forward_end: end,
                recompute_start: end,
                stack_group: None,
                is_stack_fill: false,
            });
        }

        let mut next_scratch_group = position(tensors.len())?;
        let mut units = Vec::new();
        let mut cuts = Vec::new();
        for (cand_idx, cand) in candidates.into_iter().enumerate() {
            let Candidate {
                producer,
                gap: Gap { defer, resume, anchor, .. },
                readers,
                raw_chains,
            } = cand;
            let (replay_start, replay_end) = cand_replay_window[cand_idx];
            let replay_finish = replay_end - 1;
            let scratch_group = next_scratch_group;
            next_scratch_group = next_scratch_group
                .checked_add(1)
                .ok_or_else(|| Error::exhausted("activation schedule exceeds the rematerializer's index range"))?;

            let unit = position(units.len())?;
            let mut kept_producer_writes: HashSet<usize> = HashSet::new();
            let mut kept_spans = Vec::new();
            let mut kept_groups = Vec::new();
            for &output in &steps[producer].writes {
                if tensors[output].shape.bytes() == 0 {
                    continue;
                }
                let si = by_root[&output];
                let span = &mut spans[si];
                if span.end > replay_finish {
                    // A sibling may have had an earlier last use, or
                    // none before the gap except its initial write.
                    let last = uses.read(output).iter().rev().copied().find(|&i| i < resume).unwrap_or(producer);
                    span.forward_end = step_time[last] + 1;
                    span.recompute_start = replay_finish;
                    span.remat_unit = Some(unit);
                    kept_producer_writes.insert(output);
                    kept_spans.push(si);
                    kept_groups.push((span.storage_group, span.bytes));
                }
            }

            let build_variant = |chain: Vec<usize>| -> ChainVariant {
                let mut moved = HashSet::new();
                if defer {
                    moved.insert(producer);
                    for &anc in chain.iter().rev().skip(1) {
                        let all_readers_moved = steps[anc]
                            .writes
                            .iter()
                            .flat_map(|&w| uses.read(w))
                            .all(|r| moved.contains(r));
                        if all_readers_moved {
                            moved.insert(anc);
                        }
                    }
                    // Prune `moved` to a fixed point so no moved ancestor vacates an unsubsumed
                    // cut's `resume` or `anchor` producer while keeping reader closure intact.
                    let mut pruned = true;
                    while pruned {
                        pruned = false;
                        for &anc in chain.iter().rev().skip(1) {
                            if !moved.contains(&anc) {
                                continue;
                            }
                            let breaks_resume = at_resume.get(&anc).is_some_and(|cs| {
                                cs.iter().any(|&ci| !moved.contains(&cut_producer[ci]))
                            });
                            let breaks_anchor = anchor_cuts.get(&anc).is_some_and(|cs| {
                                cs.iter().any(|&ci| !moved.contains(&cut_producer[ci]))
                            });
                            let missing_reader = steps[anc]
                                .writes
                                .iter()
                                .flat_map(|&w| uses.read(w))
                                .any(|r| !moved.contains(r));
                            if breaks_resume || breaks_anchor || missing_reader {
                                moved.remove(&anc);
                                pruned = true;
                            }
                        }
                    }
                }

                // Exact per-step live bytes of internal (non-kept) chain buffers and exact
                // (first_step, last_k) usage intervals of every boundary input inside `chain`.
                let mut birth_of: HashMap<usize, (usize, u64, usize)> = HashMap::new();
                for (k, &s) in chain.iter().enumerate() {
                    for &w in &steps[s].writes {
                        if tensors[w].shape.bytes() == 0 {
                            continue;
                        }
                        let bytes = spans[by_root[&w]].bytes;
                        let init_last = if s == producer && kept_producer_writes.contains(&w) {
                            usize::MAX
                        } else {
                            k
                        };
                        birth_of.entry(w).or_insert((k, bytes, init_last));
                    }
                }
                let mut boundary_raw: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
                for (k, &s) in chain.iter().enumerate() {
                    for &r in &steps[s].reads {
                        let rid = root(r);
                        if let Some((_, _, last_use)) = birth_of.get_mut(&rid) {
                            if *last_use != usize::MAX {
                                *last_use = (*last_use).max(k);
                            }
                        } else {
                            boundary_raw
                                .entry(rid)
                                .and_modify(|(first_s, last_k)| {
                                    *first_s = (*first_s).min(s);
                                    *last_k = (*last_k).max(k);
                                })
                                .or_insert((s, k));
                        }
                    }
                }
                let mut born_at: Vec<u64> = vec![0; chain.len()];
                let mut died_at: Vec<u64> = vec![0; chain.len()];
                for &(birth, bytes, last_use) in birth_of.values() {
                    if last_use == usize::MAX {
                        continue;
                    }
                    born_at[birth] = born_at[birth].saturating_add(bytes);
                    died_at[last_use] = died_at[last_use].saturating_add(bytes);
                }
                let mut internal_live = Vec::with_capacity(chain.len());
                let mut cur_internal = 0u64;
                for (&born, &died) in born_at.iter().zip(&died_at) {
                    cur_internal = cur_internal.saturating_add(born);
                    internal_live.push(cur_internal);
                    cur_internal = cur_internal.saturating_sub(died);
                }

                let start_tick = replay_end - chain.len() as u32;
                let mut boundary_uses = Vec::new();
                let mut required_when_dropped = Vec::new();
                for (rid, (first_s, last_k)) in boundary_raw {
                    let Some(&si) = by_root.get(&rid) else { continue };
                    let span = &spans[si];
                    // Extend from the first chain step using this input through its last replay
                    // step so deferred producers are never pulled back to their old birth and
                    // boundary inputs die right after their last consumer in the chain.
                    required_when_dropped.push((
                        span.storage_group,
                        step_time[first_s],
                        start_tick + last_k as u32 + 1,
                        span.bytes,
                    ));
                    boundary_uses.push((span.storage_group, last_k, span.bytes));
                }
                for (k, &bytes) in internal_live.iter().enumerate() {
                    if bytes > 0 {
                        let t_k = start_tick + k as u32;
                        required_when_dropped.push((scratch_group, t_k, t_k + 1, bytes));
                    }
                }

                let recompute_cost: f64 = chain
                    .iter()
                    .filter(|s| !moved.contains(s))
                    .map(|&s| seconds(&steps[s], tensors, speeds))
                    .sum();
                let mut moved_spans = Vec::new();
                let mut seen_moved_spans = HashSet::new();
                for &s in &chain {
                    if !moved.contains(&s) {
                        continue;
                    }
                    for &w in &steps[s].writes {
                        if tensors[w].shape.bytes() == 0
                            || (s == producer && kept_producer_writes.contains(&w))
                        {
                            continue;
                        }
                        let si = by_root[&w];
                        if seen_moved_spans.insert(si) {
                            moved_spans.push(si);
                        }
                    }
                }
                let subsumed_cuts: Vec<usize> = chain
                    .iter()
                    .filter(|&&s| s != producer && moved.contains(&s))
                    .filter_map(|&s| cut_by_producer.get(&s).copied())
                    .collect();
                ChainVariant {
                    chain,
                    moved,
                    internal_live,
                    boundary_uses,
                    unit: RematUnit {
                        recompute_cost,
                        recompute_scratch: None,
                        required_when_dropped,
                    },
                    moved_spans,
                    subsumed_cuts,
                }
            };

            let variants: Vec<ChainVariant> = raw_chains.into_iter().map(build_variant).collect();
            units.push(variants[0].unit.clone());
            cuts.push(Cut {
                producer,
                defer,
                variants,
                active_variant: 0,
                resume,
                replay_start,
                replay_finish,
                kept_spans,
                kept_groups,
                anchor,
                readers,
                proposal: None,
            });
        }
        let base_spans = spans.clone();
        let problem = RematProblem { spans, units, dependencies: Vec::new(), memory_budget_bytes: 0 };
        let mut children = Vec::new();
        for (nth, step) in steps.iter().enumerate() {
            if let Action::Loop { own, steps, until, .. } = &step.action && !matches!(until, Until::Count(0)) {
                let child = Self::of(steps, Some(own), tensors, memory, speeds)?;
                if !child.cuts.is_empty() || !child.children.is_empty() { children.push((nth, child)); }
            }
        }
        Ok(Self { base_spans, problem, cuts, children })
    }

    /// At each live peak solve the covering knapsack over all eligible chain variants, retaining
    /// the least work for each distinct byte total and discarding variants whose replay-point
    /// scratch + extensions (or spans restored by subsumption) would peak at or above `peak_bytes`.
    pub(crate) fn advance(&mut self, short: u64, proposal: usize) -> Result<bool, Error> {
        let mut changed = false;
        if !self.cuts.is_empty() {
            let (rebuilt, mut dropped) =
                build_problem_for(&self.base_spans, &self.cuts, &active_since(&self.cuts, 0));
            self.problem = rebuilt;
            let mut peak = evaluate_peak(&self.problem, &dropped)
                .map_err(|why| Error::internal(format!("invalid activation schedule: {why}")))?;
            let target = peak.peak_bytes.saturating_sub(short);
            while peak.peak_bytes > target {
                let selected = self.select_cover_variants(
                    &dropped,
                    peak.peak_time,
                    peak.peak_bytes - target,
                    peak.peak_bytes,
                );
                if selected.is_empty() { break; }
                for (i, v_idx) in surviving_active(&self.cuts, &selected) {
                    self.cuts[i].active_variant = v_idx;
                    self.cuts[i].proposal = Some(proposal);
                }
                let (rebuilt, next_dropped) =
                    build_problem_for(&self.base_spans, &self.cuts, &active_since(&self.cuts, 0));
                self.problem = rebuilt;
                dropped = next_dropped;
                changed = true;
                peak = evaluate_peak(&self.problem, &dropped)
                    .map_err(|why| Error::internal(format!("invalid activation schedule: {why}")))?;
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
        let active: Vec<&Cut> = active_since(&self.cuts, since)
            .into_iter()
            .map(|(i, _)| &self.cuts[i])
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
            let variant = cut.active();
            by_resume.entry(cut.resume).or_default().push(cut);
            let mut local_names = HashMap::new();
            let mut chain_steps = Vec::with_capacity(variant.chain.len());
            for &orig_idx in &variant.chain {
                if variant.moved.contains(&orig_idx) {
                    removed.insert(orig_idx);
                    let mut moved_step = steps[orig_idx].clone();
                    rename(&mut moved_step, &mut local_names, tensors, memory);
                    chain_steps.push((orig_idx, moved_step));
                } else {
                    let again = replay(&steps[orig_idx], &mut local_names, tensors, memory);
                    chain_steps.push((orig_idx, again));
                }
            }
            if !variant.moved.contains(&cut.producer) {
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
/// Only slots touched by two or more candidate cuts enter `Pending`, and
/// each leaves the key as soon as its last decision has been processed.
type Pending = BTreeMap<u32, bool>;
type Choices = BTreeMap<i128, (f64, Vec<(usize, usize)>)>;
type Affected = Vec<(u32, bool)>;

struct VariantOption {
    variant: usize,
    cost: f64,
    replay_peak: u64,
    affected: Affected,
}

struct CutOptions {
    cut: usize,
    variants: Vec<VariantOption>,
}

struct PreparedChoice {
    choice: Option<(usize, f64)>,
    immediate_delta: i128,
    shared: Vec<(u32, bool)>,
}

struct CoverPlan {
    saved: u64,
    cost: f64,
    max_replay: u64,
    selected: Vec<(usize, usize)>,
}

struct BaseSlots {
    extended: HashSet<u32>,
    live: HashSet<u32>,
    bytes: HashMap<u32, i128>,
    released: HashSet<u32>,
    freed: BTreeMap<usize, Vec<u32>>,
}

fn base_slots_at(problem: &RematProblem, cuts: Option<&[Cut]>, dropped: &[bool], at: u32) -> BaseSlots {
    let extended: HashSet<u32> = problem
        .units
        .iter()
        .zip(dropped)
        .filter(|(_, selected)| **selected)
        .flat_map(|(unit, _)| &unit.required_when_dropped)
        .filter_map(|&(id, start, end, _)| (start <= at && at < end).then_some(id))
        .collect();
    let mut live = HashSet::new();
    let mut bytes = HashMap::new();
    let mut released = HashSet::new();
    let mut freed = BTreeMap::<usize, Vec<u32>>::new();
    for span in &problem.spans {
        if span.bytes == 0 {
            continue;
        }
        let id = span.storage_group;
        if extended.contains(&id) {
            continue;
        }
        bytes
            .entry(id)
            .and_modify(|cur: &mut i128| *cur = (*cur).max(i128::from(span.bytes)))
            .or_insert(i128::from(span.bytes));
        if span.start > at || at >= span.end {
            continue;
        }
        if let Some(i) = span.remat_unit {
            let cut_start = if cuts.is_some_and(|all| all[i as usize].defer) {
                span.start
            } else {
                span.forward_end
            };
            if cut_start <= at && at < span.recompute_start {
                if dropped[i as usize] {
                    continue;
                }
                freed.entry(i as usize).or_default().push(id);
                released.insert(id);
            }
        }
        live.insert(id);
    }
    BaseSlots { extended, live, bytes, released, freed }
}

fn push_required_affected(base: &mut BaseSlots, unit: &RematUnit, at: u32, affected: &mut Affected) {
    for &(id, start, end, bytes) in &unit.required_when_dropped {
        if start <= at
            && at < end
            && !base.extended.contains(&id)
            && (!base.live.contains(&id) || base.released.contains(&id))
        {
            base.bytes
                .entry(id)
                .and_modify(|cur| *cur = (*cur).max(i128::from(bytes)))
                .or_insert(i128::from(bytes));
            affected.push((id, true));
        }
    }
}

fn live_moved_group(base: &BaseSlots, span: &LiveSpan, at: u32) -> Option<u32> {
    (span.bytes > 0
        && span.start <= at
        && at < span.end
        && !base.extended.contains(&span.storage_group))
    .then_some(span.storage_group)
}

fn live_state_at(
    problem: &RematProblem,
    dropped: &[bool],
    at: u32,
    exclude_cut: Option<usize>,
) -> (HashMap<u32, u64>, u64) {
    let mut groups: HashMap<u32, u64> = HashMap::new();
    let mut scratch = 0u64;
    for span in &problem.spans {
        if span.bytes == 0 {
            continue;
        }
        if exclude_cut.is_some() && span.remat_unit.map(|u| u as usize) == exclude_cut {
            continue;
        }
        let active = if span.remat_unit.is_some_and(|u| dropped[u as usize]) {
            (span.start <= at && at < span.forward_end) || (span.recompute_start <= at && at < span.end)
        } else {
            span.start <= at && at < span.end
        };
        if active {
            groups
                .entry(span.storage_group)
                .and_modify(|b| *b = (*b).max(span.bytes))
                .or_insert(span.bytes);
        }
    }
    for (u, unit) in problem.units.iter().enumerate() {
        if !dropped[u] {
            continue;
        }
        if let Some((start, end, bytes)) = unit.recompute_scratch
            && start <= at
            && at < end
        {
            scratch = scratch.saturating_add(bytes);
        }
        for &(group, start, end, bytes) in &unit.required_when_dropped {
            if bytes > 0 && start <= at && at < end {
                groups
                    .entry(group)
                    .and_modify(|b| *b = (*b).max(bytes))
                    .or_insert(bytes);
            }
        }
    }
    (groups, scratch)
}

fn variant_replay_peak(
    groups: &HashMap<u32, u64>,
    base_total: u64,
    kept_groups: &[(u32, u64)],
    variant: &ChainVariant,
) -> u64 {
    let last_k = variant.chain.len() - 1;
    let mut peak = 0u64;
    let mut extra: HashMap<u32, u64> = HashMap::new();
    for (k, &internal) in variant.internal_live.iter().enumerate() {
        extra.clear();
        let mut total = base_total.saturating_add(internal);
        if k == last_k {
            for &(group, bytes) in kept_groups {
                extra.entry(group).and_modify(|b| *b = (*b).max(bytes)).or_insert(bytes);
            }
        }
        for &(group, last_use, bytes) in &variant.boundary_uses {
            if last_use >= k {
                extra.entry(group).and_modify(|b| *b = (*b).max(bytes)).or_insert(bytes);
            }
        }
        for (&group, &bytes) in &extra {
            let cur = groups.get(&group).copied().unwrap_or(0);
            if bytes > cur {
                total = total.saturating_add(bytes - cur);
            }
        }
        peak = peak.max(total);
    }
    peak
}

fn order_cover_units(cuts: Vec<CutOptions>, touches: &HashMap<u32, usize>) -> Vec<CutOptions> {
    let mut indep = Vec::new();
    let mut shared_units: Vec<CutOptions> = Vec::new();
    for cut in cuts {
        if cut.variants.iter().any(|v| v.affected.iter().any(|(id, _)| touches[id] > 1)) {
            shared_units.push(cut);
        } else {
            indep.push(cut);
        }
    }
    if shared_units.len() <= 2 {
        indep.extend(shared_units);
        return indep;
    }
    let mut by_slot: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, cut) in shared_units.iter().enumerate() {
        let mut seen = HashSet::new();
        for var in &cut.variants {
            for &(id, _) in &var.affected {
                if touches[&id] > 1 && seen.insert(id) {
                    by_slot.entry(id).or_default().push(idx);
                }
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
            for var in &shared_units[idx].variants {
                for &(id, _) in &var.affected {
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
    }
    let mut slots: Vec<Option<CutOptions>> = shared_units.into_iter().map(Some).collect();
    indep.extend(order.into_iter().filter_map(|i| slots[i].take()));
    indep
}

fn solve_cover(
    live: &HashSet<u32>,
    bytes: &HashMap<u32, i128>,
    cuts: &[CutOptions],
    needed: i128,
    max_replay_cap: Option<u64>,
) -> Option<CoverPlan> {
    let mut active_cuts = Vec::with_capacity(cuts.len());
    let mut replay_peaks: HashMap<(usize, usize), u64> = HashMap::new();
    for cut in cuts {
        let mut filtered = Vec::new();
        for var in &cut.variants {
            if max_replay_cap.is_none_or(|cap| var.replay_peak <= cap) {
                replay_peaks.insert((cut.cut, var.variant), var.replay_peak);
                filtered.push(VariantOption {
                    variant: var.variant,
                    cost: var.cost,
                    replay_peak: var.replay_peak,
                    affected: var.affected.clone(),
                });
            }
        }
        if !filtered.is_empty() {
            active_cuts.push(CutOptions { cut: cut.cut, variants: filtered });
        }
    }
    if active_cuts.is_empty() {
        return None;
    }

    let mut touches: HashMap<u32, usize> = HashMap::new();
    for cut in &active_cuts {
        let mut cut_slots = HashSet::new();
        for var in &cut.variants {
            for &(id, _) in &var.affected {
                if cut_slots.insert(id) {
                    *touches.entry(id).or_default() += 1;
                }
            }
        }
    }
    let ordered = order_cover_units(active_cuts, &touches);
    let mut last: HashMap<u32, usize> = HashMap::new();
    for (pos, cut) in ordered.iter().enumerate() {
        for var in &cut.variants {
            for &(id, _) in &var.affected {
                if touches[&id] > 1 {
                    last.insert(id, pos);
                }
            }
        }
    }
    let mut closing: Vec<Vec<u32>> = vec![Vec::new(); ordered.len()];
    for (&id, &pos) in &last {
        closing[pos].push(id);
    }
    for slots in &mut closing {
        slots.sort_unstable();
    }

    let mut frontier = BTreeMap::from([(Pending::new(), Choices::from([(0, (0.0, Vec::new()))]))]);
    for (pos, cut) in ordered.into_iter().enumerate() {
        let mut prepared = Vec::with_capacity(cut.variants.len() + 1);
        prepared.push(PreparedChoice { choice: None, immediate_delta: 0, shared: Vec::new() });
        for var in cut.variants {
            let mut single_keep: HashMap<u32, bool> = HashMap::new();
            let mut shared_keep: BTreeMap<u32, bool> = BTreeMap::new();
            for (id, keep) in var.affected {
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
            if immediate_delta <= 0 && shared.is_empty() {
                continue;
            }
            prepared.push(PreparedChoice {
                choice: Some((var.variant, var.cost)),
                immediate_delta,
                shared,
            });
        }

        let mut next = BTreeMap::<Pending, Choices>::new();
        for (prior, costs) in frontier {
            for option in &prepared {
                let mut state = prior.clone();
                let mut change = option.immediate_delta;
                for &(id, keep) in &option.shared {
                    *state.entry(id).or_default() |= keep;
                }
                for &id in &closing[pos] {
                    if let Some(kept) = state.remove(&id) {
                        change += (i128::from(live.contains(&id)) - i128::from(kept)) * bytes[&id];
                    }
                }
                // Any plan reaching `needed + drop_if_none_after` already guarantees
                // `final_saved >= needed` with zero extra work if all later cuts are skipped.
                let drop_if_none_after: i128 = state
                    .iter()
                    .filter(|&(&id, &kept)| kept && !live.contains(&id))
                    .map(|(&id, _)| bytes[&id])
                    .sum();
                let cap = needed.saturating_add(drop_if_none_after);
                let choices = next.entry(state).or_default();
                let add_cost = option.choice.map_or(0.0, |(_, c)| c);
                for (&saved, (prior_cost, prior_set)) in &costs {
                    let cost = prior_cost + add_cost;
                    let total = (saved + change).min(cap);
                    if choices.get(&total).is_some_and(|(known, _)| *known <= cost) {
                        continue;
                    }
                    let mut selected = prior_set.clone();
                    if let Some((v_idx, _)) = option.choice {
                        selected.push((cut.cut, v_idx));
                    }
                    choices.insert(total, (cost, selected));
                }
            }
        }
        // With identical pending obligations, any plan saving at least
        // as many bytes for no more work dominates its alternatives.
        for choices in next.values_mut() {
            let mut best = f64::INFINITY;
            let remove: Vec<_> = choices
                .iter()
                .rev()
                .filter_map(|(&n, (cost, _))| {
                    if *cost >= best { Some(n) } else { best = *cost; None }
                })
                .collect();
            for n in remove {
                choices.remove(&n);
            }
        }
        frontier = next;
    }

    let mut choices = frontier.remove(&Pending::new()).expect("all replay inputs have been priced");
    let saving = choices
        .range(needed..)
        .next()
        .or_else(|| choices.last_key_value())
        .map(|(&n, _)| n)
        .filter(|&n| n > 0)?;
    let (cost, selected) = choices.remove(&saving)?;
    if selected.is_empty() {
        return None;
    }
    let max_replay = selected
        .iter()
        .map(|key| replay_peaks[key])
        .max()
        .unwrap_or(0);
    Some(CoverPlan { saved: saving as u64, cost, max_replay, selected })
}

/// Filters `active` `(cut_idx, variant_idx)` pairs in descending `producer` order so ONLY
/// surviving cuts mark their moved ancestors as subsumed (a superseded cut cannot suppress
/// a restored ancestor cut left in place by its superseding cut).
fn surviving_active(cuts: &[Cut], active: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut ordered = active.to_vec();
    ordered.sort_by_key(|&(i, _)| Reverse(cuts[i].producer));
    let mut subsumed_producers = HashSet::new();
    let mut surviving = Vec::with_capacity(ordered.len());
    for (i, v_idx) in ordered {
        let producer = cuts[i].producer;
        if subsumed_producers.contains(&producer) {
            continue;
        }
        surviving.push((i, v_idx));
        subsumed_producers.extend(
            cuts[i].variants[v_idx]
                .moved
                .iter()
                .copied()
                .filter(|&s| s != producer),
        );
    }
    surviving.reverse();
    surviving
}

fn raw_active_since(cuts: &[Cut], since: usize) -> Vec<(usize, usize)> {
    cuts.iter()
        .enumerate()
        .filter_map(|(i, cut)| cut.proposal.is_some_and(|p| p >= since).then_some((i, cut.active_variant)))
        .collect()
}

fn active_since(cuts: &[Cut], since: usize) -> Vec<(usize, usize)> {
    surviving_active(cuts, &raw_active_since(cuts, since))
}

/// Rebuilds the exact `RematProblem` and `dropped` mask from immutable `base_spans` and the
/// pre-filtered `surviving` cuts, ensuring spans moved only by a superseded cut are restored.
fn build_problem_for(
    base_spans: &[LiveSpan],
    cuts: &[Cut],
    surviving: &[(usize, usize)],
) -> (RematProblem, Vec<bool>) {
    let mut spans = base_spans.to_vec();
    let mut units: Vec<RematUnit> = cuts.iter().map(|c| c.variants[0].unit.clone()).collect();
    let mut dropped = vec![false; cuts.len()];
    for &(i, v_idx) in surviving {
        dropped[i] = true;
        let cut = &cuts[i];
        let variant = &cut.variants[v_idx];
        units[i] = variant.unit.clone();
        for &si in &variant.moved_spans {
            spans[si].bytes = 0;
        }
        if cut.defer {
            // A deferred producer no longer allocates at its original birth; replace its kept
            // outputs with replay-only spans starting at `replay_finish`.
            for &si in &cut.kept_spans {
                let span = &mut spans[si];
                span.start = cut.replay_finish;
                span.forward_end = span.end;
                span.recompute_start = span.end;
                span.remat_unit = None;
            }
        }
        for &sub in &variant.subsumed_cuts {
            dropped[sub] = true;
            units[sub] = RematUnit {
                recompute_cost: 0.0,
                recompute_scratch: None,
                required_when_dropped: Vec::new(),
            };
        }
    }
    (RematProblem { spans, units, dependencies: Vec::new(), memory_budget_bytes: 0 }, dropped)
}

impl Releases {
    fn select_cover_variants(
        &self,
        dropped: &[bool],
        at: u32,
        short: u64,
        peak_bytes: u64,
    ) -> Vec<(usize, usize)> {
        let mut base = base_slots_at(&self.problem, Some(&self.cuts), dropped, at);
        let mut candidate_cuts: BTreeSet<usize> = base.freed.keys().copied().collect();
        for (cut_idx, cut) in self.cuts.iter().enumerate() {
            if dropped[cut_idx] {
                continue;
            }
            for variant in &cut.variants {
                for &si in &variant.moved_spans {
                    if let Some(group) = live_moved_group(&base, &self.problem.spans[si], at) {
                        base.released.insert(group);
                        candidate_cuts.insert(cut_idx);
                    }
                }
            }
        }

        let raw_now = raw_active_since(&self.cuts, 0);
        let active_now = surviving_active(&self.cuts, &raw_now);
        let active_map: HashMap<usize, usize> = active_now.iter().copied().collect();
        let mut cut_options = Vec::with_capacity(candidate_cuts.len());
        for cut_idx in candidate_cuts {
            let cut = &self.cuts[cut_idx];
            let (groups, scratch) = live_state_at(&self.problem, dropped, cut.replay_start, Some(cut_idx));
            let base_total = groups.values().copied().fold(scratch, u64::saturating_add);
            let mut variants = Vec::with_capacity(cut.variants.len());
            for (v_idx, variant) in cut.variants.iter().enumerate() {
                let subsumed_active: Vec<usize> = variant
                    .subsumed_cuts
                    .iter()
                    .copied()
                    .filter(|sub| active_map.contains_key(sub))
                    .collect();
                let mut restored_at_peak: Vec<(u32, u64)> = Vec::new();
                let replay_peak = if subsumed_active.is_empty() {
                    variant_replay_peak(&groups, base_total, &cut.kept_groups, variant)
                } else {
                    // Re-evaluate both replay ticks and any spans restored by un-moving an
                    // ancestor of an already-active subsumed cut from immutable `base_spans`.
                    let mut temp_active = raw_now.clone();
                    temp_active.push((cut_idx, v_idx));
                    let temp_surviving = surviving_active(&self.cuts, &temp_active);
                    let (temp_problem, temp_dropped) =
                        build_problem_for(&self.base_spans, &self.cuts, &temp_surviving);
                    let start_tick = cut.replay_finish + 1 - variant.chain.len() as u32;
                    let mut peak = 0u64;
                    for t in start_tick..=cut.replay_finish {
                        let (g, sc) = live_state_at(&temp_problem, &temp_dropped, t, None);
                        peak = peak.max(g.values().copied().fold(sc, u64::saturating_add));
                    }
                    let new_moved: HashSet<usize> = temp_surviving
                        .iter()
                        .flat_map(|&(i, vi)| self.cuts[i].variants[vi].moved_spans.iter().copied())
                        .collect();
                    let mut check_ticks = BTreeSet::new();
                    for sub in subsumed_active {
                        for &si in &self.cuts[sub].variants[active_map[&sub]].moved_spans {
                            if new_moved.contains(&si) {
                                continue;
                            }
                            let rs = &self.base_spans[si];
                            if rs.bytes == 0 {
                                continue;
                            }
                            if rs.start <= at && at < rs.end {
                                restored_at_peak.push((rs.storage_group, rs.bytes));
                            }
                            if rs.start != at {
                                check_ticks.insert(rs.start);
                            }
                            for sp in &temp_problem.spans {
                                if sp.bytes > 0 && rs.start <= sp.start && sp.start < rs.end && sp.start != at {
                                    check_ticks.insert(sp.start);
                                }
                            }
                            for (u, unit) in temp_problem.units.iter().enumerate() {
                                if !temp_dropped[u] {
                                    continue;
                                }
                                for &(_, s, _, b) in &unit.required_when_dropped {
                                    if b > 0 && rs.start <= s && s < rs.end && s != at {
                                        check_ticks.insert(s);
                                    }
                                }
                            }
                        }
                    }
                    for t in check_ticks {
                        let (g, sc) = live_state_at(&temp_problem, &temp_dropped, t, None);
                        peak = peak.max(g.values().copied().fold(sc, u64::saturating_add));
                    }
                    peak
                };
                if replay_peak >= peak_bytes {
                    continue;
                }
                let mut affected: Affected = base
                    .freed
                    .get(&cut_idx)
                    .into_iter()
                    .flatten()
                    .map(|&id| (id, false))
                    .collect();
                for &si in &variant.moved_spans {
                    if let Some(group) = live_moved_group(&base, &self.problem.spans[si], at) {
                        affected.push((group, false));
                    }
                }
                if affected.is_empty() {
                    continue;
                }
                push_required_affected(&mut base, &variant.unit, at, &mut affected);
                for (group, bytes) in restored_at_peak {
                    if !base.extended.contains(&group) {
                        base.bytes
                            .entry(group)
                            .and_modify(|cur| *cur = (*cur).max(i128::from(bytes)))
                            .or_insert(i128::from(bytes));
                        affected.push((group, true));
                    }
                }
                variants.push(VariantOption {
                    variant: v_idx,
                    cost: variant.unit.recompute_cost,
                    replay_peak,
                    affected,
                });
            }
            if !variants.is_empty() {
                cut_options.push(CutOptions { cut: cut_idx, variants });
            }
        }

        let target = peak_bytes.saturating_sub(short);
        let needed = i128::from(short);
        let mut best = solve_cover(&base.live, &base.bytes, &cut_options, needed, Some(target));
        let mut best_peak = best
            .as_ref()
            .map_or(peak_bytes, |plan| peak_bytes.saturating_sub(plan.saved).max(plan.max_replay));
        if best_peak > target {
            let mut replay_cap = best_peak.saturating_sub(1);
            while replay_cap > target
                && cut_options
                    .iter()
                    .any(|c| c.variants.iter().any(|v| v.replay_peak > target && v.replay_peak <= replay_cap))
            {
                let Some(cand) = solve_cover(&base.live, &base.bytes, &cut_options, needed, Some(replay_cap)) else {
                    break;
                };
                let max_replay = cand.max_replay;
                let peak_after_cut = peak_bytes.saturating_sub(cand.saved);
                let cand_peak = peak_after_cut.max(max_replay);
                if cand_peak < best_peak
                    || (cand_peak == best_peak && best.as_ref().is_none_or(|b| cand.cost < b.cost))
                {
                    best_peak = cand_peak;
                    best = Some(cand);
                }
                if max_replay <= peak_after_cut || max_replay <= target {
                    break;
                }
                replay_cap = max_replay.saturating_sub(1);
            }
        }
        best.map_or_else(Vec::new, |plan| plan.selected)
    }
}

#[cfg(test)]
fn cover(problem: &RematProblem, dropped: &[bool], at: u32, short: u64) -> Vec<usize> {
    let mut base = base_slots_at(problem, None, dropped, at);
    let mut cut_options = Vec::with_capacity(base.freed.len());
    for (unit, freed_ids) in std::mem::take(&mut base.freed) {
        let mut affected: Affected = freed_ids.into_iter().map(|id| (id, false)).collect();
        push_required_affected(&mut base, &problem.units[unit], at, &mut affected);
        cut_options.push(CutOptions {
            cut: unit,
            variants: vec![VariantOption {
                variant: 0,
                cost: problem.units[unit].recompute_cost,
                replay_peak: 0,
                affected,
            }],
        });
    }
    solve_cover(&base.live, &base.bytes, &cut_options, i128::from(short), None)
        .map_or_else(Vec::new, |plan| plan.selected.into_iter().map(|(u, _)| u).collect())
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
            .filter(|c| c.active().moved.contains(&c.producer))
            .map(|c| c.producer)
            .collect();
        assert_eq!(deferred, vec![0, 1], "both single-consumer t1 and zero-read t2 must be deferred");
        assert!(
            releases.cuts[1].replay_finish < releases.cuts[0].replay_start,
            "co-resuming cuts must receive non-overlapping replay windows in descending producer order"
        );
        for (idx, cut) in releases.cuts.iter().enumerate() {
            if cut.active().moved.contains(&cut.producer) {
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
        assert_eq!(p3_cut.variants.len(), 1);
        assert_eq!(p3_cut.active().chain, vec![4], "p3_defer must not expand through larger unrepeatable t_seed");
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

        // 4. Multi-step chained replay with exact last-use chain scratch across two independent
        //    6-producer chains: each half runs `t0 -> p1..p6 (six 1 MiB producers) -> fwd (64 KiB)
        //    -> big (4 MiB) -> anchor (64 KiB) -> bwd(t6, anchor)`. Each peak is 5 MiB + 64 KiB,
        //    and replaying 6 sequential 1 MiB steps needs at most 2 MiB (1 MiB kept + 1 MiB
        //    scratch), never 6 MiB, so `advance` cuts BOTH peaks down to 4 MiB + 64 KiB.
        let mut tc = Vec::new();
        let mut mc = Vec::new();
        let (t0, m0) = make_tensor(4096, false);
        tc.push(t0);
        mc.push(m0);
        let mut sc = Vec::new();
        let mut p6_steps = Vec::new();
        let push_step = |tc: &mut Vec<Tensor>, mc: &mut Vec<Memory>, sc: &mut Vec<Step>, name: &str, bytes: u64, ws: bool, reads: Vec<usize>| {
            let id = tc.len();
            let (t, m) = make_tensor(bytes, ws);
            tc.push(t);
            mc.push(m);
            sc.push(launch_step(name, reads, vec![id]));
            id
        };
        for half in 0..2usize {
            let mut prev = 0usize;
            for k in 0..6usize {
                prev = push_step(&mut tc, &mut mc, &mut sc, &format!("c{half}_p{}", k + 1), 1 << 20, true, vec![prev]);
            }
            p6_steps.push(sc.len() - 1);
            let t_p6 = prev;
            let tf = push_step(&mut tc, &mut mc, &mut sc, &format!("c{half}_fwd"), 64 << 10, true, vec![t_p6]);
            let tb = push_step(&mut tc, &mut mc, &mut sc, &format!("c{half}_big"), 4 << 20, true, vec![tf]);
            let ta = push_step(&mut tc, &mut mc, &mut sc, &format!("c{half}_anc"), 64 << 10, true, vec![tb]);
            push_step(&mut tc, &mut mc, &mut sc, &format!("c{half}_bwd"), 4096, false, vec![t_p6, ta]);
        }
        let mut relc = Releases::new(&sc, &tc, &mc, &speeds).expect("chained replay releases");
        for &p6_step in &p6_steps {
            let p6_cut = relc.cuts.iter().find(|c| c.producer == p6_step).expect("p6 cut");
            assert_eq!(p6_cut.variants.len(), 2, "must keep both [p6] and [p1..p6] variants");
            assert_eq!(p6_cut.variants[0].chain, vec![p6_step]);
            let want_chain: Vec<usize> = (p6_step - 5..=p6_step).collect();
            assert_eq!(p6_cut.variants[1].chain, want_chain);
            assert!(p6_cut.variants[1].moved.is_empty());
            assert_eq!(
                p6_cut.variants[1].internal_live,
                vec![1 << 20, 2 << 20, 2 << 20, 2 << 20, 2 << 20, 1 << 20],
                "6-step 1 MiB chain needs at most 2 MiB live intermediates (1 MiB alongside kept output)"
            );
        }
        let before_c = evaluate_peak(&relc.problem, &vec![false; relc.cuts.len()]).expect("before chained peak");
        assert_eq!(before_c.peak_bytes, (5 << 20) + (64 << 10));
        assert!(relc.advance(1 << 20, 0).expect("advance both chained peaks"));
        for &p6_step in &p6_steps {
            let p6_cut = relc.cuts.iter().find(|c| c.producer == p6_step).expect("p6 cut");
            assert_eq!(p6_cut.proposal, Some(0), "both independent peaks must be cut");
            assert_eq!(p6_cut.active_variant, 1, "both peaks must pick the 6-step chain");
        }
        relc.install(&mut sc, &mut tc, &mut mc, 0);
        assert_no_use_before_def(&sc, &tc, &[0]);
        for name in ["c0_p1", "c1_p1"] {
            assert_eq!(
                sc.iter().filter(|s| matches!(&s.action, Action::Launch(k) if k.name == name)).count(),
                2,
                "{name} must stay for original forward chain and replay before bwd"
            );
        }
        assert_eq!(
            sc.iter().filter(|s| s.recomputed).count(),
            12,
            "all 12 replayed chain steps across both halves must carry recomputed=true"
        );
        let after_relc = Releases::new(&sc, &tc, &mc, &speeds).expect("after chained releases");
        let after_c = evaluate_peak(&after_relc.problem, &vec![false; after_relc.cuts.len()]).expect("after chained peak");
        assert_eq!(
            after_c.peak_bytes,
            (4 << 20) + (64 << 10),
            "cutting both 6-step chains must drop realized peak from 5 MiB + 64 KiB to 4 MiB + 64 KiB"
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
        assert_eq!(reld.cuts[d_cut_idx].variants.len(), 2);
        assert_eq!(reld.cuts[d_cut_idx].variants[1].chain, vec![0, 1]);
        assert_eq!(reld.cuts[d_cut_idx].variants[1].moved, HashSet::from([0, 1]));
        assert_eq!(reld.cuts[d_cut_idx].variants[1].unit.recompute_cost, 0.0);
        let orig_td_len = td.len();
        assert!(reld.advance(1 << 20, 0).expect("advance chained defer"));
        assert_eq!(reld.cuts[d_cut_idx].active_variant, 1);
        assert_eq!(reld.problem.units[d_cut_idx].recompute_cost, 0.0);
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

        // 7. Pareto chain alternatives with unused ancestor scratch:
        //    `A(ext) -> t1 (1 MiB) + t2_unused (4 MiB)`, `P(t1) -> t3 (2 MiB)`,
        //    `fwd(t3) -> 4 KiB`, `spike(fwd) -> 8 MiB`, `mid(spike) -> 4 KiB`,
        //    `anc(mid) -> anchor_bytes`, `late(t3, anc) -> out`.
        //    Baseline peak at `spike` is `10 MiB + 4 KiB`; `[A, P]` has `3 MiB` replay scratch
        //    (`5 MiB` chain peak - `2 MiB` kept), while `[P]` keeps `t1` (`1 MiB`, `0` scratch).
        let run_scratch_case = |anchor_bytes: u64, short: u64, want_variant: usize, want_recomputed: usize, want_peak: u64| {
            let specs = [
                (4096, false),
                (1 << 20, true),
                (4 << 20, true),
                (2 << 20, true),
                (4096, true),
                (8 << 20, true),
                (4096, true),
                (anchor_bytes, true),
                (4096, false),
            ];
            let (mut ts, mut ms): (Vec<_>, Vec<_>) = specs.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
            let mut ss = vec![
                launch_step("sc_a", vec![0], vec![1, 2]),
                launch_step("sc_p", vec![1], vec![3]),
                launch_step("sc_fwd", vec![3], vec![4]),
                launch_step("sc_spike", vec![4], vec![5]),
                launch_step("sc_mid", vec![5], vec![6]),
                launch_step("sc_anc", vec![6], vec![7]),
                launch_step("sc_late", vec![3, 7], vec![8]),
            ];
            let mut rel = Releases::new(&ss, &ts, &ms, &speeds).expect("scratch chain releases");
            assert_eq!(rel.cuts.len(), 1);
            assert_eq!(rel.cuts[0].variants.len(), 2);
            assert_eq!(rel.cuts[0].variants[0].chain, vec![1]);
            assert_eq!(rel.cuts[0].variants[1].chain, vec![0, 1]);
            assert_eq!(rel.cuts[0].variants[0].internal_live, vec![0]);
            assert_eq!(rel.cuts[0].variants[1].internal_live, vec![5 << 20, 1 << 20]);
            let before = evaluate_peak(&rel.problem, &[false]).expect("before scratch peak");
            assert_eq!(before.peak_bytes, (10 << 20) + 4096);
            assert!(rel.advance(short, 0).expect("advance scratch chain"));
            assert_eq!(
                rel.cuts[0].active_variant, want_variant,
                "anchor={anchor_bytes} short={short}: selected wrong chain variant"
            );
            rel.install(&mut ss, &mut ts, &mut ms, 0);
            assert_no_use_before_def(&ss, &ts, &[0]);
            assert_eq!(ss.iter().filter(|s| s.recomputed).count(), want_recomputed);
            let after_rel = Releases::new(&ss, &ts, &ms, &speeds).expect("after scratch releases");
            let after = evaluate_peak(&after_rel.problem, &vec![false; after_rel.cuts.len()]).expect("after scratch peak");
            assert_eq!(
                after.peak_bytes, want_peak,
                "anchor={anchor_bytes} short={short}: unexpected realized peak"
            );
        };
        // 7a: 6 MiB anchor -> `[A, P]` spikes replay to 11 MiB (> 10 MiB baseline); must keep
        //     shorter `[P]` at 9 MiB + 4 KiB instead of losing the valid plan.
        run_scratch_case(6 << 20, 2 << 20, 0, 1, (9 << 20) + 4096);
        // 7b: 5 MiB anchor -> `[A, P]` spikes replay to 10 MiB (< 10 MiB + 4 KiB, yet worse than
        //     `[P]`'s 9 MiB + 4 KiB); replay-cap tightening must still pick `[P]`.
        run_scratch_case(5 << 20, 2 << 20, 0, 1, (9 << 20) + 4096);
        // 7c: 2 MiB anchor -> ample replay headroom; pick cheaper `[P]` when 1 MiB suffices, and
        //     full `[A, P]` when 2 MiB is needed to hit 8 MiB + 4 KiB.
        run_scratch_case(2 << 20, 1 << 20, 0, 1, (9 << 20) + 4096);
        run_scratch_case(2 << 20, 2 << 20, 1, 2, (8 << 20) + 4096);

        // 8. Per-step boundary-input death during replay:
        //    `Zero -> X (3 MiB, non-expandable)`, `A(X) -> t_a (4 MiB)`, `P(t_a) -> t_p (5 MiB)`,
        //    `fwd(t_p) -> 4 KiB`, `spike(fwd) -> 8 MiB`, `mid(spike) -> 4 KiB`,
        //    `anc(mid) -> 2 MiB`, `late(t_p, anc) -> out`.
        //    Baseline peak at `spike` is `13 MiB + 4 KiB`. Single-step `[P]` stalls at
        //    `12 MiB + 4 KiB`, whereas `[A, P]` dies `X` after step `A` (`max(2+3+4, 2+4+5) =
        //    11 MiB` at replay, NOT `2+3+4+5 = 14 MiB`) and cuts realized peak to `11 MiB + 4 KiB`.
        let specs_bd = [
            (3 << 20, true),  // t0 = X (Zero)
            (4 << 20, true),  // t1 = A(X)
            (5 << 20, true),  // t2 = P(A)
            (4096, true),     // t3 = fwd
            (8 << 20, true),  // t4 = spike
            (4096, true),     // t5 = mid
            (2 << 20, true),  // t6 = anc
            (4096, false),    // t7 = late out
        ];
        let (mut tbd, mut mbd): (Vec<_>, Vec<_>) = specs_bd.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let mut sbd = vec![
            Step {
                action: Action::Zero,
                reads: Vec::new(),
                writes: vec![0],
                definitions: Vec::new(),
                assembling: Vec::new(),
                recomputed: false,
            },
            launch_step("bd_a", vec![0], vec![1]),
            launch_step("bd_p", vec![1], vec![2]),
            launch_step("bd_fwd", vec![2], vec![3]),
            launch_step("bd_spike", vec![3], vec![4]),
            launch_step("bd_mid", vec![4], vec![5]),
            launch_step("bd_anc", vec![5], vec![6]),
            launch_step("bd_late", vec![2, 6], vec![7]),
        ];
        let mut rel_bd = Releases::new(&sbd, &tbd, &mbd, &speeds).expect("boundary-death releases");
        assert_eq!(rel_bd.cuts.len(), 1);
        assert_eq!(rel_bd.cuts[0].variants.len(), 2);
        assert_eq!(rel_bd.cuts[0].variants[1].chain, vec![1, 2]);
        let before_bd = evaluate_peak(&rel_bd.problem, &[false]).expect("before boundary-death peak");
        assert_eq!(before_bd.peak_bytes, (13 << 20) + 4096);
        assert!(rel_bd.advance(2 << 20, 0).expect("advance boundary-death chain"));
        assert_eq!(rel_bd.cuts[0].active_variant, 1, "must pick [A, P] instead of falsely filtering at 14 MiB");
        rel_bd.install(&mut sbd, &mut tbd, &mut mbd, 0);
        assert_no_use_before_def(&sbd, &tbd, &[]);
        assert_eq!(sbd.iter().filter(|s| s.recomputed).count(), 2);
        let after_rel_bd = Releases::new(&sbd, &tbd, &mbd, &speeds).expect("after boundary-death releases");
        let after_bd = evaluate_peak(&after_rel_bd.problem, &vec![false; after_rel_bd.cuts.len()]).expect("after boundary-death peak");
        // Extending `X (3 MiB)` through `replay(A)` leaves `X(3)+A(4)+P(5) = 12 MiB` at original
        // `bd_p` (`11 MiB + 4 KiB` at `spike`, `11 MiB` at replay), strictly beating `[P]`'s
        // `12 MiB + 4 KiB` at `spike` and `13 MiB + 4 KiB` baseline.
        assert_eq!(after_bd.peak_bytes, 12 << 20);

        // 9. Deferred kept output absent at original birth:
        //    `X (8 MiB)`, independent `Y (4 MiB)` (sole reader at `use_y`), `use_x(X) -> ext`,
        //    `anc (1 MiB)`, `use_y(Y, anc) -> ext`. Baseline peaks first at `Y`'s own birth
        //    (`12 MiB`); moving `Y` to `use_y` must cut realized peak to `8 MiB` at zero cost.
        let specs_birth = [
            (4096, false),
            (8 << 20, true),
            (4 << 20, true),
            (4096, false),
            (1 << 20, true),
            (4096, false),
        ];
        let (mut tb, mut mb): (Vec<_>, Vec<_>) = specs_birth.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
        let mut sb = vec![
            launch_step("birth_x", vec![0], vec![1]),
            launch_step("birth_y", vec![0], vec![2]),
            launch_step("birth_use_x", vec![1], vec![3]),
            launch_step("birth_anc", vec![0], vec![4]),
            launch_step("birth_use_y", vec![2, 4], vec![5]),
        ];
        let mut rel_b = Releases::new(&sb, &tb, &mb, &speeds).expect("birth-peak releases");
        let before_b = evaluate_peak(&rel_b.problem, &vec![false; rel_b.cuts.len()]).expect("before birth peak");
        assert_eq!(before_b.peak_bytes, 12 << 20);
        assert!(rel_b.advance(4 << 20, 0).expect("advance deferred birth peak"));
        let orig_tb_len = tb.len();
        rel_b.install(&mut sb, &mut tb, &mut mb, 0);
        assert_no_use_before_def(&sb, &tb, &[0]);
        assert_eq!(tb.len(), orig_tb_len, "deferred birth move reuses original tensor ID");
        assert!(sb.iter().all(|s| !s.recomputed));
        let after_rel_b = Releases::new(&sb, &tb, &mb, &speeds).expect("after birth releases");
        let after_b = evaluate_peak(&after_rel_b.problem, &vec![false; after_rel_b.cuts.len()]).expect("after birth peak");
        assert_eq!(after_b.peak_bytes, 8 << 20);

        // 10. Subsumed deferred cut whose anchor is moved alongside its sole consumer:
        //     `X (20 MiB)`, `B (2 MiB)`, `A (2 MiB)`, `drain(X) -> ext`, `C(B, A) (5 MiB)`,
        //     `D(C) (8 MiB)`, `anc (1 MiB)`, `late(D, anc) -> ext`.
        //     `D`'s `[B, A, C, D]` variant subsumes `B` (which targets `resume = C`, `anchor = A`)
        //     so neither single-shot `advance(4 MiB, 0)` nor two-proposal `advance(2 MiB, 0)` +
        //     `advance(2 MiB, 1)` leaves an orphaned `B` barrier reading `A` before definition.
        let build_subsumed = || {
            let specs = [
                (4096, false),
                (20 << 20, true), // t1 = X
                (2 << 20, true),  // t2 = B
                (2 << 20, true),  // t3 = A
                (4096, false),    // t4 = drain out
                (5 << 20, true),  // t5 = C
                (8 << 20, true),  // t6 = D
                (1 << 20, true),  // t7 = anc
                (4096, false),    // t8 = late out
            ];
            let (t, m): (Vec<_>, Vec<_>) = specs.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
            let s = vec![
                launch_step("sub_x", vec![0], vec![1]),
                launch_step("sub_b", vec![0], vec![2]),
                launch_step("sub_a", vec![0], vec![3]),
                launch_step("sub_drain", vec![1], vec![4]),
                launch_step("sub_c", vec![2, 3], vec![5]),
                launch_step("sub_d", vec![5], vec![6]),
                launch_step("sub_anc", vec![0], vec![7]),
                launch_step("sub_late", vec![6, 7], vec![8]),
            ];
            (s, t, m)
        };
        let check_subsumed_installed = |s: &[Step], t: &[Tensor], m: &[Memory], want_recomputed: usize| {
            assert_no_use_before_def(s, t, &[0]);
            assert_eq!(s.iter().filter(|st| st.recomputed).count(), want_recomputed);
            for name in ["sub_b", "sub_a", "sub_c", "sub_d"] {
                assert_eq!(
                    s.iter().filter(|st| matches!(&st.action, Action::Launch(k) if k.name == name)).count(),
                    1,
                    "{name} must appear exactly once after subsuming move"
                );
            }
            let after_rel = Releases::new(s, t, m, &speeds).expect("after subsumed releases");
            let after = evaluate_peak(&after_rel.problem, &vec![false; after_rel.cuts.len()]).expect("after subsumed peak");
            assert_eq!(after.peak_bytes, 20 << 20);
        };
        // 10a: single-shot `advance(4 MiB, 0)` cuts 24 MiB -> 20 MiB cleanly.
        {
            let (mut s, mut t, mut m) = build_subsumed();
            let orig_len = t.len();
            let mut rel = Releases::new(&s, &t, &m, &speeds).expect("subsumed releases");
            let before = evaluate_peak(&rel.problem, &vec![false; rel.cuts.len()]).expect("before subsumed peak");
            assert_eq!(before.peak_bytes, 24 << 20);
            assert!(rel.advance(4 << 20, 0).expect("advance subsumed single-shot"));
            rel.install(&mut s, &mut t, &mut m, 0);
            assert_eq!(t.len(), orig_len, "subsumed move must reuse original tensor IDs");
            check_subsumed_installed(&s, &t, &m, 0);
        }
        // 10b: two-proposal subsumption — adding shared-read `M (3 MiB)` before `D` makes `D`'s
        //      chain cost `sec(M) > 0`, so proposal 0 (`advance(2 MiB, 0)`) picks 0-cost `B`
        //      alone (`24 -> 22 MiB`), then proposal 1 (`advance(2 MiB, 1)`) picks `D`'s
        //      `[B, A, C, M, D]` subsuming `B` (`22 -> 20 MiB`). Verify both `since = 0` and `1`.
        {
            let specs_m = [
                (4096, false),
                (20 << 20, true), // t1 = X
                (2 << 20, true),  // t2 = B
                (2 << 20, true),  // t3 = A
                (4096, false),    // t4 = drain out
                (5 << 20, true),  // t5 = C
                (3 << 20, true),  // t6 = M (read by fwd_m and D -> replayed)
                (4096, false),    // t7 = fwd_m out
                (8 << 20, true),  // t8 = D
                (1 << 20, true),  // t9 = anc
                (4096, false),    // t10 = late out
            ];
            let (t0, m0): (Vec<_>, Vec<_>) = specs_m.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
            let s0 = vec![
                launch_step("sub_x", vec![0], vec![1]),
                launch_step("sub_b", vec![0], vec![2]),
                launch_step("sub_a", vec![0], vec![3]),
                launch_step("sub_drain", vec![1], vec![4]),
                launch_step("sub_m", vec![0], vec![6]),
                launch_step("sub_c", vec![2, 3], vec![5]),
                launch_step("sub_fwd_m", vec![6], vec![7]),
                launch_step("sub_d", vec![5, 6], vec![8]),
                launch_step("sub_anc", vec![0], vec![9]),
                launch_step("sub_late", vec![8, 9], vec![10]),
            ];
            let mut rel = Releases::new(&s0, &t0, &m0, &speeds).expect("subsumed 2-prop releases");
            assert_eq!(rel.cuts.len(), 2, "only B (step 1) and D (step 7) must be cuts");
            assert!(rel.advance(2 << 20, 0).expect("proposal 0 picks B alone"));
            let b_cut = rel.cuts.iter().find(|c| c.producer == 1).expect("B cut");
            let d_cut = rel.cuts.iter().find(|c| c.producer == 7).expect("D cut");
            assert_eq!(b_cut.proposal, Some(0));
            assert_eq!(d_cut.proposal, None);
            assert!(rel.advance(2 << 20, 1).expect("proposal 1 picks D subsuming B"));
            let surviving: Vec<usize> = active_since(&rel.cuts, 0)
                .into_iter()
                .map(|(i, _)| rel.cuts[i].producer)
                .collect();
            assert_eq!(surviving, vec![7], "proposal 1 must coalesce B under surviving cut D");
            for since in [0usize, 1] {
                let (mut s, mut t, mut m) = (s0.clone(), t0.clone(), m0.clone());
                rel.install(&mut s, &mut t, &mut m, since);
                check_subsumed_installed(&s, &t, &m, 1);
            }
        }
        // 10c: subsumption with previously moved ancestor (`U (1 MiB) + unused scratch (2 MiB)`
        //      beside `X (20 MiB)`): iteration 1 moves `[U, B]` at `X+U+scratch = 23 MiB`;
        //      iteration 2 at `Y(19)+A(2) = 21 MiB` must reject `[B, A, M, C, D]` (which would
        //      restore `U+scratch` to `23 MiB`) and pick `[U, B, A, M, C, D]`, achieving `20 MiB`.
        {
            let specs_u = [
                (4096, false),    // t0 = ext
                (20 << 20, true), // t1 = X
                (1 << 20, true),  // t2 = U
                (2 << 20, true),  // t3 = U unused scratch
                (4096, false),    // t4 = drain_x out
                (2 << 20, true),  // t5 = B(U)
                (19 << 20, true), // t6 = Y
                (2 << 20, true),  // t7 = A
                (4096, false),    // t8 = drain_y out
                (3 << 20, true),  // t9 = M
                (5 << 20, true),  // t10 = C(B, A)
                (4096, false),    // t11 = fwd_m out
                (8 << 20, true),  // t12 = D(C, M)
                (1 << 20, true),  // t13 = anc
                (4096, false),    // t14 = late out
            ];
            let (mut tu, mut mu): (Vec<_>, Vec<_>) = specs_u.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
            let mut su = vec![
                launch_step("sub_x", vec![0], vec![1]),
                launch_step("sub_u", vec![0], vec![2, 3]),
                launch_step("sub_drain_x", vec![1], vec![4]),
                launch_step("sub_b", vec![2], vec![5]),
                launch_step("sub_y", vec![0], vec![6]),
                launch_step("sub_a", vec![0], vec![7]),
                launch_step("sub_drain_y", vec![6], vec![8]),
                launch_step("sub_m", vec![0], vec![9]),
                launch_step("sub_c", vec![5, 7], vec![10]),
                launch_step("sub_fwd_m", vec![9], vec![11]),
                launch_step("sub_d", vec![10, 9], vec![12]),
                launch_step("sub_anc", vec![0], vec![13]),
                launch_step("sub_late", vec![12, 13], vec![14]),
            ];
            let mut rel = Releases::new(&su, &tu, &mu, &speeds).expect("subsumed restored-ancestor releases");
            assert_eq!(rel.cuts.len(), 2, "only B (step 3) and D (step 10) must be cuts");
            let before = evaluate_peak(&rel.problem, &[false, false]).expect("before 10c peak");
            assert_eq!(before.peak_bytes, 23 << 20);
            assert!(rel.advance(3 << 20, 0).expect("advance 10c cuts 23 -> 20 MiB"));
            let surviving = active_since(&rel.cuts, 0);
            assert_eq!(surviving.len(), 1);
            let (d_idx, d_var) = surviving[0];
            assert_eq!(rel.cuts[d_idx].producer, 10);
            assert_eq!(
                rel.cuts[d_idx].variants[d_var].chain,
                vec![1, 3, 5, 7, 8, 10],
                "D must select the U-inclusive chain [U, B, A, M, C, D] so U+scratch stay moved"
            );
            rel.install(&mut su, &mut tu, &mut mu, 0);
            assert_eq!(
                su.iter().filter(|st| matches!(&st.action, Action::Launch(k) if k.name == "sub_u")).count(),
                1,
                "sub_u must stay moved once, not restored beside X"
            );
            check_subsumed_installed(&su, &tu, &mu, 1);
        }
        // 10d: superseded cut (`B` moving `T`) must NOT suppress restored ancestor cut `T` once
        //      `D` supersedes `B` with shorter `[B, A, M, C, D]` leaving `T` in place:
        //      Q 3, early(Q)->ext, X 16.5, T 0.5, V 0.5 + unused 3, drain(X), U(T,V) 1, Z 19,
        //      z=drain(Z)->4K, use(Q,z)->ext, B(U) 2, Y 18, A 3.5, drain(Y), M 4, C(B,A) 6,
        //      fwd(M)->ext, D(C,M) 8, anc 1, late(D,anc)->ext (in MiB).
        //      `advance(2.5 MiB, 0)` reaches 20.5 MiB with `B` superseded by `D` (`[B,A,M,C,D]`);
        //      `advance(0.5 MiB, 1)` must then move `T -> U` and reach 20 MiB without looping.
        {
            const HALF_MIB: u64 = 512 << 10;
            let specs_t = [
                (4096, false),         // t0 = ext
                (6 * HALF_MIB, true),  // t1 = Q (3 MiB)
                (4096, false),         // t2 = early(Q) out
                (33 * HALF_MIB, true), // t3 = X (16.5 MiB)
                (HALF_MIB, true),      // t4 = T (0.5 MiB)
                (HALF_MIB, true),      // t5 = V (0.5 MiB)
                (6 * HALF_MIB, true),  // t6 = V unused scratch (3 MiB)
                (4096, false),         // t7 = drain(X) out
                (2 * HALF_MIB, true),  // t8 = U(T, V) (1 MiB)
                (38 * HALF_MIB, true), // t9 = Z (19 MiB)
                (4096, false),         // t10 = z = drain(Z) -> ext (4 KiB anchor for Q)
                (4096, false),         // t11 = use(Q, z) out
                (4 * HALF_MIB, true),  // t12 = B(U) (2 MiB)
                (36 * HALF_MIB, true), // t13 = Y (18 MiB)
                (7 * HALF_MIB, true),  // t14 = A (3.5 MiB)
                (4096, false),         // t15 = drain(Y) out
                (8 * HALF_MIB, true),  // t16 = M (4 MiB)
                (12 * HALF_MIB, true), // t17 = C(B, A) (6 MiB)
                (4096, false),         // t18 = fwd(M) out
                (16 * HALF_MIB, true), // t19 = D(C, M) (8 MiB)
                (2 * HALF_MIB, true),  // t20 = anc (1 MiB)
                (4096, false),         // t21 = late(D, anc) out
            ];
            let (mut tt, mut mt): (Vec<_>, Vec<_>) = specs_t.into_iter().map(|(b, ws)| make_tensor(b, ws)).unzip();
            let mut st = vec![
                launch_step("t10d_q", vec![0], vec![1]),
                launch_step("t10d_early_q", vec![1], vec![2]),
                launch_step("t10d_x", vec![0], vec![3]),
                launch_step("t10d_t", vec![0], vec![4]),
                launch_step("t10d_v", vec![0], vec![5, 6]),
                launch_step("t10d_drain_x", vec![3], vec![7]),
                launch_step("t10d_u", vec![4, 5], vec![8]),
                launch_step("t10d_z", vec![0], vec![9]),
                launch_step("t10d_drain_z", vec![9], vec![10]),
                launch_step("t10d_use_q", vec![1, 10], vec![11]),
                launch_step("t10d_b", vec![8], vec![12]),
                launch_step("t10d_y", vec![0], vec![13]),
                launch_step("t10d_a", vec![0], vec![14]),
                launch_step("t10d_drain_y", vec![13], vec![15]),
                launch_step("t10d_m", vec![0], vec![16]),
                launch_step("t10d_c", vec![12, 14], vec![17]),
                launch_step("t10d_fwd_m", vec![16], vec![18]),
                launch_step("t10d_d", vec![17, 16], vec![19]),
                launch_step("t10d_anc", vec![0], vec![20]),
                launch_step("t10d_late", vec![19, 20], vec![21]),
            ];
            let mut rel = Releases::new(&st, &tt, &mt, &speeds).expect("10d releases");
            let before = evaluate_peak(&rel.problem, &vec![false; rel.cuts.len()]).expect("before 10d peak");
            assert_eq!(before.peak_bytes, 47 * HALF_MIB); // 23.5 MiB: Q(3)+X(16.5)+T(0.5)+V(0.5)+scr(3)
            assert!(rel.advance(5 * HALF_MIB, 0).expect("10d proposal 0"));
            let after_p0_surv: Vec<usize> = active_since(&rel.cuts, 0)
                .into_iter()
                .map(|(i, _)| rel.cuts[i].producer)
                .collect();
            assert_eq!(after_p0_surv, vec![0, 17], "Q and D must survive after proposal 0 (B superseded)");
            assert!(rel.advance(HALF_MIB, 1).expect("10d proposal 1 moves restored T -> U"));
            let after_p1_surv: Vec<usize> = active_since(&rel.cuts, 0)
                .into_iter()
                .map(|(i, _)| rel.cuts[i].producer)
                .collect();
            assert_eq!(after_p1_surv, vec![0, 3, 17], "superseded B must not suppress restored cut T");
            rel.install(&mut st, &mut tt, &mut mt, 0);
            assert_no_use_before_def(&st, &tt, &[0]);
            let after_rel = Releases::new(&st, &tt, &mt, &speeds).expect("after 10d releases");
            let after = evaluate_peak(&after_rel.problem, &vec![false; after_rel.cuts.len()]).expect("after 10d peak");
            assert_eq!(after.peak_bytes, 40 * HALF_MIB, "10d realized peak must drop to 20.0 MiB");
        }
    }
}
