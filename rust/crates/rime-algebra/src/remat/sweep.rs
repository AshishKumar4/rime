//! Exact `O(N log N)` sweep-line peak-memory evaluation and incremental violated-window cover-cut
//! extraction (zero rescanning of fixed non-remat buffers) (`rime_algebra::remat::sweep`).

use std::collections::{BTreeMap, BTreeSet};

use rime_facts::exact::ExactSum;

use super::{
    RematError, RematProblem, RematUnit, StackEligibility, compute_stack_eligibility,
    unbuilt_stacks, validate_problem,
};

/// Exact integer evaluation of a schedule under a concrete per-unit drop assignment.
#[derive(Debug, Clone, PartialEq)]
pub struct PeakEvaluation {
    pub peak_bytes: u64,
    pub peak_time: u32,
    pub recompute_cost: f64,
}

/// Sound exact cover cut at one violated time point `t`:
/// `sum_{u in kept_units} d_u + sum_{v in scratch_units} (1 - d_v) >= 1`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CoverCut {
    pub(crate) kept_units: Vec<usize>,
    pub(crate) scratch_units: Vec<usize>,
}

pub(crate) fn exact_recompute_sum(units: &[RematUnit], drop_units: &[bool]) -> ExactSum {
    let mut sum = ExactSum::new();
    for (unit, &dropped) in units.iter().zip(drop_units.iter()) {
        if dropped {
            sum.add(unit.recompute_cost);
        }
    }
    sum
}

pub(crate) fn exact_recompute_cost(units: &[RematUnit], drop_units: &[bool]) -> f64 {
    exact_recompute_sum(units, drop_units).finish()
}

/// Evaluates the exact integer peak memory, peak time, and recompute cost of `problem` under
/// `drop_units` in `O(N log N)` using a sweep line over storage-group maxima plus active
/// rematerialization intervals, producer-input extensions, and recompute scratch.
pub fn evaluate_peak(
    problem: &RematProblem,
    drop_units: &[bool],
) -> Result<PeakEvaluation, RematError> {
    validate_problem(problem)?;
    if drop_units.len() != problem.units.len() {
        return Err(RematError::InvalidInput(format!(
            "drop_units length {} does not match units length {}",
            drop_units.len(),
            problem.units.len()
        )));
    }
    for &(a, b) in &problem.dependencies {
        if drop_units[a as usize] && !drop_units[b as usize] {
            return Err(RematError::InvalidInput(format!(
                "drop_units violates dependency ({a} -> {b}): dropping {a} requires dropping {b}"
            )));
        }
    }
    let eligibility = compute_stack_eligibility(problem);
    Ok(evaluate_peak_validated(problem, &eligibility, drop_units))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SlotKey {
    Storage(u32),
    Scratch(usize),
}

pub(crate) fn sweep_live_profile(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    drop_units: &[bool],
    budget_for_violations: Option<u64>,
) -> (PeakEvaluation, Vec<u32>) {
    let unbuilt = unbuilt_stacks(eligibility, drop_units);
    let mut events: Vec<(u32, bool, SlotKey, u64)> =
        Vec::with_capacity(problem.spans.len() * 4 + problem.units.len() * 4);

    for span in &problem.spans {
        if span.bytes == 0 {
            continue;
        }
        if let Some(stack) = span.stack_group
            && unbuilt.contains(&stack)
        {
            continue;
        }
        let slot = SlotKey::Storage(span.storage_group);
        match span.remat_unit {
            Some(u) if drop_units[u as usize] => {
                if span.start < span.forward_end {
                    events.push((span.start, true, slot, span.bytes));
                    events.push((span.forward_end, false, slot, span.bytes));
                }
                if span.recompute_start < span.end {
                    events.push((span.recompute_start, true, slot, span.bytes));
                    events.push((span.end, false, slot, span.bytes));
                }
            }
            _ => {
                events.push((span.start, true, slot, span.bytes));
                events.push((span.end, false, slot, span.bytes));
            }
        }
    }

    for (u, unit) in problem.units.iter().enumerate() {
        if !drop_units[u] {
            continue;
        }
        if let Some((s_start, s_end, s_bytes)) = unit.recompute_scratch
            && s_bytes > 0
            && s_start < s_end
        {
            let slot = SlotKey::Scratch(u);
            events.push((s_start, true, slot, s_bytes));
            events.push((s_end, false, slot, s_bytes));
        }
        for &(sg, e_start, e_end, e_bytes) in &unit.required_when_dropped {
            if e_bytes > 0 && e_start < e_end {
                let slot = SlotKey::Storage(sg);
                events.push((e_start, true, slot, e_bytes));
                events.push((e_end, false, slot, e_bytes));
            }
        }
    }

    events.sort_unstable();

    let mut active: BTreeMap<SlotKey, BTreeMap<u64, u32>> = BTreeMap::new();
    let mut live: u128 = 0;
    let mut peak: u128 = 0;
    let mut peak_time: u32 = 0;
    let mut violated_times: Vec<u32> = Vec::new();

    let mut i = 0;
    while i < events.len() {
        let t = events[i].0;
        while i < events.len() && events[i].0 == t {
            let (_, is_start, slot, bytes) = events[i];
            let sizes = active.entry(slot).or_default();
            let before = sizes.keys().next_back().copied().unwrap_or(0);
            if is_start {
                *sizes.entry(bytes).or_insert(0) += 1;
            } else if let Some(cnt) = sizes.get_mut(&bytes) {
                if *cnt <= 1 {
                    sizes.remove(&bytes);
                } else {
                    *cnt -= 1;
                }
            }
            let after = sizes.keys().next_back().copied().unwrap_or(0);
            if after >= before {
                live += u128::from(after - before);
            } else {
                live -= u128::from(before - after);
            }
            i += 1;
        }
        if live > peak {
            peak = live;
            peak_time = t;
        }
        if let Some(budget) = budget_for_violations
            && live > u128::from(budget)
        {
            violated_times.push(t);
        }
    }

    (
        PeakEvaluation {
            peak_bytes: peak as u64,
            peak_time,
            recompute_cost: exact_recompute_cost(&problem.units, drop_units),
        },
        violated_times,
    )
}

pub(crate) fn evaluate_peak_validated(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    drop_units: &[bool],
) -> PeakEvaluation {
    sweep_live_profile(problem, eligibility, drop_units, None).0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CutEventKind {
    KeptEnd,
    StackEnd,
    DroppedEnd,
    KeptStart,
    StackStart,
    DroppedStart,
    Query,
}

fn dec_count(map: &mut BTreeMap<usize, u32>, key: usize) {
    if let Some(cnt) = map.get_mut(&key) {
        if *cnt <= 1 {
            map.remove(&key);
        } else {
            *cnt -= 1;
        }
    }
}

/// Incrementally extracts all distinct sound cover cuts across EVERY violated time point in
/// `O((M + Q) log (M + Q) + sum |cut|)` where `M` counts ONLY controllable remat/stack/dropped
/// intervals (never scanning fixed long-lived buffers!).
pub(crate) fn extract_violated_cover_cuts(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    drop_units: &[bool],
    violated_times: &[u32],
) -> Vec<CoverCut> {
    if violated_times.is_empty() {
        return Vec::new();
    }
    let mut queries = violated_times.to_vec();
    queries.sort_unstable();
    queries.dedup();

    let unbuilt = unbuilt_stacks(eligibility, drop_units);
    // Map eligible stack id -> compact index into `stack_kept_units`.
    let mut stack_ids: BTreeMap<u32, usize> = BTreeMap::new();
    let mut stack_kept_units: Vec<Vec<usize>> = Vec::new();
    for (&st, units) in &eligibility.eligible {
        if unbuilt.contains(&st) {
            continue;
        }
        let kept: Vec<usize> = units.iter().copied().filter(|&u| !drop_units[u]).collect();
        if !kept.is_empty() {
            let idx = stack_kept_units.len();
            stack_ids.insert(st, idx);
            stack_kept_units.push(kept);
        }
    }

    let mut events: Vec<(u32, CutEventKind, usize)> = Vec::new();
    for span in &problem.spans {
        if span.bytes == 0 {
            continue;
        }
        if let Some(st) = span.stack_group
            && unbuilt.contains(&st)
        {
            continue;
        }
        let dropped_self = span.remat_unit.is_some_and(|u| drop_units[u as usize]);
        if let Some(u) = span.remat_unit
            && !dropped_self
            && span.forward_end < span.recompute_start
        {
            events.push((span.forward_end, CutEventKind::KeptStart, u as usize));
            events.push((span.recompute_start, CutEventKind::KeptEnd, u as usize));
        }
        if let Some(st) = span.stack_group
            && let Some(&st_idx) = stack_ids.get(&st)
        {
            if dropped_self {
                if span.start < span.forward_end {
                    events.push((span.start, CutEventKind::StackStart, st_idx));
                    events.push((span.forward_end, CutEventKind::StackEnd, st_idx));
                }
                if span.recompute_start < span.end {
                    events.push((span.recompute_start, CutEventKind::StackStart, st_idx));
                    events.push((span.end, CutEventKind::StackEnd, st_idx));
                }
            } else {
                events.push((span.start, CutEventKind::StackStart, st_idx));
                events.push((span.end, CutEventKind::StackEnd, st_idx));
            }
        }
    }
    for (u, unit) in problem.units.iter().enumerate() {
        if !drop_units[u] {
            continue;
        }
        if let Some((s_start, s_end, s_bytes)) = unit.recompute_scratch
            && s_bytes > 0
            && s_start < s_end
        {
            events.push((s_start, CutEventKind::DroppedStart, u));
            events.push((s_end, CutEventKind::DroppedEnd, u));
        }
        for &(_, e_start, e_end, e_bytes) in &unit.required_when_dropped {
            if e_bytes > 0 && e_start < e_end {
                events.push((e_start, CutEventKind::DroppedStart, u));
                events.push((e_end, CutEventKind::DroppedEnd, u));
            }
        }
    }
    for &t in &queries {
        events.push((t, CutEventKind::Query, 0));
    }
    events.sort_unstable();

    let mut active_kept: BTreeMap<usize, u32> = BTreeMap::new();
    let mut active_stacks: BTreeMap<usize, u32> = BTreeMap::new();
    let mut active_dropped: BTreeMap<usize, u32> = BTreeMap::new();
    let mut unique_cuts: BTreeSet<CoverCut> = BTreeSet::new();

    for (_, kind, idx) in events {
        match kind {
            CutEventKind::KeptEnd => dec_count(&mut active_kept, idx),
            CutEventKind::StackEnd => dec_count(&mut active_stacks, idx),
            CutEventKind::DroppedEnd => dec_count(&mut active_dropped, idx),
            CutEventKind::KeptStart => *active_kept.entry(idx).or_insert(0) += 1,
            CutEventKind::StackStart => *active_stacks.entry(idx).or_insert(0) += 1,
            CutEventKind::DroppedStart => *active_dropped.entry(idx).or_insert(0) += 1,
            CutEventKind::Query => {
                let mut kept_units: BTreeSet<usize> = active_kept.keys().copied().collect();
                for &st_idx in active_stacks.keys() {
                    for &u in &stack_kept_units[st_idx] {
                        kept_units.insert(u);
                    }
                }
                let cut = CoverCut {
                    kept_units: kept_units.into_iter().collect(),
                    scratch_units: active_dropped.keys().copied().collect(),
                };
                if !cut.kept_units.is_empty() || !cut.scratch_units.is_empty() {
                    unique_cuts.insert(cut);
                }
            }
        }
    }
    unique_cuts.into_iter().collect()
}
