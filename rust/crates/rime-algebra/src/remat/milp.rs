//! Incremental `O(N log N)` sweep-line MILP builder (zero rescanning of long-lived fixed
//! buffers), unbounded distinct-cover-cut refinement loop, strict relative objective & exact
//! integer-feasibility verification, and sound independent optimality certification (outward-
//! rounded LP weak duality with zero tolerance promotion + exact `ExactSum` branch-and-bound)
//! (`rime_algebra::remat::milp`).

use std::collections::{BTreeMap, BTreeSet};

use rime_facts::exact::ExactSum;

use crate::milp::{MilpError, MilpOptionValue, MilpOracle, MilpProblem, MilpProposal};

use super::cert::{
    CertOutcome, InfeasCheck, check_oracle_infeasible_claim, refute_by_single_undrop,
    verify_lp_weak_duality_lb_sound, verify_or_refute_bnb,
};
use super::sweep::{
    CoverCut, exact_recompute_sum, extract_violated_cover_cuts, sweep_live_profile,
};
use super::{
    RematError, RematPlan, RematProblem, StackEligibility, compute_stack_eligibility,
    has_drop_increasing_memory, validate_problem,
};

const INTEGRALITY_TOL: f64 = 1e-5;
const OBJECTIVE_REL_TOL: f64 = 1e-6;
const ZERO_OBJECTIVE_ABS_TOL: f64 = 1e-15;
/// Conservative scaled budget relaxation so floating-point rounding in MILP row sums never
/// excludes an exact-budget integer feasible solution; exact integer feasibility is always
/// enforced by `sweep_live_profile` and exact `CoverCut` refinement.
const BUDGET_ROW_SLACK: f64 = 1e-11;

#[derive(Default)]
struct CsrBuilder {
    row_data: Vec<f64>,
    row_indices: Vec<i32>,
    row_indptr: Vec<i32>,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
}

impl CsrBuilder {
    fn new() -> Self {
        Self {
            row_data: Vec::new(),
            row_indices: Vec::new(),
            row_indptr: vec![0],
            row_lower: Vec::new(),
            row_upper: Vec::new(),
        }
    }

    fn push_row(&mut self, terms: &[(usize, f64)], lower: f64, upper: f64) {
        let mut combined: BTreeMap<usize, f64> = BTreeMap::new();
        for &(col, coeff) in terms {
            if coeff != 0.0 {
                *combined.entry(col).or_insert(0.0) += coeff;
            }
        }
        for (col, coeff) in combined {
            if coeff != 0.0 {
                self.row_indices.push(col as i32);
                self.row_data.push(coeff);
            }
        }
        self.row_indptr.push(self.row_data.len() as i32);
        self.row_lower.push(lower);
        self.row_upper.push(upper);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum VarPolarity {
    /// Active iff `x[col] == 0` (indicator `1 - x[col]`).
    NotVar(usize),
    /// Active iff `x[col] == 1` (indicator `x[col]`).
    WhenVar(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SegMode {
    Fixed,
    Var(VarPolarity),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SweepEventKind {
    SpanEnd,
    ScratchEnd,
    SpanStart,
    ScratchStart,
}

#[derive(Default)]
struct GroupActive {
    fixed: BTreeMap<u64, u32>,
    vars: BTreeMap<VarPolarity, BTreeMap<u64, u32>>,
    /// Multiset of per-variable maximum bytes across `vars` for O(1) `max_possible` lookup.
    var_maxes: BTreeMap<u64, u32>,
}

impl GroupActive {
    fn is_empty(&self) -> bool {
        self.fixed.is_empty() && self.vars.is_empty()
    }

    fn fixed_max(&self) -> u64 {
        self.fixed.keys().next_back().copied().unwrap_or(0)
    }

    fn vars_max(&self) -> u64 {
        self.var_maxes.keys().next_back().copied().unwrap_or(0)
    }

    fn max_possible(&self) -> u64 {
        self.fixed_max().max(self.vars_max())
    }

    fn has_active_var_above_fixed(&self) -> bool {
        self.vars_max() > self.fixed_max()
    }

    fn bump_var_max(&mut self, old: Option<u64>, new: Option<u64>) {
        if old == new {
            return;
        }
        if let Some(o) = old
            && let Some(cnt) = self.var_maxes.get_mut(&o)
        {
            if *cnt <= 1 {
                self.var_maxes.remove(&o);
            } else {
                *cnt -= 1;
            }
        }
        if let Some(n) = new {
            *self.var_maxes.entry(n).or_insert(0) += 1;
        }
    }

    fn add(&mut self, mode: SegMode, bytes: u64) {
        match mode {
            SegMode::Fixed => {
                *self.fixed.entry(bytes).or_insert(0) += 1;
            }
            SegMode::Var(vp) => {
                let entry = self.vars.entry(vp).or_default();
                let old_m = entry.keys().next_back().copied();
                *entry.entry(bytes).or_insert(0) += 1;
                let new_m = entry.keys().next_back().copied();
                self.bump_var_max(old_m, new_m);
            }
        }
    }

    fn remove(&mut self, mode: SegMode, bytes: u64) {
        match mode {
            SegMode::Fixed => {
                if let Some(cnt) = self.fixed.get_mut(&bytes) {
                    if *cnt <= 1 {
                        self.fixed.remove(&bytes);
                    } else {
                        *cnt -= 1;
                    }
                }
            }
            SegMode::Var(vp) => {
                let (old_m, new_m, empty) = if let Some(m) = self.vars.get_mut(&vp) {
                    let old_m = m.keys().next_back().copied();
                    if let Some(cnt) = m.get_mut(&bytes) {
                        if *cnt <= 1 {
                            m.remove(&bytes);
                        } else {
                            *cnt -= 1;
                        }
                    }
                    let new_m = m.keys().next_back().copied();
                    (old_m, new_m, m.is_empty())
                } else {
                    (None, None, false)
                };
                if empty {
                    self.vars.remove(&vp);
                }
                self.bump_var_max(old_m, new_m);
            }
        }
    }
}

struct BuiltRematMilp {
    problem: MilpProblem,
    stack_vars: Vec<(u32, usize)>,
}

/// Builds the exact MILP for `problem` using an incremental `O(N log N)` event sweep:
/// - Maintains `max_possible`, `fixed_only_bytes`, and `variable_groups` incrementally on every
///   event in `O(log G)` time, so timestamps below budget skip in `O(1)` and emitted rows inspect
///   ONLY active variable groups (zero `Θ(N²)` rescan of fixed long-lived buffers!).
fn build_remat_milp(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    cuts: &BTreeSet<CoverCut>,
) -> Result<BuiltRematMilp, u64> {
    let num_units = problem.units.len();
    let stack_list: Vec<(u32, &Vec<usize>)> = eligibility
        .eligible
        .iter()
        .map(|(&s, us)| (s, us))
        .collect();
    let stack_var_map: BTreeMap<u32, usize> = stack_list
        .iter()
        .enumerate()
        .map(|(i, &(st, _))| (st, num_units + i))
        .collect();
    let stack_vars: Vec<(u32, usize)> = stack_list
        .iter()
        .enumerate()
        .map(|(i, &(st, _))| (st, num_units + i))
        .collect();

    let mut cost_vec: Vec<f64> = Vec::with_capacity(num_units + stack_list.len());
    let mut integrality: Vec<u8> = Vec::with_capacity(num_units + stack_list.len());
    let mut var_lower: Vec<f64> = Vec::with_capacity(num_units + stack_list.len());
    let mut var_upper: Vec<f64> = Vec::with_capacity(num_units + stack_list.len());

    for unit in &problem.units {
        cost_vec.push(unit.recompute_cost);
        integrality.push(1);
        var_lower.push(0.0);
        var_upper.push(1.0);
    }
    for _ in &stack_list {
        cost_vec.push(0.0);
        integrality.push(1);
        var_lower.push(0.0);
        var_upper.push(1.0);
    }

    let mut csr = CsrBuilder::new();

    // 1. Dependency implications: `drop[a] => drop[b]` <=> `d_b - d_a >= 0`.
    for &(a, b) in &problem.dependencies {
        if a != b {
            csr.push_row(&[(b as usize, 1.0), (a as usize, -1.0)], 0.0, f64::INFINITY);
        }
    }

    // 2. Stack unbuilt linearization: `z_s = AND_{u in S} d_u`.
    for (i, &(_, units)) in stack_list.iter().enumerate() {
        let z_col = num_units + i;
        for &u in units {
            csr.push_row(&[(u, 1.0), (z_col, -1.0)], 0.0, f64::INFINITY);
        }
        let mut terms: Vec<(usize, f64)> = units.iter().map(|&u| (u, 1.0)).collect();
        terms.push((z_col, -1.0));
        csr.push_row(&terms, f64::NEG_INFINITY, (units.len() - 1) as f64);
    }

    // 3. Decompose spans, producer-input extensions, and scratches into constant-mode segments.
    let mut events: Vec<(u32, SweepEventKind, u32, SegMode, u64)> =
        Vec::with_capacity(problem.spans.len() * 6 + problem.units.len() * 4);

    for span in &problem.spans {
        if span.bytes == 0 {
            continue;
        }
        let stack_col = span
            .stack_group
            .and_then(|st| stack_var_map.get(&st).copied());
        let base_mode = match stack_col {
            Some(col) => SegMode::Var(VarPolarity::NotVar(col)),
            None => SegMode::Fixed,
        };
        if let Some(u) = span.remat_unit {
            if span.start < span.forward_end {
                events.push((
                    span.start,
                    SweepEventKind::SpanStart,
                    span.storage_group,
                    base_mode,
                    span.bytes,
                ));
                events.push((
                    span.forward_end,
                    SweepEventKind::SpanEnd,
                    span.storage_group,
                    base_mode,
                    span.bytes,
                ));
            }
            if span.forward_end < span.recompute_start {
                let gap_mode = SegMode::Var(VarPolarity::NotVar(u as usize));
                events.push((
                    span.forward_end,
                    SweepEventKind::SpanStart,
                    span.storage_group,
                    gap_mode,
                    span.bytes,
                ));
                events.push((
                    span.recompute_start,
                    SweepEventKind::SpanEnd,
                    span.storage_group,
                    gap_mode,
                    span.bytes,
                ));
            }
            if span.recompute_start < span.end {
                events.push((
                    span.recompute_start,
                    SweepEventKind::SpanStart,
                    span.storage_group,
                    base_mode,
                    span.bytes,
                ));
                events.push((
                    span.end,
                    SweepEventKind::SpanEnd,
                    span.storage_group,
                    base_mode,
                    span.bytes,
                ));
            }
        } else {
            events.push((
                span.start,
                SweepEventKind::SpanStart,
                span.storage_group,
                base_mode,
                span.bytes,
            ));
            events.push((
                span.end,
                SweepEventKind::SpanEnd,
                span.storage_group,
                base_mode,
                span.bytes,
            ));
        }
    }

    for (u, unit) in problem.units.iter().enumerate() {
        if let Some((s_start, s_end, s_bytes)) = unit.recompute_scratch
            && s_bytes > 0
            && s_start < s_end
        {
            events.push((
                s_start,
                SweepEventKind::ScratchStart,
                u as u32,
                SegMode::Fixed,
                s_bytes,
            ));
            events.push((
                s_end,
                SweepEventKind::ScratchEnd,
                u as u32,
                SegMode::Fixed,
                s_bytes,
            ));
        }
        let drop_mode = SegMode::Var(VarPolarity::WhenVar(u));
        for &(sg, e_start, e_end, e_bytes) in &unit.required_when_dropped {
            if e_bytes > 0 && e_start < e_end {
                events.push((e_start, SweepEventKind::SpanStart, sg, drop_mode, e_bytes));
                events.push((e_end, SweepEventKind::SpanEnd, sg, drop_mode, e_bytes));
            }
        }
    }

    events.sort_unstable();

    let scale = problem.memory_budget_bytes.max(1) as f64;
    let inv_scale = 1.0 / scale;
    let budget_u128 = u128::from(problem.memory_budget_bytes);

    let mut active_groups: BTreeMap<u32, GroupActive> = BTreeMap::new();
    let mut variable_groups: BTreeSet<u32> = BTreeSet::new();
    let mut active_scratches: BTreeMap<usize, u64> = BTreeMap::new();
    let mut max_possible: u128 = 0;
    let mut fixed_only_bytes: u128 = 0;
    let mut all_fixed_lb: u128 = 0;
    let mut max_fixed_lb: u128 = 0;

    let mut i = 0;
    while i < events.len() {
        let t = events[i].0;
        let mut saw_start = false;
        while i < events.len() && events[i].0 == t {
            let (_, kind, key, mode, bytes) = events[i];
            match kind {
                SweepEventKind::SpanEnd | SweepEventKind::SpanStart => {
                    let is_start = kind == SweepEventKind::SpanStart;
                    if is_start {
                        saw_start = true;
                    }
                    // Subtract group's previous incremental contributions in O(1).
                    if let Some(prev) = active_groups.get(&key) {
                        max_possible -= u128::from(prev.max_possible());
                        all_fixed_lb -= u128::from(prev.fixed_max());
                        if prev.has_active_var_above_fixed() {
                            variable_groups.remove(&key);
                        } else {
                            fixed_only_bytes -= u128::from(prev.fixed_max());
                        }
                    }
                    let remove_group = if is_start {
                        let g = active_groups.entry(key).or_default();
                        g.add(mode, bytes);
                        false
                    } else if let Some(g) = active_groups.get_mut(&key) {
                        g.remove(mode, bytes);
                        g.is_empty()
                    } else {
                        false
                    };
                    if remove_group {
                        active_groups.remove(&key);
                    } else if let Some(cur) = active_groups.get(&key) {
                        max_possible += u128::from(cur.max_possible());
                        all_fixed_lb += u128::from(cur.fixed_max());
                        if cur.has_active_var_above_fixed() {
                            variable_groups.insert(key);
                        } else {
                            fixed_only_bytes += u128::from(cur.fixed_max());
                        }
                    }
                }
                SweepEventKind::ScratchEnd => {
                    if let Some(sb) = active_scratches.remove(&(key as usize)) {
                        max_possible -= u128::from(sb);
                    }
                }
                SweepEventKind::ScratchStart => {
                    saw_start = true;
                    if let Some(old) = active_scratches.insert(key as usize, bytes) {
                        max_possible -= u128::from(old);
                    }
                    max_possible += u128::from(bytes);
                }
            }
            i += 1;
        }
        if !saw_start {
            continue;
        }
        if all_fixed_lb > max_fixed_lb {
            max_fixed_lb = all_fixed_lb;
        }
        if max_possible <= budget_u128 {
            continue;
        }

        // O(|variable_groups| + |active_scratches|) row emission: fixed buffers stay in O(1) sum!
        let mut const_bytes: u128 = fixed_only_bytes;
        let mut row_terms: Vec<(usize, f64)> =
            Vec::with_capacity(variable_groups.len() + active_scratches.len());

        for &g_key in &variable_groups {
            let g = &active_groups[&g_key];
            let f_max = g.fixed_max();
            let mut active_vars: Vec<(VarPolarity, u64)> = Vec::new();
            for (&vp, m) in &g.vars {
                if let Some(&b) = m.keys().next_back()
                    && b > f_max
                {
                    active_vars.push((vp, b));
                }
            }
            if active_vars.is_empty() {
                const_bytes += u128::from(f_max);
            } else if active_vars.len() == 1 {
                let (vp, b) = active_vars[0];
                let delta = ((b - f_max) as f64) * inv_scale;
                match vp {
                    VarPolarity::NotVar(col) => {
                        // `f_max + (b - f_max) * (1 - x_col) = b - (b - f_max) * x_col`.
                        const_bytes += u128::from(b);
                        row_terms.push((col, -delta));
                    }
                    VarPolarity::WhenVar(col) => {
                        // `f_max + (b - f_max) * x_col`.
                        const_bytes += u128::from(f_max);
                        row_terms.push((col, delta));
                    }
                }
            } else {
                // Exact epigraph `y >= f_max`, `y >= b * (1 - x)` or `y >= b * x`.
                let y_col = cost_vec.len();
                let max_b = active_vars.iter().map(|&(_, b)| b).max().unwrap_or(f_max);
                cost_vec.push(0.0);
                integrality.push(0);
                var_lower.push((f_max as f64) * inv_scale);
                var_upper.push((max_b as f64) * inv_scale);
                for (vp, b) in active_vars {
                    let bs = (b as f64) * inv_scale;
                    match vp {
                        VarPolarity::NotVar(col) => {
                            csr.push_row(&[(y_col, 1.0), (col, bs)], bs, f64::INFINITY);
                        }
                        VarPolarity::WhenVar(col) => {
                            csr.push_row(&[(y_col, 1.0), (col, -bs)], 0.0, f64::INFINITY);
                        }
                    }
                }
                row_terms.push((y_col, 1.0));
            }
        }
        for (&u, &sb) in &active_scratches {
            row_terms.push((u, (sb as f64) * inv_scale));
        }

        if row_terms.is_empty() {
            if const_bytes > max_fixed_lb {
                max_fixed_lb = const_bytes;
            }
            continue;
        }
        let rhs = ((budget_u128 as i128 - const_bytes as i128) as f64) * inv_scale
            + BUDGET_ROW_SLACK;
        csr.push_row(&row_terms, f64::NEG_INFINITY, rhs);
    }

    if max_fixed_lb > budget_u128 {
        return Err(max_fixed_lb as u64);
    }

    // 4. Exact integer cover cuts:
    //    `sum_{u in kept_units} d_u - sum_{v in scratch_units} d_v >= 1 - |scratch_units|`.
    for cut in cuts {
        let mut terms: Vec<(usize, f64)> =
            Vec::with_capacity(cut.kept_units.len() + cut.scratch_units.len());
        for &u in &cut.kept_units {
            terms.push((u, 1.0));
        }
        for &v in &cut.scratch_units {
            terms.push((v, -1.0));
        }
        let rhs = 1.0 - (cut.scratch_units.len() as f64);
        csr.push_row(&terms, rhs, f64::INFINITY);
    }

    Ok(BuiltRematMilp {
        problem: MilpProblem {
            width: cost_vec.len(),
            cost_vec,
            row_data: csr.row_data,
            row_indices: csr.row_indices,
            row_indptr: csr.row_indptr,
            row_lower: csr.row_lower,
            row_upper: csr.row_upper,
            integrality,
            var_lower,
            var_upper,
        },
        stack_vars,
    })
}

fn decode_and_verify_proposal(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    built: &BuiltRematMilp,
    cuts: &BTreeSet<CoverCut>,
    proposal: &MilpProposal,
) -> Result<(Vec<bool>, ExactSum, f64), RematError> {
    let milp = &built.problem;
    if proposal.col_values.len() != milp.width {
        return Err(RematError::InvalidProposal(format!(
            "oracle returned {} columns, expected {}",
            proposal.col_values.len(),
            milp.width
        )));
    }
    if !proposal.objective.is_finite() {
        return Err(RematError::InvalidProposal(format!(
            "oracle returned non-finite objective {}",
            proposal.objective
        )));
    }
    for (col, &val) in proposal.col_values.iter().enumerate() {
        if !val.is_finite() {
            return Err(RematError::InvalidProposal(format!(
                "oracle returned non-finite value {val} at column {col}"
            )));
        }
        if milp.integrality[col] != 0 {
            let r = val.round();
            if (val - r).abs() > INTEGRALITY_TOL || (r != 0.0 && r != 1.0) {
                return Err(RematError::InvalidProposal(format!(
                    "oracle binary column {col} = {val} is not integral in {{0, 1}}"
                )));
            }
        }
    }

    let num_units = problem.units.len();
    let drop_units: Vec<bool> = (0..num_units)
        .map(|u| proposal.col_values[u].round() >= 0.5)
        .collect();

    for &(a, b) in &problem.dependencies {
        if drop_units[a as usize] && !drop_units[b as usize] {
            return Err(RematError::InvalidProposal(format!(
                "oracle proposal violates dependency ({a} -> {b})"
            )));
        }
    }
    for &(stack, z_col) in &built.stack_vars {
        let z_val = proposal.col_values[z_col].round() >= 0.5;
        let expected = eligibility.eligible[&stack].iter().all(|&u| drop_units[u]);
        if z_val != expected {
            return Err(RematError::InvalidProposal(format!(
                "oracle stack indicator z[{stack}]={z_val} disagrees with unit drops ({expected})"
            )));
        }
    }
    for cut in cuts {
        let lhs: i64 = cut
            .kept_units
            .iter()
            .map(|&u| i64::from(drop_units[u]))
            .sum::<i64>()
            - cut
                .scratch_units
                .iter()
                .map(|&v| i64::from(drop_units[v]))
                .sum::<i64>();
        let rhs: i64 = 1 - (cut.scratch_units.len() as i64);
        if lhs < rhs {
            return Err(RematError::InvalidProposal(
                "oracle proposal violated a previously added exact cover cut".into(),
            ));
        }
    }

    let exact_sum = exact_recompute_sum(&problem.units, &drop_units);
    let exact_cost = exact_sum.finish();
    // Pure relative objective check when exact_cost > 0 (never admits forged 0.0 for sub-microsecond costs!).
    let tol = if exact_cost == 0.0 {
        ZERO_OBJECTIVE_ABS_TOL
    } else {
        OBJECTIVE_REL_TOL * exact_cost.abs()
    };
    if (proposal.objective - exact_cost).abs() > tol {
        return Err(RematError::InvalidProposal(format!(
            "oracle objective {} disagrees with exact recompute cost {exact_cost}",
            proposal.objective
        )));
    }

    Ok((drop_units, exact_sum, exact_cost))
}

/// Solves a [`RematProblem`] using an untrusted [`MilpOracle`] with an explicit optional
/// pure-Rust branch-and-bound verifier node budget (`None` = exact unbounded B&B verification).
pub fn plan_schedule_remat_with_budget(
    problem: &RematProblem,
    oracle: &dyn MilpOracle,
    options: &[(String, MilpOptionValue)],
    verifier_node_budget: Option<usize>,
) -> Result<RematPlan, RematError> {
    validate_problem(problem)?;
    let eligibility = compute_stack_eligibility(problem);
    let num_units = problem.units.len();

    let keep_all = vec![false; num_units];
    let (baseline_eval, _) = sweep_live_profile(problem, &eligibility, &keep_all, None);
    if baseline_eval.peak_bytes <= problem.memory_budget_bytes {
        return Ok(RematPlan {
            drop_units: keep_all,
            peak_bytes: baseline_eval.peak_bytes,
            peak_time: baseline_eval.peak_time,
            baseline_peak_bytes: baseline_eval.peak_bytes,
            recompute_cost: 0.0,
            solver_calls: 0,
            certified_optimal: true,
        });
    }

    let drop_increases = has_drop_increasing_memory(problem);
    let drop_all = vec![true; num_units];
    let (drop_all_eval, _) = sweep_live_profile(problem, &eligibility, &drop_all, None);
    if !drop_increases && drop_all_eval.peak_bytes > problem.memory_budget_bytes {
        return Err(RematError::Infeasible {
            budget_bytes: problem.memory_budget_bytes,
            min_peak_bytes: drop_all_eval.peak_bytes,
        });
    }

    let mut cuts: BTreeSet<CoverCut> = BTreeSet::new();
    let mut solver_calls = 0usize;

    loop {
        let built = match build_remat_milp(problem, &eligibility, &cuts) {
            Ok(b) => b,
            Err(fixed_lb) => {
                // `fixed_lb` is the full-sweep maximum unconditionally fixed peak across ALL times.
                // Exact global minimum iff it matches an achieved upper bound (`keep_all`/`drop_all`)
                // or `!drop_increases`; otherwise return the proved lower bound immediately (O(1)
                // without enumerating 2^U assignments!).
                let achieved_min = baseline_eval.peak_bytes.min(drop_all_eval.peak_bytes);
                if !drop_increases || fixed_lb >= achieved_min {
                    return Err(RematError::Infeasible {
                        budget_bytes: problem.memory_budget_bytes,
                        min_peak_bytes: fixed_lb,
                    });
                }
                return Err(RematError::InfeasibleLowerBound {
                    budget_bytes: problem.memory_budget_bytes,
                    lower_bound_bytes: fixed_lb,
                });
            }
        };
        solver_calls += 1;
        let proposal = match oracle.solve(&built.problem, options) {
            Ok(p) => p,
            Err(MilpError::Infeasible(msg)) => {
                // Never blindly convert an untrusted oracle's Infeasible into proved Infeasible!
                if drop_all_eval.peak_bytes <= problem.memory_budget_bytes {
                    return Err(RematError::InvalidProposal(format!(
                        "oracle claimed Infeasible ({msg}), but drop-all is feasible ({} <= {} bytes)",
                        drop_all_eval.peak_bytes, problem.memory_budget_bytes
                    )));
                }
                match check_oracle_infeasible_claim(problem, &eligibility, verifier_node_budget) {
                    InfeasCheck::FeasibleWitness(peak) => {
                        return Err(RematError::InvalidProposal(format!(
                            "oracle claimed Infeasible ({msg}), but exact verifier found feasible plan ({peak} <= {} bytes)",
                            problem.memory_budget_bytes
                        )));
                    }
                    InfeasCheck::ProvedInfeasible { min_peak_bytes } => {
                        return Err(RematError::Infeasible {
                            budget_bytes: problem.memory_budget_bytes,
                            min_peak_bytes,
                        });
                    }
                    InfeasCheck::Unresolved => {
                        return Err(RematError::Oracle(MilpError::Infeasible(msg)));
                    }
                }
            }
            Err(e) => return Err(RematError::Oracle(e)),
        };

        let (drop_units, exact_sum, exact_cost) =
            decode_and_verify_proposal(problem, &eligibility, &built, &cuts, &proposal)?;
        let (eval, violated_times) = sweep_live_profile(
            problem,
            &eligibility,
            &drop_units,
            Some(problem.memory_budget_bytes),
        );

        if eval.peak_bytes > problem.memory_budget_bytes {
            let new_cuts =
                extract_violated_cover_cuts(problem, &eligibility, &drop_units, &violated_times);
            if new_cuts.is_empty() {
                return Err(RematError::Infeasible {
                    budget_bytes: problem.memory_budget_bytes,
                    min_peak_bytes: eval.peak_bytes,
                });
            }
            let mut inserted = 0usize;
            for cut in new_cuts {
                if cuts.insert(cut) {
                    inserted += 1;
                }
            }
            if inserted == 0 {
                return Err(RematError::InvalidProposal(
                    "oracle repeated an infeasible assignment already excluded by cover cuts"
                        .into(),
                ));
            }
            continue;
        }

        // Exact-integer feasible and exact_cost matches proposal.objective.
        if exact_cost == 0.0 {
            return Ok(RematPlan {
                drop_units,
                peak_bytes: eval.peak_bytes,
                peak_time: eval.peak_time,
                baseline_peak_bytes: baseline_eval.peak_bytes,
                recompute_cost: exact_cost,
                solver_calls,
                certified_optimal: true,
            });
        }

        // 1. Fast exact 1-flip local dominance check (`ExactSum`).
        if let Some(better) =
            refute_by_single_undrop(problem, &eligibility, &drop_units, &exact_sum)
        {
            return Err(RematError::InvalidProposal(format!(
                "oracle returned suboptimal remat cost {exact_cost} (feasible cheaper plan exists at cost {better})"
            )));
        }

        // 2. Sound outward-rounded LP weak-duality check (strict `>= exact_cost`, ZERO tolerance!).
        let mut certified_optimal = false;
        if let Ok(Some(lp)) = oracle.solve_lp(&built.problem, options)
            && let Some(lb) = verify_lp_weak_duality_lb_sound(&built.problem, &lp.row_duals)
            && lb >= exact_cost
        {
            certified_optimal = true;
        }

        // 3. Exact `ExactSum` branch-and-bound refuter/prover (respecting explicit caller budget).
        if !certified_optimal {
            match verify_or_refute_bnb(
                problem,
                &eligibility,
                &exact_sum,
                baseline_eval.peak_time,
                baseline_eval.peak_bytes,
                verifier_node_budget,
            ) {
                (CertOutcome::CertifiedOptimal, _) => {
                    certified_optimal = true;
                }
                (CertOutcome::RefutedSuboptimal, Some(better)) => {
                    return Err(RematError::InvalidProposal(format!(
                        "oracle returned suboptimal remat cost {exact_cost} (exact verifier found feasible cost {better})"
                    )));
                }
                _ => {}
            }
        }

        return Ok(RematPlan {
            drop_units,
            peak_bytes: eval.peak_bytes,
            peak_time: eval.peak_time,
            baseline_peak_bytes: baseline_eval.peak_bytes,
            recompute_cost: exact_cost,
            solver_calls,
            certified_optimal,
        });
    }
}

/// Solves a [`RematProblem`] using an untrusted [`MilpOracle`] with exact pure-Rust optimality
/// verification (unbounded B&B when LP weak duality has an integrality gap; use
/// [`plan_schedule_remat_with_budget`] to specify an explicit verifier node budget on very large
/// instances).
pub fn plan_schedule_remat(
    problem: &RematProblem,
    oracle: &dyn MilpOracle,
    options: &[(String, MilpOptionValue)],
) -> Result<RematPlan, RematError> {
    plan_schedule_remat_with_budget(problem, oracle, options, None)
}

