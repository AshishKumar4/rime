//! Pure-Rust exact optimality & infeasibility certificate verifier (`rime_algebra::remat::cert`).
//!
//! Shared cleanly between MILP schedule planning ([`super::milp`]) and replay-aware DAG planning
//! ([`super::dag_plan`]):
//! - Outward-rounded weak LP duality check (`verify_lp_weak_duality_lb_sound`, zero tolerance
//!   promotion).
//! - Exact `u128` dyadic density ordering (`cmp_exact_cost_density`).
//! - Sound residual-capacity + exact `k_min`-cardinality + outward-rounded Dantzig knapsack
//!   pruning (`PeakCapacityBound`) with explicit capacity-pruned lower bounds.
//! - Exact `ExactSum` branch-and-bound refutation/certification (`verify_or_refute_bnb`) and
//!   oracle-infeasibility refutation (`check_oracle_infeasible_claim`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use rime_facts::exact::ExactSum;

use crate::extract::cmp_sums;
use crate::milp::MilpProblem;

use super::sweep::{exact_recompute_sum, sweep_live_profile};
use super::{RematProblem, StackEligibility, has_drop_increasing_memory};

/// Computes `a * b` together with a guaranteed upper bound on its IEEE-754 rounding error,
/// subtracting `f64::EPSILON * |fl(a*b)| + f64::MIN_POSITIVE` so floating-point rounding can NEVER
/// inflate a dual lower bound above the true mathematical real value.
#[inline]
fn mul_lo(a: f64, b: f64) -> Option<(f64, f64)> {
    let p = a * b;
    if !p.is_finite() {
        return None;
    }
    let err = f64::EPSILON * p.abs() + f64::MIN_POSITIVE;
    Some((p, err))
}

/// Computes a mathematically sound outward-rounded weak LP dual lower bound on `milp` from an
/// untrusted `row_duals` vector returned by `MilpOracle::solve_lp`.
///
/// Every rounding error is strictly subtracted downward (zero tolerance promotion), so comparing
/// `certified_lb >= exact_cost` with NO tolerance slack NEVER falsely certifies a suboptimal plan.
pub(crate) fn verify_lp_weak_duality_lb_sound(
    milp: &MilpProblem,
    row_duals: &[f64],
) -> Option<f64> {
    let m = milp.row_lower.len();
    if row_duals.len() != m {
        return None;
    }
    let mut y = vec![0.0f64; m];
    let mut lb = ExactSum::new();
    let mut total_err = ExactSum::new();

    for i in 0..m {
        let raw = row_duals[i];
        if !raw.is_finite() {
            return None;
        }
        let lo = milp.row_lower[i];
        let hi = milp.row_upper[i];
        let yi = match (lo.is_finite(), hi.is_finite()) {
            (true, false) => raw.max(0.0),
            (false, true) => raw.min(0.0),
            (true, true) => raw,
            (false, false) => 0.0,
        };
        y[i] = yi;
        if yi > 0.0 {
            let (p, e) = mul_lo(yi, lo)?;
            lb.add(p);
            total_err.add(e);
        } else if yi < 0.0 {
            let (p, e) = mul_lo(yi, hi)?;
            lb.add(p);
            total_err.add(e);
        }
    }

    let mut col_at_y: Vec<ExactSum> = (0..milp.width).map(|_| ExactSum::new()).collect();
    let mut col_prod_err: Vec<ExactSum> = (0..milp.width).map(|_| ExactSum::new()).collect();
    for (i, &yi) in y.iter().enumerate() {
        if yi == 0.0 {
            continue;
        }
        let start = milp.row_indptr[i] as usize;
        let end = milp.row_indptr[i + 1] as usize;
        for k in start..end {
            let col = milp.row_indices[k] as usize;
            let (p, e) = mul_lo(yi, milp.row_data[k])?;
            col_at_y[col].add(p);
            col_prod_err[col].add(e);
        }
    }

    for j in 0..milp.width {
        let mut rc_sum = ExactSum::new();
        rc_sum.add(milp.cost_vec[j]);
        rc_sum.add(-col_at_y[j].finish());
        let rc = rc_sum.finish();
        let rc_err =
            col_prod_err[j].finish() + f64::EPSILON * (rc.abs() + col_at_y[j].finish().abs());
        let (lo_j, hi_j) = (milp.var_lower[j], milp.var_upper[j]);
        if !lo_j.is_finite() || !hi_j.is_finite() {
            return None;
        }
        if rc > 0.0 {
            let (p, e) = mul_lo(rc, lo_j)?;
            lb.add(p);
            total_err.add(e);
        } else if rc < 0.0 {
            let (p, e) = mul_lo(rc, hi_j)?;
            lb.add(p);
            total_err.add(e);
        }
        let bound_mag = lo_j.abs().max(hi_j.abs());
        let (_, e_rc) = mul_lo(rc_err, bound_mag)?;
        total_err.add(rc_err * bound_mag + e_rc);
    }

    let raw_lb = lb.finish();
    let err_upper = total_err.finish() + f64::EPSILON * raw_lb.abs() + f64::MIN_POSITIVE;
    let certified = raw_lb - err_upper;
    certified.is_finite().then_some(certified)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CertOutcome {
    CertifiedOptimal,
    RefutedSuboptimal,
    Unresolved,
}

/// Checks if un-dropping any dropped unit (along with its transitive dependents) stays feasible
/// with STRICTLY lower exact `ExactSum` cost (`O(U * N log N)`).
pub(crate) fn refute_by_single_undrop(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    drop_units: &[bool],
    incumbent_sum: &ExactSum,
) -> Option<f64> {
    let n = problem.units.len();
    let mut rev_deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in &problem.dependencies {
        if a != b {
            rev_deps[b as usize].push(a as usize);
        }
    }

    for u in 0..n {
        if !drop_units[u] {
            continue;
        }
        let mut cand = drop_units.to_vec();
        let mut stack = vec![u];
        while let Some(v) = stack.pop() {
            if !cand[v] {
                continue;
            }
            cand[v] = false;
            for &pred in &rev_deps[v] {
                if cand[pred] {
                    stack.push(pred);
                }
            }
        }
        let cand_sum = exact_recompute_sum(&problem.units, &cand);
        if cmp_sums(&cand_sum, incumbent_sum) == Ordering::Less {
            let (ev, _) = sweep_live_profile(problem, eligibility, &cand, None);
            if ev.peak_bytes <= problem.memory_budget_bytes {
                return Some(cand_sum.finish());
            }
        }
    }
    None
}

/// Exact zero-rounding comparison of non-negative dyadic ratios `cost_a / save_a` vs
/// `cost_b / save_b` where `cost_a, cost_b` are finite non-negative IEEE-754 `f64` values and
/// `save_a, save_b > 0` fit in `u64`.
pub(crate) fn cmp_exact_cost_density(
    cost_a: f64,
    save_a: u128,
    cost_b: f64,
    save_b: u128,
) -> Ordering {
    fn decompose(c: f64) -> Option<(u64, i32)> {
        if c == 0.0 {
            return None;
        }
        let bits = c.to_bits();
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        if raw_exp == 0 {
            Some((frac, -1074))
        } else {
            Some((frac | (1u64 << 52), raw_exp - 1075))
        }
    }
    match (decompose(cost_a), decompose(cost_b)) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some((ma, ea)), Some((mb, eb))) => {
            let lhs = u128::from(ma) * save_b;
            let rhs = u128::from(mb) * save_a;
            let shift_a = lhs.trailing_zeros();
            let shift_b = rhs.trailing_zeros();
            let na = lhs >> shift_a;
            let nb = rhs >> shift_b;
            let top_a = ea + (shift_a as i32) + (127 - na.leading_zeros() as i32);
            let top_b = eb + (shift_b as i32) + (127 - nb.leading_zeros() as i32);
            top_a.cmp(&top_b).then_with(|| {
                let norm_a = na << na.leading_zeros();
                let norm_b = nb << nb.leading_zeros();
                norm_a.cmp(&norm_b)
            })
        }
    }
}

/// Precomputed sound single-window capacity bound (sound unconditionally even when units carry
/// `recompute_scratch` or `required_when_dropped`, because ignoring extra positive drop
/// allocations can ONLY relax the peak constraint!).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PeakCapacityBound {
    pub(crate) budget_bytes: u64,
    pub(crate) need_total: u128,
    pub(crate) max_save: Vec<u128>,
}

impl PeakCapacityBound {
    /// Returns `Some(lower_bound_bytes)` (`> budget_bytes`) iff even dropping EVERY remaining
    /// undecided unit cannot cover `need_total` at this window.
    pub(crate) fn capacity_infeasible_lower_bound(&self, assign: &[Option<bool>]) -> Option<u64> {
        if self.need_total == 0 {
            return None;
        }
        let max_attainable: u128 = assign
            .iter()
            .enumerate()
            .filter_map(|(u, &st)| (st != Some(false)).then_some(self.max_save[u]))
            .sum();
        if max_attainable < self.need_total {
            let deficit = self.need_total - max_attainable;
            Some(
                self.budget_bytes
                    .saturating_add(deficit.min(u128::from(u64::MAX)) as u64),
            )
        } else {
            None
        }
    }

    /// Returns `true` iff `assign` cannot strictly beat `incumbent_sum` (either remaining capacity
    /// cannot reach `need_total`, OR exact `k_min`-cardinality `ExactSum` bound OR outward-rounded
    /// Dantzig fractional knapsack bound already reaches `incumbent_sum`).
    pub(crate) fn can_prune_costs(
        &self,
        unit_costs: &[f64],
        assign: &[Option<bool>],
        committed_sum: &ExactSum,
        incumbent_sum: &ExactSum,
    ) -> bool {
        if self.need_total == 0 {
            return false;
        }
        let mut already_saved: u128 = 0;
        let mut avail_saves: Vec<u128> = Vec::new();
        let mut avail_costs: Vec<f64> = Vec::new();
        let mut avail_pairs: Vec<(f64, u128)> = Vec::new();
        let mut total_avail: u128 = 0;

        for (u, &state) in assign.iter().enumerate() {
            let s = self.max_save[u];
            if s == 0 {
                continue;
            }
            match state {
                Some(true) => already_saved += s,
                Some(false) => {}
                None => {
                    total_avail += s;
                    avail_saves.push(s);
                    let c = unit_costs[u];
                    avail_costs.push(c);
                    avail_pairs.push((c, s));
                }
            }
        }
        if already_saved >= self.need_total {
            return false;
        }
        let rem_need = self.need_total - already_saved;
        if total_avail < rem_need {
            return true;
        }

        // 1. Exact integer cardinality lower bound (`k_min` smallest costs via `ExactSum`).
        avail_saves.sort_unstable_by(|a, b| b.cmp(a));
        let mut acc_save: u128 = 0;
        let mut k_min: usize = 0;
        for &s in &avail_saves {
            acc_save += s;
            k_min += 1;
            if acc_save >= rem_need {
                break;
            }
        }
        avail_costs.sort_unstable_by(|a, b| a.total_cmp(b));
        let mut card_lb = *committed_sum;
        for &c in avail_costs.iter().take(k_min) {
            card_lb.add(c);
        }
        if cmp_sums(&card_lb, incumbent_sum) != Ordering::Less {
            return true;
        }

        // 2. Exact-ratio-ordered Dantzig fractional knapsack lower bound.
        avail_pairs.sort_unstable_by(|&(cost_a, save_a), &(cost_b, save_b)| {
            cmp_exact_cost_density(cost_a, save_a, cost_b, save_b)
        });
        let mut dantzig_lb = *committed_sum;
        let mut rem = rem_need;
        for (c, w) in avail_pairs {
            if rem == 0 {
                break;
            }
            if w <= rem {
                dantzig_lb.add(c);
                rem -= w;
            } else {
                let ratio = (rem as f64) / (w as f64);
                let frac_lo =
                    (c * ratio * (1.0 - 8.0 * f64::EPSILON) - f64::MIN_POSITIVE).max(0.0);
                dantzig_lb.add(frac_lo);
                break;
            }
        }
        cmp_sums(&dantzig_lb, incumbent_sum) != Ordering::Less
    }

    pub(crate) fn build(
        problem: &RematProblem,
        eligibility: &StackEligibility,
        t_peak: u32,
        keep_all_peak: u64,
    ) -> Self {
        let n = problem.units.len();
        let need_total = u128::from(keep_all_peak.saturating_sub(problem.memory_budget_bytes));
        let mut max_save = vec![0u128; n];
        let mut group_max: BTreeMap<u32, u64> = BTreeMap::new();
        let mut group_fixed: BTreeMap<u32, u64> = BTreeMap::new();
        let mut group_units: BTreeMap<u32, BTreeSet<usize>> = BTreeMap::new();
        for span in &problem.spans {
            if span.bytes == 0 || t_peak < span.start || t_peak >= span.end {
                continue;
            }
            let gm = group_max.entry(span.storage_group).or_insert(0);
            *gm = (*gm).max(span.bytes);

            let is_gap_droppable = span.remat_unit.is_some()
                && t_peak >= span.forward_end
                && t_peak < span.recompute_start;
            let stack_units = span
                .stack_group
                .and_then(|st| eligibility.eligible.get(&st));

            if !is_gap_droppable && stack_units.is_none() {
                let gf = group_fixed.entry(span.storage_group).or_insert(0);
                *gf = (*gf).max(span.bytes);
            } else {
                let entry = group_units.entry(span.storage_group).or_default();
                if let Some(u) = span.remat_unit
                    && is_gap_droppable
                {
                    entry.insert(u as usize);
                }
                if let Some(us) = stack_units {
                    for &u in us {
                        entry.insert(u);
                    }
                }
            }
        }
        for (sg, units) in group_units {
            let gm = group_max.get(&sg).copied().unwrap_or(0);
            let gf = group_fixed.get(&sg).copied().unwrap_or(0);
            let reducible = u128::from(gm.saturating_sub(gf));
            if reducible > 0 {
                for u in units {
                    max_save[u] += reducible;
                }
            }
        }
        Self {
            budget_bytes: problem.memory_budget_bytes,
            need_total,
            max_save,
        }
    }

    fn can_prune(
        &self,
        problem: &RematProblem,
        assign: &[Option<bool>],
        committed_sum: &ExactSum,
        incumbent_sum: &ExactSum,
    ) -> bool {
        let costs: Vec<f64> = problem.units.iter().map(|u| u.recompute_cost).collect();
        self.can_prune_costs(&costs, assign, committed_sum, incumbent_sum)
    }
}

/// Pure-Rust exact `ExactSum` branch-and-bound optimality prover / refuter with sound
/// single-timestamp residual-capacity, `k_min`-cardinality, and outward-rounded Dantzig knapsack
/// pruning (certifying 64+ homogeneous layers at node 1 in microseconds with zero silent cap).
pub(crate) fn verify_or_refute_bnb(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    incumbent_sum: &ExactSum,
    baseline_peak_time: u32,
    baseline_peak_bytes: u64,
    node_budget: Option<usize>,
) -> (CertOutcome, Option<f64>) {
    let n = problem.units.len();
    if n == 0 {
        return (CertOutcome::CertifiedOptimal, None);
    }
    let drop_increases = has_drop_increasing_memory(problem);
    let cap_bound =
        PeakCapacityBound::build(problem, eligibility, baseline_peak_time, baseline_peak_bytes);

    let mut fwd_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut bwd_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in &problem.dependencies {
        if a != b {
            fwd_adj[a as usize].push(b as usize);
            bwd_adj[b as usize].push(a as usize);
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        problem.units[b]
            .recompute_cost
            .total_cmp(&problem.units[a].recompute_cost)
            .then_with(|| a.cmp(&b))
    });

    struct BnbCtx<'a> {
        problem: &'a RematProblem,
        eligibility: &'a StackEligibility,
        incumbent_sum: &'a ExactSum,
        drop_increases: bool,
        cap_bound: Option<&'a PeakCapacityBound>,
        fwd_adj: &'a [Vec<usize>],
        bwd_adj: &'a [Vec<usize>],
        order: &'a [usize],
        node_budget: Option<usize>,
        nodes: usize,
        hit_budget: bool,
        better_cost: Option<f64>,
    }

    fn propagate_and_branch(
        ctx: &mut BnbCtx<'_>,
        pos: usize,
        assign: &mut [Option<bool>],
        committed_sum: &ExactSum,
    ) {
        if ctx.better_cost.is_some() || ctx.hit_budget {
            return;
        }
        if cmp_sums(committed_sum, ctx.incumbent_sum) != Ordering::Less {
            return;
        }
        if let Some(cb) = ctx.cap_bound
            && cb.can_prune(ctx.problem, assign, committed_sum, ctx.incumbent_sum)
        {
            return;
        }
        ctx.nodes += 1;
        if let Some(cap) = ctx.node_budget
            && ctx.nodes > cap
        {
            ctx.hit_budget = true;
            return;
        }

        let mut next_pos = pos;
        while next_pos < ctx.order.len() && assign[ctx.order[next_pos]].is_some() {
            next_pos += 1;
        }
        if next_pos == ctx.order.len() {
            let drop_vec: Vec<bool> = assign.iter().map(|v| v.unwrap_or(false)).collect();
            let exact = exact_recompute_sum(&ctx.problem.units, &drop_vec);
            if cmp_sums(&exact, ctx.incumbent_sum) == Ordering::Less {
                let (ev, _) = sweep_live_profile(ctx.problem, ctx.eligibility, &drop_vec, None);
                if ev.peak_bytes <= ctx.problem.memory_budget_bytes {
                    ctx.better_cost = Some(exact.finish());
                }
            }
            return;
        }

        let u = ctx.order[next_pos];

        // Branch 1: try keeping `u` (`false`, cheaper -> finds counterexamples fastest).
        {
            let mut undo: Vec<usize> = Vec::new();
            let mut stack = vec![u];
            let mut conflict = false;
            while let Some(v) = stack.pop() {
                match assign[v] {
                    Some(true) => {
                        conflict = true;
                        break;
                    }
                    Some(false) => continue,
                    None => {
                        assign[v] = Some(false);
                        undo.push(v);
                        for &pred in &ctx.bwd_adj[v] {
                            stack.push(pred);
                        }
                    }
                }
            }
            if !conflict {
                let feasible_lower = if ctx.drop_increases {
                    true
                } else {
                    let opt_drop: Vec<bool> = assign.iter().map(|v| v.unwrap_or(true)).collect();
                    let (ev, _) =
                        sweep_live_profile(ctx.problem, ctx.eligibility, &opt_drop, None);
                    ev.peak_bytes <= ctx.problem.memory_budget_bytes
                };
                if feasible_lower {
                    propagate_and_branch(ctx, next_pos + 1, assign, committed_sum);
                }
            }
            for v in undo {
                assign[v] = None;
            }
        }

        if ctx.better_cost.is_some() || ctx.hit_budget {
            return;
        }

        // Branch 2: try dropping `u` (`true`, transitive forward deps also forced `true`).
        {
            let mut undo: Vec<usize> = Vec::new();
            let mut stack = vec![u];
            let mut conflict = false;
            let mut next_sum = *committed_sum;
            while let Some(v) = stack.pop() {
                match assign[v] {
                    Some(false) => {
                        conflict = true;
                        break;
                    }
                    Some(true) => continue,
                    None => {
                        assign[v] = Some(true);
                        undo.push(v);
                        next_sum.add(ctx.problem.units[v].recompute_cost);
                        for &succ in &ctx.fwd_adj[v] {
                            stack.push(succ);
                        }
                    }
                }
            }
            if !conflict && cmp_sums(&next_sum, ctx.incumbent_sum) == Ordering::Less {
                propagate_and_branch(ctx, next_pos + 1, assign, &next_sum);
            }
            for v in undo {
                assign[v] = None;
            }
        }
    }

    let mut ctx = BnbCtx {
        problem,
        eligibility,
        incumbent_sum,
        drop_increases,
        cap_bound: Some(&cap_bound),
        fwd_adj: &fwd_adj,
        bwd_adj: &bwd_adj,
        order: &order,
        node_budget,
        nodes: 0,
        hit_budget: false,
        better_cost: None,
    };
    let mut assign = vec![None; n];
    let zero_sum = ExactSum::new();
    propagate_and_branch(&mut ctx, 0, &mut assign, &zero_sum);

    if let Some(better) = ctx.better_cost {
        (CertOutcome::RefutedSuboptimal, Some(better))
    } else if !ctx.hit_budget {
        (CertOutcome::CertifiedOptimal, None)
    } else {
        (CertOutcome::Unresolved, None)
    }
}

pub(crate) enum InfeasCheck {
    /// Found a concrete feasible assignment proving the oracle lied about infeasibility.
    FeasibleWitness(u64),
    /// Exhaustively proved NO dependency-consistent assignment fits `budget`, with exact min peak.
    ProvedInfeasible { min_peak_bytes: u64 },
    /// Exhaustive proof exceeded verifier budget (return unverified oracle error, never fake min).
    Unresolved,
}

/// Checks an untrusted oracle's `MilpError::Infeasible` claim when `drop_increases == true`.
pub(crate) fn check_oracle_infeasible_claim(
    problem: &RematProblem,
    eligibility: &StackEligibility,
    node_budget: Option<usize>,
) -> InfeasCheck {
    let n = problem.units.len();
    let mut fwd_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut bwd_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in &problem.dependencies {
        if a != b {
            fwd_adj[a as usize].push(b as usize);
            bwd_adj[b as usize].push(a as usize);
        }
    }

    struct Ctx<'a> {
        problem: &'a RematProblem,
        eligibility: &'a StackEligibility,
        fwd_adj: &'a [Vec<usize>],
        bwd_adj: &'a [Vec<usize>],
        node_budget: Option<usize>,
        nodes: usize,
        hit_budget: bool,
        min_peak: u64,
        witness: Option<u64>,
    }

    fn dfs(ctx: &mut Ctx<'_>, u: usize, assign: &mut [Option<bool>]) {
        if ctx.witness.is_some() || ctx.hit_budget {
            return;
        }
        ctx.nodes += 1;
        if let Some(cap) = ctx.node_budget
            && ctx.nodes > cap
        {
            ctx.hit_budget = true;
            return;
        }
        let mut next = u;
        while next < assign.len() && assign[next].is_some() {
            next += 1;
        }
        if next == assign.len() {
            let drop_vec: Vec<bool> = assign.iter().map(|v| v.unwrap_or(false)).collect();
            let (ev, _) = sweep_live_profile(ctx.problem, ctx.eligibility, &drop_vec, None);
            ctx.min_peak = ctx.min_peak.min(ev.peak_bytes);
            if ev.peak_bytes <= ctx.problem.memory_budget_bytes {
                ctx.witness = Some(ev.peak_bytes);
            }
            return;
        }
        for val in [false, true] {
            let mut undo = Vec::new();
            let mut stack = vec![next];
            let mut conflict = false;
            while let Some(v) = stack.pop() {
                match assign[v] {
                    Some(prev) if prev != val => {
                        conflict = true;
                        break;
                    }
                    Some(_) => continue,
                    None => {
                        assign[v] = Some(val);
                        undo.push(v);
                        let adj = if val { &ctx.fwd_adj[v] } else { &ctx.bwd_adj[v] };
                        for &nb in adj {
                            stack.push(nb);
                        }
                    }
                }
            }
            if !conflict {
                dfs(ctx, next + 1, assign);
            }
            for v in undo {
                assign[v] = None;
            }
            if ctx.witness.is_some() || ctx.hit_budget {
                return;
            }
        }
    }

    let mut ctx = Ctx {
        problem,
        eligibility,
        fwd_adj: &fwd_adj,
        bwd_adj: &bwd_adj,
        node_budget,
        nodes: 0,
        hit_budget: false,
        min_peak: u64::MAX,
        witness: None,
    };
    let mut assign = vec![None; n];
    dfs(&mut ctx, 0, &mut assign);

    if let Some(p) = ctx.witness {
        InfeasCheck::FeasibleWitness(p)
    } else if !ctx.hit_budget {
        InfeasCheck::ProvedInfeasible {
            min_peak_bytes: ctx.min_peak,
        }
    } else {
        InfeasCheck::Unresolved
    }
}
