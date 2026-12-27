//! Lexicographic MILP session state machine (`MilpSession`) owning sound lower-bound objective and
//! constraint construction, binary no-good cuts, exact reply verification, and global optimality
//! certification vs feasible-only tracking.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use rime_facts::exact::ExactSum;
use rime_facts::work::{Work, step_latency};

use crate::engine::AlgebraError;
use crate::extract::{
    CertOutcome, ExactCost, ExactExtraction, ExtractGraph, ExtractionResult, FEASIBLE_SLACK,
    SparseMilpBase, UNCHOSEN, certify_optimal_choice_outcome, cmp_sums, exactly,
    extract_exact_dag_monotone_slice_with_trace, prune_and_rank_acyclic,
};
#[cfg(test)]
use crate::extract::extract_exact_dag_monotone_slice;
use crate::milp::{MilpOracle, MilpProblem};
use crate::pricing::{
    ChunkCriticalPathEvaluator, ChunkPriceSpec, PriceSchedule, PricingFailure, RegionPriceSpec,
    RegionRawWorkEvaluator, build_chunk_choice_problem, build_region_choice_problem,
    check_chunk_choice_with_problem, check_region_choice_with_problem, lower_bound_margin_down,
    lower_div_real, raw_work_milp_level, reported_extra, schedule_certifiability,
};
use crate::validate::choice::{Choice, ChoiceProblem, check_choice};
use crate::validate::optimal::{LevelSpec, Objective};
use crate::validate::search::{SearchTree, check_search_cover};

/// Verified DAG choices, exact canonical cost/work, and optimality certification returned by
/// `MilpSession::finish_choices` (decoupled from legacy `ExtractedTermArena` reconstruction).
#[derive(Debug, Clone)]
pub struct ResolvedMilpChoices {
    pub chosen_by_class: BTreeMap<usize, usize>,
    pub total_cost: ExactCost,
    pub total_work: Work,
    pub total_seq_work: Work,
    pub total_extra: f64,
    pub solver_within_tol: bool,
    pub certified_global: bool,
    pub certified_lower_bounds: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MilpPhase {
    StartLevel,
    InfProbe,
    RetryInfProbe,
    AfterInfProbe,
    LevelSolve,
    RetryLevel,
    FallbackFeasible,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixDisposition {
    EqualOrFirst,
    WorseRetry,
    BetterRetry,
}

/// Validates every primal constraint, variable bound, binary integrality, exact binary no-good
/// cuts, finite objective equality `opt_value == c · sol`, and optional dual lower bound
/// `dual_bound <= opt_value` on `step` BEFORE any `MilpSession` state mutation occurs.
pub(crate) fn validate_milp_primal_reply(
    step: &MilpProblem,
    nogood_cuts: &[Vec<usize>],
    opt_value: f64,
    sol: &[f64],
    dual_bound: Option<f64>,
) -> Result<(), AlgebraError> {
    const BINARY_TOL: f64 = 1e-4;
    const PRIMAL_TOL: f64 = 1e-5;
    const OBJ_TOL: f64 = 1e-5;

    if !opt_value.is_finite() {
        return Err(AlgebraError::ExtractionFailed(format!(
            "non-finite MILP objective value {opt_value}"
        )));
    }
    if sol.len() != step.width {
        return Err(AlgebraError::ExtractionFailed(format!(
            "MILP solution width mismatch: expected {}, got {}",
            step.width,
            sol.len()
        )));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return Err(AlgebraError::ExtractionFailed(
            "MILP solution vector contains NaN or infinite values".into(),
        ));
    }
    if let Some(db) = dual_bound {
        if !db.is_finite() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "non-finite MILP dual bound {db}"
            )));
        }
        if db > opt_value + OBJ_TOL * opt_value.abs().max(1.0) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP dual bound {db} exceeds primal objective {opt_value}"
            )));
        }
    }

    // Check every variable lower bound, upper bound, and binary integrality.
    for j in 0..step.width {
        let v = sol[j];
        let lo = step.var_lower[j];
        let hi = step.var_upper[j];
        if lo.is_finite() && v < lo - PRIMAL_TOL * lo.abs().max(1.0) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP variable {j} value {v} violates lower bound {lo}"
            )));
        }
        if hi.is_finite() && v > hi + PRIMAL_TOL * hi.abs().max(1.0) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP variable {j} value {v} violates upper bound {hi}"
            )));
        }
        if step.integrality[j] != 0 {
            let rounded = v.round();
            if (v - rounded).abs() > BINARY_TOL || !(0.0..=1.0).contains(&rounded) {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "non-binary MILP decision value {v} at column {j}"
                )));
            }
        }
    }

    // Check EVERY binary no-good cut directly in exact integer arithmetic on the decoded binary
    // assignment (`active <= cut_cols.len() - 1`, zero floating-point tolerance slack so arbitrarily
    // large cuts such as `|S| = 100,002` can NEVER slip past `PRIMAL_TOL * rhs > 1`).
    for (cut_idx, cut_cols) in nogood_cuts.iter().enumerate() {
        if cut_cols.is_empty() {
            continue;
        }
        let mut active = 0usize;
        for &col in cut_cols {
            if col >= step.width {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP no-good cut {cut_idx} references out-of-bounds column {col}"
                )));
            }
            if sol[col].round() >= 0.5 {
                active += 1;
            }
        }
        if active >= cut_cols.len() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution violated exact binary no-good cut {cut_idx} (active={active} >= len={})",
                cut_cols.len()
            )));
        }
    }

    // Check EVERY CSR constraint row (base DAG/choice/acyclicity, chunk span propagation,
    // level bound variables, earlier pinned levels, and binary no-good cuts) via `ExactSum`.
    let n_rows = step.row_lower.len();
    for r in 0..n_rows {
        let start = step.row_indptr[r] as usize;
        let end = step.row_indptr[r + 1] as usize;
        let mut acc = ExactSum::new();
        let mut max_term = 0.0f64;
        for k in start..end {
            let col = step.row_indices[k] as usize;
            let term = step.row_data[k] * sol[col];
            let at = term.abs();
            if !at.is_finite() {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP constraint row {r} produced non-finite term {term}"
                )));
            }
            if at > max_term {
                max_term = at;
            }
            acc.add(term);
        }
        let lhs = acc.finish();
        if !lhs.is_finite() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP constraint row {r} evaluated to non-finite lhs {lhs}"
            )));
        }
        let lo = step.row_lower[r];
        let hi = step.row_upper[r];
        let scale = max_term
            .max(if lo.is_finite() { lo.abs() } else { 0.0 })
            .max(if hi.is_finite() { hi.abs() } else { 0.0 })
            .max(1.0);
        if lo.is_finite() && lhs < lo - PRIMAL_TOL * scale {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP constraint row {r} violated lower bound: lhs={lhs} < lower={lo}"
            )));
        }
        if hi.is_finite() && lhs > hi + PRIMAL_TOL * scale {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP constraint row {r} violated upper bound: lhs={lhs} > upper={hi}"
            )));
        }
    }

    // Check objective consistency `opt_value == c · sol` via `ExactSum` (rejecting non-finite sums).
    let mut obj_acc = ExactSum::new();
    for j in 0..step.width {
        let c = step.cost_vec[j];
        if c != 0.0 {
            let term = c * sol[j];
            if !term.is_finite() {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP objective term at column {j} is non-finite ({term})"
                )));
            }
            obj_acc.add(term);
        }
    }
    let obj_eval = obj_acc.finish();
    if !obj_eval.is_finite() {
        return Err(AlgebraError::ExtractionFailed(format!(
            "MILP objective c·x evaluated to non-finite value {obj_eval}"
        )));
    }
    let obj_scale = opt_value.abs().max(obj_eval.abs()).max(1.0);
    if (opt_value - obj_eval).abs() > OBJ_TOL * obj_scale {
        return Err(AlgebraError::ExtractionFailed(format!(
            "MILP reported objective {opt_value} disagrees with c·x = {obj_eval}"
        )));
    }

    Ok(())
}

/// Native Rust lexicographic MILP session owning 100% of sound lower-bound level objective and
/// constraint construction (including exact linear dependency-chain span propagation for Chunk
/// extraction), strict single-pending step state machine, full primal/objective/cut/bound reply
/// validation, exact prefix search via binary no-good cuts + bound tightening, global dual-bound
/// certification vs feasible-only tracking, `Dearer` enforcement, and `ExtractedTermArena`
/// reconstruction.
///
/// The oracle driver passes a borrowed `&MilpProblem` to the solver and feeds
/// `(opt_value, sol, dual_bound)` back into `submit_solution` without copying CSR arrays.
#[derive(Debug, Clone)]
pub struct MilpSession {
    extract_graph: ExtractGraph,
    region_works: Vec<(Work, bool, f64)>,
    chunk_works: Vec<(Work, f64)>,
    region_spec: Option<RegionPriceSpec>,
    chunk_spec: Option<ChunkPriceSpec>,
    root_class: usize,
    carry_mode: bool,
    exact: bool,
    checked: bool,
    greedy_result: ExtractionResult,
    greedy_cost: ExactCost,
    greedy_work: Work,
    greedy_seq_work: Work,
    greedy_extra: f64,
    pub(crate) base: SparseMilpBase,
    /// Total MILP column width (`base.width + num_chunk_span_vars`).
    total_width: usize,
    /// Optional column index of `t_{root_class}` for Chunk dependency-chain span propagation.
    pub(crate) chunk_root_span_var: Option<usize>,
    /// Precomputed step latency for Chunk dependency-chain span bound (`Some(lat)` when > 0).
    chunk_step_lat: Option<f64>,
    extra_row_data: Vec<f64>,
    extra_row_indices: Vec<i32>,
    extra_row_indptr: Vec<i32>,
    extra_row_lower: Vec<f64>,
    extra_row_upper: Vec<f64>,
    var_upper: Vec<f64>,
    depth: usize,
    phase: MilpPhase,
    /// Strictly enforces one pending problem/response at a time (`next_step` fails while `Some`).
    pending_step: Option<MilpProblem>,
    pending_inf_cols: Vec<usize>,
    pending_objective: Vec<f64>,
    pending_unit: f64,
    /// Precomputed Lean `ChoiceProblem` updated in lockstep with every no-good cut and disabled column.
    choice_problem: ChoiceProblem,
    /// Exact binary no-good cut column sets verified directly in integer arithmetic.
    nogood_cuts: Vec<Vec<usize>>,
    /// Per-level `(extra_row_index, unit)` for previously pinned lexicographic levels `0..depth`.
    pinned_levels: Vec<Option<(usize, f64)>>,
    /// Whether all node work counters satisfy sound lower-bound certification preconditions.
    can_certify_lb: bool,
    /// Remains `true` iff every resolved level had solver dual bounds within numerical tolerance.
    solver_within_tol: bool,
    /// Per-level directed-downward solver lower bounds (in raw level units).
    level_lower_bounds: Vec<Option<f64>>,
    kept_choices: Option<BTreeMap<usize, usize>>,
    kept_cost: Option<ExactCost>,
}

impl MilpSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new_region(
        extract_graph: ExtractGraph,
        region_works: Vec<(Work, bool, f64)>,
        region_spec: RegionPriceSpec,
        root_class: usize,
        exact: bool,
        checked: bool,
        greedy_result: ExtractionResult,
        greedy_cost: ExactCost,
        greedy_work: Work,
        greedy_seq_work: Work,
        greedy_extra: f64,
        base: SparseMilpBase,
    ) -> Result<Self, AlgebraError> {
        if region_works.len() != extract_graph.nodes().len() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MilpSession::new_region requires exact per-node Work table (expected {}, got {})",
                extract_graph.nodes().len(),
                region_works.len()
            )));
        }
        let carry_mode = region_spec.schedule == PriceSchedule::Carry;
        let can_certify_lb = schedule_certifiability(
            &region_spec.target,
            region_spec.schedule,
            region_works.iter().map(|(w, _, ex)| (w, *ex)),
        )
        .monotone_and_certifiable;
        let total_width = base.width;
        let var_upper = base.var_upper.clone();
        let num_levels = base.num_levels;
        let choice_problem = build_region_choice_problem(
            &extract_graph,
            &region_works,
            root_class,
            carry_mode,
            &[],
        );
        Ok(Self {
            extract_graph,
            region_works,
            chunk_works: Vec::new(),
            region_spec: Some(region_spec),
            chunk_spec: None,
            root_class,
            carry_mode,
            exact,
            checked,
            greedy_result,
            greedy_cost,
            greedy_work,
            greedy_seq_work,
            greedy_extra,
            base,
            total_width,
            chunk_root_span_var: None,
            chunk_step_lat: None,
            extra_row_data: Vec::new(),
            extra_row_indices: Vec::new(),
            extra_row_indptr: vec![0],
            extra_row_lower: Vec::new(),
            extra_row_upper: Vec::new(),
            var_upper,
            depth: 0,
            phase: MilpPhase::StartLevel,
            pending_step: None,
            pending_inf_cols: Vec::new(),
            pending_objective: Vec::new(),
            pending_unit: 1.0,
            choice_problem,
            nogood_cuts: Vec::new(),
            pinned_levels: Vec::new(),
            can_certify_lb,
            solver_within_tol: can_certify_lb,
            level_lower_bounds: vec![None; num_levels],
            kept_choices: None,
            kept_cost: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_chunk(
        extract_graph: ExtractGraph,
        chunk_works: Vec<(Work, f64)>,
        chunk_spec: ChunkPriceSpec,
        root_class: usize,
        checked: bool,
        greedy_result: ExtractionResult,
        greedy_cost: ExactCost,
        greedy_work: Work,
        base: SparseMilpBase,
    ) -> Result<Self, AlgebraError> {
        if chunk_works.len() != extract_graph.nodes().len() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MilpSession::new_chunk requires exact per-node Work table (expected {}, got {})",
                extract_graph.nodes().len(),
                chunk_works.len()
            )));
        }
        let can_certify_lb = schedule_certifiability(
            &chunk_spec.target,
            chunk_spec.effective_schedule(),
            chunk_works.iter().map(|(w, ex)| (w, *ex)),
        )
        .monotone_and_certifiable;
        let device = chunk_spec.effective_schedule() != PriceSchedule::Walk;
        let chunk_step_lat =
            step_latency(chunk_spec.target.spec(), device).filter(|&v| v > 0.0 && v.is_finite());

        // Compute per-reachable-class max own span to build exact linear critical-path span
        // variables `t_c` (`t_c >= own * y_col` and `t_c - t_ch - M * y_col >= own - M`) so Chunk
        // MILP optimizes the exact same longest dependency-chain span as greedy, B&B, and reporting.
        let mut max_span_by_class: BTreeMap<usize, f64> = BTreeMap::new();
        for &nid in &base.candidate_node_ids {
            let owner = extract_graph.nodes()[nid].owner;
            let own = chunk_works[nid].0.span;
            let entry = max_span_by_class.entry(owner).or_insert(0.0);
            if own > *entry {
                *entry = own;
            }
            for &ch in &extract_graph.nodes()[nid].unique_children {
                max_span_by_class.entry(ch).or_insert(0.0);
            }
        }
        let mut span_ub_acc = ExactSum::new();
        for &s in max_span_by_class.values() {
            if s > 0.0 && s.is_finite() {
                span_ub_acc.add(s);
            }
        }
        let total_span_ub = span_ub_acc.finish();

        let mut var_upper = base.var_upper.clone();
        let mut span_var_of_class: BTreeMap<usize, usize> = BTreeMap::new();
        let mut chunk_root_span_var = None;
        let mut extra_row_data = Vec::new();
        let mut extra_row_indices = Vec::new();
        let mut extra_row_indptr = vec![0i32];
        let mut extra_row_lower = Vec::new();
        let mut extra_row_upper = Vec::new();

        if total_span_ub > 0.0 && chunk_step_lat.is_some() {
            for &cls in max_span_by_class.keys() {
                let col = var_upper.len();
                span_var_of_class.insert(cls, col);
                var_upper.push(total_span_ub);
            }
            chunk_root_span_var = span_var_of_class.get(&root_class).copied();
            let push_row = |entries: &[(usize, f64)],
                            lo: f64,
                            hi: f64,
                            data: &mut Vec<f64>,
                            indices: &mut Vec<i32>,
                            indptr: &mut Vec<i32>,
                            lower: &mut Vec<f64>,
                            upper: &mut Vec<f64>| {
                for &(c, v) in entries {
                    indices.push(c as i32);
                    data.push(v);
                }
                indptr.push(indices.len() as i32);
                lower.push(lo);
                upper.push(hi);
            };
            for (col, &nid) in base.candidate_node_ids.iter().enumerate() {
                let node = &extract_graph.nodes()[nid];
                let own = chunk_works[nid].0.span;
                let Some(&tc) = span_var_of_class.get(&node.owner) else {
                    continue;
                };
                if own > 0.0 && own.is_finite() {
                    push_row(
                        &[(tc, 1.0), (col, -own)],
                        0.0,
                        f64::INFINITY,
                        &mut extra_row_data,
                        &mut extra_row_indices,
                        &mut extra_row_indptr,
                        &mut extra_row_lower,
                        &mut extra_row_upper,
                    );
                }
                for &ch in &node.unique_children {
                    if let Some(&tch) = span_var_of_class.get(&ch) {
                        // With `big_m = (total_span_ub + own).next_up()` and `rhs0 = (own - big_m).next_down()`:
                        // - `y_col = 0` => `t_c - t_ch >= rhs0 <= -total_span_ub` (always feasible for `t in [0, total_span_ub]`)
                        // - `y_col = 1` => `t_c - t_ch >= rhs0 + big_m <= own` (sound lower bound, feasible at exact `t_c = own + t_ch`).
                        let big_m = (total_span_ub + own).next_up();
                        let rhs0 = (own - big_m).next_down();
                        push_row(
                            &[(tc, 1.0), (tch, -1.0), (col, -big_m)],
                            rhs0,
                            f64::INFINITY,
                            &mut extra_row_data,
                            &mut extra_row_indices,
                            &mut extra_row_indptr,
                            &mut extra_row_lower,
                            &mut extra_row_upper,
                        );
                    }
                }
            }
        }

        let total_width = var_upper.len();
        let num_levels = base.num_levels;
        let choice_problem =
            build_chunk_choice_problem(&extract_graph, &chunk_works, root_class, &[]);
        Ok(Self {
            extract_graph,
            region_works: Vec::new(),
            chunk_works,
            region_spec: None,
            chunk_spec: Some(chunk_spec),
            root_class,
            carry_mode: false,
            exact: false,
            checked,
            greedy_result,
            greedy_cost,
            greedy_work,
            greedy_seq_work: Work::default(),
            greedy_extra: 0.0,
            base,
            total_width,
            chunk_root_span_var,
            chunk_step_lat,
            extra_row_data,
            extra_row_indices,
            extra_row_indptr,
            extra_row_lower,
            extra_row_upper,
            var_upper,
            depth: 0,
            phase: MilpPhase::StartLevel,
            pending_step: None,
            pending_inf_cols: Vec::new(),
            pending_objective: Vec::new(),
            pending_unit: 1.0,
            choice_problem,
            nogood_cuts: Vec::new(),
            pinned_levels: Vec::new(),
            can_certify_lb,
            solver_within_tol: can_certify_lb,
            level_lower_bounds: vec![None; num_levels],
            kept_choices: None,
            kept_cost: None,
        })
    }

    /// Returns whether the external solver reported dual lower bounds within numerical tolerance
    /// (`FEASIBLE_SLACK`) on every resolved level so far.
    pub const fn is_solver_within_tol(&self) -> bool {
        self.solver_within_tol
    }

    /// Returns whether the completed session's exact returned DAG is independently certified in
    /// pure Rust to have no strictly cheaper feasible DAG (never inferred solely from numerical
    /// solver tolerance or an unverified external dual bound).
    pub fn is_certified(&self) -> bool {
        self.is_certified_with_oracle(None)
    }

    /// Same as [`Self::is_certified`], allowing an untrusted [`MilpOracle`] to propose LP duals
    /// for Lean-verified [`crate::validate::optimal::check_optimal`] certification on large graphs.
    pub fn is_certified_with_oracle(&self, oracle: Option<&dyn MilpOracle>) -> bool {
        if self.phase != MilpPhase::Done || self.pending_step.is_some() {
            return false;
        }
        let Some(ref opt_choices) = self.kept_choices else {
            return false;
        };
        let Ok((pruned_opt, opt_cost)) = self.price_choices_exact(opt_choices) else {
            return false;
        };
        let (returned_choices, returned_cost) = if self.region_spec.is_some() && self.exact {
            (&pruned_opt, &opt_cost)
        } else {
            (&self.greedy_result.chosen_by_class, &self.greedy_cost)
        };
        matches!(
            self.verify_returned_dag_globally_optimal(
                returned_choices,
                returned_cost,
                &opt_cost,
                oracle,
            ),
            Ok(true)
        )
    }

    fn build_region_cert_gadget(
        &self,
        spec: &RegionPriceSpec,
        returned_choices: &BTreeMap<usize, usize>,
        returned_cost: &ExactCost,
    ) -> Option<(ChoiceProblem, Objective, Choice)> {
        build_region_cert_gadget_for(
            &self.extract_graph,
            &self.region_works,
            spec,
            self.root_class,
            returned_choices,
            returned_cost,
        )
    }

    /// Independently certifies through Lean-proved `validate::optimal::check_optimal` or
    /// `validate::search::check_search_cover` that NO feasible rooted acyclic DAG in
    /// `self.extract_graph` has strictly cheaper canonical cost than
    /// `(returned_choices, returned_cost)`.
    ///
    /// Immune to BOTH numerical `1e-6` solver tolerances (e.g. two alternatives separated by `2^-24`)
    /// AND spoofed caller-supplied dual bounds (`dual_bound = opt_value`), and strictly refuses to
    /// certify a returned greedy DAG in checked mode whenever it is strictly dearer than `opt_cost`.
    fn verify_returned_dag_globally_optimal(
        &self,
        returned_choices: &BTreeMap<usize, usize>,
        returned_cost: &ExactCost,
        opt_cost: &ExactCost,
        oracle: Option<&dyn MilpOracle>,
    ) -> Result<bool, AlgebraError> {
        // 1. Never certify a returned DAG that is strictly dearer than a known feasible DAG!
        if returned_cost.cmp_exact(opt_cost) == Ordering::Greater {
            return Ok(false);
        }
        if !self.can_certify_lb || !self.solver_within_tol {
            return Ok(false);
        }
        let n_nodes = self.extract_graph.nodes().len();
        let cert_node_budget = n_nodes.saturating_mul(32).max(512);
        let verify_step_budget = n_nodes.saturating_mul(256).max(4_096);
        if let Some(ref spec) = self.region_spec {
            return certify_region_globally_optimal(
                &self.extract_graph,
                &self.region_works,
                spec,
                self.root_class,
                returned_choices,
                returned_cost,
                oracle,
                None,
                cert_node_budget,
                verify_step_budget,
            );
        }
        if let Some(ref cspec) = self.chunk_spec {
            return certify_chunk_globally_optimal(
                &self.extract_graph,
                &self.chunk_works,
                cspec,
                self.root_class,
                returned_choices,
                returned_cost,
                oracle,
                None,
                cert_node_budget,
                verify_step_budget,
            );
        }
        Ok(false)
    }

    /// Returns per-level directed-downward solver lower bounds (in raw level units).
    pub fn certified_lower_bounds(&self) -> &[Option<f64>] {
        &self.level_lower_bounds
    }

    fn push_extra_row(&mut self, entries: &[(usize, f64)], low: f64, high: f64) -> usize {
        let row_idx = self.extra_row_lower.len();
        for &(col, val) in entries {
            self.extra_row_indices.push(col as i32);
            self.extra_row_data.push(val);
        }
        self.extra_row_indptr.push(self.extra_row_indices.len() as i32);
        self.extra_row_lower.push(low);
        self.extra_row_upper.push(high);
        row_idx
    }

    fn node_is_infinite_at_level(&self, nid: usize, depth: usize) -> bool {
        if let Some(ref spec) = self.region_spec {
            let (_, reads_state, extra) = &self.region_works[nid];
            return match spec.schedule {
                PriceSchedule::Fused | PriceSchedule::Walk => depth == 0 && extra.is_infinite(),
                PriceSchedule::Carry => {
                    (depth == 0 && *reads_state && extra.is_infinite())
                        || (depth == 2 && !*reads_state && extra.is_infinite())
                }
            };
        }
        if self.chunk_spec.is_some() {
            let (_, extra) = &self.chunk_works[nid];
            return depth == 0 && extra.is_infinite();
        }
        false
    }

    /// Computes sound directed-downward lower-bound linear level-`depth` `(summed, peak, added)`
    /// directly from raw `Work` counters so `L_lo(y) <= E_canon(y)[depth] / unit` for EVERY
    /// feasible DAG `y` (ZERO empty-work fallback).
    fn node_level_coeffs(&self, nid: usize, depth: usize, unit: f64) -> Result<(Vec<f64>, f64, f64), AlgebraError> {
        if let Some(ref spec) = self.region_spec {
            let (done, reads_state, extra) = &self.region_works[nid];
            return Ok(raw_work_milp_level(
                &spec.target,
                spec.schedule,
                done,
                *reads_state,
                *extra,
                depth,
                unit,
                true,
            ));
        }
        if let Some(ref cspec) = self.chunk_spec {
            let (done, extra) = &self.chunk_works[nid];
            let include_span = self.chunk_root_span_var.is_none();
            return Ok(raw_work_milp_level(
                &cspec.target,
                cspec.effective_schedule(),
                done,
                false,
                *extra,
                depth,
                unit,
                include_span,
            ));
        }
        Err(AlgebraError::ExtractionFailed(
            "MilpSession missing RegionPriceSpec/ChunkPriceSpec".into(),
        ))
    }

    fn build_step_problem(&self, cost_vec: Vec<f64>) -> MilpProblem {
        let base_nnz = self.base.row_data.len();
        let extra_nnz = self.extra_row_data.len();
        let mut row_data = Vec::with_capacity(base_nnz + extra_nnz);
        row_data.extend_from_slice(&self.base.row_data);
        row_data.extend_from_slice(&self.extra_row_data);

        let mut row_indices = Vec::with_capacity(base_nnz + extra_nnz);
        for &c in &self.base.row_indices {
            row_indices.push(c as i32);
        }
        row_indices.extend_from_slice(&self.extra_row_indices);

        let mut row_indptr =
            Vec::with_capacity(self.base.row_indptr.len() + self.extra_row_indptr.len() - 1);
        for &p in &self.base.row_indptr {
            row_indptr.push(p as i32);
        }
        let base_off = base_nnz as i32;
        for &p in self.extra_row_indptr.iter().skip(1) {
            row_indptr.push(base_off + p);
        }

        let mut row_lower =
            Vec::with_capacity(self.base.row_lower.len() + self.extra_row_lower.len());
        row_lower.extend_from_slice(&self.base.row_lower);
        row_lower.extend_from_slice(&self.extra_row_lower);

        let mut row_upper =
            Vec::with_capacity(self.base.row_upper.len() + self.extra_row_upper.len());
        row_upper.extend_from_slice(&self.base.row_upper);
        row_upper.extend_from_slice(&self.extra_row_upper);

        let num_nodes = self.base.candidate_node_ids.len();
        let mut integrality = vec![0u8; self.total_width];
        integrality[..num_nodes].fill(1);
        MilpProblem {
            width: self.total_width,
            cost_vec,
            row_data,
            row_indices,
            row_indptr,
            row_lower,
            row_upper,
            integrality,
            var_lower: vec![0.0; self.total_width],
            var_upper: self.var_upper.clone(),
        }
    }

    fn push_choice_cut(&mut self, cut_nodes: &[usize]) {
        if cut_nodes.is_empty() {
            return;
        }
        self.choice_problem.cut_nodes.extend_from_slice(cut_nodes);
        self.choice_problem
            .cut_indptr
            .push(self.choice_problem.cut_nodes.len());
    }

    fn price_choices_exact(
        &self,
        choices: &BTreeMap<usize, usize>,
    ) -> Result<(BTreeMap<usize, usize>, ExactCost), AlgebraError> {
        if let Some(ref spec) = self.region_spec {
            let (pruned, main_work, seq_work, main_extra, seq_extra) =
                check_region_choice_with_problem(
                    &self.choice_problem,
                    &self.extract_graph,
                    &self.region_works,
                    self.root_class,
                    self.carry_mode,
                    choices,
                )?;
            let cost = spec.summed_work_to_cost(&main_work, &seq_work, &main_extra, &seq_extra);
            return Ok((pruned, cost));
        }
        if let Some(ref cspec) = self.chunk_spec {
            let (pruned, total_work, total_extra) = check_chunk_choice_with_problem(
                &self.choice_problem,
                &self.extract_graph,
                &self.chunk_works,
                self.root_class,
                choices,
            )?;
            let cost = ExactCost::priced_whole(&cspec.work_to_cost(&total_work, 0.0), &total_extra);
            return Ok((pruned, cost));
        }
        Err(AlgebraError::ExtractionFailed(
            "MilpSession missing RegionPriceSpec/ChunkPriceSpec".into(),
        ))
    }

    fn decode_mask_choices(&self, sol: &[f64]) -> Result<BTreeMap<usize, usize>, AlgebraError> {
        const BINARY_TOL: f64 = 1e-4;
        let num_nodes = self.base.candidate_node_ids.len();
        if sol.len() < num_nodes {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution length {} smaller than candidate count {num_nodes}",
                sol.len()
            )));
        }
        let mut out = BTreeMap::new();
        for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
            let val = sol[col];
            if !val.is_finite() {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "non-finite MILP decision value {val} at column {col}"
                )));
            }
            let rounded = val.round();
            if (val - rounded).abs() > BINARY_TOL || !(0.0..=1.0).contains(&rounded) {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "non-binary MILP decision value {val} at column {col}"
                )));
            }
            if val > self.var_upper[col] + BINARY_TOL {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "MILP decision value {val} at column {col} exceeds upper bound {}",
                    self.var_upper[col]
                )));
            }
            if rounded >= 0.5 {
                let owner = self.extract_graph.nodes()[nid].owner;
                if let Some(prev_nid) = out.insert(owner, nid) {
                    return Err(AlgebraError::ExtractionFailed(format!(
                        "MILP solution selected duplicate nodes ({prev_nid} and {nid}) for class {owner}"
                    )));
                }
            }
        }
        if !out.contains_key(&self.root_class) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MILP solution omitted root class {}",
                self.root_class
            )));
        }
        Ok(out)
    }

    /// Appends an exact binary no-good cut `sum_{col in S(pruned)} y_col <= |S| - 1` excluding
    /// ONLY the exact reachable DAG `pruned` (no distinct valid reachable DAG is a superset of
    /// another valid reachable DAG in single-choice-per-class extraction).
    fn push_nogood_cut(&mut self, pruned: &BTreeMap<usize, usize>) {
        let mut cols = Vec::with_capacity(pruned.len());
        let mut col_ids = Vec::with_capacity(pruned.len());
        for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
            let owner = self.extract_graph.nodes()[nid].owner;
            if pruned.get(&owner) == Some(&nid) {
                cols.push((col, 1.0));
                col_ids.push(col);
            }
        }
        if !cols.is_empty() {
            let high = (cols.len() as f64) - 1.0;
            self.push_extra_row(&cols, f64::NEG_INFINITY, high);
            let cut_nodes: Vec<usize> = col_ids
                .iter()
                .map(|&col| self.base.candidate_node_ids[col])
                .collect();
            self.push_choice_cut(&cut_nodes);
            self.nogood_cuts.push(col_ids);
        }
    }

    /// Reconciles `cand_cost`'s exact prefix `0..self.depth` against `self.kept_cost`.
    /// Shared by BOTH `InfProbe` and `LevelSolve` so a worse-prefix candidate admitted by an
    /// earlier level's slack pin can NEVER disable infinite columns or corrupt later levels.
    fn reconcile_prefix(
        &mut self,
        pruned: &BTreeMap<usize, usize>,
        cand_cost: &ExactCost,
    ) -> PrefixDisposition {
        let Some(prev) = self.kept_cost.clone() else {
            return PrefixDisposition::EqualOrFirst;
        };
        let prefix_len = self
            .depth
            .min(prev.levels.len())
            .min(cand_cost.levels.len());
        if prefix_len == 0 {
            return PrefixDisposition::EqualOrFirst;
        }
        let prev_prefix = ExactCost {
            levels: prev.levels[..prefix_len].to_vec(),
        };
        let cand_prefix = ExactCost {
            levels: cand_cost.levels[..prefix_len].to_vec(),
        };
        match cand_prefix.cmp_exact(&prev_prefix) {
            std::cmp::Ordering::Greater => {
                // Slack on an earlier pinned level allowed a worse-prefix DAG `C`. Exclude `C` via
                // an exact binary no-good cut, tighten the violated earlier level's upper bound
                // while keeping `kept` strictly feasible, and retry THIS phase/level!
                self.push_nogood_cut(pruned);
                for j in 0..prefix_len {
                    let pv = prev.levels[j].valued();
                    let cv = cand_cost.levels[j].valued();
                    if cv > pv {
                        if let Some(Some((row_idx, unit))) = self.pinned_levels.get(j).copied() {
                            let p_scaled = pv / unit;
                            let c_scaled = cv / unit;
                            if p_scaled.is_finite()
                                && c_scaled.is_finite()
                                && c_scaled > p_scaled
                            {
                                let mid = p_scaled + 0.5 * (c_scaled - p_scaled);
                                let safe_floor = p_scaled + 1e-9 * p_scaled.abs().max(1.0);
                                let tightened = mid.max(safe_floor);
                                if tightened < self.extra_row_upper[row_idx] {
                                    self.extra_row_upper[row_idx] = tightened;
                                }
                            }
                        }
                        break;
                    }
                }
                PrefixDisposition::WorseRetry
            }
            std::cmp::Ordering::Less => {
                // Strictly improved an earlier exact prefix: accept it, tighten all earlier pinned
                // levels to the strictly better prefix, and re-solve the current phase/level.
                for j in 0..prefix_len {
                    let cj = cand_cost.levels[j].valued();
                    if let Some(Some(lb)) = self.level_lower_bounds.get(j).copied()
                        && lb > cj + FEASIBLE_SLACK * cj.abs().max(1.0)
                    {
                        self.level_lower_bounds[j] = None;
                        self.solver_within_tol = false;
                    }
                    if let Some(Some((row_idx, unit))) = self.pinned_levels.get(j).copied() {
                        let cv = cj / unit;
                        if cv.is_finite() {
                            let hi = cv + FEASIBLE_SLACK * cv.abs().max(1.0);
                            if hi < self.extra_row_upper[row_idx] {
                                self.extra_row_upper[row_idx] = hi;
                            }
                        }
                    }
                }
                self.kept_choices = Some(pruned.clone());
                self.kept_cost = Some(cand_cost.clone());
                PrefixDisposition::BetterRetry
            }
            std::cmp::Ordering::Equal => PrefixDisposition::EqualOrFirst,
        }
    }

    /// Borrows the currently active pending [`MilpProblem`], if one is awaiting `submit_solution`.
    pub fn pending_step(&self) -> Option<&MilpProblem> {
        self.pending_step.as_ref()
    }

    /// Prepares and borrows the next sparse CSR MILP problem to pass to HiGHS, or `Ok(None)` when
    /// complete.
    ///
    /// Enforces strictly one pending problem/response at a time: calling `next_step` again while a
    /// previously emitted step is still awaiting `submit_solution` returns `Err`.
    pub fn next_step(&mut self) -> Result<Option<&MilpProblem>, AlgebraError> {
        if self.pending_step.is_some() {
            return Err(AlgebraError::ExtractionFailed(
                "next_step called while a MILP step is still awaiting submit_solution".into(),
            ));
        }
        if self.phase == MilpPhase::Done {
            return Ok(None);
        }
        if self.phase == MilpPhase::RetryInfProbe {
            let mut inf_obj = vec![0.0; self.total_width];
            for &col in &self.pending_inf_cols {
                if self.var_upper[col] > 0.0 {
                    inf_obj[col] = 1.0;
                }
            }
            let step = self.build_step_problem(inf_obj);
            self.phase = MilpPhase::InfProbe;
            return Ok(Some(self.pending_step.insert(step)));
        }
        if self.phase == MilpPhase::RetryLevel {
            let step = self.build_step_problem(self.pending_objective.clone());
            self.phase = MilpPhase::LevelSolve;
            return Ok(Some(self.pending_step.insert(step)));
        }
        if self.depth >= self.base.num_levels {
            if self.kept_choices.is_none() {
                let step = self.build_step_problem(vec![0.0; self.total_width]);
                self.phase = MilpPhase::FallbackFeasible;
                return Ok(Some(self.pending_step.insert(step)));
            }
            self.phase = MilpPhase::Done;
            return Ok(None);
        }

        let depth = self.depth;
        let num_nodes = self.base.candidate_node_ids.len();
        let bound_var = num_nodes + self.base.num_order_vars + depth;

        if self.phase == MilpPhase::StartLevel {
            let mut inf_cols = Vec::new();
            for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
                if self.var_upper[col] <= 0.0 {
                    continue;
                }
                if self.node_is_infinite_at_level(nid, depth) {
                    inf_cols.push(col);
                }
            }
            if !inf_cols.is_empty() {
                let mut inf_obj = vec![0.0; self.total_width];
                for &col in &inf_cols {
                    inf_obj[col] = 1.0;
                }
                self.pending_inf_cols = inf_cols;
                let step = self.build_step_problem(inf_obj);
                self.phase = MilpPhase::InfProbe;
                return Ok(Some(self.pending_step.insert(step)));
            }
        }

        // Scale level `depth` in units of `greedy_cost`'s level value so picosecond / nanosecond
        // TPU levels and large byte/FLOP levels are both O(1.0) in HiGHS.
        let raw_unit = self.greedy_cost.levels.get(depth).map_or(1.0, |lvl| {
            let base = lvl.summed.iter().map(|s| s.finish()).fold(lvl.peak, f64::max);
            let add = if lvl.added.is_finite() { lvl.added.finish() } else { 0.0 };
            base + add
        });
        let unit = if raw_unit > 0.0 && raw_unit.is_finite() {
            raw_unit
        } else {
            1.0
        };

        // Build level `depth` objective and bounding constraints from sound directed-downward
        // lower-bound raw-work coefficients (`L_lo(y) <= E_canon(y)[depth] / unit`).
        let mut objective = vec![0.0; self.total_width];
        let mut per_col_coeffs: Vec<(usize, Vec<f64>, f64, f64)> = Vec::new();
        let mut n_summed = 0usize;
        for (col, &nid) in self.base.candidate_node_ids.iter().enumerate() {
            if self.var_upper[col] <= 0.0 {
                continue;
            }
            let (summed, peak, added) = self.node_level_coeffs(nid, depth, unit)?;
            n_summed = n_summed.max(summed.len());
            per_col_coeffs.push((col, summed, peak, added));
        }
        let mut summed_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_summed];
        let mut has_peak = false;
        let mut peak_rows: Vec<(usize, f64)> = Vec::new();

        for (col, summed, peak, added) in per_col_coeffs {
            if added != 0.0 && added.is_finite() {
                objective[col] += added;
            }
            for (s_idx, val) in summed.into_iter().enumerate() {
                if val != 0.0 && val.is_finite() {
                    summed_rows[s_idx].push((col, -val));
                }
            }
            if peak != 0.0 && peak.is_finite() {
                has_peak = true;
                peak_rows.push((col, -peak));
            }
        }

        // In Chunk mode at level 0, link `bound_var` directly to the longest dependency-chain
        // span variable `t_{root_class}` with directed-downward latency coefficient.
        let chunk_span_link = if depth == 0 {
            match (self.chunk_root_span_var, self.chunk_step_lat) {
                (Some(root_t_col), Some(lat)) => {
                    let lat_lo = lower_bound_margin_down(lower_div_real(lat, 1.0, unit));
                    if lat_lo > 0.0 && lat_lo.is_finite() {
                        Some((root_t_col, lat_lo))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        if chunk_span_link.is_some() {
            has_peak = true;
        }

        let has_summed = summed_rows.iter().any(|r| !r.is_empty());
        if has_summed || has_peak {
            objective[bound_var] = 1.0;
            for mut row in summed_rows {
                if !row.is_empty() {
                    row.push((bound_var, 1.0));
                    self.push_extra_row(&row, 0.0, f64::INFINITY);
                }
            }
            for (col, neg_pk) in peak_rows {
                self.push_extra_row(&[(col, neg_pk), (bound_var, 1.0)], 0.0, f64::INFINITY);
            }
            if let Some((root_t_col, lat_lo)) = chunk_span_link {
                self.push_extra_row(
                    &[(root_t_col, -lat_lo), (bound_var, 1.0)],
                    0.0,
                    f64::INFINITY,
                );
            }
        }

        self.pending_objective = objective.clone();
        self.pending_unit = unit;
        let step = self.build_step_problem(objective);
        self.phase = MilpPhase::LevelSolve;
        Ok(Some(self.pending_step.insert(step)))
    }

    /// Consumes and fully validates the solver output `(opt_value, sol, dual_bound)` for the
    /// single active pending [`MilpProblem`].
    ///
    /// Rejects any violated variable bound, integrality, CSR constraint/pin/cut residual,
    /// objective mismatch, or cyclic/disconnected DAG mask BEFORE mutating session state.
    /// Tracks whether global optimality is certified via verified `dual_bound` vs primal
    /// feasibility only.
    pub fn submit_solution(
        &mut self,
        opt_value: f64,
        sol: &[f64],
        dual_bound: Option<f64>,
    ) -> Result<(), AlgebraError> {
        let step = self.pending_step.as_ref().ok_or_else(|| {
            AlgebraError::ExtractionFailed("submit_solution called without a pending MILP step".into())
        })?;
        // 1. Validate EVERY bound, integrality, exact binary no-good cuts, CSR row (base + span +
        //    level + pin + cut), finite objective `opt_value == c·sol`, and optional `dual_bound <= opt_value`.
        validate_milp_primal_reply(step, &self.nogood_cuts, opt_value, sol, dual_bound)?;
        // 2. Decode and verify a rooted acyclic DAG mask on ALL phases (including `InfProbe <= 0.5`).
        let raw = self.decode_mask_choices(sol)?;
        let (pruned, cand_cost) = self.price_choices_exact(&raw)?;

        // Phase-specific validation BEFORE mutating any session state.
        if self.phase == MilpPhase::InfProbe && opt_value <= 0.5 {
            for &col in &self.pending_inf_cols {
                if sol[col].round() >= 0.5 {
                    return Err(AlgebraError::ExtractionFailed(format!(
                        "InfProbe reported opt_value={opt_value} <= 0.5 while selecting infinite column {col}"
                    )));
                }
            }
            if self
                .depth
                .lt(&cand_cost.levels.len())
                && !cand_cost.levels[self.depth].valued().is_finite()
            {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "InfProbe reported opt_value={opt_value} <= 0.5 but decoded DAG has non-finite cost at level {}",
                    self.depth
                )));
            }
        }

        // All validations passed — consume the pending step and advance state cleanly.
        self.pending_step = None;

        match self.phase {
            MilpPhase::InfProbe => {
                // Validate exact prefix `0..self.depth` BEFORE fixing any upper bound! A finite
                // witness with a worse earlier prefix (admitted via slack pin) MUST be excluded by
                // an exact binary no-good cut and retried without disabling infinite columns.
                match self.reconcile_prefix(&pruned, &cand_cost) {
                    PrefixDisposition::WorseRetry | PrefixDisposition::BetterRetry => {
                        self.phase = MilpPhase::RetryInfProbe;
                        return Ok(());
                    }
                    PrefixDisposition::EqualOrFirst => {}
                }
                if opt_value > 0.5 {
                    let inf_within_tol = self.can_certify_lb
                        && dual_bound.is_some_and(|db| db > 0.5);
                    if inf_within_tol {
                        if let Some(slot) = self.level_lower_bounds.get_mut(self.depth) {
                            *slot = Some(f64::INFINITY);
                        }
                    } else {
                        self.solver_within_tol = false;
                    }
                    if self.kept_choices.is_none()
                        || self
                            .kept_cost
                            .as_ref()
                            .is_some_and(|prev| cand_cost.cmp_exact(prev) == std::cmp::Ordering::Less)
                    {
                        self.kept_choices = Some(pruned);
                        self.kept_cost = Some(cand_cost);
                    }
                    self.pending_inf_cols.clear();
                    self.pinned_levels.push(None);
                    self.depth += 1;
                    self.phase = MilpPhase::StartLevel;
                } else {
                    if self.kept_choices.is_none()
                        || self
                            .kept_cost
                            .as_ref()
                            .is_some_and(|prev| cand_cost.cmp_exact(prev) == std::cmp::Ordering::Less)
                    {
                        self.kept_choices = Some(pruned);
                        self.kept_cost = Some(cand_cost);
                    }
                    for col in std::mem::take(&mut self.pending_inf_cols) {
                        self.var_upper[col] = 0.0;
                        let nid = self.base.candidate_node_ids[col];
                        self.push_choice_cut(&[nid]);
                    }
                    self.phase = MilpPhase::AfterInfProbe;
                }
                Ok(())
            }
            MilpPhase::LevelSolve => {
                match self.reconcile_prefix(&pruned, &cand_cost) {
                    PrefixDisposition::WorseRetry | PrefixDisposition::BetterRetry => {
                        self.phase = MilpPhase::RetryLevel;
                        return Ok(());
                    }
                    PrefixDisposition::EqualOrFirst => {
                        if self.kept_choices.is_none()
                            || self
                                .kept_cost
                                .as_ref()
                                .is_some_and(|prev| cand_cost.cmp_exact(prev) != std::cmp::Ordering::Greater)
                        {
                            self.kept_choices = Some(pruned);
                            self.kept_cost = Some(cand_cost);
                        }
                    }
                }

                // Check numerical solver dual bound convergence within `FEASIBLE_SLACK` (kept
                // strictly separate from exact mathematical global certification in `finish_inner`).
                let kept_val = self
                    .kept_cost
                    .as_ref()
                    .and_then(|c| c.levels.get(self.depth))
                    .map_or(0.0, |lvl| lvl.valued());
                let kept_scaled = if kept_val.is_finite() {
                    kept_val / self.pending_unit
                } else {
                    kept_val
                };
                if self.can_certify_lb
                    && let Some(db) = dual_bound
                    && db.is_finite()
                {
                    let raw_lb = if db > 0.0 {
                        (db * self.pending_unit).next_down().max(0.0)
                    } else {
                        0.0
                    };
                    if let Some(slot) = self.level_lower_bounds.get_mut(self.depth) {
                        *slot = Some(raw_lb);
                    }
                    let gap_tol = FEASIBLE_SLACK * kept_scaled.abs().max(db.abs()).max(1.0);
                    if !kept_scaled.is_finite() || db < kept_scaled - gap_tol {
                        self.solver_within_tol = false;
                    }
                } else {
                    self.solver_within_tol = false;
                }

                let pin_entries: Vec<(usize, f64)> = self
                    .pending_objective
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, v)| v != 0.0)
                    .collect();
                let pinned = if !pin_entries.is_empty() && opt_value.is_finite() {
                    let anchor = if kept_scaled.is_finite() {
                        opt_value.max(kept_scaled)
                    } else {
                        opt_value
                    };
                    let hi = anchor + FEASIBLE_SLACK * anchor.abs().max(1.0);
                    let row_idx = self.push_extra_row(&pin_entries, f64::NEG_INFINITY, hi);
                    Some((row_idx, self.pending_unit))
                } else {
                    None
                };
                self.pinned_levels.push(pinned);
                self.depth += 1;
                self.phase = MilpPhase::StartLevel;
                Ok(())
            }
            MilpPhase::FallbackFeasible => {
                self.kept_choices = Some(pruned);
                self.kept_cost = Some(cand_cost);
                self.solver_within_tol = false;
                self.phase = MilpPhase::Done;
                Ok(())
            }
            _ => Err(AlgebraError::ExtractionFailed(
                "submit_solution called in invalid MILP phase".into(),
            )),
        }
    }

    /// Finalizes the MILP session into verified `chosen_by_class` + exact cost/work + certification
    /// flags without invoking legacy string-based `ExtractedTermArena` reconstruction.
    pub fn finish_choices(
        &mut self,
        require_solver_tol: bool,
        require_exact_certified: bool,
    ) -> Result<ResolvedMilpChoices, AlgebraError> {
        self.finish_choices_with_oracle(require_solver_tol, require_exact_certified, None)
    }

    /// Finalizes the MILP session, optionally using `oracle`'s LP relaxation duals to construct a
    /// Lean-verified [`crate::validate::optimal::BranchCert`] proving global optimality without
    /// node-count limits.
    pub fn finish_choices_with_oracle(
        &mut self,
        require_solver_tol: bool,
        require_exact_certified: bool,
        oracle: Option<&dyn MilpOracle>,
    ) -> Result<ResolvedMilpChoices, AlgebraError> {
        if self.pending_step.is_some() {
            return Err(AlgebraError::ExtractionFailed(
                "MilpSession::finish called with an unanswered pending MILP step".into(),
            ));
        }
        if self.phase != MilpPhase::Done {
            return Err(AlgebraError::ExtractionFailed(format!(
                "MilpSession::finish called before MILP completion (phase={:?}, depth={}/{})",
                self.phase, self.depth, self.base.num_levels
            )));
        }
        let opt_choices = self.kept_choices.clone().ok_or_else(|| {
            AlgebraError::ExtractionFailed(
                "MilpSession::finish called without a verified solved MILP assignment".into(),
            )
        })?;
        let (pruned_opt, opt_cost) = self.price_choices_exact(&opt_choices)?;

        // In checked mode, even a feasible strictly cheaper incumbent immediately proves greedy is dearer.
        if self.checked && self.greedy_cost.is_dearer_than(&opt_cost) {
            return Err(AlgebraError::GreedyDearerThanExact {
                greedy: self.greedy_cost.levels[0].valued(),
                exact: opt_cost.levels[0].valued(),
            });
        }
        if require_solver_tol && !self.solver_within_tol {
            return Err(AlgebraError::ExtractionFailed(
                "MILP session completed with feasible incumbent only; solver dual bounds did not converge within tolerance".into(),
            ));
        }

        if let Some(ref spec) = self.region_spec {
            if self.exact {
                let (pruned_opt, w, sw, me, se) = check_region_choice_with_problem(
                    &self.choice_problem,
                    &self.extract_graph,
                    &self.region_works,
                    self.root_class,
                    self.carry_mode,
                    &pruned_opt,
                )?;
                let exact_cost = spec.summed_work_to_cost(&w, &sw, &me, &se);
                let certified_global = self.verify_returned_dag_globally_optimal(
                    &pruned_opt,
                    &exact_cost,
                    &opt_cost,
                    oracle,
                )?;
                if require_exact_certified && !certified_global {
                    return Err(AlgebraError::ExtractionFailed(
                        "MILP returned DAG is not exact-certified globally optimal".into(),
                    ));
                }
                return Ok(ResolvedMilpChoices {
                    chosen_by_class: pruned_opt,
                    total_cost: exact_cost,
                    total_work: w,
                    total_seq_work: sw,
                    total_extra: reported_extra(&me, &se),
                    solver_within_tol: self.solver_within_tol,
                    certified_global,
                    certified_lower_bounds: self.level_lower_bounds.clone(),
                });
            }
            let certified_global = self.verify_returned_dag_globally_optimal(
                &self.greedy_result.chosen_by_class,
                &self.greedy_cost,
                &opt_cost,
                oracle,
            )?;
            if require_exact_certified && !certified_global {
                return Err(AlgebraError::ExtractionFailed(
                    "retained greedy DAG is not exact-certified globally optimal".into(),
                ));
            }
            return Ok(ResolvedMilpChoices {
                chosen_by_class: self.greedy_result.chosen_by_class.clone(),
                total_cost: self.greedy_cost.clone(),
                total_work: self.greedy_work.clone(),
                total_seq_work: self.greedy_seq_work.clone(),
                total_extra: self.greedy_extra,
                solver_within_tol: self.solver_within_tol,
                certified_global,
                certified_lower_bounds: self.level_lower_bounds.clone(),
            });
        }

        // Chunk derivation mode (`linear_scan.derive`): certify ONLY the actual returned chunk DAG!
        let certified_global = self.verify_returned_dag_globally_optimal(
            &self.greedy_result.chosen_by_class,
            &self.greedy_cost,
            &opt_cost,
            oracle,
        )?;
        if require_exact_certified && !certified_global {
            return Err(AlgebraError::ExtractionFailed(
                "retained chunk greedy DAG is not exact-certified globally optimal".into(),
            ));
        }
        Ok(ResolvedMilpChoices {
            chosen_by_class: self.greedy_result.chosen_by_class.clone(),
            total_cost: self.greedy_cost.clone(),
            total_work: self.greedy_work.clone(),
            total_seq_work: Work::default(),
            total_extra: 0.0,
            solver_within_tol: self.solver_within_tol,
            certified_global,
            certified_lower_bounds: self.level_lower_bounds.clone(),
        })
    }

}

fn cmp_exact_sum_slices(a: &[ExactSum], b: &[ExactSum]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = cmp_sums(x, y);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Shared root-gadget `(ChoiceProblem, Objective, Choice)` builder proving that every feasible
/// rooted acyclic DAG `x != returned_choices` in `graph` has directed-downward lower bound
/// `L_lo(x) >=_lex E_canon(returned_choices)`.
#[allow(clippy::too_many_arguments)]
fn build_cert_gadget_from_rows<F>(
    graph: &ExtractGraph,
    root_class: usize,
    returned_choices: &BTreeMap<usize, usize>,
    returned_cost: &ExactCost,
    num_levels: usize,
    has_added_level: impl Fn(usize) -> bool,
    inc_extras: Vec<(usize, f64)>,
    mut node_level_lo: F,
) -> Option<(ChoiceProblem, Objective, Choice)>
where
    F: FnMut(usize, usize) -> (Vec<f64>, f64, f64),
{
    if returned_cost.levels.len() != num_levels {
        return None;
    }
    let mut piece_widths = Vec::with_capacity(num_levels);
    let mut level_sum_base = Vec::with_capacity(num_levels);
    let mut level_added_col = Vec::with_capacity(num_levels);
    let mut sum_width = 0usize;
    let mut levels = Vec::with_capacity(num_levels);
    for (l, lvl) in returned_cost.levels.iter().enumerate() {
        let w = lvl.summed.len();
        let base = sum_width;
        let pieces: Vec<usize> = (base..base + w).collect();
        sum_width += w;
        let added = if has_added_level(l) {
            let col = sum_width;
            sum_width += 1;
            Some(col)
        } else {
            None
        };
        piece_widths.push(w);
        level_sum_base.push(base);
        level_added_col.push(added);
        levels.push(LevelSpec {
            pieces,
            peak: Some(l),
            added,
        });
    }

    let orig_nodes = graph.nodes().len();
    let orig_classes = graph.num_classes();
    let mut returned_nodes: Vec<usize> = returned_choices.values().copied().collect();
    returned_nodes.sort_unstable();
    returned_nodes.dedup();

    let extra_leaf_count = inc_extras.len();
    let gadget_root_class = orig_classes;
    let total_classes = orig_classes + 1 + extra_leaf_count;
    let n_real = orig_nodes;
    let n_inc = orig_nodes + 1;
    let total_nodes = orig_nodes + 2 + extra_leaf_count;

    let mut node_owner = Vec::with_capacity(total_nodes);
    let mut child_indptr = Vec::with_capacity(total_nodes + 1);
    child_indptr.push(0);
    let mut child_classes = Vec::new();
    let mut sums = Vec::with_capacity(total_nodes);
    let mut maxes = Vec::with_capacity(total_nodes);

    for nid in 0..orig_nodes {
        let node = &graph.nodes()[nid];
        node_owner.push(node.owner);
        child_classes.extend_from_slice(&node.unique_children);
        child_indptr.push(child_classes.len());
        let mut s_row = vec![0.0; sum_width];
        let mut m_row = vec![0.0; num_levels];
        for l in 0..num_levels {
            let (pieces_lo, peak_lo, add_lo) = node_level_lo(nid, l);
            if pieces_lo.len() != piece_widths[l] {
                return None;
            }
            let base = level_sum_base[l];
            s_row[base..base + pieces_lo.len()].copy_from_slice(&pieces_lo);
            m_row[l] = peak_lo;
            if let Some(col) = level_added_col[l] {
                s_row[col] = add_lo;
            }
        }
        sums.push(s_row);
        maxes.push(m_row);
    }

    node_owner.push(gadget_root_class);
    child_classes.push(root_class);
    child_indptr.push(child_classes.len());
    sums.push(vec![0.0; sum_width]);
    maxes.push(vec![0.0; num_levels]);

    node_owner.push(gadget_root_class);
    for i in 0..extra_leaf_count {
        child_classes.push(orig_classes + 1 + i);
    }
    child_indptr.push(child_classes.len());
    let mut inc_s_row = vec![0.0; sum_width];
    let mut inc_m_row = vec![0.0; num_levels];
    for (l, (lvl, &base)) in returned_cost
        .levels
        .iter()
        .zip(level_sum_base.iter())
        .enumerate()
    {
        for (q, exact_piece) in lvl.summed.iter().enumerate() {
            let v = exact_piece.finish();
            if cmp_sums(&exactly(v), exact_piece) != Ordering::Equal {
                return None;
            }
            inc_s_row[base + q] = v;
        }
        inc_m_row[l] = lvl.peak;
    }
    sums.push(inc_s_row);
    maxes.push(inc_m_row);

    for (i, &(lvl_idx, ex)) in inc_extras.iter().enumerate() {
        let cls = orig_classes + 1 + i;
        node_owner.push(cls);
        child_indptr.push(child_classes.len());
        let mut s_row = vec![0.0; sum_width];
        if let Some(col) = level_added_col[lvl_idx] {
            s_row[col] = ex;
        }
        sums.push(s_row);
        maxes.push(vec![0.0; num_levels]);
    }

    let mut cut_nodes = Vec::with_capacity(1 + returned_nodes.len());
    cut_nodes.push(n_real);
    cut_nodes.extend_from_slice(&returned_nodes);
    let cut_indptr = vec![0, cut_nodes.len()];

    let problem = ChoiceProblem {
        num_classes: total_classes,
        node_owner,
        child_indptr,
        child_classes,
        roots: vec![gadget_root_class],
        cut_indptr,
        cut_nodes,
        sum_width,
        sums,
        max_width: num_levels,
        maxes,
    };

    let mut chosen = vec![None; total_classes];
    let mut rank = vec![0usize; total_classes];
    chosen[gadget_root_class] = Some(n_inc);
    rank[gadget_root_class] = if extra_leaf_count > 0 { 1 } else { 0 };
    for i in 0..extra_leaf_count {
        chosen[orig_classes + 1 + i] = Some(orig_nodes + 2 + i);
        rank[orig_classes + 1 + i] = 0;
    }
    Some((problem, Objective { levels }, Choice { chosen, rank }))
}

#[allow(clippy::too_many_arguments)]
fn build_region_cert_gadget_for(
    graph: &ExtractGraph,
    region_works: &[(Work, bool, f64)],
    spec: &RegionPriceSpec,
    root_class: usize,
    returned_choices: &BTreeMap<usize, usize>,
    returned_cost: &ExactCost,
) -> Option<(ChoiceProblem, Objective, Choice)> {
    let mut returned_nodes: Vec<usize> = returned_choices.values().copied().collect();
    returned_nodes.sort_unstable();
    returned_nodes.dedup();
    let mut inc_extras: Vec<(usize, f64)> = Vec::new();
    for &nid in &returned_nodes {
        let (_, reads_state, extra) = region_works.get(nid)?;
        if *extra != 0.0 {
            let lvl_idx = match spec.schedule {
                PriceSchedule::Fused | PriceSchedule::Walk => 0,
                PriceSchedule::Carry => if *reads_state { 0 } else { 2 },
            };
            inc_extras.push((lvl_idx, *extra));
        }
    }
    build_cert_gadget_from_rows(
        graph,
        root_class,
        returned_choices,
        returned_cost,
        spec.num_levels(),
        |l| match spec.schedule {
            PriceSchedule::Fused | PriceSchedule::Walk => l == 0,
            PriceSchedule::Carry => l == 0 || l == 2,
        },
        inc_extras,
        |nid, l| {
            let (done, reads_state, extra) = &region_works[nid];
            let (pieces_lo, peak_lo, _) = raw_work_milp_level(
                &spec.target,
                spec.schedule,
                done,
                *reads_state,
                *extra,
                l,
                1.0,
                true,
            );
            let add_lo = match spec.schedule {
                PriceSchedule::Fused | PriceSchedule::Walk => *extra,
                PriceSchedule::Carry => {
                    if (l == 0 && *reads_state) || (l == 2 && !*reads_state) {
                        *extra
                    } else {
                        0.0
                    }
                }
            };
            (pieces_lo, peak_lo, add_lo)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn build_chunk_cert_gadget_for(
    graph: &ExtractGraph,
    chunk_works: &[(Work, f64)],
    spec: &ChunkPriceSpec,
    root_class: usize,
    returned_choices: &BTreeMap<usize, usize>,
    returned_cost: &ExactCost,
) -> Option<(ChoiceProblem, Objective, Choice)> {
    let mut returned_nodes: Vec<usize> = returned_choices.values().copied().collect();
    returned_nodes.sort_unstable();
    returned_nodes.dedup();
    let mut inc_extras: Vec<(usize, f64)> = Vec::new();
    for &nid in &returned_nodes {
        let (_, extra) = chunk_works.get(nid)?;
        if *extra != 0.0 {
            inc_extras.push((0, *extra));
        }
    }
    let eff_sched = spec.effective_schedule();
    build_cert_gadget_from_rows(
        graph,
        root_class,
        returned_choices,
        returned_cost,
        2,
        |l| l == 0,
        inc_extras,
        |nid, l| {
            let (done, extra) = &chunk_works[nid];
            let (pieces_lo, peak_lo, _) = raw_work_milp_level(
                &spec.target,
                eff_sched,
                done,
                false,
                *extra,
                l,
                1.0,
                false,
            );
            (pieces_lo, peak_lo, *extra)
        },
    )
}

/// Certifies that `returned_choices` is globally optimal for a `RegionPriceSpec` strictly through
/// Pricing callbacks shared by [`certify_globally_optimal`] across region (`RegionPriceSpec`) and
/// chunk (`ChunkPriceSpec`) certification paths.
trait CertPricing {
    type Evaluator;

    fn choice_problem(&self) -> ChoiceProblem;
    fn make_evaluator(&self) -> Self::Evaluator;
    fn can_prune(eval: &Self::Evaluator) -> bool;
    fn build_gadget(
        &self,
        returned_choices: &BTreeMap<usize, usize>,
        returned_cost: &ExactCost,
    ) -> Option<(ChoiceProblem, Objective, Choice)>;
    fn val_levels(&self, returned_cost: &ExactCost) -> usize;
    fn eval_partial(
        &self,
        eval: &mut Self::Evaluator,
        chosen_by_cls: &[usize],
        nodes: &[usize],
        out: &mut [ExactSum],
    );
    fn eval_complete(
        &self,
        chosen_by_cls: &BTreeMap<usize, usize>,
        nodes: &[usize],
    ) -> Result<ExactCost, rime_facts::FactsError>;
    fn failure(eval: &Self::Evaluator) -> Result<(), rime_facts::FactsError>;
}

/// Shared global-optimality certifier for both region and chunk DAG extraction.
///
/// Trust boundary:
/// - Feasibility of `returned_choices` is verified by Lean-proved `validate::choice::check_choice`.
/// - Primary path: Lean-proved `validate::optimal::check_optimal` (exact LP-dual / Lagrangian
///   bounds, including zero-cost single-leaf proofs without an LP oracle).
/// - Secondary path (exact canonical ties / near-ties where `L_lo` undercuts `E_canon`, or
///   non-monotone chains where `can_prune == false`): Lean-proved `validate::search::check_search_cover`
///   proves every rooted feasible acyclic choice matches a returned leaf. Complete leaves are
///   checked by exact `ExactCost` comparison (`allow_pruned == false` rests on zero evaluator
///   monotonicity assumptions). When `allow_pruned == true` (`can_prune == true`), pruned leaves
///   rely on per-level subset monotonicity of `eval_partial` checked by `can_prune()`.
#[allow(clippy::too_many_arguments)]
fn certify_globally_optimal<P: CertPricing>(
    graph: &ExtractGraph,
    root_class: usize,
    returned_choices: &BTreeMap<usize, usize>,
    returned_cost: &ExactCost,
    oracle: Option<&dyn MilpOracle>,
    precomputed_trace: Option<&SearchTree>,
    cert_node_budget: usize,
    verify_step_budget: usize,
    pricing: &P,
) -> Result<bool, AlgebraError> {
    let choice_problem = pricing.choice_problem();
    let Some((_, ret_choice)) = prune_and_rank_acyclic(graph, root_class, returned_choices) else {
        return Ok(false);
    };
    if check_choice(&choice_problem, &ret_choice).is_err() {
        return Ok(false);
    }

    let mut evaluator = pricing.make_evaluator();
    let can_prune = P::can_prune(&evaluator);

    if can_prune
        && let Some((gadget_p, gadget_obj, inc_choice)) =
            pricing.build_gadget(returned_choices, returned_cost)
        && matches!(
            certify_optimal_choice_outcome(
                &gadget_p,
                &gadget_obj,
                &inc_choice,
                oracle,
                cert_node_budget,
            ),
            CertOutcome::Certified(_)
        )
    {
        return Ok(true);
    }

    let owned_trace: Option<SearchTree> = if precomputed_trace.is_some() {
        None
    } else {
        let mut chosen_nodes: Vec<usize> = returned_choices.values().copied().collect();
        chosen_nodes.sort_unstable();
        chosen_nodes.dedup();
        let seed = ExtractionResult {
            chosen_by_class: returned_choices.clone(),
            chosen_nodes,
            total_cost: returned_cost.clone(),
        };
        let failed = PricingFailure::default();
        let solved = extract_exact_dag_monotone_slice_with_trace(
            graph,
            root_class,
            verify_step_budget,
            can_prune,
            seed,
            |chosen_by_cls, nodes, len, out| {
                pricing.eval_partial(&mut evaluator, chosen_by_cls, &nodes[..len], out)
            },
            |chosen_by_cls, nodes| failed.cost(pricing.eval_complete(chosen_by_cls, nodes)),
        );
        P::failure(&evaluator)?;
        failed.checked()?;
        match solved {
            Some((ExactExtraction::Solved(ref best), Some(trace)))
                if best.total_cost.cmp_exact(returned_cost) != Ordering::Less =>
            {
                Some(trace)
            }
            _ => return Ok(false),
        }
    };
    let Some(trace) = precomputed_trace.or(owned_trace.as_ref()) else {
        return Ok(false);
    };
    let Ok(leaves) = check_search_cover(&choice_problem, trace, can_prune) else {
        return Ok(false);
    };
    let val_levels = pricing.val_levels(returned_cost);
    let ret_vals: Vec<ExactSum> = (0..val_levels).map(|i| returned_cost.value_at(i)).collect();
    let mut cur_vals = vec![ExactSum::new(); val_levels];
    let mut chosen_by_cls = vec![UNCHOSEN; graph.num_classes()];
    for leaf in &leaves {
        chosen_by_cls.fill(UNCHOSEN);
        let mut clash = false;
        let mut chosen_map = BTreeMap::new();
        for &nid in &leaf.chosen_nodes {
            let owner = graph.nodes()[nid].owner;
            if chosen_by_cls[owner] != UNCHOSEN {
                clash = true;
                break;
            }
            chosen_by_cls[owner] = nid;
            chosen_map.insert(owner, nid);
        }
        if clash {
            // No feasible choice can take two distinct nodes of the same class; this leaf is empty.
            continue;
        }
        if leaf.complete {
            let leaf_cost = pricing
                .eval_complete(&chosen_map, &leaf.chosen_nodes)
                .map_err(AlgebraError::Facts)?;
            if leaf_cost.cmp_exact(returned_cost) == Ordering::Less {
                return Ok(false);
            }
        } else {
            if !can_prune {
                return Ok(false);
            }
            pricing.eval_partial(&mut evaluator, &chosen_by_cls, &leaf.chosen_nodes, &mut cur_vals);
            if cmp_exact_sum_slices(&cur_vals, &ret_vals) == Ordering::Less {
                return Ok(false);
            }
        }
    }
    P::failure(&evaluator)?;
    Ok(true)
}

struct RegionCertPricing<'a> {
    graph: &'a ExtractGraph,
    region_works: &'a [(Work, bool, f64)],
    spec: &'a RegionPriceSpec,
    root_class: usize,
}

impl<'a> CertPricing for RegionCertPricing<'a> {
    type Evaluator = RegionRawWorkEvaluator<'a>;

    fn choice_problem(&self) -> ChoiceProblem {
        build_region_choice_problem(
            self.graph,
            self.region_works,
            self.root_class,
            self.spec.schedule == PriceSchedule::Carry,
            &[],
        )
    }

    fn make_evaluator(&self) -> Self::Evaluator {
        RegionRawWorkEvaluator::new(self.spec, self.region_works)
    }

    fn can_prune(eval: &Self::Evaluator) -> bool {
        eval.can_prune()
    }

    fn build_gadget(
        &self,
        returned_choices: &BTreeMap<usize, usize>,
        returned_cost: &ExactCost,
    ) -> Option<(ChoiceProblem, Objective, Choice)> {
        build_region_cert_gadget_for(
            self.graph,
            self.region_works,
            self.spec,
            self.root_class,
            returned_choices,
            returned_cost,
        )
    }

    fn val_levels(&self, returned_cost: &ExactCost) -> usize {
        self.spec.num_levels().max(returned_cost.levels.len())
    }

    fn eval_partial(
        &self,
        eval: &mut Self::Evaluator,
        _chosen_by_cls: &[usize],
        nodes: &[usize],
        out: &mut [ExactSum],
    ) {
        eval.eval_into(nodes, out);
    }

    fn eval_complete(
        &self,
        _chosen_by_cls: &BTreeMap<usize, usize>,
        nodes: &[usize],
    ) -> Result<ExactCost, rime_facts::FactsError> {
        self.spec.sum_nodes_to_cost(self.region_works, nodes)
    }

    fn failure(eval: &Self::Evaluator) -> Result<(), rime_facts::FactsError> {
        eval.failure()
    }
}

struct ChunkCertPricing<'a> {
    graph: &'a ExtractGraph,
    chunk_works: &'a [(Work, f64)],
    cspec: &'a ChunkPriceSpec,
    root_class: usize,
}

impl<'a> CertPricing for ChunkCertPricing<'a> {
    type Evaluator = ChunkCriticalPathEvaluator<'a>;

    fn choice_problem(&self) -> ChoiceProblem {
        build_chunk_choice_problem(self.graph, self.chunk_works, self.root_class, &[])
    }

    fn make_evaluator(&self) -> Self::Evaluator {
        ChunkCriticalPathEvaluator::new(self.graph, self.cspec, self.chunk_works)
    }

    fn can_prune(eval: &Self::Evaluator) -> bool {
        eval.can_prune()
    }

    fn build_gadget(
        &self,
        returned_choices: &BTreeMap<usize, usize>,
        returned_cost: &ExactCost,
    ) -> Option<(ChoiceProblem, Objective, Choice)> {
        build_chunk_cert_gadget_for(
            self.graph,
            self.chunk_works,
            self.cspec,
            self.root_class,
            returned_choices,
            returned_cost,
        )
    }

    fn val_levels(&self, returned_cost: &ExactCost) -> usize {
        2usize.max(returned_cost.levels.len())
    }

    fn eval_partial(
        &self,
        eval: &mut Self::Evaluator,
        chosen_by_cls: &[usize],
        nodes: &[usize],
        out: &mut [ExactSum],
    ) {
        eval.eval_into(chosen_by_cls, nodes, self.root_class, out);
    }

    fn eval_complete(
        &self,
        chosen_by_cls: &BTreeMap<usize, usize>,
        _nodes: &[usize],
    ) -> Result<ExactCost, rime_facts::FactsError> {
        self.cspec
            .price_dag_work_and_cost(self.graph, self.chunk_works, chosen_by_cls, self.root_class)
            .map(|(_, cost)| cost)
    }

    fn failure(eval: &Self::Evaluator) -> Result<(), rime_facts::FactsError> {
        eval.failure()
    }
}

/// Certifies that `returned_choices` is globally optimal for a `RegionPriceSpec` via
/// [`certify_globally_optimal`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_region_globally_optimal(
    graph: &ExtractGraph,
    region_works: &[(Work, bool, f64)],
    spec: &RegionPriceSpec,
    root_class: usize,
    returned_choices: &BTreeMap<usize, usize>,
    returned_cost: &ExactCost,
    oracle: Option<&dyn MilpOracle>,
    precomputed_trace: Option<&SearchTree>,
    cert_node_budget: usize,
    verify_step_budget: usize,
) -> Result<bool, AlgebraError> {
    let pricing = RegionCertPricing { graph, region_works, spec, root_class };
    certify_globally_optimal(
        graph,
        root_class,
        returned_choices,
        returned_cost,
        oracle,
        precomputed_trace,
        cert_node_budget,
        verify_step_budget,
        &pricing,
    )
}

/// Certifies that `returned_choices` is globally optimal for a `ChunkPriceSpec` via
/// [`certify_globally_optimal`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_chunk_globally_optimal(
    graph: &ExtractGraph,
    chunk_works: &[(Work, f64)],
    cspec: &ChunkPriceSpec,
    root_class: usize,
    returned_choices: &BTreeMap<usize, usize>,
    returned_cost: &ExactCost,
    oracle: Option<&dyn MilpOracle>,
    precomputed_trace: Option<&SearchTree>,
    cert_node_budget: usize,
    verify_step_budget: usize,
) -> Result<bool, AlgebraError> {
    let pricing = ChunkCertPricing { graph, chunk_works, cspec, root_class };
    certify_globally_optimal(
        graph,
        root_class,
        returned_choices,
        returned_cost,
        oracle,
        precomputed_trace,
        cert_node_budget,
        verify_step_budget,
        &pricing,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Saturation;
    use crate::extract::{MultiLevelCost, extract_greedy_dag_with, extract_greedy_dag_with_choices};
    /// An unpayable incumbent is never certified by the zero-price shortcut. A fused region's
    /// zero-work node priced `+inf` (a forbidden marker) prices `(+inf, 0)`: a session finished on
    /// it, as an oracle agreeing with it within tolerance would leave it, searches instead, finds
    /// the finite alternative cheaper and does not certify the incumbent.
    #[test]
    fn an_unpayable_incumbent_is_not_certified_as_a_zero_price() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        let spec = RegionPriceSpec {
            target: PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap(),
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::new(),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let ran = Work {
            operations: 1024.0,
            ..Work::default()
        };
        let works = vec![(Work::default(), false, f64::INFINITY), (ran, false, 0.0)];
        let mut g = ExtractGraph::new(1, spec.num_levels());
        let node = |i: usize| spec.work_to_cost(&works[i].0, works[i].2, false);
        let unpayable = g.add_node(0, "forbidden", vec![], node(0)).unwrap();
        let finite = g.add_node(0, "leaf", vec![], node(1)).unwrap();
        let price = |nodes: &[usize]| spec.sum_nodes_to_cost(&works, nodes).unwrap();
        let cost_u = price(&[unpayable]);
        assert!(cost_u.levels[0].valued().is_infinite());
        assert_eq!(price(&[finite]).cmp_exact(&cost_u), std::cmp::Ordering::Less);

        let incumbent = BTreeMap::from([(0, unpayable)]);
        let greedy = ExtractionResult {
            chosen_by_class: incumbent.clone(),
            chosen_nodes: vec![unpayable],
            total_cost: cost_u.clone(),
        };
        let base = build_milp_base(&g, 0);
        let mut sess = MilpSession::new_region(
            g,
            works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy,
            cost_u,
            Work::default(),
            Work::default(),
            f64::INFINITY,
            base,
        )
        .unwrap();
        sess.phase = MilpPhase::Done;
        sess.kept_choices = Some(incumbent);
        let finished = sess.finish_choices(false, false).unwrap();
        assert_eq!(finished.chosen_by_class.get(&0), Some(&unpayable));
        assert!(finished.solver_within_tol);
        assert!(!finished.certified_global);
        assert!(sess.finish_choices(false, true).is_err());
    }

    #[test]
    fn milp_session_searches_optimal_prefix_with_nogood_cut_and_enforces_contract() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        // Real hardware-Work counterexample on SM90 `Walk`:
        // - Level 0 = max(cuda, special, ...) seconds; Level 1 = sum(cuda + special + ...) seconds.
        // - Candidate A: large span (pure level-0 peak T on Walk) + larger operations (large level-1 tiebreak).
        // - Candidate B: same span (exact same level-0 peak T) + smaller operations (smaller level-1 tiebreak -> true optimum!).
        // - Candidate C: slightly larger span (`*(1 + 1e-7)`, admitted under FEASIBLE_SLACK=1e-6) + 0 operations (lowest level 1!).
        // Also add Candidate D with `extra = +inf` to exercise `InfProbe` strict reply validation.
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target: target.clone(),
            schedule: PriceSchedule::Walk,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let work_a = Work {
            span: 1_000_000_000.0,
            operations: 100_000.0,
            ..Work::default()
        };
        let work_b = Work {
            span: 1_000_000_000.0,
            operations: 10_000.0,
            ..Work::default()
        };
        let work_c = Work {
            span: 1_000_000_100.0, // +1e-7 relative -> admitted under FEASIBLE_SLACK=1e-6
            operations: 0.0,
            ..Work::default()
        };
        let work_inf = Work {
            operations: 1.0,
            ..Work::default()
        };
        let node_works = vec![
            (work_a.clone(), false, 0.0),
            (work_b.clone(), false, 0.0),
            (work_c.clone(), false, 0.0),
            (work_inf.clone(), false, f64::INFINITY),
            (Work::default(), false, 0.0),
        ];

        let mut g = ExtractGraph::new(2, 2);
        let na = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_a, 0.0, false)).unwrap();
        let nb = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_b, 0.0, false)).unwrap();
        let nc = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_c, 0.0, false)).unwrap();
        let nd = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_inf, f64::INFINITY, false)).unwrap();
        let nlit = g.add_node(1, "0", vec![], MultiLevelCost::zero(2)).unwrap();
        assert_eq!((na, nb, nc, nd, nlit), (0, 1, 2, 3, 4));

        // Verify the real SM90 Work ordering matches the counterexample structure:
        // level 0: A == B < C (within 1e-6); level 1: C < B < A!
        let cost_a = spec.sum_nodes_to_cost(&node_works, &[na]).unwrap();
        let cost_b = spec.sum_nodes_to_cost(&node_works, &[nb]).unwrap();
        let cost_c = spec.sum_nodes_to_cost(&node_works, &[nc]).unwrap();
        assert_eq!(cost_a.levels[0].valued(), cost_b.levels[0].valued());
        assert!(cost_c.levels[0].valued() > cost_a.levels[0].valued());
        assert!(cost_c.levels[0].valued() < cost_a.levels[0].valued() * (1.0 + FEASIBLE_SLACK));
        assert!(cost_c.levels[1].valued() < cost_b.levels[1].valued());
        assert!(cost_b.levels[1].valued() < cost_a.levels[1].valued());

        // Empty Work table MUST be rejected (zero empty-work production alternative).
        let greedy = extract_greedy_dag_with(&g, 0, |ns| spec.sum_nodes_to_cost(&node_works, ns).unwrap()).unwrap();
        let base_empty = build_milp_base(&g, 0);
        assert!(
            MilpSession::new_region(
                g.clone(),
                Vec::new(),
                spec.clone(),
                0,
                true,
                false,
                greedy.clone(),
                greedy.total_cost.clone(),
                Work::default(),
                Work::default(),
                0.0,
                base_empty,
            )
            .is_err()
        );

        let build_valid_sol = |step: &MilpProblem, pick_col: usize| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            sol[nlit] = 1.0;
            // Populate continuous level bound variables strictly satisfying every `-val*y + b >= 0` row.
            let n_rows = step.row_lower.len();
            for r in 0..n_rows {
                let start = step.row_indptr[r] as usize;
                let end = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut rhs_needed = 0.0f64;
                for k in start..end {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] == 0 && a == 1.0 && step.row_lower[r] == 0.0 && step.row_upper[r].is_infinite() {
                        bound_col = Some(c);
                    } else if (c == pick_col || c == nlit) && a < 0.0 {
                        rhs_needed += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && rhs_needed > sol[bc]
                {
                    sol[bc] = rhs_needed;
                }
            }
            let mut obj = 0.0;
            for j in 0..step.width {
                obj += step.cost_vec[j] * sol[j];
            }
            (obj, sol)
        };

        let base = build_milp_base(&g, 0);
        let mut sess = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy.clone(),
            greedy.total_cost.clone(),
            work_b.clone(),
            Work::default(),
            0.0,
            base,
        )
        .unwrap();

        // Premature finish before solving MUST fail (no silent greedy fallback).
        assert!(sess.finish_choices(true, false).is_err());

        // Step 0: InfProbe for candidate D (`extra = +inf`).
        let (inf_width, inf_obj, inf_sol) = {
            let inf_step = sess.next_step().unwrap().expect("InfProbe step");
            let (obj, sol) = build_valid_sol(inf_step, na);
            (inf_step.width, obj, sol)
        };
        // Calling next_step again while pending MUST fail!
        assert!(sess.next_step().is_err());
        // InfProbe with opt_value <= 0.5 MUST still validate the mask (all-zero mask rejected!).
        assert!(sess.submit_solution(0.0, &vec![0.0; inf_width], Some(0.0)).is_err());
        // InfProbe claiming opt_value=0.0 while selecting the infinite col MUST fail!
        let mut bad_inf = vec![0.0; inf_width];
        bad_inf[nd] = 1.0;
        assert!(sess.submit_solution(0.0, &bad_inf, Some(0.0)).is_err());
        // Valid finite witness (candidate A) resolves InfProbe cleanly and fixes D's upper bound to 0.
        assert_eq!(inf_obj, 0.0);
        sess.submit_solution(inf_obj, &inf_sol, Some(0.0)).unwrap();

        // Level 0 solve: test strict reply validation before accepting candidate A.
        let (step0_width, obj_a0, sol_a0) = {
            let step0 = sess.next_step().unwrap().expect("level 0 step");
            let (obj, sol) = build_valid_sol(step0, na);
            (step0.width, obj, sol)
        };
        assert!(sess.next_step().is_err());
        // Zeroed bound variable despite positive level-0 cost MUST be rejected!
        let mut zero_bound = vec![0.0; step0_width];
        zero_bound[na] = 1.0;
        assert!(sess.submit_solution(0.0, &zero_bound, Some(0.0)).is_err());
        // Mismatched opt_value != c·x MUST be rejected!
        assert!(sess.submit_solution(obj_a0 + 0.5, &sol_a0, Some(obj_a0)).is_err());
        // Dual bound > opt_value MUST be rejected!
        assert!(sess.submit_solution(obj_a0, &sol_a0, Some(obj_a0 + 0.5)).is_err());
        // Non-binary & duplicate & NaN MUST be rejected!
        let mut nonbin = sol_a0.clone();
        nonbin[na] = 0.6;
        assert!(sess.submit_solution(obj_a0, &nonbin, Some(obj_a0)).is_err());
        let mut dup = sol_a0.clone();
        dup[nb] = 1.0;
        assert!(sess.submit_solution(obj_a0, &dup, Some(obj_a0)).is_err());
        assert!(sess.submit_solution(f64::NAN, &sol_a0, Some(obj_a0)).is_err());
        // Valid certified submission of A at level 0.
        sess.submit_solution(obj_a0, &sol_a0, Some(obj_a0)).unwrap();
        assert!(sess.finish_choices(true, false).is_err());

        // Level 1 solve (attempt 1): solver picks slack-admitted C (worse level 0, cheaper level 1).
        let (rows_before_cut, obj_c1, sol_c1) = {
            let step1 = sess.next_step().unwrap().expect("level 1 step");
            let (obj, sol) = build_valid_sol(step1, nc);
            (step1.row_lower.len(), obj, sol)
        };
        sess.submit_solution(obj_c1, &sol_c1, Some(obj_c1)).unwrap();

        // Session MUST retry level 1 with an added no-good cut excluding C!
        let (rows_after_cut, obj_b1, sol_b1) = {
            let step1_retry = sess
                .next_step()
                .unwrap()
                .expect("must retry level 1 with no-good cut instead of abandoning level");
            let (obj, sol) = build_valid_sol(step1_retry, nb);
            (step1_retry.row_lower.len(), obj, sol)
        };
        assert!(rows_after_cut > rows_before_cut);
        // Re-submitting excluded C MUST now be rejected by CSR cut residual validation!
        assert!(sess.submit_solution(obj_c1, &sol_c1, Some(obj_c1)).is_err());

        // Retry submission picks exact optimum B with certified dual bound.
        sess.submit_solution(obj_b1, &sol_b1, Some(obj_b1)).unwrap();
        assert!(sess.next_step().unwrap().is_none());
        assert!(sess.is_certified());

        let outcome = sess.finish_choices(true, false).expect("certified MilpSession finishes cleanly");
        assert!(outcome.certified_global);
        assert_eq!(outcome.total_cost.levels[0].valued(), cost_b.levels[0].valued());
        assert_eq!(outcome.total_cost.levels[1].valued(), cost_b.levels[1].valued());

        // Also verify feasible-only (no dual bound) vs globally certified distinction:
        let base2 = build_milp_base(&g, 0);
        let mut sess_feas = MilpSession::new_region(
            g,
            node_works,
            spec,
            0,
            true,
            false,
            greedy.clone(),
            greedy.total_cost,
            work_b,
            Work::default(),
            0.0,
            base2,
        )
        .unwrap();
        let (o_i, x_i) = build_valid_sol(sess_feas.next_step().unwrap().unwrap(), na);
        sess_feas.submit_solution(o_i, &x_i, None).unwrap();
        let (o0, x0) = build_valid_sol(sess_feas.next_step().unwrap().unwrap(), nb);
        sess_feas.submit_solution(o0, &x0, None).unwrap();
        let (o1, x1) = build_valid_sol(sess_feas.next_step().unwrap().unwrap(), nb);
        sess_feas.submit_solution(o1, &x1, None).unwrap();
        assert!(sess_feas.next_step().unwrap().is_none());
        assert!(!sess_feas.is_certified());
        // Strict `finish()` refuses uncertified feasible-only replies; `finish_feasible()` reports `certified_global == false`.
        assert!(sess_feas.finish_choices(true, false).is_err());
        let feas_out = sess_feas.finish_choices(false, false).unwrap();
        assert!(!feas_out.certified_global);

        // Saturation::checked_limits rejects usize overflow loudly.
        let huge = Saturation::new(usize::MAX, 4).unwrap();
        assert!(huge.checked_limits(2, 1).is_err());
        assert!(Saturation::new(0, 4).is_err());
    }

    #[test]
    fn chunk_selection_milp_and_reporting_use_unified_dependency_chain_span() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        // Construct a Chunk e-graph comparing:
        // - Candidate 0 (root -> class 1): `ChunkPlain(ChunkSubstituted)` where EACH has `span = 2*64 = 128`,
        //   so dependency-chain span = `256` (while max individual span was falsely `128`), and low ops.
        // - Candidate 1 (root leaf): single loop with `span = 128` and slightly higher ops (still strictly
        //   latency-bound on H100 Walk schedule so total span 128 beats total span 256!).
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let cspec = ChunkPriceSpec {
            tokens: 64,
            keys: 64,
            values: 64,
            decay_keys: 1,
            apart: 1,
            across: false,
            readout_stride: 1,
            target: target.clone(),
            schedule: PriceSchedule::Walk,
            precision_names: vec!["default".into()],
            asks_default: true,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let w_plain = Work {
            operations: 100.0,
            span: 128.0,
            ..Work::default()
        };
        let w_sub = Work {
            operations: 100.0,
            span: 128.0,
            ..Work::default()
        };
        let w_single = Work {
            operations: 400.0,
            span: 128.0,
            ..Work::default()
        };

        let mut g = ExtractGraph::new(2, 2);
        let n_chain = g.add_node(0, "ChunkPlain", vec![1], MultiLevelCost::from_walk(&w_plain, &target, 0.0)).unwrap();
        let n_single = g.add_node(0, "ChunkPrefix", vec![], MultiLevelCost::from_walk(&w_single, &target, 0.0)).unwrap();
        let n_sub = g.add_node(1, "ChunkEntering", vec![], MultiLevelCost::from_walk(&w_sub, &target, 0.0)).unwrap();
        let cworks = vec![(w_plain, 0.0), (w_single, 0.0), (w_sub, 0.0)];

        // 1. Greedy with dependency-chain span MUST pick `n_single` (span 128 < span 256).
        let greedy = extract_greedy_dag_with_choices(&g, 0, |choices, _nodes, cls| {
            cspec.price_dag_work_and_cost(&g, &cworks, choices, cls).unwrap().1
        })
        .unwrap();
        assert_eq!(greedy.chosen_by_class.get(&0), Some(&n_single));

        // 2. Zero-allocation B&B (`ChunkCriticalPathEvaluator`) MUST agree and pick `n_single`.
        let mut ceval = ChunkCriticalPathEvaluator::new(&g, &cspec, &cworks);
        let ExactExtraction::Solved(exact_res) = extract_exact_dag_monotone_slice(
            &g,
            0,
            1024,
            ceval.can_prune(),
            greedy.clone(),
            |chosen_by_cls, nodes, len, out| ceval.eval_into(chosen_by_cls, &nodes[..len], 0, out),
            |chosen_by_cls, _nodes| cspec.price_dag_work_and_cost(&g, &cworks, chosen_by_cls, 0).unwrap().1,
        )
        .unwrap() else {
            panic!("expected solved chunk B&B");
        };
        assert_eq!(exact_res.chosen_by_class.get(&0), Some(&n_single));
        let (rep_work, rep_cost) =
            cspec.price_dag_work_and_cost(&g, &cworks, &exact_res.chosen_by_class, 0).unwrap();
        assert_eq!(rep_work.span, 128.0);
        assert_eq!(rep_cost, exact_res.total_cost);

        // 3. Chunk MILP MUST include `t_c` span propagation rows forcing `t_root >= 256` when
        //    `n_chain + n_sub` is chosen (so a bogus `t_root = 128` for `n_chain + n_sub` is REJECTED!).
        let base = build_milp_base(&g, 0);
        let mut sess = MilpSession::new_chunk(
            g.clone(),
            cworks.clone(),
            cspec.clone(),
            0,
            true,
            greedy.clone(),
            greedy.total_cost.clone(),
            rep_work,
            base,
        )
        .unwrap();
        // Find column indices for `n_chain`, `n_sub`, `n_single`.
        let col_chain = sess.base.candidate_node_ids.iter().position(|&id| id == n_chain).unwrap();
        let col_sub = sess.base.candidate_node_ids.iter().position(|&id| id == n_sub).unwrap();
        let col_single = sess.base.candidate_node_ids.iter().position(|&id| id == n_single).unwrap();
        let bound_col = sess.base.candidate_node_ids.len() + sess.base.num_order_vars;
        let base_width = sess.base.width;
        let t_root = sess.chunk_root_span_var.unwrap();
        let (step0_width, ok_single) = {
            let step0 = sess.next_step().unwrap().unwrap();
            assert!(
                step0.width > base_width,
                "Chunk MILP must allocate linear critical-path span variables t_c"
            );
            // Valid assignment for `n_single` (`t_root = 128`) MUST pass all CSR checks cleanly!
            let mut ok_single = vec![0.0; step0.width];
            ok_single[col_single] = 1.0;
            ok_single[t_root] = 128.0;
            for r in 0..step0.row_lower.len() {
                let s = step0.row_indptr[r] as usize;
                let e = step0.row_indptr[r + 1] as usize;
                let mut has_b = false;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step0.row_indices[k] as usize;
                    let a = step0.row_data[k];
                    if c == bound_col && a == 1.0 {
                        has_b = true;
                    } else if a < 0.0 {
                        req += -a * ok_single[c];
                    }
                }
                if has_b && req > ok_single[bound_col] {
                    ok_single[bound_col] = req;
                }
            }
            (step0.width, ok_single)
        };
        // Attempting to claim `t_root = 128` for `n_chain + n_sub` MUST be rejected by span propagation!
        let mut fake_chain = vec![0.0; step0_width];
        fake_chain[col_chain] = 1.0;
        fake_chain[col_sub] = 1.0;
        fake_chain[t_root] = 128.0;
        fake_chain[t_root + 1] = 128.0;
        fake_chain[bound_col] = 1.0;
        assert!(sess.submit_solution(1.0, &fake_chain, Some(1.0)).is_err());

        let obj0 = ok_single[bound_col];
        sess.submit_solution(obj0, &ok_single, Some(obj0)).unwrap();
    }

    #[test]
    fn milp_session_separates_numerical_tolerance_from_exact_certification_and_greedy_flag() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target: target.clone(),
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        // Two feasible DAGs separated by `2^-24` (strictly ordered, well within `FEASIBLE_SLACK = 1e-6`).
        let work_worse = Work {
            operations: 1_000_000_000.0,
            ..Work::default()
        };
        let work_better = Work {
            operations: 1_000_000_000.0 * (1.0 - f64::from_bits(0x3E70_0000_0000_0000)), // 1 - 2^-24
            ..Work::default()
        };
        let node_works = vec![
            (work_worse.clone(), false, 0.0),
            (work_better.clone(), false, 0.0),
            (Work::default(), false, 0.0),
        ];

        let mut g = ExtractGraph::new(2, 2);
        let n_worse = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_worse, 0.0, false)).unwrap();
        let n_better = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&work_better, 0.0, false)).unwrap();
        let n_lit = g.add_node(1, "0", vec![], MultiLevelCost::zero(2)).unwrap();
        let cost_worse = spec.sum_nodes_to_cost(&node_works, &[n_worse, n_lit]).unwrap();
        let cost_better = spec.sum_nodes_to_cost(&node_works, &[n_better, n_lit]).unwrap();
        assert_eq!(cost_better.cmp_exact(&cost_worse), std::cmp::Ordering::Less);
        assert!(!cost_worse.is_dearer_than(&cost_better));

        let build_sol = |step: &MilpProblem, pick_col: usize| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            sol[n_lit] = 1.0;
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] == 0 && a == 1.0 && step.row_lower[r] == 0.0 && step.row_upper[r].is_infinite() {
                        bound_col = Some(c);
                    } else if (c == pick_col || c == n_lit) && a < 0.0 {
                        req += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        let greedy_worse = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, n_worse), (1, n_lit)]),
            chosen_nodes: vec![n_worse, n_lit],
            total_cost: cost_worse.clone(),
        };

        // 1. Suboptimal reply (`n_worse`) with truthful dual bound (`obj_better`, gap `2^-24 < 1e-6`):
        //    numerical solver converged (`solver_within_tol == true`), but exact global certification MUST be false!
        let mut sess_gap = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy_worse.clone(),
            cost_worse.clone(),
            work_worse.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some((obj_w, sol_w, obj_b)) = sess_gap.next_step().unwrap().map(|step| {
            let (obj_w, sol_w) = build_sol(step, n_worse);
            let (obj_b, _) = build_sol(step, n_better);
            (obj_w, sol_w, obj_b)
        }) {
            sess_gap.submit_solution(obj_w, &sol_w, Some(obj_b)).unwrap();
        }
        assert!(sess_gap.is_solver_within_tol());
        assert!(!sess_gap.is_certified());
        assert!(sess_gap.finish_choices(true, true).is_err());
        let gap_out = sess_gap.finish_choices(true, false).unwrap();
        assert!(gap_out.solver_within_tol);
        assert!(!gap_out.certified_global);

        // 2. Spoofed primal-as-dual (`dual_bound == Some(obj_w)`) on suboptimal `n_worse`:
        //    independent pure-Rust verification STILL catches `n_better` and refuses `certified_global`!
        let mut sess_spoof = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy_worse.clone(),
            cost_worse.clone(),
            work_worse.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some((obj_w, sol_w)) = sess_spoof.next_step().unwrap().map(|step| build_sol(step, n_worse)) {
            sess_spoof.submit_solution(obj_w, &sol_w, Some(obj_w)).unwrap();
        }
        assert!(!sess_spoof.is_certified());
        assert!(sess_spoof.finish_choices(true, true).is_err());
        assert!(!sess_spoof.finish_choices(true, false).unwrap().certified_global);

        // 3. True optimum (`n_better`) passes independent exact verification (`finish_certified` succeeds).
        let mut sess_opt = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            greedy_worse.clone(),
            cost_worse.clone(),
            work_worse.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some((obj_b, sol_b)) = sess_opt.next_step().unwrap().map(|step| build_sol(step, n_better)) {
            sess_opt.submit_solution(obj_b, &sol_b, Some(obj_b)).unwrap();
        }
        assert!(sess_opt.is_certified());
        let opt_out = sess_opt.finish_choices(true, true).unwrap();
        assert!(opt_out.certified_global);
        assert_eq!(opt_out.total_cost.levels[0].valued(), cost_better.levels[0].valued());

        // 4. Checked mode (`exact = false, checked = true`) returning strictly dearer greedy (`n_worse`)
        //    within `is_dearer_than`'s tolerance MUST NOT attach the optimum's `certified_global` flag!
        let mut sess_checked = MilpSession::new_region(
            g.clone(),
            node_works,
            spec,
            0,
            false,
            true,
            greedy_worse,
            cost_worse.clone(),
            work_worse,
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        while let Some((obj_b, sol_b)) = sess_checked.next_step().unwrap().map(|step| build_sol(step, n_better)) {
            sess_checked.submit_solution(obj_b, &sol_b, Some(obj_b)).unwrap();
        }
        assert!(sess_checked.is_solver_within_tol());
        assert!(!sess_checked.is_certified());
        assert!(sess_checked.finish_choices(true, true).is_err());
        let chk_out = sess_checked.finish_choices(true, false).unwrap();
        assert!(chk_out.solver_within_tol);
        assert!(!chk_out.certified_global);
        assert_eq!(chk_out.total_cost.levels[0].valued(), cost_worse.levels[0].valued());
    }

    #[test]
    fn milp_session_carry_inf_probe_rejects_worse_prefix_without_disabling_optimal_inf_branch() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        // `Carry` schedule (4 levels: `[seq0, seq1, main0, main1]`):
        // - Branch A (`na_root -> na_main`): `seq0 = T`, `seq1 = 0`, `main0 = +inf`, `main1 = 0`.
        // - Branch C (`nc_root` leaf):       `seq0 = T*(1 + 1e-7)` (admitted under level-0 slack),
        //                                    `seq1 = 0`, `main0 = 0`, `main1 = 0`.
        // Lexicographically `A < C` because level 0 of A is strictly cheaper than C!
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target,
            schedule: PriceSchedule::Carry,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let work_a_seq = Work {
            operations: 1_000_000_000.0,
            ..Work::default()
        };
        let work_a_main = Work::default();
        let work_c_seq = Work {
            operations: 1_000_000_100.0, // +1e-7 relative -> inside level-0 FEASIBLE_SLACK
            ..Work::default()
        };

        let mut g = ExtractGraph::new(3, 4);
        let na_root = g.add_node(0, "TermClamp", vec![1, 1, 1], spec.work_to_cost(&work_a_seq, 0.0, true)).unwrap();
        let nc_root = g.add_node(0, "TermLeaf", vec![2], spec.work_to_cost(&work_c_seq, 0.0, true)).unwrap();
        let na_main = g.add_node(
            1,
            "TermLeaf",
            vec![2],
            spec.work_to_cost(&work_a_main, f64::INFINITY, false),
        ).unwrap();
        let n_lit = g.add_node(2, "0", vec![], MultiLevelCost::zero(4)).unwrap();
        let node_works = vec![
            (work_a_seq.clone(), true, 0.0),
            (work_c_seq.clone(), true, 0.0),
            (work_a_main.clone(), false, f64::INFINITY),
            (Work::default(), false, 0.0),
        ];

        let cost_a = spec.sum_nodes_to_cost(&node_works, &[na_root, na_main, n_lit]).unwrap();
        let cost_c = spec.sum_nodes_to_cost(&node_works, &[nc_root, n_lit]).unwrap();
        assert!(cost_a.levels[0].valued() < cost_c.levels[0].valued());
        assert!(cost_c.levels[0].valued() < cost_a.levels[0].valued() * (1.0 + FEASIBLE_SLACK));
        assert!(cost_a.levels[2].valued().is_infinite());
        assert_eq!(cost_c.levels[2].valued(), 0.0);

        let greedy = extract_greedy_dag_with(&g, 0, |ns| spec.sum_nodes_to_cost(&node_works, ns).unwrap()).unwrap();
        let base = build_milp_base(&g, 0);
        let col_of = |nid: usize| base.candidate_node_ids.iter().position(|&id| id == nid).unwrap();
        let col_a_root = col_of(na_root);
        let col_c_root = col_of(nc_root);
        let col_a_main = col_of(na_main);
        let col_lit = col_of(n_lit);

        let build_branch_sol = |step: &MilpProblem, active_cols: &[usize]| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[col_lit] = 1.0;
            for &c in active_cols {
                sol[c] = 1.0;
            }
            // Assign valid topological order if the base graph contains cyclic order vars.
            if base.num_order_vars >= 2 && active_cols.contains(&col_a_main) {
                let order_base = base.candidate_node_ids.len();
                sol[order_base] = 1.0;
                sol[order_base + 1] = 0.0;
            }
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] == 0 && a == 1.0 && step.row_lower[r] == 0.0 && step.row_upper[r].is_infinite() {
                        bound_col = Some(c);
                    } else if a < 0.0 && sol[c] > 0.0 {
                        req += -a * sol[c];
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        let mut sess = MilpSession::new_region(
            g,
            node_works,
            spec,
            0,
            true,
            false,
            greedy.clone(),
            greedy.total_cost,
            work_a_main,
            work_a_seq,
            f64::INFINITY,
            base.clone(),
        )
        .unwrap();

        // Depth 0: optimal branch A.
        let (o0, x0) = build_branch_sol(sess.next_step().unwrap().expect("depth 0"), &[col_a_root, col_a_main]);
        sess.submit_solution(o0, &x0, Some(o0)).unwrap();

        // Depth 1: optimal branch A (`seq1 = 0`).
        let (o1, x1) = build_branch_sol(sess.next_step().unwrap().expect("depth 1"), &[col_a_root, col_a_main]);
        sess.submit_solution(o1, &x1, Some(o1)).unwrap();

        // Depth 2 `InfProbe`: `na_main` has `+inf` at level 2. Solver returns slack-admitted C!
        let (rows_before, o_c, x_c) = {
            let s2_inf = sess.next_step().unwrap().expect("depth 2 InfProbe");
            assert_eq!(s2_inf.cost_vec[col_a_main], 1.0);
            let (o_c, x_c) = build_branch_sol(s2_inf, &[col_c_root]);
            (s2_inf.row_lower.len(), o_c, x_c)
        };
        assert_eq!(o_c, 0.0);
        sess.submit_solution(o_c, &x_c, Some(0.0)).unwrap();

        // Session MUST retry `InfProbe` with an exact no-good cut excluding C, WITHOUT disabling `na_main`!
        let (rows_after, o_a, x_a) = {
            let s2_retry = sess.next_step().unwrap().expect("retried depth 2 InfProbe");
            assert_eq!(s2_retry.var_upper[col_a_main], 1.0);
            assert_eq!(s2_retry.cost_vec[col_a_main], 1.0);
            let (o_a, x_a) = build_branch_sol(s2_retry, &[col_a_root, col_a_main]);
            (s2_retry.row_lower.len(), o_a, x_a)
        };
        assert!(rows_after > rows_before);
        // Re-submitting excluded C MUST be rejected!
        assert!(sess.submit_solution(o_c, &x_c, Some(0.0)).is_err());

        // Now only branch A is feasible (`opt_value = 1.0`, `dual_bound = 1.0`).
        assert_eq!(o_a, 1.0);
        sess.submit_solution(o_a, &x_a, Some(1.0)).unwrap();

        // Depth 3: optimal branch A (`main1 = 0`).
        let (o3, x3) = build_branch_sol(sess.next_step().unwrap().expect("depth 3"), &[col_a_root, col_a_main]);
        sess.submit_solution(o3, &x3, Some(o3)).unwrap();
        assert!(sess.next_step().unwrap().is_none());

        let outcome = sess.finish_choices(true, true).expect("branch A exact-certified globally optimal");
        assert!(outcome.certified_global);
        assert_eq!(outcome.total_cost.levels[0].valued(), cost_a.levels[0].valued());
        assert!(outcome.total_cost.levels[2].valued().is_infinite());
    }

    #[test]
    fn validate_milp_primal_reply_enforces_exact_large_nogood_cuts_and_finiteness() {
        // 1. Large binary no-good cut (`k = 100_002`, where `PRIMAL_TOL * 100_001 > 1.0` would let
        //    an excluded all-ones binary mask pass floating-point CSR slack): exact integer check rejects!
        let k = 100_002usize;
        let cut_cols: Vec<usize> = (0..k).collect();
        let step_cut = MilpProblem {
            width: k,
            cost_vec: vec![0.0; k],
            row_data: vec![1.0; k],
            row_indices: (0..k as i32).collect(),
            row_indptr: vec![0, k as i32],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![(k - 1) as f64],
            integrality: vec![1u8; k],
            var_lower: vec![0.0; k],
            var_upper: vec![1.0; k],
        };
        let all_ones = vec![1.0; k];
        assert!(
            validate_milp_primal_reply(&step_cut, std::slice::from_ref(&cut_cols), 0.0, &all_ones, Some(0.0))
                .is_err(),
            "exact binary no-good cut check must reject excluded assignment even at k=100,002"
        );
        let mut valid = all_ones;
        valid[0] = 0.0;
        validate_milp_primal_reply(&step_cut, &[cut_cols], 0.0, &valid, Some(0.0))
            .expect("dropping one variable satisfies the exact binary no-good cut");

        // 2. Non-finite CSR row `lhs` (`f64::MAX + f64::MAX -> +inf`) MUST be rejected!
        let step_row_inf = MilpProblem {
            width: 2,
            cost_vec: vec![0.0, 0.0],
            row_data: vec![f64::MAX, f64::MAX],
            row_indices: vec![0, 1],
            row_indptr: vec![0, 2],
            row_lower: vec![0.0],
            row_upper: vec![f64::INFINITY],
            integrality: vec![1u8, 1u8],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        assert!(
            validate_milp_primal_reply(&step_row_inf, &[], 0.0, &[1.0, 1.0], Some(0.0)).is_err(),
            "non-finite CSR row lhs must be rejected"
        );

        // 3. Non-finite objective `c · x` (`f64::MAX + f64::MAX -> +inf`) MUST be rejected!
        let step_obj_inf = MilpProblem {
            width: 2,
            cost_vec: vec![f64::MAX, f64::MAX],
            row_data: Vec::new(),
            row_indices: Vec::new(),
            row_indptr: vec![0],
            row_lower: Vec::new(),
            row_upper: Vec::new(),
            integrality: vec![1u8, 1u8],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        assert!(
            validate_milp_primal_reply(&step_obj_inf, &[], f64::MAX, &[1.0, 1.0], Some(f64::MAX))
                .is_err(),
            "non-finite objective evaluation must be rejected"
        );
    }

    #[test]
    fn milp_and_bnb_verify_canonical_chain_price_for_outlasted_dearer_chain() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;
        use rime_facts::work::Chain;

        // A target whose product latency is negative (`-1.0`), outside the monotone domain:
        // - Leaf A: chain `(exposed=2.5)` -> alone `chained(A) == 2.5`.
        // - Leaf B: chain `(exposed=2.5, products=0.5)` -> alone `chained(B) == 2.0`.
        // - In DAG `A + B`, `B.outlasts(A)` prunes `A` in canonical `parallel_chains`, so canonical
        //   price of `A + B` is `2.0` (NOT `max(2.5, 2.0) = 2.5`).
        // - Competing leaf C: `(exposed=2.0 + 2^-24)` -> `2.0 + 2^-24 > 2.0`.
        // Both pure-Rust B&B and `MilpSession::finish_certified` MUST NEVER prune `A + B` or
        // falsely certify `C` (across both Region Walk and Chunk Walk schedules).
        let mut facts = target_by_generation("sm90").unwrap();
        for clocks in facts.clocked.values_mut() {
            clocks.product = Some((-1.0, 0.0));
        }
        let target = PricedTarget::new(facts).unwrap();
        let chain_a = Chain {
            exposed: 2.5,
            ..Chain::default()
        };
        let chain_b = Chain {
            exposed: 2.5,
            products: 0.5,
            ..Chain::default()
        };
        let chain_c = Chain {
            exposed: 2.0 + f64::from_bits(0x3E70_0000_0000_0000), // 2 + 2^-24
            ..Chain::default()
        };
        assert!(chain_a.validate().is_ok());
        assert!(chain_b.validate().is_ok());
        assert!(chain_b.outlasts(&chain_a));

        let work_zero = Work::default();
        let work_a = Work {
            chains: vec![chain_a],
            ..Work::default()
        };
        let work_b = Work {
            chains: vec![chain_b],
            ..Work::default()
        };
        let work_c = Work {
            chains: vec![chain_c],
            ..Work::default()
        };

        // 1. Region Walk schedule:
        let spec = RegionPriceSpec {
            target: target.clone(),
            schedule: PriceSchedule::Walk,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let mut g = ExtractGraph::new(4, 2);
        let n_ab = g.add_node(0, "TermClamp", vec![1, 2, 2], spec.work_to_cost(&work_zero, 0.0, false)).unwrap();
        let n_c = g.add_node(0, "TermLeaf", vec![3], spec.work_to_cost(&work_c, 0.0, false)).unwrap();
        let n_a = g.add_node(1, "TermLeaf", vec![3], spec.work_to_cost(&work_a, 0.0, false)).unwrap();
        let n_b = g.add_node(2, "TermLeaf", vec![3], spec.work_to_cost(&work_b, 0.0, false)).unwrap();
        let n_lit = g.add_node(3, "0", vec![], MultiLevelCost::zero(2)).unwrap();
        let node_works = vec![
            (work_zero.clone(), false, 0.0),
            (work_c.clone(), false, 0.0),
            (work_a.clone(), false, 0.0),
            (work_b.clone(), false, 0.0),
            (Work::default(), false, 0.0),
        ];

        let cost_ab = spec.sum_nodes_to_cost(&node_works, &[n_ab, n_a, n_b, n_lit]).unwrap();
        let cost_c = spec.sum_nodes_to_cost(&node_works, &[n_c, n_lit]).unwrap();
        assert_eq!(cost_ab.levels[0].valued(), 2.0);
        assert_eq!(cost_ab.cmp_exact(&cost_c), std::cmp::Ordering::Less);

        // RegionRawWorkEvaluator disables subset pruning and evaluates canonical `A + B == 2.0`.
        let mut reg_eval = RegionRawWorkEvaluator::new(&spec, &node_works);
        assert!(!reg_eval.can_prune());
        let seed_c = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, n_c), (3, n_lit)]),
            chosen_nodes: vec![n_c, n_lit],
            total_cost: cost_c.clone(),
        };
        let solved_reg = extract_exact_dag_monotone_slice(
            &g,
            0,
            1024,
            reg_eval.can_prune(),
            seed_c.clone(),
            |_chosen, nodes, len, out| reg_eval.eval_into(&nodes[..len], out),
            |_chosen, nodes| spec.sum_nodes_to_cost(&node_works, nodes).unwrap(),
        )
        .unwrap();
        match solved_reg {
            ExactExtraction::Solved(best) => {
                assert_eq!(best.chosen_by_class.get(&0), Some(&n_ab));
                assert_eq!(best.total_cost.levels[0].valued(), 2.0);
            }
            other => panic!("expected Solved(A+B), got {other:?}"),
        }

        // Helper to build a feasible MILP solution picking column `pick_col` (plus optional lit col).
        let build_leaf_sol = |step: &MilpProblem, pick_col: usize, extra_col: Option<usize>| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            if let Some(ec) = extra_col {
                sol[ec] = 1.0;
            }
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] == 0
                        && a == 1.0
                        && step.row_lower[r] == 0.0
                        && step.row_upper[r].is_infinite()
                    {
                        bound_col = Some(c);
                    } else if (c == pick_col || extra_col == Some(c)) && a < 0.0 {
                        req += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        // Region `MilpSession::finish_certified()` MUST refuse suboptimal `C` even with spoofed dual!
        let mut sess_reg = MilpSession::new_region(
            g.clone(),
            node_works.clone(),
            spec.clone(),
            0,
            true,
            false,
            seed_c.clone(),
            cost_c.clone(),
            work_c.clone(),
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();
        let col_c = sess_reg
            .base
            .candidate_node_ids
            .iter()
            .position(|&nid| nid == n_c)
            .unwrap();
        let col_lit = sess_reg
            .base
            .candidate_node_ids
            .iter()
            .position(|&nid| nid == n_lit)
            .unwrap();
        while let Some((obj_c, sol_c)) = sess_reg
            .next_step()
            .unwrap()
            .map(|step| build_leaf_sol(step, col_c, Some(col_lit)))
        {
            sess_reg.submit_solution(obj_c, &sol_c, Some(obj_c)).unwrap();
        }
        assert!(!sess_reg.is_certified());
        assert!(sess_reg.finish_choices(true, true).is_err());
        assert!(!sess_reg.finish_choices(false, false).unwrap().certified_global);

        // 2. Chunk Walk schedule analogue:
        let cspec = ChunkPriceSpec {
            tokens: 64,
            keys: 64,
            values: 64,
            decay_keys: 0,
            apart: 0,
            across: false,
            readout_stride: 1,
            target,
            schedule: PriceSchedule::Walk,
            precision_names: Vec::new(),
            asks_default: true,
            dot_arith: None,
            dot_tpu_preset: None,
        };
        let mut cg = ExtractGraph::new(3, 2);
        let cn_ab = cg.add_node(0, "ChunkPair", vec![1, 2], cspec.work_to_cost(&work_zero, 0.0)).unwrap();
        let cn_c = cg.add_node(0, "ChunkPrefix", vec![], cspec.work_to_cost(&work_c, 0.0)).unwrap();
        let _cn_a = cg.add_node(1, "ChunkEntering", vec![], cspec.work_to_cost(&work_a, 0.0)).unwrap();
        let _cn_b = cg.add_node(2, "ChunkEntering", vec![], cspec.work_to_cost(&work_b, 0.0)).unwrap();
        let cworks = vec![
            (work_zero, 0.0),
            (work_c.clone(), 0.0),
            (work_a, 0.0),
            (work_b, 0.0),
        ];
        let cseed_c = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, cn_c)]),
            chosen_nodes: vec![cn_c],
            total_cost: cost_c.clone(),
        };
        let mut chunk_eval = ChunkCriticalPathEvaluator::new(&cg, &cspec, &cworks);
        assert!(!chunk_eval.can_prune());
        let solved_chunk = extract_exact_dag_monotone_slice(
            &cg,
            0,
            1024,
            chunk_eval.can_prune(),
            cseed_c.clone(),
            |chosen_by_cls, nodes, len, out| chunk_eval.eval_into(chosen_by_cls, &nodes[..len], 0, out),
            |chosen_by_cls, _nodes| cspec.price_dag_work_and_cost(&cg, &cworks, chosen_by_cls, 0).unwrap().1,
        )
        .unwrap();
        match solved_chunk {
            ExactExtraction::Solved(best) => {
                assert_eq!(best.chosen_by_class.get(&0), Some(&cn_ab));
                assert_eq!(best.total_cost.levels[0].valued(), 2.0);
            }
            other => panic!("expected Solved(A+B) in Chunk Walk, got {other:?}"),
        }

        let mut sess_chunk = MilpSession::new_chunk(
            cg.clone(),
            cworks,
            cspec,
            0,
            false,
            cseed_c,
            cost_c,
            work_c,
            build_milp_base(&cg, 0),
        )
        .unwrap();
        let col_c_chunk = sess_chunk
            .base
            .candidate_node_ids
            .iter()
            .position(|&nid| nid == cn_c)
            .unwrap();
        while let Some((obj_c, sol_c)) = sess_chunk
            .next_step()
            .unwrap()
            .map(|step| build_leaf_sol(step, col_c_chunk, None))
        {
            sess_chunk
                .submit_solution(obj_c, &sol_c, Some(obj_c))
                .unwrap();
        }
        assert!(!sess_chunk.is_certified());
        assert!(sess_chunk.finish_choices(true, true).is_err());
        assert!(!sess_chunk.finish_choices(false, false).unwrap().certified_global);
    }

    #[test]
    fn fused_and_carry_milp_and_bnb_ignore_unpriced_non_monotone_chains() {
        use crate::extract::build_milp_base;
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;
        use rime_facts::work::Chain;

        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        // A chain outside Walk's monotone domain (a negative exposed latency): Fused and Carry never
        // price chains, so it must neither disable pruning nor certification.
        let non_monotone_chain = Chain {
            exposed: -1.0,
            ..Chain::default()
        };
        assert!(!crate::pricing::chain_is_monotone_and_certifiable(&non_monotone_chain));

        let build_leaf_sol = |step: &MilpProblem, pick_col: usize, extra_col: Option<usize>| -> (f64, Vec<f64>) {
            let mut sol = vec![0.0; step.width];
            sol[pick_col] = 1.0;
            if let Some(ec) = extra_col {
                sol[ec] = 1.0;
            }
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] == 0
                        && a == 1.0
                        && step.row_lower[r] == 0.0
                        && step.row_upper[r].is_infinite()
                    {
                        bound_col = Some(c);
                    } else if (c == pick_col || extra_col == Some(c)) && a < 0.0 {
                        req += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            (obj, sol)
        };

        for schedule in [PriceSchedule::Fused, PriceSchedule::Carry] {
            let spec = RegionPriceSpec {
                target: target.clone(),
                schedule,
                stable: false,
                forbid_derivation_markers: false,
                forms_table: rime_facts::op_work::FormsTable::None,
                leaves: BTreeMap::from([(
                    0,
                    crate::pricing::LeafPriceInfo {
                        shape: vec![4],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                )]),
                params: Vec::new(),
                literals: None,
                expected_roots: None,
                states: Vec::new(),
                allowed_state_sides: None,
                rescaled_ops: Vec::new(),
            };
            let run_case = |with_chain: bool| -> ExactCost {
                let chains = if with_chain {
                    vec![non_monotone_chain]
                } else {
                    Vec::new()
                };
                let w_fast = Work {
                    operations: 1024.0,
                    device_bytes: 4096.0,
                    chains: chains.clone(),
                    ..Work::default()
                };
                let w_slow = Work {
                    operations: 8192.0,
                    device_bytes: 16384.0,
                    chains,
                    ..Work::default()
                };
                let mut g = ExtractGraph::new(2, 2);
                let n_fast = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&w_fast, 0.0, false)).unwrap();
                let n_slow = g.add_node(0, "TermLeaf", vec![1], spec.work_to_cost(&w_slow, 0.0, false)).unwrap();
                let n_lit = g.add_node(1, "0", vec![], MultiLevelCost::zero(2)).unwrap();
                let node_works = vec![
                    (w_fast.clone(), false, 0.0),
                    (w_slow.clone(), false, 0.0),
                    (Work::default(), false, 0.0),
                ];

                // B&B stays prunable and finds the exact optimum (`n_fast`).
                let mut eval = RegionRawWorkEvaluator::new(&spec, &node_works);
                assert!(eval.can_prune());
                let cost_slow = spec.sum_nodes_to_cost(&node_works, &[n_slow, n_lit]).unwrap();
                let seed_slow = ExtractionResult {
                    chosen_by_class: BTreeMap::from([(0, n_slow), (1, n_lit)]),
                    chosen_nodes: vec![n_slow, n_lit],
                    total_cost: cost_slow.clone(),
                };
                let solved = extract_exact_dag_monotone_slice(
                    &g,
                    0,
                    1024,
                    eval.can_prune(),
                    seed_slow.clone(),
                    |_chosen, nodes, len, out| eval.eval_into(&nodes[..len], out),
                    |_chosen, nodes| spec.sum_nodes_to_cost(&node_works, nodes).unwrap(),
                )
                .unwrap();
                let bnb_cost = match solved {
                    ExactExtraction::Solved(best) => {
                        assert_eq!(best.chosen_by_class.get(&0), Some(&n_fast));
                        best.total_cost
                    }
                    other => panic!("expected Solved(n_fast), got {other:?}"),
                };

                // Forced MILP (`exact=true`, `solver_within_tol` starts true) finishes cleanly.
                let mut sess = MilpSession::new_region(
                    g.clone(),
                    node_works,
                    spec.clone(),
                    0,
                    true,
                    false,
                    seed_slow,
                    cost_slow,
                    w_slow,
                    Work::default(),
                    0.0,
                    build_milp_base(&g, 0),
                )
                .unwrap();
                let col_fast = sess
                    .base
                    .candidate_node_ids
                    .iter()
                    .position(|&nid| nid == n_fast)
                    .unwrap();
                let col_lit = sess
                    .base
                    .candidate_node_ids
                    .iter()
                    .position(|&nid| nid == n_lit)
                    .unwrap();
                while let Some((obj, sol)) = sess
                    .next_step()
                    .unwrap()
                    .map(|step| build_leaf_sol(step, col_fast, Some(col_lit)))
                {
                    sess.submit_solution(obj, &sol, Some(obj)).unwrap();
                }
                let outcome = sess.finish_choices(true, false).unwrap();
                assert!(outcome.solver_within_tol);
                assert!(outcome.certified_global);
                assert_eq!(outcome.total_cost, bnb_cost);
                outcome.total_cost
            };

            let clean_cost = run_case(false);
            let chained_cost = run_case(true);
            assert_eq!(clean_cost, chained_cost);

            // Chunk analogue under `Fused` and `Carry` also ignores unpriced non-monotone chains.
            let cspec = ChunkPriceSpec {
                tokens: 64,
                keys: 64,
                values: 64,
                decay_keys: 0,
                apart: 0,
                across: false,
                readout_stride: 1,
                target: target.clone(),
                schedule,
                precision_names: Vec::new(),
                asks_default: true,
                dot_arith: None,
                dot_tpu_preset: None,
            };
            let run_chunk_case = |with_chain: bool| -> ExactCost {
                let chains = if with_chain {
                    vec![non_monotone_chain]
                } else {
                    Vec::new()
                };
                let w_fast = Work {
                    operations: 1024.0,
                    device_bytes: 4096.0,
                    chains: chains.clone(),
                    ..Work::default()
                };
                let w_slow = Work {
                    operations: 8192.0,
                    device_bytes: 16384.0,
                    chains,
                    ..Work::default()
                };
                let mut g = ExtractGraph::new(1, 2);
                let n_fast = g.add_node(0, "ChunkEntering", vec![], cspec.work_to_cost(&w_fast, 0.0)).unwrap();
                let _n_slow = g.add_node(0, "ChunkPrefix", vec![], cspec.work_to_cost(&w_slow, 0.0)).unwrap();
                let cworks = vec![(w_fast.clone(), 0.0), (w_slow, 0.0)];
                let ceval = ChunkCriticalPathEvaluator::new(&g, &cspec, &cworks);
                assert!(ceval.can_prune());
                let opt_cost = cspec
                    .price_dag_work_and_cost(&g, &cworks, &BTreeMap::from([(0, n_fast)]), 0)
                    .unwrap()
                    .1;
                let seed_fast = ExtractionResult {
                    chosen_by_class: BTreeMap::from([(0, n_fast)]),
                    chosen_nodes: vec![n_fast],
                    total_cost: opt_cost.clone(),
                };
                let mut sess = MilpSession::new_chunk(
                    g.clone(),
                    cworks,
                    cspec.clone(),
                    0,
                    true,
                    seed_fast,
                    opt_cost,
                    w_fast,
                    build_milp_base(&g, 0),
                )
                .unwrap();
                let col_fast = sess
                    .base
                    .candidate_node_ids
                    .iter()
                    .position(|&nid| nid == n_fast)
                    .unwrap();
                while let Some((obj, sol)) = sess
                    .next_step()
                    .unwrap()
                    .map(|step| build_leaf_sol(step, col_fast, None))
                {
                    sess.submit_solution(obj, &sol, Some(obj)).unwrap();
                }
                let outcome = sess.finish_choices(true, false).unwrap();
                assert!(outcome.solver_within_tol);
                assert!(outcome.certified_global);
                outcome.total_cost
            };
            assert_eq!(run_chunk_case(false), run_chunk_case(true));
        }
    }

    #[test]
    fn tied_nonzero_alternatives_certify_through_canonical_fallback_with_oracle() {
        use crate::extract::build_milp_base;
        use crate::milp::{LpDualProposal, MilpError, MilpOptionValue, MilpProposal, MilpSolverIdentity};
        use rime_facts::catalog::target_by_generation;
        use rime_facts::work::PricedTarget;

        struct NoLpOracle;
        impl MilpOracle for NoLpOracle {
            fn identity(&self, _: &[(String, MilpOptionValue)]) -> Result<MilpSolverIdentity, MilpError> {
                Ok(MilpSolverIdentity {
                    solver_name: "no-lp",
                    major: 1,
                    minor: 0,
                    patch: 0,
                    options: Vec::new(),
                    defaults: Vec::new(),
                    feasible_slack: 0.0,
                    checker_version: 1,
                })
            }
            fn solve(&self, _: &MilpProblem, _: &[(String, MilpOptionValue)]) -> Result<MilpProposal, MilpError> {
                Err(MilpError::SolverFailure("unused".into()))
            }
            fn solve_lp(
                &self,
                _: &MilpProblem,
                _: &[(String, MilpOptionValue)],
            ) -> Result<Option<LpDualProposal>, MilpError> {
                Ok(None)
            }
        }

        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: rime_facts::op_work::FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                crate::pricing::LeafPriceInfo {
                    shape: vec![4],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        let work = Work {
            operations: 1024.0,
            device_bytes: 4096.0,
            ..Work::default()
        };
        let cost = spec.work_to_cost(&work, 0.0, false);
        let mut g = ExtractGraph::new(1, 2);
        let n_a = g.add_node(0, "AltA", vec![], cost.clone()).unwrap();
        let _n_b = g.add_node(0, "AltB", vec![], cost.clone()).unwrap();
        let node_works = vec![(work.clone(), false, 0.0), (work.clone(), false, 0.0)];
        let exact_cost = spec.sum_nodes_to_cost(&node_works, &[n_a]).unwrap();
        let seed = ExtractionResult {
            chosen_by_class: BTreeMap::from([(0, n_a)]),
            chosen_nodes: vec![n_a],
            total_cost: exact_cost.clone(),
        };
        let mut sess = MilpSession::new_region(
            g.clone(),
            node_works,
            spec.clone(),
            0,
            true,
            false,
            seed,
            exact_cost.clone(),
            work,
            Work::default(),
            0.0,
            build_milp_base(&g, 0),
        )
        .unwrap();

        // Confirm the directed-downward lower-bound gadget strictly undercuts the exact tie.
        let (gadget_p, gadget_obj, inc_choice) = sess
            .build_region_cert_gadget(&spec, &BTreeMap::from([(0, n_a)]), &exact_cost)
            .expect("region cert gadget must construct");
        assert_eq!(
            certify_optimal_choice_outcome(&gadget_p, &gadget_obj, &inc_choice, Some(&NoLpOracle), 64),
            CertOutcome::Suboptimal,
            "rounded lower-bound gadget must undercut a canonical tie"
        );

        let col_a = sess
            .base
            .candidate_node_ids
            .iter()
            .position(|&nid| nid == n_a)
            .unwrap();
        while let Some(step) = sess.next_step().unwrap() {
            let mut sol = vec![0.0; step.width];
            sol[col_a] = 1.0;
            for r in 0..step.row_lower.len() {
                let s = step.row_indptr[r] as usize;
                let e = step.row_indptr[r + 1] as usize;
                let mut bound_col = None;
                let mut req = 0.0f64;
                for k in s..e {
                    let c = step.row_indices[k] as usize;
                    let a = step.row_data[k];
                    if step.integrality[c] == 0
                        && a == 1.0
                        && step.row_lower[r] == 0.0
                        && step.row_upper[r].is_infinite()
                    {
                        bound_col = Some(c);
                    } else if c == col_a && a < 0.0 {
                        req += -a;
                    }
                }
                if let Some(bc) = bound_col
                    && req > sol[bc]
                {
                    sol[bc] = req;
                }
            }
            let obj: f64 = (0..step.width).map(|j| step.cost_vec[j] * sol[j]).sum();
            sess.submit_solution(obj, &sol, Some(obj)).unwrap();
        }
        // Checked finalization with an oracle must fall through to canonical B&B + Lean-proved
        // `check_search_cover` and certify `n_a`.
        let outcome = sess
            .finish_choices_with_oracle(true, true, Some(&NoLpOracle))
            .expect("canonical tie must remain certified when oracle gadget undercuts");
        assert!(outcome.certified_global);
        assert_eq!(outcome.total_cost, exact_cost);

        // Tampered search-cover witness (omitting the second alternative) must be rejected by
        // `certify_region_globally_optimal` when `check_optimal` undercuts.
        let tampered_tree = crate::validate::search::SearchTree {
            nodes: vec![
                crate::validate::search::SearchNode::Split(n_a),
                crate::validate::search::SearchNode::Infeasible(
                    crate::validate::search::SearchRow::Root(0),
                ),
                crate::validate::search::SearchNode::Complete,
            ],
            cycle_indptr: vec![0],
            cycle_nodes: vec![],
        };
        let certified_tampered = certify_region_globally_optimal(
            &g,
            &sess.region_works,
            &spec,
            0,
            &BTreeMap::from([(0, n_a)]),
            &exact_cost,
            Some(&NoLpOracle),
            Some(&tampered_tree),
            64,
            64,
        )
        .unwrap();
        assert!(
            !certified_tampered,
            "tampered search-cover tree omitting AltB must never certify"
        );
    }
}
