//! Exact liveness analysis, sweep-line peak-memory evaluation, certified MILP activation-remat
//! planning (over the untrusted [`crate::milp::MilpOracle`] seam), and `O(S * L^3)` heterogeneous
//! chain-checkpointing DP (`rime_algebra::remat`).
//!
//! Architecture & trust boundary:
//! - Pure safe Rust (`#![forbid(unsafe_code)]`, zero solver linkage).
//! - Dropped residuals remain live during forward `[start, forward_end)` AND during backward
//!   rematerialization `[recompute_start, end)` (plus optional unit `recompute_scratch` and
//!   `required_when_dropped` producer-input lifetime extensions), freeing strictly the cross-layer
//!   retention gap `[forward_end, recompute_start)`.
//! - Peak live memory has one evaluator, `live::live_profile`, proved in Verus to be the maximum over
//!   every time of the bytes live (`rust/verus/rime_remat_live.rs`).
//! - Every MILP proposal returned by an untrusted oracle is checked for exact integer feasibility
//!   via [`evaluate_peak`], strict relative objective agreement, and independent optimality
//!   certification (sound outward-rounded LP weak duality via `MilpOracle::solve_lp` with zero
//!   tolerance promotion + exact `ExactSum` branch-and-bound refutation/proof). Any float-tolerance
//!   budget violation emits exact cover cuts across all violated time points with cycle detection
//!   and no arbitrary round cap.

mod cert;
mod chain;
mod dag_plan;
mod live;
mod liveness;
mod milp;
mod sweep;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

pub use chain::{ChainAction, ChainRematPlan, plan_chain_remat};
pub use dag_plan::{DagRematPlan, plan_dag_remat};
pub use liveness::{
    DagLiveness, DagOp, TensorLifetime, compute_dag_liveness, replay_dag_remat_peak,
};
pub use milp::{plan_schedule_remat, plan_schedule_remat_with_budget};
pub use sweep::{PeakEvaluation, evaluate_peak};

#[derive(Debug, Clone, PartialEq, Error)]
pub enum RematError {
    #[error("invalid rematerialization input: {0}")]
    InvalidInput(String),
    #[error(
        "memory budget {budget_bytes} bytes is infeasible: minimum reachable peak requires {min_peak_bytes} bytes"
    )]
    Infeasible {
        budget_bytes: u64,
        min_peak_bytes: u64,
    },
    #[error(
        "memory budget {budget_bytes} bytes is infeasible: provable lower bound on peak requires at least {lower_bound_bytes} bytes"
    )]
    InfeasibleLowerBound {
        budget_bytes: u64,
        lower_bound_bytes: u64,
    },
    #[error("MILP oracle failed during rematerialization planning: {0}")]
    Oracle(#[from] crate::milp::MilpError),
    #[error("untrusted MILP oracle returned an invalid rematerialization proposal: {0}")]
    InvalidProposal(String),
}

/// One atomic rematerialization decision unit (e.g. a layer, sub-block, or activation group).
#[derive(Debug, Clone, PartialEq)]
pub struct RematUnit {
    pub recompute_cost: f64,
    /// Optional working scratch `(scratch_start, scratch_end, scratch_bytes)` allocated ONLY when
    /// this unit is dropped (`drop[u] == true`).
    pub recompute_scratch: Option<(u32, u32, u64)>,
    /// Storage-group lifetime extensions `(storage_group, start, end, bytes)` kept live ONLY when
    /// this unit is dropped (`drop[u] == true`) — e.g. producer inputs required to re-execute the
    /// forward op that regenerates a dropped residual. Sharing `storage_group` with the producer
    /// tensor's base span prevents double-counting when the input is already live.
    pub required_when_dropped: Vec<(u32, u32, u32, u64)>,
}

/// One buffer interval `[start, end)` in a compiled or traced execution schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveSpan {
    /// Physical storage slot id: buffers sharing `storage_group` alias memory, so live memory
    /// contributed at time `t` is the maximum `bytes` across spans active in that group at `t`.
    pub storage_group: u32,
    pub start: u32,
    pub end: u32,
    pub bytes: u64,
    /// Optional rematerialization unit owning this forward residual. When dropped, the buffer is
    /// live during `[start, forward_end)` and rematerialized during `[recompute_start, end)`
    /// (freeing strictly `[forward_end, recompute_start)` unless its `stack_group` is unbuilt).
    pub remat_unit: Option<u32>,
    /// Exclusive end step of forward uses (`start < forward_end <= recompute_start <= end`) when
    /// `remat_unit` is `Some(_)`.
    pub forward_end: u32,
    /// Inclusive start step of backward rematerialization (`forward_end <= recompute_start <= end`)
    /// when `remat_unit` is `Some(_)`. Set equal to `end` only for buffers proven never to require
    /// backward materialization (e.g. an unbuilt stack output).
    pub recompute_start: u32,
    /// Optional scan-stack group id: if every non-fill span in the group is rematerializable and
    /// all of their owning units are dropped, the entire stack (including `is_stack_fill` spans)
    /// is never allocated.
    pub stack_group: Option<u32>,
    /// Whether this span only initializes or fills a `stack_group` inside its loop.
    pub is_stack_fill: bool,
}

/// Complete schedule-aware activation-rematerialization planning problem.
#[derive(Debug, Clone, PartialEq)]
pub struct RematProblem {
    pub spans: Vec<LiveSpan>,
    pub units: Vec<RematUnit>,
    /// Implication edges `(a, b)` requiring `drop[a] => drop[b]`.
    pub dependencies: Vec<(u32, u32)>,
    /// Strict exact integer upper bound on peak live bytes across the entire schedule.
    pub memory_budget_bytes: u64,
}

/// Verified activation-rematerialization plan for a [`RematProblem`].
#[derive(Debug, Clone, PartialEq)]
pub struct RematPlan {
    pub drop_units: Vec<bool>,
    pub peak_bytes: u64,
    pub peak_time: u32,
    pub baseline_peak_bytes: u64,
    pub recompute_cost: f64,
    pub solver_calls: usize,
    /// Whether global optimality was independently certified in pure Rust (exact outward-rounded
    /// LP weak duality or exact `ExactSum` branch-and-bound), never inferred from solver tolerance.
    pub certified_optimal: bool,
}

pub(crate) struct StackEligibility {
    pub(crate) eligible: BTreeMap<u32, Vec<usize>>,
}

pub(crate) fn compute_stack_eligibility(problem: &RematProblem) -> StackEligibility {
    let mut non_fill_units: BTreeMap<u32, Option<BTreeSet<usize>>> = BTreeMap::new();
    for span in &problem.spans {
        let Some(stack) = span.stack_group else {
            continue;
        };
        if span.is_stack_fill {
            continue;
        }
        let entry = non_fill_units
            .entry(stack)
            .or_insert_with(|| Some(BTreeSet::new()));
        match (entry, span.remat_unit) {
            (Some(units), Some(u)) => {
                units.insert(u as usize);
            }
            (slot, None) => {
                *slot = None;
            }
            (None, Some(_)) => {}
        }
    }
    let eligible = non_fill_units
        .into_iter()
        .filter_map(|(stack, units_opt)| {
            let units = units_opt?;
            if units.is_empty() {
                None
            } else {
                Some((stack, units.into_iter().collect()))
            }
        })
        .collect();
    StackEligibility { eligible }
}

pub(crate) fn unbuilt_stacks(eligibility: &StackEligibility, drop_units: &[bool]) -> BTreeSet<u32> {
    let mut unbuilt = BTreeSet::new();
    for (&stack, units) in &eligibility.eligible {
        if units.iter().all(|&u| drop_units[u]) {
            unbuilt.insert(stack);
        }
    }
    unbuilt
}

pub(crate) fn has_drop_increasing_memory(problem: &RematProblem) -> bool {
    problem.units.iter().any(|u| {
        matches!(u.recompute_scratch, Some((_, _, b)) if b > 0)
            || u.required_when_dropped.iter().any(|&(_, _, _, b)| b > 0)
    })
}

/// Validates a [`RematProblem`] structurally and ensures live byte sums never overflow `u64`.
pub fn validate_problem(problem: &RematProblem) -> Result<(), RematError> {
    let num_units = problem.units.len();
    let mut max_per_group: BTreeMap<u32, u64> = BTreeMap::new();
    let mut scratch_total: u128 = 0;

    for (u, unit) in problem.units.iter().enumerate() {
        if !unit.recompute_cost.is_finite() || unit.recompute_cost < 0.0 {
            return Err(RematError::InvalidInput(format!(
                "unit {u} recompute_cost must be finite and non-negative, got {}",
                unit.recompute_cost
            )));
        }
        if let Some((s_start, s_end, s_bytes)) = unit.recompute_scratch {
            if s_start >= s_end {
                return Err(RematError::InvalidInput(format!(
                    "unit {u} recompute_scratch must satisfy start < end, got [{s_start}, {s_end})"
                )));
            }
            scratch_total += u128::from(s_bytes);
        }
        for (ext_idx, &(sg, e_start, e_end, e_bytes)) in
            unit.required_when_dropped.iter().enumerate()
        {
            if e_start >= e_end {
                return Err(RematError::InvalidInput(format!(
                    "unit {u} required_when_dropped[{ext_idx}] must satisfy start < end, got [{e_start}, {e_end})"
                )));
            }
            let slot = max_per_group.entry(sg).or_insert(0);
            *slot = (*slot).max(e_bytes);
        }
    }
    for (idx, &(a, b)) in problem.dependencies.iter().enumerate() {
        if (a as usize) >= num_units || (b as usize) >= num_units {
            return Err(RematError::InvalidInput(format!(
                "dependency {idx} ({a} -> {b}) references unit outside 0..{num_units}"
            )));
        }
    }
    for (idx, span) in problem.spans.iter().enumerate() {
        if span.start >= span.end {
            return Err(RematError::InvalidInput(format!(
                "span {idx} must satisfy start < end, got [{}, {})",
                span.start, span.end
            )));
        }
        if span.is_stack_fill && span.stack_group.is_none() {
            return Err(RematError::InvalidInput(format!(
                "span {idx} sets is_stack_fill=true without a stack_group"
            )));
        }
        if let Some(u) = span.remat_unit {
            if (u as usize) >= num_units {
                return Err(RematError::InvalidInput(format!(
                    "span {idx} remat_unit {u} is outside 0..{num_units}"
                )));
            }
            if span.is_stack_fill {
                return Err(RematError::InvalidInput(format!(
                    "span {idx} cannot be both is_stack_fill and owned by remat_unit {u}"
                )));
            }
            if span.forward_end <= span.start || span.forward_end > span.end {
                return Err(RematError::InvalidInput(format!(
                    "span {idx} forward_end {} must satisfy {} < forward_end <= {}",
                    span.forward_end, span.start, span.end
                )));
            }
            if span.recompute_start < span.forward_end || span.recompute_start > span.end {
                return Err(RematError::InvalidInput(format!(
                    "span {idx} recompute_start {} must satisfy {} <= recompute_start <= {}",
                    span.recompute_start, span.forward_end, span.end
                )));
            }
        }
        let slot = max_per_group.entry(span.storage_group).or_insert(0);
        *slot = (*slot).max(span.bytes);
    }
    let total_upper: u128 =
        max_per_group.values().map(|&b| u128::from(b)).sum::<u128>() + scratch_total;
    if total_upper > u128::from(u64::MAX) {
        return Err(RematError::InvalidInput(
            "sum of storage-group and scratch byte upper bounds exceeds u64::MAX".into(),
        ));
    }
    Ok(())
}
