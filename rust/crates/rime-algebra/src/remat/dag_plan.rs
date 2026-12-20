//! Replay-aware whole-DAG activation rematerialization planning (`rime_algebra::remat::dag_plan`).
//!
//! Combines:
//! - Full-schedule `O(N + U log N)` unavoidable-bytes sweep + per-window [`PeakCapacityBound`]
//!   extraction (`build_dag_capacity_bounds`), immediately rejecting schedules with unavoidable
//!   over-budget steps anywhere in forward or backward execution.
//! - Replay-exact non-separable branch-and-bound with sound multi-window pruning, strict
//!   incumbent preservation on finite budgets, and exact vs capacity-pruned infeasibility
//!   distinction (`RematError::Infeasible` vs `RematError::InfeasibleLowerBound`).
//! - One shared MILP-to-DAG replay verification & finalization helper (`finalize_milp_dag_plan`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use rime_facts::exact::ExactSum;

use crate::extract::cmp_sums;
use crate::milp::{MilpError, MilpOptionValue, MilpOracle};

use super::cert::{PeakCapacityBound, cmp_exact_cost_density};
use super::liveness::{
    AnalyzedDag, DagOp, TensorLifetime, analyze_dag, build_dag_remat_problem_analyzed,
    dag_is_non_separable, replay_dag_remat_peak_analyzed,
};
use super::{RematError, RematPlan, plan_schedule_remat_with_budget};

/// Verified activation-rematerialization plan for an SSA [`DagOp`] graph, cross-checked against
/// independent concrete expanded-schedule replay ([`super::replay_dag_remat_peak`]).
#[derive(Debug, Clone, PartialEq)]
pub struct DagRematPlan {
    pub dropped_tensors: Vec<u32>,
    pub plan: RematPlan,
    pub replayed_peak_bytes: u64,
}

/// Sweeps unavoidable live bytes across EVERY step `0..ops.len()` of the baseline schedule and
/// extracts one sound [`PeakCapacityBound`] for every elementary over-budget window.
///
/// Immediately returns `Err(RematError::InfeasibleLowerBound)` in `O(N + U log N)` if ANY step
/// has unavoidable non-droppable live bytes strictly exceeding `memory_budget_bytes`.
fn build_dag_capacity_bounds(
    analyzed: &AnalyzedDag,
    ops: &[DagOp],
    unit_tensors: &[u32],
    memory_budget_bytes: u64,
) -> Result<Vec<PeakCapacityBound>, RematError> {
    let n_ops = ops.len();
    let n = unit_tensors.len();
    if n_ops == 0 {
        return Ok(Vec::new());
    }

    // 1. Exact baseline live bytes at every original op step `t in 0..n_ops` via O(N + V) diff.
    let mut base_diff = vec![0i128; n_ops + 1];
    for lt in &analyzed.liveness.lifetimes {
        let b = i128::from(lt.bytes);
        if b == 0 {
            continue;
        }
        let s = (lt.start as usize).min(n_ops);
        let e = (lt.end as usize).min(n_ops);
        if s < e {
            base_diff[s] += b;
            base_diff[e] -= b;
        }
    }
    let mut base_live = vec![0u64; n_ops];
    let mut cur_live: i128 = 0;
    for (slot, &delta) in base_live.iter_mut().zip(base_diff.iter()) {
        cur_live += delta;
        *slot = cur_live as u64;
    }

    // 2. Exact sound droppable window `[win_start[u], win_end[u])` for every unit `u`:
    //    a dropped tensor `tid` can ONLY be absent at step `t` after its last forward use
    //    (`free_end`) and before its first backward use strictly after `free_end` (and while
    //    alive in baseline, `t < lt.end`). Kept siblings stay live, so dropping `u` saves at most
    //    `lt.bytes`.
    let by_tid: BTreeMap<u32, &TensorLifetime> = analyzed
        .liveness
        .lifetimes
        .iter()
        .map(|lt| (lt.tensor, lt))
        .collect();
    let mut bwd_uses: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (step, op) in ops.iter().enumerate() {
        if op.is_backward {
            for &inp in &op.inputs {
                bwd_uses.entry(inp).or_default().push(step);
            }
        }
    }

    let mut win_start = vec![0usize; n];
    let mut win_end = vec![0usize; n];
    let mut unit_bytes = vec![0u128; n];
    let mut save_diff = vec![0i128; n_ops + 1];
    let mut cut_points: Vec<usize> = Vec::with_capacity(2 * n + 2);
    cut_points.push(0);
    cut_points.push(n_ops);

    for (u, &tid) in unit_tensors.iter().enumerate() {
        let lt = by_tid[&tid];
        let free_end = analyzed.last_fwd_use[tid as usize]
            .or(analyzed.def_op[tid as usize])
            .unwrap_or(0)
            + 1;
        let first_bwd_after_free = bwd_uses.get(&tid).and_then(|steps| {
            let idx = steps.partition_point(|&b| b < free_end);
            steps.get(idx).copied()
        });
        let s = free_end.min(n_ops);
        let e = first_bwd_after_free
            .unwrap_or(lt.end as usize)
            .min(lt.end as usize)
            .min(n_ops);
        if s < e && lt.bytes > 0 {
            win_start[u] = s;
            win_end[u] = e;
            unit_bytes[u] = u128::from(lt.bytes);
            let b = i128::from(lt.bytes);
            save_diff[s] += b;
            save_diff[e] -= b;
            cut_points.push(s);
            cut_points.push(e);
        }
    }

    // 3. Full-schedule unavoidable-bytes check (`O(N)`): reject immediately if ANY step's
    //    unavoidable live bytes strictly exceed `memory_budget_bytes`.
    let mut cur_save: i128 = 0;
    let mut max_unavoidable: u64 = 0;
    for (&bl, &delta) in base_live.iter().zip(save_diff.iter()) {
        cur_save += delta;
        let unavoidable = bl.saturating_sub(cur_save as u64);
        max_unavoidable = max_unavoidable.max(unavoidable);
    }
    if max_unavoidable > memory_budget_bytes {
        return Err(RematError::InfeasibleLowerBound {
            budget_bytes: memory_budget_bytes,
            lower_bound_bytes: max_unavoidable,
        });
    }

    // 4. Partition `0..n_ops` into <= 2*U + 1 elementary intervals where the set of active
    //    droppable units is constant, keeping one `PeakCapacityBound` per over-budget interval.
    cut_points.sort_unstable();
    cut_points.dedup();
    let mut bounds: Vec<(u64, PeakCapacityBound)> = Vec::new();
    for pair in cut_points.windows(2) {
        let (p, q) = (pair[0], pair[1]);
        if p >= q {
            continue;
        }
        let max_base = base_live[p..q].iter().copied().max().unwrap_or(0);
        if max_base <= memory_budget_bytes {
            continue;
        }
        let mut max_save = vec![0u128; n];
        let mut total_save: u128 = 0;
        for (u, save_slot) in max_save.iter_mut().enumerate() {
            if unit_bytes[u] > 0 && win_start[u] <= p && q <= win_end[u] {
                *save_slot = unit_bytes[u];
                total_save += unit_bytes[u];
            }
        }
        let unavoidable = max_base.saturating_sub(total_save.min(u128::from(u64::MAX)) as u64);
        let bound = PeakCapacityBound {
            budget_bytes: memory_budget_bytes,
            need_total: u128::from(max_base - memory_budget_bytes),
            max_save,
        };
        if !bounds.iter().any(|(_, prev)| prev == &bound) {
            bounds.push((unavoidable, bound));
        }
    }
    // Check tightest windows first (highest unavoidable bytes, then largest required savings).
    bounds.sort_by(|(u_a, b_a), (u_b, b_b)| {
        u_b.cmp(u_a)
            .then_with(|| b_b.need_total.cmp(&b_a.need_total))
    });
    Ok(bounds.into_iter().map(|(_, b)| b).collect())
}

enum ExactDagSearchResult {
    Found(DagRematPlan),
    ProvedInfeasible { min_peak_bytes: u64 },
    ProvedInfeasibleLowerBound { lower_bound_bytes: u64 },
    BudgetExhaustedNoIncumbent,
}

#[allow(clippy::too_many_arguments)]
fn solve_non_separable_dag_exact(
    analyzed: &AnalyzedDag,
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
    unit_tensors: &[u32],
    unit_costs: &[f64],
    scratch_map: &BTreeMap<u32, u64>,
    memory_budget_bytes: u64,
    node_budget: Option<usize>,
) -> Result<ExactDagSearchResult, RematError> {
    let n = unit_tensors.len();
    let keep_all_peak = analyzed.liveness.peak_bytes;
    let peak_step = analyzed.liveness.peak_step;

    // Full-schedule unavoidable-bytes check + all critical per-window bounds.
    let cap_bounds = build_dag_capacity_bounds(analyzed, ops, unit_tensors, memory_budget_bytes)?;

    // Keep-all check (`0` cost, globally optimal when feasible).
    if keep_all_peak <= memory_budget_bytes {
        return Ok(ExactDagSearchResult::Found(DagRematPlan {
            dropped_tensors: Vec::new(),
            plan: RematPlan {
                drop_units: vec![false; n],
                peak_bytes: keep_all_peak,
                peak_time: peak_step,
                baseline_peak_bytes: keep_all_peak,
                recompute_cost: 0.0,
                solver_calls: 0,
                certified_optimal: true,
            },
            replayed_peak_bytes: keep_all_peak,
        }));
    }

    let eval_assignment = |drops: &[bool]| -> Result<(ExactSum, u64, u32), RematError> {
        let mut sum = ExactSum::new();
        let mut dropped = BTreeSet::new();
        for (u, &d) in drops.iter().enumerate() {
            if d {
                sum.add(unit_costs[u]);
                dropped.insert(unit_tensors[u]);
            }
        }
        let (peak, step) = replay_dag_remat_peak_analyzed(
            analyzed,
            ops,
            tensor_bytes,
            pinned_outputs,
            &dropped,
            scratch_map,
        )?;
        Ok((sum, peak, step))
    };

    // Fast O(W * U log U) multi-window greedy feasible seeding + drop-all so optimal homogeneous
    // chains certify at node 0/1 in microseconds.
    let mut best: Option<(ExactSum, Vec<bool>, u64, u32)> = None;
    let mut min_seen_peak = keep_all_peak;
    let mut try_seed = |cand: Vec<bool>| -> Result<(), RematError> {
        let (sum, peak, step) = eval_assignment(&cand)?;
        min_seen_peak = min_seen_peak.min(peak);
        if peak <= memory_budget_bytes {
            let better = match &best {
                None => true,
                Some((bs, _, _, _)) => cmp_sums(&sum, bs) == Ordering::Less,
            };
            if better {
                best = Some((sum, cand, peak, step));
            }
        }
        Ok(())
    };

    if !cap_bounds.is_empty() {
        for rev_tie in [false, true] {
            let mut cand = vec![false; n];
            for cb in &cap_bounds {
                let mut saved: u128 = cand
                    .iter()
                    .enumerate()
                    .filter_map(|(u, &d)| d.then_some(cb.max_save[u]))
                    .sum();
                if saved >= cb.need_total {
                    continue;
                }
                let mut active: Vec<usize> = (0..n)
                    .filter(|&u| !cand[u] && cb.max_save[u] > 0)
                    .collect();
                active.sort_by(|&a, &b| {
                    cmp_exact_cost_density(
                        unit_costs[a],
                        cb.max_save[a],
                        unit_costs[b],
                        cb.max_save[b],
                    )
                    .then_with(|| if rev_tie { b.cmp(&a) } else { a.cmp(&b) })
                });
                for u in active {
                    cand[u] = true;
                    saved += cb.max_save[u];
                    if saved >= cb.need_total {
                        break;
                    }
                }
            }
            try_seed(cand)?;
        }
    }
    try_seed(vec![true; n])?;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        unit_costs[a]
            .total_cmp(&unit_costs[b])
            .then_with(|| a.cmp(&b))
    });

    struct Ctx<'a> {
        analyzed: &'a AnalyzedDag,
        ops: &'a [DagOp],
        tensor_bytes: &'a [u64],
        pinned_outputs: &'a [u32],
        unit_tensors: &'a [u32],
        unit_costs: &'a [f64],
        scratch_map: &'a BTreeMap<u32, u64>,
        cap_bounds: &'a [PeakCapacityBound],
        order: &'a [usize],
        budget: u64,
        node_budget: Option<usize>,
        nodes: usize,
        hit_budget: bool,
        min_peak: u64,
        pruned_lower_bound: Option<u64>,
        best: Option<(ExactSum, Vec<bool>, u64, u32)>,
    }

    fn dfs(
        ctx: &mut Ctx<'_>,
        pos: usize,
        assign: &mut [Option<bool>],
        committed: &ExactSum,
    ) -> Result<(), RematError> {
        if ctx.hit_budget {
            return Ok(());
        }
        // 1. Multi-window sound capacity feasibility pruning (records proved branch lower bound
        //    so infeasibility never falsely claims an evaluated peak as the exact global min).
        let mut best_branch_lb: Option<u64> = None;
        for cb in ctx.cap_bounds {
            if let Some(lb) = cb.capacity_infeasible_lower_bound(assign) {
                best_branch_lb = Some(best_branch_lb.map_or(lb, |prev| prev.max(lb)));
            }
        }
        if let Some(lb) = best_branch_lb {
            ctx.pruned_lower_bound = Some(ctx.pruned_lower_bound.map_or(lb, |prev| prev.min(lb)));
            return Ok(());
        }
        // 2. Exact committed-cost & multi-window PeakCapacityBound cost pruning.
        if let Some((ref best_sum, _, _, _)) = ctx.best {
            if cmp_sums(committed, best_sum) != Ordering::Less {
                return Ok(());
            }
            for cb in ctx.cap_bounds {
                if cb.can_prune_costs(ctx.unit_costs, assign, committed, best_sum) {
                    return Ok(());
                }
            }
        }
        ctx.nodes += 1;
        if let Some(cap) = ctx.node_budget
            && ctx.nodes > cap
        {
            ctx.hit_budget = true;
            return Ok(());
        }
        if pos == ctx.order.len() {
            let drop_units: Vec<bool> = assign.iter().map(|v| v.unwrap_or(false)).collect();
            let dropped: BTreeSet<u32> = ctx
                .unit_tensors
                .iter()
                .zip(drop_units.iter())
                .filter_map(|(&tid, &d)| d.then_some(tid))
                .collect();
            let (peak, step) = replay_dag_remat_peak_analyzed(
                ctx.analyzed,
                ctx.ops,
                ctx.tensor_bytes,
                ctx.pinned_outputs,
                &dropped,
                ctx.scratch_map,
            )?;
            ctx.min_peak = ctx.min_peak.min(peak);
            if peak <= ctx.budget {
                let is_better = match &ctx.best {
                    None => true,
                    Some((best_sum, _, _, _)) => cmp_sums(committed, best_sum) == Ordering::Less,
                };
                if is_better {
                    ctx.best = Some((*committed, drop_units, peak, step));
                }
            }
            return Ok(());
        }

        let u = ctx.order[pos];
        assign[u] = Some(false);
        dfs(ctx, pos + 1, assign, committed)?;
        if !ctx.hit_budget {
            assign[u] = Some(true);
            let mut next_sum = *committed;
            next_sum.add(ctx.unit_costs[u]);
            dfs(ctx, pos + 1, assign, &next_sum)?;
        }
        assign[u] = None;
        Ok(())
    }

    let mut ctx = Ctx {
        analyzed,
        ops,
        tensor_bytes,
        pinned_outputs,
        unit_tensors,
        unit_costs,
        scratch_map,
        cap_bounds: &cap_bounds,
        order: &order,
        budget: memory_budget_bytes,
        node_budget,
        nodes: 0,
        hit_budget: false,
        min_peak: min_seen_peak,
        pruned_lower_bound: None,
        best,
    };
    let mut assign = vec![None; n];
    let zero = ExactSum::new();
    dfs(&mut ctx, 0, &mut assign, &zero)?;

    if let Some((best_sum, best_drops, best_peak, best_step)) = ctx.best {
        let dropped_tensors: Vec<u32> = unit_tensors
            .iter()
            .zip(best_drops.iter())
            .filter_map(|(&tid, &d)| d.then_some(tid))
            .collect();
        return Ok(ExactDagSearchResult::Found(DagRematPlan {
            dropped_tensors,
            plan: RematPlan {
                drop_units: best_drops,
                peak_bytes: best_peak,
                peak_time: best_step,
                baseline_peak_bytes: keep_all_peak,
                recompute_cost: best_sum.finish(),
                solver_calls: 0,
                certified_optimal: !ctx.hit_budget,
            },
            replayed_peak_bytes: best_peak,
        }));
    }
    if ctx.hit_budget {
        Ok(ExactDagSearchResult::BudgetExhaustedNoIncumbent)
    } else if let Some(plb) = ctx.pruned_lower_bound {
        // Capacity pruning skipped at least one branch above `budget`, so return the honest proved
        // lower bound (`min(pruned_lb, evaluated_min_peak) > budget`) rather than claiming exact min.
        Ok(ExactDagSearchResult::ProvedInfeasibleLowerBound {
            lower_bound_bytes: plb.min(ctx.min_peak),
        })
    } else {
        Ok(ExactDagSearchResult::ProvedInfeasible {
            min_peak_bytes: ctx.min_peak,
        })
    }
}

/// Shared MILP-plan -> concrete expanded-DAG replay verification & finalization helper.
#[allow(clippy::too_many_arguments)]
fn finalize_milp_dag_plan(
    analyzed: &AnalyzedDag,
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
    unit_tensors: &[u32],
    scratch_map: &BTreeMap<u32, u64>,
    memory_budget_bytes: u64,
    mut plan: RematPlan,
    force_uncertified: bool,
) -> Result<DagRematPlan, RematError> {
    let dropped_tensors: Vec<u32> = unit_tensors
        .iter()
        .zip(plan.drop_units.iter())
        .filter_map(|(&tid, &d)| d.then_some(tid))
        .collect();
    let dropped_set: BTreeSet<u32> = dropped_tensors.iter().copied().collect();
    let (replayed_peak_bytes, replay_step) = replay_dag_remat_peak_analyzed(
        analyzed,
        ops,
        tensor_bytes,
        pinned_outputs,
        &dropped_set,
        scratch_map,
    )?;
    if replayed_peak_bytes > memory_budget_bytes {
        return Err(RematError::InvalidProposal(format!(
            "expanded DAG replay peak {replayed_peak_bytes} exceeded budget {memory_budget_bytes} (modeled {})",
            plan.peak_bytes
        )));
    }
    plan.peak_time = replay_step;
    if force_uncertified {
        plan.certified_optimal = false;
    }
    Ok(DagRematPlan {
        dropped_tensors,
        plan,
        replayed_peak_bytes,
    })
}

/// Plans optimal activation rematerialization directly over an SSA [`DagOp`] graph and verifies
/// the returned plan against independent concrete expanded-schedule replay
/// ([`super::replay_dag_remat_peak`]) before returning.
#[allow(clippy::too_many_arguments)]
pub fn plan_dag_remat(
    ops: &[DagOp],
    tensor_bytes: &[u64],
    pinned_outputs: &[u32],
    remat_tensor_costs: &[(u32, f64, Option<u64>)],
    memory_budget_bytes: u64,
    oracle: &dyn MilpOracle,
    options: &[(String, MilpOptionValue)],
    verifier_node_budget: Option<usize>,
) -> Result<DagRematPlan, RematError> {
    let analyzed = analyze_dag(ops, tensor_bytes, pinned_outputs)?;
    // Always lower & validate problem (including finite non-negative unit costs) BEFORE dispatch.
    let (problem, unit_tensors) =
        build_dag_remat_problem_analyzed(&analyzed, ops, remat_tensor_costs, memory_budget_bytes)?;
    let scratch_map: BTreeMap<u32, u64> = remat_tensor_costs
        .iter()
        .filter_map(|&(tid, _, sc)| sc.filter(|&b| b > 0).map(|b| (tid, b)))
        .collect();
    let droppable_set: BTreeSet<u32> = unit_tensors.iter().copied().collect();
    let unit_costs: Vec<f64> = problem.units.iter().map(|u| u.recompute_cost).collect();
    let non_separable = dag_is_non_separable(ops, &analyzed.def_op, &droppable_set);

    if non_separable {
        return match solve_non_separable_dag_exact(
            &analyzed,
            ops,
            tensor_bytes,
            pinned_outputs,
            &unit_tensors,
            &unit_costs,
            &scratch_map,
            memory_budget_bytes,
            verifier_node_budget,
        )? {
            ExactDagSearchResult::Found(dag_plan) => Ok(dag_plan),
            ExactDagSearchResult::ProvedInfeasible { min_peak_bytes } => {
                Err(RematError::Infeasible {
                    budget_bytes: memory_budget_bytes,
                    min_peak_bytes,
                })
            }
            ExactDagSearchResult::ProvedInfeasibleLowerBound { lower_bound_bytes } => {
                Err(RematError::InfeasibleLowerBound {
                    budget_bytes: memory_budget_bytes,
                    lower_bound_bytes,
                })
            }
            ExactDagSearchResult::BudgetExhaustedNoIncumbent => {
                // Try the conservative MILP lowering ONLY to see if it yields a replay-valid plan;
                // NEVER treat conservative-model infeasibility as proved DAG infeasibility.
                let Ok(plan) = plan_schedule_remat_with_budget(
                    &problem,
                    oracle,
                    options,
                    verifier_node_budget,
                ) else {
                    return Err(RematError::Oracle(MilpError::NotOptimal {
                        status: -1,
                        message: "verifier node budget exhausted before finding a feasible non-separable DAG remat plan".into(),
                    }));
                };
                finalize_milp_dag_plan(
                    &analyzed,
                    ops,
                    tensor_bytes,
                    pinned_outputs,
                    &unit_tensors,
                    &scratch_map,
                    memory_budget_bytes,
                    plan,
                    true,
                )
            }
        };
    }

    let plan = plan_schedule_remat_with_budget(&problem, oracle, options, verifier_node_budget)?;
    finalize_milp_dag_plan(
        &analyzed,
        ops,
        tensor_bytes,
        pinned_outputs,
        &unit_tensors,
        &scratch_map,
        memory_budget_bytes,
        plan,
        false,
    )
}
