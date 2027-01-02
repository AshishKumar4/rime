//! Behavioural and adversarial verifier tests for `rime_algebra::remat`.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use rime_facts::exact::ExactSum;

use crate::extract::cmp_sums;
use crate::milp::{
    LpDualProposal, MilpError, MilpOptionValue, MilpOracle, MilpProblem, MilpProposal,
    MilpSolverIdentity,
};

use super::liveness::build_dag_remat_problem;
use super::{
    DagOp, LiveSpan, RematError, RematProblem, RematUnit, compute_dag_liveness, evaluate_peak,
    plan_chain_remat, plan_dag_remat, plan_schedule_remat, plan_schedule_remat_with_budget,
    replay_dag_remat_peak,
};

fn simple_unit(cost: f64) -> RematUnit {
    RematUnit {
        recompute_cost: cost,
        recompute_scratch: None,
        required_when_dropped: Vec::new(),
    }
}

struct SlackedBruteForceOracle {
    row_slack: f64,
}

impl SlackedBruteForceOracle {
    fn exact() -> Self {
        Self { row_slack: 1e-12 }
    }
}

impl MilpOracle for SlackedBruteForceOracle {
    fn identity(
        &self,
        options: &[(String, MilpOptionValue)],
    ) -> Result<MilpSolverIdentity, MilpError> {
        Ok(MilpSolverIdentity {
            solver_name: "slacked-test",
            major: 1,
            minor: 0,
            patch: 0,
            options: options.to_vec(),
            defaults: vec![],
            feasible_slack: self.row_slack,
            checker_version: 1,
        })
    }

    fn solve(
        &self,
        problem: &MilpProblem,
        _options: &[(String, MilpOptionValue)],
    ) -> Result<MilpProposal, MilpError> {
        let n_int = problem.integrality.iter().filter(|&&b| b != 0).count();
        assert!(n_int <= 20, "brute force test oracle supports <= 20 binary vars");
        let mut best: Option<(ExactSum, Vec<f64>)> = None;
        for mask in 0u32..(1u32 << n_int) {
            let mut x = vec![0.0; problem.width];
            for (col, slot) in x.iter_mut().enumerate().take(n_int) {
                *slot = f64::from((mask >> col) & 1);
            }
            for cont in n_int..problem.width {
                let mut req = problem.var_lower[cont];
                for r in 0..problem.row_lower.len() {
                    let start = problem.row_indptr[r] as usize;
                    let end = problem.row_indptr[r + 1] as usize;
                    let mut c_cont = 0.0;
                    let mut other = 0.0;
                    for k in start..end {
                        let c = problem.row_indices[k] as usize;
                        let v = problem.row_data[k];
                        if c == cont {
                            c_cont += v;
                        } else {
                            other += v * x[c];
                        }
                    }
                    if c_cont > 0.0 && problem.row_lower[r].is_finite() {
                        req = req.max((problem.row_lower[r] - other) / c_cont);
                    }
                }
                x[cont] = req.min(problem.var_upper[cont]);
            }

            let mut feasible = true;
            for r in 0..problem.row_lower.len() {
                let start = problem.row_indptr[r] as usize;
                let end = problem.row_indptr[r + 1] as usize;
                let mut acc = 0.0;
                for k in start..end {
                    acc += problem.row_data[k] * x[problem.row_indices[k] as usize];
                }
                if acc < problem.row_lower[r] - self.row_slack
                    || acc > problem.row_upper[r] + self.row_slack
                {
                    feasible = false;
                    break;
                }
            }
            if !feasible {
                continue;
            }
            let mut obj_sum = ExactSum::new();
            for (&c, &v) in problem.cost_vec.iter().zip(x.iter()) {
                if v != 0.0 {
                    obj_sum.add(c * v);
                }
            }
            if best
                .as_ref()
                .is_none_or(|(b, _)| cmp_sums(&obj_sum, b) == Ordering::Less)
            {
                best = Some((obj_sum, x));
            }
        }
        let (obj_sum, x) = best.ok_or_else(|| MilpError::Infeasible("none feasible".into()))?;
        let obj = obj_sum.finish();
        Ok(MilpProposal {
            objective: obj,
            col_values: x,
            dual_bound: Some(obj),
        })
    }
}

struct LargeSlackedOracle {
    row_slack: f64,
    calls: RefCell<usize>,
}

impl MilpOracle for LargeSlackedOracle {
    fn identity(
        &self,
        options: &[(String, MilpOptionValue)],
    ) -> Result<MilpSolverIdentity, MilpError> {
        Ok(MilpSolverIdentity {
            solver_name: "large-slacked-test",
            major: 1,
            minor: 0,
            patch: 0,
            options: options.to_vec(),
            defaults: vec![],
            feasible_slack: self.row_slack,
            checker_version: 1,
        })
    }

    fn solve(
        &self,
        problem: &MilpProblem,
        _options: &[(String, MilpOptionValue)],
    ) -> Result<MilpProposal, MilpError> {
        *self.calls.borrow_mut() += 1;
        let mut x = vec![0.0; problem.width];
        loop {
            let mut changed = false;
            for r in 0..problem.row_lower.len() {
                if !problem.row_lower[r].is_finite() {
                    continue;
                }
                let start = problem.row_indptr[r] as usize;
                let end = problem.row_indptr[r + 1] as usize;
                let mut acc = 0.0;
                let mut pos_col = None;
                for k in start..end {
                    let col = problem.row_indices[k] as usize;
                    let coeff = problem.row_data[k];
                    acc += coeff * x[col];
                    if coeff > 0.0 && x[col] < 0.5 {
                        pos_col = Some(col);
                    }
                }
                if acc < problem.row_lower[r] - self.row_slack
                    && let Some(c) = pos_col
                {
                    x[c] = 1.0;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for r in 0..problem.row_upper.len() {
            if !problem.row_upper[r].is_finite() {
                continue;
            }
            let start = problem.row_indptr[r] as usize;
            let end = problem.row_indptr[r + 1] as usize;
            let mut acc = 0.0;
            for k in start..end {
                acc += problem.row_data[k] * x[problem.row_indices[k] as usize];
            }
            if acc > problem.row_upper[r] + self.row_slack {
                return Err(MilpError::Infeasible("upper violated beyond slack".into()));
            }
        }
        let obj: f64 = problem
            .cost_vec
            .iter()
            .zip(x.iter())
            .map(|(c, v)| c * v)
            .sum();
        Ok(MilpProposal {
            objective: obj,
            col_values: x,
            dual_bound: Some(obj),
        })
    }
}

struct AdversarialOracle {
    drop_vals: Vec<f64>,
    reported_objective: f64,
    lp_duals: Option<Vec<f64>>,
    claim_infeasible: bool,
}

impl MilpOracle for AdversarialOracle {
    fn identity(
        &self,
        options: &[(String, MilpOptionValue)],
    ) -> Result<MilpSolverIdentity, MilpError> {
        Ok(MilpSolverIdentity {
            solver_name: "adversarial",
            major: 1,
            minor: 0,
            patch: 0,
            options: options.to_vec(),
            defaults: vec![],
            feasible_slack: 1e-6,
            checker_version: 1,
        })
    }

    fn solve(
        &self,
        problem: &MilpProblem,
        _options: &[(String, MilpOptionValue)],
    ) -> Result<MilpProposal, MilpError> {
        if self.claim_infeasible {
            return Err(MilpError::Infeasible("spoofed infeasible".into()));
        }
        let mut cols = vec![0.0; problem.width];
        cols[..self.drop_vals.len()].copy_from_slice(&self.drop_vals);
        Ok(MilpProposal {
            objective: self.reported_objective,
            col_values: cols,
            dual_bound: Some(self.reported_objective),
        })
    }

    fn solve_lp(
        &self,
        problem: &MilpProblem,
        _options: &[(String, MilpOptionValue)],
    ) -> Result<Option<LpDualProposal>, MilpError> {
        Ok(self.lp_duals.as_ref().map(|d| LpDualProposal {
            objective: self.reported_objective,
            col_values: vec![0.0; problem.width],
            row_duals: d.clone(),
        }))
    }
}

#[test]
fn staggered_sibling_replays_preserve_the_earlier_live_result() {
    // Result 1 is restored for the first backward call. Result 2
    // remains in forward use until the next step. Its later replay
    // produces a fresh temporary 1 alongside the already restored 1.
    let ops = [
        DagOp { inputs: vec![0], outputs: vec![1, 2], is_backward: false },
        DagOp { inputs: vec![1], outputs: vec![3], is_backward: true },
        DagOp { inputs: vec![2], outputs: vec![4], is_backward: false },
        DagOp { inputs: vec![2, 1, 3, 4], outputs: vec![5], is_backward: true },
    ];
    let bytes = [10, 80, 90, 200, 10, 1];
    let scratch = BTreeMap::from([(1, 5), (2, 7)]);
    let costs = [(1, 1.0, Some(5)), (2, 1.0, Some(7))];
    let analyzed = super::liveness::analyze_dag(&ops, &bytes, &[5]).unwrap();
    let (compact, units) = build_dag_remat_problem(&ops, &bytes, &[5], &costs, 500).unwrap();
    for dropped in [BTreeSet::new(), BTreeSet::from([1]), BTreeSet::from([2]), BTreeSet::from([1, 2])] {
        let selection: Vec<_> = units.iter().map(|tid| dropped.contains(tid)).collect();
        let modeled = evaluate_peak(&compact, &selection).unwrap();
        let replay = super::liveness::replay_dag_remat_peak_analyzed(
            &analyzed, &ops, &bytes, &[5], &dropped, &scratch,
        ).unwrap();
        if dropped.len() == 2 { assert_eq!(replay, (482, 3)); }
        assert_eq!(modeled.peak_bytes, replay.0, "dropped={dropped:?}");
    }
}

#[test]
fn interleaved_backward_reads_release_at_the_last_forward_consumer() {
    let ops = [
        (0, false), (1, true), (1, false), (3, false), (4, true), (1, true),
    ].into_iter().enumerate().map(|(i, (input, is_backward))| DagOp {
        inputs: vec![input],
        outputs: vec![i as u32 + 1],
        is_backward,
    }).collect::<Vec<_>>();
    let bytes = [1, 64, 1, 1, 64, 1, 1];
    let live = compute_dag_liveness(&ops, &bytes, &[6]).unwrap();
    assert_eq!(live.lifetimes[1].first_backward_use, Some(1));
    assert_eq!(live.lifetimes[1].forward_end, 3);
    let result = plan_dag_remat(
        &ops, &bytes, &[6], &[(1, 2.0, Some(3))], 80, &SlackedBruteForceOracle::exact(), &[], None,
    ).unwrap();
    assert_eq!(result.dropped_tensors, vec![1]);
    assert_eq!(result.replayed_peak_bytes, 68);
    assert_eq!(result.plan.peak_bytes, result.replayed_peak_bytes);
    assert!(result.plan.certified_optimal);
}

#[test]
fn dag_remat_retains_producer_inputs_preserves_raw_bwd_step_and_matches_expanded_replay() {
    // Witness 1: 4-op DAG where op 2 (backward) consumes tensor 1 alongside tensors 0, 2, 3.
    let ops4 = vec![
        DagOp { inputs: vec![0], outputs: vec![1], is_backward: false },
        DagOp { inputs: vec![1], outputs: vec![2], is_backward: false },
        DagOp { inputs: vec![0, 1, 2], outputs: vec![3], is_backward: true },
        DagOp { inputs: vec![3], outputs: vec![4], is_backward: true },
    ];
    let bytes4 = vec![100, 120, 150, 200, 80];
    let live4 = compute_dag_liveness(&ops4, &bytes4, &[4]).unwrap();
    assert_eq!(live4.peak_bytes, 570);
    let lt1 = live4.lifetimes.iter().find(|l| l.tensor == 1).unwrap();
    assert!(lt1.is_residual && lt1.forward_end == 2 && lt1.first_backward_use == Some(2));

    let (prob4_450, _) =
        build_dag_remat_problem(&ops4, &bytes4, &[4], &[(1, 1.0, None)], 450).unwrap();
    let oracle = SlackedBruteForceOracle::exact();
    let err = plan_schedule_remat(&prob4_450, &oracle, &[])
        .expect_err("budget 450 must be infeasible because op 2 rematerializes tensor 1 (570 B)");
    assert!(matches!(err, RematError::Infeasible { min_peak_bytes: 570, .. }));

    // Witness 2: original 6-op DAG (op 5 reads tensor 0) -> raw `first_backward_use` for
    // non-residual entry tensor 0 is exact step 5 (NOT clamped to 6!), and peak 630 matches
    // concrete expanded-schedule replay.
    let ops6_orig = vec![
        DagOp { inputs: vec![0], outputs: vec![1], is_backward: false },
        DagOp { inputs: vec![1], outputs: vec![2], is_backward: false },
        DagOp { inputs: vec![2], outputs: vec![3], is_backward: false },
        DagOp { inputs: vec![2, 3], outputs: vec![4], is_backward: true },
        DagOp { inputs: vec![1, 4], outputs: vec![5], is_backward: true },
        DagOp { inputs: vec![0, 5], outputs: vec![6], is_backward: true },
    ];
    let bytes6 = vec![100, 120, 150, 200, 180, 90, 60];
    let live6 = compute_dag_liveness(&ops6_orig, &bytes6, &[6]).unwrap();
    let lt0 = live6.lifetimes.iter().find(|l| l.tensor == 0).unwrap();
    assert_eq!(lt0.first_backward_use, Some(5));
    let (prob6, unit_tensors) =
        build_dag_remat_problem(&ops6_orig, &bytes6, &[6], &[(1, 2.5, Some(50))], 650).unwrap();
    let plan6 = plan_schedule_remat(&prob6, &oracle, &[]).unwrap();
    assert_eq!(plan6.drop_units, vec![true]);
    assert_eq!(plan6.peak_bytes, 630);
    let dropped: BTreeSet<u32> = unit_tensors
        .iter()
        .zip(plan6.drop_units.iter())
        .filter_map(|(&tid, &d)| d.then_some(tid))
        .collect();
    let scratch = BTreeMap::from([(1u32, 50u64)]);
    assert_eq!(
        replay_dag_remat_peak(&ops6_orig, &bytes6, &[6], &dropped, &scratch).unwrap(),
        630
    );

    // Witness 3: remove tensor 0 from op 5 -> tensor 0 would normally die after op 0, YET
    // dropping tensor 1 requires retaining tensor 0 through step 4 to re-run op 0! So step 3
    // STILL requires 100+150+200+180 = 630 B: budget 550 MUST be proved infeasible (min 630)
    // and concrete expanded-schedule replay MUST also report 630 B!
    let mut ops6_no_t0 = ops6_orig;
    ops6_no_t0[5].inputs = vec![5];
    let (prob_no_t0_550, _) =
        build_dag_remat_problem(&ops6_no_t0, &bytes6, &[6], &[(1, 2.5, Some(50))], 550).unwrap();
    let inf_err = plan_schedule_remat(&prob_no_t0_550, &oracle, &[])
        .expect_err("budget 550 must be infeasible because recomputing tensor 1 retains tensor 0");
    assert!(matches!(inf_err, RematError::Infeasible { min_peak_bytes: 630, .. }));
    assert_eq!(
        replay_dag_remat_peak(&ops6_no_t0, &bytes6, &[6], &BTreeSet::from([1u32]), &scratch)
            .unwrap(),
        630
    );
    let plan_no_t0 = plan_dag_remat(
        &ops6_no_t0,
        &bytes6,
        &[6],
        &[(1, 2.5, Some(50))],
        630,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(plan_no_t0.dropped_tensors, vec![1]);
    assert_eq!(plan_no_t0.plan.peak_bytes, 630);
    assert_eq!(plan_no_t0.replayed_peak_bytes, 630);
    assert!(plan_no_t0.plan.certified_optimal);

    // Witness 4: 10-tensor DAG where dropping BOTH producer (1) and child (2) causes child 2's
    // recompute before op 5 to regenerate producer 1 and hold it through op 8! At op 6,
    // tensors 1 (100) + 6 (1) + 7 (300) = 401 MiB -> budget 320 MiB MUST be infeasible (401)
    // in BOTH `plan_dag_remat` and `replay_dag_remat_peak`!
    let mib = 1024 * 1024u64;
    let ops10 = vec![
        DagOp { inputs: vec![0], outputs: vec![1], is_backward: false },
        DagOp { inputs: vec![1], outputs: vec![2], is_backward: false },
        DagOp { inputs: vec![2], outputs: vec![3], is_backward: false },
        DagOp { inputs: vec![3], outputs: vec![4], is_backward: false },
        DagOp { inputs: vec![4], outputs: vec![5], is_backward: false },
        DagOp { inputs: vec![2, 5], outputs: vec![6], is_backward: true },
        DagOp { inputs: vec![6], outputs: vec![7], is_backward: true },
        DagOp { inputs: vec![7], outputs: vec![8], is_backward: true },
        DagOp { inputs: vec![1, 8], outputs: vec![9], is_backward: true },
    ];
    let bytes10: Vec<u64> = [1, 100, 100, 1, 300, 1, 1, 300, 1, 1]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    let err10 = plan_dag_remat(
        &ops10,
        &bytes10,
        &[9],
        &[(1, 1.0, None), (2, 1.0, None)],
        320 * mib,
        &oracle,
        &[],
        None,
    )
    .expect_err("budget 320 MiB must be infeasible because regenerating 1 before op 5 holds 1 through op 6 (401 MiB)");
    assert!(matches!(
        err10,
        RematError::InfeasibleLowerBound { lower_bound_bytes, .. } if lower_bound_bytes == 401 * mib
    ));
    assert_eq!(
        replay_dag_remat_peak(
            &ops10,
            &bytes10,
            &[9],
            &BTreeSet::from([1u32, 2u32]),
            &BTreeMap::new()
        )
        .unwrap(),
        401 * mib
    );
    let ok10 = plan_dag_remat(
        &ops10,
        &bytes10,
        &[9],
        &[(1, 1.0, None), (2, 1.0, None)],
        401 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(ok10.plan.peak_bytes, 401 * mib);
    assert_eq!(ok10.replayed_peak_bytes, 401 * mib);
    assert!(ok10.plan.certified_optimal);

    // Witness 5: Conditional ancestor reuse (`ops10` with sizes [50,100,100,1,300,1,1,1,1,1],
    // budget 420 MiB): dropping ONLY tensor 2 keeps tensor 1 so tensor 0 dies at op 0 -> peak
    // 401 MiB at cost 1.0 (NOT cost 2.0!). Verified against ALL 4 replayed choices!
    let bytes10_cond: Vec<u64> = [50, 100, 100, 1, 300, 1, 1, 1, 1, 1]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    let cond_plan = plan_dag_remat(
        &ops10,
        &bytes10_cond,
        &[9],
        &[(1, 1.0, None), (2, 1.0, None)],
        420 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(cond_plan.dropped_tensors, vec![2]);
    assert_eq!(cond_plan.plan.recompute_cost, 1.0);
    assert_eq!(cond_plan.replayed_peak_bytes, 401 * mib);
    assert!(cond_plan.plan.certified_optimal);

    // Witness 6: Sequential recompute scratches before the SAME backward op 5 (`inputs=[1,2,5]`,
    // scratch 100 MiB each, budget 320 MiB): op 0 scratch runs BEFORE op 1 scratch -> peak 302 MiB!
    let mut ops10_seq = ops10.clone();
    ops10_seq[5].inputs = vec![1, 2, 5];
    let bytes10_seq: Vec<u64> = [1, 100, 100, 1, 300, 1, 1, 1, 1, 1]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    let seq_plan = plan_dag_remat(
        &ops10_seq,
        &bytes10_seq,
        &[9],
        &[(1, 1.0, Some(100 * mib)), (2, 1.0, Some(100 * mib))],
        320 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(seq_plan.dropped_tensors, vec![1, 2]);
    assert_eq!(seq_plan.replayed_peak_bytes, 302 * mib);
    assert!(seq_plan.plan.certified_optimal);

    // Witness 7: Multi-output producer op `0 -> (1, 2)`: sibling output `2` (90 B) is emitted
    // during REMAT op 0 alongside `4` (200 B), raising drop-[1] peak to 380 B (> keep-all 330 B)
    // in BOTH `build_dag_remat_problem`/`evaluate_peak` AND `replay_dag_remat_peak`!
    let ops_multi = vec![
        DagOp { inputs: vec![0], outputs: vec![1, 2], is_backward: false },
        DagOp { inputs: vec![1, 2], outputs: vec![3], is_backward: false },
        DagOp { inputs: vec![3], outputs: vec![4], is_backward: true },
        DagOp { inputs: vec![1, 4], outputs: vec![5], is_backward: true },
    ];
    let bytes_multi = vec![10, 80, 90, 50, 200, 20];
    let (prob_multi, _) =
        build_dag_remat_problem(&ops_multi, &bytes_multi, &[5], &[(1, 1.0, None)], 330)
            .unwrap();
    for (drop_vec, drop_set, expected_peak) in [
        (vec![false], BTreeSet::new(), 330u64),
        (vec![true], BTreeSet::from([1u32]), 380u64),
    ] {
        let modeled = evaluate_peak(&prob_multi, &drop_vec).unwrap().peak_bytes;
        let replayed = replay_dag_remat_peak(
            &ops_multi,
            &bytes_multi,
            &[5],
            &drop_set,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(modeled, expected_peak);
        assert_eq!(replayed, expected_peak);
    }
    assert!(matches!(
        plan_dag_remat(&ops_multi, &bytes_multi, &[5], &[(1, 1.0, None)], 300, &oracle, &[], None),
        Err(RematError::Infeasible { min_peak_bytes: 330, .. })
    ));
    let multi_plan = plan_dag_remat(
        &ops_multi,
        &bytes_multi,
        &[5],
        &[(1, 1.0, None)],
        330,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(multi_plan.dropped_tensors, Vec::<u32>::new());
    assert_eq!(multi_plan.plan.peak_bytes, 330);
    assert_eq!(multi_plan.replayed_peak_bytes, 330);

    // Witness 8: Canonical backward-input recompute order (`(2, 1, 5) -> 6`, scratch 200 MiB
    // ONLY on tensor 2, budget 320 MiB): BOTH `build_dag_remat_problem` AND `replay_dag_remat_peak`
    // emit tensor 2 first -> peak 302 MiB <= 320 MiB!
    let ops_order = vec![
        DagOp { inputs: vec![0], outputs: vec![1], is_backward: false },
        DagOp { inputs: vec![0], outputs: vec![2], is_backward: false },
        DagOp { inputs: vec![1, 2], outputs: vec![3], is_backward: false },
        DagOp { inputs: vec![3], outputs: vec![4], is_backward: false },
        DagOp { inputs: vec![4], outputs: vec![5], is_backward: false },
        DagOp { inputs: vec![2, 1, 5], outputs: vec![6], is_backward: true },
    ];
    let bytes_order: Vec<u64> = [1, 100, 100, 1, 300, 1, 1]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    let (prob_ord, _) = build_dag_remat_problem(
        &ops_order,
        &bytes_order,
        &[6],
        &[(1, 1.0, None), (2, 1.0, Some(200 * mib))],
        320 * mib,
    )
    .unwrap();
    assert_eq!(
        evaluate_peak(&prob_ord, &[true, true]).unwrap().peak_bytes,
        302 * mib
    );
    let ord_plan = plan_dag_remat(
        &ops_order,
        &bytes_order,
        &[6],
        &[(1, 1.0, None), (2, 1.0, Some(200 * mib))],
        320 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(ord_plan.dropped_tensors, vec![1, 2]);
    assert_eq!(ord_plan.replayed_peak_bytes, 302 * mib);
    assert!(ord_plan.plan.peak_time > 0);

    // Witness 8b: Dense event slots do NOT overflow `u32` on a 65,536-op chain!
    let n_big = 65_536usize;
    let mut big_ops = Vec::with_capacity(n_big);
    for k in 0..(n_big as u32 - 1) {
        big_ops.push(DagOp {
            inputs: vec![k],
            outputs: vec![k + 1],
            is_backward: false,
        });
    }
    big_ops.push(DagOp {
        inputs: vec![1, (n_big - 1) as u32],
        outputs: vec![n_big as u32],
        is_backward: true,
    });
    let big_bytes = vec![64u64; n_big + 1];
    let (big_prob, _) = build_dag_remat_problem(
        &big_ops,
        &big_bytes,
        &[n_big as u32],
        &[(1, 1.0, None)],
        1024 * 1024,
    )
    .unwrap();
    assert!(big_prob.spans.iter().all(|s| s.start < s.end && s.end <= (n_big as u32) + 4));

    // Witness 9: 32-residual coupled chain (0->1->...->32 @ 1 MiB, cost 1 + 24 MiB temp,
    // budget 41 MiB, needs 16 drops) certifies globally optimal at cost 16.0 instantaneously
    // via cached analysis + O(V log V) sweep replay + PeakCapacityBound (zero 1.8e9 DFS),
    // and impossible 20 MiB budget hits O(U) InfeasibleLowerBound immediately!
    let mut ops32 = Vec::new();
    let mut bytes32 = vec![mib; 33]; // tensors 0..=32
    for k in 0u32..32 {
        ops32.push(DagOp { inputs: vec![k], outputs: vec![k + 1], is_backward: false });
    }
    // tensor 33 = 24 MiB temp, tensor 34 = scalar loss
    bytes32.push(24 * mib);
    bytes32.push(1);
    ops32.push(DagOp { inputs: vec![32], outputs: vec![33], is_backward: false });
    ops32.push(DagOp { inputs: vec![33], outputs: vec![34], is_backward: false });
    let mut grad = 34u32;
    for k in (1u32..=32).rev() {
        let next_g = bytes32.len() as u32;
        bytes32.push(1);
        ops32.push(DagOp { inputs: vec![k, grad], outputs: vec![next_g], is_backward: true });
        grad = next_g;
    }
    let costs32: Vec<(u32, f64, Option<u64>)> = (1u32..=32).map(|t| (t, 1.0, None)).collect();
    let plan32 = plan_dag_remat(
        &ops32,
        &bytes32,
        &[grad],
        &costs32,
        41 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(plan32.plan.recompute_cost, 16.0);
    assert!(plan32.replayed_peak_bytes <= 41 * mib);
    assert!(plan32.plan.certified_optimal);
    assert!(matches!(
        plan_dag_remat(&ops32, &bytes32, &[grad], &costs32, 20 * mib, &oracle, &[], None),
        Err(RematError::InfeasibleLowerBound { lower_bound_bytes, .. })
            if lower_bound_bytes >= 24 * mib
    ));

    // Witness 10: Finite budget preserves verified feasible incumbent (tensor 0 = 150 MiB,
    // costs [1, 2], budget 420 MiB, node_budget = Some(4)), budget exhaustion with no
    // incumbent does NOT falsely report conservative-model infeasibility, negative unit cost
    // is rejected BEFORE non-separable dispatch, and actual nonzero peak_time is returned!
    let bytes10_big0: Vec<u64> = [150, 100, 100, 1, 300, 1, 1, 1, 1, 1]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    let inc_plan = plan_dag_remat(
        &ops10,
        &bytes10_big0,
        &[9],
        &[(1, 1.0, None), (2, 2.0, None)],
        420 * mib,
        &oracle,
        &[],
        Some(4),
    )
    .unwrap();
    assert_eq!(inc_plan.dropped_tensors, vec![2]);
    assert_eq!(inc_plan.replayed_peak_bytes, 401 * mib);
    assert!(!inc_plan.plan.certified_optimal);
    assert!(inc_plan.plan.peak_time >= 3);
    assert!(matches!(
        plan_dag_remat(
            &ops10,
            &bytes10_big0,
            &[9],
            &[(1, 1.0, None), (2, 2.0, None)],
            420 * mib,
            &oracle,
            &[],
            Some(1),
        ),
        Err(RematError::Oracle(_))
    ));
    assert!(
        plan_dag_remat(
            &ops10,
            &bytes10_big0,
            &[9],
            &[(1, 1.0, None), (2, -1.0, None)],
            420 * mib,
            &oracle,
            &[],
            None,
        )
        .is_err()
    );

    // Witness 11: Multi-output producer sibling semantics (`0 -> (1, 2)`, both 1 and 2 droppable,
    // backward reads `(1,4)->5` then `(2,5)->6`, sizes [10,80,90,200,200,20,10] MiB): keeping a
    // sibling truly preserves its forward storage (never overwritten by remat of its twin!).
    let ops_multi6 = vec![
        DagOp { inputs: vec![0], outputs: vec![1, 2], is_backward: false },
        DagOp { inputs: vec![1, 2], outputs: vec![3], is_backward: false },
        DagOp { inputs: vec![3], outputs: vec![4], is_backward: true },
        DagOp { inputs: vec![1, 4], outputs: vec![5], is_backward: true },
        DagOp { inputs: vec![2, 5], outputs: vec![6], is_backward: true },
    ];
    let bytes_multi6: Vec<u64> = [10, 80, 90, 200, 200, 20, 10]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    for (drop_set, expected_peak) in [
        (BTreeSet::new(), 570 * mib),
        (BTreeSet::from([1u32]), 500 * mib),
        (BTreeSet::from([2u32]), 490 * mib),
        (BTreeSet::from([1u32, 2u32]), 410 * mib),
    ] {
        assert_eq!(
            replay_dag_remat_peak(
                &ops_multi6,
                &bytes_multi6,
                &[6],
                &drop_set,
                &BTreeMap::new()
            )
            .unwrap(),
            expected_peak
        );
    }
    let m6_both = plan_dag_remat(
        &ops_multi6,
        &bytes_multi6,
        &[6],
        &[(1, 1.0, None), (2, 1.0, None)],
        430 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(m6_both.dropped_tensors, vec![1, 2]);
    assert_eq!(m6_both.plan.recompute_cost, 2.0);
    assert_eq!(m6_both.replayed_peak_bytes, 410 * mib);
    assert!(m6_both.plan.certified_optimal);
    let m6_one = plan_dag_remat(
        &ops_multi6,
        &bytes_multi6,
        &[6],
        &[(1, 1.0, None), (2, 1.0, None)],
        495 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(m6_one.dropped_tensors, vec![2]);
    assert_eq!(m6_one.plan.recompute_cost, 1.0);
    assert_eq!(m6_one.replayed_peak_bytes, 490 * mib);
    assert!(m6_one.plan.certified_optimal);

    // Witness 12: Capacity-pruned infeasibility reports an honest proved lower bound (`401 MiB`),
    // NEVER a false exact `min_peak_bytes: 451 MiB` when single drops were pruned above budget.
    let err12 = plan_dag_remat(
        &ops10,
        &bytes10_big0,
        &[9],
        &[(1, 1.0, None), (2, 2.0, None)],
        320 * mib,
        &oracle,
        &[],
        None,
    )
    .expect_err("320 MiB is infeasible on bytes10_big0");
    assert!(matches!(
        err12,
        RematError::InfeasibleLowerBound {
            budget_bytes,
            lower_bound_bytes,
        } if budget_bytes == 320 * mib && lower_bound_bytes == 401 * mib
    ));

    // Witness 13: Full-schedule unavoidable-bytes sweep rejects a 32-residual chain whose final
    // pinned backward output is 45 MiB (> 41 MiB budget) in O(N) without searching 2^32 subsets!
    let mut ops32_tail = ops32.clone();
    let mut bytes32_tail = bytes32.clone();
    let big_out = bytes32_tail.len() as u32;
    bytes32_tail.push(45 * mib);
    ops32_tail.push(DagOp {
        inputs: vec![grad],
        outputs: vec![big_out],
        is_backward: true,
    });
    let err32_tail = plan_dag_remat(
        &ops32_tail,
        &bytes32_tail,
        &[big_out],
        &costs32,
        41 * mib,
        &oracle,
        &[],
        None,
    )
    .expect_err("45 MiB unavoidable pinned output exceeds 41 MiB budget");
    assert!(matches!(
        err32_tail,
        RematError::InfeasibleLowerBound { lower_bound_bytes, .. }
            if lower_bound_bytes >= 45 * mib
    ));

    // Witness 14: Separable multi-output DAG where kept sibling 2 stays live during remat of 1:
    // ephemeral sibling allocation MUST get a distinct storage group (NOT alias kept tensor 2!)
    // so BOTH lowering and replay see 530 MiB for drop-[1] and pick drop-[7] @ 430 MiB!
    let ops_multi8 = vec![
        DagOp { inputs: vec![0], outputs: vec![7], is_backward: false },
        DagOp { inputs: vec![0], outputs: vec![1, 2], is_backward: false },
        DagOp { inputs: vec![1, 2], outputs: vec![3], is_backward: false },
        DagOp { inputs: vec![3], outputs: vec![4], is_backward: true },
        DagOp { inputs: vec![1, 4], outputs: vec![5], is_backward: true },
        DagOp { inputs: vec![2, 5], outputs: vec![6], is_backward: true },
        DagOp { inputs: vec![6, 7], outputs: vec![8], is_backward: true },
    ];
    let bytes_multi8: Vec<u64> = [10, 80, 90, 50, 200, 20, 10, 60, 10]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    let costs_multi8 = [(1u32, 1.0, None), (7u32, 2.0, None)];
    let (prob_m8, _) =
        build_dag_remat_problem(&ops_multi8, &bytes_multi8, &[8], &costs_multi8, 450 * mib)
            .unwrap();
    for (drop_vec, drop_set, expected_peak) in [
        (vec![false, false], BTreeSet::new(), 480 * mib),
        (vec![true, false], BTreeSet::from([1u32]), 530 * mib),
        (vec![false, true], BTreeSet::from([7u32]), 430 * mib),
        (vec![true, true], BTreeSet::from([1u32, 7u32]), 470 * mib),
    ] {
        assert_eq!(
            evaluate_peak(&prob_m8, &drop_vec).unwrap().peak_bytes,
            expected_peak
        );
        assert_eq!(
            replay_dag_remat_peak(
                &ops_multi8,
                &bytes_multi8,
                &[8],
                &drop_set,
                &BTreeMap::new()
            )
            .unwrap(),
            expected_peak
        );
    }
    let m8_plan = plan_dag_remat(
        &ops_multi8,
        &bytes_multi8,
        &[8],
        &costs_multi8,
        450 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(m8_plan.dropped_tensors, vec![7]);
    assert_eq!(m8_plan.plan.recompute_cost, 2.0);
    assert_eq!(m8_plan.plan.peak_bytes, 430 * mib);
    assert_eq!(m8_plan.replayed_peak_bytes, 430 * mib);
    assert!(m8_plan.plan.certified_optimal);

    // Witness 15: Conditional shared-producer trigger timing (`0->(1,2)`, `(1,2)->3`, `3->7`,
    // bwd `7->4`, `(1,4)->5`, `(2,5)->6`, sizes [40,80,90,50,10,400,10,390] MiB, costs
    // [(1,2),(2,1)], budget 590 MiB): dropping only 2 delays recompute until `(2,5)->6` (610 MiB,
    // infeasible!), while dropping only 1 fits at 580 MiB; `plan_dag_remat` certifies `[1]` @ 580!
    let ops_timing = vec![
        DagOp { inputs: vec![0], outputs: vec![1, 2], is_backward: false },
        DagOp { inputs: vec![1, 2], outputs: vec![3], is_backward: false },
        DagOp { inputs: vec![3], outputs: vec![7], is_backward: false },
        DagOp { inputs: vec![7], outputs: vec![4], is_backward: true },
        DagOp { inputs: vec![1, 4], outputs: vec![5], is_backward: true },
        DagOp { inputs: vec![2, 5], outputs: vec![6], is_backward: true },
    ];
    let bytes_timing: Vec<u64> = [40, 80, 90, 50, 10, 400, 10, 390]
        .into_iter()
        .map(|x| x * mib)
        .collect();
    for (drop_set, expected_peak) in [
        (BTreeSet::new(), 610 * mib),
        (BTreeSet::from([1u32]), 580 * mib),
        (BTreeSet::from([2u32]), 610 * mib),
        (BTreeSet::from([1u32, 2u32]), 580 * mib),
    ] {
        assert_eq!(
            replay_dag_remat_peak(
                &ops_timing,
                &bytes_timing,
                &[6],
                &drop_set,
                &BTreeMap::new()
            )
            .unwrap(),
            expected_peak
        );
    }
    let timing_plan = plan_dag_remat(
        &ops_timing,
        &bytes_timing,
        &[6],
        &[(1, 2.0, None), (2, 1.0, None)],
        590 * mib,
        &oracle,
        &[],
        None,
    )
    .unwrap();
    assert_eq!(timing_plan.dropped_tensors, vec![1]);
    assert_eq!(timing_plan.plan.recompute_cost, 2.0);
    assert_eq!(timing_plan.replayed_peak_bytes, 580 * mib);
    assert!(timing_plan.plan.certified_optimal);
}

#[test]
fn sound_verifier_rejects_submicrosecond_suboptimal_forged_zero_and_false_infeasible() {
    let make_prob2 = |c0: f64, c1: f64| RematProblem {
        spans: vec![
            LiveSpan {
                storage_group: 0, start: 0, end: 6, bytes: 100,
                remat_unit: Some(0), forward_end: 1, recompute_start: 5,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 1, start: 1, end: 5, bytes: 100,
                remat_unit: Some(1), forward_end: 2, recompute_start: 4,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 2, start: 2, end: 4, bytes: 100,
                remat_unit: None, forward_end: 4, recompute_start: 4,
                stack_group: None, is_stack_fill: false,
            },
        ],
        units: vec![simple_unit(c0), simple_unit(c1)],
        dependencies: vec![],
        memory_budget_bytes: 200,
    };

    // 1. Sub-microsecond suboptimal proposal `[false, true]` (0.0001000005 vs 0.0001000000)
    //    with LP dual -0.0002: sound outward weak duality MUST NOT certify it and exact
    //    ExactSum B&B MUST reject it as suboptimal!
    let prob_tiny = make_prob2(0.0001000000, 0.0001000005);
    let subopt_with_dual = AdversarialOracle {
        drop_vals: vec![0.0, 1.0],
        reported_objective: 0.0001000005,
        lp_duals: Some(vec![-0.0002]),
        claim_infeasible: false,
    };
    assert!(matches!(
        plan_schedule_remat(&prob_tiny, &subopt_with_dual, &[]),
        Err(RematError::InvalidProposal(_))
    ));

    // 2. 500 ns choice with forged objective = 0.0 MUST be rejected (strict relative check!).
    let prob_500ns = make_prob2(5.0e-7, 1.0e-6);
    let forged_zero = AdversarialOracle {
        drop_vals: vec![1.0, 0.0],
        reported_objective: 0.0,
        lp_duals: None,
        claim_infeasible: false,
    };
    assert!(matches!(
        plan_schedule_remat(&prob_500ns, &forged_zero, &[]),
        Err(RematError::InvalidProposal(_))
    ));

    // 3. Untrusted oracle falsely returning `Infeasible` on feasible `prob2` MUST return
    //    `InvalidProposal` (NEVER contradictory `Infeasible { min_peak_bytes: 200 }`!).
    let lying_infeas = AdversarialOracle {
        drop_vals: vec![],
        reported_objective: 0.0,
        lp_duals: None,
        claim_infeasible: true,
    };
    assert!(matches!(
        plan_schedule_remat(&prob_tiny, &lying_infeas, &[]),
        Err(RematError::InvalidProposal(_))
    ));

    // 4. Honest optimal `[true, false]` certifies cleanly via exact ExactSum B&B.
    let exact = SlackedBruteForceOracle::exact();
    let opt = plan_schedule_remat(&prob_tiny, &exact, &[]).unwrap();
    assert_eq!(opt.drop_units, vec![true, false]);
    assert!(opt.certified_optimal);

    // 5. Full-sweep fixed lower bound with scratch: fixed 300 MiB [0,1), fixed 500 MiB [1,2),
    //    1 MiB optional [2,5) + 1 MiB scratch [4,5), budget 200 MiB -> MUST report global
    //    minimum 500 MiB (NOT the first over-budget window 300 MiB!).
    let mib = 1024 * 1024u64;
    let prob_500 = RematProblem {
        spans: vec![
            LiveSpan {
                storage_group: 0, start: 0, end: 1, bytes: 300 * mib,
                remat_unit: None, forward_end: 1, recompute_start: 1,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 1, start: 1, end: 2, bytes: 500 * mib,
                remat_unit: None, forward_end: 2, recompute_start: 2,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 2, start: 2, end: 5, bytes: mib,
                remat_unit: Some(0), forward_end: 3, recompute_start: 4,
                stack_group: None, is_stack_fill: false,
            },
        ],
        units: vec![RematUnit {
            recompute_cost: 1.0,
            recompute_scratch: Some((4, 5, mib)),
            required_when_dropped: Vec::new(),
        }],
        dependencies: vec![],
        memory_budget_bytes: 200 * mib,
    };
    let err_500 = plan_schedule_remat(&prob_500, &exact, &[]).unwrap_err();
    assert!(matches!(
        err_500,
        RematError::Infeasible { min_peak_bytes, .. } if min_peak_bytes == 500 * mib
    ));

    // 6. 64 homogeneous 1 MiB equal-cost layers + 32 MiB fixed buffer + unit 0 scratch
    //    (129, 130, 1 MiB), budget 64 MiB: sound capacity bound STILL runs with scratch and
    //    certifies 32 drops optimal at node 1 instantaneously with verifier_node_budget = None!
    let mut spans64 = Vec::with_capacity(65);
    let mut units64 = Vec::with_capacity(64);
    for i in 0u32..64 {
        units64.push(RematUnit {
            recompute_cost: 1.0,
            recompute_scratch: if i == 0 { Some((129, 130, mib)) } else { None },
            required_when_dropped: Vec::new(),
        });
        spans64.push(LiveSpan {
            storage_group: i,
            start: i,
            end: 130 - i,
            bytes: mib,
            remat_unit: Some(i),
            forward_end: i + 1,
            recompute_start: 129 - i,
            stack_group: None,
            is_stack_fill: false,
        });
    }
    spans64.push(LiveSpan {
        storage_group: 999,
        start: 64,
        end: 65,
        bytes: 32 * mib,
        remat_unit: None,
        forward_end: 65,
        recompute_start: 65,
        stack_group: None,
        is_stack_fill: false,
    });
    let prob64 = RematProblem {
        spans: spans64,
        units: units64,
        dependencies: vec![],
        memory_budget_bytes: 64 * mib,
    };
    let mut drop32 = vec![0.0; 64];
    for slot in drop32.iter_mut().take(32) {
        *slot = 1.0;
    }
    let oracle64 = AdversarialOracle {
        drop_vals: drop32,
        reported_objective: 32.0,
        lp_duals: None,
        claim_infeasible: false,
    };
    let plan64 = plan_schedule_remat(&prob64, &oracle64, &[]).unwrap();
    assert_eq!(plan64.peak_bytes, 64 * mib);
    assert_eq!(plan64.recompute_cost, 32.0);
    assert!(plan64.certified_optimal);

    // 7. Exact ratio ordering witness (tied f64 c/w ratios):
    //    sizes [4, 11, 10, 1] MiB, costs [0.3, 1.1, 1.0, 0.1], fixed 15 MiB, budget 26 MiB.
    //    Proposal [1, 1, 0, 0] costs 0.3 + 1.1 = 1.4000000000000001, while [1, 0, 1, 1] costs
    //    0.3 + 1.0 + 0.1 = 1.4 (strictly less under ExactSum!). Exact u128 ratio ordering MUST
    //    NOT prune the root and MUST reject [1, 1, 0, 0] as suboptimal!
    let prob_tie = RematProblem {
        spans: vec![
            LiveSpan {
                storage_group: 0, start: 0, end: 3, bytes: 4 * mib,
                remat_unit: Some(0), forward_end: 1, recompute_start: 2,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 1, start: 0, end: 3, bytes: 11 * mib,
                remat_unit: Some(1), forward_end: 1, recompute_start: 2,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 2, start: 0, end: 3, bytes: 10 * mib,
                remat_unit: Some(2), forward_end: 1, recompute_start: 2,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 3, start: 0, end: 3, bytes: mib,
                remat_unit: Some(3), forward_end: 1, recompute_start: 2,
                stack_group: None, is_stack_fill: false,
            },
            LiveSpan {
                storage_group: 4, start: 1, end: 2, bytes: 15 * mib,
                remat_unit: None, forward_end: 2, recompute_start: 2,
                stack_group: None, is_stack_fill: false,
            },
        ],
        units: vec![
            simple_unit(0.3),
            simple_unit(1.1),
            simple_unit(1.0),
            simple_unit(0.1),
        ],
        dependencies: vec![],
        memory_budget_bytes: 26 * mib,
    };
    let subopt_tie = AdversarialOracle {
        drop_vals: vec![1.0, 1.0, 0.0, 0.0],
        reported_objective: 0.3 + 1.1,
        lp_duals: None,
        claim_infeasible: false,
    };
    assert!(matches!(
        plan_schedule_remat(&prob_tie, &subopt_tie, &[]),
        Err(RematError::InvalidProposal(_))
    ));
    let opt_tie = plan_schedule_remat(&prob_tie, &exact, &[]).unwrap();
    assert_eq!(opt_tie.drop_units, vec![true, false, true, true]);
    assert!(opt_tie.certified_optimal);
}

#[test]
fn slacked_oracle_18_disjoint_20_cascaded_and_large_fixed_buffer_sweep_are_exact_and_fast() {
    let gib8: u64 = 8 * 1024 * 1024 * 1024;

    // Case A: 18 disjoint windows -> 1 sweep extracts all 18 covers -> 2 calls, certified!
    let mut spans18 = Vec::new();
    let mut units18 = Vec::new();
    for i in 0u32..18 {
        units18.push(simple_unit(1.0));
        spans18.push(LiveSpan {
            storage_group: 100 + i, start: 2 * i, end: 2 * i + 2, bytes: 4,
            remat_unit: Some(i), forward_end: 2 * i + 1, recompute_start: 2 * i + 2,
            stack_group: None, is_stack_fill: false,
        });
        spans18.push(LiveSpan {
            storage_group: 200 + i, start: 2 * i + 1, end: 2 * i + 2, bytes: gib8,
            remat_unit: None, forward_end: 2 * i + 2, recompute_start: 2 * i + 2,
            stack_group: None, is_stack_fill: false,
        });
    }
    let prob18 = RematProblem {
        spans: spans18,
        units: units18,
        dependencies: vec![],
        memory_budget_bytes: gib8,
    };
    let oracle18 = LargeSlackedOracle {
        row_slack: 1e-7,
        calls: RefCell::new(0),
    };
    let plan18 = plan_schedule_remat(&prob18, &oracle18, &[]).unwrap();
    assert_eq!(plan18.drop_units, vec![true; 18]);
    assert_eq!(plan18.peak_bytes, gib8);
    assert_eq!(plan18.solver_calls, 2);
    assert_eq!(*oracle18.calls.borrow(), 2);
    assert!(plan18.certified_optimal);

    // Case B: 20 cascaded scratch-triggered windows (21 genuine rounds, explicit caller budget).
    let mut spans20 = vec![LiveSpan {
        storage_group: 999, start: 1, end: 2, bytes: gib8,
        remat_unit: None, forward_end: 2, recompute_start: 2,
        stack_group: None, is_stack_fill: false,
    }];
    let mut units20 = Vec::new();
    for k in 0u32..20 {
        let scratch = if k + 1 < 20 {
            Some((2 * (k + 1) + 1, 2 * (k + 1) + 2, gib8))
        } else {
            None
        };
        units20.push(RematUnit {
            recompute_cost: 1.0,
            recompute_scratch: scratch,
            required_when_dropped: Vec::new(),
        });
        spans20.push(LiveSpan {
            storage_group: 100 + k, start: 2 * k, end: 2 * k + 2, bytes: 4,
            remat_unit: Some(k), forward_end: 2 * k + 1, recompute_start: 2 * k + 2,
            stack_group: None, is_stack_fill: false,
        });
    }
    let prob20 = RematProblem {
        spans: spans20,
        units: units20,
        dependencies: vec![],
        memory_budget_bytes: gib8,
    };
    let oracle20 = LargeSlackedOracle {
        row_slack: 1e-7,
        calls: RefCell::new(0),
    };
    let plan20 =
        plan_schedule_remat_with_budget(&prob20, &oracle20, &[], Some(4_096)).unwrap();
    assert_eq!(plan20.drop_units, vec![true; 20]);
    assert_eq!(plan20.peak_bytes, gib8);
    assert_eq!(plan20.solver_calls, 21);
    assert_eq!(*oracle20.calls.borrow(), 21);
    assert_eq!(evaluate_peak(&prob20, &plan20.drop_units).unwrap().peak_bytes, gib8);

    // Case C: N=2000 staggered long-lived fixed buffers + 1 droppable unit at final peak
    // exercises true O(N log N) incremental MILP builder & cut extractor (zero O(N^2) rescan).
    let n_fixed = 2000u32;
    let mut spans_big = Vec::with_capacity(n_fixed as usize + 1);
    for k in 0..n_fixed {
        spans_big.push(LiveSpan {
            storage_group: k, start: k, end: n_fixed + 1, bytes: 10,
            remat_unit: None, forward_end: n_fixed + 1, recompute_start: n_fixed + 1,
            stack_group: None, is_stack_fill: false,
        });
    }
    spans_big.push(LiveSpan {
        storage_group: n_fixed, start: 0, end: n_fixed + 2, bytes: 100,
        remat_unit: Some(0), forward_end: 1, recompute_start: n_fixed + 1,
        stack_group: None, is_stack_fill: false,
    });
    let prob_big = RematProblem {
        spans: spans_big,
        units: vec![simple_unit(1.0)],
        dependencies: vec![],
        memory_budget_bytes: u64::from(n_fixed) * 10,
    };
    let oracle_big = SlackedBruteForceOracle::exact();
    let plan_big = plan_schedule_remat(&prob_big, &oracle_big, &[]).unwrap();
    assert_eq!(plan_big.drop_units, vec![true]);
    assert_eq!(plan_big.peak_bytes, u64::from(n_fixed) * 10);
    assert!(plan_big.certified_optimal);
}

/// A replayed schedule whose recomputed values take more than `u64::MAX` bytes at once is refused,
/// not priced modulo `2^64` (which would fit any budget).
#[test]
fn replayed_peak_past_u64_is_refused() {
    // Dropping tensor 2 re-runs its producer, whose other output (3) is live again beside the kept
    // copy: 1 + 2 * (u64::MAX - 1) bytes.
    let ops = [
        DagOp { inputs: vec![0], outputs: vec![2, 3], is_backward: false },
        DagOp { inputs: vec![2, 3], outputs: vec![1], is_backward: true },
    ];
    let bytes = [0, 0, 1, u64::MAX - 1];
    let kept = replay_dag_remat_peak(&ops, &bytes, &[], &BTreeSet::new(), &BTreeMap::new());
    assert_eq!(kept, Ok(u64::MAX));
    let dropped = replay_dag_remat_peak(&ops, &bytes, &[], &BTreeSet::from([2]), &BTreeMap::new());
    assert!(matches!(dropped, Err(RematError::InvalidInput(_))), "{dropped:?}");
}

#[test]
fn heterogeneous_chain_dp_beats_uniform_and_scales_cleanly_at_o_s_l3() {
    let costs = [1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let p2 = plan_chain_remat(&costs, 2).unwrap();
    let p4 = plan_chain_remat(&costs, 4).unwrap();
    assert!(p4.recompute_cost < p2.recompute_cost);
    assert!(p2.peak_checkpoints <= 2 && p4.peak_checkpoints <= 4);

    let big: Vec<f64> = (0..64).map(|i| if i % 8 == 0 { 4.0 } else { 1.0 }).collect();
    let p_big = plan_chain_remat(&big, 8).unwrap();
    assert!(p_big.peak_checkpoints <= 8 && p_big.recompute_cost > 0.0);
}
