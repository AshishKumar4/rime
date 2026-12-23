//! PyO3 `abi3-py312` bindings for Rime's exact liveness analysis, sweep-line peak-memory
//! evaluation, HiGHS-backed activation-rematerialization MILP planner (both schedule-level and
//! concrete-replay-verified DAG-level), and heterogeneous chain-checkpointing DP
//! (`rime_algebra::remat`).

use std::collections::{BTreeMap, BTreeSet};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rime_algebra::remat::{
    ChainAction, DagOp, LiveSpan, RematProblem, RematUnit, compute_dag_liveness, evaluate_peak,
    plan_chain_remat, plan_dag_remat, plan_schedule_remat_with_budget, replay_dag_remat_peak,
};

use crate::native_algebra_py::parse_milp_options;
use crate::errors::val_err;

const ALLOWED_SPAN_KEYS: &[&str] = &[
    "storage_group",
    "start",
    "end",
    "bytes",
    "remat_unit",
    "forward_end",
    "recompute_start",
    "stack_group",
    "is_stack_fill",
];

fn parse_spans(spans_obj: &Bound<'_, PyAny>) -> PyResult<Vec<LiveSpan>> {
    let mut out = Vec::new();
    for item in spans_obj.try_iter()? {
        let item = item?;
        let d = item.downcast::<PyDict>()?;
        for (k, _) in d.iter() {
            let key: String = k.extract()?;
            if !ALLOWED_SPAN_KEYS.contains(&key.as_str()) {
                return Err(val_err(format!("unknown remat span key {key:?}")));
            }
        }
        let req = |k: &str| {
            d.get_item(k)?
                .ok_or_else(|| val_err(format!("remat span dict missing '{k}'")))
        };
        let storage_group: u32 = req("storage_group")?.extract()?;
        let start: u32 = req("start")?.extract()?;
        let end: u32 = req("end")?.extract()?;
        let bytes: u64 = req("bytes")?.extract()?;
        let remat_unit: Option<u32> = match d.get_item("remat_unit")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let forward_end: u32 = match d.get_item("forward_end")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => end,
        };
        let recompute_start: u32 = match d.get_item("recompute_start")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ if remat_unit.is_some() => {
                return Err(val_err(
                    "remat span with 'remat_unit' must specify explicit 'recompute_start' \
                     (set equal to 'end' only for proven zero-materialization spans)",
                ));
            }
            _ => end,
        };
        let stack_group: Option<u32> = match d.get_item("stack_group")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let is_stack_fill: bool = match d.get_item("is_stack_fill")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        out.push(LiveSpan {
            storage_group,
            start,
            end,
            bytes,
            remat_unit,
            forward_end,
            recompute_start,
            stack_group,
            is_stack_fill,
        });
    }
    Ok(out)
}

type ScratchList = Vec<Option<(u32, u32, u64)>>;
type RequiredExtList = Vec<Vec<(u32, u32, u32, u64)>>;

fn parse_units(
    units: Vec<f64>,
    unit_scratch: Option<ScratchList>,
    unit_required_when_dropped: Option<RequiredExtList>,
) -> PyResult<Vec<RematUnit>> {
    let n = units.len();
    let scratches = match unit_scratch {
        Some(sc) => {
            if sc.len() != n {
                return Err(val_err(format!(
                    "unit_scratch length {} does not match unit_costs length {n}",
                    sc.len()
                )));
            }
            sc
        }
        None => vec![None; n],
    };
    let reqs = match unit_required_when_dropped {
        Some(rq) => {
            if rq.len() != n {
                return Err(val_err(format!(
                    "unit_required_when_dropped length {} does not match unit_costs length {n}",
                    rq.len()
                )));
            }
            rq
        }
        None => vec![Vec::new(); n],
    };
    Ok(units
        .into_iter()
        .zip(scratches)
        .zip(reqs)
        .map(|((recompute_cost, recompute_scratch), required_when_dropped)| RematUnit {
            recompute_cost,
            recompute_scratch,
            required_when_dropped,
        })
        .collect())
}

fn parse_dag_ops(ops: Vec<(Vec<u32>, Vec<u32>, bool)>) -> Vec<DagOp> {
    ops.into_iter()
        .map(|(inputs, outputs, is_backward)| DagOp {
            inputs,
            outputs,
            is_backward,
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (spans, unit_costs, drop_units, dependencies=vec![], unit_scratch=None, unit_required_when_dropped=None))]
fn remat_evaluate_schedule_peak<'py>(
    py: Python<'py>,
    spans: &Bound<'_, PyAny>,
    unit_costs: Vec<f64>,
    drop_units: Vec<bool>,
    dependencies: Vec<(u32, u32)>,
    unit_scratch: Option<ScratchList>,
    unit_required_when_dropped: Option<RequiredExtList>,
) -> PyResult<Bound<'py, PyDict>> {
    let problem = RematProblem {
        spans: parse_spans(spans)?,
        units: parse_units(unit_costs, unit_scratch, unit_required_when_dropped)?,
        dependencies,
        memory_budget_bytes: u64::MAX,
    };
    let eval = evaluate_peak(&problem, &drop_units).map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("peak_bytes", eval.peak_bytes)?;
    d.set_item("peak_time", eval.peak_time)?;
    d.set_item("recompute_cost", eval.recompute_cost)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (spans, unit_costs, memory_budget_bytes, dependencies=vec![], oracle_options=None, unit_scratch=None, unit_required_when_dropped=None, verifier_node_budget=None))]
#[allow(clippy::too_many_arguments)]
fn remat_plan_schedule<'py>(
    py: Python<'py>,
    spans: &Bound<'_, PyAny>,
    unit_costs: Vec<f64>,
    memory_budget_bytes: u64,
    dependencies: Vec<(u32, u32)>,
    oracle_options: Option<&Bound<'_, PyAny>>,
    unit_scratch: Option<ScratchList>,
    unit_required_when_dropped: Option<RequiredExtList>,
    verifier_node_budget: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let problem = RematProblem {
        spans: parse_spans(spans)?,
        units: parse_units(unit_costs, unit_scratch, unit_required_when_dropped)?,
        dependencies,
        memory_budget_bytes,
    };
    let opts = parse_milp_options(oracle_options)?;
    let plan = py
        .allow_threads(move || {
            plan_schedule_remat_with_budget(
                &problem,
                rime_highs::HighsOracle::global(),
                &opts,
                verifier_node_budget,
            )
        })
        .map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("drop_units", plan.drop_units)?;
    d.set_item("peak_bytes", plan.peak_bytes)?;
    d.set_item("peak_time", plan.peak_time)?;
    d.set_item("baseline_peak_bytes", plan.baseline_peak_bytes)?;
    d.set_item("recompute_cost", plan.recompute_cost)?;
    d.set_item("solver_calls", plan.solver_calls)?;
    d.set_item("certified_optimal", plan.certified_optimal)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (ops, tensor_bytes, pinned_outputs=vec![]))]
fn remat_compute_dag_liveness<'py>(
    py: Python<'py>,
    ops: Vec<(Vec<u32>, Vec<u32>, bool)>,
    tensor_bytes: Vec<u64>,
    pinned_outputs: Vec<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    let dag_ops = parse_dag_ops(ops);
    let live = compute_dag_liveness(&dag_ops, &tensor_bytes, &pinned_outputs).map_err(val_err)?;
    let lifetimes = PyList::empty(py);
    for lt in live.lifetimes {
        let row = PyDict::new(py);
        row.set_item("tensor", lt.tensor)?;
        row.set_item("bytes", lt.bytes)?;
        row.set_item("start", lt.start)?;
        row.set_item("end", lt.end)?;
        row.set_item("forward_end", lt.forward_end)?;
        row.set_item("first_backward_use", lt.first_backward_use)?;
        row.set_item("is_entry_input", lt.is_entry_input)?;
        row.set_item("is_residual", lt.is_residual)?;
        row.set_item("is_pinned_output", lt.is_pinned_output)?;
        lifetimes.append(row)?;
    }
    let d = PyDict::new(py);
    d.set_item("lifetimes", lifetimes)?;
    d.set_item("peak_bytes", live.peak_bytes)?;
    d.set_item("peak_step", live.peak_step)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (ops, tensor_bytes, pinned_outputs, remat_tensor_costs, memory_budget_bytes, oracle_options=None, verifier_node_budget=None))]
#[allow(clippy::too_many_arguments)]
fn remat_plan_dag<'py>(
    py: Python<'py>,
    ops: Vec<(Vec<u32>, Vec<u32>, bool)>,
    tensor_bytes: Vec<u64>,
    pinned_outputs: Vec<u32>,
    remat_tensor_costs: Vec<(u32, f64, Option<u64>)>,
    memory_budget_bytes: u64,
    oracle_options: Option<&Bound<'_, PyAny>>,
    verifier_node_budget: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let dag_ops = parse_dag_ops(ops);
    let opts = parse_milp_options(oracle_options)?;
    let res = py
        .allow_threads(move || {
            plan_dag_remat(
                &dag_ops,
                &tensor_bytes,
                &pinned_outputs,
                &remat_tensor_costs,
                memory_budget_bytes,
                rime_highs::HighsOracle::global(),
                &opts,
                verifier_node_budget,
            )
        })
        .map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("dropped_tensors", res.dropped_tensors)?;
    d.set_item("drop_units", res.plan.drop_units)?;
    d.set_item("peak_bytes", res.plan.peak_bytes)?;
    d.set_item("replayed_peak_bytes", res.replayed_peak_bytes)?;
    d.set_item("baseline_peak_bytes", res.plan.baseline_peak_bytes)?;
    d.set_item("recompute_cost", res.plan.recompute_cost)?;
    d.set_item("solver_calls", res.plan.solver_calls)?;
    d.set_item("certified_optimal", res.plan.certified_optimal)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (ops, tensor_bytes, pinned_outputs, dropped_tensors, scratch_bytes=None))]
fn remat_replay_dag_peak(
    ops: Vec<(Vec<u32>, Vec<u32>, bool)>,
    tensor_bytes: Vec<u64>,
    pinned_outputs: Vec<u32>,
    dropped_tensors: Vec<u32>,
    scratch_bytes: Option<BTreeMap<u32, u64>>,
) -> PyResult<u64> {
    let dag_ops = parse_dag_ops(ops);
    let dropped: BTreeSet<u32> = dropped_tensors.into_iter().collect();
    let scratch = scratch_bytes.unwrap_or_default();
    replay_dag_remat_peak(&dag_ops, &tensor_bytes, &pinned_outputs, &dropped, &scratch)
        .map_err(val_err)
}

#[pyfunction]
fn remat_plan_chain<'py>(
    py: Python<'py>,
    stage_fwd_costs: Vec<f64>,
    max_checkpoints: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = plan_chain_remat(&stage_fwd_costs, max_checkpoints).map_err(val_err)?;
    let actions: Vec<(&'static str, usize)> = plan
        .actions
        .into_iter()
        .map(|a| match a {
            ChainAction::Advance(s) => ("advance", s),
            ChainAction::SaveCheckpoint(b) => ("save", b),
            ChainAction::RestoreCheckpoint(b) => ("restore", b),
            ChainAction::FreeCheckpoint(b) => ("free", b),
            ChainAction::ForwardBackward(s) => ("forward_backward", s),
        })
        .collect();
    let d = PyDict::new(py);
    d.set_item("actions", actions)?;
    d.set_item("total_forward_cost", plan.total_forward_cost)?;
    d.set_item("recompute_cost", plan.recompute_cost)?;
    d.set_item("peak_checkpoints", plan.peak_checkpoints)?;
    Ok(d)
}

pub(crate) fn register_remat(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(remat_evaluate_schedule_peak, m)?)?;
    m.add_function(wrap_pyfunction!(remat_plan_schedule, m)?)?;
    m.add_function(wrap_pyfunction!(remat_compute_dag_liveness, m)?)?;
    m.add_function(wrap_pyfunction!(remat_plan_dag, m)?)?;
    m.add_function(wrap_pyfunction!(remat_replay_dag_peak, m)?)?;
    m.add_function(wrap_pyfunction!(remat_plan_chain, m)?)?;
    Ok(())
}
