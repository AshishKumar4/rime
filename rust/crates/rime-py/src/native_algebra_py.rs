//! PyO3 `abi3-py312` bindings for Rime's native typed relational e-graph (`egraph/driver.rs`),
//! direct `CheckedDag` boundary decoding (no `ExtractedTermArena`, no s-expressions), and
//! in-process MILP oracle + BLAKE3 verdict cache (`milp.rs`).

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple};

use rime_algebra::egraph::compile::CompiledRuleset;
use rime_algebra::egraph::driver::{
    ChunkProposal, MultiRootExtractionSpec, NativeChunkDeriveResult, NativeDerivationPlanResult,
    NativeExtractedRegion, NativeOracleConfig, ReplayOutcome, native_check_equivalences,
    native_derive_scan_chunk_with_replay, native_derive_scan_token_with_replay, native_price_traced_region,
    native_saturate_and_extract_multi_roots, native_saturate_and_extract_region_full,
};
use rime_algebra::egraph::session::{NativeSession, TypedNodeDef, TypedRegionJob, TypedSeed};
use rime_algebra::engine::{DEFAULT_SATURATION, Saturation};
use rime_algebra::milp::{
    DiskVerdictCache, MilpOptionValue, MilpOracle, VerdictCache, VerdictTelemetry,
};
use rime_algebra::pricing::{ChunkPriceSpec, RootContractSpec};
use rime_algebra::scan_rules::ChunkSpec;
use rime_algebra::schema::{ALL_CTORS, ALL_FUNCS, ALL_RELS, CtorId};
use rime_algebra::validate::{CheckedDag, CheckedOp, build_term_contract_for_equivalence};
use rime_facts::op_work::DotArithmeticSpec;

use crate::algebra_py::{
    alg_err, apply_price_mode, build_base_price_spec, cost_to_py, parse_leaves, parse_params,
    parse_schedule, report_to_py,
};
use crate::errors::val_err;
use crate::facts_py::{PyWork, extract_target};

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<NativeSession>();
    assert_send::<CompiledRuleset>();
};

/// Active in-process MILP oracle backed by the isolated leaf `rime-highs` crate.
fn active_milp_oracle() -> Option<&'static (dyn MilpOracle + Sync)> {
    Some(rime_highs::HighsOracle::global())
}

/// Immutable compiled runtime ruleset (`rules.register`) validated once against the closed schema.
#[pyclass(name = "RimeCompiledRuleset", module = "_rime", frozen)]
#[derive(Clone)]
pub struct PyCompiledRuleset {
    pub inner: Arc<CompiledRuleset>,
}

#[pymethods]
impl PyCompiledRuleset {
    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn rule_count(&self) -> usize {
        self.inner.rules.len()
    }
}

/// Closed wire discriminants for typed DAG node definitions (`parse_typed_nodes`),
/// typed seed facts (`parse_typed_seeds`), and decoded `CheckedDag` payloads (`checked_dag_to_py`).
/// Exported through `algebra_schema_ids()` so Python builders/decoders hold zero hardcoded tags.
const NODE_TAG_INT: u8 = 0;
const NODE_TAG_FLOAT: u8 = 1;
const NODE_TAG_STR: u8 = 2;
const NODE_TAG_INT_VEC: u8 = 3;
const NODE_TAG_TERM_VEC: u8 = 4;
const NODE_TAG_CTOR: u8 = 5;

const SEED_TAG_SET: u8 = 0;
const SEED_TAG_FACT: u8 = 1;
const SEED_TAG_UNION: u8 = 2;

const DAG_TAG_INT: u8 = 0;
const DAG_TAG_FLOAT: u8 = 1;
const DAG_TAG_STR: u8 = 2;
const DAG_TAG_VEC_EMPTY: u8 = 3;
const DAG_TAG_VEC_OF: u8 = 4;
const DAG_TAG_CTOR: u8 = 5;
const DAG_TAG_PRIM_CTOR: u8 = 6;

/// Exposes the closed schema ID tables (`ctors`, `ctor_sorts`, `funcs`, `rels`) and wire
/// discriminants (`node_tags`, `seed_tags`, `dag_tags`) from `rime_algebra::schema` so Python
/// constructors, builders, and decoders hold zero hardcoded ID tables or tags.
#[pyfunction]
fn algebra_schema_ids<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let ctors = PyDict::new(py);
    let ctor_sorts = PyDict::new(py);
    for (idx, ctor) in ALL_CTORS.iter().enumerate() {
        let sig = ctor.sig();
        ctors.set_item(sig.name, idx as u8)?;
        ctor_sorts.set_item(sig.name, sig.ret.name())?;
    }
    let funcs = PyDict::new(py);
    for (idx, func) in ALL_FUNCS.iter().enumerate() {
        funcs.set_item(func.sig().name, idx as u8)?;
    }
    let rels = PyDict::new(py);
    for (idx, rel) in ALL_RELS.iter().enumerate() {
        rels.set_item(rel.sig().name, idx as u8)?;
    }
    let node_tags = PyDict::new(py);
    node_tags.set_item("Int", NODE_TAG_INT)?;
    node_tags.set_item("Float", NODE_TAG_FLOAT)?;
    node_tags.set_item("Str", NODE_TAG_STR)?;
    node_tags.set_item("IntVec", NODE_TAG_INT_VEC)?;
    node_tags.set_item("TermVec", NODE_TAG_TERM_VEC)?;
    node_tags.set_item("Ctor", NODE_TAG_CTOR)?;
    let seed_tags = PyDict::new(py);
    seed_tags.set_item("Set", SEED_TAG_SET)?;
    seed_tags.set_item("Fact", SEED_TAG_FACT)?;
    seed_tags.set_item("Union", SEED_TAG_UNION)?;
    let dag_tags = PyDict::new(py);
    dag_tags.set_item("Int", DAG_TAG_INT)?;
    dag_tags.set_item("Float", DAG_TAG_FLOAT)?;
    dag_tags.set_item("Str", DAG_TAG_STR)?;
    dag_tags.set_item("VecEmpty", DAG_TAG_VEC_EMPTY)?;
    dag_tags.set_item("VecOf", DAG_TAG_VEC_OF)?;
    dag_tags.set_item("Ctor", DAG_TAG_CTOR)?;
    dag_tags.set_item("PrimCtor", DAG_TAG_PRIM_CTOR)?;
    let out = PyDict::new(py);
    out.set_item("ctors", ctors)?;
    out.set_item("ctor_sorts", ctor_sorts)?;
    out.set_item("funcs", funcs)?;
    out.set_item("rels", rels)?;
    out.set_item("node_tags", node_tags)?;
    out.set_item("seed_tags", seed_tags)?;
    out.set_item("dag_tags", dag_tags)?;
    Ok(out)
}

fn parse_typed_nodes(py_nodes: &Bound<'_, PyList>) -> PyResult<Vec<TypedNodeDef>> {
    let mut out = Vec::with_capacity(py_nodes.len());
    for (idx, item) in py_nodes.iter().enumerate() {
        let tup = item.downcast::<PyTuple>()?;
        if tup.is_empty() {
            return Err(val_err(format!("typed node {idx} is an empty tuple")));
        }
        let tag: u8 = tup.get_item(0)?.extract()?;
        let def = match tag {
            NODE_TAG_INT => {
                if tup.len() != 2 {
                    return Err(val_err(format!("typed Int node {idx} expects 2 elements")));
                }
                TypedNodeDef::Int(tup.get_item(1)?.extract()?)
            }
            NODE_TAG_FLOAT => {
                if tup.len() != 2 {
                    return Err(val_err(format!("typed Float node {idx} expects 2 elements")));
                }
                let val: f64 = tup.get_item(1)?.extract()?;
                TypedNodeDef::Float(val.to_bits())
            }
            NODE_TAG_STR => {
                if tup.len() != 2 {
                    return Err(val_err(format!("typed Str node {idx} expects 2 elements")));
                }
                TypedNodeDef::Str(tup.get_item(1)?.extract()?)
            }
            NODE_TAG_INT_VEC => {
                if tup.len() != 2 {
                    return Err(val_err(format!("typed IntVec node {idx} expects 2 elements")));
                }
                TypedNodeDef::IntVec(tup.get_item(1)?.extract()?)
            }
            NODE_TAG_TERM_VEC => {
                if tup.len() != 2 {
                    return Err(val_err(format!("typed TermVec node {idx} expects 2 elements")));
                }
                TypedNodeDef::TermVec(tup.get_item(1)?.extract()?)
            }
            NODE_TAG_CTOR => {
                if tup.len() != 3 {
                    return Err(val_err(format!("typed Ctor node {idx} expects 3 elements")));
                }
                let ctor_id: u8 = tup.get_item(1)?.extract()?;
                let ctor = ALL_CTORS
                    .get(ctor_id as usize)
                    .copied()
                    .ok_or_else(|| val_err(format!("unknown CtorId {ctor_id} at node {idx}")))?;
                let children: Vec<usize> = tup.get_item(2)?.extract()?;
                TypedNodeDef::Ctor { ctor, children }
            }
            other => {
                return Err(val_err(format!(
                    "unknown typed node tag {other} at node {idx}"
                )));
            }
        };
        out.push(def);
    }
    Ok(out)
}

fn parse_typed_seeds(py_seeds: &Bound<'_, PyList>) -> PyResult<Vec<TypedSeed>> {
    let mut out = Vec::with_capacity(py_seeds.len());
    for (idx, item) in py_seeds.iter().enumerate() {
        let tup = item.downcast::<PyTuple>()?;
        if tup.is_empty() {
            return Err(val_err(format!("typed seed {idx} is an empty tuple")));
        }
        let tag: u8 = tup.get_item(0)?.extract()?;
        let seed = match tag {
            SEED_TAG_SET => {
                if tup.len() != 4 {
                    return Err(val_err(format!("typed Set seed {idx} expects 4 elements")));
                }
                let func_id: u8 = tup.get_item(1)?.extract()?;
                let func = ALL_FUNCS
                    .get(func_id as usize)
                    .copied()
                    .ok_or_else(|| val_err(format!("unknown FuncId {func_id} at seed {idx}")))?;
                let args: Vec<usize> = tup.get_item(2)?.extract()?;
                let val: usize = tup.get_item(3)?.extract()?;
                TypedSeed::Set { func, args, val }
            }
            SEED_TAG_FACT => {
                if tup.len() != 3 {
                    return Err(val_err(format!("typed Fact seed {idx} expects 3 elements")));
                }
                let rel_id: u8 = tup.get_item(1)?.extract()?;
                let rel = ALL_RELS
                    .get(rel_id as usize)
                    .copied()
                    .ok_or_else(|| val_err(format!("unknown RelId {rel_id} at seed {idx}")))?;
                let args: Vec<usize> = tup.get_item(2)?.extract()?;
                TypedSeed::Fact { rel, args }
            }
            SEED_TAG_UNION => {
                if tup.len() != 3 {
                    return Err(val_err(format!(
                        "typed Union seed {idx} expects 3 elements"
                    )));
                }
                let lhs: usize = tup.get_item(1)?.extract()?;
                let rhs: usize = tup.get_item(2)?.extract()?;
                TypedSeed::Union { lhs, rhs }
            }
            other => {
                return Err(val_err(format!(
                    "unknown typed seed tag {other} at seed {idx}"
                )));
            }
        };
        out.push(seed);
    }
    Ok(out)
}

fn parse_extra_rulesets(
    extras: Option<&Bound<'_, PyList>>,
) -> PyResult<Vec<(String, Arc<CompiledRuleset>)>> {
    let Some(list) = extras else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let tup = item.downcast::<PyTuple>()?;
        if tup.len() != 2 {
            return Err(val_err(
                "extra_rulesets entry must be (display_name, RimeCompiledRuleset)",
            ));
        }
        let name: String = tup.get_item(0)?.extract()?;
        let rs: PyRef<'_, PyCompiledRuleset> = tup.get_item(1)?.extract()?;
        out.push((name, Arc::clone(&rs.inner)));
    }
    Ok(out)
}

pub(crate) fn parse_milp_options(
    options: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<(String, MilpOptionValue)>> {
    let Some(seq) = options else {
        return Ok(Vec::new());
    };
    if seq.is_instance_of::<PyString>() || seq.is_instance_of::<PyBytes>() {
        return Err(val_err("oracle_options must be a sequence of (name, value) pairs"));
    }
    let mut out = Vec::new();
    for item in seq.try_iter()? {
        let item = item?;
        if item.is_instance_of::<PyString>() || item.is_instance_of::<PyBytes>() {
            return Err(val_err("oracle option entry must be (name, value)"));
        }
        let mut pair = Vec::with_capacity(2);
        for elem in item.try_iter()? {
            pair.push(elem?);
        }
        if pair.len() != 2 {
            return Err(val_err("oracle option entry must be (name, value)"));
        }
        let name: String = pair[0].extract()?;
        let val_obj = &pair[1];
        let val = if val_obj.is_instance_of::<PyBool>() {
            MilpOptionValue::Bool(val_obj.extract()?)
        } else if let Ok(i) = val_obj.extract::<i64>() {
            MilpOptionValue::Int(i)
        } else if let Ok(f) = val_obj.extract::<f64>() {
            MilpOptionValue::Float(f)
        } else if let Ok(s) = val_obj.extract::<String>() {
            MilpOptionValue::Str(s)
        } else {
            return Err(val_err(format!(
                "unsupported MILP oracle option value for {name:?}"
            )));
        };
        out.push((name, val));
    }
    Ok(out)
}

fn build_verdict_cache(
    writable_dir: Option<String>,
    fallback_dirs: Vec<String>,
) -> Option<DiskVerdictCache> {
    if writable_dir.is_none() && fallback_dirs.is_empty() {
        return None;
    }
    Some(DiskVerdictCache::new(
        writable_dir.map(PathBuf::from),
        fallback_dirs.into_iter().map(PathBuf::from).collect(),
    ))
}

fn replay_outcome_to_py<'py>(
    py: Python<'py>,
    outcome: &ReplayOutcome,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("status", outcome.status_str())?;
    d.set_item("proved", outcome.is_proved_unconditional())?;
    d.set_item("claim_levels", outcome.claim_level_strs())?;
    d.set_item("requires_numerical_check", outcome.requires_numerical_check())?;
    match outcome {
        ReplayOutcome::Proved(v) => {
            d.set_item("input_unions_used", v.input_unions_used)?;
            d.set_item("input_facts_used", v.input_facts_used)?;
            d.set_item("rule_steps", v.rule_steps)?;
            d.set_item("step_count", v.step_count)?;
        }
        ReplayOutcome::Uncertified => {
            d.set_item("input_unions_used", 0usize)?;
            d.set_item("input_facts_used", 0usize)?;
            d.set_item("rule_steps", 0usize)?;
            d.set_item("step_count", 0usize)?;
        }
    }
    Ok(d)
}

fn verdict_telemetry_to_py<'py>(
    py: Python<'py>,
    tel: VerdictTelemetry,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("held", tel.held)?;
    d.set_item("solved", tel.solved)?;
    d.set_item("refused", tel.refused)?;
    d.set_item("unkeyable", tel.unkeyable)?;
    d.set_item("write_failed", tel.write_failed)?;
    Ok(d)
}

/// Converts a validated flat-CSR [`CheckedDag`] directly into typed Python postorder tuples with
/// zero string serialization or regex/JSON atom reparsing.
pub(crate) fn checked_dag_to_py<'py>(
    py: Python<'py>,
    dag: &CheckedDag,
) -> PyResult<Bound<'py, PyDict>> {
    let nodes = PyList::empty(py);
    for (idx, &op) in dag.ops.iter().enumerate() {
        let start = dag.child_indptr[idx];
        let end = dag.child_indptr[idx + 1];
        let children = &dag.child_indices[start..end];
        match op {
            CheckedOp::IntLit(v) => nodes.append((DAG_TAG_INT, v))?,
            CheckedOp::FloatLit(bits) => nodes.append((DAG_TAG_FLOAT, f64::from_bits(bits)))?,
            CheckedOp::StrLit(sid) => {
                let s_idx = sid as usize;
                let s_start = dag.str_indptr[s_idx];
                let s_end = dag.str_indptr[s_idx + 1];
                let text = std::str::from_utf8(&dag.str_bytes[s_start..s_end])
                    .map_err(|err| val_err(format!("invalid UTF-8 in CheckedDag string: {err}")))?;
                nodes.append((DAG_TAG_STR, text))?;
            }
            CheckedOp::VecEmpty => nodes.append((DAG_TAG_VEC_EMPTY,))?,
            CheckedOp::VecOf => nodes.append((DAG_TAG_VEC_OF, children.to_vec()))?,
            other => {
                let (ctor, prim_str) = CtorId::from_checked_op(other).ok_or_else(|| {
                    val_err(format!("unmapped CheckedOp {other:?} in checked_dag_to_py"))
                })?;
                match prim_str {
                    Some(prim) => {
                        nodes.append((DAG_TAG_PRIM_CTOR, ctor.sig().name, prim, children.to_vec()))?
                    }
                    None => nodes.append((DAG_TAG_CTOR, ctor.sig().name, children.to_vec()))?,
                }
            }
        }
    }
    let out = PyDict::new(py);
    out.set_item("root", dag.root)?;
    out.set_item("nodes", nodes)?;
    Ok(out)
}

fn native_extracted_to_py<'py>(
    py: Python<'py>,
    res: NativeExtractedRegion,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("report", report_to_py(py, &res.report)?)?;
    match res.before_cost {
        Some(ref bc) => d.set_item("before_cost", cost_to_py(py, bc)?)?,
        None => d.set_item("before_cost", py.None())?,
    }
    match res.before_work {
        Some(bw) => d.set_item("before_work", PyWork { inner: bw })?,
        None => d.set_item("before_work", py.None())?,
    }
    d.set_item("total_cost", cost_to_py(py, &res.total_cost)?)?;
    d.set_item(
        "total_work",
        PyWork {
            inner: res.total_work,
        },
    )?;
    d.set_item(
        "total_seq_work",
        PyWork {
            inner: res.total_seq_work,
        },
    )?;
    d.set_item("total_extra", res.total_extra)?;
    d.set_item("dag", checked_dag_to_py(py, &res.dag)?)?;
    match res.stable_dag {
        Some((ref sdag, ref scost)) => {
            d.set_item(
                "stable",
                (checked_dag_to_py(py, sdag)?, cost_to_py(py, scost)?),
            )?;
        }
        None => d.set_item("stable", py.None())?,
    }
    let vars = PyList::empty(py);
    for (vdag, vcost) in &res.variants {
        vars.append((checked_dag_to_py(py, vdag)?, cost_to_py(py, vcost)?))?;
    }
    d.set_item("variants", vars)?;
    let per_root = PyList::empty(py);
    for forms in &res.per_root_variants {
        let fl = PyList::empty(py);
        for (fdag, fcost) in forms {
            fl.append((checked_dag_to_py(py, fdag)?, cost_to_py(py, fcost)?))?;
        }
        per_root.append(fl)?;
    }
    d.set_item("per_root_variants", per_root)?;
    d.set_item("solver_within_tol", res.solver_within_tol)?;
    d.set_item("certified_global", res.certified_global)?;
    d.set_item(
        "replay_verdict",
        replay_outcome_to_py(py, &res.replay_verdict)?,
    )?;
    match res.stable_replay_verdict {
        Some(ref sv) => d.set_item("stable_replay_verdict", replay_outcome_to_py(py, sv)?)?,
        None => d.set_item("stable_replay_verdict", py.None())?,
    }
    let var_replays = PyList::empty(py);
    for vr in &res.variant_replay_verdicts {
        var_replays.append(replay_outcome_to_py(py, vr)?)?;
    }
    d.set_item("variant_replay_verdicts", var_replays)?;
    let pr_replays = PyList::empty(py);
    for forms in &res.per_root_replay_verdicts {
        let fl = PyList::empty(py);
        for fr in forms {
            fl.append(replay_outcome_to_py(py, fr)?)?;
        }
        pr_replays.append(fl)?;
    }
    d.set_item("per_root_replay_verdicts", pr_replays)?;
    d.set_item(
        "verdict_telemetry",
        verdict_telemetry_to_py(py, res.verdict_telemetry)?,
    )?;
    Ok(d)
}

/// Interactive typed native e-graph session for multi-phase derivation (`derive.py`).
#[pyclass(name = "RimeNativeSession", module = "_rime")]
pub struct PyRimeNativeSession {
    inner: NativeSession,
}

#[pymethods]
impl PyRimeNativeSession {
    #[new]
    fn new() -> Self {
        Self {
            inner: NativeSession::new(),
        }
    }

    #[pyo3(signature = (nodes, seeds, roots=vec![]))]
    fn ingest_delta<'py>(
        &mut self,
        py: Python<'py>,
        nodes: &Bound<'_, PyList>,
        seeds: &Bound<'_, PyList>,
        roots: Vec<(String, usize)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed_nodes = parse_typed_nodes(nodes)?;
        let parsed_seeds = parse_typed_seeds(seeds)?;
        let root_map = self
            .inner
            .ingest_delta(&parsed_nodes, &parsed_seeds, &roots)
            .map_err(val_err)?;
        let out = PyDict::new(py);
        for (name, (cls, _)) in root_map {
            out.set_item(name, cls)?;
        }
        Ok(out)
    }

    fn node_count(&self) -> usize {
        self.inner.egraph.total_rows()
    }

    fn check_rel(&self, rel_id: u8, node_args: Vec<usize>) -> PyResult<bool> {
        let rel = ALL_RELS
            .get(rel_id as usize)
            .copied()
            .ok_or_else(|| val_err(format!("unknown RelId {rel_id}")))?;
        self.inner.check_rel_nodes(rel, &node_args).map_err(val_err)
    }

    fn has_func(&self, func_id: u8, node_args: Vec<usize>) -> PyResult<bool> {
        let func = ALL_FUNCS
            .get(func_id as usize)
            .copied()
            .ok_or_else(|| val_err(format!("unknown FuncId {func_id}")))?;
        self.inner.has_func_nodes(func, &node_args).map_err(val_err)
    }

    fn lookup_i64(&self, func_id: u8, node_args: Vec<usize>) -> PyResult<Option<i64>> {
        let func = ALL_FUNCS
            .get(func_id as usize)
            .copied()
            .ok_or_else(|| val_err(format!("unknown FuncId {func_id}")))?;
        self.inner
            .lookup_i64_nodes(func, &node_args)
            .map_err(val_err)
    }

    fn lookup_str(&self, func_id: u8, node_args: Vec<usize>) -> PyResult<Option<String>> {
        let func = ALL_FUNCS
            .get(func_id as usize)
            .copied()
            .ok_or_else(|| val_err(format!("unknown FuncId {func_id}")))?;
        self.inner
            .lookup_str_nodes(func, &node_args)
            .map(|opt| opt.map(str::to_owned))
            .map_err(val_err)
    }

    fn lookup_i64_vec(&self, func_id: u8, node_args: Vec<usize>) -> PyResult<Option<Vec<i64>>> {
        let func = ALL_FUNCS
            .get(func_id as usize)
            .copied()
            .ok_or_else(|| val_err(format!("unknown FuncId {func_id}")))?;
        self.inner
            .lookup_i64_vec_nodes(func, &node_args)
            .map(|opt| opt.map(|s| s.to_vec()))
            .map_err(val_err)
    }

    #[pyo3(signature = (
        admitted_rulesets=vec![],
        equations=1,
        depth=1,
        growth=DEFAULT_SATURATION.growth,
        iter_depth=DEFAULT_SATURATION.depth,
        extra_rulesets=None,
    ))]
    fn saturate_term<'py>(
        mut slf: PyRefMut<'py, Self>,
        admitted_rulesets: Vec<String>,
        equations: usize,
        depth: usize,
        growth: usize,
        iter_depth: usize,
        extra_rulesets: Option<&Bound<'_, PyList>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
        let parsed_extras = parse_extra_rulesets(extra_rulesets)?;
        let py = slf.py();
        let inner = &mut slf.inner;
        let rep = py
            .allow_threads(|| {
                let extra_refs: Vec<(&str, &CompiledRuleset)> = parsed_extras
                    .iter()
                    .map(|(n, rs)| (n.as_str(), rs.as_ref()))
                    .collect();
                inner.saturate_term_region(
                    &admitted_rulesets,
                    &extra_refs,
                    equations,
                    depth,
                    sat,
                )
            })
            .map_err(alg_err)?;
        report_to_py(py, &rep)
    }

    fn run_walking_closure(
        &mut self,
        py: Python<'_>,
        scaled: bool,
        moments: bool,
    ) -> (bool, usize) {
        py.allow_threads(|| self.inner.run_walking_closure(scaled, moments))
    }

    fn run_plain_walked(&mut self, py: Python<'_>) -> (bool, usize) {
        py.allow_threads(|| self.inner.run_plain_walked())
    }

    #[pyo3(signature = (
        scaled,
        rescaling_decoupled,
        moments,
        admitted_rulesets,
        equations,
        depth,
        root_node_ids,
        step_node_ids,
        merge_node_ids,
        target,
        leaves,
        params,
        extra_rulesets=None,
        growth=DEFAULT_SATURATION.growth,
        iter_depth=DEFAULT_SATURATION.depth,
        exact=false,
        checked=false,
        exact_step_budget=50_000,
        literals=None,
        expected_roots=None,
        states=None,
        rescaled_ops=None,
        oracle_options=None,
        verdict_writable_dir=None,
        verdict_fallback_dirs=vec![],
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_derivation_plan<'py>(
        &mut self,
        py: Python<'py>,
        scaled: bool,
        rescaling_decoupled: bool,
        moments: bool,
        admitted_rulesets: Vec<String>,
        equations: usize,
        depth: usize,
        root_node_ids: Vec<usize>,
        step_node_ids: Vec<usize>,
        merge_node_ids: Vec<usize>,
        target: &Bound<'_, PyAny>,
        leaves: &Bound<'_, PyDict>,
        params: &Bound<'_, PyList>,
        extra_rulesets: Option<&Bound<'_, PyList>>,
        growth: usize,
        iter_depth: usize,
        exact: bool,
        checked: bool,
        exact_step_budget: usize,
        literals: Option<Vec<(Vec<usize>, String)>>,
        expected_roots: Option<Vec<RootContractSpec>>,
        states: Option<Vec<(Vec<usize>, String)>>,
        rescaled_ops: Option<Vec<String>>,
        oracle_options: Option<&Bound<'_, PyAny>>,
        verdict_writable_dir: Option<String>,
        verdict_fallback_dirs: Vec<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
        let parsed_extras = parse_extra_rulesets(extra_rulesets)?;
        let parsed_opts = parse_milp_options(oracle_options)?;
        let cache = build_verdict_cache(verdict_writable_dir, verdict_fallback_dirs);
        let mut spec = build_base_price_spec(target, leaves, params, literals, expected_roots)?;
        apply_price_mode(&mut spec, "walk", false, true, None)?;
        if let Some(st) = states {
            spec.states = st;
        }
        if let Some(ro) = rescaled_ops {
            spec.rescaled_ops = ro;
        }
        let NativeDerivationPlanResult {
            sat_report,
            accumulating,
            adding,
            rescaling,
            merging,
            extraction,
        } = py
            .allow_threads(|| {
                let extra_refs: Vec<(&str, &CompiledRuleset)> = parsed_extras
                    .iter()
                    .map(|(n, rs)| (n.as_str(), rs.as_ref()))
                    .collect();
                let oracle_cfg = NativeOracleConfig {
                    oracle: active_milp_oracle(),
                    options: &parsed_opts,
                    cache: cache.as_ref().map(|c| c as &(dyn VerdictCache + Sync)),
                };
                self.inner.run_derivation_plan_native(
                    scaled,
                    rescaling_decoupled,
                    moments,
                    &admitted_rulesets,
                    &extra_refs,
                    equations,
                    depth,
                    sat,
                    &root_node_ids,
                    &step_node_ids,
                    &merge_node_ids,
                    &spec,
                    exact,
                    checked,
                    exact_step_budget,
                    oracle_cfg,
                )
            })
            .map_err(alg_err)?;
        let d = PyDict::new(py);
        d.set_item("report", report_to_py(py, &sat_report)?)?;
        d.set_item("accumulating", accumulating)?;
        d.set_item("adding", adding)?;
        d.set_item("rescaling", rescaling)?;
        d.set_item("merging", merging)?;
        d.set_item("extraction", native_extracted_to_py(py, extraction)?)?;
        Ok(d)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.inner = NativeSession::new();
    }
}

#[pyfunction]
#[pyo3(signature = (
    nodes,
    seeds,
    roots,
    equations,
    depth,
    admitted_rulesets,
    target,
    schedule,
    leaves,
    params,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
    stable=false,
    forbid_derivation_markers=false,
    forms_kind=None,
    exact=false,
    exact_if_fired=None,
    checked=false,
    exact_step_budget=50_000,
    max_variants=1,
    extra_rulesets=None,
    root_name=None,
    compute_before=false,
    also_extract_stable=false,
    per_root_variants=0,
    literals=None,
    expected_roots=None,
    oracle_options=None,
    verdict_writable_dir=None,
    verdict_fallback_dirs=vec![],
))]
#[allow(clippy::too_many_arguments)]
fn native_algebra_saturate_and_extract<'py>(
    py: Python<'py>,
    nodes: &Bound<'_, PyList>,
    seeds: &Bound<'_, PyList>,
    roots: Vec<(String, usize)>,
    equations: usize,
    depth: usize,
    admitted_rulesets: Vec<String>,
    target: &Bound<'_, PyAny>,
    schedule: &str,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    growth: usize,
    iter_depth: usize,
    stable: bool,
    forbid_derivation_markers: bool,
    forms_kind: Option<&str>,
    exact: bool,
    exact_if_fired: Option<String>,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
    extra_rulesets: Option<&Bound<'_, PyList>>,
    root_name: Option<String>,
    compute_before: bool,
    also_extract_stable: bool,
    per_root_variants: usize,
    literals: Option<Vec<(Vec<usize>, String)>>,
    expected_roots: Option<Vec<RootContractSpec>>,
    oracle_options: Option<&Bound<'_, PyAny>>,
    verdict_writable_dir: Option<String>,
    verdict_fallback_dirs: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let job = TypedRegionJob {
        nodes: parse_typed_nodes(nodes)?,
        roots,
        seeds: parse_typed_seeds(seeds)?,
        equations,
        depth,
        admitted_rulesets,
        saturation: sat,
    };
    let parsed_extras = parse_extra_rulesets(extra_rulesets)?;
    let parsed_opts = parse_milp_options(oracle_options)?;
    let cache = build_verdict_cache(verdict_writable_dir, verdict_fallback_dirs);
    let mut price_spec = build_base_price_spec(target, leaves, params, literals, expected_roots)?;
    apply_price_mode(
        &mut price_spec,
        schedule,
        stable,
        forbid_derivation_markers,
        forms_kind,
    )?;
    let res = py
        .allow_threads(move || {
            let extra_refs: Vec<(&str, &CompiledRuleset)> = parsed_extras
                .iter()
                .map(|(n, rs)| (n.as_str(), rs.as_ref()))
                .collect();
            let oracle_cfg = NativeOracleConfig {
                oracle: active_milp_oracle(),
                options: &parsed_opts,
                cache: cache.as_ref().map(|c| c as &(dyn VerdictCache + Sync)),
            };
            native_saturate_and_extract_region_full(
                &job,
                &extra_refs,
                &price_spec,
                root_name.as_deref(),
                compute_before,
                also_extract_stable,
                exact,
                exact_if_fired.as_deref(),
                checked,
                exact_step_budget,
                max_variants,
                per_root_variants,
                oracle_cfg,
            )
        })
        .map_err(alg_err)?;
    native_extracted_to_py(py, res)
}

#[pyfunction]
#[pyo3(signature = (
    nodes,
    seeds,
    roots,
    equations,
    depth,
    fact_rulesets,
    step_rulesets,
    target,
    leaves,
    params,
    extractions,
    literals=None,
    extra_rulesets=None,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
    oracle_options=None,
    verdict_writable_dir=None,
    verdict_fallback_dirs=vec![],
))]
#[allow(clippy::too_many_arguments)]
fn native_algebra_saturate_and_extract_multi<'py>(
    py: Python<'py>,
    nodes: &Bound<'_, PyList>,
    seeds: &Bound<'_, PyList>,
    roots: Vec<(String, usize)>,
    equations: usize,
    depth: usize,
    fact_rulesets: Vec<String>,
    step_rulesets: Vec<String>,
    target: &Bound<'_, PyAny>,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    extractions: &Bound<'_, PyList>,
    literals: Option<Vec<(Vec<usize>, String)>>,
    extra_rulesets: Option<&Bound<'_, PyList>>,
    growth: usize,
    iter_depth: usize,
    oracle_options: Option<&Bound<'_, PyAny>>,
    verdict_writable_dir: Option<String>,
    verdict_fallback_dirs: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let job = TypedRegionJob {
        nodes: parse_typed_nodes(nodes)?,
        roots,
        seeds: parse_typed_seeds(seeds)?,
        equations,
        depth,
        admitted_rulesets: step_rulesets,
        saturation: sat,
    };
    let parsed_extras = parse_extra_rulesets(extra_rulesets)?;
    let parsed_opts = parse_milp_options(oracle_options)?;
    let cache = build_verdict_cache(verdict_writable_dir, verdict_fallback_dirs);
    // Parse shared target, leaves, params, and literals tables ONCE across all root extractions.
    let shared_spec = build_base_price_spec(target, leaves, params, literals, None)?;
    let mut parsed_ext = Vec::with_capacity(extractions.len());
    for item in extractions.iter() {
        let d = item.downcast::<PyDict>()?;
        let root_name: String = d
            .get_item("root_name")?
            .ok_or_else(|| val_err("extraction missing 'root_name'"))?
            .extract()?;
        let schedule: String = d
            .get_item("schedule")?
            .ok_or_else(|| val_err("extraction missing 'schedule'"))?
            .extract()?;
        let stable: bool = match d.get_item("stable")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let forbid_derivation_markers: bool = match d.get_item("forbid_derivation_markers")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let forms_kind: Option<String> = match d.get_item("forms_kind")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let exact: bool = match d.get_item("exact")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let exact_if_fired: Option<String> = match d.get_item("exact_if_fired")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let checked: bool = match d.get_item("checked")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let exact_step_budget: usize = match d.get_item("exact_step_budget")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 50_000,
        };
        let expected_roots: Option<Vec<RootContractSpec>> = match d.get_item("expected_roots")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let mut price_spec = shared_spec.clone();
        apply_price_mode(
            &mut price_spec,
            &schedule,
            stable,
            forbid_derivation_markers,
            forms_kind.as_deref(),
        )?;
        price_spec.expected_roots = expected_roots;
        parsed_ext.push(MultiRootExtractionSpec {
            root_name,
            price_spec,
            exact,
            exact_if_fired,
            checked,
            exact_step_budget,
        });
    }
    let (report, results) = py
        .allow_threads(move || {
            let extra_refs: Vec<(&str, &CompiledRuleset)> = parsed_extras
                .iter()
                .map(|(n, rs)| (n.as_str(), rs.as_ref()))
                .collect();
            let oracle_cfg = NativeOracleConfig {
                oracle: active_milp_oracle(),
                options: &parsed_opts,
                cache: cache.as_ref().map(|c| c as &(dyn VerdictCache + Sync)),
            };
            native_saturate_and_extract_multi_roots(
                &job,
                &fact_rulesets,
                &extra_refs,
                &parsed_ext,
                oracle_cfg,
            )
        })
        .map_err(alg_err)?;
    let out = PyDict::new(py);
    out.set_item("report", report_to_py(py, &report)?)?;
    let list = PyList::empty(py);
    for res in results {
        list.append(native_extracted_to_py(py, res)?)?;
    }
    out.set_item("extractions", list)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    nodes,
    seeds,
    roots,
    target,
    schedule,
    leaves,
    params,
    root_name=None,
    stable=false,
    forbid_derivation_markers=false,
    forms_kind=None,
    literals=None,
    expected_roots=None,
    min_kernels=0.0,
))]
#[allow(clippy::too_many_arguments)]
fn native_algebra_price_traced_region<'py>(
    py: Python<'py>,
    nodes: &Bound<'_, PyList>,
    seeds: &Bound<'_, PyList>,
    roots: Vec<(String, usize)>,
    target: &Bound<'_, PyAny>,
    schedule: &str,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    root_name: Option<String>,
    stable: bool,
    forbid_derivation_markers: bool,
    forms_kind: Option<&str>,
    literals: Option<Vec<(Vec<usize>, String)>>,
    expected_roots: Option<Vec<RootContractSpec>>,
    min_kernels: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let job = TypedRegionJob {
        nodes: parse_typed_nodes(nodes)?,
        roots,
        seeds: parse_typed_seeds(seeds)?,
        equations: 1,
        depth: 1,
        admitted_rulesets: Vec::new(),
        saturation: DEFAULT_SATURATION,
    };
    let mut spec = build_base_price_spec(target, leaves, params, literals, expected_roots)?;
    apply_price_mode(&mut spec, schedule, stable, forbid_derivation_markers, forms_kind)?;
    let res = py
        .allow_threads(move || {
            native_price_traced_region(&job, &spec, root_name.as_deref(), min_kernels)
        })
        .map_err(alg_err)?;
    let d = PyDict::new(py);
    d.set_item("cost", cost_to_py(py, &res.total_cost)?)?;
    d.set_item(
        "work",
        PyWork {
            inner: res.total_work,
        },
    )?;
    d.set_item("dag", checked_dag_to_py(py, &res.dag)?)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    nodes,
    seeds,
    roots,
    equations,
    depth,
    admitted_rulesets,
    pairs,
    leaves,
    params,
    literals=None,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
    extra_rulesets=None,
))]
#[allow(clippy::too_many_arguments)]
fn native_algebra_check_equivalences(
    py: Python<'_>,
    nodes: &Bound<'_, PyList>,
    seeds: &Bound<'_, PyList>,
    roots: Vec<(String, usize)>,
    equations: usize,
    depth: usize,
    admitted_rulesets: Vec<String>,
    pairs: Vec<(String, String)>,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    literals: Option<Vec<(Vec<usize>, String)>>,
    growth: usize,
    iter_depth: usize,
    extra_rulesets: Option<&Bound<'_, PyList>>,
) -> PyResult<Vec<&'static str>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let job = TypedRegionJob {
        nodes: parse_typed_nodes(nodes)?,
        roots,
        seeds: parse_typed_seeds(seeds)?,
        equations,
        depth,
        admitted_rulesets,
        saturation: sat,
    };
    let parsed_leaves = parse_leaves(leaves)?;
    let parsed_params = parse_params(params)?;
    let parsed_literals = literals.unwrap_or_default();
    let contract =
        build_term_contract_for_equivalence(&parsed_leaves, &parsed_params, &parsed_literals)
            .map_err(|e| val_err(e.to_string()))?;
    let parsed_extras = parse_extra_rulesets(extra_rulesets)?;
    let statuses = py
        .allow_threads(move || {
            let extra_refs: Vec<(&str, &CompiledRuleset)> = parsed_extras
                .iter()
                .map(|(n, rs)| (n.as_str(), rs.as_ref()))
                .collect();
            native_check_equivalences(&job, &extra_refs, &pairs, &contract)
        })
        .map_err(alg_err)?;
    Ok(statuses.into_iter().map(|s| s.as_str()).collect())
}

#[pyfunction]
#[pyo3(signature = (
    coupled,
    nodes,
    seeds,
    roots,
    chain_depth,
    root_names,
    sized_hint=None,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
))]
#[allow(clippy::too_many_arguments)]
fn native_algebra_derive_scan_token<'py>(
    py: Python<'py>,
    coupled: bool,
    nodes: &Bound<'_, PyList>,
    seeds: &Bound<'_, PyList>,
    roots: Vec<(String, usize)>,
    chain_depth: usize,
    root_names: Vec<String>,
    sized_hint: Option<usize>,
    growth: usize,
    iter_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let job = TypedRegionJob {
        nodes: parse_typed_nodes(nodes)?,
        roots,
        seeds: parse_typed_seeds(seeds)?,
        equations: 1,
        depth: chain_depth,
        admitted_rulesets: Vec::new(),
        saturation: sat,
    };
    let (report, proposals) = py
        .allow_threads(move || native_derive_scan_token_with_replay(coupled, &job, sized_hint, &root_names))
        .map_err(alg_err)?;
    let d = PyDict::new(py);
    d.set_item("report", report_to_py(py, &report)?)?;
    let dags = PyList::empty(py);
    let verdicts = PyList::empty(py);
    for proposal in proposals {
        if let Some(p) = proposal {
            dags.append(checked_dag_to_py(py, &p.dag)?)?;
            verdicts.append(replay_outcome_to_py(py, &p.replay_verdict)?)?;
        } else {
            dags.append(py.None())?;
            verdicts.append(py.None())?;
        }
    }
    d.set_item("dags", dags)?;
    d.set_item("replay_verdicts", verdicts)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    corrects,
    values_read,
    apart,
    across,
    before,
    erased,
    tokens,
    keys,
    values,
    decay_keys,
    readout_stride,
    target,
    schedule,
    precision_names,
    asks_default,
    dot_arith,
    nodes,
    seeds,
    roots,
    root_depth,
    dot_tpu_preset=None,
    growth=DEFAULT_SATURATION.growth,
    iter_depth=DEFAULT_SATURATION.depth,
    checked=false,
    exact_step_budget=50_000,
    oracle_options=None,
    verdict_writable_dir=None,
    verdict_fallback_dirs=vec![],
))]
#[allow(clippy::too_many_arguments)]
fn native_algebra_derive_scan_chunk<'py>(
    py: Python<'py>,
    corrects: bool,
    values_read: bool,
    apart: usize,
    across: bool,
    before: bool,
    erased: bool,
    tokens: usize,
    keys: usize,
    values: usize,
    decay_keys: usize,
    readout_stride: usize,
    target: &Bound<'_, PyAny>,
    schedule: &str,
    precision_names: Vec<String>,
    asks_default: bool,
    dot_arith: Option<(bool, u8, u8, u32)>,
    nodes: &Bound<'_, PyList>,
    seeds: &Bound<'_, PyList>,
    roots: Vec<(String, usize)>,
    root_depth: usize,
    dot_tpu_preset: Option<String>,
    growth: usize,
    iter_depth: usize,
    checked: bool,
    exact_step_budget: usize,
    oracle_options: Option<&Bound<'_, PyAny>>,
    verdict_writable_dir: Option<String>,
    verdict_fallback_dirs: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let sat = Saturation::new(growth, iter_depth).map_err(val_err)?;
    let handle = extract_target(target)?;
    let job = TypedRegionJob {
        nodes: parse_typed_nodes(nodes)?,
        roots,
        seeds: parse_typed_seeds(seeds)?,
        equations: 1,
        depth: root_depth,
        admitted_rulesets: Vec::new(),
        saturation: sat,
    };
    let parsed_opts = parse_milp_options(oracle_options)?;
    let cache = build_verdict_cache(verdict_writable_dir, verdict_fallback_dirs);
    let chunk_spec = ChunkSpec {
        corrects,
        scalar: decay_keys == 1,
        values_read,
        apart: apart as i64,
        across,
        before,
        erased,
        tokens: tokens as i64,
        keys: keys as i64,
        values: values as i64,
        readout_stride: readout_stride as i64,
    };
    let price_spec = ChunkPriceSpec {
        tokens,
        keys,
        values,
        decay_keys,
        apart,
        across,
        readout_stride,
        target: (*handle.priced).clone(),
        schedule: parse_schedule(schedule)?,
        precision_names,
        asks_default,
        dot_arith: dot_arith.map(|(tf32, lhs_bits, rhs_bits, operations)| DotArithmeticSpec {
            tf32,
            lhs_bits,
            rhs_bits,
            operations,
        }),
        dot_tpu_preset,
    };
    let ChunkProposal {
        extraction: NativeChunkDeriveResult { report, dag, critical_work, verdict_telemetry },
        total_cost, certified_global, replay_verdict,
    } = py
        .allow_threads(move || {
            let oracle_cfg = NativeOracleConfig {
                oracle: active_milp_oracle(),
                options: &parsed_opts,
                cache: cache.as_ref().map(|c| c as &(dyn VerdictCache + Sync)),
            };
            native_derive_scan_chunk_with_replay(
                chunk_spec,
                &price_spec,
                &job,
                checked,
                exact_step_budget,
                oracle_cfg,
            )
        })
        .map_err(alg_err)?;
    let d = PyDict::new(py);
    d.set_item("report", report_to_py(py, &report)?)?;
    d.set_item("dag", checked_dag_to_py(py, &dag)?)?;
    d.set_item("total_cost", cost_to_py(py, &total_cost)?)?;
    d.set_item("certified_global", certified_global)?;
    d.set_item("replay_verdict", replay_outcome_to_py(py, &replay_verdict)?)?;
    d.set_item(
        "critical_work",
        PyWork {
            inner: critical_work,
        },
    )?;
    d.set_item(
        "verdict_telemetry",
        verdict_telemetry_to_py(py, verdict_telemetry)?,
    )?;
    Ok(d)
}

fn milp_option_value_to_py(py: Python<'_>, val: &MilpOptionValue) -> PyResult<PyObject> {
    Ok(match val {
        MilpOptionValue::Bool(b) => b.into_pyobject(py)?.to_owned().into_any().unbind(),
        MilpOptionValue::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
        MilpOptionValue::Float(f) => f.into_pyobject(py)?.into_any().unbind(),
        MilpOptionValue::Str(s) => s.into_pyobject(py)?.into_any().unbind(),
    })
}

/// Returns the deterministic identity tuple of the active in-process MILP oracle
/// `(solver_name, (major, minor, patch), options, defaults, feasible_slack, checker_version)`,
/// or `None` when no in-process MILP oracle is linked.
#[pyfunction]
#[pyo3(signature = (oracle_options=None))]
fn native_algebra_oracle_identity<'py>(
    py: Python<'py>,
    oracle_options: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    let Some(oracle) = active_milp_oracle() else {
        return Ok(py.None());
    };
    let parsed_opts = parse_milp_options(oracle_options)?;
    let ident = oracle
        .identity(&parsed_opts)
        .map_err(|err| val_err(err.to_string()))?;
    let version = (ident.major, ident.minor, ident.patch);
    let mut py_opts: Vec<(String, PyObject)> = Vec::with_capacity(ident.options.len());
    for (k, v) in &ident.options {
        py_opts.push((k.clone(), milp_option_value_to_py(py, v)?));
    }
    let mut py_defs: Vec<(String, PyObject)> = Vec::with_capacity(ident.defaults.len());
    for (k, v) in &ident.defaults {
        py_defs.push((k.clone(), milp_option_value_to_py(py, v)?));
    }
    let opts_tup = PyTuple::new(py, py_opts)?;
    let defs_tup = PyTuple::new(py, py_defs)?;
    let out = (
        ident.solver_name,
        version,
        opts_tup,
        defs_tup,
        ident.feasible_slack,
        ident.checker_version,
    );
    Ok(out.into_pyobject(py)?.into_any().unbind())
}

pub fn register_native_algebra(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCompiledRuleset>()?;
    m.add_class::<PyRimeNativeSession>()?;
    m.add_function(wrap_pyfunction!(algebra_schema_ids, m)?)?;
    m.add_function(wrap_pyfunction!(native_algebra_oracle_identity, m)?)?;
    m.add_function(wrap_pyfunction!(native_algebra_saturate_and_extract, m)?)?;
    m.add_function(wrap_pyfunction!(
        native_algebra_saturate_and_extract_multi,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(native_algebra_price_traced_region, m)?)?;
    m.add_function(wrap_pyfunction!(native_algebra_check_equivalences, m)?)?;
    m.add_function(wrap_pyfunction!(native_algebra_derive_scan_token, m)?)?;
    m.add_function(wrap_pyfunction!(native_algebra_derive_scan_chunk, m)?)?;
    Ok(())
}
