//! PyO3 `abi3-py312` bindings for `rime-algebra` metadata, pricing helpers, lag analysis,
//! SMT-LIB2 auditing, and the `RIMEDER1` binary derivation store.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList};

use rime_algebra::ast::{Action, Expr, Fact, RuleFamilySpec, RuleSpec, RulesetSpec};
use rime_algebra::engine::{AlgebraError, SaturationReport};
use rime_algebra::extract::ExactCost;
use rime_algebra::lag::{self, LagGraph, LagLiteralInfo, LagNode};
use rime_algebra::pricing::{
    FusedEquationSpec, LeafPriceInfo, ParamPriceInfo, PriceSchedule, ProductDims, ProductParamInfo,
    RegionPriceSpec, RootContractSpec, ShapedParamKind, contraction_fact, dtype_limits,
    plan_contraction_sums, price_fused_equations, product_work, reduction_fact,
};
use rime_algebra::rules;
use rime_algebra::scan_rules::{self, ChunkSpec};
use rime_algebra::schema::Sort;
use rime_algebra::smt_cert;
use rime_algebra::store::{self, StoreError};
use rime_canon::framing::from_hex;
use rime_facts::op_work::{DotArithmeticSpec, FormsTable};

use crate::facts_py::{PyWork, extract_target};
use crate::errors::val_err;

pyo3::create_exception!(_rime, GreedyDearerError, PyValueError);
pyo3::create_exception!(_rime, StoreTornError, PyValueError);

fn store_err(err: StoreError) -> PyErr {
    match err {
        StoreError::Torn(msg) => StoreTornError::new_err(msg),
        StoreError::UnsupportedVersion { .. } | StoreError::PayloadLengthMismatch { .. } => {
            StoreTornError::new_err(err.to_string())
        }
        StoreError::Io(msg) => PyOSError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn alg_err(err: AlgebraError) -> PyErr {
    match err {
        AlgebraError::GreedyDearerThanExact { .. } => GreedyDearerError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_key32(hex: &str) -> PyResult<[u8; 32]> {
    from_hex(hex).ok_or_else(|| val_err(format!("expected 64-char hex key digest, got {hex:?}")))
}

// ---------------------------------------------------------------------------
// AST -> Python serialization (single source of truth for SymPy/Check-1 tests)
// ---------------------------------------------------------------------------

fn expr_to_py<'py>(py: Python<'py>, expr: &Expr) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match expr {
        Expr::Var(name) => {
            d.set_item("kind", "var")?;
            d.set_item("name", name)?;
        }
        Expr::Int(v) => {
            d.set_item("kind", "int")?;
            d.set_item("value", *v)?;
        }
        Expr::Float(v) => {
            d.set_item("kind", "float")?;
            d.set_item("value", *v)?;
        }
        Expr::Str(s) => {
            d.set_item("kind", "str")?;
            d.set_item("value", s)?;
        }
        Expr::Call { op, args } => {
            d.set_item("kind", "call")?;
            d.set_item("op", op)?;
            let py_args = PyList::empty(py);
            for arg in args {
                py_args.append(expr_to_py(py, arg)?)?;
            }
            d.set_item("args", py_args)?;
        }
    }
    Ok(d)
}

fn fact_to_py<'py>(py: Python<'py>, fact: &Fact) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match fact {
        Fact::Eq(lhs, rhs) => {
            d.set_item("kind", "eq")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
        }
        Fact::Expr(e) => {
            d.set_item("kind", "expr")?;
            d.set_item("expr", expr_to_py(py, e)?)?;
        }
    }
    Ok(d)
}

fn action_to_py<'py>(py: Python<'py>, action: &Action) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match action {
        Action::Union(lhs, rhs) => {
            d.set_item("kind", "union")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
        }
        Action::Set { func, args, rhs } => {
            d.set_item("kind", "set")?;
            d.set_item("func", func)?;
            let py_args = PyList::empty(py);
            for arg in args {
                py_args.append(expr_to_py(py, arg)?)?;
            }
            d.set_item("args", py_args)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
        }
        Action::Expr(e) => {
            d.set_item("kind", "expr")?;
            d.set_item("expr", expr_to_py(py, e)?)?;
        }
    }
    Ok(d)
}

fn rule_to_py<'py>(py: Python<'py>, rule: &RuleSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match rule {
        RuleSpec::Rewrite { lhs, rhs, when } => {
            d.set_item("kind", "rewrite")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
            let py_when = PyList::empty(py);
            for f in when {
                py_when.append(fact_to_py(py, f)?)?;
            }
            d.set_item("when", py_when)?;
        }
        RuleSpec::BiRewrite { lhs, rhs, when } => {
            d.set_item("kind", "birewrite")?;
            d.set_item("lhs", expr_to_py(py, lhs)?)?;
            d.set_item("rhs", expr_to_py(py, rhs)?)?;
            let py_when = PyList::empty(py);
            for f in when {
                py_when.append(fact_to_py(py, f)?)?;
            }
            d.set_item("when", py_when)?;
        }
        RuleSpec::Rule { facts, actions } => {
            d.set_item("kind", "rule")?;
            let py_facts = PyList::empty(py);
            for f in facts {
                py_facts.append(fact_to_py(py, f)?)?;
            }
            let py_actions = PyList::empty(py);
            for a in actions {
                py_actions.append(action_to_py(py, a)?)?;
            }
            d.set_item("facts", py_facts)?;
            d.set_item("actions", py_actions)?;
        }
    }
    Ok(d)
}

fn family_to_py<'py>(py: Python<'py>, fam: &RuleFamilySpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", fam.name)?;
    let py_rules = PyList::empty(py);
    for rule in &fam.rules {
        py_rules.append(rule_to_py(py, rule)?)?;
    }
    d.set_item("rules", py_rules)?;
    Ok(d)
}

fn ruleset_to_py<'py>(py: Python<'py>, rs: &RulesetSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", rs.name)?;
    d.set_item("egglog_id", rs.egglog_id)?;
    d.set_item("rounding", rs.rounding.as_str())?;
    d.set_item("dev", rs.dev)?;
    d.set_item("aid", rs.aid)?;
    d.set_item("max_lhs_depth", rs.max_lhs_depth())?;
    d.set_item("root_primitives", rs.root_primitives())?;
    let py_fams = PyList::empty(py);
    for fam in &rs.families {
        py_fams.append(family_to_py(py, fam)?)?;
    }
    d.set_item("families", py_fams)?;
    Ok(d)
}

fn py_to_expr(
    obj: &Bound<'_, PyAny>,
    declared_sorts: &mut BTreeMap<String, Sort>,
) -> PyResult<Expr> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("expr AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "var" => {
            let name: String = d
                .get_item("name")?
                .ok_or_else(|| val_err("var expr missing 'name'"))?
                .extract()?;
            if let Some(sort_obj) = d.get_item("sort")?
                && !sort_obj.is_none()
            {
                let sort_name: String = sort_obj.extract()?;
                let sort = Sort::from_name(&sort_name).ok_or_else(|| {
                    val_err(format!("unknown declared sort {sort_name:?} on variable {name:?}"))
                })?;
                if let Some(&prev) = declared_sorts.get(&name)
                    && prev != sort
                {
                    return Err(val_err(format!(
                        "variable {name:?} declared with conflicting sorts {prev:?} and {sort:?}"
                    )));
                }
                declared_sorts.insert(name.clone(), sort);
            }
            Ok(Expr::Var(name))
        }
        "int" => Ok(Expr::Int(
            d.get_item("value")?
                .ok_or_else(|| val_err("int expr missing 'value'"))?
                .extract()?,
        )),
        "float" => Ok(Expr::Float(
            d.get_item("value")?
                .ok_or_else(|| val_err("float expr missing 'value'"))?
                .extract()?,
        )),
        "str" => Ok(Expr::Str(
            d.get_item("value")?
                .ok_or_else(|| val_err("str expr missing 'value'"))?
                .extract()?,
        )),
        "call" => {
            let op: String = d
                .get_item("op")?
                .ok_or_else(|| val_err("call expr missing 'op'"))?
                .extract()?;
            let py_args = d
                .get_item("args")?
                .ok_or_else(|| val_err("call expr missing 'args'"))?;
            let list = py_args.downcast::<PyList>()?;
            let mut args = Vec::with_capacity(list.len());
            for item in list.iter() {
                args.push(py_to_expr(&item, declared_sorts)?);
            }
            Ok(Expr::Call { op, args })
        }
        other => Err(val_err(format!("unknown expr AST kind {other:?}"))),
    }
}

fn py_to_fact(
    obj: &Bound<'_, PyAny>,
    declared_sorts: &mut BTreeMap<String, Sort>,
) -> PyResult<Fact> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("fact AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "eq" => Ok(Fact::Eq(
            py_to_expr(
                &d.get_item("lhs")?.ok_or_else(|| val_err("eq fact missing 'lhs'"))?,
                declared_sorts,
            )?,
            py_to_expr(
                &d.get_item("rhs")?.ok_or_else(|| val_err("eq fact missing 'rhs'"))?,
                declared_sorts,
            )?,
        )),
        "expr" => Ok(Fact::Expr(py_to_expr(
            &d.get_item("expr")?.ok_or_else(|| val_err("expr fact missing 'expr'"))?,
            declared_sorts,
        )?)),
        other => Err(val_err(format!("unknown fact AST kind {other:?}"))),
    }
}

fn py_to_action(
    obj: &Bound<'_, PyAny>,
    declared_sorts: &mut BTreeMap<String, Sort>,
) -> PyResult<Action> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("action AST dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "union" => Ok(Action::Union(
            py_to_expr(
                &d.get_item("lhs")?
                    .ok_or_else(|| val_err("union action missing 'lhs'"))?,
                declared_sorts,
            )?,
            py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("union action missing 'rhs'"))?,
                declared_sorts,
            )?,
        )),
        "set" => {
            let func: String = d
                .get_item("func")?
                .ok_or_else(|| val_err("set action missing 'func'"))?
                .extract()?;
            let py_args = d
                .get_item("args")?
                .ok_or_else(|| val_err("set action missing 'args'"))?;
            let list = py_args.downcast::<PyList>()?;
            let mut args = Vec::with_capacity(list.len());
            for item in list.iter() {
                args.push(py_to_expr(&item, declared_sorts)?);
            }
            let rhs = py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("set action missing 'rhs'"))?,
                declared_sorts,
            )?;
            Ok(Action::Set { func, args, rhs })
        }
        "expr" => Ok(Action::Expr(py_to_expr(
            &d.get_item("expr")?
                .ok_or_else(|| val_err("expr action missing 'expr'"))?,
            declared_sorts,
        )?)),
        other => Err(val_err(format!("unknown action AST kind {other:?}"))),
    }
}

fn py_to_rule(obj: &Bound<'_, PyAny>) -> PyResult<(RuleSpec, BTreeMap<String, Sort>)> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("kind")?
        .ok_or_else(|| val_err("rule AST dict missing 'kind'"))?
        .extract()?;
    let mut declared_sorts = BTreeMap::new();
    let spec = match kind.as_str() {
        "rewrite" | "birewrite" => {
            let lhs = py_to_expr(
                &d.get_item("lhs")?
                    .ok_or_else(|| val_err("rewrite missing 'lhs'"))?,
                &mut declared_sorts,
            )?;
            let rhs = py_to_expr(
                &d.get_item("rhs")?
                    .ok_or_else(|| val_err("rewrite missing 'rhs'"))?,
                &mut declared_sorts,
            )?;
            let mut when = Vec::new();
            if let Some(w_obj) = d.get_item("when")?
                && !w_obj.is_none()
            {
                for item in w_obj.downcast::<PyList>()?.iter() {
                    when.push(py_to_fact(&item, &mut declared_sorts)?);
                }
            }
            if kind == "rewrite" {
                RuleSpec::Rewrite { lhs, rhs, when }
            } else {
                RuleSpec::BiRewrite { lhs, rhs, when }
            }
        }
        "rule" => {
            let mut facts = Vec::new();
            if let Some(f_obj) = d.get_item("facts")?
                && !f_obj.is_none()
            {
                for item in f_obj.downcast::<PyList>()?.iter() {
                    facts.push(py_to_fact(&item, &mut declared_sorts)?);
                }
            }
            let mut actions = Vec::new();
            if let Some(a_obj) = d.get_item("actions")?
                && !a_obj.is_none()
            {
                for item in a_obj.downcast::<PyList>()?.iter() {
                    actions.push(py_to_action(&item, &mut declared_sorts)?);
                }
            }
            RuleSpec::Rule { facts, actions }
        }
        other => return Err(val_err(format!("unknown rule AST kind {other:?}"))),
    };
    Ok((spec, declared_sorts))
}

#[pyfunction]
fn algebra_rulesets_ast<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    let mut all = rules::sourced_rulesets();
    let (carrying, carried) = rules::carry_rulesets();
    all.push(carrying);
    all.push(carried);
    let out = PyList::empty(py);
    for rs in &all {
        out.append(ruleset_to_py(py, rs)?)?;
    }
    Ok(out)
}

#[pyfunction]
fn algebra_facts_ruleset_ast<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    ruleset_to_py(py, &rules::facts_ruleset())
}

#[pyfunction]
#[pyo3(signature = (
    coupled=false,
    corrects=false,
    scalar=false,
    values_read=false,
    apart=0,
    across=false,
    before=false,
    erased=false,
    tokens=64,
    keys=64,
    values=64,
    readout_stride=1,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_scan_rulesets_ast<'py>(
    py: Python<'py>,
    coupled: bool,
    corrects: bool,
    scalar: bool,
    values_read: bool,
    apart: i64,
    across: bool,
    before: bool,
    erased: bool,
    tokens: i64,
    keys: i64,
    values: i64,
    readout_stride: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let token_rs = scan_rules::token_affine_ruleset(coupled);
    let spec = ChunkSpec {
        corrects,
        scalar,
        values_read,
        apart,
        across,
        before,
        erased,
        tokens,
        keys,
        values,
        readout_stride,
    };
    let (chunk_id, chunk_shapes) = scan_rules::chunk_rulesets(spec).map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("token_affine", ruleset_to_py(py, &token_rs)?)?;
    d.set_item("chunk_identities", ruleset_to_py(py, &chunk_id)?)?;
    d.set_item("chunk_shapes", ruleset_to_py(py, &chunk_shapes)?)?;
    Ok(d)
}

fn audit_report_to_py<'py>(
    py: Python<'py>,
    report: smt_cert::SmtAuditReport,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("rulesets_audited", report.rulesets_audited)?;
    let obs = PyList::empty(py);
    for ob in report.obligations {
        let d = PyDict::new(py);
        d.set_item("ruleset", ob.ruleset)?;
        d.set_item("family", ob.family)?;
        d.set_item("rule_index", ob.rule_index)?;
        d.set_item("action_index", ob.action_index)?;
        d.set_item("lhs_smt", ob.lhs_smt)?;
        d.set_item("rhs_smt", ob.rhs_smt)?;
        d.set_item("discharged_facts", ob.discharged_facts)?;
        d.set_item("smtlib2", ob.smtlib2)?;
        obs.append(d)?;
    }
    out.set_item("obligations", obs)?;
    let non_smt = PyList::empty(py);
    for entry in report.classified_non_smt {
        let d = PyDict::new(py);
        d.set_item("ruleset", entry.ruleset)?;
        d.set_item("family", entry.family)?;
        d.set_item("rule_index", entry.rule_index)?;
        d.set_item("action_index", entry.action_index)?;
        d.set_item("reason", entry.reason.as_str())?;
        d.set_item("detail", entry.detail)?;
        non_smt.append(d)?;
    }
    out.set_item("classified_non_smt", non_smt)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (exact_only=false))]
fn algebra_smt_obligations<'py>(py: Python<'py>, exact_only: bool) -> PyResult<Bound<'py, PyList>> {
    let sets = smt_cert::all_compiler_rulesets().map_err(val_err)?;
    let obligations = if exact_only {
        smt_cert::exact_rule_obligations(&sets)
    } else {
        smt_cert::all_algebraic_obligations(&sets)
    };
    let out = PyList::empty(py);
    for ob in obligations {
        let d = PyDict::new(py);
        d.set_item("ruleset", ob.ruleset)?;
        d.set_item("family", ob.family)?;
        d.set_item("rule_index", ob.rule_index)?;
        d.set_item("action_index", ob.action_index)?;
        d.set_item("lhs_smt", ob.lhs_smt)?;
        d.set_item("rhs_smt", ob.rhs_smt)?;
        d.set_item("discharged_facts", ob.discharged_facts)?;
        d.set_item("smtlib2", ob.smtlib2)?;
        out.append(d)?;
    }
    Ok(out)
}

#[pyfunction]
fn algebra_smt_audit<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let report = smt_cert::audit_all_compiler_rulesets().map_err(val_err)?;
    audit_report_to_py(py, report)
}

#[pyfunction]
fn algebra_smt_audit_runtime<'py>(
    py: Python<'py>,
    name: &str,
    families: &Bound<'py, PyList>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut parsed_families: Vec<(String, Vec<RuleSpec>)> = Vec::with_capacity(families.len());
    for item in families.iter() {
        let d = item.downcast::<PyDict>()?;
        let fam_name: String = d
            .get_item("name")?
            .ok_or_else(|| val_err("runtime family missing 'name'"))?
            .extract()?;
        let py_rules = d
            .get_item("rules")?
            .ok_or_else(|| val_err("runtime family missing 'rules'"))?;
        let list = py_rules.downcast::<PyList>()?;
        let mut parsed_rules = Vec::with_capacity(list.len());
        for r in list.iter() {
            let (spec, _) = py_to_rule(&r)?;
            parsed_rules.push(spec);
        }
        parsed_families.push((fam_name, parsed_rules));
    }
    let report = smt_cert::check_runtime_ruleset(name, &parsed_families);
    audit_report_to_py(py, report)
}

// ---------------------------------------------------------------------------
// Native saturation + pricing + DAG extraction + parallel rayon batch
// ---------------------------------------------------------------------------

pub(crate) fn parse_schedule(name: &str) -> PyResult<PriceSchedule> {
    match name {
        "fused" => Ok(PriceSchedule::Fused),
        "walk" => Ok(PriceSchedule::Walk),
        "carry" => Ok(PriceSchedule::Carry),
        other => Err(val_err(format!("unknown algebra price schedule {other:?}"))),
    }
}

pub(crate) fn parse_leaves(obj: &Bound<'_, PyDict>) -> PyResult<BTreeMap<i64, LeafPriceInfo>> {
    let mut out = BTreeMap::new();
    for (k, v) in obj.iter() {
        let idx: i64 = k.extract()?;
        let entry = v.downcast::<PyDict>()?;
        let shape: Vec<usize> = entry
            .get_item("shape")?
            .ok_or_else(|| val_err("leaf entry missing 'shape'"))?
            .extract()?;
        let dtype: String = entry
            .get_item("dtype")?
            .ok_or_else(|| val_err("leaf entry missing 'dtype'"))?
            .extract()?;
        let itemsize_override: Option<u8> = match entry.get_item("itemsize")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let outside_work = match entry.get_item("outside_work")? {
            Some(w) if !w.is_none() => Some(w.extract::<PyRef<'_, PyWork>>()?.inner.clone()),
            _ => None,
        };
        out.insert(
            idx,
            LeafPriceInfo {
                shape,
                dtype,
                itemsize_override,
                outside_work,
            },
        );
    }
    Ok(out)
}

fn parse_product_param(pd: &Bound<'_, PyDict>) -> PyResult<ProductParamInfo> {
    let dot_arith = match pd.get_item("dot_arith")? {
        Some(a) if !a.is_none() => {
            let (tf32, lhs_bits, rhs_bits, operations): (bool, u8, u8, u32) = a.extract()?;
            Some(DotArithmeticSpec {
                tf32,
                lhs_bits,
                rhs_bits,
                operations,
            })
        }
        _ => None,
    };
    Ok(ProductParamInfo {
        lhs_contracted: pd
            .get_item("lhs_contracted")?
            .ok_or_else(|| val_err("product missing 'lhs_contracted'"))?
            .extract()?,
        rhs_contracted: pd
            .get_item("rhs_contracted")?
            .ok_or_else(|| val_err("product missing 'rhs_contracted'"))?
            .extract()?,
        lhs_batch: pd
            .get_item("lhs_batch")?
            .ok_or_else(|| val_err("product missing 'lhs_batch'"))?
            .extract()?,
        rhs_batch: pd
            .get_item("rhs_batch")?
            .ok_or_else(|| val_err("product missing 'rhs_batch'"))?
            .extract()?,
        lhs_dtype: pd
            .get_item("lhs_dtype")?
            .ok_or_else(|| val_err("product missing 'lhs_dtype'"))?
            .extract()?,
        rhs_dtype: pd
            .get_item("rhs_dtype")?
            .ok_or_else(|| val_err("product missing 'rhs_dtype'"))?
            .extract()?,
        made_dtype: pd
            .get_item("made_dtype")?
            .ok_or_else(|| val_err("product missing 'made_dtype'"))?
            .extract()?,
        dot_arith,
        dot_tpu_preset: match pd.get_item("dot_tpu_preset")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        },
        precision_names: match pd.get_item("precision_names")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        },
        asks_default: match pd.get_item("asks_default")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => true,
        },
    })
}

pub(crate) fn parse_params(obj: &Bound<'_, PyList>) -> PyResult<Vec<ParamPriceInfo>> {
    let mut out = Vec::with_capacity(obj.len());
    for item in obj.iter() {
        let d = item.downcast::<PyDict>()?;
        let prim_name: String = d
            .get_item("prim_name")?
            .ok_or_else(|| val_err("param entry missing 'prim_name'"))?
            .extract()?;
        let (registered_op, op_checked) = match d.get_item("prim_kind")? {
            Some(kind_obj) => {
                if kind_obj.is_none() {
                    (None, true)
                } else {
                    let kind: String = kind_obj.extract()?;
                    let sym: Option<String> = match d.get_item("prim_symbol")? {
                        Some(v) if !v.is_none() => Some(v.extract()?),
                        _ => None,
                    };
                    (sym.map(|s| (kind, s)), true)
                }
            }
            None => (None, false),
        };
        let reduce_axes: Vec<usize> = match d.get_item("reduce_axes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let convert_new_dtype: Option<String> = match d.get_item("convert_new_dtype")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let reduce_precision_bits: Option<(u32, u32)> = match d.get_item("reduce_precision_bits")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let int_pow_exponent: Option<i64> = match d.get_item("int_pow_exponent")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let product = match d.get_item("product")? {
            Some(p) if !p.is_none() => Some(parse_product_param(p.downcast::<PyDict>()?)?),
            _ => None,
        };
        let shaped_kind = match d.get_item("shaped_kind")? {
            Some(v) if !v.is_none() => {
                let s: String = v.extract()?;
                match s.as_str() {
                    "broadcast_in_dim" => ShapedParamKind::BroadcastInDim,
                    "transpose" => ShapedParamKind::Transpose,
                    "reshape" => ShapedParamKind::Reshape,
                    "squeeze" => ShapedParamKind::Squeeze,
                    _ => ShapedParamKind::Other,
                }
            }
            _ => ShapedParamKind::Other,
        };
        let shaped_dims: Vec<usize> = match d.get_item("shaped_dims")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let shaped_axes: Vec<usize> = match d.get_item("shaped_axes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        out.push(ParamPriceInfo {
            prim_name,
            registered_op,
            op_checked,
            reduce_axes,
            convert_new_dtype,
            reduce_precision_bits,
            int_pow_exponent,
            product,
            shaped_kind,
            shaped_dims,
            shaped_axes,
        });
    }
    Ok(out)
}

pub(crate) fn report_to_py<'py>(py: Python<'py>, rep: &SaturationReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("equations", rep.equations)?;
    d.set_item("admitted", rep.admitted.clone())?;
    let fired = PyDict::new(py);
    for (k, v) in &rep.fired {
        fired.set_item(k, *v)?;
    }
    d.set_item("fired", fired)?;
    d.set_item("node_limit", rep.node_limit)?;
    d.set_item("iter_limit", rep.iter_limit)?;
    d.set_item("iterations", rep.iterations)?;
    d.set_item("nodes", rep.nodes)?;
    d.set_item("limited", rep.limited)?;
    Ok(d)
}

pub(crate) fn cost_to_py<'py>(py: Python<'py>, cost: &ExactCost) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for lvl in &cost.levels {
        let d = PyDict::new(py);
        let summed: Vec<f64> = lvl.summed.iter().map(|s| s.finish()).collect();
        d.set_item("summed", summed)?;
        d.set_item("peak", lvl.peak)?;
        d.set_item("added", lvl.added.finish())?;
        d.set_item("valued", lvl.valued())?;
        out.append(d)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (equations, leaf_bytes, target, *, min_kernels=1.0, forms_kind=None))]
fn facts_price_fused_equations<'py>(
    py: Python<'py>,
    equations: &Bound<'_, PyAny>,
    leaf_bytes: Vec<f64>,
    target: &Bound<'_, PyAny>,
    min_kernels: f64,
    forms_kind: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let handle = extract_target(target)?;
    let mut parsed_eqs = Vec::new();
    for item in equations.try_iter()? {
        let item = item?;
        let d = item.downcast::<PyDict>()?;
        let prim_name: String = d
            .get_item("prim_name")?
            .ok_or_else(|| val_err("fused equation missing 'prim_name'"))?
            .extract()?;
        let in_ids: Vec<i64> = d
            .get_item("in_ids")?
            .ok_or_else(|| val_err("fused equation missing 'in_ids'"))?
            .extract()?;
        let out_ids: Vec<i64> = d
            .get_item("out_ids")?
            .ok_or_else(|| val_err("fused equation missing 'out_ids'"))?
            .extract()?;
        let in_shapes: Vec<Vec<usize>> = match d.get_item("in_shapes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let in_dtypes: Vec<String> = match d.get_item("in_dtypes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let out_shapes: Vec<Vec<usize>> = match d.get_item("out_shapes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let out_dtypes: Vec<String> = match d.get_item("out_dtypes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let is_language: bool = match d.get_item("is_language")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => true,
        };
        let is_entrywise: bool = match d.get_item("is_entrywise")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => false,
        };
        let live_outs: Option<Vec<bool>> = match d.get_item("live_outs")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let out_itemsizes: Vec<Option<u8>> = match d.get_item("out_itemsizes")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let reduce_axes: Option<Vec<usize>> = match d.get_item("reduce_axes")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let param_key: Option<String> = match d.get_item("param_key")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let fp32_override: Option<bool> = match d.get_item("fp32_override")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let reduce_precision_bits: Option<(u32, u32)> =
            match d.get_item("reduce_precision_bits")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
        let int_pow_exponent: Option<i64> = match d.get_item("int_pow_exponent")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let convert_new_dtype: Option<String> = match d.get_item("convert_new_dtype")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let product = match d.get_item("product")? {
            Some(p) if !p.is_none() => Some(parse_product_param(p.downcast::<PyDict>()?)?),
            _ => None,
        };
        parsed_eqs.push(FusedEquationSpec {
            prim_name,
            in_ids,
            out_ids,
            in_shapes,
            in_dtypes,
            out_shapes,
            out_dtypes,
            is_language,
            is_entrywise,
            live_outs,
            out_itemsizes,
            reduce_axes,
            param_key,
            fp32_override,
            reduce_precision_bits,
            int_pow_exponent,
            convert_new_dtype,
            product,
        });
    }
    let (work, seconds, extra) = price_fused_equations(
        &parsed_eqs,
        &leaf_bytes,
        &handle.priced,
        min_kernels,
        FormsTable::from_name(forms_kind),
    )
    .map_err(val_err)?;
    let out = PyDict::new(py);
    out.set_item("work", PyWork { inner: work })?;
    out.set_item("seconds", seconds)?;
    out.set_item("extra", extra)?;
    Ok(out)
}

#[pyfunction]
fn algebra_dtype_limits(dtype_name: &str) -> Option<(i64, i32)> {
    dtype_limits(dtype_name)
}

#[pyfunction]
fn algebra_reduction_fact(
    prim_name: &str,
    out_dtype: Option<&str>,
    operand_dtype: Option<&str>,
    is_bool_cast: bool,
    length: u64,
) -> (u32, bool) {
    reduction_fact(prim_name, out_dtype, operand_dtype, is_bool_cast, length)
}

#[pyfunction]
fn algebra_contraction_fact(length: u64) -> (u32, bool) {
    contraction_fact(length)
}

#[pyfunction]
fn algebra_plan_contraction_sums<'py>(
    py: Python<'py>,
    lhs_contracted: Vec<usize>,
    rhs_contracted: Vec<usize>,
    lhs_batch: Vec<usize>,
    rhs_batch: Vec<usize>,
    left: Vec<usize>,
    right: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = plan_contraction_sums(
        &lhs_contracted,
        &rhs_contracted,
        &lhs_batch,
        &rhs_batch,
        &left,
        &right,
    )
    .map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("extent", plan.extent)?;
    d.set_item("axes", plan.axes)?;
    d.set_item("spreads", (plan.spreads.0, plan.spreads.1))?;
    match plan.laid {
        Some((p0, p1)) => d.set_item("laid", (p0, p1))?,
        None => d.set_item("laid", py.None())?,
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    rows,
    depth,
    columns,
    count,
    dtype,
    precision_names,
    asks_default,
    dot_arith,
    target,
    dot_tpu_preset=None,
))]
#[allow(clippy::too_many_arguments)]
fn algebra_product_work(
    rows: usize,
    depth: usize,
    columns: usize,
    count: usize,
    dtype: &str,
    precision_names: Vec<String>,
    asks_default: bool,
    dot_arith: Option<(bool, u8, u8, u32)>,
    target: &Bound<'_, PyAny>,
    dot_tpu_preset: Option<&str>,
) -> PyResult<PyWork> {
    let handle = extract_target(target)?;
    let prec_refs: Vec<&str> = precision_names.iter().map(String::as_str).collect();
    let arith = dot_arith.map(|(tf32, lhs_bits, rhs_bits, operations)| DotArithmeticSpec {
        tf32,
        lhs_bits,
        rhs_bits,
        operations,
    });
    let inner = product_work(
        ProductDims {
            rows,
            depth,
            columns,
            count,
        },
        dtype,
        &prec_refs,
        asks_default,
        arith,
        dot_tpu_preset,
        handle.priced.spec(),
    )
    .map_err(val_err)?;
    Ok(PyWork { inner })
}

pub(crate) fn build_base_price_spec(
    target: &Bound<'_, PyAny>,
    leaves: &Bound<'_, PyDict>,
    params: &Bound<'_, PyList>,
    literals: Option<Vec<(Vec<usize>, String)>>,
    expected_roots: Option<Vec<RootContractSpec>>,
) -> PyResult<RegionPriceSpec> {
    let handle = extract_target(target)?;
    Ok(RegionPriceSpec {
        target: (*handle.priced).clone(),
        schedule: PriceSchedule::Fused,
        stable: false,
        forbid_derivation_markers: false,
        forms_table: FormsTable::from_name(None),
        leaves: parse_leaves(leaves)?,
        params: parse_params(params)?,
        literals,
        expected_roots,
        states: Vec::new(),
        allowed_state_sides: None,
        rescaled_ops: Vec::new(),
    })
}

pub(crate) fn apply_price_mode(
    spec: &mut RegionPriceSpec,
    schedule: &str,
    stable: bool,
    forbid_derivation_markers: bool,
    forms_kind: Option<&str>,
) -> PyResult<()> {
    spec.schedule = parse_schedule(schedule)?;
    spec.stable = stable;
    spec.forbid_derivation_markers = forbid_derivation_markers;
    spec.forms_table = FormsTable::from_name(forms_kind);
    Ok(())
}

// ---------------------------------------------------------------------------
// RIMEDER1 binary derivation store
// ---------------------------------------------------------------------------

#[pyfunction]
fn algebra_store_encode<'py>(
    py: Python<'py>,
    key_hex: &str,
    payload: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let key = parse_key32(key_hex)?;
    Ok(PyBytes::new(py, &store::encode_entry(&key, payload)))
}

#[pyfunction]
fn algebra_store_decode<'py>(
    py: Python<'py>,
    key_hex: &str,
    raw: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let key = parse_key32(key_hex)?;
    let decoded = store::decode_entry(&key, raw).map_err(store_err)?;
    Ok(PyBytes::new(py, decoded))
}

#[pyfunction]
fn algebra_store_write_file(
    py: Python<'_>,
    path: &str,
    key_hex: &str,
    payload: &[u8],
) -> PyResult<()> {
    let key = parse_key32(key_hex)?;
    let path_buf = PathBuf::from(path);
    let owned_payload = payload.to_vec();
    py.allow_threads(move || store::write_framed_file(&path_buf, &key, &owned_payload))
        .map_err(store_err)
}

#[pyfunction]
fn algebra_store_read_file<'py>(
    py: Python<'py>,
    path: &str,
    key_hex: &str,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let key = parse_key32(key_hex)?;
    let path_buf = PathBuf::from(path);
    let result = py.allow_threads(move || store::read_framed_file(&path_buf, &key));
    match result {
        Ok(bytes) => Ok(Some(PyBytes::new(py, &bytes))),
        Err(StoreError::NotFound(_)) => Ok(None),
        Err(err) => Err(store_err(err)),
    }
}

#[pyfunction]
fn algebra_store_read_from_dirs<'py>(
    py: Python<'py>,
    dirs: Vec<String>,
    filename: &str,
    key_hex: &str,
) -> PyResult<Option<(String, Bound<'py, PyBytes>)>> {
    let key = parse_key32(key_hex)?;
    let dir_bufs: Vec<PathBuf> = dirs.into_iter().map(PathBuf::from).collect();
    let fname = filename.to_owned();
    let result = py.allow_threads(move || {
        let path_refs: Vec<&Path> = dir_bufs.iter().map(PathBuf::as_path).collect();
        store::read_framed_from_dirs(&path_refs, &fname, &key)
    });
    match result {
        Ok(Some((found_path, bytes))) => Ok(Some((
            found_path.to_string_lossy().into_owned(),
            PyBytes::new(py, &bytes),
        ))),
        Ok(None) => Ok(None),
        Err(err) => Err(store_err(err)),
    }
}

fn is_finite_json_number(val: &Bound<'_, PyAny>) -> bool {
    if val.is_instance_of::<PyBool>() {
        return false;
    }
    if !(val.is_instance_of::<PyInt>() || val.is_instance_of::<PyFloat>()) {
        return false;
    }
    val.extract::<f64>().is_ok_and(f64::is_finite)
}

fn verdict_entry_key(name: &str) -> ([u8; 32], bool) {
    if name.len() == 64
        && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && let Some(raw_key) = from_hex(name)
    {
        return (raw_key, true);
    }
    (store::derive_entry_key(name), false)
}

fn verify_verdict_payload_json(py: Python<'_>, payload: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(payload) else {
        return false;
    };
    let Ok(json_mod) = py.import("json") else {
        return false;
    };
    let Ok(parsed) = json_mod.call_method1("loads", (text,)) else {
        return false;
    };
    let Ok(record) = parsed.downcast::<PyDict>() else {
        return false;
    };
    let Ok(Some(format_val)) = record.get_item("format") else {
        return false;
    };
    if format_val.is_instance_of::<PyBool>()
        || !format_val.is_instance_of::<PyInt>()
        || format_val.extract::<i64>().ok() != Some(store::VERDICT_FORMAT_VERSION)
    {
        return false;
    }
    let Ok(Some(optimum_obj)) = record.get_item("optimum") else {
        return false;
    };
    if !is_finite_json_number(&optimum_obj) {
        return false;
    }
    let Ok(Some(chosen_obj)) = record.get_item("chosen") else {
        return false;
    };
    let Ok(chosen_list) = chosen_obj.downcast::<PyList>() else {
        return false;
    };
    if !chosen_list.iter().all(|elem| is_finite_json_number(&elem)) {
        return false;
    }
    match record.get_item("dual_bound") {
        Ok(Some(val)) if !val.is_none() => is_finite_json_number(&val),
        Ok(_) => true,
        Err(_) => false,
    }
}

#[pyfunction]
fn algebra_store_key_hex(name: &str) -> String {
    store::derive_entry_key_hex(name)
}

#[pyfunction]
fn algebra_store_verify_verdict_bytes(py: Python<'_>, name: &str, raw: &[u8]) -> bool {
    let (key, is_binary) = verdict_entry_key(name);
    let Ok(payload) = store::decode_bounded_entry(&key, raw, store::MAX_VERDICT_BYTES) else {
        return false;
    };
    if is_binary {
        return rime_algebra::milp::decode_verdict_payload_any_width(payload).is_some();
    }
    verify_verdict_payload_json(py, payload)
}

fn read_verdict_file_confined(path: &Path, key: &[u8; 32]) -> Result<Vec<u8>, StoreError> {
    let raw = path.as_os_str().as_encoded_bytes();
    let ends_with_sep = matches!(raw.last(), Some(b'/'))
        || (cfg!(windows) && matches!(raw.last(), Some(b'\\')));
    if !ends_with_sep
        && let (Some(parent), Some(file_name)) = (path.parent(), path.file_name())
        && parent.file_name() == Some(std::ffi::OsStr::new(rime_algebra::milp::VERDICTS_SUBDIR))
    {
        let root = match parent.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let rel = Path::new(rime_algebra::milp::VERDICTS_SUBDIR).join(file_name);
        return store::read_bounded_framed_under(root, &rel, key, store::MAX_VERDICT_BYTES);
    }
    store::read_bounded_framed_file(path, key, store::MAX_VERDICT_BYTES)
}

#[pyfunction]
fn algebra_store_verify_verdict_file(py: Python<'_>, name: &str, path: &str) -> bool {
    let (key, is_binary) = verdict_entry_key(name);
    let path_buf = PathBuf::from(path);
    if is_binary {
        return py.allow_threads(move || {
            read_verdict_file_confined(&path_buf, &key)
                .ok()
                .is_some_and(|payload| {
                    rime_algebra::milp::decode_verdict_payload_any_width(&payload).is_some()
                })
        });
    }
    let Ok(payload) = py.allow_threads(move || read_verdict_file_confined(&path_buf, &key)) else {
        return false;
    };
    verify_verdict_payload_json(py, &payload)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prim_name,
    kind=None,
    broadcast_dimensions=None,
    permutation=None,
    squeeze_dimensions=None,
    reshape_new_sizes=None,
    reshape_dimensions=None,
    reduce_axes=None,
    dot_lhs_contracted=None,
    dot_rhs_contracted=None,
    dot_lhs_batch=None,
    dot_rhs_batch=None,
    layout=None,
))]
fn algebra_axis_moves(
    prim_name: &str,
    kind: Option<&str>,
    broadcast_dimensions: Option<Vec<usize>>,
    permutation: Option<Vec<usize>>,
    squeeze_dimensions: Option<Vec<usize>>,
    reshape_new_sizes: Option<Vec<usize>>,
    reshape_dimensions: Option<Vec<usize>>,
    reduce_axes: Option<Vec<usize>>,
    dot_lhs_contracted: Option<Vec<usize>>,
    dot_rhs_contracted: Option<Vec<usize>>,
    dot_lhs_batch: Option<Vec<usize>>,
    dot_rhs_batch: Option<Vec<usize>>,
    layout: Option<Vec<usize>>,
) -> PyResult<Option<Vec<Vec<Option<usize>>>>> {
    lag::axis_moves(
        prim_name,
        kind,
        broadcast_dimensions.as_deref(),
        permutation.as_deref(),
        squeeze_dimensions.as_deref(),
        reshape_new_sizes.as_deref(),
        reshape_dimensions.as_deref(),
        reduce_axes.as_deref(),
        dot_lhs_contracted.as_deref(),
        dot_rhs_contracted.as_deref(),
        dot_lhs_batch.as_deref(),
        dot_rhs_batch.as_deref(),
        layout.as_deref(),
    )
    .map_err(val_err)
}

#[pyfunction]
fn algebra_lag_cancels(
    nodes_py: &Bound<'_, PyList>,
    literals_py: Vec<(bool, Option<f64>)>,
    param_moves: Vec<Option<Vec<Vec<Option<usize>>>>>,
    outputs: Vec<usize>,
    maxima: Vec<usize>,
    sums: Vec<usize>,
    lag_val: f64,
) -> PyResult<bool> {
    let mut nodes = Vec::with_capacity(nodes_py.len());
    for item in nodes_py.iter() {
        let d = item.downcast::<PyDict>()?;
        let op: String = d
            .get_item("op")?
            .ok_or_else(|| val_err("lag node missing 'op'"))?
            .extract()?;
        let children: Vec<usize> = d
            .get_item("children")?
            .ok_or_else(|| val_err("lag node missing 'children'"))?
            .extract()?;
        let text_arg: Option<String> = match d.get_item("text_arg")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let int_arg: Option<i64> = match d.get_item("int_arg")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let int_vec_arg: Vec<usize> = match d.get_item("int_vec_arg")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let shape: Vec<usize> = match d.get_item("shape")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let dtype: Option<String> = match d.get_item("dtype")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        nodes.push(LagNode {
            op,
            children,
            text_arg,
            int_arg,
            int_vec_arg,
            shape,
            dtype,
        });
    }
    let literals = literals_py
        .into_iter()
        .map(|(all_zero, positive_max)| LagLiteralInfo {
            all_zero,
            positive_max,
        })
        .collect();
    let graph = LagGraph {
        nodes,
        literals,
        param_moves,
        outputs,
        maxima,
        sums,
        lag: lag_val,
    };
    lag::lag_cancels(&graph).map_err(val_err)
}

pub fn register_algebra(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ALGEBRA_STORE_FORMAT_VERSION", store::STORE_FORMAT_VERSION)?;
    m.add("ALGEBRA_VERDICT_FORMAT", store::VERDICT_FORMAT_VERSION)?;
    m.add("ALGEBRA_MAX_VERDICT_BYTES", store::MAX_VERDICT_BYTES)?;

    m.add(
        "GreedyDearerError",
        m.py().get_type::<GreedyDearerError>(),
    )?;
    m.add("StoreTornError", m.py().get_type::<StoreTornError>())?;
    m.add_function(wrap_pyfunction!(algebra_rulesets_ast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_facts_ruleset_ast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_scan_rulesets_ast, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_smt_obligations, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_smt_audit, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_smt_audit_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_product_work, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_plan_contraction_sums, m)?)?;
    m.add_function(wrap_pyfunction!(facts_price_fused_equations, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_dtype_limits, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_reduction_fact, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_contraction_fact, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_key_hex, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_encode, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_decode, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_write_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_read_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_read_from_dirs, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_verify_verdict_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_store_verify_verdict_file, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_axis_moves, m)?)?;
    m.add_function(wrap_pyfunction!(algebra_lag_cancels, m)?)?;
    Ok(())
}
