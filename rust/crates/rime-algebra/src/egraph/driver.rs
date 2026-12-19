//! Complete native Rust saturation, pricing, in-process MILP/B&B extraction, and direct
//! `CheckedDag` boundary validation driver (`egraph/driver.rs`).
//!
//! Replaces all `egglog`, `egraph-serialize`, and `ExtractedTermArena` entry points with one
//! zero-s-expression `#![forbid(unsafe_code)]` pipeline:
//! `TypedRegionJob -> NativeSession -> NativeEGraph -> NativePricingFacts -> NativeExtractBundle
//!  -> B&B / MilpSession + MilpOracle -> reconstruct_native_checked_dag -> CheckedDag`.

use std::collections::BTreeMap;

use crate::egraph::NativeEGraph;
use crate::egraph::bridge::{
    NativeExtractBundle, NativePricingFacts, build_native_priced_chunk_graph,
    build_native_priced_term_graph, build_native_token_affine_graph, lookup_named_root,
    reconstruct_native_checked_dag,
};
use crate::egraph::compile::{
    CompiledRuleset, builtin_derive_rulesets, builtin_scan_static_rulesets, builtin_term_rulesets,
    cached_chunk_rulesets,
};
use crate::egraph::ematch::{MatchBuffer, saturate_ruleset};
use crate::egraph::session::{
    NativeSession, TypedArg, TypedRegionJob, resolve_builtin_term_ruleset_key,
};
use crate::engine::{AlgebraError, MilpSession, Saturation, SaturationReport};
use crate::extract::{
    ExactCost, ExactExtraction, extract_exact_dag_monotone_slice, extract_greedy_dag,
    extract_greedy_dag_with, extract_greedy_dag_with_choices, extract_multiple_with,
};
use crate::milp::{MilpOptionValue, MilpOracle, VerdictCache, VerdictTelemetry};
use crate::pricing::{
    ChunkCriticalPathEvaluator, ChunkPriceSpec, PriceSchedule, PricingFailure, RegionPriceSpec,
    RegionRawWorkEvaluator, reported_extra, sum_chosen_work,
};
use crate::scan_rules::ChunkSpec;
use crate::schema::{CtorId, FuncId};
use crate::validate::{
    CheckedDag, ExpectedRootSpec, validate_checked_chunk_dag, validate_checked_term_dag_with_spec,
    validate_checked_token_dag,
};
use rime_facts::work::Work;

/// Optional in-process MILP oracle, solver options, and BLAKE3 verdict cache.
#[derive(Clone, Copy, Default)]
pub struct NativeOracleConfig<'a> {
    pub oracle: Option<&'a (dyn MilpOracle + Sync)>,
    pub options: &'a [(String, MilpOptionValue)],
    pub cache: Option<&'a (dyn VerdictCache + Sync)>,
}

/// Complete validated region extraction result returning flat-CSR [`CheckedDag`]s directly
/// (no intermediate `ExtractedTermArena` string parsing).
#[derive(Debug, Clone)]
pub struct NativeExtractedRegion {
    pub report: SaturationReport,
    pub before_cost: Option<ExactCost>,
    pub before_work: Option<Work>,
    pub dag: CheckedDag,
    pub stable_dag: Option<(CheckedDag, ExactCost)>,
    pub variants: Vec<(CheckedDag, ExactCost)>,
    pub per_root_variants: Vec<Vec<(CheckedDag, ExactCost)>>,
    pub total_cost: ExactCost,
    pub total_work: Work,
    pub total_seq_work: Work,
    pub total_extra: f64,
    pub solver_within_tol: bool,
    pub certified_global: bool,
    pub verdict_telemetry: VerdictTelemetry,
}

/// Output of native multi-phase derivation plan (`derive.py`).
#[derive(Debug, Clone)]
pub struct NativeDerivationPlanResult {
    pub sat_report: SaturationReport,
    pub accumulating: Vec<usize>,
    pub adding: Vec<usize>,
    pub rescaling: Vec<usize>,
    pub merging: Vec<usize>,
    pub extraction: NativeExtractedRegion,
}

/// Per-root extraction spec for multi-root saturation (`carry.py`).
#[derive(Debug, Clone)]
pub struct MultiRootExtractionSpec {
    pub root_name: String,
    pub price_spec: RegionPriceSpec,
    pub exact: bool,
    pub exact_if_fired: Option<String>,
    pub checked: bool,
    pub exact_step_budget: usize,
}

/// Output of native chunked-scan derivation (`linear_scan.derive`).
#[derive(Debug, Clone)]
pub struct NativeChunkDeriveResult {
    pub report: SaturationReport,
    pub dag: CheckedDag,
    pub critical_work: Work,
    pub verdict_telemetry: VerdictTelemetry,
}

fn native_bundle_element_classes(bundle: &NativeExtractBundle, bundle_root: usize) -> Vec<usize> {
    for &nid in &bundle.graph.class_nodes()[bundle_root] {
        if bundle.node_refs[nid].ctor == CtorId::TermBundle {
            return bundle.graph.nodes()[nid].children.clone();
        }
    }
    Vec::new()
}

fn reconstruct_and_validate_term(
    egraph: &NativeEGraph,
    bundle: &NativeExtractBundle,
    root_cls: usize,
    chosen: &BTreeMap<usize, usize>,
    spec: &RegionPriceSpec,
    expected_override: Option<&[ExpectedRootSpec]>,
    trailing_roots: bool,
) -> Result<CheckedDag, AlgebraError> {
    let (dag, _) = reconstruct_native_checked_dag(egraph, bundle, root_cls, chosen)
        .map_err(AlgebraError::ExtractionFailed)?;
    let _ = validate_checked_term_dag_with_spec(&dag, spec, expected_override, trailing_roots)?;
    Ok(dag)
}

/// Extracts, optionally checks/optimizes via pure-Rust B&B and in-process `MilpOracle`,
/// reconstructs directly into `CheckedDag`, and validates every output DAG against `price_spec`.
#[allow(clippy::too_many_arguments)]
pub fn native_extract_from_egraph(
    egraph: &NativeEGraph,
    price_spec: &RegionPriceSpec,
    root_name: Option<&str>,
    report: SaturationReport,
    before_price: Option<(ExactCost, Work, f64)>,
    also_extract_stable: bool,
    exact: bool,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
    per_root_variants: usize,
    trailing_roots: bool,
    oracle_cfg: NativeOracleConfig<'_>,
) -> Result<NativeExtractedRegion, AlgebraError> {
    let facts = NativePricingFacts::from_egraph(egraph);
    let bundle = build_native_priced_term_graph(egraph, &facts, price_spec, root_name)?;
    let root_cls = bundle.root_class.ok_or_else(|| {
        AlgebraError::ExtractionFailed(format!("root {:?} not found", root_name.unwrap_or("main")))
    })?;
    let carry_mode = price_spec.schedule == PriceSchedule::Carry;

    let failed = PricingFailure::default();
    let greedy = extract_greedy_dag_with(&bundle.graph, root_cls, |nodes| {
        failed.cost(price_spec.sum_nodes_to_cost(&bundle.node_works, nodes))
    });
    failed.checked()?;
    let greedy = greedy.ok_or_else(|| {
        AlgebraError::ExtractionFailed("native greedy extraction found no acyclic DAG".into())
    })?;

    let (greedy_work, greedy_seq_work, greedy_main_ex, greedy_seq_ex) = sum_chosen_work(
        &bundle.graph,
        &bundle.node_works,
        &greedy.chosen_by_class,
        root_cls,
        carry_mode,
    )?;
    let greedy_cost =
        price_spec.summed_work_to_cost(&greedy_work, &greedy_seq_work, &greedy_main_ex, &greedy_seq_ex);

    let mut final_choices = greedy.chosen_by_class.clone();
    let mut final_cost = greedy_cost.clone();
    let mut final_work = greedy_work.clone();
    let mut final_seq_work = greedy_seq_work.clone();
    let greedy_extra = reported_extra(&greedy_main_ex, &greedy_seq_ex);
    let mut final_extra = greedy_extra;
    let mut solver_within_tol = false;
    let mut certified_global = false;
    let mut verdict_telemetry = VerdictTelemetry::default();

    if exact || checked {
        let mut evaluator = RegionRawWorkEvaluator::new(price_spec, &bundle.node_works);
        let bnb_failed = PricingFailure::default();
        let exact_out = extract_exact_dag_monotone_slice(
            &bundle.graph,
            root_cls,
            exact_step_budget,
            evaluator.can_prune(),
            greedy.clone(),
            |_chosen, nodes, len, out| evaluator.eval_into(&nodes[..len], out),
            |_chosen, nodes| bnb_failed.cost(price_spec.sum_nodes_to_cost(&bundle.node_works, nodes)),
        );
        evaluator.failure()?;
        bnb_failed.checked()?;
        match exact_out.ok_or_else(|| {
            AlgebraError::ExtractionFailed("native exact B&B extraction found no acyclic DAG".into())
        })? {
            ExactExtraction::Solved(opt) => {
                let (w, sw, me, se) = sum_chosen_work(
                    &bundle.graph,
                    &bundle.node_works,
                    &opt.chosen_by_class,
                    root_cls,
                    carry_mode,
                )?;
                let opt_cost = price_spec.summed_work_to_cost(&w, &sw, &me, &se);
                if checked && greedy_cost.is_dearer_than(&opt_cost) {
                    return Err(AlgebraError::GreedyDearerThanExact {
                        greedy: greedy_cost.levels[0].valued(),
                        exact: opt_cost.levels[0].valued(),
                    });
                }
                // The search seeded, pruned and selected by these levels' exact values (the
                // evaluator writes `opt_cost.value_at`), so no DAG is cheaper than its solution:
                // that solution is certified, and the greedy one where it is no dearer.
                solver_within_tol = true;
                certified_global =
                    exact || greedy_cost.cmp_exact(&opt_cost) != std::cmp::Ordering::Greater;
                if exact {
                    final_choices = opt.chosen_by_class;
                    final_cost = opt_cost;
                    final_work = w;
                    final_seq_work = sw;
                    final_extra = reported_extra(&me, &se);
                }
            }
            ExactExtraction::NeedsExternalMilp {
                greedy_fallback,
                milp,
            } => {
                let oracle = oracle_cfg.oracle.ok_or_else(|| {
                    AlgebraError::ExtractionFailed(
                        "exact/checked extraction exceeded B&B step budget and no MilpOracle was provided"
                            .into(),
                    )
                })?;
                let mut milp_session = MilpSession::new_region(
                    bundle.graph.clone(),
                    bundle.node_works.clone(),
                    price_spec.clone(),
                    root_cls,
                    exact,
                    checked,
                    greedy_fallback,
                    greedy_cost.clone(),
                    greedy_work.clone(),
                    greedy_seq_work.clone(),
                    greedy_extra,
                    milp,
                )?;
                let (resolved, tel) = milp_session.solve_choices_with_oracle(
                    oracle,
                    oracle_cfg.options,
                    oracle_cfg.cache.map(|c| c as &dyn VerdictCache),
                )?;
                final_choices = resolved.chosen_by_class;
                final_cost = resolved.total_cost;
                final_work = resolved.total_work;
                final_seq_work = resolved.total_seq_work;
                final_extra = resolved.total_extra;
                solver_within_tol = resolved.solver_within_tol;
                certified_global = resolved.certified_global;
                verdict_telemetry = tel;
            }
        }
    }

    let dag = reconstruct_and_validate_term(
        egraph,
        &bundle,
        root_cls,
        &final_choices,
        price_spec,
        None,
        trailing_roots,
    )?;

    let stable_dag = if also_extract_stable && !price_spec.stable {
        let mut stable_spec = price_spec.clone();
        stable_spec.stable = true;
        let stable_bundle = build_native_priced_term_graph(egraph, &facts, &stable_spec, root_name)?;
        let s_root = stable_bundle.root_class.ok_or_else(|| {
            AlgebraError::ExtractionFailed("missing root for stable extraction".into())
        })?;
        let s_failed = PricingFailure::default();
        let s_res = extract_greedy_dag_with(&stable_bundle.graph, s_root, |nodes| {
            s_failed.cost(stable_spec.sum_nodes_to_cost(&stable_bundle.node_works, nodes))
        });
        s_failed.checked()?;
        let s_res = s_res
            .ok_or_else(|| AlgebraError::ExtractionFailed("stable greedy extraction failed".into()))?;
        let s_dag = reconstruct_and_validate_term(
            egraph,
            &stable_bundle,
            s_root,
            &s_res.chosen_by_class,
            &stable_spec,
            None,
            trailing_roots,
        )?;
        Some((s_dag, s_res.total_cost))
    } else {
        None
    };

    let mut variants = Vec::new();
    if max_variants > 1 {
        let mut seen = Vec::new();
        let v_failed = PricingFailure::default();
        let extracted_variants = extract_multiple_with(&bundle.graph, root_cls, max_variants, |nodes| {
            v_failed.cost(price_spec.sum_nodes_to_cost(&bundle.node_works, nodes))
        });
        v_failed.checked()?;
        for res in extracted_variants {
            let vdag = reconstruct_and_validate_term(
                egraph,
                &bundle,
                root_cls,
                &res.chosen_by_class,
                price_spec,
                None,
                trailing_roots,
            )?;
            if !seen.contains(&vdag) {
                seen.push(vdag.clone());
                variants.push((vdag, res.total_cost));
            }
        }
    }

    let mut per_root_out = Vec::new();
    if per_root_variants > 0 {
        let elem_classes = native_bundle_element_classes(&bundle, root_cls);
        for (idx, elem_cls) in elem_classes.into_iter().enumerate() {
            let exp_one = price_spec
                .expected_roots
                .as_ref()
                .and_then(|roots| roots.get(idx))
                .map(|r| vec![r.clone()]);
            let mut elem_dags = Vec::new();
            let mut seen_elem = Vec::new();
            let e_failed = PricingFailure::default();
            let extracted_elem =
                extract_multiple_with(&bundle.graph, elem_cls, per_root_variants, |nodes| {
                    e_failed.cost(price_spec.sum_nodes_to_cost(&bundle.node_works, nodes))
                });
            e_failed.checked()?;
            for res in extracted_elem {
                let edag = reconstruct_and_validate_term(
                    egraph,
                    &bundle,
                    elem_cls,
                    &res.chosen_by_class,
                    price_spec,
                    exp_one.as_deref(),
                    false,
                )?;
                if !seen_elem.contains(&edag) {
                    seen_elem.push(edag.clone());
                    elem_dags.push((edag, res.total_cost));
                }
            }
            per_root_out.push(elem_dags);
        }
    }

    let (before_cost, before_work) = match before_price {
        Some((bc, bw, _)) => (Some(bc), Some(bw)),
        None => (None, None),
    };

    Ok(NativeExtractedRegion {
        report,
        before_cost,
        before_work,
        dag,
        stable_dag,
        variants,
        per_root_variants: per_root_out,
        total_cost: final_cost,
        total_work: final_work,
        total_seq_work: final_seq_work,
        total_extra: final_extra,
        solver_within_tol,
        certified_global,
        verdict_telemetry,
    })
}

/// Complete native region saturation + extraction (replaces `saturate_and_extract_region_full`).
#[allow(clippy::too_many_arguments)]
pub fn native_saturate_and_extract_region_full(
    job: &TypedRegionJob,
    extra_rulesets: &[(&str, &CompiledRuleset)],
    price_spec: &RegionPriceSpec,
    root_name: Option<&str>,
    compute_before: bool,
    also_extract_stable: bool,
    exact: bool,
    exact_if_fired: Option<&str>,
    checked: bool,
    exact_step_budget: usize,
    max_variants: usize,
    per_root_variants: usize,
    oracle_cfg: NativeOracleConfig<'_>,
) -> Result<NativeExtractedRegion, AlgebraError> {
    let mut sess = NativeSession::new();
    sess.ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;

    let before_price = if compute_before {
        let builtins = builtin_term_rulesets();
        let mut c_facts = 0u32;
        let mut buf = MatchBuffer::default();
        let _ = saturate_ruleset(&mut sess.egraph, &builtins["rs_facts"], &mut c_facts, usize::MAX, usize::MAX, &mut buf);
        let pre_facts = NativePricingFacts::from_egraph(&sess.egraph);
        let pre_bundle =
            build_native_priced_term_graph(&sess.egraph, &pre_facts, price_spec, root_name)?;
        if let Some(r) = pre_bundle.root_class {
            let pre_failed = PricingFailure::default();
            let pre_res = extract_greedy_dag_with(&pre_bundle.graph, r, |nodes| {
                pre_failed.cost(price_spec.sum_nodes_to_cost(&pre_bundle.node_works, nodes))
            });
            pre_failed.checked()?;
            if let Some(res) = pre_res {
                let (w, sw, me, se) = sum_chosen_work(
                    &pre_bundle.graph,
                    &pre_bundle.node_works,
                    &res.chosen_by_class,
                    r,
                    price_spec.schedule == PriceSchedule::Carry,
                )?;
                let cost = price_spec.summed_work_to_cost(&w, &sw, &me, &se);
                Some((cost, w, reported_extra(&me, &se)))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let report = sess.saturate_term_region(
        &job.admitted_rulesets,
        extra_rulesets,
        job.equations,
        job.depth,
        job.saturation,
    )?;
    let use_exact = exact
        || exact_if_fired.is_some_and(|rs_name| report.fired.get(rs_name).copied().unwrap_or(0) > 0);

    native_extract_from_egraph(
        &sess.egraph,
        price_spec,
        root_name,
        report,
        before_price,
        also_extract_stable,
        use_exact,
        checked,
        exact_step_budget,
        max_variants,
        per_root_variants,
        false,
        oracle_cfg,
    )
}

/// One self-contained parallel region extraction job with optional runtime rulesets.
/// Native multi-root saturation + extraction (replaces `saturate_and_extract_multi_roots` for `carry.py`).
pub fn native_saturate_and_extract_multi_roots(
    job: &TypedRegionJob,
    fact_ruleset_names: &[String],
    extra_rulesets: &[(&str, &CompiledRuleset)],
    extractions: &[MultiRootExtractionSpec],
    oracle_cfg: NativeOracleConfig<'_>,
) -> Result<(SaturationReport, Vec<NativeExtractedRegion>), AlgebraError> {
    let mut sess = NativeSession::new();
    sess.ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;
    let builtins = builtin_term_rulesets();
    let mut fact_sets: Vec<&CompiledRuleset> = Vec::with_capacity(fact_ruleset_names.len());
    for name in fact_ruleset_names {
        let key = resolve_builtin_term_ruleset_key(name)?;
        fact_sets.push(&builtins[key]);
    }
    let mut step_sets: Vec<(&str, &CompiledRuleset)> =
        Vec::with_capacity(job.admitted_rulesets.len() + extra_rulesets.len());
    for name in &job.admitted_rulesets {
        let key = resolve_builtin_term_ruleset_key(name)?;
        step_sets.push((name.as_str(), &builtins[key]));
    }
    step_sets.extend_from_slice(extra_rulesets);
    let report = sess.saturate_rulesets(
        &fact_sets,
        &step_sets,
        job.equations,
        job.depth,
        job.saturation,
    )?;
    let mut results = Vec::with_capacity(extractions.len());
    for ext in extractions {
        let use_exact = ext.exact
            || ext
                .exact_if_fired
                .as_deref()
                .is_some_and(|rs_name| report.fired.get(rs_name).copied().unwrap_or(0) > 0);
        let extracted = native_extract_from_egraph(
            &sess.egraph,
            &ext.price_spec,
            Some(ext.root_name.as_str()),
            report.clone(),
            None,
            false,
            use_exact,
            ext.checked,
            ext.exact_step_budget,
            1,
            0,
            false,
            oracle_cfg,
        )?;
        results.push(extracted);
    }
    Ok((report, results))
}

/// Native traced-region pricing without rewrite saturation (replaces `price_traced_region`).
pub fn native_price_traced_region(
    job: &TypedRegionJob,
    price_spec: &RegionPriceSpec,
    root_name: Option<&str>,
) -> Result<NativeExtractedRegion, AlgebraError> {
    let mut sess = NativeSession::new();
    sess.ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;
    let report = sess.saturate_term_region(&[], &[], job.equations, job.depth, job.saturation)?;
    native_extract_from_egraph(
        &sess.egraph,
        price_spec,
        root_name,
        report,
        None,
        false,
        false,
        false,
        0,
        1,
        0,
        false,
        NativeOracleConfig::default(),
    )
}

/// Native equivalence checker (replaces `check_equivalences` for `recognize.py`).
pub fn native_check_equivalences(
    job: &TypedRegionJob,
    extra_rulesets: &[(&str, &CompiledRuleset)],
    pairs: &[(String, String)],
) -> Result<Vec<bool>, AlgebraError> {
    let mut sess = NativeSession::new();
    let roots = sess
        .ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;
    let _ = sess.saturate_term_region(
        &job.admitted_rulesets,
        extra_rulesets,
        job.equations,
        job.depth,
        job.saturation,
    )?;
    let mut out = Vec::with_capacity(pairs.len());
    for (lhs_name, rhs_name) in pairs {
        let eq = match (roots.get(lhs_name), roots.get(rhs_name)) {
            (Some(&(lc, _)), Some(&(rc, _))) => {
                sess.egraph.uf[0].find_const(lc) == sess.egraph.uf[0].find_const(rc)
            }
            _ => false,
        };
        out.push(eq);
    }
    Ok(out)
}

/// Native scan token/affine recognition & extraction (replaces `derive_scan_token`).
pub fn native_derive_scan_token(
    coupled: bool,
    job: &TypedRegionJob,
    sized_hint: Option<usize>,
    root_names: &[String],
) -> Result<(SaturationReport, Vec<Option<CheckedDag>>), AlgebraError> {
    let mut sess = NativeSession::new();
    sess.ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;
    let sized = sized_hint.unwrap_or_else(|| sess.egraph.total_rows());
    let scan_sets = builtin_scan_static_rulesets();
    let (label, rs_key) = if coupled {
        ("a coupled scan's token", "rs_token_affine_coupled")
    } else {
        ("a scan's token", "rs_token_affine")
    };
    let report = sess.saturate_rulesets(
        &[],
        &[(label, &scan_sets[rs_key])],
        sized,
        job.depth,
        job.saturation,
    )?;

    let bundle = build_native_token_affine_graph(&sess.egraph, None)?;
    let mut dags = Vec::with_capacity(root_names.len());
    for name in root_names {
        let Some(affine_ec) = lookup_named_root(&sess.egraph, FuncId::RimeTokenRoot, name) else {
            return Err(AlgebraError::ExtractionFailed(format!(
                "missing scan token root {name:?}"
            )));
        };
        let Some(cls) = bundle.eclass_to_class[2]
            .get(affine_ec as usize)
            .copied()
            .flatten()
        else {
            // No extractable `Affine` constructor unioned into `(form_of made)`.
            dags.push(None);
            continue;
        };
        let Some(res) = extract_greedy_dag(&bundle.graph, cls) else {
            dags.push(None);
            continue;
        };
        let (dag, _) = reconstruct_native_checked_dag(&sess.egraph, &bundle, cls, &res.chosen_by_class)
            .map_err(AlgebraError::ExtractionFailed)?;
        let _ = validate_checked_token_dag(&dag)?;
        dags.push(Some(dag));
    }
    Ok((report, dags))
}

/// Native chunked-scan derivation & extraction (replaces `derive_scan_chunk`).
#[allow(clippy::too_many_arguments)]
pub fn native_derive_scan_chunk(
    chunk_spec: ChunkSpec,
    price_spec: &ChunkPriceSpec,
    job: &TypedRegionJob,
    checked: bool,
    exact_step_budget: usize,
    oracle_cfg: NativeOracleConfig<'_>,
) -> Result<NativeChunkDeriveResult, AlgebraError> {
    let mut sess = NativeSession::new();
    sess.ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;
    let sized = sess.egraph.total_rows();
    let (node_limit, iter_limit) = job.saturation.checked_limits(sized, job.depth)?;
    let chunk_pair = cached_chunk_rulesets(chunk_spec)
        .map_err(|err| AlgebraError::ExtractionFailed(err.to_owned()))?;
    let (ref id_rs, ref sh_rs) = *chunk_pair;
    let scan_sets = builtin_scan_static_rulesets();
    let st_rs = &scan_sets["rs_chunk_stateful"];

    let mut c_id = 0u32;
    let mut c_sh = 0u32;
    let mut buf = MatchBuffer::default();
    let mut iterations = 0usize;
    let mut matches = 0usize;
    let mut limited = false;
    loop {
        if iterations >= iter_limit || sess.egraph.total_rows() > node_limit {
            limited = true;
            break;
        }
        let r_id = saturate_ruleset(&mut sess.egraph, id_rs, &mut c_id, 1, usize::MAX, &mut buf);
        let r_sh = saturate_ruleset(&mut sess.egraph, sh_rs, &mut c_sh, usize::MAX, usize::MAX, &mut buf);
        iterations += 1;
        matches += r_id.rules_fired + r_sh.rules_fired;
        if !r_id.changed && !r_sh.changed {
            break;
        }
    }
    let sat_nodes = sess.egraph.total_rows();
    let mut c_st = 0u32;
    let _ = saturate_ruleset(&mut sess.egraph, st_rs, &mut c_st, usize::MAX, usize::MAX, &mut buf);

    let facts = NativePricingFacts::from_egraph(&sess.egraph);
    let (bundle, chunk_works) =
        build_native_priced_chunk_graph(&sess.egraph, &facts, price_spec, Some("root"))?;
    let root_cls = bundle
        .root_class
        .ok_or_else(|| AlgebraError::ExtractionFailed("missing Chunk root".into()))?;

    let mut fired = BTreeMap::new();
    fired.insert("a scan's chunk".to_owned(), matches);
    let report = SaturationReport {
        equations: sized,
        admitted: vec!["a scan's chunk".to_owned()],
        fired,
        node_limit,
        iter_limit,
        iterations,
        nodes: sat_nodes,
        limited,
    };

    let greedy_failed = PricingFailure::default();
    let greedy = extract_greedy_dag_with_choices(&bundle.graph, root_cls, |choices, _nodes, cls| {
        greedy_failed.cost(
            price_spec
                .price_dag_work_and_cost(&bundle.graph, &chunk_works, choices, cls)
                .map(|(_, c)| c),
        )
    });
    greedy_failed.checked()?;
    let greedy = greedy
        .ok_or_else(|| AlgebraError::ExtractionFailed("Chunk greedy extraction failed".into()))?;

    let mut verdict_telemetry = VerdictTelemetry::default();
    if checked {
        let mut evaluator = ChunkCriticalPathEvaluator::new(&bundle.graph, price_spec, &chunk_works);
        let bnb_failed = PricingFailure::default();
        let exact_out = extract_exact_dag_monotone_slice(
            &bundle.graph,
            root_cls,
            exact_step_budget,
            evaluator.can_prune(),
            greedy.clone(),
            |chosen, nodes, len, out| evaluator.eval_into(chosen, &nodes[..len], root_cls, out),
            |chosen, _nodes| {
                bnb_failed.cost(
                    price_spec
                        .price_dag_work_and_cost(&bundle.graph, &chunk_works, chosen, root_cls)
                        .map(|(_, c)| c),
                )
            },
        );
        evaluator.failure()?;
        bnb_failed.checked()?;
        match exact_out
            .ok_or_else(|| AlgebraError::ExtractionFailed("Chunk exact oracle returned None".into()))?
        {
            ExactExtraction::Solved(opt) => {
                let (_, opt_cost) = price_spec.price_dag_work_and_cost(
                    &bundle.graph,
                    &chunk_works,
                    &opt.chosen_by_class,
                    root_cls,
                )?;
                if greedy.total_cost.is_dearer_than(&opt_cost) {
                    return Err(AlgebraError::GreedyDearerThanExact {
                        greedy: greedy.total_cost.levels[0].valued(),
                        exact: opt_cost.levels[0].valued(),
                    });
                }
            }
            ExactExtraction::NeedsExternalMilp {
                greedy_fallback,
                milp,
            } => {
                let oracle = oracle_cfg.oracle.ok_or_else(|| {
                    AlgebraError::ExtractionFailed(
                        "Chunk checked extraction exceeded B&B budget without MilpOracle".into(),
                    )
                })?;
                let (critical_work, greedy_cost) = price_spec.price_dag_work_and_cost(
                    &bundle.graph,
                    &chunk_works,
                    &greedy_fallback.chosen_by_class,
                    root_cls,
                )?;
                let mut milp_session = MilpSession::new_chunk(
                    bundle.graph.clone(),
                    chunk_works.clone(),
                    price_spec.clone(),
                    root_cls,
                    true,
                    greedy_fallback,
                    greedy_cost,
                    critical_work,
                    milp,
                )?;
                let (_, tel) = milp_session.solve_choices_with_oracle(
                    oracle,
                    oracle_cfg.options,
                    oracle_cfg.cache.map(|c| c as &dyn VerdictCache),
                )?;
                verdict_telemetry = tel;
            }
        }
    }

    let (dag, _) = reconstruct_native_checked_dag(
        &sess.egraph,
        &bundle,
        root_cls,
        &greedy.chosen_by_class,
    )
    .map_err(AlgebraError::ExtractionFailed)?;
    let _ = validate_checked_chunk_dag(&dag)?;
    let (critical_work, _) = price_spec.price_dag_work_and_cost(
        &bundle.graph,
        &chunk_works,
        &greedy.chosen_by_class,
        root_cls,
    )?;
    Ok(NativeChunkDeriveResult {
        report,
        dag,
        critical_work,
        verdict_telemetry,
    })
}

impl NativeSession {
    /// Runs native walking-closure saturation (`derive.py`) using static compiled derive rulesets.
    pub fn run_walking_closure(&mut self, scaled: bool, moments: bool) -> (bool, usize) {
        let derive = builtin_derive_rulesets();
        let walking_rs = &derive[if scaled { "rs_walking_scaled" } else { "rs_walking" }];
        let mut c_walk = 0u32;
        let mut c_mom = 0u32;
        let mut buf = MatchBuffer::default();
        let mut any = false;
        let mut total_fired = 0usize;
        loop {
            let r1 = saturate_ruleset(&mut self.egraph, walking_rs, &mut c_walk, usize::MAX, usize::MAX, &mut buf);
            any |= r1.changed;
            total_fired += r1.rules_fired;
            let mut changed = r1.changed;
            if moments {
                let r2 = saturate_ruleset(
                    &mut self.egraph,
                    &derive["rs_moment_walking"],
                    &mut c_mom,
                    usize::MAX,
                    usize::MAX,
                    &mut buf,
                );
                any |= r2.changed;
                total_fired += r2.rules_fired;
                changed |= r2.changed;
            }
            if !changed {
                break;
            }
        }
        (any, total_fired)
    }

    /// Runs native `rs_plain_walked` saturation (`derive.py`).
    pub fn run_plain_walked(&mut self) -> (bool, usize) {
        let derive = builtin_derive_rulesets();
        let mut cursor = 0u32;
        let mut buf = MatchBuffer::default();
        let res = saturate_ruleset(
            &mut self.egraph,
            &derive["rs_plain_walked"],
            &mut cursor,
            usize::MAX,
            usize::MAX,
            &mut buf,
        );
        (res.changed, res.rules_fired)
    }

    /// Runs the full multi-phase derivation plan (`derive.py`) directly on `NativeSession` with
    /// ingested `node_table` indices, zero s-expressions, and direct `CheckedDag` extraction.
    #[allow(clippy::too_many_arguments)]
    pub fn run_derivation_plan_native(
        &mut self,
        scaled: bool,
        rescaling_decoupled: bool,
        moments: bool,
        admitted_names: &[String],
        extra_rulesets: &[(&str, &CompiledRuleset)],
        equations: usize,
        depth: usize,
        saturation: Saturation,
        root_node_ids: &[usize],
        step_node_ids: &[usize],
        merge_node_ids: &[usize],
        price_spec: &RegionPriceSpec,
        exact: bool,
        checked: bool,
        exact_step_budget: usize,
        oracle_cfg: NativeOracleConfig<'_>,
    ) -> Result<NativeDerivationPlanResult, AlgebraError> {
        let root_handles: Vec<u32> = root_node_ids
            .iter()
            .map(|&id| self.node_eclass(id))
            .collect::<Result<_, _>>()
            .map_err(AlgebraError::ExtractionFailed)?;
        let step_handles: Vec<u32> = step_node_ids
            .iter()
            .map(|&id| self.node_eclass(id))
            .collect::<Result<_, _>>()
            .map_err(AlgebraError::ExtractionFailed)?;
        let merge_handles: Vec<u32> = merge_node_ids
            .iter()
            .map(|&id| self.node_eclass(id))
            .collect::<Result<_, _>>()
            .map_err(AlgebraError::ExtractionFailed)?;
        let term = builtin_term_rulesets();
        let derive = builtin_derive_rulesets();
        let walking_rs = &derive[if scaled { "rs_walking_scaled" } else { "rs_walking" }];
        let decoupled_rs = &derive[if rescaling_decoupled {
            "rs_decoupled_rescaled"
        } else {
            "rs_decoupled"
        }];

        let mut fact_sets: Vec<&CompiledRuleset> = vec![
            &term["rs_facts"],
            &derive["rs_derived_shapes"],
        ];
        if moments {
            fact_sets.push(&derive["rs_moment_shapes"]);
        }
        fact_sets.push(walking_rs);
        if moments {
            fact_sets.push(&derive["rs_moment_walking"]);
        }
        fact_sets.push(&derive["rs_floored"]);

        // 1. Close decoupled readings to fixpoint over the traced region before engine rulesets.
        let decoupled_limit = depth
            .max(1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| {
                AlgebraError::ExtractionFailed(format!(
                    "derivation depth {depth} overflows decoupled limit"
                ))
            })?;
        let mut fact_cursors = vec![0u32; fact_sets.len()];
        let mut c_dec = 0u32;
        let mut c_mdec = 0u32;
        let mut buf = MatchBuffer::default();
        let run_derive_facts = |eg: &mut NativeEGraph, cursors: &mut [u32], b: &mut MatchBuffer| {
            loop {
                let mut any = false;
                for (i, rs) in fact_sets.iter().enumerate() {
                    let r = saturate_ruleset(eg, rs, &mut cursors[i], usize::MAX, usize::MAX, b);
                    any |= r.changed;
                }
                if !any {
                    break;
                }
            }
        };
        for _ in 0..decoupled_limit {
            run_derive_facts(&mut self.egraph, &mut fact_cursors, &mut buf);
            let r1 = saturate_ruleset(&mut self.egraph, decoupled_rs, &mut c_dec, 1, usize::MAX, &mut buf);
            let mut updated = r1.changed;
            if moments {
                let r2 = saturate_ruleset(
                    &mut self.egraph,
                    &derive["rs_moment_decoupled"],
                    &mut c_mdec,
                    1,
                    usize::MAX,
                    &mut buf,
                );
                updated |= r2.changed;
            }
            if !updated {
                break;
            }
        }
        run_derive_facts(&mut self.egraph, &mut fact_cursors, &mut buf);

        // 2. Saturate admitted Term rulesets + decoupled rulesets within saturation limits.
        let mut step_sets: Vec<(&str, &CompiledRuleset)> = Vec::new();
        for name in admitted_names {
            let key = resolve_builtin_term_ruleset_key(name)?;
            step_sets.push((name.as_str(), &term[key]));
        }
        step_sets.extend_from_slice(extra_rulesets);
        let decoupled_label = if rescaling_decoupled {
            "decoupled rescaled"
        } else {
            "decoupled"
        };
        step_sets.push((decoupled_label, decoupled_rs));
        if moments {
            step_sets.push(("moment decoupled", &derive["rs_moment_decoupled"]));
        }
        let sat_report = self.saturate_rulesets(&fact_sets, &step_sets, equations, depth, saturation)?;

        // 3. Probe step/merge part e-classes in O(1) and bundle them under `(rime_root "derive")`.
        let mut accumulating = Vec::new();
        let mut adding = Vec::new();
        let mut rescaling = Vec::new();
        let mut part_classes: Vec<u32> = Vec::new();
        let mut part_sides: Vec<u8> = Vec::new();

        for (idx, &sh) in step_handles.iter().enumerate() {
            if let Some(weighed_ec) = self
                .lookup_eq_class(FuncId::Weighed, &[TypedArg::Term(sh)])
                .map_err(AlgebraError::ExtractionFailed)?
            {
                accumulating.push(idx);
                if let Some(resc_ec) = self
                    .lookup_eq_class(FuncId::RescaledBy, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                {
                    rescaling.push(idx);
                    part_classes.push(resc_ec);
                    part_sides.push(0b01);
                }
                let weighted_ec = self
                    .lookup_eq_class(FuncId::Weighted, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("weighed step missing weighted term".into())
                    })?;
                part_classes.push(weighed_ec);
                part_sides.push(0b01);
                part_classes.push(weighted_ec);
                part_sides.push(0b01);
            } else if let Some(summand_ec) = self
                .lookup_eq_class(FuncId::Summand, &[TypedArg::Term(sh)])
                .map_err(AlgebraError::ExtractionFailed)?
            {
                adding.push(idx);
                let resc_ec = self
                    .lookup_eq_class(FuncId::RescaledBy, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("summand step missing rescaled_by term".into())
                    })?;
                let summed_ec = self
                    .lookup_eq_class(FuncId::SummedTerms, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("summand step missing summed_terms".into())
                    })?;
                part_classes.push(resc_ec);
                part_sides.push(0b01);
                part_classes.push(summand_ec);
                part_sides.push(0b01);
                part_classes.push(summed_ec);
                part_sides.push(0b01);
            }
        }

        let mut merging = Vec::new();
        for (idx, &mh) in merge_handles.iter().enumerate() {
            if let Some(mf_ec) = self
                .lookup_eq_class(FuncId::MergeFactors, &[TypedArg::Term(mh)])
                .map_err(AlgebraError::ExtractionFailed)?
            {
                merging.push(idx);
                let ms_ec = self
                    .lookup_eq_class(FuncId::MergeSecond, &[TypedArg::Term(mh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("merge missing merge_second term".into())
                    })?;
                part_classes.push(mf_ec);
                part_sides.push(0b11);
                part_classes.push(ms_ec);
                part_sides.push(0b11);
            }
        }

        let mut all_items: Vec<u32> = Vec::with_capacity(root_handles.len() + part_classes.len());
        let mut allowed_sides: Vec<u8> = Vec::with_capacity(root_handles.len() + part_classes.len());
        let step_count = step_handles.len();
        let merge_end = step_count + merge_handles.len();
        for (idx, &h) in root_handles.iter().enumerate() {
            all_items.push(h);
            allowed_sides.push(if idx >= step_count && idx < merge_end {
                0b11
            } else {
                0b01
            });
        }
        all_items.extend_from_slice(&part_classes);
        allowed_sides.extend_from_slice(&part_sides);

        let (bundle_ec, _) = self
            .intern_node(CtorId::TermBundle, &[TypedArg::TermVec(all_items)])
            .map_err(AlgebraError::ExtractionFailed)?;
        self.set_fact(
            FuncId::RimeRoot,
            &[TypedArg::Str("derive".into())],
            &TypedArg::Term(bundle_ec),
        )
        .map_err(AlgebraError::ExtractionFailed)?;

        let mut derive_spec = price_spec.clone();
        derive_spec.allowed_state_sides = Some(allowed_sides);
        let extraction = native_extract_from_egraph(
            &self.egraph,
            &derive_spec,
            Some("derive"),
            sat_report.clone(),
            None,
            false,
            exact,
            checked,
            exact_step_budget,
            1,
            0,
            true,
            oracle_cfg,
        )?;

        Ok(NativeDerivationPlanResult {
            sat_report,
            accumulating,
            adding,
            rescaling,
            merging,
            extraction,
        })
    }
}
