//! Complete native Rust saturation, pricing, in-process MILP/B&B extraction, and direct
//! `CheckedDag` boundary validation driver (`egraph/driver.rs`).
//!
//! Replaces all `egglog`, `egraph-serialize`, and `ExtractedTermArena` entry points with one
//! zero-s-expression `#![forbid(unsafe_code)]` pipeline:
//! `TypedRegionJob -> NativeSession -> NativeEGraph -> NativePricingFacts -> NativeExtractBundle
//!  -> B&B / MilpSession + MilpOracle -> reconstruct_native_checked_dag -> CheckedDag`.

use std::collections::BTreeMap;

use crate::egraph::{FactWitness, NativeEGraph, Val};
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
use crate::egraph::proof::{
    BundleElemSource, ReplayVerdict, SourceSpec, certify_enode_pair,
    certify_scan_extraction, certify_term_extraction_with_source, is_uncertified,
};
use crate::egraph::session::{
    FrozenPremises, NativeSession, TypedArg, TypedNodeDef, TypedRegionJob, TypedSeed, resolve_builtin_term_ruleset_key,
};
use crate::engine::{AlgebraError, MilpSession, Saturation, SaturationReport};
use crate::extract::{
    ExactCost, ExactExtraction, ExtractGraph, ExtractionResult, SparseMilpBase,
    extract_exact_dag_monotone_slice_with_trace, extract_greedy_dag, extract_greedy_dag_with,
    extract_greedy_dag_with_choices, extract_multiple_with,
};
use crate::milp::{
    CertPricing, ChunkCertPricing, MilpOptionValue, MilpOracle, RegionCertPricing, VerdictCache, VerdictTelemetry,
    certify_globally_optimal,
};
use crate::pricing::{
    ChunkPriceSpec, PriceSchedule, PricingFailure, RegionPriceSpec, reported_extra, sum_chosen_work,
};
use crate::scan_rules::ChunkSpec;
use crate::schema::{CtorId, FuncId};
use crate::validate::replay::Level;
use crate::validate::{
    CheckedDag, ExpectedRootSpec, TermContract, build_term_contract, type_term_dag,
    Language,
};
use rime_facts::work::Work;

/// Optional in-process MILP oracle, solver options, and BLAKE3 verdict cache.
#[derive(Clone, Copy, Default)]
pub struct NativeOracleConfig<'a> {
    pub oracle: Option<&'a (dyn MilpOracle + Sync)>,
    pub options: &'a [(String, MilpOptionValue)],
    pub cache: Option<&'a (dyn VerdictCache + Sync)>,
}

/// Lean equational replay disposition for one extracted DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayOutcome {
    /// Verified by Lean-proved `validate::replay::check_cert`.
    Proved(ReplayVerdict),
    /// Relied on an explicitly provided experimental runtime ruleset; Lean replay returned
    /// `CertFault::Uncertified` and requires external accuracy gating before adoption.
    Uncertified,
}

pub(crate) fn level_str(l: Level) -> &'static str {
    match l {
        Level::Exact => "exact",
        Level::Reorders => "reorders",
        Level::Bounded => "bounded",
        Level::TokenSymbolic => "token_symbolic",
        Level::ChunkAlgebraic => "chunk_algebraic",
    }
}

impl ReplayOutcome {
    /// Loosest claim/helper level across `claim_levels` and `fact_level`, or `"uncertified"`.
    pub fn status_str(&self) -> &'static str {
        match self {
            Self::Uncertified => "uncertified",
            Self::Proved(v) if v.uses_assumptions() => "conditional",
            Self::Proved(v) => level_str(v.max_level()),
        }
    }

    /// Per-claim Lean replay level strings (empty when `Uncertified`).
    pub fn claim_level_strs(&self) -> Vec<&'static str> {
        match self {
            Self::Uncertified => Vec::new(),
            Self::Proved(v) => v.claim_levels.iter().copied().map(level_str).collect(),
        }
    }

    /// Admission requires a numerical gate or independent discharge of the
    /// rule and job premises recorded by the replay.
    pub fn requires_numerical_check(&self) -> bool {
        !self.is_proved_unconditional()
    }

    /// True ONLY when Lean `check_cert` verified every claim and derived helper fact at `Exact`
    /// or `Reorders` (unconditional equality; strictly `false` for `Bounded` and `Uncertified`).
    pub fn is_proved_unconditional(&self) -> bool {
        match self {
            Self::Uncertified => false,
            Self::Proved(v) => {
                !v.uses_assumptions()
                    && !v.claim_levels.is_empty()
                    && matches!(v.max_level(), Level::Exact | Level::Reorders)
            }
        }
    }
}

/// Typed Lean-replay disposition for one equivalence query pair `(lhs, rhs)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EquivalenceStatus {
    /// The two terms did not merge in the saturated e-graph.
    NotEqual,
    /// Lean `check_cert` proved bit-exact equivalence (`Level::Exact`).
    Exact,
    /// Lean `check_cert` proved exact-real equivalence (`Level::Reorders`).
    Reorders,
    /// Lean `check_cert` replayed a `Level::Bounded` rewrite (requires empirical accuracy gate;
    /// NOT unconditional equality).
    Bounded,
    /// Replay used explicit job premises. Preserve both the level and its dependencies.
    Conditional { level: Level, unions: usize, facts: usize, rules: usize },
    /// Terms merged via an experimental runtime ruleset (`CertFault::Uncertified`; NOT proved).
    Uncertified,
}

impl EquivalenceStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotEqual => "not_equal",
            Self::Exact => "exact",
            Self::Reorders => "reorders",
            Self::Bounded => "bounded",
            Self::Conditional { .. } => "conditional",
            Self::Uncertified => "uncertified",
        }
    }

    /// True ONLY for unconditional Lean-proved equivalence (`Exact` or `Reorders`).
    pub const fn is_proved_unconditional(self) -> bool {
        matches!(self, Self::Exact | Self::Reorders)
    }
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
    pub replay_verdict: ReplayOutcome,
    pub stable_replay_verdict: Option<ReplayOutcome>,
    pub variant_replay_verdicts: Vec<ReplayOutcome>,
    pub per_root_replay_verdicts: Vec<Vec<ReplayOutcome>>,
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

/// A scan's selected DAG and the independent cost and replay judgments for that DAG.
#[derive(Debug, Clone)]
pub struct ChunkProposal {
    pub extraction: NativeChunkDeriveResult,
    pub total_cost: ExactCost,
    pub certified_global: bool,
    pub replay_verdict: ReplayOutcome,
}

fn native_bundle_element_classes(bundle: &NativeExtractBundle, bundle_root: usize) -> Vec<usize> {
    for &nid in &bundle.graph.class_nodes()[bundle_root] {
        if bundle.node_refs[nid].ctor == CtorId::TermBundle {
            return bundle.graph.nodes()[nid].children.clone();
        }
    }
    Vec::new()
}

/// Verifies that the returned `CheckedDag` rooted at `returned.root` is structurally identical
/// (node op, string-literal payload bytes, and ordered child sub-DAGs) to the Lean-replayed
/// extracted endpoint `certified.root`.
fn checked_dag_matches_root(returned: &CheckedDag, certified: &CheckedDag) -> bool {
    fn str_slice(dag: &CheckedDag, idx: u32) -> Option<&[u8]> {
        let i = idx as usize;
        let start = *dag.str_indptr.get(i)?;
        let end = *dag.str_indptr.get(i + 1)?;
        dag.str_bytes.get(start..end)
    }
    let mut visited = std::collections::HashSet::new();
    let mut stack = vec![(returned.root, certified.root)];
    while let Some((r_id, c_id)) = stack.pop() {
        if !visited.insert((r_id, c_id)) {
            continue;
        }
        if r_id >= returned.ops.len() || c_id >= certified.ops.len() {
            return false;
        }
        let ops_equal = match (returned.ops[r_id], certified.ops[c_id]) {
            (
                crate::validate::CheckedOp::StrLit(ri),
                crate::validate::CheckedOp::StrLit(ci),
            ) => str_slice(returned, ri) == str_slice(certified, ci),
            (ro, co) => ro == co,
        };
        if !ops_equal {
            return false;
        }
        let r_ch = &returned.child_indices[returned.child_indptr[r_id]..returned.child_indptr[r_id + 1]];
        let c_ch = &certified.child_indices[certified.child_indptr[c_id]..certified.child_indptr[c_id + 1]];
        if r_ch.len() != c_ch.len() {
            return false;
        }
        for (&rc, &cc) in r_ch.iter().zip(c_ch.iter()) {
            stack.push((rc, cc));
        }
    }
    true
}

/// Resolves the extraction root class and its exact frozen pre-rewriting source `OrigENode`
/// together from `frozen` and `bundle`, rejecting unbound or ambiguous default roots rather than
/// silently skipping Lean equational replay.
fn resolve_root_and_frozen_source(
    egraph: &NativeEGraph,
    frozen: &FrozenPremises,
    bundle: &NativeExtractBundle,
    root_name: Option<&str>,
) -> Result<(usize, u32), AlgebraError> {
    let class_of_enode = |in_e: u32| -> Result<usize, AlgebraError> {
        let orig = egraph.orig_enodes.get(in_e as usize).ok_or_else(|| {
            AlgebraError::ExtractionFailed(format!("frozen root enode {in_e} out of range"))
        })?;
        let ec = egraph.uf[0].find_const(orig.init_class);
        bundle.eclass_to_class[0]
            .get(ec as usize)
            .copied()
            .flatten()
            .ok_or_else(|| {
                AlgebraError::ExtractionFailed(format!(
                    "frozen root enode {in_e} eclass {ec} is not extractable"
                ))
            })
    };

    if let Some(req) = root_name {
        let in_e = frozen
            .named_roots
            .get(&(FuncId::RimeRoot, req.to_owned()))
            .copied()
            .ok_or_else(|| {
                AlgebraError::ExtractionFailed(format!(
                    "requested root {req:?} has no frozen input source"
                ))
            })?;
        let cls = class_of_enode(in_e)?;
        if bundle.root_class != Some(cls) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "requested root {req:?} frozen source class {cls} diverged from bundle root {:?}",
                bundle.root_class
            )));
        }
        return Ok((cls, in_e));
    }

    if let Some(&in_e) = frozen
        .named_roots
        .get(&(FuncId::RimeRoot, "main".to_owned()))
    {
        let cls = class_of_enode(in_e)?;
        if bundle.root_class != Some(cls) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "default root \"main\" frozen source class {cls} diverged from bundle root {:?}",
                bundle.root_class
            )));
        }
        return Ok((cls, in_e));
    }

    let root_cls = bundle.root_class.ok_or_else(|| {
        AlgebraError::ExtractionFailed("root \"main\" not found and no default bundle root".into())
    })?;
    let mut matching: Vec<u32> = Vec::new();
    for &in_e in &frozen.input_bundle_enodes {
        if class_of_enode(in_e).ok() == Some(root_cls) && !matching.contains(&in_e) {
            matching.push(in_e);
        }
    }
    match matching.as_slice() {
        [only] => Ok((root_cls, *only)),
        [] => Err(AlgebraError::ExtractionFailed(
            "unbound default extraction root: no frozen source matches selected root class".into(),
        )),
        _ => Err(AlgebraError::ExtractionFailed(
            "ambiguous default extraction root: multiple distinct frozen TermBundles share root class; specify root_name explicitly".into(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_and_validate_term(
    egraph: &NativeEGraph,
    frozen: &FrozenPremises,
    bundle: &NativeExtractBundle,
    root_cls: usize,
    chosen: &BTreeMap<usize, usize>,
    spec: &RegionPriceSpec,
    expected_override: Option<&[ExpectedRootSpec]>,
    trailing_roots: bool,
    source: SourceSpec<'_>,
    allow_uncertified: bool,
) -> Result<(CheckedDag, ReplayOutcome), AlgebraError> {
    let (dag, _) = reconstruct_native_checked_dag(egraph, bundle, root_cls, chosen)
        .map_err(AlgebraError::ExtractionFailed)?;
    let contract = build_term_contract(spec, expected_override, trailing_roots)?;
    let _ = type_term_dag(&dag, &contract).map_err(crate::validate::ValidationError::from)?;
    let replay_verdict = match certify_term_extraction_with_source(
        egraph,
        frozen,
        bundle,
        root_cls,
        chosen,
        source,
        contract,
    ) {
        Ok((stmt, _, verdict)) => {
            if !checked_dag_matches_root(&dag, &stmt.terms) {
                return Err(AlgebraError::ExtractionFailed(
                    "certified replay endpoint diverged from returned CheckedDag".into(),
                ));
            }
            ReplayOutcome::Proved(verdict)
        }
        Err(err) if allow_uncertified && is_uncertified(&err) => ReplayOutcome::Uncertified,
        Err(err) => return Err(AlgebraError::ExtractionFailed(err.to_string())),
    };
    Ok((dag, replay_verdict))
}

struct Selection {
    choices: BTreeMap<usize, usize>,
    solver_within_tol: bool,
    telemetry: VerdictTelemetry,
}

/// Exact and checked requests cross the same certificate boundary, including
/// scan chunks and cache hits. A checked request also compares the greedy DAG.
fn select_dag<P: CertPricing>(
    graph: &ExtractGraph,
    root: usize,
    greedy: ExtractionResult,
    request: Option<(bool, usize)>,
    config: NativeOracleConfig<'_>,
    pricing: &P,
    session: impl FnOnce(ExtractionResult, SparseMilpBase) -> Result<MilpSession, AlgebraError>,
) -> Result<Selection, AlgebraError> {
    let Some((checked, budget)) = request else {
        return Ok(Selection {
            choices: greedy.chosen_by_class,
            solver_within_tol: false,
            telemetry: VerdictTelemetry::default(),
        });
    };
    let mut evaluator = pricing.make_evaluator();
    let failed = PricingFailure::default();
    let greedy_cost = greedy.total_cost.clone();
    let (answer, trace) = extract_exact_dag_monotone_slice_with_trace(
        graph, root, budget, P::can_prune(&evaluator), greedy,
        |chosen, nodes, len, out| pricing.eval_partial(&mut evaluator, chosen, &nodes[..len], out),
        |chosen, nodes| failed.cost(pricing.eval_complete(chosen, nodes)),
    ).ok_or_else(|| AlgebraError::ExtractionFailed("no acyclic extraction".into()))?;
    P::failure(&evaluator)?;
    failed.checked()?;
    match answer {
        ExactExtraction::Solved(best) => {
            if checked && greedy_cost.is_dearer_than(&best.total_cost) {
                return Err(AlgebraError::GreedyDearerThanExact {
                    greedy: greedy_cost.levels[0].valued(),
                    exact: best.total_cost.levels[0].valued(),
                });
            }
            certify_globally_optimal(
                graph, root, &best.chosen_by_class, &best.total_cost,
                config.oracle.map(|o| o as &dyn MilpOracle), trace.as_ref(),
                budget, budget, pricing,
            )?.require()?;
            Ok(Selection {
                choices: best.chosen_by_class,
                solver_within_tol: true,
                telemetry: VerdictTelemetry::default(),
            })
        }
        ExactExtraction::NeedsExternalMilp { greedy_fallback, milp } => {
            let oracle = config.oracle.ok_or_else(|| AlgebraError::ExtractionFailed(
                "extraction search budget exhausted without a MILP oracle".into(),
            ))?;
            let (resolved, telemetry) = session(greedy_fallback, milp)?.solve_choices_with_oracle(
                oracle, config.options, config.cache.map(|c| c as &dyn VerdictCache),
            )?;
            Ok(Selection {
                choices: resolved.chosen_by_class,
                solver_within_tol: resolved.solver_within_tol,
                telemetry,
            })
        }
    }
}

/// Extracts, optionally checks/optimizes via pure-Rust B&B and in-process `MilpOracle`,
/// reconstructs directly into `CheckedDag`, and validates every output DAG against `price_spec`
/// through Lean-proved `validate::kernel::type_term_dag` and `validate::replay::check_cert`.
#[allow(clippy::too_many_arguments)]
pub fn native_extract_from_egraph(
    egraph: &NativeEGraph,
    frozen: &FrozenPremises,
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
    allow_uncertified: bool,
    derive_sources: Option<&[BundleElemSource]>,
    oracle_cfg: NativeOracleConfig<'_>,
) -> Result<NativeExtractedRegion, AlgebraError> {
    let facts = NativePricingFacts::from_egraph(egraph);
    let bundle = build_native_priced_term_graph(egraph, &facts, price_spec, root_name)?;
    let (root_cls, root_source) = if let Some(sources) = derive_sources {
        let cls = bundle.root_class.ok_or_else(|| {
            AlgebraError::ExtractionFailed("derive extraction bundle missing root class".into())
        })?;
        (cls, SourceSpec::DeriveBundle(sources))
    } else {
        let (cls, in_e) = resolve_root_and_frozen_source(egraph, frozen, &bundle, root_name)?;
        (cls, SourceSpec::FrozenRoot(in_e))
    };
    let carry_mode = price_spec.schedule == PriceSchedule::Carry;

    let failed = PricingFailure::default();
    let greedy = extract_greedy_dag_with(&bundle.graph, root_cls, |nodes| {
        failed.cost(price_spec.sum_nodes_to_cost(&bundle.node_works, nodes))
    });
    failed.checked()?;
    let greedy = greedy.ok_or_else(|| {
        AlgebraError::ExtractionFailed("native greedy extraction found no acyclic DAG".into())
    })?;

    let certified_global = exact || checked;
    let Selection { choices: final_choices, solver_within_tol, telemetry: verdict_telemetry } =
        select_dag(
            &bundle.graph, root_cls, greedy,
            certified_global.then_some((checked, exact_step_budget)), oracle_cfg,
            &RegionCertPricing {
                graph: &bundle.graph, region_works: &bundle.node_works,
                spec: price_spec, root_class: root_cls,
            },
            |seed, model| MilpSession::region(
                bundle.graph.clone(), bundle.node_works.clone(), price_spec.clone(),
                root_cls, (true, checked), seed.chosen_by_class, model,
            ),
        )?;
    let (final_work, final_seq_work, me, se) = sum_chosen_work(
        &bundle.graph, &bundle.node_works, &final_choices, root_cls, carry_mode,
    )?;
    let final_cost = price_spec.summed_work_to_cost(&final_work, &final_seq_work, &me, &se);
    let final_extra = reported_extra(&me, &se);

    let (dag, replay_verdict) = reconstruct_and_validate_term(
        egraph,
        frozen,
        &bundle,
        root_cls,
        &final_choices,
        price_spec,
        None,
        trailing_roots,
        root_source,
        allow_uncertified,
    )?;

    let (stable_dag, stable_replay_verdict) = if also_extract_stable && !price_spec.stable {
        let mut stable_spec = price_spec.clone();
        stable_spec.stable = true;
        let stable_bundle = build_native_priced_term_graph(egraph, &facts, &stable_spec, root_name)?;
        let (s_root, s_source) = if let Some(sources) = derive_sources {
            let cls = stable_bundle.root_class.ok_or_else(|| {
                AlgebraError::ExtractionFailed("stable derive bundle missing root class".into())
            })?;
            (cls, SourceSpec::DeriveBundle(sources))
        } else {
            let (cls, in_e) =
                resolve_root_and_frozen_source(egraph, frozen, &stable_bundle, root_name)?;
            (cls, SourceSpec::FrozenRoot(in_e))
        };
        let s_failed = PricingFailure::default();
        let s_res = extract_greedy_dag_with(&stable_bundle.graph, s_root, |nodes| {
            s_failed.cost(stable_spec.sum_nodes_to_cost(&stable_bundle.node_works, nodes))
        });
        s_failed.checked()?;
        let s_res = s_res
            .ok_or_else(|| AlgebraError::ExtractionFailed("stable greedy extraction failed".into()))?;
        let (s_dag, s_verdict) = reconstruct_and_validate_term(
            egraph,
            frozen,
            &stable_bundle,
            s_root,
            &s_res.chosen_by_class,
            &stable_spec,
            None,
            trailing_roots,
            s_source,
            allow_uncertified,
        )?;
        (Some((s_dag, s_res.total_cost)), Some(s_verdict))
    } else {
        (None, None)
    };

    let mut variants = Vec::new();
    let mut variant_replay_verdicts = Vec::new();
    if max_variants > 1 {
        let mut seen = Vec::new();
        let v_failed = PricingFailure::default();
        let extracted_variants = extract_multiple_with(&bundle.graph, root_cls, max_variants, |nodes| {
            v_failed.cost(price_spec.sum_nodes_to_cost(&bundle.node_works, nodes))
        });
        v_failed.checked()?;
        for res in extracted_variants {
            let (vdag, v_verdict) = reconstruct_and_validate_term(
                egraph,
                frozen,
                &bundle,
                root_cls,
                &res.chosen_by_class,
                price_spec,
                None,
                trailing_roots,
                root_source,
                allow_uncertified,
            )?;
            if !seen.contains(&vdag) {
                seen.push(vdag.clone());
                variants.push((vdag, res.total_cost));
                variant_replay_verdicts.push(v_verdict);
            }
        }
    }

    let mut per_root_out = Vec::new();
    let mut per_root_replay_verdicts = Vec::new();
    if per_root_variants > 0 {
        let input_root_enode = match root_source {
            SourceSpec::FrozenRoot(in_e) => in_e,
            SourceSpec::DeriveBundle(_) => {
                return Err(AlgebraError::ExtractionFailed(
                    "per-root extraction requires a frozen TermBundle input source".into(),
                ));
            }
        };
        let elem_classes = native_bundle_element_classes(&bundle, root_cls);
        let input_bundle_elems: Vec<u32> = if !elem_classes.is_empty() {
            let n = egraph.orig_enodes.get(input_root_enode as usize).ok_or_else(|| {
                AlgebraError::ExtractionFailed("frozen input root enode out of range".into())
            })?;
            if n.ctor != CtorId::TermBundle {
                return Err(AlgebraError::ExtractionFailed(
                    "per-root extraction requires a frozen TermBundle input source".into(),
                ));
            }
            let tv_id = n.orig_args.vals[0] as usize;
            let elems = egraph.term_vecs[tv_id].orig_enodes.clone();
            if elems.len() != elem_classes.len() {
                return Err(AlgebraError::ExtractionFailed(format!(
                    "frozen input TermBundle arity {} != extracted bundle arity {}",
                    elems.len(),
                    elem_classes.len()
                )));
            }
            elems
        } else {
            Vec::new()
        };
        for (idx, elem_cls) in elem_classes.into_iter().enumerate() {
            let exp_one = price_spec
                .expected_roots
                .as_ref()
                .and_then(|roots| roots.get(idx))
                .map(|r| vec![r.clone()]);
            let elem_in_enode = input_bundle_elems[idx];
            let mut elem_dags = Vec::new();
            let mut elem_verdicts = Vec::new();
            let mut seen_elem = Vec::new();
            let e_failed = PricingFailure::default();
            let extracted_elem =
                extract_multiple_with(&bundle.graph, elem_cls, per_root_variants, |nodes| {
                    e_failed.cost(price_spec.sum_nodes_to_cost(&bundle.node_works, nodes))
                });
            e_failed.checked()?;
            for res in extracted_elem {
                let (edag, e_verdict) = reconstruct_and_validate_term(
                    egraph,
                    frozen,
                    &bundle,
                    elem_cls,
                    &res.chosen_by_class,
                    price_spec,
                    exp_one.as_deref(),
                    false,
                    SourceSpec::FrozenRoot(elem_in_enode),
                    allow_uncertified,
                )?;
                if !seen_elem.contains(&edag) {
                    seen_elem.push(edag.clone());
                    elem_dags.push((edag, res.total_cost));
                    elem_verdicts.push(e_verdict);
                }
            }
            per_root_out.push(elem_dags);
            per_root_replay_verdicts.push(elem_verdicts);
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
        replay_verdict,
        stable_replay_verdict,
        variant_replay_verdicts,
        per_root_replay_verdicts,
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
        &sess.frozen,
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
        !extra_rulesets.is_empty(),
        None,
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
            &sess.frozen,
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
            !extra_rulesets.is_empty(),
            None,
            oracle_cfg,
        )?;
        results.push(extracted);
    }
    Ok((report, results))
}

/// Native traced-region pricing without rewrite saturation (replaces `price_traced_region`).
///
/// When `min_kernels > 0.0` and the extracted work carries fewer than `min_kernels` launches,
/// raises `total_work.kernels` to `min_kernels` and recomputes `total_cost` from the exact
/// accumulated extras so callers do not compute a launch floor separately.
pub fn native_price_traced_region(
    job: &TypedRegionJob,
    price_spec: &RegionPriceSpec,
    root_name: Option<&str>,
    min_kernels: f64,
) -> Result<NativeExtractedRegion, AlgebraError> {
    if !min_kernels.is_finite() || min_kernels < 0.0 {
        return Err(AlgebraError::ExtractionFailed(format!(
            "min_kernels must be finite and non-negative, got {min_kernels}"
        )));
    }
    let mut sess = NativeSession::new();
    sess.ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;
    let report = sess.saturate_term_region(&[], &[], job.equations, job.depth, job.saturation)?;
    let mut res = native_extract_from_egraph(
        &sess.egraph,
        &sess.frozen,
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
        false,
        None,
        NativeOracleConfig::default(),
    )?;
    if min_kernels > 0.0 && res.total_work.kernels < min_kernels {
        res.total_work.kernels = min_kernels;
        let (main_extra, seq_extra) = if price_spec.schedule == PriceSchedule::Carry
            && res.total_cost.levels.len() >= 4
        {
            (res.total_cost.levels[2].added, res.total_cost.levels[0].added)
        } else if let Some(lvl) = res.total_cost.levels.first() {
            (lvl.added, rime_facts::exact::ExactSum::default())
        } else {
            (
                rime_facts::exact::ExactSum::default(),
                rime_facts::exact::ExactSum::default(),
            )
        };
        res.total_cost = price_spec.summed_work_to_cost(
            &res.total_work,
            &res.total_seq_work,
            &main_extra,
            &seq_extra,
        );
    }
    Ok(res)
}

/// Native equivalence checker (replaces `check_equivalences` for `recognize.py`), verifying every
/// reported equality strictly through Lean-proved `validate::replay::check_cert` against the
/// frozen `TermContract` and independent pre-rewriting `FrozenPremises`, returning a typed
/// [`EquivalenceStatus`] so `Uncertified` and `Bounded` are never collapsed into proved equality.
pub fn native_check_equivalences(
    job: &TypedRegionJob,
    extra_rulesets: &[(&str, &CompiledRuleset)],
    pairs: &[(String, String)],
    contract: &TermContract,
) -> Result<Vec<EquivalenceStatus>, AlgebraError> {
    let mut sess = NativeSession::new();
    let _ = sess
        .ingest_region_job(job)
        .map_err(AlgebraError::ExtractionFailed)?;
    let _ = sess.saturate_term_region(
        &job.admitted_rulesets,
        extra_rulesets,
        job.equations,
        job.depth,
        job.saturation,
    )?;
    let allow_uncertified = !extra_rulesets.is_empty();
    let mut out = Vec::with_capacity(pairs.len());
    for (lhs_name, rhs_name) in pairs {
        let lhs_enode = sess
            .frozen
            .named_roots
            .get(&(FuncId::RimeRoot, lhs_name.clone()))
            .copied();
        let rhs_enode = sess
            .frozen
            .named_roots
            .get(&(FuncId::RimeRoot, rhs_name.clone()))
            .copied();
        let status = match (lhs_enode, rhs_enode) {
            (Some(lo), Some(ro)) => {
                let lc = sess.egraph.uf[0].find_const(sess.egraph.orig_enodes[lo as usize].init_class);
                let rc = sess.egraph.uf[0].find_const(sess.egraph.orig_enodes[ro as usize].init_class);
                if lc != rc {
                    EquivalenceStatus::NotEqual
                } else {
                    match certify_enode_pair(
                        &sess.egraph,
                        &sess.frozen,
                        lo,
                        ro,
                        contract.clone(),
                        true,
                    ) {
                        Ok((_, _, verdict)) if verdict.uses_assumptions() => {
                            EquivalenceStatus::Conditional {
                                level: verdict.max_level(),
                                unions: verdict.input_unions_used,
                                facts: verdict.input_facts_used,
                                rules: verdict.rule_steps,
                            }
                        }
                        Ok((_, _, verdict)) => match verdict.claim_levels.first().copied() {
                            Some(Level::Exact) => EquivalenceStatus::Exact,
                            Some(Level::Reorders) => EquivalenceStatus::Reorders,
                            Some(Level::Bounded) => EquivalenceStatus::Bounded,
                            other => {
                                return Err(AlgebraError::ExtractionFailed(format!(
                                    "unexpected Lean replay claim level {other:?} for ({lhs_name:?}, {rhs_name:?})"
                                )));
                            }
                        },
                        Err(err) if allow_uncertified && is_uncertified(&err) => {
                            EquivalenceStatus::Uncertified
                        }
                        Err(err) => {
                            return Err(AlgebraError::ExtractionFailed(format!(
                                "Lean equational replay rejected equivalence ({lhs_name:?}, {rhs_name:?}): {err}"
                            )));
                        }
                    }
                }
            }
            _ => EquivalenceStatus::NotEqual,
        };
        out.push(status);
    }
    Ok(out)
}

/// A scan proposal is sorted and replayed against the exact source and rule
/// instance. Symbolic token laws and chunk recurrences still require admission.
#[derive(Debug, Clone)]
pub struct ScanProposal {
    pub dag: CheckedDag,
    pub replay_verdict: ReplayOutcome,
}

fn scan_proposal(
    session: &NativeSession,
    bundle: &NativeExtractBundle,
    class: usize,
    choices: &BTreeMap<usize, usize>,
    name: &str,
    language: Language,
    table: &crate::egraph::cert_table::CompiledReplayTable,
) -> Result<ScanProposal, AlgebraError> {
    let (dag, _) = reconstruct_native_checked_dag(&session.egraph, bundle, class, choices)
        .map_err(AlgebraError::ExtractionFailed)?;
    let (certified, verdict) = certify_scan_extraction(
        session, table, bundle, class, choices, name, language,
    ).map_err(|e| AlgebraError::ExtractionFailed(e.to_string()))?;
    if !checked_dag_matches_root(&dag, &certified) {
        return Err(AlgebraError::ExtractionFailed("scan replay endpoint mismatch".into()));
    }
    Ok(ScanProposal { dag, replay_verdict: ReplayOutcome::Proved(verdict) })
}

/// Returns the replayed token candidates without their proof metadata.
pub fn native_derive_scan_token(
    coupled: bool,
    job: &TypedRegionJob,
    sized_hint: Option<usize>,
    root_names: &[String],
) -> Result<(SaturationReport, Vec<Option<CheckedDag>>), AlgebraError> {
    let (report, results) = native_derive_scan_token_with_replay(coupled, job, sized_hint, root_names)?;
    Ok((report, results.into_iter().map(|item| item.map(|p| p.dag)).collect()))
}

pub fn native_derive_scan_token_with_replay(
    coupled: bool,
    job: &TypedRegionJob,
    sized_hint: Option<usize>,
    root_names: &[String],
) -> Result<(SaturationReport, Vec<Option<ScanProposal>>), AlgebraError> {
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
    let table = crate::egraph::cert_table::scan_replay_table(
        &[&scan_sets[rs_key]], Level::TokenSymbolic,
    );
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
        dags.push(Some(scan_proposal(
            &sess, &bundle, cls, &res.chosen_by_class, name, Language::Token, &table,
        )?));
    }
    Ok((report, dags))
}

/// Return the selected scan after replay. Use the richer entry point for admission.
pub fn native_derive_scan_chunk(
    chunk_spec: ChunkSpec,
    price_spec: &ChunkPriceSpec,
    job: &TypedRegionJob,
    checked: bool,
    exact_step_budget: usize,
    oracle_cfg: NativeOracleConfig<'_>,
) -> Result<NativeChunkDeriveResult, AlgebraError> {
    Ok(native_derive_scan_chunk_with_replay(
        chunk_spec, price_spec, job, checked, exact_step_budget, oracle_cfg,
    )?.extraction)
}

pub fn native_derive_scan_chunk_with_replay(
    chunk_spec: ChunkSpec,
    price_spec: &ChunkPriceSpec,
    job: &TypedRegionJob,
    checked: bool,
    exact_step_budget: usize,
    oracle_cfg: NativeOracleConfig<'_>,
) -> Result<ChunkProposal, AlgebraError> {
    let mut sess = NativeSession::new();
    let mut assertions = Vec::new();
    let mut inputs = Vec::new();
    for seed in &job.seeds {
        if let TypedSeed::Set { func, args, val } = seed
            && matches!(func, FuncId::RowsOf | FuncId::ColumnsOf | FuncId::Stateful)
        {
            assertions.push((*func, args, *val));
        } else {
            inputs.push(seed.clone());
        }
    }
    sess.ingest_delta(&job.nodes, &inputs, &job.roots)
        .map_err(AlgebraError::ExtractionFailed)?;
    let sized = sess.egraph.total_rows();
    let (node_limit, iter_limit) = job.saturation.checked_limits(sized, job.depth)?;
    let extents = [
        (chunk_spec.tokens, price_spec.tokens), (chunk_spec.keys, price_spec.keys),
        (chunk_spec.values, price_spec.values), (chunk_spec.apart, price_spec.apart),
        (chunk_spec.readout_stride, price_spec.readout_stride),
    ];
    if chunk_spec.across != price_spec.across
        || chunk_spec.scalar != (price_spec.decay_keys == 1)
        || (!chunk_spec.scalar && price_spec.decay_keys != price_spec.keys)
        || price_spec.readout_stride == 0
        || !price_spec.tokens.is_multiple_of(price_spec.readout_stride)
        || extents.iter().any(|&(n, size)| usize::try_from(n) != Ok(size))
    {
        return Err(AlgebraError::ExtractionFailed("scan and pricing extents disagree".into()));
    }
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

    for (func, args, index) in assertions {
        let derived = sess.lookup_i64_nodes(func, args).map_err(AlgebraError::ExtractionFailed)?;
        if !matches!(job.nodes.get(index), Some(TypedNodeDef::Int(v)) if Some(*v) == derived) {
            return Err(AlgebraError::ExtractionFailed(format!(
                "scan {func:?} assertion disagrees with derived extents or state"
            )));
        }
    }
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

    let selected = select_dag(
        &bundle.graph, root_cls, greedy, checked.then_some((true, exact_step_budget)), oracle_cfg,
        &ChunkCertPricing {
            graph: &bundle.graph, chunk_works: &chunk_works,
            cspec: price_spec, root_class: root_cls,
        },
        |seed, model| MilpSession::new_chunk(
            bundle.graph.clone(), chunk_works.clone(), price_spec.clone(),
            root_cls, checked, seed, model,
        ),
    )?;
    let table = crate::egraph::cert_table::scan_replay_table(
        &[id_rs, sh_rs, st_rs], Level::ChunkAlgebraic,
    );
    let ScanProposal { dag, replay_verdict } = scan_proposal(
        &sess, &bundle, root_cls, &selected.choices, "root", Language::Chunk, &table,
    )?;
    let (critical_work, total_cost) = price_spec.check_dag_work_and_cost(
        &bundle.graph, &chunk_works, &selected.choices, root_cls,
    )?;
    if total_cost.levels.iter().any(|level| !level.valued().is_finite()) {
        return Err(AlgebraError::ExtractionFailed("selected scan has unresolved work".into()));
    }
    Ok(ChunkProposal {
        extraction: NativeChunkDeriveResult {
            report, dag, critical_work, verdict_telemetry: selected.telemetry,
        },
        total_cost,
        certified_global: checked,
        replay_verdict,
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
        let step_count = step_node_ids.len();
        let merge_end = step_count + merge_node_ids.len();
        if merge_end > root_node_ids.len() {
            return Err(AlgebraError::ExtractionFailed(format!(
                "step_node_ids ({step_count}) + merge_node_ids ({}) exceed root_node_ids ({})",
                merge_node_ids.len(),
                root_node_ids.len()
            )));
        }
        if &root_node_ids[..step_count] != step_node_ids
            || &root_node_ids[step_count..merge_end] != merge_node_ids
        {
            return Err(AlgebraError::ExtractionFailed(
                "step_node_ids and merge_node_ids must match their primary-root slots in root_node_ids"
                    .into(),
            ));
        }
        let root_items: Vec<(u32, u32)> = root_node_ids
            .iter()
            .map(|&id| self.term_node_class_and_enode(id))
            .collect::<Result<_, _>>()
            .map_err(AlgebraError::ExtractionFailed)?;
        let step_items: Vec<(u32, u32)> = root_items[..step_count].to_vec();
        let merge_items: Vec<(u32, u32)> = root_items[step_count..merge_end].to_vec();
        let term = builtin_term_rulesets();
        let derive = builtin_derive_rulesets();
        let walking_rs = &derive[if scaled { "rs_walking_scaled" } else { "rs_walking" }];
        let phase_distribute_rs = &derive["rs_phase_distribute"];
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
        let mut c_phase = 0u32;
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
            let rp = saturate_ruleset(&mut self.egraph, phase_distribute_rs, &mut c_phase, 1, usize::MAX, &mut buf);
            let r1 = saturate_ruleset(&mut self.egraph, decoupled_rs, &mut c_dec, 1, usize::MAX, &mut buf);
            let mut updated = rp.changed || r1.changed;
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
        step_sets.push(("phase distribute", phase_distribute_rs));
        step_sets.push((decoupled_label, decoupled_rs));
        if moments {
            step_sets.push(("moment decoupled", &derive["rs_moment_decoupled"]));
        }
        let sat_report = self.saturate_rulesets(&fact_sets, &step_sets, equations, depth, saturation)?;

        // 3. Probe step/merge part e-classes together with their defining `FactWitnessId`s and
        //    bundle them with the original frozen primary roots under `(rime_root "derive")`
        //    WITHOUT mutating `self.frozen`.
        let mut accumulating = Vec::new();
        let mut adding = Vec::new();
        let mut rescaling = Vec::new();
        let mut part_classes: Vec<u32> = Vec::new();
        let mut part_orig_enodes: Vec<u32> = Vec::new();
        let mut part_sources: Vec<BundleElemSource> = Vec::new();
        let mut part_sides: Vec<u8> = Vec::new();

        let witness_out_enode = |eg: &NativeEGraph, fw_id: u32, func: FuncId| -> Result<u32, AlgebraError> {
            eg.fact_witnesses
                .get(fw_id as usize)
                .and_then(|rec| rec.orig_out)
                .map(|v| v as u32)
                .ok_or_else(|| {
                    AlgebraError::ExtractionFailed(format!(
                        "missing output enode on defining {func:?} witness {fw_id}"
                    ))
                })
        };

        for (idx, &(sh, step_orig_enode)) in step_items.iter().enumerate() {
            if let Some((weighed_ec, weighed_fw)) = self
                .lookup_eq_class_with_witness(FuncId::Weighed, &[TypedArg::Term(sh)])
                .map_err(AlgebraError::ExtractionFailed)?
            {
                accumulating.push(idx);
                if let Some((resc_ec, resc_fw)) = self
                    .lookup_eq_class_with_witness(FuncId::RescaledBy, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                {
                    rescaling.push(idx);
                    part_classes.push(resc_ec);
                    part_orig_enodes.push(witness_out_enode(
                        &self.egraph,
                        resc_fw,
                        FuncId::RescaledBy,
                    )?);
                    part_sources.push(BundleElemSource::DerivedHelper {
                        func: FuncId::RescaledBy,
                        caller_arg_enode: step_orig_enode,
                        witness_id: resc_fw,
                    });
                    part_sides.push(0b01);
                }
                let (weighted_ec, weighted_fw) = self
                    .lookup_eq_class_with_witness(FuncId::Weighted, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("weighed step missing weighted term".into())
                    })?;
                part_classes.push(weighed_ec);
                part_orig_enodes.push(witness_out_enode(
                    &self.egraph,
                    weighed_fw,
                    FuncId::Weighed,
                )?);
                part_sources.push(BundleElemSource::DerivedHelper {
                    func: FuncId::Weighed,
                    caller_arg_enode: step_orig_enode,
                    witness_id: weighed_fw,
                });
                part_sides.push(0b01);
                part_classes.push(weighted_ec);
                part_orig_enodes.push(witness_out_enode(
                    &self.egraph,
                    weighted_fw,
                    FuncId::Weighted,
                )?);
                part_sources.push(BundleElemSource::DerivedHelper {
                    func: FuncId::Weighted,
                    caller_arg_enode: step_orig_enode,
                    witness_id: weighted_fw,
                });
                part_sides.push(0b01);
            } else if let Some((summand_ec, summand_fw)) = self
                .lookup_eq_class_with_witness(FuncId::Summand, &[TypedArg::Term(sh)])
                .map_err(AlgebraError::ExtractionFailed)?
            {
                adding.push(idx);
                let (resc_ec, resc_fw) = self
                    .lookup_eq_class_with_witness(FuncId::RescaledBy, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("summand step missing rescaled_by term".into())
                    })?;
                let (summed_ec, summed_fw) = self
                    .lookup_eq_class_with_witness(FuncId::SummedTerms, &[TypedArg::Term(sh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("summand step missing summed_terms".into())
                    })?;
                part_classes.push(resc_ec);
                part_orig_enodes.push(witness_out_enode(
                    &self.egraph,
                    resc_fw,
                    FuncId::RescaledBy,
                )?);
                part_sources.push(BundleElemSource::DerivedHelper {
                    func: FuncId::RescaledBy,
                    caller_arg_enode: step_orig_enode,
                    witness_id: resc_fw,
                });
                part_sides.push(0b01);
                part_classes.push(summand_ec);
                part_orig_enodes.push(witness_out_enode(
                    &self.egraph,
                    summand_fw,
                    FuncId::Summand,
                )?);
                part_sources.push(BundleElemSource::DerivedHelper {
                    func: FuncId::Summand,
                    caller_arg_enode: step_orig_enode,
                    witness_id: summand_fw,
                });
                part_sides.push(0b01);
                part_classes.push(summed_ec);
                part_orig_enodes.push(witness_out_enode(
                    &self.egraph,
                    summed_fw,
                    FuncId::SummedTerms,
                )?);
                part_sources.push(BundleElemSource::DerivedHelper {
                    func: FuncId::SummedTerms,
                    caller_arg_enode: step_orig_enode,
                    witness_id: summed_fw,
                });
                part_sides.push(0b01);
            }
        }

        let mut merging = Vec::new();
        for (idx, &(mh, merge_orig_enode)) in merge_items.iter().enumerate() {
            if let Some((mf_ec, mf_fw)) = self
                .lookup_eq_class_with_witness(FuncId::MergeFactors, &[TypedArg::Term(mh)])
                .map_err(AlgebraError::ExtractionFailed)?
            {
                merging.push(idx);
                let (ms_ec, ms_fw) = self
                    .lookup_eq_class_with_witness(FuncId::MergeSecond, &[TypedArg::Term(mh)])
                    .map_err(AlgebraError::ExtractionFailed)?
                    .ok_or_else(|| {
                        AlgebraError::ExtractionFailed("merge missing merge_second term".into())
                    })?;
                part_classes.push(mf_ec);
                part_orig_enodes.push(witness_out_enode(
                    &self.egraph,
                    mf_fw,
                    FuncId::MergeFactors,
                )?);
                part_sources.push(BundleElemSource::DerivedHelper {
                    func: FuncId::MergeFactors,
                    caller_arg_enode: merge_orig_enode,
                    witness_id: mf_fw,
                });
                part_sides.push(0b11);
                part_classes.push(ms_ec);
                part_orig_enodes.push(witness_out_enode(
                    &self.egraph,
                    ms_fw,
                    FuncId::MergeSecond,
                )?);
                part_sources.push(BundleElemSource::DerivedHelper {
                    func: FuncId::MergeSecond,
                    caller_arg_enode: merge_orig_enode,
                    witness_id: ms_fw,
                });
                part_sides.push(0b11);
            }
        }

        let total_elems = root_items.len() + part_classes.len();
        let mut all_classes: Vec<u32> = Vec::with_capacity(total_elems);
        let mut all_orig_enodes: Vec<u32> = Vec::with_capacity(total_elems);
        let mut bundle_sources: Vec<BundleElemSource> = Vec::with_capacity(total_elems);
        let mut allowed_sides: Vec<u8> = Vec::with_capacity(total_elems);
        let step_count = step_items.len();
        let merge_end = step_count + merge_items.len();
        for (idx, &(h, orig_enode)) in root_items.iter().enumerate() {
            all_classes.push(self.egraph.uf[0].find_const(h));
            all_orig_enodes.push(orig_enode);
            bundle_sources.push(BundleElemSource::FrozenRoot(orig_enode));
            allowed_sides.push(if idx >= step_count && idx < merge_end {
                0b11
            } else {
                0b01
            });
        }
        all_classes.extend_from_slice(&part_classes);
        all_orig_enodes.extend_from_slice(&part_orig_enodes);
        bundle_sources.extend_from_slice(&part_sources);
        allowed_sides.extend_from_slice(&part_sides);

        let (canon_tv, orig_tv) = self
            .egraph
            .intern_term_vec_preserving_origin(all_classes, all_orig_enodes);
        let (bundle_ec, bundle_enode, _) = self.egraph.add_ctor_preserving_origin(
            CtorId::TermBundle,
            &[canon_tv as Val],
            &[orig_tv as Val],
        );
        let derive_name_id = self.egraph.intern_str("derive") as Val;
        self.egraph.set_func(
            FuncId::RimeRoot,
            &[derive_name_id],
            &[derive_name_id],
            bundle_ec as Val,
            bundle_enode as Val,
            FactWitness::InputSeed { seed_idx: u32::MAX },
        );

        let mut derive_spec = price_spec.clone();
        derive_spec.allowed_state_sides = Some(allowed_sides);
        let extraction = native_extract_from_egraph(
            &self.egraph,
            &self.frozen,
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
            !extra_rulesets.is_empty(),
            Some(&bundle_sources),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Expr, RuleSpec};
    use crate::egraph::compile::compile_runtime_native_ruleset;
    use crate::engine::DEFAULT_SATURATION;
    use crate::pricing::{
        LeafPriceInfo, ParamPriceInfo, PriceSchedule, RegionPriceSpec, ShapedParamKind,
    };
    use crate::validate::kernel::{Aval, DtypeInfo, DtypeKind};
    use rime_facts::catalog::target_by_generation;
    use rime_facts::op_work::FormsTable;
    use rime_facts::work::PricedTarget;

    fn test_price_spec(num_leaves: usize, params: Vec<ParamPriceInfo>) -> RegionPriceSpec {
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let leaves = (0..num_leaves)
            .map(|i| {
                (
                    i as i64,
                    LeafPriceInfo {
                        shape: vec![16],
                        dtype: "float32".into(),
                        itemsize_override: None,
                        outside_work: None,
                    },
                )
            })
            .collect();
        RegionPriceSpec {
            target,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: true,
            forms_table: FormsTable::None,
            leaves,
            params,
            literals: Some(Vec::new()),
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        }
    }

    #[test]
    fn calibrated_shared_dag_beats_the_separate_greedy_incumbent() {
        use crate::pricing::RegionRawWorkEvaluator;
        use crate::extract::extract_exact_dag_monotone_slice;
        for scale in [0.75, 1.0, 1.5] {
            let mut spec = test_price_spec(0, vec![]);
            spec.target = spec.target.with_fused_scale(scale).unwrap();
            let mut graph = crate::extract::ExtractGraph::new(4, 2);
            let mut works = Vec::new();
            for (class, children, n) in [
                (0, vec![1, 2], 0.0), (1, vec![], 7.0), (1, vec![3], 1.0),
                (2, vec![], 7.0), (2, vec![3], 1.0), (3, vec![], 10.0),
            ] {
                let work = Work { operations: n * 1e9, ..Work::default() };
                let extra = if class == 0 { 1e-7 } else { 0.0 };
                graph.add_node(class, "node", children, spec.work_to_cost(&work, extra, false)).unwrap();
                works.push((work, false, extra));
            }
            let price = |ids: &[usize]| spec.sum_nodes_to_cost(&works, ids).unwrap();
            let greedy = extract_greedy_dag_with(&graph, 0, price).unwrap();
            assert_eq!(greedy.chosen_nodes, [0, 1, 3]);
            let mut evaluator = RegionRawWorkEvaluator::new(&spec, &works);
            let ExactExtraction::Solved(winner) = extract_exact_dag_monotone_slice(
                &graph, 0, 1000, evaluator.can_prune(), greedy.clone(),
                |_, nodes, len, out| evaluator.eval_into(&nodes[..len], out), |_, nodes| price(nodes),
            ).unwrap() else { panic!() };
            assert_eq!(winner.chosen_nodes, [0, 2, 4, 5]);
            assert_eq!(winner.total_cost, price(&[0, 2, 4, 5]));
            let pricing = RegionCertPricing { graph: &graph, region_works: &works, spec: &spec, root_class: 0 };
            for (candidate, expected) in [(&greedy, false), (&winner, true)] {
                let verdict = certify_globally_optimal(
                    &graph, 0, &candidate.chosen_by_class, &candidate.total_cost,
                    None, None, 1000, 1000, &pricing,
                ).unwrap();
                assert_eq!(verdict == crate::milp::Optimality::Certified, expected);
            }
        }
    }

    #[test]
    fn carry_prices_registered_ops_downstream_of_a_declared_state_leaf() {
        let mut spec = test_price_spec(1, vec![ParamPriceInfo::test_binding("exp", Some(("unary", "exp")))]);
        spec.schedule = PriceSchedule::Carry;
        let job = TypedRegionJob {
            nodes: vec![
                TypedNodeDef::Int(0), TypedNodeDef::Int(1),
                TypedNodeDef::Str("exp".into()),
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] },
                TypedNodeDef::Ctor { ctor: CtorId::TermUnary, children: vec![3, 2, 0] },
                TypedNodeDef::Ctor { ctor: CtorId::TermUnary, children: vec![4, 2, 0] },
            ],
            seeds: vec![TypedSeed::Set { func: FuncId::Reads, args: vec![3], val: 1 }],
            roots: vec![("main".into(), 5)],
            equations: 2, depth: 2, admitted_rulesets: vec![],
            saturation: DEFAULT_SATURATION,
        };
        let price = |spec: &RegionPriceSpec| native_price_traced_region(&job, spec, Some("main"), 0.0);
        let priced = price(&spec).unwrap();
        assert!(priced.total_seq_work.exponentials > 0.0);
        assert!(priced.total_cost.levels[0].valued() > 0.0);
        assert_eq!(priced.total_work.exponentials, 0.0);
        spec.params[0].prim_name = "optimization_barrier".into();
        assert!(price(&spec).is_err());
    }

    #[test]
    fn frozen_dot_types_determine_work_without_matching_hints() {
        let mut spec = test_price_spec(2, vec![ParamPriceInfo {
            prim_name: "dot_general".into(),
            product: Some(crate::pricing::ProductParamInfo {
                lhs_contracted: vec![1], rhs_contracted: vec![0],
                lhs_batch: vec![], rhs_batch: vec![],
                lhs_dtype: "bfloat16".into(), rhs_dtype: "bfloat16".into(),
                made_dtype: "bfloat16".into(), dot_arith: None, dot_tpu_preset: None,
                precision_names: vec!["default".into()], asks_default: true,
            }),
            registered_op: None, op_checked: false, reduce_axes: vec![],
            convert_new_dtype: None, reduce_precision_bits: None, int_pow_exponent: None,
            shaped_kind: ShapedParamKind::Other, shaped_dims: vec![], shaped_axes: vec![],
        }]);
        for (index, leaf) in &mut spec.leaves {
            leaf.dtype = "bfloat16".into();
            leaf.shape = if *index == 0 { vec![32, 64] } else { vec![64, 128] };
        }
        spec.expected_roots = Some(vec![(Some(vec![32, 128]), Some("bfloat16".into()))]);
        let mut job = TypedRegionJob {
            nodes: vec![
                TypedNodeDef::Int(0), TypedNodeDef::Int(1),
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] },
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![1] },
                TypedNodeDef::Ctor { ctor: CtorId::TermDot, children: vec![2, 3, 0] },
                TypedNodeDef::IntVec(vec![32, 32]),
            ],
            roots: vec![("main".into(), 4)],
            equations: 1, depth: 1, admitted_rulesets: vec![], seeds: vec![],
            saturation: DEFAULT_SATURATION,
        };
        let priced = native_price_traced_region(&job, &spec, Some("main"), 0.0).unwrap();
        assert_eq!(priced.total_work.kernels, 1.0);
        assert_eq!(priced.total_work.flops, 2.0 * 32.0 * 64.0 * 128.0);
        assert_eq!(priced.total_work.shared_bytes, 2.0 * (32.0 + 128.0) * 64.0);
        job.seeds.push(TypedSeed::Set { func: FuncId::Shape, args: vec![2], val: 5 });
        assert!(native_price_traced_region(&job, &spec, Some("main"), 0.0).is_err());
    }

    #[test]
    fn named_nonrepresentative_source_after_input_union_produces_reorders_not_exact_self_proof() {
        // Leaf 0 (`a`) and Leaf 1 (`b`) are unioned via an InputUnion (making `a` the class
        // representative). The named root `"main"` binds the NON-representative `b`. Extraction
        // selects `a` (or `b`), and when `a` is chosen (lower cost or lower enode id), replay
        // MUST prove `b ≈ a` at `Level::Reorders` using InputUnion[0], never `Refl(a)` (`Exact`).
        let mut spec = test_price_spec(2, Vec::new());
        // Make Leaf 0 cheaper than Leaf 1 so extraction deterministically chooses Leaf 0 (`a`).
        spec.leaves.get_mut(&1).unwrap().outside_work = Some(Work {
            flops: 1_000_000.0,
            ..Work::default()
        });
        let job = TypedRegionJob {
            nodes: vec![
                TypedNodeDef::Int(0),                                        // 0
                TypedNodeDef::Int(1),                                        // 1
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] }, // 2: a (rep)
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![1] }, // 3: b (non-rep)
                TypedNodeDef::TermVec(vec![3]),                              // 4: [b]
                TypedNodeDef::Ctor { ctor: CtorId::TermBundle, children: vec![4] }, // 5: bundle([b])
            ],
            seeds: vec![TypedSeed::Union { lhs: 2, rhs: 3 }],
            roots: vec![("main".into(), 3), ("bundled".into(), 5), ("lhs".into(), 2)],
            equations: 2,
            depth: 1,
            admitted_rulesets: Vec::new(),
            saturation: DEFAULT_SATURATION,
        };
        let status = native_check_equivalences(
            &job, &[], &[("main".into(), "lhs".into())], &build_term_contract(&spec, None, true).unwrap(),
        ).unwrap();
        assert!(matches!(status.as_slice(), [EquivalenceStatus::Conditional {
            level: Level::Reorders, unions: 1, ..
        }]));
        assert!(!status[0].is_proved_unconditional());
        for root in ["main", "bundled"] {
            let res = native_saturate_and_extract_region_full(
                &job,
                &[],
                &spec,
                Some(root),
                false,
                false,
                false,
                None,
                false,
                0,
                1,
                0,
                NativeOracleConfig::default(),
            )
            .expect("extraction must succeed");
            assert!(!res.replay_verdict.is_proved_unconditional());
            match res.replay_verdict {
                ReplayOutcome::Proved(v) => {
                    assert_eq!(v.claim_levels, vec![Level::Reorders]);
                    assert_eq!(v.input_unions_used, 1);
                }
                ReplayOutcome::Uncertified => panic!("expected Proved(Reorders), got Uncertified"),
            }
        }
    }

    #[test]
    fn default_root_none_certifies_single_bundle_named_other() {
        let spec = test_price_spec(1, Vec::new());
        let job = TypedRegionJob {
            nodes: vec![
                TypedNodeDef::Int(0),                                        // 0
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] }, // 1
                TypedNodeDef::TermVec(vec![1]),                              // 2
                TypedNodeDef::Ctor { ctor: CtorId::TermBundle, children: vec![2] }, // 3
            ],
            seeds: Vec::new(),
            roots: vec![("other".into(), 3)],
            equations: 1,
            depth: 1,
            admitted_rulesets: Vec::new(),
            saturation: DEFAULT_SATURATION,
        };
        let res = native_saturate_and_extract_region_full(
            &job,
            &[],
            &spec,
            None,
            false,
            false,
            false,
            None,
            false,
            0,
            1,
            2,
            NativeOracleConfig::default(),
        )
        .expect("default root_name=None with single non-main bundle must run full Lean replay");
        assert_eq!(res.replay_verdict.status_str(), "exact");
        assert!(res.replay_verdict.is_proved_unconditional());
        assert_eq!(res.per_root_replay_verdicts.len(), 1);
        assert_eq!(res.per_root_replay_verdicts[0][0].status_str(), "exact");
    }

    #[test]
    fn scan_proposals_bind_the_frozen_source_and_replay_the_selected_root() {
        let job = TypedRegionJob {
            nodes: vec![
                TypedNodeDef::Int(0),
                TypedNodeDef::Ctor { ctor: CtorId::TokenValue, children: vec![0] },
                TypedNodeDef::Ctor { ctor: CtorId::TokenState, children: vec![] },
                TypedNodeDef::Ctor { ctor: CtorId::TokenApplied, children: vec![2, 1] },
                TypedNodeDef::Ctor { ctor: CtorId::FormOf, children: vec![3] },
            ],
            roots: vec![("read".into(), 4)],
            seeds: vec![],
            equations: 4,
            depth: 3,
            admitted_rulesets: vec![],
            saturation: DEFAULT_SATURATION,
        };
        let (_, proposals) = native_derive_scan_token_with_replay(
            false, &job, None, &["read".into()],
        ).unwrap();
        let proposal = proposals[0].as_ref().unwrap();
        assert_eq!(proposal.dag.ops[proposal.dag.root], crate::validate::CheckedOp::AffineApplied);
        assert!(proposal.replay_verdict.requires_numerical_check());
        let ReplayOutcome::Proved(v) = &proposal.replay_verdict else { panic!() };
        assert_eq!(v.claim_levels, vec![Level::TokenSymbolic]);
        assert!(v.rule_steps > 0);
    }

    #[test]
    fn native_check_equivalences_separates_uncertified_from_proved_equality() {
        let spec = RuleSpec::rewrite(
            Expr::call("TermLeaf", vec![Expr::int(0)]),
            Expr::call("TermLeaf", vec![Expr::int(1)]),
            vec![],
        );
        let runtime_rs =
            compile_runtime_native_ruleset("rs_runtime_eq_test", &[(spec, BTreeMap::new())])
                .expect("compile runtime rule");
        let job = TypedRegionJob {
            nodes: vec![
                TypedNodeDef::Int(0),
                TypedNodeDef::Int(1),
                TypedNodeDef::Int(2),
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] }, // 3: a
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![1] }, // 4: b
                TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![2] }, // 5: c
            ],
            seeds: Vec::new(),
            roots: vec![("a".into(), 3), ("b".into(), 4), ("c".into(), 5)],
            equations: 2,
            depth: 1,
            admitted_rulesets: Vec::new(),
            saturation: DEFAULT_SATURATION,
        };
        let contract = TermContract {
            dtypes: vec![DtypeInfo { kind: DtypeKind::Float, bits: 32, real: 0 }],
            bool_dtype: 0,
            leaves: (0..3).map(|_| Aval { dims: vec![16], dtype: 0 }).collect(),
            literals: Vec::new(),
            states: Vec::new(),
            params: Vec::new(),
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: false,
            root_sides: None,
        };
        let out = native_check_equivalences(
            &job,
            &[("runtime", &runtime_rs)],
            &[
                ("a".into(), "a".into()),
                ("a".into(), "b".into()),
                ("a".into(), "c".into()),
            ],
            &contract,
        )
        .expect("check_equivalences must return typed statuses");
        assert_eq!(
            out,
            vec![
                EquivalenceStatus::Exact,
                EquivalenceStatus::Uncertified,
                EquivalenceStatus::NotEqual,
            ]
        );
        assert!(out[0].is_proved_unconditional());
        assert!(!out[1].is_proved_unconditional());
        assert!(!out[2].is_proved_unconditional());
    }

    #[test]
    fn deep_unary_chain_extraction_and_lean_replay_runs_iteratively_without_stack_overflow() {
        // 800-node deep unary chain `exp(exp(...exp(leaf)...))` executed on a tight 512 KiB
        // thread stack with an InputUnion at the leaf forcing congruence across all 800 levels
        // through the full extraction + Lean replay path. Any recursive emit/congruence walker
        // overflows this stack, while the iterative postorder implementation stays O(1) stack.
        const DEPTH: usize = 800;
        let _ = crate::egraph::compile::builtin_term_rulesets();
        let _ = crate::egraph::compile::builtin_derive_rulesets();
        let handle = std::thread::Builder::new()
            .name("deep-unary-chain".into())
            .stack_size(512 * 1024)
            .spawn(move || {
                let params = vec![
                    ParamPriceInfo::test_binding("add", Some(("binary", "add"))),
                    ParamPriceInfo::test_binding("exp", Some(("unary", "exp"))),
                ];
                let mut spec = test_price_spec(2, params);
                spec.leaves.get_mut(&1).unwrap().outside_work = Some(Work {
                    flops: 1_000_000.0,
                    ..Work::default()
                });
                let mut nodes = vec![
                    TypedNodeDef::Int(0),                                        // 0
                    TypedNodeDef::Int(1),                                        // 1
                    TypedNodeDef::Str("exp".into()),                             // 2
                    TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] }, // 3: cheap leaf
                    TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![1] }, // 4: dear leaf
                ];
                let mut cur_dear = 4usize;
                for _ in 0..DEPTH {
                    let next_idx = nodes.len();
                    nodes.push(TypedNodeDef::Ctor {
                        ctor: CtorId::TermUnary,
                        children: vec![cur_dear, 2, 1],
                    });
                    cur_dear = next_idx;
                }
                let mut cur_cheap = 3usize;
                for _ in 0..DEPTH {
                    let next_idx = nodes.len();
                    nodes.push(TypedNodeDef::Ctor {
                        ctor: CtorId::TermUnary,
                        children: vec![cur_cheap, 2, 1],
                    });
                    cur_cheap = next_idx;
                }
                let tv_idx = nodes.len();
                nodes.push(TypedNodeDef::TermVec(vec![cur_dear]));
                let bundle_idx = nodes.len();
                nodes.push(TypedNodeDef::Ctor {
                    ctor: CtorId::TermBundle,
                    children: vec![tv_idx],
                });
                let job = TypedRegionJob {
                    nodes,
                    seeds: vec![TypedSeed::Union { lhs: 3, rhs: 4 }],
                    roots: vec![("main".into(), bundle_idx)],
                    equations: DEPTH + 2,
                    depth: DEPTH + 2,
                    admitted_rulesets: Vec::new(),
                    saturation: DEFAULT_SATURATION,
                };
                let res = native_saturate_and_extract_region_full(
                    &job,
                    &[],
                    &spec,
                    Some("main"),
                    false,
                    false,
                    false,
                    None,
                    false,
                    0,
                    1,
                    0,
                    NativeOracleConfig::default(),
                )
                .expect("800-deep chain must extract and pass Lean replay iteratively on 512 KiB stack");
                match res.replay_verdict {
                    ReplayOutcome::Proved(v) => {
                        assert_eq!(v.claim_levels, vec![Level::Reorders]);
                        assert_eq!(v.input_unions_used, 1);
                        assert!(v.step_count >= DEPTH);
                    }
                    ReplayOutcome::Uncertified => panic!("expected Proved(Reorders) on deep chain"),
                }
            })
            .expect("spawn deep-unary-chain thread");
        handle.join().expect("deep-unary-chain thread panicked");
    }

    #[test]
    fn incremental_ingest_delta_preserves_distinct_caller_ctor_and_termvec_origins() {
        // Delta 1: ingest leaves a(0), b(1), neg(a), TermVec([a]), and Reorders InputUnion a ~ b.
        // Delta 2: ingest neg(b) and TermVec([b]) as a new named source `"second"`.
        // Canonical hit must NOT reuse neg(a)'s OrigENode or TermVec([a])'s elements: replay must
        // keep source = neg(b) (child = leaf 1) and prove Reorders (never Exact by reflexivity).
        let mut sess = NativeSession::new();
        let delta1_nodes = vec![
            TypedNodeDef::Int(0),                                            // 0: leaf idx a
            TypedNodeDef::Int(1),                                            // 1: leaf idx b
            TypedNodeDef::Str("neg".into()),                                 // 2: "neg"
            TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![0] }, // 3: a
            TypedNodeDef::Ctor { ctor: CtorId::TermLeaf, children: vec![1] }, // 4: b
            TypedNodeDef::Ctor {
                ctor: CtorId::TermUnary,
                children: vec![3, 2, 0],
            }, // 5: neg(a)
            TypedNodeDef::TermVec(vec![5]),                                  // 6: [neg(a)]
            TypedNodeDef::Ctor {
                ctor: CtorId::TermBundle,
                children: vec![6],
            }, // 7: bundle([neg(a)])
        ];
        let delta1_seeds = vec![TypedSeed::Union { lhs: 3, rhs: 4 }];
        let r1 = sess
            .ingest_delta(&delta1_nodes, &delta1_seeds, &[("first".into(), 7)])
            .expect("delta 1 ingest");
        let (_, first_bundle_e) = r1["first"];
        let (_, a_e) = sess.node_class_and_enode(3).unwrap();
        let (_, b_e) = sess.node_class_and_enode(4).unwrap();
        let (_, neg_a_e) = sess.node_class_and_enode(5).unwrap();

        // Delta 2: bind neg(b) under a new named root `"second"`.
        let delta2_nodes = vec![
            TypedNodeDef::Ctor {
                ctor: CtorId::TermUnary,
                children: vec![4, 2, 0],
            }, // 8: neg(b)
            TypedNodeDef::TermVec(vec![8]),                                  // 9: [neg(b)]
            TypedNodeDef::Ctor {
                ctor: CtorId::TermBundle,
                children: vec![9],
            }, // 10: bundle([neg(b)])
        ];
        let r2 = sess
            .ingest_delta(&delta2_nodes, &[], &[("second".into(), 10)])
            .expect("delta 2 ingest");
        let (_, second_bundle_e) = r2["second"];
        let (_, neg_b_e) = sess.node_class_and_enode(8).unwrap();

        assert_ne!(neg_b_e, neg_a_e, "neg(b) must keep a distinct OrigENode from neg(a)");
        assert_eq!(sess.egraph.orig_enodes[neg_a_e as usize].orig_args.vals[0] as u32, a_e);
        assert_eq!(sess.egraph.orig_enodes[neg_b_e as usize].orig_args.vals[0] as u32, b_e);
        assert_ne!(second_bundle_e, first_bundle_e, "bundle([neg(b)]) must stay distinct from bundle([neg(a)])");
        let tv_first = sess.egraph.orig_enodes[first_bundle_e as usize].orig_args.vals[0] as usize;
        let tv_second = sess.egraph.orig_enodes[second_bundle_e as usize].orig_args.vals[0] as usize;
        assert_ne!(tv_second, tv_first, "TermVec([neg(b)]) must keep its own origin ID");
        assert_eq!(sess.egraph.term_vecs[tv_first].orig_enodes, vec![neg_a_e]);
        assert_eq!(sess.egraph.term_vecs[tv_second].orig_enodes, vec![neg_b_e]);

        // Price leaf b as dearer than leaf a so extraction from `"second"` picks neg(a).
        let params = vec![ParamPriceInfo::test_binding("neg", Some(("unary", "neg")))];
        let mut spec = test_price_spec(2, params);
        spec.leaves.get_mut(&1).unwrap().outside_work = Some(Work {
            flops: 1_000_000.0,
            ..Work::default()
        });
        let facts = NativePricingFacts::from_egraph(&sess.egraph);
        let bundle =
            build_native_priced_term_graph(&sess.egraph, &facts, &spec, Some("second")).unwrap();
        let (root_cls, in_root_e) =
            resolve_root_and_frozen_source(&sess.egraph, &sess.frozen, &bundle, Some("second"))
                .unwrap();
        assert_eq!(in_root_e, second_bundle_e);
        let greedy = extract_greedy_dag_with(&bundle.graph, root_cls, |nodes| {
            spec.sum_nodes_to_cost(&bundle.node_works, nodes).unwrap()
        })
        .expect("greedy extraction");
        let contract = build_term_contract(&spec, None, false).unwrap();
        let (stmt, _, verdict) = certify_term_extraction_with_source(
            &sess.egraph,
            &sess.frozen,
            &bundle,
            root_cls,
            &greedy.chosen_by_class,
            SourceSpec::FrozenRoot(in_root_e),
            contract,
        )
        .expect("certify second named root");

        // Verify actual claim source is neg(leaf(1)) = neg(b), extracted is neg(leaf(0)) = neg(a),
        // and replay proves Reorders (not Exact by reflexivity).
        assert_eq!(stmt.claims.len(), 1);
        let src_id = stmt.claims[0].source;
        let ext_id = stmt.claims[0].extracted;
        assert_eq!(
            stmt.terms.ops[src_id],
            crate::validate::CheckedOp::TermUnary(crate::validate::kernel::UnaryPrim::Neg)
        );
        let src_child = stmt.terms.child_indices[stmt.terms.child_indptr[src_id]];
        assert_eq!(stmt.terms.ops[src_child], crate::validate::CheckedOp::TermLeaf);
        let src_leaf_idx = stmt.terms.child_indices[stmt.terms.child_indptr[src_child]];
        assert_eq!(stmt.terms.ops[src_leaf_idx], crate::validate::CheckedOp::IntLit(1));

        let ext_child = stmt.terms.child_indices[stmt.terms.child_indptr[ext_id]];
        assert_eq!(stmt.terms.ops[ext_child], crate::validate::CheckedOp::TermLeaf);
        let ext_leaf_idx = stmt.terms.child_indices[stmt.terms.child_indptr[ext_child]];
        assert_eq!(stmt.terms.ops[ext_leaf_idx], crate::validate::CheckedOp::IntLit(0));

        assert_eq!(verdict.claim_levels, vec![Level::Reorders]);
        assert_eq!(verdict.input_unions_used, 1);

        // Public Rust API (`intern_node` with pre-union handle `b`, `intern_term_vec_from_enodes`,
        // and `intern_node_from_origins`) preserves `neg(b)`'s exact concrete origin through full
        // extraction and Lean replay even after `neg(a) ~ neg(b)`.
        let (_, b_cls_raw) = (b_e, 1u32);
        let (interned_neg_b_cls, interned_neg_b) = sess
            .intern_node(
                CtorId::TermUnary,
                &[
                    TypedArg::Term(b_cls_raw),
                    TypedArg::Str("neg".into()),
                    TypedArg::Int(0),
                ],
            )
            .expect("intern_node neg(b)");
        assert_ne!(interned_neg_b, neg_a_e);
        assert_eq!(
            sess.egraph.orig_enodes[interned_neg_b as usize].orig_args.vals[0] as u32,
            b_e
        );
        assert_eq!(
            sess.egraph.uf[0].find_const(interned_neg_b_cls),
            sess.egraph.uf[0].find_const(sess.node_eclass(5).unwrap())
        );
        // Keep the direct `TypedArg::TermVec([b_cls_raw])` ingestion path covered alongside
        // concrete-origin nested composition.
        let (_, direct_tv_bundle) = sess
            .intern_node(CtorId::TermBundle, &[TypedArg::TermVec(vec![b_cls_raw])])
            .expect("intern_node bundle([b])");
        let direct_tv_id =
            sess.egraph.orig_enodes[direct_tv_bundle as usize].orig_args.vals[0] as usize;
        assert_eq!(sess.egraph.term_vecs[direct_tv_id].orig_enodes, vec![b_e]);

        let (_, orig_tv_nested) = sess
            .intern_term_vec_from_enodes(&[interned_neg_b])
            .expect("intern_term_vec_from_enodes([neg(b)])");
        let (nested_cls, nested_bundle_e) = sess
            .intern_node_from_origins(CtorId::TermBundle, &[orig_tv_nested as Val])
            .expect("intern_node_from_origins TermBundle([neg(b)])");
        sess.bind_named_root_enode(
            FuncId::RimeRoot,
            "third",
            crate::schema::Sort::Term,
            nested_cls,
            nested_bundle_e,
        )
        .unwrap();
        let nested_facts = NativePricingFacts::from_egraph(&sess.egraph);
        let nested_bundle =
            build_native_priced_term_graph(&sess.egraph, &nested_facts, &spec, Some("third"))
                .unwrap();
        let (n_root_cls, n_in_root_e) = resolve_root_and_frozen_source(
            &sess.egraph,
            &sess.frozen,
            &nested_bundle,
            Some("third"),
        )
        .unwrap();
        assert_eq!(n_in_root_e, nested_bundle_e);
        let n_greedy = extract_greedy_dag_with(&nested_bundle.graph, n_root_cls, |nodes| {
            spec.sum_nodes_to_cost(&nested_bundle.node_works, nodes)
                .unwrap()
        })
        .expect("greedy extraction for nested bundle");
        let n_contract = build_term_contract(&spec, None, false).unwrap();
        let (n_stmt, _, n_verdict) = certify_term_extraction_with_source(
            &sess.egraph,
            &sess.frozen,
            &nested_bundle,
            n_root_cls,
            &n_greedy.chosen_by_class,
            SourceSpec::FrozenRoot(n_in_root_e),
            n_contract,
        )
        .expect("certify nested third named root");
        let n_src_id = n_stmt.claims[0].source;
        let n_src_child = n_stmt.terms.child_indices[n_stmt.terms.child_indptr[n_src_id]];
        let n_src_leaf = n_stmt.terms.child_indices[n_stmt.terms.child_indptr[n_src_child]];
        assert_eq!(n_stmt.terms.ops[n_src_leaf], crate::validate::CheckedOp::IntLit(1));
        assert_eq!(n_verdict.claim_levels, vec![Level::Reorders]);
        assert_eq!(n_verdict.input_unions_used, 1);

        // `intern_node_from_origins` must validate every pool-backed handle (EQ-sort, TermVec,
        // Str, I64Vec) for u32 representability and membership before mutating the e-graph, and
        // canonicalize F64 NaNs identically to `intern_node`.
        let mut fresh = NativeSession::new();
        let (fx_cls, fx_e) = fresh.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        fresh
            .set_fact(
                FuncId::Shape,
                &[TypedArg::Term(fx_cls)],
                &TypedArg::IntVec(vec![16]),
            )
            .unwrap();
        let sum_id = fresh.egraph.intern_str("sum") as Val;
        let orig_reduce_rows = fresh.egraph.ctors[CtorId::TermReduce as usize].rows.len();
        let orig_enode_count = fresh.egraph.orig_enodes.len();
        // Invalid I64Vec id (2; pool has only [] and [16]).
        assert!(
            fresh
                .intern_node_from_origins(CtorId::TermReduce, &[fx_e as Val, sum_id, 2, 0])
                .is_err()
        );
        // Invalid Str id (99).
        assert!(
            fresh
                .intern_node_from_origins(CtorId::TermReduce, &[fx_e as Val, 99, 1, 0])
                .is_err()
        );
        // Out-of-u32 TermVec handle (2^32 must NOT truncate to empty vec 0).
        assert!(
            fresh
                .intern_node_from_origins(CtorId::TermBundle, &[1u64 << 32])
                .is_err()
        );
        // Out-of-u32 EQ-sort handle (2^32 must NOT truncate to enode 0).
        assert!(
            fresh
                .intern_node_from_origins(CtorId::TermUnary, &[1u64 << 32, sum_id, 0])
                .is_err()
        );
        // Zero mutations occurred on rejected calls, and pricing facts succeed cleanly.
        assert_eq!(
            fresh.egraph.ctors[CtorId::TermReduce as usize].rows.len(),
            orig_reduce_rows
        );
        assert_eq!(fresh.egraph.orig_enodes.len(), orig_enode_count);
        let _ = NativePricingFacts::from_egraph(&fresh.egraph);
        // Non-canonical NaN bits canonicalize identically to `intern_node`.
        let snan = 0x7ff0_0000_0000_0001u64;
        let (tok_c1, _) = fresh
            .intern_node(CtorId::TokenLiteral, &[TypedArg::Float(snan)])
            .unwrap();
        let (tok_c2, tok_e2) = fresh
            .intern_node_from_origins(CtorId::TokenLiteral, &[snan])
            .unwrap();
        assert_eq!(tok_c1, tok_c2);
        assert_eq!(
            fresh.egraph.orig_enodes[tok_e2 as usize].orig_args.vals[0],
            crate::egraph::CANON_QNAN_BITS
        );
    }

    #[test]
    fn derive_bundle_rejects_unproved_or_mismatched_helper_witness() {
        let mut sess = NativeSession::new();
        let (a_cls, a_e) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (b_cls, b_e) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (c_cls, c_e) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(2)]).unwrap();
        let (d_cls, _d_e) = sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(3)]).unwrap();
        let (tv_c, tv_o) = sess
            .egraph
            .intern_term_vec_preserving_origin(vec![a_cls, c_cls], vec![a_e, c_e]);
        let (bundle_ec, bundle_e, _) = sess.egraph.add_ctor_preserving_origin(
            CtorId::TermBundle,
            &[tv_c as Val],
            &[tv_o as Val],
        );
        let derive_name = sess.egraph.intern_str("derive") as Val;
        sess.egraph.set_func(
            FuncId::RimeRoot,
            &[derive_name],
            &[derive_name],
            bundle_ec as Val,
            bundle_e as Val,
            FactWitness::InputSeed { seed_idx: u32::MAX },
        );
        // Valid frozen `Weighted(a) -> c` and `Weighed(a) -> d`, plus union `a ~ b`.
        assert!(
            sess.set_fact(FuncId::Weighted, &[TypedArg::Term(a_cls)], &TypedArg::Term(c_cls))
                .unwrap()
        );
        assert!(
            sess.set_fact(FuncId::Weighed, &[TypedArg::Term(a_cls)], &TypedArg::Term(d_cls))
                .unwrap()
        );
        assert!(
            sess.union_premise(crate::schema::Sort::Term, a_cls, b_cls)
                .unwrap()
        );
        let (_, weighted_fw) = sess
            .egraph
            .lookup_func_with_witness(FuncId::Weighted, &[a_cls as Val])
            .unwrap();
        let (_, weighed_fw) = sess
            .egraph
            .lookup_func_with_witness(FuncId::Weighed, &[a_cls as Val])
            .unwrap();
        let spec = test_price_spec(4, Vec::new());
        let facts = NativePricingFacts::from_egraph(&sess.egraph);
        let bundle =
            build_native_priced_term_graph(&sess.egraph, &facts, &spec, Some("derive")).unwrap();
        let root_cls = bundle.root_class.unwrap();
        let greedy = extract_greedy_dag_with(&bundle.graph, root_cls, |nodes| {
            spec.sum_nodes_to_cost(&bundle.node_works, nodes).unwrap()
        })
        .unwrap();
        let contract = build_term_contract(&spec, None, true).unwrap();

        // Baseline: valid paired witness with exact matching caller_arg_enode passes Lean replay.
        let valid_sources = [
            BundleElemSource::FrozenRoot(a_e),
            BundleElemSource::DerivedHelper {
                func: FuncId::Weighted,
                caller_arg_enode: a_e,
                witness_id: weighted_fw,
            },
        ];
        assert!(
            certify_term_extraction_with_source(
                &sess.egraph,
                &sess.frozen,
                &bundle,
                root_cls,
                &greedy.chosen_by_class,
                SourceSpec::DeriveBundle(&valid_sources),
                contract.clone(),
            )
            .is_ok(),
            "valid frozen Weighted witness must pass Lean replay"
        );

        // 1. Pinned helper must reject a union-equivalent distinct caller_arg_enode (`b_e != a_e`).
        let moved_caller = [
            BundleElemSource::FrozenRoot(a_e),
            BundleElemSource::DerivedHelper {
                func: FuncId::Weighted,
                caller_arg_enode: b_e,
                witness_id: weighted_fw,
            },
        ];
        assert!(
            certify_term_extraction_with_source(
                &sess.egraph,
                &sess.frozen,
                &bundle,
                root_cls,
                &greedy.chosen_by_class,
                SourceSpec::DeriveBundle(&moved_caller),
                contract.clone(),
            )
            .is_err(),
            "pinned helper must reject distinct union-equivalent caller_arg_enode"
        );

        // 2. Sibling witness (`Weighed` for `Weighted`) must be rejected.
        let sibling_fw = [
            BundleElemSource::FrozenRoot(a_e),
            BundleElemSource::DerivedHelper {
                func: FuncId::Weighted,
                caller_arg_enode: a_e,
                witness_id: weighed_fw,
            },
        ];
        assert!(
            certify_term_extraction_with_source(
                &sess.egraph,
                &sess.frozen,
                &bundle,
                root_cls,
                &greedy.chosen_by_class,
                SourceSpec::DeriveBundle(&sibling_fw),
                contract.clone(),
            )
            .is_err(),
            "sibling Weighed witness must be rejected for Weighted helper"
        );

        // 3. Real paired `RuleDerived` Weighed/Weighted spoof (derive_rules.rs:944-956) with
        //    `frozen` untouched: both the witness record AND extracted bundle point at `Weighed`'s
        //    output `stepped(x)`, while requesting `FuncId::Weighted`. Only `Head::Fact(kind)`
        //    rejects this spoof!
        let mut rs_sess = NativeSession::new();
        let (x_c, _) = rs_sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(0)]).unwrap();
        let (y_c, _) = rs_sess.intern_node(CtorId::TermLeaf, &[TypedArg::Int(1)]).unwrap();
        let (dot_c, _) = rs_sess
            .intern_node(
                CtorId::TermDot,
                &[TypedArg::Term(x_c), TypedArg::Term(y_c), TypedArg::Int(0)],
            )
            .unwrap();
        let (st_c, st_e) = rs_sess
            .intern_node(CtorId::TermStepped, &[TypedArg::Term(dot_c)])
            .unwrap();
        rs_sess.add_rel(crate::schema::RelId::Summed, &[TypedArg::Term(dot_c)]).unwrap();
        rs_sess.add_rel(crate::schema::RelId::LocalOf, &[TypedArg::Term(dot_c)]).unwrap();
        rs_sess.set_fact(FuncId::Slot, &[TypedArg::Term(dot_c)], &TypedArg::Int(0)).unwrap();
        rs_sess.add_rel(crate::schema::RelId::Positive, &[TypedArg::Term(x_c)]).unwrap();
        let derive_sets = crate::egraph::compile::builtin_derive_rulesets();
        let mut cur_dec = 0u32;
        let mut cur_shp = 0u32;
        let mut buf = crate::egraph::ematch::MatchBuffer::default();
        let _ = crate::egraph::ematch::saturate_ruleset(
            &mut rs_sess.egraph,
            &derive_sets["rs_decoupled"],
            &mut cur_dec,
            usize::MAX,
            usize::MAX,
            &mut buf,
        );
        let _ = crate::egraph::ematch::saturate_ruleset(
            &mut rs_sess.egraph,
            &derive_sets["rs_derived_shapes"],
            &mut cur_shp,
            usize::MAX,
            usize::MAX,
            &mut buf,
        );
        let (weighed_out_c, real_weighed_fw) = rs_sess
            .egraph
            .lookup_func_with_witness(FuncId::Weighed, &[st_c as Val])
            .expect("rs_decoupled must derive Weighed");
        let weighed_out_e =
            rs_sess.egraph.fact_witnesses[real_weighed_fw as usize].orig_out.unwrap() as u32;
        let spoof_fw = rs_sess.egraph.fact_witnesses.len() as u32;
        let mut spoof_rec = rs_sess.egraph.fact_witnesses[real_weighed_fw as usize].clone();
        spoof_rec.table_id = FuncId::Weighted as u8; // claim Weighted with Weighed's valid rule action!
        rs_sess.egraph.fact_witnesses.push(spoof_rec);

        let (stv_c, stv_o) = rs_sess
            .egraph
            .intern_term_vec_preserving_origin(vec![weighed_out_c as u32], vec![weighed_out_e]);
        let (sb_c, sb_e, _) = rs_sess.egraph.add_ctor_preserving_origin(
            CtorId::TermBundle,
            &[stv_c as Val],
            &[stv_o as Val],
        );
        let dname = rs_sess.egraph.intern_str("derive") as Val;
        rs_sess.egraph.set_func(
            FuncId::RimeRoot,
            &[dname],
            &[dname],
            sb_c as Val,
            sb_e as Val,
            FactWitness::InputSeed { seed_idx: u32::MAX },
        );
        let mut rs_spec = test_price_spec(2, Vec::new());
        rs_spec.params.push(ParamPriceInfo::test_binding("dot", Some(("dot_general", "dot_general"))));
        let rs_facts = NativePricingFacts::from_egraph(&rs_sess.egraph);
        let rs_bundle =
            build_native_priced_term_graph(&rs_sess.egraph, &rs_facts, &rs_spec, Some("derive"))
                .unwrap();
        let rs_root = rs_bundle.root_class.unwrap();
        let rs_greedy = extract_greedy_dag_with(&rs_bundle.graph, rs_root, |nodes| {
            rs_spec
                .sum_nodes_to_cost(&rs_bundle.node_works, nodes)
                .unwrap()
        })
        .unwrap();
        let rs_contract = TermContract {
            dtypes: vec![crate::validate::kernel::DtypeInfo {
                kind: crate::validate::kernel::DtypeKind::Float,
                bits: 32,
                real: 0,
            }],
            bool_dtype: 0,
            leaves: (0..2)
                .map(|_| crate::validate::kernel::Aval {
                    dims: vec![16],
                    dtype: 0,
                })
                .collect(),
            literals: Vec::new(),
            states: Vec::new(),
            params: vec![crate::validate::kernel::ParamContract {
                prim: crate::validate::kernel::ParamPrim::Dot,
                axes: Vec::new(),
                dims: Vec::new(),
                out_dtype: None,
                exponent: 0,
                dot: Some(crate::validate::kernel::DotContract {
                    lhs_batch: Vec::new(),
                    rhs_batch: Vec::new(),
                    lhs_contracted: vec![0],
                    rhs_contracted: vec![0],
                    lhs_dtype: 0,
                    rhs_dtype: 0,
                    made_dtype: 0,
                }),
            }],
            roots: Vec::new(),
            trailing_roots: true,
            rescaled: Vec::new(),
            markers: true,
            root_sides: Some(vec![crate::validate::kernel::Sides {
                first: true,
                second: false,
            }]),
        };
        // Exact Weighed witness passes.
        certify_term_extraction_with_source(
            &rs_sess.egraph,
            &rs_sess.frozen,
            &rs_bundle,
            rs_root,
            &rs_greedy.chosen_by_class,
            SourceSpec::DeriveBundle(&[BundleElemSource::DerivedHelper {
                func: FuncId::Weighed,
                caller_arg_enode: st_e,
                witness_id: real_weighed_fw,
            }]),
            rs_contract.clone(),
        )
        .expect("real Weighed RuleDerived witness must pass");
        // Sibling Weighted request backed by Weighed's valid RuleDerived action + matching output
        // MUST fail cleanly on Head::Fact(kind) mismatch!
        assert!(
            matches!(
                certify_term_extraction_with_source(
                    &rs_sess.egraph,
                    &rs_sess.frozen,
                    &rs_bundle,
                    rs_root,
                    &rs_greedy.chosen_by_class,
                    SourceSpec::DeriveBundle(&[BundleElemSource::DerivedHelper {
                        func: FuncId::Weighted,
                        caller_arg_enode: st_e,
                        witness_id: spoof_fw,
                    }]),
                    rs_contract.clone(),
                ),
                Err(crate::egraph::proof::CertError::Emit(_))
            ),
            "sibling RuleDerived action with matching output must fail Head::Fact(kind) check"
        );

        // 4. Two-arg Weighted witness carrying a valid 1-arg Nonzero RuleDerived record must return
        //    Err cleanly (no head_pats out-of-bounds panic).
        let nz_fw = rs_sess
            .egraph
            .rels[crate::schema::RelId::Nonzero as usize]
            .rows
            .iter()
            .find(|r| r.alive)
            .expect("rs_derived_shapes must derive Nonzero")
            .witness_id;
        let bad_arity_fw = rs_sess.egraph.fact_witnesses.len() as u32;
        let mut bad_arity_rec = rs_sess.egraph.fact_witnesses[nz_fw as usize].clone();
        bad_arity_rec.is_func = true;
        bad_arity_rec.table_id = FuncId::Weighted as u8;
        bad_arity_rec.orig_args = crate::egraph::TupleKey::from_slice(&[st_e as Val]);
        bad_arity_rec.orig_out = Some(weighed_out_e as Val);
        rs_sess.egraph.fact_witnesses.push(bad_arity_rec);
        assert!(
            certify_term_extraction_with_source(
                &rs_sess.egraph,
                &rs_sess.frozen,
                &rs_bundle,
                rs_root,
                &rs_greedy.chosen_by_class,
                SourceSpec::DeriveBundle(&[BundleElemSource::DerivedHelper {
                    func: FuncId::Weighted,
                    caller_arg_enode: st_e,
                    witness_id: bad_arity_fw,
                }]),
                rs_contract,
            )
            .is_err(),
            "2-arg witness carrying 1-arg Nonzero rule must return Err without panicking"
        );
    }

    #[test]
    fn run_derivation_plan_rejects_non_term_roots_and_reordered_step_ids() {
        // 1. Non-Term root handle (`TokenState`) must return an error instead of indexing uf[0].
        let mut sess = NativeSession::new();
        let _ = sess
            .ingest_delta(
                &[TypedNodeDef::Ctor {
                    ctor: CtorId::TokenState,
                    children: Vec::new(),
                }],
                &[],
                &[],
            )
            .expect("ingest token state");
        let spec = test_price_spec(1, Vec::new());
        let err = sess.run_derivation_plan_native(
            false,
            false,
            false,
            &[],
            &[],
            1,
            1,
            DEFAULT_SATURATION,
            &[0],
            &[],
            &[],
            &spec,
            false,
            false,
            0,
            NativeOracleConfig::default(),
        );
        assert!(
            err.is_err(),
            "non-Term TokenState root_node_id must return an error before saturation"
        );

        // 2. Reordered `step_node_ids` relative to `root_node_ids` must be rejected.
        let mut sess2 = NativeSession::new();
        let _ = sess2
            .ingest_delta(
                &[
                    TypedNodeDef::Int(0),
                    TypedNodeDef::Int(1),
                    TypedNodeDef::Ctor {
                        ctor: CtorId::TermLeaf,
                        children: vec![0],
                    },
                    TypedNodeDef::Ctor {
                        ctor: CtorId::TermLeaf,
                        children: vec![1],
                    },
                ],
                &[],
                &[],
            )
            .unwrap();
        let err2 = sess2.run_derivation_plan_native(
            false,
            false,
            false,
            &[],
            &[],
            2,
            1,
            DEFAULT_SATURATION,
            &[2, 3],
            &[3, 2],
            &[],
            &test_price_spec(2, Vec::new()),
            false,
            false,
            0,
            NativeOracleConfig::default(),
        );
        assert!(
            err2.is_err(),
            "reordered step_node_ids must be rejected"
        );
    }
}
