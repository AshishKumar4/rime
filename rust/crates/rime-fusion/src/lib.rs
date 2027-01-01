//! Shared Rust HLO/StableHLO graph recognition, product/row hook fusion, and cost-guided lowering
//! (`#![forbid(unsafe_code)]`) for both Stage 5 (`rime-xla` in-process inside XLA:GPU) and Stage 6
//! (`rime-pjrt` standalone PJRT compiler).
//!
//! Both frontends adapt their native graph (`HloComputation` over the `rime-xla` wire protocol, or
//! `rime_pjrt::program::Body`) into [`ir::Graph`] and call [`rewrite_graph`]. The returned
//! [`RewritePlan`] names disjoint matched regions and their replacement `rime.*` composite calls
//! (including compiled canonical `rime_ptx::codegen::hooks::Program` prologues and epilogues),
//! priced against unfused execution with `rime-facts` CM02 and verified for target legality with
//! `rime-ptx` planners before emission.

#![forbid(unsafe_code)]

pub mod boundary_fusion;
pub mod hook_build;
pub mod ir;
pub mod partition_milp;
pub mod product_fusion;
pub mod recognize;
pub mod rms_split_fusion;
pub mod row_hook_fusion;
pub mod tiled_fused;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};

use rime_facts::catalog::target_for_sm;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;

use crate::ir::{Graph, GraphIndex, NodeId, Replacement, RewritePlan, ValueId};

/// Returns the catalog DRAM streaming bandwidth (bytes/s) for `facts.target_sm`.
pub(crate) fn dram_bytes_per_sec(facts: NvidiaTargetFacts) -> f64 {
    target_for_sm(facts.target_sm)
        .ok()
        .and_then(|spec| spec.memory_bandwidth)
        .filter(|&bw| bw > 0.0)
        .unwrap_or(1.5e12)
}

/// Returns the catalog per-kernel launch overhead (seconds) for `facts.target_sm`:
/// prefers measured `launch_seconds`, falling back to `step_seconds` (never `kernel_step_seconds`,
/// which is an intra-kernel scheduler tick rather than a separate kernel launch).
pub(crate) fn kernel_launch_seconds(facts: NvidiaTargetFacts) -> f64 {
    target_for_sm(facts.target_sm)
        .ok()
        .and_then(|spec| spec.launch_seconds().or_else(|| spec.step_seconds()))
        .filter(|&s| s.is_finite() && s > 0.0)
        .unwrap_or(0.0)
}

/// Estimates time saved (seconds) by eliminating `saved_bytes` of DRAM traffic and
/// `saved_launches` standalone kernel launches on `target`.
pub fn saved_kernel_dram_seconds(
    target: NvidiaTargetFacts,
    saved_bytes: u64,
    saved_launches: u32,
) -> f64 {
    let bw = dram_bytes_per_sec(target);
    let launch = kernel_launch_seconds(target);
    (saved_bytes as f64) / bw + f64::from(saved_launches) * launch
}

pub use rime_ptx::codegen::cost::LaunchTiming;

/// Result of admitting one proposed composite replacement, optionally carrying its calibrated
/// Stage 4 hardware cost-model runtime quote (`PlanResult::plan_timing()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmitOutcome {
    Reject,
    Admit { timing: Option<LaunchTiming> },
}

impl AdmitOutcome {
    pub fn admitted(planned_seconds: Option<f64>) -> Self {
        Self::Admit { timing: planned_seconds.and_then(LaunchTiming::calibrated_only) }
    }

    pub const fn admitted_timing(timing: Option<LaunchTiming>) -> Self {
        Self::Admit { timing }
    }

    pub const fn is_admitted(self) -> bool {
        matches!(self, Self::Admit { .. })
    }

    pub const fn planned_seconds(self) -> Option<f64> {
        match self {
            Self::Reject => None,
            Self::Admit { timing } => match timing {
                Some(t) => Some(t.calibrated_seconds()),
                None => None,
            },
        }
    }

    pub const fn planned_timing(self) -> Option<LaunchTiming> {
        match self {
            Self::Reject => None,
            Self::Admit { timing } => timing,
        }
    }
}

impl From<bool> for AdmitOutcome {
    fn from(ok: bool) -> Self {
        if ok { Self::Admit { timing: None } } else { Self::Reject }
    }
}

fn is_zero_cost_view_op(op: &crate::ir::Op) -> bool {
    matches!(
        op,
        crate::ir::Op::Parameter(_)
            | crate::ir::Op::Constant(_)
            | crate::ir::Op::Reshape
            | crate::ir::Op::Bitcast
            | crate::ir::Op::Broadcast { .. }
    )
}

/// Effective DRAM byte footprint of reading `val` after walking back through zero-cost
/// `Reshape`/`Bitcast`/`Broadcast` views (so reading a broadcast scalar charges its backing
/// scalar bytes rather than the expanded tensor size).
fn effective_operand_bytes(graph: &Graph, index: &GraphIndex, mut val: ValueId) -> u64 {
    let mut best = graph.value_shape(val).byte_size().unwrap_or(0);
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(val) {
        let Some((pid, _)) = index.producer_of(val) else { break };
        let node = graph.node(pid);
        if matches!(
            node.op,
            crate::ir::Op::Reshape | crate::ir::Op::Bitcast | crate::ir::Op::Broadcast { .. }
        ) && let Some(&src) = node.operands.first()
        {
            best = best.min(graph.value_shape(src).byte_size().unwrap_or(best));
            val = src;
        } else {
            break;
        }
    }
    best
}

fn pointwise_op_work(op: &crate::ir::Op, elems: f64) -> (f64, f64, f64) {
    use crate::ir::{BinaryOp, Op, UnaryOp};
    match op {
        Op::Unary(UnaryOp::Sigmoid | UnaryOp::Silu) => (3.0 * elems, elems, 0.0),
        Op::Unary(UnaryOp::GeluTanh) => (6.0 * elems, elems, 0.0),
        Op::Unary(
            UnaryOp::Exp
            | UnaryOp::Exp2
            | UnaryOp::Log
            | UnaryOp::Log2
            | UnaryOp::Sqrt
            | UnaryOp::Rsqrt
            | UnaryOp::Recip
            | UnaryOp::Tanh
            | UnaryOp::Erf,
        )
        | Op::Binary(BinaryOp::Div) => (elems, elems, 0.0),
        Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Clamp => {
            (elems, 0.0, 0.0)
        }
        Op::Convert => (0.0, 0.0, elems),
        _ => (0.0, 0.0, 0.0),
    }
}

fn narrow_io_conversions(graph: &Graph, values: impl Iterator<Item = ValueId>, elems: f64) -> f64 {
    let narrow = values
        .filter(|&v| {
            let bw = graph.value_shape(v).dtype.byte_width();
            bw > 0 && bw < 4
        })
        .count();
    (narrow as f64) * elems
}

/// Estimated standalone runtime (launch + DRAM reads/writes + compute) of one raw non-view op in
/// `graph` on the exact same CM02 GBDT-calibrated `"rows"` clock (`raw_pointwise_seconds`) used by
/// Stage 4 planners (`row_plan_seconds`). Returns `None` if calibration is unavailable so
/// components never silently mix analytic DRAM estimates with GBDT-calibrated quotes.
fn raw_node_unfused_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    nid: NodeId,
) -> Option<f64> {
    let node = graph.node(nid);
    let read_bytes: u64 = node
        .operands
        .iter()
        .map(|&v| effective_operand_bytes(graph, index, v))
        .fold(0u64, u64::saturating_add);
    let write_bytes: u64 = node
        .results
        .iter()
        .map(|&v| graph.value_shape(v).byte_size().unwrap_or(0))
        .fold(0u64, u64::saturating_add);
    let elems = node
        .results
        .iter()
        .filter_map(|&v| graph.value_shape(v).num_elements())
        .max()
        .unwrap_or(1)
        .max(1) as f64;
    let (operations, exponentials, op_convs) = pointwise_op_work(&node.op, elems);
    let io_convs = if matches!(node.op, crate::ir::Op::Convert) {
        0.0
    } else {
        narrow_io_conversions(
            graph,
            node.operands.iter().chain(&node.results).copied(),
            elems,
        )
    };
    let pw = rime_ptx::codegen::cost::PointwiseWork {
        io_bytes: read_bytes.saturating_add(write_bytes),
        out_bytes: write_bytes.max(1),
        operations,
        exponentials,
        conversions: op_convs + io_convs,
        live_regs: 32,
    };
    rime_ptx::codegen::cost::raw_pointwise_seconds(pw, &target)
        .ok()
        .filter(|secs| secs.is_finite() && *secs >= 0.0)
}

/// Calibrated GBDT `"rows"`-clock savings of contracting a raw-op [`RegionKind::TileLoop`] into
/// one `loops` kernel (`sum(raw_node_unfused_seconds) - raw_pointwise_seconds(fused)`), matching
/// the exact clock used by [`region_saved_seconds`] so templates and `TileLoop`s compete without
/// dropping to DRAM or mixing analytic/GBDT clocks.
fn tile_loop_calibrated_saved_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    rep: &Replacement,
) -> Option<f64> {
    let mut unfused_s = 0.0f64;
    let mut compute_nodes = 0usize;
    let mut operations = 0.0f64;
    let mut exponentials = 0.0f64;
    let mut conversions = 0.0f64;
    for &nid in &rep.replaced_nodes {
        let node = graph.node(nid);
        if is_zero_cost_view_op(&node.op) {
            continue;
        }
        if matches!(
            node.op,
            crate::ir::Op::Composite { .. }
                | crate::ir::Op::Dot(_)
                | crate::ir::Op::Reduce { .. }
                | crate::ir::Op::Gather(_)
                | crate::ir::Op::Opaque { .. }
        ) {
            return None;
        }
        compute_nodes += 1;
        let elems = node
            .results
            .iter()
            .filter_map(|&v| graph.value_shape(v).num_elements())
            .max()
            .unwrap_or(1)
            .max(1) as f64;
        let (ops, exps, convs) = pointwise_op_work(&node.op, elems);
        operations += ops;
        exponentials += exps;
        conversions += convs;
        unfused_s += raw_node_unfused_seconds(graph, index, target, nid)?;
    }
    if compute_nodes == 0 {
        return Some(0.0);
    }
    let read_bytes: u64 = rep
        .operands
        .iter()
        .filter_map(|s| s.value)
        .map(|v| effective_operand_bytes(graph, index, v))
        .fold(0u64, u64::saturating_add);
    let write_bytes: u64 = rep
        .results
        .iter()
        .filter_map(|s| s.value)
        .map(|v| graph.value_shape(v).byte_size().unwrap_or(0))
        .fold(0u64, u64::saturating_add);
    let elems = rep
        .results
        .iter()
        .filter_map(|s| s.value)
        .filter_map(|v| graph.value_shape(v).num_elements())
        .max()
        .unwrap_or(1)
        .max(1) as f64;
    conversions += narrow_io_conversions(
        graph,
        rep.operands.iter().chain(&rep.results).filter_map(|s| s.value),
        elems,
    );
    let pw = rime_ptx::codegen::cost::PointwiseWork {
        io_bytes: read_bytes.saturating_add(write_bytes),
        out_bytes: write_bytes.max(1),
        operations,
        exponentials,
        conversions,
        live_regs: 36,
    };
    let fused_s = rime_ptx::codegen::cost::raw_pointwise_seconds(pw, &target)
        .ok()
        .filter(|secs| secs.is_finite() && *secs >= 0.0)?;
    let delta = unfused_s - fused_s;
    delta.is_finite().then_some(delta)
}

/// Constructs the canonical 1-node `Replacement` view of an existing `Op::Composite` or plain
/// 2D unbatched `Op::Dot` node in `graph` so its baseline `PlanResult::plan_seconds()` can be
/// queried best-effort via `quote_baseline` under the active `deterministic` contract.
fn existing_node_as_baseline_rep(
    graph: &Graph,
    nid: NodeId,
    deterministic: bool,
) -> Option<Replacement> {
    let node = graph.node(nid);
    let to_slot = |&v: &ValueId| {
        let sh = graph.value_shape(v);
        crate::ir::SlotShape::bound(v, sh.dtype, sh.dims.clone())
    };
    let (composite_name, mut attrs) = match &node.op {
        crate::ir::Op::Composite { name, version: 1, attrs } => (name.clone(), attrs.clone()),
        crate::ir::Op::Dot(d)
            if node.operands.len() == 2
                && node.results.len() == 1
                && d.lhs_batch.is_empty()
                && d.rhs_batch.is_empty()
                && d.lhs_contract.as_slice() == [1]
                && matches!(d.rhs_contract.as_slice(), [0] | [1]) =>
        {
            let b_layout = if d.rhs_contract.as_slice() == [1] { "nk" } else { "kn" };
            let out_dt = match graph.value_shape(node.results[0]).dtype {
                crate::ir::Dtype::Bf16 => "bf16",
                crate::ir::Dtype::F16 => "f16",
                crate::ir::Dtype::F32 => "f32",
                _ => return None,
            };
            (
                "rime.gemm".to_owned(),
                vec![
                    ("b_layout".to_owned(), crate::ir::AttrVal::Str(b_layout.to_owned())),
                    ("output_dtype".to_owned(), crate::ir::AttrVal::Str(out_dt.to_owned())),
                ],
            )
        }
        _ => return None,
    };
    if deterministic
        && composite_name == "rime.grouped_tgmm"
        && !attrs.iter().any(|(k, _)| k == "requested_splits")
    {
        attrs.push(("requested_splits".to_owned(), crate::ir::AttrVal::I64(1)));
    }
    Some(Replacement {
        anchor: nid,
        replaced_nodes: vec![nid],
        composite_name,
        attrs,
        operands: node.operands.iter().map(to_slot).collect(),
        results: node.results.iter().map(to_slot).collect(),
        estimated_saved_seconds: 0.0,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

/// Computes `(exact_plan_saved, dram_fallback_saved)` for contracting `members` + `dead_views`:
/// - `exact_plan_saved`: `Some((sum T_plan(baseline composites/dots) + sum T_raw(raw ops)) - sum T_plan(members))`
///   when `region_nodes` contains at least one composite or 2D dot AND every baseline node and
///   every replacement member carries a calibrated Stage 4 `PlanResult::plan_seconds()` quote.
/// - `dram_fallback_saved`: uniform `candidate_saved_seconds` (DRAM + launch savings) used when
///   any competing candidate in the same conflict component lacks `plan_seconds()` quotes.
#[allow(clippy::too_many_arguments)]
fn region_saved_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    deterministic: bool,
    members: &[&Replacement],
    dead_views: &[NodeId],
    quote_rep: &dyn Fn(&Replacement) -> Option<LaunchTiming>,
    quote_baseline: &dyn Fn(&Replacement) -> Option<LaunchTiming>,
) -> (Option<f64>, f64) {
    let dram_fallback = candidate_saved_seconds(graph, index, target, members, dead_views);
    let mut region_nodes: HashSet<NodeId> = HashSet::new();
    for rep in members {
        region_nodes.extend(rep.replaced_nodes.iter().copied());
    }
    region_nodes.extend(dead_views.iter().copied());

    let mut base_reps: Vec<Replacement> = Vec::new();
    let mut raw_nodes: Vec<NodeId> = Vec::new();
    let mut unquotable_dot = false;
    for &nid in &region_nodes {
        let node = graph.node(nid);
        if is_zero_cost_view_op(&node.op) {
            continue;
        }
        if matches!(node.op, crate::ir::Op::Composite { .. } | crate::ir::Op::Dot(_)) {
            match existing_node_as_baseline_rep(graph, nid, deterministic) {
                Some(rep) => base_reps.push(rep),
                None => unquotable_dot = true,
            }
        } else {
            raw_nodes.push(nid);
        }
    }

    // 1-to-1 same-composite upgrades (e.g. bare `Op::Dot -> rime.gemm` or `reuse_add_operand`
    // rewriting one hooked `rime.gemm` into `accumulate=true, inplace=true`) remove zero launches
    // and zero ops; when both sides carry calibrated quotes, record exact net delta `0.0` (rather
    // than `None`!) so they never poison `all_exact` for competing multi-op fusions in the same
    // component while still avoiding GBDT leaf jitter between equal-work single launches.
    let is_single_node_upgrade =
        base_reps.len() == 1 && raw_nodes.is_empty() && members.len() == 1;
    if (!base_reps.is_empty() || !raw_nodes.is_empty()) && !unquotable_dot {
        let fused_timings: Option<Vec<LaunchTiming>> =
            members.iter().map(|rep| quote_rep(rep)).collect();
        // Query `quote_baseline` lazily only when `members` actually carry `plan_timing()`,
        // avoiding redundant baseline calls when `admit` returns `bool`.
        if let Some(fused_ts) = fused_timings
            && let Some(base_ts) = base_reps
                .iter()
                .map(quote_baseline)
                .collect::<Option<Vec<LaunchTiming>>>()
            && let Some(raw_s) = raw_nodes
                .iter()
                .map(|&nid| raw_node_unfused_seconds(graph, index, target, nid))
                .try_fold(0.0f64, |acc, x| x.map(|v| acc + v))
        {
            let exact_saved = if is_single_node_upgrade
                && members[0].composite_name == base_reps[0].composite_name
            {
                0.0
            } else if base_ts.len() == 1 && fused_ts.len() == 1 {
                raw_s - LaunchTiming::delta_seconds(base_ts[0], fused_ts[0])
            } else {
                let base_s: f64 = base_ts.iter().map(|t| t.calibrated_seconds()).sum();
                let fused_s: f64 = fused_ts.iter().map(|t| t.calibrated_seconds()).sum();
                (base_s + raw_s) - fused_s
            };
            if exact_saved.is_finite() {
                return (Some(exact_saved), dram_fallback);
            }
        }
    }
    (None, dram_fallback)
}

#[derive(Clone, Copy)]
struct CandidateScores {
    exact: Option<f64>,
    product: Option<f64>,
    fallback: f64,
    group_size: usize,
}

/// Reconciles per-candidate scores component by component so every candidate in a connected
/// conflict component is priced on ONE consistent clock, while strictly enforcing calibrated
/// admission first (a candidate whose own calibrated `exact` quote — or local `product` delta when
/// `exact` is unavailable — proves a regression under `use_cost_gate` is ALWAYS rejected and can
/// never be revived by DRAM fallback). Returns the accepted signed net saving for each kept
/// candidate (before `score_for_milp`'s `1e-12` neutral tie floor).
fn reconcile_component_scores<P>(
    candidates: &mut Vec<partition_milp::FusedRegionCandidate>,
    payloads: &mut Vec<P>,
    scores: &[CandidateScores],
    use_cost_gate: bool,
) -> Vec<f64> {
    let n = candidates.len();
    if n == 0 {
        return Vec::new();
    }
    // 1. Per-candidate calibrated admission gate BEFORE component clock reconciliation so known
    //    calibrated regressions can never slip through on DRAM fallback or poison surviving peers.
    let mut bad_groups: HashSet<u32> = HashSet::new();
    let mut admitted = vec![true; n];
    if use_cost_gate {
        for (ci, sc) in scores.iter().enumerate() {
            let is_tiled_fused = matches!(
                &candidates[ci].kind,
                partition_milp::RegionKind::Template { composite_name }
                    if composite_name == tiled_fused::COMPOSITE_TILED_FUSED_NAME
            );
            let regresses = match sc.exact {
                Some(e) => !e.is_finite() || e < 0.0,
                None => is_tiled_fused || sc.product.is_some_and(|p| !p.is_finite() || p < 0.0),
            };
            if regresses {
                admitted[ci] = false;
                if let Some(gid) = candidates[ci].atomic_group {
                    bad_groups.insert(gid);
                }
            }
        }
        for ci in 0..n {
            if candidates[ci].atomic_group.is_some_and(|g| bad_groups.contains(&g)) {
                admitted[ci] = false;
            }
        }
    }

    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn unite(parent: &mut [usize], a: usize, b: usize) {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            parent[rb] = ra;
        }
    }
    let mut node_owner: HashMap<NodeId, usize> = HashMap::new();
    let mut grp_owner: HashMap<u32, usize> = HashMap::new();
    for (ci, cand) in candidates.iter().enumerate() {
        if !admitted[ci] {
            continue;
        }
        for &nid in cand.nodes.iter().chain(&cand.dead_views) {
            if let Some(&prev) = node_owner.get(&nid) {
                unite(&mut parent, prev, ci);
            } else {
                node_owner.insert(nid, ci);
            }
        }
        if let Some(gid) = cand.atomic_group {
            if let Some(&prev) = grp_owner.get(&gid) {
                unite(&mut parent, prev, ci);
            } else {
                grp_owner.insert(gid, ci);
            }
        }
    }
    let mut comp_clocks: HashMap<usize, (bool, bool)> = HashMap::new();
    for (ci, sc) in scores.iter().enumerate() {
        if !admitted[ci] {
            continue;
        }
        let r = find(&mut parent, ci);
        let entry = comp_clocks.entry(r).or_insert((true, true));
        if sc.exact.is_none() {
            entry.0 = false;
        }
        if sc.product.is_none() {
            entry.1 = false;
        }
    }
    let mut keep = vec![false; n];
    let mut raw_totals = vec![0.0f64; n];
    for (ci, sc) in scores.iter().enumerate() {
        if !admitted[ci] {
            continue;
        }
        let r = find(&mut parent, ci);
        let (all_exact, all_product) = comp_clocks[&r];
        let raw = if !use_cost_gate {
            sc.fallback
        } else if all_exact {
            sc.exact.unwrap_or(sc.fallback)
        } else if all_product {
            sc.product.unwrap_or(sc.fallback)
        } else {
            sc.fallback
        };
        if let Some(total) = score_for_milp(raw, use_cost_gate) {
            let denom = sc.group_size.max(1) as f64;
            candidates[ci].saved_seconds = total / denom;
            raw_totals[ci] = raw;
            keep[ci] = true;
        } else if let Some(gid) = candidates[ci].atomic_group {
            bad_groups.insert(gid);
        }
    }
    for ci in 0..n {
        if candidates[ci].atomic_group.is_some_and(|g| bad_groups.contains(&g)) {
            keep[ci] = false;
        }
    }
    let mut new_cands = Vec::with_capacity(n);
    let mut new_payloads = Vec::with_capacity(n);
    let mut accepted_net = Vec::with_capacity(n);
    for (ci, (mut cand, payload)) in candidates.drain(..).zip(payloads.drain(..)).enumerate() {
        if keep[ci] {
            cand.id = new_cands.len();
            new_cands.push(cand);
            new_payloads.push(payload);
            accepted_net.push(raw_totals[ci]);
        }
    }
    *candidates = new_cands;
    *payloads = new_payloads;
    accepted_net
}

/// Estimates signed CM02 net time savings (seconds) of contracting `members` (plus optional
/// `dead_views`) relative to executing their original nodes unfused:
/// - Credits ONLY compute-produced values (skipping zero-cost reshape/bitcast/broadcast views)
///   that are actually eliminated from DRAM (not graph outputs, not retained in any member's
///   `Some(val)` result slots, and whose real consumers all lie inside the contracted region).
/// - Charges retained cross-kernel `Some(val)` result slots emitted by one member and read by
///   other members (`producer -> consumer` slot incidence) or escaping the region.
/// - Credits signed launch reduction (`compute_nodes - members.len()`).
pub fn candidate_saved_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    members: &[&Replacement],
    dead_views: &[NodeId],
) -> f64 {
    let mut region_nodes: HashSet<NodeId> = HashSet::new();
    for rep in members {
        region_nodes.extend(rep.replaced_nodes.iter().copied());
    }
    region_nodes.extend(dead_views.iter().copied());

    // Actual producer/consumer slot incidence for retained `Some(val)` values emitted by members.
    let mut retained_results: HashSet<ValueId> = HashSet::new();
    for rep in members {
        for slot in &rep.results {
            if let Some(v) = slot.value {
                retained_results.insert(v);
            }
        }
    }
    let mut member_operand_reads: HashMap<ValueId, u64> = HashMap::new();
    for rep in members {
        for slot in &rep.operands {
            if let Some(v) = slot.value {
                *member_operand_reads.entry(v).or_insert(0) += 1;
            }
        }
    }

    let mut compute_nodes: i64 = 0;
    let mut unfused_bytes: i128 = 0;
    let mut fused_bytes: i128 = 0;

    for &nid in &region_nodes {
        let node = graph.node(nid);
        if is_zero_cost_view_op(&node.op) {
            continue;
        }
        compute_nodes += 1;
        for &rv in &node.results {
            let bytes = i128::from(graph.value_shape(rv).byte_size().unwrap_or(0));
            if bytes == 0 {
                continue;
            }
            // Walk through zero-cost view users inside `region_nodes` to find true compute users.
            let mut compute_users: u64 = 0;
            let mut all_inside = !index.graph_outputs.contains(&rv);
            let mut stack: Vec<ValueId> = vec![rv];
            let mut seen_vals: HashSet<ValueId> = HashSet::from([rv]);
            while let Some(cur_v) = stack.pop() {
                for &u_nid in &index.users[cur_v.0 as usize] {
                    if !region_nodes.contains(&u_nid) {
                        all_inside = false;
                        continue;
                    }
                    let u_node = graph.node(u_nid);
                    if is_zero_cost_view_op(&u_node.op) {
                        for &ur in &u_node.results {
                            if index.graph_outputs.contains(&ur) {
                                all_inside = false;
                            } else if seen_vals.insert(ur) {
                                stack.push(ur);
                            }
                        }
                    } else {
                        compute_users += 1;
                    }
                }
            }
            if all_inside && compute_users > 0 && !retained_results.contains(&rv) {
                unfused_bytes += bytes * i128::from(1 + compute_users);
            } else if retained_results.contains(&rv) && !index.graph_outputs.contains(&rv) {
                let internal_reads = member_operand_reads.get(&rv).copied().unwrap_or(0);
                if internal_reads > 0 {
                    // Value stays materialized across member kernels: charge its cross-kernel traffic
                    // beyond any unfused reads already present (or full write+read if newly exposed).
                    let delta_reads = internal_reads.saturating_sub(compute_users);
                    if compute_users == 0 {
                        fused_bytes += bytes * i128::from(1 + internal_reads);
                    } else if delta_reads > 0 {
                        fused_bytes += bytes * i128::from(delta_reads);
                    }
                }
            }
        }
    }

    let net_bytes = unfused_bytes - fused_bytes;
    let net_launches = compute_nodes - (members.len() as i64);
    let bw = dram_bytes_per_sec(target);
    let launch = kernel_launch_seconds(target);
    (net_bytes as f64) / bw + (net_launches as f64) * launch
}

/// Controls which fusion and recognition passes [`rewrite_graph`] runs.
#[derive(Debug, Clone)]
pub struct RewriteOptions {
    /// Emit `accurate = true` contracts where exact numerics are requested.
    pub accurate: bool,
    /// Enable product-region prologue/epilogue fusion into `rime.gemm`.
    pub fuse_products: bool,
    /// Enable post-op hook absorption on `rime.row_norm_bwd` / `rime.mhc_collapsed_norm`.
    pub fuse_row_hooks: bool,
    /// Enable plain-HLO recognition of RMSNorm, LayerNorm, SwiGLU, and attention.
    pub recognize_patterns: bool,
    /// Require CM02 cost model non-regression before admitting a fused replacement.
    pub use_cost_gate: bool,
    /// Whether runs are to agree to the bit (XLA's `xla_gpu_deterministic_ops`): each `rime.gemm` sums its depth in one
    /// part ([`deterministic_splits`]).
    pub deterministic: bool,
}

/// The parts that a product whose kernel may sum its depth in parts, each adding its own into the output as it ends in
/// whatever order they end, and which `asked` for that many (0 where the planner chooses), sums its depth in where runs
/// are to agree to the bit: one. None where it asked for more, which cannot agree from run to run.
pub const fn deterministic_splits(asked: u32) -> Option<u32> {
    if asked <= 1 { Some(1) } else { None }
}

impl Default for RewriteOptions {
    fn default() -> Self {
        Self {
            accurate: false,
            fuse_products: true,
            fuse_row_hooks: true,
            recognize_patterns: true,
            use_cost_gate: true,
            deterministic: false,
        }
    }
}

/// Runs recognition, product-region prologue/epilogue fusion, and row-hook fusion over `graph` for
/// `target`, returning disjoint, cycle-free composite replacements in topological order.
///
/// Order matches Dew's algebraic pass contract:
/// 1. Structural attention and RMSNorm/LayerNorm recognition claims high-level patterns first so
///    a norm's or softmax's reductions are not partially torn apart by adjacent ops.
/// 2. Split-RMSNorm fusion splits shared pre-GEMM norms into downstream GEMM prologues.
/// 3. Producer boundary fusion narrows attention/recurrence/conv outputs, unwraps BSHD transposes,
///    and absorbs query norms, output gates, and conv bias/SiLU BEFORE downstream GEMMs run so
///    output projections (`W_o`) see narrowed inputs and keep full hardware TMA.
/// 4. Product boundary fusion absorbs explicit and raw packed/split (`b_parts=2`) SwiGLU +
///    post-GEMM MXFP8/NVFP4 quantization into `rime.gemm` / `rime.grouped_gmm`.
/// 5. Product-region fusion absorbs remaining entrywise/scale/norm-inv-rms prologues and
///    bias/activation/cast/residual epilogues into `rime.gemm` / `rime.grouped_gmm` /
///    `rime.grouped_tgmm` hooks, priced with CM02.
/// 6. Standalone SwiGLU recognition claims any remaining unfused raw SwiGLU regions into
///    `rime.swiglu`.
/// 7. Row-hook fusion absorbs fusible elementwise consumers, prologues, and native residuals on
///    `rime.row_norm_{fwd,bwd}`, `rime.mhc_collapsed_norm`, `rime.gated_read`,
///    `rime.mhc_stream_mix`, `rime.gather_row`, and `rime.chunked_prefix_scan`.
/// 8. Post-product boundary fusion absorbs remaining GEMM weight transposes, `rime.swiglu` ->
///    `rime.block_quantize`, and `rime.block_quantize` elementwise prologues (with side buffers).
pub fn rewrite_graph(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
) -> RewritePlan {
    rewrite_graph_with_admission(graph, target, options, |_| true)
}

#[derive(Clone)]
struct CommittedRep {
    rep: Replacement,
    /// Real `base_graph` `ValueId`s produced inside `rep.replaced_nodes` for auxiliary
    /// (`value: None`) result slots (e.g. recognized RMSNorm `add_eps_val` / residual `x_io`).
    aux_real_vals: Vec<Option<ValueId>>,
    /// Intermediate view/cast nodes retired alongside a producer in `rms_split_fusion` (excluded
    /// from `rep.replaced_nodes` so XLA frontend-attribute matching stays intact).
    dead_views: Vec<NodeId>,
}

#[derive(PartialEq, Eq, Hash)]
enum AttrKey {
    Bool(bool),
    I64(i64),
    F64(u64),
    Str(String),
    I64List(Vec<i64>),
}

type RepStateKey = (
    NodeId,
    Vec<NodeId>,
    String,
    Vec<(String, AttrKey)>,
    Vec<(Option<ValueId>, crate::ir::Dtype, Vec<u64>)>,
    Vec<(Option<ValueId>, crate::ir::Dtype, Vec<u64>)>,
);

fn rep_state_key(r: &Replacement) -> RepStateKey {
    let mut replaced = r.replaced_nodes.clone();
    replaced.sort_by_key(|n| n.0);
    let mut attrs: Vec<(String, AttrKey)> = r
        .attrs
        .iter()
        .map(|(k, v)| {
            let av = match v {
                crate::ir::AttrVal::Bool(b) => AttrKey::Bool(*b),
                crate::ir::AttrVal::I64(i) => AttrKey::I64(*i),
                crate::ir::AttrVal::F64(f) => AttrKey::F64(f.to_bits()),
                crate::ir::AttrVal::Str(s) => AttrKey::Str(s.clone()),
                crate::ir::AttrVal::I64List(xs) => AttrKey::I64List(xs.clone()),
            };
            (k.clone(), av)
        })
        .collect();
    attrs.sort_by(|a, b| a.0.cmp(&b.0));
    let ops = r
        .operands
        .iter()
        .map(|s| (s.value, s.dtype, s.composite_dims.clone()))
        .collect();
    let res = r
        .results
        .iter()
        .map(|s| (s.value, s.dtype, s.composite_dims.clone()))
        .collect();
    (r.anchor, replaced, r.composite_name.clone(), attrs, ops, res)
}

/// Canonical structural fingerprint of a committed replacement set, used to guarantee finite
/// fixed-point convergence without an arbitrary round cap.
fn plan_state_key(committed: &[CommittedRep]) -> Vec<RepStateKey> {
    let mut keys: Vec<RepStateKey> = committed.iter().map(|c| rep_state_key(&c.rep)).collect();
    keys.sort_by_key(|k| k.0);
    keys
}

#[inline]
fn set_val_origin(origins: &mut Vec<VirtValOrigin>, vid: ValueId, origin: VirtValOrigin) {
    let idx = vid.0 as usize;
    if origins.len() <= idx {
        origins.resize(idx + 1, VirtValOrigin::Synthetic);
    }
    origins[idx] = origin;
}

#[derive(Clone, Copy)]
enum VirtNodeOrigin {
    Original(NodeId),
    Replacement(usize),
    VirtualAdapter,
    LockedTile,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VirtValOrigin {
    Base(ValueId),
    VirtualAdapter(ValueId),
    InternalReal { base_val: ValueId, rep_idx: usize },
    Synthetic,
}

struct MaterializedGraph {
    graph: Graph,
    node_origins: Vec<VirtNodeOrigin>,
    val_origins: Vec<VirtValOrigin>,
}

/// Materializes `base_graph` with `committed` contracted into `Op::Composite` nodes in the exact
/// topological order maintained by `base_dag`, inserting zero-cost `VirtualAdapter` `Op::Reshape`
/// bridges wherever a replacement's `SlotShape.composite_dims` differs from the original value's
/// rank so downstream rewrite rounds observe exact ABI-valid tensor shapes.
fn materialize_graph(
    base_graph: &Graph,
    committed: &[CommittedRep],
    locked_tile_reps: &[Replacement],
    base_dag: &ContractedDag,
) -> Option<MaterializedGraph> {
    let mut graph = Graph::default();
    let mut node_origins: Vec<VirtNodeOrigin> = Vec::with_capacity(base_graph.nodes.len());
    let mut val_origins: Vec<VirtValOrigin> = Vec::with_capacity(base_graph.values.len());
    let mut base_to_virt: Vec<Option<ValueId>> = vec![None; base_graph.values.len()];

    for vertex in base_dag.by_ord.iter().flatten().copied() {
        match vertex {
            DagVertex::Single(orig_nid) => {
                let node = base_graph.node(orig_nid);
                let mut operands = Vec::with_capacity(node.operands.len());
                for &ov in &node.operands {
                    operands.push(base_to_virt[ov.0 as usize]?);
                }
                let shapes: Vec<crate::ir::Shape> = node
                    .results
                    .iter()
                    .map(|&r| base_graph.value_shape(r).clone())
                    .collect();
                let (_, vres) = graph.push_node(node.op.clone(), operands, shapes);
                node_origins.push(VirtNodeOrigin::Original(orig_nid));
                for (&orig_r, virt_r) in node.results.iter().zip(vres) {
                    set_val_origin(&mut val_origins, virt_r, VirtValOrigin::Base(orig_r));
                    base_to_virt[orig_r.0 as usize] = Some(virt_r);
                }
            }
            DagVertex::Super(rep_idx) => {
                if rep_idx >= committed.len() {
                    let tile_rep = locked_tile_reps.get(rep_idx - committed.len())?;
                    let mut operands = Vec::with_capacity(tile_rep.operands.len());
                    for slot in &tile_rep.operands {
                        let orig_v = slot.value?;
                        operands.push(base_to_virt[orig_v.0 as usize]?);
                    }
                    let res_shapes: Vec<crate::ir::Shape> = tile_rep
                        .results
                        .iter()
                        .map(|s| crate::ir::Shape::new(s.dtype, s.composite_dims.clone()))
                        .collect();
                    let (_, vres) = graph.push_node(
                        crate::ir::Op::Opaque { opcode: "rime.locked_tile_loop".into() },
                        operands,
                        res_shapes,
                    );
                    node_origins.push(VirtNodeOrigin::LockedTile);
                    for (slot, virt_r) in tile_rep.results.iter().zip(vres) {
                        if let Some(orig_v) = slot.value {
                            set_val_origin(&mut val_origins, virt_r, VirtValOrigin::Base(orig_v));
                            base_to_virt[orig_v.0 as usize] = Some(virt_r);
                        } else {
                            set_val_origin(&mut val_origins, virt_r, VirtValOrigin::Synthetic);
                        }
                    }
                    continue;
                }
                let cre = &committed[rep_idx];
                let mut operands = Vec::with_capacity(cre.rep.operands.len());
                for slot in &cre.rep.operands {
                    let orig_v = slot.value?;
                    let virt_v = base_to_virt[orig_v.0 as usize]?;
                    if graph.value_shape(virt_v).dims == slot.composite_dims {
                        operands.push(virt_v);
                    } else {
                        let (_, adapted) = graph.push_node(
                            crate::ir::Op::Reshape,
                            vec![virt_v],
                            vec![crate::ir::Shape::new(slot.dtype, slot.composite_dims.clone())],
                        );
                        node_origins.push(VirtNodeOrigin::VirtualAdapter);
                        set_val_origin(
                            &mut val_origins,
                            adapted[0],
                            VirtValOrigin::VirtualAdapter(orig_v),
                        );
                        operands.push(adapted[0]);
                    }
                }
                let res_shapes: Vec<crate::ir::Shape> = cre
                    .rep
                    .results
                    .iter()
                    .map(|s| crate::ir::Shape::new(s.dtype, s.composite_dims.clone()))
                    .collect();
                let (_, vres) = graph.push_node(
                    crate::ir::Op::Composite {
                        name: cre.rep.composite_name.clone(),
                        version: 1,
                        attrs: cre.rep.attrs.clone(),
                    },
                    operands,
                    res_shapes,
                );
                node_origins.push(VirtNodeOrigin::Replacement(rep_idx));
                // Assign every composite result's origin by its exact allocated `ValueId` BEFORE
                // pushing any rank-adapting `Op::Reshape` nodes so multi-result composites never
                // interleave result and adapter value slots.
                let mut deferred_adapters: Vec<(ValueId, ValueId)> = Vec::new();
                for (slot_idx, (slot, virt_r)) in cre.rep.results.iter().zip(vres).enumerate() {
                    let origin = if let Some(orig_v) = slot.value {
                        let orig_sh = base_graph.value_shape(orig_v);
                        if orig_sh.dims == slot.composite_dims {
                            base_to_virt[orig_v.0 as usize] = Some(virt_r);
                            VirtValOrigin::Base(orig_v)
                        } else {
                            deferred_adapters.push((virt_r, orig_v));
                            VirtValOrigin::VirtualAdapter(orig_v)
                        }
                    } else if let Some(real_v) =
                        cre.aux_real_vals.get(slot_idx).copied().flatten()
                    {
                        VirtValOrigin::InternalReal { base_val: real_v, rep_idx }
                    } else {
                        VirtValOrigin::Synthetic
                    };
                    set_val_origin(&mut val_origins, virt_r, origin);
                }
                for (virt_r, orig_v) in deferred_adapters {
                    let (_, adapted) = graph.push_node(
                        crate::ir::Op::Reshape,
                        vec![virt_r],
                        vec![base_graph.value_shape(orig_v).clone()],
                    );
                    node_origins.push(VirtNodeOrigin::VirtualAdapter);
                    set_val_origin(&mut val_origins, adapted[0], VirtValOrigin::Base(orig_v));
                    base_to_virt[orig_v.0 as usize] = Some(adapted[0]);
                }
            }
        }
    }

    let mut outputs = Vec::with_capacity(base_graph.outputs.len());
    for &ov in &base_graph.outputs {
        outputs.push(base_to_virt[ov.0 as usize]?);
    }
    graph.outputs = outputs;
    graph.validate().ok()?;
    if node_origins.len() != graph.nodes.len() || val_origins.len() != graph.values.len() {
        return None;
    }
    Some(MaterializedGraph { graph, node_origins, val_origins })
}

#[derive(Clone, Copy)]
enum InternalOperandPolicy {
    Forbid,
    AllowRep(usize),
    AllowAny,
}

/// Lifts a candidate replacement computed on `mat.graph` back onto `base_graph`, expanding any
/// absorbed prior `Replacement` nodes, dropping zero-cost `VirtualAdapter` nodes, resolving
/// internal real values cleanly, and rejecting no-op or ill-scoped rewrites.
#[allow(clippy::too_many_arguments)]
fn lift_replacement_to_base(
    base_graph: &Graph,
    base_index: &GraphIndex,
    committed: &[CommittedRep],
    mat: &MaterializedGraph,
    virt_rep: &Replacement,
    internal_policy: InternalOperandPolicy,
    bind_internal_results: &HashSet<ValueId>,
) -> Option<(CommittedRep, HashSet<usize>, HashSet<ValueId>)> {
    let mut base_replaced: Vec<NodeId> = Vec::new();
    let mut absorbed_reps: HashSet<usize> = HashSet::new();
    let mut extra_dead_views: Vec<NodeId> = Vec::new();
    let mut has_original = false;
    let mut prior_saved = 0.0f64;
    let mut prior_model_flops = 0.0f64;
    let mut prior_hw_flops = 0.0f64;

    for &vn in &virt_rep.replaced_nodes {
        match *mat.node_origins.get(vn.0 as usize)? {
            VirtNodeOrigin::Original(orig_nid) => {
                has_original = true;
                base_replaced.push(orig_nid);
            }
            VirtNodeOrigin::Replacement(rep_idx) => {
                if absorbed_reps.insert(rep_idx) {
                    let prev = &committed[rep_idx];
                    base_replaced.extend_from_slice(&prev.rep.replaced_nodes);
                    extra_dead_views.extend_from_slice(&prev.dead_views);
                    prior_saved += prev.rep.estimated_saved_seconds;
                    prior_model_flops += prev.rep.model_flops;
                    prior_hw_flops += prev.rep.hardware_flops;
                }
            }
            VirtNodeOrigin::VirtualAdapter => {}
            VirtNodeOrigin::LockedTile => return None,
        }
    }
    if base_replaced.is_empty() {
        return None;
    }
    base_replaced.sort_by_key(|nid| base_index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    base_replaced.dedup();
    extra_dead_views
        .sort_by_key(|nid| base_index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    extra_dead_views.dedup();

    let rep_set: HashSet<NodeId> = base_replaced.iter().copied().collect();
    extra_dead_views.retain(|nid| !rep_set.contains(nid));

    let mut operands: Vec<crate::ir::SlotShape> = Vec::with_capacity(virt_rep.operands.len());
    let mut used_internal_operands: HashSet<ValueId> = HashSet::new();
    for slot in &virt_rep.operands {
        let vv = slot.value?;
        let base_val = match *mat.val_origins.get(vv.0 as usize)? {
            VirtValOrigin::Base(bv) | VirtValOrigin::VirtualAdapter(bv) => bv,
            VirtValOrigin::InternalReal { base_val, rep_idx } => {
                if absorbed_reps.contains(&rep_idx) {
                    return None;
                }
                let ok = match internal_policy {
                    InternalOperandPolicy::Forbid => false,
                    InternalOperandPolicy::AllowRep(r) => r == rep_idx,
                    InternalOperandPolicy::AllowAny => true,
                };
                if !ok {
                    return None;
                }
                used_internal_operands.insert(base_val);
                base_val
            }
            VirtValOrigin::Synthetic => return None,
        };
        if base_index.producer_of(base_val).is_some_and(|(p, _)| rep_set.contains(&p)) {
            return None;
        }
        operands.push(crate::ir::SlotShape::bound(
            base_val,
            slot.dtype,
            slot.composite_dims.clone(),
        ));
    }

    let mut results: Vec<crate::ir::SlotShape> = Vec::with_capacity(virt_rep.results.len());
    let mut new_aux_real_vals: Vec<Option<ValueId>> = Vec::with_capacity(virt_rep.results.len());
    let mut seen_bound_results: HashSet<ValueId> = HashSet::new();
    for slot in &virt_rep.results {
        match slot.value {
            None => {
                results.push(crate::ir::SlotShape::auxiliary(
                    slot.dtype,
                    slot.composite_dims.clone(),
                ));
                new_aux_real_vals.push(None);
            }
            Some(vv) => match *mat.val_origins.get(vv.0 as usize)? {
                VirtValOrigin::Base(bv) | VirtValOrigin::VirtualAdapter(bv) => {
                    if !base_index.producer_of(bv).is_some_and(|(p, _)| rep_set.contains(&p))
                        || !seen_bound_results.insert(bv)
                    {
                        return None;
                    }
                    results.push(crate::ir::SlotShape::bound(
                        bv,
                        slot.dtype,
                        slot.composite_dims.clone(),
                    ));
                    new_aux_real_vals.push(None);
                }
                VirtValOrigin::InternalReal { base_val, rep_idx } => {
                    if !absorbed_reps.contains(&rep_idx)
                        || !base_index
                            .producer_of(base_val)
                            .is_some_and(|(p, _)| rep_set.contains(&p))
                    {
                        return None;
                    }
                    if bind_internal_results.contains(&base_val) {
                        if !seen_bound_results.insert(base_val) {
                            return None;
                        }
                        results.push(crate::ir::SlotShape::bound(
                            base_val,
                            slot.dtype,
                            slot.composite_dims.clone(),
                        ));
                        new_aux_real_vals.push(None);
                    } else {
                        results.push(crate::ir::SlotShape::auxiliary(
                            slot.dtype,
                            slot.composite_dims.clone(),
                        ));
                        new_aux_real_vals.push(Some(base_val));
                    }
                }
                VirtValOrigin::Synthetic => {
                    results.push(crate::ir::SlotShape::auxiliary(
                        slot.dtype,
                        slot.composite_dims.clone(),
                    ));
                    new_aux_real_vals.push(None);
                }
            },
        }
    }

    let anchor = match *mat.node_origins.get(virt_rep.anchor.0 as usize)? {
        VirtNodeOrigin::Original(id) => id,
        VirtNodeOrigin::Replacement(rep_idx) => committed[rep_idx].rep.anchor,
        VirtNodeOrigin::VirtualAdapter => *base_replaced.last()?,
        VirtNodeOrigin::LockedTile => return None,
    };
    let (model_flops, hardware_flops) =
        if virt_rep.model_flops > 0.0 || virt_rep.hardware_flops > 0.0 {
            (virt_rep.model_flops, virt_rep.hardware_flops)
        } else {
            (prior_model_flops, prior_hw_flops)
        };
    let lifted = Replacement {
        anchor,
        replaced_nodes: base_replaced,
        composite_name: virt_rep.composite_name.clone(),
        attrs: virt_rep.attrs.clone(),
        operands,
        results,
        estimated_saved_seconds: prior_saved + virt_rep.estimated_saved_seconds,
        model_flops,
        hardware_flops,
    };

    // Strict progress guard: never re-emit an unchanged single absorbed replacement.
    if !has_original && absorbed_reps.len() == 1 {
        let &only_idx = absorbed_reps.iter().next()?;
        let prev = &committed[only_idx].rep;
        if lifted.composite_name == prev.composite_name
            && lifted.attrs == prev.attrs
            && lifted.operands == prev.operands
            && lifted.results == prev.results
        {
            return None;
        }
    }

    // Verify slot shapes still match `base_graph` values exactly.
    for slot in lifted.operands.iter().chain(&lifted.results) {
        if let Some(bv) = slot.value {
            let sh = base_graph.value_shape(bv);
            let slot_elems = slot
                .composite_dims
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d));
            if sh.dtype != slot.dtype || slot_elems.is_none() || slot_elems != sh.num_elements() {
                return None;
            }
        }
    }

    Some((
        CommittedRep { rep: lifted, aux_real_vals: new_aux_real_vals, dead_views: extra_dead_views },
        absorbed_reps,
        used_internal_operands,
    ))
}

/// Builds a replacement whose `replaced_nodes` includes any `dead_views` absorbed with `prod`.
fn prod_with_dead_views(
    prod: &Replacement,
    dead_views: &[NodeId],
    index: &GraphIndex,
) -> Option<Replacement> {
    if dead_views.is_empty() {
        return None;
    }
    let mut cloned = prod.clone();
    cloned.replaced_nodes.extend_from_slice(dead_views);
    cloned
        .replaced_nodes
        .sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    cloned.replaced_nodes.dedup();
    Some(cloned)
}

/// Validates a complete candidate set of `CommittedRep`s (plus optional winning external
/// `TileLoop` synthetic replacements) simultaneously on `base_graph` over their final bound
/// operand/result edges (order-independent, handling both `rms_split_fusion` `dead_views`,
/// Verifies quotient-DAG acyclicity and value-erasure across `committed` templates plus any
/// winning `TileLoop` supernodes, returning the unified `ContractedDag`.
fn verify_composed_plan_with_extras(
    base_graph: &Graph,
    base_index: &GraphIndex,
    committed: &[CommittedRep],
    extra_reps: &[Replacement],
) -> Option<ContractedDag> {
    let owned: Vec<Option<Replacement>> = committed
        .iter()
        .map(|cre| prod_with_dead_views(&cre.rep, &cre.dead_views, base_index))
        .collect();
    let mut batch: Vec<&Replacement> = committed
        .iter()
        .zip(&owned)
        .map(|(cre, alt)| alt.as_ref().unwrap_or(&cre.rep))
        .collect();
    batch.extend(extra_reps.iter());
    ContractedDag::new(base_graph).try_commit_batch(base_graph, base_index, &batch)
}

/// Derives the canonical synthetic [`Replacement`] for a `TileLoop` covering `nodes` in `graph`
/// (sorted/deduped node cover, exact external operands, and exact escaping results), shared by
/// Stage 6 pricing (`candidate_saved_seconds`) and [`rewrite_graph_with_tile_loops`].
pub fn tile_loop_replacement(
    graph: &Graph,
    index: &GraphIndex,
    nodes: &[NodeId],
    saved_seconds: f64,
) -> Option<Replacement> {
    let n_nodes = graph.nodes.len();
    if nodes.is_empty() || nodes.iter().any(|nid| (nid.0 as usize) >= n_nodes) {
        return None;
    }
    let mut covered: Vec<NodeId> = nodes.to_vec();
    covered.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    covered.dedup();
    let covered_set: HashSet<NodeId> = covered.iter().copied().collect();
    let mut derived_ops = Vec::new();
    let mut seen_ops = HashSet::new();
    for &nid in &covered {
        for &ov in &graph.node(nid).operands {
            if index.producer_of(ov).is_none_or(|(p, _)| !covered_set.contains(&p))
                && seen_ops.insert(ov)
            {
                derived_ops.push(ov);
            }
        }
    }
    derived_ops.sort_by_key(|v| v.0);
    let mut derived_res = Vec::new();
    for &nid in &covered {
        for &rv in &graph.node(nid).results {
            let escapes = index.graph_outputs.contains(&rv)
                || index.users[rv.0 as usize].iter().any(|u| !covered_set.contains(u));
            if escapes {
                derived_res.push(rv);
            }
        }
    }
    derived_res.sort_by_key(|v| v.0);
    derived_res.dedup();
    if derived_res.is_empty() {
        return None;
    }
    let anchor = *covered.first()?;
    let operands = derived_ops
        .into_iter()
        .map(|v| {
            let sh = graph.value_shape(v);
            crate::ir::SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let results = derived_res
        .into_iter()
        .map(|rv| {
            let sh = graph.value_shape(rv);
            crate::ir::SlotShape::bound(rv, sh.dtype, sh.dims.clone())
        })
        .collect();
    Some(Replacement::new(anchor, covered, "loops", Vec::new(), operands, results, saved_seconds))
}

/// Builds a canonical synthetic [`Replacement`] representing an external
/// [`partition_milp::RegionKind::TileLoop`] candidate so BOTH `partition_milp` AND
/// `ContractedDag::try_commit_batch` / `materialize_graph` share ONE exact node cover, ONE exact
/// external-operand set, and ONE exact escaping-result set. Rejects any out-of-range ID,
/// self-dependent operand, or mismatched caller `external_operands` / `replacement` payload.
fn synthetic_tile_loop_rep(
    graph: &Graph,
    index: &GraphIndex,
    cand: &partition_milp::FusedRegionCandidate,
) -> Option<Replacement> {
    if !cand.saved_seconds.is_finite() || cand.saved_seconds <= 0.0 {
        return None;
    }
    let n_vals = graph.values.len();
    let mut raw_nodes: Vec<NodeId> = Vec::with_capacity(cand.nodes.len() + cand.dead_views.len());
    raw_nodes.extend_from_slice(&cand.nodes);
    raw_nodes.extend_from_slice(&cand.dead_views);
    let canonical = tile_loop_replacement(graph, index, &raw_nodes, cand.saved_seconds)?;
    let covered_set: HashSet<NodeId> = canonical.replaced_nodes.iter().copied().collect();
    let derived_ops: Vec<ValueId> = canonical.operands.iter().filter_map(|s| s.value).collect();
    let derived_res: Vec<ValueId> = canonical.results.iter().filter_map(|s| s.value).collect();
    if let Some(ext) = &cand.external_operands {
        let mut ext_sorted = Vec::with_capacity(ext.len());
        for &val in ext {
            if (val.0 as usize) >= n_vals {
                return None;
            }
            let (prod, _) = index.producer_of(val)?;
            if covered_set.contains(&prod) {
                return None;
            }
            ext_sorted.push(val);
        }
        ext_sorted.sort_by_key(|v| v.0);
        ext_sorted.dedup();
        if ext_sorted != derived_ops {
            return None;
        }
    }
    if let Some(rep) = &cand.replacement {
        let mut rep_nodes = rep.replaced_nodes.clone();
        rep_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
        rep_nodes.dedup();
        let rep_ops: Option<Vec<ValueId>> = rep.operands.iter().map(|s| s.value).collect();
        let rep_res: Option<Vec<ValueId>> = rep.results.iter().map(|s| s.value).collect();
        let (Some(mut rep_ops), Some(mut rep_res)) = (rep_ops, rep_res) else {
            return None;
        };
        rep_ops.sort_by_key(|v| v.0);
        rep_ops.dedup();
        rep_res.sort_by_key(|v| v.0);
        rep_res.dedup();
        if rep_nodes != canonical.replaced_nodes || rep_ops != derived_ops || rep_res != derived_res {
            return None;
        }
    }
    Some(canonical)
}

/// Converts a [`BatchConflict`] from `ContractedDag::try_commit_batch_detailed` into a minimal
/// signed cut `(pos, neg)` over candidate indices (`sum_{i in pos} x_i - sum_{j in neg} x_j <= |pos| - 1`).
fn batch_conflict_to_cut(
    conflict: BatchConflict,
    batch_item_sel: &[usize],
    candidates: &[partition_milp::FusedRegionCandidate],
    selected: Vec<usize>,
) -> (Vec<usize>, Vec<usize>) {
    let (mut pos, mut neg) = match conflict {
        BatchConflict::Single(bi) => (vec![batch_item_sel[bi]], Vec::new()),
        BatchConflict::Pair(a, b) => {
            let sa = batch_item_sel[a];
            let sb = batch_item_sel[b];
            if sa == sb { (vec![sa], Vec::new()) } else { (vec![sa, sb], Vec::new()) }
        }
        BatchConflict::ErasedUsedByUncovered { batch_idx, uncovered_user } => {
            let sa = batch_item_sel[batch_idx];
            let a_group = candidates[sa].atomic_group;
            let neg_cands: Vec<usize> = candidates
                .iter()
                .enumerate()
                .filter_map(|(ci, cand)| {
                    if ci == sa || (a_group.is_some() && cand.atomic_group == a_group) {
                        return None;
                    }
                    (cand.nodes.contains(&uncovered_user) || cand.dead_views.contains(&uncovered_user))
                        .then_some(ci)
                })
                .collect();
            (vec![sa], neg_cands)
        }
        BatchConflict::WholeBatch => (selected, Vec::new()),
    };
    pos.sort_unstable();
    pos.dedup();
    neg.sort_unstable();
    neg.dedup();
    (pos, neg)
}

/// Iteratively solves the unified MILP over `candidates` with lazy signed cuts derived from
/// `try_commit` (`BatchConflict` + per-batch-item candidate selector map) until a batch commits
/// cleanly or no new cut can be added.
fn solve_milp_with_cuts<T>(
    graph: &Graph,
    candidates: &[partition_milp::FusedRegionCandidate],
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    mut try_commit: impl FnMut(&[usize]) -> Result<T, (BatchConflict, Vec<usize>)>,
) -> Option<T> {
    let mut extra_cuts: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    loop {
        let report = partition_milp::select_unified_fusion_regions_with_signed_cuts(
            graph,
            candidates,
            &extra_cuts,
            oracle,
            &[],
        );
        match try_commit(&report.selected) {
            Ok(done) => return Some(done),
            Err((conflict, batch_item_sel)) => {
                let cut = batch_conflict_to_cut(conflict, &batch_item_sel, candidates, report.selected);
                if cut.0.is_empty() || extra_cuts.contains(&cut) {
                    return None;
                }
                extra_cuts.push(cut);
            }
        }
    }
}

/// Converts a signed net savings estimate into a strictly positive MILP objective weight,
/// returning `None` for non-finite savings or for negative savings when `use_cost_gate` is set.
fn score_for_milp(net_saved: f64, use_cost_gate: bool) -> Option<f64> {
    if !net_saved.is_finite() {
        return None;
    }
    if net_saved > 0.0 {
        Some(net_saved)
    } else if net_saved == 0.0 || !use_cost_gate {
        // Neutral 1-for-1 structural/layout rewrite (or explicit ungated mode): assign a tiny
        // canonical weight below any real DRAM/launch saving so genuine fusions always win.
        Some(1e-12)
    } else {
        None
    }
}

/// Runs one full fusion/recognition pass sequence over `graph`, returning the replacements
/// committed in this round alongside their auxiliary real-value maps, dead-view lists,
/// and `ContractedDag`.
#[allow(clippy::too_many_arguments)]
type GroupAdmitFn<'a> = &'a dyn Fn(&[Replacement], &Replacement, &[NodeId]) -> bool;
type GroupCommitFn<'a> = &'a dyn Fn(&[Replacement], &Replacement);

#[allow(clippy::too_many_arguments)]
fn run_single_round(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    run_recognize: bool,
    pre_claimed: &HashSet<NodeId>,
    initial_dag: ContractedDag,
    admit_single: &dyn Fn(&Replacement) -> bool,
    admit_split_single: &dyn Fn(&Replacement) -> bool,
    admit_group_outer: GroupAdmitFn<'_>,
    on_group_committed: GroupCommitFn<'_>,
    admit_transpose: &dyn Fn(&Replacement) -> bool,
    quote_rep: &dyn Fn(&Replacement) -> Option<LaunchTiming>,
    quote_baseline: &dyn Fn(&Replacement) -> Option<LaunchTiming>,
) -> (Vec<CommittedRep>, ContractedDag) {
    let mut claimed: HashSet<NodeId> = pre_claimed.clone();
    let contracted = RefCell::new(initial_dag);
    let mut replacements: Vec<Replacement> = Vec::new();
    let mut aux_by_anchor: HashMap<NodeId, Vec<Option<ValueId>>> = HashMap::new();
    let mut dead_views_by_anchor: HashMap<NodeId, Vec<NodeId>> = HashMap::new();

    // 1. Structural recognition of high-level attention/norm composites runs first so competing
    //    fusion passes (`rms_split_fusion`, `product_fusion`, `row_hook_fusion`, `boundary_fusion`)
    //    observe canonical composites in Round 0.
    if run_recognize && options.recognize_patterns {
        let rec_admit = |rep: &Replacement| -> bool {
            let mut state = contracted.borrow_mut();
            let Some(check) = state.check_replacement(graph, index, rep) else {
                return false;
            };
            if !admit_single(rep) {
                return false;
            }
            state.commit_replacement(graph, rep, check);
            true
        };
        for rec in recognize::recognize_stage(
            recognize::RecognizeStage::AttentionAndNorms,
            graph,
            index,
            target,
            options,
            &rec_admit,
            &mut claimed,
        ) {
            if !rec.aux_real_vals.is_empty() {
                aux_by_anchor.insert(rec.rep.anchor, rec.aux_real_vals);
            }
            replacements.push(rec.rep);
        }
    }

    // 2. Collect competing fusion candidates across all enabled passes against independent clones
    //    of `(claimed, contracted)` so no pass order greedily starves a higher-saving fusion, then
    //    select the globally optimal node-disjoint acyclic subset via Weighted Set Packing + lazy
    //    quotient-DAG cycle-elimination cuts (`partition_milp::select_unified_fusion_regions`).
    struct ProposedGroup {
        deps: Vec<Replacement>,
        prod: Replacement,
        dead_views: Vec<NodeId>,
    }
    enum ProposalPayload {
        Single {
            rep: Replacement,
            aux_real_vals: Vec<Option<ValueId>>,
        },
        GroupMember {
            group_idx: usize,
            is_producer: bool,
        },
    }

    let base_dag_snapshot = contracted.borrow().clone();
    let mut proposed_groups: Vec<ProposedGroup> = Vec::new();
    let mut candidates: Vec<partition_milp::FusedRegionCandidate> = Vec::new();
    let mut payloads: Vec<ProposalPayload> = Vec::new();
    let mut cand_scores: Vec<CandidateScores> = Vec::new();
    let mut seen_single_keys: HashSet<RepStateKey> = HashSet::new();

    let commit_split_group_in_dag = |dag: &mut ContractedDag,
                                     deps: &[Replacement],
                                     prod: &Replacement,
                                     dead_views: &[NodeId]|
     -> bool {
        let mut undo = DagUndo::new(dag);
        for rep in deps {
            let Some(check) = dag.check_replacement(graph, index, rep) else {
                dag.rollback(undo);
                return false;
            };
            dag.commit_replacement_impl(graph, rep, check, Some(&mut undo));
        }
        let prod_for_dag = prod_with_dead_views(prod, dead_views, index);
        let dag_prod = prod_for_dag.as_ref().unwrap_or(prod);
        let Some(prod_check) = dag.check_replacement(graph, index, dag_prod) else {
            dag.rollback(undo);
            return false;
        };
        dag.commit_replacement_impl(graph, dag_prod, prod_check, Some(&mut undo));
        true
    };

    if options.fuse_products {
        let mut local_claimed = claimed.clone();
        let local_dag = RefCell::new(base_dag_snapshot.clone());
        let local_groups: RefCell<Vec<ProposedGroup>> = RefCell::new(Vec::new());
        let local_admit_group =
            |dependents: &[Replacement], producer: &Replacement, dead_views: &[NodeId]| -> bool {
                if !admit_group_outer(dependents, producer, dead_views) {
                    return false;
                }
                if !commit_split_group_in_dag(
                    &mut local_dag.borrow_mut(),
                    dependents,
                    producer,
                    dead_views,
                ) {
                    return false;
                }
                local_groups.borrow_mut().push(ProposedGroup {
                    deps: dependents.to_vec(),
                    prod: producer.clone(),
                    dead_views: dead_views.to_vec(),
                });
                true
            };
        let _ = rms_split_fusion::split_row_norms(
            graph,
            index,
            target,
            options,
            admit_split_single,
            &local_admit_group,
            &mut local_claimed,
        );
        for grp in local_groups.into_inner() {
            let g_idx = proposed_groups.len();
            let g_id = (g_idx + 1) as u32;
            let mut all_refs: Vec<&Replacement> = Vec::with_capacity(1 + grp.deps.len());
            all_refs.push(&grp.prod);
            for d in &grp.deps {
                all_refs.push(d);
            }
            let (exact_s, fallback_s) = region_saved_seconds(
                graph,
                index,
                target,
                options.deterministic,
                &all_refs,
                &grp.dead_views,
                quote_rep,
                quote_baseline,
            );
            let g_size = 1 + grp.deps.len();

            let pid = candidates.len();
            candidates.push(partition_milp::FusedRegionCandidate {
                id: pid,
                kind: partition_milp::RegionKind::Template {
                    composite_name: grp.prod.composite_name.clone(),
                },
                nodes: grp.prod.replaced_nodes.clone(),
                dead_views: grp.dead_views.clone(),
                saved_seconds: 0.0,
                atomic_group: Some(g_id),
                external_operands: Some(grp.prod.operands.iter().filter_map(|s| s.value).collect()),
                replacement: None,
            });
            payloads.push(ProposalPayload::GroupMember {
                group_idx: g_idx,
                is_producer: true,
            });
            cand_scores.push(CandidateScores {
                exact: exact_s,
                product: None,
                fallback: fallback_s,
                group_size: g_size,
            });
            for dep in &grp.deps {
                let did = candidates.len();
                candidates.push(partition_milp::FusedRegionCandidate {
                    id: did,
                    kind: partition_milp::RegionKind::Template {
                        composite_name: dep.composite_name.clone(),
                    },
                    nodes: dep.replaced_nodes.clone(),
                    dead_views: Vec::new(),
                    saved_seconds: 0.0,
                    atomic_group: Some(g_id),
                    external_operands: Some(dep.operands.iter().filter_map(|s| s.value).collect()),
                    replacement: None,
                });
                payloads.push(ProposalPayload::GroupMember {
                    group_idx: g_idx,
                    is_producer: false,
                });
                cand_scores.push(CandidateScores {
                    exact: exact_s,
                    product: None,
                    fallback: fallback_s,
                    group_size: g_size,
                });
            }
            proposed_groups.push(grp);
        }
    }

    // Evaluate every competing proposal against the read-only `base_dag_snapshot` without
    // committing locally inside a pass, so overlapping alternatives within the same pass (such as
    // `GEMM_1 -> E -> GEMM_2` epilogue vs prologue) all enter the single global MILP together.
    let mut push_single = |rep: Replacement, aux_real_vals: Vec<Option<ValueId>>, from_product: bool| {
        if !seen_single_keys.insert(rep_state_key(&rep)) {
            return;
        }
        let (exact_s, fallback_s) = region_saved_seconds(
            graph,
            index,
            target,
            options.deterministic,
            &[&rep],
            &[],
            quote_rep,
            quote_baseline,
        );
        // `product_fusion` skips its cost model and leaves `estimated_saved_seconds == 0.0` when
        // `use_cost_gate == false`; only treat it as a component clock when `use_cost_gate` ran.
        let product_s = (from_product
            && options.use_cost_gate
            && rep.estimated_saved_seconds.is_finite())
        .then_some(rep.estimated_saved_seconds);
        let id = candidates.len();
        candidates.push(partition_milp::FusedRegionCandidate {
            id,
            kind: partition_milp::RegionKind::Template {
                composite_name: rep.composite_name.clone(),
            },
            nodes: rep.replaced_nodes.clone(),
            dead_views: Vec::new(),
            saved_seconds: 0.0,
            atomic_group: None,
            external_operands: Some(rep.operands.iter().filter_map(|s| s.value).collect()),
            replacement: None,
        });
        payloads.push(ProposalPayload::Single { rep, aux_real_vals });
        cand_scores.push(CandidateScores {
            exact: exact_s,
            product: product_s,
            fallback: fallback_s,
            group_size: 1,
        });
    };
    type CollectPassFn<'a> =
        dyn Fn(&dyn Fn(&Replacement) -> bool, &mut HashSet<NodeId>) -> Vec<(Replacement, Vec<Option<ValueId>>)> + 'a;
    let mut collect_pass = |from_product: bool, run: &CollectPassFn<'_>| {
        let mut local_claimed = claimed.clone();
        let local_admit = |rep: &Replacement| -> bool {
            base_dag_snapshot.check_replacement(graph, index, rep).is_some() && admit_single(rep)
        };
        for (rep, aux) in run(&local_admit, &mut local_claimed) {
            push_single(rep, aux, from_product);
        }
    };
    let no_aux = |reps: Vec<Replacement>| reps.into_iter().map(|r| (r, Vec::new())).collect();

    if options.fuse_products || options.fuse_row_hooks {
        collect_pass(false, &|a, lc| no_aux(boundary_fusion::fuse_producer_boundaries(graph, index, target, a, lc)));
    }
    if options.fuse_products {
        collect_pass(false, &|a, lc| no_aux(boundary_fusion::fuse_product_boundaries(graph, index, target, options, a, lc)));
        collect_pass(true, &|a, lc| no_aux(product_fusion::fuse_products(graph, index, target, options, a, lc)));
        collect_pass(false, &|a, lc| no_aux(tiled_fused::fuse_tiled_regions(graph, index, target, options, a, lc)));
    }
    if options.fuse_row_hooks {
        collect_pass(false, &|a, lc| no_aux(row_hook_fusion::fuse_row_hooks(graph, index, target, options, a, lc)));
    }
    if options.fuse_products || options.fuse_row_hooks {
        collect_pass(false, &|a, lc| no_aux(boundary_fusion::fuse_post_boundaries(graph, index, target, options, a, lc)));
    }
    if run_recognize && options.recognize_patterns {
        collect_pass(false, &|a, lc| {
            recognize::recognize_stage(recognize::RecognizeStage::Swiglu, graph, index, target, options, a, lc)
                .into_iter()
                .map(|rec| (rec.rep, rec.aux_real_vals))
                .collect()
        });
    }

    drop(collect_pass);
    drop(push_single);
    let accepted_net = reconcile_component_scores(
        &mut candidates,
        &mut payloads,
        &cand_scores,
        options.use_cost_gate,
    );

    // 3. Solve global Weighted Set Packing + Lazy Quotient-DAG Cycle Cuts and commit winners.
    //    Validate the ENTIRE selected batch simultaneously over its final bound operand/result
    //    edges via `try_commit_batch_detailed` (never failing on temporary candidate-index
    //    prefixes when a later selected breaker removes an intermediate edge). If a selected batch
    //    fails value-erasure or batch consistency, emit the minimal 1-var, 2-var, or signed cut
    //    describing that exact conflict instead of forbidding the entire multi-layer selection.
    if !candidates.is_empty()
        && let Some((trial_dag, committed_sel_indices)) = solve_milp_with_cuts(
            graph,
            &candidates,
            oracle,
            |selected| {
                enum BatchItem {
                    Single(usize),
                    GroupProd(usize, usize),
                    GroupDep(usize, usize),
                }
                let mut committed_sel_indices: Vec<usize> = Vec::new();
                let mut committed_groups: HashSet<usize> = HashSet::new();
                let mut owned_prods: Vec<Option<Replacement>> = Vec::new();
                let mut batch_items: Vec<BatchItem> = Vec::new();
                let mut batch_item_sel: Vec<usize> = Vec::new();
                for &sel_idx in selected {
                    match &payloads[sel_idx] {
                        ProposalPayload::GroupMember { group_idx, is_producer } => {
                            if !*is_producer || !committed_groups.insert(*group_idx) {
                                continue;
                            }
                            let grp = &proposed_groups[*group_idx];
                            let prod_idx = owned_prods.len();
                            owned_prods.push(prod_with_dead_views(&grp.prod, &grp.dead_views, index));
                            batch_items.push(BatchItem::GroupProd(*group_idx, prod_idx));
                            batch_item_sel.push(sel_idx);
                            for dep_i in 0..grp.deps.len() {
                                batch_items.push(BatchItem::GroupDep(*group_idx, dep_i));
                                batch_item_sel.push(sel_idx);
                            }
                            committed_sel_indices.push(sel_idx);
                        }
                        ProposalPayload::Single { .. } => {
                            batch_items.push(BatchItem::Single(sel_idx));
                            batch_item_sel.push(sel_idx);
                            committed_sel_indices.push(sel_idx);
                        }
                    }
                }
                let batch_reps: Vec<&Replacement> = batch_items
                    .iter()
                    .map(|item| match *item {
                        BatchItem::Single(sel_idx) => match &payloads[sel_idx] {
                            ProposalPayload::Single { rep, .. } => rep,
                            ProposalPayload::GroupMember { .. } => unreachable!(),
                        },
                        BatchItem::GroupProd(group_idx, prod_idx) => owned_prods[prod_idx]
                            .as_ref()
                            .unwrap_or(&proposed_groups[group_idx].prod),
                        BatchItem::GroupDep(group_idx, dep_i) => &proposed_groups[group_idx].deps[dep_i],
                    })
                    .collect();
                base_dag_snapshot
                    .try_commit_batch_detailed(graph, index, &batch_reps)
                    .map(|dag| (dag, committed_sel_indices))
                    .map_err(|conflict| (conflict, batch_item_sel))
            },
        )
    {
        *contracted.borrow_mut() = trial_dag;
        for sel_idx in committed_sel_indices {
            match &payloads[sel_idx] {
                ProposalPayload::GroupMember { group_idx, .. } => {
                    let grp = &proposed_groups[*group_idx];
                    if !grp.dead_views.is_empty() {
                        dead_views_by_anchor.insert(grp.prod.anchor, grp.dead_views.clone());
                    }
                    claimed.extend(grp.prod.replaced_nodes.iter().copied());
                    claimed.extend(grp.dead_views.iter().copied());
                    for dep in &grp.deps {
                        claimed.extend(dep.replaced_nodes.iter().copied());
                    }
                    on_group_committed(&grp.deps, &grp.prod);
                    let mut prod = grp.prod.clone();
                    prod.estimated_saved_seconds = accepted_net[sel_idx];
                    replacements.push(prod);
                    for dep in &grp.deps {
                        let mut dep_won = dep.clone();
                        dep_won.estimated_saved_seconds = 0.0;
                        replacements.push(dep_won);
                    }
                }
                ProposalPayload::Single { rep, aux_real_vals } => {
                    claimed.extend(rep.replaced_nodes.iter().copied());
                    if !aux_real_vals.is_empty() {
                        aux_by_anchor.insert(rep.anchor, aux_real_vals.clone());
                    }
                    let mut won = rep.clone();
                    won.estimated_saved_seconds = accepted_net[sel_idx];
                    replacements.push(won);
                }
            }
        }
    }

    // 4. Unwrap remaining GEMM weight transposes across committed replacements & unclaimed nodes.
    if options.fuse_products || options.fuse_row_hooks {
        let commit_transpose_group =
            |erased: &[(NodeId, ValueId, ValueId)],
             rebinds: &[(NodeId, ValueId, ValueId)],
             new_reps: &[Replacement]|
             -> bool {
                contracted.borrow_mut().commit_transpose_group(
                    graph, index, erased, rebinds, new_reps,
                )
            };
        boundary_fusion::fuse_gemm_weight_transposes(
            graph,
            index,
            target,
            admit_transpose,
            &commit_transpose_group,
            &mut claimed,
            &mut replacements,
        );
    }

    let committed: Vec<CommittedRep> = replacements
        .into_iter()
        .map(|rep| {
            let aux_real_vals = aux_by_anchor.remove(&rep.anchor).unwrap_or_default();
            let dead_views = dead_views_by_anchor.remove(&rep.anchor).unwrap_or_default();
            CommittedRep { rep, aux_real_vals, dead_views }
        })
        .collect();
    (committed, contracted.into_inner())
}

/// Competes the fully composed multi-round template plan `current_committed` (preserving
/// dataflow-coupled atomic components such as `rms_split_fusion` producer+consumer groups on their
/// full composed CM02 savings) against competing caller `TileLoop` candidates in one unified MILP
/// solve, so Round-0 `TileLoop`s never prematurely lock nodes away from Round-1+ cross-template
/// fusions (`RMSNorm -> GEMM`, `GEMM -> SwiGLU/Quant`, `Attention -> Gate`). Returns the sorted
/// winning `TileLoop` IDs, their contracted synthetic replacements, and whether any template
/// replacement was displaced (so callers can re-optimize uncovered nodes around winning tiles).
#[allow(clippy::too_many_arguments)]
fn compete_composed_with_tile_loops(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    current_committed: &mut Vec<CommittedRep>,
    extra_candidates: &[partition_milp::FusedRegionCandidate],
    quote_rep: &dyn Fn(&Replacement) -> Option<LaunchTiming>,
    quote_baseline: &dyn Fn(&Replacement) -> Option<LaunchTiming>,
) -> (Vec<usize>, Vec<Replacement>, bool) {
    if extra_candidates.is_empty() || current_committed.is_empty() {
        return (Vec::new(), Vec::new(), false);
    }
    let template_covered_nodes: HashSet<NodeId> = current_committed
        .iter()
        .flat_map(|c| c.rep.replaced_nodes.iter().chain(&c.dead_views).copied())
        .collect();
    let contested_ext_groups: HashSet<u32> = extra_candidates
        .iter()
        .filter_map(|e| {
            let g = e.atomic_group?;
            (e.kind == partition_milp::RegionKind::TileLoop
                && e.nodes
                    .iter()
                    .chain(&e.dead_views)
                    .any(|n| template_covered_nodes.contains(n)))
            .then_some(g)
        })
        .collect();
    let mut prepared_extras: Vec<(&partition_milp::FusedRegionCandidate, Option<Replacement>)> =
        Vec::new();
    let mut invalid_ext_groups: HashSet<u32> = HashSet::new();
    for extra in extra_candidates {
        let competes = extra
            .atomic_group
            .is_some_and(|g| contested_ext_groups.contains(&g))
            || (extra.kind == partition_milp::RegionKind::TileLoop
                && extra
                    .nodes
                    .iter()
                    .chain(&extra.dead_views)
                    .any(|n| template_covered_nodes.contains(n)));
        if !competes {
            continue;
        }
        let valid_rep = if extra.kind == partition_milp::RegionKind::TileLoop {
            synthetic_tile_loop_rep(graph, index, extra)
        } else {
            None
        };
        if valid_rep.is_none()
            && let Some(g) = extra.atomic_group
        {
            invalid_ext_groups.insert(g);
        }
        prepared_extras.push((extra, valid_rep));
    }
    let valid_extras: Vec<(&partition_milp::FusedRegionCandidate, Replacement)> = prepared_extras
        .into_iter()
        .filter_map(|(extra, rep)| {
            (!extra.atomic_group.is_some_and(|g| invalid_ext_groups.contains(&g)))
                .then_some(rep.map(|r| (extra, r)))
                .flatten()
        })
        .collect();
    if valid_extras.is_empty() {
        return (Vec::new(), Vec::new(), false);
    }

    // Derive exact atomic components of `current_committed` via Union-Find over value-erasure
    // coupling: if template `i` erases an internal value consumed by template `j` (e.g.
    // `rms_split_fusion` producer + GEMM prologue consumers), they must be selected all-or-none.
    let n_tmpl = current_committed.len();
    let mut parent: Vec<usize> = (0..n_tmpl).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let mut erased_owner: HashMap<ValueId, usize> = HashMap::new();
    let mut produced_owner: HashMap<ValueId, usize> = HashMap::new();
    for (i, cre) in current_committed.iter().enumerate() {
        let exported: HashSet<ValueId> = cre.rep.results.iter().filter_map(|s| s.value).collect();
        for &nid in cre.rep.replaced_nodes.iter().chain(&cre.dead_views) {
            for &v in &graph.node(nid).results {
                produced_owner.insert(v, i);
                if !exported.contains(&v) {
                    erased_owner.insert(v, i);
                }
            }
        }
    }
    for (j, cre) in current_committed.iter().enumerate() {
        let mut connect = |owner: usize| {
            let ri = find(&mut parent, owner);
            let rj = find(&mut parent, j);
            if ri != rj {
                parent[rj] = ri;
            }
        };
        let mut orig_reads: HashSet<ValueId> = HashSet::new();
        for &nid in cre.rep.replaced_nodes.iter().chain(&cre.dead_views) {
            for &v in &graph.node(nid).operands {
                orig_reads.insert(v);
                if let Some(&i) = erased_owner.get(&v) {
                    connect(i);
                }
            }
        }
        for slot in &cre.rep.operands {
            if let Some(v) = slot.value {
                if let Some(&i) = erased_owner.get(&v) {
                    connect(i);
                } else if !orig_reads.contains(&v)
                    && let Some(&i) = produced_owner.get(&v)
                {
                    // `j` was rewritten to consume a newly exposed internal/auxiliary output of
                    // `i` (e.g. `rms_split_fusion` `emit_msq`) that `j` did not read in `graph`.
                    connect(i);
                }
            }
        }
    }
    let mut comps_by_root: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n_tmpl {
        let r = find(&mut parent, i);
        comps_by_root.entry(r).or_default().push(i);
    }
    let mut comps: Vec<Vec<usize>> = comps_by_root.into_values().collect();
    comps.sort_by_key(|c| c[0]);

    enum Phase2Payload {
        Template(usize),
        TileLoop { extra_id: usize, synthetic_rep: Replacement },
    }
    let mut candidates: Vec<partition_milp::FusedRegionCandidate> =
        Vec::with_capacity(n_tmpl + valid_extras.len());
    let mut payloads: Vec<Phase2Payload> = Vec::with_capacity(n_tmpl + valid_extras.len());
    let mut cand_scores: Vec<CandidateScores> = Vec::with_capacity(n_tmpl + valid_extras.len());
    let mut next_group: u32 = 1;

    for comp in comps {
        let comp_reps: Vec<&Replacement> = comp.iter().map(|&i| &current_committed[i].rep).collect();
        let comp_dead: Vec<NodeId> = comp
            .iter()
            .flat_map(|&i| current_committed[i].dead_views.iter().copied())
            .collect();
        let (exact_s, fallback_s) = region_saved_seconds(
            graph,
            index,
            target,
            options.deterministic,
            &comp_reps,
            &comp_dead,
            quote_rep,
            quote_baseline,
        );
        eprintln!("DIAG phase2_tmpl: name={} nodes={:?} exact={:?} fb={:.6e}", current_committed[comp[0]].rep.composite_name, current_committed[comp[0]].rep.replaced_nodes, exact_s, fallback_s);
        let group_size = comp.len();
        let group_id = (group_size > 1).then(|| {
            let g = next_group;
            next_group = next_group.saturating_add(1);
            g
        });
        for i in comp {
            let cre = &current_committed[i];
            let id = candidates.len();
            candidates.push(partition_milp::FusedRegionCandidate {
                id,
                kind: partition_milp::RegionKind::Template {
                    composite_name: cre.rep.composite_name.clone(),
                },
                nodes: cre.rep.replaced_nodes.clone(),
                dead_views: cre.dead_views.clone(),
                saved_seconds: 0.0,
                atomic_group: group_id,
                external_operands: Some(cre.rep.operands.iter().filter_map(|s| s.value).collect()),
                replacement: None,
            });
            payloads.push(Phase2Payload::Template(i));
            cand_scores.push(CandidateScores {
                exact: exact_s,
                product: None,
                fallback: fallback_s,
                group_size,
            });
        }
    }

    let mut ext_group_map: HashMap<u32, u32> = HashMap::new();
    for (extra, synthetic_rep) in valid_extras {
        let remapped_group = extra.atomic_group.map(|g| {
            *ext_group_map.entry(g).or_insert_with(|| {
                let assigned = next_group;
                next_group = next_group.saturating_add(1);
                assigned
            })
        });
        let covered_nodes = synthetic_rep.replaced_nodes.clone();
        let canonical_ops: Vec<ValueId> =
            synthetic_rep.operands.iter().filter_map(|s| s.value).collect();
        let exact_s = tile_loop_calibrated_saved_seconds(graph, index, target, &synthetic_rep);
        eprintln!("DIAG tile_loop: nodes={:?} exact={:?} fb={:.6e}", covered_nodes, exact_s, extra.saved_seconds);
        let id = candidates.len();
        candidates.push(partition_milp::FusedRegionCandidate {
            id,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: covered_nodes,
            dead_views: Vec::new(),
            saved_seconds: 0.0,
            atomic_group: remapped_group,
            external_operands: Some(canonical_ops),
            replacement: None,
        });
        payloads.push(Phase2Payload::TileLoop { extra_id: extra.id, synthetic_rep });
        cand_scores.push(CandidateScores {
            exact: exact_s,
            product: None,
            fallback: extra.saved_seconds,
            group_size: 1,
        });
    }

    let accepted_net = reconcile_component_scores(
        &mut candidates,
        &mut payloads,
        &cand_scores,
        options.use_cost_gate,
    );

    let base_dag = ContractedDag::new(graph);
    let Some((mut kept_pairs, mut selected_tile_pairs)) = solve_milp_with_cuts(
        graph,
        &candidates,
        oracle,
        |selected| {
            let owned_with_dead: Vec<Option<Replacement>> = selected
                .iter()
                .map(|&sel_idx| match &payloads[sel_idx] {
                    Phase2Payload::Template(i) => {
                        let cre = &current_committed[*i];
                        prod_with_dead_views(&cre.rep, &cre.dead_views, index)
                    }
                    Phase2Payload::TileLoop { .. } => None,
                })
                .collect();
            let batch_reps: Vec<&Replacement> = selected
                .iter()
                .zip(&owned_with_dead)
                .map(|(&sel_idx, owned)| match &payloads[sel_idx] {
                    Phase2Payload::Template(i) => owned.as_ref().unwrap_or(&current_committed[*i].rep),
                    Phase2Payload::TileLoop { synthetic_rep, .. } => synthetic_rep,
                })
                .collect();
            base_dag
                .try_commit_batch_detailed(graph, index, &batch_reps)
                .map(|_| {
                    let mut kept = Vec::new();
                    let mut tiles = Vec::new();
                    for &sel_idx in selected {
                        match &payloads[sel_idx] {
                            Phase2Payload::Template(i) => {
                                let is_group_dep = candidates[sel_idx].atomic_group.is_some()
                                    && current_committed[*i].rep.estimated_saved_seconds == 0.0;
                                let net = if is_group_dep { 0.0 } else { accepted_net[sel_idx] };
                                kept.push((*i, net));
                            }
                            Phase2Payload::TileLoop { extra_id, synthetic_rep } => {
                                let mut rep = synthetic_rep.clone();
                                rep.estimated_saved_seconds = accepted_net[sel_idx];
                                tiles.push((*extra_id, rep));
                            }
                        }
                    }
                    (kept, tiles)
                })
                .map_err(|conflict| (conflict, selected.to_vec()))
        },
    ) else {
        return (Vec::new(), Vec::new(), false);
    };
    kept_pairs.sort_by_key(|(i, _)| *i);
    let dropped_any = kept_pairs.len() < n_tmpl;
    let mut next_committed = Vec::with_capacity(kept_pairs.len());
    let mut old: Vec<Option<CommittedRep>> =
        std::mem::take(current_committed).into_iter().map(Some).collect();
    for (i, net) in kept_pairs {
        if let Some(mut cre) = old[i].take() {
            cre.rep.estimated_saved_seconds = net;
            next_committed.push(cre);
        }
    }
    *current_committed = next_committed;
    selected_tile_pairs.sort_by_key(|(id, _)| *id);
    selected_tile_pairs.dedup_by_key(|(id, _)| *id);
    let selected_tile_loops: Vec<usize> = selected_tile_pairs.iter().map(|(id, _)| *id).collect();
    let selected_tile_reps: Vec<Replacement> =
        selected_tile_pairs.into_iter().map(|(_, rep)| rep).collect();
    (selected_tile_loops, selected_tile_reps, dropped_any)
}

/// Output of [`rewrite_graph_with_tile_loops`]: winning template replacements plus the sorted
/// caller IDs (`FusedRegionCandidate::id`) of winning [`partition_milp::RegionKind::TileLoop`]
/// regions selected jointly in the unified MILP partitioner.
#[derive(Debug, Clone, Default)]
pub struct UnifiedRewritePlan {
    pub plan: RewritePlan,
    pub selected_tile_loops: Vec<usize>,
}

/// Runs recognition, product-region fusion, and row-hook fusion over `graph` for `target`,
/// iterating to a strict fixed point with exact connected-component Set Packing + lazy cycle-cut
/// selection across competing fusion passes.
pub fn rewrite_graph_with_admission<F, R>(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: F,
) -> RewritePlan
where
    F: Fn(&Replacement) -> R,
    R: Into<AdmitOutcome>,
{
    rewrite_graph_with_oracle(graph, target, options, None, admit)
}

/// Runs recognition and cross-template fusion over `graph` for `target`, solving competing fusion
/// proposals per round with an optional external [`rime_algebra::milp::MilpOracle`] (e.g.
/// `rime-highs::HighsOracle`) verified for exact node-disjointness, atomic-group coherence, and
/// quotient-DAG acyclicity, falling back cleanly to exact branch-and-bound when `oracle` is `None`.
pub fn rewrite_graph_with_oracle<F, R>(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    admit: F,
) -> RewritePlan
where
    F: Fn(&Replacement) -> R,
    R: Into<AdmitOutcome>,
{
    rewrite_graph_with_tile_loops(graph, target, options, oracle, &[], admit).plan
}

#[allow(clippy::too_many_arguments)]
fn compose_templates_to_fixed_point(
    graph: &Graph,
    base_index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    seed_committed: Vec<CommittedRep>,
    locked_nodes: &HashSet<NodeId>,
    locked_tile_reps: &[Replacement],
    memo_admit_outcome: &dyn Fn(&Replacement) -> AdmitOutcome,
    memo_quote_baseline: &dyn Fn(&Replacement) -> Option<LaunchTiming>,
) -> Option<Vec<CommittedRep>> {
    let memo_admit = |rep: &Replacement| memo_admit_outcome(rep).is_admitted();
    let quote_base = |rep: &Replacement| memo_admit_outcome(rep).planned_timing();
    let admit_group_r0 =
        |deps: &[Replacement], prod: &Replacement, _dead: &[NodeId]| -> bool {
            memo_admit(prod) && deps.iter().all(&memo_admit)
        };
    let initial_dag = if seed_committed.is_empty() && locked_tile_reps.is_empty() {
        ContractedDag::new(graph)
    } else {
        verify_composed_plan_with_extras(graph, base_index, &seed_committed, locked_tile_reps)?
    };
    let mut pre_claimed = locked_nodes.clone();
    for cre in &seed_committed {
        pre_claimed.extend(cre.rep.replaced_nodes.iter().copied());
        pre_claimed.extend(cre.dead_views.iter().copied());
    }
    let (round0_new, _) = run_single_round(
        graph,
        base_index,
        target,
        options,
        oracle,
        true,
        &pre_claimed,
        initial_dag,
        &memo_admit,
        &memo_admit,
        &admit_group_r0,
        &|_, _| {},
        &memo_admit,
        &quote_base,
        memo_quote_baseline,
    );
    let mut current_committed = seed_committed;
    current_committed.extend(round0_new);

    type PendingGroupMeta = HashMap<RepStateKey, (Option<usize>, HashSet<ValueId>)>;
    if !current_committed.is_empty()
        && (options.fuse_products || options.fuse_row_hooks)
        && let Some(mut current_base_dag) = verify_composed_plan_with_extras(
            graph,
            base_index,
            &current_committed,
            locked_tile_reps,
        )
    {
        let mut seen_states: HashSet<Vec<RepStateKey>> = HashSet::new();
        seen_states.insert(plan_state_key(&current_committed));
        let empty_claimed: HashSet<NodeId> = HashSet::new();
        while let Some(mat) =
            materialize_graph(graph, &current_committed, locked_tile_reps, &current_base_dag)
        {
            let virt_index = GraphIndex::build(&mat.graph);
            let virt_locked: HashSet<NodeId> = if locked_nodes.is_empty() && locked_tile_reps.is_empty() {
                empty_claimed.clone()
            } else {
                mat.node_origins
                    .iter()
                    .enumerate()
                    .filter_map(|(vi, orig)| match orig {
                        VirtNodeOrigin::Original(orig_nid) if locked_nodes.contains(orig_nid) => {
                            Some(NodeId(vi as u32))
                        }
                        VirtNodeOrigin::LockedTile => Some(NodeId(vi as u32)),
                        _ => None,
                    })
                    .collect()
            };
            let empty_binds: HashSet<ValueId> = HashSet::new();
            let dep_internal_for_anchor: RefCell<HashMap<NodeId, usize>> =
                RefCell::new(HashMap::new());
            let prod_binds_for_anchor: RefCell<HashMap<NodeId, HashSet<ValueId>>> =
                RefCell::new(HashMap::new());
            let pending_group_meta: RefCell<PendingGroupMeta> = RefCell::new(HashMap::new());

            let lift_ok = |virt_rep: &Replacement, policy: InternalOperandPolicy| -> bool {
                lift_replacement_to_base(
                    graph,
                    base_index,
                    &current_committed,
                    &mat,
                    virt_rep,
                    policy,
                    &empty_binds,
                )
                .is_some_and(|(cre, _, _)| memo_admit(&cre.rep))
            };
            let admit_single_virt =
                |virt_rep: &Replacement| lift_ok(virt_rep, InternalOperandPolicy::Forbid);
            let admit_split_single_virt =
                |virt_rep: &Replacement| lift_ok(virt_rep, InternalOperandPolicy::AllowAny);
            let admit_transpose_virt = |virt_rep: &Replacement| {
                let policy = dep_internal_for_anchor
                    .borrow()
                    .get(&virt_rep.anchor)
                    .copied()
                    .map_or(InternalOperandPolicy::Forbid, InternalOperandPolicy::AllowRep);
                lift_ok(virt_rep, policy)
            };
            let admit_group_virt =
                |deps: &[Replacement], prod: &Replacement, dead_views: &[NodeId]| -> bool {
                    let prod_rep_idx = prod.replaced_nodes.iter().find_map(|&vn| {
                        match mat.node_origins.get(vn.0 as usize).copied() {
                            Some(VirtNodeOrigin::Replacement(r)) => Some(r),
                            _ => None,
                        }
                    });
                    if dead_views.iter().any(|&vn| {
                        matches!(
                            mat.node_origins.get(vn.0 as usize),
                            None | Some(VirtNodeOrigin::Replacement(_) | VirtNodeOrigin::LockedTile)
                        )
                    }) {
                        return false;
                    }
                    let policy = prod_rep_idx
                        .map_or(InternalOperandPolicy::Forbid, InternalOperandPolicy::AllowRep);
                    let mut used_internals: HashSet<ValueId> = HashSet::new();
                    let mut lifted_deps: Vec<Replacement> = Vec::with_capacity(deps.len());
                    for dep in deps {
                        let Some((cre, _, used)) = lift_replacement_to_base(
                            graph,
                            base_index,
                            &current_committed,
                            &mat,
                            dep,
                            policy,
                            &empty_binds,
                        ) else {
                            return false;
                        };
                        used_internals.extend(used);
                        lifted_deps.push(cre.rep);
                    }
                    let Some((lifted_prod, _, _)) = lift_replacement_to_base(
                        graph,
                        base_index,
                        &current_committed,
                        &mat,
                        prod,
                        InternalOperandPolicy::Forbid,
                        &used_internals,
                    ) else {
                        return false;
                    };
                    if !used_internals.iter().all(|iv| {
                        lifted_prod.rep.results.iter().any(|s| s.value == Some(*iv))
                    }) {
                        return false;
                    }
                    if !memo_admit(&lifted_prod.rep) || !lifted_deps.iter().all(&memo_admit) {
                        return false;
                    }
                    pending_group_meta
                        .borrow_mut()
                        .insert(rep_state_key(prod), (prod_rep_idx, used_internals));
                    true
                };
            let on_group_committed_virt = |deps: &[Replacement], prod: &Replacement| {
                if let Some((Some(pri), used_internals)) =
                    pending_group_meta.borrow_mut().remove(&rep_state_key(prod))
                {
                    let mut dmap = dep_internal_for_anchor.borrow_mut();
                    for dep in deps {
                        dmap.insert(dep.anchor, pri);
                    }
                    if !used_internals.is_empty() {
                        prod_binds_for_anchor
                            .borrow_mut()
                            .insert(prod.anchor, used_internals);
                    }
                }
            };

            let quote_virt = |virt_rep: &Replacement| -> Option<LaunchTiming> {
                if let [vn] = virt_rep.replaced_nodes.as_slice()
                    && let Some(&VirtNodeOrigin::Replacement(rep_idx)) =
                        mat.node_origins.get(vn.0 as usize)
                {
                    let prev = &current_committed[rep_idx].rep;
                    if virt_rep.composite_name == prev.composite_name
                        && virt_rep.attrs == prev.attrs
                    {
                        return memo_admit_outcome(prev).planned_timing();
                    }
                }
                let policy = dep_internal_for_anchor
                    .borrow()
                    .get(&virt_rep.anchor)
                    .copied()
                    .map_or(InternalOperandPolicy::AllowAny, InternalOperandPolicy::AllowRep);
                let binds = prod_binds_for_anchor.borrow();
                let bind_set = binds.get(&virt_rep.anchor).unwrap_or(&empty_binds);
                let (cre, _, _) = lift_replacement_to_base(
                    graph,
                    base_index,
                    &current_committed,
                    &mat,
                    virt_rep,
                    policy,
                    bind_set,
                )?;
                memo_admit_outcome(&cre.rep).planned_timing()
            };

            let quote_virt_baseline = |virt_rep: &Replacement| -> Option<LaunchTiming> {
                if let [vn] = virt_rep.replaced_nodes.as_slice()
                    && let Some(&VirtNodeOrigin::Replacement(rep_idx)) =
                        mat.node_origins.get(vn.0 as usize)
                {
                    let prev = &current_committed[rep_idx].rep;
                    if virt_rep.composite_name == prev.composite_name
                        && virt_rep.attrs == prev.attrs
                    {
                        return memo_admit_outcome(prev)
                            .planned_timing()
                            .or_else(|| memo_quote_baseline(prev));
                    }
                }
                memo_quote_baseline(virt_rep)
            };

            let (round_virt, _) = run_single_round(
                &mat.graph,
                &virt_index,
                target,
                options,
                oracle,
                false,
                &virt_locked,
                ContractedDag::new(&mat.graph),
                &admit_single_virt,
                &admit_split_single_virt,
                &admit_group_virt,
                &on_group_committed_virt,
                &admit_transpose_virt,
                &quote_virt,
                &quote_virt_baseline,
            );
            if round_virt.is_empty() {
                break;
            }

            let dep_map = dep_internal_for_anchor.into_inner();
            let prod_binds = prod_binds_for_anchor.into_inner();
            let mut absorbed_all: HashSet<usize> = HashSet::new();
            let mut lifted_round: Vec<CommittedRep> = Vec::with_capacity(round_virt.len());
            let mut lift_failed = false;
            for virt_cre in round_virt {
                let policy = dep_map
                    .get(&virt_cre.rep.anchor)
                    .copied()
                    .map_or(InternalOperandPolicy::Forbid, InternalOperandPolicy::AllowRep);
                let binds = prod_binds
                    .get(&virt_cre.rep.anchor)
                    .unwrap_or(&empty_binds);
                let Some((mut base_cre, absorbed, _)) = lift_replacement_to_base(
                    graph,
                    base_index,
                    &current_committed,
                    &mat,
                    &virt_cre.rep,
                    policy,
                    binds,
                ) else {
                    lift_failed = true;
                    break;
                };
                for &dv in &virt_cre.dead_views {
                    match mat.node_origins.get(dv.0 as usize).copied() {
                        Some(VirtNodeOrigin::Original(orig_nid)) => {
                            base_cre.dead_views.push(orig_nid);
                        }
                        Some(VirtNodeOrigin::VirtualAdapter) => {}
                        _ => {
                            lift_failed = true;
                            break;
                        }
                    }
                }
                if lift_failed {
                    break;
                }
                base_cre.dead_views.sort_by_key(|nid| {
                    base_index.topo_pos.get(nid).copied().unwrap_or(usize::MAX)
                });
                base_cre.dead_views.dedup();
                absorbed_all.extend(absorbed);
                lifted_round.push(base_cre);
            }
            if lift_failed || lifted_round.is_empty() {
                break;
            }

            let mut candidate_next: Vec<CommittedRep> =
                Vec::with_capacity(current_committed.len() + lifted_round.len());
            for (i, cre) in current_committed.iter().enumerate() {
                if !absorbed_all.contains(&i) {
                    candidate_next.push(cre.clone());
                }
            }
            candidate_next.extend(lifted_round);

            if !seen_states.insert(plan_state_key(&candidate_next)) {
                break;
            }
            let Some(next_dag) = verify_composed_plan_with_extras(
                graph,
                base_index,
                &candidate_next,
                locked_tile_reps,
            ) else {
                break;
            };
            current_committed = candidate_next;
            current_base_dag = next_dag;
        }
    }
    Some(current_committed)
}

/// Unified Stage 5 + Stage 6 entry point competing ALL template proposals (including structural
/// attention/norm recognition) against caller-supplied [`partition_milp::RegionKind::TileLoop`]
/// candidates inside ONE [`partition_milp::select_unified_fusion_regions_with_cuts`] +
/// `ContractedDag::try_commit_batch` loop before committing either, keeping winning `TileLoop`
/// regions contracted and protected across all subsequent `materialize_graph` rounds.
pub fn rewrite_graph_with_tile_loops<F, R>(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    extra_candidates: &[partition_milp::FusedRegionCandidate],
    admit: F,
) -> UnifiedRewritePlan
where
    F: Fn(&Replacement) -> R,
    R: Into<AdmitOutcome>,
{
    let admit_ref = &admit;
    rewrite_graph_with_tile_loops_priced(
        graph,
        target,
        options,
        oracle,
        extra_candidates,
        admit_ref,
        |rep| admit_ref(rep).into().planned_timing(),
    )
}

/// Variant of [`rewrite_graph_with_tile_loops`] separating candidate admission (`admit`) from
/// best-effort baseline pricing (`quote_baseline`) so quoting existing composites/dots never
/// poisons admission errors and Stage 5 plain products still receive standalone runtime quotes.
#[allow(clippy::too_many_arguments)]
pub fn rewrite_graph_with_tile_loops_priced<F, R, B>(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    extra_candidates: &[partition_milp::FusedRegionCandidate],
    admit: F,
    quote_baseline: B,
) -> UnifiedRewritePlan
where
    F: Fn(&Replacement) -> R,
    R: Into<AdmitOutcome>,
    B: Fn(&Replacement) -> Option<LaunchTiming>,
{
    let base_index = GraphIndex::build(graph);
    let admit_cache: RefCell<HashMap<RepStateKey, AdmitOutcome>> = RefCell::new(HashMap::new());
    let memo_admit_outcome = |rep: &Replacement| -> AdmitOutcome {
        let key = rep_state_key(rep);
        if let Some(&cached) = admit_cache.borrow().get(&key) {
            return cached;
        }
        let outcome = admit(rep).into();
        admit_cache.borrow_mut().insert(key, outcome);
        outcome
    };
    let baseline_cache: RefCell<HashMap<RepStateKey, Option<LaunchTiming>>> =
        RefCell::new(HashMap::new());
    let memo_quote_baseline = |rep: &Replacement| -> Option<LaunchTiming> {
        let key = rep_state_key(rep);
        if let Some(&cached) = baseline_cache.borrow().get(&key) {
            return cached;
        }
        if let Some(&admitted) = admit_cache.borrow().get(&key)
            && let Some(timing) = admitted.planned_timing()
        {
            baseline_cache.borrow_mut().insert(key, Some(timing));
            return Some(timing);
        }
        let timing = quote_baseline(rep);
        baseline_cache.borrow_mut().insert(key, timing);
        timing
    };
    let empty_claimed: HashSet<NodeId> = HashSet::new();
    let mut current_committed = compose_templates_to_fixed_point(
        graph,
        &base_index,
        target,
        options,
        oracle,
        Vec::new(),
        &empty_claimed,
        &[],
        &memo_admit_outcome,
        &memo_quote_baseline,
    )
    .unwrap_or_default();

    let quote_phase2 = |rep: &Replacement| memo_admit_outcome(rep).planned_timing();
    let (selected_tile_loops, selected_tile_reps, dropped_any) = compete_composed_with_tile_loops(
        graph,
        &base_index,
        target,
        options,
        oracle,
        &mut current_committed,
        extra_candidates,
        &quote_phase2,
        &memo_quote_baseline,
    );
    if !selected_tile_loops.is_empty() && dropped_any {
        let locked_nodes: HashSet<NodeId> = selected_tile_reps
            .iter()
            .flat_map(|r| r.replaced_nodes.iter().copied())
            .collect();
        if let Some(recovered) = compose_templates_to_fixed_point(
            graph,
            &base_index,
            target,
            options,
            oracle,
            current_committed.clone(),
            &locked_nodes,
            &selected_tile_reps,
            &memo_admit_outcome,
            &memo_quote_baseline,
        ) && verify_composed_plan_with_extras(graph, &base_index, &recovered, &selected_tile_reps)
            .is_some()
        {
            current_committed = recovered;
        }
    }

    let mut replacements: Vec<Replacement> =
        current_committed.into_iter().map(|c| c.rep).collect();
    // Populate model & hardware FLOPs from replaced `Op::Dot` nodes when not explicitly stated
    // by a recognizer (e.g. causal/sliding-window attention computes visible-pair FLOPs).
    for rep in &mut replacements {
        if rep.model_flops == 0.0 && rep.hardware_flops == 0.0 {
            let flops = graph.replaced_dot_flops(&rep.replaced_nodes);
            rep.model_flops = flops;
            rep.hardware_flops = flops;
        }
    }

    // Sort replacements deterministically by anchor node order in the original graph.
    replacements.sort_by_key(|r| r.anchor);
    UnifiedRewritePlan { plan: RewritePlan { replacements }, selected_tile_loops }
}

/// Runs [`rewrite_graph_with_admission`] across multiple independent computations in parallel
/// using scoped OS worker threads, returning plans in exact input order.
pub fn rewrite_graphs_parallel<F, R>(
    graphs: &[Graph],
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: F,
) -> Vec<RewritePlan>
where
    F: Fn(usize, &Replacement) -> R + Sync,
    R: Into<AdmitOutcome>,
{
    if graphs.len() <= 1 {
        return graphs
            .iter()
            .enumerate()
            .map(|(idx, g)| rewrite_graph_with_admission(g, target, options, |rep| admit(idx, rep)))
            .collect();
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(graphs.len());
    // Longest-processing-time-first ordering keeps large computations from starting last as tail stragglers.
    let mut order: Vec<usize> = (0..graphs.len()).collect();
    order.sort_by(|&a, &b| graphs[b].nodes.len().cmp(&graphs[a].nodes.len()));
    let next = AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<RewritePlan>>> =
        (0..graphs.len()).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let order = &order;
            let next = &next;
            let results = &results;
            let admit = &admit;
            scope.spawn(move || loop {
                let pos = next.fetch_add(1, Ordering::Relaxed);
                let Some(&idx) = order.get(pos) else {
                    break;
                };
                let plan = rewrite_graph_with_admission(&graphs[idx], target, options, |rep| {
                    admit(idx, rep)
                });
                *results[idx].lock().expect("parallel rewrite result lock") = Some(plan);
            });
        }
    });
    results
        .into_iter()
        .map(|slot| slot.into_inner().expect("parallel rewrite slot").expect("rewrite computed"))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum DagVertex {
    Single(NodeId),
    Super(usize),
}

struct ApprovedContraction {
    min_rep_ord: usize,
    max_prod_ord: Option<usize>,
    forward_in_span: HashSet<DagVertex>,
}

/// `O(|touched|)` rollback journal for speculative multi-replacement group admission in
/// `admit_group`, replacing full `ContractedDag::clone()` (`O(|V| + |E|)` per candidate).
struct DagUndo {
    saved_super_len: usize,
    operand_user_pushes: Vec<ValueId>,
    erased_set: Vec<ValueId>,
    node_to_rep_set: Vec<NodeId>,
    single_ord_saved: Vec<(NodeId, usize)>,
    super_ord_saved: Vec<(usize, usize)>,
    by_ord_saved: Vec<(usize, Option<DagVertex>)>,
}

impl DagUndo {
    fn new(dag: &ContractedDag) -> Self {
        Self {
            saved_super_len: dag.super_ord.len(),
            operand_user_pushes: Vec::new(),
            erased_set: Vec::new(),
            node_to_rep_set: Vec::new(),
            single_ord_saved: Vec::new(),
            super_ord_saved: Vec::new(),
            by_ord_saved: Vec::new(),
        }
    }
}

/// Minimal conflict reason reported by [`ContractedDag::try_commit_batch_detailed`] so
/// `run_single_round` emits a 1-var, 2-var, or signed cut instead of forbidding the whole batch.
enum BatchConflict {
    Single(usize),
    Pair(usize, usize),
    ErasedUsedByUncovered { batch_idx: usize, uncovered_user: NodeId },
    WholeBatch,
}

/// Maintains an exact strict topological order (`ord[u] < ord[v]` for every live edge `u -> v`)
/// across all unreplaced singleton nodes and contracted replacement supernodes.
///
/// Every local/chain replacement whose operand producers all precede `min_rep_ord` checks and
/// commits in `O(|replaced_nodes| + |operands|)` with zero graph traversal; overlapping multi-branch
/// contractions bound BFS and topological repair strictly to `[min_rep_ord, max_prod_ord]`.
#[derive(Clone)]
#[cfg_attr(test, derive(PartialEq, Eq, Debug))]
struct ContractedDag {
    node_to_rep: Vec<Option<usize>>,
    single_ord: Vec<usize>,
    super_ord: Vec<usize>,
    super_results: Vec<Vec<ValueId>>,
    /// Reverse map from each actual bound operand `ValueId` to the committed supernodes reading it
    /// (captures edges where a supernode bypassed a cast/view and bound an ancestor value directly).
    super_operand_users: HashMap<ValueId, Vec<usize>>,
    /// Values produced by already-erased internal nodes of committed supernodes (must never be
    /// bound as an operand or result of any later replacement).
    erased_values: Vec<bool>,
    by_ord: Vec<Option<DagVertex>>,
}

impl ContractedDag {
    /// Initializes directly from `Graph`'s sequential definition-before-use order (`ir.rs:329-351`).
    fn new(graph: &Graph) -> Self {
        let n = graph.nodes.len();
        let single_ord: Vec<usize> = (0..n).collect();
        let by_ord: Vec<Option<DagVertex>> =
            (0..n).map(|i| Some(DagVertex::Single(NodeId(i as u32)))).collect();
        Self {
            node_to_rep: vec![None; n],
            single_ord,
            super_ord: Vec::new(),
            super_results: Vec::new(),
            super_operand_users: HashMap::new(),
            erased_values: vec![false; graph.values.len()],
            by_ord,
        }
    }

    #[inline]
    fn vertex_of(&self, nid: NodeId) -> DagVertex {
        match self.node_to_rep[nid.0 as usize] {
            Some(r) => DagVertex::Super(r),
            None => DagVertex::Single(nid),
        }
    }

    #[inline]
    fn vertex_ord(&self, v: DagVertex) -> usize {
        match v {
            DagVertex::Single(nid) => self.single_ord[nid.0 as usize],
            DagVertex::Super(r) => self.super_ord[r],
        }
    }

    #[inline]
    fn set_vertex_ord(&mut self, v: DagVertex, ord: usize, undo: Option<&mut DagUndo>) {
        if let Some(u) = undo {
            match v {
                DagVertex::Single(nid) => {
                    u.single_ord_saved.push((nid, self.single_ord[nid.0 as usize]));
                }
                DagVertex::Super(r) if r < u.saved_super_len => {
                    u.super_ord_saved.push((r, self.super_ord[r]));
                }
                DagVertex::Super(_) => {}
            }
            u.by_ord_saved.push((ord, self.by_ord[ord]));
        }
        match v {
            DagVertex::Single(nid) => self.single_ord[nid.0 as usize] = ord,
            DagVertex::Super(r) => self.super_ord[r] = ord,
        }
        self.by_ord[ord] = Some(v);
    }

    #[inline]
    fn clear_by_ord(&mut self, ord: usize, undo: Option<&mut DagUndo>) {
        if let Some(u) = undo {
            u.by_ord_saved.push((ord, self.by_ord[ord]));
        }
        self.by_ord[ord] = None;
    }

    fn rollback(&mut self, undo: DagUndo) {
        self.super_ord.truncate(undo.saved_super_len);
        self.super_results.truncate(undo.saved_super_len);
        for v in undo.operand_user_pushes.into_iter().rev() {
            if let Some(users) = self.super_operand_users.get_mut(&v) {
                users.pop();
                if users.is_empty() {
                    self.super_operand_users.remove(&v);
                }
            }
        }
        for v in undo.erased_set {
            self.erased_values[v.0 as usize] = false;
        }
        for nid in undo.node_to_rep_set {
            self.node_to_rep[nid.0 as usize] = None;
        }
        for (nid, ord) in undo.single_ord_saved.into_iter().rev() {
            self.single_ord[nid.0 as usize] = ord;
        }
        for (r, ord) in undo.super_ord_saved.into_iter().rev() {
            self.super_ord[r] = ord;
        }
        for (pos, entry) in undo.by_ord_saved.into_iter().rev() {
            self.by_ord[pos] = entry;
        }
    }

    fn slot_matches_graph(graph: &Graph, slot: &crate::ir::SlotShape) -> bool {
        let Some(v) = slot.value else {
            return true;
        };
        let Some(sh) = graph.values.get(v.0 as usize) else {
            return false;
        };
        let slot_elems = slot
            .composite_dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d));
        sh.dtype == slot.dtype && slot_elems.is_some() && slot_elems == sh.num_elements()
    }

    fn checked_bound_results(
        &self,
        graph: &Graph,
        index: &GraphIndex,
        rep: &Replacement,
        owns_node: impl Fn(NodeId) -> bool,
    ) -> Option<HashSet<ValueId>> {
        let mut bound = HashSet::with_capacity(rep.results.len());
        for slot in &rep.results {
            if !Self::slot_matches_graph(graph, slot) {
                return None;
            }
            if let Some(v) = slot.value {
                if self.erased_values.get(v.0 as usize).copied().unwrap_or(true) {
                    return None;
                }
                let (prod_id, _) = index.producer_of(v)?;
                if !owns_node(prod_id) {
                    return None;
                }
                bound.insert(v);
            }
        }
        Some(bound)
    }

    fn try_commit_batch(
        &self,
        graph: &Graph,
        index: &GraphIndex,
        batch: &[&Replacement],
    ) -> Option<Self> {
        self.try_commit_batch_detailed(graph, index, batch).ok()
    }

    /// Validates and commits an entire batch of replacements simultaneously over their final bound
    /// operand/result edges via one deterministic whole-graph Kahn topological sort (`O(V + E)`),
    /// returning the minimal [`BatchConflict`] reason on rejection so callers add minimal cuts.
    fn try_commit_batch_detailed(
        &self,
        graph: &Graph,
        index: &GraphIndex,
        batch: &[&Replacement],
    ) -> Result<Self, BatchConflict> {
        if batch.is_empty() {
            return Ok(self.clone());
        }
        let n = graph.nodes.len();
        let base_supers = self.super_ord.len();
        let total_supers = base_supers + batch.len();
        let mut new_node_to_rep = self.node_to_rep.clone();
        let mut bound_results: Vec<HashSet<ValueId>> = Vec::with_capacity(batch.len());

        for (i, rep) in batch.iter().enumerate() {
            if rep.replaced_nodes.is_empty() {
                return Err(BatchConflict::Single(i));
            }
            let super_id = base_supers + i;
            for &nid in &rep.replaced_nodes {
                let idx = nid.0 as usize;
                if idx >= n {
                    return Err(BatchConflict::Single(i));
                }
                if let Some(prev) = new_node_to_rep[idx] {
                    return if prev >= base_supers && prev != super_id {
                        Err(BatchConflict::Pair(prev - base_supers, i))
                    } else {
                        Err(BatchConflict::Single(i))
                    };
                }
                new_node_to_rep[idx] = Some(super_id);
            }
            let Some(bound) = self.checked_bound_results(
                graph,
                index,
                rep,
                |pid| new_node_to_rep[pid.0 as usize] == Some(super_id),
            ) else {
                return Err(BatchConflict::Single(i));
            };
            bound_results.push(bound);
        }

        let mut new_erased = self.erased_values.clone();
        let mut erased_by_batch: Vec<Option<usize>> = vec![None; graph.values.len()];
        for (i, rep) in batch.iter().enumerate() {
            for &nid in &rep.replaced_nodes {
                for &r in &graph.node(nid).results {
                    if bound_results[i].contains(&r) {
                        continue;
                    }
                    if index.is_graph_output(r)
                        || self.super_operand_users.get(&r).is_some_and(|us| !us.is_empty())
                    {
                        return Err(BatchConflict::Single(i));
                    }
                    if let Some(&u) = index
                        .users_of(r)
                        .iter()
                        .find(|&&u| new_node_to_rep[u.0 as usize].is_none())
                    {
                        return Err(BatchConflict::ErasedUsedByUncovered {
                            batch_idx: i,
                            uncovered_user: u,
                        });
                    }
                    new_erased[r.0 as usize] = true;
                    erased_by_batch[r.0 as usize] = Some(i);
                }
            }
        }

        let mut new_super_operand_users = self.super_operand_users.clone();
        let mut new_super_results = self.super_results.clone();
        for (i, rep) in batch.iter().enumerate() {
            let super_id = base_supers + i;
            for &v in &bound_results[i] {
                if new_erased.get(v.0 as usize).copied().unwrap_or(true) {
                    return if let Some(eraser) = erased_by_batch.get(v.0 as usize).copied().flatten() {
                        Err(BatchConflict::Pair(eraser, i))
                    } else {
                        Err(BatchConflict::Single(i))
                    };
                }
            }
            for slot in &rep.operands {
                let Some(v) = slot.value else {
                    return Err(BatchConflict::Single(i));
                };
                if new_erased.get(v.0 as usize).copied().unwrap_or(true) {
                    return if let Some(eraser) = erased_by_batch.get(v.0 as usize).copied().flatten() {
                        Err(BatchConflict::Pair(eraser, i))
                    } else {
                        Err(BatchConflict::Single(i))
                    };
                }
                if !Self::slot_matches_graph(graph, slot) {
                    return Err(BatchConflict::Single(i));
                }
                if let Some((prod_id, _)) = index.producer_of(v)
                    && new_node_to_rep[prod_id.0 as usize] == Some(super_id)
                {
                    return Err(BatchConflict::Single(i));
                }
                let users = new_super_operand_users.entry(v).or_default();
                if users.last() != Some(&super_id) {
                    users.push(super_id);
                }
            }
            new_super_results.push(rep.results.iter().filter_map(|s| s.value).collect());
        }

        let mut single_to_vid = vec![usize::MAX; n];
        let mut vid_to_vertex: Vec<DagVertex> = (0..total_supers).map(DagVertex::Super).collect();
        for (u, slot) in new_node_to_rep.iter().enumerate() {
            if slot.is_none() {
                single_to_vid[u] = vid_to_vertex.len();
                vid_to_vertex.push(DagVertex::Single(NodeId(u as u32)));
            }
        }
        let total_verts = vid_to_vertex.len();
        let prod_vid = |v: ValueId| -> Option<usize> {
            index.producer_of(v).map(|(pid, _)| match new_node_to_rep[pid.0 as usize] {
                Some(r) => r,
                None => single_to_vid[pid.0 as usize],
            })
        };

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); total_verts];
        for (&v, users) in &new_super_operand_users {
            if let Some(src) = prod_vid(v) {
                for &r in users {
                    if src == r {
                        return if r >= base_supers {
                            Err(BatchConflict::Single(r - base_supers))
                        } else {
                            Err(BatchConflict::WholeBatch)
                        };
                    }
                    adj[src].push(r);
                }
            }
        }
        for (u, &dst) in single_to_vid.iter().enumerate() {
            if dst == usize::MAX {
                continue;
            }
            for &v in &graph.node(NodeId(u as u32)).operands {
                if let Some(src) = prod_vid(v) {
                    if src == dst {
                        return Err(BatchConflict::WholeBatch);
                    }
                    adj[src].push(dst);
                }
            }
        }

        let mut indeg: Vec<u32> = vec![0; total_verts];
        for nbrs in &mut adj {
            if nbrs.len() > 1 {
                nbrs.sort_unstable();
                nbrs.dedup();
            }
            for &dst in nbrs.iter() {
                indeg[dst] += 1;
            }
        }
        let mut queue: VecDeque<usize> = indeg
            .iter()
            .enumerate()
            .filter_map(|(vid, &d)| (d == 0).then_some(vid))
            .collect();
        let mut by_ord = vec![None; n];
        let mut single_ord = vec![0usize; n];
        let mut super_ord = vec![0usize; total_supers];
        let mut ord = 0usize;
        while let Some(vid) = queue.pop_front() {
            let v = vid_to_vertex[vid];
            by_ord[ord] = Some(v);
            match v {
                DagVertex::Single(nid) => single_ord[nid.0 as usize] = ord,
                DagVertex::Super(r) => super_ord[r] = ord,
            }
            ord += 1;
            for &nxt in &adj[vid] {
                indeg[nxt] -= 1;
                if indeg[nxt] == 0 {
                    queue.push_back(nxt);
                }
            }
        }
        if ord != total_verts {
            return Err(BatchConflict::WholeBatch);
        }

        Ok(Self {
            node_to_rep: new_node_to_rep,
            single_ord,
            super_ord,
            super_results: new_super_results,
            super_operand_users: new_super_operand_users,
            erased_values: new_erased,
            by_ord,
        })
    }

    /// Universal graph-validity invariant enforced on EVERY replacement before its nodes are claimed:
    /// 1. Every bound operand/result slot matches its original graph value's dtype & element count,
    ///    and no operand is defined inside `rep.replaced_nodes`.
    /// 2. Every value produced by `rep.replaced_nodes` that is NOT bound as a replacement result
    ///    has zero users outside `rep.replaced_nodes` and is not a graph output.
    /// 3. No replacement operand's producer is reachable from `rep`'s results in the contracted
    ///    DAG (checked in `O(|replaced_nodes| + |operands|)` whenever `max_prod_ord < min_rep_ord`,
    ///    and pruned strictly to `ord <= max_prod_ord` otherwise).
    fn check_replacement(
        &self,
        graph: &Graph,
        index: &GraphIndex,
        rep: &Replacement,
    ) -> Option<ApprovedContraction> {
        if rep.replaced_nodes.is_empty() {
            return None;
        }
        let n = graph.nodes.len();
        let mut replaced_set: HashSet<NodeId> = HashSet::with_capacity(rep.replaced_nodes.len());
        let mut min_rep_ord = usize::MAX;
        for &nid in &rep.replaced_nodes {
            let idx = nid.0 as usize;
            if idx >= n || self.node_to_rep[idx].is_some() || !replaced_set.insert(nid) {
                return None;
            }
            min_rep_ord = min_rep_ord.min(self.single_ord[idx]);
        }

        let bound_results =
            self.checked_bound_results(graph, index, rep, |pid| replaced_set.contains(&pid))?;

        let mut prod_vertices: HashSet<DagVertex> = HashSet::with_capacity(rep.operands.len());
        let mut max_prod_ord: Option<usize> = None;
        for slot in &rep.operands {
            let v = slot.value?;
            if self.erased_values.get(v.0 as usize).copied().unwrap_or(true) {
                return None;
            }
            if !Self::slot_matches_graph(graph, slot) {
                return None;
            }
            if let Some((prod_id, _)) = index.producer_of(v) {
                if replaced_set.contains(&prod_id) {
                    return None;
                }
                let pv = self.vertex_of(prod_id);
                let ord = self.vertex_ord(pv);
                max_prod_ord = Some(max_prod_ord.map_or(ord, |m| m.max(ord)));
                prod_vertices.insert(pv);
            }
        }

        // Check no non-result value of any erased node escapes to any surviving original user,
        // graph output, or previously committed supernode that rebound an ancestor operand.
        for &nid in &rep.replaced_nodes {
            for &r in &graph.node(nid).results {
                if bound_results.contains(&r) {
                    continue;
                }
                if index.is_graph_output(r)
                    || self.super_operand_users.get(&r).is_some_and(|us| !us.is_empty())
                    || index.users_of(r).iter().any(|&u| {
                        !replaced_set.contains(&u) && self.node_to_rep[u.0 as usize].is_none()
                    })
                {
                    return None;
                }
            }
        }

        // Fast path: every operand producer already strictly precedes `min_rep_ord`. Because `ord`
        // strictly increases along every edge of the contracted DAG, no path can go backwards.
        let Some(max_p) = max_prod_ord else {
            return Some(ApprovedContraction {
                min_rep_ord,
                max_prod_ord: None,
                forward_in_span: HashSet::new(),
            });
        };
        if max_p < min_rep_ord {
            return Some(ApprovedContraction {
                min_rep_ord,
                max_prod_ord: Some(max_p),
                forward_in_span: HashSet::new(),
            });
        }

        // Bounded contracted-DAG reachability strictly within `ord <= max_p` over both remaining
        // singleton users and actual bound operands of committed supernodes.
        let mut forward_in_span: HashSet<DagVertex> = HashSet::new();
        let mut queue: VecDeque<DagVertex> = VecDeque::new();
        let push_live_users =
            |res: ValueId, queue: &mut VecDeque<DagVertex>, seen: &mut HashSet<DagVertex>| -> bool {
                for &u in index.users_of(res) {
                    if replaced_set.contains(&u) || self.node_to_rep[u.0 as usize].is_some() {
                        continue;
                    }
                    let dst = DagVertex::Single(u);
                    if self.vertex_ord(dst) > max_p {
                        continue;
                    }
                    if prod_vertices.contains(&dst) {
                        return false;
                    }
                    if seen.insert(dst) {
                        queue.push_back(dst);
                    }
                }
                if let Some(super_users) = self.super_operand_users.get(&res) {
                    for &r in super_users {
                        let dst = DagVertex::Super(r);
                        if self.vertex_ord(dst) > max_p {
                            continue;
                        }
                        if prod_vertices.contains(&dst) {
                            return false;
                        }
                        if seen.insert(dst) {
                            queue.push_back(dst);
                        }
                    }
                }
                true
            };

        for &res in &bound_results {
            if !push_live_users(res, &mut queue, &mut forward_in_span) {
                return None;
            }
        }
        while let Some(cur) = queue.pop_front() {
            let results: &[ValueId] = match cur {
                DagVertex::Single(nid) => &graph.node(nid).results,
                DagVertex::Super(r) => &self.super_results[r],
            };
            for &res in results {
                if !push_live_users(res, &mut queue, &mut forward_in_span) {
                    return None;
                }
            }
        }

        Some(ApprovedContraction {
            min_rep_ord,
            max_prod_ord: Some(max_p),
            forward_in_span,
        })
    }

    fn commit_replacement(&mut self, graph: &Graph, rep: &Replacement, check: ApprovedContraction) {
        self.commit_replacement_impl(graph, rep, check, None);
    }

    fn commit_replacement_impl(
        &mut self,
        graph: &Graph,
        rep: &Replacement,
        check: ApprovedContraction,
        mut undo: Option<&mut DagUndo>,
    ) {
        let rep_idx = self.super_ord.len();
        let results: Vec<ValueId> = rep.results.iter().filter_map(|s| s.value).collect();
        let bound_results: HashSet<ValueId> = results.iter().copied().collect();
        for slot in &rep.operands {
            if let Some(v) = slot.value {
                let users = self.super_operand_users.entry(v).or_default();
                if users.last() != Some(&rep_idx) {
                    users.push(rep_idx);
                    if let Some(u) = undo.as_deref_mut() {
                        u.operand_user_pushes.push(v);
                    }
                }
            }
        }
        for &nid in &rep.replaced_nodes {
            for &r in &graph.node(nid).results {
                if !bound_results.contains(&r) && !self.erased_values[r.0 as usize] {
                    self.erased_values[r.0 as usize] = true;
                    if let Some(u) = undo.as_deref_mut() {
                        u.erased_set.push(r);
                    }
                }
            }
        }
        self.super_results.push(results);
        self.super_ord.push(check.min_rep_ord);

        let super_v = DagVertex::Super(rep_idx);
        let fast_path = check.max_prod_ord.is_none_or(|max_p| max_p < check.min_rep_ord);
        if fast_path {
            for &nid in &rep.replaced_nodes {
                let idx = nid.0 as usize;
                let old_ord = self.single_ord[idx];
                self.clear_by_ord(old_ord, undo.as_deref_mut());
                self.node_to_rep[idx] = Some(rep_idx);
                if let Some(u) = undo.as_deref_mut() {
                    u.node_to_rep_set.push(nid);
                }
            }
            self.set_vertex_ord(super_v, check.min_rep_ord, undo);
            return;
        }

        let max_p = check.max_prod_ord.unwrap();
        let rep_set: HashSet<NodeId> = rep.replaced_nodes.iter().copied().collect();
        let mut slots: Vec<usize> = Vec::new();
        let mut before: Vec<DagVertex> = Vec::new();
        let mut after: Vec<DagVertex> = Vec::new();
        for (off, entry) in self.by_ord[check.min_rep_ord..=max_p].iter().enumerate() {
            let Some(v) = *entry else {
                continue;
            };
            let pos = check.min_rep_ord + off;
            slots.push(pos);
            match v {
                DagVertex::Single(nid) if rep_set.contains(&nid) => {}
                _ if check.forward_in_span.contains(&v) => after.push(v),
                _ => before.push(v),
            }
        }
        // Also free any `replaced_nodes` sitting above `max_p`.
        for &nid in &rep.replaced_nodes {
            let idx = nid.0 as usize;
            let old_ord = self.single_ord[idx];
            if old_ord > max_p {
                self.clear_by_ord(old_ord, undo.as_deref_mut());
            }
            self.node_to_rep[idx] = Some(rep_idx);
            if let Some(u) = undo.as_deref_mut() {
                u.node_to_rep_set.push(nid);
            }
        }
        // Reassign `before`, then `super_v`, then `after` into the exact ascending `slots` in
        // `[min_rep_ord, max_p]`, clearing any leftover freed slots.
        let mut cursor = 0usize;
        for v in before {
            self.set_vertex_ord(v, slots[cursor], undo.as_deref_mut());
            cursor += 1;
        }
        self.set_vertex_ord(super_v, slots[cursor], undo.as_deref_mut());
        cursor += 1;
        for v in after {
            self.set_vertex_ord(v, slots[cursor], undo.as_deref_mut());
            cursor += 1;
        }
        for &pos in &slots[cursor..] {
            self.clear_by_ord(pos, undo.as_deref_mut());
        }
    }

    /// Atomically commits a weight-transpose unwrap across already-committed replacements
    /// (`existing_rebinds`: `(anchor_nid, old_t_val, new_w_val)`) and newly created replacements
    /// (`new_reps`), verifying every erased transpose value has zero remaining live users and
    /// rolling back via [`DagUndo`] if any check fails.
    fn commit_transpose_group(
        &mut self,
        graph: &Graph,
        index: &GraphIndex,
        erased_transposes: &[(NodeId, ValueId, ValueId)],
        existing_rebinds: &[(NodeId, ValueId, ValueId)],
        new_reps: &[Replacement],
    ) -> bool {
        let n = graph.nodes.len();
        for &(tid, t_val, w_val) in erased_transposes {
            let tid_idx = tid.0 as usize;
            if tid_idx >= n
                || self.node_to_rep[tid_idx].is_some()
                || self.erased_values.get(t_val.0 as usize).copied().unwrap_or(true)
                || self.erased_values.get(w_val.0 as usize).copied().unwrap_or(true)
                || erased_transposes.iter().any(|&(_, et, _)| et == w_val)
                || index.is_graph_output(t_val)
            {
                return false;
            }
        }
        let mut resolved_rebinds: Vec<(usize, ValueId, ValueId)> =
            Vec::with_capacity(existing_rebinds.len());
        for &(anchor, old_t, new_w) in existing_rebinds {
            let Some(super_id) = self.node_to_rep.get(anchor.0 as usize).copied().flatten() else {
                return false;
            };
            if self.erased_values.get(new_w.0 as usize).copied().unwrap_or(true) {
                return false;
            }
            if !self
                .super_operand_users
                .get(&old_t)
                .is_some_and(|us| us.contains(&super_id))
            {
                return false;
            }
            // Shortcut `W -> t -> Super(super_id)` preserves strict topological order iff `W`'s
            // producer strictly precedes `Super(super_id)`.
            if let Some((prod_id, _)) = index.producer_of(new_w) {
                let pv = self.vertex_of(prod_id);
                if pv == DagVertex::Super(super_id)
                    || self.vertex_ord(pv) >= self.super_ord[super_id]
                {
                    return false;
                }
            }
            resolved_rebinds.push((super_id, old_t, new_w));
        }

        let mut undo = DagUndo::new(self);
        for rep in new_reps {
            let Some(check) = self.check_replacement(graph, index, rep) else {
                self.rollback(undo);
                return false;
            };
            self.commit_replacement_impl(graph, rep, check, Some(&mut undo));
        }

        // Verify every erased transpose value has zero remaining live singleton or supernode users
        // once `resolved_rebinds` disconnect the rebound supernodes from `t_val`.
        for &(_, t_val, _) in erased_transposes {
            if index
                .users_of(t_val)
                .iter()
                .any(|&u| self.node_to_rep[u.0 as usize].is_none())
            {
                self.rollback(undo);
                return false;
            }
            if let Some(super_users) = self.super_operand_users.get(&t_val)
                && super_users.iter().any(|&r| {
                    !resolved_rebinds
                        .iter()
                        .any(|&(sr, old_t, _)| sr == r && old_t == t_val)
                })
            {
                self.rollback(undo);
                return false;
            }
        }

        // All checks succeeded; apply rebinds and mark erased transposes.
        for &(super_id, old_t, new_w) in &resolved_rebinds {
            if let Some(users) = self.super_operand_users.get_mut(&old_t) {
                users.retain(|&r| r != super_id);
                if users.is_empty() {
                    self.super_operand_users.remove(&old_t);
                }
            }
            let new_users = self.super_operand_users.entry(new_w).or_default();
            if !new_users.contains(&super_id) {
                new_users.push(super_id);
            }
        }
        for &(_, t_val, _) in erased_transposes {
            self.erased_values[t_val.0 as usize] = true;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AttrVal, BinaryOp, CompareOp, DotDims, Dtype, Op, ReduceKind, ScalarConst, Shape, UnaryOp};
    use rime_facts::TargetSm;
    use rime_ptx::codegen::hooks::Program;

    fn sm103_facts() -> NvidiaTargetFacts {
        NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm_103a target facts")
    }

    #[test]
    fn fuses_stats_only_rmsnorm_prologue_and_bias_silu_epilogue_into_one_gemm() {
        // Real Dew pattern:
        //   stream [B=2, S=64, K=256] bf16 + inv_rms [2, 64, 4] f32 (from StatsOnly RMSNorm)
        //   + weight [256] bf16 -> a_in = bf16(f32(stream) * inv_rms * f32(weight))
        //   -> dot(a_in, W [256, 512] bf16) -> + bias [512] -> silu -> bf16
        let mut g = Graph::default();
        let (_, r_stream) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
        let (_, r_inv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [2, 64, 4])]);
        let (_, r_w_norm) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
        let (_, r_w_gemm) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [256, 512])]);
        let (_, r_bias) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [512])]);
        let (stream, inv_rms, w_norm, w_gemm, bias) = (r_stream[0], r_inv[0], r_w_norm[0], r_w_gemm[0], r_bias[0]);

        let (_, s_f32) = g.push_node(Op::Convert, vec![stream], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        let (_, scaled) = g.push_node(
            Op::Binary(BinaryOp::Mul),
            vec![s_f32[0], inv_rms],
            vec![Shape::new(Dtype::F32, [2, 64, 256])],
        );
        let (_, wn_b) = g.push_node(
            Op::Broadcast { dims: vec![2] },
            vec![w_norm],
            vec![Shape::new(Dtype::Bf16, [2, 64, 256])],
        );
        let (_, normed) = g.push_node(
            Op::Binary(BinaryOp::Mul),
            vec![scaled[0], wn_b[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 256])],
        );
        let (_, a_bf16) = g.push_node(Op::Convert, vec![normed[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);

        let (dot_id, dot_r) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
            vec![a_bf16[0], w_gemm],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, bias_b) = g.push_node(
            Op::Broadcast { dims: vec![2] },
            vec![bias],
            vec![Shape::new(Dtype::Bf16, [2, 64, 512])],
        );
        let (_, biased) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![dot_r[0], bias_b[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, act) = g.push_node(
            Op::Unary(UnaryOp::Silu),
            vec![biased[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, out) = g.push_node(Op::Convert, vec![act[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);
        g.outputs = vec![out[0]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.anchor, dot_id);
        assert_eq!(rep.composite_name, "rime.gemm");

        let epi_text = rep.attrs.iter().find(|(k, _)| k == "hook").expect("epilogue hook");
        let pro_text = rep.attrs.iter().find(|(k, _)| k == "prologue_a").expect("prologue_a hook");
        let AttrVal::Str(epi_s) = &epi_text.1 else { panic!("expected str") };
        let AttrVal::Str(pro_s) = &pro_text.1 else { panic!("expected str") };
        let epi_prog = Program::parse(epi_s).expect("valid epilogue program");
        let pro_prog = Program::parse(pro_s).expect("valid prologue program");
        assert_eq!(epi_prog.sides().len(), 1, "bias side");
        assert_eq!(pro_prog.sides().len(), 2, "inv_rms [128,4] + weight [256]");
        // Operands: [stream, w_gemm, bias, inv_rms, w_norm]
        assert_eq!(rep.operands.len(), 5);
        assert_eq!(rep.operands[0].value, Some(stream));
        assert_eq!(rep.operands[1].value, Some(w_gemm));
        assert_eq!(rep.operands[2].value, Some(bias));
        assert_eq!(rep.operands[3].value, Some(inv_rms));
        assert_eq!(rep.operands[3].composite_dims, vec![128, 4]);
        assert_eq!(rep.operands[4].value, Some(w_norm));
        assert_eq!(rep.results.len(), 1);
        assert_eq!(rep.results[0].value, Some(out[0]));

        // Where runs are to agree to the bit, dense `rime.gemm` sets `deterministic=true` (routing
        // split-K through bit-exact ordered partial planes without clamping `requested_splits=1`).
        let det_attr = |options: &RewriteOptions| {
            let plan = rewrite_graph(&g, sm103_facts(), options);
            let det = plan.replacements[0].attrs.iter().find(|(k, _)| k == "deterministic").map(|(_, v)| v.clone());
            let sp = plan.replacements[0].attrs.iter().find(|(k, _)| k == "requested_splits").map(|(_, v)| v.clone());
            (det, sp)
        };
        assert_eq!(det_attr(&RewriteOptions::default()), (None, None));
        assert_eq!(
            det_attr(&RewriteOptions { deterministic: true, ..RewriteOptions::default() }),
            (Some(AttrVal::Bool(true)), None),
        );
    }

    #[test]
    fn shared_prologue_node_is_replayed_not_deleted_and_epilogue_cycles_are_rejected() {
        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
        let (neg_id, neg_r) = g.push_node(Op::Unary(UnaryOp::Neg), vec![x[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, dot_r) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![neg_r[0], w[0]],
            vec![Shape::new(Dtype::Bf16, [128, 256])],
        );
        // External opaque node consumes dot_r and feeds back into `cyclic_add`: fusing `cyclic_add`
        // into the dot would create a cycle and MUST be rejected!
        let (_, opaque_r) = g.push_node(
            Op::Opaque { opcode: "all-reduce".into() },
            vec![dot_r[0]],
            vec![Shape::new(Dtype::Bf16, [128, 256])],
        );
        let (cyc_id, cyc_r) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![dot_r[0], opaque_r[0]],
            vec![Shape::new(Dtype::Bf16, [128, 256])],
        );
        // `neg_r` is ALSO a graph output -> shared prologue must NOT be erased!
        g.outputs = vec![neg_r[0], cyc_r[0]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(
            !rep.replaced_nodes.contains(&neg_id),
            "shared prologue node must stay in graph"
        );
        assert!(
            !rep.replaced_nodes.contains(&cyc_id),
            "cyclic epilogue consumer must be rejected"
        );
    }

    #[test]
    fn recognizes_rmsnorm_swiglu_and_hooks_row_norm_bwd_in_one_pass() {
        let mut g = Graph::default();
        // 1. Plain HLO RMSNorm: bf16 -> f32 -> sq -> sum -> /256 -> +1e-6 -> rsqrt -> *x -> *w -> bf16
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
        let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
        let (_, x32) = g.push_node(Op::Convert, vec![x[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], x32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sum) = g.push_node(
            Op::Reduce { dims: vec![1], kind: ReduceKind::Sum },
            vec![sq[0]],
            vec![Shape::new(Dtype::F32, [64])],
        );
        let (_, c256) = g.push_node(Op::Constant(ScalarConst::from_f32(256.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (_, msq) = g.push_node(Op::Binary(BinaryOp::Div), vec![sum[0], c256[0]], vec![Shape::new(Dtype::F32, [64])]);
        let (_, ceps) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-6)), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (_, var) = g.push_node(Op::Binary(BinaryOp::Add), vec![msq[0], ceps[0]], vec![Shape::new(Dtype::F32, [64])]);
        let (_, inv) = g.push_node(Op::Unary(UnaryOp::Rsqrt), vec![var[0]], vec![Shape::new(Dtype::F32, [64])]);
        let (_, inv_b) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![inv[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, normed) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], inv_b[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, w32) = g.push_node(Op::Convert, vec![w[0]], vec![Shape::new(Dtype::F32, [256])]);
        let (_, wb) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![w32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![normed[0], wb[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, norm_out) = g.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(Dtype::Bf16, [64, 256])]);

        // 2. Plain HLO SwiGLU (packed slices + expanded g / (1 + exp(-g)) * u)
        let (_, packed) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]);
        let (_, gate_s) = g.push_node(
            Op::Slice { starts: vec![0, 0], limits: vec![64, 256], strides: vec![1, 1] },
            vec![packed[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256])],
        );
        let (_, up_s) = g.push_node(
            Op::Slice { starts: vec![0, 256], limits: vec![64, 512], strides: vec![1, 1] },
            vec![packed[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256])],
        );
        let (_, g32) = g.push_node(Op::Convert, vec![gate_s[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, u32) = g.push_node(Op::Convert, vec![up_s[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, ng) = g.push_node(Op::Unary(UnaryOp::Neg), vec![g32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, eg) = g.push_node(Op::Unary(UnaryOp::Exp), vec![ng[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, c1) = g.push_node(Op::Constant(ScalarConst::from_f32(1.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (_, denom) = g.push_node(Op::Binary(BinaryOp::Add), vec![c1[0], eg[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, silu) = g.push_node(Op::Binary(BinaryOp::Div), vec![g32[0], denom[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, silu_bf16) = g.push_node(Op::Convert, vec![silu[0]], vec![Shape::new(Dtype::Bf16, [64, 256])]);
        let (_, silu_f32) = g.push_node(Op::Convert, vec![silu_bf16[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sw32) = g.push_node(Op::Binary(BinaryOp::Mul), vec![silu_f32[0], u32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
        let (_, sw_out) = g.push_node(Op::Convert, vec![sw32[0]], vec![Shape::new(Dtype::Bf16, [64, 256])]);

        // 3. `rime.row_norm_bwd` + residual cotangent sum `dx + d_res` absorbed into `hook=`
        let (_, dy) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
        let (_, d_res) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
        let (_, bwd_r) = g.push_node(
            Op::Composite {
                name: "rime.row_norm_bwd".into(),
                version: 1,
                attrs: vec![("kind".into(), AttrVal::Str("rmsnorm".into()))],
            },
            vec![x[0], dy[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256]), Shape::new(Dtype::F32, [256])],
        );
        let (_, dx_sum) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![bwd_r[0], d_res[0]],
            vec![Shape::new(Dtype::Bf16, [64, 256])],
        );

        g.outputs = vec![norm_out[0], sw_out[0], dx_sum[0], bwd_r[1]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        let names: Vec<&str> = plan.replacements.iter().map(|r| r.composite_name.as_str()).collect();
        assert_eq!(names, vec!["rime.row_norm_fwd", "rime.swiglu", "rime.row_norm_bwd"]);

        // Verify packed SwiGLU took the single packed operand.
        let sw = &plan.replacements[1];
        assert_eq!(sw.operands.len(), 1);
        assert_eq!(sw.operands[0].value, Some(packed[0]));
        assert!(sw.attrs.iter().any(|(k, v)| k == "layout" && *v == AttrVal::Str("packed".into())));

        // Verify row_norm_bwd absorbed `dx + d_res` into `hook=` with `d_res` as side 0,
        // `omit_dx = true`, and exact ABI result layout `[dw, hook_out]` (no dead `p_dx`).
        let bwd = &plan.replacements[2];
        assert_eq!(bwd.operands.len(), 3);
        assert_eq!(bwd.operands[2].value, Some(d_res[0]));
        assert_eq!(bwd.results.len(), 2);
        assert_eq!(bwd.results[0].value, Some(bwd_r[1]));
        assert_eq!(bwd.results[1].value, Some(dx_sum[0]));
        assert!(bwd.attrs.iter().any(|(k, _)| k == "hook"));
        assert!(bwd.attrs.iter().any(|(k, v)| k == "omit_dx" && *v == AttrVal::Bool(true)));

        // 4. Escaping pure `Reshape(dx)` feeding both an external consumer and `Convert -> Mul`
        //    stays outside `replaced_nodes` so slot 0 (`p_dx`) is live and hook emits only `mul`
        //    (zero dead `p_dx`, zero duplicate reshape copy in hook outputs).
        {
            let mut g2 = Graph::default();
            let (_, gx) = g2.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
            let (_, gdy) = g2.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
            let (_, gscale) = g2.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [2, 32, 256])]);
            let (b_id, br) = g2.push_node(
                Op::Composite {
                    name: "rime.row_norm_bwd".into(),
                    version: 1,
                    attrs: vec![("kind".into(), AttrVal::Str("rmsnorm".into()))],
                },
                vec![gx[0], gdy[0]],
                vec![Shape::new(Dtype::Bf16, [64, 256]), Shape::new(Dtype::F32, [256])],
            );
            let (r_id, dx_3d) = g2.push_node(Op::Reshape, vec![br[0]], vec![Shape::new(Dtype::Bf16, [2, 32, 256])]);
            let (c_id, dx_f32) = g2.push_node(Op::Convert, vec![dx_3d[0]], vec![Shape::new(Dtype::F32, [2, 32, 256])]);
            let (m_id, scaled) = g2.push_node(
                Op::Binary(BinaryOp::Mul),
                vec![dx_f32[0], gscale[0]],
                vec![Shape::new(Dtype::F32, [2, 32, 256])],
            );
            g2.outputs = vec![dx_3d[0], scaled[0], br[1]];

            let p2 = rewrite_graph(&g2, sm103_facts(), &RewriteOptions::default());
            assert_eq!(p2.replacements.len(), 1);
            let rep = &p2.replacements[0];
            assert_eq!(rep.anchor, b_id);
            assert_eq!(rep.replaced_nodes, vec![b_id, c_id, m_id], "escaping Reshape must stay outside replaced_nodes");
            assert!(!rep.replaced_nodes.contains(&r_id));
            assert!(!rep.attrs.iter().any(|(k, v)| k == "omit_dx" && *v == AttrVal::Bool(true)));
            assert_eq!(rep.results.len(), 3, "must bind [dx, dw, scaled] with zero dead/duplicate slots");
            assert_eq!(rep.results[0].value, Some(br[0]));
            assert_eq!(rep.results[1].value, Some(br[1]));
            assert_eq!(rep.results[2].value, Some(scaled[0]));
        }

        // 5. Multi-escape `Reshape`s around a `Dot` epilogue stay outside `replaced_nodes` so
        //    neither `dot_out` nor the elementwise output is duplicated across hook outputs.
        {
            let mut g3 = Graph::default();
            let (_, ga) = g3.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, gb) = g3.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            let (_, gbias) = g3.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
            let (d_id, dot) = g3.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![ga[0], gb[0]],
                vec![Shape::new(Dtype::Bf16, [128, 256])],
            );
            let (r1_id, r1) = g3.push_node(Op::Reshape, vec![dot[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
            let (r2_id, r2) = g3.push_node(Op::Reshape, vec![dot[0]], vec![Shape::new(Dtype::Bf16, [4, 32, 256])]);
            let (_, bb) = g3.push_node(Op::Broadcast { dims: vec![2] }, vec![gbias[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
            let (add_id, added) = g3.push_node(Op::Binary(BinaryOp::Add), vec![r1[0], bb[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
            let (r3_id, r3) = g3.push_node(Op::Reshape, vec![added[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            g3.outputs = vec![r1[0], r2[0], r3[0]];

            let p3 = rewrite_graph(&g3, sm103_facts(), &RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() });
            assert_eq!(p3.replacements.len(), 1);
            let rep = &p3.replacements[0];
            assert_eq!(rep.anchor, d_id);
            assert!(!rep.replaced_nodes.contains(&r1_id));
            assert!(!rep.replaced_nodes.contains(&r2_id));
            assert!(!rep.replaced_nodes.contains(&r3_id));
            assert!(rep.replaced_nodes.contains(&add_id));
            assert_eq!(rep.results.len(), 2, "must emit [added, dot] once each, never duplicating reshapes");
            assert_eq!(rep.results[0].value, Some(added[0]));
            assert_eq!(rep.results[1].value, Some(dot[0]));
        }
    }

    #[test]
    fn declined_candidates_leave_nodes_unclaimed_and_fall_back_cleanly() {
        // 1. A GEMM with bias+SiLU epilogue: when admission declines hooked variants,
        //    product_fusion falls back to bare `rime.gemm`; when all are declined, 0 nodes claimed.
        let mut g = Graph::default();
        let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
        let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
        let (dot_id, dot) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![a[0], b[0]],
            vec![Shape::new(Dtype::F32, [128, 256])],
        );
        let (_, bias_b) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![bias[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        let (_, biased) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bias_b[0]], vec![Shape::new(Dtype::F32, [128, 256])]);
        let (_, out) = g.push_node(Op::Convert, vec![biased[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
        g.outputs = vec![out[0]];

        let bare_only = rewrite_graph_with_admission(&g, sm103_facts(), &RewriteOptions::default(), |rep| {
            !rep.attrs.iter().any(|(k, _)| k == "hook")
        });
        assert_eq!(bare_only.replacements.len(), 1);
        assert_eq!(bare_only.replacements[0].anchor, dot_id);
        assert_eq!(bare_only.replacements[0].replaced_nodes, vec![dot_id]);
        assert!(!bare_only.replacements[0].attrs.iter().any(|(k, _)| k == "hook"));

        let none_admitted = rewrite_graph_with_admission(&g, sm103_facts(), &RewriteOptions::default(), |_| false);
        assert!(none_admitted.replacements.is_empty());
    }

    #[test]
    fn unwraps_real_xla_widened_bias_and_reshape_broadcast_repeat_sides() {
        // Real XLA HLO emits:
        //   inv_rms [2, 64, 4] f32 -> broadcast [2, 64, 4, 64] -> reshape [2, 64, 256]
        //   bias [512] bf16 -> broadcast [2, 64, 512] bf16 -> convert [2, 64, 512] f32
        //   residual [2, 64, 512] bf16 -> convert [2, 64, 512] f32
        // Verify hook_build unwraps all three into compact side buffers (f32[128,4], bf16[512], bf16[128,512]).
        let mut g = Graph::default();
        let (_, stream) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
        let (_, inv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [2, 64, 4])]);
        let (_, w_gemm) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256, 512])]);
        let (_, bias) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [512])]);
        let (_, res) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);

        let (_, s32) = g.push_node(Op::Convert, vec![stream[0]], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        let (_, inv_b4) = g.push_node(
            Op::Broadcast { dims: vec![0, 1, 2] },
            vec![inv[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 4, 64])],
        );
        let (_, inv_rep) = g.push_node(Op::Reshape, vec![inv_b4[0]], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        // Put `inv_rep` first to prove commuted `inv_rms * stream` still follows `stream` as spine!
        let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![inv_rep[0], s32[0]], vec![Shape::new(Dtype::F32, [2, 64, 256])]);
        let (_, a_bf16) = g.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);

        let (_, dot) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
            vec![a_bf16[0], w_gemm[0]],
            vec![Shape::new(Dtype::F32, [2, 64, 512])],
        );
        let (_, bias_b) = g.push_node(Op::Broadcast { dims: vec![2] }, vec![bias[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);
        let (_, bias_f32) = g.push_node(Op::Convert, vec![bias_b[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, biased) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bias_f32[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, res_f32) = g.push_node(Op::Convert, vec![res[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, added) = g.push_node(Op::Binary(BinaryOp::Add), vec![biased[0], res_f32[0]], vec![Shape::new(Dtype::F32, [2, 64, 512])]);
        let (_, out) = g.push_node(Op::Convert, vec![added[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 512])]);
        g.outputs = vec![out[0]];

        let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        // Operands: [stream, w_gemm, bias (bf16[512]), res (bf16[128,512]), inv (f32[128,4])]
        assert_eq!(rep.operands.len(), 5);
        assert_eq!(rep.operands[2].value, Some(bias[0]));
        assert_eq!(rep.operands[2].dtype, Dtype::Bf16);
        assert_eq!(rep.operands[2].composite_dims, vec![512]);
        assert_eq!(rep.operands[3].value, Some(res[0]));
        assert_eq!(rep.operands[3].dtype, Dtype::Bf16);
        assert_eq!(rep.operands[3].composite_dims, vec![128, 512]);
        assert_eq!(rep.operands[4].value, Some(inv[0]));
        assert_eq!(rep.operands[4].dtype, Dtype::F32);
        assert_eq!(rep.operands[4].composite_dims, vec![128, 4]);
    }

    #[test]
    fn regression_fixes_all_soundness_and_graph_validity_edges() {
        use crate::ir::CompareOp;
        use rime_ptx::codegen::hooks::{Axis, Index};

        // 1. RMSNorm & LayerNorm: escaping raw `mean_sq` stays unfused; escaping `mean_sq + eps`
        //    binds to stat0 (matching `rows/norm.rs:582-591`).
        let build_rms = |export_raw: bool, export_plus_eps: bool, bcast_dim: usize| {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, x32) = g.push_node(Op::Convert, vec![x[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], x32[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, sum) = g.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![sq[0]], vec![Shape::new(Dtype::F32, [128])]);
            let (_, c128) = g.push_node(Op::Constant(ScalarConst::from_f32(128.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, msq) = g.push_node(Op::Binary(BinaryOp::Div), vec![sum[0], c128[0]], vec![Shape::new(Dtype::F32, [128])]);
            let (_, eps) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-6)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, msq_eps) = g.push_node(Op::Binary(BinaryOp::Add), vec![msq[0], eps[0]], vec![Shape::new(Dtype::F32, [128])]);
            let (_, inv) = g.push_node(Op::Unary(UnaryOp::Rsqrt), vec![msq_eps[0]], vec![Shape::new(Dtype::F32, [128])]);
            let (_, inv_b) = g.push_node(Op::Broadcast { dims: vec![bcast_dim] }, vec![inv[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, normed) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], inv_b[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, out) = g.push_node(Op::Convert, vec![normed[0]], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            g.outputs = vec![out[0]];
            if export_raw {
                g.outputs.push(msq[0]);
            }
            if export_plus_eps {
                g.outputs.push(msq_eps[0]);
            }
            (g, msq_eps[0])
        };
        let (g_raw, _) = build_rms(true, false, 0);
        assert!(rewrite_graph(&g_raw, sm103_facts(), &RewriteOptions::default()).replacements.is_empty());
        let (g_eps, msq_eps_v) = build_rms(false, true, 0);
        let p_eps = rewrite_graph(&g_eps, sm103_facts(), &RewriteOptions::default());
        assert_eq!(p_eps.replacements.len(), 1);
        assert_eq!(p_eps.replacements[0].results[1].value, Some(msq_eps_v));
        // 2. Square [128, 128] RMSNorm with column broadcast `dims=[1]` MUST be rejected.
        let (g_col, _) = build_rms(false, false, 1);
        assert!(rewrite_graph(&g_col, sm103_facts(), &RewriteOptions::default()).replacements.is_empty());

        // 3. `[B=2, S=64, N=128]` + `bias[B=2, N=128]` broadcast `dims=[0,2]` maps to Block(64),
        //    NOT Periodic(2)!
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 128])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, b_bn) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [2, 128])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
                vec![a[0], w[0]],
                vec![Shape::new(Dtype::F32, [2, 64, 128])],
            );
            let (_, b_bcast) = g.push_node(Op::Broadcast { dims: vec![0, 2] }, vec![b_bn[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 128])]);
            let (_, b_f32) = g.push_node(Op::Convert, vec![b_bcast[0]], vec![Shape::new(Dtype::F32, [2, 64, 128])]);
            let (_, added) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], b_f32[0]], vec![Shape::new(Dtype::F32, [2, 64, 128])]);
            let (_, out) = g.push_node(Op::Convert, vec![added[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 128])]);
            g.outputs = vec![out[0]];

            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let AttrVal::Str(epi_s) = &plan.replacements[0]
                .attrs
                .iter()
                .find(|(k, _)| k == "hook")
                .unwrap_or_else(|| panic!("expected hook in {:?}", plan.replacements[0]))
                .1
            else {
                panic!("expected hook");
            };
            let prog = Program::parse(epi_s).unwrap();
            assert_eq!(
                prog.sides()[0].index,
                Index { group: false, row: Axis::Block(64), col: Axis::EACH }
            );
        }

        // 3b. Permuting inner broadcast `[128, 2]` dims=[1, 0] -> `[2, 128]`, then dims=[0, 2] ->
        //     `[2, 64, 128]`: MUST NOT strip the permuting `[1, 0]` broadcast!
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 128])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, b_nb) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [128, 2])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
                vec![a[0], w[0]],
                vec![Shape::new(Dtype::F32, [2, 64, 128])],
            );
            let (_, b_bn) = g.push_node(Op::Broadcast { dims: vec![1, 0] }, vec![b_nb[0]], vec![Shape::new(Dtype::Bf16, [2, 128])]);
            let (_, b_bcast) = g.push_node(Op::Broadcast { dims: vec![0, 2] }, vec![b_bn[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 128])]);
            let (_, b_f32) = g.push_node(Op::Convert, vec![b_bcast[0]], vec![Shape::new(Dtype::F32, [2, 64, 128])]);
            let (_, added) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], b_f32[0]], vec![Shape::new(Dtype::F32, [2, 64, 128])]);
            let (_, out) = g.push_node(Op::Convert, vec![added[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 128])]);
            g.outputs = vec![out[0]];

            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            // Side operand MUST bind to transposed `b_bn` (`[2, 128]`), NEVER raw `b_nb` (`[128, 2]`)!
            assert_eq!(plan.replacements[0].operands[2].value, Some(b_bn[0]));
            assert_eq!(plan.replacements[0].operands[2].composite_dims, vec![2, 128]);
        }

        // 4. BF16 Dot result followed by `f32(bf16_dot) - f32(bf16(1.001))`:
        //    - epilogue MUST emit `round_bf16` on lane 0 before subtracting;
        //    - scalar_const MUST round `1.001` through BF16 to `1.0` (not `1.001`).
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, dot_bf16) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![a[0], w[0]],
                vec![Shape::new(Dtype::Bf16, [128, 128])],
            );
            let (_, dot_f32) = g.push_node(Op::Convert, vec![dot_bf16[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, c_raw) = g.push_node(Op::Constant(ScalarConst::from_f32(1.001)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, c_bf16) = g.push_node(Op::Convert, vec![c_raw[0]], vec![Shape::new(Dtype::Bf16, [])]);
            let (_, c_f32) = g.push_node(Op::Convert, vec![c_bf16[0]], vec![Shape::new(Dtype::F32, [])]);
            let (_, c_b) = g.push_node(Op::Broadcast { dims: vec![] }, vec![c_f32[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, sub) = g.push_node(Op::Binary(BinaryOp::Sub), vec![dot_f32[0], c_b[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            g.outputs = vec![sub[0]];

            let idx = GraphIndex::build(&g);
            assert_eq!(idx.scalar_const(&g, c_b[0]).and_then(|c| c.as_f64()), Some(1.0));
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let AttrVal::Str(epi_s) = &plan.replacements[0]
                .attrs
                .iter()
                .find(|(k, _)| k == "hook")
                .unwrap_or_else(|| panic!("expected hook in {:?}", plan.replacements[0]))
                .1
            else {
                panic!("expected hook");
            };
            let prog = Program::parse(epi_s).unwrap();
            assert!(
                prog.nodes().iter().any(|n| matches!(
                    n,
                    rime_ptx::codegen::hooks::Node::Round(rime_ptx::codegen::hooks::Dtype::Bf16, _)
                )),
                "expected explicit BF16 rounding of dot lane 0"
            );
            assert!(
                prog.nodes().iter().any(|n| matches!(
                    n,
                    rime_ptx::codegen::hooks::Node::Constant(bits) if *bits == 1.0_f32.to_bits()
                )),
                "expected BF16-rounded constant 1.0 (not 1.001)"
            );
        }

        // 5. Multi-output `rime.row_norm_bwd` `(dx, dgate, dw)` followed by `dx + dgate` MUST NOT
        //    create a self-cycle reading `dgate` as a side operand.
        {
            let mut g = Graph::default();
            let (_, dy) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
            let (_, x) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
            let (_, bwd) = g.push_node(
                Op::Composite {
                    name: "rime.row_norm_bwd".into(),
                    version: 1,
                    attrs: vec![("kind".into(), AttrVal::Str("rmsnorm".into()))],
                },
                vec![dy[0], x[0]],
                vec![
                    Shape::new(Dtype::Bf16, [64, 256]),
                    Shape::new(Dtype::Bf16, [64, 256]),
                    Shape::new(Dtype::F32, [64, 256]),
                ],
            );
            let (_, sum_self) = g.push_node(
                Op::Binary(BinaryOp::Add),
                vec![bwd[0], bwd[1]],
                vec![Shape::new(Dtype::Bf16, [64, 256])],
            );
            g.outputs = vec![sum_self[0], bwd[1], bwd[2]];
            assert!(rewrite_graph(&g, sm103_facts(), &RewriteOptions::default()).replacements.is_empty());
        }

        // 6. Transitive kept prologue producers & epilogue reading prologue output:
        //    `t = neg(x); h = silu(t); y = dot(h, W) + h` + returning `h` MUST keep BOTH `t` and `h`!
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            let (neg_id, neg_r) = g.push_node(Op::Unary(UnaryOp::Neg), vec![x[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (silu_id, silu_r) = g.push_node(Op::Unary(UnaryOp::Silu), vec![neg_r[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, dot_r) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![silu_r[0], w[0]],
                vec![Shape::new(Dtype::F32, [128, 256])],
            );
            let (_, s_f32) = g.push_node(Op::Convert, vec![silu_r[0]], vec![Shape::new(Dtype::F32, [128, 256])]);
            let (_, add_r) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot_r[0], s_f32[0]], vec![Shape::new(Dtype::F32, [128, 256])]);
            let (_, out) = g.push_node(Op::Convert, vec![add_r[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            g.outputs = vec![out[0]];

            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert!(!rep.replaced_nodes.contains(&silu_id), "epilogue side `h` must survive");
            assert!(!rep.replaced_nodes.contains(&neg_id), "transitive producer `neg(x)` of kept `h` must survive");
        }

        // 7. A-only prologue `(x * scale) @ W` with NO epilogue MUST fuse (variant `(true, false, false)`).
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, sc) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
            let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            let (_, sc_b) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![sc[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, mul) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x[0], sc_b[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![mul[0], w[0]],
                vec![Shape::new(Dtype::Bf16, [128, 256])],
            );
            g.outputs = vec![dot[0]];

            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            assert!(plan.replacements[0].attrs.iter().any(|(k, _)| k == "prologue_a"));
            assert!(!plan.replacements[0].attrs.iter().any(|(k, _)| k == "hook"));
        }

        // 8. Causal + sliding-window + softcap + GQA plain-HLO SDPA recognition!
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 4, 256, 64])]);
            let (_, k_kv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 256, 64])]);
            let (_, v_kv) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 256, 64])]);
            let (_, k_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 3, 4] }, vec![k_kv[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 2, 256, 64])]);
            let (_, k_rep) = g.push_node(Op::Reshape, vec![k_b[0]], vec![Shape::new(Dtype::Bf16, [1, 4, 256, 64])]);
            let (_, v_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 3, 4] }, vec![v_kv[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 2, 256, 64])]);
            let (_, v_rep) = g.push_node(Op::Reshape, vec![v_b[0]], vec![Shape::new(Dtype::Bf16, [1, 4, 256, 64])]);

            let (_, qk) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![3] }),
                vec![q[0], k_rep[0]],
                vec![Shape::new(Dtype::F32, [1, 4, 256, 256])],
            );
            let (_, cscale) = g.push_node(Op::Constant(ScalarConst::from_f32(0.125)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, sc) = g.push_node(Op::Binary(BinaryOp::Mul), vec![qk[0], cscale[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            // Softcap: 50.0 * tanh(sc / 50.0)
            let (_, ccap) = g.push_node(Op::Constant(ScalarConst::from_f32(50.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, sc_div) = g.push_node(Op::Binary(BinaryOp::Div), vec![sc[0], ccap[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            let (_, sc_tanh) = g.push_node(Op::Unary(UnaryOp::Tanh), vec![sc_div[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            let (_, sc_cap) = g.push_node(Op::Binary(BinaryOp::Mul), vec![sc_tanh[0], ccap[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            // Sliding-window causal mask: (iq >= ik) & ((iq - ik) < 128)
            let (_, iq_1d) = g.push_node(Op::Iota { dim: 0 }, vec![], vec![Shape::new(Dtype::S32, [256])]);
            let (_, ik_1d) = g.push_node(Op::Iota { dim: 0 }, vec![], vec![Shape::new(Dtype::S32, [256])]);
            let (_, iq) = g.push_node(Op::Broadcast { dims: vec![2] }, vec![iq_1d[0]], vec![Shape::new(Dtype::S32, [1, 4, 256, 256])]);
            let (_, ik) = g.push_node(Op::Broadcast { dims: vec![3] }, vec![ik_1d[0]], vec![Shape::new(Dtype::S32, [1, 4, 256, 256])]);
            let (_, causal_p) = g.push_node(Op::Compare(CompareOp::Ge), vec![iq[0], ik[0]], vec![Shape::new(Dtype::Pred, [1, 4, 256, 256])]);
            let (_, diff_qk) = g.push_node(Op::Binary(BinaryOp::Sub), vec![iq[0], ik[0]], vec![Shape::new(Dtype::S32, [1, 4, 256, 256])]);
            let (_, cw) = g.push_node(Op::Constant(ScalarConst::I64(128)), vec![], vec![Shape::new(Dtype::S32, [])]);
            let (_, win_p) = g.push_node(Op::Compare(CompareOp::Lt), vec![diff_qk[0], cw[0]], vec![Shape::new(Dtype::Pred, [1, 4, 256, 256])]);
            let (_, mask_p) = g.push_node(Op::Binary(BinaryOp::And), vec![causal_p[0], win_p[0]], vec![Shape::new(Dtype::Pred, [1, 4, 256, 256])]);
            let (_, neg_inf) = g.push_node(Op::Constant(ScalarConst::from_f32(f32::NEG_INFINITY)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, masked) = g.push_node(Op::Select, vec![mask_p[0], sc_cap[0], neg_inf[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);

            let (_, smax) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Max }, vec![masked[0]], vec![Shape::new(Dtype::F32, [1, 4, 256])]);
            let (_, smax_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![smax[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            let (_, sdiff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![masked[0], smax_b[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            let (_, sexp) = g.push_node(Op::Unary(UnaryOp::Exp), vec![sdiff[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            let (_, ssum) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Sum }, vec![sexp[0]], vec![Shape::new(Dtype::F32, [1, 4, 256])]);
            let (_, ssum_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![ssum[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            let (_, probs32) = g.push_node(Op::Binary(BinaryOp::Div), vec![sexp[0], ssum_b[0]], vec![Shape::new(Dtype::F32, [1, 4, 256, 256])]);
            let (_, probs16) = g.push_node(Op::Convert, vec![probs32[0]], vec![Shape::new(Dtype::Bf16, [1, 4, 256, 256])]);
            let (_, attn_o) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![2] }),
                vec![probs16[0], v_rep[0]],
                vec![Shape::new(Dtype::F32, [1, 4, 256, 64])],
            );
            g.outputs = vec![attn_o[0]];
            g.validate().expect("valid SSA");

            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.attention");
            assert!(rep.attrs.iter().any(|(k, v)| k == "mask" && *v == AttrVal::Str("sliding_window".into())));
            assert!(rep.attrs.iter().any(|(k, v)| k == "window_size" && *v == AttrVal::I64(128)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "gqa_ratio" && *v == AttrVal::I64(2)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "softcap" && *v == AttrVal::Bool(true)));
            assert_eq!(rep.operands[1].value, Some(k_kv[0]));
            assert_eq!(rep.operands[1].composite_dims, vec![2, 256, 64]);
            assert_eq!(rep.operands[2].value, Some(v_kv[0]));
        }

        // 9. Mutual multi-replacement cycle guard:
        //    `A = dot(...)`, `B = dot(...)`, outputs `A + transpose(B)` and `B + transpose(A)`.
        //    Each epilogue is individually acyclic, yet contracting BOTH creates a cycle between
        //    the two supernodes (`rep_A <-> rep_B`). At most ONE may absorb its epilogue!
        {
            let mut g = Graph::default();
            let (_, x0) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, w0) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, x1) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, w1) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [128, 128])]);
            let (_, a) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![x0[0], w0[0]],
                vec![Shape::new(Dtype::F32, [128, 128])],
            );
            let (_, b) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![x1[0], w1[0]],
                vec![Shape::new(Dtype::F32, [128, 128])],
            );
            let (_, ta) = g.push_node(Op::Transpose { perm: vec![1, 0] }, vec![a[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, tb) = g.push_node(Op::Transpose { perm: vec![1, 0] }, vec![b[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, y1) = g.push_node(Op::Binary(BinaryOp::Add), vec![a[0], tb[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            let (_, y2) = g.push_node(Op::Binary(BinaryOp::Add), vec![b[0], ta[0]], vec![Shape::new(Dtype::F32, [128, 128])]);
            g.outputs = vec![y1[0], y2[0]];
            g.validate().expect("valid SSA");

            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            let hooked_count = plan
                .replacements
                .iter()
                .filter(|r| r.attrs.iter().any(|(k, _)| k == "hook"))
                .count();
            assert!(
                hooked_count <= 1,
                "contracting both A+transpose(B) and B+transpose(A) would create a supernode cycle!"
            );
        }

        // 10. GQA batch-broadcast rejection + BF16/U32 iota coordinate soundness:
        //     - K/V `[1, 2, 256, 64]` broadcast over BOTH batch `1->2` and group `4` MUST NOT
        //       unwrap to a `[4, 256, 64]` slot (only `2*256*64` elements exist!).
        //     - BF16 iota causal mask on 512 tokens (256 == 257 in BF16) MUST NOT match causal.
        //     - U32 iota sliding-window subtraction `iq - ik < 128` wraps when `iq < ik` and
        //       MUST NOT match sliding_window.
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 8, 256, 64])]);
            let (_, k_1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 256, 64])]);
            let (_, v_1) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 256, 64])]);
            let (_, k_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 3, 4] }, vec![k_1[0]], vec![Shape::new(Dtype::Bf16, [2, 2, 4, 256, 64])]);
            let (_, k_rep) = g.push_node(Op::Reshape, vec![k_b[0]], vec![Shape::new(Dtype::Bf16, [2, 8, 256, 64])]);
            let (_, v_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 3, 4] }, vec![v_1[0]], vec![Shape::new(Dtype::Bf16, [2, 2, 4, 256, 64])]);
            let (_, v_rep) = g.push_node(Op::Reshape, vec![v_b[0]], vec![Shape::new(Dtype::Bf16, [2, 8, 256, 64])]);
            let (_, qk) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![3] }),
                vec![q[0], k_rep[0]],
                vec![Shape::new(Dtype::F32, [2, 8, 256, 256])],
            );
            let (_, smax) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Max }, vec![qk[0]], vec![Shape::new(Dtype::F32, [2, 8, 256])]);
            let (_, smax_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![smax[0]], vec![Shape::new(Dtype::F32, [2, 8, 256, 256])]);
            let (_, sdiff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![qk[0], smax_b[0]], vec![Shape::new(Dtype::F32, [2, 8, 256, 256])]);
            let (_, sexp) = g.push_node(Op::Unary(UnaryOp::Exp), vec![sdiff[0]], vec![Shape::new(Dtype::F32, [2, 8, 256, 256])]);
            let (_, ssum) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Sum }, vec![sexp[0]], vec![Shape::new(Dtype::F32, [2, 8, 256])]);
            let (_, ssum_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![ssum[0]], vec![Shape::new(Dtype::F32, [2, 8, 256, 256])]);
            let (_, probs32) = g.push_node(Op::Binary(BinaryOp::Div), vec![sexp[0], ssum_b[0]], vec![Shape::new(Dtype::F32, [2, 8, 256, 256])]);
            let (_, probs16) = g.push_node(Op::Convert, vec![probs32[0]], vec![Shape::new(Dtype::Bf16, [2, 8, 256, 256])]);
            let (_, attn_o) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![2] }),
                vec![probs16[0], v_rep[0]],
                vec![Shape::new(Dtype::F32, [2, 8, 256, 64])],
            );
            g.outputs = vec![attn_o[0]];
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            // Must keep `k_rep` / `v_rep` (16 heads) rather than illegally unwrapping batch-1 `k_1`!
            assert_eq!(plan.replacements[0].operands[1].value, Some(k_rep[0]));
            assert_eq!(plan.replacements[0].operands[1].composite_dims, vec![16, 256, 64]);
        }

        for (bad_dt, make_window) in [(Dtype::Bf16, false), (Dtype::U32, true)] {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 512, 64])]);
            let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 512, 64])]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 512, 64])]);
            let (_, qk) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![3] }),
                vec![q[0], k[0]],
                vec![Shape::new(Dtype::F32, [1, 2, 512, 512])],
            );
            let (_, iq_1d) = g.push_node(Op::Iota { dim: 0 }, vec![], vec![Shape::new(bad_dt, [512])]);
            let (_, ik_1d) = g.push_node(Op::Iota { dim: 0 }, vec![], vec![Shape::new(bad_dt, [512])]);
            let (_, iq) = g.push_node(Op::Broadcast { dims: vec![2] }, vec![iq_1d[0]], vec![Shape::new(bad_dt, [1, 2, 512, 512])]);
            let (_, ik) = g.push_node(Op::Broadcast { dims: vec![3] }, vec![ik_1d[0]], vec![Shape::new(bad_dt, [1, 2, 512, 512])]);
            let (_, causal_p) = g.push_node(Op::Compare(CompareOp::Ge), vec![iq[0], ik[0]], vec![Shape::new(Dtype::Pred, [1, 2, 512, 512])]);
            let mask_p = if make_window {
                let (_, cw) = g.push_node(Op::Constant(ScalarConst::U32(128)), vec![], vec![Shape::new(Dtype::U32, [])]);
                let (_, q_sub) = g.push_node(Op::Binary(BinaryOp::Sub), vec![iq[0], cw[0]], vec![Shape::new(Dtype::U32, [1, 2, 512, 512])]);
                let (_, wp) = g.push_node(Op::Compare(CompareOp::Gt), vec![ik[0], q_sub[0]], vec![Shape::new(Dtype::Pred, [1, 2, 512, 512])]);
                g.push_node(Op::Binary(BinaryOp::And), vec![causal_p[0], wp[0]], vec![Shape::new(Dtype::Pred, [1, 2, 512, 512])]).1[0]
            } else {
                causal_p[0]
            };
            let (_, neg_inf) = g.push_node(Op::Constant(ScalarConst::from_f32(f32::NEG_INFINITY)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, masked) = g.push_node(Op::Select, vec![mask_p, qk[0], neg_inf[0]], vec![Shape::new(Dtype::F32, [1, 2, 512, 512])]);
            let (_, smax) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Max }, vec![masked[0]], vec![Shape::new(Dtype::F32, [1, 2, 512])]);
            let (_, smax_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![smax[0]], vec![Shape::new(Dtype::F32, [1, 2, 512, 512])]);
            let (_, sdiff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![masked[0], smax_b[0]], vec![Shape::new(Dtype::F32, [1, 2, 512, 512])]);
            let (_, sexp) = g.push_node(Op::Unary(UnaryOp::Exp), vec![sdiff[0]], vec![Shape::new(Dtype::F32, [1, 2, 512, 512])]);
            let (_, ssum) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Sum }, vec![sexp[0]], vec![Shape::new(Dtype::F32, [1, 2, 512])]);
            let (_, ssum_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![ssum[0]], vec![Shape::new(Dtype::F32, [1, 2, 512, 512])]);
            let (_, probs32) = g.push_node(Op::Binary(BinaryOp::Div), vec![sexp[0], ssum_b[0]], vec![Shape::new(Dtype::F32, [1, 2, 512, 512])]);
            let (_, probs16) = g.push_node(Op::Convert, vec![probs32[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 512, 512])]);
            let (_, attn_o) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![2] }),
                vec![probs16[0], v[0]],
                vec![Shape::new(Dtype::F32, [1, 2, 512, 64])],
            );
            g.outputs = vec![attn_o[0]];
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert!(
                plan.replacements.iter().all(|r| r.composite_name != "rime.attention"),
                "inexact/wrapping mask dtype {bad_dt:?} (window={make_window}) must NOT match rime.attention"
            );
        }

        // 11. CM02 launch/materialization accounting:
        //     - Shared prologue `h = silu(x); h @ h.T` (NK) removes ONE materialized prologue
        //       region, so its `estimated_saved_seconds` MUST NOT double-count a second launch
        //       relative to single-prologue `h = silu(x); h @ W.T`. Their fused products differ
        //       (`h @ W.T` loads W by TMA beside A's program, `h @ h.T` stages both), so the two
        //       savings stay within half a launch of each other, never a launch apart.
        //     - Pure-view (`Reshape`-only) epilogue or prologue MUST NOT receive fake launch or
        //       materialization credit to beat bare GEMM.
        {
            let mut g_shared = Graph::default();
            let (_, x) = g_shared.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, h) = g_shared.push_node(Op::Unary(UnaryOp::Silu), vec![x[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, dot) = g_shared.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] }),
                vec![h[0], h[0]],
                vec![Shape::new(Dtype::Bf16, [128, 128])],
            );
            g_shared.outputs = vec![dot[0]];

            let mut g_single = Graph::default();
            let (_, sx) = g_single.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, sw) = g_single.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, sh) = g_single.push_node(Op::Unary(UnaryOp::Silu), vec![sx[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, sdot) = g_single.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] }),
                vec![sh[0], sw[0]],
                vec![Shape::new(Dtype::Bf16, [128, 128])],
            );
            g_single.outputs = vec![sdot[0]];

            let plan_shared = rewrite_graph(&g_shared, sm103_facts(), &RewriteOptions::default());
            let plan_single = rewrite_graph(&g_single, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan_shared.replacements.len(), 1);
            assert_eq!(plan_single.replacements.len(), 1);
            let launch = kernel_launch_seconds(sm103_facts());
            assert!(
                plan_shared.replacements[0].estimated_saved_seconds
                    <= plan_single.replacements[0].estimated_saved_seconds + launch / 2.0,
                "shared prologue `h @ h.T` ({:.3e}s) must not credit a second launch over single-prologue `h @ W.T` ({:.3e}s)",
                plan_shared.replacements[0].estimated_saved_seconds,
                plan_single.replacements[0].estimated_saved_seconds,
            );

            // View-only Reshape epilogue on `[128, 256] -> [2, 64, 256]` must NOT attach a hook.
            let mut g_view = Graph::default();
            let (_, vx) = g_view.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
            let (_, vx2) = g_view.push_node(Op::Reshape, vec![vx[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, vw) = g_view.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            let (_, vdot) = g_view.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![vx2[0], vw[0]],
                vec![Shape::new(Dtype::Bf16, [128, 256])],
            );
            let (_, vout) = g_view.push_node(Op::Reshape, vec![vdot[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 256])]);
            g_view.outputs = vec![vout[0]];

            let plan_view = rewrite_graph(&g_view, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan_view.replacements.len(), 1);
            assert!(
                !plan_view.replacements[0].attrs.iter().any(|(k, _)| matches!(k.as_str(), "hook" | "prologue_a" | "prologue_b")),
                "pure-view Reshape prologue/epilogue must not gain fake launch/HBM credit: {:?}",
                plan_view.replacements[0].attrs
            );
        }

        // 12. No static depth/node caps: a scalar constant behind 12 Broadcast/Reshape/Convert
        //     wrappers still resolves, and a 36-node epilogue chain still absorbs cleanly.
        {
            let mut g = Graph::default();
            let (_, c0) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-6)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let mut cur = c0[0];
            for step in 0..12 {
                cur = if step % 3 == 0 {
                    g.push_node(Op::Reshape, vec![cur], vec![Shape::new(Dtype::F32, [1])]).1[0]
                } else if step % 3 == 1 {
                    g.push_node(Op::Reshape, vec![cur], vec![Shape::new(Dtype::F32, [])]).1[0]
                } else {
                    g.push_node(Op::Convert, vec![cur], vec![Shape::new(Dtype::F32, [])]).1[0]
                };
            }
            let (_, cb) = g.push_node(Op::Broadcast { dims: vec![] }, vec![cur], vec![Shape::new(Dtype::F32, [64])]);
            g.outputs = vec![cb[0]];
            let idx = GraphIndex::build(&g);
            let got = idx.scalar_const(&g, cb[0]).and_then(|c| c.as_f64());
            assert!(got.is_some_and(|v| (v - 1e-6).abs() < 1e-12), "deep constant chain must unwrap without cap: {got:?}");

            // 36-node elementwise epilogue chain on a BF16 GEMM (above old MAX_HOOK_NODES=32).
            let mut eg = Graph::default();
            let (_, ea) = eg.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, eb) = eg.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            let (_, edot) = eg.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![ea[0], eb[0]],
                vec![Shape::new(Dtype::F32, [128, 256])],
            );
            let mut ecur = edot[0];
            for _ in 0..36 {
                ecur = eg.push_node(Op::Unary(UnaryOp::Neg), vec![ecur], vec![Shape::new(Dtype::F32, [128, 256])]).1[0];
            }
            let (_, eout) = eg.push_node(Op::Convert, vec![ecur], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            eg.outputs = vec![eout[0]];
            let eplan = rewrite_graph(&eg, sm103_facts(), &RewriteOptions::default());
            assert_eq!(eplan.replacements.len(), 1);
            assert!(eplan.replacements[0].attrs.iter().any(|(k, _)| k == "hook"));
            assert_eq!(eplan.replacements[0].replaced_nodes.len(), 38, "all 36 negs + convert + dot absorbed");
        }

        // 13. Row 20026: `rime.mhc_collapsed_norm(backward=true)` absorbs downstream stream
        //     cotangent sum `reshape(dstreams, [B, T, S, C]) + d_res` (and per-stream scale)
        //     into `hook=` + `hook_outs="parted"`, omitting `p_dstreams`; pure-reshape consumers
        //     alone are not hooked.
        {
            let mut g = Graph::default();
            let (_, streams) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [32, 512])]);
            let (_, pre) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [32, 2])]);
            let (_, dy) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [32, 256])]);
            let (_, msq) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [32])]);
            let (_, w) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
            let (_, dres) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(Dtype::Bf16, [2, 16, 2, 256])]);
            let (_, alpha) = g.push_node(Op::Parameter(6), vec![], vec![Shape::new(Dtype::F32, [2, 16, 2])]);
            let (bwd_id, bwd) = g.push_node(
                Op::Composite {
                    name: "rime.mhc_collapsed_norm".into(),
                    version: 1,
                    attrs: vec![
                        ("streams".into(), AttrVal::I64(2)),
                        ("backward".into(), AttrVal::Bool(true)),
                        ("has_weight".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![streams[0], pre[0], dy[0], msq[0], w[0]],
                vec![
                    Shape::new(Dtype::Bf16, [32, 512]),
                    Shape::new(Dtype::F32, [32, 2]),
                    Shape::new(Dtype::F32, [32, 256]),
                ],
            );
            let (_, dst_4d) = g.push_node(Op::Reshape, vec![bwd[0]], vec![Shape::new(Dtype::Bf16, [2, 16, 2, 256])]);
            let (_, alpha_b) = g.push_node(
                Op::Broadcast { dims: vec![0, 1, 2] },
                vec![alpha[0]],
                vec![Shape::new(Dtype::F32, [2, 16, 2, 256])],
            );
            let (_, dst_f32) = g.push_node(Op::Convert, vec![dst_4d[0]], vec![Shape::new(Dtype::F32, [2, 16, 2, 256])]);
            let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![dst_f32[0], alpha_b[0]], vec![Shape::new(Dtype::F32, [2, 16, 2, 256])]);
            let (_, dres_f32) = g.push_node(Op::Convert, vec![dres[0]], vec![Shape::new(Dtype::F32, [2, 16, 2, 256])]);
            let (_, summed) = g.push_node(Op::Binary(BinaryOp::Add), vec![scaled[0], dres_f32[0]], vec![Shape::new(Dtype::F32, [2, 16, 2, 256])]);
            let (_, out) = g.push_node(Op::Convert, vec![summed[0]], vec![Shape::new(Dtype::Bf16, [2, 16, 2, 256])]);
            g.outputs = vec![out[0], bwd[1], bwd[2]];

            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.anchor, bwd_id);
            assert_eq!(rep.composite_name, "rime.mhc_collapsed_norm");
            assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
            assert!(rep.attrs.iter().any(|(k, v)| k == "hook_outs" && v == &AttrVal::Str("parted".into())));
            // Hooked ABI omits p_dstreams: [dpre, dw_partials, hooked_out].
            assert_eq!(rep.results.len(), 3);
            assert_eq!(rep.results[0].value, Some(bwd[1]));
            assert_eq!(rep.results[1].value, Some(bwd[2]));
            assert_eq!(rep.results[2].value, Some(out[0]));
            assert_eq!(rep.results[2].composite_dims, vec![32, 512]);
        }

        // 14. Precision, rank, and linear-time DAG contraction witnesses:
        //     (a) BF16 QK + BF16 softmax -> F32 PV MUST NOT match `rime.attention` (would drop QK
        //         BF16 rounding, turning equal BF16 logits into divergent F32 scores).
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, qk_bf16) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![3] }),
                vec![q[0], k[0]],
                vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])],
            );
            let (_, smax) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Max }, vec![qk_bf16[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 64])]);
            let (_, smax_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![smax[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, sdiff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![qk_bf16[0], smax_b[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, sexp) = g.push_node(Op::Unary(UnaryOp::Exp), vec![sdiff[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, ssum) = g.push_node(Op::Reduce { dims: vec![3], kind: ReduceKind::Sum }, vec![sexp[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 64])]);
            let (_, ssum_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2] }, vec![ssum[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, probs_bf16) = g.push_node(Op::Binary(BinaryOp::Div), vec![sexp[0], ssum_b[0]], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
            let (_, attn_o) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![2] }),
                vec![probs_bf16[0], v[0]],
                vec![Shape::new(Dtype::F32, [1, 2, 64, 64])],
            );
            g.outputs = vec![attn_o[0]];
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert!(
                plan.replacements.iter().all(|r| r.composite_name != "rime.attention"),
                "BF16 QK / BF16 softmax must NOT fuse into F32-score rime.attention"
            );
        }
        //     (b) RMSNorm with unrounded `f32(w_bf16) + 1.0` MUST NOT collapse to `weight_offset=true`
        //         (since `rows/norm.rs` computes `bf16(f32(w) + 1.0)`), while `bf16(w_bf16 + 1.0)` DOES.
        {
            for (round_offset, expect_offset) in [(false, false), (true, true)] {
                let mut g = Graph::default();
                let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
                let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256])]);
                let (_, x32) = g.push_node(Op::Convert, vec![x[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
                let (_, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], x32[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
                let (_, s) = g.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![sq[0]], vec![Shape::new(Dtype::F32, [64])]);
                let (_, c256) = g.push_node(Op::Constant(ScalarConst::from_f32(256.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
                let (_, msq) = g.push_node(Op::Binary(BinaryOp::Div), vec![s[0], c256[0]], vec![Shape::new(Dtype::F32, [64])]);
                let (_, ceps) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-6)), vec![], vec![Shape::new(Dtype::F32, [])]);
                let (_, add_e) = g.push_node(Op::Binary(BinaryOp::Add), vec![msq[0], ceps[0]], vec![Shape::new(Dtype::F32, [64])]);
                let (_, inv) = g.push_node(Op::Unary(UnaryOp::Rsqrt), vec![add_e[0]], vec![Shape::new(Dtype::F32, [64])]);
                let (_, inv_b) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![inv[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
                let (_, norm) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x32[0], inv_b[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
                let (_, one) = g.push_node(Op::Constant(ScalarConst::from_f32(1.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
                let (_, w32) = g.push_node(Op::Convert, vec![w[0]], vec![Shape::new(Dtype::F32, [256])]);
                let (_, w_plus_1) = g.push_node(Op::Binary(BinaryOp::Add), vec![w32[0], one[0]], vec![Shape::new(Dtype::F32, [256])]);
                let w_eff = if round_offset {
                    let (_, w_bf16) = g.push_node(Op::Convert, vec![w_plus_1[0]], vec![Shape::new(Dtype::Bf16, [256])]);
                    g.push_node(Op::Convert, vec![w_bf16[0]], vec![Shape::new(Dtype::F32, [256])]).1[0]
                } else {
                    w_plus_1[0]
                };
                let (_, wb) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![w_eff], vec![Shape::new(Dtype::F32, [64, 256])]);
                let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![norm[0], wb[0]], vec![Shape::new(Dtype::F32, [64, 256])]);
                let (_, y) = g.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(Dtype::Bf16, [64, 256])]);
                g.outputs = vec![y[0]];
                let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
                let matched_offset = plan.replacements.iter().any(|r| {
                    r.composite_name == "rime.row_norm_fwd"
                        && r.attrs.iter().any(|(k, v)| k == "weight_offset" && v == &AttrVal::Bool(true))
                });
                assert_eq!(
                    matched_offset, expect_offset,
                    "round_offset={round_offset} expected weight_offset={expect_offset}"
                );
            }
        }
        //     (c) Rank-5 SDPA `[2, 3, 4, 256, 64]` with GQA (`[2, 3, 2, 256, 64]`) flattens extra
        //         leading batch axes into `bh_q = 24`, `bh_kv = 12`, `gqa_ratio = 2`.
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 4, 256, 64])]);
            let (_, k_kv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 2, 256, 64])]);
            let (_, v_kv) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 2, 256, 64])]);
            let (_, k_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2, 4, 5] }, vec![k_kv[0]], vec![Shape::new(Dtype::Bf16, [2, 3, 2, 2, 256, 64])]);
            let (_, k_rep) = g.push_node(Op::Reshape, vec![k_b[0]], vec![Shape::new(Dtype::Bf16, [2, 3, 4, 256, 64])]);
            let (_, v_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2, 4, 5] }, vec![v_kv[0]], vec![Shape::new(Dtype::Bf16, [2, 3, 2, 2, 256, 64])]);
            let (_, v_rep) = g.push_node(Op::Reshape, vec![v_b[0]], vec![Shape::new(Dtype::Bf16, [2, 3, 4, 256, 64])]);
            let (_, qk) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1, 2], rhs_batch: vec![0, 1, 2], lhs_contract: vec![4], rhs_contract: vec![4] }),
                vec![q[0], k_rep[0]],
                vec![Shape::new(Dtype::F32, [2, 3, 4, 256, 256])],
            );
            let (_, smax) = g.push_node(Op::Reduce { dims: vec![4], kind: ReduceKind::Max }, vec![qk[0]], vec![Shape::new(Dtype::F32, [2, 3, 4, 256])]);
            let (_, smax_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2, 3] }, vec![smax[0]], vec![Shape::new(Dtype::F32, [2, 3, 4, 256, 256])]);
            let (_, sdiff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![qk[0], smax_b[0]], vec![Shape::new(Dtype::F32, [2, 3, 4, 256, 256])]);
            let (_, sexp) = g.push_node(Op::Unary(UnaryOp::Exp), vec![sdiff[0]], vec![Shape::new(Dtype::F32, [2, 3, 4, 256, 256])]);
            let (_, ssum) = g.push_node(Op::Reduce { dims: vec![4], kind: ReduceKind::Sum }, vec![sexp[0]], vec![Shape::new(Dtype::F32, [2, 3, 4, 256])]);
            let (_, ssum_b) = g.push_node(Op::Broadcast { dims: vec![0, 1, 2, 3] }, vec![ssum[0]], vec![Shape::new(Dtype::F32, [2, 3, 4, 256, 256])]);
            let (_, probs32) = g.push_node(Op::Binary(BinaryOp::Div), vec![sexp[0], ssum_b[0]], vec![Shape::new(Dtype::F32, [2, 3, 4, 256, 256])]);
            let (_, probs16) = g.push_node(Op::Convert, vec![probs32[0]], vec![Shape::new(Dtype::Bf16, [2, 3, 4, 256, 256])]);
            let (_, attn_o) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1, 2], rhs_batch: vec![0, 1, 2], lhs_contract: vec![4], rhs_contract: vec![3] }),
                vec![probs16[0], v_rep[0]],
                vec![Shape::new(Dtype::F32, [2, 3, 4, 256, 64])],
            );
            g.outputs = vec![attn_o[0]];
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.attention");
            assert_eq!(rep.operands[0].composite_dims, vec![24, 256, 64]);
            assert_eq!(rep.operands[1].value, Some(k_kv[0]));
            assert_eq!(rep.operands[1].composite_dims, vec![12, 256, 64]);
            assert!(rep.attrs.iter().any(|(k, v)| k == "gqa_ratio" && v == &AttrVal::I64(2)));
        }
        //     (d) Linear-time chain contraction (`ContractedDag` fast path): 200 sequential
        //         BF16 GEMMs + SiLU epilogues contract cleanly without quadratic traversal.
        {
            let mut g = Graph::default();
            let (_, mut cur) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            for _ in 0..200 {
                let (_, d) = g.push_node(
                    Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                    vec![cur[0], w[0]],
                    vec![Shape::new(Dtype::F32, [128, 256])],
                );
                let (_, s) = g.push_node(Op::Unary(UnaryOp::Silu), vec![d[0]], vec![Shape::new(Dtype::F32, [128, 256])]);
                let (_, y) = g.push_node(Op::Convert, vec![s[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
                cur = y;
            }
            g.outputs = vec![cur[0]];
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert!(
                !plan.replacements.is_empty() && plan.replacements.len() <= 200,
                "200-layer GEMM+SiLU chain must contract cleanly into <= 200 launches, got {}",
                plan.replacements.len()
            );
            let covered: HashSet<NodeId> = plan
                .replacements
                .iter()
                .flat_map(|r| r.replaced_nodes.iter().copied())
                .collect();
            assert_eq!(covered.len(), 600, "all 200 Dots + 200 Silus + 200 Converts must be covered");
        }
        //     (e) Rebound-ancestor live-user tracking:
        //         `A = dot(...):f32; B = dot(...):bf16; C = f32(B); y = A + C` with cost gate off.
        //         If `A`'s epilogue bypasses `C` and binds `B` directly as a side input, a later
        //         `B + C` replacement MUST NOT erase `B` while `A` still reads `B`.
        {
            let mut g = Graph::default();
            let (_, x0) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, w0) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            let (_, x1) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, w1) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [256, 256])]);
            let (_, a) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![x0[0], w0[0]],
                vec![Shape::new(Dtype::F32, [128, 256])],
            );
            let (_, b) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![x1[0], w1[0]],
                vec![Shape::new(Dtype::Bf16, [128, 256])],
            );
            let (_, c) = g.push_node(Op::Convert, vec![b[0]], vec![Shape::new(Dtype::F32, [128, 256])]);
            let (_, y) = g.push_node(Op::Binary(BinaryOp::Add), vec![a[0], c[0]], vec![Shape::new(Dtype::F32, [128, 256])]);
            g.outputs = vec![y[0]];
            let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
            let plan = rewrite_graph(&g, sm103_facts(), &opts);
            assert!(
                plan.replacements.iter().any(|r| {
                    r.results.iter().any(|s| s.value == Some(y[0]))
                        && r.operands.iter().any(|s| s.value == Some(b[0]))
                }),
                "expected A's epilogue to bypass C=f32(B) and bind B directly"
            );
            let mut erased: HashSet<ValueId> = HashSet::new();
            for rep in &plan.replacements {
                let bound_r: HashSet<ValueId> = rep.results.iter().filter_map(|s| s.value).collect();
                for &nid in &rep.replaced_nodes {
                    for &rv in &g.node(nid).results {
                        if !bound_r.contains(&rv) {
                            erased.insert(rv);
                        }
                    }
                }
            }
            for rep in &plan.replacements {
                for op in &rep.operands {
                    if let Some(v) = op.value {
                        assert!(!erased.contains(&v), "replacement reads erased value {v:?}");
                    }
                }
            }
        }
        //     (f) Flattened leading prefix GQA repeats: `[Hkv,G,S,D] -> [1,Hq,S,D]` AND
        //         `[B,Hkv,G,S,D] -> [B*Hq,S,D]` both unwrap to `k_kv` / `v_kv` cleanly.
        for (q_dims, kv_dims, mid_dims, bdims, want_bh_q, want_bh_kv) in [
            (vec![1u64, 4, 256, 64], vec![2u64, 256, 64], vec![2u64, 2, 256, 64], vec![0usize, 2, 3], 4u64, 2u64),
            (vec![8u64, 256, 64], vec![2u64, 2, 256, 64], vec![2u64, 2, 2, 256, 64], vec![0usize, 1, 3, 4], 8u64, 4u64),
        ] {
            let rank = q_dims.len();
            let batch_axes: Vec<usize> = (0..rank - 2).collect();
            let mut score_dims = q_dims[..rank - 1].to_vec();
            score_dims.push(256);
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, q_dims.clone())]);
            let (_, k_kv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, kv_dims.clone())]);
            let (_, v_kv) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, kv_dims)]);
            let (_, k_b) = g.push_node(Op::Broadcast { dims: bdims.clone() }, vec![k_kv[0]], vec![Shape::new(Dtype::Bf16, mid_dims.clone())]);
            let (_, k_rep) = g.push_node(Op::Reshape, vec![k_b[0]], vec![Shape::new(Dtype::Bf16, q_dims.clone())]);
            let (_, v_b) = g.push_node(Op::Broadcast { dims: bdims }, vec![v_kv[0]], vec![Shape::new(Dtype::Bf16, mid_dims)]);
            let (_, v_rep) = g.push_node(Op::Reshape, vec![v_b[0]], vec![Shape::new(Dtype::Bf16, q_dims.clone())]);
            let (_, qk) = g.push_node(
                Op::Dot(DotDims { lhs_batch: batch_axes.clone(), rhs_batch: batch_axes.clone(), lhs_contract: vec![rank - 1], rhs_contract: vec![rank - 1] }),
                vec![q[0], k_rep[0]],
                vec![Shape::new(Dtype::F32, score_dims.clone())],
            );
            let (_, smax) = g.push_node(Op::Reduce { dims: vec![rank - 1], kind: ReduceKind::Max }, vec![qk[0]], vec![Shape::new(Dtype::F32, q_dims[..rank - 1].to_vec())]);
            let (_, smax_b) = g.push_node(Op::Broadcast { dims: (0..rank - 1).collect() }, vec![smax[0]], vec![Shape::new(Dtype::F32, score_dims.clone())]);
            let (_, sdiff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![qk[0], smax_b[0]], vec![Shape::new(Dtype::F32, score_dims.clone())]);
            let (_, sexp) = g.push_node(Op::Unary(UnaryOp::Exp), vec![sdiff[0]], vec![Shape::new(Dtype::F32, score_dims.clone())]);
            let (_, ssum) = g.push_node(Op::Reduce { dims: vec![rank - 1], kind: ReduceKind::Sum }, vec![sexp[0]], vec![Shape::new(Dtype::F32, q_dims[..rank - 1].to_vec())]);
            let (_, ssum_b) = g.push_node(Op::Broadcast { dims: (0..rank - 1).collect() }, vec![ssum[0]], vec![Shape::new(Dtype::F32, score_dims.clone())]);
            let (_, probs32) = g.push_node(Op::Binary(BinaryOp::Div), vec![sexp[0], ssum_b[0]], vec![Shape::new(Dtype::F32, score_dims.clone())]);
            let (_, probs16) = g.push_node(Op::Convert, vec![probs32[0]], vec![Shape::new(Dtype::Bf16, score_dims)]);
            let (_, attn_o) = g.push_node(
                Op::Dot(DotDims { lhs_batch: batch_axes.clone(), rhs_batch: batch_axes, lhs_contract: vec![rank - 1], rhs_contract: vec![rank - 2] }),
                vec![probs16[0], v_rep[0]],
                vec![Shape::new(Dtype::F32, q_dims)],
            );
            g.outputs = vec![attn_o[0]];
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.attention");
            assert_eq!(rep.operands[0].composite_dims, vec![want_bh_q, 256, 64]);
            assert_eq!(rep.operands[1].value, Some(k_kv[0]));
            assert_eq!(rep.operands[1].composite_dims, vec![want_bh_kv, 256, 64]);
        }
        //     (g) Severed private elementwise side-operand cost gate (adapted_read `_packed_shift`
        //         4.09 GB table-materialization regression): chaining `acc = dot(low, B)` with
        //         multiple private full-tile terms — both F32 and BF16 widened via `Convert(F32)`
        //         peeled by `resolve_side_index` — must NOT fuse the `Add` chain into a hooked
        //         `rime.gemm` that forces XLA to materialize all terms simultaneously in DRAM.
        let assert_ungated_hooks_gemm = |g: &Graph, label: &str| {
            let ungated = rewrite_graph(
                g,
                sm103_facts(),
                &RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() },
            );
            assert!(
                ungated.replacements.iter().any(|r| {
                    r.composite_name == "rime.gemm" && r.attrs.iter().any(|(k, _)| k == "hook")
                }),
                "ungated rewrite must reach epilogue hooking ({label}): {ungated:?}"
            );
        };
        for widen_bf16_terms in [false, true] {
            let mut g = Graph::default();
            let (_, low) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 32])]);
            let (_, b_m) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [32, 256])]);
            let term_dt = if widen_bf16_terms { Dtype::Bf16 } else { Dtype::F32 };
            let (_, src) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(term_dt, [128, 256])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![low[0], b_m[0]],
                vec![Shape::new(Dtype::F32, [128, 256])],
            );
            let mut acc = dot[0];
            for k in 0..8u32 {
                let (_, wk) = g.push_node(Op::Parameter(3 + 2 * k), vec![], vec![Shape::new(term_dt, [128, 1])]);
                let (_, tk) = g.push_node(Op::Parameter(4 + 2 * k), vec![], vec![Shape::new(term_dt, [1, 256])]);
                let (_, wkb) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![wk[0]], vec![Shape::new(term_dt, [128, 256])]);
                let (_, tkb) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![tk[0]], vec![Shape::new(term_dt, [128, 256])]);
                let (_, wt) = g.push_node(Op::Binary(BinaryOp::Mul), vec![wkb[0], tkb[0]], vec![Shape::new(term_dt, [128, 256])]);
                let (_, term) = g.push_node(Op::Binary(BinaryOp::Mul), vec![wt[0], src[0]], vec![Shape::new(term_dt, [128, 256])]);
                let add_rhs = if widen_bf16_terms {
                    g.push_node(Op::Convert, vec![term[0]], vec![Shape::new(Dtype::F32, [128, 256])]).1[0]
                } else {
                    term[0]
                };
                acc = g.push_node(Op::Binary(BinaryOp::Add), vec![acc, add_rhs], vec![Shape::new(Dtype::F32, [128, 256])]).1[0];
            }
            let (_, out) = g.push_node(Op::Convert, vec![acc], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            g.outputs = vec![out[0]];
            // With cost gate off, the 8-term epilogue actually reaches hooking (non-vacuous witness).
            assert_ungated_hooks_gemm(&g, &format!("8-term chain widen={widen_bf16_terms}"));
            // With cost gate on, CM02 declines the severed-side hook and retains the bare GEMM.
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(
                plan.replacements.len(),
                1,
                "gated rewrite should retain bare rime.gemm (widen={widen_bf16_terms}): {plan:?}"
            );
            assert_eq!(plan.replacements[0].composite_name, "rime.gemm");
            assert!(
                !plan.replacements[0].attrs.iter().any(|(k, _)| k == "hook"),
                "CM02 must decline hooking an epilogue that severs 8 private full-tile terms into DRAM (widen={widen_bf16_terms}): {plan:?}"
            );
        }
        //     (h) Severed private loop-fusable producers (`gather`, `dynamic-slice`, `pad`,
        //         `reverse`, non-identity `Slice`, multi-input `Concatenate`, `Iota`) must count
        //         as severed sides instead of crediting an eliminated kernel launch, while
        //         direct parameters and zero-copy views (identity `Slice`, 1-nonempty-input
        //         `Concatenate`) still fuse under the cost gate.
        for (kind, expect_hooked) in [
            ("gather", false),
            ("dynamic-slice", false),
            ("pad", false),
            ("reverse", false),
            ("slice", false),
            ("concat", false),
            ("iota", false),
            ("identity_slice_over_gather", false),
            ("identity_slice", true),
            ("singleton_concat", true),
            ("param", true),
        ] {
            let mut g = Graph::default();
            let (_, low) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 32])]);
            let (_, b_m) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [32, 256])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![low[0], b_m[0]],
                vec![Shape::new(Dtype::F32, [128, 256])],
            );
            let mut next_param = 2u32;
            let mut make_side = |g: &mut Graph| -> ValueId {
                let mut param = |dims: &[u64], dt: Dtype| {
                    let id = next_param;
                    next_param += 1;
                    g.push_node(Op::Parameter(id), vec![], vec![Shape::new(dt, dims)]).1[0]
                };
                match kind {
                    "gather" => {
                        let tbl = param(&[4, 256], Dtype::F32);
                        let idx = param(&[128], Dtype::S32);
                        let raw = g.push_node(
                            Op::Opaque { opcode: "gather".into() },
                            vec![tbl, idx],
                            vec![Shape::new(Dtype::F32, [128, 1, 256])],
                        ).1[0];
                        g.push_node(Op::Reshape, vec![raw], vec![Shape::new(Dtype::F32, [128, 256])]).1[0]
                    }
                    "dynamic-slice" | "pad" | "reverse" => {
                        let src = param(&[128, 256], Dtype::F32);
                        g.push_node(
                            Op::Opaque { opcode: kind.into() },
                            vec![src],
                            vec![Shape::new(Dtype::F32, [128, 256])],
                        ).1[0]
                    }
                    "slice" => {
                        let src = param(&[256, 256], Dtype::F32);
                        g.push_node(
                            Op::Slice { starts: vec![0, 0], limits: vec![128, 256], strides: vec![1, 1] },
                            vec![src],
                            vec![Shape::new(Dtype::F32, [128, 256])],
                        ).1[0]
                    }
                    "concat" => {
                        let p0 = param(&[64, 256], Dtype::F32);
                        let p1 = param(&[64, 256], Dtype::F32);
                        g.push_node(
                            Op::Concatenate { dim: 0 },
                            vec![p0, p1],
                            vec![Shape::new(Dtype::F32, [128, 256])],
                        ).1[0]
                    }
                    "iota" => g.push_node(Op::Iota { dim: 0 }, vec![], vec![Shape::new(Dtype::F32, [128, 256])]).1[0],
                    "identity_slice_over_gather" => {
                        let tbl = param(&[4, 256], Dtype::F32);
                        let idx = param(&[128], Dtype::S32);
                        let raw = g.push_node(
                            Op::Opaque { opcode: "gather".into() },
                            vec![tbl, idx],
                            vec![Shape::new(Dtype::F32, [128, 256])],
                        ).1[0];
                        g.push_node(
                            Op::Slice { starts: vec![0, 0], limits: vec![128, 256], strides: vec![1, 1] },
                            vec![raw],
                            vec![Shape::new(Dtype::F32, [128, 256])],
                        ).1[0]
                    }
                    "identity_slice" => {
                        let src = param(&[128, 256], Dtype::F32);
                        g.push_node(
                            Op::Slice { starts: vec![0, 0], limits: vec![128, 256], strides: vec![1, 1] },
                            vec![src],
                            vec![Shape::new(Dtype::F32, [128, 256])],
                        ).1[0]
                    }
                    "singleton_concat" => {
                        let empty = param(&[0, 256], Dtype::F32);
                        let src = param(&[128, 256], Dtype::F32);
                        g.push_node(
                            Op::Concatenate { dim: 0 },
                            vec![empty, src],
                            vec![Shape::new(Dtype::F32, [128, 256])],
                        ).1[0]
                    }
                    "param" => param(&[128, 256], Dtype::F32),
                    _ => unreachable!(),
                }
            };
            let s0 = make_side(&mut g);
            let s1 = make_side(&mut g);
            let (_, add0) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], s0], vec![Shape::new(Dtype::F32, [128, 256])]);
            let (_, add1) = g.push_node(Op::Binary(BinaryOp::Add), vec![add0[0], s1], vec![Shape::new(Dtype::F32, [128, 256])]);
            let (_, out) = g.push_node(Op::Convert, vec![add1[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            g.outputs = vec![out[0]];
            // Non-vacuous check: ungated rewrite always attaches the epilogue hook.
            assert_ungated_hooks_gemm(&g, &format!("kind={kind}"));
            let plan = rewrite_graph(&g, sm103_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "kind={kind}: {plan:?}");
            let has_hook = plan.replacements[0].attrs.iter().any(|(k, _)| k == "hook");
            assert_eq!(
                has_hook, expect_hooked,
                "cost-gated epilogue hooking mismatch for kind={kind}: {plan:?}"
            );
        }
    }

    #[test]
    fn row_hook_fusion_covers_gated_read_bwd_forward_epilogues_and_stream_mix_squares() {
        let facts = sm103_facts();

        // 1. `rime.gated_read(backward=true)` absorbs parted stream-cotangent sum into `hook=` + `hook_outs=`.
        {
            let mut g = Graph::default();
            let (_, up) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 256])]);
            let (_, streams) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 256])]);
            let (_, d_read) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
            let (_, d_res) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 4, 256])]);
            let (_, gr) = g.push_node(
                Op::Composite {
                    name: "rime.gated_read".into(),
                    version: 1,
                    attrs: vec![
                        ("ways".into(), AttrVal::I64(4)),
                        ("backward".into(), AttrVal::Bool(true)),
                        ("run_cols".into(), AttrVal::I64(16)),
                    ],
                },
                vec![up[0], streams[0], d_read[0]],
                vec![
                    Shape::new(Dtype::Bf16, [64, 4 * 256]),
                    Shape::new(Dtype::Bf16, [64, 4 * 256]),
                ],
            );
            let (_, ds_3d) = g.push_node(Op::Reshape, vec![gr[1]], vec![Shape::new(Dtype::Bf16, [64, 4, 256])]);
            let (_, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![ds_3d[0], d_res[0]], vec![Shape::new(Dtype::Bf16, [64, 4, 256])]);
            g.outputs = vec![gr[0], sum[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.gated_read");
            assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
            assert!(rep.attrs.iter().any(|(k, v)| k == "hook_outs" && *v == AttrVal::Str("parted".into())));
            assert_eq!(rep.results.len(), 2);
            assert_eq!(rep.results[0].value, Some(gr[0]));
            assert_eq!(rep.results[1].value, Some(sum[0]));
        }

        // 2. `rime.row_norm_fwd` and `rime.mhc_collapsed_norm(backward=false)` absorb elementwise epilogues
        //    while preserving the BF16 rounding site of `y`.
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [512])]);
            let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [512])]);
            let (_, rn) = g.push_node(
                Op::Composite {
                    name: "rime.row_norm_fwd".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("rmsnorm".into())),
                        ("has_weight".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![x[0], w[0]],
                vec![Shape::new(Dtype::Bf16, [64, 512]), Shape::new(Dtype::F32, [64])],
            );
            let (_, y_f32) = g.push_node(Op::Convert, vec![rn[0]], vec![Shape::new(Dtype::F32, [64, 512])]);
            let (_, b_bc) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![bias[0]], vec![Shape::new(Dtype::F32, [64, 512])]);
            let (_, out) = g.push_node(Op::Binary(BinaryOp::Add), vec![y_f32[0], b_bc[0]], vec![Shape::new(Dtype::F32, [64, 512])]);
            g.outputs = vec![out[0], rn[1]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.row_norm_fwd");
            let hook_str = rep.attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
                ("hook", AttrVal::Str(s)) => Some(s.as_str()),
                _ => None,
            }).expect("row_norm_fwd should receive hook=");
            assert!(hook_str.contains("bf16"), "hook must preserve BF16 seed rounding site: {hook_str}");
            assert_eq!(rep.results[0].value, Some(out[0]));
        }

        let push_mhc_fwd = |g: &mut Graph,
                            ops: Vec<ValueId>,
                            dt: Dtype,
                            rows: u64,
                            cols: u64,
                            extra_attrs: &[(&str, AttrVal)]|
         -> Vec<ValueId> {
            let mut attrs = vec![
                ("streams".into(), AttrVal::I64(4)),
                ("backward".into(), AttrVal::Bool(false)),
                ("has_weight".into(), AttrVal::Bool(true)),
            ];
            for (k, v) in extra_attrs {
                attrs.push(((*k).into(), v.clone()));
            }
            g.push_node(
                Op::Composite { name: "rime.mhc_collapsed_norm".into(), version: 1, attrs },
                ops,
                vec![
                    Shape::new(dt, [rows, cols]),
                    Shape::new(dt, [rows, cols]),
                    Shape::new(Dtype::F32, [rows]),
                ],
            )
            .1
        };

        {
            let mut g = Graph::default();
            let (_, st) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 512])]);
            let (_, pre) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [64, 4])]);
            let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [512])]);
            let (_, side) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [64, 512])]);
            let mhc = push_mhc_fwd(&mut g, vec![st[0], pre[0], w[0]], Dtype::Bf16, 64, 512, &[]);
            let (_, y_f32) = g.push_node(Op::Convert, vec![mhc[0]], vec![Shape::new(Dtype::F32, [64, 512])]);
            let (_, out) = g.push_node(Op::Binary(BinaryOp::Add), vec![y_f32[0], side[0]], vec![Shape::new(Dtype::F32, [64, 512])]);
            g.outputs = vec![out[0], mhc[1], mhc[2]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.mhc_collapsed_norm");
            assert!(rep.attrs.iter().any(|(k, _)| k == "epilogue_hook"));
            assert_eq!(rep.results[0].value, Some(out[0]));
        }

        // 2b. `rime.mhc_collapsed_norm` `formed=` fusion: parted elementwise (with explicit
        //     `io_dtype` preservation for mixed F32 weight), JAX-style `jnp.stack`/`Concatenate`
        //     composed with forward `epilogue_hook=`, weightless `has_weight=false`, backward
        //     `formed=` + parted `hook=`/`hook_outs=`, and negative controls (escaping streams,
        //     pure-reshape-only, `after_cast` dtype-changing epilogue fallback, duplicate attrs).
        {
            // Forward parted elementwise `formed=` + mixed F32 weight -> pins `io_dtype="bf16"`.
            let mut g = Graph::default();
            let (_, prev) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 512])]);
            let (_, delta) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 512])]);
            let (_, scale) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [64, 4])]);
            let (_, pre) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [64, 4])]);
            let (_, w) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::F32, [512])]);
            let (_, p4) = g.push_node(Op::Reshape, vec![prev[0]], vec![Shape::new(Dtype::Bf16, [64, 4, 512])]);
            let (_, d4) = g.push_node(Op::Reshape, vec![delta[0]], vec![Shape::new(Dtype::Bf16, [64, 4, 512])]);
            let (_, p_f) = g.push_node(Op::Convert, vec![p4[0]], vec![Shape::new(Dtype::F32, [64, 4, 512])]);
            let (_, d_f) = g.push_node(Op::Convert, vec![d4[0]], vec![Shape::new(Dtype::F32, [64, 4, 512])]);
            let (_, sc_bc) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![scale[0]], vec![Shape::new(Dtype::F32, [64, 4, 512])]);
            let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![d_f[0], sc_bc[0]], vec![Shape::new(Dtype::F32, [64, 4, 512])]);
            let (_, sum_f) = g.push_node(Op::Binary(BinaryOp::Add), vec![p_f[0], scaled[0]], vec![Shape::new(Dtype::F32, [64, 4, 512])]);
            let (_, sum_bf) = g.push_node(Op::Convert, vec![sum_f[0]], vec![Shape::new(Dtype::Bf16, [64, 4, 512])]);
            let (_, st_flat) = g.push_node(Op::Reshape, vec![sum_bf[0]], vec![Shape::new(Dtype::Bf16, [64, 4 * 512])]);
            let mhc = push_mhc_fwd(&mut g, vec![st_flat[0], pre[0], w[0]], Dtype::Bf16, 64, 512, &[]);
            g.outputs = vec![mhc[0], mhc[1], mhc[2]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("expected 1 formed mhc_collapsed_norm") };
            assert!(rep.attrs.iter().any(|(k, _)| k == "formed"));
            assert!(rep.attrs.iter().any(|(k, v)| k == "io_dtype" && *v == AttrVal::Str("bf16".into())));
            assert_eq!(rep.operands[0].value, Some(pre[0]));
            assert_eq!(rep.operands[1].value, Some(w[0]));
            assert_eq!(rep.replaced_nodes.len(), 10);
        }
        {
            // Value-level broadcast classification witness (`R = S = 4`):
            // `scale[4, 1] -> Reshape([1, 4]) -> Broadcast(dims=[0, 1]) -> [4, 4, 8]` must index
            // `scale[s]` (`row: Broadcast, col: Slot { at: s, count: 4 }`), NOT `scale[r]` (`ROW`).
            use rime_ptx::codegen::hooks::{Axis, Binary, Node as HookNode, Program as HookProgram};
            let (rows, streams, cols) = (4usize, 4usize, 8usize);
            let mut g = Graph::default();
            let prev = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::F32, [4, 4, 8])]).1[0];
            let scale = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [4, 1])]).1[0];
            let pre = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [4, 4])]).1[0];
            let w = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [8])]).1[0];
            let sc_14 = g.push_node(Op::Reshape, vec![scale], vec![Shape::new(Dtype::F32, [1, 4])]).1[0];
            let sc_bc = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![sc_14], vec![Shape::new(Dtype::F32, [4, 4, 8])]).1[0];
            let mul = g.push_node(Op::Binary(BinaryOp::Mul), vec![prev, sc_bc], vec![Shape::new(Dtype::F32, [4, 4, 8])]).1[0];
            let flat = g.push_node(Op::Reshape, vec![mul], vec![Shape::new(Dtype::F32, [4, 32])]).1[0];
            let mhc = push_mhc_fwd(&mut g, vec![flat, pre, w], Dtype::F32, 4, 8, &[]);
            g.outputs = vec![mhc[0], mhc[1], mhc[2]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("expected 1 formed replacement") };
            let formed_str = rep
                .attrs
                .iter()
                .find_map(|(k, v)| match (k.as_str(), v) {
                    ("formed", AttrVal::Str(s)) => Some(s.as_str()),
                    _ => None,
                })
                .expect("formed attr");
            let prog = HookProgram::parse(formed_str).expect("valid formed program");
            let formed_ops = &rep.operands[2..];
            assert_eq!(formed_ops.len(), prog.sides().len());

            // Evaluate the emitted `formed` program over concrete `prev` and `scale = [1, 2, 3, 4]`.
            let prev_vals: Vec<f32> = (0..rows * streams * cols).map(|i| (i + 1) as f32).collect();
            let scale_vals: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
            for r in 0..rows {
                for c in 0..cols {
                    let mut vals: Vec<f32> = Vec::with_capacity(prog.nodes().len());
                    for node in prog.nodes() {
                        let v = match *node {
                            HookNode::Side(si) => {
                                let side = prog.sides()[usize::from(si)];
                                let val_id = formed_ops[usize::from(si)].value.unwrap();
                                match (val_id, side.index.row, side.index.col) {
                                    (id, Axis::Block(1), Axis::Part { at, count }) if id == prev && count == 4 => {
                                        prev_vals[(r * streams + usize::from(at)) * cols + c]
                                    }
                                    (id, Axis::Broadcast, Axis::Slot { at, count }) if id == scale && count == 4 => {
                                        scale_vals[usize::from(at)]
                                    }
                                    other => panic!("unexpected side indexing (row/stream swap?): {other:?}"),
                                }
                            }
                            HookNode::Binary(Binary::Mul, a, b) => vals[a.index()] * vals[b.index()],
                            other => panic!("unexpected formed node {other:?}"),
                        };
                        vals.push(v);
                    }
                    for s in 0..streams {
                        let got = vals[prog.outputs()[s].value.index()];
                        let want = prev_vals[(r * streams + s) * cols + c] * scale_vals[s];
                        assert_eq!(got, want, "value mismatch at (r={r}, s={s}, c={c})");
                    }
                }
            }
        }
        {
            // Forward `jnp.stack` (`Concatenate`) `formed=` composed with downstream `epilogue_hook=`.
            let mut g = Graph::default();
            let s0 = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]).1[0];
            let s1 = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]).1[0];
            let s2 = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]).1[0];
            let s3 = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]).1[0];
            let pre = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::F32, [64, 4])]).1[0];
            let w = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(Dtype::Bf16, [512])]).1[0];
            let ep_s = g.push_node(Op::Parameter(6), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]).1[0];
            let rs: Vec<_> = [s0, s1, s2, s3]
                .into_iter()
                .map(|s| g.push_node(Op::Reshape, vec![s], vec![Shape::new(Dtype::Bf16, [64, 1, 512])]).1[0])
                .collect();
            let (_, cat) = g.push_node(Op::Concatenate { dim: 1 }, rs, vec![Shape::new(Dtype::Bf16, [64, 4, 512])]);
            let (_, flat) = g.push_node(Op::Reshape, vec![cat[0]], vec![Shape::new(Dtype::Bf16, [64, 4 * 512])]);
            let mhc = push_mhc_fwd(&mut g, vec![flat[0], pre, w], Dtype::Bf16, 64, 512, &[]);
            let (_, out) = g.push_node(Op::Binary(BinaryOp::Add), vec![mhc[0], ep_s], vec![Shape::new(Dtype::Bf16, [64, 512])]);
            g.outputs = vec![out[0], mhc[1], mhc[2]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("expected 1 concat formed + epilogue replacement") };
            assert!(rep.attrs.iter().any(|(k, _)| k == "formed"));
            assert!(rep.attrs.iter().any(|(k, _)| k == "epilogue_hook"));
            assert_eq!(
                rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                vec![Some(pre), Some(w), Some(s0), Some(s1), Some(s2), Some(s3), Some(ep_s)]
            );
            assert_eq!(rep.replaced_nodes.len(), 8);

            // Outer `admit` rejecting combined `formed + epilogue_hook` must fall back to
            // single-arm `formed` without calling `admit` more than once per unique candidate.
            let seen_calls = std::cell::RefCell::new(Vec::<(bool, bool)>::new());
            let fallback_plan = rewrite_graph_with_admission(&g, facts, &RewriteOptions::default(), |cand| {
                let f = cand.attrs.iter().any(|(k, _)| k == "formed");
                let e = cand.attrs.iter().any(|(k, _)| k == "epilogue_hook");
                seen_calls.borrow_mut().push((f, e));
                !(f && e)
            });
            let [fb_rep] = &fallback_plan.replacements[..] else {
                panic!("expected single-arm formed fallback when outer admit rejects combined");
            };
            assert!(fb_rep.attrs.iter().any(|(k, _)| k == "formed"));
            assert!(!fb_rep.attrs.iter().any(|(k, _)| k == "epilogue_hook"));
            assert_eq!(seen_calls.into_inner(), vec![(true, true), (true, false)]);
        }
        {
            // Negative controls: escaping streams, pure-reshape-only streams, duplicate attrs,
            // and `after_cast=true` with F32-widening epilogue (drops epilogue, keeps `formed=`).
            for case in ["escaping", "pure_reshape", "dup_attr", "after_cast_fallback"] {
                let mut g = Graph::default();
                let p0 = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 4, 512])]).1[0];
                let p1 = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 4, 512])]).1[0];
                let pre = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [64, 4])]).1[0];
                let w = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [512])]).1[0];
                let st_src = if case == "pure_reshape" {
                    p0
                } else {
                    g.push_node(Op::Binary(BinaryOp::Add), vec![p0, p1], vec![Shape::new(Dtype::Bf16, [64, 4, 512])]).1[0]
                };
                let st = g.push_node(Op::Reshape, vec![st_src], vec![Shape::new(Dtype::Bf16, [64, 4 * 512])]).1[0];
                let extra: Vec<(&str, AttrVal)> = match case {
                    "dup_attr" => vec![("streams", AttrVal::I64(4))],
                    "after_cast_fallback" => vec![("after_cast", AttrVal::Bool(true))],
                    _ => Vec::new(),
                };
                let mhc = push_mhc_fwd(&mut g, vec![st, pre, w], Dtype::Bf16, 64, 512, &extra);
                if case == "after_cast_fallback" {
                    let side = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::F32, [64, 512])]).1[0];
                    let y32 = g.push_node(Op::Convert, vec![mhc[0]], vec![Shape::new(Dtype::F32, [64, 512])]).1[0];
                    let out = g.push_node(Op::Binary(BinaryOp::Add), vec![y32, side], vec![Shape::new(Dtype::F32, [64, 512])]).1[0];
                    g.outputs = vec![out, mhc[1], mhc[2]];
                } else if case == "escaping" {
                    g.outputs = vec![mhc[0], mhc[1], mhc[2], st];
                } else {
                    g.outputs = vec![mhc[0], mhc[1], mhc[2]];
                }
                let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
                if case == "after_cast_fallback" {
                    let [rep] = &plan.replacements[..] else { panic!("after_cast_fallback should still fuse formed") };
                    assert!(rep.attrs.iter().any(|(k, _)| k == "formed"));
                    assert!(!rep.attrs.iter().any(|(k, _)| k == "epilogue_hook"));
                } else {
                    assert!(plan.replacements.is_empty(), "{case}: unexpected {:?}", plan.replacements);
                }
            }
        }

        // 3. Hyper-connection write (`rime.mhc_stream_mix`) + next-site `stream_mixes` sum-of-squares,
        //    with `flat = convert(reshape(out), f32)` SHARED by an external consumer (e.g. `dot(flat, fn.T)`).
        {
            let mut g = Graph::default();
            let (_, lanes) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 512])]);
            let (_, mix) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [64, 16])]);
            let (_, rate) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [64, 4])]);
            let (_, branch) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 512])]);
            let (_, fn_w) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::F32, [4 * 512, 24])]);
            let (_, sm) = g.push_node(
                Op::Composite {
                    name: "rime.mhc_stream_mix".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("mhc_residual_mix".into())),
                        ("streams".into(), AttrVal::I64(4)),
                        ("backward".into(), AttrVal::Bool(false)),
                    ],
                },
                vec![lanes[0], mix[0], rate[0], branch[0]],
                vec![Shape::new(Dtype::Bf16, [64, 4 * 512])],
            );
            let (_, r3) = g.push_node(Op::Reshape, vec![sm[0]], vec![Shape::new(Dtype::Bf16, [8, 8, 4 * 512])]);
            let (_, wide) = g.push_node(Op::Convert, vec![r3[0]], vec![Shape::new(Dtype::F32, [8, 8, 4 * 512])]);
            let (_, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![wide[0], wide[0]], vec![Shape::new(Dtype::F32, [8, 8, 4 * 512])]);
            let (_, red) = g.push_node(
                Op::Reduce { kind: ReduceKind::Sum, dims: vec![2] },
                vec![sq[0]],
                vec![Shape::new(Dtype::F32, [8, 8])],
            );
            // Shared consumer reading `wide` (`stream_mixes` dot) forces `r3` & `wide` to stay alive!
            let (_, dots) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
                vec![wide[0], fn_w[0]],
                vec![Shape::new(Dtype::F32, [8, 8, 24])],
            );
            g.outputs = vec![sm[0], red[0], dots[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.mhc_stream_mix");
            assert!(rep.attrs.iter().any(|(k, v)| k == "emit_squares" && *v == AttrVal::Bool(true)));
            assert_eq!(rep.results.len(), 2);
            assert_eq!(rep.results[0].value, Some(sm[0]));
            assert_eq!(rep.results[1].value, Some(red[0]));
            assert_eq!(rep.replaced_nodes.len(), 3, "shared reshape+convert must stay alive for dot");
        }
    }

    #[test]
    fn batched_dot_and_global_region_ranking() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).unwrap();

        // 1a. FP32-output batched 3D dot (`[4, 64, 128] @ [4, 128, 128]^T`) + FP32 residual add
        //     fuses into `rime.batched_gemm(epilogue="residual")` with exact FP32 semantics.
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 128, 128])]);
            let (_, res) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [4, 64, 128])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![0],
                    rhs_batch: vec![0],
                    lhs_contract: vec![2],
                    rhs_contract: vec![2],
                }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::F32, [4, 64, 128])],
            );
            let (_, added) = g.push_node(
                Op::Binary(BinaryOp::Add),
                vec![dot[0], res[0]],
                vec![Shape::new(Dtype::F32, [4, 64, 128])],
            );
            g.outputs = vec![added[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.batched_gemm");
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("residual".into())));
            assert_eq!(rep.operands.len(), 3);
            assert_eq!(rep.results.len(), 1);
            assert_eq!(rep.results[0].value, Some(added[0]));
            assert_eq!(rep.replaced_nodes.len(), 2);
        }

        // 1b. BF16 cancellation witness: `bf16(1 + 2^-9) + (-1)` equals `0`, whereas folding the
        //     BF16 residual into `rime.batched_gemm`'s FP32 accumulator before cast gives `2^-9`.
        //     The rewrite must preserve seed rounding by keeping the BF16 add outside (`epilogue="plain"`).
        {
            let round_bf16 = |x: f32| -> f32 {
                let bits = x.to_bits();
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
                f32::from_bits(rounded)
            };
            let acc = 1.0f32 + 2.0f32.powi(-9);
            let res_v = -1.0f32;
            let graph_val = round_bf16(round_bf16(acc) + res_v);
            let fused_fp32_val = round_bf16(acc + res_v);
            assert_eq!(graph_val, 0.0);
            assert_eq!(fused_fp32_val, 2.0f32.powi(-9));

            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 128, 128])]);
            let (_, res) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![0],
                    rhs_batch: vec![0],
                    lhs_contract: vec![2],
                    rhs_contract: vec![2],
                }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::Bf16, [4, 64, 128])],
            );
            let (add_id, added) = g.push_node(
                Op::Binary(BinaryOp::Add),
                vec![dot[0], res[0]],
                vec![Shape::new(Dtype::Bf16, [4, 64, 128])],
            );
            g.outputs = vec![added[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.batched_gemm");
            assert!(
                rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("plain".into())),
                "BF16 batched residual must not fold into unrounded FP32 epilogue: {:?}",
                rep.attrs
            );
            assert!(!rep.replaced_nodes.contains(&add_id));
            assert_eq!(rep.results[0].value, Some(dot[0]));
        }

        // 2. Multi-dim batched plain dot (`[2, 3, 64, 128] @ [2, 3, 96, 128]^T`) flattens batch=6 into `rime.batched_gemm`.
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 96, 128])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![0, 1],
                    rhs_batch: vec![0, 1],
                    lhs_contract: vec![3],
                    rhs_contract: vec![3],
                }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::Bf16, [2, 3, 64, 96])],
            );
            g.outputs = vec![dot[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.batched_gemm");
            assert_eq!(rep.operands[0].composite_dims, vec![6, 64, 128]);
            assert_eq!(rep.operands[1].composite_dims, vec![6, 96, 128]);
            assert_eq!(rep.results[0].composite_dims, vec![6, 64, 96]);
        }

        // 2b. Multi-dim K-major batched dot (`[2, 3, 128, 64]^T @ [2, 3, 128, 96]`) maps to
        //     `rime.batched_gemm(a_layout="km", b_layout="kn")` with zero transposes.
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 128, 64])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 128, 96])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![0, 1],
                    rhs_batch: vec![0, 1],
                    lhs_contract: vec![2],
                    rhs_contract: vec![2],
                }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::Bf16, [2, 3, 64, 96])],
            );
            g.outputs = vec![dot[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.batched_gemm");
            assert_eq!(rep.operands[0].composite_dims, vec![6, 128, 64]);
            assert_eq!(rep.operands[1].composite_dims, vec![6, 128, 96]);
            assert_eq!(rep.results[0].composite_dims, vec![6, 64, 96]);
            assert!(rep.attrs.iter().any(|(k, v)| k == "a_layout" && *v == AttrVal::Str("km".into())));
            assert!(rep.attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("kn".into())));
        }

        // 2c. Symmetric batched self-dots (`X^T @ X` and `X @ X^T`) map to 1-operand `rime.syrk`,
        //     while non-symmetric `X @ X` stays `rime.batched_gemm`.
        for (dims, contract, expect_name, expect_km) in [
            ([2u64, 3, 128, 64], (2usize, 2usize), "rime.syrk", true),
            ([2, 3, 64, 128], (3, 3), "rime.syrk", false),
            ([2, 3, 64, 64], (3, 2), "rime.batched_gemm", false),
        ] {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, dims)]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![0, 1],
                    rhs_batch: vec![0, 1],
                    lhs_contract: vec![contract.0],
                    rhs_contract: vec![contract.1],
                }),
                vec![x[0], x[0]],
                vec![Shape::new(Dtype::F32, [2, 3, 64, 64])],
            );
            g.outputs = vec![dot[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, expect_name);
            if expect_name == "rime.syrk" {
                assert_eq!(rep.operands.len(), 1);
                assert_eq!(
                    rep.attrs.iter().any(|(k, v)| k == "a_layout" && *v == AttrVal::Str("km".into())),
                    expect_km
                );
            }
        }

        // 2d. Batched `Bias` (including bitcast/reshape stripping & unit-batch `[N]`),
        //     `BiasResidualAdd` (F32 & single-rounding BF16), and negative `(dot + res) + bias`
        //     ordering control that must NOT misassociate into `BiasResidualAdd`.
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 96, 128])]);
            let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [96])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::F32, [1, 64, 96])],
            );
            let (_, bbc) = g.push_node(Op::Broadcast { dims: vec![2] }, vec![bias[0]], vec![Shape::new(Dtype::F32, [1, 64, 96])]);
            let (_, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bbc[0]], vec![Shape::new(Dtype::F32, [1, 64, 96])]);
            g.outputs = vec![sum[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("expected 1 unit-batch bias replacement") };
            assert_eq!(rep.composite_name, "rime.batched_gemm");
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("bias".into())));
            assert_eq!(rep.operands[2].value, Some(bias[0]));
            assert_eq!(rep.operands[2].composite_dims, vec![1, 96]);
            assert_eq!(rep.replaced_nodes.len(), 3);
        }
        {
            // `(dot + res) + broadcast(bias)` must stay `residual` + outside bias add (FP add non-associative).
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 96, 128])]);
            let (_, res) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            let (_, bias) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [4, 96])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::F32, [4, 64, 96])],
            );
            let (_, add_res) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], res[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            let (_, bbc) = g.push_node(Op::Broadcast { dims: vec![0, 2] }, vec![bias[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            let (bias_add_id, out) = g.push_node(Op::Binary(BinaryOp::Add), vec![add_res[0], bbc[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            g.outputs = vec![out[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("expected 1 replacement") };
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("residual".into())));
            assert!(!rep.replaced_nodes.contains(&bias_add_id));
            assert_eq!(rep.results[0].value, Some(add_res[0]));
        }
        {
            // Shared broadcast used as BOTH bias and residual must NOT delete the broadcast node.
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 96, 128])]);
            let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [4, 96])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::F32, [4, 64, 96])],
            );
            let (bbc_id, bbc) = g.push_node(Op::Broadcast { dims: vec![0, 2] }, vec![bias[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            let (_, add1) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bbc[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            let (_, add2) = g.push_node(Op::Binary(BinaryOp::Add), vec![add1[0], bbc[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            g.outputs = vec![add2[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("expected 1 BiasResidualAdd replacement") };
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("bias_residual".into())));
            assert!(!rep.replaced_nodes.contains(&bbc_id), "broadcast feeding residual operand must stay live");
            assert_eq!(rep.operands[2].value, Some(bias[0]));
            assert_eq!(rep.operands[3].value, Some(bbc[0]));
        }
        {
            // Two-batch-axis `Dot` with a malformed flattened result shape must decline cleanly
            // without panicking when `match_batched_bias` checks `[batch..., M, N]`.
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [2, 3, 96, 128])]);
            let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [6, 96])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0, 1], rhs_batch: vec![0, 1], lhs_contract: vec![3], rhs_contract: vec![3] }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::F32, [6, 64, 96])],
            );
            let (_, bbc) = g.push_node(Op::Broadcast { dims: vec![0, 2] }, vec![bias[0]], vec![Shape::new(Dtype::F32, [6, 64, 96])]);
            let (_, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bbc[0]], vec![Shape::new(Dtype::F32, [6, 64, 96])]);
            g.outputs = vec![sum[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert!(plan.replacements.is_empty(), "flattened multi-batch Dot result must decline cleanly");
        }

        // 2e. Activations (`UnaryOp::Silu`, `GeluTanh`, `ReluSq` = `Max(x, 0)^2`) + `accumulate=true`
        //     with dead vs reshaped-parameter/non-materialized/aliased-input `inplace` guards, plus
        //     negative control ensuring expanded `x * sigmoid(x)` is NOT rewritten to `epilogue="silu"`.
        for (kind, expect_ep) in [
            ("silu", "silu"),
            ("gelu", "gelu"),
            ("relu_sq", "relu_sq"),
        ] {
            for acc_kind in [
                "dead_inter",
                "reshaped_param",
                "singleton_tr_param",
                "same_dt_convert_param",
                "one_input_concat_param",
                "zero_pad_concat_param",
                "broadcast",
                "slice",
                "opaque",
            ] {
                let mut g = Graph::default();
                let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
                let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 96, 128])]);
                let (_, p_acc) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [2, 2, 64, 96])]);
                let acc = match acc_kind {
                    "dead_inter" => {
                        let (_, neg) = g.push_node(Op::Unary(UnaryOp::Neg), vec![p_acc[0]], vec![Shape::new(Dtype::F32, [2, 2, 64, 96])]);
                        g.push_node(Op::Reshape, vec![neg[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    "reshaped_param" => {
                        g.push_node(Op::Reshape, vec![p_acc[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    "singleton_tr_param" => {
                        let (_, p1) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [1, 4, 64, 96])]);
                        let (_, tr) = g.push_node(Op::Transpose { perm: vec![1, 0, 2, 3] }, vec![p1[0]], vec![Shape::new(Dtype::F32, [4, 1, 64, 96])]);
                        g.push_node(Op::Reshape, vec![tr[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    "same_dt_convert_param" => {
                        let (_, r) = g.push_node(Op::Reshape, vec![p_acc[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
                        g.push_node(Op::Convert, vec![r[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    "one_input_concat_param" => {
                        let (_, r) = g.push_node(Op::Reshape, vec![p_acc[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
                        g.push_node(Op::Concatenate { dim: 0 }, vec![r[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    "zero_pad_concat_param" => {
                        let (_, empty) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [0, 64, 96])]);
                        let (_, r) = g.push_node(Op::Reshape, vec![p_acc[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
                        g.push_node(Op::Concatenate { dim: 0 }, vec![empty[0], r[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    "broadcast" => {
                        let (_, s) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [96])]);
                        g.push_node(Op::Broadcast { dims: vec![2] }, vec![s[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    "slice" => {
                        let (_, big) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [8, 64, 96])]);
                        let (_, neg) = g.push_node(Op::Unary(UnaryOp::Neg), vec![big[0]], vec![Shape::new(Dtype::F32, [8, 64, 96])]);
                        g.push_node(
                            Op::Slice { starts: vec![0, 0, 0], limits: vec![4, 64, 96], strides: vec![1, 1, 1] },
                            vec![neg[0]],
                            vec![Shape::new(Dtype::F32, [4, 64, 96])],
                        )
                        .1[0]
                    }
                    "opaque" => {
                        g.push_node(
                            Op::Opaque { opcode: "custom".into() },
                            vec![p_acc[0]],
                            vec![Shape::new(Dtype::F32, [4, 64, 96])],
                        )
                        .1[0]
                    }
                    _ => unreachable!(),
                };
                let (_, dot) = g.push_node(
                    Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
                    vec![a[0], b[0]],
                    vec![Shape::new(Dtype::F32, [4, 64, 96])],
                );
                let act = match kind {
                    "silu" => g.push_node(Op::Unary(UnaryOp::Silu), vec![dot[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0],
                    "gelu" => g.push_node(Op::Unary(UnaryOp::GeluTanh), vec![dot[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0],
                    "relu_sq" => {
                        let (_, c0) = g.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
                        let (_, c1) = g.push_node(Op::Reshape, vec![c0[0]], vec![Shape::new(Dtype::F32, [1])]);
                        let (_, z) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![c1[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
                        let (_, r) = g.push_node(Op::Binary(BinaryOp::Max), vec![dot[0], z[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
                        g.push_node(Op::Binary(BinaryOp::Mul), vec![r[0], r[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]).1[0]
                    }
                    _ => unreachable!(),
                };
                let (_, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![act, acc], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
                g.outputs = vec![sum[0]];
                let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
                let [rep] = &plan.replacements[..] else { panic!("{kind}/{acc_kind}: expected 1 replacement") };
                assert_eq!(rep.composite_name, "rime.batched_gemm");
                assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str(expect_ep.into())));
                assert!(rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
                assert_eq!(
                    rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)),
                    acc_kind == "dead_inter",
                    "{kind}/{acc_kind}: inplace must be true only for proven freshly-allocated dead intermediate"
                );
            }
        }
        {
            // Expanded `x * sigmoid(x)` must NOT rewrite to `epilogue="silu"` (`-inf * 0 = NaN` vs `+0`).
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 96, 128])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::F32, [4, 64, 96])],
            );
            let (sig_id, sig) = g.push_node(Op::Unary(UnaryOp::Sigmoid), vec![dot[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            let (mul_id, mul) = g.push_node(Op::Binary(BinaryOp::Mul), vec![dot[0], sig[0]], vec![Shape::new(Dtype::F32, [4, 64, 96])]);
            g.outputs = vec![mul[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("expected 1 plain batched_gemm replacement") };
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("plain".into())));
            assert!(!rep.replaced_nodes.contains(&sig_id) && !rep.replaced_nodes.contains(&mul_id));
        }

        // 2f. `rime.syrk` `accumulate=true` (out-of-place for parameter, aliased `X`, or identity
        //     transpose of `X`; in-place for proven dead intermediate).
        for (case, expect_inplace) in [
            ("param_acc", false),
            ("dead_acc", true),
            ("aliased_x", false),
            ("aliased_x_identity_tr", false),
        ] {
            let mut g = Graph::default();
            let (_, x_p) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]);
            let (_, x) = g.push_node(Op::Unary(UnaryOp::Neg), vec![x_p[0]], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
                vec![x[0], x[0]],
                vec![Shape::new(Dtype::F32, [4, 64, 64])],
            );
            let acc_bf = match case {
                "param_acc" => g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]).1[0],
                "dead_acc" => {
                    let (_, p1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]);
                    g.push_node(Op::Unary(UnaryOp::Neg), vec![p1[0]], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]).1[0]
                }
                "aliased_x" => x[0],
                "aliased_x_identity_tr" => {
                    g.push_node(Op::Transpose { perm: vec![0, 1, 2] }, vec![x[0]], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]).1[0]
                }
                _ => unreachable!(),
            };
            let (_, acc_f32) = g.push_node(Op::Convert, vec![acc_bf], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
            let (_, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], acc_f32[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
            let (_, out) = g.push_node(Op::Convert, vec![sum[0]], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]);
            g.outputs = vec![out[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            let [rep] = &plan.replacements[..] else { panic!("syrk {case}: expected 1 replacement") };
            assert_eq!(rep.composite_name, "rime.syrk");
            assert!(rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
            assert_eq!(
                rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)),
                expect_inplace,
                "syrk {case}: unexpected inplace flag {:?}",
                rep.attrs
            );
            assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(x[0]), Some(acc_bf)]);
        }

        // A private A prologue can save the input pass or cost more
        // than it saves in repeated operand staging. B always escapes.
        // Compare the admitted variants to the global winner.
        let mut decisions = HashSet::new();
        for n in [128, 256, 512, 1024, 2048, 4096, 8192] {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1024, 1024])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [n, 1024])]);
            let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [n])]);
            let (_, b_side) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [n, 1024])]);
            let (ax_id, ax) = g.push_node(Op::Unary(UnaryOp::Neg), vec![x[0]], vec![Shape::new(Dtype::Bf16, [1024, 1024])]);
            let (bw_id, bw) = g.push_node(Op::Binary(BinaryOp::Add), vec![w[0], b_side[0]], vec![Shape::new(Dtype::Bf16, [n, 1024])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![],
                    rhs_batch: vec![],
                    lhs_contract: vec![1],
                    rhs_contract: vec![1],
                }),
                vec![ax[0], bw[0]],
                vec![Shape::new(Dtype::Bf16, [1024, n])],
            );
            let (_, bcast) = g.push_node(
                Op::Broadcast { dims: vec![1] },
                vec![bias[0]],
                vec![Shape::new(Dtype::Bf16, [1024, n])],
            );
            let (_, out) = g.push_node(
                Op::Binary(BinaryOp::Add),
                vec![dot[0], bcast[0]],
                vec![Shape::new(Dtype::Bf16, [1024, n])],
            );
            g.outputs = vec![out[0], bw[0]];

            let choose = |a: bool, b: bool| {
                move |rep: &Replacement| {
                    let binds = |name: &str| rep.attrs.iter().any(|(key, _)| key == name);
                    binds("hook") && binds("prologue_a") == a && binds("prologue_b") == b
                }
            };
            let options = RewriteOptions::default();
            let ungated = RewriteOptions { use_cost_gate: false, ..options };
            let score = |a| {
                let gated = rewrite_graph_with_admission(&g, facts, &options, choose(a, false));
                if let [rep] = &gated.replacements[..] {
                    assert!(rep.estimated_saved_seconds > 0.0);
                    assert_eq!(rep.replaced_nodes.contains(&ax_id), a);
                    assert!(!rep.replaced_nodes.contains(&bw_id));
                    return Some(rep.estimated_saved_seconds);
                }
                assert!(gated.replacements.is_empty());
                let plan = rewrite_graph_with_admission(&g, facts, &ungated, choose(a, false));
                let [rep] = &plan.replacements[..] else { panic!("missing variant for N={n}, A={a}") };
                assert_eq!(rep.replaced_nodes.contains(&ax_id), a);
                assert!(!rep.replaced_nodes.contains(&bw_id));
                None
            };
            let (with_a, alone) = (score(true), score(false));
            let alone = alone.unwrap_or_else(|| panic!("expected admitted bare+bias for N={n}"));
            if let Some(s) = with_a {
                decisions.insert(s.total_cmp(&alone));
            }
            let best = rewrite_graph(&g, facts, &options);
            let [winner] = &best.replacements[..] else { panic!("expected a single product region") };
            assert_eq!(winner.composite_name, "rime.gemm");
            let prefer_a = with_a.is_some_and(|s| s > alone);
            assert!(choose(prefer_a, false)(winner));
            assert_eq!(winner.estimated_saved_seconds, with_a.map_or(alone, |s| s.max(alone)));
            assert_eq!(winner.replaced_nodes.contains(&ax_id), prefer_a);
            assert!(!winner.replaced_nodes.contains(&bw_id));

            // Replaying the escaping B side is legal, but the extra
            // reads cannot earn back a removed materialization.
            let both = choose(true, true);
            let gated = rewrite_graph_with_admission(&g, facts, &options, both);
            assert!(gated.replacements.is_empty());
            let all = rewrite_graph_with_admission(&g, facts, &ungated, both);
            assert_eq!(all.replacements.len(), 1);
        }
        assert!(decisions.contains(&std::cmp::Ordering::Greater));
        assert!(decisions.contains(&std::cmp::Ordering::Less));

        // 4. Kept-frontier prologue suffix: `h = neg(x)` escapes to graph outputs while
        //    `y = silu(h)` is private to `dot(y, W)`. Capture stops at `h`, fusing `silu` into
        //    `prologue_a` while keeping `neg` outside (single N-tile `n = 128`, no A replay,
        //    `m = 8192` so settle warps fill SMs instead of starving SFU on 8–16 CTAs).
        {
            let m = 8192;
            let n = 128;
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [m, 1024])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [n, 1024])]);
            let (neg_id, h) = g.push_node(Op::Unary(UnaryOp::Neg), vec![x[0]], vec![Shape::new(Dtype::Bf16, [m, 1024])]);
            let (silu_id, y) = g.push_node(Op::Unary(UnaryOp::Silu), vec![h[0]], vec![Shape::new(Dtype::Bf16, [m, 1024])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![],
                    rhs_batch: vec![],
                    lhs_contract: vec![1],
                    rhs_contract: vec![1],
                }),
                vec![y[0], w[0]],
                vec![Shape::new(Dtype::Bf16, [m, n])],
            );
            g.outputs = vec![dot[0], h[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.gemm");
            assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"), "private suffix silu(h) must fuse");
            assert!(rep.replaced_nodes.contains(&silu_id), "private silu must be claimed");
            assert!(!rep.replaced_nodes.contains(&neg_id), "escaping neg must stay unclaimed");
            assert_eq!(rep.operands[0].value, Some(h[0]), "prologue root must bind to kept frontier h");
        }
    }

    #[test]
    fn fuses_f32_master_b_kn_and_grouped_gmm_prologues_and_epilogues() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();

        // 1. Plain `rime.gemm` (`b_layout="kn"`) with `f32`-master B cast to BF16 fuses into `prologue_b`
        //    when CM02 proves net DRAM+launch savings (small-M where B is read once per tile).
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 2048])]);
            let (_, b_f32) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [2048, 4096])]);
            let (_, b_bf16) = g.push_node(Op::Convert, vec![b_f32[0]], vec![Shape::new(Dtype::Bf16, [2048, 4096])]);
            let (_, gemm) = g.push_node(
                Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), AttrVal::Str("kn".into())),
                        ("output_dtype".into(), AttrVal::Str("bf16".into())),
                    ],
                },
                vec![a[0], b_bf16[0]],
                vec![Shape::new(Dtype::Bf16, [64, 4096])],
            );
            g.outputs = vec![gemm[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "b_kn f32-master B should fuse: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.gemm");
            assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"), "{:?}", rep.attrs);
            assert_eq!(rep.operands[1].value, Some(b_f32[0]));
            assert_eq!(rep.operands[1].dtype, Dtype::F32);
        }

        // 2. Plain `rime.grouped_gmm` absorbs RMSNorm `x * inv * scale` prologue_a, f32-master W
        //    prologue_b, and SiLU epilogue hook in one Stage 5 replacement.
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [256, 512])]);
            let (_, inv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [256])]);
            let (_, scale) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [512])]);
            let (_, w_f32) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [4, 1024, 512])]);
            let (_, offsets) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::S32, [5])]);
            let (_, xf) = g.push_node(Op::Convert, vec![x[0]], vec![Shape::new(Dtype::F32, [256, 512])]);
            let (_, inv_bc) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![inv[0]], vec![Shape::new(Dtype::F32, [256, 512])]);
            let (_, sc_f) = g.push_node(Op::Convert, vec![scale[0]], vec![Shape::new(Dtype::F32, [512])]);
            let (_, sc_bc) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![sc_f[0]], vec![Shape::new(Dtype::F32, [256, 512])]);
            let (_, p1) = g.push_node(Op::Binary(BinaryOp::Mul), vec![xf[0], inv_bc[0]], vec![Shape::new(Dtype::F32, [256, 512])]);
            let (_, p2) = g.push_node(Op::Binary(BinaryOp::Mul), vec![p1[0], sc_bc[0]], vec![Shape::new(Dtype::F32, [256, 512])]);
            let (_, a_in) = g.push_node(Op::Convert, vec![p2[0]], vec![Shape::new(Dtype::Bf16, [256, 512])]);
            let (_, w_bf16) = g.push_node(Op::Convert, vec![w_f32[0]], vec![Shape::new(Dtype::Bf16, [4, 1024, 512])]);
            let (_, gmm) = g.push_node(
                Op::Composite {
                    name: "rime.grouped_gmm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                        ("output_dtype".into(), AttrVal::Str("bf16".into())),
                    ],
                },
                vec![a_in[0], w_bf16[0], offsets[0]],
                vec![Shape::new(Dtype::Bf16, [256, 1024])],
            );
            let (_, yf) = g.push_node(Op::Convert, vec![gmm[0]], vec![Shape::new(Dtype::F32, [256, 1024])]);
            let (_, sig) = g.push_node(Op::Unary(UnaryOp::Sigmoid), vec![yf[0]], vec![Shape::new(Dtype::F32, [256, 1024])]);
            let (_, silu) = g.push_node(Op::Binary(BinaryOp::Mul), vec![yf[0], sig[0]], vec![Shape::new(Dtype::F32, [256, 1024])]);
            let (_, out) = g.push_node(Op::Convert, vec![silu[0]], vec![Shape::new(Dtype::Bf16, [256, 1024])]);
            g.outputs = vec![out[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "grouped_gmm should fuse: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.grouped_gmm");
            assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"), "{:?}", rep.attrs);
            assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_b"), "{:?}", rep.attrs);
            assert!(rep.attrs.iter().any(|(k, _)| k == "hook"), "{:?}", rep.attrs);
            assert_eq!(rep.operands[0].value, Some(x[0]));
            assert_eq!(rep.operands[1].value, Some(w_f32[0]));
            assert_eq!(rep.operands[2].value, Some(offsets[0]));
            assert_eq!(rep.results[0].value, Some(out[0]));
        }

        // 3. Weight-only NVFP4 `rime.grouped_gmm` (32x2048x768, M=512 gathered) absorbs its
        //    trailing owed-scale * row_scale (gathered from reduce-window) -> bf16 epilogue on B300.
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 2048])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::U8, [32, 768, 1024])]);
            let (_, offsets) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::S32, [33])]);
            let (_, sfb) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::U8, [32, 768, 128])]);
            let (_, gath) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::S32, [512])]);
            let (_, tscale) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(Dtype::F32, [32])]);
            let (_, gid) = g.push_node(
                Op::Opaque { opcode: "reduce-window".into() },
                vec![offsets[0]],
                vec![Shape::new(Dtype::S32, [512])],
            );
            let (_, rsc) = g.push_node(
                Op::Opaque { opcode: "gather".into() },
                vec![tscale[0], gid[0]],
                vec![Shape::new(Dtype::F32, [512, 1])],
            );
            let (_, rsc_bc) = g.push_node(
                Op::Broadcast { dims: vec![0, 1] },
                vec![rsc[0]],
                vec![Shape::new(Dtype::F32, [512, 768])],
            );
            let (_, gmm) = g.push_node(
                Op::Composite {
                    name: "rime.grouped_gmm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                        ("scale_mode".into(), AttrVal::Str("nvfp4_w".into())),
                        ("output_dtype".into(), AttrVal::Str("f32".into())),
                        ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                    ],
                },
                vec![x[0], w[0], offsets[0], sfb[0], gath[0]],
                vec![Shape::new(Dtype::F32, [512, 768])],
            );
            let (_, c_inv) = g.push_node(
                Op::Constant(ScalarConst::F32((1.0f32 / 256.0).to_bits())),
                vec![],
                vec![Shape::new(Dtype::F32, [])],
            );
            let (_, c_inv_bc) = g.push_node(Op::Broadcast { dims: vec![] }, vec![c_inv[0]], vec![Shape::new(Dtype::F32, [512, 768])]);
            let (_, y0) = g.push_node(Op::Binary(BinaryOp::Mul), vec![gmm[0], c_inv_bc[0]], vec![Shape::new(Dtype::F32, [512, 768])]);
            let (_, y1) = g.push_node(Op::Binary(BinaryOp::Mul), vec![y0[0], rsc_bc[0]], vec![Shape::new(Dtype::F32, [512, 768])]);
            let (_, c_owed) = g.push_node(
                Op::Constant(ScalarConst::F32(256.0f32.to_bits())),
                vec![],
                vec![Shape::new(Dtype::F32, [])],
            );
            let (_, c_owed_bc) = g.push_node(Op::Broadcast { dims: vec![] }, vec![c_owed[0]], vec![Shape::new(Dtype::F32, [512, 768])]);
            let (_, y2) = g.push_node(Op::Binary(BinaryOp::Mul), vec![y1[0], c_owed_bc[0]], vec![Shape::new(Dtype::F32, [512, 768])]);
            let (_, out) = g.push_node(Op::Convert, vec![y2[0]], vec![Shape::new(Dtype::Bf16, [512, 768])]);
            g.outputs = vec![out[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "B300 nvfp4_w 32x2048x768 must fuse owed-scale->bf16 epilogue: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.grouped_gmm");
            assert!(rep.attrs.iter().any(|(k, _)| k == "hook"), "{:?}", rep.attrs);
            assert_eq!(rep.results[0].value, Some(out[0]));
        }
    }

    #[test]
    fn stage5_preserves_decode_bare_dots_and_omits_value_dim_on_three_operand_mla_attention() {
        let facts = sm103_facts();

        // 1. Bare 1..=16-row decode Op::Dot (no prologue/epilogue hooks) must NOT be hijacked away
        //    from the per-site best-reference decode route (cuBLASLt/XLA).
        for decode_rows in [1u64, 8, 16] {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [decode_rows, 2048])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [2048, 4096])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![a[0], b[0]],
                vec![Shape::new(Dtype::Bf16, [decode_rows, 4096])],
            );
            g.outputs = vec![dot[0]];
            let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
            assert!(
                plan.replacements.is_empty(),
                "bare {decode_rows}-row decode dot should not be rewritten to bare rime.gemm: {plan:?}"
            );
        }

        // 2. MLA D192/128 3-operand (Q, K, V) attention omits `value_dim` (valid only with `values=key`).
        let mut g = Graph::default();
        let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 192])]);
        let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 192])]);
        let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [4, 64, 128])]);
        let (_, sc) = g.push_node(Op::Constant(ScalarConst::F32(0.07216878f32.to_bits())), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (_, sc_bc) = g.push_node(Op::Broadcast { dims: vec![] }, vec![sc[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
        let (_, qk) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
            vec![q[0], k[0]],
            vec![Shape::new(Dtype::F32, [4, 64, 64])],
        );
        let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![qk[0], sc_bc[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
        let (_, mx) = g.push_node(Op::Reduce { kind: ReduceKind::Max, dims: vec![2] }, vec![scaled[0]], vec![Shape::new(Dtype::F32, [4, 64])]);
        let (_, mx_bc) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![mx[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
        let (_, diff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![scaled[0], mx_bc[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
        let (_, ex) = g.push_node(Op::Unary(UnaryOp::Exp), vec![diff[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
        let (_, sm) = g.push_node(Op::Reduce { kind: ReduceKind::Sum, dims: vec![2] }, vec![ex[0]], vec![Shape::new(Dtype::F32, [4, 64])]);
        let (_, sm_bc) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![sm[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
        let (_, p) = g.push_node(Op::Binary(BinaryOp::Div), vec![ex[0], sm_bc[0]], vec![Shape::new(Dtype::F32, [4, 64, 64])]);
        let (_, p_bf) = g.push_node(Op::Convert, vec![p[0]], vec![Shape::new(Dtype::Bf16, [4, 64, 64])]);
        let (_, out) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![1] }),
            vec![p_bf[0], v[0]],
            vec![Shape::new(Dtype::F32, [4, 64, 128])],
        );
        g.outputs = vec![out[0]];
        let plan = rewrite_graph(&g, facts, &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1, "MLA attention should be recognized: {plan:?}");
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.attention");
        assert!(
            !rep.attrs.iter().any(|(k, _)| k == "value_dim"),
            "3-operand MLA attention must not emit value_dim: {:?}",
            rep.attrs
        );
    }

    #[test]
    fn dag_undo_restores_exact_state_on_fast_and_reordered_paths() {
        use crate::ir::SlotShape;

        // Graph where committing a later node and then rolling back exercises both the fast path
        // (max_prod_ord < min_rep_ord) and the topological-reordering slow path (max_prod_ord > min_rep_ord).
        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::F32, [4])]);
        let (n1, v1) = g.push_node(Op::Unary(UnaryOp::Neg), vec![x[0]], vec![Shape::new(Dtype::F32, [4])]);
        let (n2, v2) = g.push_node(Op::Unary(UnaryOp::Exp), vec![x[0]], vec![Shape::new(Dtype::F32, [4])]);
        let (_n3, v3) = g.push_node(Op::Unary(UnaryOp::Silu), vec![v1[0]], vec![Shape::new(Dtype::F32, [4])]);
        let (n4, v4) = g.push_node(Op::Binary(BinaryOp::Add), vec![v2[0], v3[0]], vec![Shape::new(Dtype::F32, [4])]);
        g.outputs = vec![v4[0]];
        let index = GraphIndex::build(&g);

        let mut dag = ContractedDag::new(&g);
        let snap0 = dag.clone();
        let make_rep = |anchor: NodeId, nodes: Vec<NodeId>, ops: Vec<ValueId>, res: ValueId| Replacement {
            anchor,
            composite_name: "rime.test".into(),
            attrs: Vec::new(),
            operands: ops.into_iter().map(|v| SlotShape { value: Some(v), dtype: Dtype::F32, composite_dims: vec![4] }).collect(),
            results: vec![SlotShape { value: Some(res), dtype: Dtype::F32, composite_dims: vec![4] }],
            replaced_nodes: nodes,
            model_flops: 0.0,
            hardware_flops: 0.0,
            estimated_saved_seconds: 0.0,
        };

        // Fast path: replace n1 alone, then roll back.
        let r_fast = make_rep(n1, vec![n1], vec![x[0]], v1[0]);
        let mut undo = DagUndo::new(&dag);
        let chk = dag.check_replacement(&g, &index, &r_fast).expect("fast check");
        dag.commit_replacement_impl(&g, &r_fast, chk, Some(&mut undo));
        assert_ne!(dag, snap0);
        dag.rollback(undo);
        assert_eq!(dag, snap0);

        // Slow reordering path: replace {n1, n4} taking operand v2 (produced at ord 2 > min_rep_ord 1),
        // with n3 sitting in between on v1; instead replace {n2, n4} taking v3 (ord 3 > min_rep_ord 2)
        // so n3 must reorder before the supernode.
        let r_slow = make_rep(n4, vec![n2, n4], vec![x[0], v3[0]], v4[0]);
        let mut undo2 = DagUndo::new(&dag);
        let chk2 = dag.check_replacement(&g, &index, &r_slow).expect("slow check");
        assert!(chk2.max_prod_ord.unwrap() > chk2.min_rep_ord);
        dag.commit_replacement_impl(&g, &r_slow, chk2, Some(&mut undo2));
        assert_ne!(dag, snap0);
        dag.rollback(undo2);
        assert_eq!(dag, snap0);
    }

    #[test]
    fn rewrite_graphs_parallel_matches_sequential_in_order() {
        let facts = sm103_facts();
        let options = RewriteOptions::default();
        let make_dot_graph = |n_cols: u64, extra_layers: usize| {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [256, n_cols])]);
            let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [n_cols])]);
            let mut cur = a[0];
            for _ in 0..extra_layers {
                let (_, s) = g.push_node(Op::Unary(UnaryOp::Neg), vec![cur], vec![Shape::new(Dtype::Bf16, [128, 256])]);
                cur = s[0];
            }
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![cur, b[0]],
                vec![Shape::new(Dtype::F32, [128, n_cols])],
            );
            let (_, bias_b) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![bias[0]], vec![Shape::new(Dtype::Bf16, [128, n_cols])]);
            let (_, added) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bias_b[0]], vec![Shape::new(Dtype::F32, [128, n_cols])]);
            let (_, out) = g.push_node(Op::Convert, vec![added[0]], vec![Shape::new(Dtype::Bf16, [128, n_cols])]);
            g.outputs = vec![out[0]];
            g
        };
        // Heterogeneous node counts (largest last) verify LPT reordering returns plans in exact input order.
        let graphs: Vec<Graph> = [(128u64, 0usize), (256, 4), (384, 1), (512, 8), (640, 2), (768, 12)]
            .into_iter()
            .map(|(n, extra)| make_dot_graph(n, extra))
            .collect();
        let seq: Vec<RewritePlan> = graphs
            .iter()
            .enumerate()
            .map(|(i, g)| rewrite_graph_with_admission(g, facts, &options, |_| i % 2 == 0))
            .collect();
        let par = rewrite_graphs_parallel(&graphs, facts, &options, |i, _| i % 2 == 0);
        assert_eq!(par.len(), seq.len());
        for (i, (p, s)) in par.iter().zip(&seq).enumerate() {
            assert_eq!(p.replacements.len(), s.replacements.len(), "graph {i}");
            assert_eq!(p.replacements.is_empty(), i % 2 != 0, "graph {i}");
            for (pr, sr) in p.replacements.iter().zip(&s.replacements) {
                assert_eq!(pr.anchor, sr.anchor);
                assert_eq!(pr.composite_name, sr.composite_name);
                assert_eq!(pr.attrs, sr.attrs);
                assert_eq!(pr.replaced_nodes, sr.replaced_nodes);
            }
        }
    }

    #[test]
    fn row_hook_fusion_covers_gated_read_gather_row_and_channel_scan() {
        let facts = sm103_facts();
        let cm02 = RewriteOptions::default();
        let no_cost = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };

        // 1. Contiguous (`run_cols=0`) `rime.gated_read(backward=true)` + same-dtype `d_streams + d_res`
        //    takes the native vectorized `has_other=true` fast path (no scalarizing `hook=`), while a
        //    multi-op chain `(d_streams + d_res) * scale` yields to `hook=` + `hook_outs="parted"`.
        for (extra_mul, expect_has_other) in [(false, true), (true, false)] {
            let mut g = Graph::default();
            let (_, up) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 4 * 256])]);
            let (_, streams) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [128, 4 * 256])]);
            let (_, d_read) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, d_res) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [128, 4, 256])]);
            let (_, gr) = g.push_node(
                Op::Composite {
                    name: "rime.gated_read".into(),
                    version: 1,
                    attrs: vec![
                        ("ways".into(), AttrVal::I64(4)),
                        ("backward".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![up[0], streams[0], d_read[0]],
                vec![
                    Shape::new(Dtype::Bf16, [128, 4 * 256]),
                    Shape::new(Dtype::Bf16, [128, 4 * 256]),
                ],
            );
            let (_, ds_3d) = g.push_node(Op::Reshape, vec![gr[1]], vec![Shape::new(Dtype::Bf16, [128, 4, 256])]);
            let (_, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![ds_3d[0], d_res[0]], vec![Shape::new(Dtype::Bf16, [128, 4, 256])]);
            let final_ds = if extra_mul {
                let (_, c) = g.push_node(Op::Constant(ScalarConst::from_f32(0.5)), vec![], vec![Shape::new(Dtype::Bf16, [])]);
                let (_, bc) = g.push_node(Op::Broadcast { dims: vec![] }, vec![c[0]], vec![Shape::new(Dtype::Bf16, [128, 4, 256])]);
                g.push_node(Op::Binary(BinaryOp::Mul), vec![sum[0], bc[0]], vec![Shape::new(Dtype::Bf16, [128, 4, 256])]).1[0]
            } else {
                sum[0]
            };
            g.outputs = vec![gr[0], final_ds];
            let plan = rewrite_graph(&g, facts, &cm02);
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.gated_read");
            assert_eq!(
                rep.attrs.iter().any(|(k, v)| k == "has_other" && *v == AttrVal::Bool(true)),
                expect_has_other
            );
            assert_eq!(rep.attrs.iter().any(|(k, _)| k == "hook"), !expect_has_other);
            let expected_ops = if expect_has_other {
                vec![Some(up[0]), Some(streams[0]), Some(d_read[0]), Some(d_res[0])]
            } else {
                // Parted `hook=` emits one `Axis::Part` side per way (`ways = 4`).
                vec![
                    Some(up[0]), Some(streams[0]), Some(d_read[0]),
                    Some(d_res[0]), Some(d_res[0]), Some(d_res[0]), Some(d_res[0]),
                ]
            };
            assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), expected_ops);
            assert_eq!(rep.results[1].value, Some(final_ds));
        }

        // 1b. Backward `rime.gated_read` carrying an existing `streams_prologue` side buffer must
        //     splice new cotangent sides BEFORE the `streams_prologue` side (`[up, streams, d_read,
        //     cot_side, pro_side]`) and propagate `options.accurate = true`.
        {
            use rime_ptx::codegen::hooks::{Binary as HB, Builder as HBuild, Dtype as HDt, Index as HIdx};
            let mut pb = HBuild::new(1);
            let l0 = pb.lane(0).unwrap();
            let s0 = pb.side(HDt::Bf16, HIdx::ELEMENT).unwrap();
            let prod = pb.binary(HB::Mul, l0, s0).unwrap();
            pb.output(prod, HDt::Bf16).unwrap();
            let pro_prog = pb.finish().unwrap().canonical();

            let mut g = Graph::default();
            let (_, up) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 256])]);
            let (_, streams) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 256])]);
            let (_, d_read) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 256])]);
            let (_, pro_side) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 4 * 256])]);
            let (_, cot_side) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [64, 4, 256])]);
            let (_, gr) = g.push_node(
                Op::Composite {
                    name: "rime.gated_read".into(),
                    version: 1,
                    attrs: vec![
                        ("ways".into(), AttrVal::I64(4)),
                        ("backward".into(), AttrVal::Bool(true)),
                        ("streams_prologue".into(), AttrVal::Str(pro_prog)),
                    ],
                },
                vec![up[0], streams[0], d_read[0], pro_side[0]],
                vec![
                    Shape::new(Dtype::Bf16, [64, 4 * 256]),
                    Shape::new(Dtype::Bf16, [64, 4 * 256]),
                ],
            );
            let (_, ds_3d) = g.push_node(Op::Reshape, vec![gr[1]], vec![Shape::new(Dtype::Bf16, [64, 4, 256])]);
            let (_, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![ds_3d[0], cot_side[0]], vec![Shape::new(Dtype::Bf16, [64, 4, 256])]);
            g.outputs = vec![gr[0], sum[0]];
            let acc_opts = RewriteOptions { accurate: true, ..RewriteOptions::default() };
            let plan = rewrite_graph(&g, facts, &acc_opts);
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
            assert!(rep.attrs.iter().any(|(k, v)| k == "accurate" && *v == AttrVal::Bool(true)));
            assert_eq!(
                rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                vec![
                    Some(up[0]), Some(streams[0]), Some(d_read[0]),
                    Some(cot_side[0]), Some(cot_side[0]), Some(cot_side[0]), Some(cot_side[0]),
                    Some(pro_side[0]),
                ]
            );
        }

        // 2. Forward `rime.gated_read` absorbs upstream `Convert(F32 -> Bf16)` into `streams_prologue=`
        //    under CM02, and declines malformed duplicate `ways` attrs even ungated.
        for dup_ways in [false, true] {
            let mut g = Graph::default();
            let (_, up) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [512, 4 * 256])]);
            let (_, st_f32) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [512, 4 * 256])]);
            let (_, st_bf) = g.push_node(Op::Convert, vec![st_f32[0]], vec![Shape::new(Dtype::Bf16, [512, 4 * 256])]);
            let mut attrs = vec![
                ("ways".into(), AttrVal::I64(4)),
                ("backward".into(), AttrVal::Bool(false)),
            ];
            if dup_ways {
                attrs.push(("ways".into(), AttrVal::I64(4)));
            }
            let (_, out) = g.push_node(
                Op::Composite { name: "rime.gated_read".into(), version: 1, attrs },
                vec![up[0], st_bf[0]],
                vec![Shape::new(Dtype::Bf16, [512, 256])],
            );
            g.outputs = vec![out[0]];
            let plan = rewrite_graph(&g, facts, if dup_ways { &no_cost } else { &cm02 });
            if dup_ways {
                assert!(plan.replacements.is_empty());
            } else {
                assert_eq!(plan.replacements.len(), 1);
                let rep = &plan.replacements[0];
                assert!(rep.attrs.iter().any(|(k, _)| k == "streams_prologue"));
                assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(up[0]), Some(st_f32[0])]);
            }
        }

        // 3. `rime.gather_row(kind="gather_sum")`: trailing narrowing cast, F32 residual add,
        //    widened-init + narrow-out single-rounding residual, plus BF16-intermediate rounding guard
        //    and malformed table-dtype ABI rejection.
        {
            let build_gather_base = |g: &mut Graph, table_dt: Dtype, out_dt: Dtype| {
                let (_, rows) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [256, 512])]);
                let (_, tbl) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(table_dt, [128, 4])]);
                let (_, wgt) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [128, 4])]);
                let (_, out) = g.push_node(
                    Op::Composite {
                        name: "rime.gather_row".into(),
                        version: 1,
                        attrs: vec![
                            ("kind".into(), AttrVal::Str("gather_sum".into())),
                            ("routes".into(), AttrVal::I64(4)),
                            ("output_dtype".into(), AttrVal::Str(out_dt.wire_tag().into())),
                        ],
                    },
                    vec![rows[0], tbl[0], wgt[0]],
                    vec![Shape::new(out_dt, [128, 512])],
                );
                (rows[0], tbl[0], wgt[0], out[0])
            };

            // 3a. Narrowing `F32 -> Bf16` cast.
            let mut g_cast = Graph::default();
            let (r0, t0, w0, out0) = build_gather_base(&mut g_cast, Dtype::S32, Dtype::F32);
            let (_, bf0) = g_cast.push_node(Op::Convert, vec![out0], vec![Shape::new(Dtype::Bf16, [128, 512])]);
            g_cast.outputs = vec![bf0[0]];
            let p_cast = rewrite_graph(&g_cast, facts, &cm02);
            assert_eq!(p_cast.replacements.len(), 1);
            let rc = &p_cast.replacements[0];
            assert!(rc.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
            assert!(!rc.attrs.iter().any(|(k, v)| k == "has_initial" && *v == AttrVal::Bool(true)));
            assert_eq!(rc.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(r0), Some(t0), Some(w0)]);
            assert_eq!(rc.results[0].value, Some(bf0[0]));

            // 3b. `Convert(Bf16, Add(out_f32, Convert(F32, init_bf16)))` -> single-rounding `has_initial=true, output_dtype="bf16"`.
            let mut g_res = Graph::default();
            let (r1, t1, w1, out1) = build_gather_base(&mut g_res, Dtype::S32, Dtype::F32);
            let (_, init_bf) = g_res.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [128, 512])]);
            let (_, init_f32) = g_res.push_node(Op::Convert, vec![init_bf[0]], vec![Shape::new(Dtype::F32, [128, 512])]);
            let (_, sum_f32) = g_res.push_node(Op::Binary(BinaryOp::Add), vec![out1, init_f32[0]], vec![Shape::new(Dtype::F32, [128, 512])]);
            let (_, sum_bf) = g_res.push_node(Op::Convert, vec![sum_f32[0]], vec![Shape::new(Dtype::Bf16, [128, 512])]);
            g_res.outputs = vec![sum_bf[0]];
            let p_res = rewrite_graph(&g_res, facts, &cm02);
            assert_eq!(p_res.replacements.len(), 1);
            let rr = &p_res.replacements[0];
            assert!(rr.attrs.iter().any(|(k, v)| k == "has_initial" && *v == AttrVal::Bool(true)));
            assert!(rr.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
            assert_eq!(rr.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(r1), Some(t1), Some(w1), Some(init_bf[0])]);
            assert_eq!(rr.results[0].value, Some(sum_bf[0]));

            // 3c. Negative controls: BF16 intermediate add (must preserve rounding) & non-S32 table ABI violation.
            let mut g_bf_add = Graph::default();
            let (_, _, _, out_bf) = build_gather_base(&mut g_bf_add, Dtype::S32, Dtype::Bf16);
            let (_, init_b) = g_bf_add.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [128, 512])]);
            let (_, sum_b) = g_bf_add.push_node(Op::Binary(BinaryOp::Add), vec![out_bf, init_b[0]], vec![Shape::new(Dtype::Bf16, [128, 512])]);
            g_bf_add.outputs = vec![sum_b[0]];
            assert!(rewrite_graph(&g_bf_add, facts, &no_cost).replacements.is_empty());

            let mut g_bad_tbl = Graph::default();
            let (_, _, _, out_bad) = build_gather_base(&mut g_bad_tbl, Dtype::F32, Dtype::F32);
            let (_, bf_bad) = g_bad_tbl.push_node(Op::Convert, vec![out_bad], vec![Shape::new(Dtype::Bf16, [128, 512])]);
            g_bad_tbl.outputs = vec![bf_bad[0]];
            assert!(rewrite_graph(&g_bad_tbl, facts, &no_cost).replacements.is_empty());
        }

        // 4. 3D channel `rime.chunked_prefix_scan`:
        let build_scaled_add = |g: &mut Graph, scale: f32| {
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, mask) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [8, 64])]);
            let (_, add) = g.push_node(Op::Binary(BinaryOp::Add), vec![a[0], b[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, sc) = g.push_node(Op::Constant(ScalarConst::from_f32(scale)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, sc_bc) = g.push_node(Op::Broadcast { dims: vec![] }, vec![sc[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![add[0], sc_bc[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            (a[0], b[0], mask[0], scaled[0])
        };

        // 4a. Forward chained `Select(Compare(Ne, Broadcast(mask), 0.0), 0.0, (a + b) * 0.5)`.
        {
            let mut g = Graph::default();
            let (a, b, mask, scaled) = build_scaled_add(&mut g, 0.5);
            let (_, mask_bc) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![mask], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, zero) = g.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, zero_bc) = g.push_node(Op::Broadcast { dims: vec![] }, vec![zero[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, nz) = g.push_node(Op::Compare(CompareOp::Ne), vec![mask_bc[0], zero_bc[0]], vec![Shape::new(Dtype::Pred, [8, 64, 128])]);
            let (_, masked) = g.push_node(Op::Select, vec![nz[0], zero_bc[0], scaled], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, scanned) = g.push_node(
                Op::Composite {
                    name: "rime.chunked_prefix_scan".into(),
                    version: 1,
                    attrs: vec![("op".into(), AttrVal::Str("add".into()))],
                },
                vec![masked[0]],
                vec![Shape::new(Dtype::F32, [8, 64, 128])],
            );
            g.outputs = vec![scanned[0]];
            let plan = rewrite_graph(&g, facts, &cm02);
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.chunked_prefix_scan");
            assert!(rep.attrs.iter().any(|(k, v)| k == "has_addend" && *v == AttrVal::Bool(true)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "has_zero_mask" && *v == AttrVal::Bool(true)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "input_scale" && matches!(v, AttrVal::F64(x) if (*x as f32).to_bits() == 0.5f32.to_bits())));
            assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(a), Some(b), Some(mask)]);
            assert_eq!(rep.results[0].value, Some(scanned[0]));
        }

        // 4b. Reverse scan absorbing upstream `(a + b) * 0.25` AND downstream Form-B
        //     `Select(Broadcast(Compare(Eq, mask, 0.0)), out_b, 0.0)`.
        {
            let mut g = Graph::default();
            let (a, b, mask, scaled) = build_scaled_add(&mut g, 0.25);
            let (_, scanned) = g.push_node(
                Op::Composite {
                    name: "rime.chunked_prefix_scan".into(),
                    version: 1,
                    attrs: vec![
                        ("op".into(), AttrVal::Str("add".into())),
                        ("reverse".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![scaled],
                vec![Shape::new(Dtype::F32, [8, 64, 128])],
            );
            let (_, z0) = g.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, z2d) = g.push_node(Op::Broadcast { dims: vec![] }, vec![z0[0]], vec![Shape::new(Dtype::F32, [8, 64])]);
            let (_, eq0) = g.push_node(Op::Compare(CompareOp::Eq), vec![mask, z2d[0]], vec![Shape::new(Dtype::Pred, [8, 64])]);
            let (_, eq_bc) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![eq0[0]], vec![Shape::new(Dtype::Pred, [8, 64, 128])]);
            let (_, z3d) = g.push_node(Op::Broadcast { dims: vec![] }, vec![z0[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, masked_out) = g.push_node(Op::Select, vec![eq_bc[0], scanned[0], z3d[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            g.outputs = vec![masked_out[0]];
            let plan = rewrite_graph(&g, facts, &cm02);
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert!(rep.attrs.iter().any(|(k, v)| k == "has_addend" && *v == AttrVal::Bool(true)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "has_zero_mask" && *v == AttrVal::Bool(true)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "input_scale" && matches!(v, AttrVal::F64(x) if (*x as f32).to_bits() == 0.25f32.to_bits())));
            assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(a), Some(b), Some(mask)]);
            assert_eq!(rep.results[0].value, Some(masked_out[0]));
        }

        // 4c. Ordering-safety negative: existing `has_addend=true` scan MUST NOT absorb upstream `Mul`,
        //     because `input_scale` would also scale the existing addend.
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, addend) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, half) = g.push_node(Op::Constant(ScalarConst::from_f32(0.5)), vec![], vec![Shape::new(Dtype::F32, [])]);
            let (_, half_bc) = g.push_node(Op::Broadcast { dims: vec![] }, vec![half[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![a[0], half_bc[0]], vec![Shape::new(Dtype::F32, [8, 64, 128])]);
            let (_, scanned) = g.push_node(
                Op::Composite {
                    name: "rime.chunked_prefix_scan".into(),
                    version: 1,
                    attrs: vec![
                        ("op".into(), AttrVal::Str("add".into())),
                        ("has_addend".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![scaled[0], addend[0]],
                vec![Shape::new(Dtype::F32, [8, 64, 128])],
            );
            g.outputs = vec![scanned[0]];
            assert!(rewrite_graph(&g, facts, &no_cost).replacements.is_empty());
        }
    }

    #[test]
    fn rewrite_graph_with_highs_oracle_resolves_competing_cross_template_fusions() {
        // On B300 a single N tile replays the normalization once. A wide projection
        // replays it across consumers. Price admission and region selection are distinct.
        let facts = sm103_facts();
        let highs = rime_highs::HighsOracle::global();
        for (rows, n) in [(18_944, 128), (4_096, 1_024)] {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [rows, 1024])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1024])]);
            let (_, b) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1024, n])]);
            let norm_attrs = vec![
                ("kind".into(), AttrVal::Str("rmsnorm".into())),
                ("has_weight".into(), AttrVal::Bool(true)),
                ("eps".into(), AttrVal::F64(1e-6)),
            ];
            let (_, norm) = g.push_node(
                Op::Composite { name: "rime.row_norm_fwd".into(), version: 1, attrs: norm_attrs },
                vec![x[0], w[0]],
                vec![Shape::new(Dtype::F32, [rows, 1024]), Shape::new(Dtype::F32, [rows])],
            );
            let (_, cvt_bf16) = g.push_node(Op::Convert, vec![norm[0]], vec![Shape::new(Dtype::Bf16, [rows, 1024])]);
            let (_, dot) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![cvt_bf16[0], b[0]],
                vec![Shape::new(Dtype::Bf16, [rows, n])],
            );
            g.outputs = vec![dot[0]];

            let ungated = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
            let index = GraphIndex::build(&g);
            let split = rms_split_fusion::split_row_norms(
                &g, &index, facts, &ungated, &|_| true, &|_, _, _| true, &mut HashSet::new(),
            );
            assert_eq!(split.len(), 2, "missing structural split for {rows}x{n}");
            let saving = split.iter().map(|r| r.estimated_saved_seconds).sum::<f64>();
            assert!(saving.is_finite());
            assert_eq!(saving > 0.0, n == 128, "unexpected split saving for {rows}x{n}: {saving}");
            for use_cost_gate in [true, false] {
                let opts = RewriteOptions { use_cost_gate, ..RewriteOptions::default() };
                let external = rewrite_graph_with_oracle(&g, facts, &opts, Some(highs), |_| true);
                let exact = rewrite_graph_with_oracle(&g, facts, &opts, None, |_| true);
                let keys = |p: &RewritePlan| p.replacements.iter().map(rep_state_key).collect::<HashSet<_>>();
                assert_eq!(external.replacements.len(), exact.replacements.len());
                assert!(keys(&external) == keys(&exact), "different bindings for {rows}x{n}");
                let stats = external.replacements.iter().find(|r| {
                    r.composite_name == "rime.row_norm_fwd"
                        && r.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true))
                });
                let prologue = external.replacements.iter().find(|r| {
                    r.composite_name == "rime.gemm"
                        && r.attrs.iter().any(|(k, _)| k == "prologue_a")
                        && r.operands.iter().any(|s| s.value == Some(norm[1]))
                });
                assert_eq!(stats.is_some(), prologue.is_some(), "partial atomic split");
                assert_eq!(
                    stats.is_some(), !use_cost_gate || saving > 0.0,
                    "{rows}x{n}, gate={use_cost_gate}, saving={saving}: {external:?}",
                );
                if let Some(gemm) = prologue {
                    assert_eq!(gemm.results[0].value, Some(dot[0]));
                    assert!(gemm.operands.iter().any(|s| s.value == Some(x[0])));
                    assert!(!gemm.operands.iter().any(|s| s.value == Some(cvt_bf16[0])));
                }
            }
        }
    }

    #[test]
    fn batch_dag_commit_accepts_order_independent_cycle_breaker_plan() {
        // Witness: `p -> a -> u`, `p -> b`, `a2 = a + b`, `b2 = b + u`.
        //   A = {a, a2} reading [p, b] (leaves `u` alive as `a` output or recomputed by C),
        //   B = {b, b2} reading [p, u],
        //   C = {u}     reading [p]    (recomputes `u` from `p`, breaking `a -> u`!).
        // Prefix `{A, B}` cycles (`B -> A -> u -> B`), yet whole batch `{A, B, C}` is strictly
        // acyclic (`p -> C -> B -> A`). Both `try_commit_batch` and `verify_composed_plan` must
        // accept `[A, B, C]` in any order and produce topological order `C -> B -> A`.
        let mut g = Graph::default();
        let sh = || Shape::new(Dtype::F32, [16, 16]);
        let (_, p) = g.push_node(Op::Parameter(0), vec![], vec![sh()]);
        let (a_nid, a) = g.push_node(Op::Unary(UnaryOp::Neg), vec![p[0]], vec![sh()]);
        let (u_nid, u) = g.push_node(Op::Unary(UnaryOp::Neg), vec![a[0]], vec![sh()]);
        let (b_nid, b) = g.push_node(Op::Unary(UnaryOp::Abs), vec![p[0]], vec![sh()]);
        let (a2_nid, a2) = g.push_node(Op::Binary(BinaryOp::Add), vec![a[0], b[0]], vec![sh()]);
        let (b2_nid, b2) = g.push_node(Op::Binary(BinaryOp::Add), vec![b[0], u[0]], vec![sh()]);
        g.outputs = vec![a2[0], b2[0]];
        let idx = GraphIndex::build(&g);

        let mk_rep = |anchor: NodeId, replaced: Vec<NodeId>, ops: Vec<ValueId>, res: Vec<ValueId>| Replacement {
            anchor,
            replaced_nodes: replaced,
            composite_name: "rime.row_map".into(),
            attrs: vec![],
            operands: ops.into_iter().map(|v| g.bound_slot(v)).collect(),
            results: res.into_iter().map(|v| g.bound_slot(v)).collect(),
            estimated_saved_seconds: 1.0,
            model_flops: 0.0,
            hardware_flops: 0.0,
        };
        let rep_a = mk_rep(a2_nid, vec![a_nid, a2_nid], vec![p[0], b[0]], vec![a[0], a2[0]]);
        let rep_b = mk_rep(b2_nid, vec![b_nid, b2_nid], vec![p[0], u[0]], vec![b[0], b2[0]]);
        let rep_c = mk_rep(u_nid, vec![u_nid], vec![p[0]], vec![u[0]]);

        // Confirm prefix `{A, B}` genuinely cycles on its own and foreign-output results are rejected.
        assert!(ContractedDag::new(&g).try_commit_batch(&g, &idx, &[&rep_a, &rep_b]).is_none());
        let bad_foreign = mk_rep(u_nid, vec![u_nid], vec![p[0]], vec![u[0], b[0]]);
        assert!(ContractedDag::new(&g).check_replacement(&g, &idx, &bad_foreign).is_none());
        assert!(ContractedDag::new(&g).try_commit_batch(&g, &idx, &[&bad_foreign]).is_none());

        // Whole batch `{A, B, C}` must succeed cleanly via both `try_commit_batch` & `verify_composed_plan`.
        let dag = ContractedDag::new(&g)
            .try_commit_batch(&g, &idx, &[&rep_a, &rep_b, &rep_c])
            .expect("whole batch {A, B, C} must be acyclic");
        assert!(dag.super_ord[2] < dag.super_ord[1], "C must precede B");
        assert!(dag.super_ord[1] < dag.super_ord[0], "B must precede A");

        let committed = vec![
            CommittedRep { rep: rep_a, aux_real_vals: Vec::new(), dead_views: vec![] },
            CommittedRep { rep: rep_b, aux_real_vals: Vec::new(), dead_views: vec![] },
            CommittedRep { rep: rep_c, aux_real_vals: Vec::new(), dead_views: vec![] },
        ];
        let vdag = verify_composed_plan_with_extras(&g, &idx, &committed, &[])
            .expect("verify_composed_plan_with_extras must accept {A, B, C}");
        assert!(vdag.super_ord[2] < vdag.super_ord[1] && vdag.super_ord[1] < vdag.super_ord[0]);
        assert!(materialize_graph(&g, &committed, &[], &vdag).is_some());

        // Recovery around locked cyclic TileLoops `{A, B}`:
        // - Without surviving cycle-breaker `C`, `compose_templates_to_fixed_point` returns `None`
        //   instead of an invalid empty plan.
        // - Seeded with surviving cycle-breaker `C`, `{A, B, C}` remains verified acyclic and `C`
        //   is preserved intact.
        let locked_tiles = vec![committed[0].rep.clone(), committed[1].rep.clone()];
        let locked_nodes: HashSet<NodeId> =
            locked_tiles.iter().flat_map(|r| r.replaced_nodes.iter().copied()).collect();
        let opts = RewriteOptions::default();
        assert!(
            compose_templates_to_fixed_point(
                &g,
                &idx,
                sm103_facts(),
                &opts,
                None,
                Vec::new(),
                &locked_nodes,
                &locked_tiles,
                &|_| AdmitOutcome::admitted(None),
                &|_| None,
            )
            .is_none(),
            "cyclic locked tiles without surviving breaker must return None"
        );
        let recovered = compose_templates_to_fixed_point(
            &g,
            &idx,
            sm103_facts(),
            &opts,
            None,
            vec![committed[2].clone()],
            &locked_nodes,
            &locked_tiles,
            &|_| AdmitOutcome::admitted(None),
            &|_| None,
        )
        .expect("seeded cycle-breaker C must keep {A, B, C} valid");
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].rep.anchor, committed[2].rep.anchor);
        assert!(verify_composed_plan_with_extras(&g, &idx, &recovered, &locked_tiles).is_some());
    }

    #[test]
    fn rewrite_graph_with_tile_loops_competes_jointly_and_protects_winners_across_rounds() {
        // Build `x -> mul(x, scale) + bias -> RMSNorm(pre) -> y` where:
        // - `rime.row_norm_fwd` recognizes the inner RMSNorm (`rms_nodes`),
        // - a competing Stage 6 `TileLoop` fuses `mul + add + RMSNorm` into one launch with
        //   strictly greater CM02 savings, AND
        // - a disjoint downstream `SwiGLU` on a separate branch must still be selected cleanly.
        let facts = sm103_facts();
        let sh = Shape::new(Dtype::F32, [4, 256]);
        let rsh = Shape::new(Dtype::F32, [4]);
        let s0 = Shape::new(Dtype::F32, []);
        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![sh.clone()]);
        let (_, sc) = g.push_node(Op::Parameter(1), vec![], vec![sh.clone()]);
        let (_, bi) = g.push_node(Op::Parameter(2), vec![], vec![sh.clone()]);
        let (_, g_in) = g.push_node(Op::Parameter(3), vec![], vec![sh.clone()]);
        let (_, u_in) = g.push_node(Op::Parameter(4), vec![], vec![sh.clone()]);
        let (n_mul, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![x[0], sc[0]], vec![sh.clone()]);
        let (n_add, pre) = g.push_node(Op::Binary(BinaryOp::Add), vec![scaled[0], bi[0]], vec![sh.clone()]);
        let (n_sq, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![pre[0], pre[0]], vec![sh.clone()]);
        let (n_sum, sum) = g.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![sq[0]], vec![rsh.clone()]);
        let (n_inv, inv_c) = g.push_node(Op::Constant(ScalarConst::from_f32(1.0 / 256.0)), vec![], vec![s0.clone()]);
        let (n_inv_b, inv_b) = g.push_node(Op::Broadcast { dims: vec![] }, vec![inv_c[0]], vec![rsh.clone()]);
        let (n_msq, msq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![sum[0], inv_b[0]], vec![rsh.clone()]);
        let (n_eps, eps) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-5)), vec![], vec![s0.clone()]);
        let (n_eps_b, eps_b) = g.push_node(Op::Broadcast { dims: vec![] }, vec![eps[0]], vec![rsh.clone()]);
        let (n_veps, veps) = g.push_node(Op::Binary(BinaryOp::Add), vec![msq[0], eps_b[0]], vec![rsh.clone()]);
        let (n_rstd, rstd) = g.push_node(Op::Unary(UnaryOp::Rsqrt), vec![veps[0]], vec![rsh.clone()]);
        let (n_rstd_b, rstd_b) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![rstd[0]], vec![sh.clone()]);
        let (n_y, y) = g.push_node(Op::Binary(BinaryOp::Mul), vec![pre[0], rstd_b[0]], vec![sh.clone()]);
        // Independent branch: SwiGLU (`silu(g_in) * u_in`) must still be recognized as `rime.swiglu`.
        let (n_sig, sig) = g.push_node(Op::Unary(UnaryOp::Silu), vec![g_in[0]], vec![sh.clone()]);
        let (n_sw, sw) = g.push_node(Op::Binary(BinaryOp::Mul), vec![sig[0], u_in[0]], vec![sh.clone()]);
        g.outputs = vec![y[0], sw[0]];

        let idx = GraphIndex::build(&g);
        let tile_nodes = vec![n_mul, n_add, n_sq, n_sum, n_inv, n_inv_b, n_msq, n_eps, n_eps_b, n_veps, n_rstd, n_rstd_b, n_y];
        let tile_rep = Replacement::new(
            n_mul,
            tile_nodes.clone(),
            "loops",
            vec![],
            vec![g.bound_slot(x[0]), g.bound_slot(sc[0]), g.bound_slot(bi[0])],
            vec![g.bound_slot(y[0])],
            0.0,
        );
        let tile_saved = candidate_saved_seconds(&g, &idx, facts, &[&tile_rep], &[]);
        assert!(tile_saved > 0.0);
        let extra = vec![partition_milp::FusedRegionCandidate {
            id: 7,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: tile_nodes.clone(),
            dead_views: vec![],
            saved_seconds: tile_saved,
            atomic_group: None,
            external_operands: Some(vec![x[0], sc[0], bi[0]]),
            replacement: Some(tile_rep.clone()),
        }];
        let opts = RewriteOptions::default();
        // Without TileLoop candidate: `rime.row_norm_fwd` + `rime.swiglu` are selected.
        let base_plan = rewrite_graph(&g, facts, &opts);
        assert!(base_plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"));
        // With TileLoop candidate: unified MILP selects TileLoop #7 over `rime.row_norm_fwd`,
        // preserves `rime.swiglu`, and Round 1+ never steals any node from TileLoop #7.
        let unified = rewrite_graph_with_tile_loops(&g, facts, &opts, None, &extra, |_| true);
        assert_eq!(unified.selected_tile_loops, vec![7]);
        assert!(
            !unified.plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"),
            "wider TileLoop must beat rime.row_norm_fwd in unified MILP"
        );
        assert!(
            unified.plan.replacements.iter().any(|r| r.composite_name == "rime.swiglu"),
            "disjoint rime.swiglu template must still be selected alongside winning TileLoop"
        );
        let tile_set: HashSet<NodeId> = tile_nodes.iter().copied().collect();
        for rep in &unified.plan.replacements {
            assert!(
                !rep.replaced_nodes.iter().any(|n| tile_set.contains(n)),
                "Round 1+ template must never steal nodes from winning TileLoop"
            );
        }

        // Malformed out-of-range caller extras (and any external atomic group containing one)
        // must be rejected cleanly without panicking or breaking valid candidates.
        let mut with_bad = extra;
        with_bad.push(partition_milp::FusedRegionCandidate {
            id: 99,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: vec![NodeId(9999)],
            dead_views: vec![],
            saved_seconds: 1.0,
            atomic_group: Some(1),
            external_operands: None,
            replacement: None,
        });
        with_bad.push(partition_milp::FusedRegionCandidate {
            id: 100,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: vec![n_mul],
            dead_views: vec![],
            saved_seconds: 1.0,
            atomic_group: Some(1),
            external_operands: None,
            replacement: None,
        });
        // Mismatched replacement payload (`nodes = [n_mul]`, `replacement.replaced_nodes = [n_sig, n_sw]`
        // on a disjoint output) must be rejected so MILP and `try_commit_batch` never disagree.
        let bad_rep = Replacement::new(
            n_sig,
            vec![n_sig, n_sw],
            "loops",
            vec![],
            vec![g.bound_slot(g_in[0]), g.bound_slot(u_in[0])],
            vec![g.bound_slot(sw[0])],
            1.0,
        );
        with_bad.push(partition_milp::FusedRegionCandidate {
            id: 101,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: vec![n_mul],
            dead_views: vec![],
            saved_seconds: 10.0,
            atomic_group: None,
            external_operands: Some(vec![x[0], sc[0]]),
            replacement: Some(bad_rep),
        });
        let safe = rewrite_graph_with_tile_loops(&g, facts, &opts, None, &with_bad, |_| true);
        assert_eq!(safe.selected_tile_loops, vec![7]);
        assert!(safe.plan.replacements.iter().any(|r| r.composite_name == "rime.swiglu"));

        // Composed filtering + external atomic-group semantics:
        // 1. An uncontested ordinary loop (`#200`, zero template overlap) must remain unlocked
        //    (excluded from `selected_tile_loops`).
        // 2. A valid disjoint sibling (`#201`) sharing `atomic_group: Some(7)` with competing
        //    `#7` must be kept and selected atomically together (`[7, 201]`).
        // 3. A malformed external group (`atomic_group: Some(8)`) mixing a valid competing
        //    `TileLoop` with an unsupported `RegionKind::Template` extra must reject the ENTIRE
        //    group (letting `rime.row_norm_fwd` win cleanly).
        let mut g_ext = g.clone();
        let (n_ord1, ord1) = g_ext.push_node(Op::Unary(UnaryOp::Neg), vec![x[0]], vec![sh.clone()]);
        let (n_ord2, ord2) = g_ext.push_node(Op::Unary(UnaryOp::Exp), vec![ord1[0]], vec![sh.clone()]);
        let (n_sib1, sib1) = g_ext.push_node(Op::Unary(UnaryOp::Neg), vec![sc[0]], vec![sh.clone()]);
        let (n_sib2, sib2) = g_ext.push_node(Op::Unary(UnaryOp::Exp), vec![sib1[0]], vec![sh.clone()]);
        g_ext.outputs.extend([ord2[0], sib2[0]]);

        let uncontested = partition_milp::FusedRegionCandidate {
            id: 200,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: vec![n_ord1, n_ord2],
            dead_views: vec![],
            saved_seconds: 5.0e-6,
            atomic_group: None,
            external_operands: None,
            replacement: None,
        };
        let valid_group_extras = vec![
            uncontested.clone(),
            partition_milp::FusedRegionCandidate {
                id: 7,
                kind: partition_milp::RegionKind::TileLoop,
                nodes: tile_nodes.clone(),
                dead_views: vec![],
                saved_seconds: tile_saved,
                atomic_group: Some(7),
                external_operands: Some(vec![x[0], sc[0], bi[0]]),
                replacement: Some(tile_rep.clone()),
            },
            partition_milp::FusedRegionCandidate {
                id: 201,
                kind: partition_milp::RegionKind::TileLoop,
                nodes: vec![n_sib1, n_sib2],
                dead_views: vec![],
                saved_seconds: 5.0e-6,
                atomic_group: Some(7),
                external_operands: None,
                replacement: None,
            },
        ];
        let rep_vg = rewrite_graph_with_tile_loops(&g_ext, facts, &opts, None, &valid_group_extras, |_| true);
        assert_eq!(
            rep_vg.selected_tile_loops,
            vec![7, 201],
            "valid disjoint group sibling must win with #7 while uncontested #200 stays unlocked"
        );
        assert!(!rep_vg.plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"));

        let bad_kind_group_extras = vec![
            uncontested,
            partition_milp::FusedRegionCandidate {
                id: 7,
                kind: partition_milp::RegionKind::TileLoop,
                nodes: tile_nodes,
                dead_views: vec![],
                saved_seconds: tile_saved,
                atomic_group: Some(8),
                external_operands: Some(vec![x[0], sc[0], bi[0]]),
                replacement: Some(tile_rep),
            },
            partition_milp::FusedRegionCandidate {
                id: 202,
                kind: partition_milp::RegionKind::Template { composite_name: "rime.row_map".into() },
                nodes: vec![n_sib1, n_sib2],
                dead_views: vec![],
                saved_seconds: 5.0e-6,
                atomic_group: Some(8),
                external_operands: None,
                replacement: None,
            },
        ];
        let rep_bk = rewrite_graph_with_tile_loops(&g_ext, facts, &opts, None, &bad_kind_group_extras, |_| true);
        assert!(
            rep_bk.selected_tile_loops.is_empty(),
            "unsupported RegionKind::Template member in external group 8 must invalidate the entire group"
        );
        assert!(
            rep_bk.plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"),
            "when invalid group 8 is rejected, rime.row_norm_fwd must win cleanly"
        );
    }

    /// Regression witness for the Stage 6 Rung-1 `+3.88 GiB` workspace regression:
    /// when raw `RMSNorm` feeds a `GatedMLP` (`gate + up -> silu(gate) * up`), Phase 1 composes
    /// `rime.row_norm_fwd` + `SwiGLU` `rime.gemm` (Round 0) -> `rms_split_fusion` (`stats_only` +
    /// `b_parts=2` `SwiGLU` `prologue_a` `rime.gemm`, eliminating the `[18944, 1024]` norm output
    /// and SwiGLU buffers), then Phase 2 competes the full composed atomic group against a competing
    /// standalone norm `TileLoop` so `rms_split_fusion` wins, and atomically drops BOTH members if a
    /// competing `TileLoop` dominates.
    #[test]
    fn composed_rms_split_fusion_beats_standalone_norm_tile_loop_in_phase2_milp() {
        let facts = sm103_facts();
        let (rows, k, n) = (18_944u64, 1_024u64, 128u64);
        let sh_bf16 = Shape::new(Dtype::Bf16, [rows, k]);
        let sh_f32 = Shape::new(Dtype::F32, [rows, k]);
        let sh_row = Shape::new(Dtype::F32, [rows]);
        let sh_row1 = Shape::new(Dtype::F32, [rows, 1]);
        let sh_s = Shape::new(Dtype::F32, []);
        let sh_out_f32 = Shape::new(Dtype::F32, [rows, n]);
        let sh_out_bf16 = Shape::new(Dtype::Bf16, [rows, n]);
        let dot_dims =
            DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] };

        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![sh_bf16.clone()]);
        let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [k])]);
        let (_, wg) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [k, n])]);
        let (_, wu) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [k, n])]);
        let (n_xf, xf) = g.push_node(Op::Convert, vec![x[0]], vec![sh_f32.clone()]);
        let (n_sq, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![xf[0], xf[0]], vec![sh_f32.clone()]);
        let (n_sum, sum) = g.push_node(
            Op::Reduce { kind: ReduceKind::Sum, dims: vec![1] },
            vec![sq[0]],
            vec![sh_row.clone()],
        );
        let (n_invk, invk) =
            g.push_node(Op::Constant(ScalarConst::from_f32(1.0 / (k as f32))), vec![], vec![sh_s.clone()]);
        let (n_invk_b, invk_b) = g.push_node(Op::Broadcast { dims: vec![] }, vec![invk[0]], vec![sh_row.clone()]);
        let (n_mean, mean) = g.push_node(Op::Binary(BinaryOp::Mul), vec![sum[0], invk_b[0]], vec![sh_row.clone()]);
        let (n_eps, eps) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-6)), vec![], vec![sh_s]);
        let (n_eps_b, eps_b) = g.push_node(Op::Broadcast { dims: vec![] }, vec![eps[0]], vec![sh_row.clone()]);
        let (n_var, var) = g.push_node(Op::Binary(BinaryOp::Add), vec![mean[0], eps_b[0]], vec![sh_row.clone()]);
        let (n_rsq, rsq) = g.push_node(Op::Unary(UnaryOp::Rsqrt), vec![var[0]], vec![sh_row.clone()]);
        let (n_rsq1, rsq1) = g.push_node(Op::Reshape, vec![rsq[0]], vec![sh_row1]);
        let (n_rsqb, rsqb) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![rsq1[0]], vec![sh_f32.clone()]);
        let (n_norm, norm) = g.push_node(Op::Binary(BinaryOp::Mul), vec![xf[0], rsqb[0]], vec![sh_f32.clone()]);
        let (n_wf, wf) = g.push_node(Op::Convert, vec![w[0]], vec![Shape::new(Dtype::F32, [k])]);
        let (n_wb, wb) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![wf[0]], vec![sh_f32.clone()]);
        let (n_scaled, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![norm[0], wb[0]], vec![sh_f32]);
        let (n_ybf16, ybf16) = g.push_node(Op::Convert, vec![scaled[0]], vec![sh_bf16]);
        let (_, gate) = g.push_node(Op::Dot(dot_dims.clone()), vec![ybf16[0], wg[0]], vec![sh_out_f32.clone()]);
        let (_, up) = g.push_node(Op::Dot(dot_dims), vec![ybf16[0], wu[0]], vec![sh_out_f32.clone()]);
        let (_, act) = g.push_node(Op::Unary(UnaryOp::Silu), vec![gate[0]], vec![sh_out_f32.clone()]);
        let (_, mul) = g.push_node(Op::Binary(BinaryOp::Mul), vec![act[0], up[0]], vec![sh_out_f32]);
        let (_, out) = g.push_node(Op::Convert, vec![mul[0]], vec![sh_out_bf16]);
        g.outputs = vec![out[0]];

        let norm_nodes = vec![
            n_xf, n_sq, n_sum, n_invk, n_invk_b, n_mean, n_eps, n_eps_b,
            n_var, n_rsq, n_rsq1, n_rsqb, n_norm, n_wf, n_wb, n_scaled, n_ybf16,
        ];
        let idx = GraphIndex::build(&g);
        let tile_rep = tile_loop_replacement(&g, &idx, &norm_nodes, 0.0).expect("valid norm TileLoop");
        let tile_saved = candidate_saved_seconds(&g, &idx, facts, &[&tile_rep], &[]);
        let extra = vec![partition_milp::FusedRegionCandidate {
            id: 42,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: norm_nodes,
            dead_views: vec![],
            saved_seconds: tile_saved,
            atomic_group: None,
            external_operands: None,
            replacement: None,
        }];
        // Disable the single-tile `rms_split_fusion` cost gate so the test isolates Phase-1
        // multi-round composition + Phase-2 atomic-group MILP competition on `[18944, 1024, 128]`.
        let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
        let unified = rewrite_graph_with_tile_loops(&g, facts, &opts, None, &extra, |_| true);
        assert!(
            unified.selected_tile_loops.is_empty(),
            "composed rms_split_fusion must beat standalone norm TileLoop, got {:?}",
            unified.selected_tile_loops
        );
        assert!(
            unified.plan.replacements.iter().any(|r| {
                r.composite_name == "rime.row_norm_fwd"
                    && r.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true))
            }) && unified.plan.replacements.iter().any(|r| {
                r.composite_name == "rime.gemm"
                    && r.attrs.iter().any(|(k, _)| k == "prologue_a")
                    && r.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into()))
            }),
            "rms_split_fusion stats_only + prologue_a swiglu GEMM must win: {:?}",
            unified.plan.replacements
        );

        let mut dominant = extra;
        dominant[0].saved_seconds = 1.0;
        let dropped = rewrite_graph_with_tile_loops(&g, facts, &opts, None, &dominant, |_| true);
        assert_eq!(dropped.selected_tile_loops, vec![42]);
        assert!(
            !dropped.plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd")
                && !dropped
                    .plan
                    .replacements
                    .iter()
                    .any(|r| r.attrs.iter().any(|(k, _)| k == "prologue_a")),
            "winning TileLoop must drop BOTH coupled stats_only and prologue_a members atomically: {:?}",
            dropped.plan.replacements
        );
        assert!(
            dropped.plan.replacements.iter().any(|r| {
                r.composite_name == "rime.gemm"
                    && r.attrs
                        .iter()
                        .any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into()))
                    && r.operands.iter().any(|s| s.value == Some(ybf16[0]))
            }),
            "uncovered downstream SwiGLU GEMM over ybf16 must be recovered when norm TileLoop wins: {:?}",
            dropped.plan.replacements
        );
    }

    /// Verifies that the unified MILP:
    /// 1. Collects competing overlapping alternatives across adjacent `rime.gemm` anchors
    ///    (`GEMM_1 -> Silu -> GEMM_2`) without earlier anchors greedily blinding later ones.
    /// 2. Prices composite-based regions from exact `AdmitOutcome::Admit { timing }`
    ///    deltas (`T_base + T_raw - T_fused`), rejecting slower hooked plans under
    ///    `use_cost_gate: true` even when raw DRAM traffic drops, and flipping the winner cleanly
    ///    between `GEMM_1` epilogue and `GEMM_2` prologue_a according to `planned_seconds`.
    #[test]
    fn plan_seconds_milp_competes_adjacent_gemms_and_rejects_slower_hook() {
        let facts = sm103_facts();
        let sh = Shape::new(Dtype::Bf16, [512, 256]);
        let sh_w = Shape::new(Dtype::Bf16, [256, 256]);
        let gemm_attrs = vec![
            ("b_layout".into(), AttrVal::Str("kn".into())),
            ("accurate".into(), AttrVal::Bool(false)),
        ];

        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![sh.clone()]);
        let (_, w1) = g.push_node(Op::Parameter(1), vec![], vec![sh_w.clone()]);
        let (_, w2) = g.push_node(Op::Parameter(2), vec![], vec![sh_w]);
        let (n_g1, g1) = g.push_node(
            Op::Composite { name: "rime.gemm".into(), version: 1, attrs: gemm_attrs.clone() },
            vec![x[0], w1[0]],
            vec![sh.clone()],
        );
        let (_, mid) = g.push_node(Op::Unary(UnaryOp::Silu), vec![g1[0]], vec![sh.clone()]);
        let (n_g2, g2) = g.push_node(
            Op::Composite { name: "rime.gemm".into(), version: 1, attrs: gemm_attrs },
            vec![mid[0], w2[0]],
            vec![sh.clone()],
        );
        g.outputs = vec![g2[0]];

        let opts = RewriteOptions::default();
        let run_with_quotes = |epi_s: f64, pro_s: f64, tiled_s: Option<f64>| {
            rewrite_graph_with_admission(&g, facts, &opts, |rep| {
                if rep.composite_name == tiled_fused::COMPOSITE_TILED_FUSED_NAME {
                    return match tiled_s {
                        Some(s) => AdmitOutcome::admitted(Some(s)),
                        None => AdmitOutcome::Reject,
                    };
                }
                let has_epi = rep.attrs.iter().any(|(k, _)| k == "hook");
                let has_pro = rep.attrs.iter().any(|(k, _)| k == "prologue_a");
                let secs = if has_epi {
                    epi_s
                } else if has_pro {
                    pro_s
                } else {
                    50e-6
                };
                AdmitOutcome::admitted(Some(secs))
            })
        };

        // 1. Both hooked kernels quote slower than `bare (50 us) + T_raw(Silu)` -> MILP rejects both.
        let both_slow = run_with_quotes(150e-6, 150e-6, Some(200e-6));
        assert!(
            both_slow.replacements.is_empty(),
            "slower plan_seconds() hooks must be rejected under use_cost_gate: {:?}",
            both_slow.replacements
        );

        // 2. GEMM_1 epilogue faster than GEMM_2 prologue_a -> GEMM_1 absorbs Silu.
        let epi_wins = run_with_quotes(49e-6, 51e-6, None);
        assert_eq!(epi_wins.replacements.len(), 1);
        assert_eq!(epi_wins.replacements[0].anchor, n_g1);
        assert!(epi_wins.replacements[0].attrs.iter().any(|(k, _)| k == "hook"));

        // 3. GEMM_2 prologue_a faster than GEMM_1 epilogue -> GEMM_2 absorbs Silu (no greedy theft!).
        let pro_wins = run_with_quotes(51e-6, 49e-6, None);
        assert_eq!(pro_wins.replacements.len(), 1);
        assert_eq!(pro_wins.replacements[0].anchor, n_g2);
        assert!(pro_wins.replacements[0].attrs.iter().any(|(k, _)| k == "prologue_a"));

        // 4. Cross-template `rime.tiled_fused` on raw `Op::Dot -> Op::Dot` (`M=128, K=N=64`):
        //    bare `Op::Dot -> rime.gemm` singletons preserve exact calibrated `0.0` (never
        //    poisoning `all_exact` for the component!). Thus a slower tiled quote (`150 us > 50 + 50 us`)
        //    is strictly rejected (never revived by DRAM fallback!), while a faster tiled quote
        //    (`85 us < 50 + 50 us`) wins and reports exact net saving `15 us`.
        let mut tg = Graph::default();
        let sh_t = Shape::new(Dtype::Bf16, [128, 64]);
        let sh_tw = Shape::new(Dtype::Bf16, [64, 64]);
        let dot = crate::ir::DotDims {
            lhs_batch: vec![],
            rhs_batch: vec![],
            lhs_contract: vec![1],
            rhs_contract: vec![0],
        };
        let (_, tx) = tg.push_node(Op::Parameter(0), vec![], vec![sh_t.clone()]);
        let (_, tw1) = tg.push_node(Op::Parameter(1), vec![], vec![sh_tw.clone()]);
        let (_, tw2) = tg.push_node(Op::Parameter(2), vec![], vec![sh_tw]);
        let (_, tg1) = tg.push_node(Op::Dot(dot.clone()), vec![tx[0], tw1[0]], vec![sh_t]);
        let (_, tg2) = tg.push_node(
            Op::Dot(dot),
            vec![tg1[0], tw2[0]],
            vec![Shape::new(Dtype::F32, [128, 64])],
        );
        tg.outputs = vec![tg2[0]];
        let tiled_loses = rewrite_graph_with_admission(&tg, facts, &opts, |rep| {
            let s = if rep.composite_name == tiled_fused::COMPOSITE_TILED_FUSED_NAME { 150e-6 } else { 50e-6 };
            AdmitOutcome::admitted(Some(s))
        });
        assert!(
            !tiled_loses.replacements.iter().any(|r| r.composite_name == tiled_fused::COMPOSITE_TILED_FUSED_NAME),
            "known-negative calibrated tiled_fused (150us vs 50+50us) must never bypass cost gate via bare Op::Dot: {:?}",
            tiled_loses.replacements
        );
        let tiled_wins = rewrite_graph_with_admission(&tg, facts, &opts, |rep| {
            let s = if rep.composite_name == tiled_fused::COMPOSITE_TILED_FUSED_NAME { 85e-6 } else { 50e-6 };
            AdmitOutcome::admitted(Some(s))
        });
        assert_eq!(tiled_wins.replacements.len(), 1);
        assert_eq!(tiled_wins.replacements[0].composite_name, tiled_fused::COMPOSITE_TILED_FUSED_NAME);
        assert!(
            (tiled_wins.replacements[0].estimated_saved_seconds - 15e-6).abs() < 1e-12,
            "winning tiled_fused must carry accepted net saving 15us, got {}",
            tiled_wins.replacements[0].estimated_saved_seconds
        );

        // 4b. Deterministic reverse-topological absorption of shared peeled helpers: a peeled
        //     `Broadcast` `B` used by both the region and a private `Convert(B)` is absorbed
        //     regardless of HashSet iteration order.
        let mut pg = Graph::default();
        let (_, p_src) = pg.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128])]);
        let (n_bcast, bcast) = pg.push_node(
            Op::Broadcast { dims: vec![0] },
            vec![p_src[0]],
            vec![Shape::new(Dtype::Bf16, [128, 64])],
        );
        let (n_cvt, cvt) = pg.push_node(
            Op::Convert,
            vec![bcast[0]],
            vec![Shape::new(Dtype::F32, [128, 64])],
        );
        let (n_use1, u1) = pg.push_node(
            Op::Unary(UnaryOp::Neg),
            vec![bcast[0]],
            vec![Shape::new(Dtype::Bf16, [128, 64])],
        );
        let (n_use2, u2) = pg.push_node(
            Op::Unary(UnaryOp::Neg),
            vec![cvt[0]],
            vec![Shape::new(Dtype::F32, [128, 64])],
        );
        pg.outputs = vec![u1[0], u2[0]];
        let p_idx = GraphIndex::build(&pg);
        let mut rep_set: HashSet<NodeId> = [n_use1, n_use2].into_iter().collect();
        let final_ops: HashSet<ValueId> = [p_src[0]].into_iter().collect();
        hook_build::absorb_private_peeled_helpers(
            &pg,
            &p_idx,
            &HashSet::new(),
            &HashSet::new(),
            &final_ops,
            &mut rep_set,
        );
        assert!(
            rep_set.contains(&n_cvt) && rep_set.contains(&n_bcast),
            "shared peeled Broadcast B + Convert(B) must both be absorbed deterministically: {rep_set:?}"
        );

        // 5. Phase-2 template-vs-TileLoop competition preserves calibrated GBDT clocks rather than
        //    reverting to raw DRAM savings: a raw SwiGLU (`silu(a) * b`) competing with an equal-coverage
        //    TileLoop flips cleanly according to `rime.swiglu`'s calibrated `plan_seconds()`.
        let mut sg = Graph::default();
        let (_, ga) = sg.push_node(Op::Parameter(0), vec![], vec![sh.clone()]);
        let (_, gb) = sg.push_node(Op::Parameter(1), vec![], vec![sh.clone()]);
        let (n_sig, sig) = sg.push_node(Op::Unary(UnaryOp::Silu), vec![ga[0]], vec![sh.clone()]);
        let (n_mul, mul) = sg.push_node(Op::Binary(BinaryOp::Mul), vec![sig[0], gb[0]], vec![sh.clone()]);
        sg.outputs = vec![mul[0]];
        let s_idx = GraphIndex::build(&sg);
        let tile_nodes = vec![n_sig, n_mul];
        let tile_rep = tile_loop_replacement(&sg, &s_idx, &tile_nodes, 0.0).unwrap();
        let tile_dram = candidate_saved_seconds(&sg, &s_idx, facts, &[&tile_rep], &[]);
        let tile_cal = tile_loop_calibrated_saved_seconds(&sg, &s_idx, facts, &tile_rep).unwrap();
        let extra = vec![partition_milp::FusedRegionCandidate {
            id: 11,
            kind: partition_milp::RegionKind::TileLoop,
            nodes: tile_nodes,
            dead_views: vec![],
            saved_seconds: tile_dram,
            atomic_group: None,
            external_operands: None,
            replacement: None,
        }];
        // Raw unfused SwiGLU on calibrated clock minus `tile_cal` is the TileLoop's fused runtime.
        let unfused_cal = raw_node_unfused_seconds(&sg, &s_idx, facts, n_sig).unwrap()
            + raw_node_unfused_seconds(&sg, &s_idx, facts, n_mul).unwrap();
        let tile_fused_s = unfused_cal - tile_cal;
        // Fast template (0.5x TileLoop runtime) beats TileLoop on calibrated clock.
        let fast = rewrite_graph_with_tile_loops(&sg, facts, &opts, None, &extra, |_| {
            AdmitOutcome::admitted(Some(tile_fused_s * 0.5))
        });
        assert!(fast.selected_tile_loops.is_empty());
        assert_eq!(fast.plan.replacements[0].composite_name, "rime.swiglu");
        // Slow template (1.5x TileLoop runtime, still faster than unfused so Phase 1 admits it)
        // loses to TileLoop in Phase 2 even though both have identical DRAM savings.
        let slow = rewrite_graph_with_tile_loops(&sg, facts, &opts, None, &extra, |_| {
            AdmitOutcome::admitted(Some((tile_fused_s * 1.5).min(unfused_cal * 0.99)))
        });
        assert_eq!(slow.selected_tile_loops, vec![11]);
        assert!(slow.plan.replacements.is_empty());
    }
}
