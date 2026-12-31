//! Exact global fusion region partitioner over Weighted Set Packing with atomic groups and
//! lazy `ContractedDag` cycle-elimination cuts (`#![forbid(unsafe_code)]`).
//!
//! Architecture & trust boundary:
//! - Exposes the shared candidate selection seam (`RegionKind::{Template, TileLoop}`,
//!   `FusedRegionCandidate`, `select_unified_fusion_regions`) designed for both Stage 5 (`rime-xla`
//!   template fusions, running the pure-safe exact solver without C++ dependencies) and native
//!   frontends / Stage 6 (`rime-pjrt` general `TileLoop` clusters alongside template fusions,
//!   optionally accelerated by `rime-highs::HighsOracle::global()`).
//! - External solvers (`rime_algebra::milp::MilpOracle`) are treated strictly as untrusted
//!   oracles: every returned [`MilpProposal`] is independently verified for primal feasibility AND
//!   certified globally optimal (via exact Weak-Duality LP complementary slackness or seeded exact
//!   residual branch-and-bound) before acceptance, plus exact quotient-DAG acyclicity.
//! - If no oracle is supplied or an untrusted proposal is infeasible or suboptimal, a deterministic
//!   exact iterative branch-and-bound solver with dynamic connected-component decomposition and
//!   disjoint clique-cover bounds takes over inside the same lazy cycle-cut loop.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use rime_algebra::milp::{MilpOptionValue, MilpOracle, MilpProblem, MilpProposal};
use rime_facts::exact::ExactSum;

use crate::ir::{Graph, NodeId, Replacement};

/// Integrality tolerance for decoding untrusted `f64` primal columns from a [`MilpOracle`].
const PRIMAL_INT_TOL: f64 = 1e-5;

/// Kind of candidate fused region competing in the global partitioner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionKind {
    /// Hardware template composite replacement (`rime.gemm`, `rime.attention`, `rime.row_norm_fwd`, etc.).
    Template { composite_name: String },
    /// General Stage 6 tile-loop / register-cached fold region lowered outside fixed templates.
    TileLoop,
}

/// One candidate fused region priced on a common CM02 `saved_seconds` scale.
#[derive(Debug, Clone)]
pub struct FusedRegionCandidate {
    /// Caller-assigned stable identifier (typically index into the input slice).
    pub id: usize,
    /// Template composite vs general Stage 6 tile loop.
    pub kind: RegionKind,
    /// Original graph nodes replaced by this candidate region.
    pub nodes: Vec<NodeId>,
    /// Optional intermediate view/cast nodes retired alongside `nodes` (e.g. `rms_split_fusion`).
    pub dead_views: Vec<NodeId>,
    /// Positive CM02/analytic time savings (seconds) relative to executing `nodes` unfused.
    pub saved_seconds: f64,
    /// Optional atomic group ID: all candidates sharing a group ID must be chosen all-or-none
    /// (e.g. split-norm producer + dependent GEMM prologue consumers).
    pub atomic_group: Option<u32>,
    /// Optional explicit external operand values actually consumed by this candidate's lowered
    /// replacement (`rep.operands`), overriding raw HLO `node.operands` for quotient-DAG edge
    /// construction so partial-escape hook fusions (e.g. `row_norm_bwd` + `Convert/Mul` bypassing
    /// an escaping `Reshape`) do not trigger false raw-HLO cycles.
    pub external_operands: Option<Vec<ValueId>>,
    /// Optional composite [`Replacement`] payload for [`RegionKind::Template`] candidates.
    pub replacement: Option<Replacement>,
}

/// Certified globally optimal (or verified acyclic fallback) fusion partition verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionReport {
    /// Sorted indices into the input `candidates` slice selected for contraction.
    pub selected: Vec<usize>,
    /// Exact sum of `candidates[i].saved_seconds` over `selected` (independent of oracle objective).
    pub total_saved_seconds: f64,
    /// Number of MILP oracle / fallback solve iterations executed (1 + lazy cut rounds).
    pub oracle_rounds: usize,
    /// Number of lazy quotient-DAG cycle-elimination cuts added during solving.
    pub cycle_cuts_added: usize,
    /// Whether the exact branch-and-bound fallback was invoked (no oracle or untrusted proposal refused).
    pub used_fallback_exact: bool,
}

/// One effective binary decision variable after contracting each `atomic_group` into a single
/// all-or-none unit.
struct EffectiveVar {
    /// Indices into the caller's `candidates` slice owned by this decision variable.
    candidate_indices: Vec<usize>,
    /// Sorted, deduplicated union of all covered original nodes (`nodes ∪ dead_views`).
    covered_nodes: Vec<NodeId>,
    /// Optional explicit external operand values (set for single-candidate `Template` regions).
    external_operands: Option<Vec<ValueId>>,
    /// Exact Kulisch sum of underlying candidate weights across `candidate_indices`.
    exact_weight: ExactSum,
    /// Single-rounded `f64` weight for the external MILP objective (`exact_weight.finish()`).
    saved_seconds: f64,
}

/// Active no-good cut `(remaining_vars, remaining_upper_bound)` inside the exact B&B solver.
type ActiveCut = (Vec<usize>, usize);

/// Connected subproblem `(active_vars, active_cuts)` produced by dynamic component splitting.
type ActiveSubproblem = (Vec<usize>, Vec<ActiveCut>);

#[inline]
fn exact_gt(a: &ExactSum, b: &ExactSum) -> bool {
    a.at_least(b) && !b.at_least(a)
}

#[inline]
fn exact_cmp(a: &ExactSum, b: &ExactSum) -> std::cmp::Ordering {
    if a.at_least(b) {
        if b.at_least(a) {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Greater
        }
    } else {
        std::cmp::Ordering::Less
    }
}

fn exact_minus_var(a: &ExactSum, candidates: &[FusedRegionCandidate], var: &EffectiveVar) -> ExactSum {
    if !a.at_least(&var.exact_weight) {
        return ExactSum::new();
    }
    let mut rem = *a;
    for &c_idx in &var.candidate_indices {
        rem.add(-candidates[c_idx].saved_seconds);
    }
    if rem.is_negative() {
        ExactSum::new()
    } else {
        rem
    }
}

/// Builds deduplicated node coverage for a candidate, returning `None` if malformed.
fn candidate_node_cover(graph: &Graph, cand: &FusedRegionCandidate) -> Option<Vec<NodeId>> {
    if cand.nodes.is_empty() || !cand.saved_seconds.is_finite() || cand.saved_seconds <= 0.0 {
        return None;
    }
    let n_nodes = graph.nodes.len();
    let mut set: BTreeSet<u32> = BTreeSet::new();
    for &nid in cand.nodes.iter().chain(&cand.dead_views) {
        if (nid.0 as usize) >= n_nodes {
            return None;
        }
        set.insert(nid.0);
    }
    Some(set.into_iter().map(NodeId).collect())
}

/// Precomputed directed data-flow graph + topological ranks over `graph`.
struct GraphEdges {
    n_nodes: usize,
    /// Producer node index for each `ValueId` in `graph.values`.
    val_producer: Vec<Option<usize>>,
    /// Unique directed edges `(u, v)` (`u != v`) where node `v` consumes a value produced by `u`.
    edges: Vec<(usize, usize)>,
    /// Out-adjacency list indexed by node ID for fast local convexity checks.
    out_adj: Vec<Vec<usize>>,
    /// Topological rank of each node (`u -> v` implies `topo_rank[u] < topo_rank[v]`).
    topo_rank: Vec<usize>,
}

impl GraphEdges {
    fn build(graph: &Graph) -> Self {
        let n_nodes = graph.nodes.len();
        let mut val_producer: Vec<Option<usize>> = vec![None; graph.values.len()];
        for (nid, node) in graph.nodes.iter().enumerate() {
            for &rv in &node.results {
                if let Some(slot) = val_producer.get_mut(rv.0 as usize) {
                    *slot = Some(nid);
                }
            }
        }
        let mut edge_set: BTreeSet<(usize, usize)> = BTreeSet::new();
        for (dst, node) in graph.nodes.iter().enumerate() {
            for &ov in &node.operands {
                if let Some(Some(src)) = val_producer.get(ov.0 as usize)
                    && *src != dst
                {
                    edge_set.insert((*src, dst));
                }
            }
        }
        let edges: Vec<(usize, usize)> = edge_set.into_iter().collect();
        let mut out_adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        let mut indeg: Vec<u32> = vec![0; n_nodes];
        for &(u, v) in &edges {
            out_adj[u].push(v);
            indeg[v] += 1;
        }
        let mut q: VecDeque<usize> = (0..n_nodes).filter(|&i| indeg[i] == 0).collect();
        let mut topo_rank: Vec<usize> = vec![0; n_nodes];
        let mut next_rank = 0usize;
        while let Some(u) = q.pop_front() {
            topo_rank[u] = next_rank;
            next_rank += 1;
            for &w in &out_adj[u] {
                indeg[w] -= 1;
                if indeg[w] == 0 {
                    q.push_back(w);
                }
            }
        }
        Self {
            n_nodes,
            val_producer,
            edges,
            out_adj,
            topo_rank,
        }
    }

    /// Fast local convexity check for a single candidate node set `nodes` in `O(|interval|)`:
    /// a subset `S` of a DAG is non-convex iff there exists a path `u -> w -> ... -> v` with
    /// `u, v in S`, `w not in S`, and `min_rank(S) < topo_rank(w) < max_rank(S)`.
    fn is_subset_convex(&self, nodes: &[NodeId]) -> bool {
        if nodes.len() <= 1 {
            return true;
        }
        let mut min_r = usize::MAX;
        let mut max_r = 0usize;
        for &nid in nodes {
            let r = self.topo_rank[nid.0 as usize];
            min_r = min_r.min(r);
            max_r = max_r.max(r);
        }
        if max_r - min_r + 1 == nodes.len() {
            return true;
        }
        let in_set: BTreeSet<usize> = nodes.iter().map(|n| n.0 as usize).collect();
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        for &u in &in_set {
            for &w in &self.out_adj[u] {
                if !in_set.contains(&w) && self.topo_rank[w] < max_r && visited.insert(w) {
                    queue.push_back(w);
                }
            }
        }
        while let Some(cur) = queue.pop_front() {
            for &nxt in &self.out_adj[cur] {
                if in_set.contains(&nxt) {
                    return false;
                }
                if self.topo_rank[nxt] < max_r && visited.insert(nxt) {
                    queue.push_back(nxt);
                }
            }
        }
        true
    }
}

/// Checks whether contracting the chosen effective variables into super-nodes preserves acyclicity
/// of the quotient DAG of `graph`.
///
/// Returns `Ok(())` if the contracted graph is strictly acyclic, or `Err(cycle_vars)` naming the
/// sorted, deduplicated non-empty subset of chosen variable indices lying on a directed cycle in
/// the quotient graph (used directly to emit an exact lazy no-good cut
/// `sum_{v in cycle_vars} x_v <= |cycle_vars| - 1`).
fn check_contraction_acyclic(
    ge: &GraphEdges,
    vars: &[EffectiveVar],
    chosen: &[usize],
) -> Result<(), Vec<usize>> {
    if chosen.is_empty() {
        return Ok(());
    }
    // Map each original node to its quotient component ID:
    // - `0..chosen.len()` for the chosen super-nodes (component `k` corresponds to `chosen[k]`)
    // - `chosen.len()..` for uncovered singleton original nodes.
    let n_super = chosen.len();
    let mut node_comp: Vec<usize> = vec![usize::MAX; ge.n_nodes];
    for (k, &v_idx) in chosen.iter().enumerate() {
        for &nid in &vars[v_idx].covered_nodes {
            node_comp[nid.0 as usize] = k;
        }
    }
    let mut next_comp = n_super;
    for slot in &mut node_comp {
        if *slot == usize::MAX {
            *slot = next_comp;
            next_comp += 1;
        }
    }
    let n_comp = next_comp;

    // Build deduplicated quotient adjacency list and indegrees.
    // For any super-node carrying explicit `external_operands` (`rep.operands`), its true incoming
    // edges are strictly from the producers of those external operands (ignoring bypassed raw-HLO
    // inputs such as an escaping `Reshape` that `rep` no longer reads).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_comp];
    let mut indeg: Vec<u32> = vec![0; n_comp];
    let mut seen_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &(u, v) in &ge.edges {
        let cu = node_comp[u];
        let cv = node_comp[v];
        if cv < n_super && vars[chosen[cv]].external_operands.is_some() {
            continue;
        }
        if cu != cv && seen_edges.insert((cu, cv)) {
            adj[cu].push(cv);
            indeg[cv] += 1;
        }
    }
    for (k, &v_idx) in chosen.iter().enumerate() {
        if let Some(ext_ops) = &vars[v_idx].external_operands {
            for &val in ext_ops {
                if let Some(Some(u)) = ge.val_producer.get(val.0 as usize) {
                    let cu = node_comp[*u];
                    if cu != k && seen_edges.insert((cu, k)) {
                        adj[cu].push(k);
                        indeg[k] += 1;
                    }
                }
            }
        }
    }

    // Kahn's topological sort certifies acyclicity in O(V + E).
    let mut queue: VecDeque<usize> = VecDeque::new();
    for (c, &d) in indeg.iter().enumerate() {
        if d == 0 {
            queue.push_back(c);
        }
    }
    let mut visited = 0usize;
    let mut peeled = vec![false; n_comp];
    while let Some(c) = queue.pop_front() {
        peeled[c] = true;
        visited += 1;
        for &nxt in &adj[c] {
            indeg[nxt] -= 1;
            if indeg[nxt] == 0 {
                queue.push_back(nxt);
            }
        }
    }
    if visited == n_comp {
        return Ok(());
    }

    // Extract one simple directed cycle from the unpeeled subgraph using iterative 3-color DFS.
    // Every cycle in the quotient of a DAG must pass through at least one super-node (`c < n_super`).
    let mut color: Vec<u8> = vec![0; n_comp]; // 0 = unvisited, 1 = on stack, 2 = done
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut path: Vec<usize> = Vec::new();
    let mut pos_in_path: Vec<usize> = vec![usize::MAX; n_comp];

    for start in 0..n_super {
        if peeled[start] || color[start] != 0 {
            continue;
        }
        color[start] = 1;
        pos_in_path[start] = 0;
        path.clear();
        path.push(start);
        stack.clear();
        stack.push((start, 0));

        while let Some((u, edge_i)) = stack.pop() {
            if edge_i < adj[u].len() {
                stack.push((u, edge_i + 1));
                let w = adj[u][edge_i];
                if peeled[w] {
                    continue;
                }
                if color[w] == 1 {
                    let cyc_start = pos_in_path[w];
                    let mut cyc_vars: BTreeSet<usize> = BTreeSet::new();
                    for &comp in &path[cyc_start..] {
                        if comp < n_super {
                            cyc_vars.insert(chosen[comp]);
                        }
                    }
                    debug_assert!(!cyc_vars.is_empty());
                    return Err(cyc_vars.into_iter().collect());
                }
                if color[w] == 0 {
                    color[w] = 1;
                    pos_in_path[w] = path.len();
                    path.push(w);
                    stack.push((w, 0));
                }
            } else {
                color[u] = 2;
                pos_in_path[u] = usize::MAX;
                path.pop();
            }
        }
    }

    // Defensive fallback if an unpeeled cycle somehow evaded super-node roots: cut the whole chosen set.
    let mut fallback: Vec<usize> = chosen.to_vec();
    fallback.sort_unstable();
    fallback.dedup();
    Err(fallback)
}

/// Checks whether contracting each candidate inside `group_covers` individually AND jointly is
/// pairwise node-disjoint and acyclic (convex) in `graph`.
fn build_effective_vars(graph: &Graph, ge: &GraphEdges, candidates: &[FusedRegionCandidate]) -> Vec<EffectiveVar> {
    let mut grouped: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut ungrouped: Vec<usize> = Vec::new();
    for (idx, cand) in candidates.iter().enumerate() {
        if let Some(g) = cand.atomic_group {
            grouped.entry(g).or_default().push(idx);
        } else {
            ungrouped.push(idx);
        }
    }

    let mut vars: Vec<EffectiveVar> = Vec::new();

    for idx in ungrouped {
        let Some(cover) = candidate_node_cover(graph, &candidates[idx]) else {
            continue;
        };
        let mut exact_weight = ExactSum::new();
        exact_weight.add(candidates[idx].saved_seconds);
        let ev = EffectiveVar {
            candidate_indices: vec![idx],
            covered_nodes: cover,
            external_operands: candidates[idx].external_operands.clone(),
            exact_weight,
            saved_seconds: exact_weight.finish(),
        };
        // Prune cyclic single-region candidates locally so every variable in the MILP is
        // individually acyclic and every lazy cut has cardinality >= 2.
        let single_acyclic = if ev.external_operands.is_some() {
            check_contraction_acyclic(ge, std::slice::from_ref(&ev), &[0]).is_ok()
        } else {
            ge.is_subset_convex(&ev.covered_nodes)
        };
        if single_acyclic {
            vars.push(ev);
        }
    }

    for (_, members) in grouped {
        let mut combined_nodes: BTreeSet<u32> = BTreeSet::new();
        let mut total_exact = ExactSum::new();
        let mut member_vars: Vec<EffectiveVar> = Vec::with_capacity(members.len());
        let mut valid = true;
        for &idx in &members {
            let Some(cover) = candidate_node_cover(graph, &candidates[idx]) else {
                valid = false;
                break;
            };
            for &nid in &cover {
                if !combined_nodes.insert(nid.0) {
                    // Two members of the same atomic group overlap on a node -> infeasible group.
                    valid = false;
                    break;
                }
            }
            if !valid {
                break;
            }
            let mut m_exact = ExactSum::new();
            m_exact.add(candidates[idx].saved_seconds);
            total_exact.add(candidates[idx].saved_seconds);
            member_vars.push(EffectiveVar {
                candidate_indices: vec![idx],
                covered_nodes: cover,
                external_operands: candidates[idx].external_operands.clone(),
                exact_weight: m_exact,
                saved_seconds: m_exact.finish(),
            });
        }
        let total_saved = total_exact.finish();
        if !valid || !total_saved.is_finite() || total_saved <= 0.0 || member_vars.is_empty() {
            continue;
        }
        // Check each member locally first, then verify joint multi-member acyclicity.
        if !member_vars.iter().all(|mv| {
            if mv.external_operands.is_some() {
                check_contraction_acyclic(ge, std::slice::from_ref(mv), &[0]).is_ok()
            } else {
                ge.is_subset_convex(&mv.covered_nodes)
            }
        }) {
            continue;
        }
        if member_vars.len() > 1 {
            let all_members: Vec<usize> = (0..member_vars.len()).collect();
            if check_contraction_acyclic(ge, &member_vars, &all_members).is_err() {
                continue;
            }
        }
        vars.push(EffectiveVar {
            candidate_indices: members,
            covered_nodes: combined_nodes.into_iter().map(NodeId).collect(),
            external_operands: None,
            exact_weight: total_exact,
            saved_seconds: total_saved,
        });
    }

    vars
}

/// Checks acyclicity of the actual candidate-level regions (expanding atomic groups into their
/// individual member regions so producer -> consumer edges inside an atomic group stay directed
/// edges between distinct super-nodes rather than collapsed into one self-merged blob).
fn check_selected_candidates_acyclic(
    ge: &GraphEdges,
    candidates: &[FusedRegionCandidate],
    vars: &[EffectiveVar],
    chosen_vars: &[usize],
) -> Result<(), Vec<usize>> {
    if chosen_vars.is_empty() {
        return Ok(());
    }
    let mut expanded: Vec<EffectiveVar> = Vec::new();
    let mut member_to_var: Vec<usize> = Vec::new();
    for &v_idx in chosen_vars {
        for &c_idx in &vars[v_idx].candidate_indices {
            let cand = &candidates[c_idx];
            let mut set: BTreeSet<u32> = BTreeSet::new();
            for &nid in cand.nodes.iter().chain(&cand.dead_views) {
                set.insert(nid.0);
            }
            let mut m_exact = ExactSum::new();
            m_exact.add(cand.saved_seconds);
            expanded.push(EffectiveVar {
                candidate_indices: vec![c_idx],
                covered_nodes: set.into_iter().map(NodeId).collect(),
                external_operands: cand.external_operands.clone(),
                exact_weight: m_exact,
                saved_seconds: cand.saved_seconds,
            });
            member_to_var.push(v_idx);
        }
    }
    let all_idx: Vec<usize> = (0..expanded.len()).collect();
    match check_contraction_acyclic(ge, &expanded, &all_idx) {
        Ok(()) => Ok(()),
        Err(cyc_members) => {
            let mut cut_vars: BTreeSet<usize> = BTreeSet::new();
            for m in cyc_members {
                cut_vars.insert(member_to_var[m]);
            }
            Err(cut_vars.into_iter().collect())
        }
    }
}

/// Builds the sparse CSR Weighted Set Packing MILP plus any accumulated lazy cycle cuts.
fn build_milp_problem(
    vars: &[EffectiveVar],
    node_conflicts: &[Vec<usize>],
    cuts: &[Vec<usize>],
) -> MilpProblem {
    let width = vars.len();
    let cost_vec: Vec<f64> = vars.iter().map(|v| -v.saved_seconds).collect();
    let total_rows = node_conflicts.len() + cuts.len();
    let mut row_data: Vec<f64> = Vec::new();
    let mut row_indices: Vec<i32> = Vec::new();
    let mut row_indptr: Vec<i32> = Vec::with_capacity(total_rows + 1);
    let mut row_lower: Vec<f64> = Vec::with_capacity(total_rows);
    let mut row_upper: Vec<f64> = Vec::with_capacity(total_rows);
    row_indptr.push(0);

    for group in node_conflicts {
        for &v in group {
            row_indices.push(v as i32);
            row_data.push(1.0);
        }
        row_indptr.push(row_indices.len() as i32);
        row_lower.push(0.0);
        row_upper.push(1.0);
    }
    for cut in cuts {
        for &v in cut {
            row_indices.push(v as i32);
            row_data.push(1.0);
        }
        row_indptr.push(row_indices.len() as i32);
        row_lower.push(0.0);
        row_upper.push((cut.len().saturating_sub(1)) as f64);
    }

    MilpProblem {
        width,
        cost_vec,
        row_data,
        row_indices,
        row_indptr,
        row_lower,
        row_upper,
        integrality: vec![1u8; width],
        var_lower: vec![0.0; width],
        var_upper: vec![1.0; width],
    }
}

/// Independently verifies an untrusted [`MilpProposal`] in exact integer arithmetic:
/// checks column width, finiteness, binary integrality within `PRIMAL_INT_TOL`, every node-packing
/// row (`<= 1`), and every active lazy cycle-cut row (`<= |C| - 1`).
fn verify_oracle_proposal(
    proposal: &MilpProposal,
    width: usize,
    node_conflicts: &[Vec<usize>],
    cuts: &[Vec<usize>],
) -> Option<Vec<usize>> {
    if proposal.col_values.len() != width {
        return None;
    }
    let mut bits = vec![false; width];
    let mut chosen = Vec::new();
    for (v, &val) in proposal.col_values.iter().enumerate() {
        if !val.is_finite() {
            return None;
        }
        if (val - 1.0).abs() <= PRIMAL_INT_TOL {
            bits[v] = true;
            chosen.push(v);
        } else if val.abs() <= PRIMAL_INT_TOL {
            bits[v] = false;
        } else {
            return None;
        }
    }
    for group in node_conflicts {
        if group.iter().filter(|&&v| bits[v]).count() > 1 {
            return None;
        }
    }
    for cut in cuts {
        if cut.iter().filter(|&&v| bits[v]).count() >= cut.len() {
            return None;
        }
    }
    Some(chosen)
}

/// Splits `active` vertices into connected components over `conflict_adj` and `cuts`.
fn split_active_components(
    active: &[usize],
    cuts: &[ActiveCut],
    conflict_adj: &[BTreeSet<usize>],
) -> Vec<ActiveSubproblem> {
    if active.len() <= 1 {
        return vec![(active.to_vec(), cuts.to_vec())];
    }
    let active_set: BTreeSet<usize> = active.iter().copied().collect();
    let mut local_cut_adj: HashMap<usize, Vec<usize>> = HashMap::new();
    for (cut_vars, _) in cuts {
        for &u in cut_vars {
            let entry = local_cut_adj.entry(u).or_default();
            for &v in cut_vars {
                if u != v {
                    entry.push(v);
                }
            }
        }
    }
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for &start in active {
        if !visited.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &nb in &conflict_adj[u] {
                if active_set.contains(&nb) && visited.insert(nb) {
                    q.push_back(nb);
                }
            }
            if let Some(cnbs) = local_cut_adj.get(&u) {
                for &nb in cnbs {
                    if active_set.contains(&nb) && visited.insert(nb) {
                        q.push_back(nb);
                    }
                }
            }
        }
        comps.push(comp);
    }
    if comps.len() <= 1 {
        return vec![(active.to_vec(), cuts.to_vec())];
    }
    let mut comp_of: HashMap<usize, usize> = HashMap::with_capacity(active.len());
    for (ci, comp) in comps.iter().enumerate() {
        for &v in comp {
            comp_of.insert(v, ci);
        }
    }
    let mut comp_cuts: Vec<Vec<ActiveCut>> = vec![Vec::new(); comps.len()];
    for cut in cuts {
        if let Some(&v0) = cut.0.first()
            && let Some(&ci) = comp_of.get(&v0)
        {
            comp_cuts[ci].push(cut.clone());
        }
    }
    comps.into_iter().zip(comp_cuts).collect()
}

struct GreedyBound {
    val: ExactSum,
    sel: Vec<usize>,
    ub: ExactSum,
    exact_match: bool,
}

/// Computes a greedy feasible incumbent and an exact Kulisch-summed disjoint clique-cover upper
/// bound on `(active, cuts)`. When `exact_match` is true (`val >= ub` in exact arithmetic), `sel`
/// is mathematically certified globally optimal with zero floating-point rounding uncertainty.
fn greedy_and_clique_bound(
    active: &[usize],
    cuts: &[ActiveCut],
    vars: &[EffectiveVar],
    conflict_adj: &[BTreeSet<usize>],
) -> GreedyBound {
    let mut ordered: Vec<usize> = active.to_vec();
    ordered.sort_by(|&a, &b| {
        exact_cmp(&vars[b].exact_weight, &vars[a].exact_weight).then_with(|| a.cmp(&b))
    });

    // Disjoint clique cover (greedy first-fit in exact descending weight order): each clique's
    // first element is its exact maximum weight, and at most one vertex from each clique can be
    // chosen, so the Kulisch sum of clique maxima is an exact admissible upper bound.
    let mut cliques: Vec<Vec<usize>> = Vec::new();
    let mut ub = ExactSum::new();
    for &v in &ordered {
        if let Some(clq) = cliques
            .iter_mut()
            .find(|c| c.iter().all(|&u| conflict_adj[u].contains(&v)))
        {
            clq.push(v);
        } else {
            ub.merge(&vars[v].exact_weight);
            cliques.push(vec![v]);
        }
    }

    // Greedy feasible incumbent in exact descending weight order respecting conflicts and cuts.
    let mut sel: Vec<usize> = Vec::new();
    let mut sel_set: BTreeSet<usize> = BTreeSet::new();
    let mut val = ExactSum::new();
    let mut cut_counts = vec![0usize; cuts.len()];
    for &v in &ordered {
        if sel_set.iter().any(|&u| conflict_adj[u].contains(&v)) {
            continue;
        }
        let cuts_ok = cuts
            .iter()
            .enumerate()
            .all(|(ci, (cv, lim))| !cv.contains(&v) || cut_counts[ci] < *lim);
        if !cuts_ok {
            continue;
        }
        sel.push(v);
        sel_set.insert(v);
        val.merge(&vars[v].exact_weight);
        for (ci, (cv, _)) in cuts.iter().enumerate() {
            if cv.contains(&v) {
                cut_counts[ci] += 1;
            }
        }
    }

    let exact_match = val.at_least(&ub);
    GreedyBound {
        val,
        sel,
        ub,
        exact_match,
    }
}

/// Propagates fixing `excluded_seed` (and optional `included` vertex) through `active` and `cuts`,
/// applying unit propagation whenever any cut reaches `limit == 0`.
fn propagate_assignment(
    active: &[usize],
    cuts: &[ActiveCut],
    included: Option<usize>,
    excluded_seed: &[usize],
    conflict_adj: &[BTreeSet<usize>],
) -> ActiveSubproblem {
    let mut removed: BTreeSet<usize> = excluded_seed.iter().copied().collect();
    if let Some(v) = included {
        removed.insert(v);
        for &nb in &conflict_adj[v] {
            removed.insert(nb);
        }
    }
    let mut cur_cuts: Vec<ActiveCut> = Vec::with_capacity(cuts.len());
    let mut newly_excluded: Vec<usize> = Vec::new();

    for (cv, lim) in cuts {
        let mut new_lim = *lim;
        let mut satisfied = false;
        let mut rem_vars = Vec::with_capacity(cv.len());
        for &u in cv {
            if Some(u) == included {
                if new_lim == 0 {
                    satisfied = true;
                    break;
                }
                new_lim -= 1;
            } else if removed.contains(&u) {
                satisfied = true;
                break;
            } else {
                rem_vars.push(u);
            }
        }
        if satisfied || rem_vars.is_empty() {
            continue;
        }
        if new_lim == 0 {
            newly_excluded.extend(rem_vars);
        } else if rem_vars.len() > new_lim {
            cur_cuts.push((rem_vars, new_lim));
        }
    }

    while !newly_excluded.is_empty() {
        let mut progressed = false;
        for u in std::mem::take(&mut newly_excluded) {
            if removed.insert(u) {
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
        let mut next_cuts = Vec::with_capacity(cur_cuts.len());
        for (cv, lim) in cur_cuts {
            if cv.iter().any(|u| removed.contains(u)) {
                continue;
            }
            if lim == 0 {
                newly_excluded.extend(cv);
            } else if cv.len() > lim {
                next_cuts.push((cv, lim));
            }
        }
        cur_cuts = next_cuts;
    }

    let next_active: Vec<usize> = active
        .iter()
        .copied()
        .filter(|v| !removed.contains(v))
        .collect();
    (next_active, cur_cuts)
}

/// Independently certifies optimality of a verified primal binary solution `chosen` using exact
/// Kulisch Weak-Duality complementary slackness on untrusted LP row duals (`solve_lp`):
/// 1. Every row `r` with `lambda_r = (-row_dual[r]).max(0.0) > 0` MUST be tight in exact integer
///    arithmetic (`sum_{v in r} x_v == b_r`).
/// 2. In exact Kulisch arithmetic over underlying candidate weights (`ExactSum`), every chosen `v`
///    satisfies `sum_{r containing v} lambda_r <= w_v` and every unchosen `v` satisfies
///    `sum_{r containing v} lambda_r >= w_v`, proving `sum w_v x'_v <= sum w_v x_v` for every
///    feasible `x' in {0, 1}^n` with zero floating-point rounding uncertainty.
fn certify_lp_complementary_slackness(
    vars: &[EffectiveVar],
    node_conflicts: &[Vec<usize>],
    cuts: &[Vec<usize>],
    chosen: &[usize],
    row_duals: &[f64],
) -> bool {
    let total_rows = node_conflicts.len() + cuts.len();
    if row_duals.len() != total_rows {
        return false;
    }
    let mut is_chosen = vec![false; vars.len()];
    for &v in chosen {
        is_chosen[v] = true;
    }
    let mut dual_sum = vec![ExactSum::new(); vars.len()];
    for (r_idx, &raw_y) in row_duals.iter().enumerate() {
        if !raw_y.is_finite() {
            return false;
        }
        let lambda = (-raw_y).max(0.0);
        if lambda == 0.0 {
            continue;
        }
        let (row_vars, rhs) = if r_idx < node_conflicts.len() {
            (node_conflicts[r_idx].as_slice(), 1usize)
        } else {
            let cut = &cuts[r_idx - node_conflicts.len()];
            (cut.as_slice(), cut.len().saturating_sub(1))
        };
        let lhs = row_vars.iter().filter(|&&v| is_chosen[v]).count();
        if lhs != rhs {
            return false;
        }
        for &v in row_vars {
            dual_sum[v].add(lambda);
        }
    }
    for (v, ev) in vars.iter().enumerate() {
        if is_chosen[v] {
            if !ev.exact_weight.at_least(&dual_sum[v]) {
                return false;
            }
        } else if !dual_sum[v].at_least(&ev.exact_weight) {
            return false;
        }
    }
    true
}

/// Exact iterative Weighted Set Packing + arbitrary no-good cut solver with dynamic connected-
/// component decomposition, Kulisch `ExactSum` disjoint clique-cover bounds, and unit propagation
/// (zero recursion, zero node cap, zero rounding or epsilon loss across underlying candidate weights).
fn solve_exact_bnb(
    candidates: &[FusedRegionCandidate],
    vars: &[EffectiveVar],
    node_conflicts: &[Vec<usize>],
    cuts: &[Vec<usize>],
    seed: Option<(ExactSum, Vec<usize>)>,
) -> (ExactSum, Vec<usize>) {
    let n = vars.len();
    if n == 0 {
        return (ExactSum::new(), Vec::new());
    }

    let mut conflict_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for group in node_conflicts {
        for &u in group {
            for &v in group {
                if u != v {
                    conflict_adj[u].insert(v);
                }
            }
        }
    }

    let mut initial_forbidden: Vec<usize> = Vec::new();
    let mut initial_cuts: Vec<ActiveCut> = Vec::new();
    for cut in cuts {
        if cut.len() == 1 {
            initial_forbidden.push(cut[0]);
        } else if cut.len() >= 2 {
            initial_cuts.push((cut.clone(), cut.len() - 1));
        }
    }
    let all_vars: Vec<usize> = (0..n).collect();
    let (root_active, root_cuts) =
        propagate_assignment(&all_vars, &initial_cuts, None, &initial_forbidden, &conflict_adj);

    struct PivotExcludeFrame {
        pivot: usize,
        seed_val: ExactSum,
        seed_sel: Vec<usize>,
        active_exc: Vec<usize>,
        cuts_exc: Vec<ActiveCut>,
        min_lb: ExactSum,
    }

    enum Frame {
        Solve {
            active: Vec<usize>,
            cuts: Vec<ActiveCut>,
            lb: ExactSum,
        },
        SumComponents {
            count: usize,
        },
        AddPivotThenExclude(Box<PivotExcludeFrame>),
        MaxTwo,
    }

    let root_lb = seed.as_ref().map_or_else(ExactSum::new, |(v, _)| *v);
    let mut frames: Vec<Frame> = vec![Frame::Solve {
        active: root_active,
        cuts: root_cuts,
        lb: root_lb,
    }];
    let mut results: Vec<(ExactSum, Vec<usize>)> = Vec::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Solve { active, cuts, lb } => {
                if active.is_empty() {
                    results.push((ExactSum::new(), Vec::new()));
                    continue;
                }
                if active.len() == 1 {
                    let v = active[0];
                    results.push((vars[v].exact_weight, vec![v]));
                    continue;
                }
                let comps = split_active_components(&active, &cuts, &conflict_adj);
                if comps.len() > 1 {
                    frames.push(Frame::SumComponents { count: comps.len() });
                    for (ca, cc) in comps.into_iter().rev() {
                        frames.push(Frame::Solve {
                            active: ca,
                            cuts: cc,
                            lb: ExactSum::new(),
                        });
                    }
                    continue;
                }

                let gb = greedy_and_clique_bound(&active, &cuts, vars, &conflict_adj);
                if gb.exact_match {
                    results.push((gb.val, gb.sel));
                    continue;
                }
                if !gb.ub.at_least(&lb) {
                    results.push((ExactSum::new(), Vec::new()));
                    continue;
                }
                let eff_lb = if gb.val.at_least(&lb) { gb.val } else { lb };

                let active_set: BTreeSet<usize> = active.iter().copied().collect();
                let pivot = *active
                    .iter()
                    .max_by(|&&a, &&b| {
                        let deg = |u: usize| {
                            let cdeg = conflict_adj[u]
                                .iter()
                                .filter(|nb| active_set.contains(nb))
                                .count();
                            let kdeg = cuts.iter().filter(|(cv, _)| cv.contains(&u)).count();
                            cdeg + kdeg
                        };
                        deg(a)
                            .cmp(&deg(b))
                            .then_with(|| exact_cmp(&vars[a].exact_weight, &vars[b].exact_weight))
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap();
                let (active_inc, cuts_inc) =
                    propagate_assignment(&active, &cuts, Some(pivot), &[], &conflict_adj);
                let (active_exc, cuts_exc) =
                    propagate_assignment(&active, &cuts, None, &[pivot], &conflict_adj);

                let inc_lb = exact_minus_var(&eff_lb, candidates, &vars[pivot]);
                frames.push(Frame::AddPivotThenExclude(Box::new(PivotExcludeFrame {
                    pivot,
                    seed_val: gb.val,
                    seed_sel: gb.sel,
                    active_exc,
                    cuts_exc,
                    min_lb: eff_lb,
                })));
                frames.push(Frame::Solve {
                    active: active_inc,
                    cuts: cuts_inc,
                    lb: inc_lb,
                });
            }
            Frame::SumComponents { count } => {
                let mut total_val = ExactSum::new();
                let mut total_sel = Vec::new();
                for _ in 0..count {
                    let (v, s) = results.pop().unwrap();
                    total_val.merge(&v);
                    total_sel.extend(s);
                }
                results.push((total_val, total_sel));
            }
            Frame::AddPivotThenExclude(frame) => {
                let PivotExcludeFrame {
                    pivot,
                    seed_val,
                    seed_sel,
                    active_exc,
                    cuts_exc,
                    min_lb,
                } = *frame;
                let (mut inc_total, mut sub_sel) = results.pop().unwrap();
                inc_total.merge(&vars[pivot].exact_weight);
                sub_sel.push(pivot);
                let (best_val, best_sel) = if exact_gt(&seed_val, &inc_total) {
                    (seed_val, seed_sel)
                } else {
                    (inc_total, sub_sel)
                };
                let lb_exc = if best_val.at_least(&min_lb) {
                    best_val
                } else {
                    min_lb
                };
                results.push((best_val, best_sel));
                frames.push(Frame::MaxTwo);
                frames.push(Frame::Solve {
                    active: active_exc,
                    cuts: cuts_exc,
                    lb: lb_exc,
                });
            }
            Frame::MaxTwo => {
                let (val_exc, sel_exc) = results.pop().unwrap();
                let (val_inc, sel_inc) = results.pop().unwrap();
                if exact_gt(&val_exc, &val_inc) {
                    results.push((val_exc, sel_exc));
                } else {
                    results.push((val_inc, sel_inc));
                }
            }
        }
    }

    let (mut best_val, mut best) = results.pop().unwrap_or_else(|| (ExactSum::new(), Vec::new()));
    if let Some((sv, ssel)) = seed
        && exact_gt(&sv, &best_val)
    {
        best_val = sv;
        best = ssel;
    }
    best.sort_unstable();
    (best_val, best)
}

/// Solves the global unified fusion region selection problem over `candidates` (combining both
/// [`RegionKind::Template`] and [`RegionKind::TileLoop`] candidates on one shared `saved_seconds`
/// objective) subject to node-disjointness, atomic-group coherence, and exact quotient-DAG
/// acyclicity in `graph`.
pub fn select_unified_fusion_regions(
    graph: &Graph,
    candidates: &[FusedRegionCandidate],
    oracle: Option<&dyn MilpOracle>,
    solver_options: &[(String, MilpOptionValue)],
) -> PartitionReport {
    select_unified_fusion_regions_with_cuts(graph, candidates, &[], oracle, solver_options)
}

/// Same as [`select_unified_fusion_regions`] with caller-supplied forbidden candidate subsets
/// (each entry `F` enforces `sum_{c in F} x_c <= |F| - 1`, used to re-solve cleanly if a higher-
/// level `ContractedDag` value-erasure check rejects a chosen combination).
pub fn select_unified_fusion_regions_with_cuts(
    graph: &Graph,
    candidates: &[FusedRegionCandidate],
    forbidden_candidate_subsets: &[Vec<usize>],
    oracle: Option<&dyn MilpOracle>,
    solver_options: &[(String, MilpOptionValue)],
) -> PartitionReport {
    let ge = GraphEdges::build(graph);
    let vars = build_effective_vars(graph, &ge, candidates);
    if vars.is_empty() {
        return PartitionReport {
            selected: Vec::new(),
            total_saved_seconds: 0.0,
            oracle_rounds: 0,
            cycle_cuts_added: 0,
            used_fallback_exact: false,
        };
    }

    let mut cand_to_var: HashMap<usize, usize> = HashMap::new();
    for (v_idx, ev) in vars.iter().enumerate() {
        for &c_idx in &ev.candidate_indices {
            cand_to_var.insert(c_idx, v_idx);
        }
    }

    // Build minimal set of node-conflict cliques (only nodes covered by >= 2 effective vars).
    let mut node_to_vars: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (v_idx, ev) in vars.iter().enumerate() {
        for &nid in &ev.covered_nodes {
            node_to_vars.entry(nid.0).or_default().push(v_idx);
        }
    }
    let mut conflict_set: BTreeSet<Vec<usize>> = BTreeSet::new();
    for (_, mut vs) in node_to_vars {
        if vs.len() >= 2 {
            vs.sort_unstable();
            vs.dedup();
            conflict_set.insert(vs);
        }
    }
    let node_conflicts: Vec<Vec<usize>> = conflict_set.into_iter().collect();

    let mut cuts: Vec<Vec<usize>> = Vec::new();
    let mut seen_cuts: BTreeSet<Vec<usize>> = BTreeSet::new();
    for fsub in forbidden_candidate_subsets {
        let mut mapped: Vec<usize> = Vec::new();
        let mut all_present = !fsub.is_empty();
        for &c_idx in fsub {
            if let Some(&v_idx) = cand_to_var.get(&c_idx) {
                mapped.push(v_idx);
            } else {
                all_present = false;
                break;
            }
        }
        if all_present {
            mapped.sort_unstable();
            mapped.dedup();
            if seen_cuts.insert(mapped.clone()) {
                cuts.push(mapped);
            }
        }
    }

    let mut oracle_rounds = 0usize;
    let mut cycle_cuts_added = 0usize;
    let mut used_fallback_exact = oracle.is_none();

    loop {
        oracle_rounds += 1;
        let chosen_vars = if node_conflicts.is_empty() && cuts.is_empty() {
            // Unconstrained positive-weight binary problem: unique optimum selects every variable.
            (0..vars.len()).collect::<Vec<usize>>()
        } else if let Some(milp) = oracle {
            let problem = build_milp_problem(&vars, &node_conflicts, &cuts);
            match milp
                .solve(&problem, solver_options)
                .ok()
                .and_then(|prop| verify_oracle_proposal(&prop, vars.len(), &node_conflicts, &cuts))
            {
                Some(verified) => {
                    let mut primal_exact = ExactSum::new();
                    for &v in &verified {
                        primal_exact.merge(&vars[v].exact_weight);
                    }
                    let lp_certified = milp
                        .solve_lp(&problem, solver_options)
                        .ok()
                        .flatten()
                        .is_some_and(|lp| {
                            certify_lp_complementary_slackness(
                                &vars,
                                &node_conflicts,
                                &cuts,
                                &verified,
                                &lp.row_duals,
                            )
                        });
                    if lp_certified {
                        verified
                    } else {
                        let (exact_val, exact_sel) = solve_exact_bnb(
                            candidates,
                            &vars,
                            &node_conflicts,
                            &cuts,
                            Some((primal_exact, verified.clone())),
                        );
                        if exact_gt(&exact_val, &primal_exact) {
                            used_fallback_exact = true;
                            exact_sel
                        } else {
                            verified
                        }
                    }
                }
                None => {
                    used_fallback_exact = true;
                    solve_exact_bnb(candidates, &vars, &node_conflicts, &cuts, None).1
                }
            }
        } else {
            solve_exact_bnb(candidates, &vars, &node_conflicts, &cuts, None).1
        };

        match check_selected_candidates_acyclic(&ge, candidates, &vars, &chosen_vars) {
            Ok(()) => {
                let mut selected: Vec<usize> = Vec::new();
                let mut total_exact = ExactSum::new();
                for v_idx in chosen_vars {
                    for &c_idx in &vars[v_idx].candidate_indices {
                        selected.push(c_idx);
                        total_exact.add(candidates[c_idx].saved_seconds);
                    }
                }
                selected.sort_unstable();
                return PartitionReport {
                    selected,
                    total_saved_seconds: total_exact.finish(),
                    oracle_rounds,
                    cycle_cuts_added,
                    used_fallback_exact,
                };
            }
            Err(cycle_cut) => {
                debug_assert!(
                    seen_cuts.insert(cycle_cut.clone()),
                    "verified feasible solution violated an already-active cycle cut: {cycle_cut:?}"
                );
                cuts.push(cycle_cut);
                cycle_cuts_added += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinaryOp, Dtype, Op, Shape, UnaryOp};
    use rime_algebra::milp::{MilpError, MilpSolverIdentity};
    use rime_highs::HighsOracle;

    fn make_chain_graph(n: usize) -> Graph {
        let mut g = Graph::default();
        let (_, p) = g.push_node(
            Op::Parameter(0),
            vec![],
            vec![Shape::new(Dtype::Bf16, vec![128, 128])],
        );
        let mut prev = p[0];
        for _ in 0..n {
            let (_, res) = g.push_node(
                Op::Unary(UnaryOp::Neg),
                vec![prev],
                vec![Shape::new(Dtype::Bf16, vec![128, 128])],
            );
            prev = res[0];
        }
        g.outputs = vec![prev];
        g
    }

    #[test]
    fn highs_oracle_beats_greedy_and_enforces_atomic_groups() {
        // Chain of 4 ops: n1 -> n2 -> n3 -> n4 (nodes 1..=4, param at node 0).
        // Greedy picks middle candidate {n2, n3} (weight 10) first, blocking {n1, n2} (7) and
        // {n3, n4} (7) whose joint weight is 14 > 10. Mixes Template + TileLoop candidates AND an
        // atomic group across a second disconnected branch.
        let g = make_chain_graph(4);
        let candidates = vec![
            FusedRegionCandidate {
                id: 0,
                kind: RegionKind::Template { composite_name: "rime.gemm".into() },
                nodes: vec![NodeId(2), NodeId(3)],
                dead_views: vec![],
                saved_seconds: 10.0e-6,
                atomic_group: None,
                external_operands: None,
                replacement: None,
            },
            FusedRegionCandidate {
                id: 1,
                kind: RegionKind::Template { composite_name: "rime.row_norm_fwd".into() },
                nodes: vec![NodeId(1), NodeId(2)],
                dead_views: vec![],
                saved_seconds: 7.0e-6,
                atomic_group: None,
                external_operands: None,
                replacement: None,
            },
            FusedRegionCandidate {
                id: 2,
                kind: RegionKind::TileLoop,
                nodes: vec![NodeId(3), NodeId(4)],
                dead_views: vec![],
                saved_seconds: 7.0e-6,
                atomic_group: None,
                external_operands: None,
                replacement: None,
            },
        ];

        let highs = HighsOracle::global();
        let rep_highs = select_unified_fusion_regions(&g, &candidates, Some(highs), &[]);
        assert_eq!(rep_highs.selected, vec![1, 2]);
        assert!((rep_highs.total_saved_seconds - 14.0e-6).abs() < 1e-12);
        assert!(!rep_highs.used_fallback_exact);
        assert_eq!(rep_highs.cycle_cuts_added, 0);

        let rep_bnb = select_unified_fusion_regions(&g, &candidates, None, &[]);
        assert_eq!(rep_bnb.selected, rep_highs.selected);
        assert!((rep_bnb.total_saved_seconds - rep_highs.total_saved_seconds).abs() < 1e-12);
        assert!(rep_bnb.used_fallback_exact);

        // Atomic group test: candidates 1 and 2 share atomic_group=Some(7), while candidate 3
        // overlaps candidate 2 with weight 12.0 > 7.0 but < 14.0, so atomic group {1, 2} wins;
        // raising candidate 3 to 15.0 must drop BOTH 1 and 2 together (all-or-none).
        let mut grouped = candidates;
        grouped[1].atomic_group = Some(7);
        grouped[2].atomic_group = Some(7);
        grouped.push(FusedRegionCandidate {
            id: 3,
            kind: RegionKind::TileLoop,
            nodes: vec![NodeId(4)],
            dead_views: vec![],
            saved_seconds: 15.0e-6,
            atomic_group: None,
            external_operands: None,
            replacement: None,
        });
        let rep_atomic = select_unified_fusion_regions(&g, &grouped, Some(highs), &[]);
        // Candidate 0 ({2,3}, 10.0) + Candidate 3 ({4}, 15.0) = 25.0 beats atomic {1,2} (14.0)
        // and proves candidate 1 is NOT left selected without candidate 2.
        assert_eq!(rep_atomic.selected, vec![0, 3]);
        assert!((rep_atomic.total_saved_seconds - 25.0e-6).abs() < 1e-12);
    }

    #[test]
    fn lazy_cycle_cuts_prevent_cross_region_contraction_cycle() {
        // Two parallel chains with cross edges:
        //   a0 (1) -> a1 (2) -> b1 (4)
        //   b0 (3) -> b1 (4)
        //   b0 (3) -> a1 (2)   Wait: DAG edges: 1->2, 1->4, 3->4, 3->2? Even simpler:
        //   p0 (0) -> n1 (1) -> n2 (2) -> n3 (3)
        //          -> n4 (4) -> n5 (5)
        //   cross edges: n1 -> n5 and n4 -> n2:
        //   Region A = {n1, n2} (has edge n1 -> n5 into Region B)
        //   Region B = {n4, n5} (has edge n4 -> n2 into Region A)
        //   Individually A and B are both convex and node-disjoint, YET contracting BOTH A and B
        //   simultaneously creates the 2-cycle A <-> B!
        let mut g = Graph::default();
        let (_, p_res) = g.push_node(
            Op::Parameter(0),
            vec![],
            vec![Shape::new(Dtype::F32, vec![64, 64])],
        );
        let p = p_res[0];
        let (n1, v1) = g.push_node(
            Op::Unary(UnaryOp::Neg),
            vec![p],
            vec![Shape::new(Dtype::F32, vec![64, 64])],
        );
        let (n4, v4) = g.push_node(
            Op::Unary(UnaryOp::Exp),
            vec![p],
            vec![Shape::new(Dtype::F32, vec![64, 64])],
        );
        let (n2, v2) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![v1[0], v4[0]],
            vec![Shape::new(Dtype::F32, vec![64, 64])],
        );
        let (n5, v5) = g.push_node(
            Op::Binary(BinaryOp::Mul),
            vec![v4[0], v1[0]],
            vec![Shape::new(Dtype::F32, vec![64, 64])],
        );
        g.outputs = vec![v2[0], v5[0]];

        let candidates = vec![
            FusedRegionCandidate {
                id: 0,
                kind: RegionKind::Template { composite_name: "rime.row_map".into() },
                nodes: vec![n1, n2],
                dead_views: vec![],
                saved_seconds: 5.0e-6,
                atomic_group: None,
                external_operands: None,
                replacement: None,
            },
            FusedRegionCandidate {
                id: 1,
                kind: RegionKind::TileLoop,
                nodes: vec![n4, n5],
                dead_views: vec![],
                saved_seconds: 9.0e-6,
                atomic_group: None,
                external_operands: None,
                replacement: None,
            },
        ];

        let highs = HighsOracle::global();
        let rep = select_unified_fusion_regions(&g, &candidates, Some(highs), &[]);
        assert_eq!(rep.selected, vec![1], "lazy cycle cut must eliminate A+B 2-cycle and keep higher-saving B");
        assert_eq!(rep.cycle_cuts_added, 1);
        assert_eq!(rep.oracle_rounds, 2);
        assert!(!rep.used_fallback_exact);

        let rep_bnb = select_unified_fusion_regions(&g, &candidates, None, &[]);
        assert_eq!(rep_bnb.selected, vec![1]);
        assert_eq!(rep_bnb.cycle_cuts_added, 1);
    }

    fn test_oracle_identity(solver_name: &'static str) -> Result<MilpSolverIdentity, MilpError> {
        Ok(MilpSolverIdentity {
            solver_name,
            major: 0,
            minor: 0,
            patch: 0,
            options: vec![],
            defaults: vec![],
            feasible_slack: 0.0,
            checker_version: 1,
        })
    }

    #[test]
    fn untrusted_corrupted_oracle_proposal_is_rejected_and_exact_fallback_recovers() {
        struct LyingOracle;
        impl MilpOracle for LyingOracle {
            fn identity(&self, _: &[(String, MilpOptionValue)]) -> Result<MilpSolverIdentity, MilpError> {
                test_oracle_identity("lying")
            }
            fn solve(&self, p: &MilpProblem, _: &[(String, MilpOptionValue)]) -> Result<MilpProposal, MilpError> {
                // Illegally selects ALL overlapping variables = 1.0!
                Ok(MilpProposal {
                    objective: -1e9,
                    col_values: vec![1.0; p.width],
                    dual_bound: None,
                })
            }
        }

        let g = make_chain_graph(3);
        let candidates = vec![
            FusedRegionCandidate {
                id: 0,
                kind: RegionKind::Template { composite_name: "rime.gemm".into() },
                nodes: vec![NodeId(1), NodeId(2)],
                dead_views: vec![],
                saved_seconds: 8.0e-6,
                atomic_group: None,
                external_operands: None,
                replacement: None,
            },
            FusedRegionCandidate {
                id: 1,
                kind: RegionKind::TileLoop,
                nodes: vec![NodeId(2), NodeId(3)],
                dead_views: vec![],
                saved_seconds: 11.0e-6,
                atomic_group: None,
                external_operands: None,
                replacement: None,
            },
        ];
        let rep = select_unified_fusion_regions(&g, &candidates, Some(&LyingOracle), &[]);
        assert!(rep.used_fallback_exact, "infeasible overlapping oracle witness must be rejected");
        assert_eq!(rep.selected, vec![1]);
        assert!((rep.total_saved_seconds - 11.0e-6).abs() < 1e-12);

        // Feasible-but-suboptimal lie: returns all zeros `[0.0, 0.0]` with false `objective` and
        // `dual_bound`. Independent optimality verification must reject it and recover `[1]` (11e-6).
        struct SuboptimalZeroOracle;
        impl MilpOracle for SuboptimalZeroOracle {
            fn identity(&self, _: &[(String, MilpOptionValue)]) -> Result<MilpSolverIdentity, MilpError> {
                test_oracle_identity("subopt")
            }
            fn solve(&self, p: &MilpProblem, _: &[(String, MilpOptionValue)]) -> Result<MilpProposal, MilpError> {
                Ok(MilpProposal {
                    objective: -1e9,
                    col_values: vec![0.0; p.width],
                    dual_bound: Some(-1e9),
                })
            }
        }
        let rep_subopt = select_unified_fusion_regions(&g, &candidates, Some(&SuboptimalZeroOracle), &[]);
        assert!(
            rep_subopt.used_fallback_exact,
            "feasible suboptimal all-zero oracle proposal must be rejected by optimality verification"
        );
        assert_eq!(rep_subopt.selected, vec![1]);
        assert!((rep_subopt.total_saved_seconds - 11.0e-6).abs() < 1e-12);

        // Partial-escape non-convex contraction witness (`n1 -> n2 -> n3`, `nodes = [n1, n3]`):
        // when `external_operands` bypasses `n2` (e.g. `row_norm_bwd` absorbing `Convert/Mul` while
        // `Reshape` escapes), contraction is acyclic and MUST be selected; when `external_operands`
        // actually reads `n2`'s output (or is `None`), the cycle `S -> n2 -> S` MUST be rejected!
        let p_val = g.node(NodeId(0)).results[0];
        let n2_val = g.node(NodeId(2)).results[0];
        let bypass_cand = vec![FusedRegionCandidate {
            id: 0,
            kind: RegionKind::Template { composite_name: "rime.row_norm_bwd".into() },
            nodes: vec![NodeId(1), NodeId(3)],
            dead_views: vec![],
            saved_seconds: 5.0e-6,
            atomic_group: None,
            external_operands: Some(vec![p_val]),
            replacement: None,
        }];
        let rep_ok = select_unified_fusion_regions(&g, &bypass_cand, None, &[]);
        assert_eq!(rep_ok.selected, vec![0], "partial-escape bypass candidate must be acyclic");
        let mut cyc_cand = bypass_cand;
        cyc_cand[0].external_operands = Some(vec![p_val, n2_val]);
        let rep_cyc = select_unified_fusion_regions(&g, &cyc_cand, None, &[]);
        assert!(rep_cyc.selected.is_empty(), "true cycle reading bypassed intermediate must be rejected");
    }

    #[test]
    fn exact_bnb_solves_hub_connected_40_pair_counterexample_without_cap_or_epsilon() {
        // Adversarial component counterexample:
        // - Pair {n1, n2} weight 10 vs singletons {n1} weight 6 and {n2} weight 6 (sum 12 > 10),
        // - 40 disjoint nodes n3..=n42, each with TWO competing weight-1.0 candidates (one slightly
        //   higher by 2e-15 on node n3 to test zero epsilon pruning!),
        // - One whole-chain hub candidate covering all 42 nodes with weight 0.5, joining all 84
        //   candidates into ONE connected component.
        // Dynamic component decomposition + clique-cover upper bound + pivot selection must find
        // the exact global optimum (12 + 40 + 2e-15) instantaneously with zero node cap.
        let g = make_chain_graph(42);
        let mut cands: Vec<FusedRegionCandidate> = Vec::with_capacity(84);
        let make_cand = |id: usize, kind: RegionKind, nodes: Vec<NodeId>, saved_seconds: f64| FusedRegionCandidate {
            id,
            kind,
            nodes,
            dead_views: vec![],
            saved_seconds,
            atomic_group: None,
            external_operands: None,
            replacement: None,
        };
        cands.push(make_cand(0, RegionKind::Template { composite_name: "rime.gemm".into() }, vec![NodeId(1), NodeId(2)], 10.0));
        cands.push(make_cand(1, RegionKind::TileLoop, vec![NodeId(1)], 6.0));
        cands.push(make_cand(2, RegionKind::TileLoop, vec![NodeId(2)], 6.0));
        for k in 0..40u32 {
            let nid = NodeId(3 + k);
            let bonus = if k == 0 { 2e-15 } else { 0.0 };
            cands.push(make_cand(cands.len(), RegionKind::Template { composite_name: "rime.row_map".into() }, vec![nid], 1.0));
            cands.push(make_cand(cands.len(), RegionKind::TileLoop, vec![nid], 1.0 + bonus));
        }
        cands.push(make_cand(cands.len(), RegionKind::TileLoop, (1..=42).map(NodeId).collect(), 0.5));

        let highs = HighsOracle::global();
        let rep_highs = select_unified_fusion_regions(&g, &cands, Some(highs), &[]);
        let rep_bnb = select_unified_fusion_regions(&g, &cands, None, &[]);
        assert!(rep_bnb.selected.contains(&1) && rep_bnb.selected.contains(&2));
        assert!(!rep_bnb.selected.contains(&0));
        assert!(rep_bnb.selected.contains(&4), "must pick 1.0 + 2e-15 over 1.0 without epsilon drop");
        assert_eq!(rep_bnb.selected.len(), 42);
        assert!((rep_bnb.total_saved_seconds - 52.0).abs() < 1e-12);
        assert!(rep_highs.selected.contains(&1) && rep_highs.selected.contains(&2));
        assert!(rep_highs.selected.contains(&4), "HiGHS + exact verifier must select #4 (1.0 + 2e-15)");
        assert!(!rep_highs.selected.contains(&3));
        assert!((rep_highs.total_saved_seconds - 52.0).abs() < 1e-12);

        // Lying near-tie oracle: returns the feasible 52.0 selection with #3 (1.0) instead of #4
        // (1.0 + 2e-15), whose difference is below half an ULP at sum 52.0. Exact Shewchuk
        // expansion comparison must reject the suboptimal near-tie and recover #4!
        struct NearTieLyingOracle;
        impl MilpOracle for NearTieLyingOracle {
            fn identity(&self, _: &[(String, MilpOptionValue)]) -> Result<MilpSolverIdentity, MilpError> {
                test_oracle_identity("neartie")
            }
            fn solve(&self, p: &MilpProblem, _: &[(String, MilpOptionValue)]) -> Result<MilpProposal, MilpError> {
                let mut cols = vec![0.0; p.width];
                cols[1] = 1.0;
                cols[2] = 1.0;
                // Pick #3 (1.0) instead of #4 (1.0 + 2e-15), plus one from each remaining 39 pairs.
                for k in 0..40usize {
                    cols[3 + 2 * k] = 1.0;
                }
                Ok(MilpProposal {
                    objective: -52.0,
                    col_values: cols,
                    dual_bound: Some(-52.0),
                })
            }
        }
        let rep_nt = select_unified_fusion_regions(&g, &cands, Some(&NearTieLyingOracle), &[]);
        assert!(
            rep_nt.used_fallback_exact,
            "near-tie lying oracle picking #3 over #4 must be rejected by exact sum comparison"
        );
        assert!(rep_nt.selected.contains(&4) && !rep_nt.selected.contains(&3));

        // Standalone B&B rounding witness: `{1, 2}` weight 10.0 vs `{1}` weight 6.0 + `{2}`
        // weight 4.000000000000001 (sum rounds to 10.0 in f64, yet strictly > 10.0 in ExactSum).
        let g2 = make_chain_graph(2);
        let round_cands = vec![
            make_cand(0, RegionKind::Template { composite_name: "rime.gemm".into() }, vec![NodeId(1), NodeId(2)], 10.0),
            make_cand(1, RegionKind::TileLoop, vec![NodeId(1)], 6.0),
            make_cand(2, RegionKind::TileLoop, vec![NodeId(2)], 4.000_000_000_000_001),
        ];
        let rep_round = select_unified_fusion_regions(&g2, &round_cands, None, &[]);
        assert_eq!(
            rep_round.selected,
            vec![1, 2],
            "ExactSum must pick 6.0 + 4.000000000000001 > 10.0 over 10.0"
        );
    }
}
