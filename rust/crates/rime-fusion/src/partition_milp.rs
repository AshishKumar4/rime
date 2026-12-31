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
    /// Exact combined savings across `candidate_indices` (strictly finite and `> 0.0`).
    saved_seconds: f64,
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
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_comp];
    let mut indeg: Vec<u32> = vec![0; n_comp];
    let mut seen_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &(u, v) in &ge.edges {
        let cu = node_comp[u];
        let cv = node_comp[v];
        if cu != cv && seen_edges.insert((cu, cv)) {
            adj[cu].push(cv);
            indeg[cv] += 1;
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
        let ev = EffectiveVar {
            candidate_indices: vec![idx],
            covered_nodes: cover,
            saved_seconds: candidates[idx].saved_seconds,
        };
        // Prune non-convex single-region candidates locally in O(|interval|) so every variable
        // in the MILP is individually acyclic and every lazy cut has cardinality >= 2.
        if ge.is_subset_convex(&ev.covered_nodes) {
            vars.push(ev);
        }
    }

    for (_, members) in grouped {
        let mut combined_nodes: BTreeSet<u32> = BTreeSet::new();
        let mut total_saved = 0.0f64;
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
            total_saved += candidates[idx].saved_seconds;
            member_vars.push(EffectiveVar {
                candidate_indices: vec![idx],
                covered_nodes: cover,
                saved_seconds: candidates[idx].saved_seconds,
            });
        }
        if !valid || !total_saved.is_finite() || total_saved <= 0.0 || member_vars.is_empty() {
            continue;
        }
        // Check each member locally first, then verify joint multi-member acyclicity.
        if !member_vars
            .iter()
            .all(|mv| ge.is_subset_convex(&mv.covered_nodes))
        {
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
            expanded.push(EffectiveVar {
                candidate_indices: vec![c_idx],
                covered_nodes: set.into_iter().map(NodeId).collect(),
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
    cuts: &[(Vec<usize>, usize)],
    conflict_adj: &[BTreeSet<usize>],
) -> Vec<(Vec<usize>, Vec<(Vec<usize>, usize)>)> {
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
    let mut comp_cuts: Vec<Vec<(Vec<usize>, usize)>> = vec![Vec::new(); comps.len()];
    for cut in cuts {
        if let Some(&v0) = cut.0.first()
            && let Some(&ci) = comp_of.get(&v0)
        {
            comp_cuts[ci].push(cut.clone());
        }
    }
    comps.into_iter().zip(comp_cuts).collect()
}

/// Computes a greedy feasible incumbent `(val, sel)` and a sound disjoint clique-cover upper bound
/// `(safe_ub, exact_clique_match)` on `(active, cuts)`. When `exact_clique_match` is true, every
/// clique's maximum-weight vertex is selected by `sel`, proving `sel` globally optimal without
/// floating-point tolerance assumptions.
fn greedy_and_clique_bound(
    active: &[usize],
    cuts: &[(Vec<usize>, usize)],
    vars: &[EffectiveVar],
    conflict_adj: &[BTreeSet<usize>],
) -> ((f64, Vec<usize>), f64, bool) {
    let mut ordered: Vec<usize> = active.to_vec();
    ordered.sort_by(|&a, &b| {
        vars[b]
            .saved_seconds
            .total_cmp(&vars[a].saved_seconds)
            .then_with(|| a.cmp(&b))
    });

    // Disjoint clique cover (greedy first-fit in descending weight order): each clique's first
    // element is its exact maximum weight, and at most one vertex from each clique can be chosen.
    let mut cliques: Vec<Vec<usize>> = Vec::new();
    let mut raw_ub = 0.0f64;
    for &v in &ordered {
        if let Some(clq) = cliques
            .iter_mut()
            .find(|c| c.iter().all(|&u| conflict_adj[u].contains(&v)))
        {
            clq.push(v);
        } else {
            raw_ub += vars[v].saved_seconds;
            cliques.push(vec![v]);
        }
    }
    // Conservative upward rounding slack ensures IEEE-754 summation order never over-prunes a
    // strictly better solution.
    let safe_ub = raw_ub * (1.0 + ((cliques.len() + 2) as f64) * 4.0 * f64::EPSILON);

    // Greedy feasible incumbent in descending weight order respecting both conflicts and cuts.
    let mut sel: Vec<usize> = Vec::new();
    let mut sel_set: BTreeSet<usize> = BTreeSet::new();
    let mut sel_val = 0.0f64;
    let mut cut_counts = vec![0usize; cuts.len()];
    for &v in &ordered {
        if sel_set.iter().any(|&u| conflict_adj[u].contains(&v)) {
            continue;
        }
        let cuts_ok = cuts
            .iter()
            .enumerate()
            .all(|(ci, (cv, lim))| !cv.contains(&v) || cut_counts[ci] + 1 <= *lim);
        if !cuts_ok {
            continue;
        }
        sel.push(v);
        sel_set.insert(v);
        sel_val += vars[v].saved_seconds;
        for (ci, (cv, _)) in cuts.iter().enumerate() {
            if cv.contains(&v) {
                cut_counts[ci] += 1;
            }
        }
    }

    // Structural optimality certificate: if `sel` picks one maximum-weight element from EVERY
    // clique, no feasible subset can achieve a higher weight (even by 1 ULP).
    let exact_clique_match = cliques.iter().all(|c| {
        let max_w = vars[c[0]].saved_seconds;
        c.iter()
            .any(|&v| sel_set.contains(&v) && vars[v].saved_seconds.to_bits() == max_w.to_bits())
    });
    ((sel_val, sel), safe_ub, exact_clique_match)
}

/// Propagates fixing `forced_excluded` (and optional `included` vertex) through `active` and
/// `cuts`, recursively applying unit propagation whenever any cut reaches `limit == 0`.
fn propagate_assignment(
    active: &[usize],
    cuts: &[(Vec<usize>, usize)],
    included: Option<usize>,
    excluded_seed: &[usize],
    conflict_adj: &[BTreeSet<usize>],
) -> (Vec<usize>, Vec<(Vec<usize>, usize)>) {
    let mut removed: BTreeSet<usize> = excluded_seed.iter().copied().collect();
    if let Some(v) = included {
        removed.insert(v);
        for &nb in &conflict_adj[v] {
            removed.insert(nb);
        }
    }
    let mut cur_cuts: Vec<(Vec<usize>, usize)> = Vec::with_capacity(cuts.len());
    let mut newly_excluded: Vec<usize> = Vec::new();

    for (cv, lim) in cuts {
        let mut new_lim = *lim;
        let mut satisfied = false;
        let mut rem_vars = Vec::with_capacity(cv.len());
        for &u in cv {
            if Some(u) == included {
                if new_lim == 0 {
                    // Caller never includes a vertex that violates a 0-limit cut.
                    satisfied = true;
                    break;
                }
                new_lim -= 1;
            } else if removed.contains(&u) {
                // Excluding any variable in `sum x <= |C| - 1` satisfies the cut permanently.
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

    // Iterate unit propagation to fixed point when `new_lim == 0` forces more exclusions.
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

/// Independently certifies optimality of a verified primal binary solution `chosen` using
/// Weak Duality complementary slackness on untrusted LP row duals (`solve_lp`):
/// for every `lambda_r = (-row_dual[r]).max(0.0) >= 0`:
/// 1. Every row `r` with `lambda_r > 0` MUST be tight in exact integer arithmetic (`sum x == b_r`).
/// 2. Every chosen `v` must satisfy `sum_{r containing v} lambda_r <= w_v` (conservative upward
///    rounding) and every unchosen `v` must satisfy `sum_{r containing v} lambda_r >= w_v`
///    (conservative downward rounding), proving `sum w_v x'_v <= sum w_v x_v` for every feasible
///    `x' in {0, 1}^n` with zero trust in solver-reported objectives or dual bounds.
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
    let mut dual_sum = vec![0.0f64; vars.len()];
    let mut dual_terms = vec![0usize; vars.len()];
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
            dual_sum[v] += lambda;
            dual_terms[v] += 1;
        }
    }
    for (v, ev) in vars.iter().enumerate() {
        let slack = ((dual_terms[v] + 2) as f64) * 4.0 * f64::EPSILON;
        if is_chosen[v] {
            if dual_sum[v] * (1.0 + slack) > ev.saved_seconds {
                return false;
            }
        } else if dual_sum[v] * (1.0 - slack) < ev.saved_seconds {
            return false;
        }
    }
    true
}

/// Exact iterative Weighted Set Packing + arbitrary no-good cut solver with dynamic connected-
/// component decomposition, disjoint clique-cover upper bounds, and unit propagation (zero
/// recursion, zero node cap, zero epsilon improvement dropping).
fn solve_exact_bnb(
    vars: &[EffectiveVar],
    node_conflicts: &[Vec<usize>],
    cuts: &[Vec<usize>],
    seed: Option<(f64, Vec<usize>)>,
) -> (f64, Vec<usize>) {
    let n = vars.len();
    if n == 0 {
        return (0.0, Vec::new());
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

    // Seed initial active vertices, propagating any 1-element forbidden cuts upfront.
    let mut initial_forbidden: Vec<usize> = Vec::new();
    let mut initial_cuts: Vec<(Vec<usize>, usize)> = Vec::new();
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

    enum Frame {
        Solve {
            active: Vec<usize>,
            cuts: Vec<(Vec<usize>, usize)>,
            lb: f64,
        },
        SumComponents {
            count: usize,
        },
        AddPivotThenExclude {
            pivot: usize,
            pivot_w: f64,
            seed_val: f64,
            seed_sel: Vec<usize>,
            active_exc: Vec<usize>,
            cuts_exc: Vec<(Vec<usize>, usize)>,
            min_lb: f64,
        },
        MaxTwo,
    }

    let root_lb = seed.as_ref().map_or(0.0, |(v, _)| *v);
    let mut frames: Vec<Frame> = vec![Frame::Solve {
        active: root_active,
        cuts: root_cuts,
        lb: root_lb,
    }];
    let mut results: Vec<(f64, Vec<usize>)> = Vec::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Solve { active, cuts, lb } => {
                if active.is_empty() {
                    results.push((0.0, Vec::new()));
                    continue;
                }
                if active.len() == 1 {
                    let v = active[0];
                    results.push((vars[v].saved_seconds, vec![v]));
                    continue;
                }
                let comps = split_active_components(&active, &cuts, &conflict_adj);
                if comps.len() > 1 {
                    frames.push(Frame::SumComponents { count: comps.len() });
                    for (ca, cc) in comps.into_iter().rev() {
                        frames.push(Frame::Solve {
                            active: ca,
                            cuts: cc,
                            lb: 0.0,
                        });
                    }
                    continue;
                }

                let ((inc_val, inc_sel), safe_ub, exact_match) =
                    greedy_and_clique_bound(&active, &cuts, vars, &conflict_adj);
                if exact_match {
                    results.push((inc_val, inc_sel));
                    continue;
                }
                if safe_ub < lb {
                    results.push((0.0, Vec::new()));
                    continue;
                }
                let eff_lb = lb.max(inc_val);

                // Pick highest-degree pivot in the active conflict+cut graph (ties: higher weight,
                // smaller index) so articulation / hub candidates split the graph immediately.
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
                            .then_with(|| vars[a].saved_seconds.total_cmp(&vars[b].saved_seconds))
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap();
                let pivot_w = vars[pivot].saved_seconds;
                let (active_inc, cuts_inc) =
                    propagate_assignment(&active, &cuts, Some(pivot), &[], &conflict_adj);
                let (active_exc, cuts_exc) =
                    propagate_assignment(&active, &cuts, None, &[pivot], &conflict_adj);

                frames.push(Frame::AddPivotThenExclude {
                    pivot,
                    pivot_w,
                    seed_val: inc_val,
                    seed_sel: inc_sel,
                    active_exc,
                    cuts_exc,
                    min_lb: eff_lb,
                });
                frames.push(Frame::Solve {
                    active: active_inc,
                    cuts: cuts_inc,
                    lb: (eff_lb - pivot_w).max(0.0),
                });
            }
            Frame::SumComponents { count } => {
                let mut total_val = 0.0f64;
                let mut total_sel = Vec::new();
                for _ in 0..count {
                    let (v, s) = results.pop().unwrap();
                    total_val += v;
                    total_sel.extend(s);
                }
                results.push((total_val, total_sel));
            }
            Frame::AddPivotThenExclude {
                pivot,
                pivot_w,
                seed_val,
                seed_sel,
                active_exc,
                cuts_exc,
                min_lb,
            } => {
                let (sub_val, mut sub_sel) = results.pop().unwrap();
                let inc_total = sub_val + pivot_w;
                sub_sel.push(pivot);
                let (best_so_far_val, best_so_far_sel) = if seed_val > inc_total {
                    (seed_val, seed_sel)
                } else {
                    (inc_total, sub_sel)
                };
                results.push((best_so_far_val, best_so_far_sel));
                let lb_exc = min_lb.max(best_so_far_val);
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
                if val_exc > val_inc {
                    results.push((val_exc, sel_exc));
                } else {
                    results.push((val_inc, sel_inc));
                }
            }
        }
    }

    let (mut best_val, mut best) = results.pop().unwrap_or((0.0, Vec::new()));
    if let Some((sv, ssel)) = seed
        && sv >= best_val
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
                    let primal_val: f64 = verified.iter().map(|&v| vars[v].saved_seconds).sum();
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
                            &vars,
                            &node_conflicts,
                            &cuts,
                            Some((primal_val, verified.clone())),
                        );
                        if exact_val > primal_val {
                            used_fallback_exact = true;
                            exact_sel
                        } else {
                            verified
                        }
                    }
                }
                None => {
                    used_fallback_exact = true;
                    solve_exact_bnb(&vars, &node_conflicts, &cuts, None).1
                }
            }
        } else {
            solve_exact_bnb(&vars, &node_conflicts, &cuts, None).1
        };

        match check_selected_candidates_acyclic(&ge, candidates, &vars, &chosen_vars) {
            Ok(()) => {
                let mut selected: Vec<usize> = Vec::new();
                let mut total_saved = 0.0f64;
                for v_idx in chosen_vars {
                    for &c_idx in &vars[v_idx].candidate_indices {
                        selected.push(c_idx);
                        total_saved += candidates[c_idx].saved_seconds;
                    }
                }
                selected.sort_unstable();
                return PartitionReport {
                    selected,
                    total_saved_seconds: total_saved,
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
                replacement: None,
            },
            FusedRegionCandidate {
                id: 1,
                kind: RegionKind::Template { composite_name: "rime.row_norm_fwd".into() },
                nodes: vec![NodeId(1), NodeId(2)],
                dead_views: vec![],
                saved_seconds: 7.0e-6,
                atomic_group: None,
                replacement: None,
            },
            FusedRegionCandidate {
                id: 2,
                kind: RegionKind::TileLoop,
                nodes: vec![NodeId(3), NodeId(4)],
                dead_views: vec![],
                saved_seconds: 7.0e-6,
                atomic_group: None,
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
                replacement: None,
            },
            FusedRegionCandidate {
                id: 1,
                kind: RegionKind::TileLoop,
                nodes: vec![n4, n5],
                dead_views: vec![],
                saved_seconds: 9.0e-6,
                atomic_group: None,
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

    #[test]
    fn untrusted_corrupted_oracle_proposal_is_rejected_and_exact_fallback_recovers() {
        struct LyingOracle;
        impl MilpOracle for LyingOracle {
            fn identity(&self, _: &[(String, MilpOptionValue)]) -> Result<MilpSolverIdentity, MilpError> {
                Ok(MilpSolverIdentity {
                    solver_name: "lying",
                    major: 0,
                    minor: 0,
                    patch: 0,
                    options: vec![],
                    defaults: vec![],
                    feasible_slack: 0.0,
                    checker_version: 1,
                })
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
                replacement: None,
            },
            FusedRegionCandidate {
                id: 1,
                kind: RegionKind::TileLoop,
                nodes: vec![NodeId(2), NodeId(3)],
                dead_views: vec![],
                saved_seconds: 11.0e-6,
                atomic_group: None,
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
                Ok(MilpSolverIdentity {
                    solver_name: "subopt",
                    major: 0,
                    minor: 0,
                    patch: 0,
                    options: vec![],
                    defaults: vec![],
                    feasible_slack: 0.0,
                    checker_version: 1,
                })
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
        cands.push(FusedRegionCandidate {
            id: 0,
            kind: RegionKind::Template { composite_name: "rime.gemm".into() },
            nodes: vec![NodeId(1), NodeId(2)],
            dead_views: vec![],
            saved_seconds: 10.0,
            atomic_group: None,
            replacement: None,
        });
        cands.push(FusedRegionCandidate {
            id: 1,
            kind: RegionKind::TileLoop,
            nodes: vec![NodeId(1)],
            dead_views: vec![],
            saved_seconds: 6.0,
            atomic_group: None,
            replacement: None,
        });
        cands.push(FusedRegionCandidate {
            id: 2,
            kind: RegionKind::TileLoop,
            nodes: vec![NodeId(2)],
            dead_views: vec![],
            saved_seconds: 6.0,
            atomic_group: None,
            replacement: None,
        });
        for k in 0..40u32 {
            let nid = NodeId(3 + k);
            let bonus = if k == 0 { 2e-15 } else { 0.0 };
            cands.push(FusedRegionCandidate {
                id: cands.len(),
                kind: RegionKind::Template { composite_name: "rime.row_map".into() },
                nodes: vec![nid],
                dead_views: vec![],
                saved_seconds: 1.0,
                atomic_group: None,
                replacement: None,
            });
            cands.push(FusedRegionCandidate {
                id: cands.len(),
                kind: RegionKind::TileLoop,
                nodes: vec![nid],
                dead_views: vec![],
                saved_seconds: 1.0 + bonus,
                atomic_group: None,
                replacement: None,
            });
        }
        cands.push(FusedRegionCandidate {
            id: cands.len(),
            kind: RegionKind::TileLoop,
            nodes: (1..=42).map(NodeId).collect(),
            dead_views: vec![],
            saved_seconds: 0.5,
            atomic_group: None,
            replacement: None,
        });

        let highs = HighsOracle::global();
        let rep_highs = select_unified_fusion_regions(&g, &cands, Some(highs), &[]);
        let rep_bnb = select_unified_fusion_regions(&g, &cands, None, &[]);
        assert!(rep_bnb.selected.contains(&1) && rep_bnb.selected.contains(&2));
        assert!(!rep_bnb.selected.contains(&0));
        assert!(rep_bnb.selected.contains(&4), "must pick 1.0 + 2e-15 over 1.0 without epsilon drop");
        assert_eq!(rep_bnb.selected.len(), 42);
        assert!((rep_bnb.total_saved_seconds - 52.0).abs() < 1e-12);
        assert!((rep_highs.total_saved_seconds - 52.0).abs() < 1e-12);
    }
}
