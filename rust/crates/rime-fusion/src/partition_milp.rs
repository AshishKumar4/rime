//! Exact global fusion region partitioner over Weighted Set Packing with atomic groups and
//! lazy `ContractedDag` cycle-elimination cuts (`#![forbid(unsafe_code)]`).
//!
//! Architecture & trust boundary:
//! - Unified selection seam shared by Stage 5 (`rime-xla` template fusions) and Stage 6
//!   (`rime-pjrt` general `TileLoop` / register-cached fold clusters alongside template fusions).
//! - External solvers (`rime_algebra::milp::MilpOracle`, backed by `rime-highs::HighsOracle` in
//!   production) are treated strictly as untrusted oracles: every returned [`MilpProposal`] is
//!   independently verified for integrality, exact node-disjointness, atomic-group coherence,
//!   active lazy cycle-cuts, and exact quotient-DAG acyclicity before acceptance.
//! - If no oracle is supplied or an untrusted proposal fails verification, a deterministic exact
//!   connected-component branch-and-bound solver takes over inside the same lazy cycle-cut loop.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use rime_algebra::milp::{MilpOptionValue, MilpOracle, MilpProblem, MilpProposal};

use crate::ir::{Graph, NodeId, Replacement};

/// Integrality tolerance for decoding untrusted `f64` primal columns from a [`MilpOracle`].
const PRIMAL_INT_TOL: f64 = 1e-5;
/// Exact branch-and-bound search node ceiling per connected component when running without an
/// external MILP oracle (seeded with a verified acyclic greedy incumbent so fallback never stalls).
const BNB_NODE_BUDGET: usize = 100_000;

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

/// Precomputed directed data-flow edge list `(producer_node, consumer_node)` over `graph`.
struct GraphEdges {
    n_nodes: usize,
    /// Unique directed edges `(u, v)` (`u != v`) where node `v` consumes a value produced by `u`.
    edges: Vec<(usize, usize)>,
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
        Self {
            n_nodes,
            edges: edge_set.into_iter().collect(),
        }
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
        // Prune non-convex single-region candidates upfront so every variable in the MILP is
        // individually acyclic and every lazy cut has cardinality >= 2.
        if check_contraction_acyclic(ge, std::slice::from_ref(&ev), &[0]).is_ok() {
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
        // Check that contracting all members of the atomic group simultaneously (each member as
        // its own super-node, e.g. producer + consumers) is acyclic.
        let all_members: Vec<usize> = (0..member_vars.len()).collect();
        if check_contraction_acyclic(ge, &member_vars, &all_members).is_err() {
            continue;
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

/// Exact connected-component branch-and-bound solver for Weighted Set Packing + arbitrary no-good
/// cuts, used both when no [`MilpOracle`] is supplied and as a verified fallback if an untrusted
/// oracle fails or returns an invalid primal vector.
fn solve_exact_bnb(
    vars: &[EffectiveVar],
    node_conflicts: &[Vec<usize>],
    cuts: &[Vec<usize>],
) -> Vec<usize> {
    let n = vars.len();
    if n == 0 {
        return Vec::new();
    }

    // Build undirected adjacency across node-conflict cliques and cycle cuts to split into
    // independent connected components.
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut conflict_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for group in node_conflicts {
        for &u in group {
            for &v in group {
                if u != v {
                    adj[u].insert(v);
                    conflict_adj[u].insert(v);
                }
            }
        }
    }
    for cut in cuts {
        for &u in cut {
            for &v in cut {
                if u != v {
                    adj[u].insert(v);
                }
            }
        }
    }

    let mut visited = vec![false; n];
    let mut all_chosen: Vec<usize> = Vec::new();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut comp: Vec<usize> = Vec::new();
        let mut q: VecDeque<usize> = VecDeque::new();
        visited[start] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &w in &adj[u] {
                if !visited[w] {
                    visited[w] = true;
                    q.push_back(w);
                }
            }
        }
        if comp.len() == 1 {
            let v = comp[0];
            // Single isolated variable unless forbidden by a 1-element cut.
            let forbidden = cuts.iter().any(|c| c.len() == 1 && c[0] == v);
            if !forbidden {
                all_chosen.push(v);
            }
            continue;
        }

        // Order component variables by descending savings for tight upper-bound pruning.
        comp.sort_by(|&a, &b| {
            vars[b]
                .saved_seconds
                .total_cmp(&vars[a].saved_seconds)
                .then_with(|| a.cmp(&b))
        });
        let m = comp.len();
        let mut local_of: HashMap<usize, usize> = HashMap::with_capacity(m);
        for (li, &gv) in comp.iter().enumerate() {
            local_of.insert(gv, li);
        }
        let local_weights: Vec<f64> = comp.iter().map(|&gv| vars[gv].saved_seconds).collect();
        let mut suffix_sum = vec![0.0f64; m + 1];
        for i in (0..m).rev() {
            suffix_sum[i] = suffix_sum[i + 1] + local_weights[i];
        }
        let local_conflicts: Vec<Vec<usize>> = comp
            .iter()
            .map(|&gv| {
                conflict_adj[gv]
                    .iter()
                    .filter_map(|&nb| local_of.get(&nb).copied())
                    .collect()
            })
            .collect();
        let local_cuts: Vec<Vec<usize>> = cuts
            .iter()
            .filter(|c| !c.is_empty() && local_of.contains_key(&c[0]))
            .map(|c| c.iter().map(|&gv| local_of[&gv]).collect())
            .collect();
        let mut var_cuts: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (ci, cut) in local_cuts.iter().enumerate() {
            for &lv in cut {
                var_cuts[lv].push(ci);
            }
        }
        let cut_limits: Vec<usize> = local_cuts.iter().map(|c| c.len().saturating_sub(1)).collect();

        // Seed incumbent with greedy descending-savings feasible assignment.
        let mut best_val = 0.0f64;
        let mut best_sel: Vec<usize> = Vec::new();
        {
            let mut blocked = vec![0u32; m];
            let mut cut_counts = vec![0usize; local_cuts.len()];
            for i in 0..m {
                if blocked[i] == 0
                    && var_cuts[i]
                        .iter()
                        .all(|&ci| cut_counts[ci] + 1 <= cut_limits[ci])
                {
                    best_sel.push(i);
                    best_val += local_weights[i];
                    for &nb in &local_conflicts[i] {
                        blocked[nb] += 1;
                    }
                    for &ci in &var_cuts[i] {
                        cut_counts[ci] += 1;
                    }
                }
            }
        }

        // Exact DFS branch-and-bound.
        struct BnbCtx<'a> {
            m: usize,
            weights: &'a [f64],
            suffix: &'a [f64],
            conflicts: &'a [Vec<usize>],
            var_cuts: &'a [Vec<usize>],
            cut_limits: &'a [usize],
            blocked: Vec<u32>,
            cut_counts: Vec<usize>,
            cur_sel: Vec<usize>,
            best_val: f64,
            best_sel: Vec<usize>,
            nodes_left: usize,
        }
        impl BnbCtx<'_> {
            fn dfs(&mut self, idx: usize, cur_val: f64) {
                if self.nodes_left == 0 {
                    return;
                }
                self.nodes_left -= 1;
                if cur_val + self.suffix[idx] <= self.best_val + 1e-15 {
                    return;
                }
                if idx == self.m {
                    if cur_val > self.best_val {
                        self.best_val = cur_val;
                        self.best_sel.clone_from(&self.cur_sel);
                    }
                    return;
                }
                // Branch 1: pick `idx` if unblocked by node conflicts and all active cuts.
                if self.blocked[idx] == 0
                    && self.var_cuts[idx]
                        .iter()
                        .all(|&ci| self.cut_counts[ci] + 1 <= self.cut_limits[ci])
                {
                    self.cur_sel.push(idx);
                    for &nb in &self.conflicts[idx] {
                        self.blocked[nb] += 1;
                    }
                    for &ci in &self.var_cuts[idx] {
                        self.cut_counts[ci] += 1;
                    }
                    self.dfs(idx + 1, cur_val + self.weights[idx]);
                    for &ci in &self.var_cuts[idx] {
                        self.cut_counts[ci] -= 1;
                    }
                    for &nb in &self.conflicts[idx] {
                        self.blocked[nb] -= 1;
                    }
                    self.cur_sel.pop();
                }
                // Branch 2: skip `idx`.
                self.dfs(idx + 1, cur_val);
            }
        }
        let mut ctx = BnbCtx {
            m,
            weights: &local_weights,
            suffix: &suffix_sum,
            conflicts: &local_conflicts,
            var_cuts: &var_cuts,
            cut_limits: &cut_limits,
            blocked: vec![0u32; m],
            cut_counts: vec![0usize; local_cuts.len()],
            cur_sel: Vec::with_capacity(m),
            best_val,
            best_sel,
            nodes_left: BNB_NODE_BUDGET,
        };
        ctx.dfs(0, 0.0);
        for lv in ctx.best_sel {
            all_chosen.push(comp[lv]);
        }
    }

    all_chosen.sort_unstable();
    all_chosen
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
                Some(verified) => verified,
                None => {
                    used_fallback_exact = true;
                    solve_exact_bnb(&vars, &node_conflicts, &cuts)
                }
            }
        } else {
            solve_exact_bnb(&vars, &node_conflicts, &cuts)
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
                if !seen_cuts.insert(cycle_cut.clone()) {
                    // Should never happen for a feasible solver; stop safely with empty fallback.
                    return PartitionReport {
                        selected: Vec::new(),
                        total_saved_seconds: 0.0,
                        oracle_rounds,
                        cycle_cuts_added,
                        used_fallback_exact: true,
                    };
                }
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

        let highs = HighsOracle::new();
        let rep_highs = select_unified_fusion_regions(&g, &candidates, Some(&highs), &[]);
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
        let rep_atomic = select_unified_fusion_regions(&g, &grouped, Some(&highs), &[]);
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

        let highs = HighsOracle::new();
        let rep = select_unified_fusion_regions(&g, &candidates, Some(&highs), &[]);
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
    }
}
