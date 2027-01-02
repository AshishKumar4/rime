//! Exact multi-level DAG branch-and-bound extraction and sparse CSR MILP base formulation
//! (`extract::exact`).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use rime_facts::exact::ExactSum;

use super::{
    ExactCost, ExtractGraph, ExtractionResult, cmp_sums, extract_greedy_dag,
    extract_greedy_dag_with, level_value, sort_unique_nodes,
};
use crate::validate::search::{SearchNode, SearchRow, SearchTree};

#[derive(Debug, Clone)]
pub enum ExactExtraction {
    /// Proven globally optimal DAG solved natively in pure Rust.
    Solved(ExtractionResult),
    /// Branch-and-bound budget exceeded; sparse CSR MILP problem ready for external solver.
    NeedsExternalMilp {
        greedy_fallback: ExtractionResult,
        milp: SparseMilpBase,
    },
}

/// Canonical sparse CSR constraint formulation matching `extract._Program` (zero Python loops).
#[derive(Debug, Clone)]
pub struct SparseMilpBase {
    pub candidate_node_ids: Vec<usize>,
    pub num_order_vars: usize,
    pub num_levels: usize,
    pub width: usize,
    pub row_indptr: Vec<usize>,
    pub row_indices: Vec<usize>,
    pub row_data: Vec<f64>,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    pub var_upper: Vec<f64>,
}

/// Builds the exact sparse CSR MILP base constraints (`extract._Program.__init__`) in Rust.
pub fn build_milp_base(graph: &ExtractGraph, root: usize) -> SparseMilpBase {
    let reachable = graph.reachable_classes(root);
    let mut reach_classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut candidate_node_ids = Vec::new();
    let mut node_pos: BTreeMap<usize, usize> = BTreeMap::new();
    for &cls in &reachable {
        let members = graph.class_nodes[cls].clone();
        for &nid in &members {
            let pos = candidate_node_ids.len();
            node_pos.insert(nid, pos);
            candidate_node_ids.push(nid);
        }
        reach_classes.insert(cls, members);
    }

    let cyclic = graph.cyclic_class_sccs(root);
    let mut order_var: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, &cls) in cyclic.keys().enumerate() {
        order_var.insert(cls, candidate_node_ids.len() + idx);
    }

    let num_nodes = candidate_node_ids.len();
    let num_order = order_var.len();
    let num_levels = graph.num_levels;
    let width = num_nodes + num_order + num_levels;
    let mut var_upper = vec![1.0; width];
    let big = (num_order + 1) as f64;
    for u in &mut var_upper[num_nodes..num_nodes + num_order] {
        *u = num_order as f64;
    }
    for u in &mut var_upper[num_nodes + num_order..] {
        *u = f64::INFINITY;
    }

    let mut row_indptr = vec![0usize];
    let mut row_indices = Vec::new();
    let mut row_data = Vec::new();
    let mut row_lower = Vec::new();
    let mut row_upper = Vec::new();

    let mut push_row = |entries: &BTreeMap<usize, f64>, low: f64, high: f64| {
        for (&col, &val) in entries {
            row_indices.push(col);
            row_data.push(val);
        }
        row_indptr.push(row_indices.len());
        row_lower.push(low);
        row_upper.push(high);
    };

    // Root must choose exactly one node.
    let mut root_row = BTreeMap::new();
    for &nid in &reach_classes[&root] {
        root_row.insert(node_pos[&nid], 1.0);
    }
    push_row(&root_row, 1.0, 1.0);

    // Precompute parent candidate nodes for every non-root reachable class so upward reachability
    // constraints forbid selecting disconnected orphan classes (`sum_{parents} y_p >= sum_{c} y_n`).
    let mut parents_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &owner in &reachable {
        for &nid in &reach_classes[&owner] {
            let npos = node_pos[&nid];
            for &child in &graph.nodes[nid].unique_children {
                if child != owner && reach_classes.contains_key(&child) {
                    parents_of.entry(child).or_default().push(npos);
                }
            }
        }
    }

    for &owner in &reachable {
        let members = &reach_classes[&owner];
        let mut cls_row = BTreeMap::new();
        for &nid in members {
            cls_row.insert(node_pos[&nid], 1.0);
        }
        push_row(&cls_row, 0.0, 1.0);

        // Non-root upward reachability: a non-root class can only be selected if at least one
        // active parent node references it. Together with SCC acyclicity, every active class in
        // every feasible solution is provably reachable from `root` (zero orphan classes).
        if owner != root {
            let mut up_row = BTreeMap::new();
            if let Some(parents) = parents_of.get(&owner) {
                for &ppos in parents {
                    *up_row.entry(ppos).or_insert(0.0) += 1.0;
                }
            }
            for &nid in members {
                *up_row.entry(node_pos[&nid]).or_insert(0.0) -= 1.0;
            }
            push_row(&up_row, 0.0, f64::INFINITY);
        }

        for &nid in members {
            let npos = node_pos[&nid];
            for &child in &graph.nodes[nid].unique_children {
                if !reach_classes.contains_key(&child) {
                    continue;
                }
                if child == owner {
                    var_upper[npos] = 0.0;
                    continue;
                }
                let mut dep_row = BTreeMap::new();
                for &cm in &reach_classes[&child] {
                    dep_row.insert(node_pos[&cm], 1.0);
                }
                *dep_row.entry(npos).or_insert(0.0) -= 1.0;
                push_row(&dep_row, 0.0, f64::INFINITY);

                if let (Some(&o_scc), Some(&c_scc)) = (cyclic.get(&owner), cyclic.get(&child))
                    && o_scc == c_scc
                {
                    let mut ord_row = BTreeMap::new();
                    ord_row.insert(order_var[&owner], 1.0);
                    ord_row.insert(order_var[&child], -1.0);
                    ord_row.insert(npos, -big);
                    push_row(&ord_row, 1.0 - big, f64::INFINITY);
                }
            }
        }
    }

    SparseMilpBase {
        candidate_node_ids,
        num_order_vars: num_order,
        num_levels,
        width,
        row_indptr,
        row_indices,
        row_data,
        row_lower,
        row_upper,
        var_upper,
    }
}

fn contains_usize_bounded(haystack: &[usize], max_len: usize, needle: usize) -> bool {
    let mut i = 0usize;
    while i < max_len && i < haystack.len() {
        if haystack[i] == needle {
            return true;
        }
        i += 1;
    }
    false
}

pub(super) fn contains_usize(haystack: &[usize], needle: usize) -> bool {
    contains_usize_bounded(haystack, haystack.len(), needle)
}

/// Totally-ordered cost scalar supporting exact lexicographic comparison and conservative
/// lower-bound pruning inside `extract_exact_dag_dense_core`.
trait CostVal: Copy + Default {
    fn cmp_val(a: Self, b: Self) -> Ordering;
    /// Returns `Some(true)` if `cur` strictly exceeds `lim` (prune), `Some(false)` if `cur` is
    /// strictly better (cannot prune on lower levels), or `None` on exact equality (proceed to
    /// next lexicographic level).
    fn strictly_worse_lb(cur: Self, lim: Self) -> Option<bool>;
}

impl CostVal for u64 {
    #[inline]
    fn cmp_val(a: Self, b: Self) -> Ordering {
        a.cmp(&b)
    }

    #[inline]
    fn strictly_worse_lb(cur: Self, lim: Self) -> Option<bool> {
        if cur > lim {
            Some(true)
        } else if cur < lim {
            Some(false)
        } else {
            None
        }
    }
}

/// A level's exact value (`ExactLevel::value`): ordered and pruned exactly (`cmp_sums`), as the
/// certificate checker orders levels.
impl CostVal for ExactSum {
    #[inline]
    fn cmp_val(a: Self, b: Self) -> Ordering {
        cmp_sums(&a, &b)
    }

    #[inline]
    fn strictly_worse_lb(cur: Self, lim: Self) -> Option<bool> {
        match cmp_sums(&cur, &lim) {
            Ordering::Greater => Some(true),
            Ordering::Less => Some(false),
            Ordering::Equal => None,
        }
    }
}

/// Exact lexicographic comparison of precomputed flat level-value slices over `len` levels.
#[inline]
fn cmp_vals_slice<V: CostVal>(a: &[V], b: &[V], len: usize) -> Ordering {
    let mut i = 0usize;
    while i < len {
        let va = if i < a.len() { a[i] } else { V::default() };
        let vb = if i < b.len() { b[i] } else { V::default() };
        let ord = V::cmp_val(va, vb);
        if ord != Ordering::Equal {
            return ord;
        }
        i += 1;
    }
    Ordering::Equal
}

/// Exact conservative lexicographic lower-bound pruning check on precomputed flat level-value slices.
#[inline]
fn strictly_worse_vals_slice<V: CostVal>(cur: &[V], lim: &[V], len: usize) -> bool {
    let mut i = 0usize;
    while i < len {
        let vc = if i < cur.len() { cur[i] } else { V::default() };
        let vl = if i < lim.len() { lim[i] } else { V::default() };
        if let Some(decision) = V::strictly_worse_lb(vc, vl) {
            return decision;
        }
        i += 1;
    }
    false
}

/// Pre-flattened contiguous node cost table for zero-allocation branch-and-bound evaluation.
struct FlatGraphCosts {
    num_levels: usize,
    total_summed: usize,
    any_peak: bool,
    any_added: bool,
    level_offsets: Vec<usize>,
    level_has_peak: Vec<bool>,
    level_has_added: Vec<bool>,
    node_summed: Vec<f64>,
    node_peak: Vec<f64>,
    node_added: Vec<f64>,
    /// Each node's levels rounded once: the order candidates are tried in (`cmp_nodes`), never
    /// what a choice is priced or compared by.
    node_vals: Vec<f64>,
}

/// Reusable scratch accumulators for `FlatGraphCosts::price_vals_into` (zero per-step allocations).
struct FlatPriceScratch {
    summed_acc: Vec<ExactSum>,
    peaks: Vec<f64>,
    added_acc: Vec<ExactSum>,
}

impl FlatGraphCosts {
    fn from_graph(graph: &ExtractGraph) -> Self {
        let num_levels = graph.num_levels;
        let num_nodes = graph.nodes.len();
        let mut level_offsets = vec![0usize; num_levels + 1];
        let mut total_summed = 0usize;
        let mut l = 0usize;
        while l < num_levels {
            level_offsets[l] = total_summed;
            total_summed += graph.level_widths[l];
            l += 1;
        }
        level_offsets[num_levels] = total_summed;

        let mut any_peak = false;
        let mut any_added = false;
        let mut level_has_peak = vec![false; num_levels];
        let mut level_has_added = vec![false; num_levels];
        let mut node_summed = vec![0.0f64; num_nodes * total_summed];
        let mut node_peak = vec![0.0f64; num_nodes * num_levels];
        let mut node_added = vec![0.0f64; num_nodes * num_levels];
        let mut node_vals = vec![0.0f64; num_nodes * num_levels];

        let mut nid = 0usize;
        while nid < num_nodes {
            let cost = &graph.nodes[nid].cost;
            let mut lvl_idx = 0usize;
            while lvl_idx < num_levels {
                if lvl_idx < cost.levels.len() {
                    let lvl = &cost.levels[lvl_idx];
                    let added = lvl.added;
                    if lvl.peak != 0.0 {
                        any_peak = true;
                        level_has_peak[lvl_idx] = true;
                    }
                    if added != 0.0 {
                        any_added = true;
                        level_has_added[lvl_idx] = true;
                    }
                    node_peak[nid * num_levels + lvl_idx] = lvl.peak;
                    node_added[nid * num_levels + lvl_idx] = added;
                    let base = nid * total_summed + level_offsets[lvl_idx];
                    let width = graph.level_widths[lvl_idx];
                    let mut best = lvl.peak;
                    let mut s_idx = 0usize;
                    while s_idx < graph.max_level_width
                        && s_idx < width
                        && s_idx < lvl.summed.len()
                    {
                        let v = lvl.summed[s_idx];
                        node_summed[base + s_idx] = v;
                        best = best.max(v);
                        s_idx += 1;
                    }
                    node_vals[nid * num_levels + lvl_idx] = best + added;
                }
                lvl_idx += 1;
            }
            nid += 1;
        }

        Self {
            num_levels,
            total_summed,
            any_peak,
            any_added,
            level_offsets,
            level_has_peak,
            level_has_added,
            node_summed,
            node_peak,
            node_added,
            node_vals,
        }
    }

    fn new_scratch(&self) -> FlatPriceScratch {
        let mut summed_acc = Vec::with_capacity(self.total_summed);
        let mut s = 0usize;
        while s < self.total_summed {
            summed_acc.push(ExactSum::new());
            s += 1;
        }
        let mut added_acc = Vec::with_capacity(self.num_levels);
        let mut l = 0usize;
        while l < self.num_levels {
            added_acc.push(ExactSum::new());
            l += 1;
        }
        FlatPriceScratch {
            summed_acc,
            peaks: vec![0.0f64; self.num_levels],
            added_acc,
        }
    }

    #[inline]
    fn cmp_nodes(&self, a: usize, b: usize) -> Ordering {
        let a_base = a * self.num_levels;
        let b_base = b * self.num_levels;
        let mut i = 0usize;
        while i < self.num_levels {
            let va = self.node_vals[a_base + i];
            let vb = self.node_vals[b_base + i];
            if va.is_infinite()
                && vb.is_infinite()
                && va.is_sign_positive() == vb.is_sign_positive()
            {
                i += 1;
                continue;
            }
            if va < vb {
                return Ordering::Less;
            }
            if va > vb {
                return Ordering::Greater;
            }
            i += 1;
        }
        a.cmp(&b)
    }

    /// Prices every chosen node's levels into `out_vals`, exactly, order-independently and with
    /// no heap allocation: each level's value `ExactLevel::value`, from the chosen nodes' amounts
    /// (`feed`).
    fn price_vals_into(
        &self,
        chosen_nodes: &[usize],
        scratch: &mut FlatPriceScratch,
        out_vals: &mut [ExactSum],
    ) {
        self.feed(chosen_nodes, scratch);
        let zero = ExactSum::new();
        let mut li = 0usize;
        while li < self.num_levels && li < out_vals.len() {
            let peak = if self.any_peak && self.level_has_peak[li] {
                scratch.peaks[li]
            } else {
                0.0
            };
            let added = if self.any_added && self.level_has_added[li] {
                &scratch.added_acc[li]
            } else {
                &zero
            };
            let pieces = &scratch.summed_acc[self.level_offsets[li]..self.level_offsets[li + 1]];
            out_vals[li] = level_value(pieces, peak, added);
            li += 1;
        }
    }

    /// Feeds the chosen nodes' amounts, in sequence order, into reset accumulators: each summed
    /// piece's and added amount's exact sums, and each level's largest peak.
    fn feed(&self, chosen_nodes: &[usize], scratch: &mut FlatPriceScratch) {
        let mut s = 0usize;
        while s < self.total_summed {
            scratch.summed_acc[s].reset();
            s += 1;
        }
        if self.any_peak || self.any_added {
            let mut l = 0usize;
            while l < self.num_levels {
                if self.any_peak {
                    scratch.peaks[l] = 0.0;
                }
                if self.any_added && self.level_has_added[l] {
                    scratch.added_acc[l].reset();
                }
                l += 1;
            }
        }
        let mut ci = 0usize;
        while ci < chosen_nodes.len() {
            let nid = chosen_nodes[ci];
            let s_base = nid * self.total_summed;
            let mut si = 0usize;
            while si < self.total_summed {
                scratch.summed_acc[si].add(self.node_summed[s_base + si]);
                si += 1;
            }
            if self.any_peak || self.any_added {
                let l_base = nid * self.num_levels;
                let mut li = 0usize;
                while li < self.num_levels {
                    if self.any_peak && self.level_has_peak[li] {
                        scratch.peaks[li] = scratch.peaks[li].max(self.node_peak[l_base + li]);
                    }
                    if self.any_added && self.level_has_added[li] {
                        scratch.added_acc[li].add(self.node_added[l_base + li]);
                    }
                    li += 1;
                }
            }
            ci += 1;
        }
    }
}

fn sift_down_nodes<C>(
    nodes: &mut [usize],
    start: usize,
    mut root_rel: usize,
    end_rel: usize,
    cmp_nodes: &C,
) where
    C: Fn(usize, usize) -> Ordering,
{
    let mut depth = 0usize;
    while depth < 64 && root_rel * 2 + 1 < end_rel {
        depth += 1;
        let left = root_rel * 2 + 1;
        let mut swap = root_rel;
        if cmp_nodes(nodes[start + swap], nodes[start + left]) == Ordering::Less {
            swap = left;
        }
        let right = left + 1;
        if right < end_rel && cmp_nodes(nodes[start + swap], nodes[start + right]) == Ordering::Less
        {
            swap = right;
        }
        if swap == root_rel {
            return;
        }
        nodes.swap(start + root_rel, start + swap);
        root_rel = swap;
    }
}

/// Deterministic in-place `O(k log k)` heapsort for e-class candidate ordering over
/// `nodes[start..end]` with known upper bound `max_len >= end - start` (zero heap
/// allocations, zero `driftsort`, Kani-clean).
fn heapsort_nodes<C>(
    nodes: &mut [usize],
    start: usize,
    end: usize,
    max_len: usize,
    cmp_nodes: &C,
) where
    C: Fn(usize, usize) -> Ordering,
{
    let raw_n = end - start;
    let n = if raw_n < max_len { raw_n } else { max_len };
    if max_len <= 1 || n <= 1 {
        return;
    }
    if max_len == 2 || n == 2 {
        if n == 2 && cmp_nodes(nodes[start], nodes[start + 1]) == Ordering::Greater {
            nodes.swap(start, start + 1);
        }
        return;
    }
    let mut heap_start = n / 2;
    let max_build = max_len / 2;
    let mut build_steps = 0usize;
    while build_steps < max_build && heap_start > 0 {
        build_steps += 1;
        heap_start -= 1;
        sift_down_nodes(nodes, start, heap_start, n, cmp_nodes);
    }
    let mut heap_end = n;
    let mut pop_steps = 0usize;
    while pop_steps < max_len && heap_end > 1 {
        pop_steps += 1;
        heap_end -= 1;
        nodes.swap(start, start + heap_end);
        sift_down_nodes(nodes, start, 0, heap_end, cmp_nodes);
    }
}

/// Sentinel for an unchosen class inside dense branch-and-bound arrays (half the footprint of
/// `Option<usize>` with zero discriminant branching).
pub const UNCHOSEN: usize = usize::MAX;

/// Borrowed flat CSR view of an e-graph's non-self-loop candidates and node child adjacency
/// (zero heap allocations, zero `ExtractNode`/`Level`/`String` indirections — Aeneas/Kani-clean).
struct DenseBnbCsr<'a> {
    num_classes: usize,
    max_arity: usize,
    strictly_ordered_dag: bool,
    class_offsets: &'a [usize],
    sorted_nodes: &'a [usize],
    node_child_offsets: &'a [usize],
    node_children: &'a [usize],
}

/// Caller-owned flat mutable scratch buffers for `search_exact_dag_csr` (zero heap allocations
/// during branch-and-bound search; SoA frame layout for cache locality and Aeneas extraction).
struct DenseBnbScratch<'a, V: CostVal> {
    chosen: &'a mut [usize],
    chosen_buf: &'a mut [usize],
    needed_buf: &'a mut [usize],
    in_needed: &'a mut [bool],
    visited: &'a mut [u32],
    acyc_stack: &'a mut [usize],
    frame_cls: &'a mut [usize],
    frame_next_cand: &'a mut [usize],
    frame_active: &'a mut [bool],
    frame_prev_needed: &'a mut [usize],
    cur_vals: &'a mut [V],
    best_choices: &'a mut [usize],
    best_vals: &'a mut [V],
}

#[derive(Debug, Clone, Copy)]
enum TraceArenaNode {
    Split {
        node: usize,
        untaken: usize,
        taken: usize,
    },
    Infeasible(SearchRow),
    Complete,
    Pruned,
}

/// Optional search-cover recorder driven directly by [`search_exact_dag_csr`] so the exact same
/// search produces a [`SearchTree`] verifiable by Lean-proved `validate::search::check_search_cover`.
struct SearchTraceRecorder {
    arena: Vec<TraceArenaNode>,
    cycles: Vec<Vec<usize>>,
    self_loops_by_class: Vec<Vec<usize>>,
    needed_parent: Vec<usize>,
    frame_taken_children: Vec<Vec<(usize, usize)>>,
    frame_pending_nid: Vec<usize>,
    root_id: Option<usize>,
}

impl SearchTraceRecorder {
    fn new(num_classes: usize, self_loops_by_class: Vec<Vec<usize>>) -> Self {
        Self {
            arena: Vec::new(),
            cycles: Vec::new(),
            self_loops_by_class,
            needed_parent: vec![UNCHOSEN; num_classes],
            frame_taken_children: (0..num_classes).map(|_| Vec::new()).collect(),
            frame_pending_nid: vec![UNCHOSEN; num_classes],
            root_id: None,
        }
    }

    fn push_arena(&mut self, node: TraceArenaNode) -> usize {
        let id = self.arena.len();
        self.arena.push(node);
        id
    }

    fn push_cycle(&mut self, cyc: Vec<usize>) -> usize {
        let id = self.cycles.len();
        self.cycles.push(cyc);
        id
    }

    fn build_exhausted_subtree(&mut self, cls: usize, root: usize) -> usize {
        let base_row = if cls == root {
            SearchRow::Root(0)
        } else {
            SearchRow::Closure(self.needed_parent[cls], cls)
        };
        let mut acc = self.push_arena(TraceArenaNode::Infeasible(base_row));
        for i in 0..self.self_loops_by_class[cls].len() {
            let m = self.self_loops_by_class[cls][i];
            let cyc_id = self.push_cycle(vec![m]);
            let taken = self.push_arena(TraceArenaNode::Infeasible(SearchRow::Cycle(cyc_id)));
            acc = self.push_arena(TraceArenaNode::Split {
                node: m,
                untaken: acc,
                taken,
            });
        }
        acc
    }

    fn finalize_frame(&mut self, depth_idx: usize, cls: usize, root: usize) {
        let mut acc = self.build_exhausted_subtree(cls, root);
        let children = std::mem::take(&mut self.frame_taken_children[depth_idx]);
        for (c_nid, taken_id) in children.into_iter().rev() {
            acc = self.push_arena(TraceArenaNode::Split {
                node: c_nid,
                untaken: acc,
                taken: taken_id,
            });
        }
        if depth_idx > 0 {
            let parent_nid = self.frame_pending_nid[depth_idx - 1];
            self.frame_taken_children[depth_idx - 1].push((parent_nid, acc));
        } else {
            self.root_id = Some(acc);
        }
    }

    fn into_search_tree(self) -> Option<SearchTree> {
        let root_id = self.root_id?;
        let mut nodes = Vec::with_capacity(self.arena.len());
        let mut stack = vec![root_id];
        while let Some(id) = stack.pop() {
            match self.arena[id] {
                TraceArenaNode::Split {
                    node,
                    untaken,
                    taken,
                } => {
                    nodes.push(SearchNode::Split(node));
                    // Push `taken` first so LIFO pops `untaken` before `taken` (preorder).
                    stack.push(taken);
                    stack.push(untaken);
                }
                TraceArenaNode::Infeasible(r) => nodes.push(SearchNode::Infeasible(r)),
                TraceArenaNode::Complete => nodes.push(SearchNode::Complete),
                TraceArenaNode::Pruned => nodes.push(SearchNode::Pruned),
            }
        }
        let mut cycle_indptr = Vec::with_capacity(self.cycles.len() + 1);
        let mut cycle_nodes = Vec::new();
        cycle_indptr.push(0);
        for cyc in self.cycles {
            cycle_nodes.extend_from_slice(&cyc);
            cycle_indptr.push(cycle_nodes.len());
        }
        Some(SearchTree {
            nodes,
            cycle_indptr,
            cycle_nodes,
        })
    }
}

/// Extracts a simple directed cycle `[start_nid, n_1, ..., n_r]` in `chosen` passing through
/// `(start_cls, start_nid)` after inserting `start_nid` made an acyclic partial choice cyclic.
fn extract_cycle_through(
    csr: &DenseBnbCsr<'_>,
    chosen: &[usize],
    start_cls: usize,
    start_nid: usize,
) -> Vec<usize> {
    let n = csr.num_classes;
    let mut state = vec![0u8; n];
    let mut stack_cls = Vec::new();
    let mut stack_nid = Vec::new();
    let mut stack_pos = Vec::new();

    state[start_cls] = 1;
    stack_cls.push(start_cls);
    stack_nid.push(start_nid);
    stack_pos.push(csr.node_child_offsets[start_nid]);

    while let Some(&cur_nid) = stack_nid.last() {
        let pos = *stack_pos.last().expect("parallel stack non-empty");
        let end = csr.node_child_offsets[cur_nid + 1];
        if pos >= end {
            let done_cls = stack_cls.pop().expect("parallel stack non-empty");
            stack_nid.pop();
            stack_pos.pop();
            state[done_cls] = 2;
            continue;
        }
        *stack_pos.last_mut().expect("parallel stack non-empty") = pos + 1;
        let ch = csr.node_children[pos];
        if ch == start_cls {
            return stack_nid;
        }
        let ch_nid = chosen[ch];
        if ch_nid != UNCHOSEN && state[ch] == 0 {
            state[ch] = 1;
            stack_cls.push(ch);
            stack_nid.push(ch_nid);
            stack_pos.push(csr.node_child_offsets[ch_nid]);
        }
    }
    vec![start_nid]
}

/// Allocation-free iterative branch-and-bound kernel over a flat CSR e-graph and caller-owned
/// scratch slices (single production search core called by `extract_exact_dag` and
/// `extract_exact_dag_with`; zero heap allocation when `trace` is `None`).
/// Returns `Some(improved)` when proven optimal within `step_budget`, or `None` on budget
/// exhaustion, updating `scratch.best_choices` and `scratch.best_vals` in place.
fn search_exact_dag_csr<V, F>(
    csr: &DenseBnbCsr<'_>,
    can_prune: bool,
    root: usize,
    step_budget: usize,
    scratch: &mut DenseBnbScratch<'_, V>,
    mut trace: Option<&mut SearchTraceRecorder>,
    mut price_vals: F,
) -> Option<bool>
where
    V: CostVal,
    F: FnMut(&[usize], &[usize], usize, &mut [V]),
{
    let num_classes = csr.num_classes;
    if num_classes == 0 || root >= num_classes {
        return Some(false);
    }
    let val_levels = scratch.best_vals.len();
    let max_arity = csr.max_arity;
    let mut improved = false;

    let mut steps = 1usize;
    if steps > step_budget {
        return None;
    }

    let mut init_i = 0usize;
    while init_i < num_classes {
        scratch.chosen[init_i] = UNCHOSEN;
        scratch.in_needed[init_i] = false;
        scratch.visited[init_i] = 0;
        init_i += 1;
    }
    scratch.needed_buf[0] = root;
    scratch.in_needed[root] = true;
    let mut chosen_len = 0usize;
    let mut needed_len = 1usize;
    let mut visit_epoch = 0u32;

    scratch.frame_cls[0] = root;
    scratch.frame_next_cand[0] = 0;
    scratch.frame_active[0] = false;
    scratch.frame_prev_needed[0] = 1;
    let mut frame_sp = 1usize;

    while frame_sp > 0 {
        let top_idx = frame_sp - 1;
        if scratch.frame_active[top_idx] {
            let prev_len = scratch.frame_prev_needed[top_idx];
            let mut d = 0usize;
            while d < max_arity && prev_len + d < needed_len {
                scratch.in_needed[scratch.needed_buf[prev_len + d]] = false;
                d += 1;
            }
            needed_len = prev_len;
            chosen_len -= 1;
            scratch.chosen[scratch.frame_cls[top_idx]] = UNCHOSEN;
            scratch.frame_active[top_idx] = false;
        }

        let cls = scratch.frame_cls[top_idx];
        let cand_start = csr.class_offsets[cls];
        let cand_len = csr.class_offsets[cls + 1] - cand_start;
        let cand_idx = scratch.frame_next_cand[top_idx];
        if cand_idx >= cand_len {
            if let Some(rec) = trace.as_deref_mut() {
                rec.finalize_frame(top_idx, cls, root);
            }
            frame_sp -= 1;
            continue;
        }
        scratch.frame_next_cand[top_idx] = cand_idx + 1;
        let nid = csr.sorted_nodes[cand_start + cand_idx];

        scratch.chosen[cls] = nid;
        scratch.chosen_buf[chosen_len] = nid;
        chosen_len += 1;

        let feasible = if csr.strictly_ordered_dag {
            true
        } else {
            is_partial_acyclic_dense(
                max_arity,
                csr.node_child_offsets,
                csr.node_children,
                cls,
                scratch.chosen,
                &mut visit_epoch,
                scratch.visited,
                scratch.acyc_stack,
            )
        };
        if !feasible {
            if let Some(rec) = trace.as_deref_mut() {
                let cyc = extract_cycle_through(csr, scratch.chosen, cls, nid);
                let cyc_id = rec.push_cycle(cyc);
                let leaf = rec.push_arena(TraceArenaNode::Infeasible(SearchRow::Cycle(cyc_id)));
                rec.frame_taken_children[top_idx].push((nid, leaf));
            }
            chosen_len -= 1;
            scratch.chosen[cls] = UNCHOSEN;
            pop_if_exhausted(
                &mut frame_sp,
                top_idx,
                cls,
                root,
                scratch.frame_next_cand[top_idx],
                cand_len,
                &mut trace,
            );
            continue;
        }

        if can_prune {
            price_vals(scratch.chosen, scratch.chosen_buf, chosen_len, scratch.cur_vals);
            if strictly_worse_vals_slice(scratch.cur_vals, scratch.best_vals, val_levels) {
                if let Some(rec) = trace.as_deref_mut() {
                    let leaf = rec.push_arena(TraceArenaNode::Pruned);
                    rec.frame_taken_children[top_idx].push((nid, leaf));
                }
                chosen_len -= 1;
                scratch.chosen[cls] = UNCHOSEN;
                pop_if_exhausted(
                    &mut frame_sp,
                    top_idx,
                    cls,
                    root,
                    scratch.frame_next_cand[top_idx],
                    cand_len,
                    &mut trace,
                );
                continue;
            }
        }

        let prev_needed_len = needed_len;
        let ch_start = csr.node_child_offsets[nid];
        let ch_end = csr.node_child_offsets[nid + 1];
        let mut chi = 0usize;
        while chi < max_arity && ch_start + chi < ch_end {
            let ch = csr.node_children[ch_start + chi];
            if scratch.chosen[ch] == UNCHOSEN && !scratch.in_needed[ch] {
                scratch.in_needed[ch] = true;
                scratch.needed_buf[needed_len] = ch;
                if let Some(rec) = trace.as_deref_mut() {
                    rec.needed_parent[ch] = nid;
                }
                needed_len += 1;
            }
            chi += 1;
        }

        steps += 1;
        if steps > step_budget {
            return None;
        }

        // Find next undecided needed class (prefer smallest branching factor).
        let mut pick_cls = UNCHOSEN;
        let mut pick_branch = usize::MAX;
        let mut ni = 0usize;
        while ni < num_classes && ni < needed_len {
            let c = scratch.needed_buf[ni];
            if scratch.chosen[c] == UNCHOSEN {
                let deg = csr.class_offsets[c + 1] - csr.class_offsets[c];
                if deg < pick_branch {
                    pick_branch = deg;
                    pick_cls = c;
                    if deg <= 1 {
                        break;
                    }
                }
            }
            ni += 1;
        }

        if pick_cls != UNCHOSEN && pick_branch > 0 {
            if let Some(rec) = trace.as_deref_mut() {
                rec.frame_pending_nid[top_idx] = nid;
                rec.frame_taken_children[frame_sp].clear();
            }
            scratch.frame_active[top_idx] = true;
            scratch.frame_prev_needed[top_idx] = prev_needed_len;
            scratch.frame_cls[frame_sp] = pick_cls;
            scratch.frame_next_cand[frame_sp] = 0;
            scratch.frame_active[frame_sp] = false;
            scratch.frame_prev_needed[frame_sp] = needed_len;
            frame_sp += 1;
        } else {
            if pick_cls == UNCHOSEN {
                if !can_prune {
                    price_vals(scratch.chosen, scratch.chosen_buf, chosen_len, scratch.cur_vals);
                }
                if cmp_vals_slice(scratch.cur_vals, scratch.best_vals, val_levels) == Ordering::Less
                {
                    let mut vi = 0usize;
                    while vi < val_levels {
                        scratch.best_vals[vi] = scratch.cur_vals[vi];
                        vi += 1;
                    }
                    let mut ci = 0usize;
                    while ci < num_classes {
                        scratch.best_choices[ci] = scratch.chosen[ci];
                        ci += 1;
                    }
                    improved = true;
                }
                if let Some(rec) = trace.as_deref_mut() {
                    let leaf = rec.push_arena(TraceArenaNode::Complete);
                    rec.frame_taken_children[top_idx].push((nid, leaf));
                }
            } else if let Some(rec) = trace.as_deref_mut() {
                let sub = rec.build_exhausted_subtree(pick_cls, root);
                rec.frame_taken_children[top_idx].push((nid, sub));
            }
            let mut d = 0usize;
            while d < max_arity && prev_needed_len + d < needed_len {
                scratch.in_needed[scratch.needed_buf[prev_needed_len + d]] = false;
                d += 1;
            }
            needed_len = prev_needed_len;
            chosen_len -= 1;
            scratch.chosen[cls] = UNCHOSEN;
            pop_if_exhausted(
                &mut frame_sp,
                top_idx,
                cls,
                root,
                scratch.frame_next_cand[top_idx],
                cand_len,
                &mut trace,
            );
        }
    }

    Some(improved)
}

#[inline]
fn pop_if_exhausted(
    frame_sp: &mut usize,
    top_idx: usize,
    cls: usize,
    root: usize,
    next_cand: usize,
    cand_len: usize,
    trace: &mut Option<&mut SearchTraceRecorder>,
) {
    if next_cand >= cand_len {
        if let Some(rec) = trace.as_deref_mut() {
            rec.finalize_frame(top_idx, cls, root);
        }
        *frame_sp -= 1;
    }
}

struct DenseSearchResult {
    choices: Vec<usize>,
    improved: bool,
    trace: Option<SearchTree>,
}

/// Core iterative dense branch-and-bound solver: flattens `graph` into a contiguous CSR once,
/// allocates flat SoA scratch buffers once, and runs `search_exact_dag_csr`.
#[allow(clippy::too_many_arguments)]
fn extract_exact_dag_dense_core<V, C, F>(
    graph: &ExtractGraph,
    can_prune: bool,
    root: usize,
    step_budget: usize,
    mut best_choices: Vec<usize>,
    mut best_vals: Vec<V>,
    record_trace: bool,
    cmp_nodes: C,
    price_vals: F,
) -> Option<DenseSearchResult>
where
    V: CostVal,
    C: Fn(usize, usize) -> Ordering,
    F: FnMut(&[usize], &[usize], usize, &mut [V]),
{
    let num_classes = graph.num_classes;
    if num_classes == 0 || root >= num_classes {
        return Some(DenseSearchResult {
            choices: best_choices,
            improved: false,
            trace: None,
        });
    }

    let num_nodes = graph.nodes.len();
    let max_class_size = graph.max_class_size;
    let max_arity = graph.max_arity;
    let mut total_edges = 0usize;
    let mut nid_i = 0usize;
    while nid_i < num_nodes {
        total_edges += graph.nodes[nid_i].unique_children.len();
        nid_i += 1;
    }
    let mut node_child_offsets = vec![0usize; num_nodes + 1];
    let mut node_children = Vec::with_capacity(total_edges);
    nid_i = 0;
    while nid_i < num_nodes {
        node_child_offsets[nid_i] = node_children.len();
        let chs = &graph.nodes[nid_i].unique_children;
        let mut ci = 0usize;
        while ci < max_arity && ci < chs.len() {
            node_children.push(chs[ci]);
            ci += 1;
        }
        nid_i += 1;
    }
    node_child_offsets[num_nodes] = node_children.len();

    let mut class_offsets = vec![0usize; num_classes + 1];
    let mut sorted_nodes = Vec::with_capacity(num_nodes);
    let mut self_loops_by_class: Vec<Vec<usize>> = if record_trace {
        (0..num_classes).map(|_| Vec::new()).collect()
    } else {
        Vec::new()
    };
    let mut cls_i = 0usize;
    while cls_i < num_classes {
        class_offsets[cls_i] = sorted_nodes.len();
        let members = &graph.class_nodes[cls_i];
        let mut mi = 0usize;
        while mi < max_class_size && mi < members.len() {
            let nid = members[mi];
            let ch_start = node_child_offsets[nid];
            let ch_end = node_child_offsets[nid + 1];
            if !contains_usize_bounded(&node_children[ch_start..ch_end], max_arity, cls_i) {
                sorted_nodes.push(nid);
            } else if record_trace {
                self_loops_by_class[cls_i].push(nid);
            }
            mi += 1;
        }
        let start = class_offsets[cls_i];
        let end = sorted_nodes.len();
        heapsort_nodes(&mut sorted_nodes, start, end, max_class_size, &cmp_nodes);
        cls_i += 1;
    }
    class_offsets[num_classes] = sorted_nodes.len();

    let csr = DenseBnbCsr {
        num_classes,
        max_arity,
        strictly_ordered_dag: graph.strictly_ordered_dag,
        class_offsets: &class_offsets,
        sorted_nodes: &sorted_nodes,
        node_child_offsets: &node_child_offsets,
        node_children: &node_children,
    };
    let val_levels = best_vals.len();
    let mut chosen = vec![UNCHOSEN; num_classes];
    let mut chosen_buf = vec![0usize; num_classes];
    let mut needed_buf = vec![0usize; num_classes];
    let mut in_needed = vec![false; num_classes];
    let mut visited = vec![0u32; num_classes];
    let mut acyc_stack = vec![0usize; num_classes];
    let mut frame_cls = vec![0usize; num_classes];
    let mut frame_next_cand = vec![0usize; num_classes];
    let mut frame_active = vec![false; num_classes];
    let mut frame_prev_needed = vec![0usize; num_classes];
    let mut cur_vals = vec![V::default(); val_levels];
    let mut scratch = DenseBnbScratch {
        chosen: &mut chosen,
        chosen_buf: &mut chosen_buf,
        needed_buf: &mut needed_buf,
        in_needed: &mut in_needed,
        visited: &mut visited,
        acyc_stack: &mut acyc_stack,
        frame_cls: &mut frame_cls,
        frame_next_cand: &mut frame_next_cand,
        frame_active: &mut frame_active,
        frame_prev_needed: &mut frame_prev_needed,
        cur_vals: &mut cur_vals,
        best_choices: &mut best_choices,
        best_vals: &mut best_vals,
    };
    let mut recorder = if record_trace {
        Some(SearchTraceRecorder::new(num_classes, self_loops_by_class))
    } else {
        None
    };
    let improved = search_exact_dag_csr(
        &csr,
        can_prune,
        root,
        step_budget,
        &mut scratch,
        recorder.as_mut(),
        price_vals,
    )?;
    let trace = recorder.and_then(SearchTraceRecorder::into_search_tree);
    Some(DenseSearchResult {
        choices: best_choices,
        improved,
        trace,
    })
}

/// Exact multi-level DAG extraction returning both the extraction outcome and (on `Solved`) the
/// recorded [`SearchTree`] cover witness for Lean-proved `validate::search::check_search_cover`.
#[allow(clippy::too_many_arguments)]
pub fn extract_exact_dag_monotone_slice_with_trace<F, G>(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
    can_prune: bool,
    greedy_seed: ExtractionResult,
    price_vals: F,
    finalize_cost: G,
) -> Option<(ExactExtraction, Option<SearchTree>)>
where
    F: FnMut(&[usize], &[usize], usize, &mut [ExactSum]),
    G: FnOnce(&BTreeMap<usize, usize>, &[usize]) -> ExactCost,
{
    extract_exact_dag_monotone_slice_inner(graph, root, step_budget, can_prune, greedy_seed, true, price_vals, finalize_cost)
}

/// Exact multi-level DAG extraction for a concrete, verified monotone production objective
/// (`RegionRawWorkEvaluator`, `ChunkCriticalPathEvaluator`) that writes level values directly into
/// caller-owned `out_vals` with ZERO per-candidate heap allocation.
///
/// `price_vals` writes each level's exact value (`ExactCost::value_at` of what `finalize_cost`
/// prices the same DAG at): the incumbent, the pruning and the selection all order by it.
///
/// `can_prune` MUST ONLY be `true` when the concrete objective mathematically guarantees
/// `price_vals(partial)[i] <= price_vals(full)[i]` for every level `i` and every valid completion
/// `full ⊇ partial`.
#[allow(clippy::too_many_arguments)]
pub fn extract_exact_dag_monotone_slice<F, G>(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
    can_prune: bool,
    greedy_seed: ExtractionResult,
    price_vals: F,
    finalize_cost: G,
) -> Option<ExactExtraction>
where
    F: FnMut(&[usize], &[usize], usize, &mut [ExactSum]),
    G: FnOnce(&BTreeMap<usize, usize>, &[usize]) -> ExactCost,
{
    extract_exact_dag_monotone_slice_inner(graph, root, step_budget, can_prune, greedy_seed, false, price_vals, finalize_cost)
        .map(|(ext, _)| ext)
}

#[allow(clippy::too_many_arguments)]
fn extract_exact_dag_monotone_slice_inner<F, G>(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
    can_prune: bool,
    greedy_seed: ExtractionResult,
    record_trace: bool,
    mut price_vals: F,
    finalize_cost: G,
) -> Option<(ExactExtraction, Option<SearchTree>)>
where
    F: FnMut(&[usize], &[usize], usize, &mut [ExactSum]),
    G: FnOnce(&BTreeMap<usize, usize>, &[usize]) -> ExactCost,
{
    // A caller-supplied price is never a pruning bound. Start from exactly
    // the same evaluator that compares competitors, after rooting the mask.
    let seed = super::prune_and_check_acyclic(graph, root, &greedy_seed.chosen_by_class)?;
    let mut seed_choices = vec![UNCHOSEN; graph.num_classes];
    let mut seed_nodes = Vec::with_capacity(seed.len());
    for (&cls, &nid) in &seed {
        seed_choices[cls] = nid;
        seed_nodes.push(nid);
    }
    sort_unique_nodes(&mut seed_nodes);
    let flat = FlatGraphCosts::from_graph(graph);
    let mut seed_vals = vec![ExactSum::new(); graph.num_levels];
    price_vals(&seed_choices, &seed_nodes, seed_nodes.len(), &mut seed_vals);

    let Some(DenseSearchResult {
        choices: best_choices,
        improved: _,
        trace,
    }) = extract_exact_dag_dense_core(
        graph,
        can_prune,
        root,
        step_budget,
        seed_choices,
        seed_vals,
        record_trace,
        |a, b| flat.cmp_nodes(a, b),
        price_vals,
    ) else {
        let milp = build_milp_base(graph, root);
        return Some((
            ExactExtraction::NeedsExternalMilp {
                greedy_fallback: ExtractionResult {
                    total_cost: finalize_cost(&seed, &seed_nodes),
                    chosen_by_class: seed,
                    chosen_nodes: seed_nodes,
                },
                milp,
            },
            None,
        ));
    };

    let mut chosen_by_class = BTreeMap::new();
    let mut chosen_nodes = Vec::new();
    for (cls, nid) in best_choices.into_iter().enumerate() {
        if nid != UNCHOSEN {
            chosen_by_class.insert(cls, nid);
            chosen_nodes.push(nid);
        }
    }
    sort_unique_nodes(&mut chosen_nodes);
    let total_cost = finalize_cost(&chosen_by_class, &chosen_nodes);
    Some((
        ExactExtraction::Solved(ExtractionResult {
            chosen_by_class,
            chosen_nodes,
            total_cost,
        }),
        trace,
    ))
}

/// Exact multi-level DAG extraction with an unrestricted caller callback `price_nodes`.
///
/// Because an arbitrary callback is NOT guaranteed to be subset-monotone (e.g. a fusion discount
/// where a root+child pair prices cheaper than the root alone), branch-and-bound lower-bound
/// pruning is unconditionally disabled (`can_prune = false`). Concrete monotone production
/// objectives (`RegionRawWorkEvaluator`, `ChunkCriticalPathEvaluator`) call
/// `extract_exact_dag_monotone_slice` instead.
pub fn extract_exact_dag_with<F>(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
    greedy_seed: Option<ExtractionResult>,
    mut price_nodes: F,
) -> Option<ExactExtraction>
where
    F: FnMut(&[usize]) -> ExactCost,
{
    let greedy = match greedy_seed {
        Some(seed) => {
            let chosen_by_class = super::prune_and_check_acyclic(graph, root, &seed.chosen_by_class)?;
            let mut chosen_nodes: Vec<_> = chosen_by_class.values().copied().collect();
            sort_unique_nodes(&mut chosen_nodes);
            let total_cost = price_nodes(&chosen_nodes);
            ExtractionResult { chosen_by_class, chosen_nodes, total_cost }
        }
        None => extract_greedy_dag_with(graph, root, &mut price_nodes)?,
    };
    let mut seed_choices: Vec<usize> = vec![UNCHOSEN; graph.num_classes];
    for (&cls, &nid) in &greedy.chosen_by_class {
        seed_choices[cls] = nid;
    }
    let flat = FlatGraphCosts::from_graph(graph);
    // Because pruning is disabled (`can_prune = false`), `search_exact_dag_csr` ONLY invokes the
    // callback on complete rooted acyclic DAGs. Compare full arbitrary-width `ExactCost`s via
    // `cmp_exact` directly without truncating to `max(graph.num_levels, seed_width)`.
    let mut best_cost = greedy.total_cost.clone();
    let mut best_rank = u64::MAX;
    let seed_vals = vec![best_rank];

    let Some(DenseSearchResult {
        choices: best_choices,
        ..
    }) = extract_exact_dag_dense_core(
        graph,
        false,
        root,
        step_budget,
        seed_choices,
        seed_vals,
        false,
        |a, b| flat.cmp_nodes(a, b),
        |_chosen, nodes, len, out| {
            let c = price_nodes(&nodes[..len]);
            if c.cmp_exact(&best_cost) == Ordering::Less {
                best_cost = c;
                best_rank = best_rank.saturating_sub(1);
                out[0] = best_rank;
            } else {
                out[0] = best_rank;
            }
        },
    ) else {
        let milp = build_milp_base(graph, root);
        return Some(ExactExtraction::NeedsExternalMilp {
            greedy_fallback: greedy,
            milp,
        });
    };

    let mut chosen_by_class = BTreeMap::new();
    let mut chosen_nodes = Vec::new();
    for (cls, nid) in best_choices.into_iter().enumerate() {
        if nid != UNCHOSEN {
            chosen_by_class.insert(cls, nid);
            chosen_nodes.push(nid);
        }
    }
    sort_unique_nodes(&mut chosen_nodes);
    Some(ExactExtraction::Solved(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost: best_cost,
    }))
}

/// Exact multi-level DAG extraction using `ExtractGraph::price_chosen` (zero-allocation B&B loop
/// backed by `FlatGraphCosts` + `FlatPriceScratch`).
pub fn extract_exact_dag(
    graph: &ExtractGraph,
    root: usize,
    step_budget: usize,
) -> Option<ExactExtraction> {
    let greedy = extract_greedy_dag(graph, root)?;
    let mut seed_choices: Vec<usize> = vec![UNCHOSEN; graph.num_classes];
    for (&cls, &nid) in &greedy.chosen_by_class {
        seed_choices[cls] = nid;
    }
    let flat = FlatGraphCosts::from_graph(graph);
    let mut scratch = flat.new_scratch();
    let val_levels = graph.num_levels.max(greedy.total_cost.levels.len());
    let seed_vals: Vec<ExactSum> = (0..val_levels).map(|i| greedy.total_cost.value_at(i)).collect();
    // Every node's amounts are non-negative or `+inf` (`ExtractGraph::add_node`), so a DAG's exact
    // sums and largest peaks never fall as nodes join it: pruning on a partial DAG is sound.
    let Some(DenseSearchResult {
        choices: best_choices,
        improved,
        ..
    }) = extract_exact_dag_dense_core(
        graph,
        true,
        root,
        step_budget,
        seed_choices,
        seed_vals,
        false,
        |a, b| flat.cmp_nodes(a, b),
        |_chosen, nodes, len, out| flat.price_vals_into(&nodes[..len], &mut scratch, out),
    ) else {
        let milp = build_milp_base(graph, root);
        return Some(ExactExtraction::NeedsExternalMilp {
            greedy_fallback: greedy,
            milp,
        });
    };
    let mut chosen_by_class = BTreeMap::new();
    let mut chosen_nodes = Vec::new();
    for (cls, nid) in best_choices.into_iter().enumerate() {
        if nid != UNCHOSEN {
            chosen_by_class.insert(cls, nid);
            chosen_nodes.push(nid);
        }
    }
    sort_unique_nodes(&mut chosen_nodes);
    let total_cost = if improved {
        graph.price_chosen(&chosen_nodes)
    } else {
        greedy.total_cost
    };
    Some(ExactExtraction::Solved(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost,
    }))
}

/// Checks that inserting a choice at `start_cls` does not close any cycle in the partial choice slice
/// using preallocated fixed-capacity scratch buffers and flat CSR adjacency (zero heap allocations
/// and zero per-node pointer chasing per B&B branch).
#[allow(clippy::too_many_arguments)]
fn is_partial_acyclic_dense(
    max_arity: usize,
    node_child_offsets: &[usize],
    node_children: &[usize],
    start_cls: usize,
    chosen: &[usize],
    visit_epoch: &mut u32,
    visited: &mut [u32],
    stack: &mut [usize],
) -> bool {
    let max_pops = visited.len();
    *visit_epoch = visit_epoch.wrapping_add(1);
    if *visit_epoch == 0 {
        let mut vi = 0usize;
        while vi < max_pops {
            visited[vi] = 0;
            vi += 1;
        }
        *visit_epoch = 1;
    }
    let epoch = *visit_epoch;
    let mut sp = 0usize;
    let start_nid = chosen[start_cls];
    if start_nid != UNCHOSEN {
        let ch_start = node_child_offsets[start_nid];
        let ch_end = node_child_offsets[start_nid + 1];
        let mut ci = 0usize;
        while ci < max_arity && ch_start + ci < ch_end {
            let ch = node_children[ch_start + ci];
            if ch == start_cls {
                return false;
            }
            if chosen[ch] != UNCHOSEN && visited[ch] != epoch {
                visited[ch] = epoch;
                stack[sp] = ch;
                sp += 1;
            }
            ci += 1;
        }
    }
    let mut pops = 0usize;
    while sp > 0 && pops < max_pops {
        pops += 1;
        sp -= 1;
        let cur = stack[sp];
        if cur == start_cls {
            return false;
        }
        let cur_nid = chosen[cur];
        if cur_nid != UNCHOSEN {
            let ch_start = node_child_offsets[cur_nid];
            let ch_end = node_child_offsets[cur_nid + 1];
            let mut ci = 0usize;
            while ci < max_arity && ch_start + ci < ch_end {
                let ch = node_children[ch_start + ci];
                if ch == start_cls {
                    return false;
                }
                if chosen[ch] != UNCHOSEN && visited[ch] != epoch {
                    visited[ch] = epoch;
                    stack[sp] = ch;
                    sp += 1;
                }
                ci += 1;
            }
        }
    }
    true
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{Level, MultiLevelCost};

    #[test]
    fn flat_graph_costs_match_price_chosen_exact() {
        let mut g = ExtractGraph::new(3, 2);
        let n0 = g.add_node(
            0,
            "r",
            vec![1, 2],
            MultiLevelCost {
                levels: vec![
                    Level::new(vec![1.0, 0.25], 0.5, 0.125),
                    Level::new(vec![2.0], 0.0, 0.0),
                ],
            },
        ).unwrap();
        let n1 = g.add_node(
            1,
            "a",
            vec![],
            MultiLevelCost {
                levels: vec![
                    Level::new(vec![0.5, 1.75], 2.5, 0.25),
                    Level::new(vec![0.5], 0.0, 0.5),
                ],
            },
        ).unwrap();
        let n2 = g.add_node(
            2,
            "b",
            vec![],
            MultiLevelCost {
                levels: vec![
                    Level::new(vec![2.0_f64.powi(-45), 0.1], 0.0, 0.0),
                    Level::new(vec![3.0], 4.0, 0.0),
                ],
            },
        ).unwrap();
        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        let mut vals = [ExactSum::new(); 2];
        for subset in [&[n0][..], &[n0, n1][..], &[n0, n1, n2][..], &[n2, n0, n1][..]] {
            let expected = g.price_chosen(subset);
            flat.price_vals_into(subset, &mut scratch, &mut vals);
            assert_eq!(cmp_sums(&vals[0], &expected.levels[0].value()), Ordering::Equal);
            assert_eq!(cmp_sums(&vals[1], &expected.levels[1].value()), Ordering::Equal);
        }
    }
    #[test]
    fn flat_graph_costs_price_vals_exact_sum_dyadic_exhaustive() {
        let eps = f64::from_bits((1023u64 - 45) << 52);
        assert_eq!(eps.to_bits(), 2.0_f64.powi(-45).to_bits());
        assert_eq!(
            f64::from_bits((1023u64 - 25) << 52).to_bits(),
            2.0_f64.powi(-25).to_bits()
        );
        let two = |l0: f64, l1: f64| MultiLevelCost {
            levels: vec![Level::new(vec![l0], 0.0, 0.0), Level::new(vec![l1], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::with_capacity(4, 6, 2);
        g.add_node(0, "r", vec![1, 2], two(0.0, 0.0)).unwrap();
        g.add_node(1, "d1", vec![], two(1.0 - 3.0 * eps, 7.0)).unwrap();
        g.add_node(1, "u1", vec![3], two(1.0 - 2.0 * eps, 5.0)).unwrap();
        g.add_node(2, "d2", vec![], two(1.0 - 1.0 * eps, 3.0)).unwrap();
        g.add_node(2, "u2", vec![3], two(1.0, 15.0)).unwrap();
        g.add_node(3, "s", vec![], two(3.0 * eps, 11.0)).unwrap();
        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        let mut out = [ExactSum::new(); 2];
        for k in 1..=4usize {
            for a in 0..6usize {
                for b in 0..6usize {
                    for c in 0..6usize {
                        let seq = [a, b, c, (a + b + c) % 6];
                        flat.price_vals_into(&seq[..k], &mut scratch, &mut out);
                        let mut ref0 = 0.0f64;
                        let mut ref1 = 0.0f64;
                        for &nid in &seq[..k] {
                            ref0 += flat.node_summed[nid * 2];
                            ref1 += flat.node_summed[nid * 2 + 1];
                        }
                        assert_eq!(out[0].finish().to_bits(), ref0.to_bits(), "l0 k={k} seq={:?}", &seq[..k]);
                        assert_eq!(out[1].finish().to_bits(), ref1.to_bits(), "l1 k={k} seq={:?}", &seq[..k]);
                    }
                }
            }
        }
    }

    #[test]
    fn flat_graph_costs_price_vals_keeps_rounding_residuals() {
        // `1.0 + (a + b) * 2^-53` rounded once to nearest, ties to even, in every order of the
        // three nodes: naive left-to-right `f64` addition loses the residuals.
        let eps53 = f64::from_bits((1023u64 - 53) << 52);
        let eps52 = f64::from_bits((1023u64 - 52) << 52);
        let one = |v: f64| MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        };
        let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        for a in 0..=7u64 {
            for b in 0..=7u64 {
                let mut g = ExtractGraph::with_capacity(3, 3, 1);
                g.add_node(0, "", vec![], one(1.0)).unwrap();
                g.add_node(1, "", vec![], one(a as f64 * eps53)).unwrap();
                g.add_node(2, "", vec![], one(b as f64 * eps53)).unwrap();
                let flat = FlatGraphCosts::from_graph(&g);
                let mut scratch = flat.new_scratch();
                let s = a + b;
                let ulps = (s >> 1) + ((s & 1) & ((s >> 1) & 1));
                let expected = 1.0 + ulps as f64 * eps52;
                for seq in perms {
                    let mut out = [ExactSum::new(); 1];
                    flat.price_vals_into(&seq, &mut scratch, &mut out);
                    assert_eq!(out[0].finish().to_bits(), expected.to_bits(), "a={a} b={b} seq={seq:?}");
                }
            }
        }
    }

    /// Branch and bound prunes a partial DAG by its price, sound only if no node joining it lowers
    /// a level: over every sequence of up to four of six nodes (pieces, peaks and added amounts,
    /// `+inf` and residues below an ulp among them), each prefix's exact values never exceed the
    /// next's (`FlatGraphCosts::price_vals_into`, the search's objective).
    #[test]
    fn flat_graph_costs_never_fall_as_nodes_join() {
        let tiny = 2.0_f64.powi(-54);
        let mut g = ExtractGraph::with_capacity(6, 6, 2);
        let amounts = [
            (vec![1.0, 0.0], 0.0, tiny, 3.0),
            (vec![tiny, 2.0], 1.5, 0.0, 0.0),
            (vec![0.0, 0.0], 4.0, 1.0, tiny),
            (vec![f64::INFINITY, 0.0], 0.0, 0.0, 1.0),
            (vec![0.25, tiny], 0.0, f64::INFINITY, 0.0),
            (vec![0.0, 0.0], 0.0, 0.0, 0.0),
        ];
        for (cls, (pieces, peak, added, second)) in amounts.into_iter().enumerate() {
            g.add_node(cls, "", vec![], MultiLevelCost {
                levels: vec![Level::new(pieces, peak, added), Level::new(vec![second], 0.0, 0.0)],
            }).unwrap();
        }
        let flat = FlatGraphCosts::from_graph(&g);
        let mut scratch = flat.new_scratch();
        let (mut before, mut after) = ([ExactSum::new(); 2], [ExactSum::new(); 2]);
        for code in 0..6usize.pow(4) {
            let seq = [code % 6, code / 6 % 6, code / 36 % 6, code / 216];
            for k in 1..4 {
                flat.price_vals_into(&seq[..k], &mut scratch, &mut before);
                flat.price_vals_into(&seq[..=k], &mut scratch, &mut after);
                for level in 0..2 {
                    assert_ne!(cmp_sums(&before[level], &after[level]), Ordering::Greater, "{seq:?}");
                }
            }
        }
    }

    #[test]
    fn unrestricted_callback_skips_partial_assignments_and_preserves_extra_levels() {
        let one = |v: f64| MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::with_capacity(2, 3, 1);
        g.add_node(0, "leaf", vec![], one(1.0)).unwrap();
        g.add_node(0, "pair_root", vec![1], one(10.0)).unwrap();
        g.add_node(1, "child", vec![], one(10.0)).unwrap();

        let mut seed_by_class = BTreeMap::new();
        seed_by_class.insert(0, 0);
        let seed = ExtractionResult {
            chosen_by_class: seed_by_class,
            chosen_nodes: vec![0],
            total_cost: ExactCost::of(&MultiLevelCost {
                levels: vec![
                    Level::new(vec![1.0], 0.0, 0.0),
                    Level::new(vec![5.0], 0.0, 0.0),
                ],
            }),
        };
        let mut saw_partial = false;
        let out = extract_exact_dag_with(&g, 0, 1000, Some(seed), |nodes| {
            let has_root1 = nodes.contains(&1);
            let has_child = nodes.contains(&2);
            if has_root1 && !has_child {
                saw_partial = true;
            }
            ExactCost::of(&if has_root1 && has_child {
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![1.0], 0.0, 0.0),
                        Level::new(vec![5.0], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                        Level::new(vec![], 0.0, -1.0),
                    ],
                }
            } else {
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![1.0], 0.0, 0.0),
                        Level::new(vec![5.0], 0.0, 0.0),
                    ],
                }
            })
        })
        .expect("extraction succeeds");
        assert!(!saw_partial, "unrestricted callback must not be called on partial DAGs");
        match out {
            ExactExtraction::Solved(res) => {
                assert_eq!(res.chosen_by_class.get(&0), Some(&1));
                assert_eq!(res.chosen_by_class.get(&1), Some(&2));
                assert_eq!(res.total_cost.levels.len(), 4);
                assert_eq!(res.total_cost.levels[3].valued(), -1.0);
            }
            ExactExtraction::NeedsExternalMilp { .. } => panic!("expected Solved"),
        }

    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use super::super::check_acyclic_dense;

    /// Proves `check_acyclic_dense` on 4-class branching/diamond graphs (outdegree up to 2):
    /// rejects every reachable cycle and accepts every valid DAG with exact reachability.
    #[kani::proof]
    #[kani::unwind(10)]
    fn kani_acyclic_dense_rejects_cycles_and_accepts_branching_dags() {
        // Class 0 has 2 outgoing edges (branching root -> c0a, c0b).
        // Classes 1, 2, 3 each have 0 or 1 outgoing edge (can form diamonds AND cycles).
        let c0a: usize = kani::any();
        let c0b: usize = kani::any();
        let c1: usize = kani::any();
        let c2: usize = kani::any();
        let c3: usize = kani::any();
        let has1: bool = kani::any();
        let has2: bool = kani::any();
        let has3: bool = kani::any();
        kani::assume(c0a < 4 && c0b < 4 && c1 < 4 && c2 < 4 && c3 < 4);

        let adj0 = [c0a, c0b];
        let adj1 = [c1];
        let adj2 = [c2];
        let adj3 = [c3];
        let empty: [usize; 0] = [];
        let children_of: [&[usize]; 4] = [
            &adj0[..],
            if has1 { &adj1[..] } else { &empty[..] },
            if has2 { &adj2[..] } else { &empty[..] },
            if has3 { &adj3[..] } else { &empty[..] },
        ];
        let present = [true; 4];

        // Ground-truth transitive reachability matrix via Floyd-Warshall (4 vertices).
        let mut adj = [[false; 4]; 4];
        adj[0][c0a] = true;
        adj[0][c0b] = true;
        if has1 {
            adj[1][c1] = true;
        }
        if has2 {
            adj[2][c2] = true;
        }
        if has3 {
            adj[3][c3] = true;
        }
        let mut reach_mat = adj;
        let mut k = 0usize;
        while k < 4 {
            let mut i = 0usize;
            while i < 4 {
                let mut j = 0usize;
                while j < 4 {
                    if reach_mat[i][k] && reach_mat[k][j] {
                        reach_mat[i][j] = true;
                    }
                    j += 1;
                }
                i += 1;
            }
            k += 1;
        }
        let mut reachable_gt = [false; 4];
        reachable_gt[0] = true;
        let mut v = 0usize;
        while v < 4 {
            if reach_mat[0][v] {
                reachable_gt[v] = true;
            }
            v += 1;
        }
        let mut has_reachable_cycle = false;
        let mut u = 0usize;
        while u < 4 {
            if reachable_gt[u] && reach_mat[u][u] {
                has_reachable_cycle = true;
            }
            u += 1;
        }

        let res = check_acyclic_dense(4, 0, &children_of, &present);
        assert_eq!(res.is_none(), has_reachable_cycle);
        if let Some(reach) = res {
            let mut idx = 0usize;
            while idx < 4 {
                assert_eq!(reach[idx], reachable_gt[idx]);
                idx += 1;
            }
        }
    }

    /// A flat table of one level over `node_summed.len()` nodes, one summed piece each, with these
    /// peaks and added amounts.
    fn flat_one_level(
        node_summed: Vec<f64>,
        node_peak: Vec<f64>,
        node_added: Vec<f64>,
    ) -> FlatGraphCosts {
        let n = node_summed.len();
        FlatGraphCosts {
            num_levels: 1,
            total_summed: 1,
            any_peak: true,
            any_added: true,
            level_offsets: vec![0, 1],
            level_has_peak: vec![true],
            level_has_added: vec![true],
            node_summed,
            node_peak,
            node_added,
            node_vals: vec![0.0; n],
        }
    }

    /// `FlatGraphCosts::feed` gives a level's summed accumulator, from dirty scratch, exactly the
    /// chosen nodes' raw values, any `f64`s, in sequence order, for every chosen sequence of length
    /// `1..=4` over six nodes, from a reset accumulator (the dirt is gone). `ExactSum::add` is
    /// stubbed by a recorder of the summands, so the model checker never reasons about the Kulisch
    /// arithmetic: `add` is a function of the state and the summand, so these summands from the
    /// reset state give the real accumulator their sum, whose exactness and order independence are
    /// Lean's `exact_sum_spec` and `exact_sum_perm`.
    #[kani::proof]
    #[kani::stub(ExactSum::add, ExactSum::kani_record)]
    #[kani::unwind(8)]
    fn kani_flat_graph_costs_feed_raw_values() {
        let raw: [f64; 6] = kani::any();
        let flat = flat_one_level(raw.to_vec(), vec![0.0; 6], vec![0.0; 6]);
        let mut scratch = flat.new_scratch();
        scratch.summed_acc[0].add(1.5);

        let k: usize = kani::any();
        let seq: [usize; 4] = kani::any();
        kani::assume(k >= 1 && k <= 4);
        kani::assume(seq[0] < 6 && seq[1] < 6 && seq[2] < 6 && seq[3] < 6);
        flat.feed(&seq[..k], &mut scratch);

        let acc = &scratch.summed_acc[0];
        assert!(acc.kani_recorded(0) == k as u64);
        let mut i = 0usize;
        while i < k {
            assert!(acc.kani_recorded(1 + i) == raw[seq[i]].to_bits());
            i += 1;
        }
    }

    /// `FlatGraphCosts::feed` gives a level's added accumulator exactly the chosen nodes' raw added
    /// amounts, in sequence order, and keeps the largest of zero and their peaks, for any added
    /// amounts, any peaks a graph holds (`ExtractGraph::add_node`: no NaN, none negative) and every
    /// chosen sequence of length `1..=3` over three nodes, against an oracle written apart from its
    /// loop.
    #[kani::proof]
    #[kani::stub(ExactSum::add, ExactSum::kani_record)]
    #[kani::unwind(8)]
    fn kani_flat_graph_costs_feed_peaks_and_added() {
        let peak: [f64; 3] = kani::any();
        let added: [f64; 3] = kani::any();
        kani::assume(peak.iter().all(|&p| !p.is_nan() && p >= 0.0));
        let flat = flat_one_level(vec![1.0; 3], peak.to_vec(), added.to_vec());
        let mut scratch = flat.new_scratch();

        let k: usize = kani::any();
        let seq: [usize; 3] = kani::any();
        kani::assume(k >= 1 && k <= 3);
        kani::assume(seq[0] < 3 && seq[1] < 3 && seq[2] < 3);
        flat.feed(&seq[..k], &mut scratch);

        let added_acc = &scratch.added_acc[0];
        assert!(added_acc.kani_recorded(0) == k as u64);
        let mut i = 0usize;
        while i < k {
            assert!(added_acc.kani_recorded(1 + i) == added[seq[i]].to_bits());
            i += 1;
        }
        let top = scratch.peaks[0];
        let chosen = |n: usize| seq[..k].contains(&n);
        assert!(top >= 0.0);
        assert!((0..3).all(|n| !chosen(n) || top >= peak[n]));
        assert!(top == 0.0 || (0..3).any(|n| chosen(n) && top == peak[n]));
    }

    /// Independent Kani witness checker verifying that `best_choices` encodes a valid, rooted,
    /// closed, strictly acyclic DAG with exact root reachability (no dead/orphan classes) and
    /// independently recomputed cost matching `expected_cost`.
    fn assert_valid_dag_choice_and_cost<const N: usize, const L: usize>(
        csr: &DenseBnbCsr<'_>,
        root: usize,
        best_choices: &[usize; N],
        node_costs: &[[u64; L]],
        expected_cost: [u64; L],
    ) {
        assert!(best_choices[root] != UNCHOSEN);
        // 1. Every chosen class picks a candidate node belonging to that class.
        let mut c = 0usize;
        while c < N {
            let nid = best_choices[c];
            if nid != UNCHOSEN {
                let start = csr.class_offsets[c];
                let end = csr.class_offsets[c + 1];
                let mut found = false;
                let mut k = start;
                while k < end {
                    if csr.sorted_nodes[k] == nid {
                        found = true;
                    }
                    k += 1;
                }
                assert!(found, "chosen node does not belong to class");
            }
            c += 1;
        }
        // 2. Exact reachability, closure, and acyclicity via independent iterative 3-color DFS.
        let mut color = [0u8; N];
        let mut st_cls = [0usize; N];
        let mut st_idx = [0usize; N];
        color[root] = 1;
        st_cls[0] = root;
        st_idx[0] = 0;
        let mut sp = 1usize;
        let mut dfs_steps = 0usize;
        while sp > 0 && dfs_steps < N * 4 {
            dfs_steps += 1;
            let top = sp - 1;
            let u = st_cls[top];
            let nid = best_choices[u];
            assert!(nid != UNCHOSEN);
            let ch_start = csr.node_child_offsets[nid];
            let ch_end = csr.node_child_offsets[nid + 1];
            let idx = st_idx[top];
            if ch_start + idx < ch_end {
                st_idx[top] = idx + 1;
                let ch = csr.node_children[ch_start + idx];
                assert!(best_choices[ch] != UNCHOSEN, "chosen DAG missing child class");
                assert!(color[ch] != 1, "chosen DAG contains a cycle");
                if color[ch] == 0 {
                    color[ch] = 1;
                    st_cls[sp] = ch;
                    st_idx[sp] = 0;
                    sp += 1;
                }
            } else {
                color[u] = 2;
                sp -= 1;
            }
        }
        assert_eq!(sp, 0, "DFS did not finish");
        // 3. Exact reachability (no orphan chosen classes) + independent cost recomputation.
        let mut recomputed = [0u64; L];
        let mut ci = 0usize;
        while ci < N {
            let is_chosen = best_choices[ci] != UNCHOSEN;
            assert_eq!(color[ci] == 2, is_chosen, "chosen set must equal reachable set");
            if is_chosen {
                let nc = node_costs[best_choices[ci]];
                let mut li = 0usize;
                while li < L {
                    recomputed[li] += nc[li];
                    li += 1;
                }
            }
            ci += 1;
        }
        let mut li = 0usize;
        while li < L {
            assert_eq!(recomputed[li], expected_cost[li]);
            li += 1;
        }
    }

    /// Proves `heapsort_nodes` + `sift_down_nodes` produces a sorted permutation of `[0, 1, 2]`
    /// for ALL arbitrary `u16` costs without overflow or panic.
    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_heapsort_nodes_sorts_any_3_nodes() {
        let c0: u16 = kani::any();
        let c1: u16 = kani::any();
        let c2: u16 = kani::any();
        let costs = [c0, c1, c2];
        let mut nodes = [0usize, 1, 2];
        heapsort_nodes(&mut nodes, 0, 3, 3, &|a, b| {
            costs[a].cmp(&costs[b]).then_with(|| a.cmp(&b))
        });
        assert!(nodes[0] < 3 && nodes[1] < 3 && nodes[2] < 3);
        assert!(nodes[0] != nodes[1] && nodes[0] != nodes[2] && nodes[1] != nodes[2]);
        assert!(costs[nodes[0]] <= costs[nodes[1]]);
        assert!(costs[nodes[1]] <= costs[nodes[2]]);
    }

    fn run_kani_search_csr<const N: usize, const L: usize, F>(
        csr: &DenseBnbCsr<'_>,
        best_choices: &mut [usize; N],
        best_vals: &mut [u64; L],
        price_vals: F,
    ) -> Option<bool>
    where
        F: FnMut(&[usize], &[usize], usize, &mut [u64]),
    {
        let mut chosen = [UNCHOSEN; N];
        let mut chosen_buf = [0usize; N];
        let mut needed_buf = [0usize; N];
        let mut in_needed = [false; N];
        let mut visited = [0u32; N];
        let mut acyc_stack = [0usize; N];
        let mut frame_cls = [0usize; N];
        let mut frame_next_cand = [0usize; N];
        let mut frame_active = [false; N];
        let mut frame_prev_needed = [0usize; N];
        let mut cur_vals = [0u64; L];
        let mut scratch = DenseBnbScratch {
            chosen: &mut chosen,
            chosen_buf: &mut chosen_buf,
            needed_buf: &mut needed_buf,
            in_needed: &mut in_needed,
            visited: &mut visited,
            acyc_stack: &mut acyc_stack,
            frame_cls: &mut frame_cls,
            frame_next_cand: &mut frame_next_cand,
            frame_active: &mut frame_active,
            frame_prev_needed: &mut frame_prev_needed,
            cur_vals: &mut cur_vals,
            best_choices,
            best_vals,
        };
        search_exact_dag_csr(csr, true, 0, 128, &mut scratch, None, price_vals)
    }

    /// Shared proof body calling the single allocation-free production `search_exact_dag_csr`
    /// kernel on the 1-level 4-class shared-diamond e-graph over ALL `u16^5` costs for any given
    /// candidate ordering `(c1, c2)`, proving BOTH optimal cost AND valid rooted acyclic DAG
    /// witness in `best_choices`.
    fn prove_branching_diamond_csr(c1: [usize; 2], c2: [usize; 2]) {
        let d1: u16 = kani::any();
        let u1: u16 = kani::any();
        let d2: u16 = kani::any();
        let u2: u16 = kani::any();
        let sh: u16 = kani::any();

        // Class 0: [0 -> {1, 2}]; Class 1: {1(leaf), 2(->{3})}; Class 2: {3(leaf), 4(->{3})}; Class 3: [5(leaf)].
        let class_offsets = [0usize, 1, 3, 5, 6];
        let sorted_nodes = [0usize, c1[0], c1[1], c2[0], c2[1], 5];
        let node_child_offsets = [0usize, 2, 2, 3, 3, 4, 4];
        let node_children = [1usize, 2, 3, 3];
        let csr = DenseBnbCsr {
            num_classes: 4,
            max_arity: 2,
            strictly_ordered_dag: true,
            class_offsets: &class_offsets,
            sorted_nodes: &sorted_nodes,
            node_child_offsets: &node_child_offsets,
            node_children: &node_children,
        };

        let node_cost = [0u64, d1 as u64, u1 as u64, d2 as u64, u2 as u64, sh as u64];
        let c_dd = (d1 as u64) + (d2 as u64);
        let mut best_choices = [0usize, 1, 3, UNCHOSEN];
        let mut best_vals = [c_dd];
        run_kani_search_csr(&csr, &mut best_choices, &mut best_vals, |_chosen, nodes, len, out| {
            let mut s = 0u64;
            let mut i = 0usize;
            while i < 4 && i < len {
                s += node_cost[nodes[i]];
                i += 1;
            }
            out[0] = s;
        })
        .expect("small 4-class diamond must solve within budget");

        let c_ds = (d1 as u64) + (u2 as u64) + (sh as u64);
        let c_sd = (u1 as u64) + (d2 as u64) + (sh as u64);
        let c_ss = (u1 as u64) + (u2 as u64) + (sh as u64);
        let gt_min = c_dd.min(c_ds).min(c_sd).min(c_ss);
        assert_eq!(best_vals[0], gt_min);
        let node_costs_1: [[u64; 1]; 6] = [
            [node_cost[0]],
            [node_cost[1]],
            [node_cost[2]],
            [node_cost[3]],
            [node_cost[4]],
            [node_cost[5]],
        ];
        assert_valid_dag_choice_and_cost(&csr, 0, &best_choices, &node_costs_1, [gt_min]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_d1_d2() {
        prove_branching_diamond_csr([1, 2], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_d1_u2() {
        prove_branching_diamond_csr([1, 2], [4, 3]);
    }

    #[kani::proof]
    #[kani::solver(minisat)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_u1_d2() {
        prove_branching_diamond_csr([2, 1], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_branching_diamond_exact_u1_u2() {
        prove_branching_diamond_csr([2, 1], [4, 3]);
    }

    /// `is_dearer_than`'s decision (`dearer_by`) holds only where the lexicographic order
    /// `cmp_exact` takes (`lexicographic`) is `Greater`, for any three levels' orders and slack
    /// outcomes. The exact sums only decide each level's order, so none is unrolled here.
    #[kani::proof]
    #[kani::unwind(5)]
    fn kani_dearer_only_where_lexicographically_greater() {
        let codes: [i8; 3] = kani::any();
        let beyond: [bool; 3] = kani::any();
        let order = |i: usize| codes[i].cmp(&0);
        if super::super::dearer_by(3, order, |i| beyond[i]) {
            assert_eq!(super::super::lexicographic(3, order), Ordering::Greater);
        }
    }

    /// Proves on the one slice predicate `strictly_worse_vals_slice` that, across arbitrary 3-level
    /// values of a total order (`u64`, as the search is generic over `CostVal`), whenever
    /// `partial[i] <= full[i]` at every level, `strictly_worse_vals_slice(&partial, &best, 3)`
    /// implies `full > best` under an independent 3-level lexicographic comparison.
    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_multilevel_lower_bound_pruning_soundness() {
        let partial: [u64; 3] = kani::any();
        let full: [u64; 3] = kani::any();
        let best: [u64; 3] = kani::any();
        kani::assume(full[0] >= partial[0] && full[1] >= partial[1] && full[2] >= partial[2]);
        if strictly_worse_vals_slice(&partial, &best, 3) {
            let full_gt_best = (full[0] > best[0])
                || (full[0] == best[0] && full[1] > best[1])
                || (full[0] == best[0] && full[1] == best[1] && full[2] > best[2]);
            assert!(full_gt_best);
        }
    }

    /// Shared proof body calling the single allocation-free production `search_exact_dag_csr`
    /// kernel on the 2-level 4-class shared-diamond e-graph with exact `2^-45`-scaled level-0 gaps
    /// (`2^45 - k`, `k in 0..=3`) and arbitrary `u16` level-1 tiebreaks across any candidate order,
    /// checked against an independent native lex-tuple oracle AND `assert_valid_dag_choice_and_cost`.
    fn prove_two_level_diamond_csr(c1: [usize; 2], c2: [usize; 2]) {
        const SCALE: u64 = 1u64 << 45;
        let d1_eps: u8 = kani::any();
        let u1_eps: u8 = kani::any();
        let d2_eps: u8 = kani::any();
        let u2_eps: u8 = kani::any();
        let sh_eps: u8 = kani::any();
        let d1_l1: u16 = kani::any();
        let u1_l1: u16 = kani::any();
        let d2_l1: u16 = kani::any();
        let u2_l1: u16 = kani::any();
        let sh_l1: u16 = kani::any();
        kani::assume(d1_eps <= 3 && u1_eps <= 3 && d2_eps <= 3 && u2_eps <= 3 && sh_eps <= 3);

        let v_d1 = SCALE - (d1_eps as u64);
        let v_u1 = SCALE - (u1_eps as u64);
        let v_d2 = SCALE - (d2_eps as u64);
        let v_u2 = SCALE - (u2_eps as u64);
        let v_sh = sh_eps as u64;

        let class_offsets = [0usize, 1, 3, 5, 6];
        let sorted_nodes = [0usize, c1[0], c1[1], c2[0], c2[1], 5];
        let node_child_offsets = [0usize, 2, 2, 3, 3, 4, 4];
        let node_children = [1usize, 2, 3, 3];
        let csr = DenseBnbCsr {
            num_classes: 4,
            max_arity: 2,
            strictly_ordered_dag: true,
            class_offsets: &class_offsets,
            sorted_nodes: &sorted_nodes,
            node_child_offsets: &node_child_offsets,
            node_children: &node_children,
        };

        let node_vals: [[u64; 2]; 6] = [
            [0, 0],
            [v_d1, d1_l1 as u64],
            [v_u1, u1_l1 as u64],
            [v_d2, d2_l1 as u64],
            [v_u2, u2_l1 as u64],
            [v_sh, sh_l1 as u64],
        ];
        let mut best_choices = [0usize, 1, 3, UNCHOSEN];
        let mut best_vals = [v_d1 + v_d2, (d1_l1 as u64) + (d2_l1 as u64)];
        run_kani_search_csr(&csr, &mut best_choices, &mut best_vals, |_chosen, nodes, len, out| {
            let mut s0 = 0u64;
            let mut s1 = 0u64;
            let mut i = 0usize;
            while i < 4 && i < len {
                let nv = node_vals[nodes[i]];
                s0 += nv[0];
                s1 += nv[1];
                i += 1;
            }
            out[0] = s0;
            out[1] = s1;
        })
        .expect("2-level 4-class diamond must solve within budget");

        // Independent native lex-tuple oracle (never reuses `cmp_vals_slice`).
        let dags: [(u64, u64); 4] = [
            (v_d1 + v_d2, (d1_l1 as u64) + (d2_l1 as u64)),
            (
                v_d1 + v_u2 + v_sh,
                (d1_l1 as u64) + (u2_l1 as u64) + (sh_l1 as u64),
            ),
            (
                v_u1 + v_d2 + v_sh,
                (u1_l1 as u64) + (d2_l1 as u64) + (sh_l1 as u64),
            ),
            (
                v_u1 + v_u2 + v_sh,
                (u1_l1 as u64) + (u2_l1 as u64) + (sh_l1 as u64),
            ),
        ];
        let mut gt_best = dags[0];
        let mut di = 1usize;
        while di < 4 {
            if dags[di] < gt_best {
                gt_best = dags[di];
            }
            di += 1;
        }
        assert_eq!((best_vals[0], best_vals[1]), gt_best);
        assert_valid_dag_choice_and_cost(
            &csr,
            0,
            &best_choices,
            &node_vals,
            [gt_best.0, gt_best.1],
        );
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_d1_d2() {
        prove_two_level_diamond_csr([1, 2], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_d1_u2() {
        prove_two_level_diamond_csr([1, 2], [4, 3]);
    }

    #[kani::proof]
    #[kani::solver(minisat)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_u1_d2() {
        prove_two_level_diamond_csr([2, 1], [3, 4]);
    }

    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(14)]
    fn kani_two_level_diamond_exact_u1_u2() {
        prove_two_level_diamond_csr([2, 1], [4, 3]);
    }

    /// Shared proof body calling the single allocation-free production `search_exact_dag_csr`
    /// kernel on a cyclic 3-class e-graph (`0 <-> 1` and `0 -> 1 -> 2 -> 0`, forcing
    /// `strictly_ordered_dag == false` and exercising `is_partial_acyclic_dense`) over ALL `u16`
    /// node costs and ALL 24 candidate permutations (`2! * 3! * 2!`, partitioned across 4 harnesses
    /// via symbolic `(p1_off in 0..3, swap2 in {false, true})`), verifying BOTH optimal cost AND
    /// valid rooted acyclic DAG witness in `best_choices`.
    fn prove_cyclic_egraph_csr(c0: [usize; 2], perm1_base: usize) {
        const P1: [[usize; 3]; 6] = [
            [2, 3, 4],
            [2, 4, 3],
            [3, 2, 4],
            [3, 4, 2],
            [4, 2, 3],
            [4, 3, 2],
        ];
        let p1_off: usize = kani::any();
        let swap2: bool = kani::any();
        kani::assume(p1_off < 3);
        let c1 = P1[perm1_base + p1_off];
        let c2 = if swap2 { [6, 5] } else { [5, 6] };

        let c0_leaf: u16 = kani::any();
        let c0_1: u16 = kani::any();
        let c1_0: u16 = kani::any();
        let c1_leaf: u16 = kani::any();
        let c1_2: u16 = kani::any();
        let c2_0: u16 = kani::any();
        let c2_leaf: u16 = kani::any();

        // Node 0(cls0): [], Node 1(cls0): [1], Node 2(cls1): [0] (cycle), Node 3(cls1): [],
        // Node 4(cls1): [2], Node 5(cls2): [0] (cycle), Node 6(cls2): [].
        let class_offsets = [0usize, 2, 5, 7];
        let sorted_nodes = [c0[0], c0[1], c1[0], c1[1], c1[2], c2[0], c2[1]];
        let node_child_offsets = [0usize, 0, 1, 2, 2, 3, 4, 4];
        let node_children = [1usize, 0, 2, 0];
        let csr = DenseBnbCsr {
            num_classes: 3,
            max_arity: 1,
            strictly_ordered_dag: false,
            class_offsets: &class_offsets,
            sorted_nodes: &sorted_nodes,
            node_child_offsets: &node_child_offsets,
            node_children: &node_children,
        };

        let node_cost = [
            c0_leaf as u64,
            c0_1 as u64,
            c1_0 as u64,
            c1_leaf as u64,
            c1_2 as u64,
            c2_0 as u64,
            c2_leaf as u64,
        ];
        let mut best_choices = [0usize, UNCHOSEN, UNCHOSEN];
        let mut best_vals = [c0_leaf as u64];
        run_kani_search_csr(&csr, &mut best_choices, &mut best_vals, |_chosen, nodes, len, out| {
            let mut s = 0u64;
            let mut i = 0usize;
            while i < 3 && i < len {
                s += node_cost[nodes[i]];
                i += 1;
            }
            out[0] = s;
        })
        .expect("3-class cyclic graph must solve within budget");

        let dag0 = c0_leaf as u64;
        let dag1 = (c0_1 as u64) + (c1_leaf as u64);
        let dag2 = (c0_1 as u64) + (c1_2 as u64) + (c2_leaf as u64);
        let gt_min = dag0.min(dag1).min(dag2);
        assert_eq!(best_vals[0], gt_min);
        let node_costs_1: [[u64; 1]; 7] = [
            [node_cost[0]],
            [node_cost[1]],
            [node_cost[2]],
            [node_cost[3]],
            [node_cost[4]],
            [node_cost[5]],
            [node_cost[6]],
        ];
        assert_valid_dag_choice_and_cost(&csr, 0, &best_choices, &node_costs_1, [gt_min]);
    }

    #[kani::proof]
    #[kani::solver(minisat)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0l_p1_lo() {
        prove_cyclic_egraph_csr([0, 1], 0);
    }

    #[kani::proof]
    #[kani::solver(minisat)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0l_p1_hi() {
        prove_cyclic_egraph_csr([0, 1], 3);
    }

    #[kani::proof]
    #[kani::solver(minisat)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0e_p1_lo() {
        prove_cyclic_egraph_csr([1, 0], 0);
    }

    #[kani::proof]
    #[kani::solver(minisat)]
    #[kani::unwind(14)]
    fn kani_cyclic_egraph_exact_0e_p1_hi() {
        prove_cyclic_egraph_csr([1, 0], 3);
    }
}
