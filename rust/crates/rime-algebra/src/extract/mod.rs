//! Native Rust DAG extraction (`greedy-dag` + exact multi-level DAG solver) over dense e-graphs.
//!
//! Replaces `dew.algebra.extract` Python loops and per-e-node `DagCostModel` callbacks with
//! zero-callback dense arena extraction priced directly by `rime-facts::Work` (`Fused`/`Walk`),
//! reusing `rime_canon::cert::tarjan_reachable` for SCC cycle detection.

mod cert;
mod exact;

pub use cert::*;
pub use exact::*;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rime_canon::cert::{GraphView, tarjan_reachable};

use crate::engine::AlgebraError;
use rime_facts::exact::ExactSum;
use rime_facts::work::{FusedSchedule, PricedTarget, WalkSchedule, Work};

use crate::validate::choice::{Choice, ChoiceProblem};
use crate::validate::optimal::{LevelSpec, Objective};

/// Relative slack matching `extract.FEASIBLE` (1e-6) for lexicographic level bounds.
pub const FEASIBLE_SLACK: f64 = 1e-6;

/// One level of a node's price as the pricing states it (`extract.Level`): its pieces' amounts, its
/// peak and its added amount, each non-negative or `+inf` (`Level::is_priced`). A DAG's level is
/// these summed over its nodes, exactly (`ExactLevel`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Level {
    pub summed: Vec<f64>,
    pub peak: f64,
    pub added: f64,
}

/// An amount a price holds: non-negative (either zero) or `+inf`; never a NaN, which no order
/// ranks, nor a negative amount, which would make a DAG cheaper for a node it takes.
fn priced(v: f64) -> bool {
    !(v.is_nan() || v < 0.0)
}

impl Level {
    pub fn new(summed: Vec<f64>, peak: f64, added: f64) -> Self {
        Self {
            summed,
            peak,
            added,
        }
    }

    /// Whether every amount is one a price holds (`priced`).
    pub fn is_priced(&self) -> bool {
        priced(self.peak) && priced(self.added) && self.summed.iter().all(|&v| priced(v))
    }
}

/// A node's price, level by level (`extract.Linear`'s coefficients).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MultiLevelCost {
    pub levels: Vec<Level>,
}

impl MultiLevelCost {
    pub fn zero(num_levels: usize) -> Self {
        Self {
            levels: vec![Level::default(); num_levels],
        }
    }

    /// Builds the 2-level `Fused` schedule price directly from `rime-facts::Work`
    /// (matching `cost.Seconds.levels()`).
    pub fn from_fused(work: &Work, target: &PricedTarget, extra: f64) -> Self {
        let sched = FusedSchedule { facts: target };
        let pieces = sched.pieces(work);
        let peak = sched.spanned(work);
        let tie = sched.tiebreak(work);
        Self {
            levels: vec![
                Level::new(pieces, peak, extra),
                Level::new(vec![tie], 0.0, 0.0),
            ],
        }
    }

    /// Builds the 2-level `Walk` schedule price directly from `rime-facts::Work`
    /// (matching `cost.Seconds.levels()`).
    pub fn from_walk(work: &Work, target: &PricedTarget, extra: f64) -> Self {
        let sched = WalkSchedule { facts: target };
        let pieces = sched.pieces(work);
        let peak = sched.spanned(work);
        let tie = sched.tiebreak(work);
        Self {
            levels: vec![
                Level::new(pieces, peak, extra),
                Level::new(vec![tie], 0.0, 0.0),
            ],
        }
    }

    /// Concatenates two multi-level costs (e.g. `carry.Priced`: sequential levels then parallel).
    pub fn concat(&self, other: &Self) -> Self {
        let mut levels = Vec::with_capacity(self.levels.len() + other.levels.len());
        levels.extend(self.levels.iter().cloned());
        levels.extend(other.levels.iter().cloned());
        Self { levels }
    }

    /// Whether every level's amounts are ones a price holds (`Level::is_priced`).
    pub fn is_priced(&self) -> bool {
        self.levels.iter().all(Level::is_priced)
    }
}

/// `x`, as an exact sum.
pub fn exactly(x: f64) -> ExactSum {
    let mut sum = ExactSum::new();
    sum.add(x);
    sum
}

/// The order of two amounts: their values', a NaN above every value and equal to a NaN. The one
/// order every price's amounts and values are compared by, so no path drops a NaN another keeps.
pub fn cmp_amounts(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// The order of two exact sums' values: exact where both are finite; else that of their values
/// (`cmp_amounts`), a finite sum below `+inf` and a NaN whatever its size.
pub fn cmp_sums(a: &ExactSum, b: &ExactSum) -> Ordering {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => match (a.at_least(b), b.at_least(a)) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            _ => Ordering::Less,
        },
        (true, false) => cmp_amounts(0.0, b.finish()),
        (false, true) => cmp_amounts(a.finish(), 0.0),
        (false, false) => cmp_amounts(a.finish(), b.finish()),
    }
}

/// A level's value, `max(pieces..., peak) + added`, exactly: the largest of the peak and the
/// pieces (`cmp_sums`), plus the added sum.
fn level_value<'a>(
    pieces: impl IntoIterator<Item = &'a ExactSum>,
    peak: f64,
    added: &ExactSum,
) -> ExactSum {
    let mut best = exactly(peak);
    for piece in pieces {
        if cmp_sums(piece, &best) == Ordering::Greater {
            best = *piece;
        }
    }
    best.merge(added);
    best
}

/// The value of a level whose pieces are each priced whole, one `f64` each (a DAG's summed work
/// priced once): `max(pieces..., peak) + added`, exactly, the largest by `cmp_amounts`. Equal to
/// `ExactLevel::value` of the same amounts, without an exact sum per piece.
pub fn whole_value(pieces: impl IntoIterator<Item = f64>, peak: f64, added: &ExactSum) -> ExactSum {
    let mut best = peak;
    for piece in pieces {
        if cmp_amounts(piece, best) == Ordering::Greater {
            best = piece;
        }
    }
    let mut value = exactly(best);
    value.merge(added);
    value
}

/// The lexicographic order of `len` levels from each one's order (`order(i)`): the first that is
/// not equal.
fn lexicographic(len: usize, mut order: impl FnMut(usize) -> Ordering) -> Ordering {
    let mut i = 0;
    while i < len {
        let ord = order(i);
        if ord != Ordering::Equal {
            return ord;
        }
        i += 1;
    }
    Ordering::Equal
}

/// A dearer-than decision over `len` levels from each one's order (`order(i)`) and, at a level
/// that is dearer, whether past a slack (`beyond(i)`): false at the first cheaper level, true at
/// the first dearer one past the slack, so true only where `lexicographic` is `Greater`
/// (`kani_dearer_only_where_lexicographically_greater`).
fn dearer_by(
    len: usize,
    mut order: impl FnMut(usize) -> Ordering,
    mut beyond: impl FnMut(usize) -> bool,
) -> bool {
    let mut i = 0;
    while i < len {
        match order(i) {
            Ordering::Less => return false,
            Ordering::Equal => {}
            Ordering::Greater => {
                if beyond(i) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// One level of a DAG's price: its nodes' pieces and added amounts summed exactly, and their
/// largest peak. Its value is `max(summed..., peak) + added`, exactly (`ExactLevel::value`), so
/// levels order as the certificate checker (`validate::optimal`) proves them, never by a rounded
/// sum.
#[derive(Debug, Clone, Default)]
pub struct ExactLevel {
    pub summed: Vec<ExactSum>,
    pub peak: f64,
    pub added: ExactSum,
}

impl ExactLevel {
    /// One node's level, or a level priced whole (`PriceSpec::summed_work_to_cost`).
    pub fn of(level: &Level) -> Self {
        Self {
            summed: level.summed.iter().map(|&v| exactly(v)).collect(),
            peak: level.peak,
            added: exactly(level.added),
        }
    }

    /// This level's value, exactly.
    pub fn value(&self) -> ExactSum {
        level_value(&self.summed, self.peak, &self.added)
    }

    /// This level's value rounded once, for reporting: never what levels are ordered by.
    pub fn valued(&self) -> f64 {
        self.value().finish()
    }
}

/// Equal sums: equal values.
fn same(a: &ExactSum, b: &ExactSum) -> bool {
    cmp_sums(a, b) == Ordering::Equal
}

impl PartialEq for ExactLevel {
    fn eq(&self, other: &Self) -> bool {
        self.summed.len() == other.summed.len()
            && self.summed.iter().zip(&other.summed).all(|(a, b)| same(a, b))
            && self.peak == other.peak
            && same(&self.added, &other.added)
    }
}

/// A DAG's price, level by level, exact: what extractions are ordered, pruned, selected and
/// certified by.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExactCost {
    pub levels: Vec<ExactLevel>,
}

impl ExactCost {
    /// A price priced whole, level by level.
    pub fn of(cost: &MultiLevelCost) -> Self {
        Self {
            levels: cost.levels.iter().map(ExactLevel::of).collect(),
        }
    }

    /// A cost no other is dearer than: +∞ at its first level.
    pub fn unpayable() -> Self {
        Self::of(&MultiLevelCost {
            levels: vec![Level::new(Vec::new(), f64::INFINITY, 0.0)],
        })
    }

    /// A DAG's price from levels priced whole (its summed work's, with no extra) and its nodes'
    /// extras' exact sum, added at the first level.
    pub fn priced_whole(levels: &MultiLevelCost, extra: &ExactSum) -> Self {
        let mut cost = Self::of(levels);
        cost.levels[0].added = *extra;
        cost
    }

    /// Level `i`'s exact value, zero past the last.
    pub fn value_at(&self, i: usize) -> ExactSum {
        self.levels.get(i).map_or_else(ExactSum::new, ExactLevel::value)
    }

    /// Lexicographic comparison of the levels' exact values (`ExactLevel::value`).
    pub fn cmp_exact(&self, other: &Self) -> Ordering {
        let len = self.levels.len().max(other.levels.len());
        lexicographic(len, |i| cmp_sums(&self.value_at(i), &other.value_at(i)))
    }

    /// Whether `self` is strictly dearer than `optimum` beyond `FEASIBLE_SLACK` (`extract._dearer`):
    /// `dearer_by` over the levels' exact orders, a dearer level past the slack on the values
    /// rounded once. True only where `cmp_exact` is `Greater` (`dearer_by`).
    pub fn is_dearer_than(&self, optimum: &Self) -> bool {
        let len = self.levels.len().max(optimum.levels.len());
        dearer_by(
            len,
            |i| cmp_sums(&self.value_at(i), &optimum.value_at(i)),
            |i| {
                let (ours, theirs) = (self.value_at(i).finish(), optimum.value_at(i).finish());
                ours > theirs + FEASIBLE_SLACK * theirs.abs()
            },
        )
    }
}

/// One candidate e-node in the dense extraction graph.
#[derive(Debug, Clone)]
pub struct ExtractNode {
    pub id: usize,
    pub owner: usize,
    pub op: String,
    /// Ordered child class indices (may contain duplicates matching positional arguments).
    pub children: Vec<usize>,
    /// Unique child class indices in first-seen order (used for DAG constraints).
    pub unique_children: Vec<usize>,
    pub cost: MultiLevelCost,
}

/// Dense integer-indexed extraction graph built directly from an in-memory e-graph. Its state is
/// read only outside `add_node`, so every node holds the price `add_node` checked and the
/// summaries it recorded (`level_widths`, `level_has_added`) describe the prices the solvers read:
///
/// ```
/// use rime_algebra::extract::{ExtractGraph, Level, MultiLevelCost};
/// let mut g = ExtractGraph::new(1, 1);
/// let one = MultiLevelCost { levels: vec![Level::new(vec![1.0], 0.0, 0.0)] };
/// let a = g.add_node(0, "a", vec![], one).unwrap();
/// assert_eq!(g.nodes()[a].cost.levels[0].summed, vec![1.0]);
/// ```
///
/// ```compile_fail
/// use rime_algebra::extract::{ExtractGraph, Level, MultiLevelCost};
/// let mut g = ExtractGraph::new(1, 1);
/// let one = MultiLevelCost { levels: vec![Level::new(vec![1.0], 0.0, 0.0)] };
/// let a = g.add_node(0, "a", vec![], one).unwrap();
/// g.nodes[a].cost.levels[0].added = 3.0;
/// ```
#[derive(Debug, Clone)]
pub struct ExtractGraph {
    num_classes: usize,
    nodes: Vec<ExtractNode>,
    class_nodes: Vec<Vec<usize>>,
    num_levels: usize,
    class_sizes: Vec<usize>,
    max_class_size: usize,
    max_arity: usize,
    max_level_width: usize,
    /// `true` iff every edge `(owner -> child)` satisfies `child > owner` (guarantees acyclicity).
    strictly_ordered_dag: bool,
    level_widths: Vec<usize>,
    level_has_added: Vec<bool>,
}

impl ExtractGraph {
    pub fn new(num_classes: usize, num_levels: usize) -> Self {
        Self::with_capacity(num_classes, 0, num_levels)
    }

    /// The number of classes.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// The nodes, in the order `add_node` added them.
    pub fn nodes(&self) -> &[ExtractNode] {
        &self.nodes
    }

    /// Each class's nodes, by index.
    pub fn class_nodes(&self) -> &[Vec<usize>] {
        &self.class_nodes
    }

    /// The number of levels every price is read at.
    pub fn num_levels(&self) -> usize {
        self.num_levels
    }

    pub fn with_capacity(num_classes: usize, node_capacity: usize, num_levels: usize) -> Self {
        let mut class_nodes = Vec::with_capacity(num_classes);
        for _ in 0..num_classes {
            class_nodes.push(Vec::new());
        }
        Self {
            num_classes,
            nodes: Vec::with_capacity(node_capacity),
            class_nodes,
            num_levels,
            class_sizes: vec![0usize; num_classes],
            max_class_size: 0,
            max_arity: 0,
            max_level_width: 0,
            strictly_ordered_dag: true,
            level_widths: vec![0usize; num_levels],
            level_has_added: vec![false; num_levels],
        }
    }

    /// Adds a node of class `owner`: `AlgebraError::Unpriced` where its price holds an amount no
    /// order ranks (`MultiLevelCost::is_priced`), so every node a graph holds is priced.
    pub fn add_node(
        &mut self,
        owner: usize,
        op: impl Into<String>,
        children: Vec<usize>,
        cost: MultiLevelCost,
    ) -> Result<usize, AlgebraError> {
        let op = op.into();
        assert!(owner < self.num_classes, "owner class out of bounds");
        if !cost.is_priced() {
            return Err(AlgebraError::Unpriced { op });
        }
        for (lvl_idx, lvl) in cost.levels.iter().enumerate() {
            if lvl_idx < self.num_levels {
                if lvl.summed.len() > self.level_widths[lvl_idx] {
                    self.level_widths[lvl_idx] = lvl.summed.len();
                }
                if lvl.summed.len() > self.max_level_width {
                    self.max_level_width = lvl.summed.len();
                }
                if lvl.added != 0.0 {
                    self.level_has_added[lvl_idx] = true;
                }
            }
        }
        let mut unique_children = Vec::with_capacity(children.len());
        if children.len() <= 8 {
            for &c in &children {
                assert!(c < self.num_classes, "child class out of bounds");
                if !exact::contains_usize(&unique_children, c) {
                    unique_children.push(c);
                }
            }
        } else {
            let mut seen = BTreeSet::new();
            for &c in &children {
                assert!(c < self.num_classes, "child class out of bounds");
                if seen.insert(c) {
                    unique_children.push(c);
                }
            }
        }
        if unique_children.len() > self.max_arity {
            self.max_arity = unique_children.len();
        }
        for &c in &unique_children {
            if c <= owner {
                self.strictly_ordered_dag = false;
            }
        }
        let id = self.nodes.len();
        self.nodes.push(ExtractNode {
            id,
            owner,
            op,
            children,
            unique_children,
            cost,
        });
        self.class_nodes[owner].push(id);
        self.class_sizes[owner] += 1;
        if self.class_sizes[owner] > self.max_class_size {
            self.max_class_size = self.class_sizes[owner];
        }
        Ok(id)
    }

    /// Breadth-first list of classes reachable from `root`, `root` first.
    pub fn reachable_classes(&self, root: usize) -> Vec<usize> {
        let mut seen = vec![false; self.num_classes];
        let mut order = Vec::new();
        let mut q = VecDeque::new();
        seen[root] = true;
        q.push_back(root);
        while let Some(cls) = q.pop_front() {
            order.push(cls);
            for &nid in &self.class_nodes[cls] {
                for &child in &self.nodes[nid].unique_children {
                    if !seen[child] {
                        seen[child] = true;
                        q.push_back(child);
                    }
                }
            }
        }
        order
    }

    /// Computes cyclic SCC ids over reachable classes using `rime_canon::cert::tarjan_reachable`.
    /// Returns `map[class_id] = Some(scc_id)` for classes belonging to a cycle (size > 1 or self-loop).
    pub fn cyclic_class_sccs(&self, root: usize) -> BTreeMap<usize, u32> {
        let n = self.num_classes;
        let kinds = vec![0u8; n];
        let payload_starts = vec![0usize; n];
        let payload_ends = vec![0usize; n];
        let payloads: Vec<u8> = Vec::new();
        let mut edge_starts = vec![0usize; n];
        let mut edge_ends = vec![0usize; n];
        let mut edges = Vec::new();
        let mut has_self_loop = vec![false; n];

        let mut seen_stamp = vec![0usize; n];
        for cls in 0..n {
            edge_starts[cls] = edges.len();
            let stamp = cls + 1;
            for &nid in &self.class_nodes[cls] {
                for &ch in &self.nodes[nid].unique_children {
                    if ch == cls {
                        has_self_loop[cls] = true;
                    }
                    if seen_stamp[ch] != stamp {
                        seen_stamp[ch] = stamp;
                        edges.push(ch as u32);
                    }
                }
            }
            edge_ends[cls] = edges.len();
        }

        let view = GraphView {
            kinds: &kinds,
            payload_starts: &payload_starts,
            payload_ends: &payload_ends,
            payloads: &payloads,
            edge_starts: &edge_starts,
            edge_ends: &edge_ends,
            edges: &edges,
        };
        let tarjan = tarjan_reachable(&view, root);
        let mut cyclic = BTreeMap::new();
        for scc_idx in 0..tarjan.scc_count() {
            let members = tarjan.scc_slice(scc_idx);
            let is_cycle = members.len() > 1
                || (members.len() == 1 && has_self_loop[members[0]]);
            if is_cycle {
                for &cls in members {
                    cyclic.insert(cls, scc_idx as u32);
                }
            }
        }
        cyclic
    }

    /// Builds a flat CSR [`ChoiceProblem`] over this graph's classes, node owners, unique child
    /// classes, roots, active cuts (node IDs), and caller-supplied per-node `sums`/`maxes` rows
    /// for verification through Lean-proved `validate::choice::check_choice`.
    pub fn build_choice_problem(
        &self,
        roots: Vec<usize>,
        cuts: &[Vec<usize>],
        sum_width: usize,
        sums: Vec<Vec<f64>>,
        max_width: usize,
        maxes: Vec<Vec<f64>>,
    ) -> ChoiceProblem {
        let num_nodes = self.nodes.len();
        let mut node_owner = Vec::with_capacity(num_nodes);
        let mut child_indptr = Vec::with_capacity(num_nodes + 1);
        child_indptr.push(0);
        let mut child_classes = Vec::new();
        for node in &self.nodes {
            node_owner.push(node.owner);
            child_classes.extend_from_slice(&node.unique_children);
            child_indptr.push(child_classes.len());
        }
        let mut cut_indptr = Vec::with_capacity(cuts.len() + 1);
        cut_indptr.push(0);
        let mut cut_nodes = Vec::new();
        for cut in cuts {
            cut_nodes.extend_from_slice(cut);
            cut_indptr.push(cut_nodes.len());
        }
        ChoiceProblem {
            num_classes: self.num_classes,
            node_owner,
            child_indptr,
            child_classes,
            roots,
            cut_indptr,
            cut_nodes,
            sum_width,
            sums,
            max_width,
            maxes,
        }
    }

    /// Builds an exact `(ChoiceProblem, Objective)` pair matching [`ExtractGraph::price_chosen`]
    /// bit-for-bit across all levels (`summed`, `peak`, `added`) for Lean-proved optimality
    /// certification through `validate::optimal::check_optimal`.
    pub fn build_exact_choice_objective(
        &self,
        root: usize,
        cuts: &[Vec<usize>],
    ) -> (ChoiceProblem, Objective) {
        let mut levels = Vec::with_capacity(self.num_levels);
        let mut sum_width = 0usize;
        let mut level_sum_base = Vec::with_capacity(self.num_levels);
        let mut level_added_col = Vec::with_capacity(self.num_levels);
        for l in 0..self.num_levels {
            let base = sum_width;
            let w = self.level_widths[l];
            let pieces: Vec<usize> = (base..base + w).collect();
            sum_width += w;
            let added = if self.level_has_added[l] {
                let col = sum_width;
                sum_width += 1;
                Some(col)
            } else {
                None
            };
            level_sum_base.push(base);
            level_added_col.push(added);
            levels.push(LevelSpec {
                pieces,
                peak: Some(l),
                added,
            });
        }
        let max_width = self.num_levels;
        let mut sums = Vec::with_capacity(self.nodes.len());
        let mut maxes = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut s_row = vec![0.0; sum_width];
            let mut m_row = vec![0.0; max_width];
            for l in 0..self.num_levels {
                if let Some(lvl) = node.cost.levels.get(l) {
                    let base = level_sum_base[l];
                    for (q, &v) in lvl.summed.iter().take(self.level_widths[l]).enumerate() {
                        s_row[base + q] = v;
                    }
                    if let Some(col) = level_added_col[l] {
                        s_row[col] = lvl.added;
                    }
                    m_row[l] = lvl.peak;
                }
            }
            sums.push(s_row);
            maxes.push(m_row);
        }
        let problem =
            self.build_choice_problem(vec![root], cuts, sum_width, sums, max_width, maxes);
        (problem, Objective { levels })
    }

    /// The exact order-independent deduplicated DAG cost of `chosen_nodes`: each level's pieces
    /// and added amounts summed exactly (`ExactSum`, so subsets are exactly monotone for
    /// branch-and-bound lower bounds), never rounded, and its largest peak.
    pub fn price_chosen(&self, chosen_nodes: &[usize]) -> ExactCost {
        assert!(
            chosen_nodes.len() <= self.nodes.len(),
            "deduplicated DAG selection cannot exceed total node count"
        );
        let mut level_offsets = vec![0usize; self.num_levels + 1];
        let mut total_summed = 0usize;
        for lvl_idx in 0..self.num_levels {
            level_offsets[lvl_idx] = total_summed;
            total_summed += self.level_widths[lvl_idx];
        }
        level_offsets[self.num_levels] = total_summed;
        let mut summed_acc = vec![ExactSum::new(); total_summed];
        let mut peaks = vec![0.0f64; self.num_levels];
        let mut added_acc = vec![ExactSum::new(); self.num_levels];
        let node_cap = self.nodes.len();
        let mut ci = 0usize;
        while ci < node_cap && ci < chosen_nodes.len() {
            let nid = chosen_nodes[ci];
            let cost = &self.nodes[nid].cost;
            for lvl_idx in 0..self.num_levels {
                if lvl_idx >= cost.levels.len() {
                    break;
                }
                let lvl = &cost.levels[lvl_idx];
                let base = level_offsets[lvl_idx];
                let width = self.level_widths[lvl_idx];
                let mut s_idx = 0usize;
                while s_idx < width && s_idx < lvl.summed.len() {
                    summed_acc[base + s_idx].add(lvl.summed[s_idx]);
                    s_idx += 1;
                }
                peaks[lvl_idx] = peaks[lvl_idx].max(lvl.peak);
                if self.level_has_added[lvl_idx] {
                    added_acc[lvl_idx].add(lvl.added);
                }
            }
            ci += 1;
        }
        let mut levels = Vec::with_capacity(self.num_levels);
        for lvl_idx in 0..self.num_levels {
            let start = level_offsets[lvl_idx];
            let end = level_offsets[lvl_idx + 1];
            levels.push(ExactLevel {
                summed: summed_acc[start..end].to_vec(),
                peak: peaks[lvl_idx],
                added: added_acc[lvl_idx],
            });
        }
        ExactCost { levels }
    }
}

/// Output of DAG extraction (greedy or exact).
#[derive(Debug, Clone)]
pub struct ExtractionResult {
    /// Selected node ID per chosen class (`chosen_by_class[class] = Some(node_id)`).
    pub chosen_by_class: BTreeMap<usize, usize>,
    /// Sorted unique chosen node IDs reachable from `root`.
    pub chosen_nodes: Vec<usize>,
    /// Total deduplicated multi-level cost of `chosen_nodes`.
    pub total_cost: ExactCost,
}

/// Native Rust `greedy-dag` fixed-point extractor with caller-supplied DAG cost aggregation
/// over `(chosen_by_class, chosen_nodes)` (allowing dependency-aware objectives such as chunk
/// critical-path span to share ONE exact price across greedy, B&B, MILP, and reporting).
pub fn extract_greedy_dag_with_choices<F>(
    graph: &ExtractGraph,
    root: usize,
    mut price_dag: F,
) -> Option<ExtractionResult>
where
    F: FnMut(&BTreeMap<usize, usize>, &[usize], usize) -> ExactCost,
{
    #[derive(Clone)]
    struct ClassChoice {
        /// Sorted unique `(class_id, node_id)` pairs in the extracted DAG rooted at this class.
        dag: Vec<(usize, usize)>,
        cost: ExactCost,
    }

    let reachable = graph.reachable_classes(root);
    let mut is_reach = vec![false; graph.num_classes];
    for &c in &reachable {
        is_reach[c] = true;
    }

    let mut best: Vec<Option<ClassChoice>> = vec![None; graph.num_classes];
    let mut scratch_nodes: Vec<usize> = Vec::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &cls in &reachable {
            for &nid in &graph.class_nodes[cls] {
                let node = &graph.nodes[nid];
                // Skip self-loop nodes and nodes with unsettled children.
                if node.unique_children.contains(&cls) {
                    continue;
                }
                if !node
                    .unique_children
                    .iter()
                    .all(|&ch| best[ch].is_some())
                {
                    continue;
                }
                // Merge child DAGs, rejecting any cycle or conflicting choice on a shared class.
                let mut merged: BTreeMap<usize, usize> = BTreeMap::new();
                merged.insert(cls, nid);
                let mut valid = true;
                for &ch in &node.unique_children {
                    if let Some(ch_best) = &best[ch] {
                        for &(sub_cls, sub_nid) in &ch_best.dag {
                            if sub_cls == cls {
                                // Child transitively depends on `cls`: cycle!
                                valid = false;
                                break;
                            }
                            // In greedy-dag, if two branches pick different nodes for a shared
                            // class, keep the deterministic first/canonical entry; check cycle-free.
                            merged.entry(sub_cls).or_insert(sub_nid);
                        }
                        if !valid {
                            break;
                        }
                    }
                }
                if !valid {
                    continue;
                }
                // Verify merged choices form a cycle-free DAG rooted at `cls` AND prune any
                // unreachable orphan classes left over from conflicting shared-class overrides.
                let Some(pruned) = prune_and_check_acyclic(graph, cls, &merged) else {
                    continue;
                };
                scratch_nodes.clear();
                scratch_nodes.extend(pruned.values().copied());
                let total = price_dag(&pruned, &scratch_nodes, cls);
                let take = match &best[cls] {
                    None => true,
                    Some(prev) => total.cmp_exact(&prev.cost) == Ordering::Less,
                };
                if take {
                    best[cls] = Some(ClassChoice {
                        dag: pruned.into_iter().collect(),
                        cost: total,
                    });
                    changed = true;
                }
            }
        }
    }

    let root_best = best[root].as_ref()?;
    let chosen_by_class: BTreeMap<usize, usize> = root_best.dag.iter().copied().collect();
    let mut chosen_nodes: Vec<usize> = chosen_by_class.values().copied().collect();
    sort_unique_nodes(&mut chosen_nodes);
    let total_cost = price_dag(&chosen_by_class, &chosen_nodes, root);
    Some(ExtractionResult {
        chosen_by_class,
        chosen_nodes,
        total_cost,
    })
}

/// Native Rust `greedy-dag` fixed-point extractor with caller-supplied node-set cost aggregation.
pub fn extract_greedy_dag_with<F>(
    graph: &ExtractGraph,
    root: usize,
    mut price_nodes: F,
) -> Option<ExtractionResult>
where
    F: FnMut(&[usize]) -> ExactCost,
{
    extract_greedy_dag_with_choices(graph, root, |_, nodes, _| price_nodes(nodes))
}

/// Sorts and deduplicates node indices in canonical ascending order, using an inline insertion
/// sort for small DAGs (`<= 8` nodes) to avoid std `driftsort` overhead on tiny selections.
pub(super) fn sort_unique_nodes(nodes: &mut Vec<usize>) {
    if nodes.len() <= 8 {
        for i in 1..nodes.len() {
            let mut j = i;
            while j > 0 && nodes[j - 1] > nodes[j] {
                nodes.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut write = 0usize;
        for read in 0..nodes.len() {
            if write == 0 || nodes[read] != nodes[write - 1] {
                nodes[write] = nodes[read];
                write += 1;
            }
        }
        nodes.truncate(write);
    } else {
        nodes.sort_unstable();
        nodes.dedup();
    }
}

/// Native Rust `greedy-dag` fixed-point extractor (zero callbacks, prices shared nodes once).
pub fn extract_greedy_dag(graph: &ExtractGraph, root: usize) -> Option<ExtractionResult> {
    extract_greedy_dag_with(graph, root, |nodes| graph.price_chosen(nodes))
}

/// Dense, allocation-minimal 3-color iterative DFS cycle check over functional class->children
/// choices that also computes post-order topological ranks (`rank[child] < rank[parent]` for every
/// chosen edge) for Lean-proved `validate::choice::check_choice`. Returns `Some((reachable, rank))`
/// iff the induced subgraph rooted at `root` is acyclic and closed, or `None` on any cycle or
/// missing child.
pub fn check_acyclic_with_ranks(
    num_classes: usize,
    root: usize,
    children_of: &[&[usize]],
    present: &[bool],
) -> Option<(Vec<bool>, Vec<usize>)> {
    if root >= num_classes || !present[root] {
        return None;
    }
    // 0 = unvisited, 1 = on stack, 2 = done.
    // Every class is pushed at most once (when `color[ch] == 0`), so fixed-length arrays of size
    // `num_classes` hold the entire DFS stack with zero dynamic growth.
    let mut color = vec![0u8; num_classes];
    let mut stack_cls = vec![0usize; num_classes];
    let mut stack_idx = vec![0usize; num_classes];
    let mut rank = vec![0usize; num_classes];
    let mut next_rank = 0usize;
    color[root] = 1;
    stack_cls[0] = root;
    stack_idx[0] = 0;
    let mut sp = 1usize;

    while sp > 0 {
        let top = sp - 1;
        let cur_cls = stack_cls[top];
        if !present[cur_cls] {
            return None;
        }
        let children = children_of[cur_cls];
        let idx = stack_idx[top];
        if idx < children.len() {
            let ch = children[idx];
            stack_idx[top] = idx + 1;
            if ch >= num_classes || !present[ch] {
                return None;
            }
            match color[ch] {
                1 => return None, // back-edge -> cycle
                0 => {
                    color[ch] = 1;
                    if sp >= num_classes {
                        return None;
                    }
                    stack_cls[sp] = ch;
                    stack_idx[sp] = 0;
                    sp += 1;
                }
                _ => {}
            }
        } else {
            color[cur_cls] = 2;
            rank[cur_cls] = next_rank;
            next_rank += 1;
            sp -= 1;
        }
    }
    let mut reachable = vec![false; num_classes];
    for i in 0..num_classes {
        reachable[i] = color[i] == 2;
    }
    Some((reachable, rank))
}

/// Dense, allocation-minimal 3-color iterative DFS cycle check over functional class->children choices
/// (Aeneas-extractable pure safe sequential core). Returns `Some(visited_mask)` of classes reachable
/// from `root` iff the induced subgraph is acyclic, or `None` if a cycle is encountered.
pub fn check_acyclic_dense(
    num_classes: usize,
    root: usize,
    children_of: &[&[usize]],
    present: &[bool],
) -> Option<Vec<bool>> {
    check_acyclic_with_ranks(num_classes, root, children_of, present).map(|(reachable, _)| reachable)
}

/// Checks acyclicity of a class->node assignment starting at `root` (3-color iterative DFS),
/// prunes unreachable orphan classes, and returns both the pruned map and the ranked
/// [`validate::choice::Choice`] witness (`rank[child] < rank[parent]`) for `check_choice`.
pub(crate) fn prune_and_rank_acyclic(
    graph: &ExtractGraph,
    root: usize,
    choices: &BTreeMap<usize, usize>,
) -> Option<(BTreeMap<usize, usize>, Choice)> {
    let n = graph.num_classes;
    let mut present = vec![false; n];
    let mut children_of: Vec<&[usize]> = vec![&[]; n];
    for (&cls, &nid) in choices {
        if cls < n && nid < graph.nodes.len() && graph.nodes[nid].owner == cls {
            present[cls] = true;
            children_of[cls] = &graph.nodes[nid].unique_children;
        }
    }
    let (reachable, rank) = check_acyclic_with_ranks(n, root, &children_of, &present)?;
    let mut pruned: BTreeMap<usize, usize> = BTreeMap::new();
    let mut chosen: Vec<Option<usize>> = vec![None; n];
    for (&cls, &nid) in choices {
        if cls < n && reachable[cls] {
            pruned.insert(cls, nid);
            chosen[cls] = Some(nid);
        }
    }
    Some((pruned, Choice { chosen, rank }))
}

/// Checks acyclicity of a class->node assignment starting at `root` (3-color iterative DFS)
/// and returns the minimal pruned map containing ONLY classes reachable from `root`.
pub(crate) fn prune_and_check_acyclic(
    graph: &ExtractGraph,
    root: usize,
    choices: &BTreeMap<usize, usize>,
) -> Option<BTreeMap<usize, usize>> {
    prune_and_rank_acyclic(graph, root, choices).map(|(pruned, _)| pruned)
}

/// Extracts up to `max_variants` distinct valid acyclic DAGs for `root` ordered by cost using
/// caller-supplied exact DAG pricing.
pub fn extract_multiple_with<F>(
    graph: &ExtractGraph,
    root: usize,
    max_variants: usize,
    mut price_nodes: F,
) -> Vec<ExtractionResult>
where
    F: FnMut(&[usize]) -> ExactCost,
{
    if max_variants == 0 {
        return Vec::new();
    }
    let Some(base) = extract_greedy_dag_with(graph, root, &mut price_nodes) else {
        return Vec::new();
    };
    let mut out = vec![base.clone()];
    if max_variants == 1 {
        return out;
    }
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    seen.insert(base.chosen_nodes.clone());

    // Precompute one greedy DAG per reachable class for fast variant assembly.
    let reachable = graph.reachable_classes(root);
    let mut per_class: BTreeMap<usize, ExtractionResult> = BTreeMap::new();
    for &cls in &reachable {
        if let Some(res) = extract_greedy_dag_with(graph, cls, &mut price_nodes) {
            per_class.insert(cls, res);
        }
    }

    // Try alternate nodes at `root` first, then alternate nodes at each reachable class in `base`.
    let mut candidate_classes = vec![root];
    for &cls in base.chosen_by_class.keys() {
        if cls != root {
            candidate_classes.push(cls);
        }
    }

    'outer: for cls in candidate_classes {
        let mut alts: Vec<(ExactCost, usize)> = graph.class_nodes[cls]
            .iter()
            .map(|&nid| (ExactCost::of(&graph.nodes[nid].cost), nid))
            .collect();
        alts.sort_by(|a, b| a.0.cmp_exact(&b.0));
        for (_, alt_nid) in alts {
            if graph.nodes[alt_nid].unique_children.contains(&cls) {
                continue;
            }
            let mut merged = base.chosen_by_class.clone();
            merged.insert(cls, alt_nid);
            let mut complete = true;
            for &ch in &graph.nodes[alt_nid].unique_children {
                if !merged.contains_key(&ch) {
                    if let Some(sub) = per_class.get(&ch) {
                        for (&sub_cls, &sub_nid) in &sub.chosen_by_class {
                            merged.entry(sub_cls).or_insert(sub_nid);
                        }
                    } else {
                        complete = false;
                        break;
                    }
                }
            }
            if !complete {
                continue;
            }
            let Some(pruned) = prune_and_check_acyclic(graph, root, &merged) else {
                continue;
            };
            let mut chosen_nodes: Vec<usize> = pruned.values().copied().collect();
            sort_unique_nodes(&mut chosen_nodes);
            if seen.insert(chosen_nodes.clone()) {
                let total_cost = price_nodes(&chosen_nodes);
                out.push(ExtractionResult {
                    chosen_by_class: pruned,
                    chosen_nodes,
                    total_cost,
                });
                if out.len() >= max_variants {
                    break 'outer;
                }
            }
        }
    }

    out.sort_by(|a, b| a.total_cost.cmp_exact(&b.total_cost));
    out
}

/// Extracts up to `max_variants` distinct valid acyclic DAGs for `root` ordered by cost
/// (native replacement for `EGraph.extract_multiple` in `dew.algebra.error`).
pub fn extract_multiple(
    graph: &ExtractGraph,
    root: usize,
    max_variants: usize,
) -> Vec<ExtractionResult> {
    extract_multiple_with(graph, root, max_variants, |nodes| graph.price_chosen(nodes))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Levels order by their exact values: `a`'s first level is 0.1 plus an added 0.2, exactly
    /// 0.3000000000000000166.., below `b`'s 0.30000000000000004 (0.3000000000000000444..).
    /// Rounded, the two tie and `b`'s cheaper second level would win; the certificate checker
    /// orders them as here (`validate::optimal`'s `certifies_the_exact_winner_of_a_rounded_tie`).
    #[test]
    fn levels_order_by_their_exact_values_not_a_rounded_sum() {
        let cost = |piece: f64, added: f64, second: f64| {
            ExactCost::of(&MultiLevelCost {
                levels: vec![
                    Level::new(vec![piece], 0.0, added),
                    Level::new(vec![second], 0.0, 0.0),
                ],
            })
        };
        let (a, b) = (cost(0.1, 0.2, 1.0), cost(0.30000000000000004, 0.0, 0.0));
        assert_eq!(0.1 + 0.2, 0.30000000000000004);
        assert_eq!(a.cmp_exact(&b), Ordering::Less);
        assert_eq!(b.cmp_exact(&a), Ordering::Greater);
    }

    /// A DAG is priced by its nodes' amounts summed exactly, and every extraction orders DAGs so:
    /// `b` with its `tail` costs `1 + 2^-54` at the first level, above `a`'s 1, though rounded the
    /// two tie and `b`'s second level, 0 against `a`'s 1, would choose `b`.
    #[test]
    fn extractions_choose_by_exact_dag_sums_where_rounding_ties() {
        let two = |first: f64, second: f64| MultiLevelCost {
            levels: vec![
                Level::new(vec![first], 0.0, 0.0),
                Level::new(vec![second], 0.0, 0.0),
            ],
        };
        let tiny = 2.0_f64.powi(-54);
        assert_eq!(1.0 + tiny, 1.0);
        let mut g = ExtractGraph::new(2, 2);
        let a = g.add_node(0, "a", vec![], two(1.0, 1.0)).unwrap();
        let b = g.add_node(0, "b", vec![1], two(1.0, 0.0)).unwrap();
        let tail = g.add_node(1, "tail", vec![], two(tiny, 0.0)).unwrap();
        let dearer = g.price_chosen(&[b, tail]);
        assert_eq!(dearer.levels[0].valued(), 1.0);
        assert_eq!(dearer.cmp_exact(&g.price_chosen(&[a])), Ordering::Greater);

        let greedy = extract_greedy_dag(&g, 0).unwrap();
        assert_eq!(greedy.chosen_nodes, vec![a]);
        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 1000).unwrap() else {
            panic!("expected a solved extraction");
        };
        assert_eq!(exact.chosen_nodes, vec![a]);
        assert_eq!(exact.total_cost, g.price_chosen(&[a]));
        let ranked = extract_multiple(&g, 0, 2);
        let firsts: Vec<_> = ranked.iter().map(|r| r.chosen_nodes.clone()).collect();
        assert_eq!(firsts, vec![vec![a], vec![b, tail]]);
    }

    /// A node's price holds no NaN and no negative amount (either zero and `+inf` are priced):
    /// no order ranks a NaN, and a negative amount would make a DAG cheaper for a node it takes.
    #[test]
    fn a_node_price_with_a_nan_or_a_negative_amount_is_unpriced() {
        let level = |piece: f64, peak: f64, added: f64| MultiLevelCost {
            levels: vec![Level::new(vec![piece], peak, added)],
        };
        for (cost, priced) in [
            (level(2.0, f64::NAN, 0.0), false),
            (level(f64::NAN, 0.0, 0.0), false),
            (level(1.0, 0.0, -1.0), false),
            (level(-f64::MIN_POSITIVE, 0.0, 0.0), false),
            (level(-0.0, 0.0, -0.0), true),
            (level(f64::INFINITY, f64::INFINITY, f64::INFINITY), true),
        ] {
            assert_eq!(cost.is_priced(), priced, "{cost:?}");
        }
    }

    #[test]
    fn a_graph_refuses_an_unpriced_node() {
        let mut g = ExtractGraph::new(1, 1);
        let nan = MultiLevelCost {
            levels: vec![Level::new(vec![2.0], f64::NAN, 0.0)],
        };
        assert!(matches!(g.add_node(0, "nan", vec![], nan), Err(AlgebraError::Unpriced { .. })));
        assert!(g.nodes.is_empty());
    }

    /// One order on every path: a level priced whole (`whole_value`, the pricing evaluators') and
    /// the same level's exact value (`ExactLevel::value`, the priced DAG's) agree, a NaN amount
    /// topping every value on both, `+inf` included.
    #[test]
    fn whole_and_exact_level_values_agree_a_nan_topping_every_value() {
        let amounts = [0.0, -0.0, 0.1, 1.0, 2.0_f64.powi(-54), f64::INFINITY, f64::NAN, -f64::NAN];
        for &piece in &amounts {
            for &peak in &amounts {
                for &added in &[0.0, 0.2, f64::INFINITY] {
                    let whole = whole_value([piece, 0.5], peak, &exactly(added));
                    let level = ExactLevel::of(&Level::new(vec![piece, 0.5], peak, added));
                    let exact = level.value();
                    assert_eq!(cmp_sums(&whole, &exact), Ordering::Equal, "{piece} {peak} {added}");
                    let nan = piece.is_nan() || peak.is_nan();
                    assert_eq!(whole.finish().is_nan(), nan, "{piece} {peak} {added}");
                    if nan {
                        assert_eq!(cmp_sums(&whole, &exactly(f64::INFINITY)), Ordering::Greater);
                    }
                }
            }
        }
    }

    fn single_level(v: f64) -> MultiLevelCost {
        MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        }
    }

    #[test]
    fn exact_beats_greedy_on_shared_node_diamond() {
        // Classic greedy-dag trap:
        // Root class 0 -> (class 1, class 2) [cost 0]
        // Shared class 3 -> leaf [cost 10]
        // Class 1 has two options:
        //   - direct leaf [cost 7] (cheaper locally than 10 + 1 = 11!)
        //   - uses shared class 3 [cost 1]
        // Class 2 has two options:
        //   - direct leaf [cost 7] (cheaper locally than 10 + 1 = 11!)
        //   - uses shared class 3 [cost 1]
        // Greedy picks direct leaf for both (7 + 7 = 14), missing shared class 3 (10 + 1 + 1 = 12)!
        let mut g = ExtractGraph::new(4, 1);
        g.add_node(0, "root", vec![1, 2], single_level(0.0)).unwrap();
        g.add_node(1, "direct1", vec![], single_level(7.0)).unwrap();
        g.add_node(1, "use_shared1", vec![3], single_level(1.0)).unwrap();
        g.add_node(2, "direct2", vec![], single_level(7.0)).unwrap();
        g.add_node(2, "use_shared2", vec![3], single_level(1.0)).unwrap();
        g.add_node(3, "shared_heavy", vec![], single_level(10.0)).unwrap();

        let greedy = extract_greedy_dag(&g, 0).unwrap();
        assert_eq!(greedy.total_cost.levels[0].valued(), 14.0);

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 10_000).unwrap() else {
            panic!("expected native exact solution");
        };
        assert_eq!(exact.total_cost.levels[0].valued(), 12.0);
        assert!(greedy.total_cost.is_dearer_than(&exact.total_cost));
    }

    #[test]
    fn cyclic_egraph_breaks_cycles_cleanly() {
        // Class 0 <-> Class 1 cycle, with escape leaf in Class 1 (cost 5) and Class 0 (cost 20).
        let mut g = ExtractGraph::new(2, 1);
        g.add_node(0, "c0_to_c1", vec![1], single_level(2.0)).unwrap();
        g.add_node(0, "c0_leaf", vec![], single_level(20.0)).unwrap();
        g.add_node(1, "c1_to_c0", vec![0], single_level(1.0)).unwrap();
        g.add_node(1, "c1_leaf", vec![], single_level(5.0)).unwrap();

        let sccs = g.cyclic_class_sccs(0);
        assert_eq!(sccs.len(), 2);

        let greedy = extract_greedy_dag(&g, 0).unwrap();
        assert_eq!(greedy.total_cost.levels[0].valued(), 7.0);

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 10_000).unwrap() else {
            panic!("expected native exact solution");
        };
        assert_eq!(exact.total_cost.levels[0].valued(), 7.0);

        let milp = build_milp_base(&g, 0);
        assert_eq!(milp.candidate_node_ids.len(), 4);
        assert_eq!(milp.num_order_vars, 2);
    }

    #[test]
    fn multi_level_fused_and_walk_costs_compose_from_rime_facts() {
        let h100 = PricedTarget::new(rime_facts::catalog::target_by_generation("sm90").unwrap()).unwrap();
        let w_cheap = Work {
            flops: 1e9,
            ..Work::default()
        };
        let w_dear = Work {
            flops: 4e9,
            ..Work::default()
        };
        let mut g = ExtractGraph::new(1, 2);
        g.add_node(0, "dear", vec![], MultiLevelCost::from_fused(&w_dear, &h100, 0.0)).unwrap();
        g.add_node(0, "cheap", vec![], MultiLevelCost::from_fused(&w_cheap, &h100, 0.0)).unwrap();

        let ExactExtraction::Solved(exact) = extract_exact_dag(&g, 0, 1000).unwrap() else {
            panic!("expected solved");
        };
        assert_eq!(exact.chosen_nodes, vec![1]);
    }

    #[test]
    fn dearer_respects_sub_tolerance_strict_ordering() {
        // Sub-tolerance level-0 improvement must never be flagged dearer via level 1:
        // a = (1 - 2^-25, 2), b = (1, 1): a is STRICTLY cheaper at level 0 so MUST NOT be dearer!
        let two = |first: f64, second: f64| {
            ExactCost::of(&MultiLevelCost {
                levels: vec![
                    Level::new(vec![first], 0.0, 0.0),
                    Level::new(vec![second], 0.0, 0.0),
                ],
            })
        };
        let a = two(1.0 - 2.0_f64.powi(-25), 2.0);
        let b = two(1.0, 1.0);
        assert_eq!(a.cmp_exact(&b), Ordering::Less);
        assert!(!a.is_dearer_than(&b));

        // When a is slightly higher within tolerance at level 0 and strictly higher at level 1,
        // is_dearer_than is true AND cmp_exact is Greater.
        let c = two(1.0 + 2.0_f64.powi(-25), 2.0);
        assert!(c.is_dearer_than(&b));
        assert_eq!(c.cmp_exact(&b), Ordering::Greater);
    }

    #[test]
    fn milp_base_upward_reachability_forbids_orphan_classes() {
        // Class 0 -> choice A (leaf 0, cost 1) OR choice B (child class 1, cost 2).
        // Class 1 -> leaf 1 (cost 0). An orphan selection y_0A=1 AND y_1=1 must violate upward row!
        let mut g = ExtractGraph::new(2, 1);
        g.add_node(0, "a", vec![], single_level(1.0)).unwrap();
        g.add_node(0, "b", vec![1], single_level(2.0)).unwrap();
        g.add_node(1, "orphan_leaf", vec![], single_level(0.0)).unwrap();
        let milp = build_milp_base(&g, 0);
        // Evaluate row residuals for y = [1 (0a), 0 (0b), 1 (1_leaf)]:
        let y = [1.0, 0.0, 1.0];
        let mut violated = false;
        for r in 0..milp.row_lower.len() {
            let mut sum = 0.0;
            for k in milp.row_indptr[r]..milp.row_indptr[r + 1] {
                let col = milp.row_indices[k];
                if col < y.len() {
                    sum += milp.row_data[k] * y[col];
                }
            }
            if sum < milp.row_lower[r] - 1e-9 || sum > milp.row_upper[r] + 1e-9 {
                violated = true;
            }
        }
        assert!(violated, "orphan selection must be infeasible under MILP base constraints");
    }

    #[test]
    fn exact_bnb_never_prunes_better_level0_despite_worse_level1_inside_1e12() {
        // Exact counterexample: incumbent (1.0, 1.0) vs candidate (1.0 - 2^-45, 2.0) with a
        // zero-cost descendant. Level 0 is strictly cheaper by 2^-45 (< 1e-12) so B&B MUST NOT
        // prune via level 1 even when seeded with (1.0, 1.0)!
        let two_level = |l0: f64, l1: f64| MultiLevelCost {
            levels: vec![Level::new(vec![l0], 0.0, 0.0), Level::new(vec![l1], 0.0, 0.0)],
        };
        let eps = 2.0_f64.powi(-45);
        let mut g = ExtractGraph::new(3, 2);
        let n_incumbent = g.add_node(0, "incumbent", vec![1], two_level(1.0, 1.0)).unwrap();
        let n_better = g.add_node(0, "better_l0", vec![2], two_level(1.0 - eps, 2.0)).unwrap();
        let n_leaf1 = g.add_node(1, "leaf1", vec![], two_level(0.0, 0.0)).unwrap();
        g.add_node(2, "leaf2", vec![], two_level(0.0, 0.0)).unwrap();

        // Seed B&B with the suboptimal incumbent (1.0, 1.0).
        let mut seed_map = BTreeMap::new();
        seed_map.insert(0, n_incumbent);
        seed_map.insert(1, n_leaf1);
        let seed = ExtractionResult {
            chosen_by_class: seed_map,
            chosen_nodes: vec![n_incumbent, n_leaf1],
            total_cost: ExactCost::of(&two_level(1.0, 1.0)),
        };
        let ExactExtraction::Solved(exact) =
            extract_exact_dag_with(&g, 0, 1024, Some(seed), |nodes| g.price_chosen(nodes)).unwrap()
        else {
            panic!("expected exact solution");
        };
        assert_eq!(exact.chosen_by_class.get(&0), Some(&n_better));
        assert_eq!(exact.total_cost.levels[0].valued(), 1.0 - eps);
        assert_eq!(exact.total_cost.levels[1].valued(), 2.0);

    }

    #[test]
    fn exact_bnb_with_unrestricted_callback_never_prunes_fusion_discount() {
        // Exact non-monotone counterexample: incumbent leaf priced 1.0, alternate root priced 2.0
        // alone but 0.0 once combined with its child (fusion discount). Because `extract_exact_dag_with`
        // accepts an unrestricted callback, it MUST NOT prune using stored `graph.nodes[*].cost`!
        let one = |v: f64| MultiLevelCost {
            levels: vec![Level::new(vec![v], 0.0, 0.0)],
        };
        let mut g = ExtractGraph::new(2, 1);
        let n_incumbent = g.add_node(0, "incumbent_leaf", vec![], one(1.0)).unwrap();
        let n_alt_root = g.add_node(0, "alt_root", vec![1], one(2.0)).unwrap();
        let n_child = g.add_node(1, "child", vec![], one(0.0)).unwrap();

        let mut seed_map = BTreeMap::new();
        seed_map.insert(0, n_incumbent);
        let seed = ExtractionResult {
            chosen_by_class: seed_map,
            chosen_nodes: vec![n_incumbent],
            total_cost: ExactCost::of(&one(1.0)),
        };
        let price_fusion = |nodes: &[usize]| {
            ExactCost::of(&one(if nodes.contains(&n_alt_root) && nodes.contains(&n_child) {
                0.0
            } else if nodes.contains(&n_alt_root) {
                2.0
            } else {
                1.0
            }))
        };
        let ExactExtraction::Solved(exact) =
            extract_exact_dag_with(&g, 0, 1024, Some(seed), price_fusion).unwrap()
        else {
            panic!("expected exact solution");
        };
        assert_eq!(exact.chosen_by_class.get(&0), Some(&n_alt_root));
        assert_eq!(exact.chosen_by_class.get(&1), Some(&n_child));
        assert_eq!(exact.total_cost.levels[0].valued(), 0.0);
    }
}
