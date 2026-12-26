//! Optimality certificate (`BranchCert`) emission for extraction choices, checked directly
//! against Lean-proved [`crate::validate::optimal::check_optimal`].
//!
//! Supports both zero-solver pure-Rust branch-and-bound certificates (`oracle = None`) and
//! LP-dual Lagrangian certificates (`oracle = Some(&dyn MilpOracle)` using [`MilpOracle::solve_lp`])
//! with dynamic cycle separation and exact-arithmetic dual polishing. Every returned [`BranchCert`]
//! is verified by [`check_optimal`] before returning `Some`, so no unverified certificate is ever
//! emitted.

use std::collections::{BTreeMap, HashMap};

use rime_facts::exact::ExactSum;

use super::{ExtractGraph, UNCHOSEN, prune_and_rank_acyclic};
use crate::milp::{MilpOracle, MilpProblem};
use crate::validate::choice::{Choice, ChoiceProblem, check_choice};
use crate::validate::optimal::{BranchCert, CertNode, LeafBound, LevelSpec, Objective, Row, check_optimal};

const FREE: u8 = 0;
const UNTAKEN: u8 = 1;
const TAKEN: u8 = 2;

/// Outcome of attempting to emit a Lean-verified [`BranchCert`] optimality proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertOutcome {
    /// Emitted a `check_optimal`-verified certificate proving `c` is globally optimal.
    Certified(BranchCert),
    /// Found a feasible rooted acyclic choice strictly cheaper than `c`.
    Suboptimal,
    /// Proof could not be completed (node budget exhausted or an earlier added-only pin is not
    /// expressible in the certificate row language; incumbent is not proven suboptimal).
    Incomplete,
    /// Inputs (`c`, `obj`, or certificate validation) were invalid.
    Invalid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubtreeStatus {
    Closed,
    Suboptimal,
    Incomplete,
}

#[derive(Debug, Clone, Copy)]
enum DfsFrame {
    Enter,
    TakeBranch {
        branch_node: usize,
    },
    UndoTaken {
        branch_node: usize,
        owner: usize,
        prev_needed_len: usize,
    },
}

/// Target exact values for one level of the incumbent choice `c`.
#[derive(Debug, Clone)]
struct LevelTarget {
    pieces: Vec<ExactSum>,
    rest: ExactSum,
    infinite: bool,
    zero: bool,
    /// Single-rounded magnitude used only to scale continuous LP rows to O(1); never used for
    /// exact bound comparisons.
    scale_hint: f64,
}

fn reads_class(p: &ChoiceProblem, node: usize, cls: usize) -> bool {
    p.child_classes[p.child_indptr[node]..p.child_indptr[node + 1]].contains(&cls)
}

fn takes_node(p: &ChoiceProblem, c: &Choice, m: usize) -> bool {
    c.chosen[p.node_owner[m]] == Some(m)
}

fn largest_chosen(p: &ChoiceProblem, c: &Choice, k: usize) -> f64 {
    let mut best = 0.0_f64;
    for m in c.chosen.iter().flatten().copied() {
        let v = p.maxes[m][k];
        if v > best {
            best = v;
        }
    }
    best
}

fn infinite_at_level(p: &ChoiceProblem, lv: &LevelSpec, m: usize) -> bool {
    lv.pieces.iter().any(|&k| p.sums[m][k].is_infinite())
        || lv.peak.is_some_and(|k| p.maxes[m][k].is_infinite())
        || lv.added.is_some_and(|a| p.sums[m][a].is_infinite())
}

fn at_least_all(s: &ExactSum, target: &LevelTarget) -> bool {
    target.pieces.iter().all(|p| s.at_least(p)) && s.at_least(&target.rest)
}

fn exceeds_all(s: &ExactSum, target: &LevelTarget) -> bool {
    target.pieces.iter().all(|p| !p.at_least(s)) && !target.rest.at_least(s)
}

fn compute_level_target(
    p: &ChoiceProblem,
    lv: &LevelSpec,
    c: &Choice,
    scale: usize,
) -> LevelTarget {
    let mut added = ExactSum::new();
    if let Some(a) = lv.added {
            for (m, row) in p.sums.iter().enumerate() {
                if takes_node(p, c, m) {
                    added.add_scaled(row[a], scale);
                }
            }
        }
        let mut pieces = Vec::with_capacity(lv.pieces.len());
        for &col in &lv.pieces {
            let mut s = added;
            for (m, row) in p.sums.iter().enumerate() {
                if takes_node(p, c, m) {
                    s.add_scaled(row[col], scale);
                }
            }
        pieces.push(s);
    }
    let mut rest = added;
    if let Some(pk) = lv.peak {
        rest.add_scaled(largest_chosen(p, c, pk), scale);
    }
    let infinite = !rest.is_finite() || pieces.iter().any(|s| !s.is_finite());
    let zero = !infinite && rest.is_zero() && pieces.iter().all(ExactSum::is_zero);
    let mut top = rest;
    for s in &pieces {
        if !infinite && s.at_least(&top) {
            top = *s;
        }
    }
    let scale_hint = if infinite { 1.0 } else { top.finish() };
    LevelTarget {
        pieces,
        rest,
        infinite,
        zero,
        scale_hint,
    }
}

fn sub_pin_exact(
    p: &ChoiceProblem,
    jlv: &LevelSpec,
    c: &Choice,
    pin: &LevelTarget,
    n: u64,
    lb: &mut ExactSum,
) {
    let top_is_piece = pin.pieces.iter().position(|s| at_least_all(s, pin));
    for (m, row) in p.sums.iter().enumerate() {
        if takes_node(p, c, m) {
            if let Some(a) = jlv.added {
                lb.add_times(n, -row[a], 0);
            }
            if let Some(pq) = top_is_piece {
                lb.add_times(n, -row[jlv.pieces[pq]], 0);
            }
        }
    }
    if top_is_piece.is_none()
        && let Some(pk) = jlv.peak
    {
        lb.add_times(n, -largest_chosen(p, c, pk), 0);
    }
}

#[derive(Debug, Clone)]
struct ReducedCost {
    sum: ExactSum,
    infinite: bool,
}

fn charge_reduced(red: &mut [ReducedCost], m: usize, n: u64, x: f64, scale: usize) {
    if n == 0 {
        return;
    }
    if x.is_finite() {
        red[m].sum.add_times(n, x, scale);
    } else {
        red[m].infinite = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_leaf_bound(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    cycles: &[Vec<usize>],
    pins: &[LevelTarget],
    l: usize,
    fix: &[u8],
    b: &LeafBound,
) -> Option<(Vec<ReducedCost>, ExactSum, bool)> {
    let lv = &obj.levels[l];
    if b.scale >= 2048 || b.pieces.len() != lv.pieces.len() {
        return None;
    }
    let mut weight_sum: u128 = 0;
    for &w in &b.pieces {
        weight_sum = weight_sum.saturating_add(w as u128);
    }
    for &(m, w) in &b.peaks {
        if m >= p.node_owner.len() || (lv.peak.is_none() && w != 0) {
            return None;
        }
        weight_sum = weight_sum.saturating_add(w as u128);
    }
    if weight_sum == u128::MAX || (b.scale < 128 && weight_sum > (1u128 << b.scale)) {
        return None;
    }

    let nodes = p.node_owner.len();
    let unpayable = pins[l].infinite;
    let mut red: Vec<ReducedCost> = (0..nodes)
        .map(|m| {
            let mut r = ReducedCost {
                sum: ExactSum::new(),
                infinite: false,
            };
            if unpayable {
                if infinite_at_level(p, lv, m) {
                    r.sum.add_scaled(1.0, b.scale);
                }
            } else if let Some(a) = lv.added {
                let x = p.sums[m][a];
                if x.is_finite() {
                    r.sum.add_scaled(x, b.scale);
                } else {
                    r.infinite = true;
                }
            }
            r
        })
        .collect();

    if !unpayable {
        for (q, &col) in lv.pieces.iter().enumerate() {
            let w = b.pieces[q];
            if w != 0 {
                for (m, row) in p.sums.iter().enumerate() {
                    charge_reduced(&mut red, m, w, row[col], 0);
                }
            }
        }
        if let Some(pk) = lv.peak {
            for &(m, w) in &b.peaks {
                charge_reduced(&mut red, m, w, p.maxes[m][pk], 0);
            }
        }
    }

    let mut lb = ExactSum::new();
    for &(row, n) in &b.duals {
        if n == 0 {
            continue;
        }
        match row {
            Row::AtMostOne(k) => {
                if k >= p.num_classes {
                    return None;
                }
                for (m, &owner) in p.node_owner.iter().enumerate() {
                    if owner == k {
                        charge_reduced(&mut red, m, n, 1.0, 0);
                    }
                }
                lb.add_times(n, -1.0, 0);
            }
            Row::Root(r) => {
                let &r_cls = p.roots.get(r)?;
                for (m, &owner) in p.node_owner.iter().enumerate() {
                    if owner == r_cls {
                        charge_reduced(&mut red, m, n, -1.0, 0);
                    }
                }
                lb.add_times(n, 1.0, 0);
            }
            Row::Closure(a, d) => {
                if a >= nodes || d >= p.num_classes || !reads_class(p, a, d) {
                    return None;
                }
                charge_reduced(&mut red, a, n, 1.0, 0);
                for (m, &owner) in p.node_owner.iter().enumerate() {
                    if owner == d {
                        charge_reduced(&mut red, m, n, -1.0, 0);
                    }
                }
            }
            Row::Cut(q) => {
                if q + 1 >= p.cut_indptr.len() {
                    return None;
                }
                lb.add_times(n, 1.0, 0);
                for &m in &p.cut_nodes[p.cut_indptr[q]..p.cut_indptr[q + 1]] {
                    charge_reduced(&mut red, m, n, 1.0, 0);
                    lb.add_times(n, -1.0, 0);
                }
            }
            Row::Cycle(i) => {
                let cyc = cycles.get(i)?;
                lb.add_times(n, 1.0, 0);
                for &m in cyc {
                    charge_reduced(&mut red, m, n, 1.0, 0);
                    lb.add_times(n, -1.0, 0);
                }
            }
            Row::PinPiece(j, q) => {
                if j >= l || q >= obj.levels[j].pieces.len() || pins[j].infinite {
                    return None;
                }
                let jlv = &obj.levels[j];
                for (m, row) in p.sums.iter().enumerate() {
                    charge_reduced(&mut red, m, n, row[jlv.pieces[q]], 0);
                    if let Some(a) = jlv.added {
                        charge_reduced(&mut red, m, n, row[a], 0);
                    }
                }
                sub_pin_exact(p, jlv, c, &pins[j], n, &mut lb);
            }
            Row::PinPeak(j, a) => {
                if j >= l || a >= nodes || obj.levels[j].peak.is_none() || pins[j].infinite {
                    return None;
                }
                let jlv = &obj.levels[j];
                if let Some(pk) = jlv.peak {
                    charge_reduced(&mut red, a, n, p.maxes[a][pk], 0);
                }
                if let Some(add) = jlv.added {
                    for (m, row) in p.sums.iter().enumerate() {
                        charge_reduced(&mut red, m, n, row[add], 0);
                    }
                }
                sub_pin_exact(p, jlv, c, &pins[j], n, &mut lb);
            }
        }
    }

    let mut unbounded = false;
    for m in 0..nodes {
        if fix[m] == TAKEN {
            if red[m].infinite {
                unbounded = true;
            }
            lb.merge(&red[m].sum);
        } else if fix[m] == FREE && !red[m].infinite && (!red[m].sum.is_finite() || red[m].sum.is_negative()) {
            lb.merge(&red[m].sum);
        }
    }
    if unbounded {
        return Some((red, lb, true));
    }
    if !lb.is_finite() {
        return Some((red, lb, false));
    }
    let holds = if unpayable {
        !lb.is_negative() && !lb.is_zero()
    } else {
        let scaled_at = compute_level_target(p, lv, c, b.scale);
        !scaled_at.infinite && at_least_all(&lb, &scaled_at)
    };
    Some((red, lb, holds))
}

#[derive(Debug, Clone, Copy)]
enum LpRowKind {
    EpigraphPiece(usize),
    EpigraphPeak(usize),
    Structural(Row),
    Pin(Row, f64),
}

enum LpOutcome {
    Closed(LeafBound),
    BranchOn(usize),
    Fallback,
}

struct CertBuilder<'a> {
    p: &'a ChoiceProblem,
    obj: &'a Objective,
    c: &'a Choice,
    pins: Vec<LevelTarget>,
    class_nodes: Vec<Vec<usize>>,
    root_index: Vec<Option<usize>>,
    cuts_for_node: Vec<Vec<usize>>,
    cycles: Vec<Vec<usize>>,
    cycle_map: HashMap<Vec<usize>, usize>,
    oracle: Option<&'a dyn MilpOracle>,
    node_budget: usize,
    nodes_emitted: usize,
}

impl<'a> CertBuilder<'a> {
    fn new(
        p: &'a ChoiceProblem,
        obj: &'a Objective,
        c: &'a Choice,
        oracle: Option<&'a dyn MilpOracle>,
        node_budget: usize,
    ) -> Self {
        let num_nodes = p.node_owner.len();
        let mut class_nodes = vec![Vec::new(); p.num_classes];
        for (nid, &cls) in p.node_owner.iter().enumerate() {
            class_nodes[cls].push(nid);
        }
        let mut root_index = vec![None; p.num_classes];
        for (r, &cls) in p.roots.iter().enumerate() {
            if root_index[cls].is_none() {
                root_index[cls] = Some(r);
            }
        }
        let mut cuts_for_node = vec![Vec::new(); num_nodes];
        let num_cuts = p.cut_indptr.len().saturating_sub(1);
        for q in 0..num_cuts {
            for &nid in &p.cut_nodes[p.cut_indptr[q]..p.cut_indptr[q + 1]] {
                cuts_for_node[nid].push(q);
            }
        }
        let pins = obj
            .levels
            .iter()
            .map(|lv| compute_level_target(p, lv, c, 0))
            .collect();
        Self {
            p,
            obj,
            c,
            pins,
            class_nodes,
            root_index,
            cuts_for_node,
            cycles: Vec::new(),
            cycle_map: HashMap::new(),
            oracle,
            node_budget,
            nodes_emitted: 0,
        }
    }

    fn register_cycle(&mut self, mut cyc: Vec<usize>) -> usize {
        if let Some((min_pos, _)) = cyc.iter().enumerate().min_by_key(|&(_, &v)| v) {
            cyc.rotate_left(min_pos);
        }
        if let Some(&id) = self.cycle_map.get(&cyc) {
            return id;
        }
        let id = self.cycles.len();
        self.cycle_map.insert(cyc.clone(), id);
        self.cycles.push(cyc);
        id
    }

    /// Finds a directed cycle closed by taking `new_node` alongside currently chosen nodes
    /// (`chosen_by_class[cls] = nid`). Returns nodes `[new_node, n_1, ..., n_k]` where each node
    /// reads the next node's owner class and `n_k` reads `owner[new_node]`.
    fn find_closed_cycle(&self, chosen_by_class: &[usize], new_node: usize) -> Option<Vec<usize>> {
        let target_cls = self.p.node_owner[new_node];
        if reads_class(self.p, new_node, target_cls) {
            return Some(vec![new_node]);
        }
        let mut visited = vec![false; self.p.num_classes];
        let mut parent_node = vec![UNCHOSEN; self.p.num_classes];
        let mut stack = Vec::new();
        for &ch in &self.p.child_classes[self.p.child_indptr[new_node]..self.p.child_indptr[new_node + 1]] {
            if chosen_by_class[ch] != UNCHOSEN && !visited[ch] {
                visited[ch] = true;
                parent_node[ch] = new_node;
                stack.push(ch);
            }
        }
        while let Some(cls) = stack.pop() {
            let nid = chosen_by_class[cls];
            for &ch in &self.p.child_classes[self.p.child_indptr[nid]..self.p.child_indptr[nid + 1]] {
                if ch == target_cls {
                    // Reconstruct `new_node -> ... -> nid` reading `target_cls`.
                    let mut path = vec![nid];
                    let mut cur_cls = cls;
                    while parent_node[cur_cls] != new_node {
                        let p_nid = parent_node[cur_cls];
                        path.push(p_nid);
                        cur_cls = self.p.node_owner[p_nid];
                    }
                    path.push(new_node);
                    path.reverse();
                    return Some(path);
                }
                if chosen_by_class[ch] != UNCHOSEN && !visited[ch] {
                    visited[ch] = true;
                    parent_node[ch] = nid;
                    stack.push(ch);
                }
            }
        }
        None
    }

    fn find_broken_cut(&self, fix: &[u8], new_node: usize) -> Option<usize> {
        for &q in &self.cuts_for_node[new_node] {
            let slice = &self.p.cut_nodes[self.p.cut_indptr[q]..self.p.cut_indptr[q + 1]];
            if slice.iter().all(|&m| fix[m] == TAKEN) {
                return Some(q);
            }
        }
        None
    }

    fn try_fixed_leaf(&self, l: usize, taken_nodes: &[usize]) -> Option<CertNode> {
        let lv = &self.obj.levels[l];
        let zero_pieces = || vec![0u64; lv.pieces.len()];

        // 1. Check earlier finite pinned levels `0..l`.
        for j in 0..l {
            if self.pins[j].infinite {
                continue;
            }
            let jlv = &self.obj.levels[j];
            let mut added_j = ExactSum::new();
            let mut added_inf = false;
            if let Some(a) = jlv.added {
                for &m in taken_nodes {
                    let v = self.p.sums[m][a];
                    if v.is_infinite() {
                        added_inf = true;
                        break;
                    }
                    added_j.add(v);
                }
            }
            if added_inf {
                if !jlv.pieces.is_empty() {
                    return Some(CertNode::Bound(LeafBound {
                        scale: 0,
                        pieces: zero_pieces(),
                        peaks: Vec::new(),
                        duals: vec![(Row::PinPiece(j, 0), 1)],
                    }));
                }
                if jlv.peak.is_some()
                    && let Some(&m) = taken_nodes.first()
                {
                    return Some(CertNode::Bound(LeafBound {
                        scale: 0,
                        pieces: zero_pieces(),
                        peaks: Vec::new(),
                        duals: vec![(Row::PinPeak(j, m), 1)],
                    }));
                }
            }
            for (q, &col) in jlv.pieces.iter().enumerate() {
                let mut s = added_j;
                let mut is_inf = false;
                for &m in taken_nodes {
                    let v = self.p.sums[m][col];
                    if v.is_infinite() {
                        is_inf = true;
                        break;
                    }
                    s.add(v);
                }
                if is_inf {
                    return Some(CertNode::Bound(LeafBound {
                        scale: 0,
                        pieces: zero_pieces(),
                        peaks: Vec::new(),
                        duals: vec![(Row::PinPiece(j, q), 1)],
                    }));
                }
                if s.is_finite() && exceeds_all(&s, &self.pins[j]) {
                    return Some(CertNode::Infeasible(Row::PinPiece(j, q)));
                }
            }
            if let Some(pk) = jlv.peak {
                for &m in taken_nodes {
                    let pv = self.p.maxes[m][pk];
                    if pv.is_infinite() {
                        return Some(CertNode::Bound(LeafBound {
                            scale: 0,
                            pieces: zero_pieces(),
                            peaks: Vec::new(),
                            duals: vec![(Row::PinPeak(j, m), 1)],
                        }));
                    }
                    let mut s = added_j;
                    s.add(pv);
                    if s.is_finite() && exceeds_all(&s, &self.pins[j]) {
                        return Some(CertNode::Infeasible(Row::PinPeak(j, m)));
                    }
                }
            }
        }

        // 2. Check current level `l` fixed-node bound (zero duals, `scale = 0`).
        if self.pins[l].infinite {
            if taken_nodes.iter().any(|&m| infinite_at_level(self.p, lv, m)) {
                return Some(CertNode::Bound(LeafBound {
                    scale: 0,
                    pieces: zero_pieces(),
                    peaks: Vec::new(),
                    duals: Vec::new(),
                }));
            }
            return None;
        }

        let mut added_l = ExactSum::new();
        if let Some(a) = lv.added {
            for &m in taken_nodes {
                let v = self.p.sums[m][a];
                if v.is_infinite() {
                    return Some(CertNode::Bound(LeafBound {
                        scale: 0,
                        pieces: zero_pieces(),
                        peaks: Vec::new(),
                        duals: Vec::new(),
                    }));
                }
                added_l.add(v);
            }
        }
        if added_l.is_finite() && at_least_all(&added_l, &self.pins[l]) {
            return Some(CertNode::Bound(LeafBound {
                scale: 0,
                pieces: zero_pieces(),
                peaks: Vec::new(),
                duals: Vec::new(),
            }));
        }
        for (q, &col) in lv.pieces.iter().enumerate() {
            let mut s = added_l;
            let mut is_inf = false;
            for &m in taken_nodes {
                let v = self.p.sums[m][col];
                if v.is_infinite() {
                    is_inf = true;
                    break;
                }
                s.add(v);
            }
            if is_inf || (s.is_finite() && at_least_all(&s, &self.pins[l])) {
                let mut pieces = zero_pieces();
                pieces[q] = 1;
                return Some(CertNode::Bound(LeafBound {
                    scale: 0,
                    pieces,
                    peaks: Vec::new(),
                    duals: Vec::new(),
                }));
            }
        }
        if let Some(pk) = lv.peak {
            for &m in taken_nodes {
                let pv = self.p.maxes[m][pk];
                let mut s = added_l;
                if pv.is_finite() {
                    s.add(pv);
                }
                if pv.is_infinite() || (s.is_finite() && at_least_all(&s, &self.pins[l])) {
                    return Some(CertNode::Bound(LeafBound {
                        scale: 0,
                        pieces: zero_pieces(),
                        peaks: vec![(m, 1)],
                        duals: Vec::new(),
                    }));
                }
            }
        }
        None
    }

    fn build_level_lp(&self, l: usize, fix: &[u8]) -> (MilpProblem, Vec<LpRowKind>, f64) {
        let lv = &self.obj.levels[l];
        let nodes = self.p.node_owner.len();
        let unpayable = self.pins[l].infinite;
        let u_l = if !unpayable && self.pins[l].scale_hint > 0.0 && self.pins[l].scale_hint.is_finite() {
            self.pins[l].scale_hint
        } else {
            1.0
        };
        let width = if unpayable { nodes } else { nodes + 1 };
        let z_col = nodes;
        let mut cost_vec = vec![0.0; width];
        let mut var_lower = vec![0.0; width];
        let mut var_upper = vec![1.0; width];
        for m in 0..nodes {
            match fix[m] {
                UNTAKEN => {
                    var_lower[m] = 0.0;
                    var_upper[m] = 0.0;
                }
                TAKEN => {
                    var_lower[m] = 1.0;
                    var_upper[m] = 1.0;
                }
                _ => {
                    var_lower[m] = 0.0;
                    var_upper[m] = 1.0;
                }
            }
        }
        if unpayable {
            for (m, c_slot) in cost_vec.iter_mut().enumerate().take(nodes) {
                if infinite_at_level(self.p, lv, m) {
                    *c_slot = 1.0;
                }
            }
        } else {
            cost_vec[z_col] = 1.0;
            var_lower[z_col] = 0.0;
            var_upper[z_col] = f64::INFINITY;
            if let Some(a) = lv.added {
                for m in 0..nodes {
                    let v = self.p.sums[m][a];
                    if v.is_finite() {
                        cost_vec[m] = v / u_l;
                    } else if fix[m] == FREE {
                        var_upper[m] = 0.0;
                    }
                }
            }
        }

        let mut row_data = Vec::new();
        let mut row_indices = Vec::new();
        let mut row_indptr = vec![0i32];
        let mut row_lower = Vec::new();
        let mut row_upper = Vec::new();
        let mut row_kinds = Vec::new();

        let mut push_row = |entries: &[(usize, f64)], lo: f64, hi: f64, kind: LpRowKind| {
            for &(col, val) in entries {
                row_indices.push(col as i32);
                row_data.push(val);
            }
            row_indptr.push(row_indices.len() as i32);
            row_lower.push(lo);
            row_upper.push(hi);
            row_kinds.push(kind);
        };

        // Epigraph rows for level `l`.
        if !unpayable {
            let big_inf = 1e6_f64;
            for (q, &col) in lv.pieces.iter().enumerate() {
                let mut entries = Vec::new();
                for m in 0..nodes {
                    if fix[m] == UNTAKEN {
                        continue;
                    }
                    let v = self.p.sums[m][col];
                    let scaled = if v.is_infinite() { big_inf } else { v / u_l };
                    if scaled > 0.0 && scaled.is_finite() {
                        entries.push((m, -scaled));
                    }
                }
                if !entries.is_empty() {
                    entries.push((z_col, 1.0));
                    push_row(&entries, 0.0, f64::INFINITY, LpRowKind::EpigraphPiece(q));
                }
            }
            if let Some(pk) = lv.peak {
                for m in 0..nodes {
                    if fix[m] == UNTAKEN {
                        continue;
                    }
                    let v = self.p.maxes[m][pk];
                    let scaled = if v.is_infinite() { big_inf } else { v / u_l };
                    if scaled > 0.0 && scaled.is_finite() {
                        push_row(
                            &[(m, -scaled), (z_col, 1.0)],
                            0.0,
                            f64::INFINITY,
                            LpRowKind::EpigraphPeak(m),
                        );
                    }
                }
            }
        }

        // AtMostOne(k)
        for (k, members) in self.class_nodes.iter().enumerate() {
            if members.len() < 2 {
                continue;
            }
            let entries: Vec<(usize, f64)> = members.iter().map(|&m| (m, 1.0)).collect();
            push_row(
                &entries,
                f64::NEG_INFINITY,
                1.0,
                LpRowKind::Structural(Row::AtMostOne(k)),
            );
        }
        // Root(r)
        for (r, &cls) in self.p.roots.iter().enumerate() {
            let entries: Vec<(usize, f64)> = self.class_nodes[cls].iter().map(|&m| (m, 1.0)).collect();
            push_row(
                &entries,
                1.0,
                f64::INFINITY,
                LpRowKind::Structural(Row::Root(r)),
            );
        }
        // Closure(a, d)
        for a in 0..nodes {
            if fix[a] == UNTAKEN {
                continue;
            }
            for &d in &self.p.child_classes[self.p.child_indptr[a]..self.p.child_indptr[a + 1]] {
                let mut entries: Vec<(usize, f64)> =
                    Vec::with_capacity(self.class_nodes[d].len() + 1);
                let mut self_in_d = false;
                for &m in &self.class_nodes[d] {
                    if m == a {
                        self_in_d = true;
                    } else {
                        entries.push((m, 1.0));
                    }
                }
                if !self_in_d {
                    entries.push((a, -1.0));
                    push_row(
                        &entries,
                        0.0,
                        f64::INFINITY,
                        LpRowKind::Structural(Row::Closure(a, d)),
                    );
                }
            }
        }
        // Cut(q)
        let num_cuts = self.p.cut_indptr.len().saturating_sub(1);
        for q in 0..num_cuts {
            let slice = &self.p.cut_nodes[self.p.cut_indptr[q]..self.p.cut_indptr[q + 1]];
            if !slice.is_empty() {
                let entries: Vec<(usize, f64)> = slice.iter().map(|&m| (m, 1.0)).collect();
                push_row(
                    &entries,
                    f64::NEG_INFINITY,
                    (slice.len() - 1) as f64,
                    LpRowKind::Structural(Row::Cut(q)),
                );
            }
        }
        // Cycle(i)
        for (i, cyc) in self.cycles.iter().enumerate() {
            if !cyc.is_empty() {
                let entries: Vec<(usize, f64)> = cyc.iter().map(|&m| (m, 1.0)).collect();
                push_row(
                    &entries,
                    f64::NEG_INFINITY,
                    (cyc.len() - 1) as f64,
                    LpRowKind::Structural(Row::Cycle(i)),
                );
            }
        }
        // Pin rows for earlier finite levels `0..l`.
        for j in 0..l {
            if self.pins[j].infinite {
                continue;
            }
            let jlv = &self.obj.levels[j];
            let u_j = if self.pins[j].scale_hint > 0.0 && self.pins[j].scale_hint.is_finite() {
                self.pins[j].scale_hint
            } else {
                1.0
            };
            let rhs_j = self.pins[j].scale_hint / u_j;
            for (q, &col) in jlv.pieces.iter().enumerate() {
                let mut entries = Vec::new();
                for m in 0..nodes {
                    if fix[m] == UNTAKEN {
                        continue;
                    }
                    let mut coeff = self.p.sums[m][col];
                    if let Some(add) = jlv.added {
                        coeff += self.p.sums[m][add];
                    }
                    let scaled = if coeff.is_infinite() {
                        1e6_f64
                    } else {
                        coeff / u_j
                    };
                    if scaled > 0.0 && scaled.is_finite() {
                        entries.push((m, scaled));
                    }
                }
                if !entries.is_empty() {
                    push_row(
                        &entries,
                        f64::NEG_INFINITY,
                        rhs_j,
                        LpRowKind::Pin(Row::PinPiece(j, q), u_j),
                    );
                }
            }
            if let Some(pk) = jlv.peak {
                let mut added_entries = Vec::new();
                if let Some(add) = jlv.added {
                    for m in 0..nodes {
                        if fix[m] == UNTAKEN {
                            continue;
                        }
                        let v = self.p.sums[m][add];
                        let scaled = if v.is_infinite() { 1e6_f64 } else { v / u_j };
                        if scaled > 0.0 && scaled.is_finite() {
                            added_entries.push((m, scaled));
                        }
                    }
                }
                for a in 0..nodes {
                    if fix[a] == UNTAKEN {
                        continue;
                    }
                    let pv = self.p.maxes[a][pk];
                    if pv <= 0.0 {
                        continue;
                    }
                    let pk_scaled = if pv.is_infinite() { 1e6_f64 } else { pv / u_j };
                    let mut entries = added_entries.clone();
                    if let Some((_, c_val)) = entries.iter_mut().find(|(m, _)| *m == a) {
                        *c_val += pk_scaled;
                    } else {
                        entries.push((a, pk_scaled));
                    }
                    push_row(
                        &entries,
                        f64::NEG_INFINITY,
                        rhs_j,
                        LpRowKind::Pin(Row::PinPeak(j, a), u_j),
                    );
                }
            }
        }

        let problem = MilpProblem {
            width,
            cost_vec,
            row_data,
            row_indices,
            row_indptr,
            row_lower,
            row_upper,
            integrality: vec![0u8; width],
            var_lower,
            var_upper,
        };
        (problem, row_kinds, u_l)
    }

    fn quantize_and_polish(
        &self,
        l: usize,
        fix: &[u8],
        row_kinds: &[LpRowKind],
        row_duals: &[f64],
        u_l: f64,
    ) -> Option<LeafBound> {
        let lv = &self.obj.levels[l];
        let unpayable = self.pins[l].infinite;
        let mut piece_w = vec![0.0_f64; lv.pieces.len()];
        let mut peak_w: Vec<(usize, f64)> = Vec::new();
        let mut duals_f64: Vec<(Row, f64)> = Vec::new();

        for (&kind, &rd) in row_kinds.iter().zip(row_duals.iter()) {
            if !rd.is_finite() {
                continue;
            }
            match kind {
                LpRowKind::EpigraphPiece(q) => {
                    let w = rd.max(0.0);
                    if w > 0.0 {
                        piece_w[q] += w;
                    }
                }
                LpRowKind::EpigraphPeak(m) => {
                    let w = rd.max(0.0);
                    if w > 0.0 {
                        peak_w.push((m, w));
                    }
                }
                LpRowKind::Structural(row) => {
                    let raw = match row {
                        Row::Root(_) | Row::Closure(_, _) => rd.max(0.0),
                        Row::AtMostOne(_) | Row::Cut(_) | Row::Cycle(_) => (-rd).max(0.0),
                        Row::PinPiece(_, _) | Row::PinPeak(_, _) => 0.0,
                    };
                    let val = raw * u_l;
                    if val > 0.0 && val.is_finite() {
                        duals_f64.push((row, val));
                    }
                }
                LpRowKind::Pin(row, u_j) => {
                    let raw = (-rd).max(0.0);
                    let val = raw * (u_l / u_j);
                    if val > 0.0 && val.is_finite() {
                        duals_f64.push((row, val));
                    }
                }
            }
        }

        // Normalize weights if tiny simplex overshoot pushed `sum > 1.0`.
        let w_total: f64 =
            piece_w.iter().copied().sum::<f64>() + peak_w.iter().map(|(_, w)| *w).sum::<f64>();
        if !unpayable && w_total > 1.0 {
            let inv = 1.0 / w_total;
            for w in &mut piece_w {
                *w *= inv;
            }
            for (_, w) in &mut peak_w {
                *w *= inv;
            }
        }

        let max_dual = duals_f64.iter().map(|(_, v)| *v).fold(1.0_f64, f64::max);
        let max_allowed = (u64::MAX / 4) as f64;
        if max_dual > max_allowed {
            return None;
        }
        let mut scale = 62usize;
        while scale > 0 {
            let factor = 2.0_f64.powi(scale as i32);
            if max_dual * factor <= max_allowed {
                break;
            }
            scale -= 1;
        }
        let factor = 2.0_f64.powi(scale as i32);
        let cap = 1u64 << scale;

        let mut pieces: Vec<u64> = if unpayable {
            vec![0; lv.pieces.len()]
        } else {
            piece_w
                .iter()
                .map(|&w| ((w * factor).floor() as u64).min(cap))
                .collect()
        };
        let mut peaks: Vec<(usize, u64)> = if unpayable {
            Vec::new()
        } else {
            peak_w
                .iter()
                .filter_map(|&(m, w)| {
                    let q = ((w * factor).floor() as u64).min(cap);
                    (q > 0).then_some((m, q))
                })
                .collect()
        };
        if !unpayable {
            let mut sum_w: u128 = pieces.iter().map(|&v| v as u128).sum::<u128>()
                + peaks.iter().map(|&(_, v)| v as u128).sum::<u128>();
            // Guard against float-to-int edge overshoot.
            while sum_w > cap as u128 {
                if let Some(p_max) = pieces.iter_mut().max()
                    && *p_max > 0
                {
                    let excess = (sum_w - cap as u128).min(*p_max as u128) as u64;
                    *p_max -= excess;
                    sum_w -= excess as u128;
                } else if let Some((_, pk_max)) = peaks.iter_mut().max_by_key(|x| x.1)
                    && *pk_max > 0
                {
                    let excess = (sum_w - cap as u128).min(*pk_max as u128) as u64;
                    *pk_max -= excess;
                    sum_w -= excess as u128;
                } else {
                    break;
                }
            }
            // If simplex weights summed to ~1.0, donate the tiny floor remainder to the largest weight.
            if w_total >= 1.0 - 1e-6 && sum_w < cap as u128 {
                let rem = (cap as u128 - sum_w) as u64;
                let max_piece = pieces
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &v)| v)
                    .map(|(i, &v)| (i, v));
                let max_peak = peaks
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &(_, v))| v)
                    .map(|(i, &(_, v))| (i, v));
                match (max_piece, max_peak) {
                    (Some((pi, pv)), Some((ki, kv))) => {
                        if pv >= kv {
                            pieces[pi] = pieces[pi].saturating_add(rem);
                        } else {
                            peaks[ki].1 = peaks[ki].1.saturating_add(rem);
                        }
                    }
                    (Some((pi, _)), None) => {
                        pieces[pi] = pieces[pi].saturating_add(rem);
                    }
                    (None, Some((ki, _))) => {
                        peaks[ki].1 = peaks[ki].1.saturating_add(rem);
                    }
                    (None, None) => {}
                }
            }
        }

        let mut duals: Vec<(Row, u64)> = duals_f64
            .iter()
            .filter_map(|&(r, v)| {
                let q = (v * factor).round() as u64;
                (q > 0).then_some((r, q))
            })
            .collect();

        let mut leaf = LeafBound {
            scale,
            pieces,
            peaks,
            duals: duals.clone(),
        };
        let (red, _lb, holds) =
            eval_leaf_bound(self.p, self.obj, self.c, &self.cycles, &self.pins, l, fix, &leaf)?;
        if holds {
            return Some(leaf);
        }

        // Exact dual polishing: if every active node of `Root(r)` has strictly positive reduced
        // cost `red[m] > 0`, raising `Root(r)`'s dual by `ceil(min red[m])` recovers fractional
        // quantization deficits (`red[best] in (0, 1)`) cleanly in exact arithmetic, since a
        // `+1` bump adds `+1` to `rhs` and at most `-1 + red[best]` on the single optimal node.
        let mut bumped = false;
        for (r, &r_cls) in self.p.roots.iter().enumerate() {
            let mut min_pos: Option<f64> = None;
            let mut all_pos = true;
            for &m in &self.class_nodes[r_cls] {
                if fix[m] == UNTAKEN {
                    continue;
                }
                if red[m].infinite {
                    continue;
                }
                let val = red[m].sum.finish();
                if !val.is_finite() || val <= 0.0 {
                    all_pos = false;
                    break;
                }
                min_pos = Some(min_pos.map_or(val, |cur| cur.min(val)));
            }
            if all_pos
                && let Some(slack) = min_pos
            {
                let delta = slack.ceil() as u64;
                if delta > 0 {
                    if let Some((_, existing)) = duals.iter_mut().find(|(row, _)| *row == Row::Root(r)) {
                        *existing = existing.saturating_add(delta);
                    } else {
                        duals.push((Row::Root(r), delta));
                    }
                    bumped = true;
                }
            }
        }
        if bumped {
            leaf.duals = duals;
            if let Some((_, _, true)) =
                eval_leaf_bound(self.p, self.obj, self.c, &self.cycles, &self.pins, l, fix, &leaf)
            {
                return Some(leaf);
            }
        }
        None
    }

    /// Separates a violated directed cycle `sum_{m in C} x_m > |C| - 1` from an LP primal solution.
    fn separate_lp_cycle(&self, col_values: &[f64]) -> Option<Vec<usize>> {
        let nodes = self.p.node_owner.len();
        if col_values.len() < nodes {
            return None;
        }
        // For each class, record the highest-value active node with `x_m > 0.25`.
        let mut best_in_class: Vec<Option<(usize, f64)>> = vec![None; self.p.num_classes];
        for (m, &val) in col_values.iter().take(nodes).enumerate() {
            if val > 0.25 {
                let cls = self.p.node_owner[m];
                if best_in_class[cls].is_none_or(|(_, prev)| val > prev) {
                    best_in_class[cls] = Some((m, val));
                }
            }
        }
        // Check self-loops first (`x_m > 1e-4` violates `x_m <= 0`).
        for (m, &val) in col_values.iter().take(nodes).enumerate() {
            if val > 1e-4 && reads_class(self.p, m, self.p.node_owner[m]) {
                return Some(vec![m]);
            }
        }
        // DFS over active class representatives to find any violated directed cycle.
        let mut color = vec![0u8; self.p.num_classes]; // 0 = white, 1 = gray, 2 = black
        let mut stack_cls = Vec::new();
        let mut stack_node = Vec::new();
        for start_cls in 0..self.p.num_classes {
            if color[start_cls] != 0 || best_in_class[start_cls].is_none() {
                continue;
            }
            let mut dfs: Vec<(usize, usize)> = vec![(start_cls, 0)];
            while let Some((cls, child_idx)) = dfs.last_mut() {
                let c_cur = *cls;
                let Some((nid, _)) = best_in_class[c_cur] else {
                    dfs.pop();
                    continue;
                };
                if *child_idx == 0 {
                    color[c_cur] = 1;
                    stack_cls.push(c_cur);
                    stack_node.push(nid);
                }
                let kids = &self.p.child_classes[self.p.child_indptr[nid]..self.p.child_indptr[nid + 1]];
                if *child_idx < kids.len() {
                    let next_cls = kids[*child_idx];
                    *child_idx += 1;
                    if best_in_class[next_cls].is_none() {
                        continue;
                    }
                    if color[next_cls] == 1 {
                        if let Some(pos) = stack_cls.iter().position(|&c| c == next_cls) {
                            let cyc: Vec<usize> = stack_node[pos..].to_vec();
                            let sum_x: f64 = cyc.iter().map(|&m| col_values[m]).sum();
                            if sum_x > (cyc.len() - 1) as f64 + 1e-4 {
                                return Some(cyc);
                            }
                        }
                    } else if color[next_cls] == 0 {
                        dfs.push((next_cls, 0));
                    }
                } else {
                    color[c_cur] = 2;
                    stack_cls.pop();
                    stack_node.pop();
                    dfs.pop();
                }
            }
        }
        None
    }

    fn try_lp_leaf(&mut self, l: usize, fix: &[u8]) -> LpOutcome {
        let Some(oracle) = self.oracle else {
            return LpOutcome::Fallback;
        };
        let nodes = self.p.node_owner.len();
        let max_cycle_rounds = self.p.num_classes.saturating_mul(2).max(8);
        for _round in 0..max_cycle_rounds {
            let (lp, row_kinds, u_l) = self.build_level_lp(l, fix);
            let Ok(Some(prop)) = oracle.solve_lp(&lp, &[]) else {
                return LpOutcome::Fallback;
            };
            if prop.col_values.len() != lp.width
                || prop.row_duals.len() != row_kinds.len()
                || !prop.col_values.iter().all(|v| v.is_finite())
                || !prop.row_duals.iter().all(|v| v.is_finite())
            {
                return LpOutcome::Fallback;
            }
            if let Some(leaf) =
                self.quantize_and_polish(l, fix, &row_kinds, &prop.row_duals, u_l)
            {
                return LpOutcome::Closed(leaf);
            }
            if let Some(cyc) = self.separate_lp_cycle(&prop.col_values) {
                let prev_len = self.cycles.len();
                let _ = self.register_cycle(cyc);
                if self.cycles.len() > prev_len {
                    continue;
                }
            }
            // Pick the most fractional free variable to branch on.
            let mut best_var = None;
            let mut best_dist = f64::INFINITY;
            for m in 0..nodes {
                if fix[m] != FREE {
                    continue;
                }
                let x = prop.col_values[m];
                if x > 1e-4 && x < 1.0 - 1e-4 {
                    let dist = (x - 0.5).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_var = Some(m);
                    }
                }
            }
            if let Some(m) = best_var {
                return LpOutcome::BranchOn(m);
            }
            return LpOutcome::Fallback;
        }
        LpOutcome::Fallback
    }

    /// Evaluates the root-reachable feasible DAG induced by `chosen_by_class` in exact arithmetic
    /// and returns `true` iff it is lexicographically strictly cheaper than `self.c` across levels
    /// `0..=l`. Prevents false `Suboptimal` when an earlier added-only pin (`pieces = []`,
    /// `peak = None`) has no `Row::PinPiece` / `Row::PinPeak` witness in the proof language.
    fn witness_is_strictly_cheaper(&self, l: usize, chosen_by_class: &[usize]) -> bool {
        let mut seen = vec![false; self.p.num_classes];
        let mut work = Vec::with_capacity(self.p.roots.len());
        let mut witness_nodes = Vec::new();
        for &r_cls in &self.p.roots {
            if !seen[r_cls] {
                seen[r_cls] = true;
                work.push(r_cls);
            }
        }
        while let Some(cls) = work.pop() {
            let nid = chosen_by_class[cls];
            if nid == UNCHOSEN {
                return false;
            }
            if !self.p.sums[nid].iter().all(|&v| v >= 0.0)
                || !self.p.maxes[nid].iter().all(|&v| v >= 0.0)
            {
                return false;
            }
            witness_nodes.push(nid);
            let start = self.p.child_indptr[nid];
            let end = self.p.child_indptr[nid + 1];
            for &ch in &self.p.child_classes[start..end] {
                if !seen[ch] {
                    seen[ch] = true;
                    work.push(ch);
                }
            }
        }

        for j in 0..=l {
            let lv = &self.obj.levels[j];
            let mut added = ExactSum::new();
            if let Some(a) = lv.added {
                for &m in &witness_nodes {
                    added.add(self.p.sums[m][a]);
                }
            }
            let mut w_inf = !added.is_finite();
            let mut w_top = added;
            if let Some(pk) = lv.peak {
                let mut best_pk = 0.0_f64;
                for &m in &witness_nodes {
                    let v = self.p.maxes[m][pk];
                    if v > best_pk {
                        best_pk = v;
                    }
                }
                w_top.add(best_pk);
                if !w_top.is_finite() {
                    w_inf = true;
                }
            }
            for &col in &lv.pieces {
                let mut s = added;
                for &m in &witness_nodes {
                    s.add(self.p.sums[m][col]);
                }
                if !s.is_finite() {
                    w_inf = true;
                    break;
                }
                if !w_inf && s.at_least(&w_top) {
                    w_top = s;
                }
            }
            let pin = &self.pins[j];
            if pin.infinite {
                if !w_inf {
                    return true;
                }
                continue;
            }
            if w_inf {
                return false;
            }
            if exceeds_all(&w_top, pin) {
                return false;
            }
            if !at_least_all(&w_top, pin) {
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_subtree(
        &mut self,
        l: usize,
        fix: &mut [u8],
        chosen_by_class: &mut [usize],
        taken_nodes: &mut Vec<usize>,
        needed: &mut Vec<(usize, Option<usize>)>,
        in_needed: &mut [bool],
        out: &mut Vec<CertNode>,
    ) -> SubtreeStatus {
        let mut stack = vec![DfsFrame::Enter];
        let mut abort_status = None;

        while let Some(frame) = stack.pop() {
            match frame {
                DfsFrame::Enter => {
                    if self.nodes_emitted >= self.node_budget {
                        abort_status = Some(SubtreeStatus::Incomplete);
                        break;
                    }
                    // 1. Fixed-node pin excess or fixed-node lower bound.
                    if let Some(leaf) = self.try_fixed_leaf(l, taken_nodes) {
                        out.push(leaf);
                        self.nodes_emitted += 1;
                        continue;
                    }
                    // 2. Check whether any undecided needed class is already shut (`Root` / `Closure`).
                    let mut pick_cls = UNCHOSEN;
                    let mut pick_free = usize::MAX;
                    let mut shut_row = None;
                    for &(cls, parent) in needed.iter() {
                        if chosen_by_class[cls] != UNCHOSEN {
                            continue;
                        }
                        let free_cnt = self.class_nodes[cls]
                            .iter()
                            .filter(|&&m| fix[m] == FREE)
                            .count();
                        if free_cnt == 0 {
                            shut_row = Some(match parent {
                                Some(p_nid) => Row::Closure(p_nid, cls),
                                None => Row::Root(self.root_index[cls].expect("root class indexed")),
                            });
                            break;
                        }
                        if free_cnt < pick_free {
                            pick_free = free_cnt;
                            pick_cls = cls;
                        }
                    }
                    if let Some(row) = shut_row {
                        out.push(CertNode::Infeasible(row));
                        self.nodes_emitted += 1;
                        continue;
                    }
                    // 3. Optional LP dual leaf / fractional split.
                    let branch_node = match self.try_lp_leaf(l, fix) {
                        LpOutcome::Closed(bound) => {
                            out.push(CertNode::Bound(bound));
                            self.nodes_emitted += 1;
                            continue;
                        }
                        LpOutcome::BranchOn(m) => m,
                        LpOutcome::Fallback => {
                            if pick_cls == UNCHOSEN {
                                abort_status = Some(
                                    if self.witness_is_strictly_cheaper(l, chosen_by_class) {
                                        SubtreeStatus::Suboptimal
                                    } else {
                                        SubtreeStatus::Incomplete
                                    },
                                );
                                break;
                            }
                            self.class_nodes[pick_cls]
                                .iter()
                                .copied()
                                .find(|&m| fix[m] == FREE)
                                .expect("non-empty free set checked above")
                        }
                    };

                    out.push(CertNode::Split(branch_node));
                    self.nodes_emitted += 1;
                    // Untaken branch (`x_m = 0`) runs first; `TakeBranch` resumes on close.
                    fix[branch_node] = UNTAKEN;
                    stack.push(DfsFrame::TakeBranch { branch_node });
                    stack.push(DfsFrame::Enter);
                }
                DfsFrame::TakeBranch { branch_node } => {
                    fix[branch_node] = TAKEN;
                    if self.nodes_emitted >= self.node_budget {
                        fix[branch_node] = FREE;
                        abort_status = Some(SubtreeStatus::Incomplete);
                        break;
                    }
                    let owner = self.p.node_owner[branch_node];
                    if chosen_by_class[owner] != UNCHOSEN {
                        out.push(CertNode::Infeasible(Row::AtMostOne(owner)));
                        self.nodes_emitted += 1;
                        fix[branch_node] = FREE;
                        continue;
                    }
                    if let Some(q) = self.find_broken_cut(fix, branch_node) {
                        out.push(CertNode::Infeasible(Row::Cut(q)));
                        self.nodes_emitted += 1;
                        fix[branch_node] = FREE;
                        continue;
                    }
                    if let Some(cyc) = self.find_closed_cycle(chosen_by_class, branch_node) {
                        let cid = self.register_cycle(cyc);
                        out.push(CertNode::Infeasible(Row::Cycle(cid)));
                        self.nodes_emitted += 1;
                        fix[branch_node] = FREE;
                        continue;
                    }

                    chosen_by_class[owner] = branch_node;
                    taken_nodes.push(branch_node);
                    let prev_needed_len = needed.len();
                    let child_start = self.p.child_indptr[branch_node];
                    let child_end = self.p.child_indptr[branch_node + 1];
                    for &ch in &self.p.child_classes[child_start..child_end] {
                        if !in_needed[ch] {
                            in_needed[ch] = true;
                            needed.push((ch, Some(branch_node)));
                        }
                    }
                    stack.push(DfsFrame::UndoTaken {
                        branch_node,
                        owner,
                        prev_needed_len,
                    });
                    stack.push(DfsFrame::Enter);
                }
                DfsFrame::UndoTaken {
                    branch_node,
                    owner,
                    prev_needed_len,
                } => {
                    while needed.len() > prev_needed_len {
                        let (ch, _) = needed.pop().unwrap();
                        in_needed[ch] = false;
                    }
                    taken_nodes.pop();
                    chosen_by_class[owner] = UNCHOSEN;
                    fix[branch_node] = FREE;
                }
            }
        }

        if let Some(status) = abort_status {
            while let Some(frame) = stack.pop() {
                match frame {
                    DfsFrame::Enter => {}
                    DfsFrame::TakeBranch { branch_node } => {
                        fix[branch_node] = FREE;
                    }
                    DfsFrame::UndoTaken {
                        branch_node,
                        owner,
                        prev_needed_len,
                    } => {
                        while needed.len() > prev_needed_len {
                            let (ch, _) = needed.pop().unwrap();
                            in_needed[ch] = false;
                        }
                        taken_nodes.pop();
                        chosen_by_class[owner] = UNCHOSEN;
                        fix[branch_node] = FREE;
                    }
                }
            }
            return status;
        }
        SubtreeStatus::Closed
    }

    fn build_outcome(mut self) -> CertOutcome {
        let mut levels = Vec::with_capacity(self.obj.levels.len());
        let num_nodes = self.p.node_owner.len();
        let mut fix = vec![FREE; num_nodes];
        let mut chosen_by_class = vec![UNCHOSEN; self.p.num_classes];
        let mut taken_nodes = Vec::new();
        let mut needed = Vec::with_capacity(self.p.num_classes);
        let mut in_needed = vec![false; self.p.num_classes];

        for l in 0..self.obj.levels.len() {
            if self.pins[l].zero {
                levels.push(vec![CertNode::Bound(LeafBound {
                    scale: 0,
                    pieces: vec![0; self.obj.levels[l].pieces.len()],
                    peaks: Vec::new(),
                    duals: Vec::new(),
                })]);
                continue;
            }
            needed.clear();
            in_needed.fill(false);
            for &r_cls in &self.p.roots {
                if !in_needed[r_cls] {
                    in_needed[r_cls] = true;
                    needed.push((r_cls, None));
                }
            }
            let mut tree = Vec::new();
            match self.emit_subtree(
                l,
                &mut fix,
                &mut chosen_by_class,
                &mut taken_nodes,
                &mut needed,
                &mut in_needed,
                &mut tree,
            ) {
                SubtreeStatus::Closed => levels.push(tree),
                SubtreeStatus::Suboptimal => return CertOutcome::Suboptimal,
                SubtreeStatus::Incomplete => return CertOutcome::Incomplete,
            }
        }

        let mut cycle_indptr = Vec::with_capacity(self.cycles.len() + 1);
        let mut cycle_nodes = Vec::new();
        cycle_indptr.push(0);
        for cyc in &self.cycles {
            cycle_nodes.extend_from_slice(cyc);
            cycle_indptr.push(cycle_nodes.len());
        }
        let cert = BranchCert {
            levels,
            cycle_indptr,
            cycle_nodes,
        };
        if check_optimal(self.p, self.obj, self.c, &cert).is_ok() {
            CertOutcome::Certified(cert)
        } else {
            CertOutcome::Invalid
        }
    }
}

fn objective_indices_valid(p: &ChoiceProblem, obj: &Objective) -> bool {
    obj.levels.iter().all(|lv| {
        lv.pieces.iter().all(|&k| k < p.sum_width)
            && lv.peak.is_none_or(|k| k < p.max_width)
            && lv.added.is_none_or(|k| k < p.sum_width)
    })
}

/// Emits and Lean-verifies (`validate::optimal::check_optimal`) a [`BranchCert`] proving that no
/// rooted feasible choice of `(p, obj)` prices strictly below `c`, preserving the distinction
/// between a proven suboptimal incumbent and an incomplete search hitting `node_budget`.
pub fn certify_optimal_choice_outcome(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    oracle: Option<&dyn MilpOracle>,
    node_budget: usize,
) -> CertOutcome {
    if check_choice(p, c).is_err() || !objective_indices_valid(p, obj) {
        return CertOutcome::Invalid;
    }
    CertBuilder::new(p, obj, c, oracle, node_budget).build_outcome()
}

/// Convenience wrapper returning `Some(cert)` on [`CertOutcome::Certified`], else `None`.
pub fn certify_optimal_choice(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    oracle: Option<&dyn MilpOracle>,
    node_budget: usize,
) -> Option<BranchCert> {
    match certify_optimal_choice_outcome(p, obj, c, oracle, node_budget) {
        CertOutcome::Certified(cert) => Some(cert),
        CertOutcome::Suboptimal | CertOutcome::Incomplete | CertOutcome::Invalid => None,
    }
}

/// Convenience entry point certifying a chosen DAG directly on an [`ExtractGraph`] under its
/// exact stored multi-level node costs (`ExtractGraph::price_chosen`), verified by Lean-proved
/// `validate::choice::check_choice` and `validate::optimal::check_optimal`.
pub fn certify_extract_graph_choice(
    graph: &ExtractGraph,
    root: usize,
    cuts: &[Vec<usize>],
    chosen_by_class: &BTreeMap<usize, usize>,
    oracle: Option<&dyn MilpOracle>,
    node_budget: usize,
) -> Option<BranchCert> {
    let (_, choice) = prune_and_rank_acyclic(graph, root, chosen_by_class)?;
    let (problem, objective) = graph.build_exact_choice_objective(root, cuts);
    certify_optimal_choice(&problem, &objective, &choice, oracle, node_budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{ExactExtraction, Level, MultiLevelCost, extract_exact_dag};
    use crate::milp::{LpDualProposal, MilpError, MilpOptionValue, MilpProposal, MilpSolverIdentity};

    #[test]
    fn pure_bnb_emits_lean_checked_cert_for_exact_winner_of_rounded_tie() {
        let mut g = ExtractGraph::new(1, 2);
        let a = g
            .add_node(
                0,
                "a",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.1], 0.0, 0.2),
                        Level::new(vec![1.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let b = g
            .add_node(
                0,
                "b",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.30000000000000004], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();

        let ExactExtraction::Solved(res) = extract_exact_dag(&g, 0, 1024).unwrap() else {
            panic!("expected exact B&B solve");
        };
        assert_eq!(res.chosen_by_class[&0], a);
        let cert = certify_extract_graph_choice(&g, 0, &[], &res.chosen_by_class, None, 1024)
            .expect("Lean check_optimal must accept exact winner cert");
        assert_eq!(cert.levels.len(), 2);

        // The rounded tie's loser `b` cannot be certified optimal.
        let wrong = BTreeMap::from([(0, b)]);
        assert!(certify_extract_graph_choice(&g, 0, &[], &wrong, None, 1024).is_none());
    }

    #[test]
    fn pure_bnb_emits_lean_checked_cert_with_cycles_self_loop_cuts_and_inf_levels() {
        let mut g = ExtractGraph::new(3, 2);
        let f_ab = g
            .add_node(
                0,
                "f",
                vec![1, 2],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.1], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let g_a = g
            .add_node(
                0,
                "g",
                vec![1],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.7], 0.0, 0.0),
                        Level::new(vec![1.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let self_loop = g
            .add_node(
                0,
                "self",
                vec![0],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.0], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let leaf_a = g
            .add_node(
                1,
                "a",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.2], 0.0, 0.0),
                        Level::new(vec![0.5], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let b_a = g
            .add_node(
                2,
                "b",
                vec![1],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.3], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let cyc_root = g
            .add_node(
                2,
                "c",
                vec![0],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.0], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let _ = (self_loop, cyc_root);

        // With cut `{f_ab, b_a}`, the sole acyclic feasible DAG is `g(a)`.
        let opt = BTreeMap::from([(0, g_a), (1, leaf_a)]);
        let cert = certify_extract_graph_choice(&g, 0, &[vec![f_ab, b_a]], &opt, None, 1024)
            .expect("certify cyclic + cut graph");
        assert!(!cert.cycle_nodes.is_empty());

        // Infinite first level (`+inf` unpayable) with finite tiebreak second level.
        let mut g_inf = ExtractGraph::new(1, 2);
        let inf_expensive = g_inf
            .add_node(
                0,
                "inf_hi",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.0], 0.0, f64::INFINITY),
                        Level::new(vec![5.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let inf_cheap = g_inf
            .add_node(
                0,
                "inf_lo",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.0], 0.0, f64::INFINITY),
                        Level::new(vec![2.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let _ = inf_expensive;
        let opt_inf = BTreeMap::from([(0, inf_cheap)]);
        certify_extract_graph_choice(&g_inf, 0, &[], &opt_inf, None, 1024)
            .expect("certify unpayable level + tiebreak");

        // Earlier finite level `+inf` on alternative node must close via PinPiece dual bound.
        let mut g_pin = ExtractGraph::new(1, 2);
        let fin = g_pin
            .add_node(
                0,
                "fin",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![1.0], 0.0, 0.0),
                        Level::new(vec![10.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let _inf_alt = g_pin
            .add_node(
                0,
                "inf_alt",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![f64::INFINITY], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        certify_extract_graph_choice(&g_pin, 0, &[], &BTreeMap::from([(0, fin)]), None, 1024)
            .expect("certify earlier finite level rejecting +inf alternative");
    }

    /// Mock LP oracle returning exact analytic duals for a 100-node 1-class graph so a single
    /// 1-leaf `BranchCert` certifies optimality with zero branching.
    struct SingleRootAnalyticLp;

    impl MilpOracle for SingleRootAnalyticLp {
        fn identity(
            &self,
            options: &[(String, MilpOptionValue)],
        ) -> Result<MilpSolverIdentity, MilpError> {
            Ok(MilpSolverIdentity {
                solver_name: "analytic-lp-test",
                major: 1,
                minor: 0,
                patch: 0,
                options: options.to_vec(),
                defaults: vec![],
                feasible_slack: 1e-6,
                checker_version: 1,
            })
        }

        fn solve(
            &self,
            _problem: &MilpProblem,
            _options: &[(String, MilpOptionValue)],
        ) -> Result<MilpProposal, MilpError> {
            Err(MilpError::SolverFailure("unused".into()))
        }

        fn solve_lp(
            &self,
            problem: &MilpProblem,
            _options: &[(String, MilpOptionValue)],
        ) -> Result<Option<LpDualProposal>, MilpError> {
            // Row 0 is epigraph piece `z - sum (c_m/u) x_m >= 0` (dual = 1.0),
            // Row 1 is AtMostOne `sum x_m <= 1` (dual = 0.0),
            // Row 2 is Root `sum x_m >= 1` (dual = 1.0 in scaled units).
            let mut row_duals = vec![0.0; problem.row_lower.len()];
            row_duals[0] = 1.0;
            row_duals[2] = 1.0;
            let mut col_values = vec![0.0; problem.width];
            col_values[0] = 1.0;
            col_values[problem.width - 1] = 1.0;
            Ok(Some(LpDualProposal {
                objective: 1.0,
                col_values,
                row_duals,
            }))
        }
    }

    #[test]
    fn lp_dual_oracle_certifies_large_graph_in_one_leaf() {
        let mut g = ExtractGraph::new(1, 1);
        let best = g
            .add_node(
                0,
                "best",
                vec![],
                MultiLevelCost {
                    levels: vec![Level::new(vec![1e-6], 0.0, 0.0)],
                },
            )
            .unwrap();
        for i in 1..120 {
            g.add_node(
                0,
                format!("alt_{i}"),
                vec![],
                MultiLevelCost {
                    levels: vec![Level::new(vec![(1.0 + i as f64 * 0.01) * 1e-6], 0.0, 0.0)],
                },
            )
            .unwrap();
        }
        let cert = certify_extract_graph_choice(
            &g,
            0,
            &[],
            &BTreeMap::from([(0, best)]),
            Some(&SingleRootAnalyticLp),
            16,
        )
        .expect("1-leaf LP dual cert must pass Lean check_optimal");
        assert_eq!(cert.levels[0].len(), 1);
        assert!(matches!(cert.levels[0][0], CertNode::Bound(_)));
    }

    struct ShortPrimalLpOracle;

    impl MilpOracle for ShortPrimalLpOracle {
        fn identity(
            &self,
            options: &[(String, MilpOptionValue)],
        ) -> Result<MilpSolverIdentity, MilpError> {
            SingleRootAnalyticLp.identity(options)
        }

        fn solve(
            &self,
            _problem: &MilpProblem,
            _options: &[(String, MilpOptionValue)],
        ) -> Result<MilpProposal, MilpError> {
            Err(MilpError::SolverFailure("unused".into()))
        }

        fn solve_lp(
            &self,
            problem: &MilpProblem,
            _options: &[(String, MilpOptionValue)],
        ) -> Result<Option<LpDualProposal>, MilpError> {
            // Return zero duals (so polishing fails) and a truncated primal vector shorter than
            // `nodes` — the cert producer must fall back cleanly instead of panicking on index.
            Ok(Some(LpDualProposal {
                objective: 0.0,
                col_values: vec![0.5; problem.width.saturating_sub(2).min(1)],
                row_duals: vec![0.0; problem.row_lower.len()],
            }))
        }
    }

    #[test]
    fn certify_optimal_choice_rejects_malformed_objective_and_short_lp_without_panicking() {
        let mut g = ExtractGraph::new(1, 1);
        let best = g
            .add_node(
                0,
                "best",
                vec![],
                MultiLevelCost {
                    levels: vec![Level::new(vec![1.0], 0.0, 0.0)],
                },
            )
            .unwrap();
        let _alt = g
            .add_node(
                0,
                "alt",
                vec![],
                MultiLevelCost {
                    levels: vec![Level::new(vec![2.0], 0.0, 0.0)],
                },
            )
            .unwrap();
        let (_, choice) = prune_and_rank_acyclic(&g, 0, &BTreeMap::from([(0, best)])).unwrap();
        let (problem, objective) = g.build_exact_choice_objective(0, &[]);

        // Out-of-range piece, peak, and added columns must return None rather than panicking.
        let mut bad_piece = objective.clone();
        bad_piece.levels[0].pieces.push(problem.sum_width);
        assert!(certify_optimal_choice(&problem, &bad_piece, &choice, None, 64).is_none());

        let mut bad_peak = objective.clone();
        bad_peak.levels[0].peak = Some(problem.max_width);
        assert!(certify_optimal_choice(&problem, &bad_peak, &choice, None, 64).is_none());

        let mut bad_added = objective.clone();
        bad_added.levels[0].added = Some(problem.sum_width + 3);
        assert!(certify_optimal_choice(&problem, &bad_added, &choice, None, 64).is_none());

        // Short LP primal reply must fall back cleanly to pure B&B and still emit a verified cert.
        let cert = certify_optimal_choice(
            &problem,
            &objective,
            &choice,
            Some(&ShortPrimalLpOracle),
            64,
        )
        .expect("short LP reply must fall back cleanly without panicking");
        assert!(check_optimal(&problem, &objective, &choice, &cert).is_ok());

        // Outcome API distinguishes incomplete proof (`Incomplete`), proven `Suboptimal`,
        // `Invalid`, and `Certified`.
        assert_eq!(
            certify_optimal_choice_outcome(&problem, &bad_piece, &choice, None, 64),
            CertOutcome::Invalid
        );
        assert_eq!(
            certify_optimal_choice_outcome(&problem, &objective, &choice, None, 1),
            CertOutcome::Incomplete
        );
        let (_, worse_choice) =
            prune_and_rank_acyclic(&g, 0, &BTreeMap::from([(0, _alt)])).unwrap();
        assert_eq!(
            certify_optimal_choice_outcome(&problem, &objective, &worse_choice, None, 64),
            CertOutcome::Suboptimal
        );
        assert!(matches!(
            certify_optimal_choice_outcome(&problem, &objective, &choice, None, 64),
            CertOutcome::Certified(_)
        ));
    }

    #[test]
    fn added_only_lex_pin_and_direct_taken_leaf_budget_and_deep_chain_dfs() {
        // 1. Earlier added-only pin (`pieces = []`, `peak = None`): `A = (1, 2)` is lex-optimal
        //    against `B = (2, 1)`. Since the proof row language has no `PinAdded` row, level 1
        //    cannot close `B`, and exact lex comparison must return `Incomplete` (not `Suboptimal`),
        //    while truly suboptimal `B` still returns `Suboptimal`.
        let p_lex = ChoiceProblem {
            num_classes: 1,
            node_owner: vec![0, 0],
            child_indptr: vec![0, 0, 0],
            child_classes: vec![],
            roots: vec![0],
            cut_indptr: vec![0],
            cut_nodes: vec![],
            sum_width: 2,
            sums: vec![vec![1.0, 2.0], vec![2.0, 1.0]],
            max_width: 0,
            maxes: vec![vec![], vec![]],
        };
        let obj_lex = Objective {
            levels: vec![
                LevelSpec {
                    pieces: vec![],
                    peak: None,
                    added: Some(0),
                },
                LevelSpec {
                    pieces: vec![],
                    peak: None,
                    added: Some(1),
                },
            ],
        };
        let choice_a = Choice {
            chosen: vec![Some(0)],
            rank: vec![0],
        };
        let choice_b = Choice {
            chosen: vec![Some(1)],
            rank: vec![0],
        };
        assert_eq!(
            certify_optimal_choice_outcome(&p_lex, &obj_lex, &choice_a, None, 64),
            CertOutcome::Incomplete
        );
        assert_eq!(
            certify_optimal_choice_outcome(&p_lex, &obj_lex, &choice_b, None, 64),
            CertOutcome::Suboptimal
        );

        // 2. Direct taken leaves (`Cut`) are charged against `node_budget`: the exact cert needs
        //    7 nodes (`Split(n0), Split(n1), Root, Bound, Split(n2), Closure, Cut`), so budgets
        //    `0..7` must return `Incomplete` and budget `7` must emit the verified 7-node cert.
        let p_cut = ChoiceProblem {
            num_classes: 2,
            node_owner: vec![0, 0, 1],
            child_indptr: vec![0, 1, 1, 1],
            child_classes: vec![1],
            roots: vec![0],
            cut_indptr: vec![0, 2],
            cut_nodes: vec![0, 2],
            sum_width: 1,
            sums: vec![vec![1.0], vec![2.0], vec![0.0]],
            max_width: 0,
            maxes: vec![vec![], vec![], vec![]],
        };
        let obj_cut = Objective {
            levels: vec![LevelSpec {
                pieces: vec![0],
                peak: None,
                added: None,
            }],
        };
        let choice_cut = Choice {
            chosen: vec![Some(1), None],
            rank: vec![0, 0],
        };
        for budget in 0..7 {
            assert_eq!(
                certify_optimal_choice_outcome(&p_cut, &obj_cut, &choice_cut, None, budget),
                CertOutcome::Incomplete,
                "budget={budget} must stop before exceeding node_budget on direct Cut leaf"
            );
        }
        let cert_cut = match certify_optimal_choice_outcome(&p_cut, &obj_cut, &choice_cut, None, 7) {
            CertOutcome::Certified(c) => c,
            other => panic!("budget=7 must certify exact 7-node tree, got {other:?}"),
        };
        assert_eq!(cert_cut.levels[0].len(), 7);
        assert!(check_optimal(&p_cut, &obj_cut, &choice_cut, &cert_cut).is_ok());

        // 3. Deep 800-class chain certifies iteratively via heap DFS without stack recursion.
        let depth = 800usize;
        let mut g_deep = ExtractGraph::new(depth, 1);
        for cls in 0..depth - 1 {
            g_deep
                .add_node(
                    cls,
                    format!("link_{cls}"),
                    vec![cls + 1],
                    MultiLevelCost {
                        levels: vec![Level::new(vec![0.0], 0.0, 0.0)],
                    },
                )
                .unwrap();
        }
        let leaf_best = g_deep
            .add_node(
                depth - 1,
                "leaf_best",
                vec![],
                MultiLevelCost {
                    levels: vec![Level::new(vec![1.0], 0.0, 0.0)],
                },
            )
            .unwrap();
        let _leaf_alt = g_deep
            .add_node(
                depth - 1,
                "leaf_alt",
                vec![],
                MultiLevelCost {
                    levels: vec![Level::new(vec![2.0], 0.0, 0.0)],
                },
            )
            .unwrap();
        let mut chosen_map = BTreeMap::new();
        for cls in 0..depth - 1 {
            chosen_map.insert(cls, cls);
        }
        chosen_map.insert(depth - 1, leaf_best);
        let cert_deep = certify_extract_graph_choice(&g_deep, 0, &[], &chosen_map, None, 4096)
            .expect("800-class deep chain must certify iteratively");
        assert!(cert_deep.levels[0].len() > depth * 2);
    }
}
