//! Optimality of an extraction choice, checked against the untrusted solver's certificate. The
//! caller states the problem (`ChoiceProblem`) and how a choice's price is minimized, level by
//! level (`Objective`: each level the largest of some summed values and a peak, plus an added sum);
//! the solver answers with a choice `check_choice` accepts and a `BranchCert`: per level, a tree of
//! node fixings whose every leaf shows, for every rooted feasible choice agreeing with its fixings
//! (and no dearer than the choice at the earlier levels), that the level costs at least the choice's
//! level: a row of the problem the fixings break, or a Lagrangian lower bound — weights on the
//! level's pieces and duals on the problem's rows, scaled integers — recomputed here in exact
//! arithmetic. Nothing the solver computed is trusted but those integers.

use rime_facts::exact::ExactSum;

use super::choice::{Choice, ChoiceProblem, largest, takes};
use super::kernel::spans_ok;
use super::replay::all_below;

/// One level of an extraction's price: the largest of the sums `pieces` (indices into the
/// problem's `sums`) and the max `peak` (an index into its `maxes`), plus the sum `added`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelSpec {
    pub pieces: Vec<usize>,
    pub peak: Option<usize>,
    pub added: Option<usize>,
}

/// The levels a choice's price is minimized by, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Objective {
    pub levels: Vec<LevelSpec>,
}

/// A row every rooted feasible choice satisfies (its nodes `x_n` taken or not), as `≤ 0`:
/// `AtMostOne(k)` one node of class `k` at most; `Root(r)` a node of root `r`'s class at least;
/// `Closure(n, d)` a node of class `d` where node `n`, reading `d`, is taken; `Cut(q)` not every node
/// of cut `q`; `Cycle(i)` not every node of certificate cycle `i`; `PinPiece(j, p)` level `j`'s piece
/// `p` plus its added sum no dearer than the choice's level `j`; `PinPeak(j, m)` node `m`'s peak at
/// level `j` plus its added sum no dearer than it (the last two only where earlier levels are pinned).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Row {
    AtMostOne(usize),
    Root(usize),
    Closure(usize, usize),
    Cut(usize),
    Cycle(usize),
    PinPiece(usize, usize),
    PinPeak(usize, usize),
}

/// A Lagrangian lower bound on a level, every weight and dual over `2^scale`: `pieces[p]` on the
/// level's piece `p`, `peaks` on nodes' peaks (all together at most `2^scale`), `duals` on rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafBound {
    pub scale: usize,
    pub pieces: Vec<u64>,
    pub peaks: Vec<(usize, u64)>,
    pub duals: Vec<(Row, u64)>,
}

/// A node of a level's certificate tree, in preorder: `Split(m)` fixes node `m` untaken, then taken,
/// one subtree each; a leaf is a row the fixings break or a bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertNode {
    Split(usize),
    Infeasible(Row),
    Bound(LeafBound),
}

/// A solver's optimality certificate: one tree per objective level, and the node cycles its rows
/// cite (`cycle_nodes[cycle_indptr[i]..cycle_indptr[i + 1]]`, each node reading the next's class).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchCert {
    pub levels: Vec<Vec<CertNode>>,
    pub cycle_indptr: Vec<usize>,
    pub cycle_nodes: Vec<usize>,
}

/// Why a certificate is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimalFault {
    /// The objective's or the certificate's indices or lengths are malformed.
    Layout,
    /// A certificate cycle whose node does not read the next node's class.
    Cycle,
    /// A tree that does not end where its leaves close it, or splits a fixed node.
    Tree,
    /// A leaf row the fixings do not break.
    Row,
    /// A leaf bound whose weights exceed its scale, or below the choice's level.
    Bound,
}

/// The level and tree node a certificate is rejected at and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimalRejected {
    pub level: usize,
    pub at: usize,
    pub fault: OptimalFault,
}

/// A node's fixing in a leaf's region.
pub(super) const FREE: u8 = 0;
pub(super) const UNTAKEN: u8 = 1;
pub(super) const TAKEN: u8 = 2;

/// Whether every level's pieces, peak and added sum index the problem's values.
fn objective_laid(p: &ChoiceProblem, obj: &Objective) -> bool {
    let mut ok = true;
    let mut l = 0;
    while ok && l < obj.levels.len() {
        let lv = &obj.levels[l];
        ok = all_below(&lv.pieces, p.sum_width)
            && match lv.peak {
                Some(k) => k < p.max_width,
                None => true,
            }
            && match lv.added {
                Some(k) => k < p.sum_width,
                None => true,
            };
        l += 1;
    }
    ok
}

/// Allocates a fresh fixing table with every node in `0..nodes` set to `FREE`.
pub(super) fn free_fixings(nodes: usize) -> Vec<u8> {
    let mut fix = Vec::new();
    let mut m = 0;
    while m < nodes {
        fix.push(FREE);
        m += 1;
    }
    fix
}

/// Whether each cycle span in `(cycle_indptr, cycle_nodes)` is non-empty and every node reads the
/// class of the next (wrapping around to the first).
pub(super) fn cycles_valid(
    p: &ChoiceProblem,
    cycle_indptr: &[usize],
    cycle_nodes: &[usize],
) -> bool {
    let nodes = p.node_owner.len();
    if !(spans_ok(cycle_indptr, cycle_nodes.len()) && all_below(cycle_nodes, nodes)) {
        return false;
    }
    let mut ok = true;
    let mut i = 0;
    while ok && i + 1 < cycle_indptr.len() {
        let start = cycle_indptr[i];
        let end = cycle_indptr[i + 1];
        let mut j = start;
        while ok && j < end {
            let next = if j + 1 < end { j + 1 } else { start };
            ok = reads(p, cycle_nodes[j], p.node_owner[cycle_nodes[next]]);
            j += 1;
        }
        ok = ok && start < end;
        i += 1;
    }
    ok
}

/// Whether each certificate cycle's node reads the class of the next (the last the first's).
fn cycles_ok(p: &ChoiceProblem, cert: &BranchCert) -> bool {
    cycles_valid(p, &cert.cycle_indptr, &cert.cycle_nodes)
}

/// Whether node `n` reads class `d`.
pub(super) fn reads(p: &ChoiceProblem, n: usize, d: usize) -> bool {
    let mut j = p.child_indptr[n];
    while j < p.child_indptr[n + 1] && p.child_classes[j] != d {
        j += 1;
    }
    j < p.child_indptr[n + 1]
}

/// Whether every node of class `k` is fixed untaken.
pub(super) fn class_shut(p: &ChoiceProblem, fix: &[u8], k: usize) -> bool {
    let mut n = 0;
    while n < fix.len() && (p.node_owner[n] != k || fix[n] == UNTAKEN) {
        n += 1;
    }
    n == fix.len()
}

/// Whether span `q` of `indptr` exists (`indptr[q]..indptr[q + 1]`).
pub(super) fn has_span(indptr: &[usize], q: usize) -> bool {
    q < indptr.len() && q + 1 < indptr.len()
}

/// Whether every node of `nodes` is fixed taken.
pub(super) fn all_taken(fix: &[u8], nodes: &[usize]) -> bool {
    let mut j = 0;
    while j < nodes.len() && fix[nodes[j]] == TAKEN {
        j += 1;
    }
    j == nodes.len()
}

/// A component of a level, plus its added sum: one of its pieces, or the rest, its peak (zero
/// where it has none).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Component {
    Piece(usize),
    Rest,
}

/// A level's components at the choice, exactly, each plus the added sum: its pieces' and the rest;
/// the level's value is the largest.
struct LevelAt {
    pieces: Vec<ExactSum>,
    rest: ExactSum,
}

/// Node `n`'s value `k` among the summed values.
fn sum_of(p: &ChoiceProblem, n: usize, k: usize) -> f64 {
    p.sums[n][k]
}

/// Adds component `w` of level `lv` at the choice, plus the added sum, `n` times, scaled by
/// `2^scale` and negated where `negated`.
#[allow(clippy::too_many_arguments)]
fn add_component(
    p: &ChoiceProblem,
    lv: &LevelSpec,
    c: &Choice,
    w: Component,
    n: u64,
    scale: usize,
    negated: bool,
    acc: &mut ExactSum,
) {
    let mut m = 0;
    while m < p.node_owner.len() {
        if takes(p, c, m) {
            if let Some(a) = lv.added {
                acc.add_times(n, signed(sum_of(p, m, a), negated), scale);
            }
            if let Component::Piece(q) = w {
                acc.add_times(n, signed(sum_of(p, m, lv.pieces[q]), negated), scale);
            }
        }
        m += 1;
    }
    if let (Component::Rest, Some(k)) = (w, lv.peak) {
        acc.add_times(n, signed(largest(p, c, k), negated), scale);
    }
}

/// `x`, or `-x` where `negated`.
fn signed(x: f64, negated: bool) -> f64 {
    if negated { -x } else { x }
}

/// The choice's level `l`, each component plus the added sum, scaled by `2^scale`.
fn level_at(p: &ChoiceProblem, obj: &Objective, c: &Choice, l: usize, scale: usize) -> LevelAt {
    let lv = &obj.levels[l];
    let mut pieces = Vec::new();
    let mut q = 0;
    while q < lv.pieces.len() {
        let mut s = ExactSum::new();
        add_component(p, lv, c, Component::Piece(q), 1, scale, false, &mut s);
        pieces.push(s);
        q += 1;
    }
    let mut rest = ExactSum::new();
    add_component(p, lv, c, Component::Rest, 1, scale, false, &mut rest);
    LevelAt { pieces, rest }
}

/// Whether the choice's level is infinite.
fn level_infinite(at: &LevelAt) -> bool {
    let mut i = 0;
    while i < at.pieces.len() && at.pieces[i].is_finite() {
        i += 1;
    }
    i < at.pieces.len() || !at.rest.is_finite()
}

/// The component attaining a finite level's value: a piece at least every other component, else
/// the rest.
fn top_component(at: &LevelAt) -> Component {
    let mut i = 0;
    while i < at.pieces.len() && !at_least_all(&at.pieces[i], at) {
        i += 1;
    }
    if i < at.pieces.len() {
        Component::Piece(i)
    } else {
        Component::Rest
    }
}

/// Whether `s` is at least every component of a finite level.
fn at_least_all(s: &ExactSum, at: &LevelAt) -> bool {
    let mut i = 0;
    while i < at.pieces.len() && s.at_least(&at.pieces[i]) {
        i += 1;
    }
    i == at.pieces.len() && s.at_least(&at.rest)
}

/// Whether `s` exceeds every component of a finite level (so its value).
fn exceeds_level(s: &ExactSum, at: &LevelAt) -> bool {
    let mut i = 0;
    while i < at.pieces.len() && !at.pieces[i].at_least(s) {
        i += 1;
    }
    i == at.pieces.len() && !at.rest.at_least(s)
}

/// Whether the fixings break row `r` whatever the free nodes are.
#[allow(clippy::too_many_arguments)]
fn breaks(
    p: &ChoiceProblem,
    obj: &Objective,
    cert: &BranchCert,
    pins: &[LevelAt],
    l: usize,
    fix: &[u8],
    r: Row,
) -> bool {
    let nodes = p.node_owner.len();
    match r {
        Row::AtMostOne(k) => {
            let mut taken = 0usize;
            let mut n = 0;
            while n < nodes {
                if p.node_owner[n] == k && fix[n] == TAKEN {
                    taken += 1;
                }
                n += 1;
            }
            taken > 1
        }
        Row::Root(r) => r < p.roots.len() && class_shut(p, fix, p.roots[r]),
        Row::Closure(n, d) => {
            n < nodes
                && d < p.num_classes
                && fix[n] == TAKEN
                && reads(p, n, d)
                && class_shut(p, fix, d)
        }
        Row::Cut(q) => {
            has_span(&p.cut_indptr, q)
                && all_taken(fix, &p.cut_nodes[p.cut_indptr[q]..p.cut_indptr[q + 1]])
        }
        Row::Cycle(i) => {
            has_span(&cert.cycle_indptr, i)
                && all_taken(
                    fix,
                    &cert.cycle_nodes[cert.cycle_indptr[i]..cert.cycle_indptr[i + 1]],
                )
        }
        Row::PinPiece(j, q) => {
            j < l && q < obj.levels[j].pieces.len() && !level_infinite(&pins[j]) && {
                let mut s = ExactSum::new();
                pin_piece_taken(p, obj, fix, j, q, &mut s);
                s.is_finite() && exceeds_level(&s, &pins[j])
            }
        }
        Row::PinPeak(j, m) => {
            j < l
                && m < nodes
                && obj.levels[j].peak.is_some()
                && fix[m] == TAKEN
                && !level_infinite(&pins[j])
                && {
                    let mut s = ExactSum::new();
                    pin_peak_taken(p, obj, fix, j, m, &mut s);
                    s.is_finite() && exceeds_level(&s, &pins[j])
                }
        }
    }
}

/// Adds, over the nodes fixed taken, level `j`'s piece `q` plus its added sum.
fn pin_piece_taken(
    p: &ChoiceProblem,
    obj: &Objective,
    fix: &[u8],
    j: usize,
    q: usize,
    s: &mut ExactSum,
) {
    let lv = &obj.levels[j];
    let mut n = 0;
    while n < fix.len() {
        if fix[n] == TAKEN {
            s.add(sum_of(p, n, lv.pieces[q]));
            if let Some(a) = lv.added {
                s.add(sum_of(p, n, a));
            }
        }
        n += 1;
    }
}

/// Adds node `m`'s peak at level `j` and, over the nodes fixed taken, its added sum.
fn pin_peak_taken(
    p: &ChoiceProblem,
    obj: &Objective,
    fix: &[u8],
    j: usize,
    m: usize,
    s: &mut ExactSum,
) {
    let lv = &obj.levels[j];
    if let Some(k) = lv.peak {
        s.add(p.maxes[m][k]);
    }
    if let Some(a) = lv.added {
        let mut n = 0;
        while n < fix.len() {
            if fix[n] == TAKEN {
                s.add(sum_of(p, n, a));
            }
            n += 1;
        }
    }
}

/// Adds `-n · 2^scale · V_j(c)`, the choice's (finite) level `j` through the component attaining it.
#[allow(clippy::too_many_arguments)]
fn sub_pin(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    pins: &[LevelAt],
    j: usize,
    n: u64,
    scale: usize,
    acc: &mut ExactSum,
) {
    let top = top_component(&pins[j]);
    add_component(p, &obj.levels[j], c, top, n, scale, true, acc);
}

/// One node's reduced cost in a bound, scaled: exact where finite, or `+∞`.
struct Reduced {
    sum: ExactSum,
    infinite: bool,
}

/// Adds `n · x · 2^scale` to node `m`'s reduced cost (`x ≥ 0` or `x = ±1`); an infinite `x` with
/// `n > 0` makes it `+∞`.
fn charge(r: &mut [Reduced], m: usize, n: u64, x: f64, scale: usize) {
    if n == 0 {
        return;
    }
    if x.is_finite() {
        r[m].sum.add_times(n, x, scale);
    } else {
        r[m].infinite = true;
    }
}

/// Whether node `m`'s level-`l` pieces, peak or added sum is infinite.
fn infinite_at(p: &ChoiceProblem, obj: &Objective, l: usize, m: usize) -> bool {
    let lv = &obj.levels[l];
    let mut q = 0;
    while q < lv.pieces.len() && !sum_of(p, m, lv.pieces[q]).is_infinite() {
        q += 1;
    }
    let peak = match lv.peak {
        Some(k) => p.maxes[m][k].is_infinite(),
        None => false,
    };
    let added = match lv.added {
        Some(a) => sum_of(p, m, a).is_infinite(),
        None => false,
    };
    q < lv.pieces.len() || peak || added
}

/// The weights of a bound: one per piece, peaks on nodes, all together at most `2^scale`.
fn weights_ok(p: &ChoiceProblem, lv: &LevelSpec, b: &LeafBound) -> bool {
    if b.scale >= 2048 || b.pieces.len() != lv.pieces.len() {
        return false;
    }
    // The weights' total, saturating: one at `u128::MAX` may have passed it, and is refused.
    let mut total: u128 = 0;
    let mut q = 0;
    while q < b.pieces.len() {
        total = total.saturating_add(b.pieces[q] as u128);
        q += 1;
    }
    let mut ok = true;
    let mut i = 0;
    while ok && i < b.peaks.len() {
        let (m, w) = b.peaks[i];
        ok = m < p.node_owner.len() && (lv.peak.is_some() || w == 0);
        total = total.saturating_add(w as u128);
        i += 1;
    }
    // `2^scale` exceeds every `u128` total below `u128::MAX` from bit 128 on.
    ok && total < u128::MAX && (b.scale >= 128 || total <= 1u128 << b.scale)
}

/// Charges dual `n` on row `r` to the reduced costs and its right-hand side to `rhs`; `false` where
/// the row is malformed or pins a level not before `l` or an infinite one.
#[allow(clippy::too_many_arguments)]
fn charge_row(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    cert: &BranchCert,
    pins: &[LevelAt],
    l: usize,
    r: Row,
    n: u64,
    scale: usize,
    red: &mut [Reduced],
    rhs: &mut ExactSum,
) -> bool {
    let nodes = p.node_owner.len();
    match r {
        Row::AtMostOne(k) => {
            let mut m = 0;
            while m < nodes {
                if p.node_owner[m] == k {
                    charge(red, m, n, 1.0, scale);
                }
                m += 1;
            }
            rhs.add_times(n, -1.0, scale);
            k < p.num_classes
        }
        Row::Root(i) => {
            if i >= p.roots.len() {
                return false;
            }
            let mut m = 0;
            while m < nodes {
                if p.node_owner[m] == p.roots[i] {
                    charge(red, m, n, -1.0, scale);
                }
                m += 1;
            }
            rhs.add_times(n, 1.0, scale);
            true
        }
        Row::Closure(a, d) => {
            if a >= nodes || d >= p.num_classes || !reads(p, a, d) {
                return false;
            }
            charge(red, a, n, 1.0, scale);
            let mut m = 0;
            while m < nodes {
                if p.node_owner[m] == d {
                    charge(red, m, n, -1.0, scale);
                }
                m += 1;
            }
            true
        }
        Row::Cut(q) => {
            if !has_span(&p.cut_indptr, q) {
                return false;
            }
            // `Σ x - (|S| - 1) ≤ 0`: each node charged one, the right-hand side `1 - |S|`.
            rhs.add_times(n, 1.0, scale);
            let mut j = p.cut_indptr[q];
            while j < p.cut_indptr[q + 1] {
                charge(red, p.cut_nodes[j], n, 1.0, scale);
                rhs.add_times(n, -1.0, scale);
                j += 1;
            }
            true
        }
        Row::Cycle(i) => {
            if !has_span(&cert.cycle_indptr, i) {
                return false;
            }
            rhs.add_times(n, 1.0, scale);
            let mut j = cert.cycle_indptr[i];
            while j < cert.cycle_indptr[i + 1] {
                charge(red, cert.cycle_nodes[j], n, 1.0, scale);
                rhs.add_times(n, -1.0, scale);
                j += 1;
            }
            true
        }
        Row::PinPiece(j, q) => {
            if j >= l || q >= obj.levels[j].pieces.len() || level_infinite(&pins[j]) {
                return false;
            }
            let lv = &obj.levels[j];
            let mut m = 0;
            while m < nodes {
                charge(red, m, n, sum_of(p, m, lv.pieces[q]), scale);
                if let Some(a) = lv.added {
                    charge(red, m, n, sum_of(p, m, a), scale);
                }
                m += 1;
            }
            sub_pin(p, obj, c, pins, j, n, scale, rhs);
            true
        }
        Row::PinPeak(j, a) => {
            if j >= l || a >= nodes || obj.levels[j].peak.is_none() || level_infinite(&pins[j]) {
                return false;
            }
            let lv = &obj.levels[j];
            if let Some(k) = lv.peak {
                charge(red, a, n, p.maxes[a][k], scale);
            }
            if let Some(s) = lv.added {
                let mut m = 0;
                while m < nodes {
                    charge(red, m, n, sum_of(p, m, s), scale);
                    m += 1;
                }
            }
            sub_pin(p, obj, c, pins, j, n, scale, rhs);
            true
        }
    }
}

/// Each node's reduced cost before the rows' duals, scaled by `2^scale`: at a level the choice cannot
/// pay (`unpayable`), one where the node is infinite at it (the bound counts those taken); else its
/// added sum, `+∞` where that is infinite.
fn initial_costs(
    p: &ChoiceProblem,
    obj: &Objective,
    l: usize,
    b: &LeafBound,
    unpayable: bool,
) -> Vec<Reduced> {
    let lv = &obj.levels[l];
    let mut red = Vec::new();
    let mut m = 0;
    while m < p.node_owner.len() {
        let mut r = Reduced {
            sum: ExactSum::new(),
            infinite: false,
        };
        if unpayable {
            if infinite_at(p, obj, l, m) {
                r.sum.add_scaled(1.0, b.scale);
            }
        } else if let Some(a) = lv.added {
            if sum_of(p, m, a).is_finite() {
                r.sum.add_scaled(sum_of(p, m, a), b.scale);
            } else {
                r.infinite = true;
            }
        }
        red.push(r);
        m += 1;
    }
    red
}

/// Charges the bound's weights on the level's pieces and on nodes' peaks to the reduced costs.
fn charge_objective(p: &ChoiceProblem, lv: &LevelSpec, b: &LeafBound, red: &mut [Reduced]) {
    let mut q = 0;
    while q < lv.pieces.len() {
        let mut m = 0;
        while m < p.node_owner.len() {
            charge(red, m, b.pieces[q], sum_of(p, m, lv.pieces[q]), 0);
            m += 1;
        }
        q += 1;
    }
    if let Some(k) = lv.peak {
        let mut i = 0;
        while i < b.peaks.len() {
            let (m, w) = b.peaks[i];
            charge(red, m, w, p.maxes[m][k], 0);
            i += 1;
        }
    }
}

/// Charges every dual of the bound to the reduced costs and the right-hand side `lb`; `false` where
/// a row is malformed.
#[allow(clippy::too_many_arguments)]
fn charge_rows(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    cert: &BranchCert,
    pins: &[LevelAt],
    l: usize,
    duals: &[(Row, u64)],
    red: &mut [Reduced],
    lb: &mut ExactSum,
) -> bool {
    let mut rows_ok = true;
    let mut i = 0;
    while rows_ok && i < duals.len() {
        let (r, n) = duals[i];
        rows_ok = charge_row(p, obj, c, cert, pins, l, r, n, 0, red, lb);
        i += 1;
    }
    rows_ok
}

/// Whether a node's reduced cost joins the bound: it is fixed taken, or free and may lower it.
fn gathers(fixed: u8, r: &Reduced) -> bool {
    if fixed == TAKEN {
        true
    } else {
        fixed == FREE && !r.infinite && lowers(&r.sum)
    }
}

/// Adds to `lb` the reduced cost of each node fixed taken and of each free node whose cost may lower
/// it; whether a node fixed taken costs `+∞` (the bound is then infinite).
fn gather(fix: &[u8], red: &[Reduced], lb: &mut ExactSum) -> bool {
    let mut unbounded = false;
    let mut m = 0;
    while m < fix.len() {
        unbounded = unbounded || (fix[m] == TAKEN && red[m].infinite);
        if gathers(fix[m], &red[m]) {
            lb.merge(&red[m].sum);
        }
        m += 1;
    }
    unbounded
}

/// Whether bound `b` shows that, over the region `fix` (earlier levels pinned at the choice's),
/// level `l` costs at least the choice's: the Lagrangian minimum, over the fixings and free nodes in
/// `[0, 1]`, of the weighted level plus the dual-weighted rows, is at least it; at a level the
/// choice cannot pay, that every choice in the region takes a node infinite at it.
#[allow(clippy::too_many_arguments)]
fn bound_holds(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    cert: &BranchCert,
    pins: &[LevelAt],
    l: usize,
    fix: &[u8],
    b: &LeafBound,
) -> bool {
    let lv = &obj.levels[l];
    if !weights_ok(p, lv, b) {
        return false;
    }
    let unpayable = level_infinite(&pins[l]);
    let mut red = initial_costs(p, obj, l, b, unpayable);
    if !unpayable {
        charge_objective(p, lv, b, &mut red);
    }
    let mut lb = ExactSum::new();
    if !charge_rows(p, obj, c, cert, pins, l, &b.duals, &mut red, &mut lb) {
        return false;
    }
    if gather(fix, &red, &mut lb) {
        return true;
    }
    if !lb.is_finite() {
        return false;
    }
    if unpayable {
        return !lb.is_negative() && !lb.is_zero();
    }
    // At least every component of the choice's level, so at least its largest.
    let at = level_at(p, obj, c, l, b.scale);
    !level_infinite(&at) && at_least_all(&lb, &at)
}

/// Whether a free node's finite reduced cost may lower a bound: it is negative, or not exact (its
/// merge then leaves the bound non-finite, so rejected).
fn lowers(s: &ExactSum) -> bool {
    !s.is_finite() || s.is_negative()
}

/// Walks level `l`'s tree in preorder, fixing each split node untaken then taken, and checks every
/// leaf under its fixings; the place of the first node at fault, if any.
#[allow(clippy::too_many_arguments)]
fn walk_level(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    cert: &BranchCert,
    pins: &[LevelAt],
    l: usize,
) -> Option<(usize, OptimalFault)> {
    let tree = &cert.levels[l];
    let nodes = p.node_owner.len();
    let mut fix = free_fixings(nodes);
    // The split nodes above the current subtree (the first `depth`), and whether each is in its
    // taken branch.
    let mut stack: Vec<usize> = Vec::new();
    let mut second: Vec<bool> = Vec::new();
    let mut depth = 0;
    let mut fault = None;
    let mut done = false;
    let mut i = 0;
    while fault.is_none() && !done && i < tree.len() {
        match &tree[i] {
            CertNode::Split(m) => {
                if *m >= nodes || fix[*m] != FREE {
                    fault = Some((i, OptimalFault::Tree));
                } else {
                    fix[*m] = UNTAKEN;
                    if depth < stack.len() {
                        stack[depth] = *m;
                        second[depth] = false;
                    } else {
                        stack.push(*m);
                        second.push(false);
                    }
                    depth += 1;
                    i += 1;
                }
            }
            CertNode::Infeasible(r) => {
                if breaks(p, obj, cert, pins, l, &fix, *r) {
                    done = !backup(&mut fix, &stack, &mut second, &mut depth);
                    i += 1;
                } else {
                    fault = Some((i, OptimalFault::Row));
                }
            }
            CertNode::Bound(b) => {
                if bound_holds(p, obj, c, cert, pins, l, &fix, b) {
                    done = !backup(&mut fix, &stack, &mut second, &mut depth);
                    i += 1;
                } else {
                    fault = Some((i, OptimalFault::Bound));
                }
            }
        }
    }
    match fault {
        Some(f) => Some(f),
        None => {
            if done && i == tree.len() {
                None
            } else {
                Some((i, OptimalFault::Tree))
            }
        }
    }
}

/// After a closed leaf, backs up to the nearest split still in its untaken branch and takes it;
/// whether there was one (else the tree is closed).
pub(super) fn backup(fix: &mut [u8], stack: &[usize], second: &mut [bool], depth: &mut usize) -> bool {
    let mut resumed = false;
    while !resumed && *depth > 0 {
        let d = *depth - 1;
        if second[d] {
            fix[stack[d]] = FREE;
            *depth = d;
        } else {
            fix[stack[d]] = TAKEN;
            second[d] = true;
            resumed = true;
        }
    }
    resumed
}

/// Accepts the certificate where it proves the choice optimal: for every level in order, every
/// rooted feasible choice no dearer than it at the earlier levels costs at least as much at this
/// one; so no rooted feasible choice prices below it, level by level. `c` is one `check_choice`
/// accepts.
pub fn check_optimal(
    p: &ChoiceProblem,
    obj: &Objective,
    c: &Choice,
    cert: &BranchCert,
) -> Result<(), OptimalRejected> {
    if !(objective_laid(p, obj) && cert.levels.len() == obj.levels.len()) {
        return Err(OptimalRejected {
            level: 0,
            at: 0,
            fault: OptimalFault::Layout,
        });
    }
    if !cycles_ok(p, cert) {
        return Err(OptimalRejected {
            level: 0,
            at: 0,
            fault: OptimalFault::Cycle,
        });
    }
    let mut pins = Vec::new();
    let mut l = 0;
    while l < obj.levels.len() {
        pins.push(level_at(p, obj, c, l, 0));
        l += 1;
    }
    let mut rejected = None;
    let mut l = 0;
    while rejected.is_none() && l < obj.levels.len() {
        rejected = walk_level(p, obj, c, cert, &pins, l);
        l += 1;
    }
    match rejected {
        Some((at, fault)) => Err(OptimalRejected {
            level: l - 1,
            at,
            fault,
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::choice::check_choice;

    /// Classes: 0 the root, 1 and 2 its operands. Nodes: 0 `f(1, 2)` and 1 `g(1)` in class 0, 2 `a`
    /// in class 1, 3 `b(1)` in class 2, 4 `c(0)` in class 2 (reading the root back). Cut 0 is
    /// `{0, 3}`. One summed value per node, the objective's one level.
    fn problem() -> ChoiceProblem {
        let kids: [&[usize]; 5] = [&[1, 2], &[1], &[], &[1], &[0]];
        let mut child_indptr = vec![0];
        let mut child_classes = Vec::new();
        for k in kids {
            child_classes.extend_from_slice(k);
            child_indptr.push(child_classes.len());
        }
        ChoiceProblem {
            num_classes: 3,
            node_owner: vec![0, 0, 1, 2, 2],
            child_indptr,
            child_classes,
            roots: vec![0],
            cut_indptr: vec![0, 2],
            cut_nodes: vec![0, 3],
            sum_width: 1,
            sums: vec![vec![0.1], vec![0.7], vec![0.2], vec![0.3], vec![0.0]],
            max_width: 0,
            maxes: vec![vec![]; 5],
        }
    }

    fn objective() -> Objective {
        Objective {
            levels: vec![LevelSpec {
                pieces: vec![0],
                peak: None,
                added: None,
            }],
        }
    }

    /// `g(a)`, the one rooted feasible choice: `f(a, b)` is cut, `f(a, c(root))` a cycle.
    fn optimum() -> Choice {
        Choice {
            chosen: vec![Some(1), Some(2), None],
            rank: vec![1, 0, 0],
        }
    }

    /// `x · 2^55`, exactly (each value here a multiple of `2^-55` below `2^9`).
    fn scaled(x: f64) -> u64 {
        (x * (1u64 << 55) as f64) as u64
    }

    /// Untaking `f` leaves the root `g`, closed by `a`: duals `0.7 + 0.2` on the root and `0.2` on
    /// `g` reading class 1 bound the level by `g(a)`'s exactly. Taking `f` needs class 2: `b` is cut
    /// with it, `c` closes a cycle with it, neither leaves class 2 open.
    fn certificate(closure_dual: u64) -> BranchCert {
        let bound = LeafBound {
            scale: 55,
            pieces: vec![1 << 55],
            peaks: vec![],
            duals: vec![
                (Row::Root(0), scaled(0.7) + scaled(0.2)),
                (Row::Closure(1, 1), closure_dual),
            ],
        };
        BranchCert {
            levels: vec![vec![
                CertNode::Split(0),
                CertNode::Bound(bound),
                CertNode::Split(3),
                CertNode::Split(4),
                CertNode::Infeasible(Row::Closure(0, 2)),
                CertNode::Infeasible(Row::Cycle(0)),
                CertNode::Infeasible(Row::Cut(0)),
            ]],
            cycle_indptr: vec![0, 2],
            cycle_nodes: vec![0, 4],
        }
    }

    fn rejected(at: usize, fault: OptimalFault) -> Result<(), OptimalRejected> {
        Err(OptimalRejected {
            level: 0,
            at,
            fault,
        })
    }

    /// The checker orders levels exactly, as the extractor's levels do (`extract::Level::value`): a
    /// root of two leaves, `a` priced 0.1 plus an added 0.2 at the first level and 1 at the second,
    /// `b` 0.30000000000000004 and 0. Exactly, `a`'s first level is cheaper (0.1 + 0.2 is
    /// 0.3000000000000000166.., `b`'s 0.3000000000000000444..), so `a` is the optimum, though
    /// rounded the first levels tie and `b`'s second is cheaper; no bound certifies `b`.
    #[test]
    fn certifies_the_exact_winner_of_a_rounded_tie() {
        let p = ChoiceProblem {
            num_classes: 1,
            node_owner: vec![0, 0],
            child_indptr: vec![0, 0, 0],
            child_classes: vec![],
            roots: vec![0],
            cut_indptr: vec![0],
            cut_nodes: vec![],
            sum_width: 3,
            sums: vec![vec![0.1, 0.2, 1.0], vec![0.30000000000000004, 0.0, 0.0]],
            max_width: 0,
            maxes: vec![vec![]; 2],
        };
        let level = |piece: usize, added: Option<usize>| LevelSpec {
            pieces: vec![piece],
            peak: None,
            added,
        };
        let obj = Objective {
            levels: vec![level(0, Some(1)), level(2, None)],
        };
        let take = |n: usize| Choice {
            chosen: vec![Some(n)],
            rank: vec![0],
        };
        let bound = |dual: u64| LeafBound {
            scale: 55,
            pieces: vec![1 << 55],
            peaks: vec![],
            duals: vec![(Row::Root(0), dual)],
        };
        // The root's dual at the choice's first level; at the second, `b` untaken leaves `a`
        // alone, and `b` taken breaks the first level's pin.
        let cert = |first: u64| BranchCert {
            levels: vec![
                vec![CertNode::Bound(bound(first))],
                vec![
                    CertNode::Split(1),
                    CertNode::Bound(bound(1 << 55)),
                    CertNode::Infeasible(Row::PinPiece(0, 0)),
                ],
            ],
            cycle_indptr: vec![0],
            cycle_nodes: vec![],
        };
        assert_eq!(0.1 + 0.2, 0.30000000000000004);
        assert!(check_choice(&p, &take(0)).is_ok() && check_choice(&p, &take(1)).is_ok());
        let (a, b) = (scaled(0.1) + scaled(0.2), scaled(0.30000000000000004));
        assert_eq!(check_optimal(&p, &obj, &take(0), &cert(a)), Ok(()));
        // The dual lifting the bound to `b`'s level makes `a`'s reduced cost negative, pulling the
        // bound back to `a`'s level, below `b`'s.
        assert_eq!(
            check_optimal(&p, &obj, &take(1), &cert(b)),
            rejected(0, OptimalFault::Bound)
        );
    }

    #[test]
    fn certifies_the_cheapest_rooted_acyclic_choice() {
        let p = problem();
        assert!(check_choice(&p, &optimum()).is_ok());
        let cert = certificate(scaled(0.2));
        assert_eq!(check_optimal(&p, &objective(), &optimum(), &cert), Ok(()));
    }

    #[test]
    fn rejects_certificates_that_do_not_close_every_region() {
        let p = problem();
        let obj = objective();
        // Without the closure dual the root's bound falls to 0.7, below `g(a)`'s 0.9.
        let weak = certificate(0);
        assert_eq!(
            check_optimal(&p, &obj, &optimum(), &weak),
            rejected(1, OptimalFault::Bound)
        );
        // Weights past their scale.
        let mut heavy = certificate(scaled(0.2));
        if let CertNode::Bound(b) = &mut heavy.levels[0][1] {
            b.pieces[0] = (1 << 55) + 1;
        }
        assert_eq!(
            check_optimal(&p, &obj, &optimum(), &heavy),
            rejected(1, OptimalFault::Bound)
        );
        // The cut is not taken whole while `b` is still free.
        let mut early = certificate(scaled(0.2));
        early.levels[0] = vec![
            CertNode::Split(0),
            CertNode::Bound(match &early.levels[0][1] {
                CertNode::Bound(b) => b.clone(),
                _ => unreachable!(),
            }),
            CertNode::Infeasible(Row::Cut(0)),
        ];
        assert_eq!(
            check_optimal(&p, &obj, &optimum(), &early),
            rejected(2, OptimalFault::Row)
        );
        // A tree that stops before closing the taken branch.
        let mut short = certificate(scaled(0.2));
        short.levels[0].truncate(2);
        assert_eq!(
            check_optimal(&p, &obj, &optimum(), &short),
            rejected(2, OptimalFault::Tree)
        );
        // Rows past the problem's and the certificate's indices, `usize::MAX` among them, close
        // nothing.
        for row in [
            Row::Cut(usize::MAX),
            Row::Cycle(usize::MAX),
            Row::PinPeak(usize::MAX, 0),
        ] {
            let mut stray = certificate(scaled(0.2));
            stray.levels[0][4] = CertNode::Infeasible(row);
            assert_eq!(
                check_optimal(&p, &obj, &optimum(), &stray),
                rejected(4, OptimalFault::Row)
            );
            let mut charged = certificate(scaled(0.2));
            if let CertNode::Bound(b) = &mut charged.levels[0][1] {
                b.duals.push((row, 1));
            }
            assert_eq!(
                check_optimal(&p, &obj, &optimum(), &charged),
                rejected(1, OptimalFault::Bound)
            );
        }
        // `g` and `b` are no cycle: `g` does not read class 2.
        let mut acyclic = certificate(scaled(0.2));
        acyclic.cycle_nodes = vec![1, 3];
        assert_eq!(
            check_optimal(&p, &obj, &optimum(), &acyclic),
            Err(OptimalRejected {
                level: 0,
                at: 0,
                fault: OptimalFault::Cycle
            })
        );
    }
}
