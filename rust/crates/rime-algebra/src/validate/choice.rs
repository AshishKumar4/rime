//! Feasibility and exact price of an extraction choice an untrusted solver returned. The caller
//! states the problem: the e-classes, each node's class and the classes it reads, the classes to
//! extract, the no-good cuts already added, and every node's price. The solver answers with the node
//! chosen for each class and a rank per class. `check_choice` accepts exactly a choice that takes
//! every root, a node of its own class for every class it takes, every class a taken node reads at a
//! lower rank (so the choice has no cycle, with no cycle search), no class but a root or one a taken
//! node reads (so, ranks rising to a root, every taken class is reached from a root), no whole cut,
//! and no price below zero; and it prices the choice itself, each sum rounded once from the exact sum
//! (`ExactSum`).

use rime_facts::exact::ExactSum;

use super::kernel::spans_ok;
use super::replay::all_below;

/// An extraction problem as its caller states it. Node `n` belongs to class `node_owner[n]` and reads
/// the classes `child_classes[child_indptr[n]..child_indptr[n + 1]]`; the classes `roots` are to be
/// extracted; no choice takes every node of cut `q`, `cut_nodes[cut_indptr[q]..cut_indptr[q + 1]]`.
/// Node `n`'s price is the `sum_width` values `sums[n]`, each summed over the chosen nodes, and the
/// `max_width` values `maxes[n]`, each the largest over them.
#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceProblem {
    pub num_classes: usize,
    pub node_owner: Vec<usize>,
    pub child_indptr: Vec<usize>,
    pub child_classes: Vec<usize>,
    pub roots: Vec<usize>,
    pub cut_indptr: Vec<usize>,
    pub cut_nodes: Vec<usize>,
    pub sum_width: usize,
    pub sums: Vec<Vec<f64>>,
    pub max_width: usize,
    pub maxes: Vec<Vec<f64>>,
}

/// A solver's answer: the node chosen for each class, if any, and each class's rank, which must fall
/// from every chosen node's class to each class that node reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    pub chosen: Vec<Option<usize>>,
    pub rank: Vec<usize>,
}

/// A feasible choice's price: each sum the exact sum over the chosen nodes rounded once to nearest
/// (an exact zero as `+0`), each max the largest of `+0` and the chosen nodes' values. Prices are
/// never below zero, so neither holds a NaN or a `-0`.
#[derive(Debug, Clone, PartialEq)]
pub struct Price {
    pub sums: Vec<f64>,
    pub maxes: Vec<f64>,
}

/// Why a choice is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChoiceFault {
    /// The problem's spans or indices, or the choice's lengths, are malformed.
    Layout,
    /// A class's chosen node is not one of its own.
    Owner,
    /// A chosen node's price holds a value below zero, or a NaN.
    Price,
    /// A chosen node reads a class the choice leaves out.
    Closure,
    /// A chosen node reads a class not ranked below its own.
    Order,
    /// A root the choice leaves out.
    Root,
    /// A class the choice takes that is neither a root nor read by a chosen node.
    Unreached,
    /// A no-good cut the choice takes whole.
    Cut,
}

/// The class, root or cut a choice is rejected at (`0` for a layout fault) and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChoiceRejected {
    pub at: usize,
    pub fault: ChoiceFault,
}

/// Whether every row of `rows` holds `width` values.
fn rows_of(rows: &[Vec<f64>], width: usize) -> bool {
    let mut k = 0;
    while k < rows.len() && rows[k].len() == width {
        k += 1;
    }
    k == rows.len()
}

/// Whether no value of `xs` is below zero or a NaN.
fn nonneg(xs: &[f64]) -> bool {
    let mut k = 0;
    while k < xs.len() && xs[k] >= 0.0 {
        k += 1;
    }
    k == xs.len()
}

/// Whether the problem's spans and indices, and the choice's lengths, are well formed.
fn laid_out(p: &ChoiceProblem, c: &Choice) -> bool {
    let nodes = p.node_owner.len();
    c.chosen.len() == p.num_classes
        && c.rank.len() == p.num_classes
        && all_below(&p.node_owner, p.num_classes)
        && spans_ok(&p.child_indptr, p.child_classes.len())
        && p.child_indptr.len() - 1 == nodes
        && all_below(&p.child_classes, p.num_classes)
        && all_below(&p.roots, p.num_classes)
        && spans_ok(&p.cut_indptr, p.cut_nodes.len())
        && all_below(&p.cut_nodes, nodes)
        && p.sums.len() == nodes
        && rows_of(&p.sums, p.sum_width)
        && p.maxes.len() == nodes
        && rows_of(&p.maxes, p.max_width)
}

/// What is wrong with class `k` choosing node `m`, if anything: `m` not its own, a price below zero,
/// or a class `m` reads left out or not ranked below `k`.
fn chosen_fault(p: &ChoiceProblem, c: &Choice, k: usize, m: usize) -> Option<ChoiceFault> {
    if m >= p.node_owner.len() || p.node_owner[m] != k {
        return Some(ChoiceFault::Owner);
    }
    if !nonneg(&p.sums[m]) || !nonneg(&p.maxes[m]) {
        return Some(ChoiceFault::Price);
    }
    let kids = &p.child_classes[p.child_indptr[m]..p.child_indptr[m + 1]];
    let mut j = 0;
    while j < kids.len() && c.chosen[kids[j]].is_some() && c.rank[kids[j]] < c.rank[k] {
        j += 1;
    }
    if j == kids.len() {
        None
    } else if c.chosen[kids[j]].is_none() {
        Some(ChoiceFault::Closure)
    } else {
        Some(ChoiceFault::Order)
    }
}

/// Whether the choice takes node `m`.
pub(super) fn takes(p: &ChoiceProblem, c: &Choice, m: usize) -> bool {
    match c.chosen[p.node_owner[m]] {
        Some(x) => x == m,
        None => false,
    }
}

/// Whether the choice takes every node of cut `q`.
fn takes_cut(p: &ChoiceProblem, c: &Choice, q: usize) -> bool {
    let nodes = &p.cut_nodes[p.cut_indptr[q]..p.cut_indptr[q + 1]];
    let mut j = 0;
    while j < nodes.len() && takes(p, c, nodes[j]) {
        j += 1;
    }
    j == nodes.len()
}

/// The exact sum of value `k` over the chosen nodes, rounded once.
fn summed(p: &ChoiceProblem, c: &Choice, k: usize) -> f64 {
    let mut acc = ExactSum::new();
    let mut i = 0;
    while i < c.chosen.len() {
        if let Some(m) = c.chosen[i] {
            acc.add(p.sums[m][k]);
        }
        i += 1;
    }
    acc.finish()
}

/// The largest of `+0` and value `k` of the chosen nodes.
pub(super) fn largest(p: &ChoiceProblem, c: &Choice, k: usize) -> f64 {
    let mut best = 0.0;
    let mut i = 0;
    while i < c.chosen.len() {
        if let Some(m) = c.chosen[i] {
            let v = p.maxes[m][k];
            if v > best {
                best = v;
            }
        }
        i += 1;
    }
    best
}

/// The fault of the first class whose chosen node is at fault, if any, and that class.
fn class_fault(p: &ChoiceProblem, c: &Choice) -> (Option<ChoiceFault>, usize) {
    let mut fault = None;
    let mut k = 0;
    while fault.is_none() && k < p.num_classes {
        match c.chosen[k] {
            Some(m) => match chosen_fault(p, c, k, m) {
                Some(f) => fault = Some(f),
                None => k += 1,
            },
            None => k += 1,
        }
    }
    (fault, k)
}

/// The place of the first root the choice leaves out (`roots.len()` where it takes them all).
fn untaken_root(p: &ChoiceProblem, c: &Choice) -> usize {
    let mut r = 0;
    while r < p.roots.len() && c.chosen[p.roots[r]].is_some() {
        r += 1;
    }
    r
}

/// Which classes the choice is asked to take: the roots and every class a chosen node reads.
fn wanted(p: &ChoiceProblem, c: &Choice) -> Vec<bool> {
    let mut want = Vec::new();
    let mut k = 0;
    while k < p.num_classes {
        want.push(false);
        k += 1;
    }
    let mut r = 0;
    while r < p.roots.len() {
        want[p.roots[r]] = true;
        r += 1;
    }
    let mut k = 0;
    while k < p.num_classes {
        if let Some(m) = c.chosen[k] {
            let mut j = p.child_indptr[m];
            while j < p.child_indptr[m + 1] {
                want[p.child_classes[j]] = true;
                j += 1;
            }
        }
        k += 1;
    }
    want
}

/// The first class the choice takes unasked (the class count where it takes none).
fn unwanted(p: &ChoiceProblem, c: &Choice) -> usize {
    let want = wanted(p, c);
    let mut k = 0;
    while k < p.num_classes && (c.chosen[k].is_none() || want[k]) {
        k += 1;
    }
    k
}

/// The first cut the choice takes whole (the cut count where it takes none whole).
fn whole_cut(p: &ChoiceProblem, c: &Choice) -> usize {
    let cuts = p.cut_indptr.len() - 1;
    let mut q = 0;
    while q < cuts && !takes_cut(p, c, q) {
        q += 1;
    }
    q
}

/// Every summed value's exact sum over the chosen nodes, rounded once.
fn sums_of(p: &ChoiceProblem, c: &Choice) -> Vec<f64> {
    let mut sums = Vec::new();
    let mut k = 0;
    while k < p.sum_width {
        sums.push(summed(p, c, k));
        k += 1;
    }
    sums
}

/// Every max value's largest over `+0` and the chosen nodes.
fn maxes_of(p: &ChoiceProblem, c: &Choice) -> Vec<f64> {
    let mut maxes = Vec::new();
    let mut k = 0;
    while k < p.max_width {
        maxes.push(largest(p, c, k));
        k += 1;
    }
    maxes
}

/// The choice's price if it is feasible for the problem: every root taken, every taken class's node
/// its own, priced at no value below zero and reading only taken classes ranked below it, every
/// taken class a root or read by a taken node, and no no-good cut taken whole.
pub fn check_choice(p: &ChoiceProblem, c: &Choice) -> Result<Price, ChoiceRejected> {
    if !laid_out(p, c) {
        return Err(ChoiceRejected {
            at: 0,
            fault: ChoiceFault::Layout,
        });
    }
    let (fault, k) = class_fault(p, c);
    if let Some(fault) = fault {
        return Err(ChoiceRejected { at: k, fault });
    }
    let r = untaken_root(p, c);
    if r < p.roots.len() {
        return Err(ChoiceRejected {
            at: p.roots[r],
            fault: ChoiceFault::Root,
        });
    }
    let u = unwanted(p, c);
    if u < p.num_classes {
        return Err(ChoiceRejected {
            at: u,
            fault: ChoiceFault::Unreached,
        });
    }
    let q = whole_cut(p, c);
    if q < p.cut_indptr.len() - 1 {
        return Err(ChoiceRejected {
            at: q,
            fault: ChoiceFault::Cut,
        });
    }
    Ok(Price {
        sums: sums_of(p, c),
        maxes: maxes_of(p, c),
    })
}

/// Calibration applies to analytic work and span before their maximum.
/// Added risk is already denominated in objective units.
pub fn calibrated_pair(piece: f64, span: f64, scale: f64) -> (f64, f64) {
    (piece * scale, span * scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Classes: 0 the root, 1 and 2 its operands. Nodes: 0 `f(1, 2)` and 1 `g(1)` in class 0, 2 `a`
    /// in class 1, 3 `b(1)` in class 2, 4 `c(0)` in class 2 (reading the root back). Cut 0 is
    /// `{0, 3}`. Each node's price: one summed value and one max.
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
            max_width: 1,
            maxes: vec![vec![1.0], vec![4.0], vec![2.0], vec![3.0], vec![-0.0]],
        }
    }

    fn choice(chosen: [Option<usize>; 3], rank: [usize; 3]) -> Choice {
        Choice {
            chosen: chosen.to_vec(),
            rank: rank.to_vec(),
        }
    }

    fn rejected(at: usize, fault: ChoiceFault) -> Result<Price, ChoiceRejected> {
        Err(ChoiceRejected { at, fault })
    }

    #[test]
    fn prices_a_feasible_choice_exactly() {
        // `g(a)`: 0.7 + 0.2 rounded once from the exact sum, the max of the two maxes.
        let p = problem();
        let price = check_choice(&p, &choice([Some(1), Some(2), None], [1, 0, 0]));
        let mut acc = ExactSum::new();
        acc.add(0.7);
        acc.add(0.2);
        assert_eq!(
            price,
            Ok(Price {
                sums: vec![acc.finish()],
                maxes: vec![4.0],
            })
        );
        // `f(a, c(root))` reads the root back: no rank falls along the cycle.
        let cyclic = choice([Some(0), Some(2), Some(4)], [2, 0, 1]);
        assert_eq!(check_choice(&p, &cyclic), rejected(2, ChoiceFault::Order));
    }

    #[test]
    fn rejects_choices_the_problem_does_not_admit() {
        let p = problem();
        let foreign = choice([Some(2), Some(2), None], [1, 0, 0]);
        assert_eq!(check_choice(&p, &foreign), rejected(0, ChoiceFault::Owner));
        let open = choice([Some(1), None, None], [1, 0, 0]);
        assert_eq!(check_choice(&p, &open), rejected(0, ChoiceFault::Closure));
        let flat = choice([Some(1), Some(2), None], [0, 0, 0]);
        assert_eq!(check_choice(&p, &flat), rejected(0, ChoiceFault::Order));
        let rootless = choice([None, Some(2), None], [0, 0, 0]);
        assert_eq!(check_choice(&p, &rootless), rejected(0, ChoiceFault::Root));
        // `g(a)` and a stray `b(a)` no taken node reads: only `f`, not chosen, reads class 2.
        let stray = choice([Some(1), Some(2), Some(3)], [1, 0, 1]);
        assert_eq!(
            check_choice(&p, &stray),
            rejected(2, ChoiceFault::Unreached)
        );
        let cut = choice([Some(0), Some(2), Some(3)], [2, 0, 1]);
        assert_eq!(check_choice(&p, &cut), rejected(0, ChoiceFault::Cut));
        let mut negative = problem();
        negative.sums[2][0] = -0.5;
        let g = choice([Some(1), Some(2), None], [1, 0, 0]);
        assert_eq!(check_choice(&negative, &g), rejected(1, ChoiceFault::Price));
        let mut nan = problem();
        nan.maxes[1][0] = f64::NAN;
        assert_eq!(check_choice(&nan, &g), rejected(0, ChoiceFault::Price));
        let short = Choice {
            chosen: vec![Some(1), Some(2)],
            rank: vec![1, 0, 0],
        };
        assert_eq!(check_choice(&p, &short), rejected(0, ChoiceFault::Layout));
    }

    #[test]
    fn a_negative_zero_price_leaves_no_negative_zero() {
        let mut zero = problem();
        zero.sums = vec![vec![-0.0]; 5];
        zero.maxes = vec![vec![-0.0]; 5];
        let price =
            check_choice(&zero, &choice([Some(1), Some(2), None], [1, 0, 0])).expect("feasible");
        assert!(price.sums[0] == 0.0 && price.sums[0].is_sign_positive());
        assert!(price.maxes[0] == 0.0 && price.maxes[0].is_sign_positive());
    }
}
