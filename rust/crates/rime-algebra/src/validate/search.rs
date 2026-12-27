//! Structural search-cover certificate checker for exact DAG branch-and-bound.
//!
//! When an exact search exhaustively explores a [`ChoiceProblem`], it records a binary split tree
//! [`SearchTree`] in preorder (fixing each split node `UNTAKEN`, then `TAKEN`). Each leaf either
//! breaks a structural feasibility row (`AtMostOne`, `Root`, `Closure`, `Cut`, or a validated
//! `Cycle`), isolates a complete closed rooted choice (`Complete`), or represents a monotone-pruned
//! partial assignment (`Pruned`, permitted only when `allow_pruned` is true).
//!
//! `check_search_cover` validates the problem layout, every cycle, the preorder tree cover, and
//! every leaf, returning all non-infeasible leaves so callers can verify exact canonical costs
//! against a Lean-proved complete cover of all rooted feasible acyclic choices.

use super::choice::ChoiceProblem;
use super::kernel::spans_ok;
use super::optimal::{FREE, TAKEN, UNTAKEN, all_taken, backup, class_shut, has_span, reads};
use super::replay::all_below;

/// A structural feasibility row every rooted feasible acyclic choice satisfies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchRow {
    AtMostOne(usize),
    Root(usize),
    Closure(usize, usize),
    Cut(usize),
    Cycle(usize),
}

/// One node of a search-cover tree in preorder (`Split(m)` fixes `m` untaken, then taken).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchNode {
    Split(usize),
    Infeasible(SearchRow),
    Complete,
    Pruned,
}

/// A search-cover certificate: preorder split tree and the node cycles its `Cycle` leaves cite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchTree {
    pub nodes: Vec<SearchNode>,
    pub cycle_indptr: Vec<usize>,
    pub cycle_nodes: Vec<usize>,
}

/// One non-infeasible leaf accepted by [`check_search_cover`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchLeaf {
    pub chosen_nodes: Vec<usize>,
    pub complete: bool,
}

/// Why a search-cover certificate is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchFault {
    /// The problem's graph spans or indices are malformed.
    Layout,
    /// A certificate cycle whose node does not read the next node's class.
    Cycle,
    /// A tree that does not end where its leaves close it, or splits a fixed/out-of-range node.
    Tree,
    /// An infeasible leaf row the fixings do not break.
    Row,
    /// A `Complete` leaf whose taken nodes do not cover every root and every taken node's children.
    Incomplete,
    /// A `Pruned` leaf encountered when `allow_pruned` is false.
    PrunedDisallowed,
}

/// Where and why a search-cover certificate was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchRejected {
    pub at: usize,
    pub fault: SearchFault,
}

/// Whether the problem's structural spans and indices are well formed.
fn problem_laid(p: &ChoiceProblem) -> bool {
    let nodes = p.node_owner.len();
    all_below(&p.node_owner, p.num_classes)
        && spans_ok(&p.child_indptr, p.child_classes.len())
        && p.child_indptr.len() - 1 == nodes
        && all_below(&p.child_classes, p.num_classes)
        && all_below(&p.roots, p.num_classes)
        && spans_ok(&p.cut_indptr, p.cut_nodes.len())
        && all_below(&p.cut_nodes, nodes)
}

/// Whether each certificate cycle's node reads the class of the next (the last the first's).
fn search_cycles_ok(p: &ChoiceProblem, tree: &SearchTree) -> bool {
    let nodes = p.node_owner.len();
    if !(spans_ok(&tree.cycle_indptr, tree.cycle_nodes.len())
        && all_below(&tree.cycle_nodes, nodes))
    {
        return false;
    }
    let mut ok = true;
    let mut i = 0;
    while ok && i + 1 < tree.cycle_indptr.len() {
        let start = tree.cycle_indptr[i];
        let end = tree.cycle_indptr[i + 1];
        let mut j = start;
        while ok && j < end {
            let next = if j + 1 < end { j + 1 } else { start };
            ok = reads(p, tree.cycle_nodes[j], p.node_owner[tree.cycle_nodes[next]]);
            j += 1;
        }
        ok = ok && start < end;
        i += 1;
    }
    ok
}

/// Whether the fixings break structural row `r` whatever the free nodes are.
fn breaks_struct(p: &ChoiceProblem, tree: &SearchTree, fix: &[u8], r: SearchRow) -> bool {
    let nodes = p.node_owner.len();
    match r {
        SearchRow::AtMostOne(k) => {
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
        SearchRow::Root(r) => r < p.roots.len() && class_shut(p, fix, p.roots[r]),
        SearchRow::Closure(n, d) => {
            n < nodes
                && d < p.num_classes
                && fix[n] == TAKEN
                && reads(p, n, d)
                && class_shut(p, fix, d)
        }
        SearchRow::Cut(q) => {
            has_span(&p.cut_indptr, q)
                && all_taken(fix, &p.cut_nodes[p.cut_indptr[q]..p.cut_indptr[q + 1]])
        }
        SearchRow::Cycle(i) => {
            has_span(&tree.cycle_indptr, i)
                && all_taken(
                    fix,
                    &tree.cycle_nodes[tree.cycle_indptr[i]..tree.cycle_indptr[i + 1]],
                )
        }
    }
}

/// Which classes currently have at least one node fixed `TAKEN`.
fn taken_classes(p: &ChoiceProblem, fix: &[u8]) -> Vec<bool> {
    let mut has = Vec::new();
    let mut k = 0;
    while k < p.num_classes {
        has.push(false);
        k += 1;
    }
    let mut n = 0;
    while n < fix.len() {
        if fix[n] == TAKEN {
            has[p.node_owner[n]] = true;
        }
        n += 1;
    }
    has
}

/// Whether every root and every child class of every `TAKEN` node already has a `TAKEN` node,
/// guaranteeing that any rooted feasible choice agreeing with `fix` equals the exact `TAKEN` set.
fn complete_fix_ok(p: &ChoiceProblem, fix: &[u8]) -> bool {
    let has = taken_classes(p, fix);
    let mut ok = true;
    let mut r = 0;
    while ok && r < p.roots.len() {
        ok = has[p.roots[r]];
        r += 1;
    }
    let mut n = 0;
    while ok && n < fix.len() {
        if fix[n] == TAKEN {
            let mut j = p.child_indptr[n];
            while ok && j < p.child_indptr[n + 1] {
                ok = has[p.child_classes[j]];
                j += 1;
            }
        }
        n += 1;
    }
    ok
}

/// Collects every node currently fixed `TAKEN`, in ascending node index order.
fn collect_taken(fix: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut n = 0;
    while n < fix.len() {
        if fix[n] == TAKEN {
            out.push(n);
        }
        n += 1;
    }
    out
}

/// Validates that `tree` covers every rooted feasible acyclic choice of `p` and returns every
/// non-infeasible leaf's `TAKEN` node set (exact when `leaf.complete`, subset otherwise).
pub fn check_search_cover(
    p: &ChoiceProblem,
    tree: &SearchTree,
    allow_pruned: bool,
) -> Result<Vec<SearchLeaf>, SearchRejected> {
    if !problem_laid(p) {
        return Err(SearchRejected {
            at: 0,
            fault: SearchFault::Layout,
        });
    }
    if !search_cycles_ok(p, tree) {
        return Err(SearchRejected {
            at: 0,
            fault: SearchFault::Cycle,
        });
    }
    let nodes = p.node_owner.len();
    let mut fix = Vec::new();
    let mut m = 0;
    while m < nodes {
        fix.push(FREE);
        m += 1;
    }
    let mut stack: Vec<usize> = Vec::new();
    let mut second: Vec<bool> = Vec::new();
    let mut depth = 0usize;
    let mut leaves: Vec<SearchLeaf> = Vec::new();
    let mut fault: Option<(usize, SearchFault)> = None;
    let mut done = false;
    let mut i = 0usize;
    while fault.is_none() && !done && i < tree.nodes.len() {
        match tree.nodes[i] {
            SearchNode::Split(n) => {
                if n >= nodes || fix[n] != FREE {
                    fault = Some((i, SearchFault::Tree));
                } else {
                    fix[n] = UNTAKEN;
                    if depth < stack.len() {
                        stack[depth] = n;
                        second[depth] = false;
                    } else {
                        stack.push(n);
                        second.push(false);
                    }
                    depth += 1;
                    i += 1;
                }
            }
            SearchNode::Infeasible(r) => {
                if breaks_struct(p, tree, &fix, r) {
                    done = !backup(&mut fix, &stack, &mut second, &mut depth);
                    i += 1;
                } else {
                    fault = Some((i, SearchFault::Row));
                }
            }
            SearchNode::Complete => {
                if complete_fix_ok(p, &fix) {
                    leaves.push(SearchLeaf {
                        chosen_nodes: collect_taken(&fix),
                        complete: true,
                    });
                    done = !backup(&mut fix, &stack, &mut second, &mut depth);
                    i += 1;
                } else {
                    fault = Some((i, SearchFault::Incomplete));
                }
            }
            SearchNode::Pruned => {
                if allow_pruned {
                    leaves.push(SearchLeaf {
                        chosen_nodes: collect_taken(&fix),
                        complete: false,
                    });
                    done = !backup(&mut fix, &stack, &mut second, &mut depth);
                    i += 1;
                } else {
                    fault = Some((i, SearchFault::PrunedDisallowed));
                }
            }
        }
    }
    match fault {
        Some((at, fault)) => Err(SearchRejected { at, fault }),
        None => {
            if done && i == tree.nodes.len() {
                Ok(leaves)
            } else {
                Err(SearchRejected {
                    at: i,
                    fault: SearchFault::Tree,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_problem() -> ChoiceProblem {
        // Class 0 (root): node 0 -> [1], node 1 -> [2]
        // Class 1: node 2 -> []
        // Class 2: node 3 -> [0] (cycle with node 1)
        ChoiceProblem {
            num_classes: 3,
            node_owner: vec![0, 0, 1, 2],
            child_indptr: vec![0, 1, 2, 2, 3],
            child_classes: vec![1, 2, 0],
            roots: vec![0],
            cut_indptr: vec![0],
            cut_nodes: vec![],
            sum_width: 0,
            sums: vec![vec![]; 4],
            max_width: 0,
            maxes: vec![vec![]; 4],
        }
    }

    #[test]
    fn accepts_complete_cover_and_rejects_tampered_trees() {
        let p = sample_problem();
        // Split(0):
        //   0=UNTAKEN -> Split(1):
        //     1=UNTAKEN -> Infeasible(Root(0))
        //     1=TAKEN -> Split(3):
        //       3=UNTAKEN -> Infeasible(Closure(1, 2))
        //       3=TAKEN -> Infeasible(Cycle(0))
        //   0=TAKEN -> Split(2):
        //     2=UNTAKEN -> Infeasible(Closure(0, 1))
        //     2=TAKEN -> Complete ({0, 2})
        let valid = SearchTree {
            nodes: vec![
                SearchNode::Split(0),
                SearchNode::Split(1),
                SearchNode::Infeasible(SearchRow::Root(0)),
                SearchNode::Split(3),
                SearchNode::Infeasible(SearchRow::Closure(1, 2)),
                SearchNode::Infeasible(SearchRow::Cycle(0)),
                SearchNode::Split(2),
                SearchNode::Infeasible(SearchRow::Closure(0, 1)),
                SearchNode::Complete,
            ],
            cycle_indptr: vec![0, 2],
            cycle_nodes: vec![1, 3],
        };
        let leaves = check_search_cover(&p, &valid, false).expect("valid complete cover");
        assert_eq!(
            leaves,
            vec![SearchLeaf {
                chosen_nodes: vec![0, 2],
                complete: true,
            }]
        );

        // Tamper: claim Complete before taking class 1.
        let mut incomplete = valid.clone();
        incomplete.nodes[6] = SearchNode::Complete;
        incomplete.nodes.truncate(7);
        assert_eq!(
            check_search_cover(&p, &incomplete, false),
            Err(SearchRejected {
                at: 6,
                fault: SearchFault::Incomplete,
            })
        );

        // Tamper: Pruned leaf rejected when allow_pruned = false, accepted when true.
        let mut pruned = valid.clone();
        pruned.nodes[6] = SearchNode::Pruned;
        pruned.nodes.truncate(7);
        assert_eq!(
            check_search_cover(&p, &pruned, false),
            Err(SearchRejected {
                at: 6,
                fault: SearchFault::PrunedDisallowed,
            })
        );
        let pleaves = check_search_cover(&p, &pruned, true).expect("pruned allowed");
        assert_eq!(
            pleaves,
            vec![SearchLeaf {
                chosen_nodes: vec![0],
                complete: false,
            }]
        );

        // Tamper: bogus cycle [0, 2] (node 2 does not read class 0).
        let mut bad_cycle = valid.clone();
        bad_cycle.cycle_nodes = vec![0, 2];
        assert_eq!(
            check_search_cover(&p, &bad_cycle, false),
            Err(SearchRejected {
                at: 0,
                fault: SearchFault::Cycle,
            })
        );

        // Tamper: truncated tree.
        let mut short = valid;
        short.nodes.pop();
        assert_eq!(
            check_search_cover(&p, &short, false),
            Err(SearchRejected {
                at: 8,
                fault: SearchFault::Tree,
            })
        );
    }
}
