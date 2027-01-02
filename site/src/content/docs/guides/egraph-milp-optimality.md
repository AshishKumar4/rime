---
title: "E-graphs, MILP, and optimality certificates"
description: Why greedy pass pipelines trap compilers in local minima, how rime-algebra equality saturation explores rewrites globally, and how Lean-proved primal and dual certificates verify untrusted HiGHS MILP outputs.
---

Conventional tensor compilers run a fixed sequence of passes: algebraic simplification, layout selection, fusion, then rematerialization. Each pass makes locally reasonable decisions without seeing the downstream consequences on shared memory, register pressure, or global memory traffic. `rime-algebra` replaces fixed pass ordering with equality saturation, global DAG extraction via HiGHS MILP, and machine-checked primal and dual optimality certificates.

## Why greedy compilers get trapped in local minima

Consider a transformer block fragment: a residual add, RMSNorm, a linear projection, and a gated SwiGLU activation, with a skip tensor also consumed later in the backward pass.

A greedy pass inspects one adjacent pair at a time:

1. **Myopic fusion blows on-chip storage or forces a massive copy elsewhere.** Fusing the residual add and norm greedily with an upstream producer can push per-CTA shared memory or registers over the SM's budget, forcing local-memory spills or dropping occupancy in half. Worse, fusing two ops early can lock a tensor into a layout or lifetime that forces a 2 GiB global-memory copy or recomputation on a downstream consumer that never got to vote.
2. **Phase ordering hides multi-step rewrites.** Turning a two-pass softmax (`max`, then `sum(exp(x - m))`) into a one-pass online recurrence (`m' = max(m, x)`, `s' = s * exp(m - m') + exp(x - m')`), or pulling a per-row norm scalar through a linear sum before absorbing it into a GEMM epilogue, requires passing through an intermediate expression that looks *more* expensive on its own. A hill-climbing rewriter stops before the second rule fires and cancels the cost.
3. **Tree extractors double-count shared tensors.** A naive bottom-up dynamic program prices every child of a node independently. When one normalized activation feeds both QKV projections and a router, a tree extractor prices the norm twice and picks an inferior plan that recomputes or duplicates work instead of sharing one buffer.

<!-- ILLUSTRATION: Greedy Local Minimum vs Global DAG Extraction - Side-by-side comparison of a greedy pass fusing Op A+B (blowing shared memory or forcing a 2 GiB global materialization copy on downstream Op C) versus global MILP extraction fusing B+C and keeping intermediates in SRAM with zero spill. -->

## How `rime-algebra` holds exponentially many plans at once

Instead of destructively mutating one AST in a fixed pass order, `rime-algebra` (`#![forbid(unsafe_code)]`) builds a **typed relational e-graph** (`egraph::driver`, `egraph::ematch`, `engine::Saturation`).

- **Equivalence classes (`e-classes`):** each e-class holds all mathematically equivalent ways to compute one tensor value (different algebraic factorizations, online-walk scans, fusion boundaries, layout choices, or rematerialization splits), sharing common subexpressions across classes. Because each choice multiplies independently across e-classes, a compact e-graph with thousands of nodes represents exponentially many complete execution DAGs simultaneously.
- **Typed rules and static join plans:** rewrite rules compile into integer-indexed semi-naive relational joins that respect tensor shapes, dtypes, and sharding contracts from `rime-canon::region`. Rules never rewrite across `Protected` numerical error-free transforms or alter precision policies.
- **Deterministic saturation bounds:** saturation stops at structural limits derived from the region's size, never a wall-clock timeout. The same input graph produces the exact same e-graph on any machine.
- **Replayable rewrite proofs:** every union in the e-graph records its concrete justification (`egraph::proof`, `proofs::tracks`), checked by the extracted validator `validate::replay::check_cert` (proved sound in `Rime.Algebra.check_cert_sound`).

<!-- ILLUSTRATION: E-Graph Equivalence Cloud to Compact DAG - Interactive e-class diagram showing how a single e-graph stores exponentially many equivalent softmax, norm, and projection rewrites (including a temporarily costlier intermediate form) without duplicating shared subtrees. -->

## Why HiGHS sits outside the trusted base

Once the e-graph saturates, selecting the cheapest valid **DAG** (where shared e-classes are paid for once, every chosen node's dependencies are satisfied, and no dependency cycle is picked) is NP-hard.

`rime-algebra::extract::exact` first runs a pure-Rust multi-level branch-and-bound solver for small regions. When a region exceeds the pure-Rust search budget, `build_milp_base` emits a sparse CSR mixed-integer linear program and hands it in process to MIT-licensed HiGHS (`rime-highs`).

HiGHS is roughly 150,000 lines of high-performance C++. Formally verifying a full branch-and-cut MILP solver in Lean 4 is unnecessary because **verifying a solution and its dual proof is orders of magnitude simpler than finding them**:

1. **Primal feasibility (`validate::choice::check_choice`, `O(|V| + |E|)`):** takes the solver's proposed selection `Choice` and checks in linear time over the graph that every root class is chosen, every taken class picks a valid member node, every child class read by a chosen node is taken and strictly ranked below it (acyclic DAG), no forbidden no-good cut is violated, and every cost component sums in exact 34-limb arithmetic (`ExactSum`) to the reported lexicographic objective.
2. **Global optimality (`validate::optimal::check_optimal` and `validate::search::check_search_cover`):** proves that *no* rooted feasible acyclic DAG in the entire search space is strictly cheaper than the chosen plan over the modeled lexicographic objective. `extract::cert` constructs a `BranchCert` per objective level: a preorder split tree (`CertNode::Split(m)`) partitioning the search space by fixing node `m` taken or untaken. Every leaf closes its partition in one of two ways:
   - `CertNode::Infeasible(row)`: exhibits a problem constraint (`AtMostOne`, `Root`, `Closure`, `Cut`, `Cycle`, `PinPiece`, or `PinPeak`) that the branch's fixings already violate.
   - `CertNode::Bound(LeafBound)`: supplies scaled integer weights and Lagrangian dual multipliers (`pieces`, `peaks`, `duals` over $2^{\text{scale}}$) whose exact `ExactSum` linear combination proves every feasible DAG in that leaf costs at least as much as the incumbent at that level.

Checking each leaf inspects only the cited rows and edges (`O(|E|)` work per checked leaf in exact integer/34-limb arithmetic). Both `check_choice` and `check_optimal` live in `#![forbid(unsafe_code)]` Rust, extract directly to Lean 4 via Charon and Aeneas, and are proved sound in `Rime.Algebra.check_choice_sound` and `Rime.Algebra.check_optimal_sound` with zero `sorry` and standard Lean axioms only. Nothing HiGHS computes is trusted except the finite integers in its primal choice and dual certificate.

<!-- ILLUSTRATION: Untrusted HiGHS Oracle + Lean-Proved Primal/Dual Certificate Gate - Pipeline diagram showing 150k-LOC untrusted HiGHS C++ proposing a primal DAG and scaled integer Lagrangian duals, checked in O(|E|) exact 34-limb arithmetic by Aeneas-extracted check_choice and check_optimal, with fast uncertified incumbents never downgraded on budget timeout. -->

## Never downgrading a faster uncertified schedule

In real compilation, a large MILP can hit its branch-and-bound proof budget before closing the last dual gap, or an earlier objective level can pin a term outside the linear certificate row language. `extract::cert::CertOutcome` distinguishes four explicit outcomes:

- `CertOutcome::Certified(BranchCert)`: `check_optimal` accepted the certificate, proving global optimality over the modeled objective and search space (`certified_global = true`).
- `CertOutcome::Suboptimal`: the certifier discovered a strictly cheaper feasible DAG, so the incumbent is replaced rather than accepted.
- `CertOutcome::Incomplete`: the incumbent passed `check_choice` (it is valid, well-typed, acyclic, and exact-costed), and no cheaper DAG was found, but the dual proof ran out of budget.
- `CertOutcome::Invalid`: malformed problem or certificate; rejected loudly.

When certification returns `Incomplete`, `MilpSession` marks `certified_global = false` and **keeps the faster feasible schedule**. Rime never downgrades a faster valid schedule to a slower one just to obtain a green optimality badge: certification strictly rules out broken or provably suboptimal plans and upgrades confidence when the dual closes.

## Next

- See how each candidate op inside the e-graph gets its physical runtime floor and learned residual in [Physics-bounded cost model and calibration](/guides/cost-model-calibration/).
- Walk through a hands-on extraction example in [E-graph fusion and MILP extraction](/tutorials/verified-extraction/).
