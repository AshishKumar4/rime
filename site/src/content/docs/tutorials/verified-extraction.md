---
title: E-graph fusion and MILP extraction
description: How rime-algebra saturates typed region graphs, solves DAG extraction with untrusted HiGHS, and certifies optimality over the modeled objective with extracted Lean-proved validators.
---

Fixed compiler pass orders and greedy heuristics miss fusions when rewrites interact or compete for shared memory and register pressure. Stage 2 (`rime-algebra`, `rime-highs`, `rime-fusion`) separates rewrite discovery from global DAG selection, pairing equality saturation and MILP extraction with Lean-proved validators extracted directly from the shipping Rust.

## 1. Typed e-graph saturation (`rime-algebra`)

`rime-algebra` runs a typed relational e-graph in `#![forbid(unsafe_code)]` Rust with parallel saturation across `rayon` threads (`engine::Saturation`).

- Nodes carry tensor shapes, dtypes, and sharding metadata from `rime-canon::region`, checked by JAX shape rules (`broadcast2`, `dot_shape`, `reshape_shape`, and `type_term_dag`, all Level 1 Lean-proved on the extracted Rust).
- Online walk decoupling (`derive_rules.rs`) rewrites multi-pass reductions like softmax (a max pass followed by an exponential-sum pass) into one-pass online recurrences that rescale the running sum whenever the maximum grows.
- Rewrites emit replayable certificates validated by `validate::replay::check_cert` (proved sound in `Rime.Algebra.check_cert_sound`) and can export SMT-LIB2 proofs (`smt_cert`).

## 2. Roofline pricing and exact summation (`rime-facts`)

Candidate operators are priced against `TargetSpec` in `rime-facts::work` (`Work`, `Rates`, `Chain`):

- `parallel_chains` and `followed_chains` compose concurrent and sequential hardware pipe costs (tensor cores, L2, DRAM, TMA copies, barriers), while `kept_chains` drops strictly dominated chains.
- `ExactSum` accumulates floating-point terms as a 34-limb count of `2^-1074` rounded once to nearest-even, proved permutation-invariant and monotone in `Rime.Facts.Exact` so objective sums never drift with traversal order.
- A residual GBDT calibrator adjusts roofline prices from measured launches, evaluates held-out groups, and serializes via a Lean-proved bit-exact byte codec (`Rime.Facts.Bytes.calibrator_bytes_round_trip`).

## 3. Shared HLO/StableHLO fusion (`rime-fusion`)

`rime-fusion` (`#![forbid(unsafe_code)]`) adapts both Stage 5 (`HloComputation` over `rime-xla`) and Stage 6 (`rime_pjrt::program::Body`) into one `Graph` IR. It matches fusible product and row-hook patterns, prices DRAM and launch-overhead savings against unfused execution with `rime-facts`, checks target legality with `rime-ptx` planners, and returns disjoint `RewritePlan` replacements.

## 4. Untrusted HiGHS solver plus Lean-proved optimality checkers

Extracting a minimum-cost DAG from an e-graph with shared subexpressions is formulated as a mixed-integer linear program (`milp::session`).

- `rime-highs` links MIT-licensed HiGHS statically via `build.rs` and solves the MILP in process.
- HiGHS sits completely outside Rime's trusted computing base. Every solver proposal and every cached verdict (`RIMEMLP1`) must pass `validate::choice::check_choice` before acceptance:

```rust
use rime_algebra::validate::choice::{Choice, ChoiceProblem, check_choice};

// Returns Ok(price) only when every root is selected, every taken class picks
// its own node, dependencies are acyclic, no-good cuts hold, and the exact
// rounded objective matches.
let verified_price = check_choice(&problem, &proposed_choice)?;
```

For branch-and-bound optimality proofs, `validate::optimal::check_optimal` and `validate::search::check_search_cover` (Level 1 Lean-proved on extracted Rust) verify that every rooted feasible choice in the search space prices at least as high in exact lexicographic arithmetic over the modeled objective. Any solver bug or corrupt cache entry fails closed with `ChoiceRejected`. Note that this certificate proves optimality relative to the exact modeled objective submitted to the validator, not against unmodeled hardware effects outside it.

## 5. Run the tests and Lean proofs

```sh
cargo test --manifest-path rust/Cargo.toml -p rime-algebra --release
sh tools/aeneas_lean.sh
```

See [Verification and checks](/guides/verification/) for the full Level 1 / Level 2 / Level 3 breakdown.
