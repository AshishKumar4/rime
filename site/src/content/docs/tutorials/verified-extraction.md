---
title: E-graph fusion and MILP extraction
description: How rime-algebra saturates typed region graphs, rime-fusion shares HLO/StableHLO fusion across Stages 5 and 6, and Lean-proved validators check untrusted HiGHS MILP outputs.
---

Fixed compiler pass orders miss fusions when rewrites interact or compete for shared memory and register pressure. Stage 2 (`rime-algebra`, `rime-highs`, `rime-fusion`) separates rewrite discovery from global DAG selection, using equality saturation and MILP extraction guarded by Lean-proved validators.

## 1. Typed e-graph saturation (`rime-algebra`)

`rime-algebra` implements a typed relational e-graph in safe Rust (`#![forbid(unsafe_code)]`) with parallel saturation across `rayon` threads (`engine::Saturation`).

- Nodes carry tensor shapes, dtypes, and sharding metadata from `rime-canon::region`, so rewrite rules preserve JAX shape and dtype rules (`broadcast2`, `dot_shape`, `reshape_shape`, and `type_term_dag` are all verified in Lean 4 against JAX's shape rules).
- Online walk decoupling (`derive_rules.rs`) rewrites multi-pass reductions like softmax (a max pass followed by an exponential-sum pass) into one-pass online recurrences that rescale the running sum whenever the maximum grows.
- Rewrites emit replayable certificates checked by `validate::replay::check_cert` (proved sound in `Rime.Algebra.check_cert_sound`) and can export SMT-LIB2 proofs (`smt_cert`).

## 2. Roofline pricing and GBDT residual calibration (`rime-facts`)

Candidate operators are priced against `TargetSpec` in `rime-facts::work` (`Work`, `Rates`, `Chain`):

- `parallel_chains` and `followed_chains` compose concurrent and sequential hardware pipe costs (tensor cores, L2, DRAM, TMA copies, barriers).
- `kept_chains` prunes strictly dominated chains while preserving Pareto-optimal bottlenecks.
- `ExactSum` accumulates floating-point terms as a 34-limb count of `2^-1074` rounded once to nearest-even (proved permutation-invariant and monotone in `Rime.Facts.Exact`).
- A residual GBDT calibrator adjusts roofline prices from measured launches, evaluates held-out groups, and serializes via a Lean-proved bit-exact byte codec (`Rime.Facts.Bytes.calibrator_bytes_round_trip`).

## 3. Shared HLO/StableHLO fusion (`rime-fusion`)

`rime-fusion` (`#![forbid(unsafe_code)]`) adapts both Stage 5 (`HloComputation` over `rime-xla`) and Stage 6 (`rime_pjrt::program::Body`) into one `Graph` IR. It recognizes fusible product and row-hook patterns, prices DRAM and launch-overhead savings against unfused execution with `rime-facts`, verifies target legality with `rime-ptx` planners, and returns disjoint `RewritePlan` replacements.

## 4. Untrusted HiGHS solver plus Lean-proved checkers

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

For branch-and-bound optimality proofs, `validate::optimal::check_optimal` and `validate::search::check_search_cover` verify that no feasible rooted choice prices strictly lower in exact arithmetic. Any solver bug or corrupted cache entry fails closed with `ChoiceRejected`.

## 5. Run the tests and Lean proofs

```sh
cargo test --manifest-path rust/Cargo.toml -p rime-algebra --release
sh tools/aeneas_lean.sh
```

See [Verification and checks](/guides/verification/) for what the Lean 4, Verus, Kani, and Miri gates prove.
