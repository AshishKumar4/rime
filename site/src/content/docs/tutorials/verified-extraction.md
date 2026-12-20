---
title: E-graph fusion and MILP extraction
description: How rime-algebra saturates typed region graphs, solves DAG extraction with HiGHS, and checks every solution with validate::choice::check_choice.
---

Fixed compiler pass orders often miss fusions when two rewrites interact or compete for shared memory. Stage 2 of Rime (`rime-algebra` and `rime-highs`) uses equality saturation and MILP extraction instead, with a mechanical checker on every solver output.

## 1. Typed e-graph saturation

`rime-algebra` runs a typed e-graph in safe Rust (`#![forbid(unsafe_code)]`), saturating rewrites across `rayon` worker threads (`engine::Saturation`). Each rule records proof tracks (`proofs::tracks`, `proofs::transfer`) and can emit SMT-LIB2 certificates (`smt_cert`).

Because e-graph nodes keep tensor shapes, dtypes, and sharding annotations from `rime-canon::region`, rewrites preserve types and layouts.

## 2. Roofline pricing from `rime-facts`

Each candidate operator is priced from `rime-facts::work` (`Work`, `Rates`, `Chain`) against the target architecture (`TargetSpec`):

- `parallel_chains` and `followed_chains` combine concurrent and sequential hardware pipe work (compute, L2, DRAM, TMA copies, barriers).
- `kept_chains` drops strictly dominated work chains while keeping Pareto-optimal bottlenecks.

## 3. HiGHS solver plus extraction checker

Extracting the minimum-cost DAG from an e-graph with shared subexpressions is formulated as a mixed-integer linear program (`milp::session`).

- `rime-highs` links MIT-licensed HiGHS statically via `build.rs` and solves the MILP in process.
- `rime-algebra` treats every HiGHS result as untrusted. Before Rime accepts an extraction or replays a cached verdict (`RIMEMLP1`), the proposal must pass `validate::choice::check_choice(&problem, &choice)`.

```rust
use rime_algebra::validate::choice::{Choice, ChoiceProblem, check_choice};

// Returns Ok(price) only when the selection is feasible, acyclic,
// well-typed, and matches the canonical objective value.
let verified_price = check_choice(&problem, &proposed_choice)?;
```

If a solver bug or corrupt cache entry proposes an infeasible, cyclic, or mispriced DAG, `check_choice` rejects it with a `ChoiceRejected` error.

## 4. Running the checks

```sh
cargo test --manifest-path rust/Cargo.toml -p rime-algebra --release
sh tools/aeneas_lean.sh
```

See [Verification and checks](/guides/verification/) for what the Lean 4, Verus, Kani, and Miri scripts cover.
