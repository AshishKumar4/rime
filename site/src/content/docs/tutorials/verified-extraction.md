---
title: Verified e-graph & MILP extraction
description: How rime-algebra saturates typed region graphs, solves exact DAG extraction with untrusted HiGHS, and checks every solution with Lean-proved validate::choice::check_choice.
---

Traditional ML compilers apply rewrite passes in a fixed heuristic order. When one fusion unlocks another or two fusions compete for shared memory, fixed pass orders miss faster schedules or fall back to unfused elementwise kernels.

Stage 2 of Rime (`rime-algebra` + `rime-highs`) replaces fixed pass ordering with equality saturation and exact MILP extraction behind a formally verified validator.

## 1. Typed relational e-graph saturation

`rime-algebra` builds a typed e-graph directly in safe Rust (`#![forbid(unsafe_code)]`), saturating rewrites across `rayon` worker threads (`engine::Saturation`). Every rule carries algebraic proof tracks (`proofs::tracks`, `proofs::transfer`) and single-source-of-truth SMT-LIB2 certificate generation (`smt_cert`).

Because e-graph nodes keep explicit tensor shapes, dtypes, and sharding/mesh annotations from `rime-canon::region`, rules never produce ill-typed or layout-broken expressions.

## 2. Roofline pricing from `rime-facts`

Each candidate operator node is priced from `rime-facts::work` (`Work`, `Rates`, `Chain`) against the exact target architecture (`TargetSpec`):

- `parallel_chains` and `followed_chains` combine concurrent and sequential hardware pipe work (compute, L2, DRAM, TMA copies, barriers).
- `kept_chains` prunes strictly dominated work chains while preserving Pareto-optimal bottlenecks.
- All arithmetic divisions in the pricing core are proved free of division by zero in Lean 4 (`Rime.Facts.Agree`, `Division.exact` / `Division.strict`).

## 3. Untrusted HiGHS oracle + Lean-verified checker

Extracting the minimum-cost DAG from an e-graph with shared subexpressions is formulated as a mixed-integer linear program (`milp::session`).

- `rime-highs` links MIT-licensed HiGHS statically via `build.rs` (zero `dlopen`, compile-time verification against `highs_c_api.h`) and solves the MILP in process.
- Because a C++ solver sits outside the `#![forbid(unsafe_code)]` core, `rime-algebra` treats every HiGHS result as an **untrusted proposal**.
- Before Rime accepts any extraction or replays a cached verdict (`RIMEMLP1`), the proposal must pass `validate::choice::check_choice(&problem, &choice)`.

```rust
use rime_algebra::validate::choice::{Choice, ChoiceProblem, check_choice};

// check_choice is extracted by Aeneas into Lean 4 and proved sound:
// if it returns Ok(price), the selection is primal-feasible, acyclic,
// type-valid, and matches the exact canonical objective value.
let verified_price = check_choice(&problem, &proposed_choice)?;
```

If an external solver bug or corrupted cache file proposes an infeasible, cyclic, or mispriced DAG, `check_choice` rejects it with a typed `ChoiceRejected` error.

## 4. Verifying the extraction checker yourself

Run the Aeneas extraction check and Lean 4 proof audit across `RimeFacts`, `RimeCanon`, and `RimeAlgebra`:

```sh
sh tools/aeneas_lean.sh
```

See [Formal verification (Lean 4, Kani, Miri)](/guides/verification/) for what `Rime.Audit` enforces on every build.
