---
title: E-graph fusion and MILP extraction
description: Walk through typed e-graph saturation in rime-algebra, physics-bounded roofline pricing, in-process HiGHS MILP solving, and Lean-proved primal/dual certificate checking.
---

Fixed compiler pass orders trap compilers in local minima whenever two rewrites interact or compete for shared memory and register pressure. Stage 2 (`rime-algebra`, `rime-highs`, `rime-fusion`) decouples rewrite exploration from global selection: saturate all legal rewrites first, price candidates with exact hardware floors, solve DAG extraction globally, and verify the result in Lean-proved Rust.

For the full theory behind greedy failure modes and primal/dual certificates, read [E-graphs, MILP, and optimality certificates](/guides/egraph-milp-optimality/).

## 1. Typed e-graph saturation (`rime-algebra`)

`rime-algebra` runs a typed relational e-graph in `#![forbid(unsafe_code)]` Rust with parallel saturation across `rayon` threads (`engine::Saturation`).

- Nodes carry tensor shapes, dtypes, and sharding metadata from `rime-canon::region`, checked by JAX shape rules (`broadcast2`, `dot_shape`, `reshape_shape`, and `type_term_dag`, all Level 1 Lean-proved on the extracted Rust).
- Online walk decoupling (`derive_rules.rs`) rewrites multi-pass reductions like softmax (a max pass followed by an exponential-sum pass) into one-pass online recurrences that rescale the running sum whenever the maximum grows.
- Rewrites emit replayable certificates validated by `validate::replay::check_cert` (proved sound in `Rime.Algebra.check_cert_sound`) and can export SMT-LIB2 proofs (`smt_cert`).

<!-- ILLUSTRATION: Online Walk Decoupling Step-by-Step in the E-Graph - Visual rewrite trace transforming a two-pass max + sum(exp(x - m)) DAG into a fused one-pass scan carrying (m, s) inside an e-class while sharing the input tensor leaf. -->

## 2. Physics-bounded pricing and exact summation (`rime-facts`)

Candidate operators are priced against `TargetSpec` in `rime-facts::work` (`Work`, `Rates`, `Chain`):

- `parallel_chains` and `followed_chains` compose concurrent and sequential hardware pipe costs (tensor cores, L2, DRAM, TMA copies, barriers), while `kept_chains` drops strictly dominated chains.
- `ExactSum` accumulates floating-point terms as a 34-limb count of $2^{-1074}$ rounded once to nearest-even, proved permutation-invariant and monotone in `Rime.Facts.Exact` so objective sums never drift with traversal order.
- `ResidualCalibrator` layers a bounded GBDT residual over 23 dimensionless physics ratios on top of the exact roofline floor, serialized via a Lean-proved bit-exact byte codec (`Rime.Facts.Bytes.calibrator_bytes_round_trip`). See [Physics-bounded cost model and calibration](/guides/cost-model-calibration/) for details.

## 3. Shared HLO/StableHLO fusion (`rime-fusion`)

`rime-fusion` (`#![forbid(unsafe_code)]`) adapts both Stage 5 (`HloComputation` over `rime-xla`) and Stage 6 (`rime_pjrt::program::Body`) into one `Graph` IR. It matches fusible product and row-hook patterns, prices DRAM and launch-overhead savings against unfused execution with `rime-facts`, checks target legality with `rime-ptx` planners, and returns disjoint `RewritePlan` replacements.

## 4. Untrusted HiGHS solver plus Lean-proved optimality checkers

Extracting a minimum-cost DAG from an e-graph with shared subexpressions is formulated as a sparse CSR mixed-integer linear program (`extract::exact::build_milp_base`, `milp::session`).

- `rime-highs` links MIT-licensed HiGHS statically via `build.rs` and solves the MILP in process.
- HiGHS sits completely outside Rime's trusted computing base. Every solver proposal and every cached verdict (`RIMEMLP1`) must pass `validate::choice::check_choice` before acceptance:

```rust
use rime_algebra::validate::choice::{Choice, ChoiceProblem, check_choice};

// Returns Ok(price) only when every root is selected, every taken class picks
// its own node, dependencies are acyclic, no-good cuts hold, and the exact
// 34-limb rounded objective matches.
let verified_price = check_choice(&problem, &proposed_choice)?;
```

To certify global optimality, `extract::cert` constructs a `BranchCert` per lexicographic objective level and verifies it through `validate::optimal::check_optimal` (Level 1 Lean-proved on extracted Rust). Each leaf of `BranchCert` either violates a linear constraint or provides scaled integer Lagrangian multipliers proving every feasible rooted choice in that subtree costs at least as much as the incumbent. If the certification budget expires before closing the dual gap (`CertOutcome::Incomplete`), Rime keeps the faster valid schedule (`certified_global = false`) instead of downgrading it.

## 5. Run the tests and Lean proofs

```sh
cargo test --manifest-path rust/Cargo.toml -p rime-algebra --release
sh tools/aeneas_lean.sh
```

See [Verification and checks](/guides/verification/) for the full Level 1 / Level 2 / Level 3 breakdown.
