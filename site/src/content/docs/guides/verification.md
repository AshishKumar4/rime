---
title: Formal verification (Lean 4, Kani, Miri)
description: How Rime verifies its shipping Rust compiler core using Charon, Aeneas, Lean 4 Rime.Audit, Kani bounded model checking, and Miri.
---

Rime does not maintain a separate paper model that drifts from production code. Verification runs directly against the Rust crates that ship.

## 1. Unbounded deductive proofs (Charon + Aeneas + Lean 4)

Running `sh tools/aeneas_lean.sh` performs three mechanical checks:

1. **Extraction equality:** Charon and Aeneas extract the pinned Rust items listed in `rust/lean/Generated/<Crate>/charon-args` into Lean 4. The script fails if the generated Lean differs by even one byte from what is checked into `rust/lean/Generated/`.
2. **Proof compilation:** Lake compiles all proof modules under `rust/lean/Rime/` using the pinned `lean-toolchain` and `aeneas-ieee754.patch` (modeling Rust floats directly as IEEE 754 data in `Rime.Float.Model`).
3. **`Rime.Audit` enforcement:** `rust/lean/Rime/Audit.lean` inspects every registered guarantee (`134` guarantees on `main` across `RimeFacts`, `RimeCanon`, and `RimeAlgebra`) and fails the build if:
   - a theorem is missing, uses `sorry`, or does not state a property of its extracted function;
   - any extracted crate declares an axiom (for example a function body Aeneas could not translate);
   - any guarantee depends on an axiom outside Lean's standard three (`propext`, `Classical.choice`, `Quot.sound`);
   - an extracted function reaches an external model not explicitly listed in its guarantee's `trusts` set;
   - a floating-point division bypasses the `[Division]` interpretation or lacks a proved `<f>.agree` theorem linking `Division.exact` (IEEE division) to `Division.strict` (which fails on zero divisors), guaranteeing zero division by zero.

## Explicit trust assumptions

`Rime/Audit.lean` documents every remaining assumption explicitly:

- Aeneas's standard library (`Aeneas.Std`), the IEEE 754 float model (`Rime.Float.Model`), and the small audited external models listed per guarantee (`FunsExternal.lean`, `TypesExternal.lean`).
- Memory allocation succeeding below Rust's `isize::MAX` layout limit (chain-list guarantees prove `ChainsFit` explicitly).
- Rust module privacy invariants on opaque types (`Rate`, `Divisor`, `PricedTarget`) whose constructors each carry their own audited guarantee.
- External solver `rime-highs` is **not** trusted for correctness: its outputs must pass Lean-proved `validate::choice::check_choice`.

## 2. Bounded model checking (Kani)

`tools/kani.sh` runs pinned `cargo kani` harnesses (`v0.68.0`) over framing codecs, bounds checks, and Rust edge cases across the workspace, using `#[kani::stub]` for sub-functions already proved unbounded in Lean:

```sh
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts --locked
```

## 3. Undefined-behavior verification (Miri)

`tools/miri.sh` runs Miri across the audited unsafe boundaries (`rime-ffi`, `rime-fs`) to verify pointer provenance, alignment, aliasing, and zero-initialized ABI padding:

```sh
sh tools/miri.sh
```
