---
title: Verification and checks
description: How Rime checks its Rust crates with Lean 4 proofs, Verus, Kani, and Miri.
---

Rime checks the shipping Rust code directly instead of keeping a separate specification model.

## 1. Lean 4 proofs (Charon + Aeneas)

Running `sh tools/aeneas_lean.sh` performs three checks:

1. **Extraction equality:** Charon and Aeneas extract the Rust items listed in `rust/lean/Generated/<Crate>/charon-args` into Lean 4. The script fails if the generated Lean differs from what is checked into `rust/lean/Generated/`.
2. **Proof compilation:** Lake compiles the proof modules under `rust/lean/Rime/` using the pinned `lean-toolchain` and `aeneas-ieee754.patch` (modeling Rust floats as IEEE 754 data in `Rime.Float.Model`).
3. **`Rime.Audit` check:** `rust/lean/Rime/Audit.lean` checks every registered theorem about the extracted crates (`rime-facts`, `rime-canon`, `rime-algebra`, `rime-schedule`, `rime-ptx`, `rime-xla`, and `rime-graph`), failing the build if a theorem is incomplete, introduces extra axioms outside Lean's standard three (`propext`, `Classical.choice`, `Quot.sound`), calls an unlisted external model, or bypasses the checked float-division wrapper (`Division.exact` / `Division.strict`).

## Trust assumptions

`Rime/Audit.lean` lists every remaining assumption explicitly:

- Aeneas's standard library (`Aeneas.Std`), the IEEE 754 float model (`Rime.Float.Model`), and the external models listed per guarantee (`FunsExternal.lean`, `TypesExternal.lean`).
- Memory allocation succeeding below Rust's `isize::MAX` layout limit.
- Rust module privacy invariants on opaque types (`Rate`, `Divisor`, `PricedTarget`) whose constructors are checked individually.
- `rime-highs` is outside the trusted base: every solver proposal passes through `validate::choice::check_choice`.

## 2. Verus, Kani, and Miri

- **Verus (`sh tools/verus.sh`):** Checks the unsafe boundary modules (`rime-xla`, `rime-ffi`, `rime-highs`, `rime-fs`) and the remat peak-memory evaluator (`rime-algebra`) against the trust manifest in `rust/verus/TRUST_SURFACE.json`.
- **Kani (`sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts`):** Bounded model checking over framing codecs, bounds checks, and Rust edge cases.
- **Miri (`sh tools/miri.sh`):** Checks pointer provenance, alignment, aliasing, and ABI padding across `rime-xla`, `rime-ffi`, and `rime-fs`.
