---
title: Architecture & crate boundaries
description: How Rime partitions safe verified compiler crates from audited OS, solver, and XLA FFI seams.
---

Rime enforces strict safety and trust boundaries across its Rust workspace (`rust/Cargo.toml`). Compiler logic stays in `#![forbid(unsafe_code)]` crates with zero CUDA or Python dependencies, while OS, C++, and FFI interactions live in small leaf crates audited by Miri and compile-time header checks.

## Workspace layout

```text
rust/
├── Cargo.toml
├── crates/
│   ├── rime-facts/      #!forbid(unsafe_code) + Lean 4
│   ├── rime-canon/      #!forbid(unsafe_code) + Lean 4
│   ├── rime-algebra/    #!forbid(unsafe_code) + Lean 4
│   ├── rime-ptx/        #!forbid(unsafe_code)
│   ├── rime-fs/         Audited handle-relative OS I/O + Miri
│   ├── rime-highs/      Audited static MIT HiGHS C-API adapter
│   ├── rime-ffi/        Audited XLA FFI v0.5 runtime & .rimekb bundles + Miri
│   ├── rime-xla/        Audited C99/C++17 static librime_xla.a XLA:GPU bridge + Miri
│   └── rime-py/         Thin PyO3 abi3-py312 bridge (_rime)
└── lean/
    ├── Generated/       Charon + Aeneas extracted Lean (checked byte for byte)
    └── Rime/            Handwritten proofs + Rime/Audit.lean
```

## Core compiler crates (`#![forbid(unsafe_code)]`)

- **`rime-facts`:** Single source of truth for `TargetSm` (`sm_75` through `sm_121a`, TPU `v2` through `7x`), SKU catalogs with explicit provenance, `nvgpu-lean` fact reconciliation, and the `Work`/`Rates`/`Chain` roofline pricing model. Target parsing never silently promotes `sm_90` to `sm_90a` or maps unknown compute capabilities to another chip.
- **`rime-canon`:** `O(V + E + B)` graph canonicalization, BLAKE3 Merkle hashing, versioned Region DAG IR, and strictly disjoint `SemanticKey`, `TargetArtifactKey`, and `LocalExecKey` identities.
- **`rime-algebra`:** Native parallel typed e-graph (`rayon`), algebraic proof tracks, SMT-LIB2 certificate export, MILP session formulation, binary derivation store (`RIMEDER1`, `RIMEMLP1`), and Lean-verified `validate::choice::check_choice`.
- **`rime-ptx`:** Pure-Rust PTX emission, isolated `ptxas` assembly with binary fingerprinting, and native ELF64 CUBIN/SASS inspection. Compiles identically on Linux, macOS, and Windows with zero CUDA SDK linkage.

## Audited leaf boundaries

- **`rime-fs`:** Root-anchored, handle-relative filesystem I/O (`openat`/`fstatat`/`renameat` on Unix; `NtCreateFile`/`NtSetInformationFile` on Windows) that never follows symlinks, enforces explicit read size caps, and publishes files atomically via private temp directories.
- **`rime-highs`:** Builds pinned MIT HiGHS statically in `build.rs` (`BUILD_SHARED_EXTRAS_LIB=OFF`, zero `dlopen`, zero `libclang`) and verifies C-API prototypes against `highs_c_api.h` at compile time. Outputs are untrusted proposals validated by `rime-algebra`.
- **`rime-ffi`:** Pure-Rust XLA FFI v0.5 runtime, `KernelBundle` (`.rimekb`) wire codec, and verified `ImageRegistry` with zero compile-time CUDA or `jaxlib` linkage.
- **`rime-xla`:** Static C99/C++17 archive (`librime_xla.a`) exposing `RimeCompositeRewriter` and the thunk wire codec so XLA:GPU can call Rime directly in process, verified under Miri.
- **`rime-py`:** Thin PyO3 `abi3-py312` Python module (`_rime`) exposing Rime to Python hosts such as Dew.
