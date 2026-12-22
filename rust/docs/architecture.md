# Rime Architecture and Stage 6 Boundary

Rime is a formally verified GPU compiler written in Rust. Its core compiler crates forbid `unsafe` code (`#![forbid(unsafe_code)]`) and carry machine-checked Lean 4 proofs extracted directly from the shipping Rust via Charon and Aeneas. Its unsafe FFI, runtime, and filesystem boundaries carry unbounded Verus SMT proofs, Miri checks, and explicit trust-surface audits.

## Crate Boundaries

The workspace (`rust/Cargo.toml`) separates pure compiler logic from narrow system boundaries:

| Crate | Safety layer | Verification | Role |
|---|---|---|---|
| `rime-facts` | `#![forbid(unsafe_code)]` | Lean 4 (`Rime.Audit`), Kani | Explicit `TargetSm` identity, SKU catalogs with provenance, `nvgpu-lean` reconciliation, exact roofline `Work`/`Rates`/`Chain` pricing, GBDT calibration with canonical bytes and held-out reports |
| `rime-canon` | `#![forbid(unsafe_code)]` | Lean 4 (`Rime.Audit`), Kani | Graph canonicalization in `O(V + E + B + Σ d log d)` (nodes, edges, payload bytes, and a sort of each unordered container's `d` children; linear without them), Merkle hashing, typed Region DAG IR, disjoint `SemanticKey`, `TargetArtifactKey`, and `LocalExecKey`; proved, unless two hashed streams collide: equal digests are of one structure, and equal recipe keys of recipes that state the same (named entries in any order, device limits as a set, other lists in order) |
| `rime-algebra` | `#![forbid(unsafe_code)]` | Lean 4 (`Rime.Audit`), Verus (39 proofs), Kani | Typed relational e-graph, parallel saturation, single-source `RuleTable` replay certification, MILP formulation, Lean-proved `check_choice` and `check_optimal` validators, Verus-proved remat peak memory |
| `rime-ptx` | `#![forbid(unsafe_code)]` | Lean 4 (Stage 4), `ptxas`/`nvdisasm` | Pure-Rust PTX emission, isolated `ptxas` assembly, ELF64 CUBIN/SASS inspection |
| `rime-xla` | Safe core + audited `c_api_abi` | Lean 4 (`Rime.Xla`), Verus (38 proofs), Miri | Static `librime_xla.a` library and C99/C++17 binary wire codec (`RXPL`/`RXPR`/`RXCK`/`RXKR`) for XLA:GPU integration |
| `rime-ffi` | Audited FFI boundary | Verus (106 proofs), Miri, Spock | XLA FFI v0.5 handlers, `.rimekb` kernel bundle codec, verified `ImageRegistry`, zero compile-time CUDA linkage |
| `rime-highs` | Audited FFI boundary | Verus (66 proofs), C++17 `static_assert` | Static MIT HiGHS C-API solver wrapper; every solver output is untrusted and validated by `rime-algebra` |
| `rime-fs` | Audited OS boundary | Verus (112 proofs), Miri, Spock | Root-anchored, handle-relative no-follow I/O, bounded reads, atomic rename publication, Windows DACL policy preservation |
| `rime-py` | PyO3 `abi3-py312` bridge | Integration tests | Exposes compiled `_rime` to Python with zero CUDA or `jaxlib` linkage |

Stage 3 adds `rime-schedule` (`#![forbid(unsafe_code)]` + Lean 4 deadlock-free async/TMA/tcgen05 schedule IR) alongside Stage 4 `rime-ptx::codegen`.

## Verification Layers

CI runs the first two and Miri on every change; Kani and Spock are run by hand:

1. **Unbounded deductive proofs in Lean 4 (`tools/aeneas_lean.sh`).** Charon and Aeneas extract `rime-facts`, `rime-canon`, `rime-algebra`, `rime-schedule`, `rime-ptx`, and `rime-xla` into `rust/lean/Generated/`. `Rime.Audit` checks 244 guarantees with zero `sorry`, no axioms beyond Lean's `propext`, `Classical.choice`, and `Quot.sound`, exact external-model inventories, and strict zero-divisor agreement.
2. **Unbounded SMT proofs in Verus (`tools/verus.sh`).** Five harnesses (`rime_xla_c_api`, `rime_ffi_abi`, `rime_highs_abi`, `rime_fs_abi`, `rime_remat_live`) directly include production Rust modules with zero shadow models. `rust/verus/TRUST_SURFACE.json` pins every harness source file and the 78 functions that must be verified; they discharge 361 proof obligations over 12 audited `external_body` primitives and 0 `assume_specification` entries.
3. **UB detection and bounded model checking (`tools/miri.sh`, `tools/kani.sh`).** Miri checks pointer provenance, alignment, and padding initialization across `rime-xla`, `rime-ffi`, and `rime-fs`. Kani harnesses in the compiler crates and `rime-ffi` check bounded framing and arithmetic invariants; no workflow runs them.
4. **Concurrent protocol model checking (`rust/spock/`).** Spock state-machine models and syscall trace replay check multi-process atomic publish, cache locking, and crash-mid-write recovery, with `spock check`; no workflow runs them.

## Standalone Packaging Artifacts

Rime ships two independent, reproducible artifacts from `rust/packaging/`:

1. **Python wheel (`rime-<version>-cp312-abi3-<platform>.whl`).** Built by `python3 rust/packaging/release.py wheel`. Packages package-private `rime/_rime.abi3.so` (zero top-level filename collision with `dewml`), `rime/_rime.pyi`, the standalone `rime` package wrapper (zero Dew imports), Apache-2.0 and HiGHS MIT license notices with Metadata 2.4 `License-File` entries, verified binary ABI/GLIBC/architecture checks, PEP 427 `RECORD` SHA-256 hashes, and PEP 658 `.metadata` sidecars for `pypi.dewml.dev`.
2. **Bzlmod static archive (`rime_xla-<version>-<triple>.tar.gz`).** Built by `python3 rust/packaging/release.py xla-archive` using templates in `rust/crates/rime-xla/bzlmod/`. Packages `MODULE.bazel`, `BUILD.bazel`, `lib/librime_xla.a`, `include/rime_xla.h`, `include/rime_xla_wire.hpp`, and Apache-2.0 `LICENSE`, verifying target architecture and exported C ABI symbols before atomic publication of the archive, SHA-256, and Bazel SRI integrity sidecars.

## Stage 5: In-Process XLA:GPU Integration

In Stage 5, `librime_xla.a` links directly into XLA:GPU through two narrow seams:

1. **HLO composite lowering (`RimeCompositeRewriter`).** Frontends emit `stablehlo.composite` ops named `"rime.<family>"` whose decomposition is the portable reference lowering. Single-device and explicitly local multi-GPU SPMD composites survive pre-SPMD inlining. After SPMD partitioning, `RimeCompositeRewriter` sends each composite (and legal surrounding epilogues) to `rime_xla_plan_region`. Accepted regions become layout-constrained `"__rime$kernel"` custom calls with explicit `output_to_operand_aliasing`. Declined regions stay intact for the immediately following `CallInliner`.
2. **Native thunk folding (`EmitRimeNativeCustomCall`).** After `LayoutAssignment` and `BufferAssignment`, the `"__rime$kernel"` handler verifies exact slice equality for aliases, rejects partial overlaps, calls `rime_xla_compile_kernel`, and emits a native `xla::gpu::CustomKernelThunk`. Identical kernel payloads deduplicate automatically in `GpuExecutableProto::thunk_payloads`.

## Stage 6: Standalone Verified GPU Compiler and Runtime

Stage 6 extends the same verified core into a standalone GPU compiler and runtime for engineers and AI agents without requiring XLA:

1. **Graph frontend (`rime-ir` / StableHLO ingestion).** Parse StableHLO or direct Rust/Python `RegionBuilder` graphs into canonical `rime-canon` DAGs with explicit shape, dtype, layout, and sharding contracts.
2. **Verified optimization and memory planning.** Run `rime-algebra` e-graph saturation, `rime-facts` roofline pricing, and Lean-checked MILP extraction (`validate::choice`, `validate::optimal`), followed by a verified whole-graph buffer liveness and static memory planner that replaces XLA's `BufferAssignment`.
3. **Schedule and code generation.** Lower fused regions through Stage 3 `rime-schedule` (deadlock-free async/TMA/tcgen05 rings) and Stage 4 `rime-ptx` into verified PTX/CUBIN bundles (`.rimekb`) validated on `nvgpu-lean` before hardware runs.
4. **Standalone execution runtime (`rime-runtime`).** Load verified `.rimekb` bundles via `rime-ffi`'s `ImageRegistry`, bind buffer allocations with Verus-checked alias and geometry guards, and execute streams and CUDA Graphs directly over the CUDA Driver API (`dlopen("libcuda.so.1")`, zero compile-time CUDA linkage).
