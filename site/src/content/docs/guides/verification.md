---
title: Verification and checks
description: How Rime proves its shipping Rust code using Charon/Aeneas Lean 4 extraction (384 guarantees, 3,275 theorems), Verus SMT proofs (8 harnesses, 123 functions), Kani, Miri, and Spock.
---

Rime proves properties directly over the shipping Rust implementation, with zero shadow models that can drift from production code. Four automated gates run on every CI commit, plus on-demand Spock protocol models.

## 1. Lean 4 proofs via Charon and Aeneas (`tools/aeneas_lean.sh`)

Lean 4 is a dependently typed functional language whose small proof kernel checks mathematical proofs mechanically. Charon translates Rust MIR into LLBC (Low-Level Borrow Calculus), and Aeneas extracts pure functional Lean 4 definitions from `#![forbid(unsafe_code)]` Rust using Rust's borrow rules to erase explicit heap pointers.

Running `sh tools/aeneas_lean.sh` executes three checks:

1. **Zero-drift extraction:** Charon and Aeneas re-extract every item listed in `rust/lean/Generated/<Crate>/charon-args` across eight crates (`rime-facts`, `rime-cute`, `rime-canon`, `rime-algebra`, `rime-schedule`, `rime-ptx`, `rime-xla`, `rime-graph`). CI fails if the generated Lean differs by even one line from `rust/lean/Generated/`.
2. **Proof compilation:** Lake builds all proof modules under `rust/lean/Rime/` using the pinned `lean-toolchain` (`v4.36.0`) and `aeneas-ieee754.patch` (modeling Rust floats as IEEE 754 data in `Rime.Float.Model`).
3. **`Rime.Audit` mechanical gate:** `rust/lean/Rime/Audit.lean` checks **384 registered public guarantees** supported by **3,275 theorems and lemmas**, failing the build if any guarantee is missing, uses `sorry`, depends on any axiom outside Lean's standard three (`propext`, `Classical.choice`, `Quot.sound`), allows an extracted crate to declare an axiom, reaches an unlisted external model, or bypasses the checked float-division wrapper (`Division.exact` / `Division.strict`).

What the Lean 4 proofs establish:

- **`rime-canon`:** panic-free graph canonicalization; equal digests imply isomorphic graph structure (cycles included) up to BLAKE3 collisions; exact recipe-key equivalence (`target_artifact`, `program_binding`, `rung_program`, `rung_record`, `ahead_artifact`).
- **`rime-facts`:** exact `TargetSm` round-trips, lossless dtype containment (`lossless_in_sound`), 34-limb `ExactSum` permutation invariance and monotonicity, GBDT tree bounds and bit-exact calibrator byte round-trip, and Pareto chain pricing without zero division.
- **`rime-cute`:** `Layout` `compose`, `complement`, `coalesce`, `logical_divide`, `zipped_divide`, and `logical_product` algebraic laws; `Swizzle` self-inverse involutions (`B128_ATOM32B`, `B128_ATOM64B`); `SmemStorage` non-overlapping alignment; Blackwell 128x4 block-scale bijections; `TiledCopy` collision freedom; `TiledMma` tile and TMEM column footprints; and exact bitfield agreement with `nvgpu-lean`'s `NV.Async.Wgmma.Desc.decode` and `NV.Async.Tcgen05` decoders.
- **`rime-algebra`:** JAX shape-rule equivalence (`broadcast2`, `dot_shape`, `reshape_shape`, `type_term_dag`), sound certificate replay (`check_cert_sound`), and untrusted-solver extraction/optimality soundness (`check_choice_sound`, `check_optimal_sound`, `check_search_cover_sound`).
- **`rime-schedule` and `rime-graph`:** deadlock-free async ring protocol, whole-step schedule validation, and cross-rank collective deadlock checks.
- **`rime-ptx` and `rime-xla`:** integer legality planners across GEMM, attention, recurrence, rows, and reduction; integer and floating-point instruction semantics refinement against `nvgpu-lean`'s `NV.PTX.Sem` and `NV.Num`; CFG live-interval register allocation and cut invariants (`Rime/Ptx/Opt.lean`) for `codegen/opt/`; and C99/C++17 wire codec round-trips.
- **Cross-repo end-to-end refinement (`Rime/Semantics/ElemAddEndToEnd.lean`):** composes `RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS` against `nvgpu-lean`'s `ptxas`-compiled SASS semantics with zero `sorry` for a 256-element `sm_90a` `f32` vector add kernel.

## 2. Verus SMT proofs over unsafe boundaries (`tools/verus.sh`)

Aeneas requires safe Rust, whereas FFI, C-API wrappers, POSIX I/O, and CUDA runtime boundaries necessarily use raw pointers and `unsafe` calls. Verus embeds inline `requires`/`ensures` specifications directly into Rust and discharges unbounded proof obligations via Z3.

`rust/verus/TRUST_SURFACE.json` pins **8 harnesses** that directly `#[path]`-include production modules with zero shadow models:

| Harness | Production module | Focus |
|---|---|---|
| `rime_xla_c_api.rs` | `rime-xla/src/c_api_abi.rs` | C-API request/response buffer lifecycle, non-aliasing, null-slot safety |
| `rime_ffi_abi.rs` | `rime-ffi/src/ffi_abi.rs` | XLA FFI callframe arity/tags, 64-bit GEMM bounds, buffer disjointness |
| `rime_highs_abi.rs` | `rime-highs/src/highs_abi.rs` | CSR matrix bounds, finite IEEE checks, fail-closed solver outcome mapping |
| `rime_fs_abi.rs` | `rime-fs/src/fs_abi.rs` | Path-component confinement, bounded reads, non-widening temp modes |
| `rime_remat_live.rs` | `rime-algebra/src/remat/live.rs` | Exact peak-memory liveness profile vs budget acceptance |
| `rime_pjrt_abi.rs` | `rime-pjrt/src/abi/pjrt_abi.rs` | PJRT struct sizing, field offsets, array strides, copy-range bounds |
| `rime_runtime_abi.rs` | `rime-runtime/src/runtime_abi.rs` | `DynamicWorkHeader` table offsets, VMM workspace alignment, PDL edge slices, graph binding disjointness |
| `rime_pjrt_cuda_abi.rs` | `rime-pjrt-cuda/src/cuda_abi.rs` | CUDA driver floor, PTX ISA monotonicity, collective counts, foreign device spans |

Across all 8 harnesses, Verus verifies **123 required functions** over **10** audited `external_body` primitives and **0** `assume_specification` entries.

## 3. Kani, Miri, and Spock

- **Kani (`tools/kani.sh`):** bounded model checking over framing codecs, arithmetic edge cases, and `rime-ffi` parsing invariants.
- **Miri (`tools/miri.sh`):** checks undefined behavior, pointer provenance, alignment, aliasing, and ABI padding initialization across `rime-xla`, `rime-ffi`, `rime-fs`, and `rime-pjrt`'s C API.
- **Spock (`rust/spock/`):** on-demand state-machine and syscall-trace replay models for multi-process atomic publication, cache locking, and crash-mid-write recovery.

## Explicit trust boundary (what is NOT proved)

Being clear about what verification does not cover matters as much as what it proves:

- **Compiler, assembler, and hardware:** `rustc`, LLVM, `ptxas`, the NVIDIA driver, CUDA runtime, NCCL, and physical GPU silicon sit outside the proof boundary.
- **External MILP solver:** HiGHS (`rime-highs`) is untrusted; only the Lean-proved validators (`check_choice`, `check_optimal`, `check_search_cover`) and Verus FFI bounds checks are trusted.
- **Extraction base and external models:** `Rime.Audit` trusts `Aeneas.Std`, `Rime.Float.Model`, and the explicit `FunsExternal.lean` / `TypesExternal.lean` definitions audited per guarantee, plus Rust module privacy on opaque constructors (`Rate`, `Divisor`, `PricedTarget`) and host memory allocation succeeding below `isize::MAX`.
- **Whole-compiler semantic scope:** `ElemAddEndToEnd` proves `RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS` end to end for one real `ptxas`-compiled `sm_90a` vector add kernel; complex kernel families (`gemm`, `attention`, `recurrence`, `rows`) combine Lean-proved planners, descriptors, and semantics with executed protocol/overlap audits and `nvgpu-lean` / silicon differential tests rather than whole-kernel SASS equivalence proofs.
