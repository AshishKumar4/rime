---
title: Verification and checks
description: "What Rime proves and to what depth: Level 1 proofs on extracted Rust (Lean 4) and production unsafe boundaries (Verus), Level 2 model and concrete-kernel proofs, and Level 3 empirical verification."
---

Rime verifies properties directly on the shipping Rust implementation, separating guarantees proved on extracted production code from model-level lemmas and empirical tests. Four automated gates run on every CI commit, plus on-demand Spock protocol models.

<!-- ILLUSTRATION: Rime Verification Stack & Trust Boundary - Layered diagram separating Level 1 extracted shipping Rust (Charon+Aeneas -> Lean 4) and Verus production unsafe boundaries from Level 2 formal models/concrete kernel and Level 3 empirical checks (ptxas, audit_protocol, Miri, Kani, nvgpu-lean), with untrusted HiGHS sitting outside the TCB behind Lean-proved check_choice and check_optimal. -->

## Level 1: Proved on extracted production Rust (`tools/aeneas_lean.sh`)

Charon translates Rust MIR into LLBC (Low-Level Borrow Calculus), and Aeneas extracts pure functional Lean 4 definitions from `#![forbid(unsafe_code)]` Rust. Running `sh tools/aeneas_lean.sh` enforces three mechanical checks:

1. **Zero-drift extraction:** re-extracts every item listed in `rust/lean/Generated/<Crate>/charon-args` across eight crates (`rime-facts`, `rime-cute`, `rime-canon`, `rime-algebra`, `rime-schedule`, `rime-ptx`, `rime-xla`, `rime-graph`) and fails if generated Lean differs from checked-in files by a single line.
2. **Proof compilation:** builds all proof modules under `rust/lean/Rime/` using the pinned `lean-toolchain` (`v4.36.0`) and `aeneas-ieee754.patch` (`Rime.Float.Model`).
3. **`Rime.Audit` gate:** verifies every registered guarantee in `rust/lean/Rime/Audit.lean` uses zero `sorry`, introduces no axioms outside Lean's standard three (`propext`, `Classical.choice`, `Quot.sound`), leaves zero axioms in extracted crates, calls only its listed external models, and passes checked float-division agreement (`Division.exact` / `Division.strict`).

Guarantees established directly on the extracted shipping Rust:

- **Exact extraction optimality over the modeled objective (`rime-algebra`):** `check_choice_sound`, `check_optimal_sound`, and `check_search_cover_sound` certify that any accepted HiGHS MILP solution is feasible, acyclic, JAX-well-typed (`broadcast2`, `dot_shape`, `reshape_shape`, `type_term_dag`), respects no-good cuts, and achieves the global lexicographic minimum in exact arithmetic over the modeled objective and rewrite search space. `check_cert_sound` proves rewrite certificate replay preserves equivalence. See [E-graphs, MILP, and optimality certificates](/guides/egraph-milp-optimality/) for how primal and dual certificates work.
- **Unbounded CuTe layout bijectivity, bank-conflict freedom, and block-scale integrity (`rime-cute`):** proves `Layout` `compose`, `complement`, `coalesce`, `logical_divide`, `zipped_divide`, and `logical_product` laws, `Swizzle` self-inverse involutions (`B128_ATOM32B`, `B128_ATOM64B`), 8-row shared-memory bank-conflict freedom (`swizzle_banks`), non-overlapping aligned `SmemStorage` reservations and overlays, Blackwell 128x4 sub-byte FP4/MXFP8 scale bijections, `TiledCopy` collision freedom, `TiledMma` tile/TMEM column footprints, and exact bitfield agreement with `nvgpu-lean`'s `NV.Async.Wgmma.Desc.decode` and `NV.Async.Tcgen05` decoders across *all* legal shapes.
- **Numerical exactness and ISA semantics refinement (`rime-facts`, `rime-ptx`):** proves 34-limb `ExactSum` permutation invariance and monotonicity, lossless dtype containment (`lossless_in_sound`), exact `TargetSm` round-trips, zero-divisor-free Pareto roofline pricing, bit-exact GBDT calibrator byte round-trips, and integer/floating-point semantics refinement (`Rime/Ptx/Semantics.lean`, `Rime/Ptx/Floats.lean`) directly against `nvgpu-lean`'s `NV.PTX.Sem` and `NV.Num`.
- **Static workspace non-overlap and cross-rank collective deadlock freedom (`rime-graph`):** `check_spec` (`Rime.Graph.Check`) proves every accepted step plan honors all read/write dependencies and packs workspaces without overlap; `Rime.Graph.Ranks` (`never_stuck`) proves rank schedules accepted by the extracted rank-consistency checker cannot deadlock across collective meetings and loops.
- **Canonical identity and legality planners (`rime-canon`, `rime-ptx`, `rime-xla`):** proves panic-free canonicalization where equal digests imply isomorphic structure (cycles included) up to BLAKE3 collisions, recipe-key equivalence, integer tile/SMEM/TMEM/cluster legality planners across GEMM, attention, recurrence, rows, and reduction, and C99/C++17 wire codec round-trips.

## Level 1: Verus SMT proofs on production unsafe boundaries (`tools/verus.sh`)

Aeneas requires safe Rust, whereas FFI, C-API wrappers, POSIX I/O, and CUDA runtime boundaries use raw pointers and `unsafe` calls. Verus embeds inline `requires`/`ensures` specifications in Rust and discharges unbounded SMT obligations via Z3.

`rust/verus/TRUST_SURFACE.json` pins eight harnesses that directly `#[path]`-include production modules with zero shadow models and **zero `assume_specification` entries**:

| Harness | Production module | What is proved |
|---|---|---|
| `rime_xla_c_api.rs` | `rime-xla/src/c_api_abi.rs` | C-API request/response buffer lifecycle, non-aliasing, null-slot safety |
| `rime_ffi_abi.rs` | `rime-ffi/src/ffi_abi.rs` | XLA FFI callframe arity/tags, 64-bit GEMM bounds, buffer disjointness |
| `rime_highs_abi.rs` | `rime-highs/src/highs_abi.rs` | CSR matrix bounds, finite IEEE checks, fail-closed solver outcome mapping |
| `rime_fs_abi.rs` | `rime-fs/src/fs_abi.rs` | Path-component confinement, bounded reads, non-widening temp modes |
| `rime_remat_live.rs` | `rime-algebra/src/remat/live.rs` | Exact peak-memory liveness profile vs budget acceptance |
| `rime_pjrt_abi.rs` | `rime-pjrt/src/abi/pjrt_abi.rs` | PJRT struct sizing, field offsets, array strides, copy-range bounds |
| `rime_runtime_abi.rs` | `rime-runtime/src/runtime_abi.rs` | `DynamicWorkHeader` table offsets, VMM workspace alignment, PDL edge slices, graph binding disjointness |
| `rime_pjrt_cuda_abi.rs` | `rime-pjrt-cuda/src/cuda_abi.rs` | CUDA driver floor, PTX ISA monotonicity, collective counts, foreign device spans |

## Level 2: Formal models, conditional lemmas, and concrete kernel proofs (Lean 4)

Checked by Lean 4 with zero `sorry` and standard axioms only, on formal models or one concrete kernel:

- **Post-lowering CFG optimization invariants (`Rime/Ptx/Opt.lean`):** proves live-interval register allocation, loop-entry cut preservation, and local rewrite simulation on an instruction-indexed formal CFG model of the optimizer.
- **Async ring transition system (`Rime/Schedule/Protocol.lean`):** proves phase safety and deadlock freedom for a single-ring transition system.
- **Conditional graph/tiled IR lemmas (`Rime/Semantics/{GraphPruning,GraphToTiled,TiledToPtx}.lean`):** prove semantic preservation on formal IR models.
- **Concrete end-to-end witness (`Rime/Semantics/ElemAddEndToEnd.lean`):** composes `RimeGraph -> TiledProgram -> NV.PTX -> NV.SASS` against `nvgpu-lean`'s `ptxas`-compiled SASS semantics for one concrete `sm_90a` 256-element `f32` vector add kernel.

## Level 3: Empirical verification

- **Real `ptxas` assembly and `certify_kernel` protocol/overlap audits:** `cargo test` assembles kernel families with isolated `ptxas`/`nvdisasm` for register and spill checks and executes `audit_protocol` (happens-before proxy race checks and five pipeline overlap rules over ABI-derived boundary launches, tested against seeded defects).
- **Miri (`tools/miri.sh`):** checks undefined behavior, pointer provenance, alignment, aliasing, and ABI padding initialization across `rime-xla`, `rime-ffi`, `rime-fs`, and `rime-pjrt`'s C API tests.
- **Kani (`tools/kani.sh`):** bounded model checking over framing codecs, arithmetic edge cases, and `rime-ffi` parsing invariants within fixed finite bounds.
- **Spock (`rust/spock/`):** on-demand state-machine and syscall-trace replay models for multi-process atomic publication, cache locking, and crash-mid-write recovery.
- **Differential GPU testing:** numerical, race, and cycle verification on `nvgpu-lean` emulated B200/H100/A100 and physical NVIDIA GPUs.

## Trust base

- **Toolchain and hardware:** `rustc`, LLVM, `ptxas`, the NVIDIA driver, CUDA runtime, NCCL, and physical GPU silicon sit outside the proof boundary.
- **External MILP solver:** HiGHS (`rime-highs`) is untrusted; only the extracted Lean validators (`check_choice`, `check_optimal`, `check_search_cover`) and Verus FFI bounds checks are trusted, and optimality certificates hold over the exact modeled objective submitted to the validator.
- **Extraction base and allocator:** `Rime.Audit` trusts `Aeneas.Std`, `Rime.Float.Model`, the audited `FunsExternal.lean` / `TypesExternal.lean` models per guarantee, Rust module privacy on opaque constructors (`Rate`, `Divisor`, `PricedTarget`), and host memory allocation succeeding below `isize::MAX`.
