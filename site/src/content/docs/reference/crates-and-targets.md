---
title: Crates, targets, and Python API
description: Dependency architecture separating Rime's 9 #![forbid(unsafe_code)] compiler crates from narrow audited boundary crates, explicit TargetSm variants, Python _rime exports, and verification commands.
---

## Safe-core vs audited-boundary crate graph

Rime's 19 workspace crates (`rust/Cargo.toml`) enforce a strict architectural boundary between pure compiler logic and unsafe system interfaces:

- **Safe compiler core (9 crates, `#![forbid(unsafe_code)]`):** `rime-cute`, `rime-facts`, `rime-canon`, `rime-algebra`, `rime-schedule`, `rime-fusion`, `rime-graph`, `rime-ptx`, and `rime-mosaic-tpu`. None of these crates link CUDA, `jaxlib`, Python, or C++ solvers. Eight of them extract directly via Charon and Aeneas into Lean 4 (`tools/aeneas_lean.sh`), so proofs check the exact Rust that ships.
- **Audited boundary and plugin layer (10 crates):** `rime-highs` (static MIT HiGHS C API, untrusted oracle), `rime-fs` (handle-relative no-follow POSIX I/O), `rime-ffi` (XLA FFI v0.5 & `.rimekb`), `rime-xla` (`librime_xla.so`), `rime-py` (PyO3 `abi3-py312`), `rime-pjrt`, `rime-pjrt-host`, `rime-pjrt-cuda`, `rime-pjrt-client`, and `rime-runtime` (CUDA 13 driver/NCCL graph engine). Every unsafe ABI boundary module is directly `#include`d into Verus Z3 SMT harnesses (`rust/verus/TRUST_SURFACE.json`, zero shadow models, zero `assume_specification`) and tested under Miri.

<!-- ILLUSTRATION: Rime Workspace Dependency Graph (9 Safe Compiler Crates vs Audited Boundaries) - Layered crate dependency DAG separating the 9 #![forbid(unsafe_code)] Aeneas/Lean-verified crates (rime-cute, rime-facts, rime-canon, rime-algebra, rime-schedule, rime-fusion, rime-graph, rime-ptx, rime-mosaic-tpu) from the narrow Verus/Miri/Kani boundary crates (rime-highs, rime-fs, rime-ffi, rime-xla, rime-py, rime-pjrt*, rime-runtime), showing zero build-time CUDA linkage on the safe core. -->

## Workspace crates (`rust/Cargo.toml`)

| Crate | Path | Safety / Verification | Role |
|---|---|---|---|
| `rime-cute` | `rust/crates/rime-cute` | `#![forbid(unsafe_code)]`, Lean 4 | CuTe layout algebra, Hopper/Blackwell swizzles, `SmemStorage`, sub-byte/block-scale FP4/MXFP8 layouts, `TiledCopy`, `TiledMma` |
| `rime-facts` | `rust/crates/rime-facts` | `#![forbid(unsafe_code)]`, Lean 4, Kani | Explicit `TargetSm`, SKU catalog with provenance, `Work`/`Rates`/`Chain` pricing, `ExactSum`, residual GBDT calibration, `online_cal` |
| `rime-canon` | `rust/crates/rime-canon` | `#![forbid(unsafe_code)]`, Lean 4, Kani | `CanonArena`, Region DAG IR, Merkle hashing, disjoint `SemanticKey` / `TargetArtifactKey` / `LocalExecKey` |
| `rime-algebra` | `rust/crates/rime-algebra` | `#![forbid(unsafe_code)]`, Lean 4, Verus, Kani | Typed e-graph, online walk rules, rewrite certificates, MILP formulation, `check_choice`/`check_optimal`/`check_search_cover`, remat liveness |
| `rime-schedule` | `rust/crates/rime-schedule` | `#![forbid(unsafe_code)]`, Lean 4 | Device-agnostic `KernelSchedule` and `TiledProgram`, async ring protocol, 4 KiB `DynamicWorkHeader` ABI |
| `rime-fusion` | `rust/crates/rime-fusion` | `#![forbid(unsafe_code)]` | Shared HLO/StableHLO graph recognition, product/row hook fusion, and CM02 cost-guided lowering for Stages 5 and 6 |
| `rime-graph` | `rust/crates/rime-graph` | `#![forbid(unsafe_code)]`, Lean 4 | Whole-step minimal-wait ordering, static workspace packing, cross-rank collective deadlock check |
| `rime-ptx` | `rust/crates/rime-ptx` | `#![forbid(unsafe_code)]`, Lean 4, protocol audit | Typed PTX IR, `sm_80` to `sm_120a` codegen, unified `codegen/opt/` SSA/PTX optimizer at `certify_kernel`, isolated `ptxas`/`nvdisasm` ELF64/SASS inspection |
| `rime-mosaic-tpu` | `rust/crates/rime-mosaic-tpu` | `#![forbid(unsafe_code)]` | Lowers `KernelSchedule` / `TiledProgram` IR to XLA:TPU Mosaic MLIR (`v5e`, `v5p`, `v6e`, `tpu7x`) |
| `rime-fs` | `rust/crates/rime-fs` | Audited OS boundary, Verus, Miri, Spock | Root-anchored handle-relative no-follow POSIX I/O, bounded reads, atomic rename publication |
| `rime-highs` | `rust/crates/rime-highs` | Audited C-API FFI, Verus | Static MIT HiGHS MILP oracle (untrusted; validated by `rime-algebra`) |
| `rime-ffi` | `rust/crates/rime-ffi` | Audited FFI, Verus, Miri, Kani, Spock | XLA FFI v0.5 runtime, `.rimekb` bundle codec, verified `ImageRegistry` |
| `rime-xla` | `rust/crates/rime-xla` | Safe core + audited C ABI, Lean 4, Verus, Miri | `librime_xla.so`, in-process `rime.*` composite pass, C99/C++17 wire codec for XLA:GPU |
| `rime-py` | `rust/crates/rime-py` | PyO3 `abi3-py312` | Native `_rime` Python module with zero CUDA or `jaxlib` linkage |
| `rime-pjrt`, `rime-pjrt-host` | `rust/crates/rime-pjrt*` | `#![deny(unsafe_code)]`, Verus, Miri | PJRT C API v0.120 StableHLO compiler and reference host plugin |
| `rime-pjrt-cuda` | `rust/crates/rime-pjrt-cuda` | `#![deny(unsafe_code)]`, Verus | Opt-in `rime_cuda` PJRT plugin for CUDA devices and multi-device sharding over NCCL (built when named) |
| `rime-pjrt-client` | `rust/crates/rime-pjrt-client` | C compiler ABI check | C PJRT client harness checking struct layouts and plugin behavior |
| `rime-runtime` | `rust/crates/rime-runtime` | Audited CUDA boundary, Verus | `cuda-core` loader, ABI-checked launches, monolithic CUDA graphs (`WHILE`/`IF`/`SWITCH`, PDL, `DynamicWorkHeader`, NCCL; needs CUDA 13 headers) |

## Explicit `TargetSm` variants (`rime-facts`)

Target architectures never promote silently (`Sm90` never promotes to `Sm90a`; unknown targets return `FactsError::UnknownTarget`):

- **NVIDIA GPUs:** `Sm75` (Turing), `Sm80` / `Sm86` / `Sm87` (Ampere), `Sm89` (Ada), `Sm90` / `Sm90a` (Hopper), `Sm100` / `Sm100a` / `Sm103` / `Sm103a` (Blackwell / Blackwell Ultra), `Sm110` / `Sm110a`, `Sm120` / `Sm120a` / `Sm121` / `Sm121a` (Workstation/Consumer Blackwell).
- **TPUs:** `TpuV2`, `TpuV3`, `TpuV4`, `TpuV5e`, `TpuV5p`, `TpuV6e`, `Tpu7x`.

`target_by_generation` expects generation keys (`"sm80"`, `"sm90"`, `"sm100"`, `"sm103"`, `"sm120"`, `"tpu7x"`), while `target_for_sm` accepts any `TargetSm` enum variant directly.

## Python `_rime` extension exports (`rime-py`)

- **Canonicalization and keys:** `CanonSession`, `RegionBuilder`, `CANON_NODE_KINDS`, `blake3_array_fingerprint`, `blake3_domain_bytes`, `blake3_file`, `derive_target_artifact_key`, `fresh_local_exec_key`.
- **Hardware facts and pricing:** `facts_catalog_targets`, `Work`, `Rates`, `UnitSeconds`, `Serial`, `Architecture`, and residual calibrator helpers.
- **E-graph and proofs:** registered via `algebra_py`, `algebra_proofs_py`, and `native_algebra_py`.
- **PTX, CUBIN, and bundles:** `xla_composite_schema`, `codegen_plan_xla_composite`, `codegen_emit_gemm_ptx`, `codegen_emit_stage4_gemm_ptx`, `codegen_emit_attention_ptx`, `codegen_emit_flash_decode_ptx`, `codegen_emit_grouped_gmm_ptx`, `codegen_emit_grouped_tgmm_ptx`, `codegen_emit_splitk_gemv_ptx`, `codegen_emit_linear_ce_ptx`, `codegen_emit_row_norm_ptx`, `codegen_emit_row_chain_ptx`, `codegen_emit_recurrence_chunk_fwd_ptx`, `codegen_emit_recurrence_chunk_bwd_ptx`, `probe_ptxas_binary`, `assemble_and_inspect`, `inspect_cubin_bytes`, `export_kernel_bundle`, `install_kernel_bundle`, `inspect_kernel_bundle`, `install_verified_image`, `has_verified_image`.
- **XLA FFI and persistent cache:** `ffi_handler_capsule`, `encode_launch_descriptor`, `decode_launch_descriptor`, `set_persistent_cache_dir`, `install_schedule_ref`, `lookup_schedule_ref_verified`, `ffi_probe_snapshot`.

## Verification commands

```sh
# Rust clippy and release test suite (includes real ptxas assembly and protocol audits)
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --release

# Lean 4 Charon/Aeneas zero-drift extraction + proof build + Rime.Audit
sh tools/aeneas_lean.sh

# Verus SMT boundary proofs over production Rust (rust/verus/TRUST_SURFACE.json)
sh tools/verus.sh

# Kani bounded model checking
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-algebra --features kani-pure

# Miri undefined-behavior checks
sh tools/miri.sh
```
