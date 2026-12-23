---
title: Crates, targets, and Python API
description: Reference for Rime workspace crates, TargetSm variants, Python _rime exports, and verification commands.
---

## Workspace crates (`rust/Cargo.toml`)

| Crate | Path | Safety / Verification | Role |
|---|---|---|---|
| `rime-facts` | `rust/crates/rime-facts` | `#![forbid(unsafe_code)]`, Lean 4, Kani | `TargetSm`, SKU catalog, provenance, `Work`/`Rates`/`Chain` pricing |
| `rime-canon` | `rust/crates/rime-canon` | `#![forbid(unsafe_code)]`, Lean 4, Kani | `CanonArena`, Region DAG IR, Merkle keys |
| `rime-algebra` | `rust/crates/rime-algebra` | `#![forbid(unsafe_code)]`, Lean 4, Kani | Typed e-graph, proof tracks, MILP, `validate::choice::check_choice` |
| `rime-schedule` | `rust/crates/rime-schedule` | `#![forbid(unsafe_code)]`, Lean 4 | Schedule IR for asynchronous copies, TMA and `tcgen05`, and the ring protocol |
| `rime-graph` | `rust/crates/rime-graph` | `#![forbid(unsafe_code)]`, Lean 4 | Whole-step ordering, workspace packing and the check of all ranks' collectives |
| `rime-ptx` | `rust/crates/rime-ptx` | `#![forbid(unsafe_code)]`, Lean 4 | PTX emission, `ptxas` runner, ELF64 CUBIN/SASS inspection |
| `rime-fs` | `rust/crates/rime-fs` | Audited OS boundary, Miri | Root-anchored handle-relative no-follow I/O, atomic publication |
| `rime-highs` | `rust/crates/rime-highs` | Audited C-API FFI | Static MIT HiGHS MILP oracle (untrusted; validated by `rime-algebra`) |
| `rime-ffi` | `rust/crates/rime-ffi` | Audited FFI, Miri | XLA FFI v0.5 runtime, `.rimekb` bundles, `ImageRegistry` |
| `rime-xla` | `rust/crates/rime-xla` | Audited C99/C++17 FFI, Miri | Static `librime_xla.a` XLA:GPU bridge and composite wire codec |
| `rime-py` | `rust/crates/rime-py` | PyO3 `abi3-py312` | The `rime` package's native module |
| `rime-pjrt`, `rime-pjrt-host`, `rime-pjrt-cuda` | `rust/crates/rime-pjrt*` | Miri on the C API | PJRT plugins on which JAX runs programs, on the host and on CUDA devices |
| `rime-pjrt-client` | `rust/crates/rime-pjrt-client` | Checked against a C compiler | A PJRT client in C that checks the plugins |
| `rime-runtime` | `rust/crates/rime-runtime` | Tests on a stand-in driver and an emulated GPU | Loads and launches kernels on a CUDA device |

## Explicit `TargetSm` variants (`rime-facts`)

Target architectures are never promoted silently (`Sm90` never promotes to `Sm90a`; unknown compute capabilities return `FactsError`):

- **NVIDIA GPUs:** `Sm75` (Turing), `Sm80` / `Sm86` / `Sm87` (Ampere), `Sm89` (Ada), `Sm90` / `Sm90a` (Hopper), `Sm100` / `Sm100a` / `Sm103` / `Sm103a` (Blackwell / Blackwell Ultra), `Sm110` / `Sm110a`, `Sm120` / `Sm120a` / `Sm121` / `Sm121a` (Workstation/Consumer Blackwell).
- **TPUs:** `TpuV2`, `TpuV3`, `TpuV4`, `TpuV5e`, `TpuV5p`, `TpuV6e`, `Tpu7x`.

## Python `_rime` extension exports (`rime-py`)

Key classes and functions exposed by `_rime`:

- **Canonicalization & IR:** `CanonSession`, `RegionBuilder`, `CANON_NODE_KINDS`, `blake3_array_fingerprint`, `blake3_domain_bytes`, `blake3_file`, `derive_target_artifact_key`, `fresh_local_exec_key`.
- **Hardware facts & pricing:** registered via `facts_py` (`facts_catalog_targets`).
- **E-graph & proofs:** registered via `algebra_py`, `algebra_proofs_py`, and `native_algebra_py`.
- **PTX, CUBIN & bundles:** `codegen_emit_stage4_gemm_ptx`, `probe_ptxas_binary`, `assemble_and_inspect`, `inspect_cubin_bytes`, `export_kernel_bundle`, `install_kernel_bundle`, `inspect_kernel_bundle`, `install_verified_image`, `has_verified_image`.
- **XLA FFI & persistent cache:** `ffi_handler_capsule`, `encode_launch_descriptor`, `decode_launch_descriptor`, `set_persistent_cache_dir`, `install_schedule_ref`, `lookup_schedule_ref_verified`, `ffi_probe_snapshot`.

## Verification commands

```sh
# Rust clippy and release test suite
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --release

# Lean 4 Charon/Aeneas extraction diff + proof build + Rime.Audit
sh tools/aeneas_lean.sh

# Kani bounded model checking
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-algebra --features kani-pure

# Miri undefined-behavior checks
sh tools/miri.sh
```
