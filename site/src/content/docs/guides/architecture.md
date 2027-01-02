---
title: Architecture and crate boundaries
description: How Rime separates nine #![forbid(unsafe_code)] compiler crates from narrow audited boundary crates, unifies PTX optimization at certify_kernel, and plans monolithic CUDA graphs.
---

Rime keeps all pure compiler logic inside nine `#![forbid(unsafe_code)]` crates that require neither CUDA nor Python at build time. Code that crosses into C++ solvers, POSIX syscalls, XLA, PJRT, or CUDA lives in small boundary crates audited with Verus, Miri, and Kani.

## Safe compiler crates (`#![forbid(unsafe_code)]`)

| Crate | Role |
|---|---|
| `rime-cute` | Zero-dependency CuTe layout algebra (`IntTuple`, `FlatLayout`, hierarchical `Layout`, `compose`, `complement`, `coalesce`, `logical_divide`, `zipped_divide`, `logical_product`), Hopper/Blackwell `Swizzle` involutions (`B128_ATOM32B`, `B128_ATOM64B`), `SmemStorage` overlay cursor, Blackwell 128x4 block-scaled FP4/MXFP8 layouts, `CopyAtom`/`TiledCopy`, and `MmaAtom`/`TiledMma`. |
| `rime-facts` | Single source of hardware facts: explicit `TargetSm` identity (`sm_75` to `sm_121a`, TPU `v2` to `7x`), SKU catalogs with provenance, exact 34-limb `ExactSum`, roofline `Work`/`Rates`/`Chain` pricing, and residual GBDT calibration with canonical byte encoding. |
| `rime-canon` | Graph canonicalization in `O(V + E + B + sum(d log d))`, deterministic BLAKE3 Merkle digests, typed Region DAG IR, and disjoint `SemanticKey`, `TargetArtifactKey`, and `LocalExecKey`. |
| `rime-algebra` | Typed relational e-graph, parallel saturation, online walk decoupling, replayable rewrite certificates (`check_cert`), MILP formulation, Lean-proved `check_choice`/`check_optimal`/`check_search_cover`, and Verus-proved remat peak memory. |
| `rime-schedule` | Backend-agnostic `KernelSchedule` and `TiledProgram` (`GridRemap`, `ViewTileMap`, `TileOpAttachment`, `PhysicalSmemLayout`), deadlock-free async ring protocol, and the 4 KiB `DynamicWorkHeader` ABI shared with `rime-runtime`. |
| `rime-fusion` | Shared HLO/StableHLO graph recognition, product/row hook fusion, and CM02 cost-guided lowering used by both Stage 5 (`rime-xla`) and Stage 6 (`rime-pjrt`). |
| `rime-graph` | Whole-step minimal-wait ordering, static workspace packing, and cross-rank collective deadlock checks. |
| `rime-ptx` | Typed PTX IR (`PtxKernel`/`PtxStmt`), Ampere/Hopper/Blackwell (`sm_80` to `sm_120a`) direct PTX emission, unified post-lowering SSA/PTX optimizer (`codegen/opt/`), static and executed certification (`certify_kernel`), and isolated `ptxas`/`nvdisasm` ELF64/SASS inspection. |
| `rime-mosaic-tpu` | Lowers `KernelSchedule` / `TiledProgram` IR to verified XLA:TPU Mosaic MLIR (`v5e`, `v5p`, `v6e`, `tpu7x`) using `rime-facts` TPU specs and `rime-cute` VMEM tile layouts. |

## Boundary, runtime, and plugin crates

| Crate | Role |
|---|---|
| `rime-highs` | Static MIT HiGHS C-API solver wrapper; solver outputs are untrusted and checked by `rime-algebra`. |
| `rime-fs` | Root-anchored, handle-relative no-follow POSIX I/O, bounded framed reads, and atomic rename publication. |
| `rime-ffi` | XLA FFI v0.5 handlers, `.rimekb` bundle codec, and verified `ImageRegistry`. |
| `rime-xla` | Safe `wire`/`plan`/`compile` core plus narrow C ABI producing `librime_xla.so` for XLA:GPU. |
| `rime-py` | PyO3 `abi3-py312` bridge exposing `_rime` to Python with zero CUDA or `jaxlib` linkage. |
| `rime-pjrt`, `rime-pjrt-host`, `rime-pjrt-cuda`, `rime-pjrt-client` | PJRT C API v0.120 plugins for JAX (`rime_host` reference and opt-in `rime_cuda` GPU plugin) plus a C ABI client harness. |
| `rime-runtime` | Loads `.rimekb` or PTX kernels via `cuda-core`, checks launches against `FormalKernelAbi`, and executes whole steps (loops, conditionals, PDL, `DynamicWorkHeader`, NCCL) as single CUDA graphs. Requires CUDA 13 headers; built only when named. |

## Code generation and the `certify_kernel` funnel (`rime-ptx`)

Every kernel across `sm_80` through `sm_120a` passes through five shared owners:

1. **Facts (`legalize`):** `NvidiaTargetFacts::for_sm` loads hardware limits from `rime-facts`. Unknown targets fail rather than using defaults.
2. **Plans:** integer legality planners (proved in Lean 4) validate tile shapes, swizzles, SMEM, TMEM columns, and clusters across dense and MoE grouped GEMM, Split-K GEMV, Linear-CE, FlashAttention prefill/decode/QSA, chunked and single-step recurrences, depthwise Conv1D, composable row ops, and general StableHLO `loops`.
3. **Typed PTX (`inst`) and CuTe lowering (`codegen/cute`):** kernels are constructed as typed `PtxKernel`/`PtxStmt` trees using `rime-cute` descriptor and swizzle algebra (proved against `nvgpu-lean`'s `wgmma` and `tcgen05` decoders), with one printer and one strict parser.
4. **Launch ABI (`abi`):** `FormalKernelAbi::eval_launch` is the sole owner of grid dims, parameter roles, TMA descriptors, aliases, and static buffer start alignments (`static_buffer_starts`).
5. **Unified SSA/PTX optimizer and certification (`certify_kernel`):** every emitted kernel passes through `certify_kernel`, which runs:
   - `codegen::opt::optimize_kernel`: lifts typed PTX into an SSA CFG and runs target-parameterized passes across all architectures (`memory::idle_barriers`, `convergence::common_prefixes`, `convergence::test_ahead`, `placement::loops`, `gvn::dominated`, `gvn::simplify`, `analysis::remove_dead`, `placement::sink`, and `coalesce::allocate`, with CFG allocation invariants proved in `Rime/Ptx/Opt.lean`).
   - Static checks: `audit_kernel_ir`, `static_buffer_starts`, `check_transactions` (matching `mbarrier.expect_tx` bytes to TMA box descriptors), and `verify_ptx_header_matches_abi`.
   - Abstract-interpreter protocol and overlap audit (`audit_protocol`, always on in tests and under `RIME_AUDIT=1`): executes whole clusters over ABI-derived boundary launches with unknown tensor values, checks happens-before race freedom across generic, async, and TMEM proxies, verifies alignment bounds, and enforces five pipeline overlap rules (`needed-waits`, `loads-in-flight`, `live-buffers`, `release-before-store`, `coalesced-stores`) with zero exemptions.

## Monolithic shape-polymorphic CUDA graphs (`DynamicWorkHeader`)

To avoid compiling separate CUDA graphs for every batch size, sequence length, or MoE active count, `rime-schedule::dynamic_work` defines a fixed-address 4 KiB (`#[repr(C, align(64))]`) `DynamicWorkHeader` shared by `rime-ptx` kernels and `rime-runtime`:

- Cache line 0 holds dynamic shape and control words (`active_rows`, `num_tiles_{x,y,z}`, `decode_steps`, `loop_passes`, `early_exit_mask`, `branch_selector`, `moe_active_tokens`, `moe_active_experts`, `kv_active_slots`).
- Cache line 1 holds device-updated loop and early-exit scratch counters.
- Cache line 2 holds device pointers and capacities to variable-length `RowKv` (decode KV reads/starts/page offsets), stage-tile, and auxiliary tables sized to the program so no static row or stage cap exists.

Before replaying a graph, the host updates the mapped header in place instead of rebuilding the graph or calling `cuGraphExecKernelNodeSetParams` per node, while `WHILE`/`IF`/`SWITCH` CUDA Graph conditional nodes and PDL edges control execution on device.

See [Verification and checks](/guides/verification/) for proof scopes and [Crates, targets, and Python API](/reference/crates-and-targets/) for the full crate and export tables.
