---
title: Roadmap toward replacing XLA
description: How Rime integrates inside XLA:GPU (Stage 5) and compiles whole JAX StableHLO programs into monolithic CUDA graphs via the standalone rime_cuda PJRT plugin (Stage 6).
---

Rime is organized into six stages. Stages 1 through 5 are on `main`, and Stage 6 already compiles and runs multi-device StableHLO programs through JAX's PJRT interface while expanding fusion, collective overlap, and physical-GPU qualification.

| Stage | Scope | Crates | Status |
|---|---|---|---|
| 1 | Canonical Region DAG IR, Merkle keys, GPU/TPU facts, GBDT pricing | `rime-canon`, `rime-facts` | On `main` |
| 2 | Typed e-graph saturation, shared HLO/StableHLO fusion, HiGHS MILP, Lean-proved extraction | `rime-algebra`, `rime-highs`, `rime-fusion` | On `main` |
| 3 | Verified CuTe layout algebra, device-agnostic `TiledProgram`, async ring verifier, `DynamicWorkHeader` | `rime-cute`, `rime-schedule` | On `main` |
| 4 | Direct PTX (`sm_80` to `sm_120a`), unified SSA/PTX optimizer at `certify_kernel`, Mosaic TPU MLIR | `rime-ptx`, `rime-mosaic-tpu` | On `main` |
| 5 | In-process `librime_xla.so` composite pass inside XLA:GPU and XLA FFI v0.5 bundles | `rime-xla`, `rime-ffi` | On `main` |
| 6 | Whole-step planner, monolithic CUDA graphs, `rime_host` and `rime_cuda` PJRT plugins | `rime-graph`, `rime-runtime`, `rime-pjrt*` | On `main`; expanding coverage and silicon qualification |

## Stage 5: in-process XLA:GPU pass

In Stage 5, XLA:GPU dynamically loads `librime_xla.so` from the `rime` Python wheel and invokes it at two narrow seams:

1. **Composite lowering (`RimeCompositeRewriter`):** frontends emit `stablehlo.composite` ops named `rime.<family>` carrying a standard StableHLO decomposition body. After SPMD partitioning, XLA passes each composite and legal surrounding epilogues to `rime_xla_plan_region_or_reference` (backed by `rime-fusion` and `rime-ptx`). Accepted regions become layout-constrained `__rime$kernel` custom calls with explicit operand-to-output aliasing. Declined regions stay intact for XLA's `CallInliner`, including shapes where Rime returns `RIME_XLA_STATUS_REFERENCE` because vendor kernels (cuBLAS, cuDNN, or FlashAttention-3) remain faster.
2. **Native thunk folding (`EmitRimeNativeCustomCall`):** after buffer assignment, the custom-call handler checks exact slice equality for aliases, rejects partial overlaps, compiles through `rime_xla_compile_kernel`, and emits a native `xla::gpu::CustomKernelThunk` with automatic payload deduplication.

## Stage 6: standalone `rime_cuda` PJRT plugin and monolithic CUDA graphs

Linux wheels bundle `librime_pjrt_cuda.so` as an opt-in `[jax_plugins]` plugin (`rime_cuda`). Ordinary CPU and XLA CUDA processes never load it. Deviceless `jax.experimental.topologies.get_topology_desc(..., platform="rime_cuda")` works with no GPU driver installed; live execution requires NVIDIA driver 570+ (CUDA 12.8 through 13.x) and adapts child-graph ownership and target PTX ISA at runtime:

```sh
# Reference host plugin (CPU verification against XLA CPU)
cargo build --manifest-path rust/Cargo.toml -p rime-pjrt-host --release
PJRT_NAMES_AND_LIBRARY_PATHS=rime_host:rust/target/release/librime_pjrt_host.so \
  JAX_PLATFORMS=rime_host python train.py

# Standalone CUDA PJRT plugin (or use the bundled wheel plugin directly)
JAX_PLATFORMS=rime_cuda python train.py
```

What Stage 6 executes on `main` today:

- **StableHLO ingestion (`rime-pjrt`):** reads MLIR bytecode (VHLO 0.9.0 through 1.27.3 or StableHLO) and generic MLIR text, checks every op's types and attributes upfront, and refuses unsupported ops (such as complex numbers and linear algebra) by name.
- **Unified fusion and kernel lowering:** recognized `rime.*` composites and BF16 matmuls lower to Stage 4 tensor-core kernels; all remaining StableHLO ops (elementwise, broadcasts, transposes, slices, pads, reductions, dot products, gathers, atomic scatters, dynamic slices/updates, RNG, windowed reductions, convolutions, and shared-memory/merge sorts including `top_k`) lower to certified `rime_ptx::codegen::loops` kernels.
- **Monolithic shape-polymorphic CUDA graphs (`rime-graph` + `rime-runtime`):** `rime-graph` computes minimal-wait schedules, static workspace packing, and cross-rank collective deadlock checks (proved in Lean 4). `rime-runtime` emits whole steps as single CUDA graphs with `WHILE`, `IF`, and `SWITCH` conditional nodes, PDL programmatic edges, and the fixed-address 4 KiB `DynamicWorkHeader` patched in place before replay without rebuilding graphs per shape.
- **Multi-device sharding and NCCL (`rime-pjrt/src/partition`):** preserves explicit `in_shardings`, `out_shardings`, constraints, and `shard_map` annotations, solves unannotated axes via pairwise cost optimization, keeps partial sums unreduced across loops until needed, lowers exchanges (`psum`, `all_gather`, `psum_scatter`, `all_to_all`, `ppermute`) to NCCL, and verifies identical branch conditions across ranks (`alike.rs`) before compiling conditional graphs with collectives.

## What remains in progress

- **Broader cross-template fusion:** extending `TiledProgram` and `rime-fusion` across arbitrary adjacent ops and retiring legacy per-family imperative emitters onto `rime-cute` + `TiledProgram`.
- **Collective overlap and silicon qualification:** overlapping concurrent NCCL collectives with each other and qualifying full Stage 6 training workloads on physical NVIDIA GPUs beyond emulated B200/H100/A100 (`nvgpu-lean`) runs.
- **Non-JAX frontends and standalone CLI:** adding `rime compile`, `rime explain`, and `rime verify` CLI commands with structured JSON output alongside JAX PJRT.
