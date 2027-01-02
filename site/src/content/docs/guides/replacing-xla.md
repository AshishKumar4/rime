---
title: Stage 5 XLA pass and Stage 6 CUDA graphs
description: How Rime compiles ops inside XLA:GPU via librime_xla.so (Stage 5) and executes whole dynamic multi-device steps as single shape-polymorphic CUDA graphs via rime_cuda PJRT and DynamicWorkHeader (Stage 6).
---

Modern training and decode steps suffer from two opposite bottlenecks: running a Python or host loop between kernels burns milliseconds in launch latency and device stalls, while capturing static CUDA graphs forces frameworks to duplicate and re-instantiate separate graphs for every batch size, sequence length, paged-KV offset, decode step count, or MoE active token count.

Rime addresses execution at two integration depths, both live on `main`: **Stage 5** drops cleanly inside XLA:GPU without changing user frameworks, and **Stage 6** compiles whole StableHLO programs directly into monolithic, shape-polymorphic CUDA graphs via a standalone JAX PJRT plugin (`rime_cuda`).

| Stage | Scope | Crates | Status |
|---|---|---|---|
| 1 | Canonical Region DAG IR, Merkle keys, GPU/TPU facts, GBDT pricing | `rime-canon`, `rime-facts` | On `main` |
| 2 | Typed e-graph saturation, shared HLO/StableHLO fusion, HiGHS MILP, Lean-proved extraction | `rime-algebra`, `rime-highs`, `rime-fusion` | On `main` |
| 3 | Verified CuTe layout algebra, device-agnostic `TiledProgram`, async ring verifier, `DynamicWorkHeader` | `rime-cute`, `rime-schedule` | On `main` |
| 4 | Direct PTX (`sm_80` to `sm_120a`), unified SSA/PTX optimizer at `certify_kernel`, Mosaic TPU MLIR | `rime-ptx`, `rime-mosaic-tpu` | On `main` |
| 5 | In-process `librime_xla.so` composite pass inside XLA:GPU and XLA FFI v0.5 bundles | `rime-xla`, `rime-ffi` | On `main` |
| 6 | Whole-step planner, monolithic CUDA graphs, `rime_host` and `rime_cuda` PJRT plugins | `rime-graph`, `rime-runtime`, `rime-pjrt*` | On `main` |

## Stage 5: in-process XLA:GPU pass (`librime_xla.so`)

Stage 5 lets existing JAX/XLA workloads adopt Rime kernels incrementally without replacing XLA's whole-program runtime. XLA:GPU dynamically loads `librime_xla.so` directly from the `rime` Python wheel (zero Bazel rebuild of `jaxlib` required when Rime updates) and calls it at two narrow seams:

1. **Post-SPMD composite lowering (`RimeCompositeRewriter`):** frontends emit `stablehlo.composite` ops named `rime.<family>` carrying the exact same computation in plain StableHLO as their decomposition body. Because lowering runs *after* SPMD partitioning, single-device and explicitly local multi-GPU ops arrive with concrete per-device shapes. `rime_xla_plan_region_or_reference` (backed by `rime-fusion` and `rime-ptx`) inspects each composite and legal surrounding epilogues. Accepted regions become layout-constrained `__rime$kernel` custom calls with explicit operand-to-output aliasing; declined regions stay intact for XLA's immediately following `CallInliner`. Wherever a vendor kernel (cuBLAS, cuDNN, or FlashAttention-3) is faster on a given shape and GPU, Rime returns `RIME_XLA_STATUS_REFERENCE` so XLA emits the vendor kernel while keeping identical math on CPU, TPU, and every GPU.
2. **Native thunk folding (`EmitRimeNativeCustomCall`):** after XLA's layout and buffer assignment, the custom-call handler verifies exact slice equality for aliases, rejects partial overlaps, compiles the kernel through `rime_xla_compile_kernel`, and emits a native `xla::gpu::CustomKernelThunk` directly inside XLA's `ThunkSequence` with automatic payload deduplication across identical layers.

<!-- ILLUSTRATION: Stage 5 XLA:GPU Seam vs Stage 6 Standalone Monolithic CUDA Graph - Side-by-side comparison showing Stage 5 intercepting rime.* composites inside XLA's HLO pipeline (with portable fallback and vendor deference) versus Stage 6 compiling an entire multi-device StableHLO step into one standalone CUDA graph under rime_cuda PJRT. -->

## Stage 6: `rime_cuda` PJRT and monolithic shape-polymorphic CUDA graphs

Linux wheels bundle `librime_pjrt_cuda.so` as an opt-in `[jax_plugins]` plugin (`rime_cuda`). Ordinary CPU and XLA CUDA processes never load it; deviceless `jax.experimental.topologies.get_topology_desc(..., platform="rime_cuda")` works with no GPU driver installed; live execution requires NVIDIA driver 570+ (CUDA 12.8 through 13.x) and adapts child-graph ownership and target PTX ISA at runtime:

```sh
# Reference host plugin (CPU verification against XLA CPU)
cargo build --manifest-path rust/Cargo.toml -p rime-pjrt-host --release
PJRT_NAMES_AND_LIBRARY_PATHS=rime_host:rust/target/release/librime_pjrt_host.so \
  JAX_PLATFORMS=rime_host python train.py

# Standalone CUDA PJRT plugin (bundled inside the rime wheel)
JAX_PLATFORMS=rime_cuda python train.py
```

Stage 6 eliminates host-loop stalls and per-shape graph duplication by combining four mechanisms into one monolithic CUDA graph:

### 1. Fixed-address 4 KiB `DynamicWorkHeader` (O(1), `<1 µs` host patch)

Rather than duplicating a CUDA graph per shape or patching individual kernel nodes via `cuGraphExecKernelNodeSetParams`, `rime-schedule::dynamic_work` defines one fixed-address 4 KiB (`#[repr(C, align(64))]`) mapped/pinned state header shared identically by `rime-ptx` kernels and `rime-runtime`:

- **Cache line 0 (bytes `0..64`):** global dynamic shape and control words patched by the host before replay (`active_rows`, `num_tiles_x`, `num_tiles_y`, `num_tiles_z`, `decode_steps`, `loop_passes`, `early_exit_mask`, `branch_selector`, `moe_active_tokens`, `moe_active_experts`, `kv_active_slots`).
- **Cache line 1 (bytes `64..128`):** device-updated iteration and early-exit scratch (`decode_iter`, `loop_iter`, `early_exit_flag`).
- **Cache line 2 (bytes `128..192`):** device pointers and capacities to three variable-length side tables (`RowKv` decode KV reads/starts/page offsets, stage-tile counts, and auxiliary words), sized to the program so no static row or stage cap exists.

Updating dynamic shape state before replaying a whole training or decode step is a single `<1 µs` O(1) write into the fixed header page.

### 2. Persistent dynamic work scaling and ~20 ns idle-CTA exit

Persistent `TiledProgram` kernels launch at fixed grid dimensions matching the device's SMs instead of resizing grids on the host. On entry, each CTA reads `num_tiles_{x,y,z}` or `active_rows` directly from `DynamicWorkHeader` (`ld.global.u32 [%rd_hdr + OFF_*]`). Active CTAs loop cleanly across the current step's work tiles; excess CTAs past the live tile bound exit immediately in roughly 20 ns without touching shared memory or tensor cores.

### 3. Device-side control flow (`WHILE`/`IF`/`SWITCH`) and PDL edges

`rime-runtime` emits `while`, `if`, and `case` directly as native CUDA Graph conditional nodes driven by `DynamicWorkHeader` and device scratch handles, keeping whole decode loops and routed branches on the GPU with zero host round-trips. Between adjacent dependent kernels on Hopper and Blackwell (`sm_90a+`), `rime-runtime` emits Programmatic Dependent Launch (PDL) graph edges (`griddepcontrol.wait` / `.launch_dependents`), letting the downstream kernel start its CTA launch, parameter loads, and address setup while the upstream kernel finishes writing its final epilogue tiles.

### 4. Static workspace packing and deadlock-free multi-GPU NCCL (`rime-graph`, `rime-pjrt`)

- **Minimal waits and non-overlapping workspaces (`rime-graph`):** computes the minimal dependency edges needed to preserve read/write order and packs transient activations into a minimal static workspace. `Rime.Graph.Check` (Level 1 Lean-proved on extracted Rust) verifies every accepted plan before execution so no two simultaneously live tensors can alias the same workspace bytes.
- **SPMD partitioning and deadlock-free collectives (`rime-pjrt/src/partition`, `Rime.Graph.Ranks`):** preserves explicit `in_shardings`, `out_shardings`, and `shard_map` constraints, solves unannotated axes via pairwise cost optimization, keeps partial sums unreduced across loop iterations until needed, lowers exchanges (`psum`, `all_gather`, `psum_scatter`, `all_to_all`, `ppermute`) to NCCL inside the CUDA graph, and checks identical branch conditions across ranks (`alike.rs`) plus extracted rank-consistency (`Rime.Graph.Ranks::never_stuck`) so multi-GPU `WHILE`/`IF` graphs cannot hang waiting on a diverging peer.
- **Complete StableHLO lowering:** recognized `rime.*` composites and BF16 matmuls lower to Stage 4 tensor-core kernels, while all other supported StableHLO ops (elementwise, broadcasts, transposes, slices, pads, reductions, dots, gathers, atomic scatters, dynamic slices/updates, RNG, windowed reductions, convolutions, and shared-memory/merge sorts including `top_k`) lower to certified `rime_ptx::codegen::loops` kernels. Complex numbers and linear algebra are refused by name at compile time.

<!-- ILLUSTRATION: 4 KiB DynamicWorkHeader + Persistent Idle-CTA Exit + PDL Graph Timeline - Interactive diagram showing a <1 us host patch to cache lines 0-2 of DynamicWorkHeader driving persistent CTAs (active CTAs compute, idle CTAs exit in ~20 ns), WHILE/IF/SWITCH device conditionals, PDL overlapped edges, and deadlock-free multi-rank NCCL collectives. -->

## Next

- **Wider cross-template fusion:** collapsing remaining imperative family builders onto `TiledProgram` + `rime-cute` and extending `rime-fusion` across arbitrary adjacent tile ops.
- **Collective overlap and silicon qualification:** overlapping concurrent NCCL collectives with each other and expanding physical-GPU qualification of Stage 6 training workloads beyond emulated B200/H100/A100 (`nvgpu-lean`) runs.
- **Standalone CLI and non-JAX frontends:** adding `rime compile`, `rime explain`, and `rime verify` CLI commands with structured JSON output alongside JAX PJRT.
