---
title: Architecture and compiler pipeline
description: How Rime unifies layout algebra (rime-cute), multi-CTA scheduling (TiledProgram), target-parameterized SSA/PTX optimization (codegen/opt/), and protocol/overlap auditing at the single certify_kernel funnel.
---

Rime separates pure compiler logic into nine `#![forbid(unsafe_code)]` Rust crates that need neither CUDA nor Python at build time, while confining C++ solvers, POSIX syscalls, XLA, PJRT, and CUDA calls to narrow boundary crates verified with Verus, Miri, and Kani.

## Why hand-rolled per-kernel PTX breaks down

Writing separate imperative PTX emitters for GEMM, FlashAttention, linear recurrences, and row reductions across Ampere (`mma.sync` + `cp.async`), Hopper (`wgmma` + TMA), Blackwell (`tcgen05.mma` + TMEM + 2-CTA clusters), and Cloud TPU creates combinatorial bloat:

- Every family re-implements shared-memory swizzle formulas, descriptor bit-packing, mbarrier ring turns, and bounds guards independently.
- An instruction-level improvement (such as hoisting loop-invariant address math or coalescing live register intervals to eliminate local spills) only fixes the one emitter that received the patch.
- Subtle synchronization bugs (a missing `fence.proxy.async` before reusing a TMA ring slot, or an `mbarrier.expect_tx` byte count mismatch) hide inside raw string templates until they corrupt outputs on silicon.

Rime eliminates per-family PTX silos by composing three shared layers across all kernel families and targets: **`rime-cute`**, **`TiledProgram`**, and the single **`certify_kernel`** optimization and audit funnel.

<!-- ILLUSTRATION: Single-Funnel Compiler Architecture (rime-cute -> TiledProgram -> certify_kernel) - End-to-end flow showing GEMM, attention, recurrence, and row ops entering one rime-cute + TiledProgram IR and exiting either Mosaic TPU MLIR or NVIDIA PTX through the single certify_kernel gate (SSA opt -> static ABI/TMA check -> happens-before protocol & overlap audit). -->

## Layer 1: Algebraic layouts and swizzles (`rime-cute`)

`rime-cute` (`#![forbid(unsafe_code)]`, zero dependencies) implements CuTe's hierarchical layout algebra in total, overflow-checked integer arithmetic extracted directly to Lean 4:

- **Hierarchical layouts (`IntTuple`, `FlatLayout`, `Layout`):** represent arbitrary multi-dimensional thread, tile, shared-memory, and global-memory mappings and transform them algebraically via `compose`, `complement`, `coalesce`, `logical_divide`, `zipped_divide`, and `logical_product`.
- **Conflict-free shared-memory swizzles (`Swizzle`, `SwizzleMode`):** Hopper and Blackwell tensor cores read 8-row tiles of 16-byte atoms from shared memory. In an unswizzled row-major layout, all 8 rows of one column hit the same 4-byte shared-memory banks, serializing loads into an 8-way bank conflict. `SwizzleMode::B128` XORs the 16-byte atom column with the row index (`col ^ row`), permuting every 8-row column across 8 distinct banks (`Rime.Ptx.swizzle_banks` proves bank-conflict freedom and self-inverse involution across all 64-bit addresses).
- **Sub-byte block-scale layouts and overlay storage (`subbyte`, `storage`):** `blackwell_scale_factor_layout_128x4` computes the 512-byte Blackwell FP4/MXFP8 block-scale permutation bijectively (`Rime.Cute.blackwell_scale_factor_flat_128x4_spec`), while `SmemStorage` packs 128-byte-aligned tiles and overlays disjoint-lifetime buffers without overlap.
- **Hardware descriptor agreement:** `encode_smem_matrix_desc` and `encode_tcgen05_smem_desc` are proved directly against `nvgpu-lean`'s `NV.Async.Wgmma.Desc.decode` and `NV.Async.Tcgen05` decoders, so Rime's descriptor bit-packing cannot drift from hardware decoding.

<!-- ILLUSTRATION: B128 Shared-Memory XOR Swizzle Eliminating Bank Conflicts - Interactive 8x8 shared-memory bank grid comparing unswizzled column reads (8-way bank conflict pileup on bank 0) against rime-cute's B128 XOR permutation routing all 8 rows to 8 distinct banks with zero stalls. -->

## Layer 2: Device-agnostic schedules (`TiledProgram` in `rime-schedule`)

`rime-schedule` (`#![forbid(unsafe_code)]`) layers `TiledProgram` directly over `KernelSchedule` with zero NVIDIA-specific assumptions:

- **`GridRemap`:** bijective logical CTA coordinate remaps including L2-banded tile swizzling (`SwizzleGroup`) for shared weight/KV cache locality and longest-first causal attention scheduling (`CausalBandPartition`).
- **`ViewTileMap`:** linear global-to-tile window maps over grid axes and loop depths that mechanically verify disjoint output tile ownership across CTAs (unless explicitly combined via `DrainMode::ReduceAdd`) and detect edge tiles requiring tail bounds.
- **`TileOpAttachment` and `PhysicalSmemLayout`:** attach reductions (`Sum`, `Max`, `OnlineSoftmax`), elementwise prologue/epilogue `Hook` programs, and lifetime-checked physical shared-memory overlays.

Two backends lower the exact same `TiledProgram` IR:

- **NVIDIA GPUs (`rime-ptx::codegen::cute::schedule`):** lowers copies, barriers, and contractions across `sm_80` (`mma.sync` + `cp.async`), `sm_90a` (`wgmma` + TMA), `sm_100a`/`sm_103a` (`tcgen05.mma` + TMEM + 2-CTA), and `sm_120a`.
- **Google Cloud TPUs (`rime-mosaic-tpu`):** lowers the same `KernelSchedule` / `TiledProgram` IR to XLA:TPU Mosaic MLIR (`v5e`, `v5p`, `v6e`, `tpu7x`) using `rime-facts` TPU specs and `rime-cute` VMEM tile layouts.

## Layer 3: Unified SSA/PTX optimizer and `certify_kernel` funnel (`rime-ptx`)

Every NVIDIA kernel across `sm_80` through `sm_120a` constructs a typed `PtxKernel`/`PtxStmt` IR (never hand-concatenated unchecked PTX strings) and exits through **one** function: `certify_kernel`. No kernel can reach `ptxas` or a CUDA launch without passing all three stages inside `certify_kernel`:

### 1. Target-parameterized post-lowering SSA/PTX optimizer (`codegen::opt::optimize_kernel`)

Before emitting text, `optimize_kernel` lifts the typed `PtxKernel` into an SSA control-flow graph (`cfg::Function`) and runs one composable pass pipeline parameterized by `NvidiaTargetFacts` (zero per-SKU special-case silos):

1. `memory::idle_barriers`: prunes redundant barriers that separate no conflicting memory or register effects.
2. `convergence::common_prefixes` and `convergence::test_ahead`: hoists shared work out of divergent branches and simplifies loop-exit guards.
3. `placement::loops`: hoists loop-invariant address bases, descriptor updates, and stride arithmetic out of inner K-loops and tile loops.
4. `gvn::dominated` and `gvn::simplify`: eliminates redundant expressions across dominated CFG blocks and simplifies address/bitfield arithmetic.
5. `analysis::remove_dead` and `placement::sink`: deletes dead values and sinks definitions closer to uses to shorten live ranges.
6. `coalesce::allocate`: computes closed live intervals and colors virtual registers onto minimal physical names without aliasing live values across edges, eliminating register spills while keeping `ptxas` register pressure tight (`Rime/Ptx/Opt.lean` proves the CFG live-interval allocation and loop-cut invariants).

### 2. Static IR, ABI, and transaction verification

- `audit_kernel_ir`: verifies register declarations, operand widths, and strict PTX vocabulary.
- `static_buffer_starts`: computes exact per-buffer start alignment requirements statically from TMA interleave modes and global vector transfer widths in `O(|IR|)`.
- `check_transactions`: verifies every `mbarrier.expect_tx` byte count matches the TMA box transfers feeding that barrier.
- `verify_ptx_header_matches_abi`: binds the BLAKE3 digest of the emitted PTX text directly to `FormalKernelAbi` so launch descriptors and binaries cannot disagree.

### 3. Abstract-interpreter protocol and pipeline overlap audit (`audit_protocol`)

Under `cargo test` and `RIME_AUDIT=1`, `certify_kernel` executes the emitted kernel on whole clusters across ABI-derived boundary extents (below, at, and past one tile, across multiple barrier parity wraps) with **unknown tensor values** so synchronization that accidentally depends on tensor data is refused immediately.

- **Happens-before race checking:** tracks generic memory, async proxy memory, and Blackwell TMEM separately, catching wrong mbarrier arrival/byte counts, double-completed barriers before poll, reused ring slots before readers finish, missing proxy or `tcgen05` fences, register reuse under live async ops, and unbalanced TMEM allocations.
- **Five mandatory overlap rules (zero exemptions):** refuses any kernel that passes correctness by serializing its pipeline (`needed-waits`, `loads-in-flight`, `live-buffers`, `release-before-store`, and `coalesced-stores`).
- **Isolated binary inspection:** `ptxas` and `nvdisasm` run in isolated subprocesses with version fingerprinting to verify register counts, zero local-memory spills, and SASS without linking CUDA at build time.

<!-- ILLUSTRATION: SSA/PTX Optimizer Register-Interval Compression & Overlap Pipeline Audit - Two-panel visual: top shows overlapping virtual register intervals coalesced into tight physical lanes with zero local-memory spill; bottom shows a pipelined TMA/MMA ring passing live-buffers and release-before-store overlap rules versus a stalled serialized loop rejected by audit_protocol. -->

## Workspace crate map

### Safe compiler crates (`#![forbid(unsafe_code)]`)

| Crate | Role |
|---|---|
| `rime-cute` | CuTe layout algebra, Hopper/Blackwell swizzles, `SmemStorage`, Blackwell 128x4 FP4/MXFP8 block-scale layouts, `TiledCopy`, `TiledMma` |
| `rime-facts` | Explicit `TargetSm` identity (`sm_75` to `sm_121a`, TPU `v2` to `7x`), sourced `nvgpu-lean` facts, exact roofline `Work`/`Rates`/`Chain`, 34-limb `ExactSum`, GBDT/neural residual calibration, 2-second `online_cal` |
| `rime-canon` | Graph canonicalization in `O(V + E + B + sum(d log d))`, BLAKE3 Merkle digests, typed Region DAG IR, disjoint `SemanticKey` / `TargetArtifactKey` / `LocalExecKey` |
| `rime-algebra` | Typed relational e-graph, online walk decoupling, rewrite certificates (`check_cert`), MILP formulation, Lean-proved `check_choice`/`check_optimal`/`check_search_cover`, Verus-proved remat peak memory |
| `rime-schedule` | Backend-agnostic `KernelSchedule` and `TiledProgram`, async ring protocol, 4 KiB `DynamicWorkHeader` ABI |
| `rime-fusion` | Shared HLO/StableHLO graph recognition, product/row hook fusion, and cost-guided lowering for Stages 5 and 6 |
| `rime-graph` | Whole-step minimal-wait ordering, static workspace packing, and cross-rank collective deadlock checks |
| `rime-ptx` | Typed PTX IR, `sm_80` to `sm_120a` codegen, unified `codegen/opt/` SSA/PTX optimizer at `certify_kernel`, protocol/overlap audit, isolated `ptxas`/`nvdisasm` inspection |
| `rime-mosaic-tpu` | Lowers `KernelSchedule` / `TiledProgram` IR to XLA:TPU Mosaic MLIR (`v5e`, `v5p`, `v6e`, `tpu7x`) |

### Boundary, runtime, and plugin crates

| Crate | Role |
|---|---|
| `rime-highs` | Static MIT HiGHS C-API solver wrapper (untrusted oracle checked by `rime-algebra`) |
| `rime-fs` | Root-anchored, handle-relative no-follow POSIX I/O, bounded framed reads, atomic rename publication |
| `rime-ffi` | XLA FFI v0.5 handlers, `.rimekb` bundle codec, verified `ImageRegistry` |
| `rime-xla` | Safe `wire`/`plan`/`compile` core plus narrow C ABI producing `librime_xla.so` for XLA:GPU |
| `rime-py` | PyO3 `abi3-py312` bridge exposing `_rime` to Python with zero CUDA or `jaxlib` linkage |
| `rime-pjrt`, `rime-pjrt-host`, `rime-pjrt-cuda`, `rime-pjrt-client` | PJRT C API v0.120 plugins for JAX (`rime_host` reference and opt-in `rime_cuda` GPU plugin) plus C ABI client harness |
| `rime-runtime` | Loads `.rimekb` or PTX kernels via `cuda-core`, checks launches against `FormalKernelAbi`, and runs whole steps as monolithic CUDA graphs (requires CUDA 13 headers; built when named) |

## Next

- Explore global optimization and optimality certificates in [E-graphs, MILP, and optimality certificates](/guides/egraph-milp-optimality/).
- Read how Stage 5 and Stage 6 execute whole steps on GPUs in [Stage 5 XLA pass and Stage 6 CUDA graphs](/guides/replacing-xla/).
- Inspect every proof level and trust boundary in [Verification and checks](/guides/verification/).
