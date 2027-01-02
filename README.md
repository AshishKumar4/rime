<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" alt="Rime" width="960">
</picture>

# Rime

Formally verified GPU tensor compiler and runtime in Rust

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-0284c7)](LICENSE)

[Documentation](https://rime.dewml.dev) · [Tutorials](https://rime.dewml.dev/tutorials/first-graph/) · [Verification](https://rime.dewml.dev/guides/verification/) · [Architecture](rust/docs/architecture.md) · [nvgpu-lean](https://nvgpu.dewml.dev) · [Dew](https://dewml.dev)
</div>

Rime is a GPU tensor compiler and runtime written in Rust. Its nine core compiler crates enforce `#![forbid(unsafe_code)]`, require no build-time CUDA or `jaxlib` linkage, and extract directly to Lean 4 via Charon and Aeneas so machine-checked proofs verify the shipping Rust for exact MILP optimality certificates, unbounded CuTe layout and swizzle bijectivity, numerical exactness, static workspace non-overlap, and cross-rank collective deadlock freedom. Narrow FFI, solver, OS filesystem, PJRT, and CUDA runtime boundary modules carry Verus SMT proofs directly over the production Rust, complemented by Miri and Kani checks.

Rime compiles tensor graphs through canonical Merkle keys, algebraic CuTe layouts (`rime-cute`), typed e-graph saturation with HiGHS MILP extraction, a device-agnostic `TiledProgram` schedule IR, direct Ampere/Hopper/Blackwell PTX codegen (`sm_80` to `sm_120a`) with a unified post-lowering SSA/PTX optimizer at `certify_kernel`, an in-process XLA:GPU composite pass (`librime_xla.so`), and a standalone `rime_cuda` JAX PJRT plugin that runs whole training and decode steps as single shape-polymorphic CUDA graphs via `DynamicWorkHeader`.

APIs and wire formats are still changing (`0.2.23-rc.*`). Where vendor libraries (cuBLAS, cuDNN, FlashAttention-3) remain faster on a shape or GPU, Rime reports `RIME_XLA_STATUS_REFERENCE` so callers keep the vendor kernel while Rime's schedules improve.

## Contents

- [Core subsystems](#core-subsystems)
- [Using Rime](#using-rime)
- [Pipeline and workspace crates](#pipeline-and-workspace-crates)
- [Guarantees, proof depth, and evidence](#guarantees-proof-depth-and-evidence)
- [Prior art and current limits](#prior-art-and-current-limits)
- [Building, checking, and packaging](#building-checking-and-packaging)
- [Status and roadmap](#status-and-roadmap)
- [Related](#related)

## Core subsystems

- **Canonical graphs and disjoint cache keys (`rime-canon`):** canonicalizes tensor graphs in `O(V + E + B + sum(d log d))` time and splits identity into `SemanticKey` (computation), `TargetArtifactKey` (target GPU, facts digest, schedule digest, and assembler fingerprint), and `LocalExecKey` (process-local handle). Lean proves equal digests denote identical graph structure up to BLAKE3 collisions.
- **Sourced hardware catalog and calibrated roofline pricing (`rime-facts`):** models NVIDIA GPUs (`sm_75` through `sm_121a`) and TPUs (`v2` through `7x`) with explicit target matching (`Sm90` never silently promotes to `Sm90a`), exact 34-limb summation (`ExactSum`), roofline `Work`/`Rates`/`Chain` pricing, and a residual GBDT calibrator with a Lean-proved canonical byte codec.
- **Verified algebraic CuTe layouts (`rime-cute`) and `TiledProgram` (`rime-schedule`):** pure `#![forbid(unsafe_code)]` hierarchical layouts (`compose`, `complement`, `coalesce`, `logical_divide`, `zipped_divide`, `logical_product`), Hopper/Blackwell `Swizzle` involutions (`B128_ATOM32B`, `B128_ATOM64B`), `SmemStorage` overlay cursor, Blackwell 128x4 block-scaled FP4/MXFP8 layouts, `CopyAtom`/`TiledCopy`, and `MmaAtom`/`TiledMma`, with Lean 4 proofs linking descriptors to `nvgpu-lean`'s `wgmma` and `tcgen05` decoders. `TiledProgram` lowers to both NVIDIA PTX (`rime-ptx`) and XLA:TPU Mosaic MLIR (`rime-mosaic-tpu`).
- **Typed e-graph fusion and HiGHS MILP extraction (`rime-algebra`, `rime-highs`, `rime-fusion`):** runs parallel equality saturation over typed regions (including online walk decoupling, turning two-pass softmax into one-pass online recurrences) and shares HLO/StableHLO fusion across Stage 5 and Stage 6. Static MIT HiGHS sits outside the trusted base: Lean-proved `check_choice`, `check_optimal`, and `check_search_cover` reject any infeasible, cyclic, or mispriced extraction.
- **Direct PTX codegen, unified SSA/PTX optimizer, and protocol audit (`rime-ptx`):** emits typed PTX across `sm_80` through `sm_120a` (Ampere `mma.sync`/`cp.async`, Hopper `wgmma`/TMA/clusters, Blackwell `tcgen05.mma`/TMEM/MXFP8/NVFP4/PDL) for dense and MoE grouped GEMM, Split-K GEMV, fused linear cross-entropy, FlashAttention prefill/decode/QSA, chunked and single-step recurrences, depthwise Conv1D, composable row ops, and general StableHLO `loops` kernels. Every kernel flows through ONE funnel (`certify_kernel`): `optimize_kernel` lifts the typed body to SSA CFG form and runs target-parameterized idle-barrier pruning, prefix convergence, loop-invariant placement, dominated GVN, algebraic/address simplification, DCE, sinking, and live-interval register coalescing, followed by static ABI/transaction checks and happens-before protocol and pipeline overlap auditing. Isolated `ptxas` and `nvdisasm` subprocesses inspect registers, spills, and SASS without build-time CUDA linkage.
- **XLA:GPU pass and standalone `rime_cuda` PJRT runtime (`rime-xla`, `rime-ffi`, `rime-graph`, `rime-runtime`, `rime-pjrt*`):** Stage 5 loads `librime_xla.so` inside XLA:GPU to lower `rime.*` `stablehlo.composite` ops into native `CustomKernelThunk`s. Stage 6 bundles an opt-in `rime_cuda` PJRT plugin (`JAX_PLATFORMS=rime_cuda`), minimal-wait scheduling and workspace packing (`rime-graph`), multi-device sharding partitioning over NCCL, and monolithic shape-polymorphic CUDA graphs with `WHILE`/`IF`/`SWITCH` conditional nodes, PDL edges, and a fixed-address 4 KiB `DynamicWorkHeader` patched in place before replay without rebuilding graphs per shape.

## Using Rime

### Rust

Query hardware catalogs, compose verified CuTe layouts, price work, and hash canonical graphs with no GPU or Python runtime:

```rust
use rime_canon::graph::{CanonArena, NodeKind};
use rime_canon::keys::{ArtifactRecipe, SemanticKey, TargetArtifactKey};
use rime_cute::{Layout, SwizzleMode};
use rime_facts::catalog::target_by_generation;
use rime_facts::work::{Work, nvfp4_product};
use rime_facts::{AssemblerFingerprint, TargetSm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sm103 = target_by_generation("sm103")?;
    let work: Work = nvfp4_product(4096 * 4096, 4096, false);

    // Verified CuTe layout and B128 swizzle involution (proved in Lean 4).
    let tile = Layout::row_major(&[128, 64])?;
    let swizzled = SwizzleMode::B128.apply(tile.crd2idx(65)? as u32);

    let mut arena = CanonArena::new();
    let x = arena.alloc_node(NodeKind::Str, b"x:bf16[4096,4096]")?;
    let root = arena.alloc_node(NodeKind::Sequence, b"matmul_tn")?;
    arena.set_children(root, &[x, x])?;
    let digest = arena.finalize(root)?;

    let assembler = AssemblerFingerprint {
        version: (13, 4, 0),
        build_id: "ptxas-13.4".into(),
        binary_blake3: [0; 32],
        flags: vec![],
    };
    let artifact = TargetArtifactKey::derive(&ArtifactRecipe {
        semantic_key: SemanticKey(digest.digest),
        target_sm: TargetSm::Sm103a,
        target_facts_digest: [0; 32],
        schedule_layout_digest: [0; 32],
        compiler_options_digest: [0; 32],
        abi_version: 1,
        schema_version: 1,
        rules_revision: 1,
        assembler: &assembler,
    });

    println!(
        "bf16_peak={:?} swizzled={} artifact={} work={:?}",
        sm103.bf16_peak(),
        swizzled,
        artifact.to_hex(),
        work,
    );
    Ok(())
}
```

### Python

Install the `cp312-abi3` Linux wheel (`x86_64` or `aarch64`):

```bash
uv pip install rime --extra-index-url https://pypi.dewml.dev/simple
```

Or build the wheel locally from this checkout:

```bash
python3 rust/packaging/release.py wheel --out-dir dist
```

The wheel exposes `CanonSession`, `RegionBuilder`, `facts_catalog_targets`, `derive_target_artifact_key`, `codegen_emit_stage4_gemm_ptx`, `assemble_and_inspect`, `.rimekb` bundle APIs, XLA FFI capsules (`ffi_handler_capsule`), `librime_xla.so`, and the opt-in `rime_cuda` JAX PJRT plugin (`librime_pjrt_cuda.so`). Ordinary CPU and XLA CUDA processes never load `librime_pjrt_cuda.so`; deviceless `jax.experimental.topologies.get_topology_desc(..., platform="rime_cuda")` works with no GPU driver installed, while live `JAX_PLATFORMS=rime_cuda` requires NVIDIA driver 570+ (CUDA 12.8 through 13.x).

## Pipeline and workspace crates

```text
  Tensor graph / StableHLO / Region IR (JAX, Rust, or Python)
                  |
                  v
   [ Stage 1: rime-canon + rime-facts ]     Canonical DAG, Merkle keys, GPU/TPU facts + GBDT pricing
                  |
                  v
   [ Stage 2: rime-algebra + rime-highs     Typed e-graph saturation, shared HLO/StableHLO fusion,
              + rime-fusion ]               in-process HiGHS MILP + Lean-proved extraction checker
                  |
                  v
   [ Stage 3: rime-cute + rime-schedule ]   Verified CuTe layouts, TiledProgram, async ring verifier,
                                            4 KiB DynamicWorkHeader ABI
                  |
                  v
   [ Stage 4: rime-ptx | rime-mosaic-tpu ]  Direct PTX (sm_80..sm_120a) + unified SSA/PTX optimizer
                                            at certify_kernel + protocol audit | Mosaic TPU MLIR
                  |
                  v
   [ Stage 5: rime-xla + rime-ffi ]         In-process librime_xla.so pass + .rimekb bundles + XLA FFI
   [ Stage 6: rime-graph + rime-runtime     Whole-step ordering, workspace packing, monolithic CUDA
              + rime-pjrt* ]                graphs (WHILE/IF/SWITCH/PDL/NCCL), rime_cuda PJRT plugin
```

| Crate | Safety / Verification | Role |
|---|---|---|
| `rime-cute` | `#![forbid(unsafe_code)]`, Lean 4 | CuTe layout algebra, Hopper/Blackwell swizzles, `SmemStorage`, sub-byte/block-scale FP4/MXFP8 layouts, `TiledCopy`, `TiledMma` |
| `rime-facts` | `#![forbid(unsafe_code)]`, Lean 4, Kani | Explicit `TargetSm`, GPU/TPU SKU catalog, `Work`/`Rates`/`Chain` pricing, `ExactSum`, residual GBDT calibration |
| `rime-canon` | `#![forbid(unsafe_code)]`, Lean 4, Kani | Canonical graph hashing, typed Region DAG IR, disjoint `SemanticKey` / `TargetArtifactKey` / `LocalExecKey` |
| `rime-algebra` | `#![forbid(unsafe_code)]`, Lean 4, Verus, Kani | Typed relational e-graph, online walk rules, rewrite proof tracks, MILP formulation, `check_choice` / `check_optimal` / `check_search_cover`, Verus-proved remat liveness |
| `rime-schedule` | `#![forbid(unsafe_code)]`, Lean 4 | Device-agnostic `KernelSchedule` and `TiledProgram`, async ring transition system, 4 KiB `DynamicWorkHeader` ABI |
| `rime-fusion` | `#![forbid(unsafe_code)]` | Shared HLO/StableHLO graph recognition, product/row hook fusion, and CM02 cost-guided lowering for Stages 5 and 6 |
| `rime-graph` | `#![forbid(unsafe_code)]`, Lean 4 | Whole-step minimal-wait ordering, workspace packing, and cross-rank collective deadlock verification |
| `rime-ptx` | `#![forbid(unsafe_code)]`, Lean 4, protocol audit | Typed PTX IR, `sm_80` to `sm_120a` codegen, unified `codegen/opt/` SSA/PTX optimizer at `certify_kernel`, isolated `ptxas`/`nvdisasm` ELF64/SASS inspection |
| `rime-mosaic-tpu` | `#![forbid(unsafe_code)]` | Lowers `KernelSchedule` / `TiledProgram` IR to XLA:TPU Mosaic MLIR (`v5e`, `v5p`, `v6e`, `tpu7x`) with `rime-cute` VMEM layouts |
| `rime-fs` | Audited OS boundary, Verus, Miri, Spock | Root-anchored, handle-relative no-follow POSIX I/O, bounded reads, durable atomic rename publication |
| `rime-highs` | Audited C-API FFI, Verus | Static MIT HiGHS MILP oracle (untrusted; every output validated by `rime-algebra`) |
| `rime-ffi` | Audited FFI, Verus, Miri, Kani, Spock | XLA FFI v0.5 handlers, `.rimekb` bundle codec, verified `ImageRegistry` |
| `rime-xla` | Safe core + audited C ABI, Lean 4, Verus, Miri | `librime_xla.so`, in-process `rime.*` composite pass, C99/C++17 binary wire codec for XLA:GPU |
| `rime-py` | PyO3 `abi3-py312` | Native `_rime` Python extension with zero build-time CUDA or `jaxlib` linkage |
| `rime-pjrt`, `rime-pjrt-host` | `#![deny(unsafe_code)]`, Verus, Miri | PJRT C API (v0.120) StableHLO compiler and reference host plugin |
| `rime-pjrt-cuda` | `#![deny(unsafe_code)]`, Verus | Opt-in `rime_cuda` PJRT plugin for CUDA devices with multi-device sharding partitioning over NCCL (built when named) |
| `rime-pjrt-client` | C harness | C PJRT client checking struct layouts and plugin behavior |
| `rime-runtime` | Audited CUDA boundary, Verus | `cuda-core` loader, ABI-checked launches, monolithic CUDA graphs (`WHILE`/`IF`/`SWITCH`, PDL, `DynamicWorkHeader`, NCCL; needs CUDA 13 headers) |

## Guarantees, proof depth, and evidence

Rime separates guarantees mechanically proved on the shipping Rust from model-level lemmas and empirical tests so readers know exactly what rests on a machine-checked proof and what rests on testing:

| Level | Guarantee | Mechanism and scope | Why finite testing cannot establish it |
|---|---|---|---|
| **Level 1** (Extracted Rust -> Lean 4, zero `sorry`, standard axioms) | Certificate-checked MILP optimality (`rime-algebra`) | `check_choice`, `check_optimal`, and `check_search_cover` extracted from shipping Rust validate untrusted HiGHS outputs | Certifies feasibility, acyclicity, JAX typing, and exact lexicographic optimality over the modeled objective and rewrite search space |
| **Level 1** (Extracted Rust -> Lean 4) | Unbounded CuTe layout, swizzle, and block-scale safety (`rime-cute`) | `Layout` algebra (`compose`, `complement`, `divide`), `Swizzle` involutions, `swizzle_banks` 8-row bank-conflict freedom, `SmemStorage` non-overlap, 128x4 FP4/MXFP8 scale bijections, and `nvgpu-lean` descriptor agreement | Holds across *all* legal shapes and tile sizes rather than finite tested geometries |
| **Level 1** (Extracted Rust -> Lean 4) | Numerical exactness and instruction refinement (`rime-facts`, `rime-algebra`, `rime-ptx`) | 34-limb `ExactSum` permutation invariance and monotonicity, lossless dtype containment, strict zero-divisor avoidance, `check_cert` rewrite soundness, and `Rime/Ptx/{Semantics,Floats}.lean` refinement against `nvgpu-lean` | Eliminates order-dependent objective drift and silent narrowing across all bit encodings |
| **Level 1** (Extracted Rust -> Lean 4) | Workspace non-overlap and collective deadlock freedom (`rime-graph`, `rime-canon`) | `Rime.Graph.Check` validates step dependency order and static workspace non-overlap; `Rime.Graph.Ranks` (`never_stuck`) proves accepted rank schedules never deadlock; `rime-canon` proves equal digests imply isomorphic structure up to BLAKE3 collisions | Guarantees zero workspace corruption and zero cross-rank collective hang across arbitrary loop turns |
| **Level 1** (Verus Z3 SMT on production Rust, zero `assume_specification`) | Memory safety across `unsafe` FFI and runtime boundaries (`rust/verus/`) | Eight harnesses directly `#include` production boundary modules (`rime-xla`, `rime-ffi`, `rime-highs`, `rime-fs`, `rime-algebra::remat::live`, `rime-pjrt`, `rime-runtime`, `rime-pjrt-cuda`) | Proves bounds, alignment, non-aliasing, struct offsets, `DynamicWorkHeader` table layout, and remat peak memory for all inputs |
| **Level 2** (Formal model, conditional lemma, or concrete kernel in Lean 4) | CFG opt invariants (`Rime/Ptx/Opt.lean`), single-ring protocol (`Rime/Schedule/Protocol.lean`), conditional graph lemmas (`GraphPruning.lean`), and concrete `ElemAddEndToEnd` | Proved with zero `sorry` on formal IR/CFG models (not yet Aeneas-extracted from `opt/*.rs` or live emitters) or for one real `ptxas`-compiled `sm_90a` 256-element `f32` vector add | Verifies core algorithms and provides a concrete graph-to-SASS witness while live-emitter extraction remains in progress |
| **Level 3** (Empirical verification, not formally proved) | `ptxas`/`nvdisasm` register and spill checks, `certify_kernel` protocol/overlap audit, Miri, Kani, Spock, and `nvgpu-lean` / silicon differential runs | Real ELF assembly checks, abstract-interpreter happens-before auditing, UB/provenance tests, bounded model checks, and emulated/physical GPU execution | Validates assembler output, third-party libraries, and hardware behavior outside the formal boundary |

What is **not** proved: `rustc`, `ptxas`, the CUDA driver, hardware silicon, HiGHS (untrusted oracle checked by Lean-proved validators), allocator OOM past `isize::MAX`, and whole-compiler semantic equivalence beyond the extracted crates and concrete `ElemAddEndToEnd`.

## Prior art and current limits

| System | Primary focus | Strengths | How Rime differs |
|---|---|---|---|
| **CUTLASS / CuTe** | C++ GPU kernel templates and layout algebra | Peak hand-tuned NVIDIA GEMM/attention reference | Rime adapts CuTe layouts into `#![forbid(unsafe_code)]` Rust with Lean 4 proofs (`rime-cute`), adds graph-level e-graph/MILP fusion, a unified PTX optimizer, and a PJRT runtime. |
| **Triton** | Python block-level kernel DSL (MLIR/LLVM) | Fast single-kernel authoring across vendors | Rime compiles whole graphs (Stage 5 XLA pass and Stage 6 PJRT plugin) directly to typed PTX with formal verification rather than per-kernel Python lowering via LLVM. |
| **ThunderKittens / TileLang** | C++ / TVM-backed Python tile DSLs | Productive Hopper/Blackwell warp-tile authoring | Focus on authoring individual kernels; neither provides verified graph canonicalization, MILP extraction, or a standalone PJRT CUDA-graph runtime. |
| **OpenXLA / TVM Relax / IREE / MLIR** | Production multi-backend graph compilers | Broad operator coverage, mature vendor library integration | Built on large C++ pass stacks without Aeneas/Lean 4 or Verus proofs over compiler code; Rime currently plugs into XLA:GPU (Stage 5) while building a verified standalone PJRT alternative (Stage 6). |
| **Halide** | Algorithm/schedule separation with bounds checks | Seminal schedule representation and autoscheduling | Designed around image/array pipelines rather than Hopper/Blackwell TMA/`wgmma`/`tcgen05` pipelines and distributed StableHLO graphs. |
| **egglog** | Datalog-based equality saturation | General relational e-graph engine | Rime embeds a typed e-graph directly in `#![forbid(unsafe_code)]` Rust (`rime-algebra`) coupled to HiGHS MILP DAG extraction and Lean-proved optimality checkers. |

Current limits:

- **Performance parity is ongoing:** Rime does not claim to beat cuBLAS, cuDNN, or FlashAttention-3 everywhere. Stage 5 returns `RIME_XLA_STATUS_REFERENCE` where vendor libraries still win while schedule and optimizer work closes remaining gaps.
- **Stage 6 coverage and hardware qualification:** `rime_cuda` refuses complex numbers and linear algebra by name, does not yet overlap concurrent NCCL collectives with each other, and has primarily been qualified on emulated B200/H100/A100 (`nvgpu-lean`) with ongoing physical-GPU qualification.
- **Unstable interfaces:** crate APIs, `.rimekb` schemas, and Python wheel exports change between release candidates.

## Building, checking, and packaging

The Rust workspace builds on Linux (`x86_64` and `aarch64`) using the toolchain pinned in `rust-toolchain.toml`:

```bash
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --release
```

Run the formal and memory-safety checks:

```bash
sh tools/aeneas_lean.sh
sh tools/verus.sh
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-algebra --features kani-pure
sh tools/miri.sh
# On-demand crash-recovery and concurrent-cache protocol checks:
spock check rust/spock/publish.spock rust/spock/observed.spock rust/spock/backing.spock
```

Build the standalone wheel (`rime-<version>-cp312-abi3-<platform>.whl` + PEP 658 metadata + SHA-256):

```bash
python3 rust/packaging/release.py wheel --out-dir dist
```

## Status and roadmap

| Stage | Scope | Status |
|---|---|---|
| Stage 1 | Canonical Region DAG IR, Merkle keys, GPU/TPU hardware catalog and GBDT pricing (`rime-canon`, `rime-facts`) | On `main` |
| Stage 2 | Typed e-graph, shared fusion (`rime-fusion`), in-process HiGHS MILP, Lean-proved extraction (`rime-algebra`, `rime-highs`) | On `main` |
| Stage 3 | Verified CuTe layouts (`rime-cute`), device-agnostic `TiledProgram`, async ring protocol, `DynamicWorkHeader` (`rime-schedule`) | On `main` |
| Stage 4 | Direct PTX codegen (`sm_80` to `sm_120a`), unified SSA/PTX optimizer at `certify_kernel`, protocol/overlap audit (`rime-ptx`), Mosaic TPU MLIR (`rime-mosaic-tpu`) | On `main` |
| Stage 5 | In-process `librime_xla.so` pass (`rime-xla`) and XLA FFI v0.5 handlers (`rime-ffi`) over `rime.*` `stablehlo.composite` ops | On `main` |
| Stage 6 | Standalone StableHLO compiler, `rime-graph` planner, `rime-runtime` monolithic CUDA graphs (`WHILE`/`IF`/`SWITCH`, PDL, NCCL), `rime-pjrt-host`, and `rime_cuda` PJRT plugin | On `main` (expanding fusion, collective overlap, and physical-GPU qualification) |

## Related

- [nvgpu-lean](https://nvgpu.dewml.dev) ([AshishKumar4/nvgpu-lean](https://github.com/AshishKumar4/nvgpu-lean)): Lean 4 NVIDIA GPU simulator used to verify, race-check, and time Rime's generated Ampere, Hopper, and Blackwell kernels and prove `ElemAddEndToEnd`.
- [Dew](https://dewml.dev) ([AshishKumar4/dew](https://github.com/AshishKumar4/dew)): JAX/Flax model training library built on Rime.

## License

Apache-2.0. See [LICENSE](LICENSE). The Python wheel statically links HiGHS under the MIT license ([licenses/highs-LICENSE](licenses/highs-LICENSE)); `rime-ptx::codegen::opt` adapts pass structures from `rysana-os/ftlc` under the MIT license.
