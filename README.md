<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" alt="Rime" width="960">
</picture>

# Rime

GPU tensor compiler in Rust

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-0284c7)](LICENSE)

[Documentation](https://rime.dewml.dev) · [Tutorials](https://rime.dewml.dev/tutorials/first-graph/) · [Architecture](rust/docs/architecture.md) · [Dew](https://dewml.dev) · [nvgpu-lean](https://nvgpu.dewml.dev)
</div>

Rime is a GPU tensor compiler written in Rust. It canonicalizes tensor graphs, estimates op costs against GPU and TPU hardware catalogs, runs a typed e-graph with MILP extraction, emits and assembles PTX/CUBIN kernels, and runs inside XLA:GPU as a C library (`librime_xla.so`) and XLA FFI runtime.

I started Rime to replace the slow Python e-graph, fusion, and kernel-lowering code in [Dew](https://github.com/AshishKumar4/dew), a small JAX training library I am building. Over time, the goal is to grow Rime into a standalone GPU compiler and runtime that can replace XLA's GPU path end to end.

Rime is very new and changes quickly. Crate APIs, wire formats, and the Python wheel interface are not stable yet. [Status and roadmap](#status-and-roadmap) lists what works on `main` today and what is still in progress.

## Contents

- [What it does today](#what-it-does-today)
- [Using Rime](#using-rime)
- [Pipeline and crates](#pipeline-and-crates)
- [Building and checking](#building-and-checking)
- [Packaging](#packaging)
- [Status and roadmap](#status-and-roadmap)
- [Related](#related)

## What it does today

- **Canonical graphs and cache keys (`rime-canon`).** Turns tensor regions into a canonical DAG with deterministic Merkle digests, splitting `SemanticKey` (what the graph computes), `TargetArtifactKey` (target GPU plus assembler version/flags), and `LocalExecKey` (process-local handle). Lean proves that two equal digests are of one structure, cycles included, unless BLAKE3 collides on the two streams hashed. `canonical_key` hashes plain Python values the same way.
- **Hardware catalog and roofline pricing (`rime-facts`).** Models NVIDIA GPUs (`sm_75` through `sm_121a`) and TPUs (`v2` through `7x`) with explicit target matching (`sm_90` never silently promotes to `sm_90a`) and compute/memory/copy roofline work chains. A residual calibrator corrects the prices from measured launches, scores itself on the groups it was not fitted to, and saves to canonical bytes; Lean proves that the codec of its fitted state and ensemble decodes what it encoded, bit for bit.
- **Typed e-graph fusion and MILP extraction (`rime-algebra`, `rime-highs`).** Runs parallel equality saturation over typed tensor regions in Rust, solves DAG extraction in process with MIT-licensed HiGHS, and checks every solver proposal for feasibility, acyclicity, types, and exact objective cost before accepting it.
- **Schedule IR and direct PTX/CUBIN codegen (`rime-schedule`, `rime-ptx`).** Models async/TMA/tcgen05 schedules and emits direct PTX across `sm_80` through `sm_120a` for dense and MoE grouped GEMM, Split-K decode GEMV, fused linear cross-entropy, FlashAttention prefill/decode/QSA, chunked and single-step recurrences, depthwise Conv1D, and composable row ops. Runs `ptxas` and `nvdisasm` as isolated subprocesses with version fingerprinting and inspects compiled ELF64 CUBINs and SASS without linking CUDA at build time.
- **XLA:GPU integration and runtime bundles (`rime-xla`, `rime-ffi`, `rime-py`).** Packages compiled kernels into content-addressed `.rimekb` bundles, registers XLA FFI v0.5 handlers, compiles the `rime.*` `stablehlo.composite` ops through `librime_xla.so` with TMA and PDL descriptors, and exposes the compiler to Python through a `cp312-abi3` wheel (`rime`) with no build-time CUDA or `jaxlib` dependency.
- **Structured errors and machine-readable outputs.** Resource limits, illegal targets, and rejected extractions return typed Rust error enums and explicit cost breakdowns instead of falling back silently, which makes Rime straightforward to drive from scripts or coding agents as well as by hand.

## Using Rime

### Rust

Add the crates you need from `rust/crates/`. Querying target catalogs, pricing work, and hashing a canonical graph needs no GPU and no Python runtime:

```rust
use rime_canon::graph::{CanonArena, NodeKind};
use rime_canon::keys::{ArtifactRecipe, SemanticKey, TargetArtifactKey};
use rime_facts::catalog::target_by_generation;
use rime_facts::work::{Work, nvfp4_product};
use rime_facts::{AssemblerFingerprint, TargetSm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sm103 = target_by_generation("sm103")?;
    let work: Work = nvfp4_product(4096 * 4096, 4096, false);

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

    println!("bf16_peak={:?} artifact={} work={:?}", sm103.bf16_peak(), artifact.to_hex(), work);
    Ok(())
}
```

### Python

Install the compiled `cp312-abi3` wheel:

```bash
uv pip install rime --extra-index-url https://pypi.dewml.dev/simple
```

Or build the wheel locally from this checkout:

```bash
python3 rust/packaging/release.py wheel --out-dir dist
```

The Python package exposes `RegionBuilder`, content-addressed keys (`SemanticKey`, `TargetArtifactKey`, `LocalExecKey`), hardware facts (`facts_catalog_targets`), PTX emission and `ptxas` inspection (`codegen_emit_stage4_gemm_ptx`, `assemble_and_inspect`), `.rimekb` bundle management, and XLA FFI capsules (`ffi_handler_capsule`).

## Pipeline and crates

See [rust/docs/architecture.md](rust/docs/architecture.md) for crate boundaries and the Stage 5 and Stage 6 design.

```text
  Tensor graph / Region IR (JAX, StableHLO, Rust, or Python)
                  |
                  v
   [ Stage 1: rime-canon ]     Canonicalization, Merkle keys, Region DAG IR
                  |
                  v
   [ Stage 2: rime-algebra ]   Typed e-graph saturation + rewrite proof tracks
     + rime-facts              GPU/TPU hardware catalog and roofline pricing
     + rime-highs              In-process MIT HiGHS MILP solver
     + validate::{choice,opt}  Feasibility, typing, and objective checker
                  |
                  v
   [ Stage 3: rime-schedule ]  Async/TMA/tcgen05 schedule IR and legality
                  |
                  v
   [ Stage 4: rime-ptx ]       Direct PTX/CUBIN codegen (sm_80..sm_120a), ptxas, SASS
                  |
                  v
   [ Stage 5: rime-ffi / xla ] .rimekb bundles, ImageRegistry, XLA FFI v0.5,
                               in-process librime_xla.so pass (rime.* composites)
```

| Crate | Role |
|---|---|
| `rime-facts` | Target identity (`TargetSm`), GPU/TPU hardware catalog, roofline `Work`/`Rates`/`Chain` pricing, calibration |
| `rime-canon` | Linear-time graph canonicalization, Merkle hashing, typed Region DAG IR, cache keys |
| `rime-algebra` | Typed relational e-graph, parallel saturation, rewrite certificates, MILP formulation, extraction validator |
| `rime-schedule` | Async/TMA/tcgen05 schedule IR, tile and staging legality across `sm_80` through `sm_120a` |
| `rime-graph` | Orders a step's operations with the fewest waits they need, packs its workspace, checks every plan, and decides whether the collectives of all ranks fit together |
| `rime-ptx` | Direct PTX codegen, isolated `ptxas` assembly, ELF64 CUBIN and SASS inspection |
| `rime-xla` | `librime_xla.so`, the pass over the `rime.*` composites and C99/C++17 wire codec for XLA:GPU |
| `rime-ffi` | XLA FFI v0.5 handlers, `.rimekb` bundle codec, `ImageRegistry` |
| `rime-highs` | Static MIT HiGHS C-API solver wrapper; solver outputs are checked by `rime-algebra` |
| `rime-fs` | Root-anchored, handle-relative no-follow filesystem I/O, bounded framed reads, atomic temp-file writes |
| `rime-py` | PyO3 `abi3-py312` bridge exposing `_rime` to Python |
| `rime-pjrt`, `rime-pjrt-host` | A PJRT plugin: JAX compiles and runs StableHLO programs on it, on the host, as a reference |
| `rime-pjrt-cuda` | The PJRT plugin for CUDA devices: Rime's kernels, loops made for the rest of a program, control flow in the CUDA graph, and programs split over devices by their shardings, over NCCL; a workspace of its own, as `rime-runtime` |
| `rime-pjrt-client` | A PJRT client in C that checks the plugins |
| `rime-runtime` | Loads and launches Rime kernels on a CUDA device, one at a time or a whole step in one CUDA graph, NCCL collectives included; a workspace of its own, since building it needs CUDA 13 headers |

## Building and checking

The Rust workspace builds on Linux, x86-64 and aarch64, with the toolchain pinned in `rust-toolchain.toml`:

```bash
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --release
```

The safe compiler crates also have machine-checked proofs in Lean 4 (extracted from Rust via Charon and Aeneas); the unsafe FFI, solver, and filesystem boundaries and the remat memory evaluator have Verus proofs, Miri runs the boundaries' tests, and Kani checks bounded invariants of the compiler crates and `rime-ffi`. CI runs all four. The Spock protocol models (`rust/spock/`) are run by hand:

```bash
sh tools/aeneas_lean.sh
sh tools/verus.sh
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-algebra --features kani-pure
sh tools/miri.sh
# On-demand Spock crash-recovery and concurrent-cache protocol checks:
spock check rust/spock/publish.spock rust/spock/observed.spock rust/spock/backing.spock
```

## Packaging

Build release artifacts from the version in `rust/Cargo.toml`:

```bash
# Standalone cp312-abi3 Python wheel + PEP 658 metadata + sha256
python3 rust/packaging/release.py wheel --out-dir dist
```

Linux wheels (`x86_64` and `aarch64`) bundle `librime_xla.so` and the opt-in `rime_cuda` JAX PJRT plugin (`librime_pjrt_cuda.so`, registered via `[jax_plugins]`). Ordinary CPU and XLA CUDA processes never load `librime_pjrt_cuda.so`; deviceless `jax.experimental.topologies.get_topology_desc(..., platform="rime_cuda")` works with no GPU driver installed. Live `JAX_PLATFORMS=rime_cuda` execution requires NVIDIA driver 570 or later (CUDA 12.8+) and adapts child-graph ownership and target PTX ISA at run time across CUDA 12.8 through CUDA 13.x drivers.

## Status and roadmap

| Stage | Scope | Status |
|---|---|---|
| Stage 1 | Canonical Region DAG IR, Merkle keys, hardware catalog (`rime-canon`, `rime-facts`) | On `main` |
| Stage 2 | Typed e-graph, in-process HiGHS MILP, checked extraction (`rime-algebra`, `rime-highs`) | On `main` |
| Stage 3 | Async/TMA/tcgen05 schedule IR (`rime-schedule`) | On `main` |
| Stage 4 | Direct PTX/CUBIN codegen across `sm_80` through `sm_120a` (GEMM, Grouped GEMM, GEMV, Linear-CE, Attention/QSA/Decode, Recurrence/Conv1D, Rows) | On `main` |
| Stage 5 | In-process `librime_xla.so` pass (`rime-xla`) inside XLA:GPU over the `rime.*` `stablehlo.composite` ops | On `main` |
| Stage 6 | Standalone StableHLO/graph compiler, collective scheduling, memory planning, and GPU runtime | Whole-step ordering, workspace planning and collectives (`rime-graph`), the GPU runtime (`rime-runtime`), and PJRT plugins that run StableHLO on the host (`rime-pjrt-host`) and on CUDA devices (`rime-pjrt-cuda`), split over several by their shardings, on `main`; the rest planned |

## Related

- [Dew](https://dewml.dev) ([AshishKumar4/dew](https://github.com/AshishKumar4/dew)): JAX/Flax model training library that uses Rime.
- [nvgpu-lean](https://nvgpu.dewml.dev) ([AshishKumar4/nvgpu-lean](https://github.com/AshishKumar4/nvgpu-lean)): NVIDIA GPU simulator used to run and test generated PTX/CUBIN kernels without physical Hopper or Blackwell GPUs.

## License

Apache-2.0. See [LICENSE](LICENSE). The Python wheel statically links HiGHS under the MIT license; see [licenses/highs-LICENSE](licenses/highs-LICENSE).
