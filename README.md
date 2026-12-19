<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AshishKumar4/rime/main/docs/assets/banner-dark.svg">
  <img src="https://raw.githubusercontent.com/AshishKumar4/rime/main/docs/assets/banner-light.svg" alt="Rime" width="960">
</picture>

# Rime

Formally verified GPU compiler

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-0284c7)](https://github.com/AshishKumar4/rime/blob/main/LICENSE)

[Documentation](https://rime.dewml.dev) · [Tutorials](https://rime.dewml.dev/tutorials/first-graph/) · [Architecture](#architecture) · [Verification](#verification) · [Dew](https://dewml.dev) · [nvgpu-lean](https://nvgpu.dewml.dev)
</div>

Rime is a formally verified compiler for GPU tensor programs, written in safe Rust (`#![forbid(unsafe_code)]`) with Lean 4 proofs extracted directly from the Rust source via Aeneas.

Rime started as the compiler core under [Dew](https://github.com/AshishKumar4/dew) to replace Python e-graph rewriting, heuristic fusion, and ad hoc kernel selection with a single verified engine. Today it canonicalizes tensor graphs, prices hardware work from audited target catalogs, runs a native typed e-graph with exact MILP extraction checked by a Lean-proved validator, assembles and inspects PTX/CUBIN artifacts, and dispatches native kernels through XLA FFI with zero compile-time CUDA or `jaxlib` linkage.

The longer goal is bigger: replace XLA's GPU compiler end to end, from StableHLO and high-level tensor graphs down through algebraic fusion, async/TMA/tcgen05 scheduling, native PTX and CUBIN code generation, and a standalone runtime.

Rime is early and moving fast, so crate APIs and wire formats still change. [Roadmap](#roadmap-toward-replacing-xla) lists what ships on `main` today and what is landing next.

## Contents

- [Why Rime exists](#why-rime-exists)
- [Using Rime standalone](#using-rime-standalone)
- [Built for AI agents too](#built-for-ai-agents-too)
- [Architecture](#architecture)
- [Workspace crates](#workspace-crates)
- [Verification](#verification)
- [Building and running checks](#building-and-running-checks)
- [Roadmap toward replacing XLA](#roadmap-toward-replacing-xla)
- [Companion projects](#companion-projects)

## Why Rime exists

Modern ML compilers rely on thousands of lines of untrusted heuristic passes, string-matched target checks, and cost formulas that drift from real silicon. A subtle rounding bug, barrier misplacement, or silent fallback to an unfused kernel can waste half of a Blackwell cluster or corrupt training runs without any compile-time signal.

Rime takes a different route:

- **One source of hardware facts.** `rime-facts` holds target architectures (`sm_75` through `sm_121a`, plus TPU generations `v2` through `7x`) with explicit provenance and zero silent target promotion (`sm_90` never promotes to `sm_90a`). Hardware parameters reconcile directly against [nvgpu-lean](https://nvgpu.dewml.dev).
- **Exact search over heuristics.** `rime-algebra` saturates typed region graphs with a native parallel e-graph and solves DAG extraction as a MILP via in-process HiGHS (`rime-highs`). The solver itself is treated as an untrusted oracle: every proposed solution passes through a Lean-verified checker (`validate::choice::check_choice`) before acceptance.
- **Proofs on the shipping Rust, not a paper model.** Charon and Aeneas translate `rime-facts`, `rime-canon`, and `rime-algebra` into Lean 4 (`rust/lean/Generated/`), and `Rime.Audit` checks every guarantee on the extracted code with zero `sorry`, no extra axioms beyond Lean's three standard axioms, and verified zero-divisor safety.
- **Zero hidden CUDA toolchain linkage.** The entire workspace builds identically on Linux x86-64/aarch64, macOS arm64, and Windows x86-64. Native `ptxas` and `nvdisasm` are invoked as isolated subprocesses with fingerprinted versions.

## Using Rime standalone

You can use Rime directly as Rust crates or from Python via the `abi3` wheel (`rime` on `pypi.dewml.dev`).

### Rust

Add the crates you need from `rust/crates/`. For example, querying audited target specs, pricing hardware work, and hashing a canonical graph requires no GPU and no Python runtime:

```rust
use rime_canon::graph::{CanonArena, NodeKind};
use rime_canon::keys::{ArtifactRecipe, SemanticKey, TargetArtifactKey};
use rime_facts::catalog::target_by_generation;
use rime_facts::work::{Work, nvfp4_product};
use rime_facts::{AssemblerFingerprint, TargetSm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sm103 = target_by_generation("sm103a")?;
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

### Python (`_rime` abi3 wheel)

Rime publishes a compiled `abi3-py312` Python extension built from `rust/crates/rime-py`:

```bash
uv pip install rime --extra-index-url https://pypi.dewml.dev/simple
```

Or build it directly from this repository:

```bash
sh tools/build_rust.sh
```

From Python you can build typed regions with `RegionBuilder`, compute content-addressed keys (`SemanticKey`, `TargetArtifactKey`, `LocalExecKey`), emit and assemble PTX via `emit_gemm_bf16_leaf` and `assemble_and_inspect`, manage verified `.rimekb` kernel bundles, and pass XLA FFI capsules (`ffi_handler_capsule`) straight into JAX custom calls.

## Built for AI agents too

Compilers have historically been built only for human engineers reading text dumps. Rime is designed from the start to be used standalone by coding and kernel-optimization agents as well:

- **Deterministic content-addressed keys.** `rime-canon` separates `SemanticKey` (graph meaning), `TargetArtifactKey` (target architecture + assembler fingerprint), and `LocalExecKey` (process-local handle). Agents can cache, diff, and replay compilations without fragile filename conventions.
- **Typed refusals and cost breakdowns.** When a tile exceeds registers, shared memory, or target ISA legality, Rime returns structured error enums (`FactsError`, `CanonError`, `ChoiceRejected`, `PtxError`, `FfiError`) and exact roofline `Work` / `Rates` chains rather than silent fallbacks or unstructured compiler logs.
- **Verifiable certificates.** Every accepted rewrite, MILP extraction, and CUBIN bundle carries an auditable proof or digest (`RIMEDER1`, `RIMEMLP1`, `.rimekb`). An agent can search aggressive fusions knowing an invalid rewrite or unfeasible schedule will be rejected mechanically by the verified checker.
- **Closed-loop simulation with `nvgpu-lean`.** Rime emits target PTX and CUBINs (`sm_80` through `sm_120a`) that execute bit-for-bit on [nvgpu-lean](https://nvgpu.dewml.dev), letting an agent compile, verify, and test Blackwell (`sm_100a`/`sm_103a`) kernels on a CPU or cheap GPU without needing physical Blackwell hardware in the inner loop.

## Architecture

```text
  Tensor Graph / Region IR (JAX, StableHLO, or direct Rust/Python API)
                  |
                  v
   [ Stage 1: rime-canon ]     O(V+E+B) canonicalization, Merkle keys, Region DAG IR
                  |
                  v
   [ Stage 2: rime-algebra ]   Typed parallel e-graph + algebraic proof tracks
     + rime-facts              Audited GPU/TPU facts & roofline Work/Rates pricing
     + rime-highs (untrusted)  In-process MIT HiGHS MILP solver
     + validate::choice        Lean-verified primal feasibility & exact cost checker
                  |
                  v
   [ Stage 3: rime-schedule ]  Async/TMA/tcgen05 ring schedule IR + deadlock-free proofs
                  |            (merging from Stage 3-4 integration branch)
                  v
   [ Stage 4: rime-ptx ]       Native PTX emission, ptxas assembly, ELF64 CUBIN/SASS inspection
                  |
                  v
   [ Stage 5: rime-ffi / xla ] Content-addressed .rimekb bundles, verified ImageRegistry,
                               XLA FFI v0.5 runtime & in-process librime_xla.a pass
```

## Workspace crates

| Crate | Safety boundary | Responsibility |
|---|---|---|
| `rime-facts` | `#![forbid(unsafe_code)]` + Lean 4 | Canonical `TargetSm` identity, SKU catalog with provenance, `nvgpu-lean` reconciliation, `Work`/`Rates`/`Chain` roofline pricing |
| `rime-canon` | `#![forbid(unsafe_code)]` + Lean 4 | Linear-time graph canonicalization, Merkle hashing, typed Region DAG IR, disjoint `SemanticKey` / `TargetArtifactKey` / `LocalExecKey` |
| `rime-algebra` | `#![forbid(unsafe_code)]` + Lean 4 | Typed relational e-graph, `rayon` parallel saturation, proof tracks, SMT-LIB2 rule certificates, MILP formulation, Lean-proved `check_choice` validator |
| `rime-ptx` | `#![forbid(unsafe_code)]` | Pure-Rust PTX emission, isolated `ptxas` assembly, native ELF64 CUBIN and SASS inspection |
| `rime-fs` | Audited OS boundary + Miri | Root-anchored, handle-relative no-follow filesystem I/O (`openat`/`renameat`), size-bounded framed reads, atomic temp-file publication |
| `rime-highs` | Audited FFI boundary | Static MIT HiGHS C-API wrapper (zero `dlopen`, compile-time header verification); outputs are untrusted proposals verified by `rime-algebra` |
| `rime-ffi` | Audited FFI boundary + Miri | XLA FFI v0.5 handlers, content-addressed `.rimekb` bundle codec, verified `ImageRegistry` |
| `rime-xla` | Audited C99/C++17 FFI + Miri | Static `librime_xla.a` pass & thunk wire codec integrating Rime directly inside XLA:GPU |
| `rime-py` | PyO3 `abi3-py312` bridge | Python extension module `_rime` exposing all Rime stages with zero CUDA or `jaxlib` linkage |

## Verification

Rime uses three complementary verification layers:

1. **Unbounded deductive proofs (Charon + Aeneas + Lean 4).** `tools/aeneas_lean.sh` extracts the pinned safe Rust crates into `rust/lean/Generated/`, checks that the generated Lean matches the repository byte for byte, builds all proofs in `rust/lean/Rime/`, and runs `Rime.Audit`. On `main` today, `Rime.Audit` audits **134 guarantees** across `RimeFacts`, `RimeCanon`, and `RimeAlgebra`. The build fails if any guarantee uses `sorry`, depends on any axiom outside Lean's `propext`, `Classical.choice`, and `Quot.sound`, or calls an unlisted external model or unguarded float division.
2. **Bounded model checking (Kani).** `tools/kani.sh` runs `cargo kani` harnesses over panic-freedom, framing bounds, and arithmetic edge cases across the workspace, stubbing sub-functions already proved unbounded in Lean.
3. **Undefined-behavior verification (Miri).** `tools/miri.sh` checks pointer provenance, alignment, and memory safety across the unsafe seams (`rime-ffi`, `rime-fs`).

## Building and running checks

All commands use the pinned Rust toolchain in `rust-toolchain.toml`:

```bash
# Run the full Rust test suite and clippy
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --release

# Run Lean 4 extraction check, proof build, and Rime.Audit (134 guarantees)
sh tools/aeneas_lean.sh

# Run bounded Kani verification harnesses
sh tools/kani.sh --manifest-path rust/Cargo.toml -p rime-facts --locked

# Run Miri checks on FFI and filesystem boundaries
sh tools/miri.sh
```

## Roadmap toward replacing XLA

| Stage | Scope | Status |
|---|---|---|
| Stage 1 | Canonical Region DAG IR, Merkle keys, hardware facts catalog (`rime-canon`, `rime-facts`) | Shipped on `main` (Lean 4 audited) |
| Stage 2 | Native typed e-graph, algebraic proof tracks, in-process HiGHS MILP + Lean-proved extraction validator (`rime-algebra`, `rime-highs`) | Shipped on `main` (Lean 4 audited) |
| Stage 3 | Verified async/TMA/tcgen05 schedule IR (`rime-schedule`) with deadlock-free protocol proofs in Lean 4 | Merging next |
| Stage 4 | Native PTX/CUBIN emission across `sm_80` through `sm_120a` (GEMM, Attention, Recurrence, Reduction), zero spills, validated on emulated Hopper and Blackwell | Merging next |
| Stage 5 | In-process `librime_xla.a` pass (`rime-xla`) inside XLA:GPU reading `stablehlo.composite` ops and emitting native `KernelThunk`s | Slice 5.0 shipped on `main`; Slice 5.1 in progress |
| Stage 6 | Standalone StableHLO/graph compiler, collective scheduling, memory planning, and native GPU runtime replacing XLA | Planned |

## Companion projects

- [Dew](https://dewml.dev) ([AshishKumar4/dew](https://github.com/AshishKumar4/dew)): JAX/Flax training framework for language, diffusion, and representation models, and the primary consumer of Rime.
- [nvgpu-lean](https://nvgpu.dewml.dev) ([AshishKumar4/nvgpu-lean](https://github.com/AshishKumar4/nvgpu-lean)): Formally verified NVIDIA GPU simulator in Lean 4 (PTX/SASS semantics, cycle-level timing, and emulated CUDA device) used to validate Rime's generated kernels.

## License

Apache-2.0. See [LICENSE](LICENSE).
