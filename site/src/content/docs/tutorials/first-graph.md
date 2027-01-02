---
title: Canonical graphs and hardware pricing
description: Content-addressed Merkle identity (SemanticKey vs TargetArtifactKey vs LocalExecKey), Tarjan SCC cycle canonicalization, sourced hardware catalogs, and verified CuTe layouts in Rust and Python.
---

Stage 1 (`rime-facts`, `rime-canon`) and `rime-cute` run on CPU with no CUDA driver, no `jaxlib`, and no `unsafe` Rust.

## Why compiler caches get poisoned without three separate keys

A naive tensor compiler hashes a graph string plus a few flags into one cache key. That collapses three distinct concepts and causes two opposite failures:

- **Under-keying (silent corruption):** if the key omits the `ptxas` binary digest, compiler flags, hardware facts digest, or exact `TargetSm` (silently equating `sm_90` with `sm_90a`), an upgraded assembler or different GPU SKU loads a stale CUBIN or wrong ABI silently.
- **Over-keying (cache misses everywhere):** if process-local pointers, Python object IDs, or node allocation order leak into the mathematical graph hash, two identical computations built in different orders miss the e-graph and extraction cache completely.

`rime-canon` enforces a strict three-way identity split (`rime-canon/src/keys.rs` and `recipe.rs`), proved injective up to BLAKE3 collisions in `Rime/Canon/`:

1. **`SemanticKey` (what the graph computes):** canonical BLAKE3 Merkle digest over graph structure and numerics policy alone. `canonicalize_graph_many` runs in $O(V + E + B + \sum d \log d)$ time: Tarjan's algorithm partitions reachable nodes into strongly connected components in reverse topological order (`Rime.Canon.tarjan_of_spec`), marks cycle-reaching components (`reaches_cycle_of_marks`), sorts unordered containers (such as map entries) by canonical child tags (`unordered_child_tag_spec`), hashes acyclic subgraphs bottom up, and encodes cyclic components into one canonical document order. `Rime.Canon.canonicalize_graph_many_same` proves that two graphs producing equal digests have identical structure (cycles included) unless BLAKE3 collides on two distinct hashed streams.
2. **`TargetArtifactKey` (what it compiles to on one target):** binds `SemanticKey` to an exact `TargetSm` code, `target_facts_digest`, `schedule_layout_digest`, `compiler_options_digest`, `abi_version`, `schema_version`, `rules_revision`, and `AssemblerFingerprint` (version tuple, build ID, `ptxas` binary BLAKE3, flags). `Rime.Canon.target_artifact_keys` proves two recipes hash identically if and only if every field matches.
3. **`LocalExecKey` (this process's live handle):** a non-serializable monotonic handle (`LocalExecKey::fresh()`) pointing into the current process's loaded CUDA module table; it can never be written to disk or confused with a portable artifact key.

<!-- ILLUSTRATION: Disjoint Three-Key Merkle Identity (SemanticKey, TargetArtifactKey, LocalExecKey) - Architecture diagram showing two differently-ordered graphs canonicalizing via Tarjan SCCs to the exact same SemanticKey, fanning out into distinct TargetArtifactKeys per (TargetSm, facts digest, ptxas fingerprint), and binding at runtime to non-serializable LocalExecKeys. -->

## 1. Clone and test the workspace

```sh
git clone https://github.com/AshishKumar4/rime.git
cd rime
cargo test --manifest-path rust/Cargo.toml --release
```

The workspace pins Rust in `rust-toolchain.toml` (Edition 2024) and builds identically on Linux `x86_64` and `aarch64`. Cargo skips `rime-runtime` and `rime-pjrt-cuda` by default because only those two crates require CUDA 13 headers.

## 2. Query specs, compose CuTe layouts, and derive keys in Rust

`rime-facts` refuses silent target promotion: `target_by_generation("sm103")` or `target_for_sm(TargetSm::Sm103a)` selects Blackwell Ultra explicitly, while `Sm90` never promotes to `Sm90a`.

```rust
use rime_canon::graph::{CanonArena, NodeKind};
use rime_canon::keys::{ArtifactRecipe, SemanticKey, TargetArtifactKey};
use rime_cute::{Layout, SwizzleMode};
use rime_facts::catalog::target_by_generation;
use rime_facts::work::{Work, nvfp4_product};
use rime_facts::{AssemblerFingerprint, TargetSm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Explicit catalog lookup by generation key ("sm103", "sm100", "sm90", ...),
    // or call target_for_sm(TargetSm::Sm103a) directly.
    let sm103 = target_by_generation("sm103")?;
    let work: Work = nvfp4_product(4096 * 4096, 4096, false);

    // Pure-Rust CuTe layout algebra and B128 swizzle involution (proved in Lean 4).
    let tile = Layout::row_major(&[128, 64])?;
    let offset = tile.crd2idx(65)?;
    let swizzled = SwizzleMode::B128.apply(offset as u32);
    assert_eq!(SwizzleMode::B128.apply(swizzled), offset as u32);

    // Build and canonicalize a graph in O(V + E + B + sum(d log d)).
    let mut arena = CanonArena::new();
    let x = arena.alloc_node(NodeKind::Str, b"x:bf16[4096,4096]")?;
    let root = arena.alloc_node(NodeKind::Sequence, b"matmul_tn")?;
    arena.set_children(root, &[x, x])?;
    let digest = arena.finalize(root)?;

    // Bind the semantic digest to exact hardware and assembler provenance.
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
        "bf16_peak={:?} swizzled={} semantic={} artifact={} work={:?}",
        sm103.bf16_peak(),
        swizzled,
        digest.to_versioned_string(),
        artifact.to_hex(),
        work,
    );
    Ok(())
}
```

## 3. Use the compiled Python extension (`_rime`)

Install the prebuilt `cp312-abi3` wheel from `pypi.dewml.dev`, or build it from this checkout:

```sh
uv pip install rime --extra-index-url https://pypi.dewml.dev/simple
# or build locally:
python3 rust/packaging/release.py wheel --out-dir dist
```

From Python, `CanonSession` and `RegionBuilder` construct canonical graphs and typed Region DAGs directly inside Rust memory. `facts_catalog_targets`, `derive_target_artifact_key`, `codegen_emit_stage4_gemm_ptx`, `assemble_and_inspect`, `inspect_cubin_bytes`, and `export_kernel_bundle` expose hardware facts, PTX emission, isolated `ptxas` assembly, and `.rimekb` bundle inspection.

## Next steps

- Learn the full layout and schedule math in [CuTe layout algebra and TiledProgram](/guides/cute-layouts-and-schedules/).
- Understand why Rime pairs equality saturation with MILP and Lean-proved optimality certificates in [E-graphs, MILP, and optimality certificates](/guides/egraph-milp-optimality/).
- Learn how physics-bounded pricing and `nvgpu-lean` tie-breaking work in [Physics-bounded cost model and calibration](/guides/cost-model-calibration/).
