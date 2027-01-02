---
title: Canonical graphs and hardware pricing
description: Build the Rime Rust workspace or Python wheel, query sourced GPU/TPU specs, compose verified CuTe layouts, and derive content-addressed artifact keys.
---

Stage 1 (`rime-facts`, `rime-canon`) and `rime-cute` run on CPU with no CUDA driver, no `jaxlib`, and no `unsafe` Rust.

## 1. Clone and test the workspace

```sh
git clone https://github.com/AshishKumar4/rime.git
cd rime
cargo test --manifest-path rust/Cargo.toml --release
```

The workspace pins Rust in `rust-toolchain.toml` (Edition 2024) and builds identically on Linux `x86_64` and `aarch64`. Cargo skips `rime-runtime` and `rime-pjrt-cuda` by default because only those two crates require CUDA 13 headers.

## 2. Query specs, compose CuTe layouts, and hash a graph in Rust

`rime-canon` keeps three identities disjoint so mathematical equivalence, compiled artifacts, and process-local handles never alias:

- `SemanticKey`: canonical BLAKE3 Merkle digest of the tensor graph and numerics policy. Two graphs with the same computation produce the same `SemanticKey` regardless of node allocation order or unordered map-entry order.
- `TargetArtifactKey`: `SemanticKey` bound to an exact `TargetSm`, hardware facts digest, schedule/layout digest, compiler options digest, ABI/schema/rule revisions, and `AssemblerFingerprint`. Changing `ptxas` version or target SKU produces a new artifact key automatically so stale CUBINs can never poison a cache.
- `LocalExecKey`: non-serializable process-local handle (`LocalExecKey::fresh()`).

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

- Understand why Rime pairs equality saturation with MILP and Lean-proved optimality certificates in [E-graphs, MILP, and optimality certificates](/guides/egraph-milp-optimality/).
- Learn how physics-bounded pricing and `nvgpu-lean` tie-breaking work in [Physics-bounded cost model and calibration](/guides/cost-model-calibration/).
- Walk through e-graph extraction in code in [E-graph fusion and MILP extraction](/tutorials/verified-extraction/).
