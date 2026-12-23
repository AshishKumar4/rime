---
title: Canonical graphs & hardware pricing
description: Build the Rime Rust workspace or Python extension, canonicalize a tensor graph, query audited GPU facts, and derive content-addressed artifact keys.
---

This tutorial walks through Stage 1 of Rime (`rime-facts` and `rime-canon`): querying audited hardware specifications, pricing roofline work, canonicalizing a graph in linear time, and deriving a target artifact key. Everything runs on CPU with no CUDA driver or `jaxlib` installation required.

## 1. Clone and test the workspace

```sh
git clone https://github.com/AshishKumar4/rime.git
cd rime
cargo test --manifest-path rust/Cargo.toml --workspace --release
```

The workspace pins its Rust toolchain in `rust-toolchain.toml` and builds identically on Linux x86-64/aarch64, macOS arm64, and Windows x86-64.

## 2. Canonicalize a graph and derive keys in Rust

`rime-canon` separates three identity keys so semantic identity, target compilation, and process-local runtime handles never mix:

- `SemanticKey`: mathematical identity of the graph and its numerics policy.
- `TargetArtifactKey`: `SemanticKey` bound to an exact `TargetSm`, hardware facts digest, schedule/layout digest, ABI/schema/rule revisions, and `AssemblerFingerprint`.
- `LocalExecKey`: process-local non-serializable handle (`LocalExecKey::fresh()`).

```rust
use rime_canon::graph::{CanonArena, NodeKind};
use rime_canon::keys::{ArtifactRecipe, SemanticKey, TargetArtifactKey};
use rime_facts::catalog::target_by_generation;
use rime_facts::work::{Work, nvfp4_product};
use rime_facts::{AssemblerFingerprint, TargetSm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Explicit target lookup: sm90 never silently promotes to sm90a.
    let sm103 = target_by_generation("sm103a")?;
    let work: Work = nvfp4_product(4096 * 4096, 4096, false);

    // Build and canonicalize a graph in O(V + E + B).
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
        "bf16_peak={:?} semantic={} artifact={} work={:?}",
        sm103.bf16_peak(),
        digest.to_versioned_string(),
        artifact.to_hex(),
        work,
    );
    Ok(())
}
```

## 3. Using the compiled Python extension (`_rime`)

Install the compiled `abi3-py312` wheel from `pypi.dewml.dev`, or build it locally from `rust/crates/rime-py`:

```sh
uv pip install rime --extra-index-url https://pypi.dewml.dev/simple
# or build from source:
sh tools/build_rust.sh
```

From Python, `CanonSession` and `RegionBuilder` build canonical graphs and typed Region DAGs directly inside Rust memory, and `derive_target_artifact_key`, `codegen_emit_stage4_gemm_ptx`, `assemble_and_inspect`, and `export_kernel_bundle` expose the rest of the pipeline.

## Next steps

- Learn how Rime rewrites and extracts fused DAGs in [Verified e-graph & MILP extraction](/tutorials/verified-extraction/).
- Drive Rime from a script or a coding agent in [Driving Rime from scripts and agents](/tutorials/agent-workflow/).
