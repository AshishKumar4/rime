//! Disjoint, domain-separated, length-framed canonical identity keys:
//!
//! 1. [`SemanticKey`]: program math + closed consts + effects/sharding/mesh axes + numerics policy.
//! 2. [`TargetArtifactKey`]: semantic key + exact `TargetSm` + `TargetFacts` digest + legalized
//!    schedule/layout/tile config + option/ABI/schema/rule revisions + assembler fingerprint.
//! 3. [`LocalExecKey`]: process-local runtime handle (intentionally non-serializable).
//! 4. [`ConfigKey`]: domain-separated key over a portable [`CanonArena`] DAG/config graph (single
//!    source of truth for nested maps, sets, sequences, floats, and cycles; refuses graphs with an
//!    unordered cyclic symmetry tie).
//! 5. [`ProgramBindingKey`] / [`PlacedProgramKey`]: collision-free lowering fingerprint over
//!    program text, canonical trees, argument types, attributes, options, hoisted constants, and
//!    ordered device placements.
//! 6. [`RungProgramKey`] / [`RungRecordKey`]: structured fit-ladder rung search and record keys
//!    preserving exact mesh axis ordering.
//! 7. [`AheadArtifactKey`]: ahead-of-time compiled artifact binding over target generation, device
//!    count, ordered mesh shape, build-target compatibility digest, program binding, optional
//!    kernel bundle, optional topology, and ordered compiler flags.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use rime_facts::{AssemblerFingerprint, TargetSm};
use thiserror::Error;

use crate::framing::{DigestWriter, to_hex};
use crate::graph::{CanonArena, CanonError, NodeId};

const DOMAIN_TARGET_ARTIFACT_V1: &[u8] = b"dew.keys.artifact.v1";
const DOMAIN_CONFIG_V1: &[u8] = b"rime.canon.config.v1";
const DOMAIN_PROGRAM_BINDING_V1: &[u8] = b"rime.canon.program_binding.v1";
const DOMAIN_PROGRAM_PLACED_V1: &[u8] = b"rime.canon.program_placed.v1";
const DOMAIN_RUNG_PROGRAM_V1: &[u8] = b"rime.canon.rung_program.v1";
const DOMAIN_RUNG_RECORD_V1: &[u8] = b"rime.canon.rung_record.v1";
const DOMAIN_AHEAD_ARTIFACT_V1: &[u8] = b"rime.canon.ahead_artifact.v1";

/// Typed validation errors for canonical recipe/key derivation.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CanonKeyError {
    #[error("canonical key domain must not be empty")]
    EmptyDomain,
    #[error("canonical graph has an unordered cyclic symmetry tie and is not portable across input orders")]
    UnorderedCyclicTie,
    #[error("duplicate key {key:?} in {field}")]
    DuplicateKey { field: &'static str, key: String },
    #[error("mesh axis {axis:?} must have positive size")]
    ZeroMeshAxis { axis: String },
    #[error("ahead-of-time artifact requires at least one device")]
    ZeroDeviceCount,
    #[error("ahead-of-time target generation must not be empty")]
    EmptyGeneration,
    #[error("ahead-of-time build-target compatibility digest must not be empty")]
    EmptyBuildTarget,
    #[error("canonical graph error: {0}")]
    Canon(#[from] CanonError),
}

macro_rules! define_hash_key {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub [u8; 32]);

        impl $name {
            pub const fn as_bytes(&self) -> &[u8; 32] {
                &self.0
            }

            pub fn to_hex(&self) -> String {
                to_hex(&self.0)
            }
        }
    };
}

define_hash_key!(
    /// SKU- and process-independent mathematical identity of a region.
    SemanticKey
);

define_hash_key!(
    /// Content-addressed key for target-specific compiled artifacts and certifications.
    TargetArtifactKey
);

define_hash_key!(
    /// Domain-separated canonical digest over a portable [`CanonArena`] configuration or policy graph.
    ConfigKey
);

define_hash_key!(
    /// Canonical lowering fingerprint binding program text, trees, types, options, and constants.
    ProgramBindingKey
);

define_hash_key!(
    /// [`ProgramBindingKey`] bound to a specific ordered sequence of device IDs.
    PlacedProgramKey
);

define_hash_key!(
    /// Canonical identity of a fit-ladder rung search program and policy.
    RungProgramKey
);

define_hash_key!(
    /// Canonical persisted-record key binding a [`RungProgramKey`] to device limits and XLA flags.
    RungRecordKey
);

define_hash_key!(
    /// Canonical identity binding an ahead-of-time compiled executable artifact to its target,
    /// ordered mesh, build-target compatibility digest, program binding, optional kernel bundle,
    /// optional topology, and ordered XLA flags.
    AheadArtifactKey
);

/// Complete recipe inputs for a compiled target artifact (derived form, CUBIN, SASS cert).
///
/// Includes the actual legalized schedule, layout, tile configuration, and compiler option /
/// ABI / schema / rule revisions so two distinct tile or layout pins for the same region and
/// SKU never collide on one compiled image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactRecipe<'a> {
    pub semantic_key: SemanticKey,
    pub target_sm: TargetSm,
    pub target_facts_digest: [u8; 32],
    pub schedule_layout_digest: [u8; 32],
    pub compiler_options_digest: [u8; 32],
    pub abi_version: u32,
    pub schema_version: u32,
    pub rules_revision: u32,
    pub assembler: &'a AssemblerFingerprint,
}

impl TargetArtifactKey {
    pub fn derive(recipe: &ArtifactRecipe<'_>) -> Self {
        let mut w = DigestWriter::new(DOMAIN_TARGET_ARTIFACT_V1);
        w.write_hash32(&recipe.semantic_key.0);
        w.write_u16(recipe.target_sm.as_u16());
        w.write_hash32(&recipe.target_facts_digest);
        w.write_hash32(&recipe.schedule_layout_digest);
        w.write_hash32(&recipe.compiler_options_digest);
        w.write_u32(recipe.abi_version);
        w.write_u32(recipe.schema_version);
        w.write_u32(recipe.rules_revision);
        w.write_hash32(&recipe.assembler.digest());
        let (digest, _) = w.finalize();
        Self(digest)
    }
}

/// Process-local executable handle key. Intentionally carries no wire serialization so local
/// handles can never leak into HLO/StableHLO or persisted bundles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalExecKey(u64);

static NEXT_LOCAL_EXEC_KEY: AtomicU64 = AtomicU64::new(1);

impl LocalExecKey {
    pub fn fresh() -> Self {
        Self(NEXT_LOCAL_EXEC_KEY.fetch_add(1, Ordering::Relaxed))
    }

    pub const fn raw_process_local(self) -> u64 {
        self.0
    }
}

fn write_str_slice(w: &mut DigestWriter, items: &[&str]) {
    w.write_u64(items.len() as u64);
    for item in items {
        w.write_str(item);
    }
}

fn write_sorted_str_set(w: &mut DigestWriter, items: &[&str]) {
    let mut sorted: Vec<&str> = items.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    write_str_slice(w, &sorted);
}

fn sort_unique_pairs<'a, V>(
    field: &'static str,
    entries: &'a [(&'a str, V)],
) -> Result<Vec<(&'a str, &'a V)>, CanonKeyError> {
    let mut sorted: Vec<(&'a str, &'a V)> = entries.iter().map(|(k, v)| (*k, v)).collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    for pair in sorted.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(CanonKeyError::DuplicateKey {
                field,
                key: pair[0].0.to_owned(),
            });
        }
    }
    Ok(sorted)
}

fn write_sorted_str_kv(
    w: &mut DigestWriter,
    field: &'static str,
    entries: &[(&str, &str)],
) -> Result<(), CanonKeyError> {
    let sorted = sort_unique_pairs(field, entries)?;
    w.write_u64(sorted.len() as u64);
    for (k, v) in sorted {
        w.write_str(k);
        w.write_str(v);
    }
    Ok(())
}

/// Validates unique axis names and positive axis sizes while preserving exact caller axis order
/// (mesh axis order defines device placement topology over flat device IDs).
fn write_ordered_mesh_shape(
    w: &mut DigestWriter,
    field: &'static str,
    mesh_shape: &[(&str, u64)],
) -> Result<(), CanonKeyError> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(mesh_shape.len());
    w.write_u64(mesh_shape.len() as u64);
    for &(axis, size) in mesh_shape {
        if !seen.insert(axis) {
            return Err(CanonKeyError::DuplicateKey {
                field,
                key: axis.to_owned(),
            });
        }
        if size == 0 {
            return Err(CanonKeyError::ZeroMeshAxis {
                axis: axis.to_owned(),
            });
        }
        w.write_str(axis);
        w.write_u64(size);
    }
    Ok(())
}

impl ConfigKey {
    /// Derives a portable domain-separated canonical config key directly from a [`CanonArena`]
    /// root, refusing graphs whose canonicalization depended on an unordered cyclic symmetry tie.
    pub fn derive(domain: &str, arena: &CanonArena, root: NodeId) -> Result<Self, CanonKeyError> {
        if domain.is_empty() {
            return Err(CanonKeyError::EmptyDomain);
        }
        let canon = arena.finalize(root)?;
        Self::from_canon_digest(
            domain,
            canon.version,
            canon.digest,
            canon.stats.unordered_cyclic_tie,
        )
    }

    /// Wraps an already-finalized canonical `(version, digest, unordered_cyclic_tie)` under an
    /// explicit domain tag, refusing non-portable unordered cyclic ties.
    pub fn from_canon_digest(
        domain: &str,
        canon_version: u32,
        canon_digest: [u8; 32],
        unordered_cyclic_tie: bool,
    ) -> Result<Self, CanonKeyError> {
        if domain.is_empty() {
            return Err(CanonKeyError::EmptyDomain);
        }
        if unordered_cyclic_tie {
            return Err(CanonKeyError::UnorderedCyclicTie);
        }
        let mut w = DigestWriter::new(DOMAIN_CONFIG_V1);
        w.write_str(domain);
        w.write_u32(canon_version);
        w.write_hash32(&canon_digest);
        Ok(Self(w.finalize().0))
    }
}

/// Complete canonical inputs for a lowered program fingerprint across processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramBindingRecipe<'a> {
    pub program_text_digest: &'a str,
    pub in_tree_digest: &'a str,
    pub out_tree_digest: &'a str,
    pub arg_types: &'a [&'a str],
    pub untold_attrs: &'a [(&'a str, &'a str)],
    pub compiler_options: &'a [(&'a str, &'a str)],
    pub hoisted_constant_digests: &'a [&'a str],
}

impl ProgramBindingKey {
    pub fn derive(recipe: &ProgramBindingRecipe<'_>) -> Result<Self, CanonKeyError> {
        let mut w = DigestWriter::new(DOMAIN_PROGRAM_BINDING_V1);
        w.write_str(recipe.program_text_digest);
        w.write_str(recipe.in_tree_digest);
        w.write_str(recipe.out_tree_digest);
        write_str_slice(&mut w, recipe.arg_types);
        write_sorted_str_kv(&mut w, "untold_attrs", recipe.untold_attrs)?;
        write_sorted_str_kv(&mut w, "compiler_options", recipe.compiler_options)?;
        write_str_slice(&mut w, recipe.hoisted_constant_digests);
        Ok(Self(w.finalize().0))
    }

    /// Binds this program fingerprint to a specific ordered sequence of target device IDs.
    pub fn placed(&self, device_ids: &[u32]) -> PlacedProgramKey {
        let mut w = DigestWriter::new(DOMAIN_PROGRAM_PLACED_V1);
        w.write_hash32(&self.0);
        w.write_u64(device_ids.len() as u64);
        for &dev in device_ids {
            w.write_u32(dev);
        }
        PlacedProgramKey(w.finalize().0)
    }
}

/// Canonical inputs for a fit-ladder rung search program identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RungProgramRecipe<'a> {
    pub record_version: u32,
    pub traced_digest: &'a str,
    pub code_digests: &'a [&'a str],
    pub splits: &'a [i64],
    /// Ordered mesh axes (`(axis_name, axis_size)`), preserving physical device-grid axis order.
    pub mesh_shape: &'a [(&'a str, u64)],
    pub target_key: &'a str,
    pub runtime_versions: &'a [(&'a str, &'a str)],
    pub allocator_env: &'a [(&'a str, &'a str)],
    pub remat_policy: &'a str,
}

impl RungProgramKey {
    pub fn derive(recipe: &RungProgramRecipe<'_>) -> Result<Self, CanonKeyError> {
        let mut w = DigestWriter::new(DOMAIN_RUNG_PROGRAM_V1);
        w.write_u32(recipe.record_version);
        w.write_str(recipe.traced_digest);
        write_str_slice(&mut w, recipe.code_digests);
        w.write_u64(recipe.splits.len() as u64);
        for &split in recipe.splits {
            w.write_i64(split);
        }
        write_ordered_mesh_shape(&mut w, "mesh_shape", recipe.mesh_shape)?;
        w.write_str(recipe.target_key);
        write_sorted_str_kv(&mut w, "runtime_versions", recipe.runtime_versions)?;
        write_sorted_str_kv(&mut w, "allocator_env", recipe.allocator_env)?;
        w.write_str(recipe.remat_policy);
        Ok(Self(w.finalize().0))
    }
}

/// Canonical inputs for a persisted rung record key (filename + cross-process match).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RungRecordRecipe<'a> {
    pub program: RungProgramKey,
    /// Unordered set of device-memory limit descriptors (sorted and deduplicated canonically).
    pub device_limits: &'a [&'a str],
    /// Exact order-preserving compiler flags (preserves repeated-flag last-wins semantics).
    pub xla_flags: &'a [&'a str],
}

impl RungRecordKey {
    pub fn derive(recipe: &RungRecordRecipe<'_>) -> Self {
        let mut w = DigestWriter::new(DOMAIN_RUNG_RECORD_V1);
        w.write_hash32(&recipe.program.0);
        write_sorted_str_set(&mut w, recipe.device_limits);
        write_str_slice(&mut w, recipe.xla_flags);
        Self(w.finalize().0)
    }
}

/// Canonical inputs binding an ahead-of-time compiled step artifact to its target, ordered mesh,
/// build-target compatibility digest (runtime/plugin versions), lowered program, optional kernel
/// bundle, optional topology, and ordered compiler flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AheadArtifactRecipe<'a> {
    pub generation: &'a str,
    pub device_count: u32,
    /// Ordered mesh axes (`(axis_name, axis_size)`), preserving physical device-grid axis order.
    pub mesh_shape: &'a [(&'a str, u64)],
    /// Canonical compatibility digest for the target build/runtime stack (e.g. jaxlib + CUDA plugin).
    pub build_target_digest: &'a str,
    pub program: ProgramBindingKey,
    pub kernel_bundle_digest: Option<[u8; 32]>,
    pub topology_digest: Option<&'a str>,
    pub xla_flags: &'a [&'a str],
}

impl AheadArtifactKey {
    pub fn derive(recipe: &AheadArtifactRecipe<'_>) -> Result<Self, CanonKeyError> {
        if recipe.generation.is_empty() {
            return Err(CanonKeyError::EmptyGeneration);
        }
        if recipe.device_count == 0 {
            return Err(CanonKeyError::ZeroDeviceCount);
        }
        if recipe.build_target_digest.is_empty() {
            return Err(CanonKeyError::EmptyBuildTarget);
        }
        let mut w = DigestWriter::new(DOMAIN_AHEAD_ARTIFACT_V1);
        w.write_str(recipe.generation);
        w.write_u32(recipe.device_count);
        write_ordered_mesh_shape(&mut w, "mesh_shape", recipe.mesh_shape)?;
        w.write_str(recipe.build_target_digest);
        w.write_hash32(&recipe.program.0);
        match &recipe.kernel_bundle_digest {
            Some(digest) => {
                w.write_bool(true);
                w.write_hash32(digest);
            }
            None => w.write_bool(false),
        }
        match recipe.topology_digest {
            Some(topo) => {
                w.write_bool(true);
                w.write_str(topo);
            }
            None => w.write_bool(false),
        }
        write_str_slice(&mut w, recipe.xla_flags);
        Ok(Self(w.finalize().0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::NodeKind;

    #[test]
    fn distinct_tile_layouts_never_collide_on_artifact_key() {
        let asm = AssemblerFingerprint {
            version: (13, 4, 92),
            build_id: "cuda_13.4.r13.4/compiler.35585100_0".into(),
            binary_blake3: [9u8; 32],
            flags: vec!["--gpu-name".into(), "sm_90a".into(), "-O3".into()],
        };
        let base = ArtifactRecipe {
            semantic_key: SemanticKey([1u8; 32]),
            target_sm: TargetSm::Sm90a,
            target_facts_digest: [2u8; 32],
            schedule_layout_digest: [3u8; 32],
            compiler_options_digest: [4u8; 32],
            abi_version: 1,
            schema_version: 1,
            rules_revision: 1,
            assembler: &asm,
        };
        let mut alt_tile = base.clone();
        alt_tile.schedule_layout_digest = [5u8; 32];
        assert_ne!(
            TargetArtifactKey::derive(&base),
            TargetArtifactKey::derive(&alt_tile)
        );

        let mut alt_rules = base.clone();
        alt_rules.rules_revision = 2;
        assert_ne!(
            TargetArtifactKey::derive(&base),
            TargetArtifactKey::derive(&alt_rules)
        );
    }

    #[test]
    fn config_key_binds_canon_arena_and_refuses_unordered_cyclic_ties() {
        let build_map = |reversed: bool| -> (CanonArena, NodeId) {
            let mut arena = CanonArena::new();
            let k_a = arena.alloc_node(NodeKind::Str, b"alpha").unwrap();
            let v_a = arena.alloc_node(NodeKind::Int, &1i64.to_le_bytes()).unwrap();
            let e_a = arena.alloc_node(NodeKind::MapEntry, b"").unwrap();
            arena.set_children(e_a, &[k_a, v_a]).unwrap();

            let k_b = arena.alloc_node(NodeKind::Str, b"beta").unwrap();
            let v_b = arena.alloc_node(NodeKind::Bool, &[1]).unwrap();
            let e_b = arena.alloc_node(NodeKind::MapEntry, b"").unwrap();
            arena.set_children(e_b, &[k_b, v_b]).unwrap();

            let map = arena.alloc_node(NodeKind::UnorderedMap, b"config").unwrap();
            if reversed {
                arena.set_children(map, &[e_b, e_a]).unwrap();
            } else {
                arena.set_children(map, &[e_a, e_b]).unwrap();
            }
            (arena, map)
        };

        let (a1, r1) = build_map(false);
        let (a2, r2) = build_map(true);
        let k1 = ConfigKey::derive("rime.policy.v1", &a1, r1).unwrap();
        let k2 = ConfigKey::derive("rime.policy.v1", &a2, r2).unwrap();
        assert_eq!(k1, k2);
        assert_ne!(k1, ConfigKey::derive("rime.policy.v2", &a1, r1).unwrap());

        let canon = a1.finalize(r1).unwrap();
        assert!(!canon.stats.unordered_cyclic_tie);
        assert_eq!(
            k1,
            ConfigKey::from_canon_digest("rime.policy.v1", canon.version, canon.digest, false)
                .unwrap()
        );
        assert_eq!(
            ConfigKey::from_canon_digest("rime.policy.v1", canon.version, canon.digest, true),
            Err(CanonKeyError::UnorderedCyclicTie)
        );
        assert_eq!(
            ConfigKey::derive("", &a1, r1),
            Err(CanonKeyError::EmptyDomain)
        );
        assert_eq!(
            ConfigKey::from_canon_digest("", canon.version, canon.digest, false),
            Err(CanonKeyError::EmptyDomain)
        );

        // Symmetric cyclic DeepKey unordered map (both entry orders) MUST be refused as
        // non-portable rather than silently promoting input order into a persistent ConfigKey.
        for reversed in [false, true] {
            let mut sym = CanonArena::new();
            let z = sym.alloc_node(NodeKind::Int, b"0").unwrap();
            let mut make_sym_key = |inner_lbl: &[u8]| -> NodeId {
                let rec = sym.alloc_node(NodeKind::Record, b"dc:DeepKey").unwrap();
                let cyc = sym.alloc_node(NodeKind::Sequence, b"list").unwrap();
                let lbl = sym.alloc_node(NodeKind::Str, inner_lbl).unwrap();
                sym.set_children(lbl, &[]).unwrap();
                sym.set_children(cyc, &[lbl, cyc]).unwrap();
                sym.set_children(rec, &[cyc]).unwrap();
                rec
            };
            let sk1 = make_sym_key(b"a");
            let sk2 = make_sym_key(b"b");
            let se1 = sym.alloc_node(NodeKind::MapEntry, b"").unwrap();
            let se2 = sym.alloc_node(NodeKind::MapEntry, b"").unwrap();
            sym.set_children(se1, &[sk1, z]).unwrap();
            sym.set_children(se2, &[sk2, z]).unwrap();
            let smap = sym.alloc_node(NodeKind::UnorderedMap, b"dict").unwrap();
            if reversed {
                sym.set_children(smap, &[se2, se1]).unwrap();
            } else {
                sym.set_children(smap, &[se1, se2]).unwrap();
            }
            assert_eq!(
                ConfigKey::derive("rime.policy.v1", &sym, smap),
                Err(CanonKeyError::UnorderedCyclicTie)
            );
        }
    }

    #[test]
    fn program_binding_and_placement_resist_delimiter_collisions() {
        let base = ProgramBindingRecipe {
            program_text_digest: "txt_a",
            in_tree_digest: "canon:v4:in",
            out_tree_digest: "canon:v4:out",
            arg_types: &["bf16[32,64]", "bf16[64,32]"],
            untold_attrs: &[("b", "2"), ("a", "1")],
            compiler_options: &[("xla_opt_b", "true"), ("xla_opt_a", "1")],
            hoisted_constant_digests: &["c0", "c1"],
        };
        let reordered = ProgramBindingRecipe {
            untold_attrs: &[("a", "1"), ("b", "2")],
            compiler_options: &[("xla_opt_a", "1"), ("xla_opt_b", "true")],
            ..base
        };
        let k_base = ProgramBindingKey::derive(&base).unwrap();
        assert_eq!(k_base, ProgramBindingKey::derive(&reordered).unwrap());

        // Embedded newlines/separators across adjacent fields cannot collide under length framing.
        let split_a = ProgramBindingRecipe {
            program_text_digest: "a\nb",
            in_tree_digest: "c",
            ..base
        };
        let split_b = ProgramBindingRecipe {
            program_text_digest: "a",
            in_tree_digest: "b\nc",
            ..base
        };
        assert_ne!(
            ProgramBindingKey::derive(&split_a).unwrap(),
            ProgramBindingKey::derive(&split_b).unwrap()
        );

        // Argument/constant order and device placement order are preserved.
        let swapped_args = ProgramBindingRecipe {
            arg_types: &["bf16[64,32]", "bf16[32,64]"],
            ..base
        };
        assert_ne!(k_base, ProgramBindingKey::derive(&swapped_args).unwrap());
        assert_ne!(k_base.placed(&[0, 1]), k_base.placed(&[1, 0]));
        assert_ne!(k_base.placed(&[0]), k_base.placed(&[0, 0]));

        // Duplicate compiler options are refused.
        let dup_opts = ProgramBindingRecipe {
            compiler_options: &[("k", "1"), ("k", "2")],
            ..base
        };
        assert_eq!(
            ProgramBindingKey::derive(&dup_opts),
            Err(CanonKeyError::DuplicateKey {
                field: "compiler_options",
                key: "k".into(),
            })
        );
    }

    #[test]
    fn rung_and_ahead_keys_preserve_mesh_order_build_target_and_flag_semantics() {
        let base_rung = RungProgramRecipe {
            record_version: 5,
            traced_digest: "canon:v4:traced",
            code_digests: &["mod_a", "mod_b"],
            splits: &[1, 2, 4],
            mesh_shape: &[("fsdp", 4), ("tp", 2)],
            target_key: "sm103a",
            runtime_versions: &[("jaxlib", "0.12.2"), ("jax", "0.12.2")],
            allocator_env: &[
                ("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9"),
                ("TF_GPU_ALLOCATOR", "cuda_malloc_async"),
            ],
            remat_policy: "auto",
        };
        // Unordered metadata maps (runtime_versions, allocator_env) are permutation-invariant.
        let reordered_maps = RungProgramRecipe {
            runtime_versions: &[("jax", "0.12.2"), ("jaxlib", "0.12.2")],
            allocator_env: &[
                ("TF_GPU_ALLOCATOR", "cuda_malloc_async"),
                ("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9"),
            ],
            ..base_rung
        };
        let prog_a = RungProgramKey::derive(&base_rung).unwrap();
        assert_eq!(prog_a, RungProgramKey::derive(&reordered_maps).unwrap());

        // Mesh axis order changes device placement topology (TP peers (0,1) vs (0,4)) and MUST
        // produce distinct rung keys.
        let swapped_mesh = RungProgramRecipe {
            mesh_shape: &[("tp", 2), ("fsdp", 4)],
            ..base_rung
        };
        assert_ne!(prog_a, RungProgramKey::derive(&swapped_mesh).unwrap());

        // Duplicate or zero mesh axes are refused.
        assert_eq!(
            RungProgramKey::derive(&RungProgramRecipe {
                mesh_shape: &[("fsdp", 4), ("fsdp", 2)],
                ..base_rung
            }),
            Err(CanonKeyError::DuplicateKey {
                field: "mesh_shape",
                key: "fsdp".into(),
            })
        );
        assert_eq!(
            RungProgramKey::derive(&RungProgramRecipe {
                mesh_shape: &[("fsdp", 0)],
                ..base_rung
            }),
            Err(CanonKeyError::ZeroMeshAxis {
                axis: "fsdp".into(),
            })
        );

        // Device limits act as an unordered set; XLA flags preserve exact order and token boundaries.
        let rec_1 = RungRecordKey::derive(&RungRecordRecipe {
            program: prog_a,
            device_limits: &["B300, limit 288", "B300, limit 288", "A100, limit 80"],
            xla_flags: &["--xla_a=1", "--xla_b=2"],
        });
        let rec_2 = RungRecordKey::derive(&RungRecordRecipe {
            program: prog_a,
            device_limits: &["A100, limit 80", "B300, limit 288"],
            xla_flags: &["--xla_a=1", "--xla_b=2"],
        });
        assert_eq!(rec_1, rec_2);
        let rec_reordered_flags = RungRecordKey::derive(&RungRecordRecipe {
            program: prog_a,
            device_limits: &["A100, limit 80", "B300, limit 288"],
            xla_flags: &["--xla_b=2", "--xla_a=1"],
        });
        let rec_joined_flags = RungRecordKey::derive(&RungRecordRecipe {
            program: prog_a,
            device_limits: &["A100, limit 80", "B300, limit 288"],
            xla_flags: &["--xla_a=1 --xla_b=2"],
        });
        assert_ne!(rec_1, rec_reordered_flags);
        assert_ne!(rec_1, rec_joined_flags);

        // AheadArtifactKey preserves mesh order, binds required build_target_digest, distinguishes
        // Option::None vs Some(""), and rejects empty generation / empty build target / zero devices.
        let pb = ProgramBindingKey::derive(&ProgramBindingRecipe {
            program_text_digest: "p",
            in_tree_digest: "i",
            out_tree_digest: "o",
            arg_types: &[],
            untold_attrs: &[],
            compiler_options: &[],
            hoisted_constant_digests: &[],
        })
        .unwrap();
        let aot_base = AheadArtifactRecipe {
            generation: "sm103a",
            device_count: 8,
            mesh_shape: &[("fsdp", 4), ("tp", 2)],
            build_target_digest: "jaxlib-0.12.2+cuda13.0",
            program: pb,
            kernel_bundle_digest: None,
            topology_digest: None,
            xla_flags: &["--flag=1"],
        };
        let k_aot = AheadArtifactKey::derive(&aot_base).unwrap();
        assert_ne!(
            k_aot,
            AheadArtifactKey::derive(&AheadArtifactRecipe {
                mesh_shape: &[("tp", 2), ("fsdp", 4)],
                ..aot_base
            })
            .unwrap()
        );
        assert_ne!(
            k_aot,
            AheadArtifactKey::derive(&AheadArtifactRecipe {
                build_target_digest: "jaxlib-0.12.3+cuda13.1",
                ..aot_base
            })
            .unwrap()
        );
        assert_ne!(
            k_aot,
            AheadArtifactKey::derive(&AheadArtifactRecipe {
                topology_digest: Some(""),
                ..aot_base
            })
            .unwrap()
        );
        assert_ne!(
            k_aot,
            AheadArtifactKey::derive(&AheadArtifactRecipe {
                kernel_bundle_digest: Some([7u8; 32]),
                ..aot_base
            })
            .unwrap()
        );
        assert_eq!(
            AheadArtifactKey::derive(&AheadArtifactRecipe {
                generation: "",
                ..aot_base
            }),
            Err(CanonKeyError::EmptyGeneration)
        );
        assert_eq!(
            AheadArtifactKey::derive(&AheadArtifactRecipe {
                device_count: 0,
                ..aot_base
            }),
            Err(CanonKeyError::ZeroDeviceCount)
        );
        assert_eq!(
            AheadArtifactKey::derive(&AheadArtifactRecipe {
                build_target_digest: "",
                ..aot_base
            }),
            Err(CanonKeyError::EmptyBuildTarget)
        );
    }
}
