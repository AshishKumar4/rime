//! Three strictly disjoint identity keys:
//! 1. `SemanticKey`: program math + closed consts + effects/sharding/mesh axes + numerics policy.
//! 2. `TargetArtifactKey` (recipe key): semantic key + exact `TargetSm` + `TargetFacts` digest +
//!    legalized schedule/layout/tile config + option/ABI/schema/rule revisions + assembler fingerprint.
//! 3. `LocalExecKey`: process-local runtime handle (intentionally non-serializable).

use std::sync::atomic::{AtomicU64, Ordering};

use rime_facts::{AssemblerFingerprint, TargetSm};

use crate::framing::{DigestWriter, to_hex};

const DOMAIN_TARGET_ARTIFACT_V1: &[u8] = b"dew.keys.artifact.v1";

/// SKU- and process-independent mathematical identity of a region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticKey(pub [u8; 32]);

impl SemanticKey {
    pub fn to_hex(&self) -> String {
        to_hex(&self.0)
    }
}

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

/// Content-addressed key for target-specific compiled artifacts and certifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TargetArtifactKey(pub [u8; 32]);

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

    pub fn to_hex(&self) -> String {
        to_hex(&self.0)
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
