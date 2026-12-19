//! Process-wide verified content-addressed `ImageRegistry` with optional content-addressed
//! persistent image store beside XLA's compilation cache.
//!
//! All entries are cryptographically verified (full 32-byte BLAKE3 + valid ELF64 CUBIN) before
//! insertion. Atomic bundle install validates every image before publishing any entry.
//! Persistent cache write/rename errors propagate loudly so a warm producer can never silently
//! publish an unusable cold artifact.
//!
//! Zero filesystem paths ever appear in HLO/StableHLO:
//! - `<dir>/<image_digest_hex>.rimekb` stores the self-verifying single-entry `KernelBundle`.
//! - `<dir>/<schedule_key_hex>.rimeref` stores a BLAKE3-authenticated pointer from the
//!   compiler-free schedule lookup key to its `image_digest`, allowing ordinary `jax.jit` in a
//!   compiler-free fresh process to hit both the verified image and XLA's persistent compilation
//!   cache without invoking `ptxas`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock, RwLock};

use rime_canon::framing::{blake3_domain, to_hex};
use rime_fs::FsError;

use crate::FfiError;
use crate::bundle::{ImageEntry, KernelBundle};

const SCHEDULE_REF_MAGIC: &[u8; 8] = b"RIMEREF1";
const SCHEDULE_REF_DOMAIN: &[u8] = b"dew.rime.sched_ref.v1";
const SCHEDULE_REF_LEN: usize = 8 + 32 + 32 + 32;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PersistentCacheLocation {
    root: PathBuf,
    subdir: Option<PathBuf>,
}

impl PersistentCacheLocation {
    fn full_dir(&self) -> PathBuf {
        match &self.subdir {
            Some(sub) => self.root.join(sub),
            None => self.root.clone(),
        }
    }

    fn entry_rel(&self, filename: &str) -> PathBuf {
        match &self.subdir {
            Some(sub) => sub.join(filename),
            None => PathBuf::from(filename),
        }
    }

    fn entry_display(&self, filename: &str) -> PathBuf {
        self.full_dir().join(filename)
    }
}

static REGISTRY: OnceLock<RwLock<HashMap<[u8; 32], Arc<ImageEntry>>>> = OnceLock::new();
static SCHEDULE_REFS: OnceLock<RwLock<HashMap<[u8; 32], [u8; 32]>>> = OnceLock::new();
static PERSISTENT_DIR: OnceLock<RwLock<Option<PersistentCacheLocation>>> = OnceLock::new();

fn table() -> &'static RwLock<HashMap<[u8; 32], Arc<ImageEntry>>> {
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn schedule_ref_table() -> &'static RwLock<HashMap<[u8; 32], [u8; 32]>> {
    SCHEDULE_REFS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn persistent_slot() -> &'static RwLock<Option<PersistentCacheLocation>> {
    PERSISTENT_DIR.get_or_init(|| RwLock::new(None))
}

fn persistent_location() -> Option<PersistentCacheLocation> {
    persistent_slot()
        .read()
        .expect("persistent cache dir lock poisoned")
        .clone()
}

/// Configures the optional content-addressed persistent image cache directory rooted at `root`
/// (with optional managed relative subdirectory `subdir`, e.g. `root = jax_compilation_cache_dir`,
/// `subdir = Some("rime_images")`). Passing `None` disables disk lookup/persistence.
pub fn set_persistent_cache_location(root: Option<PathBuf>, subdir: Option<PathBuf>) {
    let loc = root.map(|r| PersistentCacheLocation {
        root: r,
        subdir: subdir.filter(|s| !s.as_os_str().is_empty()),
    });
    let mut guard = persistent_slot()
        .write()
        .expect("persistent cache dir lock poisoned");
    *guard = loc;
}

/// Configures a direct persistent image cache root directory (`subdir = None`).
pub fn set_persistent_cache_dir(dir: Option<PathBuf>) {
    set_persistent_cache_location(dir, None);
}

/// Returns the currently configured persistent image cache directory, if any.
pub fn persistent_cache_dir() -> Option<PathBuf> {
    persistent_location().map(|loc| loc.full_dir())
}

/// Returns the currently configured `(root, subdir)` trust-boundary pair, if any.
pub fn persistent_cache_location() -> Option<(PathBuf, Option<PathBuf>)> {
    persistent_location().map(|loc| (loc.root, loc.subdir))
}

fn cache_entry_filename(digest: &[u8; 32]) -> String {
    format!("{}.rimekb", to_hex(digest))
}

fn schedule_ref_filename(schedule_key: &[u8; 32]) -> String {
    format!("{}.rimeref", to_hex(schedule_key))
}

fn persist_entry_if_configured(entry: &ImageEntry) -> Result<(), FfiError> {
    let Some(loc) = persistent_location() else {
        return Ok(());
    };
    let fname = cache_entry_filename(&entry.image_digest);
    let rel = loc.entry_rel(&fname);
    let display = loc.entry_display(&fname);
    if rime_fs::exists_regular_under(&loc.root, &rel)
        .map_err(|err| FfiError::CachePersist(format!("{}: {err}", display.display())))?
    {
        return Ok(());
    }
    let mut single = KernelBundle::new();
    single.entries.insert(entry.image_digest, entry.clone());
    let encoded = single.encode();
    rime_fs::write_atomic_under(&loc.root, &rel, &encoded)
        .map_err(|err| FfiError::CachePersist(format!("{}: {err}", display.display())))
}

fn encode_schedule_ref(schedule_key: &[u8; 32], image_digest: &[u8; 32]) -> [u8; SCHEDULE_REF_LEN] {
    let mut buf = [0u8; SCHEDULE_REF_LEN];
    buf[0..8].copy_from_slice(SCHEDULE_REF_MAGIC);
    buf[8..40].copy_from_slice(schedule_key);
    buf[40..72].copy_from_slice(image_digest);
    let mac = blake3_domain(SCHEDULE_REF_DOMAIN, &buf[0..72]);
    buf[72..104].copy_from_slice(&mac);
    buf
}

fn decode_schedule_ref(expected_schedule_key: &[u8; 32], bytes: &[u8]) -> Result<[u8; 32], FfiError> {
    if bytes.len() != SCHEDULE_REF_LEN {
        return Err(FfiError::InvalidBundle(Cow::Owned(format!(
            "schedule ref has invalid length {} (expected {SCHEDULE_REF_LEN})",
            bytes.len()
        ))));
    }
    if &bytes[0..8] != SCHEDULE_REF_MAGIC {
        return Err(FfiError::InvalidBundle(Cow::Borrowed(
            "invalid schedule ref magic",
        )));
    }
    if &bytes[8..40] != expected_schedule_key {
        return Err(FfiError::InvalidBundle(Cow::Borrowed(
            "schedule ref key does not match requested schedule key",
        )));
    }
    let expected_mac = blake3_domain(SCHEDULE_REF_DOMAIN, &bytes[0..72]);
    if bytes[72..104] != expected_mac {
        return Err(FfiError::InvalidBundle(Cow::Borrowed(
            "schedule ref MAC verification failed (corrupted or tampered)",
        )));
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&bytes[40..72]);
    Ok(digest)
}

fn persist_schedule_ref_if_configured(
    schedule_key: &[u8; 32],
    image_digest: &[u8; 32],
) -> Result<(), FfiError> {
    let Some(loc) = persistent_location() else {
        return Ok(());
    };
    let fname = schedule_ref_filename(schedule_key);
    let rel = loc.entry_rel(&fname);
    let display = loc.entry_display(&fname);
    if rime_fs::exists_regular_under(&loc.root, &rel)
        .map_err(|err| FfiError::CachePersist(format!("{}: {err}", display.display())))?
    {
        return Ok(());
    }
    let encoded = encode_schedule_ref(schedule_key, image_digest);
    rime_fs::write_atomic_under(&loc.root, &rel, &encoded)
        .map_err(|err| FfiError::CachePersist(format!("{}: {err}", display.display())))
}

/// Verifies and installs a single kernel image into the registry (and atomically persists it into
/// the content-addressed persistent image cache if configured, propagating any IO error).
pub fn install_entry(entry: ImageEntry) -> Result<[u8; 32], FfiError> {
    entry.verify()?;
    persist_entry_if_configured(&entry)?;
    let digest = entry.image_digest;
    let mut guard = table().write().expect("image registry lock poisoned");
    guard.insert(digest, Arc::new(entry));
    Ok(digest)
}

/// Records an authenticated mapping from a compiler-free `schedule_key` to a verified
/// `image_digest`, persisting both `<dir>/<digest>.rimekb` and `<dir>/<schedule_key>.rimeref`
/// atomically into the active persistent cache directory when configured.
pub fn install_schedule_ref(
    schedule_key: &[u8; 32],
    image_digest: &[u8; 32],
) -> Result<(), FfiError> {
    // Ensure the referenced image is installed, verified, and present in the active cache dir.
    let entry = get_verified(image_digest)?;
    persist_entry_if_configured(&entry)?;
    if let Some(loc) = persistent_location() {
        let fname = schedule_ref_filename(schedule_key);
        let rel = loc.entry_rel(&fname);
        let display = loc.entry_display(&fname);
        let encoded = encode_schedule_ref(schedule_key, image_digest);
        rime_fs::write_atomic_under(&loc.root, &rel, &encoded)
            .map_err(|err| FfiError::CachePersist(format!("{}: {err}", display.display())))?;
    }
    let mut guard = schedule_ref_table()
        .write()
        .expect("schedule ref lock poisoned");
    guard.insert(*schedule_key, *image_digest);
    Ok(())
}

/// Resolves a verified `ImageEntry` from a compiler-free `schedule_key` without invoking `ptxas`.
///
/// On an in-memory hit, writes through both `<digest>.rimekb` and `<schedule_key>.rimeref` to the
/// currently active persistent cache directory if not already present there, so switching cache
/// directories `A -> B` in one process never leaves `B` missing its image/ref for a fresh consumer.
///
/// Returns `Ok(None)` on a clean cache miss (no `.rimeref` recorded).
/// Returns `Err(...)` loudly if a recorded `.rimeref` is corrupted or its referenced `.rimekb`
/// image is missing or tampered (never silently falls back past integrity failures).
pub fn lookup_schedule_ref_verified(
    schedule_key: &[u8; 32],
) -> Result<Option<Arc<ImageEntry>>, FfiError> {
    {
        let guard = schedule_ref_table()
            .read()
            .expect("schedule ref lock poisoned");
        if let Some(digest) = guard.get(schedule_key).copied() {
            drop(guard);
            let entry = get_verified(&digest)?;
            persist_entry_if_configured(&entry)?;
            persist_schedule_ref_if_configured(schedule_key, &digest)?;
            return Ok(Some(entry));
        }
    }
    let Some(loc) = persistent_location() else {
        return Ok(None);
    };
    let fname = schedule_ref_filename(schedule_key);
    let rel = loc.entry_rel(&fname);
    let display = loc.entry_display(&fname);
    let bytes = match rime_fs::read_regular_under(&loc.root, &rel, Some(SCHEDULE_REF_LEN)) {
        Ok(bytes) => bytes,
        Err(FsError::NotFound(_)) => return Ok(None),
        Err(err) => {
            return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                "failed reading persistent schedule ref {}: {err}",
                display.display()
            ))));
        }
    };
    let digest = decode_schedule_ref(schedule_key, &bytes)?;
    let entry = get_verified(&digest)?;
    let mut guard = schedule_ref_table()
        .write()
        .expect("schedule ref lock poisoned");
    guard.insert(*schedule_key, digest);
    Ok(Some(entry))
}

/// Verifies EVERY entry in `bundle` before atomically installing all of them.
pub fn install_bundle(bundle: KernelBundle) -> Result<usize, FfiError> {
    for entry in bundle.entries.values() {
        entry.verify()?;
    }
    let count = bundle.entries.len();
    let mut guard = table().write().expect("image registry lock poisoned");
    for (digest, entry) in bundle.entries {
        guard.insert(digest, Arc::new(entry));
    }
    Ok(count)
}

/// Decodes and verifies raw bundle bytes, then atomically installs them.
pub fn install_bundle_bytes(bytes: &[u8]) -> Result<usize, FfiError> {
    let bundle = KernelBundle::decode_and_verify(bytes)?;
    install_bundle(bundle)
}

/// Looks up a previously verified kernel image by full 32-byte digest.
/// If absent from in-memory `ImageRegistry` and a persistent image cache dir is configured,
/// automatically loads, verifies (full BLAKE3 + ELF64), and installs `<dir>/<digest>.rimekb` once.
pub fn get_verified(digest: &[u8; 32]) -> Result<Arc<ImageEntry>, FfiError> {
    {
        let guard = table().read().expect("image registry lock poisoned");
        if let Some(found) = guard.get(digest) {
            return Ok(Arc::clone(found));
        }
    }
    if let Some(loc) = persistent_location() {
        let fname = cache_entry_filename(digest);
        let rel = loc.entry_rel(&fname);
        let display = loc.entry_display(&fname);
        match rime_fs::read_regular_under(&loc.root, &rel, None) {
            Ok(bytes) => {
                let bundle = KernelBundle::decode_and_verify(&bytes)?;
                let entry = bundle.entries.get(digest).cloned().ok_or_else(|| {
                    FfiError::InvalidBundle(Cow::Owned(format!(
                        "persistent image file {} does not hold requested digest {}",
                        display.display(),
                        to_hex(digest)
                    )))
                })?;
                let arc = Arc::new(entry);
                let mut guard = table().write().expect("image registry lock poisoned");
                guard.insert(*digest, Arc::clone(&arc));
                return Ok(arc);
            }
            Err(FsError::NotFound(_)) => {}
            Err(err) => {
                return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                    "failed reading persistent image cache {}: {err}",
                    display.display()
                ))));
            }
        }
    }
    Err(FfiError::MissingImage(to_hex(digest)))
}

/// Builds a deduplicated `KernelBundle` (exact multiplicity == 1 per unique digest) for the
/// requested digests. Fails loudly if any digest is missing.
pub fn export_bundle(digests: &[[u8; 32]]) -> Result<KernelBundle, FfiError> {
    let mut bundle = KernelBundle::new();
    for digest in digests {
        if bundle.entries.contains_key(digest) {
            continue;
        }
        let entry = get_verified(digest)?;
        bundle.entries.insert(*digest, (*entry).clone());
    }
    Ok(bundle)
}

/// Clears all installed in-memory images and schedule refs (used to prove fresh-rank empty-cache loads).
pub fn clear() {
    let mut guard = table().write().expect("image registry lock poisoned");
    guard.clear();
    drop(guard);
    let mut sguard = schedule_ref_table()
        .write()
        .expect("schedule ref lock poisoned");
    sguard.clear();
}

/// Returns whether a verified image with `digest` is currently installed in memory.
pub fn contains(digest: &[u8; 32]) -> bool {
    table()
        .read()
        .expect("image registry lock poisoned")
        .contains_key(digest)
}

/// Returns the number of unique verified images currently installed in memory.
pub fn count() -> usize {
    table().read().expect("image registry lock poisoned").len()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(miri))]
    use crate::bundle::tests::minimal_elf_cubin_for_symbol;
    #[cfg(not(miri))]
    use rime_facts::TargetSm;
    #[cfg(not(miri))]
    use std::sync::Mutex;

    /// Serializes tests that mutate the process-global persistent cache directory.
    #[cfg(not(miri))]
    static TEST_CACHE_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn schedule_ref_roundtrips_and_detects_tamper() {
        let sched = [0x11u8; 32];
        let digest = [0x22u8; 32];
        let encoded = encode_schedule_ref(&sched, &digest);
        assert_eq!(decode_schedule_ref(&sched, &encoded).unwrap(), digest);

        let mut bad = encoded;
        bad[50] ^= 0x01;
        assert!(decode_schedule_ref(&sched, &bad).is_err());
        assert!(decode_schedule_ref(&[0x33u8; 32], &encoded).is_err());
    }

    #[cfg(not(miri))]
    #[test]
    fn persist_error_propagates_loudly_on_invalid_cache_dir() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let file_as_dir = std::env::temp_dir().join(format!(
            "rime_not_a_dir_{}.sentinel",
            std::process::id()
        ));
        std::fs::write(&file_as_dir, b"occupied").unwrap();
        set_persistent_cache_dir(Some(file_as_dir.clone()));

        let cubin = minimal_elf_cubin_for_symbol("rime_test_entry");
        let entry = ImageEntry {
            image_digest: *blake3::hash(&cubin).as_bytes(),
            recipe_key: [0xaa; 32],
            target_sm: TargetSm::Sm90a,
            entry_symbol: "rime_test_entry".into(),
            smem_bytes: 0,
            uses_pdl: false,
            required_features: 0,
            reg_count: 32,
            frame_bytes: 0,
            cubin,
        };
        let res = install_entry(entry);
        *persistent_slot().write().unwrap() = prev;
        let _ = std::fs::remove_file(&file_as_dir);

        assert!(
            matches!(res, Err(FfiError::CachePersist(_))),
            "expected CachePersist error when cache dir is a regular file, got {res:?}"
        );
    }

    #[cfg(not(miri))]
    #[test]
    fn switching_persistent_cache_dir_and_oversized_ref_bound() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir_a = std::env::temp_dir().join(format!("rime_cache_switch_a_{pid}"));
        let dir_b = std::env::temp_dir().join(format!("rime_cache_switch_b_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);

        clear();
        set_persistent_cache_location(Some(dir_a.clone()), Some(PathBuf::from("rime_images")));
        let cubin = minimal_elf_cubin_for_symbol("rime_switch_test");
        let entry = ImageEntry {
            image_digest: *blake3::hash(&cubin).as_bytes(),
            recipe_key: [0xbb; 32],
            target_sm: TargetSm::Sm90a,
            entry_symbol: "rime_switch_test".into(),
            smem_bytes: 0,
            uses_pdl: false,
            required_features: 0,
            reg_count: 32,
            frame_bytes: 0,
            cubin,
        };
        let sched = [0x55u8; 32];
        let digest = install_entry(entry).unwrap();
        install_schedule_ref(&sched, &digest).unwrap();
        assert!(dir_a.join("rime_images").join(cache_entry_filename(&digest)).is_file());
        assert!(dir_a.join("rime_images").join(schedule_ref_filename(&sched)).is_file());

        // Switch persistent cache dir A -> B in the same process while image+ref remain in memory.
        set_persistent_cache_location(Some(dir_b.clone()), Some(PathBuf::from("rime_images")));
        let hit = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(hit.image_digest, digest);
        assert!(dir_b.join("rime_images").join(cache_entry_filename(&digest)).is_file());
        assert!(dir_b.join("rime_images").join(schedule_ref_filename(&sched)).is_file());

        // Clear memory completely (simulating fresh consumer pointed ONLY at B) and verify hit.
        clear();
        let cold_b = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(cold_b.image_digest, digest);

        // Oversized `.rimeref` (> SCHEDULE_REF_LEN = 104 bytes) is refused by bounded read.
        let bloated_sched = [0x77u8; 32];
        let bloated_path = dir_b
            .join("rime_images")
            .join(schedule_ref_filename(&bloated_sched));
        std::fs::write(&bloated_path, vec![0xABu8; SCHEDULE_REF_LEN + 64]).unwrap();
        let oversized_err = lookup_schedule_ref_verified(&bloated_sched).unwrap_err();
        assert!(
            matches!(oversized_err, FfiError::InvalidBundle(ref msg) if msg.contains("maximum size")),
            "expected bounded-size refusal on oversized .rimeref, got {oversized_err:?}"
        );

        clear();
        *persistent_slot().write().unwrap() = prev;
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[cfg(all(unix, not(miri)))]
    #[test]
    fn symlinked_persistent_cache_root_and_subdir_are_refused_without_mutating_target() {
        use std::os::unix::fs::symlink;

        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("rime_cache_symlink_{pid}"));
        let _ = std::fs::remove_dir_all(&root);
        let real_root = root.join("real_root");
        let real_sub = real_root.join("rime_images");
        let linked_root = root.join("linked_root");
        let root_with_linked_sub = root.join("root_linked_sub");
        std::fs::create_dir_all(&real_sub).unwrap();
        std::fs::create_dir_all(&root_with_linked_sub).unwrap();
        symlink(&real_root, &linked_root).unwrap();
        symlink(&real_sub, root_with_linked_sub.join("rime_images")).unwrap();

        let cubin = minimal_elf_cubin_for_symbol("rime_symlink_test");
        let make_entry = || ImageEntry {
            image_digest: *blake3::hash(&cubin).as_bytes(),
            recipe_key: [0xcc; 32],
            target_sm: TargetSm::Sm90a,
            entry_symbol: "rime_symlink_test".into(),
            smem_bytes: 0,
            uses_pdl: false,
            required_features: 0,
            reg_count: 32,
            frame_bytes: 0,
            cubin: cubin.clone(),
        };
        let sched = [0x66u8; 32];

        // 1. Linked store root above a real `rime_images/` dir is refused on read and write.
        clear();
        set_persistent_cache_location(Some(linked_root), Some(PathBuf::from("rime_images")));
        assert!(matches!(install_entry(make_entry()), Err(FfiError::CachePersist(_))));
        assert!(std::fs::read_dir(&real_sub).unwrap().next().is_none());
        assert!(matches!(
            lookup_schedule_ref_verified(&sched),
            Err(FfiError::InvalidBundle(_))
        ));

        // 2. Real store root above a linked `rime_images/` subdir is also refused.
        clear();
        set_persistent_cache_location(
            Some(root_with_linked_sub),
            Some(PathBuf::from("rime_images")),
        );
        assert!(matches!(install_entry(make_entry()), Err(FfiError::CachePersist(_))));
        assert!(std::fs::read_dir(&real_sub).unwrap().next().is_none());
        assert!(matches!(
            lookup_schedule_ref_verified(&sched),
            Err(FfiError::InvalidBundle(_))
        ));

        clear();
        *persistent_slot().write().unwrap() = prev;
        let _ = std::fs::remove_dir_all(&root);
    }
}
