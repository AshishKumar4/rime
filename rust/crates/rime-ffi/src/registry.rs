//! Process-wide verified content-addressed `ImageRegistry` with optional content-addressed
//! persistent image store beside XLA's compilation cache.
//!
//! All entries are cryptographically verified (full 32-byte BLAKE3 + valid ELF64 CUBIN) before
//! insertion. Atomic bundle install validates every image before publishing any entry.
//! Persistent cache write/rename errors propagate loudly so a warm producer can never silently
//! publish an unusable cold artifact.
//!
//! Zero filesystem paths ever appear in HLO/StableHLO:
//! - `<dir>/<cubin_digest_hex>.rimecubin` stores each deduplicated raw ELF64 CUBIN binary once.
//! - `<dir>/<image_digest_hex>.rimekb` stores the tiny self-verifying `RIMEREC1` launch record
//!   committing to `(cubin_digest, recipe_key, target_sm, entry_symbol, ...)` so multiple exported
//!   kernels or recipes sharing one CUBIN never collide or duplicate binary bytes.
//! - `<dir>/<schedule_key_hex>.rimeref` stores a BLAKE3-authenticated pointer from the
//!   compiler-free schedule lookup key to its `image_digest`, published strictly after its
//!   `.rimecubin` and `.rimekb` so cold consumers hit both the verified image and XLA's persistent
//!   compilation cache without invoking `ptxas`.

use std::borrow::Cow;
#[cfg(test)]
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use rime_canon::framing::{blake3_domain, to_hex};
use rime_fs::FsError;

use crate::FfiError;
use crate::bundle::{ImageEntry, KernelBundle, LaunchRecord};

const SCHEDULE_REF_MAGIC: &[u8; 8] = b"RIMEREF1";
const SCHEDULE_REF_DOMAIN: &[u8] = b"dew.rime.sched_ref.v1";
const SCHEDULE_REF_LEN: usize = 8 + 32 + 32 + 32;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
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

/// One configuration of the persistent cache: its location, and which configuration it is (each
/// `set_persistent_cache_location` call starts a new one, even of the same location).
#[derive(Debug, Clone)]
struct Activation {
    loc: PersistentCacheLocation,
    epoch: u64,
}

/// The active persistent cache, with the schedule refs this activation has seen its location hold:
/// the `.rimeref` naming the image, and that image's `.rimekb` and `.rimecubin`, byte for byte,
/// read or written in this activation. A ref it holds is looked up with no filesystem access.
#[derive(Debug)]
struct ActiveCache {
    activation: Activation,
    backed: ScheduleRefMap,
}

type CubinMap = HashMap<[u8; 32], Arc<[u8]>>;
type RegistryMap = HashMap<[u8; 32], Arc<ImageEntry>>;
type ScheduleRefMap = HashMap<[u8; 32], [u8; 32]>;

static CUBINS: OnceLock<RwLock<CubinMap>> = OnceLock::new();
static REGISTRY: OnceLock<RwLock<RegistryMap>> = OnceLock::new();
static SCHEDULE_REFS: OnceLock<RwLock<ScheduleRefMap>> = OnceLock::new();
static PERSISTENT_DIR: OnceLock<RwLock<Option<ActiveCache>>> = OnceLock::new();
static ACTIVATIONS: AtomicU64 = AtomicU64::new(0);
/// Orders every schedule ref's commit: its `.rimeref` written or read, then the process mapping and
/// the backing count set from it, as one step. The images refs name are prepared outside it.
static REF_COMMITS: Mutex<()> = Mutex::new(());
#[cfg(test)]
static PERSIST_BLOB_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static LAUNCH_RECORD_READS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
thread_local! {
    /// Run once by this thread's next `install_schedule_ref`, between its snapshot of the active
    /// cache and its commit.
    static BEFORE_REF_COMMIT: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// Fails this thread's next ref write before rename, as a pre-rename IO failure would.
    static FAIL_BEFORE_REF_WRITE: Cell<bool> = const { Cell::new(false) };
    /// Fails this thread's next ref write after its rename, as a failed directory sync would.
    static FAIL_AFTER_REF_WRITE: Cell<bool> = const { Cell::new(false) };
    /// Optional hook executed right after an injected post-rename ref failure and before the
    /// process reconciles its warm mapping (simulating another process publishing a third digest).
    static AFTER_FAILED_REF_WRITE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

fn cubin_table() -> &'static RwLock<CubinMap> {
    CUBINS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn table() -> &'static RwLock<RegistryMap> {
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn intern_cubin(cubin_digest: [u8; 32], cubin: Arc<[u8]>) -> Arc<[u8]> {
    {
        let guard = cubin_table().read().expect("cubin table lock poisoned");
        if let Some(existing) = guard.get(&cubin_digest) {
            return Arc::clone(existing);
        }
    }
    let mut guard = cubin_table().write().expect("cubin table lock poisoned");
    Arc::clone(guard.entry(cubin_digest).or_insert(cubin))
}

fn schedule_ref_table() -> &'static RwLock<ScheduleRefMap> {
    SCHEDULE_REFS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn ref_commit() -> MutexGuard<'static, ()> {
    REF_COMMITS
        .lock()
        .expect("schedule ref commit lock poisoned")
}

fn mapped_digest(schedule_key: &[u8; 32]) -> Option<[u8; 32]> {
    schedule_ref_table()
        .read()
        .expect("schedule ref lock poisoned")
        .get(schedule_key)
        .copied()
}

fn map_schedule_ref(schedule_key: [u8; 32], image_digest: [u8; 32]) {
    schedule_ref_table()
        .write()
        .expect("schedule ref lock poisoned")
        .insert(schedule_key, image_digest);
}

fn persistent_slot() -> &'static RwLock<Option<ActiveCache>> {
    PERSISTENT_DIR.get_or_init(|| RwLock::new(None))
}

fn active() -> Option<Activation> {
    persistent_slot()
        .read()
        .expect("persistent cache dir lock poisoned")
        .as_ref()
        .map(|cache| cache.activation.clone())
}

fn persistent_location() -> Option<PersistentCacheLocation> {
    active().map(|activation| activation.loc)
}

/// Whether `activation`, still the active one, has seen its location hold `schedule_key`'s ref to
/// `image_digest` and that image's files.
fn is_schedule_ref_backed(
    activation: &Activation,
    schedule_key: &[u8; 32],
    image_digest: &[u8; 32],
) -> bool {
    persistent_slot()
        .read()
        .expect("persistent cache dir lock poisoned")
        .as_ref()
        .is_some_and(|cache| {
            cache.activation.epoch == activation.epoch
                && cache.backed.get(schedule_key) == Some(image_digest)
        })
}

/// Records that `activation`'s location holds `schedule_key`'s ref to `image_digest` and that
/// image's files, unless another activation has replaced it since.
fn mark_schedule_ref_backed(
    activation: &Activation,
    schedule_key: [u8; 32],
    image_digest: [u8; 32],
) {
    let mut guard = persistent_slot()
        .write()
        .expect("persistent cache dir lock poisoned");
    if let Some(cache) = guard.as_mut()
        && cache.activation.epoch == activation.epoch
    {
        cache.backed.insert(schedule_key, image_digest);
    }
}

/// Withdraws what the active activation counted for `schedule_key`. A ref write for it, from any
/// activation into any location, may change what the active location holds; the count comes back
/// only from a write that completes, or a read, in the active activation.
fn withdraw_schedule_ref_backing(schedule_key: &[u8; 32]) {
    if let Some(cache) = persistent_slot()
        .write()
        .expect("persistent cache dir lock poisoned")
        .as_mut()
    {
        cache.backed.remove(schedule_key);
    }
}

/// Activates `loc` (or no persistent cache) as a new activation, which has seen no ref backed yet.
fn activate(loc: Option<PersistentCacheLocation>) {
    let cache = loc.map(|loc| ActiveCache {
        activation: Activation {
            loc,
            epoch: ACTIVATIONS.fetch_add(1, Ordering::Relaxed),
        },
        backed: HashMap::new(),
    });
    *persistent_slot()
        .write()
        .expect("persistent cache dir lock poisoned") = cache;
}

/// Configures the optional content-addressed persistent image cache directory rooted at `root`
/// (with optional managed relative subdirectory `subdir`, e.g. `root = jax_compilation_cache_dir`,
/// `subdir = Some("rime_images")`). Passing `None` disables disk lookup/persistence. Each call
/// starts a new activation: the first lookup of each schedule ref in it checks the location again.
pub fn set_persistent_cache_location(root: Option<PathBuf>, subdir: Option<PathBuf>) {
    activate(root.map(|r| PersistentCacheLocation {
        root: r,
        subdir: subdir.filter(|s| !s.as_os_str().is_empty()),
    }));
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

fn cubin_filename(cubin_digest: &[u8; 32]) -> String {
    format!("{}.rimecubin", to_hex(cubin_digest))
}

fn cache_entry_filename(digest: &[u8; 32]) -> String {
    format!("{}.rimekb", to_hex(digest))
}

fn schedule_ref_filename(schedule_key: &[u8; 32]) -> String {
    format!("{}.rimeref", to_hex(schedule_key))
}

/// Ensures `fname` beneath `loc` holds exact bytes `expected` durably on disk via
/// `rime_fs::ensure_regular_durable_under`:
/// - On a warm matching regular file, completes the durable handoff (`fsync(file)` + `fsync(dir)`
///   on Unix) without rewriting or allocating a copy of the file so concurrent writers observing
///   a just-renamed entry before the first writer's directory sync (or retries after sync failure)
///   never acknowledge an unsynced publication.
/// - On missing, torn, stale-metadata, or oversized regular files, repairs atomically under the
///   same pinned directory handle.
/// - Symlinks and non-regular entries fail closed.
fn persist_blob_if_changed(
    loc: &PersistentCacheLocation,
    fname: &str,
    expected: &[u8],
) -> Result<(), FfiError> {
    #[cfg(test)]
    PERSIST_BLOB_CALLS.fetch_add(1, Ordering::Relaxed);
    let rel = loc.entry_rel(fname);
    let display = loc.entry_display(fname);
    rime_fs::ensure_regular_durable_under(&loc.root, &rel, expected)
        .map_err(|err| FfiError::CachePersist(format!("{}: {err}", display.display())))
}

fn persist_entry_in(entry: &ImageEntry, loc: &PersistentCacheLocation) -> Result<(), FfiError> {
    // Publish deduplicated CUBIN first, then its tiny metadata-only launch record, preserving
    // durable crash ordering `.rimecubin -> .rimekb` with zero CUBIN cloning on warm hits.
    let cubin_fname = cubin_filename(&entry.record.cubin_digest);
    persist_blob_if_changed(loc, &cubin_fname, &entry.cubin)?;
    let rec_fname = cache_entry_filename(&entry.record.image_digest);
    let rec_bytes = entry.encode_record_file();
    persist_blob_if_changed(loc, &rec_fname, &rec_bytes)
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

fn persist_schedule_ref_in(
    schedule_key: &[u8; 32],
    image_digest: &[u8; 32],
    loc: &PersistentCacheLocation,
) -> Result<(), FfiError> {
    let fname = schedule_ref_filename(schedule_key);
    let encoded = encode_schedule_ref(schedule_key, image_digest);
    persist_blob_if_changed(loc, &fname, &encoded)
}

/// Writes `schedule_key`'s ref to `image_digest` durably into `activation`'s location, holding
/// `REF_COMMITS`: the active activation's count for the key is withdrawn first, and counted again
/// once the write completes, in `activation` if it is still the active one. Any failed write drops
/// the in-memory mapping unconditionally under `REF_COMMITS` so the next lookup resolves and
/// verifies read-only from disk (yielding D1 if unchanged, D2 if renamed, or a third publisher's
/// D3 committed before or after the error returned) rather than writing a stale mapping over disk.
fn commit_schedule_ref_in(
    activation: &Activation,
    schedule_key: &[u8; 32],
    image_digest: &[u8; 32],
) -> Result<(), FfiError> {
    withdraw_schedule_ref_backing(schedule_key);
    let write_result = (|| -> Result<(), FfiError> {
        #[cfg(test)]
        if FAIL_BEFORE_REF_WRITE.with(|fail| fail.replace(false)) {
            return Err(FfiError::CachePersist(
                "injected failure before the ref's rename".into(),
            ));
        }
        persist_schedule_ref_in(schedule_key, image_digest, &activation.loc)?;
        #[cfg(test)]
        if FAIL_AFTER_REF_WRITE.with(|fail| fail.replace(false)) {
            if let Some(hook) = AFTER_FAILED_REF_WRITE.with(RefCell::take) {
                hook();
            }
            return Err(FfiError::CachePersist(
                "injected failure after the ref's rename".into(),
            ));
        }
        Ok(())
    })();
    if let Err(err) = write_result {
        unmap_schedule_ref(schedule_key);
        return Err(err);
    }
    mark_schedule_ref_backed(activation, *schedule_key, *image_digest);
    Ok(())
}

fn unmap_schedule_ref(schedule_key: &[u8; 32]) {
    schedule_ref_table()
        .write()
        .expect("schedule ref table lock poisoned")
        .remove(schedule_key);
}

/// Whether `fname` beneath `loc` is a regular file holding exactly `expected`, read only.
fn holds_blob_in(
    loc: &PersistentCacheLocation,
    fname: &str,
    expected: &[u8],
) -> Result<bool, FfiError> {
    rime_fs::matches_regular_under(&loc.root, &loc.entry_rel(fname), expected).map_err(|err| {
        FfiError::InvalidBundle(Cow::Owned(format!(
            "failed reading persistent cache entry {}: {err}",
            loc.entry_display(fname).display()
        )))
    })
}

/// Whether `loc` holds `schedule_key`'s ref to `entry`, and `entry`'s `.rimekb` and `.rimecubin`,
/// byte for byte: read only, with no write and no sync.
fn holds_schedule_ref_in(
    loc: &PersistentCacheLocation,
    schedule_key: &[u8; 32],
    entry: &ImageEntry,
) -> Result<bool, FfiError> {
    let digest = &entry.record.image_digest;
    Ok(holds_blob_in(
        loc,
        &schedule_ref_filename(schedule_key),
        &encode_schedule_ref(schedule_key, digest),
    )? && holds_blob_in(
        loc,
        &cache_entry_filename(digest),
        &entry.encode_record_file(),
    )? && holds_blob_in(
        loc,
        &cubin_filename(&entry.record.cubin_digest),
        &entry.cubin,
    )?)
}

/// Verifies and installs a single kernel launch record into the registry (deduplicating its CUBIN
/// in RAM and atomically persisting `.rimecubin` then `.rimekb` when configured).
pub fn install_entry(mut entry: ImageEntry) -> Result<[u8; 32], FfiError> {
    entry.verify()?;
    entry.cubin = intern_cubin(entry.record.cubin_digest, entry.cubin);
    if let Some(loc) = persistent_location() {
        persist_entry_in(&entry, &loc)?;
    }
    let digest = entry.record.image_digest;
    let mut guard = table().write().expect("image registry lock poisoned");
    guard.insert(digest, Arc::new(entry));
    Ok(digest)
}

/// Records an authenticated mapping from a compiler-free `schedule_key` to a verified
/// `image_digest`, persisting both `<dir>/<digest>.rimekb` and `<dir>/<schedule_key>.rimeref`
/// atomically into one pinned persistent cache location snapshot when configured.
pub fn install_schedule_ref(
    schedule_key: &[u8; 32],
    image_digest: &[u8; 32],
) -> Result<(), FfiError> {
    let activation = active();
    let entry = get_verified_in(image_digest, activation.as_ref().map(|a| &a.loc))?;
    if let Some(ref activation) = activation {
        persist_entry_in(&entry, &activation.loc)?;
    }
    #[cfg(test)]
    if let Some(hook) = BEFORE_REF_COMMIT.with(RefCell::take) {
        hook();
    }
    let _commit = ref_commit();
    if let Some(ref activation) = activation {
        commit_schedule_ref_in(activation, schedule_key, image_digest)?;
    }
    map_schedule_ref(*schedule_key, *image_digest);
    Ok(())
}

/// Resolves a verified `ImageEntry` from a compiler-free `schedule_key` without invoking `ptxas`.
///
/// A ref this process maps in memory is the answer. The first lookup of it in an activation of the
/// persistent cache reads the location: where it already holds the ref, record and CUBIN byte for
/// byte, nothing is written; otherwise `.rimecubin -> .rimekb -> .rimeref` are written through
/// durably under one pinned location snapshot. Later lookups in the same activation touch no file.
///
/// A ref only on disk is resolved from the active location: the record and CUBIN it names are
/// read there, or, for an image this process already holds verified, compared with the
/// location's files. Publishing and resolving one key commit in one order (`REF_COMMITS`), so a
/// lookup that touches no file answers what the location's ref names.
///
/// Returns `Ok(None)` on a clean cache miss (no `.rimeref` recorded).
/// Returns `Err(...)` loudly if a recorded `.rimeref` is corrupted or the `.rimekb` or
/// `.rimecubin` it names is missing or tampered in the location (never silently falls back past
/// integrity failures); republishing the ref (`install_schedule_ref`) repairs it.
pub fn lookup_schedule_ref_verified(
    schedule_key: &[u8; 32],
) -> Result<Option<Arc<ImageEntry>>, FfiError> {
    let activation = active();
    let mapped = mapped_digest(schedule_key);
    if let Some(digest) = mapped
        && activation
            .as_ref()
            .is_none_or(|a| is_schedule_ref_backed(a, schedule_key, &digest))
    {
        return get_verified_in(&digest, activation.as_ref().map(|a| &a.loc)).map(Some);
    }
    let Some(activation) = activation else {
        return Ok(None);
    };
    let loc = &activation.loc;
    // An unmapped key's image is prepared before the commit, from the ref as read now; the commit
    // reads the ref again and keeps the image only where the ref still names it.
    let prepared = match mapped {
        Some(_) => None,
        None => match read_schedule_ref_in(loc, schedule_key)? {
            Some(digest) => Some(resolve_in(&digest, loc)?),
            None => None,
        },
    };
    let _commit = ref_commit();
    if let Some(digest) = mapped_digest(schedule_key) {
        let entry = get_verified_in(&digest, Some(loc))?;
        if !is_schedule_ref_backed(&activation, schedule_key, &digest) {
            if holds_schedule_ref_in(loc, schedule_key, &entry)? {
                mark_schedule_ref_backed(&activation, *schedule_key, digest);
            } else {
                persist_entry_in(&entry, loc)?;
                commit_schedule_ref_in(&activation, schedule_key, &digest)?;
            }
        }
        return Ok(Some(entry));
    }
    let Some(digest) = read_schedule_ref_in(loc, schedule_key)? else {
        return Ok(None);
    };
    let entry = match prepared {
        Some(entry) if entry.record.image_digest == digest => entry,
        _ => resolve_in(&digest, loc)?,
    };
    mark_schedule_ref_backed(&activation, *schedule_key, digest);
    map_schedule_ref(*schedule_key, digest);
    Ok(Some(entry))
}

/// The image digest `loc`'s `.rimeref` for `schedule_key` names; `None` where it has none.
fn read_schedule_ref_in(
    loc: &PersistentCacheLocation,
    schedule_key: &[u8; 32],
) -> Result<Option<[u8; 32]>, FfiError> {
    let fname = schedule_ref_filename(schedule_key);
    let rel = loc.entry_rel(&fname);
    match rime_fs::read_regular_under(&loc.root, &rel, Some(SCHEDULE_REF_LEN)) {
        Ok(bytes) => decode_schedule_ref(schedule_key, &bytes).map(Some),
        Err(FsError::NotFound(_)) => Ok(None),
        Err(err) => Err(FfiError::InvalidBundle(Cow::Owned(format!(
            "failed reading persistent schedule ref {}: {err}",
            loc.entry_display(&fname).display()
        )))),
    }
}

/// The image `digest` names, as `loc` holds it. An image this process holds verified is compared
/// with the location's `.rimekb` and `.rimecubin` (length first, then bytes) and refused where
/// either is missing or differs; any other is read from the location and verified.
fn resolve_in(
    digest: &[u8; 32],
    loc: &PersistentCacheLocation,
) -> Result<Arc<ImageEntry>, FfiError> {
    let held = table()
        .read()
        .expect("image registry lock poisoned")
        .get(digest)
        .cloned();
    let Some(entry) = held else {
        return load_verified_in(digest, loc);
    };
    if holds_blob_in(
        loc,
        &cache_entry_filename(digest),
        &entry.encode_record_file(),
    )? && holds_blob_in(
        loc,
        &cubin_filename(&entry.record.cubin_digest),
        &entry.cubin,
    )? {
        return Ok(entry);
    }
    Err(FfiError::InvalidBundle(Cow::Owned(format!(
        "persistent image {} in {} is missing or differs from the verified image",
        to_hex(digest),
        loc.full_dir().display()
    ))))
}

fn insert_verified_bundle(bundle: KernelBundle, collect_records: bool) -> (usize, Vec<LaunchRecord>) {
    let (cubins, entries) = bundle.into_parts();
    let count = entries.len();
    let mut interned: HashMap<[u8; 32], Arc<[u8]>> = HashMap::with_capacity(cubins.len());
    for (digest, cubin) in cubins {
        interned.insert(digest, intern_cubin(digest, cubin));
    }
    let mut records = if collect_records {
        Vec::with_capacity(count)
    } else {
        Vec::new()
    };
    let mut prepared: Vec<([u8; 32], Arc<ImageEntry>)> = Vec::with_capacity(count);
    for (digest, mut entry) in entries {
        entry.cubin = Arc::clone(
            interned
                .get(&entry.record.cubin_digest)
                .expect("verified bundle cubin table covers every entry"),
        );
        if collect_records {
            records.push(entry.record.clone());
        }
        prepared.push((digest, Arc::new(entry)));
    }
    let mut guard = table().write().expect("image registry lock poisoned");
    for (digest, entry) in prepared {
        guard.insert(digest, entry);
    }
    (count, records)
}

/// Verifies EVERY unique CUBIN and launch record in `bundle` once before atomically installing all.
pub fn install_bundle(bundle: KernelBundle) -> Result<usize, FfiError> {
    bundle.verify()?;
    Ok(insert_verified_bundle(bundle, false).0)
}

/// Decodes and verifies raw bundle bytes once, atomically installs all entries, and returns
/// `(schema_version, records)` so callers need no second decode/verify pass to inspect metadata.
pub fn install_bundle_bytes_returning_records(
    bytes: &[u8],
) -> Result<(u32, Vec<LaunchRecord>), FfiError> {
    let bundle = KernelBundle::decode_and_verify(bytes)?;
    let version = bundle.schema_version();
    let (_, records) = insert_verified_bundle(bundle, true);
    Ok((version, records))
}

/// Decodes and verifies raw bundle bytes once, then atomically installs them (zero record clones).
pub fn install_bundle_bytes(bytes: &[u8]) -> Result<usize, FfiError> {
    let bundle = KernelBundle::decode_and_verify(bytes)?;
    Ok(insert_verified_bundle(bundle, false).0)
}

/// The CUBIN `cubin_digest` names, as `loc` holds it: a CUBIN this process already interned is
/// compared with the location's file rather than read again, and is refused if the file is missing
/// or differs.
fn load_cubin_for_record(
    cubin_digest: &[u8; 32],
    loc: &PersistentCacheLocation,
) -> Result<Arc<[u8]>, FfiError> {
    let fname = cubin_filename(cubin_digest);
    let interned = cubin_table()
        .read()
        .expect("cubin table lock poisoned")
        .get(cubin_digest)
        .cloned();
    if let Some(cubin) = interned {
        if holds_blob_in(loc, &fname, &cubin)? {
            return Ok(cubin);
        }
        return Err(FfiError::InvalidBundle(Cow::Owned(format!(
            "persistent CUBIN {} is missing or does not hold its digest's bytes",
            loc.entry_display(&fname).display()
        ))));
    }
    let rel = loc.entry_rel(&fname);
    let display = loc.entry_display(&fname);
    let raw = rime_fs::read_regular_under(&loc.root, &rel, None).map_err(|err| {
        FfiError::InvalidBundle(Cow::Owned(format!(
            "failed reading persistent CUBIN {}: {err}",
            display.display()
        )))
    })?;
    Ok(Arc::from(raw))
}

/// The verified image `digest` names, read from `loc`: its `.rimekb` and its `.rimecubin` both
/// come from the location, so a found image is one `loc` holds whole. It is interned, keeping an
/// image this process already holds.
fn load_verified_in(
    digest: &[u8; 32],
    loc: &PersistentCacheLocation,
) -> Result<Arc<ImageEntry>, FfiError> {
    let fname = cache_entry_filename(digest);
    let rel = loc.entry_rel(&fname);
    let display = loc.entry_display(&fname);
    #[cfg(test)]
    LAUNCH_RECORD_READS.fetch_add(1, Ordering::Relaxed);
    let bytes = match rime_fs::read_regular_under(&loc.root, &rel, None) {
        Ok(bytes) => bytes,
        Err(FsError::NotFound(_)) => return Err(FfiError::MissingImage(to_hex(digest))),
        Err(err) => {
            return Err(FfiError::InvalidBundle(Cow::Owned(format!(
                "failed reading persistent image cache {}: {err}",
                display.display()
            ))));
        }
    };
    let record = LaunchRecord::decode_and_verify_file(&bytes)?;
    if record.image_digest != *digest {
        return Err(FfiError::InvalidBundle(Cow::Owned(format!(
            "persistent launch record {} holds digest {}, expected {}",
            display.display(),
            to_hex(&record.image_digest),
            to_hex(digest)
        ))));
    }
    let cubin = load_cubin_for_record(&record.cubin_digest, loc)?;
    let mut entry = record.into_entry(cubin);
    entry.verify()?;
    entry.cubin = intern_cubin(entry.record.cubin_digest, entry.cubin);
    let mut guard = table().write().expect("image registry lock poisoned");
    Ok(Arc::clone(
        guard.entry(*digest).or_insert_with(|| Arc::new(entry)),
    ))
}

fn get_verified_in(
    digest: &[u8; 32],
    loc: Option<&PersistentCacheLocation>,
) -> Result<Arc<ImageEntry>, FfiError> {
    {
        let guard = table().read().expect("image registry lock poisoned");
        if let Some(found) = guard.get(digest) {
            return Ok(Arc::clone(found));
        }
    }
    match loc {
        Some(loc) => load_verified_in(digest, loc),
        None => Err(FfiError::MissingImage(to_hex(digest))),
    }
}

/// Looks up a previously verified kernel launch record by full 32-byte `image_digest`.
/// If absent from in-memory `ImageRegistry` and a persistent image cache dir is configured,
/// loads and verifies `<dir>/<digest>.rimekb` and `<dir>/<cubin_digest>.rimecubin` once.
pub fn get_verified(digest: &[u8; 32]) -> Result<Arc<ImageEntry>, FfiError> {
    let loc = persistent_location();
    get_verified_in(digest, loc.as_ref())
}

/// Builds a deduplicated `KernelBundle` (exact multiplicity == 1 per unique CUBIN and per unique
/// launch record) for the requested digests. Fails loudly if any digest is missing.
pub fn export_bundle(digests: &[[u8; 32]]) -> Result<KernelBundle, FfiError> {
    let mut bundle = KernelBundle::new();
    for digest in digests {
        if bundle.entries().contains_key(digest) {
            continue;
        }
        let entry = get_verified(digest)?;
        bundle.insert_already_verified((*entry).clone());
    }
    Ok(bundle)
}

/// Clears all installed in-memory images, deduplicated CUBINs, and schedule refs, and what the
/// active persistent cache was seen to back.
pub fn clear() {
    let mut guard = table().write().expect("image registry lock poisoned");
    guard.clear();
    drop(guard);
    let mut cguard = cubin_table().write().expect("cubin table lock poisoned");
    cguard.clear();
    drop(cguard);
    let mut sguard = schedule_ref_table()
        .write()
        .expect("schedule ref lock poisoned");
    sguard.clear();
    drop(sguard);
    if let Some(cache) = persistent_slot()
        .write()
        .expect("persistent cache dir lock poisoned")
        .as_mut()
    {
        cache.backed.clear();
    }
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
    use crate::bundle::tests::{minimal_elf_cubin_for_symbol, minimal_elf_cubin_with_funcs};
    #[cfg(not(miri))]
    use rime_facts::TargetSm;
    #[cfg(not(miri))]
    use std::sync::{Barrier, Mutex};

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
        let entry = ImageEntry::new(
            cubin,
            [0xaa; 32],
            TargetSm::Sm90a,
            "rime_test_entry".into(),
            0,
            false,
            0,
            32,
            0,
        );
        let res = install_entry(entry);
        activate(prev);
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
        let entry = ImageEntry::new(
            cubin,
            [0xbb; 32],
            TargetSm::Sm90a,
            "rime_switch_test".into(),
            0,
            false,
            0,
            32,
            0,
        );
        let cubin_digest = entry.record.cubin_digest;
        let sched = [0x55u8; 32];
        let digest = install_entry(entry).unwrap();
        install_schedule_ref(&sched, &digest).unwrap();
        assert!(dir_a.join("rime_images").join(cubin_filename(&cubin_digest)).is_file());
        assert!(dir_a.join("rime_images").join(cache_entry_filename(&digest)).is_file());
        assert!(dir_a.join("rime_images").join(schedule_ref_filename(&sched)).is_file());

        // Switch persistent cache dir A -> B in the same process while image+ref remain in memory.
        set_persistent_cache_location(Some(dir_b.clone()), Some(PathBuf::from("rime_images")));
        let hit = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(hit.record.image_digest, digest);
        assert!(dir_b.join("rime_images").join(cubin_filename(&cubin_digest)).is_file());
        assert!(dir_b.join("rime_images").join(cache_entry_filename(&digest)).is_file());
        assert!(dir_b.join("rime_images").join(schedule_ref_filename(&sched)).is_file());

        // Clear memory completely (simulating fresh consumer pointed ONLY at B) and verify hit.
        clear();
        let cold_b = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(cold_b.record.image_digest, digest);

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
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[cfg(not(miri))]
    #[test]
    fn torn_persistent_cache_entries_are_repaired_atomically() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rime_cache_torn_repair_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);

        clear();
        set_persistent_cache_location(Some(dir.clone()), Some(PathBuf::from("rime_images")));
        let cubin = minimal_elf_cubin_for_symbol("rime_repair_test");
        let entry = ImageEntry::new(
            cubin,
            [0xcc; 32],
            TargetSm::Sm90a,
            "rime_repair_test".into(),
            0,
            false,
            0,
            32,
            0,
        );
        let cubin_digest = entry.record.cubin_digest;
        let sched = [0x66u8; 32];
        let digest = install_entry(entry.clone()).unwrap();
        install_schedule_ref(&sched, &digest).unwrap();

        let cubin_path = dir.join("rime_images").join(cubin_filename(&cubin_digest));
        let kb_path = dir.join("rime_images").join(cache_entry_filename(&digest));
        let ref_path = dir.join("rime_images").join(schedule_ref_filename(&sched));
        std::fs::write(&cubin_path, b"").unwrap();
        std::fs::write(&kb_path, b"").unwrap();
        std::fs::write(&ref_path, b"").unwrap();

        // Cold readers still fail loudly on torn entries rather than silently ignoring them.
        clear();
        assert!(lookup_schedule_ref_verified(&sched).is_err());

        // Republishing atomically repairs all three torn regular files so a fresh cold reader succeeds.
        install_entry(entry.clone()).unwrap();
        install_schedule_ref(&sched, &digest).unwrap();
        clear();
        let recovered = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(recovered.record.image_digest, digest);
        assert_eq!(recovered.record.cubin_digest, cubin_digest);
        assert_eq!(recovered.record.target_sm, TargetSm::Sm90a);

        // Stale launch metadata in `<id>.rimekb` (mutated `target_sm` under the same filename)
        // is rejected loudly on cold read and repaired atomically on republish.
        let mut stale_entry = entry.clone();
        stale_entry.record.target_sm = TargetSm::Sm100a;
        std::fs::write(&kb_path, stale_entry.encode_record_file()).unwrap();
        clear();
        assert!(lookup_schedule_ref_verified(&sched).is_err());
        install_entry(entry.clone()).unwrap();
        clear();
        let cold_repaired_meta = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(cold_repaired_meta.record.target_sm, TargetSm::Sm90a);

        // Oversized corrupt `.rimecubin` and `.rimekb` are caught by streaming comparison (zero
        // full-file allocation) and repaired atomically on republish.
        std::fs::write(&cubin_path, vec![0xABu8; entry.cubin.len() + 8192]).unwrap();
        std::fs::write(&kb_path, vec![0xCDu8; entry.encode_record_file().len() + 4096]).unwrap();
        clear();
        assert!(lookup_schedule_ref_verified(&sched).is_err());
        install_entry(entry).unwrap();
        clear();
        let cold_repaired_size = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(cold_repaired_size.record.image_digest, digest);
        assert_eq!(cold_repaired_size.record.target_sm, TargetSm::Sm90a);

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(miri))]
    #[test]
    fn shared_cubin_multiple_launch_records_and_recipes_survive_cold_reopen() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rime_cache_shared_cubin_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);

        clear();
        set_persistent_cache_location(Some(dir.clone()), Some(PathBuf::from("rime_images")));
        let cubin = minimal_elf_cubin_with_funcs(&[("rime_kern_a", true), ("rime_kern_b", true)]);
        let e_a1 = ImageEntry::new(
            cubin.clone(),
            [0x11; 32],
            TargetSm::Sm90a,
            "rime_kern_a".into(),
            1024,
            false,
            0,
            32,
            0,
        );
        let e_b = ImageEntry::new(
            cubin.clone(),
            [0x22; 32],
            TargetSm::Sm90a,
            "rime_kern_b".into(),
            2048,
            false,
            0,
            40,
            0,
        );
        let e_a2 = ImageEntry::new(
            cubin,
            [0x33; 32],
            TargetSm::Sm90a,
            "rime_kern_a".into(),
            1024,
            false,
            0,
            32,
            0,
        );
        assert_eq!(e_a1.record.cubin_digest, e_b.record.cubin_digest);
        assert_eq!(e_a1.record.cubin_digest, e_a2.record.cubin_digest);
        assert_ne!(e_a1.record.image_digest, e_b.record.image_digest);
        assert_ne!(e_a1.record.image_digest, e_a2.record.image_digest);
        assert_ne!(e_b.record.image_digest, e_a2.record.image_digest);

        let sched_a1 = [0xa1u8; 32];
        let sched_b = [0xb1u8; 32];
        let sched_a2 = [0xa2u8; 32];
        let id_a1 = install_entry(e_a1.clone()).unwrap();
        let id_b = install_entry(e_b.clone()).unwrap();
        let id_a2 = install_entry(e_a2.clone()).unwrap();
        install_schedule_ref(&sched_a1, &id_a1).unwrap();
        install_schedule_ref(&sched_b, &id_b).unwrap();
        install_schedule_ref(&sched_a2, &id_a2).unwrap();

        // In-memory and on-disk CUBIN deduplication: 1 `.rimecubin`, 3 `.rimekb`, 3 `.rimeref`.
        assert_eq!(cubin_table().read().unwrap().len(), 1);
        let names: Vec<String> = std::fs::read_dir(dir.join("rime_images"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.iter().filter(|n| n.ends_with(".rimecubin")).count(), 1);
        assert_eq!(names.iter().filter(|n| n.ends_with(".rimekb")).count(), 3);
        assert_eq!(names.iter().filter(|n| n.ends_with(".rimeref")).count(), 3);

        // Exported KernelBundle also deduplicates the CUBIN once across all 3 launch records.
        let bundle = export_bundle(&[id_a1, id_b, id_a2]).unwrap();
        assert_eq!(bundle.cubins().len(), 1);
        assert_eq!(bundle.entries().len(), 3);
        let wire = bundle.encode();
        let roundtrip = KernelBundle::decode_and_verify(&wire).unwrap();
        assert_eq!(roundtrip.cubins().len(), 1);
        assert_eq!(roundtrip.entries().len(), 3);

        // `KernelBundle::default()` installs directly and round-trips through wire bytes cleanly.
        let mut default_bundle = KernelBundle::default();
        default_bundle.insert_verified(e_a1.clone()).unwrap();
        clear();
        assert_eq!(install_bundle(default_bundle.clone()).unwrap(), 1);
        assert!(get_verified(&id_a1).is_ok());
        clear();
        assert_eq!(install_bundle_bytes(&default_bundle.encode()).unwrap(), 1);
        assert!(get_verified(&id_a1).is_ok());

        // Direct `install_bundle` and serialized `install_bundle_bytes` restore identically,
        // and an invalid orphan-CUBIN wire bundle is rejected atomically without interning it.
        clear();
        assert_eq!(install_bundle(bundle.clone()).unwrap(), 3);
        let direct_a1 = get_verified(&id_a1).unwrap();
        let direct_b = get_verified(&id_b).unwrap();
        assert!(Arc::ptr_eq(&direct_a1.cubin, &direct_b.cubin));
        clear();
        assert_eq!(install_bundle_bytes(&wire).unwrap(), 3);
        let wire_a1 = get_verified(&id_a1).unwrap();
        let wire_b = get_verified(&id_b).unwrap();
        assert_eq!(direct_a1.record, wire_a1.record);
        assert_eq!(direct_b.record, wire_b.record);
        assert!(Arc::ptr_eq(&wire_a1.cubin, &wire_b.cubin));

        // Production-encoded frames: a one-kernel CUBIN carrying `rime_kern_a` and a record for
        // it that differs from `e_a1` only in the CUBIN it names. With `e_a1`'s record in its
        // place, the bundle names a CUBIN it lacks and is refused whole; as encoded, it installs.
        let carried = ImageEntry::new(
            minimal_elf_cubin_for_symbol("rime_kern_a"),
            [0x11; 32],
            TargetSm::Sm90a,
            "rime_kern_a".into(),
            1024,
            false,
            0,
            32,
            0,
        );
        assert_ne!(carried.record.cubin_digest, e_a1.record.cubin_digest);
        let mut carried_bundle = KernelBundle::new();
        carried_bundle.insert_verified(carried.clone()).unwrap();
        let valid_wire = carried_bundle.encode();
        let mut carried_frame = Vec::new();
        carried.record.encode_frame_into(&mut carried_frame);
        let cubins_end = valid_wire.len() - carried_frame.len();
        assert_eq!(valid_wire[cubins_end..], carried_frame[..]);
        let mut orphan_wire = valid_wire[..cubins_end].to_vec();
        e_a1.record.encode_frame_into(&mut orphan_wire);
        clear();
        assert!(matches!(
            install_bundle_bytes(&orphan_wire),
            Err(FfiError::InvalidBundle(_))
        ));
        assert!(cubin_table().read().unwrap().is_empty());
        assert!(table().read().unwrap().is_empty());
        assert_eq!(install_bundle_bytes(&valid_wire).unwrap(), 1);

        // Cold reopen resolves each schedule to its exact symbol + recipe while sharing ONE Arc<[u8]>.
        clear();
        let cold_a1 = lookup_schedule_ref_verified(&sched_a1).unwrap().unwrap();
        let cold_b = lookup_schedule_ref_verified(&sched_b).unwrap().unwrap();
        let cold_a2 = lookup_schedule_ref_verified(&sched_a2).unwrap().unwrap();
        assert_eq!(cold_a1.record.entry_symbol, "rime_kern_a");
        assert_eq!(cold_a1.record.recipe_key, [0x11; 32]);
        assert_eq!(cold_b.record.entry_symbol, "rime_kern_b");
        assert_eq!(cold_b.record.recipe_key, [0x22; 32]);
        assert_eq!(cold_a2.record.entry_symbol, "rime_kern_a");
        assert_eq!(cold_a2.record.recipe_key, [0x33; 32]);
        assert!(Arc::ptr_eq(&cold_a1.cubin, &cold_b.cubin));
        assert!(Arc::ptr_eq(&cold_a1.cubin, &cold_a2.cubin));

        // Corrupting `id_a1.rimekb` with stale metadata leaves `sched_b` & `sched_a2` intact,
        // fails `sched_a1` loudly on cold read, and repairs cleanly on republish.
        let mut stale_a1 = e_a1.clone();
        stale_a1.record.target_sm = TargetSm::Sm100a;
        std::fs::write(
            dir.join("rime_images").join(cache_entry_filename(&id_a1)),
            stale_a1.encode_record_file(),
        )
        .unwrap();
        clear();
        assert!(lookup_schedule_ref_verified(&sched_a1).is_err());
        assert_eq!(
            lookup_schedule_ref_verified(&sched_b).unwrap().unwrap().record.entry_symbol,
            "rime_kern_b"
        );
        assert_eq!(
            lookup_schedule_ref_verified(&sched_a2).unwrap().unwrap().record.recipe_key,
            [0x33; 32]
        );
        install_entry(e_a1).unwrap();
        clear();
        let repaired_a1 = lookup_schedule_ref_verified(&sched_a1).unwrap().unwrap();
        assert_eq!(repaired_a1.record.entry_symbol, "rime_kern_a");
        assert_eq!(repaired_a1.record.target_sm, TargetSm::Sm90a);

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(miri))]
    #[test]
    fn concurrent_first_publication_syncs_parent_on_observer_path() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rime_cache_two_writer_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);

        clear();
        set_persistent_cache_location(Some(dir.clone()), Some(PathBuf::from("rime_images")));
        let cubin = minimal_elf_cubin_with_funcs(&[("rime_w_a", true), ("rime_w_b", true)]);
        let e_a = ImageEntry::new(
            cubin.clone(),
            [0x71; 32],
            TargetSm::Sm90a,
            "rime_w_a".into(),
            0,
            false,
            0,
            32,
            0,
        );
        let e_b = ImageEntry::new(
            cubin,
            [0x72; 32],
            TargetSm::Sm90a,
            "rime_w_b".into(),
            0,
            false,
            0,
            32,
            0,
        );
        let sched_a = [0x81u8; 32];
        let sched_b = [0x82u8; 32];
        let barrier = Arc::new(Barrier::new(2));

        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            b1.wait();
            let id = install_entry(e_a).unwrap();
            install_schedule_ref(&sched_a, &id).unwrap();
            id
        });
        let b2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            b2.wait();
            let id = install_entry(e_b).unwrap();
            install_schedule_ref(&sched_b, &id).unwrap();
            id
        });
        let id_a = t1.join().unwrap();
        let id_b = t2.join().unwrap();

        // Also exercise concurrent matching-ref publication for the SAME schedule key so both
        // writers complete the durable `fsync(file) + fsync(dir)` handoff on matching `.rimeref`.
        let ref_barrier = Arc::new(Barrier::new(2));
        let rb1 = Arc::clone(&ref_barrier);
        let r1 = std::thread::spawn(move || {
            rb1.wait();
            install_schedule_ref(&sched_a, &id_a).unwrap();
        });
        let rb2 = Arc::clone(&ref_barrier);
        let r2 = std::thread::spawn(move || {
            rb2.wait();
            install_schedule_ref(&sched_a, &id_a).unwrap();
        });
        r1.join().unwrap();
        r2.join().unwrap();

        clear();
        let cold_a = lookup_schedule_ref_verified(&sched_a).unwrap().unwrap();
        let cold_b = lookup_schedule_ref_verified(&sched_b).unwrap().unwrap();
        assert_eq!(cold_a.record.image_digest, id_a);
        assert_eq!(cold_a.record.entry_symbol, "rime_w_a");
        assert_eq!(cold_b.record.image_digest, id_b);
        assert_eq!(cold_b.record.entry_symbol, "rime_w_b");

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir);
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
        let make_entry = || {
            ImageEntry::new(
                cubin.clone(),
                [0xcc; 32],
                TargetSm::Sm90a,
                "rime_symlink_test".into(),
                0,
                false,
                0,
                32,
                0,
            )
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
        activate(prev);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(miri))]
    #[test]
    fn cold_and_warm_lookup_on_readonly_cache_performs_no_writes_and_switches_root_durably() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir_a = std::env::temp_dir().join(format!("rime_cache_ro_a_{pid}"));
        let dir_b = std::env::temp_dir().join(format!("rime_cache_ro_b_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);

        clear();
        set_persistent_cache_location(Some(dir_a.clone()), Some(PathBuf::from("rime_images")));
        let cubin = minimal_elf_cubin_for_symbol("rime_ro_kern");
        let entry = ImageEntry::new(
            cubin,
            [0x55; 32],
            TargetSm::Sm90a,
            "rime_ro_kern".into(),
            0,
            false,
            0,
            32,
            0,
        );
        let id = install_entry(entry).unwrap();
        let sched = [0x99u8; 32];
        install_schedule_ref(&sched, &id).unwrap();

        // Simulate a fresh read-only consumer opening an unchanged cache directory.
        clear();
        #[cfg(unix)]
        let sub_a = dir_a.join("rime_images");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for ent in std::fs::read_dir(&sub_a).unwrap() {
                let p = ent.unwrap().path();
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o444)).unwrap();
            }
            std::fs::set_permissions(&sub_a, std::fs::Permissions::from_mode(0o555)).unwrap();
            std::fs::set_permissions(&dir_a, std::fs::Permissions::from_mode(0o555)).unwrap();
        }

        let before = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        let first = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(first.record.image_digest, id);
        let second = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(second.record.image_digest, id);
        assert_eq!(
            PERSIST_BLOB_CALLS.load(Ordering::Relaxed),
            before,
            "cold and subsequent warm lookups on unchanged cache must perform zero publish/sync calls"
        );

        // Switching to a new writable cache root `dir_b` still writes through durably once,
        // and subsequent warm lookups on `dir_b` perform zero additional publish/sync calls.
        set_persistent_cache_location(Some(dir_b.clone()), Some(PathBuf::from("rime_images")));
        let switched = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(switched.record.image_digest, id);
        let after_switch = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        assert_eq!(
            after_switch,
            before + 3,
            "switching cache root must durably write through .rimecubin, .rimekb, and .rimeref"
        );
        let warm_b = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(warm_b.record.image_digest, id);
        assert_eq!(
            PERSIST_BLOB_CALLS.load(Ordering::Relaxed),
            after_switch,
            "warm lookup after root switch must perform zero additional publish/sync calls"
        );

        clear();
        let cold_b = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
        assert_eq!(cold_b.record.image_digest, id);
        assert_eq!(cold_b.record.entry_symbol, "rime_ro_kern");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&dir_a, std::fs::Permissions::from_mode(0o755));
            let _ = std::fs::set_permissions(&sub_a, std::fs::Permissions::from_mode(0o755));
            if let Ok(rd) = std::fs::read_dir(&sub_a) {
                for ent in rd.flatten() {
                    let _ = std::fs::set_permissions(
                        ent.path(),
                        std::fs::Permissions::from_mode(0o644),
                    );
                }
            }
        }
        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[cfg(not(miri))]
    fn image_of(cubin: &[u8], recipe: u8, symbol: &str) -> ImageEntry {
        ImageEntry::new(
            cubin.to_vec(),
            [recipe; 32],
            TargetSm::Sm90a,
            symbol.into(),
            0,
            false,
            0,
            32,
            0,
        )
    }

    /// The image `sched` resolves to now.
    #[cfg(not(miri))]
    fn resolved(sched: &[u8; 32]) -> [u8; 32] {
        lookup_schedule_ref_verified(sched)
            .unwrap()
            .unwrap()
            .record
            .image_digest
    }

    #[cfg(not(miri))]
    #[test]
    fn switching_back_to_a_root_writes_the_process_answer_through() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir_a = std::env::temp_dir().join(format!("rime_cache_aba_a_{pid}"));
        let dir_b = std::env::temp_dir().join(format!("rime_cache_aba_b_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
        let images = || Some(PathBuf::from("rime_images"));
        let cubin = minimal_elf_cubin_for_symbol("rime_aba_kern");
        let sched = [0x5au8; 32];

        // In A, K names D1 and then D2; in B, K names D1.
        clear();
        set_persistent_cache_location(Some(dir_a.clone()), images());
        let d1 = install_entry(image_of(&cubin, 0x01, "rime_aba_kern")).unwrap();
        let d2 = install_entry(image_of(&cubin, 0x02, "rime_aba_kern")).unwrap();
        install_schedule_ref(&sched, &d1).unwrap();
        install_schedule_ref(&sched, &d2).unwrap();
        set_persistent_cache_location(Some(dir_b.clone()), images());
        install_schedule_ref(&sched, &d1).unwrap();

        // Back in A, the process answers D1, so A must name D1 too: a fresh reader of A agrees.
        set_persistent_cache_location(Some(dir_a.clone()), images());
        assert_eq!(resolved(&sched), d1);
        clear();
        assert_eq!(resolved(&sched), d1);

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[cfg(not(miri))]
    #[test]
    fn a_root_already_holding_the_ref_is_checked_without_writing() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir_a = std::env::temp_dir().join(format!("rime_cache_held_a_{pid}"));
        let dir_b = std::env::temp_dir().join(format!("rime_cache_held_b_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
        let images = || Some(PathBuf::from("rime_images"));
        let cubin = minimal_elf_cubin_for_symbol("rime_held_kern");
        let sched = [0x5bu8; 32];

        // B is published by an earlier run; this run maps K -> D in memory while A is active.
        clear();
        set_persistent_cache_location(Some(dir_b.clone()), images());
        let id = install_entry(image_of(&cubin, 0x03, "rime_held_kern")).unwrap();
        install_schedule_ref(&sched, &id).unwrap();
        clear();
        set_persistent_cache_location(Some(dir_a.clone()), images());
        let id = install_entry(image_of(&cubin, 0x03, "rime_held_kern")).unwrap();
        install_schedule_ref(&sched, &id).unwrap();

        // B already holds K -> D whole: its first lookup reads, and no lookup writes.
        set_persistent_cache_location(Some(dir_b.clone()), images());
        let before = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        for _ in 0..2 {
            assert_eq!(resolved(&sched), id);
        }
        assert_eq!(PERSIST_BLOB_CALLS.load(Ordering::Relaxed), before);

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[cfg(not(miri))]
    #[test]
    fn a_disk_ref_resolves_only_with_its_record_and_cubin_in_the_root() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rime_cache_mixed_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("rime_images");
        let cubin = minimal_elf_cubin_for_symbol("rime_mixed_kern");
        let entry = image_of(&cubin, 0x0d, "rime_mixed_kern");
        let sched = [0x6du8; 32];

        clear();
        set_persistent_cache_location(Some(dir.clone()), Some(PathBuf::from("rime_images")));
        let id = install_entry(entry.clone()).unwrap();
        install_schedule_ref(&sched, &id).unwrap();
        let bundle = export_bundle(&[id]).unwrap();
        let record = sub.join(cache_entry_filename(&id));
        let binary = sub.join(cubin_filename(&entry.record.cubin_digest));

        // The image is in memory from a restored bundle, but the root lacks one of its files:
        // the root's ref dangles, so the lookup fails, and keeps failing, until republished.
        for missing in [&record, &binary] {
            std::fs::remove_file(missing).unwrap();
            clear();
            install_bundle(bundle.clone()).unwrap();
            for _ in 0..2 {
                assert!(lookup_schedule_ref_verified(&sched).is_err());
            }
            install_schedule_ref(&sched, &id).unwrap();
            clear();
            let repaired = lookup_schedule_ref_verified(&sched).unwrap().unwrap();
            assert_eq!(repaired.record.image_digest, id);
        }

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(miri))]
    #[test]
    fn racing_publishers_of_one_key_leave_warm_and_cold_agreeing() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rime_cache_race_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);
        let cubin = minimal_elf_cubin_for_symbol("rime_race_kern");
        let sched = [0x7au8; 32];

        clear();
        set_persistent_cache_location(Some(dir.clone()), Some(PathBuf::from("rime_images")));
        let d1 = install_entry(image_of(&cubin, 0x11, "rime_race_kern")).unwrap();
        let d2 = install_entry(image_of(&cubin, 0x12, "rime_race_kern")).unwrap();
        install_schedule_ref(&sched, &d1).unwrap();

        // Each round, publishers of K -> D1 and K -> D2 and a resolver of K, unmapped, start
        // together; once all return, the process's answer is what a fresh reader resolves.
        for _ in 0..32 {
            clear();
            let start = Arc::new(Barrier::new(3));
            let threads: Vec<_> = [Some(d1), Some(d2), None]
                .into_iter()
                .map(|target| {
                    let start = Arc::clone(&start);
                    std::thread::spawn(move || {
                        start.wait();
                        match target {
                            Some(digest) => install_schedule_ref(&sched, &digest).unwrap(),
                            None => {
                                assert!(lookup_schedule_ref_verified(&sched).unwrap().is_some())
                            }
                        }
                    })
                })
                .collect();
            for thread in threads {
                thread.join().unwrap();
            }
            let warm = resolved(&sched);
            clear();
            assert_eq!(warm, resolved(&sched));
        }

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(unix, not(miri)))]
    #[test]
    fn a_held_image_is_compared_with_a_grown_root_record_by_length() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rime_cache_grown_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);
        let cubin = minimal_elf_cubin_for_symbol("rime_grown_kern");
        let sched = [0x6eu8; 32];

        clear();
        set_persistent_cache_location(Some(dir.clone()), Some(PathBuf::from("rime_images")));
        let id = install_entry(image_of(&cubin, 0x0e, "rime_grown_kern")).unwrap();
        install_schedule_ref(&sched, &id).unwrap();
        let bundle = export_bundle(&[id]).unwrap();

        // The root's record grows one byte past its length. With the image restored in memory,
        // the lookup refuses the root's record on its length alone, reading no record.
        let record = dir.join("rime_images").join(cache_entry_filename(&id));
        let grown = std::fs::metadata(&record).unwrap().len() + 1;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&record)
            .unwrap()
            .set_len(grown)
            .unwrap();
        clear();
        install_bundle(bundle).unwrap();
        let reads = LAUNCH_RECORD_READS.load(Ordering::Relaxed);
        assert!(lookup_schedule_ref_verified(&sched).is_err());
        assert_eq!(LAUNCH_RECORD_READS.load(Ordering::Relaxed), reads);
        install_schedule_ref(&sched, &id).unwrap();
        clear();
        assert_eq!(resolved(&sched), id);

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(miri))]
    #[test]
    fn a_publisher_paused_across_root_switches_leaves_warm_and_cold_agreeing() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir_a = std::env::temp_dir().join(format!("rime_cache_paused_a_{pid}"));
        let dir_b = std::env::temp_dir().join(format!("rime_cache_paused_b_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
        let images = || Some(PathBuf::from("rime_images"));
        let cubin = minimal_elf_cubin_for_symbol("rime_paused_kern");
        let sched = [0x7bu8; 32];

        // A holds and the process maps K -> D2.
        clear();
        set_persistent_cache_location(Some(dir_a.clone()), images());
        let d1 = install_entry(image_of(&cubin, 0x21, "rime_paused_kern")).unwrap();
        let d2 = install_entry(image_of(&cubin, 0x22, "rime_paused_kern")).unwrap();
        install_schedule_ref(&sched, &d2).unwrap();

        // P snapshots A to publish D1 and pauses before its commit. Meanwhile: switch to B, where
        // Q snapshots B to publish D2 and pauses too; switch back to A, where a lookup counts
        // K -> D2. Then P commits D1 into A, and Q commits D2 into B.
        let (captured_tx, captured_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let (q_tx, q_rx) = std::sync::mpsc::channel();
        let (b, a) = (dir_b.clone(), dir_a.clone());
        BEFORE_REF_COMMIT.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                set_persistent_cache_location(Some(b), images());
                let q = std::thread::spawn(move || {
                    BEFORE_REF_COMMIT.with(|hook| {
                        *hook.borrow_mut() = Some(Box::new(move || {
                            captured_tx.send(()).unwrap();
                            go_rx.recv().unwrap();
                        }))
                    });
                    install_schedule_ref(&sched, &d2).unwrap();
                });
                captured_rx.recv().unwrap();
                set_persistent_cache_location(Some(a), images());
                assert_eq!(resolved(&sched), d2);
                q_tx.send(q).unwrap();
            }))
        });
        install_schedule_ref(&sched, &d1).unwrap();
        go_tx.send(()).unwrap();
        q_rx.recv().unwrap().join().unwrap();

        let warm = resolved(&sched);
        clear();
        assert_eq!(warm, resolved(&sched));

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[cfg(not(miri))]
    #[test]
    fn a_publication_failing_after_its_ref_is_visible_leaves_warm_and_cold_agreeing() {
        let _guard = TEST_CACHE_LOCK.lock().unwrap();
        let prev = persistent_location();
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("rime_cache_failed_sync_{pid}"));
        let _ = std::fs::remove_dir_all(&dir);
        let cubin = minimal_elf_cubin_for_symbol("rime_failed_kern");
        let sched = [0x7cu8; 32];

        clear();
        set_persistent_cache_location(Some(dir.clone()), Some(PathBuf::from("rime_images")));
        let d1 = install_entry(image_of(&cubin, 0x31, "rime_failed_kern")).unwrap();
        let d2 = install_entry(image_of(&cubin, 0x32, "rime_failed_kern")).unwrap();
        install_schedule_ref(&sched, &d1).unwrap();

        let loc = persistent_location().expect("active persistent location");

        // 1a. Pre-rename failure with disk unchanged: next lookup resolves D1 read-only.
        FAIL_BEFORE_REF_WRITE.with(|fail| fail.set(true));
        assert!(install_schedule_ref(&sched, &d2).is_err());
        assert_eq!(
            read_schedule_ref_in(&loc, &sched).unwrap(),
            Some(d1),
            "cold view before warm lookup must still see D1 after pre-rename failure"
        );
        let writes_before = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        assert_eq!(resolved(&sched), d1);
        assert_eq!(PERSIST_BLOB_CALLS.load(Ordering::Relaxed), writes_before);

        // 1b. Pre-rename failure followed by external D3 publication *between* the failed
        //     install's return and A's first lookup: A must resolve D3 read-only with zero
        //     persistence calls and leave D3 intact on disk.
        let d3_entry = image_of(&cubin, 0x33, "rime_failed_kern");
        let d3 = d3_entry.record.image_digest;
        FAIL_BEFORE_REF_WRITE.with(|fail| fail.set(true));
        assert!(install_schedule_ref(&sched, &d2).is_err());
        persist_entry_in(&d3_entry, &loc).unwrap();
        persist_schedule_ref_in(&sched, &d3, &loc).unwrap();
        let writes_before_1b = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        assert_eq!(
            resolved(&sched),
            d3,
            "lookup after pre-rename failure must resolve external D3 published before lookup"
        );
        assert_eq!(
            PERSIST_BLOB_CALLS.load(Ordering::Relaxed),
            writes_before_1b,
            "lookup after pre-rename failure must perform zero persistence calls"
        );
        assert_eq!(
            read_schedule_ref_in(&loc, &sched).unwrap(),
            Some(d3),
            "disk ref must remain D3 after lookup"
        );

        // 2. Post-rename failure (e.g. failed dir sync after renaming D2 over D1): check cold
        //    view FIRST (D2 is visible on disk), then verify warm lookup reconciles to D2 without
        //    overwriting D2 back to D1, and a fresh cold lookup still sees D2.
        install_schedule_ref(&sched, &d1).unwrap();
        FAIL_AFTER_REF_WRITE.with(|fail| fail.set(true));
        assert!(install_schedule_ref(&sched, &d2).is_err());
        assert_eq!(
            read_schedule_ref_in(&loc, &sched).unwrap(),
            Some(d2),
            "cold view before warm lookup must see D2 once the rename succeeded"
        );
        let writes_before_warm = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        let warm = resolved(&sched);
        assert_eq!(warm, d2, "warm lookup must reconcile to visible D2");
        assert_eq!(
            PERSIST_BLOB_CALLS.load(Ordering::Relaxed),
            writes_before_warm,
            "warm lookup must not overwrite visible D2 back to D1"
        );
        clear();
        assert_eq!(resolved(&sched), d2);

        // 3. Cross-process third-digest race during post-rename failure: warm holds D1, attempts
        //    D2 which fails after rename while another publisher commits D3. Warm lookup must load
        //    verified D3 without overwriting D3 back to D1.
        install_schedule_ref(&sched, &d1).unwrap();
        let loc_for_ext = loc.clone();
        let d3_for_ext = d3_entry.clone();
        AFTER_FAILED_REF_WRITE.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                persist_entry_in(&d3_for_ext, &loc_for_ext).unwrap();
                persist_schedule_ref_in(&sched, &d3, &loc_for_ext).unwrap();
            }));
        });
        FAIL_AFTER_REF_WRITE.with(|fail| fail.set(true));
        assert!(install_schedule_ref(&sched, &d2).is_err());
        assert_eq!(
            read_schedule_ref_in(&loc, &sched).unwrap(),
            Some(d3),
            "cold view before warm lookup must see external publisher's D3"
        );
        let writes_before_d3 = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        assert_eq!(
            resolved(&sched),
            d3,
            "warm lookup must resolve external publisher's D3 instead of keeping stale D1"
        );
        assert_eq!(
            PERSIST_BLOB_CALLS.load(Ordering::Relaxed),
            writes_before_d3,
            "warm lookup must not overwrite external publisher's D3 back to D1"
        );
        clear();
        assert_eq!(resolved(&sched), d3);

        // 4. Write-through lookup failure gets identical centralized recovery: switch to a second
        //    root where lookup write-through fails before rename, external publisher commits D3
        //    there, and the next lookup resolves D3 read-only with zero persistence calls.
        let dir_b = std::env::temp_dir().join(format!("rime_cache_failed_wt_{pid}"));
        let _ = std::fs::remove_dir_all(&dir_b);
        install_schedule_ref(&sched, &d1).unwrap();
        set_persistent_cache_location(Some(dir_b.clone()), Some(PathBuf::from("rime_images")));
        let loc_b = persistent_location().expect("active persistent location B");
        FAIL_BEFORE_REF_WRITE.with(|fail| fail.set(true));
        assert!(lookup_schedule_ref_verified(&sched).is_err());
        persist_entry_in(&d3_entry, &loc_b).unwrap();
        persist_schedule_ref_in(&sched, &d3, &loc_b).unwrap();
        let writes_before_wt = PERSIST_BLOB_CALLS.load(Ordering::Relaxed);
        assert_eq!(resolved(&sched), d3);
        assert_eq!(PERSIST_BLOB_CALLS.load(Ordering::Relaxed), writes_before_wt);
        assert_eq!(read_schedule_ref_in(&loc_b, &sched).unwrap(), Some(d3));

        clear();
        activate(prev);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir_b);
    }
}
