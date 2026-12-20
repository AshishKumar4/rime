//! Root-anchored, handle-relative no-follow, size-bounded filesystem I/O, atomic temp-file
//! publication, and exclusively-created private temporary directories.
//!
//! Single audited OS boundary shared by `rime-algebra::store` (`RIMEDER1` derivation records and
//! `RIMEMLP1`/JSON verdicts), `rime-ffi::registry` (`.rimecubin`/`.rimekb`/`.rimeref` persistent
//! image cache), and `rime-ptx` (`ptxas`/`nvdisasm` scratch directories) so every store pins its
//! configured root first, walks managed subdirectories handle-relative without following
//! symlinks/reparse points, preserves existing file permissions/DACLs on overwrite, and publishes
//! atomically while compiler crates remain `#![forbid(unsafe_code)]`.

#[cfg(not(any(unix, windows)))]
compile_error!(
    "rime-fs requires Unix (openat/fstatat/renameat) or Windows (NtCreateFile/NtSetInformationFile) handle-relative filesystem primitives"
);

#[cfg(any(windows, test))]
mod dacl;
mod fs_abi;
#[cfg(unix)]
mod unix;

const _: () = {
    assert!(fs_abi::sd_revision() == fs_abi::SECURITY_DESCRIPTOR_REVISION);
    assert!(fs_abi::se_dacl_present() == fs_abi::SE_DACL_PRESENT);
    assert!(fs_abi::se_dacl_auto_inherit_req() == fs_abi::SE_DACL_AUTO_INHERIT_REQ);
    assert!(fs_abi::se_dacl_auto_inherited() == fs_abi::SE_DACL_AUTO_INHERITED);
    assert!(fs_abi::se_dacl_protected() == fs_abi::SE_DACL_PROTECTED);
    assert!(fs_abi::se_dacl_policy_control_mask() == fs_abi::SE_DACL_POLICY_CONTROL_MASK);
    assert!(fs_abi::se_self_relative() == fs_abi::SE_SELF_RELATIVE);
    assert!(fs_abi::ace_flag_inherited_ace() == fs_abi::ACE_FLAG_INHERITED_ACE);
    assert!(fs_abi::max_read_initial_cap() == fs_abi::MAX_READ_INITIAL_CAP);
};
#[cfg(windows)]
mod windows;
#[cfg(test)]
mod tests;

#[cfg(unix)]
pub(crate) use unix as platform;
#[cfg(windows)]
pub(crate) use windows as platform;

use std::collections::hash_map::RandomState;
use std::ffi::OsStr;
use std::hash::BuildHasher;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

pub(crate) static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum FsError {
    #[error("entry {0} not found")]
    NotFound(String),
    #[error("entry refused: {0}")]
    Refused(String),
    #[error("filesystem I/O error: {0}")]
    Io(String),
}

fn has_trailing_separator(path: &Path) -> bool {
    let raw = path.as_os_str().as_encoded_bytes();
    #[cfg(windows)]
    {
        matches!(raw.last(), Some(b'/' | b'\\'))
    }
    #[cfg(not(windows))]
    {
        matches!(raw.last(), Some(b'/'))
    }
}

/// Lexically normalizes a configured store root path without touching the filesystem or resolving
/// symlinks: strips redundant trailing separators AND trailing/redundant `.` (`CurDir`) components
/// so opening the root with `O_NOFOLLOW` / `FILE_FLAG_OPEN_REPARSE_POINT` inspects the root link
/// itself (e.g. `linked_root/.` -> `linked_root`) rather than traversing through `.`.
pub(crate) fn normalize_root_anchor(root: &Path) -> PathBuf {
    if root.as_os_str().is_empty() {
        return PathBuf::from(".");
    }
    let mut out = PathBuf::new();
    for comp in root.components() {
        match comp {
            Component::CurDir => {
                if out.as_os_str().is_empty() {
                    out.push(Component::CurDir);
                }
            }
            other => out.push(other),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// Splits a relative entry path beneath a store root into `(managed_subdirs, file_name)`, rejecting
/// absolute paths, prefixes, `.` / `..` traversal, empty paths, and trailing directory separators.
pub(crate) fn split_relative_entry_path(rel: &Path) -> Result<(Vec<&OsStr>, &OsStr), FsError> {
    if rel.as_os_str().is_empty() {
        return Err(FsError::Refused("relative entry path is empty".into()));
    }
    if has_trailing_separator(rel) {
        return Err(FsError::Refused(
            "entry path ends with a directory separator".into(),
        ));
    }
    let mut parts: Vec<&OsStr> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) if !seg.is_empty() => parts.push(seg),
            _ => {
                return Err(FsError::Refused(
                    "relative entry path contains non-normal component".into(),
                ));
            }
        }
    }
    let Some(file_name) = parts.pop() else {
        return Err(FsError::Refused("entry path has no normal file name".into()));
    };
    Ok((parts, file_name))
}

fn split_direct_entry_path(path: &Path) -> Result<(&Path, &OsStr), FsError> {
    if has_trailing_separator(path) {
        return Err(FsError::Refused(
            "entry path ends with a directory separator".into(),
        ));
    }
    let Some(Component::Normal(file_name)) = path.components().next_back() else {
        return Err(FsError::Refused("entry path has no normal file name".into()));
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    Ok((parent, file_name))
}

/// Generates a CSPRNG-mixed unique ASCII token incorporating OS entropy (`RandomState`), process
/// ID, monotonic counter, and retry attempt so concurrent writers across containers/hosts sharing
/// storage and PIDs never collide.
fn unique_token(pid: u32, attempt: u64) -> String {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let hi = RandomState::new().hash_one((pid, seq, attempt, 0u8));
    let lo = RandomState::new().hash_one((pid, seq, attempt, 1u8));
    format!("{pid}.{seq}.{hi:016x}{lo:016x}")
}

fn unique_tmp_name(pid: u32, attempt: u64) -> String {
    format!(".rime.{}.tmp", unique_token(pid, attempt))
}

/// Exclusively-created private temporary directory owned by one RAII guard.
///
/// Atomically acquires a fresh directory via `create_dir` (never `create_dir_all` on the leaf,
/// never reusing an existing directory) with `0o700` permissions on Unix and removes ONLY the
/// directory it created on `Drop`.
#[derive(Debug)]
pub struct PrivateTempDir {
    path: PathBuf,
}

impl PrivateTempDir {
    /// Atomically creates a new private temporary directory inside `scratch_root`.
    pub fn new_in(scratch_root: &Path, prefix: &str) -> Result<Self, FsError> {
        if !fs_abi::validate_temp_dir_prefix(prefix.as_bytes()) {
            return Err(FsError::Refused(
                "temporary directory prefix must be non-empty ASCII [A-Za-z0-9_-]".into(),
            ));
        }
        std::fs::create_dir_all(scratch_root).map_err(|err| FsError::Io(err.to_string()))?;
        let pid = std::process::id();
        for attempt in 0..64u64 {
            let candidate = scratch_root.join(format!("{prefix}-{}", unique_token(pid, attempt)));
            #[cfg(unix)]
            let builder = {
                use std::os::unix::fs::DirBuilderExt;
                let mut b = std::fs::DirBuilder::new();
                b.mode(0o700);
                b
            };
            #[cfg(not(unix))]
            let builder = std::fs::DirBuilder::new();
            match builder.create(&candidate) {
                Ok(()) => return Ok(Self { path: candidate }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(FsError::Io(err.to_string())),
            }
        }
        Err(FsError::Io(
            "failed to create unique private temporary directory after 64 attempts".into(),
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for PrivateTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Reads an already-opened regular file handle, refusing non-regular files and enforcing
/// `max_bytes` before allocation and during reading when `Some(limit)` is supplied.
pub fn read_regular_file(
    mut file: std::fs::File,
    max_bytes: Option<usize>,
) -> Result<Vec<u8>, FsError> {
    let open_meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
    if !open_meta.is_file() {
        return Err(FsError::Refused("entry path is not a regular file".into()));
    }
    let Some(plan) = fs_abi::plan_bounded_read(open_meta.len(), max_bytes) else {
        let limit = max_bytes.unwrap_or(0);
        return Err(FsError::Refused(format!(
            "entry exceeds maximum size ({} > {limit} bytes)",
            open_meta.len()
        )));
    };
    let mut raw = Vec::with_capacity(plan.initial_cap);
    if let Some(limit) = max_bytes {
        file.take(plan.read_cap)
            .read_to_end(&mut raw)
            .map_err(|err| FsError::Io(err.to_string()))?;
        if raw.len() > limit {
            return Err(FsError::Refused(format!(
                "entry exceeds maximum size ({} > {limit} bytes)",
                raw.len()
            )));
        }
        Ok(raw)
    } else {
        file.read_to_end(&mut raw)
            .map_err(|err| FsError::Io(err.to_string()))?;
        Ok(raw)
    }
}

fn file_matches_bytes_ref(file: &mut std::fs::File, expected: &[u8]) -> Result<bool, FsError> {
    let open_meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
    if !open_meta.is_file() {
        return Err(FsError::Refused("entry path is not a regular file".into()));
    }
    if open_meta.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut buf = [0u8; 16 * 1024];
    let mut offset = 0usize;
    while offset < expected.len() {
        let want = fs_abi::next_compare_chunk(offset, expected.len(), buf.len());
        let n = file
            .read(&mut buf[..want])
            .map_err(|err| FsError::Io(err.to_string()))?;
        if n == 0 {
            return Ok(false);
        }
        if buf[..n] != expected[offset..offset + n] {
            return Ok(false);
        }
        offset += n;
    }
    let mut extra = [0u8; 1];
    let n = file
        .read(&mut extra)
        .map_err(|err| FsError::Io(err.to_string()))?;
    Ok(n == 0)
}

/// Compares an already-opened regular file handle against `expected` bytes using a fixed stack
/// buffer without allocating a copy of the file contents.
///
/// Refuses non-regular files. Returns `Ok(true)` iff the file is a regular file with exact byte
/// length `expected.len()` and identical contents; returns `Ok(false)` on any length or byte
/// mismatch (including files larger than `expected.len()`, checked via metadata before reading).
pub fn file_matches_bytes(mut file: std::fs::File, expected: &[u8]) -> Result<bool, FsError> {
    file_matches_bytes_ref(&mut file, expected)
}

/// Pins `root` with no-follow and walks every managed subdirectory component in `subdirs`
/// handle-relative without following symlinks or reparse points.
///
/// Opens existing directories with traversal/read-attribute rights first (and `FILE_ADD_FILE` only
/// on the final directory when `for_write` is true); subdirectory creation rights are requested
/// lazily ONLY if a managed subdirectory does not yet exist and `create` is true.
fn open_dir_confined(
    root: &Path,
    subdirs: &[&OsStr],
    create: bool,
    for_write: bool,
    missing_display: &Path,
) -> Result<platform::PinnedDir, FsError> {
    let normalized_root = normalize_root_anchor(root);
    let mut cur = platform::pin_dir_root(
        &normalized_root,
        create,
        for_write && subdirs.is_empty(),
        missing_display,
    )?;
    for (idx, &seg) in subdirs.iter().enumerate() {
        let is_last = idx + 1 == subdirs.len();
        cur = cur.open_child_dir(seg, create, for_write && is_last, missing_display)?;
    }
    Ok(cur)
}

/// Opens `rel` beneath configured store `root` by pinning `root` first and opening every managed
/// child directory and the entry file handle-relative with no-follow.
pub fn open_regular_under(root: &Path, rel: &Path) -> Result<std::fs::File, FsError> {
    let (subdirs, file_name) = split_relative_entry_path(rel)?;
    let full_display = root.join(rel);
    let dir = open_dir_confined(root, &subdirs, false, false, &full_display)?;
    dir.open_regular_read(file_name, &full_display)
}

/// Reads `rel` beneath configured store `root`, refusing symlinks/reparse points at `root`, every
/// managed subdirectory beneath `root`, and the entry itself, enforcing `max_bytes` when `Some`.
pub fn read_regular_under(
    root: &Path,
    rel: &Path,
    max_bytes: Option<usize>,
) -> Result<Vec<u8>, FsError> {
    let file = open_regular_under(root, rel)?;
    read_regular_file(file, max_bytes)
}

/// Returns `Ok(true)` if `rel` beneath `root` exists as a regular file inside a non-symlink chain
/// rooted at `root`, `Ok(false)` on a clean miss (`NotFound`), or `Err` on refusal/IO failure.
pub fn exists_regular_under(root: &Path, rel: &Path) -> Result<bool, FsError> {
    match open_regular_under(root, rel) {
        Ok(_) => Ok(true),
        Err(FsError::NotFound(_)) => Ok(false),
        Err(err) => Err(err),
    }
}

/// Returns `Ok(true)` iff `rel` beneath `root` exists as a regular file inside a non-symlink chain
/// rooted at `root` with bytes identical to `expected`, comparing in a fixed stack buffer without
/// allocating a copy of the file. Returns `Ok(false)` on a miss or any length/content mismatch;
/// propagates `FsError::Refused` (symlinks/non-regular) and `FsError::Io`.
pub fn matches_regular_under(root: &Path, rel: &Path, expected: &[u8]) -> Result<bool, FsError> {
    match open_regular_under(root, rel) {
        Ok(file) => file_matches_bytes(file, expected),
        Err(FsError::NotFound(_)) => Ok(false),
        Err(err) => Err(err),
    }
}

fn write_atomic_in_dir(
    dir: &platform::PinnedDir,
    file_name: &OsStr,
    bytes: &[u8],
) -> Result<(), FsError> {
    let preserved = dir.probe_existing_entry(file_name)?;

    let pid = std::process::id();
    let mut created: Option<platform::TempFile> = None;
    for attempt in 0..64u64 {
        let tmp_name = unique_tmp_name(pid, attempt);
        match dir.create_exclusive_temp(OsStr::new(&tmp_name), preserved.as_ref()) {
            Ok(Some(tmp)) => {
                created = Some(tmp);
                break;
            }
            Ok(None) => continue,
            Err(err) => return Err(err),
        }
    }
    let mut tmp = created.ok_or_else(|| {
        FsError::Io("failed to allocate unique exclusive temp file after 64 attempts".into())
    })?;

    if let Err(err) = tmp
        .file_mut()
        .write_all(bytes)
        .and_then(|()| tmp.file_mut().flush())
    {
        dir.cleanup_temp(tmp);
        return Err(FsError::Io(err.to_string()));
    }
    dir.publish_temp(tmp, file_name, preserved.as_ref())
}

/// Atomically writes `bytes` to `rel` beneath configured store `root` using ONE unified policy:
/// 1. Pin `root` with no-follow and open/create every managed subdirectory handle-relative;
/// 2. Probe any existing destination handle-relative without following links, refusing non-regular
///    or link targets and capturing existing permissions/DACL (failing closed on access errors);
/// 3. Exclusively create a hidden temporary file inside the pinned directory, write and flush
///    `bytes`, apply preserved permissions/DACL, sync data/metadata to storage, and atomically
///    rename into place + sync the parent directory on Unix (cleaning up the temp inode on any
///    error).
pub fn write_atomic_under(root: &Path, rel: &Path, bytes: &[u8]) -> Result<(), FsError> {
    let (subdirs, file_name) = split_relative_entry_path(rel)?;
    let full_display = root.join(rel);
    let dir = open_dir_confined(root, &subdirs, true, true, &full_display)?;
    write_atomic_in_dir(&dir, file_name, bytes)
}

/// Ensures `rel` beneath configured store `root` holds exact `bytes` durably on disk:
/// - Pins `root` and every managed subdirectory with `create = true` (completing parent-dir syncs
///   on observer paths as well as creator paths).
/// - If `rel` already exists as a regular file whose contents match `bytes` (checked via streaming
///   stack buffer with zero allocation), completes the durable handoff by syncing the observed file
///   and pinned parent directory on Unix before returning `Ok(())` (closing the race where a
///   concurrent publisher renamed the file and paused before directory `fsync`, or a retry followed
///   a prior sync failure).
/// - If `rel` is missing or mismatches in length/content, atomically writes and publishes `bytes`
///   via the same pinned directory handle.
/// - Symlinks and non-regular entries fail closed with `FsError::Refused`.
pub fn ensure_regular_durable_under(root: &Path, rel: &Path, bytes: &[u8]) -> Result<(), FsError> {
    let (subdirs, file_name) = split_relative_entry_path(rel)?;
    let full_display = root.join(rel);
    let dir = open_dir_confined(root, &subdirs, true, true, &full_display)?;
    match dir.open_regular_read(file_name, &full_display) {
        Ok(mut file) => {
            if file_matches_bytes_ref(&mut file, bytes)? {
                return dir.sync_observed_entry(&file);
            }
        }
        Err(FsError::NotFound(_)) => {}
        Err(err) => return Err(err),
    }
    write_atomic_in_dir(&dir, file_name, bytes)
}

/// Opens direct child `path` (`parent / file_name`) relative to its pinned non-symlink parent dir.
pub fn open_regular_nofollow(path: &Path) -> Result<std::fs::File, FsError> {
    let (parent, file_name) = split_direct_entry_path(path)?;
    open_regular_under(parent, Path::new(file_name))
}

/// Reads direct child `path` (`parent / file_name`) relative to its pinned non-symlink parent dir.
pub fn read_regular_nofollow(path: &Path, max_bytes: Option<usize>) -> Result<Vec<u8>, FsError> {
    let (parent, file_name) = split_direct_entry_path(path)?;
    read_regular_under(parent, Path::new(file_name), max_bytes)
}

/// Checks existence of direct child `path` (`parent / file_name`) relative to its pinned parent.
pub fn exists_regular_nofollow(path: &Path) -> Result<bool, FsError> {
    let (parent, file_name) = split_direct_entry_path(path)?;
    exists_regular_under(parent, Path::new(file_name))
}

/// Atomically writes direct child `path` (`parent / file_name`) relative to its pinned parent dir.
pub fn write_atomic_nofollow(path: &Path, bytes: &[u8]) -> Result<(), FsError> {
    let (parent, file_name) = split_direct_entry_path(path)?;
    write_atomic_under(parent, Path::new(file_name), bytes)
}
