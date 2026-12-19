//! Root-anchored, handle-relative no-follow, size-bounded filesystem I/O, atomic temp-file
//! publication, and exclusively-created private temporary directories.
//!
//! Single audited OS boundary shared by `rime-algebra::store` (`RIMEDER1` derivation records and
//! `RIMEMLP1`/JSON verdicts), `rime-ffi::registry` (`.rimekb`/`.rimeref` persistent image cache),
//! and `rime-ptx` (`ptxas`/`nvdisasm` scratch directories) so every store pins its configured root
//! first, walks managed subdirectories handle-relative without following symlinks/reparse points,
//! preserves existing file permissions/DACLs on overwrite, and publishes atomically while compiler
//! crates remain `#![forbid(unsafe_code)]`.

#[cfg(not(any(unix, windows)))]
compile_error!(
    "rime-fs requires Unix (openat/fstatat/renameat) or Windows (NtCreateFile/NtSetInformationFile) handle-relative filesystem primitives"
);

use std::collections::hash_map::RandomState;
use std::ffi::OsStr;
use std::hash::BuildHasher;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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
fn normalize_root_anchor(root: &Path) -> PathBuf {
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
fn split_relative_entry_path(rel: &Path) -> Result<(Vec<&OsStr>, &OsStr), FsError> {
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
        if prefix.is_empty()
            || !prefix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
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
    if let Some(limit) = max_bytes {
        let limit_u64 = limit as u64;
        if open_meta.len() > limit_u64 {
            return Err(FsError::Refused(format!(
                "entry exceeds maximum size ({} > {limit} bytes)",
                open_meta.len()
            )));
        }
        let initial_cap = usize::try_from(open_meta.len().min(64 * 1024)).unwrap_or(0);
        let mut raw = Vec::with_capacity(initial_cap);
        file.take(limit_u64.saturating_add(1))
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
        let initial_cap = usize::try_from(open_meta.len().min(64 * 1024)).unwrap_or(0);
        let mut raw = Vec::with_capacity(initial_cap);
        file.read_to_end(&mut raw)
            .map_err(|err| FsError::Io(err.to_string()))?;
        Ok(raw)
    }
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

/// Atomically writes `bytes` to `rel` beneath configured store `root` using ONE unified policy:
/// 1. Pin `root` with no-follow and open/create every managed subdirectory handle-relative;
/// 2. Probe any existing destination handle-relative without following links, refusing non-regular
///    or link targets and capturing existing permissions/DACL (failing closed on access errors);
/// 3. Exclusively create a hidden temporary file inside the pinned directory, write and flush
///    `bytes`, apply preserved permissions/DACL, and atomically rename into place (cleaning up the
///    temp inode on any error).
pub fn write_atomic_under(root: &Path, rel: &Path, bytes: &[u8]) -> Result<(), FsError> {
    let (subdirs, file_name) = split_relative_entry_path(rel)?;
    let full_display = root.join(rel);
    let dir = open_dir_confined(root, &subdirs, true, true, &full_display)?;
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

    if let Err(err) = tmp.file_mut().write_all(bytes).and_then(|()| tmp.file_mut().flush()) {
        dir.cleanup_temp(tmp);
        return Err(FsError::Io(err.to_string()));
    }
    dir.publish_temp(tmp, file_name, preserved.as_ref())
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

/// Packs a Windows `FILE_RENAME_INFO` / `FILE_RENAME_INFORMATION_EX` payload into a `usize`-aligned
/// word buffer. Compiled on Windows and in tests so Miri verifies the exact pointer layout on Linux.
#[cfg(any(windows, test))]
#[repr(C)]
struct FileRenameInfoHeader {
    flags_or_replace: u32,
    root_directory: *mut std::ffi::c_void,
    file_name_length: u32,
    file_name: [u16; 1],
}

#[cfg(any(windows, test))]
fn pack_rename_info_buffer(
    root_directory: *mut std::ffi::c_void,
    target_utf16: &[u16],
    flags_or_replace: u32,
) -> (Vec<usize>, usize) {
    let name_offset = std::mem::offset_of!(FileRenameInfoHeader, file_name);
    let name_bytes = target_utf16.len() * 2;
    let payload_bytes = (name_offset + name_bytes).max(std::mem::size_of::<FileRenameInfoHeader>());
    let word_len = payload_bytes.div_ceil(std::mem::size_of::<usize>());
    let mut buf = vec![0usize; word_len];
    let base_ptr = buf.as_mut_ptr().cast::<u8>();
    let header = FileRenameInfoHeader {
        flags_or_replace,
        root_directory,
        file_name_length: name_bytes as u32,
        file_name: [0],
    };
    // SAFETY: `buf` is `usize`-aligned (matching `align_of::<FileRenameInfoHeader>()`), has byte
    // capacity `word_len * size_of::<usize>() >= payload_bytes`, which is both
    // `>= size_of::<FileRenameInfoHeader>()` and `>= name_offset + name_bytes`.
    unsafe {
        std::ptr::write(base_ptr.cast::<FileRenameInfoHeader>(), header);
        std::ptr::copy_nonoverlapping(
            target_utf16.as_ptr().cast::<u8>(),
            base_ptr.add(name_offset),
            name_bytes,
        );
    }
    (buf, payload_bytes)
}

#[cfg(any(windows, test))]
const SECURITY_DESCRIPTOR_REVISION: u8 = 1;
#[cfg(any(windows, test))]
const SE_DACL_PRESENT: u16 = 0x0004;
#[cfg(any(windows, test))]
const SE_DACL_AUTO_INHERIT_REQ: u16 = 0x0100;
#[cfg(any(windows, test))]
const SE_DACL_AUTO_INHERITED: u16 = 0x0400;
#[cfg(any(windows, test))]
const SE_DACL_PROTECTED: u16 = 0x1000;
#[cfg(any(windows, test))]
const SE_DACL_POLICY_CONTROL_MASK: u16 = SE_DACL_PROTECTED | SE_DACL_AUTO_INHERITED;
#[cfg(any(windows, test))]
const SE_SELF_RELATIVE: u16 = 0x8000;
#[cfg(any(windows, test))]
const ACE_FLAG_INHERITED_ACE: u8 = 0x10;

#[cfg(any(windows, test))]
struct ParsedSelfRelativeDacl<'a> {
    control: u16,
    acl_revision: u8,
    aces: Option<Vec<&'a [u8]>>,
}

/// Validates and parses a Windows self-relative `SECURITY_DESCRIPTOR` carrying a DACL.
#[cfg(any(windows, test))]
fn parse_self_relative_dacl(bytes: &[u8]) -> Result<ParsedSelfRelativeDacl<'_>, FsError> {
    if bytes.len() < 20 {
        return Err(FsError::Io(
            "destination security descriptor shorter than self-relative header".into(),
        ));
    }
    if bytes[0] != SECURITY_DESCRIPTOR_REVISION {
        return Err(FsError::Io(format!(
            "unsupported destination security descriptor revision {}",
            bytes[0]
        )));
    }
    let control = u16::from_le_bytes([bytes[2], bytes[3]]);
    if (control & SE_SELF_RELATIVE) == 0 || (control & SE_DACL_PRESENT) == 0 {
        return Err(FsError::Io(
            "destination security descriptor is not self-relative with a DACL".into(),
        ));
    }
    let dacl_off = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    if dacl_off == 0 {
        return Ok(ParsedSelfRelativeDacl {
            control,
            acl_revision: 0,
            aces: None,
        });
    }
    let Some(hdr_end) = dacl_off.checked_add(8) else {
        return Err(FsError::Io("destination DACL header offset overflow".into()));
    };
    if dacl_off < 20 || hdr_end > bytes.len() {
        return Err(FsError::Io("destination DACL header out of bounds".into()));
    }
    let acl_revision = bytes[dacl_off];
    let acl_size = u16::from_le_bytes([bytes[dacl_off + 2], bytes[dacl_off + 3]]) as usize;
    let ace_count = u16::from_le_bytes([bytes[dacl_off + 4], bytes[dacl_off + 5]]) as usize;
    let Some(acl_end) = dacl_off.checked_add(acl_size) else {
        return Err(FsError::Io("destination DACL size overflow".into()));
    };
    if acl_size < 8 || acl_end > bytes.len() {
        return Err(FsError::Io("destination DACL out of bounds".into()));
    }
    let mut aces = Vec::with_capacity(ace_count);
    let mut pos = hdr_end;
    for _ in 0..ace_count {
        let Some(ace_hdr_end) = pos.checked_add(4) else {
            return Err(FsError::Io("destination DACL ACE header overflow".into()));
        };
        if ace_hdr_end > acl_end {
            return Err(FsError::Io("destination DACL ACE header out of bounds".into()));
        }
        let ace_size = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        let Some(next_pos) = pos.checked_add(ace_size) else {
            return Err(FsError::Io("destination DACL ACE size overflow".into()));
        };
        if ace_size < 4 || next_pos > acl_end {
            return Err(FsError::Io("destination DACL ACE out of bounds".into()));
        }
        aces.push(&bytes[pos..next_pos]);
        pos = next_pos;
    }
    Ok(ParsedSelfRelativeDacl {
        control,
        acl_revision,
        aces: Some(aces),
    })
}

/// Strategy for initializing a Windows temporary replacement file's DACL at `NtCreateFile` time so
/// both effective access AND parent inheritance/protection semantics match the destination file.
#[cfg(any(windows, test))]
#[derive(Debug, PartialEq, Eq)]
enum CreationDaclPlan {
    /// Destination inherits purely from its parent (`SE_DACL_PROTECTED == 0`, zero explicit ACEs):
    /// create with `NULL` SD so NTFS inherits live parent ACEs (`ACE_FLAG_INHERITED_ACE` intact)
    /// and then verify exact DACL match before writing any payload.
    InheritParent,
    /// Pass a `usize`-aligned self-relative `SECURITY_DESCRIPTOR` carrying either:
    /// - a protected DACL (`SE_DACL_PROTECTED`, when the destination itself is protected), or
    /// - only the destination's explicit ACEs with `SE_DACL_AUTO_INHERIT_REQ` (when the
    ///   destination is inheriting with additional explicit ACEs), or
    /// - a NULL DACL (when the destination has a NULL DACL).
    ExplicitSd(Vec<usize>),
}

/// Packs a `usize`-aligned self-relative `SECURITY_DESCRIPTOR` containing only a DACL (no owner/
/// group/SACL) with the given `control` word and optional `(acl_revision, aces)` list.
#[cfg(any(windows, test))]
fn build_self_relative_dacl_words(
    control: u16,
    acl_revision: u8,
    aces: Option<&[&[u8]]>,
) -> Result<Vec<usize>, FsError> {
    let total_bytes = match aces {
        None => 20usize,
        Some(list) => {
            if list.len() > usize::from(u16::MAX) {
                return Err(FsError::Io(
                    "destination DACL ACE count exceeds u16::MAX".into(),
                ));
            }
            let mut acl_bytes = 8usize;
            for ace in list {
                acl_bytes = acl_bytes
                    .checked_add(ace.len())
                    .ok_or_else(|| FsError::Io("destination DACL size overflow".into()))?;
            }
            if acl_bytes > usize::from(u16::MAX) {
                return Err(FsError::Io("destination DACL exceeds u16::MAX bytes".into()));
            }
            20usize
                .checked_add(acl_bytes)
                .ok_or_else(|| FsError::Io("destination SD size overflow".into()))?
        }
    };
    let word_len = total_bytes.div_ceil(std::mem::size_of::<usize>());
    let mut words = vec![0usize; word_len];
    // SAFETY: `words` is zero-initialized for `word_len * size_of::<usize>() >= total_bytes`.
    let out =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), total_bytes) };
    out[0] = SECURITY_DESCRIPTOR_REVISION;
    out[1] = 0;
    out[2..4].copy_from_slice(&control.to_le_bytes());
    if let Some(list) = aces {
        let dacl_off: u32 = 20;
        let acl_size = (total_bytes - 20) as u16;
        let ace_count = list.len() as u16;
        out[16..20].copy_from_slice(&dacl_off.to_le_bytes());
        out[20] = acl_revision;
        out[21] = 0;
        out[22..24].copy_from_slice(&acl_size.to_le_bytes());
        out[24..26].copy_from_slice(&ace_count.to_le_bytes());
        out[26..28].copy_from_slice(&0u16.to_le_bytes());
        let mut pos = 28usize;
        for ace in list {
            out[pos..pos + ace.len()].copy_from_slice(ace);
            pos += ace.len();
        }
    }
    Ok(words)
}

/// Computes the birth-time creation DACL plan for a Windows replacement file from the destination
/// file's queried self-relative DACL WITHOUT converting an inheriting destination into a
/// `SE_DACL_PROTECTED` file or changing its durable `SE_DACL_AUTO_INHERITED` policy.
///
/// Compiled on Windows and in tests so Miri and unit tests verify every wire branch on Linux too.
#[cfg(any(windows, test))]
fn prepare_creation_dacl_sd(dest_sd_bytes: &[u8]) -> Result<CreationDaclPlan, FsError> {
    let parsed = parse_self_relative_dacl(dest_sd_bytes)?;
    let is_protected = (parsed.control & SE_DACL_PROTECTED) != 0;
    let is_auto_inherited = (parsed.control & SE_DACL_AUTO_INHERITED) != 0;
    let auto_req = if is_auto_inherited {
        SE_DACL_AUTO_INHERIT_REQ
    } else {
        0
    };
    let Some(aces) = parsed.aces else {
        let ctrl = SE_SELF_RELATIVE
            | SE_DACL_PRESENT
            | if is_protected { SE_DACL_PROTECTED } else { 0 }
            | auto_req;
        return Ok(CreationDaclPlan::ExplicitSd(build_self_relative_dacl_words(
            ctrl, 0, None,
        )?));
    };
    if is_protected {
        // Destination deliberately blocks inheritance: pass its protected DACL explicitly at birth
        // (including `SE_DACL_AUTO_INHERIT_REQ` iff the destination also carried `SE_DACL_AUTO_INHERITED`).
        let ctrl = SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_PROTECTED | auto_req;
        return Ok(CreationDaclPlan::ExplicitSd(build_self_relative_dacl_words(
            ctrl,
            parsed.acl_revision,
            Some(&aces),
        )?));
    }
    if !is_auto_inherited {
        // Legacy unprotected DACL without `SE_DACL_AUTO_INHERITED`: pass the destination's exact
        // DACL without `SE_DACL_AUTO_INHERIT_REQ` so NTFS does not silently flip auto-inheritance.
        let ctrl = SE_SELF_RELATIVE | SE_DACL_PRESENT;
        return Ok(CreationDaclPlan::ExplicitSd(build_self_relative_dacl_words(
            ctrl,
            parsed.acl_revision,
            Some(&aces),
        )?));
    }
    // Destination auto-inherits from parent (`SE_DACL_PROTECTED == 0 && SE_DACL_AUTO_INHERITED != 0`).
    // Partition explicit vs inherited ACEs so NTFS preserves live `ACE_FLAG_INHERITED_ACE`
    // propagation from the parent directory.
    let explicit_aces: Vec<&[u8]> = aces
        .iter()
        .copied()
        .filter(|ace| (ace[1] & ACE_FLAG_INHERITED_ACE) == 0)
        .collect();
    if explicit_aces.is_empty() {
        return Ok(CreationDaclPlan::InheritParent);
    }
    let ctrl = SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_AUTO_INHERIT_REQ;
    Ok(CreationDaclPlan::ExplicitSd(build_self_relative_dacl_words(
        ctrl,
        parsed.acl_revision,
        Some(&explicit_aces),
    )?))
}

/// Verifies that a newly created 0-byte replacement file's actual NTFS DACL matches the
/// destination file's DACL in BOTH effective access (every ACE type/flags/mask/SID in order,
/// including `ACE_FLAG_INHERITED_ACE`) AND durable propagation-policy control flags
/// (`SE_DACL_PROTECTED | SE_DACL_AUTO_INHERITED`, excluding transient request bits).
///
/// Called BEFORE any payload byte is written to the replacement file so any mismatch (such as a
/// destination carrying stale inherited ACEs or differing auto-inheritance state) fails closed
/// with zero data exposure and leaves the destination untouched.
#[cfg(any(windows, test))]
fn dacl_policy_matches(expected_sd: &[u8], actual_sd: &[u8]) -> Result<bool, FsError> {
    let exp = parse_self_relative_dacl(expected_sd)?;
    let act = parse_self_relative_dacl(actual_sd)?;
    if (exp.control & SE_DACL_POLICY_CONTROL_MASK) != (act.control & SE_DACL_POLICY_CONTROL_MASK) {
        return Ok(false);
    }
    Ok(exp.aces == act.aces)
}

#[cfg(unix)]
mod platform {
    use std::ffi::{CString, OsStr};
    use std::mem::MaybeUninit;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    use std::path::Path;

    use super::FsError;

    pub struct PinnedDir {
        file: std::fs::File,
    }

    pub struct PreservedMeta {
        mode: libc::mode_t,
    }

    #[cfg(target_os = "macos")]
    fn mode_to_openat_arg(mode: libc::mode_t) -> libc::c_uint {
        u32::from(mode)
    }

    #[cfg(not(target_os = "macos"))]
    fn mode_to_openat_arg(mode: libc::mode_t) -> libc::c_uint {
        mode
    }

    pub struct TempFile {
        c_name: CString,
        file: std::fs::File,
    }

    impl TempFile {
        pub fn file_mut(&mut self) -> &mut std::fs::File {
            &mut self.file
        }
    }

    fn c_component(name: &OsStr) -> Result<CString, FsError> {
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes == b"." || bytes == b".." || bytes.contains(&b'/') {
            return Err(FsError::Refused("entry name is not a single component".into()));
        }
        CString::new(bytes).map_err(|_| FsError::Refused("entry name contains NUL".into()))
    }

    fn open_root_nofollow(root: &Path, missing_display: &Path) -> Result<PinnedDir, FsError> {
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(root)
        {
            Ok(file) => Ok(PinnedDir { file }),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Err(FsError::NotFound(missing_display.display().to_string()))
            }
            Err(err) => {
                if matches!(err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) {
                    return Err(FsError::Refused(
                        "store root directory is a symlink or non-directory".into(),
                    ));
                }
                Err(FsError::Io(err.to_string()))
            }
        }
    }

    pub fn pin_dir_root(
        root: &Path,
        create: bool,
        _for_write: bool,
        missing_display: &Path,
    ) -> Result<PinnedDir, FsError> {
        match open_root_nofollow(root, missing_display) {
            Ok(dir) => return Ok(dir),
            Err(FsError::NotFound(_)) if create => {}
            Err(err) => return Err(err),
        }
        if let Some(above) = root.parent()
            && !above.as_os_str().is_empty()
        {
            std::fs::create_dir_all(above).map_err(|err| FsError::Io(err.to_string()))?;
        }
        match std::fs::create_dir(root) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(FsError::Io(err.to_string())),
        }
        open_root_nofollow(root, missing_display)
    }

    impl PinnedDir {
        fn open_child_dir_raw(
            &self,
            c_name: &CString,
            missing_display: &Path,
        ) -> Result<PinnedDir, FsError> {
            // SAFETY: `self.file` is an open directory fd and `c_name` is a valid C string;
            // on success `raw_fd` is owned solely by the returned `File`.
            let raw_fd = unsafe {
                libc::openat(
                    self.file.as_raw_fd(),
                    c_name.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if raw_fd < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Err(FsError::NotFound(missing_display.display().to_string()));
                }
                if matches!(err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)) {
                    return Err(FsError::Refused(
                        "managed directory is a symlink or non-directory".into(),
                    ));
                }
                return Err(FsError::Io(err.to_string()));
            }
            // SAFETY: `raw_fd >= 0` was freshly returned by `openat`.
            let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
            Ok(PinnedDir { file })
        }

        pub fn open_child_dir(
            &self,
            name: &OsStr,
            create: bool,
            _for_write: bool,
            missing_display: &Path,
        ) -> Result<PinnedDir, FsError> {
            let c_name = c_component(name)?;
            match self.open_child_dir_raw(&c_name, missing_display) {
                Ok(dir) => return Ok(dir),
                Err(FsError::NotFound(_)) if create => {}
                Err(err) => return Err(err),
            }
            // SAFETY: `self.file` is an open directory fd and `c_name` is a valid C string.
            let rc = unsafe { libc::mkdirat(self.file.as_raw_fd(), c_name.as_ptr(), 0o777) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() != std::io::ErrorKind::AlreadyExists {
                    return Err(FsError::Io(err.to_string()));
                }
            }
            self.open_child_dir_raw(&c_name, missing_display)
        }

        pub fn open_regular_read(
            &self,
            name: &OsStr,
            missing_display: &Path,
        ) -> Result<std::fs::File, FsError> {
            let c_name = c_component(name)?;
            // SAFETY: `self.file` is an open directory fd and `c_name` is a valid C string;
            // on success `raw_fd` is owned solely by `File`.
            let raw_fd = unsafe {
                libc::openat(
                    self.file.as_raw_fd(),
                    c_name.as_ptr(),
                    libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
                )
            };
            if raw_fd < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Err(FsError::NotFound(missing_display.display().to_string()));
                }
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(FsError::Refused("entry path is a symbolic link".into()));
                }
                return Err(FsError::Io(err.to_string()));
            }
            // SAFETY: `raw_fd >= 0` was returned by `openat` with no other owner.
            let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
            let meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
            if !meta.is_file() {
                return Err(FsError::Refused("entry path is not a regular file".into()));
            }
            Ok(file)
        }

        /// Directory-relative no-follow metadata probe (`fstatat(..., AT_SYMLINK_NOFOLLOW)`).
        /// Only `ENOENT` means absent; write-only (`0o200`) or `0o000` files still return their
        /// exact mode bits without needing read permission, and symlinks/non-regular entries fail
        /// closed.
        pub fn probe_existing_entry(&self, name: &OsStr) -> Result<Option<PreservedMeta>, FsError> {
            let c_name = c_component(name)?;
            let mut st = MaybeUninit::<libc::stat>::zeroed();
            // SAFETY: `self.file` is an open directory fd, `c_name` is a valid C string, and
            // `st` points to writable aligned storage for `libc::stat`.
            let rc = unsafe {
                libc::fstatat(
                    self.file.as_raw_fd(),
                    c_name.as_ptr(),
                    st.as_mut_ptr(),
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Ok(None);
                }
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(FsError::Refused(
                        "entry destination is a symbolic link".into(),
                    ));
                }
                return Err(FsError::Io(err.to_string()));
            }
            // SAFETY: `fstatat` returned 0 and initialized `st`.
            let st = unsafe { st.assume_init() };
            let kind = st.st_mode & libc::S_IFMT;
            if kind == libc::S_IFLNK {
                return Err(FsError::Refused(
                    "entry destination is a symbolic link".into(),
                ));
            }
            if kind != libc::S_IFREG {
                return Err(FsError::Refused(
                    "entry destination is not a regular file".into(),
                ));
            }
            Ok(Some(PreservedMeta {
                mode: st.st_mode & 0o777,
            }))
        }

        pub fn create_exclusive_temp(
            &self,
            name: &OsStr,
            preserved: Option<&PreservedMeta>,
        ) -> Result<Option<TempFile>, FsError> {
            let c_name = c_component(name)?;
            // Never briefly loosen group/other bits on restricted files while ensuring the fresh
            // temp inode is writable until `fchmod` applies the exact destination mode.
            let create_mode: libc::c_uint = match preserved {
                Some(meta) => mode_to_openat_arg((meta.mode & 0o777) | 0o200),
                None => 0o666,
            };
            // SAFETY: `self.file` is an open directory fd and `c_name` is a valid C string.
            let raw_fd = unsafe {
                libc::openat(
                    self.file.as_raw_fd(),
                    c_name.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_NOFOLLOW
                        | libc::O_CLOEXEC,
                    create_mode,
                )
            };
            if raw_fd < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::AlreadyExists {
                    return Ok(None);
                }
                return Err(FsError::Io(err.to_string()));
            }
            // SAFETY: `raw_fd >= 0` was returned by `openat` with no other owner.
            let file = unsafe { std::fs::File::from_raw_fd(raw_fd) };
            Ok(Some(TempFile { c_name, file }))
        }

        pub fn cleanup_temp(&self, tmp: TempFile) {
            let TempFile { c_name, file } = tmp;
            drop(file);
            // SAFETY: `self.file` is open and `c_name` is a valid C string.
            let _ = unsafe { libc::unlinkat(self.file.as_raw_fd(), c_name.as_ptr(), 0) };
        }

        pub fn publish_temp(
            &self,
            tmp: TempFile,
            target: &OsStr,
            preserved: Option<&PreservedMeta>,
        ) -> Result<(), FsError> {
            let c_target = c_component(target)?;
            if let Some(meta) = preserved {
                // SAFETY: `tmp.file` is a valid open file descriptor owned by `tmp`.
                let rc = unsafe { libc::fchmod(tmp.file.as_raw_fd(), meta.mode) };
                if rc != 0 {
                    let err = std::io::Error::last_os_error();
                    self.cleanup_temp(tmp);
                    return Err(FsError::Io(err.to_string()));
                }
            }
            let TempFile { c_name, file } = tmp;
            drop(file);
            // SAFETY: `self.file` is open and both `c_name` and `c_target` are valid C strings.
            let rc = unsafe {
                libc::renameat(
                    self.file.as_raw_fd(),
                    c_name.as_ptr(),
                    self.file.as_raw_fd(),
                    c_target.as_ptr(),
                )
            };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                // SAFETY: `self.file` is open and `c_name` is a valid C string.
                let _ = unsafe { libc::unlinkat(self.file.as_raw_fd(), c_name.as_ptr(), 0) };
                return Err(FsError::Io(err.to_string()));
            }
            Ok(())
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::ffi::{OsStr, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::path::Path;
    use std::ptr::null_mut;

    use super::{
        CreationDaclPlan, FsError, dacl_policy_matches, pack_rename_info_buffer,
        prepare_creation_dacl_sd,
    };

    const FILE_ADD_FILE: u32 = 0x0000_0002;
    const FILE_ADD_SUBDIRECTORY: u32 = 0x0000_0004;
    const FILE_TRAVERSE: u32 = 0x0000_0020;
    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const DELETE: u32 = 0x0001_0000;
    const READ_CONTROL: u32 = 0x0002_0000;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const FILE_GENERIC_READ: u32 = 0x0012_0089;
    const FILE_GENERIC_WRITE: u32 = 0x0012_0116;

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;

    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;
    const OBJ_DONT_REPARSE: u32 = 0x0000_1000;

    const FILE_OPEN: u32 = 1;
    const FILE_CREATE: u32 = 2;
    const FILE_OPEN_IF: u32 = 3;
    const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
    const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
    const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;
    const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;

    const FILE_RENAME_INFORMATION: u32 = 10;
    const FILE_DISPOSITION_INFORMATION: u32 = 13;
    const FILE_RENAME_INFORMATION_EX: u32 = 65;
    const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 0x0000_0001;
    const FILE_RENAME_FLAG_POSIX_SEMANTICS: u32 = 0x0000_0002;

    const STATUS_STOPPED_ON_SYMLINK: i32 = 0x8000_002D_u32 as i32;
    const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003_u32 as i32;
    const STATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;
    const STATUS_BUFFER_TOO_SMALL: i32 = 0xC000_0023_u32 as i32;
    const STATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xC000_0034_u32 as i32;
    const STATUS_OBJECT_NAME_COLLISION: i32 = 0xC000_0035_u32 as i32;
    const STATUS_OBJECT_PATH_NOT_FOUND: i32 = 0xC000_003A_u32 as i32;
    const STATUS_NOT_A_DIRECTORY: i32 = 0xC000_0103_u32 as i32;
    const STATUS_FILE_IS_A_DIRECTORY: i32 = 0xC000_00BA_u32 as i32;
    const STATUS_NOT_SUPPORTED: i32 = 0xC000_00BB_u32 as i32;
    const STATUS_REPARSE_POINT_ENCOUNTERED: i32 = 0xC000_050B_u32 as i32;

    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *mut u16,
    }

    #[repr(C)]
    struct ObjectAttributes {
        length: u32,
        root_directory: *mut c_void,
        object_name: *mut UnicodeString,
        attributes: u32,
        security_descriptor: *mut c_void,
        security_quality_of_service: *mut c_void,
    }

    #[repr(C)]
    struct IoStatusBlock {
        status_or_ptr: *mut c_void,
        information: usize,
    }

    #[repr(C)]
    struct FileDispositionInfo {
        delete_file: u8,
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtCreateFile(
            file_handle: *mut *mut c_void,
            desired_access: u32,
            object_attributes: *mut ObjectAttributes,
            io_status_block: *mut IoStatusBlock,
            allocation_size: *mut i64,
            file_attributes: u32,
            share_access: u32,
            create_disposition: u32,
            create_options: u32,
            ea_buffer: *mut c_void,
            ea_length: u32,
        ) -> i32;

        fn NtSetInformationFile(
            file_handle: *mut c_void,
            io_status_block: *mut IoStatusBlock,
            file_information: *const c_void,
            length: u32,
            file_information_class: u32,
        ) -> i32;

        fn NtQuerySecurityObject(
            handle: *mut c_void,
            security_information: u32,
            security_descriptor: *mut c_void,
            length: u32,
            length_needed: *mut u32,
        ) -> i32;

        fn RtlNtStatusToDosError(status: i32) -> u32;
    }

    pub struct PinnedDir {
        file: std::fs::File,
    }

    pub struct PreservedMeta {
        /// Raw queried self-relative DACL bytes of the existing destination file (preserving
        /// original `SE_DACL_PROTECTED`, `SE_DACL_AUTO_INHERITED`, and `ACE_FLAG_INHERITED_ACE`).
        raw_sd: Vec<u8>,
        /// Birth-time creation plan for `NtCreateFile` (`InheritParent` or explicit SD).
        creation_plan: CreationDaclPlan,
    }

    pub struct TempFile {
        file: std::fs::File,
    }

    impl TempFile {
        pub fn file_mut(&mut self) -> &mut std::fs::File {
            &mut self.file
        }
    }

    fn nt_status_message(status: i32) -> String {
        // SAFETY: `RtlNtStatusToDosError` is a pure status-code lookup in ntdll.
        let dos = unsafe { RtlNtStatusToDosError(status) };
        std::io::Error::from_raw_os_error(dos as i32).to_string()
    }

    fn encode_single_utf16_component(name: &OsStr) -> Result<Vec<u16>, FsError> {
        let units: Vec<u16> = name.encode_wide().collect();
        if units.is_empty()
            || units == [u16::from(b'.')]
            || units == [u16::from(b'.'), u16::from(b'.')]
            || units.iter().any(|&u| {
                u == 0 || u == u16::from(b'\\') || u == u16::from(b'/') || u == u16::from(b':')
            })
        {
            return Err(FsError::Refused("entry path has invalid file name".into()));
        }
        let byte_len = units
            .len()
            .checked_mul(2)
            .ok_or_else(|| FsError::Refused("entry file name too long".into()))?;
        if byte_len > usize::from(u16::MAX) {
            return Err(FsError::Refused("entry file name too long".into()));
        }
        Ok(units)
    }

    fn dir_access(for_write: bool) -> u32 {
        let mut access = FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
        if for_write {
            access |= FILE_ADD_FILE;
        }
        access
    }

    fn open_root_nofollow(
        root: &Path,
        for_write: bool,
        missing_display: &Path,
    ) -> Result<PinnedDir, FsError> {
        let dir = match std::fs::OpenOptions::new()
            .access_mode(dir_access(for_write))
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(root)
        {
            Ok(dir) => dir,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(FsError::NotFound(missing_display.display().to_string()));
            }
            Err(err) => return Err(FsError::Io(err.to_string())),
        };
        let dir_meta = dir.metadata().map_err(|err| FsError::Io(err.to_string()))?;
        if !dir_meta.is_dir() || (dir_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(FsError::Refused(
                "store root directory is a reparse point or non-directory".into(),
            ));
        }
        Ok(PinnedDir { file: dir })
    }

    pub fn pin_dir_root(
        root: &Path,
        create: bool,
        for_write: bool,
        missing_display: &Path,
    ) -> Result<PinnedDir, FsError> {
        match open_root_nofollow(root, for_write, missing_display) {
            Ok(dir) => return Ok(dir),
            Err(FsError::NotFound(_)) if create => {}
            Err(err) => return Err(err),
        }
        if let Some(above) = root.parent()
            && !above.as_os_str().is_empty()
        {
            std::fs::create_dir_all(above).map_err(|err| FsError::Io(err.to_string()))?;
        }
        match std::fs::create_dir(root) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(FsError::Io(err.to_string())),
        }
        open_root_nofollow(root, for_write, missing_display)
    }

    fn nt_open_relative(
        dir: &std::fs::File,
        name_utf16: &mut [u16],
        desired_access: u32,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        security_descriptor: *mut c_void,
    ) -> Result<std::fs::File, i32> {
        let byte_len = (name_utf16.len() * 2) as u16;
        let mut ustr = UnicodeString {
            length: byte_len,
            maximum_length: byte_len,
            buffer: if name_utf16.is_empty() {
                null_mut()
            } else {
                name_utf16.as_mut_ptr()
            },
        };
        let oa_attrs = if name_utf16.is_empty() {
            OBJ_CASE_INSENSITIVE
        } else {
            OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE
        };
        let mut oa = ObjectAttributes {
            length: std::mem::size_of::<ObjectAttributes>() as u32,
            root_directory: dir.as_raw_handle(),
            object_name: &mut ustr,
            attributes: oa_attrs,
            security_descriptor,
            security_quality_of_service: null_mut(),
        };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        let mut handle: *mut c_void = null_mut();
        // SAFETY: `dir` is a live directory handle, `ustr` borrows `name_utf16` through the call,
        // and `oa`/`iosb`/`handle` are aligned stack structs; on success `handle` is owned by `File`.
        let status = unsafe {
            NtCreateFile(
                &mut handle,
                desired_access,
                &mut oa,
                &mut iosb,
                null_mut(),
                file_attributes,
                share_access,
                create_disposition,
                create_options,
                null_mut(),
                0,
            )
        };
        if status < 0 || handle.is_null() {
            return Err(if status < 0 {
                status
            } else {
                STATUS_REPARSE_POINT_ENCOUNTERED
            });
        }
        // SAFETY: `NtCreateFile` returned success with a fresh owned handle.
        Ok(unsafe { std::fs::File::from_raw_handle(handle) })
    }

    pub(super) fn nt_query_raw_dacl_sd(file: &std::fs::File) -> Result<Vec<u8>, FsError> {
        let mut needed: u32 = 0;
        // SAFETY: Querying required length with null buffer and 0 length is documented by MS-FSA.
        let status = unsafe {
            NtQuerySecurityObject(
                file.as_raw_handle(),
                DACL_SECURITY_INFORMATION,
                null_mut(),
                0,
                &mut needed,
            )
        };
        if status != STATUS_BUFFER_TOO_SMALL || needed == 0 {
            return Err(FsError::Io(format!(
                "failed to query file DACL size: {}",
                nt_status_message(status)
            )));
        }
        let word_len = (needed as usize).div_ceil(std::mem::size_of::<usize>());
        let mut words = vec![0usize; word_len];
        let mut actual: u32 = 0;
        // SAFETY: `words` is `usize`-aligned and holds at least `needed` bytes.
        let status = unsafe {
            NtQuerySecurityObject(
                file.as_raw_handle(),
                DACL_SECURITY_INFORMATION,
                words.as_mut_ptr().cast::<c_void>(),
                needed,
                &mut actual,
            )
        };
        if status < 0 {
            return Err(FsError::Io(format!(
                "failed to read file DACL: {}",
                nt_status_message(status)
            )));
        }
        let byte_len = actual as usize;
        if byte_len > words.len() * std::mem::size_of::<usize>() {
            return Err(FsError::Io(
                "queried file DACL length exceeds allocated buffer".into(),
            ));
        }
        // SAFETY: `words` is initialized for `words.len() * size_of::<usize>() >= byte_len` bytes.
        let sd_bytes =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), byte_len) };
        Ok(sd_bytes.to_vec())
    }

    fn nt_mark_delete_on_close(file: &std::fs::File) {
        let info = FileDispositionInfo { delete_file: 1 };
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        // SAFETY: `file` is open with `DELETE` access and `info`/`iosb` live through the call.
        let _ = unsafe {
            NtSetInformationFile(
                file.as_raw_handle(),
                &mut iosb,
                (&info as *const FileDispositionInfo).cast::<c_void>(),
                std::mem::size_of::<FileDispositionInfo>() as u32,
                FILE_DISPOSITION_INFORMATION,
            )
        };
    }

    fn nt_rename_relative_with_class(
        file: &std::fs::File,
        dir: &std::fs::File,
        target_utf16: &[u16],
        flags_or_replace: u32,
        info_class: u32,
    ) -> i32 {
        let (buf, payload_bytes) =
            pack_rename_info_buffer(dir.as_raw_handle(), target_utf16, flags_or_replace);
        let mut iosb = IoStatusBlock {
            status_or_ptr: null_mut(),
            information: 0,
        };
        // SAFETY: `buf` is aligned and populated for `payload_bytes`, and `file`/`dir` are live.
        unsafe {
            NtSetInformationFile(
                file.as_raw_handle(),
                &mut iosb,
                buf.as_ptr().cast::<c_void>(),
                payload_bytes as u32,
                info_class,
            )
        }
    }

    fn nt_rename_relative(
        file: &std::fs::File,
        dir: &std::fs::File,
        target_utf16: &[u16],
    ) -> Result<(), i32> {
        let ex_status = nt_rename_relative_with_class(
            file,
            dir,
            target_utf16,
            FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS,
            FILE_RENAME_INFORMATION_EX,
        );
        if ex_status >= 0 {
            return Ok(());
        }
        if matches!(
            ex_status,
            STATUS_INVALID_INFO_CLASS | STATUS_INVALID_PARAMETER | STATUS_NOT_SUPPORTED
        ) {
            let legacy_status = nt_rename_relative_with_class(
                file,
                dir,
                target_utf16,
                1,
                FILE_RENAME_INFORMATION,
            );
            return if legacy_status >= 0 {
                Ok(())
            } else {
                Err(legacy_status)
            };
        }
        Err(ex_status)
    }

    impl PinnedDir {
        /// Opens existing managed child directory handle-relative using traversal rights first,
        /// lazily upgrading this pinned directory handle to `FILE_ADD_SUBDIRECTORY` ONLY when the
        /// child does not yet exist and `create` is true.
        pub fn open_child_dir(
            &self,
            name: &OsStr,
            create: bool,
            for_write: bool,
            missing_display: &Path,
        ) -> Result<PinnedDir, FsError> {
            let mut name_utf16 = encode_single_utf16_component(name)?;
            let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
            let opts = FILE_DIRECTORY_FILE | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT;
            let child = match nt_open_relative(
                &self.file,
                &mut name_utf16,
                dir_access(for_write),
                FILE_ATTRIBUTE_DIRECTORY,
                share,
                FILE_OPEN,
                opts,
                null_mut(),
            ) {
                Ok(dir) => dir,
                Err(STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND) if create => {
                    let parent_for_create = nt_open_relative(
                        &self.file,
                        &mut [],
                        FILE_TRAVERSE | FILE_READ_ATTRIBUTES | FILE_ADD_SUBDIRECTORY | SYNCHRONIZE,
                        FILE_ATTRIBUTE_DIRECTORY,
                        share,
                        FILE_OPEN,
                        opts,
                        null_mut(),
                    )
                    .map_err(|status| FsError::Io(nt_status_message(status)))?;
                    match nt_open_relative(
                        &parent_for_create,
                        &mut name_utf16,
                        dir_access(for_write),
                        FILE_ATTRIBUTE_DIRECTORY,
                        share,
                        FILE_OPEN_IF,
                        opts,
                        null_mut(),
                    ) {
                        Ok(dir) => dir,
                        Err(
                            STATUS_REPARSE_POINT_ENCOUNTERED
                            | STATUS_STOPPED_ON_SYMLINK
                            | STATUS_NOT_A_DIRECTORY,
                        ) => {
                            return Err(FsError::Refused(
                                "managed directory is a reparse point or non-directory".into(),
                            ));
                        }
                        Err(status) => return Err(FsError::Io(nt_status_message(status))),
                    }
                }
                Err(STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND) => {
                    return Err(FsError::NotFound(missing_display.display().to_string()));
                }
                Err(
                    STATUS_REPARSE_POINT_ENCOUNTERED
                    | STATUS_STOPPED_ON_SYMLINK
                    | STATUS_NOT_A_DIRECTORY,
                ) => {
                    return Err(FsError::Refused(
                        "managed directory is a reparse point or non-directory".into(),
                    ));
                }
                Err(status) => return Err(FsError::Io(nt_status_message(status))),
            };
            let meta = child.metadata().map_err(|err| FsError::Io(err.to_string()))?;
            if !meta.is_dir() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                return Err(FsError::Refused(
                    "managed directory is a reparse point or non-directory".into(),
                ));
            }
            Ok(PinnedDir { file: child })
        }

        pub fn open_regular_read(
            &self,
            name: &OsStr,
            missing_display: &Path,
        ) -> Result<std::fs::File, FsError> {
            let mut name_utf16 = encode_single_utf16_component(name)?;
            let file = match nt_open_relative(
                &self.file,
                &mut name_utf16,
                FILE_GENERIC_READ | SYNCHRONIZE,
                FILE_ATTRIBUTE_NORMAL,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_OPEN,
                FILE_OPEN_REPARSE_POINT | FILE_NON_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT,
                null_mut(),
            ) {
                Ok(file) => file,
                Err(STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND) => {
                    return Err(FsError::NotFound(missing_display.display().to_string()));
                }
                Err(
                    STATUS_REPARSE_POINT_ENCOUNTERED
                    | STATUS_STOPPED_ON_SYMLINK
                    | STATUS_FILE_IS_A_DIRECTORY,
                ) => {
                    return Err(FsError::Refused(
                        "entry path is a reparse point or non-regular file".into(),
                    ));
                }
                Err(status) => return Err(FsError::Io(nt_status_message(status))),
            };
            let file_meta = file.metadata().map_err(|err| FsError::Io(err.to_string()))?;
            if !file_meta.is_file()
                || (file_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            {
                return Err(FsError::Refused(
                    "entry path is a reparse point or non-regular file".into(),
                ));
            }
            Ok(file)
        }

        /// Handle-relative destination probe refusing existing reparse points and non-regular
        /// entries and capturing the destination's self-relative DACL (failing closed if it cannot
        /// be inspected).
        pub fn probe_existing_entry(&self, name: &OsStr) -> Result<Option<PreservedMeta>, FsError> {
            let mut name_utf16 = encode_single_utf16_component(name)?;
            let existing = match nt_open_relative(
                &self.file,
                &mut name_utf16,
                READ_CONTROL | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                FILE_ATTRIBUTE_NORMAL,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_OPEN,
                FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
                null_mut(),
            ) {
                Ok(file) => file,
                Err(STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND) => {
                    return Ok(None);
                }
                Err(STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK) => {
                    return Err(FsError::Refused(
                        "entry destination is a reparse point".into(),
                    ));
                }
                Err(status) => return Err(FsError::Io(nt_status_message(status))),
            };
            let meta = existing
                .metadata()
                .map_err(|err| FsError::Io(err.to_string()))?;
            if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                return Err(FsError::Refused(
                    "entry destination is a reparse point".into(),
                ));
            }
            if !meta.is_file() {
                return Err(FsError::Refused(
                    "entry destination is not a regular file".into(),
                ));
            }
            let raw_sd = nt_query_raw_dacl_sd(&existing)?;
            let creation_plan = prepare_creation_dacl_sd(&raw_sd)?;
            Ok(Some(PreservedMeta {
                raw_sd,
                creation_plan,
            }))
        }

        pub fn create_exclusive_temp(
            &self,
            name: &OsStr,
            preserved: Option<&PreservedMeta>,
        ) -> Result<Option<TempFile>, FsError> {
            let mut name_utf16 = encode_single_utf16_component(name)?;
            // Create the 0-byte temp file with the destination's exact inheritance/protection plan
            // (`InheritParent` for purely inherited destinations, `SE_DACL_AUTO_INHERIT_REQ` with
            // explicit ACEs for mixed destinations, or `SE_DACL_PROTECTED` for protected ones),
            // then immediately verify the actual NTFS DACL on the 0-byte handle BEFORE writing any
            // payload byte.
            let sd_ptr = match preserved.map(|meta| &meta.creation_plan) {
                Some(CreationDaclPlan::ExplicitSd(words)) => {
                    words.as_ptr().cast_mut().cast::<c_void>()
                }
                Some(CreationDaclPlan::InheritParent) | None => null_mut(),
            };
            let file = match nt_open_relative(
                &self.file,
                &mut name_utf16,
                FILE_GENERIC_WRITE | READ_CONTROL | DELETE | SYNCHRONIZE,
                FILE_ATTRIBUTE_NORMAL,
                0,
                FILE_CREATE,
                FILE_OPEN_REPARSE_POINT | FILE_NON_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT,
                sd_ptr,
            ) {
                Ok(file) => file,
                Err(STATUS_OBJECT_NAME_COLLISION) => return Ok(None),
                Err(STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK) => {
                    return Err(FsError::Refused(
                        "entry parent directory became a reparse point".into(),
                    ));
                }
                Err(status) => return Err(FsError::Io(nt_status_message(status))),
            };
            let tmp = TempFile { file };
            if let Some(meta) = preserved {
                let actual_sd = match nt_query_raw_dacl_sd(&tmp.file) {
                    Ok(sd) => sd,
                    Err(err) => {
                        self.cleanup_temp(tmp);
                        return Err(err);
                    }
                };
                match dacl_policy_matches(&meta.raw_sd, &actual_sd) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.cleanup_temp(tmp);
                        return Err(FsError::Refused(
                            "cannot preserve both destination effective access and inheritance policy"
                                .into(),
                        ));
                    }
                    Err(err) => {
                        self.cleanup_temp(tmp);
                        return Err(err);
                    }
                }
            }
            Ok(Some(tmp))
        }

        pub fn cleanup_temp(&self, tmp: TempFile) {
            nt_mark_delete_on_close(&tmp.file);
            drop(tmp.file);
        }

        pub fn publish_temp(
            &self,
            tmp: TempFile,
            target: &OsStr,
            _preserved: Option<&PreservedMeta>,
        ) -> Result<(), FsError> {
            let target_utf16 = encode_single_utf16_component(target)?;
            if let Err(status) = nt_rename_relative(&tmp.file, &self.file, &target_utf16) {
                self.cleanup_temp(tmp);
                if matches!(
                    status,
                    STATUS_REPARSE_POINT_ENCOUNTERED | STATUS_STOPPED_ON_SYMLINK
                ) {
                    return Err(FsError::Refused(
                        "entry destination could not be published without reparsing".into(),
                    ));
                }
                return Err(FsError::Io(nt_status_message(status)));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rime_fs_test_{tag}_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn path_validation_and_root_normalization_rejects_traversal_and_separators() {
        let (subs, name) = split_relative_entry_path(Path::new("verdicts/entry.bin")).unwrap();
        assert_eq!(subs, vec![OsStr::new("verdicts")]);
        assert_eq!(name, OsStr::new("entry.bin"));

        for bad in ["", "a/", "../x", "a/../b", "./x", "/abs/x"] {
            assert!(
                matches!(
                    split_relative_entry_path(Path::new(bad)),
                    Err(FsError::Refused(_))
                ),
                "expected refusal for {bad:?}"
            );
        }
        assert_eq!(
            normalize_root_anchor(Path::new("/tmp/cache///")),
            PathBuf::from("/tmp/cache")
        );
        assert_eq!(
            normalize_root_anchor(Path::new("/tmp/cache/.")),
            PathBuf::from("/tmp/cache")
        );
        assert_eq!(
            normalize_root_anchor(Path::new("/tmp/cache/././")),
            PathBuf::from("/tmp/cache")
        );
        assert_eq!(
            normalize_root_anchor(Path::new("./cache/.")),
            PathBuf::from("./cache")
        );
        assert_eq!(normalize_root_anchor(Path::new("/.")), PathBuf::from("/"));
        assert_eq!(normalize_root_anchor(Path::new("")), PathBuf::from("."));
    }

    fn make_test_sd(control: u16, aces: &[&[u8]]) -> Vec<u8> {
        let words = build_self_relative_dacl_words(control, 2, Some(aces)).unwrap();
        let total = 20 + 8 + aces.iter().map(|a| a.len()).sum::<usize>();
        // SAFETY: `words` is initialized for at least `total` bytes.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), total) }.to_vec()
    }

    fn dacl_has_sid(sd_bytes: &[u8], sid: &[u8], require_inherited: bool) -> bool {
        let Ok(parsed) = parse_self_relative_dacl(sd_bytes) else {
            return false;
        };
        let Some(aces) = parsed.aces else {
            return false;
        };
        aces.iter().any(|ace| {
            ace[0] == 0
                && (!require_inherited || (ace[1] & ACE_FLAG_INHERITED_ACE) != 0)
                && ace.len() >= 8 + sid.len()
                && &ace[8..8 + sid.len()] == sid
        })
    }

    #[test]
    fn windows_dacl_plan_preserves_inheritance_and_protection_without_converting_policy() {
        let sid_a = [0x01u8, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0x00, 0x00, 0x00];
        let mut explicit_ace = Vec::with_capacity(8 + sid_a.len());
        explicit_ace.push(0); // ACCESS_ALLOWED_ACE_TYPE
        explicit_ace.push(0x01); // non-inherited
        explicit_ace.extend_from_slice(&((8 + sid_a.len()) as u16).to_le_bytes());
        explicit_ace.extend_from_slice(&0x0012_0089u32.to_le_bytes());
        explicit_ace.extend_from_slice(&sid_a);

        let mut inherited_ace = explicit_ace.clone();
        inherited_ace[1] = ACE_FLAG_INHERITED_ACE;

        // 1. Purely inherited file (`SE_DACL_PROTECTED == 0`, `SE_DACL_AUTO_INHERITED != 0`,
        //    only `INHERITED_ACE` entries): must use `InheritParent`.
        let pure_inherited = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_AUTO_INHERITED,
            &[&inherited_ace],
        );
        assert_eq!(
            prepare_creation_dacl_sd(&pure_inherited).unwrap(),
            CreationDaclPlan::InheritParent
        );
        assert!(dacl_policy_matches(&pure_inherited, &pure_inherited).unwrap());
        assert!(dacl_has_sid(&pure_inherited, &sid_a, true));
        // Transient request bits (`SE_DACL_AUTO_INHERIT_REQ`) do not break durable policy equality.
        let with_transient_req = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_AUTO_INHERITED | SE_DACL_AUTO_INHERIT_REQ,
            &[&inherited_ace],
        );
        assert!(dacl_policy_matches(&pure_inherited, &with_transient_req).unwrap());
        // Identical ACEs and `SE_DACL_PROTECTED == 0`, but missing `SE_DACL_AUTO_INHERITED`,
        // MUST be refused by `dacl_policy_matches` before writing any payload.
        let non_auto_inherited_same_aces = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT,
            &[&inherited_ace],
        );
        assert!(!dacl_policy_matches(&pure_inherited, &non_auto_inherited_same_aces).unwrap());
        assert!(!dacl_policy_matches(&non_auto_inherited_same_aces, &pure_inherited).unwrap());
        // Converting an inheriting file to protected MUST fail policy match.
        let wrongly_protected = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_PROTECTED,
            &[&explicit_ace],
        );
        assert!(!dacl_policy_matches(&pure_inherited, &wrongly_protected).unwrap());
        // Different inherited grant from parent (stale moved file) MUST fail policy match.
        let mut wider_inherited = inherited_ace.clone();
        wider_inherited[4] = 0xff;
        let wider_sd = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_AUTO_INHERITED,
            &[&wider_inherited],
        );
        assert!(!dacl_policy_matches(&pure_inherited, &wider_sd).unwrap());

        // 2. Mixed explicit + inherited file (`SE_DACL_PROTECTED == 0`, `SE_DACL_AUTO_INHERITED`):
        //    creation SD carries ONLY the explicit ACE + `SE_DACL_AUTO_INHERIT_REQ` (not protected)
        //    so NTFS merges live parent inheritable ACEs alongside the explicit ACE.
        let mixed = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_AUTO_INHERITED,
            &[&explicit_ace, &inherited_ace],
        );
        let CreationDaclPlan::ExplicitSd(mixed_words) = prepare_creation_dacl_sd(&mixed).unwrap()
        else {
            panic!("expected ExplicitSd with explicit ACEs + SE_DACL_AUTO_INHERIT_REQ");
        };
        // SAFETY: `mixed_words` is initialized for `mixed_words.len() * size_of::<usize>()` bytes.
        let mixed_bytes = unsafe {
            std::slice::from_raw_parts(
                mixed_words.as_ptr().cast::<u8>(),
                mixed_words.len() * std::mem::size_of::<usize>(),
            )
        };
        let parsed_mixed = parse_self_relative_dacl(mixed_bytes).unwrap();
        assert_eq!(parsed_mixed.control & SE_DACL_PROTECTED, 0);
        assert_ne!(parsed_mixed.control & SE_DACL_AUTO_INHERIT_REQ, 0);
        assert_eq!(parsed_mixed.aces.unwrap(), vec![explicit_ace.as_slice()]);
        assert!(dacl_policy_matches(&mixed, &mixed).unwrap());

        // 2b. Legacy non-auto-inherited unprotected file (`SE_DACL_AUTO_INHERITED == 0`,
        //     `SE_DACL_PROTECTED == 0`): must NOT set `SE_DACL_AUTO_INHERIT_REQ` or `InheritParent`.
        let legacy_unprotected = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT,
            &[&explicit_ace],
        );
        let CreationDaclPlan::ExplicitSd(legacy_words) =
            prepare_creation_dacl_sd(&legacy_unprotected).unwrap()
        else {
            panic!("expected ExplicitSd for non-auto-inherited destination");
        };
        // SAFETY: `legacy_words` is initialized for `legacy_words.len() * size_of::<usize>()` bytes.
        let legacy_bytes = unsafe {
            std::slice::from_raw_parts(
                legacy_words.as_ptr().cast::<u8>(),
                legacy_words.len() * std::mem::size_of::<usize>(),
            )
        };
        let parsed_legacy = parse_self_relative_dacl(legacy_bytes).unwrap();
        assert_eq!(parsed_legacy.control & SE_DACL_PROTECTED, 0);
        assert_eq!(parsed_legacy.control & SE_DACL_AUTO_INHERIT_REQ, 0);
        assert_eq!(parsed_legacy.aces.unwrap(), vec![explicit_ace.as_slice()]);

        // 3. Protected file (`SE_DACL_PROTECTED != 0`): preserves `SE_DACL_PROTECTED` and requests
        //    `SE_DACL_AUTO_INHERITED` iff the destination carried it; policy check distinguishes both.
        let protected = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_PROTECTED,
            &[&explicit_ace],
        );
        let protected_auto = make_test_sd(
            SE_SELF_RELATIVE | SE_DACL_PRESENT | SE_DACL_PROTECTED | SE_DACL_AUTO_INHERITED,
            &[&explicit_ace],
        );
        assert!(!dacl_policy_matches(&protected, &protected_auto).unwrap());
        let CreationDaclPlan::ExplicitSd(prot_words) =
            prepare_creation_dacl_sd(&protected).unwrap()
        else {
            panic!("expected ExplicitSd for protected destination");
        };
        // SAFETY: `prot_words` is initialized for `prot_words.len() * size_of::<usize>()` bytes.
        let prot_bytes = unsafe {
            std::slice::from_raw_parts(
                prot_words.as_ptr().cast::<u8>(),
                prot_words.len() * std::mem::size_of::<usize>(),
            )
        };
        let parsed_prot = parse_self_relative_dacl(prot_bytes).unwrap();
        assert_ne!(parsed_prot.control & SE_DACL_PROTECTED, 0);
        assert_eq!(parsed_prot.control & SE_DACL_AUTO_INHERIT_REQ, 0);
        assert_eq!(parsed_prot.aces.unwrap(), vec![explicit_ace.as_slice()]);
        assert!(dacl_policy_matches(&protected, &protected).unwrap());
        assert!(!dacl_policy_matches(&protected, &mixed).unwrap());

        let CreationDaclPlan::ExplicitSd(prot_auto_words) =
            prepare_creation_dacl_sd(&protected_auto).unwrap()
        else {
            panic!("expected ExplicitSd for protected+auto-inherited destination");
        };
        // SAFETY: `prot_auto_words` is initialized for `prot_auto_words.len() * size_of::<usize>()` bytes.
        let prot_auto_bytes = unsafe {
            std::slice::from_raw_parts(
                prot_auto_words.as_ptr().cast::<u8>(),
                prot_auto_words.len() * std::mem::size_of::<usize>(),
            )
        };
        let parsed_prot_auto = parse_self_relative_dacl(prot_auto_bytes).unwrap();
        assert_ne!(parsed_prot_auto.control & SE_DACL_PROTECTED, 0);
        assert_ne!(parsed_prot_auto.control & SE_DACL_AUTO_INHERIT_REQ, 0);

        // 4. Truncated, non-self-relative, missing-DACL, and out-of-bounds ACLs fail closed.
        assert!(prepare_creation_dacl_sd(&[0u8; 19]).is_err());
        let mut no_dacl = vec![0u8; 20];
        no_dacl[0] = SECURITY_DESCRIPTOR_REVISION;
        no_dacl[2..4].copy_from_slice(&SE_SELF_RELATIVE.to_le_bytes());
        assert!(prepare_creation_dacl_sd(&no_dacl).is_err());
        let mut bad_acl = protected.clone();
        bad_acl[22..24].copy_from_slice(&400u16.to_le_bytes());
        assert!(prepare_creation_dacl_sd(&bad_acl).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_ntfs_overwrite_preserves_inheriting_dacl_flags() {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;
        use std::os::windows::fs::OpenOptionsExt;
        use std::ptr::null_mut;

        const WIN_ANONYMOUS_SID: u32 = 13;
        const SE_FILE_OBJECT: u32 = 1;
        const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
        const UNPROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x2000_0000;
        const OBJECT_INHERIT_ACE: u8 = 0x01;
        const CONTAINER_INHERIT_ACE: u8 = 0x02;
        const FILE_GENERIC_READ: u32 = 0x0012_0089;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

        #[link(name = "advapi32")]
        unsafe extern "system" {
            fn CreateWellKnownSid(
                well_known_sid_type: u32,
                domain_sid: *mut c_void,
                sid: *mut c_void,
                cb_sid: *mut u32,
            ) -> i32;
            fn SetNamedSecurityInfoW(
                object_name: *mut u16,
                object_type: u32,
                security_info: u32,
                psid_owner: *mut c_void,
                psid_group: *mut c_void,
                pdacl: *mut c_void,
                psacl: *mut c_void,
            ) -> u32;
        }

        fn build_acl_words(acl_revision: u8, aces: &[&[u8]]) -> Vec<u32> {
            let acl_bytes = 8usize + aces.iter().map(|a| a.len()).sum::<usize>();
            let mut words = vec![0u32; acl_bytes.div_ceil(4)];
            // SAFETY: `words` is zero-initialized for at least `acl_bytes` bytes.
            let out = unsafe {
                std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), acl_bytes)
            };
            out[0] = acl_revision;
            out[2..4].copy_from_slice(&(acl_bytes as u16).to_le_bytes());
            out[4..6].copy_from_slice(&(aces.len() as u16).to_le_bytes());
            let mut pos = 8usize;
            for ace in aces {
                out[pos..pos + ace.len()].copy_from_slice(ace);
                pos += ace.len();
            }
            words
        }

        let mut sid_buf = [0u8; 68];
        let mut sid_len = sid_buf.len() as u32;
        // SAFETY: `sid_buf` is large enough for any Windows SID (`SECURITY_MAX_SID_SIZE = 68`).
        let ok_sid = unsafe {
            CreateWellKnownSid(
                WIN_ANONYMOUS_SID,
                null_mut(),
                sid_buf.as_mut_ptr().cast(),
                &mut sid_len,
            )
        };
        assert_ne!(ok_sid, 0, "CreateWellKnownSid(WinAnonymousSid) failed");
        let anon_sid = &sid_buf[..sid_len as usize];

        let root = test_root("win_dacl_inherit");
        let verdicts_dir = root.join("verdicts");
        std::fs::create_dir_all(&verdicts_dir).unwrap();
        let dir_handle = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(&verdicts_dir)
            .unwrap();
        let orig_dir_sd = platform::nt_query_raw_dacl_sd(&dir_handle).unwrap();
        drop(dir_handle);
        let orig_dir_parsed = parse_self_relative_dacl(&orig_dir_sd).unwrap();
        let orig_explicit: Vec<&[u8]> = orig_dir_parsed
            .aces
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|ace| (ace[1] & ACE_FLAG_INHERITED_ACE) == 0)
            .collect();

        // 1. Establish an inheritable grant on the parent directory.
        let mut grant_ace = Vec::with_capacity(8 + anon_sid.len());
        grant_ace.push(0); // ACCESS_ALLOWED_ACE_TYPE
        grant_ace.push(OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE);
        grant_ace.extend_from_slice(&((8 + anon_sid.len()) as u16).to_le_bytes());
        grant_ace.extend_from_slice(&FILE_GENERIC_READ.to_le_bytes());
        grant_ace.extend_from_slice(anon_sid);
        let mut with_grant = orig_explicit.clone();
        with_grant.push(grant_ace.as_slice());
        let mut grant_acl = build_acl_words(orig_dir_parsed.acl_revision, &with_grant);
        let mut dir_utf16: Vec<u16> = verdicts_dir
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `dir_utf16` is NUL-terminated UTF-16 and `grant_acl` is a valid 4-byte-aligned ACL.
        let rc_grant = unsafe {
            SetNamedSecurityInfoW(
                dir_utf16.as_mut_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | UNPROTECTED_DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                grant_acl.as_mut_ptr().cast(),
                null_mut(),
            )
        };
        assert_eq!(rc_grant, 0, "failed to set inheritable grant on parent dir");

        // 2. Create the target file and verify it inherits the grant with auto-inheritance active.
        let rel = Path::new("verdicts/inherit.bin");
        write_atomic_under(&root, rel, b"first").unwrap();
        let target = root.join(rel);
        let before_file = std::fs::File::open(&target).unwrap();
        let before_sd = platform::nt_query_raw_dacl_sd(&before_file).unwrap();
        let before_parsed = parse_self_relative_dacl(&before_sd).unwrap();
        drop(before_file);
        assert_eq!(before_parsed.control & SE_DACL_PROTECTED, 0);
        assert_ne!(before_parsed.control & SE_DACL_AUTO_INHERITED, 0);
        assert!(dacl_has_sid(&before_sd, anon_sid, true));

        // 3. Replace the file via `write_atomic_under` and confirm exact policy preservation.
        write_atomic_under(&root, rel, b"second").unwrap();
        let after_file = std::fs::File::open(&target).unwrap();
        let after_sd = platform::nt_query_raw_dacl_sd(&after_file).unwrap();
        let after_parsed = parse_self_relative_dacl(&after_sd).unwrap();
        drop(after_file);
        assert_eq!(after_parsed.control & SE_DACL_PROTECTED, 0);
        assert_ne!(after_parsed.control & SE_DACL_AUTO_INHERITED, 0);
        assert!(dacl_policy_matches(&before_sd, &after_sd).unwrap());
        assert!(dacl_has_sid(&after_sd, anon_sid, true));
        assert_eq!(read_regular_under(&root, rel, None).unwrap(), b"second");

        // 4. Revoke the inheritable grant on the parent directory and observe removal on the
        //    overwritten file (proving live inheritance survived replacement).
        let mut revoke_acl = build_acl_words(orig_dir_parsed.acl_revision, &orig_explicit);
        // SAFETY: `dir_utf16` is NUL-terminated UTF-16 and `revoke_acl` is a valid 4-byte-aligned ACL.
        let rc_revoke = unsafe {
            SetNamedSecurityInfoW(
                dir_utf16.as_mut_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | UNPROTECTED_DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                revoke_acl.as_mut_ptr().cast(),
                null_mut(),
            )
        };
        assert_eq!(rc_revoke, 0, "failed to revoke inheritable grant on parent dir");
        let revoked_file = std::fs::File::open(&target).unwrap();
        let revoked_sd = platform::nt_query_raw_dacl_sd(&revoked_file).unwrap();
        drop(revoked_file);
        assert!(
            !dacl_has_sid(&revoked_sd, anon_sid, false),
            "revoking parent inheritable grant must remove inherited ACE from overwritten file"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn windows_rename_info_buffer_layout_is_aligned_and_exact() {
        let target_utf16: Vec<u16> = "verdict.bin".encode_utf16().collect();
        let fake_handle = std::ptr::without_provenance_mut::<std::ffi::c_void>(0x1234);
        let (buf, payload_bytes) = pack_rename_info_buffer(fake_handle, &target_utf16, 3);
        let name_offset = std::mem::offset_of!(FileRenameInfoHeader, file_name);
        assert_eq!(payload_bytes, name_offset + target_utf16.len() * 2);
        assert!(buf.len() * std::mem::size_of::<usize>() >= payload_bytes);
        // SAFETY: `buf` was initialized by `pack_rename_info_buffer` with `FileRenameInfoHeader`
        // followed by `target_utf16` bytes at `name_offset`.
        let (flags, root, len, copied) = unsafe {
            let base = buf.as_ptr().cast::<u8>();
            let hdr = std::ptr::read(base.cast::<FileRenameInfoHeader>());
            let mut out = vec![0u16; target_utf16.len()];
            std::ptr::copy_nonoverlapping(
                base.add(name_offset),
                out.as_mut_ptr().cast::<u8>(),
                target_utf16.len() * 2,
            );
            (hdr.flags_or_replace, hdr.root_directory, hdr.file_name_length, out)
        };
        assert_eq!(flags, 3);
        assert_eq!(root, fake_handle);
        assert_eq!(len as usize, target_utf16.len() * 2);
        assert_eq!(copied, target_utf16);
    }

    #[test]
    fn read_regular_file_enforces_size_bounds_and_private_temp_dir_drops_cleanly() {
        let scratch = test_root("priv_tmp");
        let created_path = {
            let tmp_dir = PrivateTempDir::new_in(&scratch, "dew-tool").unwrap();
            let p = tmp_dir.path().to_path_buf();
            assert!(p.is_dir());
            #[cfg(all(unix, not(miri)))]
            {
                use std::os::unix::fs::PermissionsExt;
                assert_eq!(
                    std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
                    0o700
                );
            }
            let sample = p.join("sample.bin");
            let payload = b"bounded-reader-payload-0123456789";
            std::fs::write(&sample, payload).unwrap();
            let f1 = std::fs::File::open(&sample).unwrap();
            assert_eq!(read_regular_file(f1, Some(payload.len())).unwrap(), payload);
            let f2 = std::fs::File::open(&sample).unwrap();
            assert!(matches!(
                read_regular_file(f2, Some(payload.len() - 1)),
                Err(FsError::Refused(_))
            ));
            p
        };
        assert!(!created_path.exists(), "PrivateTempDir must remove itself on Drop");
        assert!(matches!(
            PrivateTempDir::new_in(&scratch, "../bad"),
            Err(FsError::Refused(_))
        ));
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[cfg(not(miri))]
    #[test]
    fn roundtrip_bounds_existence_and_non_regular_refusal() {
        let root = test_root("roundtrip");
        let rel = Path::new("nested/entry.bin");
        assert!(!exists_regular_under(&root, rel).unwrap());
        assert!(matches!(
            read_regular_under(&root, rel, None),
            Err(FsError::NotFound(_))
        ));

        let payload = b"rime-fs-atomic-payload-0123456789";
        write_atomic_under(&root, rel, payload).unwrap();
        assert!(exists_regular_under(&root, rel).unwrap());
        assert_eq!(read_regular_under(&root, rel, None).unwrap(), payload);
        assert_eq!(
            read_regular_under(&root, rel, Some(payload.len())).unwrap(),
            payload
        );
        assert!(matches!(
            read_regular_under(&root, rel, Some(payload.len() - 1)),
            Err(FsError::Refused(_))
        ));

        // Directory and trailing separator paths are refused on both read and write.
        let dir_path = root.join("nested");
        assert!(matches!(
            read_regular_nofollow(&dir_path, None),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_nofollow(&dir_path, payload),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_nofollow(Path::new("trailing/"), payload),
            Err(FsError::Refused(_))
        ));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(all(unix, not(miri)))]
    #[test]
    fn unix_pins_root_refuses_links_at_every_level_and_preserves_write_only_modes() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let base = test_root("unix_confined");
        let real_root = base.join("real_store");
        let outside_root = base.join("outside_store");
        std::fs::create_dir_all(real_root.join("verdicts")).unwrap();
        std::fs::create_dir_all(outside_root.join("verdicts")).unwrap();

        let outside_file = outside_root.join("verdicts/target.bin");
        std::fs::write(&outside_file, b"original-outside").unwrap();

        // 1. Legitimate symlink ABOVE the configured store root is allowed.
        let host_link = base.join("host_alias");
        symlink(&real_root, &host_link).unwrap();
        let store_below_host_link = host_link.join("child_store");
        write_atomic_under(&store_below_host_link, Path::new("verdicts/ok.bin"), b"ok").unwrap();
        assert_eq!(
            read_regular_under(&store_below_host_link, Path::new("verdicts/ok.bin"), None).unwrap(),
            b"ok"
        );

        // 2. Configured store root ITSELF being a symlink (even with a real `verdicts/` beneath it,
        //    and even with trailing `/` or `/.` or `/./.`) is refused on both read and write without
        //    mutating target.
        let linked_store_root = base.join("linked_store_root");
        symlink(&outside_root, &linked_store_root).unwrap();
        for root_variant in [
            linked_store_root.clone(),
            PathBuf::from(format!("{}/", linked_store_root.display())),
            PathBuf::from(format!("{}/.", linked_store_root.display())),
            PathBuf::from(format!("{}/./.", linked_store_root.display())),
        ] {
            assert!(matches!(
                read_regular_under(&root_variant, Path::new("verdicts/target.bin"), None),
                Err(FsError::Refused(_))
            ));
            assert!(matches!(
                write_atomic_under(&root_variant, Path::new("verdicts/target.bin"), b"mutated"),
                Err(FsError::Refused(_))
            ));
        }
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

        // 3. Managed child directory (`verdicts/`) being a symlink under a real root is refused.
        let root_with_linked_sub = base.join("root_linked_sub");
        std::fs::create_dir_all(&root_with_linked_sub).unwrap();
        symlink(outside_root.join("verdicts"), root_with_linked_sub.join("verdicts")).unwrap();
        assert!(matches!(
            read_regular_under(&root_with_linked_sub, Path::new("verdicts/target.bin"), None),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_under(&root_with_linked_sub, Path::new("verdicts/target.bin"), b"mutated"),
            Err(FsError::Refused(_))
        ));
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

        // 4. Entry file itself being a symlink under a real root + subdir is refused.
        let linked_file = real_root.join("verdicts/link.bin");
        symlink(&outside_file, &linked_file).unwrap();
        assert!(matches!(
            read_regular_under(&real_root, Path::new("verdicts/link.bin"), None),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            exists_regular_under(&real_root, Path::new("verdicts/link.bin")),
            Err(FsError::Refused(_))
        ));
        assert!(matches!(
            write_atomic_under(&real_root, Path::new("verdicts/link.bin"), b"mutated"),
            Err(FsError::Refused(_))
        ));
        assert_eq!(std::fs::read(&outside_file).unwrap(), b"original-outside");

        // 5. Broken symlink root is refused without creating its target.
        let missing_target = base.join("never_created");
        let broken_root = base.join("broken_root");
        symlink(&missing_target, &broken_root).unwrap();
        assert!(matches!(
            write_atomic_under(&broken_root, Path::new("verdicts/x.bin"), b"data"),
            Err(FsError::Refused(_))
        ));
        assert!(!missing_target.exists());

        // 6. Atomic overwrite preserves restricted modes including 0600, read-only 0400,
        //    write-only 0200, and 0000 (via fstatat AT_SYMLINK_NOFOLLOW, never widening to 0644).
        for expected_mode in [0o600u32, 0o400u32, 0o200u32, 0o000u32] {
            let rel_name = format!("verdicts/mode_{expected_mode:o}.bin");
            let rel = Path::new(&rel_name);
            let p = real_root.join(rel);
            std::fs::write(&p, b"old-torn").unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(expected_mode)).unwrap();
            write_atomic_under(&real_root, rel, b"repaired-body").unwrap();
            let actual = std::fs::symlink_metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                actual, expected_mode,
                "mode {expected_mode:o} was altered to {actual:o} on overwrite"
            );
            // Restore read bit temporarily to verify the written payload bytes.
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
            assert_eq!(read_regular_under(&real_root, rel, None).unwrap(), b"repaired-body");
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(not(miri))]
    #[test]
    fn concurrent_writers_leave_valid_payload_and_zero_stray_tmps() {
        let root = test_root("concurrent");
        let rel = Path::new("verdicts/shared.bin");
        let mut handles = Vec::with_capacity(8);
        for tid in 0..8usize {
            let r = root.clone();
            handles.push(std::thread::spawn(move || {
                let body = format!("writer-{tid:02}-{}", "a".repeat(48));
                for _ in 0..12 {
                    write_atomic_under(&r, rel, body.as_bytes()).unwrap();
                    let read_back = read_regular_under(&r, rel, None).unwrap();
                    assert!(read_back.starts_with(b"writer-"));
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let leftover_tmps: Vec<_> = std::fs::read_dir(root.join("verdicts"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmps.is_empty(), "leftover tmp files: {leftover_tmps:?}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
