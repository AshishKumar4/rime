//! Unix descriptor-relative (`openat`/`mkdirat`/`fstatat`/`fchmod`/`renameat`/`unlinkat`)
//! confined filesystem adapter.

use std::ffi::{CString, OsStr, OsString};
use std::mem::MaybeUninit;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::path::Path;

use crate::FsError;
use crate::fs_abi::{
    UnixEntryKind, classify_unix_stat_mode, compute_temp_create_mode,
    validate_unix_component_bytes,
};

#[derive(Debug)]
pub(crate) struct PinnedDir {
    file: std::fs::File,
}

pub(crate) struct PreservedMeta {
    mode: libc::mode_t,
}

#[cfg(target_os = "macos")]
fn mode_to_u32(mode: libc::mode_t) -> u32 {
    u32::from(mode)
}

#[cfg(not(target_os = "macos"))]
fn mode_to_u32(mode: libc::mode_t) -> u32 {
    mode
}

#[cfg(target_os = "macos")]
fn u32_to_mode(mode: u32) -> libc::mode_t {
    mode as u16
}

#[cfg(not(target_os = "macos"))]
fn u32_to_mode(mode: u32) -> libc::mode_t {
    mode
}

pub(crate) struct TempFile {
    c_name: CString,
    file: std::fs::File,
}

impl TempFile {
    pub(crate) fn file_mut(&mut self) -> &mut std::fs::File {
        &mut self.file
    }
}

fn c_component(name: &OsStr) -> Result<CString, FsError> {
    let bytes = name.as_bytes();
    if !validate_unix_component_bytes(bytes) {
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

fn open_existing_ancestor(dir: &Path) -> Result<PinnedDir, FsError> {
    match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(dir)
    {
        Ok(file) => Ok(PinnedDir { file }),
        Err(err) => Err(FsError::Io(err.to_string())),
    }
}

/// Syncs `path`'s parent directory when `path` names a directory entry (not `/`, `.`, or `..`).
/// Establishes the concurrent-writer durability handoff on the observer-success path: if writer A
/// created `path` via `mkdirat` and has not yet synced its parent, writer B syncing that parent
/// before publishing inside `path` ensures B's acknowledged publication survives power loss.
fn sync_parent_dir_if_named(path: &Path) -> Result<(), FsError> {
    if path.file_name().is_none() {
        return Ok(());
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let parent_dir = open_existing_ancestor(parent)?;
    parent_dir
        .file
        .sync_all()
        .map_err(|err| FsError::Io(err.to_string()))
}

pub(crate) fn pin_dir_root(
    root: &Path,
    create: bool,
    _for_write: bool,
    missing_display: &Path,
) -> Result<PinnedDir, FsError> {
    match open_root_nofollow(root, missing_display) {
        Ok(dir) => {
            if create {
                sync_parent_dir_if_named(root)?;
            }
            return Ok(dir);
        }
        Err(FsError::NotFound(_)) if create => {}
        Err(err) => return Err(err),
    }
    // Walk up to the deepest established ancestor (legitimate host symlinks above `root` are
    // permitted), then create and fsync each missing directory component down to `root` so a
    // power loss after the first publish cannot drop a newly created directory entry.
    let mut missing: Vec<OsString> = Vec::new();
    let mut base = root;
    loop {
        match std::fs::metadata(base) {
            Ok(_) => break,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let Some(name) = base.file_name() else {
                    break;
                };
                missing.push(name.to_os_string());
                match base.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => base = parent,
                    _ => {
                        base = Path::new(".");
                        break;
                    }
                }
            }
            Err(err) => return Err(FsError::Io(err.to_string())),
        }
    }
    if missing.is_empty() {
        let dir = open_root_nofollow(root, missing_display)?;
        sync_parent_dir_if_named(root)?;
        return Ok(dir);
    }
    missing.reverse();
    // Ensure `base` itself is durable in its parent before creating any child beneath `base`,
    // preserving the inductive invariant when a peer created `base` and paused before syncing.
    sync_parent_dir_if_named(base)?;
    let mut cur = open_existing_ancestor(base)?;
    for seg in &missing {
        let c_seg = c_component(seg)?;
        // SAFETY: `cur.file` is an open directory fd and `c_seg` is a valid C string.
        let rc = unsafe { libc::mkdirat(cur.file.as_raw_fd(), c_seg.as_ptr(), 0o777) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(FsError::Io(err.to_string()));
            }
        }
        cur.file
            .sync_all()
            .map_err(|err| FsError::Io(err.to_string()))?;
        cur = cur.open_child_dir_raw(&c_seg, missing_display)?;
    }
    Ok(cur)
}

impl PinnedDir {
    pub(crate) fn private(&self, name: &OsStr, path: &Path) -> Result<Self, FsError> {
        let c_name = c_component(name)?;
        // SAFETY: the pinned parent and component live through mkdirat.
        if unsafe { libc::mkdirat(self.file.as_raw_fd(), c_name.as_ptr(), 0o700) } != 0 {
            return Err(FsError::Io(std::io::Error::last_os_error().to_string()));
        }
        self.open_child_dir_raw(&c_name, path)
    }

    /// Delete through acquired descriptors. A replacement at the display
    /// path never supplies a directory for recursive removal.
    pub(crate) fn cleanup_child(&self, name: &OsStr, path: &Path, child: &Self) -> Result<(), FsError> {
        use std::os::unix::fs::MetadataExt;
        let error = |err: std::io::Error| FsError::Io(err.to_string());
        let identity = |dir: &Self| dir.file.metadata().map(|m| (m.dev(), m.ino())).map_err(error);
        if identity(&self.open_child_dir(name, false, false, path)?)? != identity(child)? {
            return Ok(());
        }
        for item in std::fs::read_dir(path).map_err(error)? {
            let item = item.map_err(error)?;
            let file = item.file_name();
            if item.file_type().map_err(error)?.is_dir() {
                let sub = child.open_child_dir(&file, false, false, &item.path())?;
                child.cleanup_child(&file, &item.path(), &sub)?;
            } else {
                let part = c_component(&file)?;
                // SAFETY: unlinkat never follows the final component.
                if unsafe { libc::unlinkat(child.file.as_raw_fd(), part.as_ptr(), 0) } != 0 {
                    return Err(error(std::io::Error::last_os_error()));
                }
            }
        }
        let leaf = c_component(name)?;
        // SAFETY: the parent is pinned. Only an empty directory can be unlinked.
        if unsafe { libc::unlinkat(self.file.as_raw_fd(), leaf.as_ptr(), libc::AT_REMOVEDIR) } != 0 {
            return Err(error(std::io::Error::last_os_error()));
        }
        Ok(())
    }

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

    pub(crate) fn open_child_dir(
        &self,
        name: &OsStr,
        create: bool,
        _for_write: bool,
        missing_display: &Path,
    ) -> Result<PinnedDir, FsError> {
        let c_name = c_component(name)?;
        match self.open_child_dir_raw(&c_name, missing_display) {
            Ok(dir) => {
                if create {
                    // Observer-success durability handoff: if another writer just created this
                    // child via `mkdirat` and paused before syncing `self.file`, sync `self.file`
                    // before returning `dir` so any write published inside `dir` survives crash.
                    self.file
                        .sync_all()
                        .map_err(|err| FsError::Io(err.to_string()))?;
                }
                return Ok(dir);
            }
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
        // Sync the parent directory so the newly created managed child directory entry is durable
        // before any file is published inside it (including on an EEXIST creation race).
        self.file
            .sync_all()
            .map_err(|err| FsError::Io(err.to_string()))?;
        self.open_child_dir_raw(&c_name, missing_display)
    }

    pub(crate) fn open_regular_read(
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
    pub(crate) fn probe_existing_entry(&self, name: &OsStr) -> Result<Option<PreservedMeta>, FsError> {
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
        match classify_unix_stat_mode(
            mode_to_u32(st.st_mode),
            mode_to_u32(libc::S_IFMT),
            mode_to_u32(libc::S_IFLNK),
            mode_to_u32(libc::S_IFREG),
        ) {
            UnixEntryKind::Symlink => Err(FsError::Refused(
                "entry destination is a symbolic link".into(),
            )),
            UnixEntryKind::NonRegular => Err(FsError::Refused(
                "entry destination is not a regular file".into(),
            )),
            UnixEntryKind::Regular(mode) => Ok(Some(PreservedMeta {
                mode: u32_to_mode(mode),
            })),
        }
    }

    pub(crate) fn create_exclusive_temp(
        &self,
        name: &OsStr,
        preserved: Option<&PreservedMeta>,
    ) -> Result<Option<TempFile>, FsError> {
        let c_name = c_component(name)?;
        // Never briefly loosen group/other bits on restricted files while ensuring the fresh
        // temp inode is writable until `fchmod` applies the exact destination mode.
        let create_mode: libc::c_uint =
            compute_temp_create_mode(preserved.map(|meta| mode_to_u32(meta.mode)));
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

    pub(crate) fn cleanup_temp(&self, tmp: TempFile) {
        let TempFile { c_name, file } = tmp;
        drop(file);
        // SAFETY: `self.file` is open and `c_name` is a valid C string.
        let _ = unsafe { libc::unlinkat(self.file.as_raw_fd(), c_name.as_ptr(), 0) };
    }

    pub(crate) fn publish_temp(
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
        // Flush temp-file bytes and preserved mode bits before linking the target name so a
        // power loss cannot leave a zero-length or partial entry visible.
        if let Err(err) = tmp.file.sync_all() {
            self.cleanup_temp(tmp);
            return Err(FsError::Io(err.to_string()));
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
        // Sync the pinned directory entry so dependent publishes (such as `.rimecubin` before
        // `.rimekb` before `.rimeref`) preserve durable rename ordering across power loss.
        self.file
            .sync_all()
            .map_err(|err| FsError::Io(err.to_string()))
    }

    /// Completes the durable handoff when a publisher observes an already-matching regular file:
    /// syncs both the observed file descriptor and the pinned parent directory so a concurrent
    /// writer paused between `renameat` and directory `fsync` (or a retry after a prior sync
    /// failure) cannot leave an acknowledged publication lost across power loss.
    pub(crate) fn sync_observed_entry(&self, file: &std::fs::File) -> Result<(), FsError> {
        file.sync_all()
            .map_err(|err| FsError::Io(err.to_string()))?;
        self.file
            .sync_all()
            .map_err(|err| FsError::Io(err.to_string()))
    }
}
