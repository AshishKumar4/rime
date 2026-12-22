//! Windows NT handle-relative (`NtCreateFile`/`NtQuerySecurityObject`/`NtSetInformationFile`)
//! confined filesystem adapter preserving destination DACLs and inheritance policy.

use std::ffi::{OsStr, c_void};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::path::Path;
use std::ptr::null_mut;

use crate::FsError;
use crate::dacl::{
    CreationDaclPlan, dacl_policy_matches, pack_rename_info_buffer, prepare_creation_dacl_sd,
};
use crate::fs_abi::validate_windows_utf16_component;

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
const STATUS_FILE_DELETED: i32 = 0xC000_0123_u32 as i32;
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

pub(crate) struct PinnedDir {
    file: std::fs::File,
}

pub(crate) struct PreservedMeta {
    /// Raw queried self-relative DACL bytes of the existing destination file (preserving
    /// original `SE_DACL_PROTECTED`, `SE_DACL_AUTO_INHERITED`, and `ACE_FLAG_INHERITED_ACE`).
    raw_sd: Vec<u8>,
    /// Birth-time creation plan for `NtCreateFile` (`InheritParent` or explicit SD).
    creation_plan: CreationDaclPlan,
}

pub(crate) struct TempFile {
    file: std::fs::File,
}

impl TempFile {
    pub(crate) fn file_mut(&mut self) -> &mut std::fs::File {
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
    if validate_windows_utf16_component(&units).is_none() {
        return Err(FsError::Refused("entry path has invalid file name".into()));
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

pub(crate) fn pin_dir_root(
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

struct NtOpenSpec {
    desired_access: u32,
    file_attributes: u32,
    share_access: u32,
    create_disposition: u32,
    create_options: u32,
    security_descriptor: *mut c_void,
}

fn nt_open_relative(
    dir: &std::fs::File,
    name_utf16: &mut [u16],
    spec: NtOpenSpec,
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
        security_descriptor: spec.security_descriptor,
        security_quality_of_service: null_mut(),
    };
    let mut iosb = IoStatusBlock {
        status_or_ptr: null_mut(),
        information: 0,
    };
    let mut handle: *mut c_void = null_mut();
    let status = loop {
        // SAFETY: `dir` is a live directory handle, `ustr` borrows `name_utf16` through the call,
        // and `oa`/`iosb`/`handle` are aligned stack structs; on success `handle` is owned by `File`.
        let status = unsafe {
            NtCreateFile(
                &mut handle,
                spec.desired_access,
                &mut oa,
                &mut iosb,
                null_mut(),
                spec.file_attributes,
                spec.share_access,
                spec.create_disposition,
                spec.create_options,
                null_mut(),
                0,
            )
        };
        // The file this name led to was replaced or removed before it was open. Looked up again, the
        // name leads to the file in its place, or to none; each turn is another publisher's work done.
        if status != STATUS_FILE_DELETED {
            break status;
        }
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

pub(crate) fn nt_query_raw_dacl_sd(file: &std::fs::File) -> Result<Vec<u8>, FsError> {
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
    let sd_bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), byte_len) };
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
    let Ok((buf, payload_bytes)) =
        pack_rename_info_buffer(dir.as_raw_handle(), target_utf16, flags_or_replace)
    else {
        return STATUS_INVALID_PARAMETER;
    };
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
    pub(crate) fn open_child_dir(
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
            NtOpenSpec {
                desired_access: dir_access(for_write),
                file_attributes: FILE_ATTRIBUTE_DIRECTORY,
                share_access: share,
                create_disposition: FILE_OPEN,
                create_options: opts,
                security_descriptor: null_mut(),
            },
        ) {
            Ok(dir) => dir,
            Err(STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND) if create => {
                let parent_for_create = nt_open_relative(
                    &self.file,
                    &mut [],
                    NtOpenSpec {
                        desired_access: FILE_TRAVERSE
                            | FILE_READ_ATTRIBUTES
                            | FILE_ADD_SUBDIRECTORY
                            | SYNCHRONIZE,
                        file_attributes: FILE_ATTRIBUTE_DIRECTORY,
                        share_access: share,
                        create_disposition: FILE_OPEN,
                        create_options: opts,
                        security_descriptor: null_mut(),
                    },
                )
                .map_err(|status| FsError::Io(nt_status_message(status)))?;
                match nt_open_relative(
                    &parent_for_create,
                    &mut name_utf16,
                    NtOpenSpec {
                        desired_access: dir_access(for_write),
                        file_attributes: FILE_ATTRIBUTE_DIRECTORY,
                        share_access: share,
                        create_disposition: FILE_OPEN_IF,
                        create_options: opts,
                        security_descriptor: null_mut(),
                    },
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

    pub(crate) fn open_regular_read(
        &self,
        name: &OsStr,
        missing_display: &Path,
    ) -> Result<std::fs::File, FsError> {
        let mut name_utf16 = encode_single_utf16_component(name)?;
        let file = match nt_open_relative(
            &self.file,
            &mut name_utf16,
            NtOpenSpec {
                desired_access: FILE_GENERIC_READ | SYNCHRONIZE,
                file_attributes: FILE_ATTRIBUTE_NORMAL,
                share_access: FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                create_disposition: FILE_OPEN,
                create_options: FILE_OPEN_REPARSE_POINT
                    | FILE_NON_DIRECTORY_FILE
                    | FILE_SYNCHRONOUS_IO_NONALERT,
                security_descriptor: null_mut(),
            },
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
    pub(crate) fn probe_existing_entry(&self, name: &OsStr) -> Result<Option<PreservedMeta>, FsError> {
        let mut name_utf16 = encode_single_utf16_component(name)?;
        let existing = match nt_open_relative(
            &self.file,
            &mut name_utf16,
            NtOpenSpec {
                desired_access: READ_CONTROL | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                file_attributes: FILE_ATTRIBUTE_NORMAL,
                share_access: FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                create_disposition: FILE_OPEN,
                create_options: FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
                security_descriptor: null_mut(),
            },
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

    pub(crate) fn create_exclusive_temp(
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
            Some(CreationDaclPlan::ExplicitSd(words)) => words.as_ptr().cast_mut().cast::<c_void>(),
            Some(CreationDaclPlan::InheritParent) | None => null_mut(),
        };
        let file = match nt_open_relative(
            &self.file,
            &mut name_utf16,
            NtOpenSpec {
                desired_access: FILE_GENERIC_WRITE | READ_CONTROL | DELETE | SYNCHRONIZE,
                file_attributes: FILE_ATTRIBUTE_NORMAL,
                // Share READ and DELETE (never WRITE) so once `nt_rename_relative` publishes this
                // handle into the destination slot, concurrent readers and `POSIX_SEMANTICS`
                // atomic publishers do not hit `STATUS_SHARING_VIOLATION` before `drop(tmp.file)`.
                share_access: FILE_SHARE_READ | FILE_SHARE_DELETE,
                create_disposition: FILE_CREATE,
                create_options: FILE_OPEN_REPARSE_POINT
                    | FILE_NON_DIRECTORY_FILE
                    | FILE_SYNCHRONOUS_IO_NONALERT,
                security_descriptor: sd_ptr,
            },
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

    pub(crate) fn cleanup_temp(&self, tmp: TempFile) {
        nt_mark_delete_on_close(&tmp.file);
        drop(tmp.file);
    }

    pub(crate) fn publish_temp(
        &self,
        tmp: TempFile,
        target: &OsStr,
        _preserved: Option<&PreservedMeta>,
    ) -> Result<(), FsError> {
        let target_utf16 = encode_single_utf16_component(target)?;
        if let Err(err) = tmp.file.sync_all() {
            self.cleanup_temp(tmp);
            return Err(FsError::Io(err.to_string()));
        }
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

    /// On Windows, `publish_temp` already calls `FlushFileBuffers` (`sync_all`) on the temp handle
    /// before the journaled NTFS handle-relative rename, and `FlushFileBuffers` on a read-only file
    /// or unprivileged directory handle returns `ERROR_ACCESS_DENIED`.
    pub(crate) fn sync_observed_entry(&self, _file: &std::fs::File) -> Result<(), FsError> {
        Ok(())
    }
}
