//! Windows self-relative DACL policy codec and `FILE_RENAME_INFORMATION_EX` payload packer.
//!
//! Compiled on Windows and under `#[cfg(test)]` on every host so Miri and unit tests exercise the
//! exact pointer alignment, offset arithmetic, and DACL inheritance/protection wire branches on
//! Linux as well as Windows.

use crate::FsError;
#[cfg(test)]
use crate::fs_abi::{
    ACE_FLAG_INHERITED_ACE, FileRenameInfoHeader, SE_DACL_AUTO_INHERIT_REQ,
    SE_DACL_AUTO_INHERITED, SE_DACL_PRESENT, SE_DACL_PROTECTED, SE_SELF_RELATIVE,
    SECURITY_DESCRIPTOR_REVISION, serialize_self_relative_dacl_from_ranges,
};
use crate::fs_abi::{
    CreationDaclBytes, CreationDaclError, DaclWireError, DaclWordsError,
    dacl_policy_controls_equal, parse_dacl_ranges, prepare_creation_dacl_bytes,
};

pub(crate) fn pack_rename_info_buffer(
    root_directory: *mut std::ffi::c_void,
    target_utf16: &[u16],
    flags_or_replace: u32,
) -> Result<(Vec<usize>, usize), FsError> {
    crate::fs_abi::pack_rename_info_buffer(
        root_directory.cast::<u8>(),
        target_utf16,
        flags_or_replace,
    )
    .map_err(|_| FsError::Refused("rename target name exceeds NT buffer limits".into()))
}

pub(crate) struct ParsedSelfRelativeDacl<'a> {
    pub(crate) control: u16,
    #[cfg(all(windows, test))]
    pub(crate) acl_revision: u8,
    pub(crate) aces: Option<Vec<&'a [u8]>>,
}

fn map_dacl_wire_error(err: DaclWireError) -> FsError {
    match err {
        DaclWireError::HeaderTooShort => FsError::Io(
            "destination security descriptor shorter than self-relative header".into(),
        ),
        DaclWireError::UnsupportedRevision(rev) => {
            FsError::Io(format!("unsupported destination security descriptor revision {rev}"))
        }
        DaclWireError::NotSelfRelativeWithDacl => FsError::Io(
            "destination security descriptor is not self-relative with a DACL".into(),
        ),
        DaclWireError::DaclHeaderOverflow => {
            FsError::Io("destination DACL header offset overflow".into())
        }
        DaclWireError::DaclHeaderOutOfBounds => {
            FsError::Io("destination DACL header out of bounds".into())
        }
        DaclWireError::DaclSizeOverflow => FsError::Io("destination DACL size overflow".into()),
        DaclWireError::DaclOutOfBounds => FsError::Io("destination DACL out of bounds".into()),
        DaclWireError::AceHeaderOverflow => {
            FsError::Io("destination DACL ACE header overflow".into())
        }
        DaclWireError::AceHeaderOutOfBounds => {
            FsError::Io("destination DACL ACE header out of bounds".into())
        }
        DaclWireError::AceSizeOverflow => FsError::Io("destination DACL ACE size overflow".into()),
        DaclWireError::AceOutOfBounds => FsError::Io("destination DACL ACE out of bounds".into()),
    }
}

/// Validates and parses a Windows self-relative `SECURITY_DESCRIPTOR` carrying a DACL.
pub(crate) fn parse_self_relative_dacl(bytes: &[u8]) -> Result<ParsedSelfRelativeDacl<'_>, FsError> {
    let parsed = parse_dacl_ranges(bytes).map_err(map_dacl_wire_error)?;
    let aces = parsed
        .aces
        .map(|ranges| ranges.into_iter().map(|(s, e)| &bytes[s..e]).collect());
    Ok(ParsedSelfRelativeDacl {
        control: parsed.control,
        #[cfg(all(windows, test))]
        acl_revision: parsed.acl_revision,
        aces,
    })
}

/// Strategy for initializing a Windows temporary replacement file's DACL at `NtCreateFile` time so
/// both effective access AND parent inheritance/protection semantics match the destination file.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CreationDaclPlan {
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

/// Packs an arbitrary byte slice into a zero-padded `usize`-aligned word vector in native-endian
/// memory layout with zero `unsafe`.
fn pack_bytes_to_aligned_words(bytes: &[u8]) -> Vec<usize> {
    let word_bytes = std::mem::size_of::<usize>();
    let mut words = Vec::with_capacity(bytes.len().div_ceil(word_bytes));
    for chunk in bytes.chunks(word_bytes) {
        let mut word_buf = [0u8; std::mem::size_of::<usize>()];
        word_buf[..chunk.len()].copy_from_slice(chunk);
        words.push(usize::from_ne_bytes(word_buf));
    }
    words
}

fn map_dacl_words_error(err: DaclWordsError) -> FsError {
    match err {
        DaclWordsError::AceCountOverflow => {
            FsError::Io("destination DACL ACE count exceeds u16::MAX".into())
        }
        DaclWordsError::AclSizeOverflow => FsError::Io("destination DACL size overflow".into()),
        DaclWordsError::AclExceedsU16 => {
            FsError::Io("destination DACL exceeds u16::MAX bytes".into())
        }
        DaclWordsError::TotalSizeOverflow => FsError::Io("destination SD size overflow".into()),
        DaclWordsError::RangeOutOfBounds => FsError::Io("destination DACL ACE range out of bounds".into()),
    }
}

/// Computes the birth-time creation DACL plan for a Windows replacement file from the destination
/// file's queried self-relative DACL WITHOUT converting an inheriting destination into a
/// `SE_DACL_PROTECTED` file or changing its durable `SE_DACL_AUTO_INHERITED` policy.
pub(crate) fn prepare_creation_dacl_sd(dest_sd_bytes: &[u8]) -> Result<CreationDaclPlan, FsError> {
    match prepare_creation_dacl_bytes(dest_sd_bytes) {
        Ok(CreationDaclBytes::InheritParent) => Ok(CreationDaclPlan::InheritParent),
        Ok(CreationDaclBytes::ExplicitSd(bytes)) => {
            Ok(CreationDaclPlan::ExplicitSd(pack_bytes_to_aligned_words(&bytes)))
        }
        Err(CreationDaclError::Wire(err)) => Err(map_dacl_wire_error(err)),
        Err(CreationDaclError::Serialize(err)) => Err(map_dacl_words_error(err)),
    }
}

/// Verifies that a newly created 0-byte replacement file's actual NTFS DACL matches the
/// destination file's DACL in BOTH effective access (every ACE type/flags/mask/SID in order,
/// including `ACE_FLAG_INHERITED_ACE`) AND durable propagation-policy control flags
/// (`SE_DACL_PROTECTED | SE_DACL_AUTO_INHERITED`, excluding transient request bits).
///
/// Called BEFORE any payload byte is written to the replacement file so any mismatch (such as a
/// destination carrying stale inherited ACEs or differing auto-inheritance state) fails closed
/// with zero data exposure and leaves the destination untouched.
pub(crate) fn dacl_policy_matches(expected_sd: &[u8], actual_sd: &[u8]) -> Result<bool, FsError> {
    let exp = parse_self_relative_dacl(expected_sd)?;
    let act = parse_self_relative_dacl(actual_sd)?;
    if !dacl_policy_controls_equal(exp.control, act.control) {
        return Ok(false);
    }
    Ok(exp.aces == act.aces)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_sd(control: u16, aces: &[&[u8]]) -> Vec<u8> {
        let mut src = Vec::new();
        let mut ranges = Vec::with_capacity(aces.len());
        for ace in aces {
            let start = src.len();
            src.extend_from_slice(ace);
            ranges.push((start, src.len()));
        }
        serialize_self_relative_dacl_from_ranges(control, 2, &src, Some(&ranges)).unwrap()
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
        let sid_a = [
            0x01u8, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x07, 0x00, 0x00, 0x00,
        ];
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
        let legacy_unprotected =
            make_test_sd(SE_SELF_RELATIVE | SE_DACL_PRESENT, &[&explicit_ace]);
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
        use std::path::Path;
        use std::ptr::null_mut;

        use crate::{platform, read_regular_under, tests::test_root, write_atomic_under};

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
        let (buf, payload_bytes) =
            pack_rename_info_buffer(fake_handle, &target_utf16, 3).unwrap();
        let name_offset = std::mem::offset_of!(FileRenameInfoHeader, file_name);
        let root_offset = std::mem::offset_of!(FileRenameInfoHeader, root_directory);
        assert_eq!(payload_bytes, name_offset + target_utf16.len() * 2);
        assert!(buf.len() * std::mem::size_of::<usize>() >= payload_bytes);
        // Reading every `usize` word (especially `buf[0]`, which spans `flags_or_replace` plus
        // bytes `4..root_offset` padding on 64-bit targets) and the full raw byte buffer directly
        // catches uninitialized padding UB under Miri.
        let first_word = buf[0];
        if cfg!(target_endian = "little") {
            assert_eq!(first_word, 3usize);
        }
        for &word in &buf {
            std::hint::black_box(word);
        }
        // SAFETY: `buf` is fully initialized (zero-initialized before per-field writes) for
        // `buf.len() * size_of::<usize>()` bytes.
        let (flags, root, len, copied) = unsafe {
            let base = buf.as_ptr().cast::<u8>();
            let full_bytes =
                std::slice::from_raw_parts(base, buf.len() * std::mem::size_of::<usize>());
            assert!(
                full_bytes[4..root_offset].iter().all(|&b| b == 0),
                "header padding bytes 4..{root_offset} must stay zero-initialized"
            );
            assert!(
                full_bytes[payload_bytes..].iter().all(|&b| b == 0),
                "trailing alignment padding bytes must stay zero-initialized"
            );
            let hdr = std::ptr::read(base.cast::<FileRenameInfoHeader>());
            let mut out = vec![0u16; target_utf16.len()];
            std::ptr::copy_nonoverlapping(
                base.add(name_offset),
                out.as_mut_ptr().cast::<u8>(),
                target_utf16.len() * 2,
            );
            (
                hdr.flags_or_replace,
                hdr.root_directory.cast::<std::ffi::c_void>(),
                hdr.file_name_length,
                out,
            )
        };
        assert_eq!(flags, 3);
        assert_eq!(root, fake_handle);
        assert_eq!(len as usize, target_utf16.len() * 2);
        assert_eq!(copied, target_utf16);

        // Also check short (empty) target name where `payload_bytes == size_of::<FileRenameInfoHeader>()`
        // and trailing header bytes after `file_name` stay zero-initialized.
        let (empty_buf, empty_payload) = pack_rename_info_buffer(fake_handle, &[], 1).unwrap();
        assert_eq!(empty_payload, std::mem::size_of::<FileRenameInfoHeader>());
        for &word in &empty_buf {
            std::hint::black_box(word);
        }
        // SAFETY: `empty_buf` is fully initialized across all `empty_buf.len() * size_of::<usize>()` bytes.
        let empty_bytes = unsafe {
            std::slice::from_raw_parts(
                empty_buf.as_ptr().cast::<u8>(),
                empty_buf.len() * std::mem::size_of::<usize>(),
            )
        };
        assert!(empty_bytes[4..root_offset].iter().all(|&b| b == 0));
        assert!(empty_bytes[name_offset..].iter().all(|&b| b == 0));
    }
}
