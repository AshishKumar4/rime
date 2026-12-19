//! Windows self-relative DACL policy codec and `FILE_RENAME_INFORMATION_EX` payload packer.
//!
//! Compiled on Windows and under `#[cfg(test)]` on every host so Miri and unit tests exercise the
//! exact pointer alignment, offset arithmetic, and DACL inheritance/protection wire branches on
//! Linux as well as Windows.

use crate::FsError;

/// Packs a Windows `FILE_RENAME_INFO` / `FILE_RENAME_INFORMATION_EX` payload into a `usize`-aligned
/// word buffer.
#[repr(C)]
pub(crate) struct FileRenameInfoHeader {
    pub(crate) flags_or_replace: u32,
    pub(crate) root_directory: *mut std::ffi::c_void,
    pub(crate) file_name_length: u32,
    pub(crate) file_name: [u16; 1],
}

pub(crate) fn pack_rename_info_buffer(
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

pub(crate) const SECURITY_DESCRIPTOR_REVISION: u8 = 1;
pub(crate) const SE_DACL_PRESENT: u16 = 0x0004;
pub(crate) const SE_DACL_AUTO_INHERIT_REQ: u16 = 0x0100;
pub(crate) const SE_DACL_AUTO_INHERITED: u16 = 0x0400;
pub(crate) const SE_DACL_PROTECTED: u16 = 0x1000;
pub(crate) const SE_DACL_POLICY_CONTROL_MASK: u16 = SE_DACL_PROTECTED | SE_DACL_AUTO_INHERITED;
pub(crate) const SE_SELF_RELATIVE: u16 = 0x8000;
pub(crate) const ACE_FLAG_INHERITED_ACE: u8 = 0x10;

pub(crate) struct ParsedSelfRelativeDacl<'a> {
    pub(crate) control: u16,
    pub(crate) acl_revision: u8,
    pub(crate) aces: Option<Vec<&'a [u8]>>,
}

/// Validates and parses a Windows self-relative `SECURITY_DESCRIPTOR` carrying a DACL.
pub(crate) fn parse_self_relative_dacl(bytes: &[u8]) -> Result<ParsedSelfRelativeDacl<'_>, FsError> {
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

/// Packs a `usize`-aligned self-relative `SECURITY_DESCRIPTOR` containing only a DACL (no owner/
/// group/SACL) with the given `control` word and optional `(acl_revision, aces)` list.
pub(crate) fn build_self_relative_dacl_words(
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
pub(crate) fn prepare_creation_dacl_sd(dest_sd_bytes: &[u8]) -> Result<CreationDaclPlan, FsError> {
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
pub(crate) fn dacl_policy_matches(expected_sd: &[u8], actual_sd: &[u8]) -> Result<bool, FsError> {
    let exp = parse_self_relative_dacl(expected_sd)?;
    let act = parse_self_relative_dacl(actual_sd)?;
    if (exp.control & SE_DACL_POLICY_CONTROL_MASK) != (act.control & SE_DACL_POLICY_CONTROL_MASK) {
        return Ok(false);
    }
    Ok(exp.aces == act.aces)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            (
                hdr.flags_or_replace,
                hdr.root_directory,
                hdr.file_name_length,
                out,
            )
        };
        assert_eq!(flags, 3);
        assert_eq!(root, fake_handle);
        assert_eq!(len as usize, target_utf16.len() * 2);
        assert_eq!(copied, target_utf16);
    }
}
