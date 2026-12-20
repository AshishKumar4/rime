//! Formally verified (Verus unbounded SMT) filesystem boundary validation, mode/read planning,
//! Windows `FILE_RENAME_INFORMATION_EX` packing, and self-relative DACL wire/policy verification
//! for `rime-fs`.
//!
//! Compiled directly by Cargo (under `#[cfg(not(verus_keep_ghost))]`) AND verified directly by
//! Verus (`rust/verus/rime_fs_abi.rs`, under `#[cfg(verus_keep_ghost)]`) with zero shadow models.
//! Every callable function is total (no Cargo-erased panicking preconditions).
//!
//! Verified scope:
//! 1. Single-component path confinement predicates for Unix byte names (`validate_unix_component_bytes`),
//!    Windows UTF-16 names (`validate_windows_utf16_component`, proving lossless `UnicodeString`
//!    `u16` byte-length encoding), and `PrivateTempDir` ASCII prefixes (`validate_temp_dir_prefix`).
//! 2. Unix `fstatat` entry classification (`classify_unix_stat_mode`) and non-widening temporary
//!    file creation mode calculation (`compute_temp_create_mode`).
//! 3. Bounded regular-file read planning (`plan_bounded_read`) and in-bounds streaming byte
//!    comparison chunk steps (`next_compare_chunk`).
//! 4. End-to-end Windows `FILE_RENAME_INFORMATION_EX` allocation and per-field raw write
//!    (`pack_rename_info_buffer`), preserving zero-initialized `#[repr(C)]` padding bytes and
//!    binding live `Vec<usize>` capacity and `&[u16]` copy length to the narrow audited
//!    `write_rename_info_raw` primitive in `rust/verus/TRUST_SURFACE.json`.
//! 5. Byte-connected Windows self-relative `SECURITY_DESCRIPTOR` DACL parsing (`parse_dacl_ranges`),
//!    explicit-ACE detection (`dacl_has_explicit_ace`), end-to-end creation policy planning
//!    (`plan_creation_dacl_for_bytes`), ACE subsequence selection (`select_creation_ace_ranges`),
//!    safe zero-`unsafe` exact byte-for-byte DACL serialization
//!    (`serialize_self_relative_dacl_from_ranges`), unified end-to-end creation SD builder
//!    (`prepare_creation_dacl_bytes`), and durable policy flag equivalence
//!    (`dacl_policy_controls_equal`).
//!
//! Raw POSIX syscalls in `unix.rs` (`openat`/`mkdirat`/`fstatat`/`fchmod`/`renameat`/`unlinkat`)
//! and raw Windows NT syscalls in `windows.rs` (`NtCreateFile`/`NtQuerySecurityObject`/
//! `NtSetInformationFile`) remain outside Verus as explicitly documented OS syscall boundaries.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

#[cfg(not(verus_keep_ghost))]
macro_rules! proof_decl {
    ($($tt:tt)*) => {};
}

pub const SECURITY_DESCRIPTOR_REVISION: u8 = 1;
pub const SE_DACL_PRESENT: u16 = 0x0004;
pub const SE_DACL_AUTO_INHERIT_REQ: u16 = 0x0100;
pub const SE_DACL_AUTO_INHERITED: u16 = 0x0400;
pub const SE_DACL_PROTECTED: u16 = 0x1000;
pub const SE_DACL_POLICY_CONTROL_MASK: u16 = SE_DACL_PROTECTED | SE_DACL_AUTO_INHERITED;
pub const SE_SELF_RELATIVE: u16 = 0x8000;
pub const ACE_FLAG_INHERITED_ACE: u8 = 0x10;

pub const MAX_READ_INITIAL_CAP: usize = 64 * 1024;

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub spec const SPEC_SD_REVISION: u8 = 1;
    pub spec const SPEC_SE_DACL_PRESENT: u16 = 0x0004;
    pub spec const SPEC_SE_DACL_AUTO_INHERIT_REQ: u16 = 0x0100;
    pub spec const SPEC_SE_DACL_AUTO_INHERITED: u16 = 0x0400;
    pub spec const SPEC_SE_DACL_PROTECTED: u16 = 0x1000;
    pub spec const SPEC_SE_DACL_POLICY_CONTROL_MASK: u16 = 0x1400;
    pub spec const SPEC_SE_SELF_RELATIVE: u16 = 0x8000;
    pub spec const SPEC_ACE_FLAG_INHERITED_ACE: u8 = 0x10;
    pub spec const SPEC_MAX_READ_INITIAL_CAP: usize = 65_536;

    /// Layout constants for `FileRenameInfoHeader` (`size_of`, `offset_of!(file_name)`, `size_of::<usize>()`).
    pub uninterp spec fn rename_header_size_spec() -> usize;
    pub uninterp spec fn rename_name_offset_spec() -> usize;
    pub uninterp spec fn usize_word_bytes_spec() -> usize;
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_SD_REVISION))]
#[inline]
pub const fn sd_revision() -> u8 {
    1
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_SE_DACL_PRESENT))]
#[inline]
pub const fn se_dacl_present() -> u16 {
    0x0004
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_SE_DACL_AUTO_INHERIT_REQ))]
#[inline]
pub const fn se_dacl_auto_inherit_req() -> u16 {
    0x0100
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_SE_DACL_AUTO_INHERITED))]
#[inline]
pub const fn se_dacl_auto_inherited() -> u16 {
    0x0400
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_SE_DACL_PROTECTED))]
#[inline]
pub const fn se_dacl_protected() -> u16 {
    0x1000
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_SE_DACL_POLICY_CONTROL_MASK))]
#[inline]
pub const fn se_dacl_policy_control_mask() -> u16 {
    0x1400
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_SE_SELF_RELATIVE))]
#[inline]
pub const fn se_self_relative() -> u16 {
    0x8000
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_ACE_FLAG_INHERITED_ACE))]
#[inline]
pub const fn ace_flag_inherited_ace() -> u8 {
    0x10
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_MAX_READ_INITIAL_CAP))]
#[inline]
pub const fn max_read_initial_cap() -> usize {
    65_536
}

/// Windows `FILE_RENAME_INFO` / `FILE_RENAME_INFORMATION_EX` C-layout header.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[repr(C)]
pub struct FileRenameInfoHeader {
    pub flags_or_replace: u32,
    pub root_directory: *mut u8,
    pub file_name_length: u32,
    pub file_name: [u16; 1],
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnixEntryKind {
    Regular(u32),
    Symlink,
    NonRegular,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundedReadPlan {
    pub initial_cap: usize,
    pub read_cap: u64,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenameBufferPlan {
    pub name_bytes: u32,
    pub payload_bytes: usize,
    pub word_len: usize,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenameBufferError;

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DaclWireError {
    HeaderTooShort,
    UnsupportedRevision(u8),
    NotSelfRelativeWithDacl,
    DaclHeaderOverflow,
    DaclHeaderOutOfBounds,
    DaclSizeOverflow,
    DaclOutOfBounds,
    AceHeaderOverflow,
    AceHeaderOutOfBounds,
    AceSizeOverflow,
    AceOutOfBounds,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedDaclRanges {
    pub control: u16,
    pub acl_revision: u8,
    pub aces: Option<Vec<(usize, usize)>>,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DaclWordsError {
    AceCountOverflow,
    AclSizeOverflow,
    AclExceedsU16,
    TotalSizeOverflow,
    RangeOutOfBounds,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreationDaclDecision {
    InheritParent,
    ExplicitControl {
        control: u16,
        keep_only_explicit: bool,
    },
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreationDaclBytes {
    InheritParent,
    ExplicitSd(Vec<u8>),
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreationDaclError {
    Wire(DaclWireError),
    Serialize(DaclWordsError),
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub open spec fn is_ascii_temp_prefix_byte_spec(b: u8) -> bool {
        (b'A' <= b && b <= b'Z')
            || (b'a' <= b && b <= b'z')
            || (b'0' <= b && b <= b'9')
            || b == b'-'
            || b == b'_'
    }

    pub open spec fn valid_temp_dir_prefix_spec(bytes: Seq<u8>) -> bool {
        bytes.len() > 0
            && (forall|i: int| 0 <= i < bytes.len() ==> is_ascii_temp_prefix_byte_spec(#[trigger] bytes[i]))
    }

    pub open spec fn valid_unix_component_spec(bytes: Seq<u8>) -> bool {
        bytes.len() > 0
            && !(bytes.len() == 1 && bytes[0] == b'.')
            && !(bytes.len() == 2 && bytes[0] == b'.' && bytes[1] == b'.')
            && (forall|i: int| 0 <= i < bytes.len() ==>
                #[trigger] bytes[i] != b'/' && bytes[i] != 0u8)
    }

    pub open spec fn valid_windows_utf16_component_spec(units: Seq<u16>) -> bool {
        units.len() > 0
            && !(units.len() == 1 && units[0] == 46u16)
            && !(units.len() == 2 && units[0] == 46u16 && units[1] == 46u16)
            && units.len() * 2 <= u16::MAX as int
            && (forall|i: int| 0 <= i < units.len() ==>
                #[trigger] units[i] != 0u16
                    && units[i] != 92u16
                    && units[i] != 47u16
                    && units[i] != 58u16)
    }

    pub open spec fn u16_le_spec(b0: u8, b1: u8) -> int {
        (b0 as int) + (b1 as int) * 256
    }

    pub open spec fn u32_le_spec(b0: u8, b1: u8, b2: u8, b3: u8) -> int {
        (b0 as int)
            + (b1 as int) * 256
            + (b2 as int) * 65536
            + (b3 as int) * 16777216
    }

    /// Exact byte-connected ACE range invariant tying every parsed `(start, end)` pair directly
    /// to the input descriptor bytes starting at `dacl_off + 8` and ending within `acl_end <= bytes.len()`.
    pub open spec fn valid_ace_ranges_for_bytes_spec(
        bytes: Seq<u8>,
        dacl_off: int,
        acl_end: int,
        ranges: Seq<(usize, usize)>,
    ) -> bool {
        20 <= dacl_off
            && dacl_off + 8 <= acl_end
            && acl_end <= bytes.len()
            && (ranges.len() > 0 ==> (ranges[0]).0 as int == dacl_off + 8)
            && (forall|i: int| 0 <= i < ranges.len() ==> {
                let s = (#[trigger] ranges[i]).0 as int;
                let e = (ranges[i]).1 as int;
                dacl_off + 8 <= s
                    && s + 4 <= e
                    && e <= acl_end
                    && e == s + u16_le_spec(bytes[s + 2], bytes[s + 3])
            })
            && (forall|i: int| 0 <= i < ranges.len() - 1 ==>
                (#[trigger] ranges[i]).1 as int == (ranges[i + 1]).0 as int)
    }

    pub proof fn lemma_extend_ace_ranges(
        bytes: Seq<u8>,
        dacl_off: int,
        pos: usize,
        next_pos: usize,
        old_ranges: Seq<(usize, usize)>,
        new_ranges: Seq<(usize, usize)>,
    )
        requires
            valid_ace_ranges_for_bytes_spec(bytes, dacl_off, pos as int, old_ranges),
            dacl_off + 8 <= pos as int,
            pos as int + 4 <= next_pos as int,
            next_pos as int <= bytes.len(),
            next_pos as int == pos as int + u16_le_spec(bytes[pos as int + 2], bytes[pos as int + 3]),
            old_ranges.len() == 0 ==> pos as int == dacl_off + 8,
            old_ranges.len() > 0 ==> (old_ranges[old_ranges.len() - 1]).1 == pos,
            new_ranges == old_ranges.push((pos, next_pos)),
        ensures
            valid_ace_ranges_for_bytes_spec(bytes, dacl_off, next_pos as int, new_ranges),
    {
        let n: int = old_ranges.len() as int;
        assert forall|j: int| 0 <= j < new_ranges.len() implies ({
            let s = (#[trigger] new_ranges[j]).0 as int;
            let e = (new_ranges[j]).1 as int;
            dacl_off + 8 <= s
                && s + 4 <= e
                && e <= next_pos as int
                && e == s + u16_le_spec(bytes[s + 2], bytes[s + 3])
        }) by {
            if j < n {
                assert(new_ranges[j] == old_ranges[j]);
            } else {
                assert(j == n);
                assert(new_ranges[n] == (pos, next_pos));
            }
        };
        assert forall|j: int| 0 <= j < new_ranges.len() - 1 implies
            (#[trigger] new_ranges[j]).1 as int == (new_ranges[j + 1]).0 as int
        by {
            if j < n - 1 {
                assert(new_ranges[j] == old_ranges[j]);
                assert(new_ranges[j + 1] == old_ranges[j + 1]);
            } else {
                assert(j == n - 1);
                assert(new_ranges[n - 1] == old_ranges[n - 1]);
                assert(new_ranges[n] == (pos, next_pos));
            }
        };
    }

    pub proof fn lemma_widen_ace_ranges_end(
        bytes: Seq<u8>,
        dacl_off: int,
        pos: int,
        acl_end: int,
        ranges: Seq<(usize, usize)>,
    )
        requires
            valid_ace_ranges_for_bytes_spec(bytes, dacl_off, pos, ranges),
            pos <= acl_end,
            acl_end <= bytes.len(),
        ensures
            valid_ace_ranges_for_bytes_spec(bytes, dacl_off, acl_end, ranges),
    {
        assert forall|j: int| 0 <= j < ranges.len() implies ({
            let s = (#[trigger] ranges[j]).0 as int;
            let e = (ranges[j]).1 as int;
            dacl_off + 8 <= s
                && s + 4 <= e
                && e <= acl_end
                && e == s + u16_le_spec(bytes[s + 2], bytes[s + 3])
        }) by {
            let e = (ranges[j]).1 as int;
            assert(e <= pos);
        };
    }

    pub open spec fn is_explicit_ace_at_spec(bytes: Seq<u8>, s: usize) -> bool {
        (s as int) + 1 < bytes.len()
            && (bytes[(s as int) + 1] & SPEC_ACE_FLAG_INHERITED_ACE) == 0u8
    }

    pub open spec fn has_explicit_ace_in_ranges_spec(
        bytes: Seq<u8>,
        ranges: Seq<(usize, usize)>,
    ) -> bool {
        exists|k: int| 0 <= k < ranges.len()
            && is_explicit_ace_at_spec(bytes, (#[trigger] ranges[k]).0)
    }

    /// Single shared byte-level parser contract reused by `parse_dacl_ranges`,
    /// `plan_creation_dacl_for_bytes`, and `prepare_creation_dacl_bytes`.
    pub open spec fn parsed_dacl_matches_bytes_spec(
        bytes: Seq<u8>,
        parsed: ParsedDaclRanges,
    ) -> bool {
        let dacl_off = u32_le_spec(bytes[16], bytes[17], bytes[18], bytes[19]);
        bytes.len() >= 20
            && bytes[0] == SPEC_SD_REVISION
            && parsed.control as int == u16_le_spec(bytes[2], bytes[3])
            && (parsed.control & SPEC_SE_SELF_RELATIVE) != 0
            && (parsed.control & SPEC_SE_DACL_PRESENT) != 0
            && (parsed.aces.is_none() <==> dacl_off == 0)
            && match parsed.aces {
                None => parsed.acl_revision == 0,
                Some(ranges) => {
                    let acl_size = u16_le_spec(bytes[dacl_off + 2], bytes[dacl_off + 3]);
                    let ace_count = u16_le_spec(bytes[dacl_off + 4], bytes[dacl_off + 5]);
                    20 <= dacl_off
                        && dacl_off + 8 <= bytes.len()
                        && parsed.acl_revision == bytes[dacl_off]
                        && 8 <= acl_size
                        && dacl_off + acl_size <= bytes.len()
                        && ranges@.len() == ace_count
                        && valid_ace_ranges_for_bytes_spec(
                            bytes,
                            dacl_off,
                            dacl_off + acl_size,
                            ranges@,
                        )
                }
            }
    }

    pub open spec fn all_ranges_in_bounds_spec(src: Seq<u8>, ranges: Seq<(usize, usize)>) -> bool {
        forall|i: int| 0 <= i < ranges.len() ==>
            (#[trigger] ranges[i]).0 <= (ranges[i]).1
                && (ranges[i]).1 as int <= src.len()
    }

    pub open spec fn filtered_ace_ranges_prefix(
        bytes: Seq<u8>,
        ranges: Seq<(usize, usize)>,
        keep_only_explicit: bool,
        n: int,
    ) -> Seq<(usize, usize)>
        decreases n,
    {
        if n <= 0 {
            Seq::empty()
        } else {
            let prev = filtered_ace_ranges_prefix(bytes, ranges, keep_only_explicit, n - 1);
            let r = ranges[n - 1];
            if !keep_only_explicit || is_explicit_ace_at_spec(bytes, r.0) {
                prev.push(r)
            } else {
                prev
            }
        }
    }

    pub open spec fn range_bytes_spec(src: Seq<u8>, r: (usize, usize)) -> Seq<u8> {
        src.subrange(r.0 as int, r.1 as int)
    }

    pub open spec fn sum_range_lens_prefix(ranges: Seq<(usize, usize)>, n: int) -> nat
        decreases n,
    {
        if n <= 0 {
            0nat
        } else {
            let r = ranges[n - 1];
            let len: nat = if r.0 <= r.1 { (r.1 - r.0) as nat } else { 0nat };
            sum_range_lens_prefix(ranges, n - 1) + len
        }
    }

    pub open spec fn concat_range_bytes_prefix(
        src: Seq<u8>,
        ranges: Seq<(usize, usize)>,
        n: int,
    ) -> Seq<u8>
        decreases n,
    {
        if n <= 0 {
            Seq::empty()
        } else {
            concat_range_bytes_prefix(src, ranges, n - 1) + range_bytes_spec(src, ranges[n - 1])
        }
    }

    pub open spec fn serialized_dacl_matches_ranges_spec(
        src: Seq<u8>,
        control: u16,
        acl_revision: u8,
        ranges: Option<Seq<(usize, usize)>>,
        out: Seq<u8>,
    ) -> bool {
        out.len() >= 20
            && out[0] == SPEC_SD_REVISION
            && out[1] == 0u8
            && u16_le_spec(out[2], out[3]) == control as int
            && (forall|k: int| 4 <= k < 16 ==> #[trigger] out[k] == 0u8)
            && match ranges {
                None =>
                    out.len() == 20
                        && u32_le_spec(out[16], out[17], out[18], out[19]) == 0,
                Some(list) => {
                    let expected_acl = 8 + sum_range_lens_prefix(list, list.len() as int);
                    all_ranges_in_bounds_spec(src, list)
                        && out.len() == 20 + expected_acl
                        && u32_le_spec(out[16], out[17], out[18], out[19]) == 20
                        && out[20] == acl_revision
                        && out[21] == 0u8
                        && u16_le_spec(out[22], out[23]) == expected_acl
                        && u16_le_spec(out[24], out[25]) == list.len()
                        && out[26] == 0u8
                        && out[27] == 0u8
                        && out.subrange(28, out.len() as int)
                            == concat_range_bytes_prefix(src, list, list.len() as int)
                }
            }
    }

    pub proof fn lemma_valid_ace_ranges_in_bounds(
        bytes: Seq<u8>,
        dacl_off: int,
        acl_end: int,
        ranges: Seq<(usize, usize)>,
    )
        requires
            valid_ace_ranges_for_bytes_spec(bytes, dacl_off, acl_end, ranges),
        ensures
            all_ranges_in_bounds_spec(bytes, ranges),
    {
        assert forall|i: int| 0 <= i < ranges.len() implies
            (#[trigger] ranges[i]).0 <= (ranges[i]).1
                && (ranges[i]).1 as int <= bytes.len()
        by {
            let s = (ranges[i]).0 as int;
            let e = (ranges[i]).1 as int;
            assert(s + 4 <= e && e <= acl_end && acl_end <= bytes.len());
        };
    }

    pub proof fn lemma_filtered_all_is_identity(
        bytes: Seq<u8>,
        ranges: Seq<(usize, usize)>,
        n: int,
    )
        requires
            0 <= n <= ranges.len(),
        ensures
            filtered_ace_ranges_prefix(bytes, ranges, false, n) =~= ranges.subrange(0, n),
        decreases n,
    {
        if n > 0 {
            lemma_filtered_all_is_identity(bytes, ranges, n - 1);
            assert(filtered_ace_ranges_prefix(bytes, ranges, false, n)
                == filtered_ace_ranges_prefix(bytes, ranges, false, n - 1).push(ranges[n - 1]));
            assert(ranges.subrange(0, n - 1).push(ranges[n - 1]) =~= ranges.subrange(0, n));
        }
    }

    pub proof fn lemma_filtered_properties(
        bytes: Seq<u8>,
        ranges: Seq<(usize, usize)>,
        keep_only_explicit: bool,
        n: int,
    )
        requires
            0 <= n <= ranges.len(),
            all_ranges_in_bounds_spec(bytes, ranges),
        ensures
            all_ranges_in_bounds_spec(
                bytes,
                filtered_ace_ranges_prefix(bytes, ranges, keep_only_explicit, n),
            ),
            keep_only_explicit ==> (forall|k: int|
                0 <= k < filtered_ace_ranges_prefix(bytes, ranges, true, n).len() ==>
                    is_explicit_ace_at_spec(
                        bytes,
                        (#[trigger] filtered_ace_ranges_prefix(bytes, ranges, true, n)[k]).0,
                    )),
        decreases n,
    {
        if n > 0 {
            lemma_filtered_properties(bytes, ranges, keep_only_explicit, n - 1);
            let prev = filtered_ace_ranges_prefix(bytes, ranges, keep_only_explicit, n - 1);
            let cur = filtered_ace_ranges_prefix(bytes, ranges, keep_only_explicit, n);
            let r = ranges[n - 1];
            if !keep_only_explicit || is_explicit_ace_at_spec(bytes, r.0) {
                assert(cur == prev.push(r));
                assert forall|i: int| 0 <= i < cur.len() implies
                    (#[trigger] cur[i]).0 <= (cur[i]).1 && (cur[i]).1 as int <= bytes.len()
                by {
                    if i < prev.len() {
                        assert(cur[i] == prev[i]);
                    } else {
                        assert(cur[i] == r);
                    }
                };
                if keep_only_explicit {
                    assert forall|k: int| 0 <= k < cur.len() implies
                        is_explicit_ace_at_spec(bytes, (#[trigger] cur[k]).0)
                    by {
                        if k < prev.len() {
                            assert(cur[k] == prev[k]);
                        } else {
                            assert(cur[k] == r);
                        }
                    };
                }
            }
        }
    }

    pub proof fn lemma_filtered_nonempty_if_explicit(
        bytes: Seq<u8>,
        ranges: Seq<(usize, usize)>,
        n: int,
        witness: int,
    )
        requires
            0 <= witness < n <= ranges.len(),
            is_explicit_ace_at_spec(bytes, ranges[witness].0),
        ensures
            filtered_ace_ranges_prefix(bytes, ranges, true, n).len() > 0,
        decreases n,
    {
        if witness == n - 1 {
            let prev = filtered_ace_ranges_prefix(bytes, ranges, true, n - 1);
            assert(filtered_ace_ranges_prefix(bytes, ranges, true, n) == prev.push(ranges[witness]));
        } else {
            lemma_filtered_nonempty_if_explicit(bytes, ranges, n - 1, witness);
        }
    }

    pub open spec fn creation_policy_matches_control_spec(
        dest_control: u16,
        has_dacl: bool,
        has_explicit_aces: bool,
        decision: CreationDaclDecision,
    ) -> bool {
        let is_prot = (dest_control & SPEC_SE_DACL_PROTECTED) != 0;
        let is_auto = (dest_control & SPEC_SE_DACL_AUTO_INHERITED) != 0;
        match decision {
            CreationDaclDecision::InheritParent =>
                has_dacl && !is_prot && is_auto && !has_explicit_aces,
            CreationDaclDecision::ExplicitControl { control, keep_only_explicit } =>
                (control & SPEC_SE_SELF_RELATIVE) != 0
                    && (control & SPEC_SE_DACL_PRESENT) != 0
                    && (((control & SPEC_SE_DACL_PROTECTED) != 0) == is_prot)
                    && (if !has_dacl {
                        !keep_only_explicit
                            && (((control & SPEC_SE_DACL_AUTO_INHERIT_REQ) != 0) == is_auto)
                    } else if is_prot {
                        !keep_only_explicit
                            && (((control & SPEC_SE_DACL_AUTO_INHERIT_REQ) != 0) == is_auto)
                    } else if !is_auto {
                        !keep_only_explicit
                            && (control & SPEC_SE_DACL_AUTO_INHERIT_REQ) == 0
                    } else {
                        has_explicit_aces
                            && keep_only_explicit
                            && (control & SPEC_SE_DACL_AUTO_INHERIT_REQ) != 0
                    }),
        }
    }

    pub proof fn lemma_mode_mask_bounds(m: u32)
        ensures
            (m & 0o777u32) <= 0o777u32,
            (((m & 0o777u32) | 0o200u32) <= 0o777u32),
            ((((m & 0o777u32) | 0o200u32) & 0o200u32) == 0o200u32),
            ((((m & 0o777u32) | 0o200u32) & 0o077u32) == (m & 0o077u32)),
            (0o666u32 <= 0o777u32),
            ((0o666u32 & 0o200u32) == 0o200u32),
    {
        assert(
            (m & 0o777u32) <= 0o777u32
                && (((m & 0o777u32) | 0o200u32) <= 0o777u32)
                && ((((m & 0o777u32) | 0o200u32) & 0o200u32) == 0o200u32)
                && ((((m & 0o777u32) | 0o200u32) & 0o077u32) == (m & 0o077u32))
                && (0o666u32 <= 0o777u32)
                && ((0o666u32 & 0o200u32) == 0o200u32)
        ) by (bit_vector);
    }

    pub proof fn lemma_div_ceil_covers(payload: int, word_size: int, q: int, rem: int, word_len: int)
        requires
            payload >= 0,
            word_size > 0,
            q == payload / word_size,
            rem == payload % word_size,
            word_len == (if rem == 0 { q } else { q + 1 }),
        ensures
            payload <= word_len * word_size,
            word_len * word_size < payload + word_size,
    {
        assert(payload == q * word_size + rem && 0 <= rem && rem < word_size) by (nonlinear_arith)
            requires
                payload >= 0,
                word_size > 0,
                q == payload / word_size,
                rem == payload % word_size;
        if rem == 0 {
            assert(word_len * word_size == payload) by (nonlinear_arith)
                requires
                    word_len == q,
                    payload == q * word_size + rem,
                    rem == 0;
        } else {
            assert(word_len * word_size == q * word_size + word_size) by (nonlinear_arith)
                requires
                    word_len == q + 1;
        }
    }

    pub proof fn lemma_dacl_control_bits(is_protected: bool, is_auto_inherited: bool)
        ensures
            ({
                let auto_req: u16 = if is_auto_inherited { 0x0100u16 } else { 0u16 };
                let prot_bit: u16 = if is_protected { 0x1000u16 } else { 0u16 };
                let c_null: u16 = 0x8000u16 | 0x0004u16 | prot_bit | auto_req;
                let c_prot: u16 = 0x8000u16 | 0x0004u16 | 0x1000u16 | auto_req;
                let c_legacy: u16 = 0x8000u16 | 0x0004u16;
                let c_mixed: u16 = 0x8000u16 | 0x0004u16 | 0x0100u16;
                ((c_null & 0x8000u16) != 0)
                    && ((c_null & 0x0004u16) != 0)
                    && (((c_null & 0x1000u16) != 0) == is_protected)
                    && (((c_null & 0x0100u16) != 0) == is_auto_inherited)
                    && ((c_prot & 0x8000u16) != 0)
                    && ((c_prot & 0x0004u16) != 0)
                    && ((c_prot & 0x1000u16) != 0)
                    && (((c_prot & 0x0100u16) != 0) == is_auto_inherited)
                    && ((c_legacy & 0x8000u16) != 0)
                    && ((c_legacy & 0x0004u16) != 0)
                    && ((c_legacy & 0x1000u16) == 0)
                    && ((c_legacy & 0x0100u16) == 0)
                    && ((c_mixed & 0x8000u16) != 0)
                    && ((c_mixed & 0x0004u16) != 0)
                    && ((c_mixed & 0x1000u16) == 0)
                    && ((c_mixed & 0x0100u16) != 0)
            }),
    {
        let auto_req: u16 = if is_auto_inherited { 0x0100u16 } else { 0u16 };
        let prot_bit: u16 = if is_protected { 0x1000u16 } else { 0u16 };
        let c_null: u16 = 0x8000u16 | 0x0004u16 | prot_bit | auto_req;
        let c_prot: u16 = 0x8000u16 | 0x0004u16 | 0x1000u16 | auto_req;
        let c_legacy: u16 = 0x8000u16 | 0x0004u16;
        let c_mixed: u16 = 0x8000u16 | 0x0004u16 | 0x0100u16;
        assert(
            ((c_null & 0x8000u16) != 0)
                && ((c_null & 0x0004u16) != 0)
                && (((c_null & 0x1000u16) != 0) == (prot_bit != 0u16))
                && (((c_null & 0x0100u16) != 0) == (auto_req != 0u16))
                && ((c_prot & 0x8000u16) != 0)
                && ((c_prot & 0x0004u16) != 0)
                && ((c_prot & 0x1000u16) != 0)
                && (((c_prot & 0x0100u16) != 0) == (auto_req != 0u16))
                && ((c_legacy & 0x8000u16) != 0)
                && ((c_legacy & 0x0004u16) != 0)
                && ((c_legacy & 0x1000u16) == 0)
                && ((c_legacy & 0x0100u16) == 0)
                && ((c_mixed & 0x8000u16) != 0)
                && ((c_mixed & 0x0004u16) != 0)
                && ((c_mixed & 0x1000u16) == 0)
                && ((c_mixed & 0x0100u16) != 0)
        ) by (bit_vector)
            requires
                auto_req == 0x0100u16 || auto_req == 0u16,
                prot_bit == 0x1000u16 || prot_bit == 0u16,
                c_null == (0x8000u16 | 0x0004u16 | prot_bit | auto_req),
                c_prot == (0x8000u16 | 0x0004u16 | 0x1000u16 | auto_req),
                c_legacy == (0x8000u16 | 0x0004u16),
                c_mixed == (0x8000u16 | 0x0004u16 | 0x0100u16);
    }

    pub proof fn lemma_policy_mask_ignores_transient_req(ctrl: u16)
        ensures
            ((ctrl | 0x0100u16) & 0x1400u16) == (ctrl & 0x1400u16),
            ((ctrl ^ 0x1000u16) & 0x1400u16) != (ctrl & 0x1400u16),
            ((ctrl ^ 0x0400u16) & 0x1400u16) != (ctrl & 0x1400u16),
    {
        assert(
            ((ctrl | 0x0100u16) & 0x1400u16) == (ctrl & 0x1400u16)
                && ((ctrl ^ 0x1000u16) & 0x1400u16) != (ctrl & 0x1400u16)
                && ((ctrl ^ 0x0400u16) & 0x1400u16) != (ctrl & 0x1400u16)
        ) by (bit_vector);
    }

    pub proof fn lemma_u16_le_roundtrip(v: u16)
        ensures
            u16_le_spec((v & 0xffu16) as u8, (v >> 8) as u8) == v as int,
    {
        let lo = (v & 0xffu16) as u8;
        let hi = (v >> 8) as u8;
        assert(
            (lo as u16) + (hi as u16) * 256u16 == v
                && (lo as u16) <= 255u16
                && (hi as u16) <= 255u16
        ) by (bit_vector)
            requires
                lo == (v & 0xffu16) as u8,
                hi == (v >> 8) as u8;
    }

    pub proof fn lemma_temp_prefix_is_valid_unix_component(bytes: Seq<u8>)
        requires
            valid_temp_dir_prefix_spec(bytes),
        ensures
            valid_unix_component_spec(bytes),
    {
        assert(bytes.len() > 0);
        assert(is_ascii_temp_prefix_byte_spec(bytes[0]));
        assert(bytes[0] != b'.');
        assert(forall|i: int| 0 <= i < bytes.len() ==> {
            is_ascii_temp_prefix_byte_spec(#[trigger] bytes[i])
                ==> (bytes[i] != b'/' && bytes[i] != 0u8)
        });
    }
}

/// Audited layout query returning `(size_of::<FileRenameInfoHeader>(), offset_of!(file_name), size_of::<usize>())`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.0 == rename_header_size_spec(),
        ret.1 == rename_name_offset_spec(),
        ret.2 == usize_word_bytes_spec(),
        ret.0 > 0,
        ret.1 <= ret.0,
        ret.2 > 0,
))]
#[cfg_attr(verus_keep_ghost, verifier::external_body)]
#[allow(dead_code)]
#[inline]
fn rename_info_layout() -> (usize, usize, usize) {
    (
        std::mem::size_of::<FileRenameInfoHeader>(),
        std::mem::offset_of!(FileRenameInfoHeader, file_name),
        std::mem::size_of::<usize>(),
    )
}

/// Audited per-field raw write primitive populating a zero-initialized, `usize`-aligned
/// `Vec<usize>` with `FileRenameInfoHeader` fields followed by `target_utf16` bytes at
/// `name_offset`. Writing individual fields via `addr_of_mut!` preserves zero-initialized
/// `#[repr(C)]` padding bytes (e.g. bytes `4..8` on 64-bit targets) instead of overwriting them
/// with uninitialized struct padding.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    requires
        old(buf)@.len() * usize_word_bytes_spec() >= payload_bytes as int,
        forall|k: int| 0 <= k < old(buf)@.len() ==> #[trigger] old(buf)@[k] == 0usize,
        payload_bytes >= rename_header_size_spec(),
        name_offset == rename_name_offset_spec(),
        name_bytes as int == target_utf16@.len() * 2,
        name_offset as int + name_bytes as int <= payload_bytes as int,
    ensures
        final(buf)@.len() == old(buf)@.len(),
))]
#[cfg_attr(verus_keep_ghost, verifier::external_body)]
#[allow(dead_code)]
#[inline]
fn write_rename_info_raw(
    buf: &mut Vec<usize>,
    name_offset: usize,
    flags_or_replace: u32,
    root_directory: *mut u8,
    target_utf16: &[u16],
    name_bytes: u32,
    payload_bytes: usize,
) {
    const _: () = assert!(
        std::mem::align_of::<FileRenameInfoHeader>() <= std::mem::align_of::<usize>()
    );
    let _ = payload_bytes;
    let base_ptr = buf.as_mut_ptr().cast::<u8>();
    let hdr_ptr = base_ptr.cast::<FileRenameInfoHeader>();
    // SAFETY: Caller (`pack_rename_info_buffer`) zero-initialized `buf` (keeping all `#[repr(C)]`
    // padding and trailing bytes initialized `0u8`) and proved via Verus that `buf` is
    // `usize`-aligned (`>= align_of::<FileRenameInfoHeader>()`),
    // `buf.len() * size_of::<usize>() >= payload_bytes >= size_of::<FileRenameInfoHeader>()`,
    // `name_bytes == target_utf16.len() * 2`, and `name_offset + name_bytes <= payload_bytes`.
    // Storing each field via `addr_of_mut!` leaves padding bytes initialized.
    unsafe {
        std::ptr::addr_of_mut!((*hdr_ptr).flags_or_replace).write(flags_or_replace);
        std::ptr::addr_of_mut!((*hdr_ptr).root_directory).write(root_directory);
        std::ptr::addr_of_mut!((*hdr_ptr).file_name_length).write(name_bytes);
        std::ptr::copy_nonoverlapping(
            target_utf16.as_ptr().cast::<u8>(),
            base_ptr.add(name_offset),
            name_bytes as usize,
        );
    }
}

/// Validates a `PrivateTempDir` prefix: non-empty ASCII `[A-Za-z0-9_-]`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> valid_temp_dir_prefix_spec(bytes@),
))]
#[allow(clippy::manual_range_contains)] // Verus models integer comparisons directly without RangeInclusive::contains
pub fn validate_temp_dir_prefix(bytes: &[u8]) -> bool {
    let n = bytes.len();
    if n == 0 {
        return false;
    }
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == bytes@.len(),
            n > 0,
            forall|j: int| 0 <= j < i as int ==> is_ascii_temp_prefix_byte_spec(#[trigger] bytes@[j]),
        decreases n - i,
    ))]
    while i < n {
        let b = bytes[i];
        let ok = (b >= b'A' && b <= b'Z')
            || (b >= b'a' && b <= b'z')
            || (b >= b'0' && b <= b'9')
            || b == b'-'
            || b == b'_';
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

/// Validates a single Unix path component byte slice before building a `CString` for
/// `openat`/`mkdirat`/`fstatat`/`renameat`/`unlinkat`: non-empty, not `.` or `..`, and
/// containing neither `/` nor NUL (`0`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> valid_unix_component_spec(bytes@),
))]
#[allow(dead_code)]
pub fn validate_unix_component_bytes(bytes: &[u8]) -> bool {
    let n = bytes.len();
    if n == 0 {
        return false;
    }
    if n == 1 && bytes[0] == b'.' {
        return false;
    }
    if n == 2 && bytes[0] == b'.' && bytes[1] == b'.' {
        return false;
    }
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == bytes@.len(),
            n > 0,
            !(n == 1 && bytes@[0] == b'.'),
            !(n == 2 && bytes@[0] == b'.' && bytes@[1] == b'.'),
            forall|j: int| 0 <= j < i as int ==>
                #[trigger] bytes@[j] != b'/' && bytes@[j] != 0u8,
        decreases n - i,
    ))]
    while i < n {
        let b = bytes[i];
        if b == b'/' || b == 0u8 {
            return false;
        }
        i += 1;
    }
    true
}

/// Validates a single Windows UTF-16 path component and returns its exact lossless `UnicodeString`
/// byte length (`units.len() * 2 <= u16::MAX`), rejecting empty names, `.`, `..`, NUL, `\`, `/`,
/// and `:` (ADS stream separators / drive prefixes).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_some() <==> valid_windows_utf16_component_spec(units@),
        match ret {
            Some(byte_len) => byte_len as int == units@.len() * 2,
            None => true,
        },
))]
#[allow(clippy::question_mark, dead_code)] // Verus models explicit Option matching without Try::branch
pub fn validate_windows_utf16_component(units: &[u16]) -> Option<u16> {
    let n = units.len();
    if n == 0 {
        return None;
    }
    if n == 1 && units[0] == 46u16 {
        return None;
    }
    if n == 2 && units[0] == 46u16 && units[1] == 46u16 {
        return None;
    }
    let Some(byte_len) = n.checked_mul(2) else {
        return None;
    };
    if byte_len > u16::MAX as usize {
        return None;
    }
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == units@.len(),
            n > 0,
            byte_len == n * 2,
            byte_len <= u16::MAX as usize,
            !(n == 1 && units@[0] == 46u16),
            !(n == 2 && units@[0] == 46u16 && units@[1] == 46u16),
            forall|j: int| 0 <= j < i as int ==>
                #[trigger] units@[j] != 0u16
                    && units@[j] != 92u16
                    && units@[j] != 47u16
                    && units@[j] != 58u16,
        decreases n - i,
    ))]
    while i < n {
        let u = units[i];
        if u == 0u16 || u == 92u16 || u == 47u16 || u == 58u16 {
            return None;
        }
        i += 1;
    }
    Some(byte_len as u16)
}

/// Classifies a Unix `stat.st_mode` value returned by `fstatat(..., AT_SYMLINK_NOFOLLOW)` into
/// `Regular(mode & 0o777)`, `Symlink`, or `NonRegular`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        (st_mode & s_ifmt) == s_iflnk ==> ret == UnixEntryKind::Symlink,
        ((st_mode & s_ifmt) != s_iflnk && (st_mode & s_ifmt) != s_ifreg)
            ==> ret == UnixEntryKind::NonRegular,
        ((st_mode & s_ifmt) != s_iflnk && (st_mode & s_ifmt) == s_ifreg)
            ==> ret == UnixEntryKind::Regular(st_mode & 0o777u32),
        match ret {
            UnixEntryKind::Regular(m) => m <= 0o777u32,
            _ => true,
        },
))]
#[allow(dead_code)]
#[inline]
pub fn classify_unix_stat_mode(
    st_mode: u32,
    s_ifmt: u32,
    s_iflnk: u32,
    s_ifreg: u32,
) -> UnixEntryKind {
    let kind = st_mode & s_ifmt;
    if kind == s_iflnk {
        UnixEntryKind::Symlink
    } else if kind != s_ifreg {
        UnixEntryKind::NonRegular
    } else {
        proof! {
            lemma_mode_mask_bounds(st_mode);
        }
        UnixEntryKind::Regular(st_mode & 0o777u32)
    }
}

/// Computes the Unix `openat(O_CREAT | O_EXCL)` permission mode for a fresh temporary file:
/// - Always sets owner-write (`0o200`) so the payload can be written before `fchmod`;
/// - Strips special bits (`setuid`/`setgid`/`sticky`), keeping `mode <= 0o777`;
/// - When preserving an existing destination mode, NEVER widens group/other permission bits.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <= 0o777u32,
        (ret & 0o200u32) == 0o200u32,
        match preserved_mode {
            Some(m) => (ret & 0o077u32) == (m & 0o077u32),
            None => ret == 0o666u32,
        },
))]
#[allow(dead_code)]
#[inline]
pub fn compute_temp_create_mode(preserved_mode: Option<u32>) -> u32 {
    match preserved_mode {
        Some(m) => {
            proof! {
                lemma_mode_mask_bounds(m);
            }
            (m & 0o777u32) | 0o200u32
        }
        None => {
            proof! {
                lemma_mode_mask_bounds(0u32);
            }
            0o666u32
        }
    }
}

/// Plans a size-bounded regular-file read from `meta_len` and optional `max_bytes` limit.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match max_bytes {
            Some(limit) => {
                (ret.is_none() <==> meta_len > limit as u64)
                    && match ret {
                        Some(plan) =>
                            plan.initial_cap <= SPEC_MAX_READ_INITIAL_CAP
                                && (plan.initial_cap as u64) <= meta_len
                                && plan.read_cap as int == (if (limit as u64) < u64::MAX {
                                    (limit as u64) + 1
                                } else {
                                    u64::MAX as int
                                }),
                        None => true,
                    }
            }
            None => match ret {
                Some(plan) =>
                    plan.initial_cap <= SPEC_MAX_READ_INITIAL_CAP
                        && (plan.initial_cap as u64) <= meta_len
                        && plan.read_cap == u64::MAX,
                None => false,
            },
        },
))]
#[inline]
pub fn plan_bounded_read(meta_len: u64, max_bytes: Option<usize>) -> Option<BoundedReadPlan> {
    let cap_limit = max_read_initial_cap();
    let initial_cap = if meta_len < cap_limit as u64 {
        meta_len as usize
    } else {
        cap_limit
    };
    match max_bytes {
        Some(limit) => {
            let limit_u64 = limit as u64;
            if meta_len > limit_u64 {
                return None;
            }
            let read_cap = if limit_u64 < u64::MAX {
                limit_u64 + 1
            } else {
                u64::MAX
            };
            Some(BoundedReadPlan {
                initial_cap,
                read_cap,
            })
        }
        None => Some(BoundedReadPlan {
            initial_cap,
            read_cap: u64::MAX,
        }),
    }
}

/// Total in-bounds chunk length for streaming file-to-slice comparison (returns `0` if finished
/// or `buf_len == 0`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        (offset >= expected_len || buf_len == 0) ==> ret == 0,
        (offset < expected_len && buf_len > 0) ==> (1 <= ret && ret <= buf_len && offset + ret <= expected_len),
))]
#[inline]
pub const fn next_compare_chunk(offset: usize, expected_len: usize, buf_len: usize) -> usize {
    if offset >= expected_len || buf_len == 0 {
        return 0;
    }
    let remaining = expected_len - offset;
    if remaining < buf_len {
        remaining
    } else {
        buf_len
    }
}

/// Total layout planner for Windows `FILE_RENAME_INFO` / `FILE_RENAME_INFORMATION_EX` (returns
/// `None` on invalid layout inputs such as `word_size == 0` or `name_offset > header_size`, or
/// on overflow).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        (word_size == 0 || name_offset > header_size) ==> ret.is_none(),
        match ret {
            Some(plan) =>
                word_size > 0
                    && name_offset <= header_size
                    && plan.name_bytes as int == target_utf16_len as int * 2
                    && plan.payload_bytes >= header_size
                    && name_offset as int + plan.name_bytes as int <= plan.payload_bytes as int
                    && plan.payload_bytes <= u32::MAX as usize
                    && plan.payload_bytes as int <= plan.word_len as int * word_size as int
                    && plan.word_len as int * word_size as int <= isize::MAX as int,
            None => true,
        },
))]
#[allow(clippy::manual_div_ceil, clippy::question_mark, dead_code)] // Verus models /,% and Option matching directly
pub fn plan_rename_info_buffer(
    header_size: usize,
    name_offset: usize,
    target_utf16_len: usize,
    word_size: usize,
) -> Option<RenameBufferPlan> {
    if word_size == 0 || name_offset > header_size {
        return None;
    }
    let Some(name_bytes_usize) = target_utf16_len.checked_mul(2) else {
        return None;
    };
    if name_bytes_usize > u32::MAX as usize {
        return None;
    }
    let Some(end_offset) = name_offset.checked_add(name_bytes_usize) else {
        return None;
    };
    let payload_bytes = if end_offset >= header_size {
        end_offset
    } else {
        header_size
    };
    if payload_bytes > u32::MAX as usize {
        return None;
    }
    let q = payload_bytes / word_size;
    let rem = payload_bytes % word_size;
    let word_len = if rem == 0 {
        q
    } else {
        let Some(next) = q.checked_add(1) else {
            return None;
        };
        next
    };
    let Some(alloc_bytes) = word_len.checked_mul(word_size) else {
        return None;
    };
    if alloc_bytes > isize::MAX as usize {
        return None;
    }
    proof! {
        lemma_div_ceil_covers(
            payload_bytes as int,
            word_size as int,
            q as int,
            rem as int,
            word_len as int,
        );
    }
    Some(RenameBufferPlan {
        name_bytes: name_bytes_usize as u32,
        payload_bytes,
        word_len,
    })
}

/// Production end-to-end verified packer for Windows `FILE_RENAME_INFO` /
/// `FILE_RENAME_INFORMATION_EX`, binding live `Vec<usize>` capacity and `&[u16]` copy length
/// directly to `write_rename_info_raw`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Ok((buf, payload_bytes)) =>
                payload_bytes >= rename_header_size_spec()
                    && rename_name_offset_spec() as int + target_utf16@.len() * 2 <= payload_bytes as int
                    && payload_bytes <= u32::MAX as usize
                    && payload_bytes as int <= buf@.len() * usize_word_bytes_spec() as int
                    && buf@.len() * usize_word_bytes_spec() as int <= isize::MAX as int,
            Err(_) => true,
        },
))]
#[allow(dead_code)]
pub fn pack_rename_info_buffer(
    root_directory: *mut u8,
    target_utf16: &[u16],
    flags_or_replace: u32,
) -> Result<(Vec<usize>, usize), RenameBufferError> {
    let (header_size, name_offset, word_size) = rename_info_layout();
    let Some(plan) = plan_rename_info_buffer(header_size, name_offset, target_utf16.len(), word_size)
    else {
        return Err(RenameBufferError);
    };
    let mut buf: Vec<usize> = vec![0usize; plan.word_len];
    write_rename_info_raw(
        &mut buf,
        name_offset,
        flags_or_replace,
        root_directory,
        target_utf16,
        plan.name_bytes,
        plan.payload_bytes,
    );
    Ok((buf, plan.payload_bytes))
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret as int == u16_le_spec(b0, b1),
))]
#[allow(dead_code)]
#[inline]
const fn read_u16_le(b0: u8, b1: u8) -> u16 {
    (b0 as u16) + (b1 as u16) * 256u16
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret as int == u32_le_spec(b0, b1, b2, b3),
))]
#[allow(dead_code)]
#[inline]
const fn read_u32_le(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    (b0 as u32)
        + (b1 as u32) * 256u32
        + (b2 as u32) * 65536u32
        + (b3 as u32) * 16777216u32
}

/// Validates and parses a Windows self-relative `SECURITY_DESCRIPTOR` carrying a DACL into
/// contiguous, in-bounds ACE byte ranges `(start, end)` tied directly to the input descriptor
/// bytes (`control`, `dacl_off`, `acl_revision`, declared `ace_count`, and per-ACE byte lengths).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Ok(parsed) => parsed_dacl_matches_bytes_spec(bytes@, parsed),
            Err(_) => true,
        },
))]
#[allow(dead_code)]
pub fn parse_dacl_ranges(bytes: &[u8]) -> Result<ParsedDaclRanges, DaclWireError> {
    let total_len = bytes.len();
    if total_len < 20 {
        return Err(DaclWireError::HeaderTooShort);
    }
    if bytes[0] != sd_revision() {
        return Err(DaclWireError::UnsupportedRevision(bytes[0]));
    }
    let control = read_u16_le(bytes[2], bytes[3]);
    if (control & se_self_relative()) == 0 || (control & se_dacl_present()) == 0 {
        return Err(DaclWireError::NotSelfRelativeWithDacl);
    }
    let dacl_off_u32 = read_u32_le(bytes[16], bytes[17], bytes[18], bytes[19]);
    let dacl_off = dacl_off_u32 as usize;
    if dacl_off == 0 {
        return Ok(ParsedDaclRanges {
            control,
            acl_revision: 0,
            aces: None,
        });
    }
    let Some(hdr_end) = dacl_off.checked_add(8) else {
        return Err(DaclWireError::DaclHeaderOverflow);
    };
    if dacl_off < 20 || hdr_end > total_len {
        return Err(DaclWireError::DaclHeaderOutOfBounds);
    }
    let acl_revision = bytes[dacl_off];
    let acl_size = read_u16_le(bytes[dacl_off + 2], bytes[dacl_off + 3]) as usize;
    let ace_count = read_u16_le(bytes[dacl_off + 4], bytes[dacl_off + 5]) as usize;
    let Some(acl_end) = dacl_off.checked_add(acl_size) else {
        return Err(DaclWireError::DaclSizeOverflow);
    };
    if acl_size < 8 || acl_end > total_len {
        return Err(DaclWireError::DaclOutOfBounds);
    }
    let mut aces: Vec<(usize, usize)> = Vec::with_capacity(ace_count);
    let mut pos: usize = hdr_end;
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= ace_count,
            aces@.len() == i,
            total_len == bytes@.len(),
            20 <= dacl_off,
            hdr_end == dacl_off + 8,
            hdr_end <= pos,
            pos <= acl_end,
            acl_end == dacl_off + acl_size,
            acl_end <= total_len,
            i == 0 ==> pos == hdr_end,
            i > 0 ==> (aces@[i as int - 1]).1 == pos,
            valid_ace_ranges_for_bytes_spec(bytes@, dacl_off as int, pos as int, aces@),
        decreases ace_count - i,
    ))]
    while i < ace_count {
        let Some(ace_hdr_end) = pos.checked_add(4) else {
            return Err(DaclWireError::AceHeaderOverflow);
        };
        if ace_hdr_end > acl_end {
            return Err(DaclWireError::AceHeaderOutOfBounds);
        }
        let ace_size = read_u16_le(bytes[pos + 2], bytes[pos + 3]) as usize;
        let Some(next_pos) = pos.checked_add(ace_size) else {
            return Err(DaclWireError::AceSizeOverflow);
        };
        if ace_size < 4 || next_pos > acl_end {
            return Err(DaclWireError::AceOutOfBounds);
        }
        proof_decl! {
            let ghost old_aces = aces@;
        }
        aces.push((pos, next_pos));
        proof! {
            lemma_extend_ace_ranges(
                bytes@,
                dacl_off as int,
                pos,
                next_pos,
                old_aces,
                aces@,
            );
        }
        pos = next_pos;
        i += 1;
    }
    proof! {
        lemma_widen_ace_ranges_end(
            bytes@,
            dacl_off as int,
            pos as int,
            acl_end as int,
            aces@,
        );
    }
    Ok(ParsedDaclRanges {
        control,
        acl_revision,
        aces: Some(aces),
    })
}

/// Checks whether any parsed ACE range inside `bytes` lacks `ACE_FLAG_INHERITED_ACE` (i.e. is an
/// explicit ACE). Total: out-of-bounds range indices safely return `false` for that entry.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> has_explicit_ace_in_ranges_spec(bytes@, ranges@),
))]
#[allow(dead_code)]
pub fn dacl_has_explicit_ace(bytes: &[u8], ranges: &[(usize, usize)]) -> bool {
    let n = ranges.len();
    let total_len = bytes.len();
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == ranges@.len(),
            total_len == bytes@.len(),
            forall|k: int| 0 <= k < i as int ==>
                !is_explicit_ace_at_spec(bytes@, (#[trigger] ranges@[k]).0),
        decreases n - i,
    ))]
    while i < n {
        let start = ranges[i].0;
        match start.checked_add(1) {
            Some(flag_idx)
                if flag_idx < total_len
                    && (bytes[flag_idx] & ace_flag_inherited_ace()) == 0u8 =>
            {
                proof! {
                    assert(is_explicit_ace_at_spec(bytes@, (ranges@[i as int]).0));
                }
                return true;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Pure birth-time DACL policy decision state machine for Windows replacement temp files.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        creation_policy_matches_control_spec(dest_control, has_dacl, has_explicit_aces, ret),
))]
#[allow(dead_code)]
pub fn decide_creation_dacl_policy(
    dest_control: u16,
    has_dacl: bool,
    has_explicit_aces: bool,
) -> CreationDaclDecision {
    let is_protected = (dest_control & se_dacl_protected()) != 0;
    let is_auto_inherited = (dest_control & se_dacl_auto_inherited()) != 0;
    let auto_req = if is_auto_inherited {
        se_dacl_auto_inherit_req()
    } else {
        0u16
    };
    proof! {
        lemma_dacl_control_bits(is_protected, is_auto_inherited);
    }
    if !has_dacl {
        let prot_bit = if is_protected { se_dacl_protected() } else { 0u16 };
        return CreationDaclDecision::ExplicitControl {
            control: se_self_relative() | se_dacl_present() | prot_bit | auto_req,
            keep_only_explicit: false,
        };
    }
    if is_protected {
        return CreationDaclDecision::ExplicitControl {
            control: se_self_relative() | se_dacl_present() | se_dacl_protected() | auto_req,
            keep_only_explicit: false,
        };
    }
    if !is_auto_inherited {
        return CreationDaclDecision::ExplicitControl {
            control: se_self_relative() | se_dacl_present(),
            keep_only_explicit: false,
        };
    }
    if !has_explicit_aces {
        return CreationDaclDecision::InheritParent;
    }
    CreationDaclDecision::ExplicitControl {
        control: se_self_relative() | se_dacl_present() | se_dacl_auto_inherit_req(),
        keep_only_explicit: true,
    }
}

/// End-to-end byte-connected creation DACL planner: parses `dest_sd_bytes` preserving the full
/// `parsed_dacl_matches_bytes_spec` contract (exact `acl_revision`, `ace_count`, and contiguous
/// ACE byte ranges), checks whether any parsed ACE is explicit (`ACE_FLAG_INHERITED_ACE == 0`),
/// and derives the birth-time `CreationDaclDecision`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Ok((parsed, decision)) => {
                let has_explicit = match parsed.aces {
                    None => false,
                    Some(ranges) => has_explicit_ace_in_ranges_spec(dest_sd_bytes@, ranges@),
                };
                parsed_dacl_matches_bytes_spec(dest_sd_bytes@, parsed)
                    && creation_policy_matches_control_spec(
                        parsed.control,
                        parsed.aces.is_some(),
                        has_explicit,
                        decision,
                    )
            }
            Err(_) => true,
        },
))]
#[allow(clippy::question_mark, dead_code)] // Verus models explicit Result matching without Try::branch
pub fn plan_creation_dacl_for_bytes(
    dest_sd_bytes: &[u8],
) -> Result<(ParsedDaclRanges, CreationDaclDecision), DaclWireError> {
    let parsed = match parse_dacl_ranges(dest_sd_bytes) {
        Ok(p) => p,
        Err(e) => return Err(e),
    };
    let (has_dacl, has_explicit) = match &parsed.aces {
        None => (false, false),
        Some(ranges) => (true, dacl_has_explicit_ace(dest_sd_bytes, ranges.as_slice())),
    };
    let decision = decide_creation_dacl_policy(parsed.control, has_dacl, has_explicit);
    Ok((parsed, decision))
}

/// Selects the exact order-preserving subsequence of parsed ACE byte ranges retained in the
/// birth-time creation DACL (`ranges` unchanged when `!keep_only_explicit`, or strictly the
/// explicit non-inherited ACEs when `keep_only_explicit`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret@ == filtered_ace_ranges_prefix(
            bytes@,
            ranges@,
            keep_only_explicit,
            ranges@.len() as int,
        ),
))]
#[allow(dead_code)]
pub fn select_creation_ace_ranges(
    bytes: &[u8],
    ranges: &[(usize, usize)],
    keep_only_explicit: bool,
) -> Vec<(usize, usize)> {
    let n = ranges.len();
    let total_len = bytes.len();
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == ranges@.len(),
            total_len == bytes@.len(),
            out@ == filtered_ace_ranges_prefix(bytes@, ranges@, keep_only_explicit, i as int),
        decreases n - i,
    ))]
    while i < n {
        let r = ranges[i];
        let keep = if !keep_only_explicit {
            true
        } else {
            match r.0.checked_add(1) {
                Some(flag_idx) => {
                    flag_idx < total_len && (bytes[flag_idx] & ace_flag_inherited_ace()) == 0u8
                }
                None => false,
            }
        };
        if keep {
            out.push(r);
        }
        i += 1;
    }
    out
}

/// Safe, zero-`unsafe`, Verus-verified byte serializer for a self-relative `SECURITY_DESCRIPTOR`
/// carrying only a DACL sourced from byte ranges `(start, end)` inside `src`. Proves exact
/// SD/ACL headers AND exact byte-for-byte ACE payload concatenation
/// (`out[28..] == concat_range_bytes_prefix(src, list, list.len())`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Ok(out) => serialized_dacl_matches_ranges_spec(
                src@,
                control,
                acl_revision,
                match ranges {
                    None => None,
                    Some(list) => Some(list@),
                },
                out@,
            ),
            Err(_) => true,
        },
))]
#[allow(dead_code)]
pub fn serialize_self_relative_dacl_from_ranges(
    control: u16,
    acl_revision: u8,
    src: &[u8],
    ranges: Option<&[(usize, usize)]>,
) -> Result<Vec<u8>, DaclWordsError> {
    let src_len = src.len();
    let (acl_size, ace_count, total_bytes) = match ranges {
        None => (0u16, 0u16, 20usize),
        Some(list) => {
            let n = list.len();
            if n > u16::MAX as usize {
                return Err(DaclWordsError::AceCountOverflow);
            }
            let mut acl_bytes: usize = 8;
            let mut i: usize = 0;
            #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
                invariant
                    i <= n,
                    n == list@.len(),
                    n <= u16::MAX as usize,
                    src_len == src@.len(),
                    acl_bytes as int == 8 + sum_range_lens_prefix(list@, i as int),
                    forall|k: int| 0 <= k < i as int ==>
                        (#[trigger] list@[k]).0 <= (list@[k]).1
                            && (list@[k]).1 <= src_len,
                decreases n - i,
            ))]
            while i < n {
                let r = list[i];
                if r.0 > r.1 || r.1 > src_len {
                    return Err(DaclWordsError::RangeOutOfBounds);
                }
                let rlen = r.1 - r.0;
                let Some(next) = acl_bytes.checked_add(rlen) else {
                    return Err(DaclWordsError::AclSizeOverflow);
                };
                acl_bytes = next;
                i += 1;
            }
            if acl_bytes > u16::MAX as usize {
                return Err(DaclWordsError::AclExceedsU16);
            }
            let Some(total) = 20usize.checked_add(acl_bytes) else {
                return Err(DaclWordsError::TotalSizeOverflow);
            };
            (acl_bytes as u16, n as u16, total)
        }
    };

    let mut out: Vec<u8> = Vec::with_capacity(total_bytes);
    out.push(sd_revision());
    out.push(0u8);
    out.push((control & 0xffu16) as u8);
    out.push((control >> 8) as u8);
    // Owner, Group, and SACL offsets are 0 (12 bytes total: offsets 4..16).
    let mut z: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            z <= 12,
            out@.len() == 4 + z,
            out@[0] == SPEC_SD_REVISION,
            out@[1] == 0u8,
            out@[2] == (control & 0xffu16) as u8,
            out@[3] == (control >> 8) as u8,
            forall|k: int| 4 <= k < 4 + z as int ==> #[trigger] out@[k] == 0u8,
        decreases 12 - z,
    ))]
    while z < 12 {
        out.push(0u8);
        z += 1;
    }

    proof! {
        lemma_u16_le_roundtrip(control);
    }
    proof_decl! {
        let ghost pre16 = out@;
    }

    let Some(list) = ranges else {
        out.push(0u8);
        out.push(0u8);
        out.push(0u8);
        out.push(0u8);
        proof! {
            assert(out@.subrange(0, 16) =~= pre16);
            assert forall|k: int| 4 <= k < 16 implies #[trigger] out@[k] == 0u8 by {
                assert(out@[k] == pre16[k]);
            };
        }
        return Ok(out);
    };

    // DACL offset = 20 (little-endian u32), then 8-byte ACL header.
    out.push(20u8);
    out.push(0u8);
    out.push(0u8);
    out.push(0u8);
    out.push(acl_revision);
    out.push(0u8);
    out.push((acl_size & 0xffu16) as u8);
    out.push((acl_size >> 8) as u8);
    out.push((ace_count & 0xffu16) as u8);
    out.push((ace_count >> 8) as u8);
    out.push(0u8);
    out.push(0u8);

    proof! {
        lemma_u16_le_roundtrip(acl_size);
        lemma_u16_le_roundtrip(ace_count);
    }
    proof_decl! {
        let ghost header28 = out@;
    }
    proof! {
        assert(header28.len() == 28);
        assert(header28.subrange(0, 16) =~= pre16);
        assert forall|k: int| 4 <= k < 16 implies #[trigger] header28[k] == 0u8 by {
            assert(header28[k] == pre16[k]);
        };
        assert(out@.subrange(0, 28) =~= header28);
        assert(out@.subrange(28, out@.len() as int) =~= concat_range_bytes_prefix(src@, list@, 0));
    }

    let n = list.len();
    let mut idx: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            idx <= n,
            n == list@.len(),
            src_len == src@.len(),
            all_ranges_in_bounds_spec(src@, list@),
            header28.len() == 28,
            out@.len() >= 28,
            out@.len() == 28 + sum_range_lens_prefix(list@, idx as int),
            out@.subrange(0, 28) == header28,
            out@.subrange(28, out@.len() as int)
                == concat_range_bytes_prefix(src@, list@, idx as int),
        decreases n - idx,
    ))]
    while idx < n {
        let r = list[idx];
        let s = r.0;
        let e = r.1;
        let alen = e - s;
        proof_decl! {
            let ghost prefix_bytes = concat_range_bytes_prefix(src@, list@, idx as int);
        }
        proof! {
            assert(prefix_bytes.len() == out@.subrange(28, out@.len() as int).len());
            assert(src@.subrange(s as int, s as int) =~= Seq::<u8>::empty());
            assert(out@.subrange(28, out@.len() as int) =~= prefix_bytes + src@.subrange(s as int, s as int));
        }
        let mut j: usize = 0;
        #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
            invariant
                j <= alen,
                s <= e,
                e <= src_len,
                src_len == src@.len(),
                alen == e - s,
                header28.len() == 28,
                out@.len() >= 28,
                prefix_bytes == concat_range_bytes_prefix(src@, list@, idx as int),
                prefix_bytes.len() == sum_range_lens_prefix(list@, idx as int),
                out@.len() == 28 + sum_range_lens_prefix(list@, idx as int) + j,
                out@.subrange(0, 28) == header28,
                out@.subrange(28, out@.len() as int)
                    == prefix_bytes + src@.subrange(s as int, s as int + j as int),
            decreases alen - j,
        ))]
        while j < alen {
            proof_decl! {
                let ghost old_out = out@;
            }
            out.push(src[s + j]);
            proof! {
                assert(out@.subrange(0, 28) =~= old_out.subrange(0, 28));
                assert(out@.subrange(28, out@.len() as int)
                    =~= old_out.subrange(28, old_out.len() as int).push(src@[s as int + j as int]));
                assert((prefix_bytes + src@.subrange(s as int, s as int + j as int))
                    .push(src@[s as int + j as int])
                    =~= prefix_bytes + src@.subrange(s as int, s as int + j as int + 1));
                assert(out@.subrange(28, out@.len() as int)
                    =~= prefix_bytes + src@.subrange(s as int, s as int + j as int + 1));
            }
            j += 1;
        }
        proof! {
            assert(src@.subrange(s as int, s as int + alen as int)
                =~= range_bytes_spec(src@, list@[idx as int]));
            assert(out@.subrange(28, out@.len() as int)
                =~= concat_range_bytes_prefix(src@, list@, idx as int + 1));
        }
        idx += 1;
    }

    proof! {
        assert(out@.subrange(0, 28) == header28);
        assert forall|k: int| 0 <= k < 28 implies #[trigger] out@[k] == header28[k] by {
            assert(out@.subrange(0, 28)[k] == out@[k]);
        };
        assert forall|k: int| 4 <= k < 16 implies #[trigger] out@[k] == 0u8 by {
            assert(out@[k] == header28[k]);
        };
    }
    Ok(out)
}

/// Unified production end-to-end creation DACL builder: parses `dest_sd_bytes`, derives policy,
/// selects the exact retained ACE subsequence, and serializes exact self-relative SD bytes with
/// the parsed `acl_revision` and byte-for-byte preserved ACE payloads.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Ok(CreationDaclBytes::InheritParent) =>
                exists|parsed: ParsedDaclRanges| #![auto]
                    parsed_dacl_matches_bytes_spec(dest_sd_bytes@, parsed)
                        && match parsed.aces {
                            Some(ranges) =>
                                creation_policy_matches_control_spec(
                                    parsed.control,
                                    true,
                                    has_explicit_ace_in_ranges_spec(dest_sd_bytes@, ranges@),
                                    CreationDaclDecision::InheritParent,
                                ),
                            None => false,
                        },
            Ok(CreationDaclBytes::ExplicitSd(out)) =>
                exists|parsed: ParsedDaclRanges, control: u16, keep_only_explicit: bool| #![auto]
                    parsed_dacl_matches_bytes_spec(dest_sd_bytes@, parsed)
                        && creation_policy_matches_control_spec(
                            parsed.control,
                            parsed.aces.is_some(),
                            match parsed.aces {
                                None => false,
                                Some(ranges) => has_explicit_ace_in_ranges_spec(
                                    dest_sd_bytes@,
                                    ranges@,
                                ),
                            },
                            CreationDaclDecision::ExplicitControl {
                                control,
                                keep_only_explicit,
                            },
                        )
                        && serialized_dacl_matches_ranges_spec(
                            dest_sd_bytes@,
                            control,
                            parsed.acl_revision,
                            match parsed.aces {
                                None => None,
                                Some(ranges) => Some(filtered_ace_ranges_prefix(
                                    dest_sd_bytes@,
                                    ranges@,
                                    keep_only_explicit,
                                    ranges@.len() as int,
                                )),
                            },
                            out@,
                        ),
            Err(_) => true,
        },
))]
#[allow(dead_code)]
pub fn prepare_creation_dacl_bytes(
    dest_sd_bytes: &[u8],
) -> Result<CreationDaclBytes, CreationDaclError> {
    let (parsed, decision) = match plan_creation_dacl_for_bytes(dest_sd_bytes) {
        Ok(v) => v,
        Err(e) => return Err(CreationDaclError::Wire(e)),
    };
    match decision {
        CreationDaclDecision::InheritParent => {
            proof! {
                assert(parsed_dacl_matches_bytes_spec(dest_sd_bytes@, parsed)
                    && match parsed.aces {
                        Some(ranges) =>
                            creation_policy_matches_control_spec(
                                parsed.control,
                                true,
                                has_explicit_ace_in_ranges_spec(dest_sd_bytes@, ranges@),
                                CreationDaclDecision::InheritParent,
                            ),
                        None => false,
                    });
            }
            Ok(CreationDaclBytes::InheritParent)
        }
        CreationDaclDecision::ExplicitControl {
            control,
            keep_only_explicit,
        } => {
            let bytes = match &parsed.aces {
                None => match serialize_self_relative_dacl_from_ranges(
                    control,
                    0,
                    dest_sd_bytes,
                    None,
                ) {
                    Ok(b) => b,
                    Err(e) => return Err(CreationDaclError::Serialize(e)),
                },
                Some(ranges) => {
                    let selected = select_creation_ace_ranges(
                        dest_sd_bytes,
                        ranges.as_slice(),
                        keep_only_explicit,
                    );
                    match serialize_self_relative_dacl_from_ranges(
                        control,
                        parsed.acl_revision,
                        dest_sd_bytes,
                        Some(selected.as_slice()),
                    ) {
                        Ok(b) => b,
                        Err(e) => return Err(CreationDaclError::Serialize(e)),
                    }
                }
            };
            proof! {
                assert(parsed_dacl_matches_bytes_spec(dest_sd_bytes@, parsed)
                    && creation_policy_matches_control_spec(
                        parsed.control,
                        parsed.aces.is_some(),
                        match parsed.aces {
                            None => false,
                            Some(ranges) => has_explicit_ace_in_ranges_spec(
                                dest_sd_bytes@,
                                ranges@,
                            ),
                        },
                        CreationDaclDecision::ExplicitControl {
                            control,
                            keep_only_explicit,
                        },
                    )
                    && serialized_dacl_matches_ranges_spec(
                        dest_sd_bytes@,
                        control,
                        parsed.acl_revision,
                        match parsed.aces {
                            None => None,
                            Some(ranges) => Some(filtered_ace_ranges_prefix(
                                dest_sd_bytes@,
                                ranges@,
                                keep_only_explicit,
                                ranges@.len() as int,
                            )),
                        },
                        bytes@,
                    ));
            }
            Ok(CreationDaclBytes::ExplicitSd(bytes))
        }
    }
}

/// Compares durable Windows DACL propagation-policy control flags (`SE_DACL_PROTECTED |
/// SE_DACL_AUTO_INHERITED`), ignoring transient request bits like `SE_DACL_AUTO_INHERIT_REQ`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> ((expected_control & SPEC_SE_DACL_POLICY_CONTROL_MASK)
            == (actual_control & SPEC_SE_DACL_POLICY_CONTROL_MASK)),
))]
#[allow(dead_code)]
#[inline]
pub const fn dacl_policy_controls_equal(expected_control: u16, actual_control: u16) -> bool {
    (expected_control & se_dacl_policy_control_mask())
        == (actual_control & se_dacl_policy_control_mask())
}
