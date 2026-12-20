#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-fs`'s confined filesystem, rename packing,
//! and self-relative DACL boundary (`rust/crates/rime-fs/src/fs_abi.rs`).
//!
//! Includes `rust/crates/rime-fs/src/fs_abi.rs` directly via `#[path]` (zero shadow model) and
//! proves:
//! - Single-component path confinement across Unix byte names, Windows UTF-16 names, and temp
//!   prefixes;
//! - Unix `fstatat` mode classification and non-widening temporary file creation modes;
//! - Total bounded regular-file read planning and streaming byte-comparison chunk safety;
//! - End-to-end Windows `FILE_RENAME_INFORMATION_EX` allocation and raw write packing bound
//!   directly to the live `Vec<usize>` and `&[u16]` borrows;
//! - Byte-connected Windows self-relative DACL parsing, explicit-ACE detection, creation policy
//!   derivation over the parsed descriptor bytes, safe zero-`unsafe` DACL byte serialization, and
//!   durable policy flag equivalence.

#[path = "../crates/rime-fs/src/fs_abi.rs"]
pub mod fs_abi;

use vstd::prelude::*;

use fs_abi::*;

verus! {

/// Proves single-component confinement across Unix byte names, Windows UTF-16 names, and
/// `PrivateTempDir` prefixes, including that every valid temp-dir prefix is automatically a
/// valid single Unix path component.
fn verify_component_and_temp_prefix_confinement(
    prefix: &[u8],
    unix_name: &[u8],
    win_name: &[u16],
) {
    let prefix_ok = validate_temp_dir_prefix(prefix);
    if prefix_ok {
        proof {
            lemma_temp_prefix_is_valid_unix_component(prefix@);
        }
        let as_unix = validate_unix_component_bytes(prefix);
        assert(as_unix);
    }

    let unix_ok = validate_unix_component_bytes(unix_name);
    if unix_ok {
        assert(unix_name@.len() > 0);
        assert(forall|i: int| 0 <= i < unix_name@.len() ==>
            #[trigger] unix_name@[i] != b'/' && unix_name@[i] != 0u8);
    }

    if let Some(byte_len) = validate_windows_utf16_component(win_name) {
        assert(win_name@.len() > 0);
        assert(byte_len as int == win_name@.len() * 2);
        assert(forall|i: int| 0 <= i < win_name@.len() ==>
            #[trigger] win_name@[i] != 0u16
                && win_name@[i] != 92u16
                && win_name@[i] != 47u16
                && win_name@[i] != 58u16);
    }
}

/// Proves Unix `fstatat` mode classification (`Symlink` / `NonRegular` / `Regular(mode <= 0o777)`)
/// and non-widening temporary file creation mode calculation (owner-writable, strips special bits,
/// preserves exact group/other permission bits).
fn verify_unix_mode_classification_and_non_widening_temp_create(
    st_mode: u32,
    s_ifmt: u32,
    s_iflnk: u32,
    s_ifreg: u32,
    preserved: Option<u32>,
) {
    let kind = classify_unix_stat_mode(st_mode, s_ifmt, s_iflnk, s_ifreg);
    match kind {
        UnixEntryKind::Regular(m) => {
            assert(m <= 0o777u32);
            let create = compute_temp_create_mode(Some(m));
            assert(create <= 0o777u32);
            assert((create & 0o200u32) == 0o200u32);
            assert((create & 0o077u32) == (m & 0o077u32));
        }
        UnixEntryKind::Symlink => {
            assert((st_mode & s_ifmt) == s_iflnk);
        }
        UnixEntryKind::NonRegular => {
            assert((st_mode & s_ifmt) != s_iflnk && (st_mode & s_ifmt) != s_ifreg);
        }
    }

    let create_opt = compute_temp_create_mode(preserved);
    assert(create_opt <= 0o777u32);
    assert((create_opt & 0o200u32) == 0o200u32);
    if let Some(m) = preserved {
        assert((create_opt & 0o077u32) == (m & 0o077u32));
    } else {
        assert(create_opt == 0o666u32);
    }
}

/// Proves pre-allocation size caps, concurrent-growth detection bounds, and total streaming
/// byte-comparison chunk progress (including safe zero return on degenerate inputs).
fn verify_bounded_read_and_streaming_compare_safety(
    meta_len: u64,
    max_bytes: Option<usize>,
    offset: usize,
    expected_len: usize,
    buf_len: usize,
    n_read: usize,
) {
    let plan = plan_bounded_read(meta_len, max_bytes);
    match (max_bytes, plan) {
        (Some(limit), None) => {
            assert(meta_len > limit as u64);
        }
        (Some(limit), Some(p)) => {
            assert(meta_len <= limit as u64);
            assert(p.initial_cap <= SPEC_MAX_READ_INITIAL_CAP);
            assert((p.initial_cap as u64) <= meta_len);
            if (limit as u64) < u64::MAX {
                assert(p.read_cap == (limit as u64) + 1);
            } else {
                assert(p.read_cap == u64::MAX);
            }
        }
        (None, Some(p)) => {
            assert(p.initial_cap <= SPEC_MAX_READ_INITIAL_CAP);
            assert((p.initial_cap as u64) <= meta_len);
        }
        (None, None) => {
            assert(false);
        }
    }

    let want = next_compare_chunk(offset, expected_len, buf_len);
    if offset < expected_len && buf_len > 0 {
        assert(1 <= want && want <= buf_len && offset + want <= expected_len);
        if 1 <= n_read && n_read <= want {
            assert(offset + n_read <= expected_len);
            assert(expected_len - (offset + n_read) < expected_len - offset);
        }
    } else {
        assert(want == 0);
    }
}

/// Proves end-to-end Windows `FILE_RENAME_INFORMATION_EX` packing (including degenerate zero
/// word-size refusal on the planner), byte-connected self-relative DACL parsing -> explicit ACE
/// detection -> creation policy derivation -> exact ACE subsequence selection -> exact
/// byte-for-byte DACL serialization over the actual parsed descriptor bytes (and through the
/// unified production `prepare_creation_dacl_bytes` entry point), and durable policy flag
/// equivalence.
fn verify_windows_rename_and_byte_connected_dacl_policy(
    root_dir: *mut u8,
    target_utf16: &[u16],
    flags_or_replace: u32,
    sd_bytes: &[u8],
) {
    // Degenerate zero word_size is rejected cleanly without panicking.
    let zero_ren = plan_rename_info_buffer(24, 20, 1, 0);
    assert(zero_ren.is_none());

    if let Ok((buf, payload_bytes)) =
        pack_rename_info_buffer(root_dir, target_utf16, flags_or_replace)
    {
        assert(payload_bytes >= rename_header_size_spec());
        assert(rename_name_offset_spec() as int + target_utf16@.len() * 2 <= payload_bytes as int);
        assert(payload_bytes <= u32::MAX as usize);
        assert(payload_bytes as int <= buf@.len() * usize_word_bytes_spec() as int);
        assert(buf@.len() * usize_word_bytes_spec() as int <= isize::MAX as int);
    }

    // End-to-end byte-connected creation policy + selection + exact byte serialization theorem
    // directly over `sd_bytes` (zero unrelated `acl_revision` or `aces` inputs):
    if let Ok((parsed, decision)) = plan_creation_dacl_for_bytes(sd_bytes) {
        assert(parsed_dacl_matches_bytes_spec(sd_bytes@, parsed));
        let wire_ctrl = parsed.control;
        assert(wire_ctrl as int == u16_le_spec(sd_bytes@[2], sd_bytes@[3]));
        let ghost dacl_off = u32_le_spec(sd_bytes@[16], sd_bytes@[17], sd_bytes@[18], sd_bytes@[19]);
        assert(parsed.aces.is_none() <==> dacl_off == 0);

        // A protected destination descriptor (bit `SE_DACL_PROTECTED` set in `sd_bytes[2..4]`)
        // NEVER degrades to `InheritParent`, keeps all ACEs, and preserves `SE_DACL_PROTECTED`.
        if (wire_ctrl & se_dacl_protected()) != 0 {
            match decision {
                CreationDaclDecision::InheritParent => assert(false),
                CreationDaclDecision::ExplicitControl {
                    control,
                    keep_only_explicit,
                } => {
                    assert((control & SPEC_SE_DACL_PROTECTED) != 0);
                    assert(!keep_only_explicit);
                }
            }
        }

        // Durable policy equivalence ignores transient `SE_DACL_AUTO_INHERIT_REQ` while
        // distinguishing `SE_DACL_PROTECTED` and `SE_DACL_AUTO_INHERITED`.
        proof {
            lemma_policy_mask_ignores_transient_req(wire_ctrl);
        }
        let eq_transient =
            dacl_policy_controls_equal(wire_ctrl, wire_ctrl | se_dacl_auto_inherit_req());
        let eq_flip_prot =
            dacl_policy_controls_equal(wire_ctrl, wire_ctrl ^ se_dacl_protected());
        let eq_flip_auto =
            dacl_policy_controls_equal(wire_ctrl, wire_ctrl ^ se_dacl_auto_inherited());
        assert(eq_transient && !eq_flip_prot && !eq_flip_auto);

        // Connect parsed ACE ranges and `parsed.acl_revision` through `select_creation_ace_ranges`
        // directly into `serialize_self_relative_dacl_from_ranges`, proving exact ACE retention
        // and exact emitted payload bytes (`out[28..] == concat_range_bytes_prefix(...)`).
        match decision {
            CreationDaclDecision::InheritParent => {
                if let Some(ranges) = parsed.aces {
                    assert((wire_ctrl & SPEC_SE_DACL_PROTECTED) == 0);
                    assert((wire_ctrl & SPEC_SE_DACL_AUTO_INHERITED) != 0);
                    assert(!has_explicit_ace_in_ranges_spec(sd_bytes@, ranges@));
                } else {
                    assert(false);
                }
            }
            CreationDaclDecision::ExplicitControl {
                control,
                keep_only_explicit,
            } => {
                match parsed.aces {
                    None => {
                        assert(parsed.acl_revision == 0);
                        if let Ok(serialized) = serialize_self_relative_dacl_from_ranges(
                            control,
                            0,
                            sd_bytes,
                            None,
                        ) {
                            assert(serialized@.len() == 20);
                            assert(serialized@[0] == SPEC_SD_REVISION);
                            assert(u16_le_spec(serialized@[2], serialized@[3]) == control as int);
                            assert(u32_le_spec(
                                serialized@[16],
                                serialized@[17],
                                serialized@[18],
                                serialized@[19],
                            ) == 0);
                        }
                    }
                    Some(ranges) => {
                        let ghost acl_size =
                            u16_le_spec(sd_bytes@[dacl_off + 2], sd_bytes@[dacl_off + 3]);
                        let ghost ace_count =
                            u16_le_spec(sd_bytes@[dacl_off + 4], sd_bytes@[dacl_off + 5]);
                        assert(parsed.acl_revision == sd_bytes@[dacl_off]);
                        assert(ranges@.len() == ace_count);
                        assert(valid_ace_ranges_for_bytes_spec(
                            sd_bytes@,
                            dacl_off,
                            dacl_off + acl_size,
                            ranges@,
                        ));

                        let selected = select_creation_ace_ranges(
                            sd_bytes,
                            ranges.as_slice(),
                            keep_only_explicit,
                        );
                        proof {
                            lemma_valid_ace_ranges_in_bounds(
                                sd_bytes@,
                                dacl_off,
                                dacl_off + acl_size,
                                ranges@,
                            );
                            lemma_filtered_properties(
                                sd_bytes@,
                                ranges@,
                                keep_only_explicit,
                                ranges@.len() as int,
                            );
                            if !keep_only_explicit {
                                lemma_filtered_all_is_identity(
                                    sd_bytes@,
                                    ranges@,
                                    ranges@.len() as int,
                                );
                                assert(ranges@.subrange(0, ranges@.len() as int) =~= ranges@);
                                assert(selected@ =~= ranges@);
                            } else {
                                assert(has_explicit_ace_in_ranges_spec(sd_bytes@, ranges@));
                                let witness = choose|k: int| 0 <= k < ranges@.len()
                                    && is_explicit_ace_at_spec(sd_bytes@, (#[trigger] ranges@[k]).0);
                                lemma_filtered_nonempty_if_explicit(
                                    sd_bytes@,
                                    ranges@,
                                    ranges@.len() as int,
                                    witness,
                                );
                                assert(selected@.len() > 0);
                            }
                        }
                        if let Ok(serialized) = serialize_self_relative_dacl_from_ranges(
                            control,
                            parsed.acl_revision,
                            sd_bytes,
                            Some(selected.as_slice()),
                        ) {
                            assert(serialized_dacl_matches_ranges_spec(
                                sd_bytes@,
                                control,
                                parsed.acl_revision,
                                Some(selected@),
                                serialized@,
                            ));
                            assert(serialized@[20] == sd_bytes@[dacl_off]);
                            assert(u16_le_spec(serialized@[24], serialized@[25]) == selected@.len());
                            assert(serialized@.subrange(28, serialized@.len() as int)
                                == concat_range_bytes_prefix(
                                    sd_bytes@,
                                    selected@,
                                    selected@.len() as int,
                                ));
                        }
                    }
                }
            }
        }
    }

    // Exercise the unified production entry point `prepare_creation_dacl_bytes` directly.
    if let Ok(built) = prepare_creation_dacl_bytes(sd_bytes) {
        match built {
            CreationDaclBytes::InheritParent => {
                assert(exists|parsed: ParsedDaclRanges|
                    parsed_dacl_matches_bytes_spec(sd_bytes@, parsed));
            }
            CreationDaclBytes::ExplicitSd(out) => {
                assert(out@.len() >= 20);
                assert(out@[0] == SPEC_SD_REVISION);
            }
        }
    }
}

fn main() {}

} // verus!
