#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-fs`'s confined filesystem boundary
//! (`rust/crates/rime-fs/src/fs_abi.rs`).
//!
//! Includes `rust/crates/rime-fs/src/fs_abi.rs` directly via `#[path]` (zero shadow model) and
//! proves:
//! - Single-component path confinement across Unix byte names and temp prefixes;
//! - Unix `fstatat` mode classification and non-widening temporary file creation modes;
//! - Total bounded regular-file read planning and streaming byte-comparison chunk safety.

#[path = "../crates/rime-fs/src/fs_abi.rs"]
pub mod fs_abi;

use vstd::prelude::*;

use fs_abi::*;

verus! {

/// Proves single-component confinement across Unix byte names and `PrivateTempDir` prefixes,
/// including that every valid temp-dir prefix is automatically a valid single Unix path component.
fn verify_component_and_temp_prefix_confinement(prefix: &[u8], unix_name: &[u8]) {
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

fn main() {}

} // verus!
