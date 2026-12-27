//! Formally verified (Verus unbounded SMT) filesystem boundary validation and mode/read planning
//! for `rime-fs`.
//!
//! Compiled directly by Cargo (under `#[cfg(not(verus_keep_ghost))]`) AND verified directly by
//! Verus (`rust/verus/rime_fs_abi.rs`, under `#[cfg(verus_keep_ghost)]`) with zero shadow models.
//! Every callable function is total (no Cargo-erased panicking preconditions).
//!
//! Verified scope:
//! 1. Single-component path confinement predicates for Unix byte names (`validate_unix_component_bytes`)
//!    and `PrivateTempDir` ASCII prefixes (`validate_temp_dir_prefix`).
//! 2. Unix `fstatat` entry classification (`classify_unix_stat_mode`) and non-widening temporary
//!    file creation mode calculation (`compute_temp_create_mode`).
//! 3. Bounded regular-file read planning (`plan_bounded_read`) and in-bounds streaming byte
//!    comparison chunk steps (`next_compare_chunk`).
//!
//! Raw POSIX syscalls in `unix.rs` (`openat`/`mkdirat`/`fstatat`/`fchmod`/`renameat`/`unlinkat`)
//! remain outside Verus as an explicitly documented OS syscall boundary.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

pub const MAX_READ_INITIAL_CAP: usize = 64 * 1024;

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub spec const SPEC_MAX_READ_INITIAL_CAP: usize = 65_536;
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_MAX_READ_INITIAL_CAP))]
#[inline]
pub const fn max_read_initial_cap() -> usize {
    65_536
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
