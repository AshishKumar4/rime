//! Shared sealed FFI boundary primitives compiled directly by Cargo AND verified directly by
//! Verus (`rust/verus/rime_xla_c_api.rs` and `rust/verus/rime_ffi_abi.rs`).
//!
//! Owns the single canonical implementation of:
//! 1. Lifetime-bound, provenance-preserving raw byte-slice permissions (`RawSlicePerm<'a>`) and
//!    non-wrapping byte-range disjointness (`ranges_disjoint_nat`).
//! 2. Defensive raw byte-slice reader (`read_raw_byte_slice`) shared by both `rime-xla` and
//!    `rime-ffi`.
//! 3. Panic-free `extern "C"` unwind containment (`catch_unwind_draining`) draining finite
//!    panic-on-drop chains over `Copy` handlers and arguments.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof_with {
    ($($tt:tt)*) => {};
}

/// Marker returned when [`catch_unwind_draining`] intercepts an unwind before it crosses `extern "C"`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindCaught;

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    /// Non-overlapping half-open byte ranges `[a_addr, a_addr + a_len)` and
    /// `[b_addr, b_addr + b_len)` (empty ranges are vacuously disjoint).
    pub open spec fn ranges_disjoint_nat(
        a_addr: nat,
        a_len: nat,
        b_addr: nat,
        b_len: nat,
    ) -> bool {
        a_len == 0
            || b_len == 0
            || a_addr + a_len <= b_addr
            || b_addr + b_len <= a_addr
    }
}

/// Sealed capability tokens and audited minimal `external_body` FFI primitives (manifested in
/// `rust/verus/TRUST_SURFACE.json`).
///
/// Keeping [`RawSlicePerm`]'s fields private inside this child module prevents verified callers
/// from forging or mutating ghost permissions or stripping pointer provenance.
pub mod raw_tokens {
    use super::*;

    #[cfg(verus_keep_ghost)]
    vstd::prelude::verus! {
        /// Lifetime-bound ghost read permission witnessing that `[ptr, ptr + len)` holds `bytes`
        /// stably for `'a`, retaining the original pointer with its provenance and a non-wrapping
        /// address range. Constructible only from a real borrowed `&'a [u8]` via
        /// [`borrow_raw_slice`].
        pub tracked struct RawSlicePerm<'a> {
            ghost ptr: *const u8,
            ghost len: usize,
            ghost bytes: Seq<u8>,
            ghost _borrow: core::marker::PhantomData<&'a [u8]>,
        }

        impl<'a> RawSlicePerm<'a> {
            pub closed spec fn ptr(&self) -> *const u8 {
                self.ptr
            }

            pub closed spec fn len(&self) -> usize {
                self.len
            }

            pub closed spec fn bytes(&self) -> Seq<u8> {
                self.bytes
            }

            pub open spec fn valid_for(&self, ptr: *const u8, len: usize) -> bool {
                self.ptr() == ptr
                    && self.len() == len
                    && self.bytes().len() == len as int
                    && (len == 0 || ptr.addr() != 0)
                    && (ptr.addr() as nat + len as nat <= usize::MAX as nat)
            }

            pub open spec fn disjoint_from_range(&self, other_addr: nat, other_len: nat) -> bool {
                ranges_disjoint_nat(
                    self.ptr().addr() as nat,
                    self.len() as nat,
                    other_addr,
                    other_len,
                )
            }
        }
    }

    /// Borrows a real Rust byte slice into raw `(ptr, len)` paired with a provenance-preserving,
    /// lifetime-bound [`RawSlicePerm<'a>`] token.
    #[cfg_attr(verus_keep_ghost, verifier::external_body)]
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        ret =>
        with Tracked(perm): Tracked<&mut Option<RawSlicePerm<'a>>>
        requires
            input@.len() <= isize::MAX as usize,
        ensures
            ret.1 == input@.len(),
            match *final(perm) {
                Some(p) => p.valid_for(ret.0, ret.1) && p.bytes() == input@,
                None => false,
            },
    ))]
    // Explicit `'a` is bound by `verus_spec`'s `Tracked<&mut Option<RawSlicePerm<'a>>>` parameter.
    #[allow(dead_code, clippy::needless_lifetimes)]
    pub fn borrow_raw_slice<'a>(input: &'a [u8]) -> (*const u8, usize) {
        (input.as_ptr(), input.len())
    }

    /// Constructs a shared byte slice from a validated non-null raw pointer and length whose
    /// provenance and non-wrapping byte range are witnessed by [`RawSlicePerm<'a>`].
    ///
    /// # Safety
    /// `0 < len <= isize::MAX`, `ptr` is non-null, and `ptr` must carry valid provenance for `len`
    /// initialized, immutable bytes across the entire lifetime `'a`.
    #[cfg_attr(verus_keep_ghost, verifier::external_body)]
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        ret =>
        with Tracked(perm): Tracked<&'a RawSlicePerm<'a>>
        requires
            0 < len,
            len <= isize::MAX as usize,
            ptr.addr() != 0,
            perm.valid_for(ptr, len),
        ensures
            ret@ == perm.bytes(),
    ))]
    // Explicit `'a` ties `verus_spec`'s `Tracked<&'a RawSlicePerm<'a>>` to the returned slice.
    #[allow(clippy::needless_lifetimes)]
    pub unsafe fn slice_from_raw_parts_checked<'a>(
        ptr: *const u8,
        len: usize,
        _borrow: core::marker::PhantomData<&'a [u8]>,
    ) -> &'a [u8] {
        // SAFETY: `0 < len <= isize::MAX`, `ptr` is non-null, and `perm` witnesses the exact
        // pointer (with provenance) and non-wrapping readable byte range stably for `'a`.
        unsafe { slice::from_raw_parts(ptr, len) }
    }

    /// Trusted unwind containment seam for `extern "C"` boundaries.
    ///
    /// Trust contract:
    /// - Both `arg: Copy` and `handler: Copy` statically forbid `Drop` captures, so dropping them
    ///   on any early return before this boundary cannot unwind across `extern "C"`.
    /// - Invokes `handler(arg)` inside `std::panic::catch_unwind`.
    /// - On normal return, returns `Ok(value)`.
    /// - On unwind, drains any finite chain of secondary panics raised while dropping the caught
    ///   payload inside `catch_unwind` and returns `Err(UnwindCaught)`, never unwinding across
    ///   `extern "C"` or leaking memory.
    #[cfg_attr(verus_keep_ghost, verifier::external_body)]
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        ret =>
        ensures
            true,
    ))]
    pub fn catch_unwind_draining<A, T, F>(arg: A, handler: F) -> Result<T, UnwindCaught>
    where
        A: Copy,
        F: FnOnce(A) -> T + Copy,
    {
        match catch_unwind(AssertUnwindSafe(move || handler(arg))) {
            Ok(v) => Ok(v),
            Err(mut payload) => {
                loop {
                    match catch_unwind(AssertUnwindSafe(move || drop(payload))) {
                        Ok(()) => return Err(UnwindCaught),
                        Err(nested) => payload = nested,
                    }
                }
            }
        }
    }
}

pub use raw_tokens::*;

/// Validates a raw C byte span `(ptr, len)` against `max_bytes` before borrowing a Rust byte slice
/// whose lifetime `'a` is bound to `perm`. Returns `&[]` safely when `len == 0` without
/// dereferencing a possibly-null or dangling pointer.
///
/// # Safety
/// If `0 < len <= max_bytes` and `ptr` is non-null, `ptr` must carry valid provenance for `len`
/// initialized, immutable bytes across the entire lifetime `'a`, and `max_bytes <= isize::MAX`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    with Tracked(perm): Tracked<&'a Option<RawSlicePerm<'a>>>
    requires
        max_bytes <= isize::MAX as usize,
        (0 < len && len <= max_bytes && ptr.addr() != 0) ==>
            match *perm {
                Some(p) => p.valid_for(ptr, len),
                None => false,
            },
    ensures
        len == 0 ==> match ret { Ok(s) => s@.len() == 0, Err(_) => false },
        len > max_bytes ==> match ret { Err(_) => true, Ok(_) => false },
        (0 < len && len <= max_bytes && ptr.addr() == 0) ==>
            match ret { Err(_) => true, Ok(_) => false },
        (0 < len && len <= max_bytes && ptr.addr() != 0) ==>
            match (ret, perm) {
                (Ok(s), Some(p)) => s@ == p.bytes(),
                _ => false,
            },
))]
// Explicit `'a` ties `verus_spec`'s `Tracked<&'a Option<RawSlicePerm<'a>>>` to the returned slice.
#[allow(clippy::needless_lifetimes)]
pub unsafe fn read_raw_byte_slice<'a>(
    ptr: *const u8,
    len: usize,
    max_bytes: usize,
    borrow: core::marker::PhantomData<&'a [u8]>,
) -> Result<&'a [u8], &'static str> {
    if len == 0 {
        return Ok(&[]);
    }
    if len > max_bytes {
        return Err("raw byte span exceeds maximum allowed length");
    }
    if ptr.addr() == 0 {
        return Err("raw byte span has null pointer with non-zero length");
    }
    // SAFETY: `0 < len <= max_bytes <= isize::MAX`, `ptr` is non-null, and caller guarantees
    // `ptr` carries provenance for `len` readable bytes stably for `'a`.
    let bytes = unsafe {
        proof_with!(Tracked(match perm {
            Some(p) => p,
            None => {
                assert(false);
                proof_from_false()
            }
        }));
        slice_from_raw_parts_checked(ptr, len, borrow)
    };
    Ok(bytes)
}
