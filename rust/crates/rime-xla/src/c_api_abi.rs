//! Verus-verified `unsafe` C ABI ownership, aliasing, and slice-validation kernel for `librime_xla.so`.
//!
//! This file is compiled directly into production `librime_xla.so` (under plain `cargo`, where
//! `cfg(verus_keep_ghost)` is false and every specification/proof attribute strips cleanly to
//! zero runtime overhead) AND included verbatim by `rust/verus/rime_xla_c_api.rs` for unbounded
//! SMT verification via Verus (`tools/verus.sh`). Every executable function compiles identical
//! runtime statements in both builds; there is no shadow model.

use std::ptr;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::raw_ptr::{MemContents, PointsTo};

#[path = "../../rime-ffi/src/abi_primitives.rs"]
pub mod abi_primitives;

pub use abi_primitives::*;
#[cfg(verus_keep_ghost)]
pub use abi_primitives::{RawSlicePerm as ReqSlicePerm, ranges_disjoint_nat as ranges_disjoint_spec};

#[cfg(not(verus_keep_ghost))]
macro_rules! proof_with {
    ($($t:tt)*) => {};
}

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($t:tt)*) => {};
}

/// Status codes returned across the C ABI (matching `enum RimeXlaStatus` in `rime_xla.h`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum RimeXlaStatus {
    Ok = 0,
    Declined = 1,
    InvalidInput = 2,
    CompileFailed = 3,
    InternalPanic = 4,
    Reference = 5,
}

/// Non-Ok, non-Declined, non-Panic error status codes produced by handlers.
///
/// Separating error statuses from [`RimeXlaStatus`] statically prevents an error branch from
/// returning `Ok`, `Declined`, `Reference`, or `InternalPanic` alongside an error diagnostic buffer.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RimeXlaErrorStatus {
    InvalidInput,
    CompileFailed,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
impl RimeXlaErrorStatus {
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        returns error_status_spec(self)
    ))]
    pub const fn to_status(self) -> RimeXlaStatus {
        match self {
            Self::InvalidInput => RimeXlaStatus::InvalidInput,
            Self::CompileFailed => RimeXlaStatus::CompileFailed,
        }
    }
}

/// Owned byte buffer returned across the C ABI (matching `struct RimeXlaBuf` in `rime_xla.h`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RimeXlaBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
impl RimeXlaBuf {
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        returns (RimeXlaBuf { ptr: ptr::null_mut(), len: 0, cap: 0 })
    ))]
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }
}

/// Typed outcome returned by a request handler inside [`dispatch_c_api`].
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
pub enum DispatchOutcome {
    Ok(Vec<u8>),
    Declined(String),
    Reference(String),
    Error(RimeXlaErrorStatus, String),
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub open spec fn buf_empty_spec() -> RimeXlaBuf {
        RimeXlaBuf { ptr: ptr::null_mut(), len: 0, cap: 0 }
    }

    pub open spec fn buf_is_empty_spec(b: RimeXlaBuf) -> bool {
        b.ptr.addr() == 0 || b.cap == 0
    }

    pub open spec fn buf_slot_size_spec() -> nat {
        vstd::layout::size_of::<RimeXlaBuf>()
    }

    pub open spec fn req_disjoint_from_slot<'a>(perm: ReqSlicePerm<'a>, slot: *mut RimeXlaBuf) -> bool {
        slot.addr() == 0 || perm.disjoint_from_range(slot.addr() as nat, buf_slot_size_spec())
    }

    pub open spec fn error_status_spec(e: RimeXlaErrorStatus) -> RimeXlaStatus {
        match e {
            RimeXlaErrorStatus::InvalidInput => RimeXlaStatus::InvalidInput,
            RimeXlaErrorStatus::CompileFailed => RimeXlaStatus::CompileFailed,
        }
    }

    pub open spec fn status_code_spec(s: RimeXlaStatus) -> i32 {
        match s {
            RimeXlaStatus::Ok => 0i32,
            RimeXlaStatus::Declined => 1i32,
            RimeXlaStatus::InvalidInput => 2i32,
            RimeXlaStatus::CompileFailed => 3i32,
            RimeXlaStatus::InternalPanic => 4i32,
            RimeXlaStatus::Reference => 5i32,
        }
    }

    pub open spec fn outcome_status_spec(caught: Result<DispatchOutcome, UnwindCaught>) -> RimeXlaStatus {
        match caught {
            Ok(DispatchOutcome::Ok(_)) => RimeXlaStatus::Ok,
            Ok(DispatchOutcome::Declined(_)) => RimeXlaStatus::Declined,
            Ok(DispatchOutcome::Reference(_)) => RimeXlaStatus::Reference,
            Ok(DispatchOutcome::Error(err_status, _)) => error_status_spec(err_status),
            Err(_) => RimeXlaStatus::InternalPanic,
        }
    }
}

/// Sealed capability module owning the private representations of [`OwnedBufPerm`] and
/// [`FreedBufReceipt`] together with the audited raw-memory and allocator primitives that mint or
/// consume them.
///
/// Verified code in the parent `c_api_abi` module and in external harnesses cannot access these
/// private fields or forge allocated ownership/release tokens without calling the audited
/// primitives below.
pub mod tokens {
    use std::ptr;

    #[cfg(verus_keep_ghost)]
    use vstd::prelude::*;
    #[cfg(verus_keep_ghost)]
    use vstd::raw_ptr::{MemContents, PointsTo};

    use super::RimeXlaBuf;
    #[cfg(verus_keep_ghost)]
    use super::{buf_empty_spec, buf_is_empty_spec};

    #[cfg(verus_keep_ghost)]
    vstd::prelude::verus! {
        /// Linear ownership token for a `RimeXlaBuf` returned across the C ABI.
        ///
        /// Neither `Copy` nor `Clone`: owning an allocated token guarantees the buffer is freed
        /// at most once (no double-free) and carries the exact `(ptr, len, cap)` allocator triple.
        pub tracked struct OwnedBufPerm {
            ghost ptr: *mut u8,
            ghost len: usize,
            ghost cap: usize,
            ghost bytes: Seq<u8>,
            ghost allocated: bool,
        }

        impl OwnedBufPerm {
            pub closed spec fn ptr(&self) -> *mut u8 { self.ptr }
            pub closed spec fn len(&self) -> usize { self.len }
            pub closed spec fn cap(&self) -> usize { self.cap }
            pub closed spec fn bytes(&self) -> Seq<u8> { self.bytes }
            pub closed spec fn allocated(&self) -> bool { self.allocated }

            pub open spec fn matches(&self, buf: RimeXlaBuf) -> bool {
                if self.allocated() {
                    buf.ptr == self.ptr()
                        && buf.len == self.len()
                        && buf.cap == self.cap()
                        && buf.ptr.addr() != 0
                        && 0 < buf.len
                        && buf.len <= buf.cap
                        && self.bytes().len() == buf.len as int
                } else {
                    buf_is_empty_spec(buf)
                        && self.bytes() == Seq::<u8>::empty()
                }
            }

            pub proof fn empty() -> (tracked res: Self)
                ensures
                    !res.allocated(),
                    res.bytes() == Seq::<u8>::empty(),
                    res.matches(buf_empty_spec()),
            {
                OwnedBufPerm {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                    bytes: Seq::empty(),
                    allocated: false,
                }
            }

            pub proof fn empty_for(buf: RimeXlaBuf) -> (tracked res: Self)
                requires
                    buf_is_empty_spec(buf),
                ensures
                    !res.allocated(),
                    res.bytes() == Seq::<u8>::empty(),
                    res.matches(buf),
            {
                OwnedBufPerm {
                    ptr: buf.ptr,
                    len: buf.len,
                    cap: buf.cap,
                    bytes: Seq::empty(),
                    allocated: false,
                }
            }
        }

        /// Unforgeable release receipt proving that an `OwnedBufPerm` was genuinely disposed of:
        /// outside this sealed `tokens` module, an allocated token can only produce a matching
        /// `FreedBufReceipt` by invoking `vec_drop_raw_buf`.
        pub tracked struct FreedBufReceipt {
            ghost ptr: *mut u8,
            ghost len: usize,
            ghost cap: usize,
            ghost was_allocated: bool,
            ghost is_released: bool,
        }

        impl FreedBufReceipt {
            pub closed spec fn ptr(&self) -> *mut u8 { self.ptr }
            pub closed spec fn len(&self) -> usize { self.len }
            pub closed spec fn cap(&self) -> usize { self.cap }
            pub closed spec fn was_allocated(&self) -> bool { self.was_allocated }
            pub closed spec fn is_released(&self) -> bool { self.is_released }

            pub open spec fn released(&self, perm: OwnedBufPerm) -> bool {
                self.is_released()
                    && self.was_allocated() == perm.allocated()
                    && self.ptr() == perm.ptr()
                    && self.len() == perm.len()
                    && self.cap() == perm.cap()
            }

            pub proof fn pending() -> (tracked res: Self)
                ensures
                    !res.is_released(),
            {
                FreedBufReceipt {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                    was_allocated: false,
                    is_released: false,
                }
            }

            pub proof fn empty_noop(tracked perm: OwnedBufPerm) -> (tracked res: Self)
                requires
                    !perm.allocated(),
                ensures
                    res.released(perm),
            {
                FreedBufReceipt {
                    ptr: perm.ptr,
                    len: perm.len,
                    cap: perm.cap,
                    was_allocated: false,
                    is_released: true,
                }
            }
        }

    }

    // Audited raw-memory and stdlib allocator primitives (manifested in rust/verus/TRUST_SURFACE.json).

    /// Single audited raw-write primitive shared identically by Verus and Cargo builds.
    #[cfg_attr(verus_keep_ghost, verifier::external_body)]
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        with Tracked(perm): Tracked<&mut PointsTo<RimeXlaBuf>>
        requires
            old(perm).ptr() == out,
        ensures
            final(perm).ptr() == out,
            final(perm).opt_value() == MemContents::Init(val),
    ))]
    #[inline(always)]
    pub unsafe fn write_buf_raw(out: *mut RimeXlaBuf, val: RimeXlaBuf) {
        // SAFETY: Caller holds exclusive write permission for `out`.
        unsafe { ptr::write(out, val) };
    }

    #[cfg_attr(verus_keep_ghost, verifier::external_body)]
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        ret =>
        with Tracked(out_perm): Tracked<&mut OwnedBufPerm>
        requires
            data@.len() > 0,
            !old(out_perm).allocated(),
        ensures
            final(out_perm).allocated(),
            final(out_perm).matches(ret),
            final(out_perm).bytes() == data@,
    ))]
    pub fn vec_into_raw_buf(mut data: Vec<u8>) -> RimeXlaBuf {
        data.shrink_to_fit();
        let ptr = data.as_mut_ptr();
        let len = data.len();
        let cap = data.capacity();
        std::mem::forget(data);
        RimeXlaBuf { ptr, len, cap }
    }

    #[cfg_attr(verus_keep_ghost, verifier::external_body)]
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        with Tracked(perm): Tracked<OwnedBufPerm>,
             Tracked(receipt): Tracked<&mut FreedBufReceipt>
        requires
            perm.allocated(),
            perm.matches(buf),
        ensures
            final(receipt).released(perm),
    ))]
    pub unsafe fn vec_drop_raw_buf(buf: RimeXlaBuf) {
        // SAFETY: Caller hands over linear `OwnedBufPerm` proving `(ptr, len, cap)` came from
        // `vec_into_raw_buf` and has not yet been freed.
        drop(unsafe { Vec::from_raw_parts(buf.ptr, buf.len, buf.cap) });
    }
}

pub use tokens::*;

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    /// Separation-logic bundle of the caller's writable `RimeXlaBuf` output slots.
    ///
    /// Covers every legal and defensive C caller configuration, including aliased pointers
    /// (`Aliased { slot }`) carrying a single linear `PointsTo<RimeXlaBuf>` permission and
    /// `Disjoint { res, err }` enforcing full byte-range non-overlap of both `RimeXlaBuf` slots.
    pub tracked enum OutBufPerms {
        Neither,
        ErrOnly { tracked err: PointsTo<RimeXlaBuf> },
        ResOnly { tracked res: PointsTo<RimeXlaBuf> },
        Aliased { tracked slot: PointsTo<RimeXlaBuf> },
        Disjoint { tracked res: PointsTo<RimeXlaBuf>, tracked err: PointsTo<RimeXlaBuf> },
    }

    impl OutBufPerms {
        pub open spec fn wf(&self, out_res: *mut RimeXlaBuf, out_err: *mut RimeXlaBuf) -> bool {
            match self {
                OutBufPerms::Neither => out_res.addr() == 0 && out_err.addr() == 0,
                OutBufPerms::ErrOnly { err } =>
                    out_res.addr() == 0
                        && out_err.addr() != 0
                        && out_err.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat
                        && err.ptr() == out_err,
                OutBufPerms::ResOnly { res } =>
                    out_res.addr() != 0
                        && out_err.addr() == 0
                        && out_res.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat
                        && res.ptr() == out_res,
                OutBufPerms::Aliased { slot } =>
                    out_res.addr() != 0
                        && out_err.addr() != 0
                        && out_res.addr() == out_err.addr()
                        && out_res.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat
                        && slot.ptr() == out_res
                        && slot.ptr() == out_err,
                OutBufPerms::Disjoint { res, err } =>
                    out_res.addr() != 0
                        && out_err.addr() != 0
                        && out_res.addr() != out_err.addr()
                        && out_res.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat
                        && out_err.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat
                        && ranges_disjoint_spec(
                            out_res.addr() as nat,
                            buf_slot_size_spec(),
                            out_err.addr() as nat,
                            buf_slot_size_spec(),
                        )
                        && res.ptr() == out_res
                        && err.ptr() == out_err,
            }
        }

        pub open spec fn same_shape(&self, other: &Self) -> bool {
            match (self, other) {
                (OutBufPerms::Neither, OutBufPerms::Neither) => true,
                (OutBufPerms::ErrOnly { .. }, OutBufPerms::ErrOnly { .. }) => true,
                (OutBufPerms::ResOnly { .. }, OutBufPerms::ResOnly { .. }) => true,
                (OutBufPerms::Aliased { .. }, OutBufPerms::Aliased { .. }) => true,
                (OutBufPerms::Disjoint { .. }, OutBufPerms::Disjoint { .. }) => true,
                _ => false,
            }
        }

        pub open spec fn res_val(&self) -> Option<MemContents<RimeXlaBuf>> {
            match self {
                OutBufPerms::ResOnly { res } => Some(res.opt_value()),
                OutBufPerms::Disjoint { res, .. } => Some(res.opt_value()),
                OutBufPerms::Aliased { slot } => Some(slot.opt_value()),
                OutBufPerms::Neither | OutBufPerms::ErrOnly { .. } => None,
            }
        }

        pub open spec fn err_val(&self) -> Option<MemContents<RimeXlaBuf>> {
            match self {
                OutBufPerms::ErrOnly { err } => Some(err.opt_value()),
                OutBufPerms::Disjoint { err, .. } => Some(err.opt_value()),
                OutBufPerms::Aliased { slot } => Some(slot.opt_value()),
                OutBufPerms::Neither | OutBufPerms::ResOnly { .. } => None,
            }
        }
    }

    /// Linear ownership pair populated by [`dispatch_c_api`] for the caller's cleanup calls.
    pub tracked struct DispatchOutOwned {
        pub tracked res_owned: OwnedBufPerm,
        pub tracked err_owned: OwnedBufPerm,
    }

    impl DispatchOutOwned {
        pub proof fn empty() -> (tracked res: Self)
            ensures
                !res.res_owned.allocated(),
                !res.err_owned.allocated(),
                res.res_owned.matches(buf_empty_spec()),
                res.err_owned.matches(buf_empty_spec()),
        {
            DispatchOutOwned {
                res_owned: OwnedBufPerm::empty(),
                err_owned: OwnedBufPerm::empty(),
            }
        }

        pub open spec fn matches_slots(&self, perms: &OutBufPerms) -> bool {
            match perms {
                OutBufPerms::Neither =>
                    !self.res_owned.allocated()
                        && !self.err_owned.allocated()
                        && self.res_owned.matches(buf_empty_spec())
                        && self.err_owned.matches(buf_empty_spec()),
                OutBufPerms::ErrOnly { err } =>
                    !self.res_owned.allocated()
                        && self.res_owned.matches(buf_empty_spec())
                        && match err.opt_value() {
                            MemContents::Init(b) => self.err_owned.matches(b),
                            MemContents::Uninit => false,
                        },
                OutBufPerms::ResOnly { res } =>
                    !self.err_owned.allocated()
                        && self.err_owned.matches(buf_empty_spec())
                        && match res.opt_value() {
                            MemContents::Init(b) => self.res_owned.matches(b),
                            MemContents::Uninit => false,
                        },
                OutBufPerms::Aliased { slot } =>
                    !self.res_owned.allocated()
                        && !self.err_owned.allocated()
                        && self.res_owned.matches(buf_empty_spec())
                        && self.err_owned.matches(buf_empty_spec())
                        && slot.opt_value() == MemContents::Init(buf_empty_spec()),
                OutBufPerms::Disjoint { res, err } =>
                    (match res.opt_value() {
                        MemContents::Init(b) => self.res_owned.matches(b),
                        MemContents::Uninit => false,
                    })
                        && (match err.opt_value() {
                            MemContents::Init(b) => self.err_owned.matches(b),
                            MemContents::Uninit => false,
                        }),
            }
        }
    }
}

// ============================================================================
// Remaining audited stdlib bridges (manifested in rust/verus/TRUST_SURFACE.json)
// ============================================================================

#[cfg_attr(verus_keep_ghost, verifier::external_body)]
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        (ret@.len() == 0) <==> (msg@.len() == 0),
        msg@.len() <= ret@.len(),
        ret@.len() <= 4 * msg@.len(),
        msg.is_ascii() ==> ret@.len() == msg@.len(),
))]
fn str_to_utf8_vec(msg: &str) -> Vec<u8> {
    msg.as_bytes().to_vec()
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    returns status_code_spec(s)
))]
#[inline(always)]
const fn status_as_i32(s: RimeXlaStatus) -> i32 {
    match s {
        RimeXlaStatus::Ok => 0,
        RimeXlaStatus::Declined => 1,
        RimeXlaStatus::InvalidInput => 2,
        RimeXlaStatus::CompileFailed => 3,
        RimeXlaStatus::InternalPanic => 4,
        RimeXlaStatus::Reference => 5,
    }
}

#[cfg(not(verus_keep_ghost))]
const _: () = {
    assert!(status_as_i32(RimeXlaStatus::Ok) == RimeXlaStatus::Ok as i32);
    assert!(status_as_i32(RimeXlaStatus::Declined) == RimeXlaStatus::Declined as i32);
    assert!(status_as_i32(RimeXlaStatus::InvalidInput) == RimeXlaStatus::InvalidInput as i32);
    assert!(status_as_i32(RimeXlaStatus::CompileFailed) == RimeXlaStatus::CompileFailed as i32);
    assert!(status_as_i32(RimeXlaStatus::InternalPanic) == RimeXlaStatus::InternalPanic as i32);
    assert!(status_as_i32(RimeXlaStatus::Reference) == RimeXlaStatus::Reference as i32);
};

// ============================================================================
// Verified production C ABI primitives (single executable body across builds)
// ============================================================================

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    with Tracked(perms): Tracked<&mut OutBufPerms>, Ghost(out_res): Ghost<*mut RimeXlaBuf>
    requires
        old(perms).wf(out_res, out_err),
        out_err.addr() != 0,
    ensures
        final(perms).wf(out_res, out_err),
        final(perms).same_shape(old(perms)),
        final(perms).err_val() == Some(MemContents::Init(val)),
        !(match *old(perms) { OutBufPerms::Aliased { .. } => true, _ => false }) ==>
            final(perms).res_val() == old(perms).res_val(),
))]
#[inline(always)]
unsafe fn write_out_err_slot(out_err: *mut RimeXlaBuf, val: RimeXlaBuf) {
    // SAFETY: `out_err` is non-null and writable per caller contract.
    unsafe {
        proof_with!(Tracked(match *perms {
            OutBufPerms::ErrOnly { err: ref mut e } => e,
            OutBufPerms::Aliased { slot: ref mut s } => s,
            OutBufPerms::Disjoint { res: _, err: ref mut e } => e,
            OutBufPerms::Neither | OutBufPerms::ResOnly { .. } => {
                assert(false);
                proof_from_false()
            }
        }));
        write_buf_raw(out_err, val);
    }
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    with Tracked(perms): Tracked<&mut OutBufPerms>, Ghost(out_err): Ghost<*mut RimeXlaBuf>
    requires
        old(perms).wf(out_res, out_err),
        out_res.addr() != 0,
        out_res.addr() != out_err.addr(),
    ensures
        final(perms).wf(out_res, out_err),
        final(perms).same_shape(old(perms)),
        final(perms).res_val() == Some(MemContents::Init(val)),
        final(perms).err_val() == old(perms).err_val(),
))]
#[inline(always)]
unsafe fn write_out_res_slot(out_res: *mut RimeXlaBuf, val: RimeXlaBuf) {
    // SAFETY: `out_res` is non-null and distinct from `out_err`.
    unsafe {
        proof_with!(Tracked(match *perms {
            OutBufPerms::ResOnly { res: ref mut r } => r,
            OutBufPerms::Disjoint { res: ref mut r, err: _ } => r,
            OutBufPerms::Neither | OutBufPerms::ErrOnly { .. } | OutBufPerms::Aliased { .. } => {
                assert(false);
                proof_from_false()
            }
        }));
        write_buf_raw(out_res, val);
    }
}

/// Transfers ownership of `data` into a C ABI [`RimeXlaBuf`]. Empty vectors become
/// [`RimeXlaBuf::empty()`] with zero heap allocation.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    with Tracked(out_perm): Tracked<&mut OwnedBufPerm>
    requires
        !old(out_perm).allocated(),
    ensures
        final(out_perm).matches(ret),
        final(out_perm).bytes() == data@,
        final(out_perm).allocated() <==> (data@.len() > 0),
        data@.len() == 0 ==> ret == buf_empty_spec(),
))]
pub fn alloc_buf(data: Vec<u8>) -> RimeXlaBuf {
    if data.is_empty() {
        proof! {
            *out_perm = OwnedBufPerm::empty();
        }
        return RimeXlaBuf::empty();
    }
    proof_with!(Tracked(out_perm));
    vec_into_raw_buf(data)
}

/// Releases an owned [`RimeXlaBuf`], handling empty/zeroed buffers as safe no-ops and reclaiming
/// allocated buffers with their exact `(ptr, len, cap)` via `tokens::vec_drop_raw_buf`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    with Tracked(perm): Tracked<OwnedBufPerm>,
         Tracked(receipt): Tracked<&mut FreedBufReceipt>
    requires
        perm.matches(buf),
    ensures
        final(receipt).released(perm),
))]
pub unsafe fn free_buf_core(buf: RimeXlaBuf) {
    if buf.ptr.addr() == 0 || buf.cap == 0 {
        proof! {
            *receipt = FreedBufReceipt::empty_noop(perm);
        }
        return;
    }
    if buf.len > buf.cap {
        proof! {
            assert(false);
        }
        return;
    }
    // SAFETY: `perm.matches(buf)` guarantees `perm.allocated()` and valid `(ptr, len, cap)`.
    unsafe {
        proof_with!(Tracked(perm), Tracked(receipt));
        vec_drop_raw_buf(buf);
    }
}

/// Writes an error diagnostic string into `out_err` when `out_err` is non-null.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    with Tracked(perms): Tracked<&mut OutBufPerms>,
         Ghost(out_res): Ghost<*mut RimeXlaBuf>,
         Tracked(err_owned): Tracked<&mut OwnedBufPerm>
    requires
        old(perms).wf(out_res, out_err),
        !old(err_owned).allocated(),
    ensures
        final(perms).wf(out_res, out_err),
        final(perms).same_shape(old(perms)),
        !(match *old(perms) { OutBufPerms::Aliased { .. } => true, _ => false }) ==>
            final(perms).res_val() == old(perms).res_val(),
        out_err.addr() == 0 ==> *final(err_owned) == *old(err_owned),
        out_err.addr() != 0 ==> match final(perms).err_val() {
            Some(MemContents::Init(b)) =>
                final(err_owned).matches(b)
                    && (final(err_owned).allocated() <==> (msg@.len() > 0))
                    && ((final(err_owned).bytes().len() == 0) <==> (msg@.len() == 0)),
            _ => false,
        },
))]
unsafe fn write_err_msg(out_err: *mut RimeXlaBuf, msg: &str) {
    if out_err.addr() != 0 {
        let bytes = str_to_utf8_vec(msg);
        let buf = {
            proof_with!(Tracked(err_owned));
            alloc_buf(bytes)
        };
        // SAFETY: `out_err` is non-null and writable per caller contract.
        unsafe {
            proof_with!(Tracked(perms), Ghost(out_res));
            write_out_err_slot(out_err, buf);
        }
    }
}

/// Maps a caught handler outcome (`Ok(DispatchOutcome)` or `Err(UnwindCaught)` panic) onto exact
/// C ABI status code, output slot writes, and linear buffer ownership tokens.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    with Tracked(perms): Tracked<&mut OutBufPerms>,
         Tracked(owned): Tracked<&mut DispatchOutOwned>
    requires
        old(perms).wf(out_res, out_err),
        out_res.addr() != 0,
        out_res.addr() != out_err.addr(),
        old(perms).res_val() == Some(MemContents::Init(buf_empty_spec())),
        out_err.addr() != 0 ==> old(perms).err_val() == Some(MemContents::Init(buf_empty_spec())),
        !old(owned).res_owned.allocated(),
        !old(owned).err_owned.allocated(),
        old(owned).res_owned.matches(buf_empty_spec()),
        old(owned).err_owned.matches(buf_empty_spec()),
    ensures
        final(perms).wf(out_res, out_err),
        final(perms).same_shape(old(perms)),
        final(owned).matches_slots(final(perms)),
        ret == status_code_spec(outcome_status_spec(caught)),
        0 <= ret && ret <= 5,
        !(final(owned).res_owned.allocated() && final(owned).err_owned.allocated()),
        match caught {
            Ok(DispatchOutcome::Ok(encoded)) =>
                final(owned).res_owned.bytes() == encoded@
                    && (final(owned).res_owned.allocated() <==> encoded@.len() > 0)
                    && !final(owned).err_owned.allocated()
                    && (out_err.addr() != 0 ==>
                        final(perms).err_val() == Some(MemContents::Init(buf_empty_spec()))),
            Ok(DispatchOutcome::Declined(reason)) | Ok(DispatchOutcome::Reference(reason)) =>
                !final(owned).res_owned.allocated()
                    && final(perms).res_val() == Some(MemContents::Init(buf_empty_spec()))
                    && (out_err.addr() != 0 ==>
                        (final(owned).err_owned.allocated() <==> (reason@.len() > 0))
                            && ((final(owned).err_owned.bytes().len() == 0) <==> (reason@.len() == 0))),
            Ok(DispatchOutcome::Error(_, msg)) =>
                !final(owned).res_owned.allocated()
                    && final(perms).res_val() == Some(MemContents::Init(buf_empty_spec()))
                    && (out_err.addr() != 0 ==>
                        (final(owned).err_owned.allocated() <==> (msg@.len() > 0))
                            && ((final(owned).err_owned.bytes().len() == 0) <==> (msg@.len() == 0))),
            Err(_) =>
                !final(owned).res_owned.allocated()
                    && final(perms).res_val() == Some(MemContents::Init(buf_empty_spec()))
                    && (out_err.addr() != 0 ==>
                        (final(owned).err_owned.allocated() <==> (panic_msg@.len() > 0))
                            && ((final(owned).err_owned.bytes().len() == 0) <==> (panic_msg@.len() == 0))),
        },
))]
pub unsafe fn finalize_dispatch_outcome(
    caught: Result<DispatchOutcome, UnwindCaught>,
    out_res: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
    panic_msg: &'static str,
) -> i32 {
    match caught {
        Ok(DispatchOutcome::Ok(encoded)) => {
            let buf = {
                proof_with!(Tracked(&mut owned.res_owned));
                alloc_buf(encoded)
            };
            // SAFETY: `out_res` is non-null and disjoint from `out_err`.
            unsafe {
                proof_with!(Tracked(perms), Ghost(out_err));
                write_out_res_slot(out_res, buf);
            }
            status_as_i32(RimeXlaStatus::Ok)
        }
        Ok(DispatchOutcome::Declined(reason)) => {
            // SAFETY: `out_err` is disjoint from `out_res` and null-checked inside `write_err_msg`.
            unsafe {
                proof_with!(Tracked(perms), Ghost(out_res), Tracked(&mut owned.err_owned));
                write_err_msg(out_err, reason.as_str());
            }
            status_as_i32(RimeXlaStatus::Declined)
        }
        Ok(DispatchOutcome::Reference(reason)) => {
            // SAFETY: `out_err` is disjoint from `out_res` and null-checked inside `write_err_msg`.
            unsafe {
                proof_with!(Tracked(perms), Ghost(out_res), Tracked(&mut owned.err_owned));
                write_err_msg(out_err, reason.as_str());
            }
            status_as_i32(RimeXlaStatus::Reference)
        }
        Ok(DispatchOutcome::Error(err_status, msg)) => {
            // SAFETY: `out_err` is disjoint from `out_res` and null-checked inside `write_err_msg`.
            unsafe {
                proof_with!(Tracked(perms), Ghost(out_res), Tracked(&mut owned.err_owned));
                write_err_msg(out_err, msg.as_str());
            }
            status_as_i32(err_status.to_status())
        }
        Err(_) => {
            // SAFETY: `out_err` is disjoint from `out_res` and null-checked inside `write_err_msg`.
            unsafe {
                proof_with!(Tracked(perms), Ghost(out_res), Tracked(&mut owned.err_owned));
                write_err_msg(out_err, panic_msg);
            }
            status_as_i32(RimeXlaStatus::InternalPanic)
        }
    }
}

/// Single audited `unsafe` C ABI entry seam shared by `rime_xla_plan_region` and
/// `rime_xla_compile_kernel`: validates null/aliased out-parameters, zeroes outputs on entry,
/// takes a `Copy` (zero-`Drop`) handler so early returns cannot unwind on drop, catches panics
/// before unwinding across FFI, and transfers buffer ownership cleanly.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    with Tracked(perms): Tracked<&mut OutBufPerms>,
         Tracked(req_perm): Tracked<&Option<ReqSlicePerm<'_>>>,
         Tracked(owned): Tracked<&mut DispatchOutOwned>
    requires
        old(perms).wf(out_res, out_err),
        !old(owned).res_owned.allocated(),
        !old(owned).err_owned.allocated(),
        old(owned).res_owned.matches(buf_empty_spec()),
        old(owned).err_owned.matches(buf_empty_spec()),
        max_wire_bytes <= isize::MAX as usize,
        (0 < req_len && req_len <= max_wire_bytes && req_ptr.addr() != 0) ==>
            match *req_perm {
                Some(p) =>
                    p.valid_for(req_ptr, req_len)
                        && req_disjoint_from_slot(p, out_res)
                        && req_disjoint_from_slot(p, out_err),
                None => false,
            },
    ensures
        final(perms).wf(out_res, out_err),
        final(perms).same_shape(old(perms)),
        final(owned).matches_slots(final(perms)),
        0 <= ret && ret <= 5,
        !(final(owned).res_owned.allocated() && final(owned).err_owned.allocated()),
        out_res.addr() == 0 ==> ret == status_code_spec(RimeXlaStatus::InvalidInput),
        (out_res.addr() != 0 && out_res.addr() == out_err.addr()) ==>
            ret == status_code_spec(RimeXlaStatus::InvalidInput)
                && final(perms).res_val() == Some(MemContents::Init(buf_empty_spec()))
                && !final(owned).res_owned.allocated()
                && !final(owned).err_owned.allocated(),
        (out_res.addr() != 0 && out_res.addr() != out_err.addr() && req_len > max_wire_bytes) ==>
            ret == status_code_spec(RimeXlaStatus::InvalidInput),
        (out_res.addr() != 0
            && out_res.addr() != out_err.addr()
            && 0 < req_len
            && req_len <= max_wire_bytes
            && req_ptr.addr() == 0) ==>
            ret == status_code_spec(RimeXlaStatus::InvalidInput),
        ret == status_code_spec(RimeXlaStatus::Ok) ==>
            !final(owned).err_owned.allocated()
                && (out_err.addr() != 0 ==>
                    final(perms).err_val() == Some(MemContents::Init(buf_empty_spec()))),
        ret != status_code_spec(RimeXlaStatus::Ok) ==>
            !final(owned).res_owned.allocated()
                && (out_res.addr() != 0 ==>
                    final(perms).res_val() == Some(MemContents::Init(buf_empty_spec()))),
))]
pub unsafe fn dispatch_c_api(
    req_ptr: *const u8,
    req_len: usize,
    max_wire_bytes: usize,
    out_res: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
    out_param_name: &'static str,
    panic_msg: &'static str,
    handler: impl FnOnce(&[u8]) -> DispatchOutcome + Copy,
) -> i32 {
    if out_err.addr() != 0 {
        // SAFETY: Caller contract for non-null `out_err`.
        unsafe {
            proof_with!(Tracked(perms), Ghost(out_res));
            write_out_err_slot(out_err, RimeXlaBuf::empty());
        }
    }
    if out_res.addr() == 0 {
        // SAFETY: `out_err` null-checked inside `write_err_msg`.
        unsafe {
            proof_with!(Tracked(perms), Ghost(out_res), Tracked(&mut owned.err_owned));
            write_err_msg(out_err, out_param_name);
        }
        return status_as_i32(RimeXlaStatus::InvalidInput);
    }
    if out_res.addr() == out_err.addr() {
        // Aliased out-parameters cannot safely carry distinct result and error ownership;
        // the single slot was already zeroed above so freeing either handle is a safe no-op.
        return status_as_i32(RimeXlaStatus::InvalidInput);
    }
    // SAFETY: `out_res` is non-null and disjoint from `out_err`.
    unsafe {
        proof_with!(Tracked(perms), Ghost(out_err));
        write_out_res_slot(out_res, RimeXlaBuf::empty());
    }

    // SAFETY: Caller contract for `req_ptr`/`req_len` (disjoint from `out_res` and `out_err`).
    let req_res = unsafe {
        proof_with!(Tracked(req_perm));
        read_raw_byte_slice(req_ptr, req_len, max_wire_bytes, core::marker::PhantomData)
    };
    let req_bytes = match req_res {
        Ok(bytes) => bytes,
        Err(msg) => {
            // SAFETY: `out_err` is disjoint from `out_res` and null-checked inside `write_err_msg`.
            unsafe {
                proof_with!(Tracked(perms), Ghost(out_res), Tracked(&mut owned.err_owned));
                write_err_msg(out_err, msg);
            }
            return status_as_i32(RimeXlaStatus::InvalidInput);
        }
    };

    let caught = catch_unwind_draining(req_bytes, handler);
    // SAFETY: `out_res` and `out_err` are initialized, disjoint, and unallocated.
    unsafe {
        proof_with!(Tracked(perms), Tracked(owned));
        finalize_dispatch_outcome(caught, out_res, out_err, panic_msg)
    }
}
