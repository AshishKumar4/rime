//! Unbounded Verus SMT verification harness for the production `rime-xla` C ABI (`c_api_abi.rs`).
//!
//! Includes the exact production source file (`rust/crates/rime-xla/src/c_api_abi.rs`) via
//! `#[path]` and proves end-to-end C caller safety across every legal and defensive ABI call
//! configuration: concrete nonempty borrowed `&'a [u8]` slices, exact caught-outcome status/slot
//! mapping, disjoint buffers, aliased out-parameters, null `out_res`, null `out_err`, both null,
//! zero-length dangling `req_ptr`, oversized `req_len`, null+nonzero `req_ptr`, and genuine
//! deallocation receipts via `free_buf_core`.

#[path = "../crates/rime-xla/src/c_api_abi.rs"]
pub mod c_api_abi;

use vstd::prelude::*;
use vstd::raw_ptr::{MemContents, PointsTo, ptr_mut_read};

use crate::c_api_abi::*;

/// Proves that allocating any byte vector (empty or non-empty) and releasing it via
/// `free_buf_core` preserves exact payload bytes and produces a matching release receipt
/// proving genuine deallocation for non-empty allocations.
#[verus_spec]
pub fn verify_alloc_free_roundtrip(data: Vec<u8>) {
    proof_decl! {
        let ghost expected = data@;
        let tracked mut perm = OwnedBufPerm::empty();
    }
    let buf = {
        proof_with!(Tracked(&mut perm));
        alloc_buf(data)
    };
    proof_decl! {
        let ghost pre_free = perm;
        assert(perm.bytes() == expected);
        assert(perm.matches(buf));
        if expected.len() == 0 {
            assert(buf == buf_empty_spec());
            assert(!perm.allocated());
        } else {
            assert(perm.allocated());
            assert(buf.ptr.addr() != 0);
            assert(buf.len == expected.len());
            assert(buf.len <= buf.cap);
        }
        let tracked mut receipt = FreedBufReceipt::pending();
    }
    unsafe {
        proof_with!(Tracked(perm), Tracked(&mut receipt));
        free_buf_core(buf);
    }
    proof! {
        assert(receipt.released(pre_free));
        assert(receipt.was_allocated() <==> expected.len() > 0);
    }
}

/// Proves that freeing any empty or zeroed `RimeXlaBuf` (null pointer or zero capacity,
/// regardless of `len`) is unconditionally a safe no-op with a non-allocated receipt.
#[verus_spec(
    requires
        buf.ptr.addr() == 0 || buf.cap == 0,
)]
pub fn verify_free_empty_noop(buf: RimeXlaBuf) {
    proof_decl! {
        let tracked perm = OwnedBufPerm::empty_for(buf);
        let ghost pre_free = perm;
        let tracked mut receipt = FreedBufReceipt::pending();
    }
    unsafe {
        proof_with!(Tracked(perm), Tracked(&mut receipt));
        free_buf_core(buf);
    }
    proof! {
        assert(receipt.released(pre_free) && !receipt.was_allocated());
    }
}

/// Proves that `read_req_slice` never dereferences a dangling non-null pointer when `req_len == 0`,
/// rejects `req_len > max_wire_bytes`, and rejects null `req_ptr` with non-zero length, even with
/// `req_perm = None`.
#[verus_spec(
    requires
        max_wire_bytes <= isize::MAX as usize,
        oversized_len > max_wire_bytes,
        0 < nonzero_len && nonzero_len <= max_wire_bytes,
)]
pub fn verify_read_req_defensive_cases(
    dangling_ptr: *const u8,
    oversized_len: usize,
    nonzero_len: usize,
    max_wire_bytes: usize,
) {
    proof_decl! {
        let tracked no_perm: Option<ReqSlicePerm<'_>> = None;
    }

    let zero_res = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(dangling_ptr, 0, max_wire_bytes, core::marker::PhantomData)
    };
    proof! {
        assert(match zero_res { Ok(s) => s@.len() == 0, Err(_) => false });
    }

    let over_res = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(dangling_ptr, oversized_len, max_wire_bytes, core::marker::PhantomData)
    };
    proof! {
        assert(match over_res { Err(_) => true, Ok(_) => false });
    }

    let null_req: *const u8 = core::ptr::null();
    let null_res = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(null_req, nonzero_len, max_wire_bytes, core::marker::PhantomData)
    };
    proof! {
        assert(match null_res { Err(_) => true, Ok(_) => false });
    }
}

/// Proves a concrete nonempty borrowed `&'a [u8]` slice can be passed through `borrow_req_slice`,
/// reconstructed verbatim by `read_req_slice` with tied lifetime `'a`, and when byte-range-disjoint
/// from the output slots, dispatched through `dispatch_c_api` and released with matching receipts.
#[verus_spec(
    status =>
    with Tracked(res_pt): Tracked<PointsTo<RimeXlaBuf>>,
         Tracked(err_pt): Tracked<PointsTo<RimeXlaBuf>>
    requires
        0 < input@.len(),
        input@.len() <= max_wire_bytes,
        max_wire_bytes <= isize::MAX as usize,
        out_res.addr() != 0,
        out_err.addr() != 0,
        out_res.addr() != out_err.addr(),
        out_res.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        out_err.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        ranges_disjoint_spec(
            out_res.addr() as nat,
            buf_slot_size_spec(),
            out_err.addr() as nat,
            buf_slot_size_spec(),
        ),
        res_pt.ptr() == out_res,
        err_pt.ptr() == out_err,
    ensures
        0 <= status && status <= 5,
)]
pub fn verify_caller_nonempty_borrowed_request<'a>(
    input: &'a [u8],
    max_wire_bytes: usize,
    out_res: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
    handler: impl FnOnce(&[u8]) -> DispatchOutcome + Copy,
) -> i32 {
    vstd::layout::layout_for_type_is_valid::<RimeXlaBuf>();
    proof_decl! {
        let tracked mut req_perm: Option<ReqSlicePerm<'a>> = None;
    }
    let (req_ptr, req_len) = {
        proof_with!(Tracked(&mut req_perm));
        borrow_raw_slice(input)
    };
    let read_back = unsafe {
        proof_with!(Tracked(&req_perm));
        read_raw_byte_slice(req_ptr, req_len, max_wire_bytes, core::marker::PhantomData)
    };
    proof! {
        assert(match read_back {
            Ok(s) => s@ == input@,
            Err(_) => false,
        });
    }

    let slot_size = core::mem::size_of::<RimeXlaBuf>();
    let req_end = req_ptr.addr() + req_len;
    let res_end = out_res.addr() + slot_size;
    let err_end = out_err.addr() + slot_size;
    let disjoint_res = req_end <= out_res.addr() || res_end <= req_ptr.addr();
    let disjoint_err = req_end <= out_err.addr() || err_end <= req_ptr.addr();
    if !(disjoint_res && disjoint_err) {
        return 2;
    }

    proof_decl! {
        let tracked mut perms = OutBufPerms::Disjoint { res: res_pt, err: err_pt };
        let tracked mut owned = DispatchOutOwned::empty();
    }
    let status = unsafe {
        proof_with!(Tracked(&mut perms), Tracked(&req_perm), Tracked(&mut owned));
        dispatch_c_api(
            req_ptr,
            req_len,
            max_wire_bytes,
            out_res,
            out_err,
            "out_res is null",
            "internal panic",
            handler,
        )
    };
    proof_decl! {
        let ghost pre_res = owned.res_owned;
        let ghost pre_err = owned.err_owned;
        let tracked (mut res_pt_after, mut err_pt_after) = match perms {
            OutBufPerms::Disjoint { res, err } => (res, err),
            _ => {
                assert(false);
                proof_from_false()
            }
        };
        let tracked mut res_receipt = FreedBufReceipt::pending();
        let tracked mut err_receipt = FreedBufReceipt::pending();
    }
    let res_buf = verus_exec_expr! { ptr_mut_read(out_res, Tracked(&mut res_pt_after)) };
    let err_buf = verus_exec_expr! { ptr_mut_read(out_err, Tracked(&mut err_pt_after)) };
    unsafe {
        proof_with!(Tracked(owned.res_owned), Tracked(&mut res_receipt));
        free_buf_core(res_buf);
    }
    unsafe {
        proof_with!(Tracked(owned.err_owned), Tracked(&mut err_receipt));
        free_buf_core(err_buf);
    }
    proof! {
        assert(res_receipt.released(pre_res));
        assert(err_receipt.released(pre_err));
    }
    status
}

/// Proves exact functional mapping of `finalize_dispatch_outcome` across all five caught-result
/// variants (`Ok(Ok)`, `Ok(Declined)`, `Ok(Reference)`, `Ok(Error(InvalidInput))`, `Ok(Error(CompileFailed))`,
/// and `Err(())` panic), ensuring status codes and output slots cannot be swapped.
#[verus_spec(
    status =>
    with Tracked(res_pt): Tracked<PointsTo<RimeXlaBuf>>,
         Tracked(err_pt): Tracked<PointsTo<RimeXlaBuf>>
    requires
        out_res.addr() != 0,
        out_err.addr() != 0,
        out_res.addr() != out_err.addr(),
        out_res.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        out_err.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        ranges_disjoint_spec(
            out_res.addr() as nat,
            buf_slot_size_spec(),
            out_err.addr() as nat,
            buf_slot_size_spec(),
        ),
        res_pt.ptr() == out_res,
        err_pt.ptr() == out_err,
        res_pt.opt_value() == MemContents::Init(buf_empty_spec()),
        err_pt.opt_value() == MemContents::Init(buf_empty_spec()),
        panic_msg@.len() > 0,
    ensures
        status == status_code_spec(outcome_status_spec(caught)),
)]
pub fn verify_finalize_outcome_exact_mapping(
    caught: Result<DispatchOutcome, UnwindCaught>,
    out_res: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
    panic_msg: &'static str,
) -> i32 {
    proof_decl! {
        let ghost caught_spec = caught;
        let tracked mut perms = OutBufPerms::Disjoint { res: res_pt, err: err_pt };
        let tracked mut owned = DispatchOutOwned::empty();
    }
    let status = unsafe {
        proof_with!(Tracked(&mut perms), Tracked(&mut owned));
        finalize_dispatch_outcome(caught, out_res, out_err, panic_msg)
    };
    proof_decl! {
        assert(status == status_code_spec(outcome_status_spec(caught_spec)));
        match caught_spec {
            Ok(DispatchOutcome::Ok(encoded)) => {
                assert(status == 0i32);
                assert(owned.res_owned.bytes() == encoded@);
                assert(!owned.err_owned.allocated());
            }
            Ok(DispatchOutcome::Declined(_)) => {
                assert(status == 1i32);
                assert(!owned.res_owned.allocated());
            }
            Ok(DispatchOutcome::Reference(_)) => {
                assert(status == 5i32);
                assert(!owned.res_owned.allocated());
            }
            Ok(DispatchOutcome::Error(RimeXlaErrorStatus::InvalidInput, _)) => {
                assert(status == 2i32);
                assert(!owned.res_owned.allocated());
            }
            Ok(DispatchOutcome::Error(RimeXlaErrorStatus::CompileFailed, _)) => {
                assert(status == 3i32);
                assert(!owned.res_owned.allocated());
            }
            Err(_) => {
                assert(status == 4i32);
                assert(!owned.res_owned.allocated());
                assert(owned.err_owned.allocated());
            }
        }
        let ghost pre_res = owned.res_owned;
        let ghost pre_err = owned.err_owned;
        let tracked (mut res_pt_after, mut err_pt_after) = match perms {
            OutBufPerms::Disjoint { res, err } => (res, err),
            _ => {
                assert(false);
                proof_from_false()
            }
        };
        let tracked mut res_receipt = FreedBufReceipt::pending();
        let tracked mut err_receipt = FreedBufReceipt::pending();
    }
    let res_buf = verus_exec_expr! { ptr_mut_read(out_res, Tracked(&mut res_pt_after)) };
    let err_buf = verus_exec_expr! { ptr_mut_read(out_err, Tracked(&mut err_pt_after)) };
    unsafe {
        proof_with!(Tracked(owned.res_owned), Tracked(&mut res_receipt));
        free_buf_core(res_buf);
    }
    unsafe {
        proof_with!(Tracked(owned.err_owned), Tracked(&mut err_receipt));
        free_buf_core(err_buf);
    }
    proof! {
        assert(res_receipt.released(pre_res));
        assert(err_receipt.released(pre_err));
    }
    status
}

/// Proves end-to-end disjoint C caller lifecycle: calls `dispatch_c_api` with byte-range-disjoint
/// `out_res` and `out_err` slots, verifies mutual exclusion and exact status/slot invariants,
/// reads both initialized slots, and releases both via `free_buf_core` with verified receipts.
#[verus_spec(
    status =>
    with Tracked(res_pt): Tracked<PointsTo<RimeXlaBuf>>,
         Tracked(err_pt): Tracked<PointsTo<RimeXlaBuf>>,
         Tracked(req_perm): Tracked<Option<ReqSlicePerm<'_>>>
    requires
        out_res.addr() != 0,
        out_err.addr() != 0,
        out_res.addr() != out_err.addr(),
        out_res.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        out_err.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        ranges_disjoint_spec(
            out_res.addr() as nat,
            buf_slot_size_spec(),
            out_err.addr() as nat,
            buf_slot_size_spec(),
        ),
        res_pt.ptr() == out_res,
        err_pt.ptr() == out_err,
        max_wire_bytes <= isize::MAX as usize,
        (0 < req_len && req_len <= max_wire_bytes && req_ptr.addr() != 0) ==>
            match req_perm {
                Some(p) =>
                    p.valid_for(req_ptr, req_len)
                        && req_disjoint_from_slot(p, out_res)
                        && req_disjoint_from_slot(p, out_err),
                None => false,
            },
    ensures
        0 <= status && status <= 5,
)]
pub fn verify_caller_disjoint_lifecycle(
    req_ptr: *const u8,
    req_len: usize,
    max_wire_bytes: usize,
    out_res: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
    handler: impl FnOnce(&[u8]) -> DispatchOutcome + Copy,
) -> i32 {
    proof_decl! {
        let tracked mut perms = OutBufPerms::Disjoint { res: res_pt, err: err_pt };
        let tracked mut owned = DispatchOutOwned::empty();
    }
    let status = unsafe {
        proof_with!(Tracked(&mut perms), Tracked(&req_perm), Tracked(&mut owned));
        dispatch_c_api(
            req_ptr,
            req_len,
            max_wire_bytes,
            out_res,
            out_err,
            "out_res is null",
            "internal panic",
            handler,
        )
    };
    proof_decl! {
        assert(!(owned.res_owned.allocated() && owned.err_owned.allocated()));
        let ghost pre_res = owned.res_owned;
        let ghost pre_err = owned.err_owned;
        let tracked (mut res_pt_after, mut err_pt_after) = match perms {
            OutBufPerms::Disjoint { res, err } => (res, err),
            _ => {
                assert(false);
                proof_from_false()
            }
        };
        let tracked mut res_receipt = FreedBufReceipt::pending();
        let tracked mut err_receipt = FreedBufReceipt::pending();
    }
    let res_buf = verus_exec_expr! { ptr_mut_read(out_res, Tracked(&mut res_pt_after)) };
    let err_buf = verus_exec_expr! { ptr_mut_read(out_err, Tracked(&mut err_pt_after)) };
    proof! {
        if status == status_code_spec(RimeXlaStatus::Ok) {
            assert(err_buf == buf_empty_spec());
        } else {
            assert(res_buf == buf_empty_spec());
        }
    }
    unsafe {
        proof_with!(Tracked(owned.res_owned), Tracked(&mut res_receipt));
        free_buf_core(res_buf);
    }
    unsafe {
        proof_with!(Tracked(owned.err_owned), Tracked(&mut err_receipt));
        free_buf_core(err_buf);
    }
    proof! {
        assert(res_receipt.released(pre_res));
        assert(err_receipt.released(pre_err));
    }
    status
}

/// Proves aliased out-parameters (`out_res == out_err`) are rejected with `InvalidInput`,
/// leaving the single slot zeroed and unallocated so freeing either handle is a safe no-op.
#[verus_spec(
    status =>
    with Tracked(slot_pt): Tracked<PointsTo<RimeXlaBuf>>,
         Tracked(req_perm): Tracked<Option<ReqSlicePerm<'_>>>
    requires
        slot_ptr.addr() != 0,
        slot_ptr.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        slot_pt.ptr() == slot_ptr,
        max_wire_bytes <= isize::MAX as usize,
        (0 < req_len && req_len <= max_wire_bytes && req_ptr.addr() != 0) ==>
            match req_perm {
                Some(p) =>
                    p.valid_for(req_ptr, req_len)
                        && req_disjoint_from_slot(p, slot_ptr),
                None => false,
            },
    ensures
        status == status_code_spec(RimeXlaStatus::InvalidInput),
)]
pub fn verify_caller_aliased_rejected(
    req_ptr: *const u8,
    req_len: usize,
    max_wire_bytes: usize,
    slot_ptr: *mut RimeXlaBuf,
    handler: impl FnOnce(&[u8]) -> DispatchOutcome + Copy,
) -> i32 {
    proof_decl! {
        let tracked mut perms = OutBufPerms::Aliased { slot: slot_pt };
        let tracked mut owned = DispatchOutOwned::empty();
    }
    let status = unsafe {
        proof_with!(Tracked(&mut perms), Tracked(&req_perm), Tracked(&mut owned));
        dispatch_c_api(
            req_ptr,
            req_len,
            max_wire_bytes,
            slot_ptr,
            slot_ptr,
            "out_res is null",
            "internal panic",
            handler,
        )
    };
    proof_decl! {
        assert(status == status_code_spec(RimeXlaStatus::InvalidInput));
        assert(!owned.res_owned.allocated());
        assert(!owned.err_owned.allocated());
        let ghost pre_res = owned.res_owned;
        let ghost pre_err = owned.err_owned;
        let tracked mut slot_after = match perms {
            OutBufPerms::Aliased { slot } => slot,
            _ => {
                assert(false);
                proof_from_false()
            }
        };
        let tracked mut r1 = FreedBufReceipt::pending();
        let tracked mut r2 = FreedBufReceipt::pending();
    }
    let slot_buf = verus_exec_expr! { ptr_mut_read(slot_ptr, Tracked(&mut slot_after)) };
    proof! {
        assert(slot_buf == buf_empty_spec());
    }
    unsafe {
        proof_with!(Tracked(owned.res_owned), Tracked(&mut r1));
        free_buf_core(slot_buf);
    }
    unsafe {
        proof_with!(Tracked(owned.err_owned), Tracked(&mut r2));
        free_buf_core(slot_buf);
    }
    proof! {
        assert(r1.released(pre_res) && !r1.was_allocated());
        assert(r2.released(pre_err) && !r2.was_allocated());
    }
    status
}

/// Proves null `out_res` (with non-null `out_err` or null `out_err`) never dereferences `out_res`,
/// returns `InvalidInput`, and cleans up `out_err` cleanly with a verified receipt.
#[verus_spec(
    with Tracked(err_pt): Tracked<PointsTo<RimeXlaBuf>>
    requires
        out_err.addr() != 0,
        out_err.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        err_pt.ptr() == out_err,
        max_wire_bytes <= isize::MAX as usize,
)]
pub fn verify_caller_null_out_res(
    max_wire_bytes: usize,
    out_err: *mut RimeXlaBuf,
    handler_a: impl FnOnce(&[u8]) -> DispatchOutcome + Copy,
    handler_b: impl FnOnce(&[u8]) -> DispatchOutcome + Copy,
) {
    let null_out: *mut RimeXlaBuf = core::ptr::null_mut();
    let null_req: *const u8 = core::ptr::null();
    proof_decl! {
        let tracked no_req: Option<ReqSlicePerm<'_>> = None;
        let tracked mut perms_err = OutBufPerms::ErrOnly { err: err_pt };
        let tracked mut owned1 = DispatchOutOwned::empty();
    }

    // 1. Null out_res + non-null out_err.
    let st1 = unsafe {
        proof_with!(Tracked(&mut perms_err), Tracked(&no_req), Tracked(&mut owned1));
        dispatch_c_api(
            null_req,
            0,
            max_wire_bytes,
            null_out,
            out_err,
            "out_res is null",
            "internal panic",
            handler_a,
        )
    };
    proof_decl! {
        assert(st1 == status_code_spec(RimeXlaStatus::InvalidInput));
        assert(!owned1.res_owned.allocated());
        let ghost pre_err = owned1.err_owned;
        let tracked mut err_after = match perms_err {
            OutBufPerms::ErrOnly { err } => err,
            _ => {
                assert(false);
                proof_from_false()
            }
        };
        let tracked mut err_receipt = FreedBufReceipt::pending();
    }
    let err_buf = verus_exec_expr! { ptr_mut_read(out_err, Tracked(&mut err_after)) };
    unsafe {
        proof_with!(Tracked(owned1.err_owned), Tracked(&mut err_receipt));
        free_buf_core(err_buf);
    }
    proof! {
        assert(err_receipt.released(pre_err));
    }

    // 2. Null out_res + null out_err.
    proof_decl! {
        let tracked mut perms_neither = OutBufPerms::Neither;
        let tracked mut owned2 = DispatchOutOwned::empty();
    }
    let st2 = unsafe {
        proof_with!(Tracked(&mut perms_neither), Tracked(&no_req), Tracked(&mut owned2));
        dispatch_c_api(
            null_req,
            0,
            max_wire_bytes,
            null_out,
            null_out,
            "out_res is null",
            "internal panic",
            handler_b,
        )
    };
    proof! {
        assert(st2 == status_code_spec(RimeXlaStatus::InvalidInput));
        assert(!owned2.res_owned.allocated() && !owned2.err_owned.allocated());
    }
}

/// Proves non-null `out_res` with null `out_err` never dereferences `out_err` and releases
/// `out_res` cleanly on every return status with a verified receipt.
#[verus_spec(
    status =>
    with Tracked(res_pt): Tracked<PointsTo<RimeXlaBuf>>,
         Tracked(req_perm): Tracked<Option<ReqSlicePerm<'_>>>
    requires
        out_res.addr() != 0,
        out_res.addr() as nat + buf_slot_size_spec() <= usize::MAX as nat,
        res_pt.ptr() == out_res,
        max_wire_bytes <= isize::MAX as usize,
        (0 < req_len && req_len <= max_wire_bytes && req_ptr.addr() != 0) ==>
            match req_perm {
                Some(p) =>
                    p.valid_for(req_ptr, req_len)
                        && req_disjoint_from_slot(p, out_res),
                None => false,
            },
    ensures
        0 <= status && status <= 5,
)]
pub fn verify_caller_null_out_err(
    req_ptr: *const u8,
    req_len: usize,
    max_wire_bytes: usize,
    out_res: *mut RimeXlaBuf,
    handler: impl FnOnce(&[u8]) -> DispatchOutcome + Copy,
) -> i32 {
    let null_err: *mut RimeXlaBuf = core::ptr::null_mut();
    proof_decl! {
        let tracked mut perms = OutBufPerms::ResOnly { res: res_pt };
        let tracked mut owned = DispatchOutOwned::empty();
    }
    let status = unsafe {
        proof_with!(Tracked(&mut perms), Tracked(&req_perm), Tracked(&mut owned));
        dispatch_c_api(
            req_ptr,
            req_len,
            max_wire_bytes,
            out_res,
            null_err,
            "out_res is null",
            "internal panic",
            handler,
        )
    };
    proof_decl! {
        assert(!owned.err_owned.allocated());
        let ghost pre_res = owned.res_owned;
        let tracked mut res_after = match perms {
            OutBufPerms::ResOnly { res } => res,
            _ => {
                assert(false);
                proof_from_false()
            }
        };
        let tracked mut res_receipt = FreedBufReceipt::pending();
    }
    let res_buf = verus_exec_expr! { ptr_mut_read(out_res, Tracked(&mut res_after)) };
    proof! {
        if status != status_code_spec(RimeXlaStatus::Ok) {
            assert(res_buf == buf_empty_spec());
        }
    }
    unsafe {
        proof_with!(Tracked(owned.res_owned), Tracked(&mut res_receipt));
        free_buf_core(res_buf);
    }
    proof! {
        assert(res_receipt.released(pre_res));
    }
    status
}
