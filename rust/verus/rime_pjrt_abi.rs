#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-pjrt`'s production `unsafe` PJRT & XLA FFI
//! C-ABI boundary (`rust/crates/rime-pjrt/src/abi/pjrt_abi.rs` + shared
//! `rust/crates/rime-ffi/src/abi_primitives.rs`).
//!
//! Includes `rust/crates/rime-pjrt/src/abi/pjrt_abi.rs` directly via `#[path]` (zero shadow model)
//! and proves unboundedly:
//! 1. Versioned C-ABI struct header, optional-field wraparound safety, and exact struct-array
//!    stride + slice byte-length bounds (`<= isize::MAX`).
//! 2. Raw host-transfer range bounds (`offset + transfer_size <= buffer_bytes`, `<= isize::MAX`).
//! 3. Non-negative shape dimension & exact dense byte-extent non-overflow (`<= isize::MAX`).
//! 4. Strided host-transfer layout safety: for EVERY valid multi-index `0 <= idx[j] < dims[j]` and
//!    EVERY left-to-right accumulation prefix `0 <= k <= rank`, the mathematical byte offset stays
//!    within `[min_offset, max_end - elem_bytes]` and `[-i64::MAX, i64::MAX]` with
//!    `max_end - min_offset == total_bytes <= isize::MAX`, specializing to `[0, total_bytes)` when
//!    all active strides are non-negative.
//! 5. FFI array-attribute byte-length exactness and provenance-preserving lifetime-bound raw
//!    byte-slice reading.

#[path = "../crates/rime-pjrt/src/abi/pjrt_abi.rs"]
pub mod pjrt_abi;

use vstd::prelude::*;

use pjrt_abi::*;

verus! {

/// Proves versioned struct-size, wraparound-free optional-field checking, slice byte-length
/// overflow checking, and exact struct-array stride + slice byte-length bounds.
fn verify_struct_header_field_and_array_stride(
    actual_size: usize,
    min_size: usize,
    field_offset: usize,
    field_size: usize,
    elem_size: usize,
    count: usize,
) {
    let ok_size = validate_struct_size(actual_size, min_size);
    assert(ok_size <==> actual_size >= min_size);

    let ok_field = field_within_struct(actual_size, field_offset, field_size);
    assert(ok_field <==> (field_offset as nat + field_size as nat <= actual_size as nat));

    let ok_slice = validate_slice_bytes(elem_size, count);
    assert(ok_slice <==> (count as nat) * (elem_size as nat) <= isize::MAX as nat);

    let ok_stride = validate_struct_array_stride(actual_size, min_size, elem_size, count);
    assert(ok_stride <==> valid_struct_array_stride_spec(actual_size, min_size, elem_size, count));

    // Concrete witnesses: wraparound field offset is rejected; mismatched multi-element struct
    // stride and > isize::MAX byte count are rejected; empty arrays always succeed.
    let wrap_field = field_within_struct(64, usize::MAX, 8);
    assert(!wrap_field);
    let exact_field = field_within_struct(64, 56, 8);
    assert(exact_field);
    let past_field = field_within_struct(64, 57, 8);
    assert(!past_field);
    let bad_slice = validate_slice_bytes(8, usize::MAX);
    assert(!bad_slice);
    let ok_zst_slice = validate_slice_bytes(0, usize::MAX);
    assert(ok_zst_slice);
    let empty_arr = validate_struct_array_stride(0, 48, 48, 0);
    assert(empty_arr);
    let valid_arr = validate_struct_array_stride(48, 48, 48, 4);
    assert(valid_arr);
    let short_arr = validate_struct_array_stride(40, 32, 48, 2);
    assert(!short_arr);
    let wide_arr = validate_struct_array_stride(64, 48, 48, 1);
    assert(!wide_arr);
    let huge_arr = validate_struct_array_stride(48, 48, 48, usize::MAX);
    assert(!huge_arr);
}

/// Proves raw buffer copy range checking, FFI array-attribute byte validation, and raw shape
/// dimension non-negativity + byte-product non-overflow.
fn verify_raw_copy_shape_and_ffi_array_bounds(
    buffer_bytes: usize,
    offset: i64,
    transfer_size: i64,
    elem_bytes: usize,
    count: usize,
    actual_bytes: usize,
    raw_dims: &[i64],
) {
    let copy_res = validate_raw_copy_range(buffer_bytes, offset, transfer_size);
    match copy_res {
        Some((off, len)) => {
            assert(off as int == offset as int && len as int == transfer_size as int);
            assert(len <= isize::MAX as usize);
            assert(off as nat + len as nat <= buffer_bytes as nat);
        }
        None => {
            assert(!valid_raw_copy_range_spec(buffer_bytes, offset, transfer_size));
        }
    }
    let bad_neg = validate_raw_copy_range(16, -1, 4);
    assert(bad_neg.is_none());
    let bad_end = validate_raw_copy_range(16, 12, 5);
    assert(bad_end.is_none());
    let bad_ovf = validate_raw_copy_range(16, i64::MAX, 1);
    assert(bad_ovf.is_none());
    let good_copy = validate_raw_copy_range(16, 12, 4);
    assert(good_copy == Some((12usize, 4usize)));

    let ffi_ok = validate_ffi_array_bytes(elem_bytes, count, actual_bytes);
    assert(
        ffi_ok
            <==> (elem_bytes > 0
                && actual_bytes <= isize::MAX as usize
                && (count as nat) * (elem_bytes as nat) == actual_bytes as nat)
    );
    let ffi_zero_elem = validate_ffi_array_bytes(0, 0, 0);
    assert(!ffi_zero_elem);
    let ffi_ovf = validate_ffi_array_bytes(4, usize::MAX, 4);
    assert(!ffi_ovf);
    let ffi_good = validate_ffi_array_bytes(4, 3, 12);
    assert(ffi_good);

    let shape_res = validate_raw_shape_dims(elem_bytes, raw_dims);
    match shape_res {
        Ok(total) => {
            assert(all_dims_nonneg(raw_dims@, raw_dims@.len() as int));
            assert(!shape_dims_overflow_spec(elem_bytes as nat, raw_dims@));
            assert(total <= isize::MAX as usize);
            assert(total as nat == shape_bytes_prefix(elem_bytes as nat, raw_dims@, raw_dims@.len() as int));
        }
        Err(ShapeDimError::NegativeDim) => {
            assert(!all_dims_nonneg(raw_dims@, raw_dims@.len() as int));
        }
        Err(ShapeDimError::Overflow) => {
            assert(all_dims_nonneg(raw_dims@, raw_dims@.len() as int));
            assert(shape_dims_overflow_spec(elem_bytes as nat, raw_dims@));
        }
    }
}

/// Proves that whenever `validate_strided_span` accepts a non-empty layout, EVERY valid multi-index
/// `idx` and EVERY left-to-right partial prefix `k` stays strictly inside `[min_offset, max_end]`
/// and `[-i64::MAX, i64::MAX]` with `max_end - min_offset == total_bytes <= isize::MAX`, and
/// specializes to `[0, total_bytes)` when all active strides are non-negative.
fn verify_strided_span_bounds_all_indices(
    elem_bytes: usize,
    dims: &[u64],
    strides: &[i64],
    idx: &[u64],
    prefix_k: usize,
)
    requires
        idx@.len() == dims@.len(),
        prefix_k <= dims@.len(),
        forall|j: int| 0 <= j < dims@.len() ==> (#[trigger] idx@[j]) < dims@[j],
{
    let res = validate_strided_span(elem_bytes, dims, strides);
    match res {
        Ok(span) if !span.empty => {
            proof {
                let n = dims@.len() as int;
                // Full multi-index offset lies within `[span.min_offset, span.max_end - elem_bytes]`.
                lemma_strided_offset_within_span(dims@, strides@, idx@, n);
                let full_off = index_byte_offset_prefix(idx@, strides@, n);
                assert(span.min_offset as int <= full_off);
                assert(full_off + elem_bytes as int <= span.max_end as int);
                assert(span.max_end as int - span.min_offset as int == span.total_bytes as int);
                assert(span.total_bytes <= isize::MAX as usize);
                assert(-(i64::MAX as int) <= full_off && full_off <= i64::MAX as int);
                assert(isize::MIN as int <= full_off && full_off <= isize::MAX as int);

                // Every left-to-right partial sum stays strictly within `[-i64::MAX, i64::MAX]`,
                // proving zero intermediate `i64` overflow in `client::strided`.
                let k = prefix_k as int;
                lemma_strided_offset_within_span(dims@, strides@, idx@, k);
                lemma_span_prefix_monotone(dims@, strides@, k, n);
                let part_off = index_byte_offset_prefix(idx@, strides@, k);
                assert(span.min_offset as int <= part_off);
                assert(part_off <= pos_span_prefix(dims@, strides@, n) as int);
                assert(-(i64::MAX as int) <= part_off && part_off <= i64::MAX as int);

                // Non-negative active strides guarantee `[0, total_bytes)`.
                if all_active_strides_nonneg(dims@, strides@, n) {
                    lemma_nonneg_strides_zero_neg_span(dims@, strides@, n);
                    assert(span.min_offset == 0);
                    assert(span.max_end == span.total_bytes);
                    assert(0 <= full_off && full_off + elem_bytes as int <= span.total_bytes as int);
                }
            }
        }
        Ok(span) => {
            assert(span.empty && has_zero_dim(dims@, dims@.len() as int));
            assert(span.min_offset == 0 && span.max_end == 0 && span.total_bytes == 0);
        }
        Err(StridedLayoutError::RankMismatch) => {
            assert(dims@.len() != strides@.len());
        }
        Err(StridedLayoutError::Overflow) => {
            assert(dims@.len() == strides@.len() && !has_zero_dim(dims@, dims@.len() as int));
            assert(strided_span_overflows_spec(elem_bytes as nat, dims@, strides@));
        }
    }
}

} // verus!

/// Proves provenance-preserving raw byte-slice reading (`abi_primitives::read_raw_byte_slice`) for
/// `memory_plan_lookup` keys and FFI `XLA_FFI_ByteSpan` strings across empty/null, oversize, and
/// valid borrowed spans.
#[verus_spec]
pub fn verify_raw_byte_span_for_plan_lookup<'a>(input: &'a [u8]) {
    proof_decl! {
        let tracked no_perm: Option<RawSlicePerm<'_>> = None;
    }
    let null_ptr: *const u8 = core::ptr::null();
    let max_bytes: usize = isize::MAX as usize;

    let empty_null = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(null_ptr, 0, max_bytes, core::marker::PhantomData)
    };
    proof! {
        assert(match empty_null { Ok(s) => s@.len() == 0, Err(_) => false });
    }

    let nonempty_null = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(null_ptr, 4, max_bytes, core::marker::PhantomData)
    };
    proof! {
        assert(nonempty_null.is_err());
    }

    let oversize = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(null_ptr, usize::MAX, max_bytes, core::marker::PhantomData)
    };
    proof! {
        assert(oversize.is_err());
    }

    if input.len() > 0 && input.len() <= max_bytes {
        proof_decl! {
            let tracked mut perm_opt: Option<RawSlicePerm<'a>> = None;
        }
        let (ptr, len) = {
            proof_with!(Tracked(&mut perm_opt));
            borrow_raw_slice(input)
        };
        let borrowed = unsafe {
            proof_with!(Tracked(&perm_opt));
            read_raw_byte_slice(ptr, len, max_bytes, core::marker::PhantomData)
        };
        proof! {
            assert(match borrowed {
                Ok(s) => s@ == input@,
                Err(_) => false,
            });
        }
    }
}

fn main() {}
