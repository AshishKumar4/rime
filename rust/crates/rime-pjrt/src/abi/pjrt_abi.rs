//! Formally verified (Verus unbounded SMT) core C-ABI boundary checks for `rime-pjrt`.
//!
//! Compiled directly by Cargo (under `#[cfg(not(verus_keep_ghost))]`) AND verified directly by
//! Verus (`rust/verus/rime_pjrt_abi.rs`, under `#[cfg(verus_keep_ghost)]`) with zero shadow models
//! and zero local `external_body` functions (sealed raw-slice borrow and unwind-containment
//! primitives are shared via `rust/crates/rime-ffi/src/abi_primitives.rs`).
//!
//! Owns:
//! 1. Versioned PJRT / XLA-FFI struct-header, optional-field, and struct-array stride validation
//!    (`validate_struct_size`, `field_within_struct`, `validate_struct_array_stride`).
//! 2. Raw buffer transfer slice bounds (`validate_raw_copy_range`).
//! 3. Non-negative shape-dimension & byte-extent validation (`validate_raw_shape_dims`).
//! 4. Strided host-transfer span validation (`validate_strided_span`), proving exact
//!    `[min_offset, max_end)` bounds and `i64`/`isize` non-overflow across every valid multi-index
//!    and every left-to-right accumulation prefix (supporting both forward and negative NumPy
//!    strides).
//! 5. FFI array-attribute byte-length validation (`validate_ffi_array_bytes`) and shared
//!    provenance-preserving raw byte-slice reading (`abi_primitives::read_raw_byte_slice`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[path = "../../../rime-ffi/src/abi_primitives.rs"]
#[allow(dead_code)]
pub mod abi_primitives;

#[allow(unused_imports)]
pub use abi_primitives::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

/// Reason a raw PJRT shape `(elem_bytes, raw_dims)` was rejected.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeDimError {
    NegativeDim,
    Overflow,
}

/// Reason a strided host layout `(elem_bytes, dims, strides)` was rejected.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StridedLayoutError {
    RankMismatch,
    Overflow,
}

/// Verified byte span `[min_offset, max_end)` covered by a strided host buffer layout.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub struct StridedSpan {
    /// `true` when at least one dimension is zero (no elements are read or written).
    pub empty: bool,
    /// Lowest byte offset relative to the caller's base pointer (`<= 0`).
    pub min_offset: i64,
    /// One byte past the highest element byte offset relative to the caller's base pointer.
    pub max_end: usize,
    /// Total byte span `max_end - min_offset` (`<= isize::MAX`), or `0` when `empty`.
    pub total_bytes: usize,
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    /// Exact struct-array stride safety predicate: empty arrays accept any header size; nonempty
    /// arrays require exact element-stride equality and Rust slice byte length `<= isize::MAX`.
    pub open spec fn valid_struct_array_stride_spec(
        first_size: usize,
        min_size: usize,
        elem_size: usize,
        count: usize,
    ) -> bool {
        count == 0
            || (elem_size > 0
                && first_size >= min_size
                && first_size == elem_size
                && (count as nat) * (elem_size as nat) <= isize::MAX as nat)
    }

    /// Exact raw buffer transfer slice predicate.
    pub open spec fn valid_raw_copy_range_spec(
        buffer_bytes: usize,
        offset: i64,
        transfer_size: i64,
    ) -> bool {
        offset >= 0
            && transfer_size >= 0
            && (transfer_size as int) <= isize::MAX as int
            && (offset as int) + (transfer_size as int) <= buffer_bytes as int
    }

    /// Every dimension in `dims[0..n]` is non-negative.
    pub open spec fn all_dims_nonneg(dims: Seq<i64>, n: int) -> bool {
        forall|j: int| 0 <= j < n ==> #[trigger] dims[j] >= 0
    }

    /// Exact product `elem_bytes * dims[0] * ... * dims[n - 1]` for non-negative `dims`.
    pub open spec fn shape_bytes_prefix(elem_bytes: nat, dims: Seq<i64>, n: int) -> nat
        decreases n,
    {
        if n <= 0 {
            elem_bytes
        } else {
            shape_bytes_prefix(elem_bytes, dims, n - 1)
                * (if dims[n - 1] >= 0 { dims[n - 1] as nat } else { 0nat })
        }
    }

    /// True when the raw shape's dense byte size overflows `usize` at some prefix or exceeds `isize::MAX`.
    pub open spec fn shape_dims_overflow_spec(elem_bytes: nat, dims: Seq<i64>) -> bool {
        shape_bytes_prefix(elem_bytes, dims, dims.len() as int) > isize::MAX as nat
            || exists|k: int| 0 <= k < dims.len()
                && ((#[trigger] dims[k]) as nat > usize::MAX as nat
                    || shape_bytes_prefix(elem_bytes, dims, k + 1) > usize::MAX as nat)
    }

    /// True when a non-empty strided layout's mathematical byte span exceeds `isize::MAX`.
    pub open spec fn strided_span_overflows_spec(
        elem_bytes: nat,
        dims: Seq<u64>,
        strides: Seq<i64>,
    ) -> bool {
        let n = dims.len() as int;
        neg_span_prefix(dims, strides, n) + pos_span_prefix(dims, strides, n) + elem_bytes
            > isize::MAX as nat
    }

    /// True if any dimension in `dims[0..n]` is zero.
    pub open spec fn has_zero_dim(dims: Seq<u64>, n: int) -> bool {
        exists|j: int| 0 <= j < n && #[trigger] dims[j] == 0
    }

    /// Maximum backward byte displacement contributed by one axis.
    pub open spec fn axis_neg_span(dim: u64, stride: i64) -> nat {
        if dim > 1 && stride < 0 {
            ((dim - 1) as nat) * ((-stride) as nat)
        } else {
            0nat
        }
    }

    /// Maximum forward byte displacement contributed by one axis.
    pub open spec fn axis_pos_span(dim: u64, stride: i64) -> nat {
        if dim > 1 && stride > 0 {
            ((dim - 1) as nat) * (stride as nat)
        } else {
            0nat
        }
    }

    /// Cumulative backward byte displacement across axes `0..k`.
    pub open spec fn neg_span_prefix(dims: Seq<u64>, strides: Seq<i64>, k: int) -> nat
        decreases k,
    {
        if k <= 0 {
            0nat
        } else {
            neg_span_prefix(dims, strides, k - 1) + axis_neg_span(dims[k - 1], strides[k - 1])
        }
    }

    /// Cumulative forward byte displacement across axes `0..k`.
    pub open spec fn pos_span_prefix(dims: Seq<u64>, strides: Seq<i64>, k: int) -> nat
        decreases k,
    {
        if k <= 0 {
            0nat
        } else {
            pos_span_prefix(dims, strides, k - 1) + axis_pos_span(dims[k - 1], strides[k - 1])
        }
    }

    /// Exact mathematical byte offset of multi-index `idx[0..k]` under `strides[0..k]`.
    pub open spec fn index_byte_offset_prefix(idx: Seq<u64>, strides: Seq<i64>, k: int) -> int
        decreases k,
    {
        if k <= 0 {
            0int
        } else {
            index_byte_offset_prefix(idx, strides, k - 1)
                + (idx[k - 1] as int) * (strides[k - 1] as int)
        }
    }

    /// True when every active axis (`dim > 1`) in `0..n` has a non-negative stride.
    pub open spec fn all_active_strides_nonneg(dims: Seq<u64>, strides: Seq<i64>, n: int) -> bool {
        forall|j: int| 0 <= j < n ==> (#[trigger] dims[j] <= 1 || #[trigger] strides[j] >= 0)
    }

    /// Monotonicity of `neg_span_prefix` and `pos_span_prefix` across prefixes.
    pub proof fn lemma_span_prefix_monotone(dims: Seq<u64>, strides: Seq<i64>, k: int, n: int)
        requires
            0 <= k <= n,
        ensures
            neg_span_prefix(dims, strides, k) <= neg_span_prefix(dims, strides, n),
            pos_span_prefix(dims, strides, k) <= pos_span_prefix(dims, strides, n),
        decreases n - k,
    {
        if k < n {
            lemma_span_prefix_monotone(dims, strides, k, n - 1);
        }
    }

    /// When every active axis has a non-negative stride, the backward displacement is identically 0.
    pub proof fn lemma_nonneg_strides_zero_neg_span(dims: Seq<u64>, strides: Seq<i64>, k: int)
        requires
            0 <= k,
            all_active_strides_nonneg(dims, strides, k),
        ensures
            neg_span_prefix(dims, strides, k) == 0nat,
        decreases k,
    {
        if k > 0 {
            lemma_nonneg_strides_zero_neg_span(dims, strides, k - 1);
            assert(dims[k - 1] <= 1 || strides[k - 1] >= 0);
        }
    }

    /// For every valid multi-index `idx` (`idx[j] < dims[j]`), every left-to-right partial byte
    /// offset stays within `[-neg_span_prefix(k), pos_span_prefix(k)]`.
    pub proof fn lemma_strided_offset_within_span(
        dims: Seq<u64>,
        strides: Seq<i64>,
        idx: Seq<u64>,
        k: int,
    )
        requires
            0 <= k <= dims.len(),
            strides.len() == dims.len(),
            idx.len() == dims.len(),
            forall|j: int| 0 <= j < k ==> (#[trigger] idx[j]) < dims[j],
        ensures
            -(neg_span_prefix(dims, strides, k) as int) <= index_byte_offset_prefix(idx, strides, k),
            index_byte_offset_prefix(idx, strides, k) <= pos_span_prefix(dims, strides, k) as int,
        decreases k,
    {
        if k > 0 {
            lemma_strided_offset_within_span(dims, strides, idx, k - 1);
            let d = dims[k - 1];
            let s = strides[k - 1];
            let ix = idx[k - 1];
            assert(ix < d);
            if d == 1 {
                assert(ix == 0);
                assert((ix as int) * (s as int) == 0) by (nonlinear_arith)
                    requires ix == 0;
            } else {
                assert(d > 1);
                assert(ix as int <= (d - 1) as int);
                if s < 0 {
                    let abs_s: int = -s;
                    assert(abs_s > 0);
                    assert(-((d - 1) as int * abs_s) <= (ix as int) * (s as int)) by (nonlinear_arith)
                        requires 0 <= ix as int <= (d - 1) as int, abs_s == -(s as int), abs_s > 0;
                    assert((ix as int) * (s as int) <= 0) by (nonlinear_arith)
                        requires 0 <= ix as int, s < 0;
                } else {
                    assert(0 <= (ix as int) * (s as int)) by (nonlinear_arith)
                        requires 0 <= ix as int, s >= 0;
                    assert((ix as int) * (s as int) <= ((d - 1) as int) * (s as int)) by (nonlinear_arith)
                        requires 0 <= ix as int <= (d - 1) as int, s >= 0;
                }
            }
        }
    }
}

/// Checks that a caller-supplied versioned C-ABI struct carries at least `min_size` bytes.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> actual_size >= min_size,
))]
#[inline]
pub const fn validate_struct_size(actual_size: usize, min_size: usize) -> bool {
    actual_size >= min_size
}

/// Checks that an optional C-ABI struct field at `(field_offset, field_size)` lies completely
/// inside `struct_size` bytes without integer wraparound.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> (field_offset as nat + field_size as nat <= struct_size as nat),
))]
#[inline]
pub const fn field_within_struct(struct_size: usize, field_offset: usize, field_size: usize) -> bool {
    match field_offset.checked_add(field_size) {
        Some(end) => end <= struct_size,
        None => false,
    }
}

/// Checks that an array of `count` elements of `elem_size` bytes each has total byte length
/// `<= isize::MAX` for Rust `slice::from_raw_parts`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> (count as nat) * (elem_size as nat) <= isize::MAX as nat,
))]
#[inline]
pub const fn validate_slice_bytes(elem_size: usize, count: usize) -> bool {
    match count.checked_mul(elem_size) {
        Some(total) => total <= isize::MAX as usize,
        None => false,
    }
}

/// Checks that a caller-supplied array of `count` versioned C-ABI structs has exact element stride
/// `elem_size >= min_size` and total byte length `<= isize::MAX` for Rust `&[A]` borrowing.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> valid_struct_array_stride_spec(first_size, min_size, elem_size, count),
))]
#[inline]
pub const fn validate_struct_array_stride(
    first_size: usize,
    min_size: usize,
    elem_size: usize,
    count: usize,
) -> bool {
    if count == 0 {
        return true;
    }
    if elem_size == 0 || first_size < min_size || first_size != elem_size {
        return false;
    }
    validate_slice_bytes(elem_size, count)
}

/// Validates a raw host-transfer slice `(offset, transfer_size)` against a `buffer_bytes`-byte
/// buffer, proving non-negativity, `transfer_size <= isize::MAX`, and `offset + transfer_size <= buffer_bytes`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_some() <==> valid_raw_copy_range_spec(buffer_bytes, offset, transfer_size),
        match ret {
            Some((off, len)) =>
                off as int == offset as int
                    && len as int == transfer_size as int
                    && len <= isize::MAX as usize
                    && off as nat + len as nat <= buffer_bytes as nat,
            None => true,
        },
))]
#[inline]
pub const fn validate_raw_copy_range(
    buffer_bytes: usize,
    offset: i64,
    transfer_size: i64,
) -> Option<(usize, usize)> {
    if offset < 0 || transfer_size < 0 {
        return None;
    }
    let off_u64 = offset as u64;
    let len_u64 = transfer_size as u64;
    let max_usize_u64 = usize::MAX as u64;
    if off_u64 > max_usize_u64 || len_u64 > max_usize_u64 {
        return None;
    }
    let off = off_u64 as usize;
    let len = len_u64 as usize;
    if len > isize::MAX as usize {
        return None;
    }
    match off.checked_add(len) {
        Some(end) if end <= buffer_bytes => Some((off, len)),
        _ => None,
    }
}

/// Validates an XLA FFI array attribute's byte buffer length against `(elem_bytes, count)`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> (elem_bytes > 0
            && actual_bytes <= isize::MAX as usize
            && (count as nat) * (elem_bytes as nat) == actual_bytes as nat),
))]
#[inline]
pub const fn validate_ffi_array_bytes(
    elem_bytes: usize,
    count: usize,
    actual_bytes: usize,
) -> bool {
    if elem_bytes == 0 || actual_bytes > isize::MAX as usize {
        return false;
    }
    match count.checked_mul(elem_bytes) {
        Some(expected) => expected == actual_bytes,
        None => false,
    }
}

/// Validates raw signed PJRT buffer dimensions and computes the exact dense byte size
/// (`<= isize::MAX`), rejecting any negative dimension before multiplication overflow.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Ok(total) =>
                all_dims_nonneg(raw_dims@, raw_dims@.len() as int)
                    && !shape_dims_overflow_spec(elem_bytes as nat, raw_dims@)
                    && total as nat == shape_bytes_prefix(elem_bytes as nat, raw_dims@, raw_dims@.len() as int)
                    && total <= isize::MAX as usize,
            Err(ShapeDimError::NegativeDim) => !all_dims_nonneg(raw_dims@, raw_dims@.len() as int),
            Err(ShapeDimError::Overflow) =>
                all_dims_nonneg(raw_dims@, raw_dims@.len() as int)
                    && shape_dims_overflow_spec(elem_bytes as nat, raw_dims@),
        },
))]
pub fn validate_raw_shape_dims(elem_bytes: usize, raw_dims: &[i64]) -> Result<usize, ShapeDimError> {
    let n = raw_dims.len();
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == raw_dims@.len(),
            all_dims_nonneg(raw_dims@, i as int),
        decreases n - i,
    ))]
    while i < n {
        if raw_dims[i] < 0 {
            proof! {
                assert(raw_dims@[i as int] < 0);
            }
            return Err(ShapeDimError::NegativeDim);
        }
        i += 1;
    }

    let mut bytes: usize = elem_bytes;
    let max_usize_u64 = usize::MAX as u64;
    let mut k: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            k <= n,
            n == raw_dims@.len(),
            max_usize_u64 == usize::MAX as u64,
            all_dims_nonneg(raw_dims@, n as int),
            bytes as nat == shape_bytes_prefix(elem_bytes as nat, raw_dims@, k as int),
            forall|j: int| 0 <= j < k as int ==> (
                (#[trigger] raw_dims@[j]) as nat <= usize::MAX as nat
                    && shape_bytes_prefix(elem_bytes as nat, raw_dims@, j + 1) <= usize::MAX as nat
            ),
        decreases n - k,
    ))]
    while k < n {
        proof! {
            assert(raw_dims@[k as int] >= 0);
        }
        let d_u64 = raw_dims[k] as u64;
        if d_u64 > max_usize_u64 {
            proof! {
                assert(raw_dims@[k as int] as nat > usize::MAX as nat);
            }
            return Err(ShapeDimError::Overflow);
        }
        let d = d_u64 as usize;
        match bytes.checked_mul(d) {
            Some(next) => {
                bytes = next;
            }
            None => {
                proof! {
                    assert(shape_bytes_prefix(elem_bytes as nat, raw_dims@, k as int + 1) > usize::MAX as nat);
                }
                return Err(ShapeDimError::Overflow);
            }
        }
        k += 1;
    }
    if bytes > isize::MAX as usize {
        return Err(ShapeDimError::Overflow);
    }
    Ok(bytes)
}

/// Validates a strided host layout `(elem_bytes, dims, strides)` and computes its exact byte span
/// `[min_offset, max_end)` with `total_bytes = max_end - min_offset <= isize::MAX`.
///
/// Supports negative strides on any axis (matching NumPy reversed views where the caller's base
/// pointer lies inside the allocated buffer). When accepted with `!empty`, every valid multi-index
/// and every left-to-right partial sum stays strictly within `[-i64::MAX, i64::MAX]` and
/// `[min_offset, max_end - elem_bytes]`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        dims@.len() != strides@.len() ==> match ret {
            Err(StridedLayoutError::RankMismatch) => true,
            _ => false,
        },
        (dims@.len() == strides@.len() && has_zero_dim(dims@, dims@.len() as int)) ==> match ret {
            Ok(span) => span.empty && span.min_offset == 0 && span.max_end == 0 && span.total_bytes == 0,
            _ => false,
        },
        match ret {
            Ok(span) if !span.empty =>
                dims@.len() == strides@.len()
                    && !has_zero_dim(dims@, dims@.len() as int)
                    && span.min_offset <= 0
                    && -(span.min_offset as int) == neg_span_prefix(dims@, strides@, dims@.len() as int) as int
                    && span.max_end as nat == pos_span_prefix(dims@, strides@, dims@.len() as int) + elem_bytes as nat
                    && span.total_bytes as int == span.max_end as int - span.min_offset as int
                    && span.total_bytes <= isize::MAX as usize
                    && neg_span_prefix(dims@, strides@, dims@.len() as int) <= i64::MAX as nat
                    && pos_span_prefix(dims@, strides@, dims@.len() as int) + elem_bytes as nat <= isize::MAX as nat,
            Ok(span) =>
                dims@.len() == strides@.len()
                    && has_zero_dim(dims@, dims@.len() as int)
                    && span.min_offset == 0
                    && span.max_end == 0
                    && span.total_bytes == 0,
            Err(StridedLayoutError::RankMismatch) => dims@.len() != strides@.len(),
            Err(StridedLayoutError::Overflow) =>
                dims@.len() == strides@.len()
                    && !has_zero_dim(dims@, dims@.len() as int)
                    && strided_span_overflows_spec(elem_bytes as nat, dims@, strides@),
        },
))]
pub fn validate_strided_span(
    elem_bytes: usize,
    dims: &[u64],
    strides: &[i64],
) -> Result<StridedSpan, StridedLayoutError> {
    let n = dims.len();
    if strides.len() != n {
        return Err(StridedLayoutError::RankMismatch);
    }
    let mut z: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            z <= n,
            n == dims@.len(),
            n == strides@.len(),
            !has_zero_dim(dims@, z as int),
        decreases n - z,
    ))]
    while z < n {
        if dims[z] == 0 {
            proof! {
                assert(dims@[z as int] == 0);
            }
            return Ok(StridedSpan { empty: true, min_offset: 0, max_end: 0, total_bytes: 0 });
        }
        z += 1;
    }

    let mut neg_span: u64 = 0;
    let mut pos_span: u64 = 0;
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == dims@.len(),
            n == strides@.len(),
            !has_zero_dim(dims@, n as int),
            neg_span as nat == neg_span_prefix(dims@, strides@, i as int),
            pos_span as nat == pos_span_prefix(dims@, strides@, i as int),
        decreases n - i,
    ))]
    while i < n {
        let d = dims[i];
        let s = strides[i];
        if d > 1 {
            let steps: u64 = d - 1;
            if s < 0 {
                let abs_s: u64 = if s == i64::MIN {
                    (i64::MAX as u64) + 1u64
                } else {
                    (-s) as u64
                };
                let Some(term) = steps.checked_mul(abs_s) else {
                    proof! {
                        lemma_span_prefix_monotone(dims@, strides@, i as int + 1, n as int);
                    }
                    return Err(StridedLayoutError::Overflow);
                };
                let Some(next_neg) = neg_span.checked_add(term) else {
                    proof! {
                        lemma_span_prefix_monotone(dims@, strides@, i as int + 1, n as int);
                    }
                    return Err(StridedLayoutError::Overflow);
                };
                neg_span = next_neg;
            } else if s > 0 {
                let abs_s: u64 = s as u64;
                let Some(term) = steps.checked_mul(abs_s) else {
                    proof! {
                        lemma_span_prefix_monotone(dims@, strides@, i as int + 1, n as int);
                    }
                    return Err(StridedLayoutError::Overflow);
                };
                let Some(next_pos) = pos_span.checked_add(term) else {
                    proof! {
                        lemma_span_prefix_monotone(dims@, strides@, i as int + 1, n as int);
                    }
                    return Err(StridedLayoutError::Overflow);
                };
                pos_span = next_pos;
            }
        }
        i += 1;
    }

    if neg_span > i64::MAX as u64 {
        return Err(StridedLayoutError::Overflow);
    }
    let Some(span_u64) = neg_span.checked_add(pos_span) else {
        return Err(StridedLayoutError::Overflow);
    };
    let max_usize_u64 = usize::MAX as u64;
    if span_u64 > max_usize_u64 {
        return Err(StridedLayoutError::Overflow);
    }
    let span_usize = span_u64 as usize;
    let Some(total_bytes) = span_usize.checked_add(elem_bytes) else {
        return Err(StridedLayoutError::Overflow);
    };
    if total_bytes > isize::MAX as usize {
        return Err(StridedLayoutError::Overflow);
    }
    let max_end: usize = (pos_span as usize) + elem_bytes;
    let min_offset: i64 = if neg_span == 0 { 0i64 } else { -(neg_span as i64) };
    Ok(StridedSpan { empty: false, min_offset, max_end, total_bytes })
}
