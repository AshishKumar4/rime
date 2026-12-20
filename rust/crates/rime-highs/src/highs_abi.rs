//! Formally verified (Verus unbounded SMT) C FFI boundary validation, fixed `Highs_passMip`
//! slice-borrowing adapter, option-buffer NUL search, and run-status classification for
//! `rime-highs`.
//!
//! Compiled directly by Cargo (under `#[cfg(not(verus_keep_ghost))]`) AND verified directly by
//! Verus (`rust/verus/rime_highs_abi.rs`, under `#[cfg(verus_keep_ghost)]`) with zero shadow
//! models. Every callable entry point is total (no Cargo-erased panicking preconditions).
//!
//! Verified scope:
//! 1. Complete CSR sparse-matrix structural safety (`validate_csr_structure_for_ffi`) and
//!    IEEE-754 bit-level finiteness/non-NaN validation (`all_f64_finite`, `all_f64_not_nan`)
//!    bound directly to the live borrowed slices passed into the single fixed audited
//!    `call_highs_pass_mip_ffi` adapter by `pass_mip_checked` (live Rust borrows through the C
//!    call, verified argument order, verified CSR & finiteness contracts, zero callbacks).
//! 2. Total NUL-terminator search (`find_nul_terminator`) without silent truncation on full
//!    `kHighsMaximumStringLength` (512-byte) buffers, lossless `c_int` option narrowing
//!    (`narrow_c_int_option`), and fail-closed run outcome classification (`classify_run_outcome`:
//!    non-OK `run_rc` strictly dominates `model_status` and is never reported as infeasible).
//!
//! Remaining foreign C calls (`Highs_create`, `Highs_destroy`, `Highs_set*OptionValue`,
//! `Highs_get*OptionValue`, `Highs_run`, `Highs_getModelStatus`, `Highs_getSolution`,
//! `Highs_getDoubleInfoValue`) stay outside Verus as explicitly documented trusted C calls.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

#[cfg(not(verus_keep_ghost))]
macro_rules! proof_with {
    ($($tt:tt)*) => {};
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub spec const SPEC_HIGHS_STATUS_OK: i32 = 0;
    pub spec const SPEC_HIGHS_STATUS_WARNING: i32 = 1;
    pub spec const SPEC_HIGHS_VAR_TYPE_CONTINUOUS: i32 = 0;
    pub spec const SPEC_HIGHS_VAR_TYPE_INTEGER: i32 = 1;
    pub spec const SPEC_HIGHS_OBJ_SENSE_MINIMIZE: i32 = 1;
    pub spec const SPEC_HIGHS_MATRIX_FORMAT_ROWWISE: i32 = 2;
    pub spec const SPEC_HIGHS_MODEL_STATUS_OPTIMAL: i32 = 7;
    pub spec const SPEC_HIGHS_MODEL_STATUS_INFEASIBLE: i32 = 8;
    pub spec const SPEC_HIGHS_MAX_STRING_LENGTH: usize = 512;
    pub spec const SPEC_F64_EXP_MASK: u64 = 0x7ff0_0000_0000_0000u64;
    pub spec const SPEC_F64_MANT_MASK: u64 = 0x000f_ffff_ffff_ffffu64;

    /// Opaque pure spec projection of an IEEE-754 `f64` to its 64-bit representation.
    pub uninterp spec fn f64_bits_spec(v: f64) -> u64;
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_STATUS_OK))]
pub const fn highs_status_ok_code() -> i32 {
    0
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_STATUS_WARNING))]
pub const fn highs_status_warning_code() -> i32 {
    1
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_VAR_TYPE_CONTINUOUS))]
pub const fn highs_var_type_continuous() -> i32 {
    0
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_VAR_TYPE_INTEGER))]
pub const fn highs_var_type_integer() -> i32 {
    1
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_OBJ_SENSE_MINIMIZE))]
pub const fn highs_obj_sense_minimize() -> i32 {
    1
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_MATRIX_FORMAT_ROWWISE))]
pub const fn highs_matrix_format_rowwise() -> i32 {
    2
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_MODEL_STATUS_OPTIMAL))]
pub const fn highs_model_status_optimal() -> i32 {
    7
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_MODEL_STATUS_INFEASIBLE))]
pub const fn highs_model_status_infeasible() -> i32 {
    8
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_HIGHS_MAX_STRING_LENGTH))]
pub const fn highs_max_string_length() -> usize {
    512
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsrShapeCheck {
    pub width: usize,
    pub cost_len: usize,
    pub var_lower_len: usize,
    pub var_upper_len: usize,
    pub integrality_len: usize,
    pub row_lower_len: usize,
    pub row_upper_len: usize,
    pub row_data_len: usize,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedCsrDims {
    pub num_col: i32,
    pub num_row: i32,
    pub num_nz: i32,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsrAbiError {
    ColumnLengthMismatch,
    RowBoundLengthMismatch,
    RowDataIndicesLengthMismatch,
    IndptrLengthMismatch,
    NumColExceedsCInt,
    NumRowExceedsCInt,
    NumNzExceedsCInt,
    IndptrEndpointMismatch,
    IndptrNotMonotone,
    ColIndexOutOfRange(i32),
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MipAbiError {
    NullHandle,
    Csr(CsrAbiError),
    NonFiniteOrNanData,
}

/// Live borrowed slices describing a CSR MILP crossing into `Highs_passMip`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Clone, Copy)]
pub struct HighsMipSlices<'a> {
    pub width: usize,
    pub cost_vec: &'a [f64],
    pub var_lower: &'a [f64],
    pub var_upper: &'a [f64],
    pub row_lower: &'a [f64],
    pub row_upper: &'a [f64],
    pub row_indptr: &'a [i32],
    pub row_indices: &'a [i32],
    pub row_data: &'a [f64],
    pub integrality: &'a [u8],
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighsRunOutcome {
    Optimal,
    Infeasible,
    NotOptimal,
    RunError,
}

#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntOptionOverflow;

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    pub open spec fn f64_bits_finite_spec(bits: u64) -> bool {
        (bits & SPEC_F64_EXP_MASK) != SPEC_F64_EXP_MASK
    }

    pub open spec fn f64_bits_not_nan_spec(bits: u64) -> bool {
        (bits & SPEC_F64_EXP_MASK) != SPEC_F64_EXP_MASK
            || (bits & SPEC_F64_MANT_MASK) == 0u64
    }

    pub open spec fn all_f64_finite_spec(s: Seq<f64>) -> bool {
        forall|i: int| 0 <= i < s.len() ==> f64_bits_finite_spec(f64_bits_spec(#[trigger] s[i]))
    }

    pub open spec fn all_f64_not_nan_spec(s: Seq<f64>) -> bool {
        forall|i: int| 0 <= i < s.len() ==> f64_bits_not_nan_spec(f64_bits_spec(#[trigger] s[i]))
    }

    pub open spec fn csr_indptr_monotone_spec(indptr: Seq<i32>, num_row: int, num_nz: int) -> bool {
        indptr.len() == num_row + 1
            && indptr[0] == 0
            && indptr[num_row] == num_nz
            && (forall|r: int| 0 <= r < num_row ==>
                0 <= #[trigger] indptr[r] && indptr[r] <= indptr[r + 1])
    }

    pub open spec fn csr_indices_in_bounds_spec(indices: Seq<i32>, num_col: int) -> bool {
        forall|k: int| 0 <= k < indices.len() ==>
            0 <= #[trigger] indices[k] && indices[k] < num_col
    }

    pub open spec fn valid_csr_for_ffi_spec(
        shape: CsrShapeCheck,
        row_indptr: Seq<i32>,
        row_indices: Seq<i32>,
    ) -> bool {
        shape.cost_len == shape.width
            && shape.var_lower_len == shape.width
            && shape.var_upper_len == shape.width
            && shape.integrality_len == shape.width
            && shape.row_upper_len == shape.row_lower_len
            && row_indices.len() == shape.row_data_len
            && shape.width <= i32::MAX as usize
            && shape.row_lower_len <= i32::MAX as usize
            && shape.row_data_len <= i32::MAX as usize
            && csr_indptr_monotone_spec(row_indptr, shape.row_lower_len as int, shape.row_data_len as int)
            && csr_indices_in_bounds_spec(row_indices, shape.width as int)
    }

    pub open spec fn mip_shape_spec(mip: HighsMipSlices<'_>) -> CsrShapeCheck {
        CsrShapeCheck {
            width: mip.width,
            cost_len: mip.cost_vec@.len() as usize,
            var_lower_len: mip.var_lower@.len() as usize,
            var_upper_len: mip.var_upper@.len() as usize,
            integrality_len: mip.integrality@.len() as usize,
            row_lower_len: mip.row_lower@.len() as usize,
            row_upper_len: mip.row_upper@.len() as usize,
            row_data_len: mip.row_data@.len() as usize,
        }
    }

    pub open spec fn valid_mip_for_ffi_spec(mip: HighsMipSlices<'_>) -> bool {
        valid_csr_for_ffi_spec(mip_shape_spec(mip), mip.row_indptr@, mip.row_indices@)
            && all_f64_finite_spec(mip.cost_vec@)
            && all_f64_finite_spec(mip.row_data@)
            && all_f64_not_nan_spec(mip.var_lower@)
            && all_f64_not_nan_spec(mip.var_upper@)
            && all_f64_not_nan_spec(mip.row_lower@)
            && all_f64_not_nan_spec(mip.row_upper@)
    }

    /// Inductive proof that monotone non-negative `row_indptr` starting at `0` and ending at
    /// `num_nz` keeps every prefix entry within `0..=num_nz`.
    pub proof fn lemma_monotone_indptr_bounded(
        indptr: Seq<i32>,
        num_row: int,
        num_nz: int,
        r: int,
    )
        requires
            0 <= num_row,
            0 <= num_nz,
            csr_indptr_monotone_spec(indptr, num_row, num_nz),
            0 <= r && r <= num_row,
        ensures
            0 <= indptr[r] && indptr[r] <= num_nz,
        decreases num_row - r,
    {
        if r == num_row {
            assert(indptr[r] == num_nz);
        } else {
            assert(0 <= indptr[r] && indptr[r] <= indptr[r + 1]);
            lemma_monotone_indptr_bounded(indptr, num_row, num_nz, r + 1);
        }
    }

    pub open spec fn highs_status_ok_spec(code: i32) -> bool {
        code == SPEC_HIGHS_STATUS_OK || code == SPEC_HIGHS_STATUS_WARNING
    }

    pub open spec fn classify_run_outcome_spec(run_rc: i32, model_status: i32) -> HighsRunOutcome {
        if !highs_status_ok_spec(run_rc) {
            HighsRunOutcome::RunError
        } else if model_status == SPEC_HIGHS_MODEL_STATUS_INFEASIBLE {
            HighsRunOutcome::Infeasible
        } else if model_status == SPEC_HIGHS_MODEL_STATUS_OPTIMAL {
            HighsRunOutcome::Optimal
        } else {
            HighsRunOutcome::NotOptimal
        }
    }
}

/// Audited primitive reading IEEE-754 bit patterns from `f64` (`f64::to_bits`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret == f64_bits_spec(v),
))]
#[cfg_attr(verus_keep_ghost, verifier::external_body)]
#[inline]
fn f64_to_bits_checked(v: f64) -> u64 {
    v.to_bits()
}

/// Fixed audited C adapter for `Highs_passMip` taking live borrowed Rust slices directly through
/// the foreign call (preserving Rust borrow lifetimes and proving positional argument binding,
/// slice lengths, CSR monotonicity, column bounds, finiteness/non-NaN data, and valid variable
/// tags in the verified `pass_mip_checked` caller).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    with Ghost(mip): Ghost<HighsMipSlices<'_>>,
         Ghost(force_continuous): Ghost<bool>,
    requires
        handle_ptr.addr() != 0,
        0 <= num_col,
        0 <= num_row,
        0 <= num_nz,
        col_cost@ == mip.cost_vec@,
        col_lower@ == mip.var_lower@,
        col_upper@ == mip.var_upper@,
        row_lower@ == mip.row_lower@,
        row_upper@ == mip.row_upper@,
        a_start@ == mip.row_indptr@,
        a_index@ == mip.row_indices@,
        a_value@ == mip.row_data@,
        col_cost@.len() == num_col as int && all_f64_finite_spec(col_cost@),
        col_lower@.len() == num_col as int && all_f64_not_nan_spec(col_lower@),
        col_upper@.len() == num_col as int && all_f64_not_nan_spec(col_upper@),
        row_lower@.len() == num_row as int && all_f64_not_nan_spec(row_lower@),
        row_upper@.len() == num_row as int && all_f64_not_nan_spec(row_upper@),
        csr_indptr_monotone_spec(a_start@, num_row as int, num_nz as int),
        a_index@.len() == num_nz as int && csr_indices_in_bounds_spec(a_index@, num_col as int),
        a_value@.len() == num_nz as int && all_f64_finite_spec(a_value@),
        integrality_c@.len() == num_col as int,
        forall|j: int| 0 <= j < integrality_c@.len() ==>
            #[trigger] integrality_c@[j] == (if !force_continuous && mip.integrality@[j] != 0 {
                SPEC_HIGHS_VAR_TYPE_INTEGER
            } else {
                SPEC_HIGHS_VAR_TYPE_CONTINUOUS
            }),
))]
#[cfg_attr(verus_keep_ghost, verifier::external_body)]
#[allow(clippy::too_many_arguments)]
fn call_highs_pass_mip_ffi(
    handle_ptr: *mut u8,
    num_col: i32,
    num_row: i32,
    num_nz: i32,
    col_cost: &[f64],
    col_lower: &[f64],
    col_upper: &[f64],
    row_lower: &[f64],
    row_upper: &[f64],
    a_start: &[i32],
    a_index: &[i32],
    a_value: &[f64],
    integrality_c: &[i32],
) -> i32 {
    use std::ffi::{c_double, c_int, c_void};

    unsafe extern "C" {
        fn Highs_passMip(
            highs: *mut c_void,
            num_col: c_int,
            num_row: c_int,
            num_nz: c_int,
            a_format: c_int,
            sense: c_int,
            offset: c_double,
            col_cost: *const c_double,
            col_lower: *const c_double,
            col_upper: *const c_double,
            row_lower: *const c_double,
            row_upper: *const c_double,
            a_start: *const c_int,
            a_index: *const c_int,
            a_value: *const c_double,
            integrality: *const c_int,
        ) -> c_int;
    }

    // Compile-time proof that `i32`/`f64` match `c_int`/`c_double` identically.
    const _: fn(&i32) -> &c_int = |x| x;
    const _: fn(&f64) -> &c_double = |x| x;
    let dummy_f64: c_double = 0.0;
    let dummy_i32: c_int = 0;
    let ptr_f64 = |s: &[f64]| -> *const c_double {
        if !s.is_empty() {
            s.as_ptr()
        } else {
            &dummy_f64 as *const c_double
        }
    };
    let ptr_i32 = |s: &[i32]| -> *const c_int {
        if !s.is_empty() {
            s.as_ptr()
        } else {
            &dummy_i32 as *const c_int
        }
    };

    // SAFETY: Caller (`pass_mip_checked`) proved `handle_ptr` is non-null, every slice stays
    // borrowed for the duration of `Highs_passMip`, all lengths/CSR indptr monotonicity/column
    // indices/finiteness/non-NaN invariants hold, and empty slices fall back to valid stack scalars.
    unsafe {
        Highs_passMip(
            handle_ptr.cast::<c_void>(),
            num_col,
            num_row,
            num_nz,
            highs_matrix_format_rowwise(),
            highs_obj_sense_minimize(),
            0.0,
            ptr_f64(col_cost),
            ptr_f64(col_lower),
            ptr_f64(col_upper),
            ptr_f64(row_lower),
            ptr_f64(row_upper),
            ptr_i32(a_start),
            ptr_i32(a_index),
            ptr_f64(a_value),
            ptr_i32(integrality_c),
        )
    }
}

/// Exact IEEE-754 binary64 finiteness predicate (`exp != 0x7ff`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> f64_bits_finite_spec(bits),
))]
#[inline]
pub const fn is_f64_bits_finite(bits: u64) -> bool {
    (bits & 0x7ff0_0000_0000_0000u64) != 0x7ff0_0000_0000_0000u64
}

/// Exact IEEE-754 binary64 non-NaN predicate (`exp != 0x7ff || mantissa == 0`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> f64_bits_not_nan_spec(bits),
))]
#[inline]
pub const fn is_f64_bits_not_nan(bits: u64) -> bool {
    (bits & 0x7ff0_0000_0000_0000u64) != 0x7ff0_0000_0000_0000u64
        || (bits & 0x000f_ffff_ffff_ffffu64) == 0u64
}

/// Verifies every element of `values` is IEEE-754 finite.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> all_f64_finite_spec(values@),
))]
pub fn all_f64_finite(values: &[f64]) -> bool {
    let n = values.len();
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == values@.len(),
            forall|j: int| 0 <= j < i as int ==>
                f64_bits_finite_spec(f64_bits_spec(#[trigger] values@[j])),
        decreases n - i,
    ))]
    while i < n {
        let bits = f64_to_bits_checked(values[i]);
        if !is_f64_bits_finite(bits) {
            proof! {
                assert(!f64_bits_finite_spec(f64_bits_spec(values@[i as int])));
            }
            return false;
        }
        i += 1;
    }
    true
}

/// Verifies every element of `values` is non-NaN (finite or `±inf`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> all_f64_not_nan_spec(values@),
))]
pub fn all_f64_not_nan(values: &[f64]) -> bool {
    let n = values.len();
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == values@.len(),
            forall|j: int| 0 <= j < i as int ==>
                f64_bits_not_nan_spec(f64_bits_spec(#[trigger] values@[j])),
        decreases n - i,
    ))]
    while i < n {
        let bits = f64_to_bits_checked(values[i]);
        if !is_f64_bits_not_nan(bits) {
            proof! {
                assert(!f64_bits_not_nan_spec(f64_bits_spec(values@[i as int])));
            }
            return false;
        }
        i += 1;
    }
    true
}

/// Validates every CSR slice length, `c_int` (`i32`) conversion, `row_indptr` endpoint/monotonicity
/// invariant, and column-index bound (`0 <= col < num_col`) before crossing into `Highs_passMip`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> valid_csr_for_ffi_spec(shape, row_indptr@, row_indices@),
        match ret {
            Ok(dims) =>
                dims.num_col as int == shape.width as int
                    && dims.num_row as int == shape.row_lower_len as int
                    && dims.num_nz as int == shape.row_data_len as int
                    && 0 <= dims.num_col
                    && 0 <= dims.num_row
                    && 0 <= dims.num_nz,
            Err(_) => true,
        },
))]
pub fn validate_csr_structure_for_ffi(
    shape: CsrShapeCheck,
    row_indptr: &[i32],
    row_indices: &[i32],
) -> Result<VerifiedCsrDims, CsrAbiError> {
    let num_col_usize = shape.width;
    let num_row_usize = shape.row_lower_len;
    let num_nz_usize = shape.row_data_len;

    if shape.cost_len != num_col_usize
        || shape.var_lower_len != num_col_usize
        || shape.var_upper_len != num_col_usize
        || shape.integrality_len != num_col_usize
    {
        return Err(CsrAbiError::ColumnLengthMismatch);
    }
    if shape.row_upper_len != num_row_usize {
        return Err(CsrAbiError::RowBoundLengthMismatch);
    }
    if row_indices.len() != num_nz_usize {
        return Err(CsrAbiError::RowDataIndicesLengthMismatch);
    }
    let Some(expected_indptr_len) = num_row_usize.checked_add(1) else {
        return Err(CsrAbiError::IndptrLengthMismatch);
    };
    if row_indptr.len() != expected_indptr_len {
        return Err(CsrAbiError::IndptrLengthMismatch);
    }

    let max_i32 = i32::MAX as usize;
    if num_col_usize > max_i32 {
        return Err(CsrAbiError::NumColExceedsCInt);
    }
    if num_row_usize > max_i32 {
        return Err(CsrAbiError::NumRowExceedsCInt);
    }
    if num_nz_usize > max_i32 {
        return Err(CsrAbiError::NumNzExceedsCInt);
    }
    let num_col = num_col_usize as i32;
    let num_row = num_row_usize as i32;
    let num_nz = num_nz_usize as i32;

    if row_indptr[0] != 0 || row_indptr[num_row_usize] != num_nz {
        return Err(CsrAbiError::IndptrEndpointMismatch);
    }

    let mut r: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            r <= num_row_usize,
            row_indptr@.len() == num_row_usize + 1,
            forall|j: int| 0 <= j < r as int ==>
                0 <= #[trigger] row_indptr@[j] && row_indptr@[j] <= row_indptr@[j + 1],
        decreases num_row_usize - r,
    ))]
    while r < num_row_usize {
        if row_indptr[r] < 0 || row_indptr[r] > row_indptr[r + 1] {
            return Err(CsrAbiError::IndptrNotMonotone);
        }
        r += 1;
    }

    let mut k: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            k <= num_nz_usize,
            row_indices@.len() == num_nz_usize,
            num_col_usize == shape.width,
            num_col as int == num_col_usize as int,
            forall|j: int| 0 <= j < k as int ==>
                0 <= #[trigger] row_indices@[j] && row_indices@[j] < num_col,
        decreases num_nz_usize - k,
    ))]
    while k < num_nz_usize {
        let col = row_indices[k];
        if col < 0 || col >= num_col {
            proof! {
                assert(!(0 <= row_indices@[k as int] && row_indices@[k as int] < shape.width as int));
            }
            return Err(CsrAbiError::ColIndexOutOfRange(col));
        }
        k += 1;
    }

    Ok(VerifiedCsrDims {
        num_col,
        num_row,
        num_nz,
    })
}

/// Packs `MilpProblem.integrality` bytes into HiGHS `c_int` variable-type tags and tracks whether
/// any integer variable remains active.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.0@.len() == integrality@.len(),
        forall|j: int| 0 <= j < integrality@.len() ==>
            #[trigger] ret.0@[j] == (if !force_continuous && integrality@[j] != 0 {
                SPEC_HIGHS_VAR_TYPE_INTEGER
            } else {
                SPEC_HIGHS_VAR_TYPE_CONTINUOUS
            }),
        ret.1 <==> (exists|j: int| 0 <= j < integrality@.len()
            && !force_continuous && integrality@[j] != 0),
))]
pub fn pack_integrality_c(integrality: &[u8], force_continuous: bool) -> (Vec<i32>, bool) {
    let n = integrality.len();
    let mut out: Vec<i32> = Vec::with_capacity(n);
    let mut has_integer = false;
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == integrality@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i as int ==>
                #[trigger] out@[j] == (if !force_continuous && integrality@[j] != 0 {
                    SPEC_HIGHS_VAR_TYPE_INTEGER
                } else {
                    SPEC_HIGHS_VAR_TYPE_CONTINUOUS
                }),
            has_integer <==> (exists|j: int| 0 <= j < i as int
                && !force_continuous && integrality@[j] != 0),
        decreases n - i,
    ))]
    while i < n {
        if !force_continuous && integrality[i] != 0 {
            has_integer = true;
            out.push(highs_var_type_integer());
        } else {
            out.push(highs_var_type_continuous());
        }
        i += 1;
    }
    (out, has_integer)
}

/// Production end-to-end verified `Highs_passMip` validation and fixed C-adapter dispatch.
/// Borrows every slice in `mip` and the packed `integrality_c` buffer live through the single
/// audited `call_highs_pass_mip_ffi` call with verified positional argument order.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> (handle_ptr.addr() != 0 && valid_mip_for_ffi_spec(*mip)),
        match ret {
            Ok((_, has_int)) =>
                has_int <==> (exists|j: int| 0 <= j < mip.integrality@.len()
                    && !force_continuous && mip.integrality@[j] != 0),
            Err(_) => true,
        },
))]
pub fn pass_mip_checked(
    mip: &HighsMipSlices<'_>,
    force_continuous: bool,
    handle_ptr: *mut u8,
) -> Result<(i32, bool), MipAbiError> {
    if handle_ptr.addr() == 0 {
        return Err(MipAbiError::NullHandle);
    }
    let shape = CsrShapeCheck {
        width: mip.width,
        cost_len: mip.cost_vec.len(),
        var_lower_len: mip.var_lower.len(),
        var_upper_len: mip.var_upper.len(),
        integrality_len: mip.integrality.len(),
        row_lower_len: mip.row_lower.len(),
        row_upper_len: mip.row_upper.len(),
        row_data_len: mip.row_data.len(),
    };
    let dims = match validate_csr_structure_for_ffi(shape, mip.row_indptr, mip.row_indices) {
        Ok(d) => d,
        Err(e) => return Err(MipAbiError::Csr(e)),
    };
    if !all_f64_finite(mip.cost_vec)
        || !all_f64_finite(mip.row_data)
        || !all_f64_not_nan(mip.var_lower)
        || !all_f64_not_nan(mip.var_upper)
        || !all_f64_not_nan(mip.row_lower)
        || !all_f64_not_nan(mip.row_upper)
    {
        return Err(MipAbiError::NonFiniteOrNanData);
    }

    let (integrality_c, has_integer) = pack_integrality_c(mip.integrality, force_continuous);
    proof_with!(Ghost(*mip), Ghost(force_continuous));
    let pass_rc = call_highs_pass_mip_ffi(
        handle_ptr,
        dims.num_col,
        dims.num_row,
        dims.num_nz,
        mip.cost_vec,
        mip.var_lower,
        mip.var_upper,
        mip.row_lower,
        mip.row_upper,
        mip.row_indptr,
        mip.row_indices,
        mip.row_data,
        integrality_c.as_slice(),
    );
    Ok((pass_rc, has_integer))
}

/// Total NUL-terminator search over a C string output buffer (e.g. `Highs_getStringOptionValue`'s
/// `kHighsMaximumStringLength` buffer). Returns `Some(i)` for the first real `0` byte, or `None`
/// if no NUL byte is present (so callers fail closed instead of silently truncating).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        match ret {
            Some(pos) =>
                pos < buf@.len()
                    && buf@[pos as int] == 0u8
                    && (forall|j: int| 0 <= j < pos as int ==> #[trigger] buf@[j] != 0u8),
            None =>
                forall|j: int| 0 <= j < buf@.len() ==> #[trigger] buf@[j] != 0u8,
        },
))]
pub fn find_nul_terminator(buf: &[u8]) -> Option<usize> {
    let n = buf.len();
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            i <= n,
            n == buf@.len(),
            forall|j: int| 0 <= j < i as int ==> #[trigger] buf@[j] != 0u8,
        decreases n - i,
    ))]
    while i < n {
        if buf[i] == 0u8 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Returns `true` iff a HiGHS C API return status is `kHighsStatusOk` or `kHighsStatusWarning`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret <==> highs_status_ok_spec(code),
))]
#[inline]
pub const fn highs_status_is_ok(code: i32) -> bool {
    code == highs_status_ok_code() || code == highs_status_warning_code()
}

/// Classifies `(Highs_run rc, Highs_getModelStatus status)` into exact solver outcome.
/// A non-OK `run_rc` strictly dominates `model_status` and is NEVER certified as `Infeasible` or
/// `Optimal`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret == classify_run_outcome_spec(run_rc, model_status),
))]
#[inline]
pub const fn classify_run_outcome(run_rc: i32, model_status: i32) -> HighsRunOutcome {
    if !highs_status_is_ok(run_rc) {
        HighsRunOutcome::RunError
    } else if model_status == highs_model_status_infeasible() {
        HighsRunOutcome::Infeasible
    } else if model_status == highs_model_status_optimal() {
        HighsRunOutcome::Optimal
    } else {
        HighsRunOutcome::NotOptimal
    }
}

/// Exact lossless narrowing of an `i64` option value into `c_int` (`i32`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret =>
    ensures
        ret.is_ok() <==> (i32::MIN as i64 <= value && value <= i32::MAX as i64),
        match ret {
            Ok(v) => v as i64 == value,
            Err(_) => true,
        },
))]
#[inline]
pub const fn narrow_c_int_option(value: i64) -> Result<i32, IntOptionOverflow> {
    if value < i32::MIN as i64 || value > i32::MAX as i64 {
        Err(IntOptionOverflow)
    } else {
        Ok(value as i32)
    }
}
