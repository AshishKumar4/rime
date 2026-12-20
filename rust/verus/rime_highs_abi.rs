#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-highs`'s `Highs_passMip` slice-packing,
//! option-buffer, and run-status ABI boundary (`rust/crates/rime-highs/src/highs_abi.rs`).
//!
//! Includes `rust/crates/rime-highs/src/highs_abi.rs` directly via `#[path]` (zero shadow model)
//! and proves end-to-end validation + slice-to-pointer binding in `pass_mip_checked`, CSR
//! monotonicity and column bounds, IEEE-754 finiteness/non-NaN checks, `integrality` packing,
//! total NUL-terminator search (no silent truncation), lossless `c_int` narrowing, and
//! fail-closed run outcome classification (non-OK `run_rc` never certified as infeasible).

#[path = "../crates/rime-highs/src/highs_abi.rs"]
pub mod highs_abi;

use vstd::prelude::*;

use highs_abi::*;

verus! {

/// Proves that `pass_mip_checked` accepts a live borrowed `HighsMipSlices` and `handle_ptr` iff
/// the handle is non-null and every CSR structural, monotonicity, column-bound, finiteness, and
/// non-NaN invariant holds, borrowing every slice directly into the fixed audited
/// `call_highs_pass_mip_ffi` C adapter with verified positional argument order.
fn verify_pass_mip_checked_and_csr_row_safety(
    mip: &HighsMipSlices<'_>,
    force_continuous: bool,
    handle_ptr: *mut u8,
    row_idx: usize,
) {
    let res = pass_mip_checked(mip, force_continuous, handle_ptr);
    assert(res.is_ok() <==> (handle_ptr.addr() != 0 && valid_mip_for_ffi_spec(*mip)));
    if res.is_ok() {
        let num_row = mip.row_lower.len();
        let num_nz = mip.row_data.len();
        let ghost shape = mip_shape_spec(*mip);
        assert(shape.row_lower_len == num_row);
        assert(shape.row_data_len == num_nz);
        assert(valid_csr_for_ffi_spec(shape, mip.row_indptr@, mip.row_indices@));
        assert(csr_indptr_monotone_spec(mip.row_indptr@, num_row as int, num_nz as int));
        assert(all_f64_finite_spec(mip.cost_vec@));
        assert(all_f64_finite_spec(mip.row_data@));
        assert(all_f64_not_nan_spec(mip.var_lower@));
        assert(all_f64_not_nan_spec(mip.var_upper@));
        assert(all_f64_not_nan_spec(mip.row_lower@));
        assert(all_f64_not_nan_spec(mip.row_upper@));
        if row_idx < num_row {
            proof {
                lemma_monotone_indptr_bounded(
                    mip.row_indptr@,
                    num_row as int,
                    num_nz as int,
                    row_idx as int,
                );
                lemma_monotone_indptr_bounded(
                    mip.row_indptr@,
                    num_row as int,
                    num_nz as int,
                    row_idx as int + 1,
                );
            }
            let start = mip.row_indptr[row_idx];
            let end = mip.row_indptr[row_idx + 1];
            assert(0 <= start && start <= end && end <= num_nz as int);
            assert(forall|k: int| start <= k < end ==>
                0 <= #[trigger] mip.row_indices@[k] && mip.row_indices@[k] < mip.width as int);
        }
    }
}

/// Proves IEEE-754 binary64 bit-level finiteness and non-NaN predicates on canonical values
/// (`+0.0`, `-0.0`, `1.0`, `+inf`, `-inf`, quiet `NaN`, signaling `NaN`).
fn verify_ieee754_f64_bit_predicates() {
    let pos_zero: u64 = 0x0000_0000_0000_0000u64;
    let neg_zero: u64 = 0x8000_0000_0000_0000u64;
    let one: u64 = 0x3ff0_0000_0000_0000u64;
    let pos_inf: u64 = 0x7ff0_0000_0000_0000u64;
    let neg_inf: u64 = 0xfff0_0000_0000_0000u64;
    let qnan: u64 = 0x7ff8_0000_0000_0000u64;
    let snan: u64 = 0x7ff0_0000_0000_0001u64;

    assert(
        (pos_zero & SPEC_F64_EXP_MASK) != SPEC_F64_EXP_MASK
            && (neg_zero & SPEC_F64_EXP_MASK) != SPEC_F64_EXP_MASK
            && (one & SPEC_F64_EXP_MASK) != SPEC_F64_EXP_MASK
            && (pos_inf & SPEC_F64_EXP_MASK) == SPEC_F64_EXP_MASK
            && (pos_inf & SPEC_F64_MANT_MASK) == 0u64
            && (neg_inf & SPEC_F64_EXP_MASK) == SPEC_F64_EXP_MASK
            && (neg_inf & SPEC_F64_MANT_MASK) == 0u64
            && (qnan & SPEC_F64_EXP_MASK) == SPEC_F64_EXP_MASK
            && (qnan & SPEC_F64_MANT_MASK) != 0u64
            && (snan & SPEC_F64_EXP_MASK) == SPEC_F64_EXP_MASK
            && (snan & SPEC_F64_MANT_MASK) != 0u64
    ) by (bit_vector)
        requires
            pos_zero == 0x0000_0000_0000_0000u64,
            neg_zero == 0x8000_0000_0000_0000u64,
            one == 0x3ff0_0000_0000_0000u64,
            pos_inf == 0x7ff0_0000_0000_0000u64,
            neg_inf == 0xfff0_0000_0000_0000u64,
            qnan == 0x7ff8_0000_0000_0000u64,
            snan == 0x7ff0_0000_0000_0001u64;

    let f_pz = is_f64_bits_finite(pos_zero);
    let f_nz = is_f64_bits_finite(neg_zero);
    let f_one = is_f64_bits_finite(one);
    let f_pinf = is_f64_bits_finite(pos_inf);
    let f_ninf = is_f64_bits_finite(neg_inf);
    let f_qnan = is_f64_bits_finite(qnan);
    let f_snan = is_f64_bits_finite(snan);
    assert(f_pz && f_nz && f_one && !f_pinf && !f_ninf && !f_qnan && !f_snan);

    let nn_pinf = is_f64_bits_not_nan(pos_inf);
    let nn_ninf = is_f64_bits_not_nan(neg_inf);
    let nn_qnan = is_f64_bits_not_nan(qnan);
    let nn_snan = is_f64_bits_not_nan(snan);
    assert(nn_pinf && nn_ninf && !nn_qnan && !nn_snan);
}

/// Proves total NUL-terminator search (empty or non-NUL buffers return `None`, never silently
/// truncating), lossless `c_int` narrowing, and fail-closed run outcome classification where any
/// non-OK `run_rc` strictly produces `RunError` regardless of `model_status`.
fn verify_pack_integrality_nul_search_and_fail_closed_run_outcome(
    integrality: &[u8],
    force_continuous: bool,
    opt_buf: &[u8],
    raw_int_opt: i64,
    run_rc: i32,
    model_status: i32,
) {
    let (packed, has_int) = pack_integrality_c(integrality, force_continuous);
    assert(packed@.len() == integrality@.len());
    if force_continuous {
        assert(!has_int);
        assert(forall|j: int| 0 <= j < packed@.len() ==>
            #[trigger] packed@[j] == SPEC_HIGHS_VAR_TYPE_CONTINUOUS);
    }

    match find_nul_terminator(opt_buf) {
        Some(pos) => {
            assert(pos < opt_buf@.len());
            assert(opt_buf@[pos as int] == 0u8);
            assert(forall|j: int| 0 <= j < pos as int ==> #[trigger] opt_buf@[j] != 0u8);
        }
        None => {
            assert(forall|j: int| 0 <= j < opt_buf@.len() ==> #[trigger] opt_buf@[j] != 0u8);
        }
    }

    let narrowed = narrow_c_int_option(raw_int_opt);
    assert(narrowed.is_ok() <==> (i32::MIN as i64 <= raw_int_opt && raw_int_opt <= i32::MAX as i64));

    let outcome = classify_run_outcome(run_rc, model_status);
    if run_rc != highs_status_ok_code() && run_rc != highs_status_warning_code() {
        assert(outcome == HighsRunOutcome::RunError);
        assert(outcome != HighsRunOutcome::Infeasible);
        assert(outcome != HighsRunOutcome::Optimal);
    } else if model_status == highs_model_status_infeasible() {
        assert(outcome == HighsRunOutcome::Infeasible);
    } else if model_status == highs_model_status_optimal() {
        assert(outcome == HighsRunOutcome::Optimal);
    } else {
        assert(outcome == HighsRunOutcome::NotOptimal);
    }
}

fn main() {}

} // verus!
