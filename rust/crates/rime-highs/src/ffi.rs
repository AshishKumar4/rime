//! Minimal C API bindings to statically linked HiGHS (`interfaces/highs_c_api.h`).
//!
//! Every constant value and function signature here is verified at compile time against the
//! installed `highs_c_api.h` header by `build.rs` (`rime_highs_abi_check`).

use std::ffi::{c_char, c_double, c_int, c_void};

pub const K_HIGHS_STATUS_ERROR: c_int = -1;
pub const K_HIGHS_STATUS_OK: c_int = 0;
pub const K_HIGHS_STATUS_WARNING: c_int = 1;

pub const K_HIGHS_VAR_TYPE_CONTINUOUS: c_int = 0;
pub const K_HIGHS_VAR_TYPE_INTEGER: c_int = 1;

pub const K_HIGHS_OPTION_TYPE_BOOL: c_int = 0;
pub const K_HIGHS_OPTION_TYPE_INT: c_int = 1;
pub const K_HIGHS_OPTION_TYPE_DOUBLE: c_int = 2;
pub const K_HIGHS_OPTION_TYPE_STRING: c_int = 3;

pub const K_HIGHS_OBJ_SENSE_MINIMIZE: c_int = 1;
pub const K_HIGHS_MATRIX_FORMAT_ROWWISE: c_int = 2;

pub const K_HIGHS_MODEL_STATUS_OPTIMAL: c_int = 7;
pub const K_HIGHS_MODEL_STATUS_INFEASIBLE: c_int = 8;

unsafe extern "C" {
    #[cfg(test)]
    pub fn rime_highs_abi_check() -> c_int;

    pub fn Highs_create() -> *mut c_void;
    pub fn Highs_destroy(highs: *mut c_void);

    pub fn Highs_versionMajor() -> c_int;
    pub fn Highs_versionMinor() -> c_int;
    pub fn Highs_versionPatch() -> c_int;

    pub fn Highs_run(highs: *mut c_void) -> c_int;
    pub fn Highs_getModelStatus(highs: *const c_void) -> c_int;

    pub fn Highs_passMip(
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

    pub fn Highs_getSolution(
        highs: *const c_void,
        col_value: *mut c_double,
        col_dual: *mut c_double,
        row_value: *mut c_double,
        row_dual: *mut c_double,
    ) -> c_int;

    pub fn Highs_getDoubleInfoValue(
        highs: *const c_void,
        info: *const c_char,
        value: *mut c_double,
    ) -> c_int;

    pub fn Highs_getOptionType(
        highs: *const c_void,
        option: *const c_char,
        opt_type: *mut c_int,
    ) -> c_int;

    pub fn Highs_setBoolOptionValue(
        highs: *mut c_void,
        option: *const c_char,
        value: c_int,
    ) -> c_int;
    pub fn Highs_setIntOptionValue(
        highs: *mut c_void,
        option: *const c_char,
        value: c_int,
    ) -> c_int;
    pub fn Highs_setDoubleOptionValue(
        highs: *mut c_void,
        option: *const c_char,
        value: c_double,
    ) -> c_int;
    pub fn Highs_setStringOptionValue(
        highs: *mut c_void,
        option: *const c_char,
        value: *const c_char,
    ) -> c_int;

    pub fn Highs_getBoolOptionValue(
        highs: *const c_void,
        option: *const c_char,
        value: *mut c_int,
    ) -> c_int;
    pub fn Highs_getIntOptionValue(
        highs: *const c_void,
        option: *const c_char,
        value: *mut c_int,
    ) -> c_int;
    pub fn Highs_getDoubleOptionValue(
        highs: *const c_void,
        option: *const c_char,
        value: *mut c_double,
    ) -> c_int;
    pub fn Highs_getStringOptionValue(
        highs: *const c_void,
        option: *const c_char,
        value: *mut c_char,
    ) -> c_int;
}
