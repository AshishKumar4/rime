//! Dedicated leaf HiGHS C-API adapter (`rime-highs`).
//!
//! Architecture & trust boundary:
//! - Isolated in a leaf crate depended on only by `rime-py` (and native compiler frontends),
//!   keeping `rime-algebra` `#![forbid(unsafe_code)]`, Python-free, and C++-free.
//! - Builds pinned MIT-licensed HiGHS statically via `build.rs` (`BUILD_SHARED_EXTRAS_LIB=OFF`,
//!   static stubs, zero `dlopen`, zero `hipo`/BLAS, zero host `libclang` dependency) and verifies
//!   all C API constants and function prototypes against `highs_c_api.h` at compile time.
//! - Explicitly inside the process-memory TCB; `rime-algebra` treats every returned
//!   `MilpProposal` as an untrusted primal/dual witness and verifies primal feasibility and
//!   exact canonical cost before acceptance.

#[cfg(test)]
mod archive;
mod ffi;

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_void};

use ffi::{
    Highs_create, Highs_destroy, Highs_getBoolOptionValue, Highs_getDoubleInfoValue,
    Highs_getDoubleOptionValue, Highs_getIntOptionValue, Highs_getModelStatus, Highs_getOptionType,
    Highs_getSolution, Highs_getStringOptionValue, Highs_passMip, Highs_run,
    Highs_setBoolOptionValue, Highs_setDoubleOptionValue, Highs_setIntOptionValue,
    Highs_setStringOptionValue, Highs_versionMajor, Highs_versionMinor, Highs_versionPatch,
    K_HIGHS_MATRIX_FORMAT_ROWWISE, K_HIGHS_MODEL_STATUS_INFEASIBLE, K_HIGHS_MODEL_STATUS_OPTIMAL,
    K_HIGHS_OBJ_SENSE_MINIMIZE, K_HIGHS_OPTION_TYPE_BOOL, K_HIGHS_OPTION_TYPE_DOUBLE,
    K_HIGHS_OPTION_TYPE_INT, K_HIGHS_OPTION_TYPE_STRING, K_HIGHS_STATUS_ERROR, K_HIGHS_STATUS_OK,
    K_HIGHS_STATUS_WARNING, K_HIGHS_VAR_TYPE_CONTINUOUS, K_HIGHS_VAR_TYPE_INTEGER,
};
use rime_algebra::extract::FEASIBLE_SLACK;
use rime_algebra::milp::{
    LpDualProposal, MilpError, MilpOptionValue, MilpOracle, MilpProblem, MilpProposal,
    MilpSolverIdentity,
};

/// Default HiGHS options whose values affect solver trajectories when not explicitly overridden
/// by caller options (`Passes.oracle`).
const HIGHS_DEFAULT_OPTIONS: [&str; 13] = [
    "random_seed",
    "parallel",
    "threads",
    "time_limit",
    "presolve",
    "mip_max_nodes",
    "mip_rel_gap",
    "mip_abs_gap",
    "mip_feasibility_tolerance",
    "primal_feasibility_tolerance",
    "dual_feasibility_tolerance",
    "simplex_iteration_limit",
    "ipm_iteration_limit",
];

/// Bump whenever `Feasible` / `ExactSum` verdict-replay semantics change.
const CHECKER_VERSION: u32 = 1;

fn canonical_option_name(name: &str) -> &str {
    match name {
        "disp" => "output_flag",
        "node_limit" => "mip_max_nodes",
        other => other,
    }
}

/// RAII wrapper owning one `Highs*` handle; destroys it deterministically on drop.
struct HighsHandle {
    ptr: *mut c_void,
}

impl HighsHandle {
    fn new() -> Result<Self, MilpError> {
        // SAFETY: `Highs_create` takes no arguments and returns an owned opaque handle or null.
        let ptr = unsafe { Highs_create() };
        if ptr.is_null() {
            return Err(MilpError::SolverFailure(
                "Highs_create returned null pointer".to_owned(),
            ));
        }
        Ok(Self { ptr })
    }

    fn status_ok(code: c_int) -> bool {
        code == K_HIGHS_STATUS_OK || code == K_HIGHS_STATUS_WARNING
    }

    fn set_option(&mut self, name: &str, value: &MilpOptionValue) -> Result<(), MilpError> {
        // Match SciPy's `scipy.optimize.milp` option bridge:
        // - `disp` (bool) -> HiGHS `output_flag` (bool)
        // - `presolve` (bool) -> HiGHS `presolve` ("on" / "off")
        // - `node_limit` -> HiGHS `mip_max_nodes`
        let canonical_name = canonical_option_name(name);
        let canonical_val = match (name, value) {
            ("presolve", MilpOptionValue::Bool(b)) => {
                MilpOptionValue::Str(if *b { "on" } else { "off" }.to_owned())
            }
            (_, val) => val.clone(),
        };
        let cname = CString::new(canonical_name).map_err(|_| MilpError::InvalidOption {
            name: name.to_owned(),
            code: K_HIGHS_STATUS_ERROR,
        })?;
        // SAFETY: `self.ptr` is a live `HighsHandle`; `cname` is a valid NUL-terminated string.
        let code = match canonical_val {
            MilpOptionValue::Bool(b) => unsafe {
                Highs_setBoolOptionValue(self.ptr, cname.as_ptr(), c_int::from(b))
            },
            MilpOptionValue::Int(i) => {
                let mut opt_type: c_int = -1;
                let type_rc = unsafe {
                    Highs_getOptionType(self.ptr, cname.as_ptr(), &mut opt_type as *mut c_int)
                };
                if Self::status_ok(type_rc) && opt_type == K_HIGHS_OPTION_TYPE_DOUBLE {
                    unsafe { Highs_setDoubleOptionValue(self.ptr, cname.as_ptr(), i as c_double) }
                } else {
                    let Ok(v) = c_int::try_from(i) else {
                        return Err(MilpError::InvalidOption {
                            name: name.to_owned(),
                            code: K_HIGHS_STATUS_ERROR,
                        });
                    };
                    unsafe { Highs_setIntOptionValue(self.ptr, cname.as_ptr(), v) }
                }
            }
            MilpOptionValue::Float(f) => {
                // Support passing integral floats (e.g. `node_limit: 100.0`) or plain doubles
                // by consulting HiGHS's declared option type.
                let mut opt_type: c_int = -1;
                let type_rc = unsafe {
                    Highs_getOptionType(self.ptr, cname.as_ptr(), &mut opt_type as *mut c_int)
                };
                if Self::status_ok(type_rc) && opt_type == K_HIGHS_OPTION_TYPE_INT {
                    if !f.is_finite() || f.fract() != 0.0 || f < (c_int::MIN as f64) || f > (c_int::MAX as f64) {
                        return Err(MilpError::InvalidOption {
                            name: name.to_owned(),
                            code: K_HIGHS_STATUS_ERROR,
                        });
                    }
                    unsafe { Highs_setIntOptionValue(self.ptr, cname.as_ptr(), f as c_int) }
                } else {
                    unsafe { Highs_setDoubleOptionValue(self.ptr, cname.as_ptr(), f as c_double) }
                }
            }
            MilpOptionValue::Str(s) => {
                let cval = CString::new(s).map_err(|_| MilpError::InvalidOption {
                    name: name.to_owned(),
                    code: K_HIGHS_STATUS_ERROR,
                })?;
                unsafe { Highs_setStringOptionValue(self.ptr, cname.as_ptr(), cval.as_ptr()) }
            }
        };
        if !Self::status_ok(code) {
            return Err(MilpError::InvalidOption {
                name: name.to_owned(),
                code,
            });
        }
        Ok(())
    }

    fn read_option(&self, name: &str) -> Result<MilpOptionValue, MilpError> {
        let cname = CString::new(name).map_err(|_| MilpError::InvalidOption {
            name: name.to_owned(),
            code: K_HIGHS_STATUS_ERROR,
        })?;
        let mut opt_type: c_int = -1;
        // SAFETY: `self.ptr` is valid; `cname` is NUL-terminated; `opt_type` is valid writable storage.
        let rc = unsafe {
            Highs_getOptionType(self.ptr, cname.as_ptr(), &mut opt_type as *mut c_int)
        };
        if !Self::status_ok(rc) {
            return Err(MilpError::InvalidOption {
                name: name.to_owned(),
                code: rc,
            });
        }
        match opt_type {
            t if t == K_HIGHS_OPTION_TYPE_BOOL => {
                let mut v: c_int = 0;
                let grc = unsafe {
                    Highs_getBoolOptionValue(self.ptr, cname.as_ptr(), &mut v as *mut c_int)
                };
                if !Self::status_ok(grc) {
                    return Err(MilpError::InvalidOption {
                        name: name.to_owned(),
                        code: grc,
                    });
                }
                Ok(MilpOptionValue::Bool(v != 0))
            }
            t if t == K_HIGHS_OPTION_TYPE_INT => {
                let mut v: c_int = 0;
                let grc = unsafe {
                    Highs_getIntOptionValue(self.ptr, cname.as_ptr(), &mut v as *mut c_int)
                };
                if !Self::status_ok(grc) {
                    return Err(MilpError::InvalidOption {
                        name: name.to_owned(),
                        code: grc,
                    });
                }
                Ok(MilpOptionValue::Int(i64::from(v)))
            }
            t if t == K_HIGHS_OPTION_TYPE_DOUBLE => {
                let mut v: c_double = 0.0;
                let grc = unsafe {
                    Highs_getDoubleOptionValue(self.ptr, cname.as_ptr(), &mut v as *mut c_double)
                };
                if !Self::status_ok(grc) {
                    return Err(MilpError::InvalidOption {
                        name: name.to_owned(),
                        code: grc,
                    });
                }
                Ok(MilpOptionValue::Float(v))
            }
            t if t == K_HIGHS_OPTION_TYPE_STRING => {
                // HiGHS documents a 512-byte buffer (`kHighsMaximumStringLength`).
                let mut buf = [0u8; 512];
                let grc = unsafe {
                    Highs_getStringOptionValue(
                        self.ptr,
                        cname.as_ptr(),
                        buf.as_mut_ptr().cast::<c_char>(),
                    )
                };
                if !Self::status_ok(grc) {
                    return Err(MilpError::InvalidOption {
                        name: name.to_owned(),
                        code: grc,
                    });
                }
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len() - 1);
                buf[end] = 0;
                let s = CStr::from_bytes_until_nul(&buf)
                    .map_err(|_| MilpError::SolverFailure(format!("non-NUL HiGHS string option {name}")))?
                    .to_string_lossy()
                    .into_owned();
                Ok(MilpOptionValue::Str(s))
            }
            _ => Err(MilpError::InvalidOption {
                name: name.to_owned(),
                code: K_HIGHS_STATUS_ERROR,
            }),
        }
    }
}

impl Drop for HighsHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `Highs_create` and is destroyed exactly once.
            unsafe { Highs_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Validates every CSR slice length, monotonicity, column bound, and `c_int` conversion BEFORE
/// crossing the HiGHS C FFI boundary.
fn validate_problem_for_ffi(problem: &MilpProblem) -> Result<(c_int, c_int, c_int), MilpError> {
    let num_col_usize = problem.width;
    let num_row_usize = problem.row_lower.len();
    let num_nz_usize = problem.row_data.len();

    if problem.cost_vec.len() != num_col_usize
        || problem.var_lower.len() != num_col_usize
        || problem.var_upper.len() != num_col_usize
        || problem.integrality.len() != num_col_usize
    {
        return Err(MilpError::SolverFailure(
            "MILP column vector length mismatch".to_owned(),
        ));
    }
    if problem.row_upper.len() != num_row_usize {
        return Err(MilpError::SolverFailure(
            "MILP row bound length mismatch".to_owned(),
        ));
    }
    if problem.row_indices.len() != num_nz_usize {
        return Err(MilpError::SolverFailure(
            "MILP row_data / row_indices length mismatch".to_owned(),
        ));
    }
    if problem.row_indptr.len() != num_row_usize + 1 {
        return Err(MilpError::SolverFailure(
            "MILP row_indptr length must equal num_row + 1".to_owned(),
        ));
    }
    let num_col = c_int::try_from(num_col_usize)
        .map_err(|_| MilpError::SolverFailure("MILP num_col exceeds c_int::MAX".to_owned()))?;
    let num_row = c_int::try_from(num_row_usize)
        .map_err(|_| MilpError::SolverFailure("MILP num_row exceeds c_int::MAX".to_owned()))?;
    let num_nz = c_int::try_from(num_nz_usize)
        .map_err(|_| MilpError::SolverFailure("MILP num_nz exceeds c_int::MAX".to_owned()))?;

    if problem.row_indptr[0] != 0 || problem.row_indptr[num_row_usize] != num_nz {
        return Err(MilpError::SolverFailure(
            "MILP row_indptr endpoints disagree with num_nz".to_owned(),
        ));
    }
    for r in 0..num_row_usize {
        if problem.row_indptr[r] < 0 || problem.row_indptr[r] > problem.row_indptr[r + 1] {
            return Err(MilpError::SolverFailure(
                "MILP row_indptr is not monotone non-negative".to_owned(),
            ));
        }
    }
    for &col in &problem.row_indices {
        if col < 0 || col >= num_col {
            return Err(MilpError::SolverFailure(format!(
                "MILP column index {col} out of range 0..{num_col}"
            )));
        }
    }
    if problem.cost_vec.iter().any(|v| !v.is_finite())
        || problem.row_data.iter().any(|v| !v.is_finite())
        || problem.var_lower.iter().any(|v| v.is_nan())
        || problem.var_upper.iter().any(|v| v.is_nan())
        || problem.row_lower.iter().any(|v| v.is_nan())
        || problem.row_upper.iter().any(|v| v.is_nan())
    {
        return Err(MilpError::SolverFailure(
            "MILP contains non-finite objective/coefficients or NaN bounds".to_owned(),
        ));
    }
    Ok((num_col, num_row, num_nz))
}

/// In-process HiGHS MILP oracle implementing [`rime_algebra::milp::MilpOracle`].
#[derive(Debug, Default, Clone, Copy)]
pub struct HighsOracle;

struct HighsRawSolution {
    objective: f64,
    col_values: Vec<f64>,
    row_duals: Vec<f64>,
    dual_bound: Option<f64>,
}

impl HighsOracle {
    pub const fn global() -> &'static Self {
        &Self
    }

    pub fn version() -> (i32, i32, i32) {
        // SAFETY: pure read-only version getters with no pointers.
        unsafe {
            (
                Highs_versionMajor() as i32,
                Highs_versionMinor() as i32,
                Highs_versionPatch() as i32,
            )
        }
    }

    fn solve_internal(
        &self,
        problem: &MilpProblem,
        options: &[(String, MilpOptionValue)],
        force_continuous: bool,
    ) -> Result<HighsRawSolution, MilpError> {
        let (num_col, num_row, num_nz) = validate_problem_for_ffi(problem)?;
        let mut handle = HighsHandle::new()?;
        // Silence solver stdout/stderr by default unless caller explicitly overrides `disp`/`output_flag`.
        handle.set_option("output_flag", &MilpOptionValue::Bool(false))?;
        for (k, v) in options {
            handle.set_option(k, v)?;
        }

        let mut has_integer = false;
        let integrality_c: Vec<c_int> = problem
            .integrality
            .iter()
            .map(|&flag| {
                if !force_continuous && flag != 0 {
                    has_integer = true;
                    K_HIGHS_VAR_TYPE_INTEGER
                } else {
                    K_HIGHS_VAR_TYPE_CONTINUOUS
                }
            })
            .collect();

        // HiGHS `Highs_passMip` expects `a_start` of length `num_row` (rowwise) and ignores the
        // trailing `num_nz` entry in CSR `indptr`, plus valid non-null pointers even if `num_nz == 0`.
        // Compile-time proof that `i32` and `c_int` are identical so CSR index slices pass directly.
        const _: fn(&i32) -> &c_int = |x| x;
        let dummy_i32: c_int = 0;
        let dummy_f64: c_double = 0.0;
        let a_start_ptr = if num_row > 0 {
            problem.row_indptr.as_ptr().cast::<c_int>()
        } else {
            &dummy_i32 as *const c_int
        };
        let a_index_ptr = if num_nz > 0 {
            problem.row_indices.as_ptr().cast::<c_int>()
        } else {
            &dummy_i32 as *const c_int
        };
        let a_value_ptr = if num_nz > 0 {
            problem.row_data.as_ptr() as *const c_double
        } else {
            &dummy_f64 as *const c_double
        };
        let col_cost_ptr = if num_col > 0 {
            problem.cost_vec.as_ptr() as *const c_double
        } else {
            &dummy_f64 as *const c_double
        };
        let col_lower_ptr = if num_col > 0 {
            problem.var_lower.as_ptr() as *const c_double
        } else {
            &dummy_f64 as *const c_double
        };
        let col_upper_ptr = if num_col > 0 {
            problem.var_upper.as_ptr() as *const c_double
        } else {
            &dummy_f64 as *const c_double
        };
        let row_lower_ptr = if num_row > 0 {
            problem.row_lower.as_ptr() as *const c_double
        } else {
            &dummy_f64 as *const c_double
        };
        let row_upper_ptr = if num_row > 0 {
            problem.row_upper.as_ptr() as *const c_double
        } else {
            &dummy_f64 as *const c_double
        };
        let integrality_ptr = if num_col > 0 {
            integrality_c.as_ptr()
        } else {
            &dummy_i32 as *const c_int
        };

        // SAFETY: All slice lengths, CSR indptr monotonicity, and column index bounds were verified
        // above by `validate_problem_for_ffi`; every pointer is valid for the declared length.
        let pass_rc = unsafe {
            Highs_passMip(
                handle.ptr,
                num_col,
                num_row,
                num_nz,
                K_HIGHS_MATRIX_FORMAT_ROWWISE,
                K_HIGHS_OBJ_SENSE_MINIMIZE,
                0.0,
                col_cost_ptr,
                col_lower_ptr,
                col_upper_ptr,
                row_lower_ptr,
                row_upper_ptr,
                a_start_ptr,
                a_index_ptr,
                a_value_ptr,
                integrality_ptr,
            )
        };
        if !HighsHandle::status_ok(pass_rc) {
            return Err(MilpError::SolverFailure(format!(
                "Highs_passMip failed with status {pass_rc}"
            )));
        }

        // SAFETY: `handle.ptr` holds the validated model passed above.
        let run_rc = unsafe { Highs_run(handle.ptr) };
        let model_status = unsafe { Highs_getModelStatus(handle.ptr) };
        if model_status == K_HIGHS_MODEL_STATUS_INFEASIBLE {
            return Err(MilpError::Infeasible(
                "HiGHS proved the extraction model infeasible".to_owned(),
            ));
        }
        if !HighsHandle::status_ok(run_rc) || model_status != K_HIGHS_MODEL_STATUS_OPTIMAL {
            return Err(MilpError::NotOptimal {
                status: model_status as i32,
                message: format!("HiGHS run_rc={run_rc}, model_status={model_status}"),
            });
        }

        let mut col_values = vec![0.0_f64; problem.width];
        let mut row_duals = if force_continuous {
            vec![0.0_f64; problem.row_lower.len()]
        } else {
            Vec::new()
        };
        // SAFETY: `col_values` and `row_duals` (when requested for LP duals) match `num_col` and
        // `num_row` exactly; HiGHS `Highs_getSolution` checks each output pointer for NULL before
        // writing, so unused dual and row-activity arrays stay NULL.
        let sol_rc = unsafe {
            Highs_getSolution(
                handle.ptr,
                if problem.width > 0 {
                    col_values.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                if !row_duals.is_empty() {
                    row_duals.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
            )
        };
        if !HighsHandle::status_ok(sol_rc) {
            return Err(MilpError::SolverFailure(format!(
                "Highs_getSolution failed with status {sol_rc}"
            )));
        }

        let mut objective: c_double = 0.0;
        let obj_rc = unsafe {
            Highs_getDoubleInfoValue(
                handle.ptr,
                c"objective_function_value".as_ptr(),
                &mut objective as *mut c_double,
            )
        };
        if !HighsHandle::status_ok(obj_rc) || !objective.is_finite() {
            return Err(MilpError::SolverFailure(format!(
                "HiGHS objective_function_value unavailable or non-finite (rc={obj_rc})"
            )));
        }

        let dual_bound = if has_integer {
            let mut db: c_double = f64::NAN;
            let db_rc = unsafe {
                Highs_getDoubleInfoValue(
                    handle.ptr,
                    c"mip_dual_bound".as_ptr(),
                    &mut db as *mut c_double,
                )
            };
            if HighsHandle::status_ok(db_rc) && db.is_finite() {
                Some(db)
            } else {
                None
            }
        } else {
            None
        };

        Ok(HighsRawSolution {
            objective,
            col_values,
            row_duals,
            dual_bound,
        })
    }
}

impl MilpOracle for HighsOracle {
    fn identity(
        &self,
        options: &[(String, MilpOptionValue)],
    ) -> Result<MilpSolverIdentity, MilpError> {
        let handle = HighsHandle::new()?;
        let mut defaults = Vec::with_capacity(HIGHS_DEFAULT_OPTIONS.len());
        for &name in &HIGHS_DEFAULT_OPTIONS {
            if options.iter().any(|(k, _)| canonical_option_name(k) == name) {
                continue;
            }
            defaults.push((name.to_owned(), handle.read_option(name)?));
        }
        let (major, minor, patch) = Self::version();
        Ok(MilpSolverIdentity {
            solver_name: "highs",
            major,
            minor,
            patch,
            options: options.to_vec(),
            defaults,
            feasible_slack: FEASIBLE_SLACK,
            checker_version: CHECKER_VERSION,
        })
    }

    fn solve(
        &self,
        problem: &MilpProblem,
        options: &[(String, MilpOptionValue)],
    ) -> Result<MilpProposal, MilpError> {
        let raw = self.solve_internal(problem, options, false)?;
        Ok(MilpProposal {
            objective: raw.objective,
            col_values: raw.col_values,
            dual_bound: raw.dual_bound,
        })
    }

    fn solve_lp(
        &self,
        problem: &MilpProblem,
        options: &[(String, MilpOptionValue)],
    ) -> Result<Option<LpDualProposal>, MilpError> {
        let raw = self.solve_internal(problem, options, true)?;
        Ok(Some(LpDualProposal {
            objective: raw.objective,
            col_values: raw.col_values,
            row_duals: raw.row_duals,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_binary_mip_and_returns_dual_bound() {
        // Verify compile-time-checked C API ABI constants match the linked HiGHS header.
        assert_eq!(unsafe { ffi::rime_highs_abi_check() }, 1);
        // min 2*x0 + 5*x1 s.t. x0 + x1 >= 1, x0, x1 in {0, 1} => x0=1, x1=0, obj=2.
        let problem = MilpProblem {
            width: 2,
            cost_vec: vec![2.0, 5.0],
            row_data: vec![1.0, 1.0],
            row_indices: vec![0, 1],
            row_indptr: vec![0, 2],
            row_lower: vec![1.0],
            row_upper: vec![f64::INFINITY],
            integrality: vec![1, 1],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        let prop = HighsOracle::global().solve(&problem, &[]).expect("optimal");
        assert!((prop.objective - 2.0).abs() < 1e-9, "got {}", prop.objective);
        assert!((prop.col_values[0] - 1.0).abs() < 1e-9);
        assert!(prop.col_values[1].abs() < 1e-9);
        let db = prop.dual_bound.expect("MIP dual bound present");
        assert!((db - 2.0).abs() < 1e-6, "dual_bound={db}");
    }

    #[test]
    fn reports_infeasible_mip_and_invalid_option_and_nan_rejection() {
        let infeasible = MilpProblem {
            width: 1,
            cost_vec: vec![1.0],
            row_data: vec![1.0],
            row_indices: vec![0],
            row_indptr: vec![0, 1],
            row_lower: vec![2.0],
            row_upper: vec![2.0],
            integrality: vec![1],
            var_lower: vec![0.0],
            var_upper: vec![1.0],
        };
        assert!(matches!(
            HighsOracle::global().solve(&infeasible, &[]),
            Err(MilpError::Infeasible(_))
        ));

        let bad_opt = vec![("not_a_real_highs_option".to_owned(), MilpOptionValue::Int(1))];
        assert!(matches!(
            HighsOracle::global().solve(&infeasible, &bad_opt),
            Err(MilpError::InvalidOption { .. })
        ));

        let mut nan_prob = infeasible;
        nan_prob.cost_vec[0] = f64::NAN;
        assert!(matches!(
            HighsOracle::global().solve(&nan_prob, &[]),
            Err(MilpError::SolverFailure(_))
        ));

        let id1 = HighsOracle::global().identity(&[]).expect("identity");
        let id2 = HighsOracle::global().identity(&[]).expect("identity");
        assert_eq!(id1, id2);
        assert_eq!(id1.solver_name, "highs");
        assert!(id1.major >= 1);
        for key in [
            "presolve",
            "mip_rel_gap",
            "mip_abs_gap",
            "mip_feasibility_tolerance",
            "primal_feasibility_tolerance",
            "dual_feasibility_tolerance",
        ] {
            assert!(
                id1.defaults.iter().any(|(k, _)| k == key),
                "expected {key} in default solver identity"
            );
        }
        let one_opt = vec![("presolve".to_owned(), MilpOptionValue::Bool(false))];
        let id_one = HighsOracle::global()
            .identity(&one_opt)
            .expect("single-option identity");
        assert_ne!(id1, id_one);
        assert!(!id_one.defaults.iter().any(|(k, _)| k == "presolve"));
        assert!(id_one.defaults.iter().any(|(k, _)| k == "mip_rel_gap"));

        let alias_opt = vec![("node_limit".to_owned(), MilpOptionValue::Int(10))];
        let id_alias = HighsOracle::global()
            .identity(&alias_opt)
            .expect("alias-option identity");
        assert!(!id_alias.defaults.iter().any(|(k, _)| k == "mip_max_nodes"));

        let tight = vec![
            ("mip_rel_gap".to_owned(), MilpOptionValue::Float(0.0)),
            ("mip_abs_gap".to_owned(), MilpOptionValue::Float(0.0)),
            ("mip_feasibility_tolerance".to_owned(), MilpOptionValue::Float(1e-8)),
            ("presolve".to_owned(), MilpOptionValue::Bool(false)),
        ];
        let id_tight = HighsOracle::global().identity(&tight).expect("tight identity");
        assert_ne!(id1, id_tight);
        for key in ["presolve", "mip_rel_gap", "mip_abs_gap", "mip_feasibility_tolerance"] {
            assert!(
                !id_tight.defaults.iter().any(|(k, _)| k == key),
                "overridden option {key} must not also appear in defaults"
            );
        }

        let tight_prob = MilpProblem {
            width: 2,
            cost_vec: vec![2.0, 5.0],
            row_data: vec![1.0, 1.0],
            row_indices: vec![0, 1],
            row_indptr: vec![0, 2],
            row_lower: vec![1.0],
            row_upper: vec![f64::INFINITY],
            integrality: vec![1, 1],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        let prop = HighsOracle::global()
            .solve(&tight_prob, &tight)
            .expect("tight solve optimal");
        assert!((prop.objective - 2.0).abs() < 1e-9);
        assert!((prop.dual_bound.expect("dual bound") - 2.0).abs() < 1e-8);
    }

    #[test]
    fn highs_lp_duals_certify_large_extract_graph_and_region_milp_past_64_nodes() {
        use std::collections::BTreeMap;

        use rime_algebra::extract::{
            ExtractGraph, Level, MultiLevelCost, build_milp_base, certify_extract_graph_choice,
            extract_greedy_dag_with,
        };
        use rime_algebra::milp::MilpSession;
        use rime_algebra::pricing::{LeafPriceInfo, PriceSchedule, RegionPriceSpec};
        use rime_facts::catalog::target_by_generation;
        use rime_facts::op_work::FormsTable;
        use rime_facts::work::{PricedTarget, Work};

        // 1. Direct LP dual check on `HighsOracle::solve_lp`:
        //    min 2*x0 + 5*x1 s.t. x0 + x1 >= 1, x0, x1 in [0, 1] => obj=2, row_dual[0]=2.
        let lp_prob = MilpProblem {
            width: 2,
            cost_vec: vec![2.0, 5.0],
            row_data: vec![1.0, 1.0],
            row_indices: vec![0, 1],
            row_indptr: vec![0, 2],
            row_lower: vec![1.0],
            row_upper: vec![f64::INFINITY],
            integrality: vec![1, 1],
            var_lower: vec![0.0, 0.0],
            var_upper: vec![1.0, 1.0],
        };
        let lp = HighsOracle::global()
            .solve_lp(&lp_prob, &[])
            .expect("solve_lp")
            .expect("HiGHS returns LP duals");
        assert!((lp.objective - 2.0).abs() < 1e-9);
        assert!((lp.row_duals[0] - 2.0).abs() < 1e-9);

        // 2. 90-node cyclic multi-level ExtractGraph certified end-to-end via HiGHS LP duals + Lean check_optimal.
        let mut g = ExtractGraph::new(3, 2);
        let best_root = g
            .add_node(
                0,
                "best_root",
                vec![1],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.7e-6], 0.0, 0.0),
                        Level::new(vec![1.0e-6], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let best_leaf = g
            .add_node(
                1,
                "best_leaf",
                vec![],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.2e-6], 0.0, 0.0),
                        Level::new(vec![0.5e-6], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        // Add a zero-cost cycle `root_cyc -> class2 -> cyc_back -> class0` that HiGHS must cut via Row::Cycle!
        let _root_cyc = g
            .add_node(
                0,
                "root_cyc",
                vec![2],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.0], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        let _cyc_back = g
            .add_node(
                2,
                "cyc_back",
                vec![0],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![0.0], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        for i in 0..86 {
            let extra = (1.5 + i as f64 * 0.05) * 1e-6;
            g.add_node(
                0,
                format!("dearer_{i}"),
                vec![1],
                MultiLevelCost {
                    levels: vec![
                        Level::new(vec![extra], 0.0, 0.0),
                        Level::new(vec![0.0], 0.0, 0.0),
                    ],
                },
            )
            .unwrap();
        }
        let chosen = BTreeMap::from([(0, best_root), (1, best_leaf)]);
        let cert = certify_extract_graph_choice(
            &g,
            0,
            &[],
            &chosen,
            Some(HighsOracle::global()),
            256,
        )
        .expect("HiGHS LP duals + cycle cut must certify 90-node cyclic graph via Lean check_optimal");
        assert!(!cert.cycle_nodes.is_empty());

        // 3. 80-node Region MilpSession (exceeding the old 64-node cap!) solved and certified
        //    globally optimal end-to-end via `HighsOracle` + Lean `check_optimal`!
        let target = PricedTarget::new(target_by_generation("sm90").unwrap()).unwrap();
        let spec = RegionPriceSpec {
            target,
            schedule: PriceSchedule::Fused,
            stable: false,
            forbid_derivation_markers: false,
            forms_table: FormsTable::None,
            leaves: BTreeMap::from([(
                0,
                LeafPriceInfo {
                    shape: vec![64],
                    dtype: "float32".into(),
                    itemsize_override: None,
                    outside_work: None,
                },
            )]),
            params: Vec::new(),
            literals: None,
            expected_roots: None,
            states: Vec::new(),
            allowed_state_sides: None,
            rescaled_ops: Vec::new(),
        };
        // 80-node diamond chain with 2^15 > 4096 DAGs so pure residual B&B would exhaust its 4096
        // step budget, proving `certified_global == true` came strictly from Lean `check_optimal`!
        let num_stages = 15usize;
        let num_classes = num_stages + 1;
        let mut rg = ExtractGraph::new(num_classes, 2);
        let mut rworks = Vec::new();
        let w_leaf = Work {
            operations: 1_000.0,
            ..Work::default()
        };
        rg.add_node(num_stages, "leaf", vec![], spec.work_to_cost(&w_leaf, 0.0, false))
            .unwrap();
        rworks.push((w_leaf, false, 0.0));
        for stage in (0..num_stages).rev() {
            for alt in 0..5 {
                let w = Work {
                    operations: 10_000.0 * (1.0 + alt as f64 * 0.25),
                    ..Work::default()
                };
                let extra = if alt == 0 { 0.0 } else { 1e-9 * alt as f64 };
                rg.add_node(
                    stage,
                    format!("s{stage}_a{alt}"),
                    vec![stage + 1],
                    spec.work_to_cost(&w, extra, false),
                )
                .unwrap();
                rworks.push((w, false, extra));
            }
        }
        assert!(rg.nodes().len() > 64, "graph must exceed old 64-node cap");
        let greedy = extract_greedy_dag_with(&rg, 0, |nodes| {
            spec.sum_nodes_to_cost(&rworks, nodes).unwrap()
        })
        .unwrap();
        let greedy_work = rime_algebra::pricing::sum_chosen_work(
            &rg,
            &rworks,
            &greedy.chosen_by_class,
            0,
            false,
        )
        .unwrap();
        let greedy_cost = spec.summed_work_to_cost(
            &greedy_work.0,
            &greedy_work.1,
            &greedy_work.2,
            &greedy_work.3,
        );
        let mut session = MilpSession::new_region(
            rg.clone(),
            rworks,
            spec,
            0,
            true,
            false,
            greedy,
            greedy_cost,
            greedy_work.0,
            greedy_work.1,
            0.0,
            build_milp_base(&rg, 0),
        )
        .unwrap();
        let (resolved, _) = session
            .solve_choices_with_oracle(HighsOracle::global(), &[], None)
            .expect("solve 76-node 5^15-DAG region via HiGHS");
        assert!(resolved.solver_within_tol);
        assert!(
            resolved.certified_global,
            "5^15-DAG >64-node region MUST be globally certified via Lean check_optimal LP duals"
        );
    }

    #[test]
    fn verified_archive_cache_rejects_mutated_cpp_and_ignores_legacy_unpacked_dir() {
        use std::fs;
        use std::process::Command;

        let pid = std::process::id();
        let base = std::env::temp_dir().join(format!("rime_highs_archive_auth_{pid}"));
        let _ = fs::remove_dir_all(&base);
        let stage_good = base.join("stage_good");
        let stage_bad = base.join("stage_bad");
        let cache_root = base.join("cache");
        let out_cold = base.join("out_cold");
        let out_warm = base.join("out_warm");
        let out_tampered = base.join("out_tampered");
        let top_dir = "HiGHS-testpin";
        let commit = "testpin";

        let build_tar = |stage: &std::path::Path, cpp_body: &str, archive_out: &std::path::Path| {
            let root = stage.join(top_dir);
            fs::create_dir_all(root.join("src/interfaces")).unwrap();
            fs::write(root.join("CMakeLists.txt"), "cmake_minimum_required(VERSION 3.15)\n").unwrap();
            fs::write(root.join("LICENSE.txt"), "MIT License\n").unwrap();
            fs::write(root.join("src/interfaces/highs_c_api.cpp"), cpp_body).unwrap();
            let status = Command::new("tar")
                .arg("-czf")
                .arg(archive_out)
                .arg("-C")
                .arg(stage)
                .arg(top_dir)
                .status()
                .expect("tar must run");
            assert!(status.success(), "tar failed: {status}");
        };

        let good_tar = base.join("good.tar.gz");
        let bad_tar = base.join("bad.tar.gz");
        build_tar(&stage_good, "// authentic HiGHS source\n", &good_tar);
        // Same LICENSE.txt, 1-byte different non-license C++ source.
        build_tar(&stage_bad, "// tampered HiGHS source!\n", &bad_tar);

        let good_bytes = fs::read(&good_tar).unwrap();
        let expected_sha = archive::sha256_hex(&good_bytes);
        assert_ne!(expected_sha, archive::sha256_hex(&fs::read(&bad_tar).unwrap()));

        // Pre-plant a tampered legacy unpacked directory + `.rime_ready` marker under `cache_root`.
        let legacy_dir = cache_root.join(top_dir);
        fs::create_dir_all(legacy_dir.join("src/interfaces")).unwrap();
        fs::write(legacy_dir.join("CMakeLists.txt"), "legacy\n").unwrap();
        fs::write(legacy_dir.join(".rime_ready"), b"ok\n").unwrap();
        fs::write(legacy_dir.join("src/interfaces/highs_c_api.cpp"), "// legacy tampered!\n").unwrap();

        // 1. Cold fetch verifies archive handle-bound, caches `.tar.gz`, ignores legacy unpacked dir,
        //    and extracts into digest-namespaced `$OUT_DIR/highs-src-<sha16>`.
        let mut fetches = 0usize;
        let (cached_path, cold_src) = archive::resolve_verified_archive(
            &cache_root,
            &out_cold,
            commit,
            top_dir,
            &expected_sha,
            |dst| {
                fetches += 1;
                fs::copy(&good_tar, dst).map(|_| ()).map_err(|e| e.to_string())
            },
        )
        .expect("cold archive resolution");
        assert_eq!(fetches, 1);
        assert_eq!(cold_src, archive::digest_src_dir(&out_cold, &expected_sha));
        assert_eq!(
            fs::read_to_string(cold_src.join("src/interfaces/highs_c_api.cpp")).unwrap(),
            "// authentic HiGHS source\n"
        );

        // 2. Warm build re-verifies cached `.tar.gz` without fetching and extracts cleanly.
        let (_, warm_src) = archive::resolve_verified_archive(
            &cache_root,
            &out_warm,
            commit,
            top_dir,
            &expected_sha,
            |_| Err("warm build must not refetch".to_owned()),
        )
        .expect("warm archive resolution");
        assert_eq!(
            fs::read_to_string(warm_src.join("src/interfaces/highs_c_api.cpp")).unwrap(),
            "// authentic HiGHS source\n"
        );

        // 3. Oversized cached archive is refused before reading past the bound.
        let err = archive::resolve_verified_archive_bounded(
            &cache_root,
            &out_tampered,
            commit,
            top_dir,
            &expected_sha,
            16,
            |_| Err("oversized cache must refuse loudly, not refetch".to_owned()),
        )
        .expect_err("archive exceeding max_bytes must fail");
        assert!(err.contains("exceeds maximum size"), "unexpected error: {err}");

        // 4. Tampering cached `.tar.gz` with mutated C++ source (identical LICENSE.txt) is refused
        //    loudly BEFORE extraction so mutated bytes can never compile under the pin.
        fs::copy(&bad_tar, &cached_path).unwrap();
        let err = archive::resolve_verified_archive(
            &cache_root,
            &out_tampered,
            commit,
            top_dir,
            &expected_sha,
            |_| Err("tampered cache must refuse loudly, not silently refetch".to_owned()),
        )
        .expect_err("tampered cached archive must fail SHA-256 verification");
        assert!(err.contains("SHA-256 mismatch"), "unexpected error: {err}");
        assert!(!archive::digest_src_dir(&out_tampered, &expected_sha).exists());

        // 5. Symlink at the cached archive slot is refused even if it points to the authentic tarball.
        #[cfg(unix)]
        {
            fs::remove_file(&cached_path).unwrap();
            std::os::unix::fs::symlink(&good_tar, &cached_path).unwrap();
            let err = archive::resolve_verified_archive(
                &cache_root,
                &out_tampered,
                commit,
                top_dir,
                &expected_sha,
                |_| Err("symlink must refuse loudly, not refetch".to_owned()),
            )
            .expect_err("symlinked cached archive must be rejected");
            assert!(err.contains("regular file"), "unexpected error: {err}");
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn two_pin_cmake_fixture_relinks_second_pin_despite_older_source_mtime() {
        use std::fs;
        use std::process::Command;

        let pid = std::process::id();
        let base = std::env::temp_dir().join(format!("rime_highs_twopin_cmake_{pid}"));
        let _ = fs::remove_dir_all(&base);
        let cache_root = base.join("cache");
        let shared_out = base.join("shared_out");
        let stage_p1 = base.join("stage_p1");
        let stage_p2 = base.join("stage_p2");
        let top_dir = "HiGHS-pin";

        let make_pin_archive = |stage: &std::path::Path,
                                ret_code: i32,
                                old_mtime: bool,
                                out_tar: &std::path::Path| {
            let root = stage.join(top_dir);
            fs::create_dir_all(&root).unwrap();
            fs::write(
                root.join("CMakeLists.txt"),
                concat!(
                    "cmake_minimum_required(VERSION 3.15)\n",
                    "project(pin_fixture C)\n",
                    "add_library(pin_fixture STATIC pin_impl.c)\n",
                    "add_executable(pin_driver main.c)\n",
                    "target_link_libraries(pin_driver PRIVATE pin_fixture)\n",
                    "add_custom_target(run_pin_driver\n",
                    "  COMMAND $<TARGET_FILE:pin_driver>\n",
                    "  DEPENDS pin_driver\n",
                    ")\n",
                ),
            )
            .unwrap();
            let impl_path = root.join("pin_impl.c");
            fs::write(
                &impl_path,
                format!("int rime_pin_value(void) {{ return {ret_code}; }}\n"),
            )
            .unwrap();
            let main_path = root.join("main.c");
            fs::write(
                &main_path,
                "#include <stdio.h>\nint rime_pin_value(void);\nint main(void) { printf(\"PIN_VALUE=%d\\n\", rime_pin_value()); return 0; }\n",
            )
            .unwrap();
            if old_mtime {
                // Force Pin 2's source mtimes to year 2000 (strictly older than Pin 1's `.o`/`.a`)
                // using portable std::fs::File::set_modified (works across Linux/macOS/Windows).
                let year_2000 =
                    std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(946_684_800);
                for p in [&impl_path, &main_path, &root.join("CMakeLists.txt")] {
                    fs::OpenOptions::new()
                        .write(true)
                        .open(p)
                        .expect("open source file for mtime")
                        .set_modified(year_2000)
                        .expect("set_modified year 2000");
                }
            }
            let st = Command::new("tar")
                .arg("-czf")
                .arg(out_tar)
                .arg("-C")
                .arg(stage)
                .arg(top_dir)
                .status()
                .expect("tar must run");
            assert!(st.success(), "tar failed: {st}");
        };

        let tar_p1 = base.join("pin1.tar.gz");
        let tar_p2 = base.join("pin2.tar.gz");
        make_pin_archive(&stage_p1, 101, false, &tar_p1);
        make_pin_archive(&stage_p2, 202, true, &tar_p2);
        let sha_p1 = archive::sha256_hex(&fs::read(&tar_p1).unwrap());
        let sha_p2 = archive::sha256_hex(&fs::read(&tar_p2).unwrap());
        assert_ne!(sha_p1, sha_p2);

        let build_and_run_pin = |commit: &str, sha: &str, tar_src: &std::path::Path| -> i32 {
            let (cmake_prefix, _) = archive::prepare_cmake_prefix(
                &shared_out,
                "host-fixture",
                commit,
                sha,
                &[],
            )
            .expect("prepare_cmake_prefix");
            let (_, src_dir) = archive::resolve_verified_archive(
                &cache_root,
                &shared_out,
                commit,
                top_dir,
                sha,
                |dst| fs::copy(tar_src, dst).map(|_| ()).map_err(|e| e.to_string()),
            )
            .expect("resolve_verified_archive");
            let build_dir = cmake_prefix.join("build");
            let cfg = Command::new("cmake")
                .arg("-S")
                .arg(&src_dir)
                .arg("-B")
                .arg(&build_dir)
                .arg("-DCMAKE_BUILD_TYPE=Release")
                .status()
                .expect("cmake configure");
            assert!(cfg.success(), "cmake configure failed: {cfg}");
            let bld = Command::new("cmake")
                .arg("--build")
                .arg(&build_dir)
                .args(["--config", "Release", "--target", "run_pin_driver"])
                .output()
                .expect("cmake build and execute run_pin_driver");
            assert!(
                bld.status.success(),
                "cmake run_pin_driver failed: {}\n{}",
                bld.status,
                String::from_utf8_lossy(&bld.stderr)
            );
            let stdout = String::from_utf8_lossy(&bld.stdout);
            stdout
                .lines()
                .find_map(|line| line.trim().strip_prefix("PIN_VALUE="))
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or_else(|| panic!("missing PIN_VALUE=... in cmake output:\n{stdout}"))
        };

        assert_eq!(build_and_run_pin("pin1", &sha_p1, &tar_p1), 101);
        // Pin 2 reuses the exact same `shared_out` with year-2000 source mtimes; per-key CMake
        // prefix + digest-namespaced source dir MUST compile and link Pin 2 (`202`), never Pin 1.
        assert_eq!(build_and_run_pin("pin2", &sha_p2, &tar_p2), 202);

        // Failed cleanup of a stale tree MUST return Err and leave the prior stamp untouched.
        let stamp_path = shared_out.join("rime_highs_toolchain.stamp");
        let stamp_before = fs::read_to_string(&stamp_path).unwrap();
        let failed_cleanup = archive::prepare_cmake_prefix_with_remover(
            &shared_out,
            "host-fixture",
            "pin3",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &[],
            |p| {
                if p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("highs-cmake-"))
                {
                    Err(format!("injected removal failure on {}", p.display()))
                } else {
                    Ok(())
                }
            },
        );
        assert!(
            failed_cleanup.is_err(),
            "failed stale cleanup must propagate error rather than silently advancing stamp"
        );
        assert_eq!(
            fs::read_to_string(&stamp_path).unwrap(),
            stamp_before,
            "failed cleanup must not establish the new build stamp"
        );

        // Streaming fetch limiter MUST abort before writing >max_bytes even with no Content-Length.
        let bounded_dst = base.join("streamed.bin");
        let mut unbounded = std::io::repeat(0x5au8);
        let limit = 128 * 1024;
        let err = archive::stream_bounded_to_file(&mut unbounded, "synthetic", &bounded_dst, limit)
            .expect_err("unbounded stream must fail once exceeding max_bytes");
        assert!(err.contains("exceeds maximum size"), "unexpected error: {err}");
        assert!(
            !bounded_dst.exists(),
            "aborted oversized stream must not leave partial download file on disk"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
