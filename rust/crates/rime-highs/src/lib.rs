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
    MilpError, MilpOptionValue, MilpOracle, MilpProblem, MilpProposal, MilpSolverIdentity,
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
                if flag != 0 {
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

        // SAFETY: `handle.ptr` holds the validated MIP passed above.
        let run_rc = unsafe { Highs_run(handle.ptr) };
        let model_status = unsafe { Highs_getModelStatus(handle.ptr) };
        if model_status == K_HIGHS_MODEL_STATUS_INFEASIBLE {
            return Err(MilpError::Infeasible(
                "HiGHS proved the extraction MILP infeasible".to_owned(),
            ));
        }
        if !HighsHandle::status_ok(run_rc) || model_status != K_HIGHS_MODEL_STATUS_OPTIMAL {
            return Err(MilpError::NotOptimal {
                status: model_status as i32,
                message: format!("HiGHS run_rc={run_rc}, model_status={model_status}"),
            });
        }

        let mut col_values = vec![0.0_f64; problem.width];
        let mut col_dual = vec![0.0_f64; problem.width];
        let mut row_value = vec![0.0_f64; problem.row_lower.len()];
        let mut row_dual = vec![0.0_f64; problem.row_lower.len()];
        // SAFETY: output buffers match `num_col` and `num_row` exactly.
        let sol_rc = unsafe {
            Highs_getSolution(
                handle.ptr,
                if problem.width > 0 {
                    col_values.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if problem.width > 0 {
                    col_dual.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if !row_value.is_empty() {
                    row_value.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if !row_dual.is_empty() {
                    row_dual.as_mut_ptr()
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

        Ok(MilpProposal {
            objective,
            col_values,
            dual_bound,
        })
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
}
