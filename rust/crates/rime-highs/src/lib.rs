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
mod highs_abi;

use std::ffi::{CString, c_char, c_double, c_int, c_void};

use ffi::{
    Highs_create, Highs_destroy, Highs_getBoolOptionValue, Highs_getDoubleInfoValue,
    Highs_getDoubleOptionValue, Highs_getIntOptionValue, Highs_getModelStatus, Highs_getOptionType,
    Highs_getSolution, Highs_getStringOptionValue, Highs_run, Highs_setBoolOptionValue,
    Highs_setDoubleOptionValue, Highs_setIntOptionValue, Highs_setStringOptionValue,
    Highs_versionMajor, Highs_versionMinor, Highs_versionPatch, K_HIGHS_MATRIX_FORMAT_ROWWISE,
    K_HIGHS_MAXIMUM_STRING_LENGTH, K_HIGHS_MODEL_STATUS_INFEASIBLE, K_HIGHS_MODEL_STATUS_OPTIMAL,
    K_HIGHS_OBJ_SENSE_MINIMIZE, K_HIGHS_OPTION_TYPE_BOOL, K_HIGHS_OPTION_TYPE_DOUBLE,
    K_HIGHS_OPTION_TYPE_INT, K_HIGHS_OPTION_TYPE_STRING, K_HIGHS_STATUS_ERROR, K_HIGHS_STATUS_OK,
    K_HIGHS_STATUS_WARNING, K_HIGHS_VAR_TYPE_CONTINUOUS, K_HIGHS_VAR_TYPE_INTEGER,
};
use highs_abi::{CsrAbiError, HighsMipSlices, HighsRunOutcome, MipAbiError};
use rime_algebra::extract::FEASIBLE_SLACK;
use rime_algebra::milp::{
    LpDualProposal, MilpError, MilpOptionValue, MilpOracle, MilpProblem, MilpProposal,
    MilpSolverIdentity,
};

// Compile-time constant parity pinning Verus-verified `highs_abi` constants to `ffi::K_HIGHS_*`
// (which `build.rs` compile-time checks via C++ `static_assert` against `highs_c_api.h`).
const _: () = {
    assert!(highs_abi::highs_status_ok_code() == K_HIGHS_STATUS_OK);
    assert!(highs_abi::highs_status_warning_code() == K_HIGHS_STATUS_WARNING);
    assert!(highs_abi::highs_var_type_continuous() == K_HIGHS_VAR_TYPE_CONTINUOUS);
    assert!(highs_abi::highs_var_type_integer() == K_HIGHS_VAR_TYPE_INTEGER);
    assert!(highs_abi::highs_model_status_optimal() == K_HIGHS_MODEL_STATUS_OPTIMAL);
    assert!(highs_abi::highs_model_status_infeasible() == K_HIGHS_MODEL_STATUS_INFEASIBLE);
    assert!(highs_abi::highs_matrix_format_rowwise() == K_HIGHS_MATRIX_FORMAT_ROWWISE);
    assert!(highs_abi::highs_obj_sense_minimize() == K_HIGHS_OBJ_SENSE_MINIMIZE);
    assert!(highs_abi::highs_max_string_length() == K_HIGHS_MAXIMUM_STRING_LENGTH);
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
        highs_abi::highs_status_is_ok(code)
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
                    let Ok(v) = highs_abi::narrow_c_int_option(i) else {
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
                // Buffer capacity is compile-time pinned to `kHighsMaximumStringLength` in `build.rs`.
                let mut buf = [0u8; K_HIGHS_MAXIMUM_STRING_LENGTH];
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
                let Some(nul_pos) = highs_abi::find_nul_terminator(&buf) else {
                    return Err(MilpError::SolverFailure(format!(
                        "non-NUL HiGHS string option {name}"
                    )));
                };
                let s = String::from_utf8_lossy(&buf[..nul_pos]).into_owned();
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

fn map_mip_abi_error(err: MipAbiError, width: usize) -> MilpError {
    match err {
        MipAbiError::NullHandle => {
            MilpError::SolverFailure("Highs_create returned null handle".to_owned())
        }
        MipAbiError::NonFiniteOrNanData => MilpError::SolverFailure(
            "MILP contains non-finite objective/coefficients or NaN bounds".to_owned(),
        ),
        MipAbiError::Csr(CsrAbiError::ColumnLengthMismatch) => {
            MilpError::SolverFailure("MILP column vector length mismatch".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::RowBoundLengthMismatch) => {
            MilpError::SolverFailure("MILP row bound length mismatch".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::RowDataIndicesLengthMismatch) => {
            MilpError::SolverFailure("MILP row_data / row_indices length mismatch".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::IndptrLengthMismatch) => {
            MilpError::SolverFailure("MILP row_indptr length must equal num_row + 1".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::NumColExceedsCInt) => {
            MilpError::SolverFailure("MILP num_col exceeds c_int::MAX".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::NumRowExceedsCInt) => {
            MilpError::SolverFailure("MILP num_row exceeds c_int::MAX".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::NumNzExceedsCInt) => {
            MilpError::SolverFailure("MILP num_nz exceeds c_int::MAX".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::IndptrEndpointMismatch) => {
            MilpError::SolverFailure("MILP row_indptr endpoints disagree with num_nz".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::IndptrNotMonotone) => {
            MilpError::SolverFailure("MILP row_indptr is not monotone non-negative".to_owned())
        }
        MipAbiError::Csr(CsrAbiError::ColIndexOutOfRange(col)) => {
            MilpError::SolverFailure(format!("MILP column index {col} out of range 0..{width}"))
        }
    }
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
        let mut handle = HighsHandle::new()?;
        // Silence solver stdout/stderr by default unless caller explicitly overrides `disp`/`output_flag`.
        handle.set_option("output_flag", &MilpOptionValue::Bool(false))?;
        for (k, v) in options {
            handle.set_option(k, v)?;
        }

        let mip = HighsMipSlices {
            width: problem.width,
            cost_vec: &problem.cost_vec,
            var_lower: &problem.var_lower,
            var_upper: &problem.var_upper,
            row_lower: &problem.row_lower,
            row_upper: &problem.row_upper,
            row_indptr: &problem.row_indptr,
            row_indices: &problem.row_indices,
            row_data: &problem.row_data,
            integrality: &problem.integrality,
        };
        let (pass_rc, has_integer) =
            highs_abi::pass_mip_checked(&mip, force_continuous, handle.ptr.cast::<u8>())
                .map_err(|err| map_mip_abi_error(err, problem.width))?;
        if !HighsHandle::status_ok(pass_rc) {
            return Err(MilpError::SolverFailure(format!(
                "Highs_passMip failed with status {pass_rc}"
            )));
        }

        // SAFETY: `handle.ptr` holds the validated model passed above.
        let run_rc = unsafe { Highs_run(handle.ptr) };
        let model_status = unsafe { Highs_getModelStatus(handle.ptr) };
        match highs_abi::classify_run_outcome(run_rc, model_status) {
            HighsRunOutcome::RunError => {
                return Err(MilpError::SolverFailure(format!(
                    "Highs_run failed: run_rc={run_rc}, model_status={model_status}"
                )));
            }
            HighsRunOutcome::Infeasible => {
                return Err(MilpError::Infeasible(
                    "HiGHS proved the extraction model infeasible".to_owned(),
                ));
            }
            HighsRunOutcome::NotOptimal => {
                return Err(MilpError::NotOptimal {
                    status: model_status as i32,
                    message: format!("HiGHS run_rc={run_rc}, model_status={model_status}"),
                });
            }
            HighsRunOutcome::Optimal => {}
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

        let mut nan_prob = infeasible.clone();
        nan_prob.cost_vec[0] = f64::NAN;
        assert!(matches!(
            HighsOracle::global().solve(&nan_prob, &[]),
            Err(MilpError::SolverFailure(_))
        ));
        let mut bad_indptr = infeasible.clone();
        bad_indptr.row_indptr = vec![1, 0];
        assert!(matches!(
            HighsOracle::global().solve(&bad_indptr, &[]),
            Err(MilpError::SolverFailure(_))
        ));
        let mut bad_col = infeasible;
        bad_col.row_indices = vec![1];
        assert!(matches!(
            HighsOracle::global().solve(&bad_col, &[]),
            Err(MilpError::SolverFailure(_))
        ));
        assert_eq!(highs_abi::find_nul_terminator(&[]), None);
        assert_eq!(highs_abi::find_nul_terminator(&[b'x'; 512]), None);
        assert_eq!(highs_abi::find_nul_terminator(b"on\0rest"), Some(2));
        assert_eq!(
            highs_abi::pack_integrality_c(&[0, 1], false),
            (vec![K_HIGHS_VAR_TYPE_CONTINUOUS, K_HIGHS_VAR_TYPE_INTEGER], true)
        );
        assert_eq!(
            highs_abi::pack_integrality_c(&[0, 1], true),
            (vec![K_HIGHS_VAR_TYPE_CONTINUOUS, K_HIGHS_VAR_TYPE_CONTINUOUS], false)
        );
        assert_eq!(
            highs_abi::classify_run_outcome(K_HIGHS_STATUS_WARNING, K_HIGHS_MODEL_STATUS_OPTIMAL),
            HighsRunOutcome::Optimal
        );
        assert_eq!(
            highs_abi::classify_run_outcome(K_HIGHS_STATUS_OK, K_HIGHS_MODEL_STATUS_INFEASIBLE),
            HighsRunOutcome::Infeasible
        );
        assert_eq!(
            highs_abi::classify_run_outcome(K_HIGHS_STATUS_ERROR, K_HIGHS_MODEL_STATUS_INFEASIBLE),
            HighsRunOutcome::RunError
        );
        assert_eq!(
            highs_abi::classify_run_outcome(99, K_HIGHS_MODEL_STATUS_OPTIMAL),
            HighsRunOutcome::RunError
        );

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
        let home_dir = base.join("home");
        let kept_dir = base.join("kept");
        let out_cold = base.join("out_cold");
        let out_warm = base.join("out_warm");
        let out_tampered = base.join("out_tampered");
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        let resolver = manifest_dir.join("highs_archive.py");
        let top_dir = "HiGHS-testpin";
        let commit = "1111111111111111111111111111111111111111";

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

        let write_pin = |path: &std::path::Path, sha: &str, max_bytes: usize, extra: &str| {
            fs::write(
                path,
                format!(
                    "commit={commit}\nsha256={sha}\ntop_dir={top_dir}\n\
                     url=https://example.invalid/highs.tar.gz\nmax_bytes={max_bytes}\n\
                     curl_retry=2\ncurl_retry_delay=0\n{extra}"
                ),
            )
            .unwrap();
        };

        let pin_file = base.join("highs_pin.txt");
        write_pin(&pin_file, &expected_sha, 67_108_864, "");

        // 0. Unknown pin key is rejected cleanly by the single canonical resolver (row 17992).
        let bad_pin = base.join("bad_pin.txt");
        write_pin(&bad_pin, &expected_sha, 67_108_864, "unexpected_key=1\n");
        let bad_pin_err = archive::invoke_highs_resolver(
            &resolver,
            &bad_pin,
            &home_dir,
            None,
            true,
            None,
            None,
        )
        .expect_err("unknown pin key must be rejected");
        assert!(bad_pin_err.contains("unknown key"), "unexpected: {bad_pin_err}");

        // Pre-plant a tampered legacy unpacked directory + `.rime_ready` marker under `home/highs`.
        let cache_root = home_dir.join("highs");
        let legacy_dir = cache_root.join(top_dir);
        fs::create_dir_all(legacy_dir.join("src/interfaces")).unwrap();
        fs::write(legacy_dir.join("CMakeLists.txt"), "legacy\n").unwrap();
        fs::write(legacy_dir.join(".rime_ready"), b"ok\n").unwrap();
        fs::write(legacy_dir.join("src/interfaces/highs_c_api.cpp"), "// legacy tampered!\n").unwrap();

        // Fail-loud curl shim on Unix to prove mirror hits and local-only mode never invoke curl.
        #[cfg(unix)]
        let (curl_log, shim_path_opt) = {
            use std::os::unix::fs::PermissionsExt;
            let shims = base.join("shims");
            fs::create_dir_all(&shims).unwrap();
            let log = base.join("curl.log");
            let curl_shim = shims.join("curl");
            fs::write(
                &curl_shim,
                format!(
                    "#!/bin/sh\necho curl-called >> \"{}\"\necho offline >&2\nexit 22\n",
                    log.display()
                ),
            )
            .unwrap();
            fs::set_permissions(&curl_shim, fs::Permissions::from_mode(0o755)).unwrap();
            let path = std::ffi::OsString::from(format!(
                "{}:{}",
                shims.display(),
                std::env::var("PATH").unwrap_or_default()
            ));
            (log, Some(path))
        };
        #[cfg(not(unix))]
        let shim_path_opt: Option<std::ffi::OsString> = None;

        // 1. Local-only mode (`DEW_HIGHS_LOCAL_ONLY=1`) refuses mirror/network on cache miss.
        let mirror_dir = kept_dir.join("highs");
        fs::create_dir_all(&mirror_dir).unwrap();
        fs::copy(&good_tar, mirror_dir.join(format!("highs-{commit}.tar.gz"))).unwrap();
        let evicted_err = archive::resolve_and_extract(
            &resolver,
            &pin_file,
            &home_dir,
            Some(&kept_dir),
            &out_cold,
            true,
            shim_path_opt.as_deref(),
        )
        .expect_err("DEW_HIGHS_LOCAL_ONLY=1 must fail closed without touching mirror or curl");
        assert!(evicted_err.contains("DEW_HIGHS_LOCAL_ONLY=1"), "unexpected: {evicted_err}");
        #[cfg(unix)]
        assert!(!curl_log.exists(), "local-only miss must never call curl");

        // 2. Direct unlocked Cargo build (`local_only = false`, row 17998) resolves from populated
        //    `DEW_RUST_KEPT/highs` mirror with zero curl calls, ignoring legacy unpacked dir.
        let from_mirror = archive::resolve_and_extract(
            &resolver,
            &pin_file,
            &home_dir,
            Some(&kept_dir),
            &out_cold,
            false,
            shim_path_opt.as_deref(),
        )
        .expect("direct Cargo build must resolve populated DEW_RUST_KEPT mirror without curl");
        #[cfg(unix)]
        assert!(!curl_log.exists(), "populated mirror hit must never call curl");
        assert_eq!(from_mirror.src_dir, archive::digest_src_dir(&out_cold, &expected_sha));
        assert_eq!(
            fs::read_to_string(from_mirror.src_dir.join("src/interfaces/highs_c_api.cpp")).unwrap(),
            "// authentic HiGHS source\n"
        );
        let cached_path = from_mirror.pin.archive_path.clone();

        // 3. Truncated/corrupt local cache is repaired atomically from valid mirror (row 17991) on
        //    unlocked stage, while local-only mode fails closed loudly on tampered local cache.
        fs::copy(&bad_tar, &cached_path).unwrap();
        let tampered_err = archive::resolve_and_extract(
            &resolver,
            &pin_file,
            &home_dir,
            None,
            &out_tampered,
            true,
            shim_path_opt.as_deref(),
        )
        .expect_err("tampered cached archive must fail SHA-256 verification under local-only");
        assert!(tampered_err.contains("SHA-256 mismatch"), "unexpected: {tampered_err}");
        assert!(!archive::digest_src_dir(&out_tampered, &expected_sha).exists());

        let repaired = archive::resolve_and_extract(
            &resolver,
            &pin_file,
            &home_dir,
            Some(&kept_dir),
            &out_warm,
            false,
            shim_path_opt.as_deref(),
        )
        .expect("unlocked stage must repair corrupt local archive atomically from valid mirror");
        #[cfg(unix)]
        assert!(!curl_log.exists(), "mirror repair must not call curl");
        assert_eq!(fs::read(&cached_path).unwrap(), good_bytes);
        assert!(
            repaired
                .pin
                .warnings
                .iter()
                .any(|w| w.contains(&cached_path.display().to_string())),
            "local repair warning must surface for cargo:warning, got {:?}",
            repaired.pin.warnings
        );
        assert_eq!(
            fs::read_to_string(repaired.src_dir.join("src/interfaces/highs_c_api.cpp")).unwrap(),
            "// authentic HiGHS source\n"
        );

        // 3b. Direct Cargo build with a verified local archive and an unwritable corrupt mirror
        //     succeeds and surfaces the path-specific mirror warning for `cargo:warning` (row 17925).
        let kept_unrepair = base.join("kept_unrepair");
        let kept_unrepair_highs = kept_unrepair.join("highs");
        fs::create_dir_all(&kept_unrepair_highs).unwrap();
        let corrupt_mirror = kept_unrepair_highs.join(format!("highs-{commit}.tar.gz"));
        fs::copy(&bad_tar, &corrupt_mirror).unwrap();
        fs::write(kept_unrepair.join(".tmp"), b"not-a-dir").unwrap();
        let out_warn = base.join("out_warn");
        let warned = archive::resolve_and_extract(
            &resolver,
            &pin_file,
            &home_dir,
            Some(&kept_unrepair),
            &out_warn,
            false,
            shim_path_opt.as_deref(),
        )
        .expect("unwritable mirror must not abort verified local direct-Cargo build");
        assert!(
            warned
                .pin
                .warnings
                .iter()
                .any(|w| w.contains(&corrupt_mirror.display().to_string())),
            "mirror publish warning must surface for cargo:warning, got {:?}",
            warned.pin.warnings
        );

        // 4. Oversized pin ceiling refuses cached archive before reading past bound.
        let tiny_pin = base.join("tiny_pin.txt");
        write_pin(&tiny_pin, &expected_sha, 16, "");
        let over_err = archive::resolve_and_extract(
            &resolver,
            &tiny_pin,
            &home_dir,
            None,
            &out_tampered,
            true,
            None,
        )
        .expect_err("archive exceeding max_bytes must fail");
        assert!(over_err.contains("exceeds maximum size"), "unexpected: {over_err}");

        // 4b. Non-ASCII UTF-8 home path round-trips through the resolver pipe cleanly (Windows UTF-8).
        let utf8_home = base.join("home_Jos\u{00e9}");
        let utf8_out = base.join("out_utf8");
        let utf8_res = archive::resolve_and_extract(
            &resolver,
            &pin_file,
            &utf8_home,
            Some(&kept_dir),
            &utf8_out,
            false,
            shim_path_opt.as_deref(),
        )
        .expect("non-ASCII UTF-8 home path must resolve cleanly");
        assert_eq!(
            utf8_res.pin.archive_path,
            utf8_home.join("highs").join(format!("highs-{commit}.tar.gz"))
        );

        // 4c. Single resolver verifies straight into private `--stage-to` copy (row 18042);
        //     stage-output I/O failures fail closed without blaming or rewriting the valid cache.
        let stage_copy = base.join("private_staged_verified.tar.gz");
        let staged_pin = archive::invoke_highs_resolver(
            &resolver,
            &pin_file,
            &home_dir,
            None,
            true,
            Some(&stage_copy),
            None,
        )
        .expect("resolver must stream verified archive directly into private --stage-to file");
        assert_eq!(staged_pin.staged_path.as_deref(), Some(stage_copy.as_path()));
        assert_eq!(fs::read(&stage_copy).unwrap(), good_bytes);
        let stage_io_err = archive::invoke_highs_resolver(
            &resolver,
            &pin_file,
            &home_dir,
            Some(&kept_dir),
            false,
            Some(&stage_copy),
            shim_path_opt.as_deref(),
        )
        .expect_err("existing --stage-to path must fail closed as STAGE_IO");
        assert!(
            stage_io_err.contains(&stage_copy.display().to_string()),
            "expected stage path in error: {stage_io_err}"
        );
        #[cfg(unix)]
        assert!(!curl_log.exists(), "STAGE_IO failure must never trigger curl");

        // 5. Symlink at cached archive slot is refused under local-only mode even when pointing to
        //    the authentic tarball, and fresh-file curl retry recovers on attempt 2 (Unix shims).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::remove_file(&cached_path).unwrap();
            std::os::unix::fs::symlink(&good_tar, &cached_path).unwrap();
            let link_err = archive::resolve_and_extract(
                &resolver,
                &pin_file,
                &home_dir,
                None,
                &out_tampered,
                true,
                None,
            )
            .expect_err("symlinked cached archive must be rejected");
            assert!(link_err.contains("symlink"), "unexpected: {link_err}");

            let home_dl = base.join("home_dl");
            let kept_dl = base.join("kept_dl");
            let out_dl = base.join("out_dl");
            let curl_count = base.join("curl_count");
            let shims_dl = base.join("shims_dl");
            fs::create_dir_all(&shims_dl).unwrap();
            let curl_retry_shim = shims_dl.join("curl");
            fs::write(
                &curl_retry_shim,
                format!(
                    "#!/bin/sh\n\
                     hdr=\"\"; prev=\"\"\n\
                     for arg in \"$@\"; do\n\
                       if [ \"$prev\" = \"-D\" ]; then hdr=\"$arg\"; prev=\"\"; else prev=\"$arg\"; fi\n\
                     done\n\
                     n=$(( $(cat \"{cnt}\" 2>/dev/null || echo 0) + 1 )); echo \"$n\" > \"{cnt}\"\n\
                     if [ \"$n\" -eq 1 ]; then\n\
                       [ -n \"$hdr\" ] && printf 'HTTP/1.1 429 Too Many Requests\\r\\n\\r\\n' > \"$hdr\"\n\
                       printf \"partial-truncated\"; echo \"HTTP 429\" >&2; exit 22\n\
                     fi\n\
                     [ -n \"$hdr\" ] && printf 'HTTP/1.1 200 OK\\r\\n\\r\\n' > \"$hdr\"\n\
                     cat \"{tar}\"\n",
                    cnt = curl_count.display(),
                    tar = good_tar.display(),
                ),
            )
            .unwrap();
            fs::set_permissions(&curl_retry_shim, fs::Permissions::from_mode(0o755)).unwrap();
            let retry_path = format!(
                "{}:{}",
                shims_dl.display(),
                std::env::var("PATH").unwrap_or_default()
            );
            let dl = archive::resolve_and_extract(
                &resolver,
                &pin_file,
                &home_dl,
                Some(&kept_dl),
                &out_dl,
                false,
                Some(std::ffi::OsStr::new(&retry_path)),
            )
            .expect("fresh-file curl retry must recover on attempt 2");
            assert_eq!(fs::read_to_string(&curl_count).unwrap().trim(), "2");
            assert_eq!(
                fs::read(kept_dl.join("highs").join(format!("highs-{commit}.tar.gz"))).unwrap(),
                good_bytes
            );
            assert_eq!(
                fs::read_to_string(dl.src_dir.join("src/interfaces/highs_c_api.cpp")).unwrap(),
                "// authentic HiGHS source\n"
            );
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
        let home_dir = base.join("home");
        let cache_root = home_dir.join("highs");
        let shared_out = base.join("shared_out");
        let stage_p1 = base.join("stage_p1");
        let stage_p2 = base.join("stage_p2");
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        let resolver = manifest_dir.join("highs_archive.py");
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
            fs::create_dir_all(&cache_root).unwrap();
            fs::copy(tar_src, cache_root.join(format!("highs-{commit}.tar.gz"))).unwrap();
            let pin_path = base.join(format!("pin-{commit}.txt"));
            fs::write(
                &pin_path,
                format!(
                    "commit={commit}\nsha256={sha}\ntop_dir={top_dir}\n\
                     url=https://example.invalid/highs.tar.gz\nmax_bytes=67108864\n\
                     curl_retry=1\ncurl_retry_delay=0\n"
                ),
            )
            .unwrap();
            let (cmake_prefix, _) = archive::prepare_cmake_prefix(
                &shared_out,
                "host-fixture",
                commit,
                sha,
                &[],
            )
            .expect("prepare_cmake_prefix");
            let src_dir = archive::resolve_and_extract(
                &resolver,
                &pin_path,
                &home_dir,
                None,
                &shared_out,
                true,
                None,
            )
            .expect("resolve_and_extract")
            .src_dir;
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

        let commit_p1 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let commit_p2 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        assert_eq!(build_and_run_pin(commit_p1, &sha_p1, &tar_p1), 101);
        // Pin 2 reuses the exact same `shared_out` with year-2000 source mtimes; per-key CMake
        // prefix + digest-namespaced source dir MUST compile and link Pin 2 (`202`), never Pin 1.
        assert_eq!(build_and_run_pin(commit_p2, &sha_p2, &tar_p2), 202);

        // Failed cleanup of a stale tree MUST return Err and leave the prior stamp untouched.
        let stamp_path = shared_out.join("rime_highs_toolchain.stamp");
        let stamp_before = fs::read_to_string(&stamp_path).unwrap();
        let failed_cleanup = archive::prepare_cmake_prefix_with_remover(
            &shared_out,
            "host-fixture",
            "cccccccccccccccccccccccccccccccccccccccc",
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

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn build_script_uses_runtime_manifest_dir_when_reused_across_checkouts() {
        use std::fs;
        use std::path::PathBuf;
        use std::process::Command;

        // Cargo sets what a build script gives its crate where it runs the crate's tests too, and a test bundle, which may
        // run in another target directory, sets it to where that holds the script (`tools/ci/test_bundle.py`).
        let build_script = PathBuf::from(std::env::var_os("RIME_HIGHS_BUILD_SCRIPT").expect("the build script's path"));
        assert!(build_script.is_file(), "RIME_HIGHS_BUILD_SCRIPT is {}", build_script.display());

        let host_out = Command::new("rustc")
            .arg("-vV")
            .output()
            .expect("rustc -vV");
        assert!(host_out.status.success());
        let host_triple = String::from_utf8_lossy(&host_out.stdout)
            .lines()
            .find_map(|l| l.strip_prefix("host: "))
            .expect("host line in rustc -vV")
            .trim()
            .to_owned();

        let pid = std::process::id();
        let base = std::env::temp_dir().join(format!("rime_highs_cross_checkout_{pid}"));
        let _ = fs::remove_dir_all(&base);
        let checkout_b = base.join("checkout_b");
        let crate_b = checkout_b.join("rust/crates/rime-highs");
        let home_b = base.join("home_b");
        let out_b = base.join("out_b");
        let stage_src = base.join("stage_src");
        let commit_b = "2222222222222222222222222222222222222222";
        let top_dir = "HiGHS-checkoutb";
        let license_b = "Checkout-B Unique Synthetic HiGHS License\n";

        fs::create_dir_all(&crate_b).unwrap();
        fs::create_dir_all(checkout_b.join("licenses")).unwrap();
        fs::create_dir_all(home_b.join("highs")).unwrap();
        fs::create_dir_all(&out_b).unwrap();

        let manifest_a = std::env::var("CARGO_MANIFEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        fs::copy(
            manifest_a.join("highs_archive.py"),
            crate_b.join("highs_archive.py"),
        )
        .unwrap();
        fs::write(checkout_b.join("licenses/highs-LICENSE"), license_b).unwrap();

        let pkg_root = stage_src.join(top_dir);
        fs::create_dir_all(pkg_root.join("interfaces")).unwrap();
        fs::write(pkg_root.join("LICENSE.txt"), license_b).unwrap();
        fs::write(pkg_root.join("stub.c"), "int rime_highs_stub_symbol(void) { return 0; }\n")
            .unwrap();
        fs::write(
            pkg_root.join("interfaces/highs_c_api.h"),
            concat!(
                "#pragma once\n",
                "#ifdef __cplusplus\nextern \"C\" {\n#endif\n",
                "typedef int HighsInt;\n",
                "enum { kHighsStatusError = -1, kHighsStatusOk = 0, kHighsStatusWarning = 1,\n",
                "       kHighsVarTypeContinuous = 0, kHighsVarTypeInteger = 1,\n",
                "       kHighsOptionTypeBool = 0, kHighsOptionTypeInt = 1,\n",
                "       kHighsOptionTypeDouble = 2, kHighsOptionTypeString = 3,\n",
                "       kHighsObjSenseMinimize = 1, kHighsMatrixFormatRowwise = 2,\n",
                "       kHighsModelStatusOptimal = 7, kHighsModelStatusInfeasible = 8,\n",
                "       kHighsMaximumStringLength = 512 };\n",
                "void* Highs_create(void);\n",
                "void Highs_destroy(void*);\n",
                "HighsInt Highs_versionMajor(void);\n",
                "HighsInt Highs_versionMinor(void);\n",
                "HighsInt Highs_versionPatch(void);\n",
                "HighsInt Highs_run(void*);\n",
                "HighsInt Highs_getModelStatus(const void*);\n",
                "HighsInt Highs_passMip(void*, const HighsInt, const HighsInt, const HighsInt,\n",
                "  const HighsInt, const HighsInt, const double, const double*, const double*,\n",
                "  const double*, const double*, const double*, const HighsInt*, const HighsInt*,\n",
                "  const double*, const HighsInt*);\n",
                "HighsInt Highs_getSolution(const void*, double*, double*, double*, double*);\n",
                "HighsInt Highs_getDoubleInfoValue(const void*, const char*, double*);\n",
                "HighsInt Highs_getOptionType(const void*, const char*, HighsInt*);\n",
                "HighsInt Highs_setBoolOptionValue(void*, const char*, const HighsInt);\n",
                "HighsInt Highs_setIntOptionValue(void*, const char*, const HighsInt);\n",
                "HighsInt Highs_setDoubleOptionValue(void*, const char*, const double);\n",
                "HighsInt Highs_setStringOptionValue(void*, const char*, const char*);\n",
                "HighsInt Highs_getBoolOptionValue(const void*, const char*, HighsInt*);\n",
                "HighsInt Highs_getIntOptionValue(const void*, const char*, HighsInt*);\n",
                "HighsInt Highs_getDoubleOptionValue(const void*, const char*, double*);\n",
                "HighsInt Highs_getStringOptionValue(const void*, const char*, char*);\n",
                "#ifdef __cplusplus\n}\n#endif\n",
            ),
        )
        .unwrap();
        fs::write(
            pkg_root.join("CMakeLists.txt"),
            concat!(
                "cmake_minimum_required(VERSION 3.15)\n",
                "project(highs_stub C)\n",
                "add_library(highs STATIC stub.c)\n",
                "add_library(highs_extras STATIC stub.c)\n",
                "install(TARGETS highs highs_extras ARCHIVE DESTINATION lib)\n",
                "install(FILES interfaces/highs_c_api.h DESTINATION include/highs/interfaces)\n",
            ),
        )
        .unwrap();

        let tar_b = home_b.join("highs").join(format!("highs-{commit_b}.tar.gz"));
        let tar_st = Command::new("tar")
            .arg("-czf")
            .arg(&tar_b)
            .arg("-C")
            .arg(&stage_src)
            .arg(top_dir)
            .status()
            .expect("tar must run");
        assert!(tar_st.success(), "tar failed: {tar_st}");
        let sha_b = archive::sha256_hex(&fs::read(&tar_b).unwrap());
        fs::write(
            crate_b.join("highs_pin.txt"),
            format!(
                "commit={commit_b}\nsha256={sha_b}\ntop_dir={top_dir}\n\
                 url=https://example.invalid/highs-b.tar.gz\nmax_bytes=67108864\n\
                 curl_retry=1\ncurl_retry_delay=0\n"
            ),
        )
        .unwrap();

        // Execute the ALREADY-COMPILED build-script-build binary (built in checkout A) against
        // checkout B's runtime CARGO_MANIFEST_DIR. Compile-time env!("CARGO_MANIFEST_DIR") would
        // read checkout A's pin/license and panic immediately under DEW_HIGHS_LOCAL_ONLY=1.
        let run = Command::new(&build_script)
            .current_dir(&crate_b)
            .env("CARGO_MANIFEST_DIR", &crate_b)
            .env("OUT_DIR", &out_b)
            .env("TARGET", &host_triple)
            .env("HOST", &host_triple)
            .env("OPT_LEVEL", "3")
            .env("DEBUG", "false")
            .env("PROFILE", "release")
            .env("NUM_JOBS", "2")
            .env("CARGO_CFG_TARGET_FEATURE", "")
            .env("DEW_RUST_HOME", &home_b)
            .env("DEW_HIGHS_LOCAL_ONLY", "1")
            .env_remove("DEW_RUST_KEPT")
            .output()
            .expect("run cached build-script-build against checkout B");
        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            run.status.success(),
            "cached build-script-build failed against checkout B (status={}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            run.status
        );
        assert!(
            stdout.contains("cargo:rustc-link-lib=static=highs"),
            "missing static link directive:\n{stdout}"
        );
        assert!(
            stdout.contains(&checkout_b.display().to_string()),
            "expected checkout B paths in cargo directives:\n{stdout}"
        );
        assert!(
            !stdout.contains(&manifest_a.display().to_string()),
            "build-script-build leaked checkout A path:\n{stdout}"
        );
        assert!(archive::digest_src_dir(&out_b, &sha_b).join("LICENSE.txt").is_file());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn highs_oracle_plans_exact_heterogeneous_schedule_remat() {
        use std::collections::{BTreeMap, BTreeSet};
        use rime_algebra::remat::{LiveSpan, RematProblem, RematUnit, evaluate_peak, plan_schedule_remat};

        // 12-layer heterogeneous hybrid step (alternating Attention / GDN / MoE + scan stack +
        // backward rematerialization intervals + unit recompute scratch) solved end to end through
        // the real in-process HiGHS MILP oracle.
        let mut spans = vec![LiveSpan {
            storage_group: 0,
            start: 0,
            end: 30,
            bytes: 1_000_000_000, // 1.0 GB fixed parameters / optimizer state
            remat_unit: None,
            forward_end: 30,
            recompute_start: 30,
            stack_group: None,
            is_stack_fill: false,
        }];
        let mut units = Vec::new();
        let mut dependencies = Vec::new();
        for layer in 0u32..12 {
            let t_start = layer + 1;
            let t_bwd = 25 - layer;
            let (sel_bytes, dot_bytes, sel_cost, dot_cost) = match layer % 3 {
                0 => (180_000_000u64, 320_000_000u64, 0.8, 4.5), // Attention
                1 => (220_000_000u64, 240_000_000u64, 1.1, 3.2), // GDN
                _ => (260_000_000u64, 410_000_000u64, 1.4, 5.8), // MoE
            };
            let u_sel = units.len() as u32;
            units.push(RematUnit {
                recompute_cost: sel_cost,
                recompute_scratch: Some((t_bwd - 1, t_bwd, 32_000_000)),
                required_when_dropped: Vec::new(),
            });
            let u_dot = units.len() as u32;
            units.push(RematUnit {
                recompute_cost: dot_cost,
                recompute_scratch: if layer == 11 {
                    None
                } else {
                    Some((t_bwd - 1, t_bwd, 48_000_000))
                },
                required_when_dropped: Vec::new(),
            });
            dependencies.push((u_dot, u_sel));
            spans.push(LiveSpan {
                storage_group: 100 + u_sel,
                start: t_start,
                end: t_bwd,
                bytes: sel_bytes,
                remat_unit: Some(u_sel),
                forward_end: t_start + 1,
                recompute_start: t_bwd - 1,
                stack_group: None,
                is_stack_fill: false,
            });
            spans.push(LiveSpan {
                storage_group: 100 + u_dot,
                start: t_start,
                end: t_bwd,
                bytes: dot_bytes,
                remat_unit: Some(u_dot),
                forward_end: t_start + 1,
                recompute_start: if layer == 11 { t_bwd } else { t_bwd - 1 },
                stack_group: if layer == 11 { Some(7) } else { None },
                is_stack_fill: false,
            });
        }
        // Scan stack fill tied to layer 11's dot residual.
        spans.push(LiveSpan {
            storage_group: 999,
            start: 0,
            end: 25,
            bytes: 350_000_000,
            remat_unit: None,
            forward_end: 25,
            recompute_start: 25,
            stack_group: Some(7),
            is_stack_fill: true,
        });

        let problem = RematProblem {
            spans,
            units,
            dependencies,
            memory_budget_bytes: 3_600_000_000, // 3.6 GB budget vs ~7.9 GB keep-all peak
        };
        let plan = rime_algebra::remat::plan_schedule_remat_with_budget(
            &problem,
            HighsOracle::global(),
            &[],
            Some(8_192),
        )
        .unwrap();
        assert!(plan.baseline_peak_bytes > 7_000_000_000);
        assert!(plan.peak_bytes <= problem.memory_budget_bytes);

        // Independent step-by-step brute-force replay (does NOT share `evaluate_peak`'s sweep!).
        let stack7_unbuilt = plan.drop_units[23];
        let mut unbuilt = BTreeSet::new();
        if stack7_unbuilt {
            unbuilt.insert(7u32);
        }
        let mut replay_peak: u64 = 0;
        for t in 0u32..30 {
            let mut per_group: BTreeMap<u32, u64> = BTreeMap::new();
            for s in &problem.spans {
                if s.stack_group.is_some_and(|st| unbuilt.contains(&st)) {
                    continue;
                }
                let active = match s.remat_unit {
                    Some(u) if plan.drop_units[u as usize] => {
                        (t >= s.start && t < s.forward_end) || (t >= s.recompute_start && t < s.end)
                    }
                    _ => t >= s.start && t < s.end,
                };
                if active {
                    let e = per_group.entry(s.storage_group).or_insert(0);
                    *e = (*e).max(s.bytes);
                }
            }
            let mut live: u64 = per_group.values().copied().sum();
            for (u, unit) in problem.units.iter().enumerate() {
                if plan.drop_units[u]
                    && let Some((ss, se, sb)) = unit.recompute_scratch
                    && t >= ss
                    && t < se
                {
                    live += sb;
                }
            }
            replay_peak = replay_peak.max(live);
        }
        assert_eq!(replay_peak, plan.peak_bytes);
        let check = evaluate_peak(&problem, &plan.drop_units).unwrap();
        assert_eq!(check.peak_bytes, plan.peak_bytes);
        assert_eq!(check.recompute_cost, plan.recompute_cost);
        // Should keep some expensive units rather than dropping everything (beating coarse full remat).
        assert!(plan.drop_units.iter().any(|&d| !d));
        assert!(plan.drop_units.iter().any(|&d| d));

        // Verify exact HiGHS optimality certification on a staggered 2-unit problem through
        // solve_lp + B&B (keep-all peak 270 at t=2..4; dropping unit 0 yields 190 <= 200).
        let small = RematProblem {
            spans: vec![
                LiveSpan {
                    storage_group: 0, start: 0, end: 7, bytes: 100,
                    remat_unit: None, forward_end: 7, recompute_start: 7,
                    stack_group: None, is_stack_fill: false,
                },
                LiveSpan {
                    storage_group: 1, start: 1, end: 6, bytes: 80,
                    remat_unit: Some(0), forward_end: 2, recompute_start: 5,
                    stack_group: None, is_stack_fill: false,
                },
                LiveSpan {
                    storage_group: 2, start: 2, end: 5, bytes: 90,
                    remat_unit: Some(1), forward_end: 3, recompute_start: 4,
                    stack_group: None, is_stack_fill: false,
                },
            ],
            units: vec![
                RematUnit { recompute_cost: 1.5, recompute_scratch: None, required_when_dropped: Vec::new() },
                RematUnit { recompute_cost: 4.0, recompute_scratch: None, required_when_dropped: Vec::new() },
            ],
            dependencies: vec![],
            memory_budget_bytes: 200,
        };
        let small_plan = plan_schedule_remat(&small, HighsOracle::global(), &[]).unwrap();
        assert_eq!(small_plan.drop_units, vec![true, false]);
        assert_eq!(small_plan.peak_bytes, 190);
        assert!(small_plan.certified_optimal);
    }
}
