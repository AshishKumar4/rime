//! Narrow, panic-free `extern "C"` ABI exported by `librime_xla.so`.
//!
//! Matches `include/rime_xla.h` verbatim. Every symbol routes through the Verus-verified
//! [`crate::c_api_abi`] boundary, which catches panics before unwinding across FFI, zeroes
//! out-parameters on entry, rejects null or aliased output buffers, validates raw request slices,
//! and transfers buffer ownership explicitly through [`rime_xla_free_buf`].

pub use crate::c_api_abi::{RimeXlaBuf, RimeXlaStatus};
use crate::c_api_abi::{DispatchOutcome, RimeXlaErrorStatus, dispatch_c_api, free_buf_core};
use crate::compile::compile_kernel;
use crate::cubin_cache::{self, CubinCacheError};
use crate::fusion_wire::{GraphRewriteRequest, rewrite_computation};
use crate::plan::{PlanOutcome, plan_region};
use crate::wire::{CompileKernelRequest, RegionPlanRequest};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Maximum slice length permitted by Rust's `std::slice::from_raw_parts` contract.
const MAX_FFI_SLICE_BYTES: usize = isize::MAX as usize;

#[unsafe(no_mangle)]
pub extern "C" fn rime_xla_abi_version() -> u32 {
    RIME_XLA_ABI_VERSION
}

/// Plans lowering of one `stablehlo.composite` region.
///
/// # Safety
/// - `out_plan` must be non-null and point to a valid writable [`RimeXlaBuf`].
/// - `out_err`, if non-null, must point to a valid writable [`RimeXlaBuf`] whose byte range does
///   not overlap `out_plan`.
/// - If `req_len > 0`, `[req_ptr, req_ptr + req_len)` must be valid for reads for the duration of
///   the call and disjoint from `out_plan` and `out_err`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_plan_region(
    req_ptr: *const u8,
    req_len: usize,
    out_plan: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    // SAFETY: Caller meets the C ABI safety contract documented above.
    unsafe { dispatch_plan(DispatchOutcome::Declined, req_ptr, req_len, out_plan, out_err) }
}

/// [`rime_xla_plan_region`], but a region Rime launches and leaves to XLA's own kernel returns
/// [`RimeXlaStatus::Reference`], apart from one it cannot launch ([`PlanOutcome::Reference`]).
///
/// # Safety
/// Same buffer-validity and non-aliasing contract as [`rime_xla_plan_region`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_plan_region_or_reference(
    req_ptr: *const u8,
    req_len: usize,
    out_plan: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    // SAFETY: Caller meets the C ABI safety contract documented above.
    unsafe { dispatch_plan(DispatchOutcome::Reference, req_ptr, req_len, out_plan, out_err) }
}

/// Plans one encoded [`RegionPlanRequest`], a region left to XLA's own kernel answered as `reference` says.
///
/// # Safety
/// Same buffer-validity and non-aliasing contract as [`rime_xla_plan_region`].
unsafe fn dispatch_plan(
    reference: fn(String) -> DispatchOutcome,
    req_ptr: *const u8,
    req_len: usize,
    out_plan: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    // SAFETY: The caller meets this function's contract, `dispatch_c_api`'s own.
    unsafe {
        dispatch_c_api(
            req_ptr,
            req_len,
            MAX_FFI_SLICE_BYTES,
            out_plan,
            out_err,
            "out_plan is null",
            "internal panic inside rime_xla_plan_region",
            |req_bytes| {
                let req = match RegionPlanRequest::decode(req_bytes) {
                    Ok(r) => r,
                    Err(err) => {
                        return DispatchOutcome::Error(
                            RimeXlaErrorStatus::InvalidInput,
                            err.to_string(),
                        );
                    }
                };
                match plan_region(&req) {
                    Ok(PlanOutcome::Accepted(resp)) => match resp.encode() {
                        Ok(encoded) => DispatchOutcome::Ok(encoded),
                        Err(err) => DispatchOutcome::Error(
                            RimeXlaErrorStatus::CompileFailed,
                            err.to_string(),
                        ),
                    },
                    Ok(PlanOutcome::Declined(reason)) => DispatchOutcome::Declined(reason),
                    Ok(PlanOutcome::Reference(reason)) => reference(reason),
                    Err(err) => DispatchOutcome::Error(status_for_error(&err), err.to_string()),
                }
            },
        )
    }
}

/// Compiles a planned `"__rime$kernel"` custom call after `LayoutAssignment`.
///
/// # Safety
/// - `out_kernel` must be non-null and point to a valid writable [`RimeXlaBuf`].
/// - `out_err`, if non-null, must point to a valid writable [`RimeXlaBuf`] whose byte range does
///   not overlap `out_kernel`.
/// - If `req_len > 0`, `[req_ptr, req_ptr + req_len)` must be valid for reads for the duration of
///   the call and disjoint from `out_kernel` and `out_err`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_compile_kernel(
    req_ptr: *const u8,
    req_len: usize,
    out_kernel: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    // SAFETY: Caller meets the C ABI safety contract documented above.
    unsafe {
        dispatch_c_api(
            req_ptr,
            req_len,
            MAX_FFI_SLICE_BYTES,
            out_kernel,
            out_err,
            "out_kernel is null",
            "internal panic inside rime_xla_compile_kernel",
            |req_bytes| {
                let req = match CompileKernelRequest::decode(req_bytes) {
                    Ok(r) => r,
                    Err(err) => {
                        return DispatchOutcome::Error(
                            RimeXlaErrorStatus::InvalidInput,
                            err.to_string(),
                        );
                    }
                };
                match compile_kernel(&req) {
                    Ok(resp) => match resp.encode() {
                        Ok(encoded) => DispatchOutcome::Ok(encoded),
                        Err(err) => DispatchOutcome::Error(
                            RimeXlaErrorStatus::CompileFailed,
                            err.to_string(),
                        ),
                    },
                    Err(err) => DispatchOutcome::Error(status_for_error(&err), err.to_string()),
                }
            },
        )
    }
}

fn cubin_cache_err_outcome(err: CubinCacheError) -> DispatchOutcome {
    match err {
        CubinCacheError::InvalidInput(msg) => {
            DispatchOutcome::Error(RimeXlaErrorStatus::InvalidInput, msg)
        }
        CubinCacheError::Corrupt(_) | CubinCacheError::Io(_) => {
            DispatchOutcome::Error(RimeXlaErrorStatus::CompileFailed, err.to_string())
        }
    }
}

/// Looks up a compiled CUBIN in Rime's persistent on-disk cache by opaque key bytes.
///
/// Returns `RIME_XLA_STATUS_OK` with CUBIN bytes in `out_cubin` on a verified hit,
/// `RIME_XLA_STATUS_DECLINED` on a clean miss or disabled cache, or an error status on malformed
/// input / corrupt entry / I/O refusal.
///
/// # Safety
/// Same buffer-validity and non-aliasing contract as [`rime_xla_plan_region`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_cubin_cache_get(
    req_ptr: *const u8,
    req_len: usize,
    out_cubin: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    // SAFETY: Caller meets the C ABI safety contract documented above.
    unsafe {
        dispatch_c_api(
            req_ptr,
            req_len,
            MAX_FFI_SLICE_BYTES,
            out_cubin,
            out_err,
            "out_cubin is null",
            "internal panic inside rime_xla_cubin_cache_get",
            |key_bytes| match cubin_cache::get(key_bytes) {
                Ok(Some(cubin)) => DispatchOutcome::Ok(cubin),
                Ok(None) => DispatchOutcome::Declined(String::new()),
                Err(err) => cubin_cache_err_outcome(err),
            },
        )
    }
}

/// Persists a compiled CUBIN into Rime's on-disk cache. Request bytes are framed as
/// `[u32_le key_len][key][cubin]`.
///
/// Returns `RIME_XLA_STATUS_OK` on durable store, `RIME_XLA_STATUS_DECLINED` if the cache is
/// disabled, or an error status on malformed input or I/O refusal.
///
/// # Safety
/// Same buffer-validity and non-aliasing contract as [`rime_xla_plan_region`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_cubin_cache_put(
    req_ptr: *const u8,
    req_len: usize,
    out_unused: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    // SAFETY: Caller meets the C ABI safety contract documented above.
    unsafe {
        dispatch_c_api(
            req_ptr,
            req_len,
            MAX_FFI_SLICE_BYTES,
            out_unused,
            out_err,
            "out_unused is null",
            "internal panic inside rime_xla_cubin_cache_put",
            |req_bytes| match cubin_cache::put_request(req_bytes) {
                Ok(true) => DispatchOutcome::Ok(Vec::new()),
                Ok(false) => DispatchOutcome::Declined(String::new()),
                Err(err) => cubin_cache_err_outcome(err),
            },
        )
    }
}

/// Runs Stage 5 in-process HLO recognition and product/row hook fusion over one computation.
///
/// # Safety
/// Same buffer-validity and non-aliasing contract as [`rime_xla_plan_region`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_rewrite_computation(
    req_ptr: *const u8,
    req_len: usize,
    out_rewrites: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    // SAFETY: Caller meets the C ABI safety contract documented above.
    unsafe {
        dispatch_c_api(
            req_ptr,
            req_len,
            MAX_FFI_SLICE_BYTES,
            out_rewrites,
            out_err,
            "out_rewrites is null",
            "internal panic inside rime_xla_rewrite_computation",
            |req_bytes| {
                let req = match GraphRewriteRequest::decode(req_bytes) {
                    Ok(r) => r,
                    Err(err) => {
                        return DispatchOutcome::Error(
                            RimeXlaErrorStatus::InvalidInput,
                            err.to_string(),
                        );
                    }
                };
                match rewrite_computation(&req) {
                    Ok(resp) => match resp.encode() {
                        Ok(encoded) => DispatchOutcome::Ok(encoded),
                        Err(err) => DispatchOutcome::Error(
                            RimeXlaErrorStatus::CompileFailed,
                            err.to_string(),
                        ),
                    },
                    Err(err) => DispatchOutcome::Error(status_for_error(&err), err.to_string()),
                }
            },
        )
    }
}

/// Releases an owned buffer returned by [`rime_xla_plan_region`], [`rime_xla_plan_region_or_reference`],
/// [`rime_xla_compile_kernel`], [`rime_xla_cubin_cache_get`], [`rime_xla_cubin_cache_put`], or
/// [`rime_xla_rewrite_computation`].
///
/// # Safety
/// `buf` must either be empty (`ptr == null` or `cap == 0`) or be the exact untouched
/// [`RimeXlaBuf`] previously returned by `librime_xla.so` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_free_buf(buf: RimeXlaBuf) {
    // SAFETY: Caller meets the buffer ownership contract documented above.
    unsafe { free_buf_core(buf) };
}

fn status_for_error(err: &XlaError) -> RimeXlaErrorStatus {
    match err {
        XlaError::Wire(_) | XlaError::InvalidContract { .. } | XlaError::UnsupportedLayout(_) => {
            RimeXlaErrorStatus::InvalidInput
        }
        XlaError::Ptx(_) | XlaError::Verification(_) | XlaError::UnsupportedLoops(_) => RimeXlaErrorStatus::CompileFailed,
    }
}

#[cfg(test)]
mod tests {
    use std::ptr;
    use std::slice;

    use super::*;
    use crate::stage4_gemm::COMPOSITE_STAGE4_GEMM;
    use crate::stage4_rows::COMPOSITE_SWIGLU;
    use crate::wire::{
        ArchSuffix, AttrValue, CompileKernelResponse, CompiledKernelPayload, DeviceTarget, Dtype,
        RegionPlanResponse, TensorDesc,
    };
    use crate::RIME_XLA_CUSTOM_CALL_TARGET;

    fn b300_target() -> DeviceTarget {
        DeviceTarget {
            sm_count: 160,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
            ..DeviceTarget::B300
        }
    }

    fn take_buf_bytes(buf: RimeXlaBuf) -> Vec<u8> {
        let out = if buf.ptr.is_null() || buf.len == 0 {
            Vec::new()
        } else {
            // SAFETY: `buf` is a live buffer returned by our C ABI.
            unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec()
        };
        // SAFETY: Releasing the exact buffer returned by our C ABI.
        unsafe { rime_xla_free_buf(buf) };
        out
    }

    fn tensor(dtype: Dtype, dims: &[u64], laid: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if laid { (0..dims.len() as u32).rev().collect() } else { Vec::new() },
        }
    }

    fn call_plan(req: &RegionPlanRequest) -> RegionPlanResponse {
        let req_bytes = req.encode().unwrap();
        let mut out_plan = RimeXlaBuf::empty();
        let mut out_err = RimeXlaBuf::empty();
        // SAFETY: Valid input slice and writable output buffers.
        let status = unsafe {
            rime_xla_plan_region(req_bytes.as_ptr(), req_bytes.len(), &mut out_plan, &mut out_err)
        };
        assert_eq!(status, RimeXlaStatus::Ok as i32);
        assert!(take_buf_bytes(out_err).is_empty());
        RegionPlanResponse::decode(&take_buf_bytes(out_plan)).unwrap()
    }

    /// `plan`'s status for one plain bf16 product on `target`, which it launches nothing for and says why.
    fn plain_product_status(
        plan: unsafe extern "C" fn(*const u8, usize, *mut RimeXlaBuf, *mut RimeXlaBuf) -> i32,
        target: DeviceTarget,
    ) -> i32 {
        let request = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target,
            operands: vec![tensor(Dtype::Bf16, &[128, 128], false); 2],
            results: vec![tensor(Dtype::Bf16, &[128, 128], false)],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        }
        .encode()
        .unwrap();
        let (mut out_plan, mut out_err) = (RimeXlaBuf::empty(), RimeXlaBuf::empty());
        // SAFETY: Valid input slice and writable output buffers.
        let status = unsafe { plan(request.as_ptr(), request.len(), &mut out_plan, &mut out_err) };
        assert!(take_buf_bytes(out_plan).is_empty() && !take_buf_bytes(out_err).is_empty());
        status
    }

    /// What the entry points write and give away where a region is left to XLA, with no plan made: Miri takes minutes to
    /// interpret one, which is safe code.
    #[test]
    fn a_region_left_to_xla_says_why_in_a_buffer_of_its_own() {
        let (mut out_plan, mut out_err) = (RimeXlaBuf::empty(), RimeXlaBuf::empty());
        // SAFETY: Valid input slice and writable output buffers.
        let status = unsafe {
            dispatch_c_api([7].as_ptr(), 1, MAX_FFI_SLICE_BYTES, &mut out_plan, &mut out_err, "", "", |request| {
                DispatchOutcome::Reference(format!("left to XLA: {request:?}"))
            })
        };
        assert_eq!(status, RimeXlaStatus::Reference as i32);
        assert!(take_buf_bytes(out_plan).is_empty());
        assert_eq!(take_buf_bytes(out_err), b"left to XLA: [7]");
    }

    #[test]
    #[cfg_attr(miri, ignore = "six plans of safe code, 16 minutes; the test above has its unsafe half")]
    fn a_product_left_to_xla_has_a_status_apart_from_one_rime_cannot_launch() {
        let old_driver = DeviceTarget { driver_ptx_major: 8, driver_ptx_minor: 5, ..b300_target() };
        let no_tile_fits = DeviceTarget { smem_per_block_optin: 1024, ..b300_target() };
        for (target, status) in [
            (b300_target(), RimeXlaStatus::Reference),
            (old_driver, RimeXlaStatus::Declined),
            (no_tile_fits, RimeXlaStatus::Declined),
        ] {
            assert_eq!(plain_product_status(rime_xla_plan_region_or_reference, target), status as i32);
            // The entry without the status declines both.
            assert_eq!(plain_product_status(rime_xla_plan_region, target), RimeXlaStatus::Declined as i32);
        }
    }

    fn call_compile(req: &CompileKernelRequest) -> CompileKernelResponse {
        let creq_bytes = req.encode().unwrap();
        let mut out_kernel = RimeXlaBuf::empty();
        let mut cerr = RimeXlaBuf::empty();
        // SAFETY: Valid input slice and writable output buffers.
        let cstatus = unsafe {
            rime_xla_compile_kernel(creq_bytes.as_ptr(), creq_bytes.len(), &mut out_kernel, &mut cerr)
        };
        assert_eq!(cstatus, RimeXlaStatus::Ok as i32);
        assert!(take_buf_bytes(cerr).is_empty());
        CompileKernelResponse::decode(&take_buf_bytes(out_kernel)).unwrap()
    }

    /// `rime.swiglu` over a B300, as `c_api_end_to_end_plan_layout_folding_and_compile_roundtrip` plans it.
    fn swiglu_plan_request() -> RegionPlanRequest {
        RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![tensor(Dtype::Bf16, &[64, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[64, 128], false)],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
                ("threads_per_block".into(), AttrValue::I64(128)),
            ],
            has_inplace_accumulator: false,
        }
    }

    /// The kernel `plan` asks for, its operands laid out.
    fn swiglu_compile_request(plan: &RegionPlanResponse) -> CompileKernelRequest {
        CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: b300_target(),
            operands: vec![tensor(Dtype::Bf16, &[64, 256], true)],
            results: vec![tensor(Dtype::Bf16, &[64, 128], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        }
    }

    #[test]
    fn c_api_end_to_end_plan_layout_folding_and_compile_roundtrip() {
        assert_eq!(rime_xla_abi_version(), RIME_XLA_ABI_VERSION);

        // Plan & compile `rime.swiglu` over C ABI (exercises all unsafe FFI framing and buffer allocation and
        // freeing under Miri), and plan it again for a caller that takes no error buffer.
        let plan_req = swiglu_plan_request();
        let plan_resp = call_plan(&plan_req);
        assert_eq!(plan_resp.custom_call_target, RIME_XLA_CUSTOM_CALL_TARGET);
        assert_eq!(plan_resp.operand_layouts, vec![vec![1, 0]]);
        assert_eq!(plan_resp.result_layouts, vec![vec![1, 0]]);
        assert!(plan_resp.output_aliases.is_empty());

        let req_bytes = plan_req.encode().unwrap();
        let mut out_plan = RimeXlaBuf::empty();
        // SAFETY: Valid input slice and writable output buffer; no error buffer.
        let status = unsafe {
            rime_xla_plan_region(req_bytes.as_ptr(), req_bytes.len(), &mut out_plan, ptr::null_mut())
        };
        assert_eq!(status, RimeXlaStatus::Ok as i32);
        assert_eq!(RegionPlanResponse::decode(&take_buf_bytes(out_plan)).unwrap(), plan_resp);

        let kresp = call_compile(&swiglu_compile_request(&plan_resp));
        assert_eq!(kresp.launches.len(), 1);
        let launch = &kresp.launches[0];
        assert!(launch.entry_symbol.starts_with("rime_rows_swiglu_"));
        assert_eq!(launch.metrics, None);
        let CompiledKernelPayload::Ptx(ptx) = &launch.payload else {
            panic!("expected PTX payload when ptxas_path is None");
        };
        assert!(ptx.contains(".entry "));
    }

    // Recompiling an algebraically identical call yields identical entry_symbol & digest (proving
    // GpuExecutableProto::thunk_payloads deduplicates identical sites to 1 copy): safe code, whose second
    // compile through Miri's interpreter added two minutes and no unsafe path.
    #[cfg(not(miri))]
    #[test]
    fn c_api_recompiling_an_identical_call_keeps_its_symbol_and_digest() {
        let compile_req = swiglu_compile_request(&call_plan(&swiglu_plan_request()));
        let (first, again) = (call_compile(&compile_req), call_compile(&compile_req));
        assert_eq!(again.kernel_digest, first.kernel_digest);
        assert_eq!(again.launches.len(), 1);
        assert_eq!(again.launches[0].entry_symbol, first.launches[0].entry_symbol);
    }

    #[cfg(not(miri))]
    #[test]
    fn c_api_stage4_gemm_inplace_accumulate_roundtrip() {
        use crate::wire::{KernelArgBinding, OutputAlias};

        // In-place Stage 4 BF16 GEMM (`C = C_in + A @ B`) over C ABI.
        let plan_resp = call_plan(&RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![tensor(Dtype::Bf16, &[128, 128], false); 3],
            results: vec![tensor(Dtype::Bf16, &[128, 128], false)],
            attrs: vec![
                ("accumulate".into(), AttrValue::Bool(true)),
                ("b_layout".into(), AttrValue::Str("kn".into())),
            ],
            has_inplace_accumulator: true,
        });
        assert_eq!(
            plan_resp.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }]
        );

        let kresp = call_compile(&CompileKernelRequest {
            backend_config: plan_resp.backend_config.clone(),
            target: b300_target(),
            operands: vec![tensor(Dtype::Bf16, &[128, 128], true); 3],
            results: vec![tensor(Dtype::Bf16, &[128, 128], true)],
            output_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }],
            ptxas_path: None,
            scratch_dir: None,
        });
        assert_eq!(kresp.launches.len(), 1);
        let launch = &kresp.launches[0];
        assert!(launch.entry_symbol.starts_with("rime_gemm_bf16_"));
        assert_eq!(launch.block_dims, [256, 1, 1]);
        assert_eq!(
            launch.arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Operand(1),
                KernelArgBinding::Operand(2),
                KernelArgBinding::Result(0),
                KernelArgBinding::ScalarU32(128),
                KernelArgBinding::ScalarU32(128),
                KernelArgBinding::ScalarU32(128),
            ]
        );
        let CompiledKernelPayload::Ptx(ptx) = &launch.payload else {
            panic!("expected PTX payload when ptxas_path is None");
        };
        assert!(ptx.contains("tcgen05.mma"));
    }

    #[test]
    fn c_api_declines_unsupported_targets_and_rejects_null_or_corrupt_inputs() {
        // Declined: unknown composite family -> XLA inlines composite decomposition.
        let declined_req = RegionPlanRequest {
            composite_name: "rime.unknown_op".into(),
            composite_version: 1,
            target: b300_target(),
            operands: Vec::new(),
            results: Vec::new(),
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        }
        .encode()
        .unwrap();
        let mut out_plan = RimeXlaBuf::empty();
        let mut out_err = RimeXlaBuf::empty();
        // SAFETY: Valid input and output buffers.
        let st = unsafe {
            rime_xla_plan_region(
                declined_req.as_ptr(),
                declined_req.len(),
                &mut out_plan,
                &mut out_err,
            )
        };
        assert_eq!(st, RimeXlaStatus::Declined as i32);
        assert!(take_buf_bytes(out_plan).is_empty());
        assert!(!take_buf_bytes(out_err).is_empty());

        // Declined: sm_75 (pre-Ampere, no Stage 4 BF16 GEMM).
        let mut turing = b300_target();
        turing.sm_major = 7;
        turing.sm_minor = 5;
        turing.arch_suffix = ArchSuffix::Base;
        let turing_req = RegionPlanRequest {
            composite_name: COMPOSITE_STAGE4_GEMM.into(),
            composite_version: 1,
            target: turing,
            operands: vec![
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![16, 16],
                    minor_to_major: Vec::new(),
                },
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![16, 16],
                    minor_to_major: Vec::new(),
                },
            ],
            results: vec![TensorDesc {
                dtype: Dtype::Bf16,
                dims: vec![16, 16],
                minor_to_major: Vec::new(),
            }],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        }
        .encode()
        .unwrap();
        // SAFETY: Valid input and output buffers.
        let st_turing = unsafe {
            rime_xla_plan_region(
                turing_req.as_ptr(),
                turing_req.len(),
                &mut out_plan,
                &mut out_err,
            )
        };
        assert_eq!(st_turing, RimeXlaStatus::Declined as i32);
        assert!(take_buf_bytes(out_plan).is_empty());
        assert!(!take_buf_bytes(out_err).is_empty());

        // Null pointer rejection & empty free safety (Miri-checked).
        // SAFETY: Deliberately testing null-pointer validation.
        let st_null = unsafe { rime_xla_plan_region(ptr::null(), 8, &mut out_plan, &mut out_err) };
        assert_eq!(st_null, RimeXlaStatus::InvalidInput as i32);
        assert!(!take_buf_bytes(out_err).is_empty());
        // SAFETY: Deliberately testing null out_plan validation.
        let st_null_out = unsafe { rime_xla_plan_region(ptr::null(), 0, ptr::null_mut(), &mut out_err) };
        assert_eq!(st_null_out, RimeXlaStatus::InvalidInput as i32);
        assert!(!take_buf_bytes(out_err).is_empty());
        // SAFETY: Freeing empty buffer is a safe no-op.
        unsafe { rime_xla_free_buf(RimeXlaBuf::empty()) };

        // Corrupt wire header claiming huge count must fail cleanly without OOM.
        let mut corrupt = Vec::new();
        corrupt.extend_from_slice(b"RXPL");
        corrupt.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        corrupt.extend_from_slice(&u32::MAX.to_le_bytes()); // huge composite_name len
        // SAFETY: Valid input and output buffers.
        let st_corrupt = unsafe {
            rime_xla_plan_region(corrupt.as_ptr(), corrupt.len(), &mut out_plan, &mut out_err)
        };
        assert_eq!(st_corrupt, RimeXlaStatus::InvalidInput as i32);
        assert!(take_buf_bytes(out_plan).is_empty());
        assert!(!take_buf_bytes(out_err).is_empty());

        // Aliased out-parameters (`out_res == out_err`) must be rejected with the single buffer
        // zeroed so freeing either handle is a safe no-op (Miri-checked).
        let mut aliased = RimeXlaBuf::empty();
        // SAFETY: Deliberately testing aliased out-parameter rejection.
        let st_alias_plan = unsafe {
            rime_xla_plan_region(
                declined_req.as_ptr(),
                declined_req.len(),
                &mut aliased,
                &mut aliased,
            )
        };
        assert_eq!(st_alias_plan, RimeXlaStatus::InvalidInput as i32);
        assert_eq!(aliased, RimeXlaBuf::empty());
        // SAFETY: Deliberately testing aliased out-parameter rejection on compile path.
        let st_alias_compile = unsafe {
            rime_xla_compile_kernel(
                corrupt.as_ptr(),
                corrupt.len(),
                &mut aliased,
                &mut aliased,
            )
        };
        assert_eq!(st_alias_compile, RimeXlaStatus::InvalidInput as i32);
        assert_eq!(aliased, RimeXlaBuf::empty());

        // Zero-length input with non-null dangling pointer must never dereference `req_ptr`,
        // and null `out_kernel` / `out_err` paths must remain Miri-clean.
        let dangling = ptr::NonNull::<u8>::dangling().as_ptr();
        // SAFETY: `req_len == 0` must not read `dangling`.
        let st_zero = unsafe { rime_xla_compile_kernel(dangling, 0, &mut out_plan, &mut out_err) };
        assert_eq!(st_zero, RimeXlaStatus::InvalidInput as i32);
        assert!(take_buf_bytes(out_plan).is_empty());
        assert!(!take_buf_bytes(out_err).is_empty());
        // SAFETY: Deliberately testing null `out_kernel` with null `out_err`.
        let st_null_k =
            unsafe { rime_xla_compile_kernel(ptr::null(), 0, ptr::null_mut(), ptr::null_mut()) };
        assert_eq!(st_null_k, RimeXlaStatus::InvalidInput as i32);

        // Handler panic must be caught at the C ABI seam, leaving `out_res` empty and writing
        // the diagnostic to `out_err` (Miri-checked).
        let mut panic_res = RimeXlaBuf::empty();
        let mut panic_err = RimeXlaBuf::empty();
        let st_panic = unsafe {
            dispatch_c_api(
                ptr::null(),
                0,
                MAX_FFI_SLICE_BYTES,
                &mut panic_res,
                &mut panic_err,
                "out_res is null",
                "caught test panic",
                |_| panic!("simulated panic across FFI"),
            )
        };
        assert_eq!(st_panic, RimeXlaStatus::InternalPanic as i32);
        assert!(take_buf_bytes(panic_res).is_empty());
        assert_eq!(take_buf_bytes(panic_err), b"caught test panic");

        // Even a finite chain of panic payloads whose Drop panics (exceeding any small fixed cap)
        // must drain cleanly without leaking or unwinding across FFI (Miri-checked).
        struct DropChain(u8);
        impl Drop for DropChain {
            fn drop(&mut self) {
                if self.0 > 0 {
                    std::panic::panic_any(DropChain(self.0 - 1));
                }
            }
        }
        let mut bomb_res = RimeXlaBuf::empty();
        let mut bomb_err = RimeXlaBuf::empty();
        let st_bomb = unsafe {
            dispatch_c_api(
                ptr::null(),
                0,
                MAX_FFI_SLICE_BYTES,
                &mut bomb_res,
                &mut bomb_err,
                "out_res is null",
                "caught chained drop panic",
                |_| std::panic::panic_any(DropChain(10)),
            )
        };
        assert_eq!(st_bomb, RimeXlaStatus::InternalPanic as i32);
        assert!(take_buf_bytes(bomb_res).is_empty());
        assert_eq!(take_buf_bytes(bomb_err), b"caught chained drop panic");

        // C ABI boundary checks for cubin cache hooks (Miri-checked without touching host FS/env).
        let mut cache_out = RimeXlaBuf::empty();
        let mut cache_err = RimeXlaBuf::empty();
        let st_get_empty =
            unsafe { rime_xla_cubin_cache_get(dangling, 0, &mut cache_out, &mut cache_err) };
        assert_eq!(st_get_empty, RimeXlaStatus::InvalidInput as i32);
        assert!(take_buf_bytes(cache_out).is_empty());
        assert!(!take_buf_bytes(cache_err).is_empty());

        let st_put_trunc =
            unsafe { rime_xla_cubin_cache_put([1u8, 2].as_ptr(), 2, &mut cache_out, &mut cache_err) };
        assert_eq!(st_put_trunc, RimeXlaStatus::InvalidInput as i32);
        assert!(take_buf_bytes(cache_out).is_empty());
        assert!(!take_buf_bytes(cache_err).is_empty());

        let st_put_null =
            unsafe { rime_xla_cubin_cache_put(ptr::null(), 0, ptr::null_mut(), ptr::null_mut()) };
        assert_eq!(st_put_null, RimeXlaStatus::InvalidInput as i32);

        // C ABI boundary checks for Stage 5 computation rewrite hook (Miri-checked).
        let mut rw_out = RimeXlaBuf::empty();
        let mut rw_err = RimeXlaBuf::empty();
        let st_rw_bad =
            unsafe { rime_xla_rewrite_computation(b"BAD!".as_ptr(), 4, &mut rw_out, &mut rw_err) };
        assert_eq!(st_rw_bad, RimeXlaStatus::InvalidInput as i32);
        assert!(take_buf_bytes(rw_out).is_empty());
        assert!(!take_buf_bytes(rw_err).is_empty());

        let rw_req = GraphRewriteRequest {
            target: DeviceTarget {
                sm_major: 10,
                sm_minor: 3,
                arch_suffix: ArchSuffix::Accelerated,
                sm_count: 148,
                clock_mhz: 2032,
                smem_per_block_optin: 227 * 1024,
                l2_bytes: 128 * 1024 * 1024,
                driver_ptx_major: 9,
                driver_ptx_minor: 0,
            },
            options: rime_fusion::RewriteOptions::default(),
            graph: rime_fusion::ir::Graph::default(),
        }
        .encode()
        .expect("encode empty RXGW");
        let st_rw_ok = unsafe {
            rime_xla_rewrite_computation(rw_req.as_ptr(), rw_req.len(), &mut rw_out, &mut rw_err)
        };
        assert_eq!(st_rw_ok, RimeXlaStatus::Ok as i32);
        assert!(take_buf_bytes(rw_err).is_empty());
        let rw_bytes = take_buf_bytes(rw_out);
        let decoded = crate::fusion_wire::GraphRewriteResponse::decode(&rw_bytes).expect("decode RXGR");
        assert!(decoded.plan.replacements.is_empty());
    }
}
