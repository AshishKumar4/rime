//! Narrow, panic-free `extern "C"` ABI exported by `librime_xla.a`.
//!
//! Matches `include/rime_xla.h` verbatim. Every symbol catches Rust panics at the ABI boundary,
//! zeroes out-parameters on entry, validates raw pointers before creating slices, and transfers
//! buffer ownership explicitly through [`rime_xla_free_buf`].

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;

use crate::compile::compile_kernel;
use crate::plan::{PlanOutcome, plan_region};
use crate::wire::{CompileKernelRequest, RegionPlanRequest};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Status codes returned across the C ABI (matching `enum RimeXlaStatus` in `rime_xla.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum RimeXlaStatus {
    Ok = 0,
    Declined = 1,
    InvalidInput = 2,
    CompileFailed = 3,
    InternalPanic = 4,
}

/// Owned byte buffer returned across the C ABI (matching `struct RimeXlaBuf` in `rime_xla.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RimeXlaBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl RimeXlaBuf {
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }
}

fn alloc_buf(mut data: Vec<u8>) -> RimeXlaBuf {
    data.shrink_to_fit();
    if data.is_empty() {
        return RimeXlaBuf::empty();
    }
    let ptr = data.as_mut_ptr();
    let len = data.len();
    let cap = data.capacity();
    std::mem::forget(data);
    RimeXlaBuf { ptr, len, cap }
}

unsafe fn write_err(out_err: *mut RimeXlaBuf, msg: &str) {
    if !out_err.is_null() {
        // SAFETY: Caller guarantees `out_err`, when non-null, is a valid writable `RimeXlaBuf`.
        unsafe {
            *out_err = alloc_buf(msg.as_bytes().to_vec());
        }
    }
}

unsafe fn read_req_slice<'a>(
    req_ptr: *const u8,
    req_len: usize,
) -> Result<&'a [u8], &'static str> {
    if req_len == 0 {
        return Ok(&[]);
    }
    if req_len > crate::wire::MAX_WIRE_BYTES {
        return Err("req_len exceeds MAX_WIRE_BYTES");
    }
    if req_ptr.is_null() {
        return Err("req_ptr is null with non-zero req_len");
    }
    // SAFETY: `req_len <= MAX_WIRE_BYTES <= isize::MAX` and caller guarantees `req_ptr` points to
    // `req_len` readable bytes for this call.
    Ok(unsafe { slice::from_raw_parts(req_ptr, req_len) })
}

#[unsafe(no_mangle)]
pub extern "C" fn rime_xla_abi_version() -> u32 {
    RIME_XLA_ABI_VERSION
}

/// Plans lowering of one `stablehlo.composite` region.
///
/// # Safety
/// - `out_plan` must be non-null and point to a valid writable [`RimeXlaBuf`].
/// - `out_err`, if non-null, must point to a valid writable [`RimeXlaBuf`].
/// - If `req_len > 0`, `req_ptr` must be valid for reads of `req_len` bytes for the duration of
///   the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_plan_region(
    req_ptr: *const u8,
    req_len: usize,
    out_plan: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    if !out_err.is_null() {
        // SAFETY: Caller contract for non-null `out_err`.
        unsafe {
            *out_err = RimeXlaBuf::empty();
        }
    }
    if out_plan.is_null() {
        // SAFETY: `out_err` checked above.
        unsafe { write_err(out_err, "out_plan is null") };
        return RimeXlaStatus::InvalidInput as i32;
    }
    // SAFETY: `out_plan` checked non-null.
    unsafe {
        *out_plan = RimeXlaBuf::empty();
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller contract for `req_ptr`/`req_len`.
        let req_bytes = match unsafe { read_req_slice(req_ptr, req_len) } {
            Ok(bytes) => bytes,
            Err(msg) => {
                unsafe { write_err(out_err, msg) };
                return RimeXlaStatus::InvalidInput;
            }
        };
        let req = match RegionPlanRequest::decode(req_bytes) {
            Ok(r) => r,
            Err(err) => {
                unsafe { write_err(out_err, &err.to_string()) };
                return RimeXlaStatus::InvalidInput;
            }
        };
        match plan_region(&req) {
            Ok(PlanOutcome::Accepted(resp)) => match resp.encode() {
                Ok(encoded) => {
                    // SAFETY: `out_plan` verified non-null above.
                    unsafe {
                        *out_plan = alloc_buf(encoded);
                    }
                    RimeXlaStatus::Ok
                }
                Err(err) => {
                    unsafe { write_err(out_err, &err.to_string()) };
                    RimeXlaStatus::CompileFailed
                }
            },
            Ok(PlanOutcome::Declined(reason)) => {
                unsafe { write_err(out_err, &reason) };
                RimeXlaStatus::Declined
            }
            Err(err) => {
                unsafe { write_err(out_err, &err.to_string()) };
                status_for_error(&err)
            }
        }
    }));

    match result {
        Ok(status) => status as i32,
        Err(_) => {
            // SAFETY: `out_err` checked for null inside `write_err`.
            unsafe { write_err(out_err, "internal panic inside rime_xla_plan_region") };
            RimeXlaStatus::InternalPanic as i32
        }
    }
}

/// Compiles a planned `"__rime$kernel"` custom call after `LayoutAssignment`.
///
/// # Safety
/// - `out_kernel` must be non-null and point to a valid writable [`RimeXlaBuf`].
/// - `out_err`, if non-null, must point to a valid writable [`RimeXlaBuf`].
/// - If `req_len > 0`, `req_ptr` must be valid for reads of `req_len` bytes for the duration of
///   the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_compile_kernel(
    req_ptr: *const u8,
    req_len: usize,
    out_kernel: *mut RimeXlaBuf,
    out_err: *mut RimeXlaBuf,
) -> i32 {
    if !out_err.is_null() {
        // SAFETY: Caller contract for non-null `out_err`.
        unsafe {
            *out_err = RimeXlaBuf::empty();
        }
    }
    if out_kernel.is_null() {
        // SAFETY: `out_err` checked above.
        unsafe { write_err(out_err, "out_kernel is null") };
        return RimeXlaStatus::InvalidInput as i32;
    }
    // SAFETY: `out_kernel` checked non-null.
    unsafe {
        *out_kernel = RimeXlaBuf::empty();
    }

    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller contract for `req_ptr`/`req_len`.
        let req_bytes = match unsafe { read_req_slice(req_ptr, req_len) } {
            Ok(bytes) => bytes,
            Err(msg) => {
                unsafe { write_err(out_err, msg) };
                return RimeXlaStatus::InvalidInput;
            }
        };
        let req = match CompileKernelRequest::decode(req_bytes) {
            Ok(r) => r,
            Err(err) => {
                unsafe { write_err(out_err, &err.to_string()) };
                return RimeXlaStatus::InvalidInput;
            }
        };
        match compile_kernel(&req) {
            Ok(resp) => match resp.encode() {
                Ok(encoded) => {
                    // SAFETY: `out_kernel` verified non-null above.
                    unsafe {
                        *out_kernel = alloc_buf(encoded);
                    }
                    RimeXlaStatus::Ok
                }
                Err(err) => {
                    unsafe { write_err(out_err, &err.to_string()) };
                    RimeXlaStatus::CompileFailed
                }
            },
            Err(err) => {
                unsafe { write_err(out_err, &err.to_string()) };
                status_for_error(&err)
            }
        }
    }));

    match result {
        Ok(status) => status as i32,
        Err(_) => {
            // SAFETY: `out_err` checked for null inside `write_err`.
            unsafe { write_err(out_err, "internal panic inside rime_xla_compile_kernel") };
            RimeXlaStatus::InternalPanic as i32
        }
    }
}

/// Releases an owned buffer returned by [`rime_xla_plan_region`] or [`rime_xla_compile_kernel`].
///
/// # Safety
/// `buf` must either be empty (`ptr == null` or `cap == 0`) or be the exact untouched
/// [`RimeXlaBuf`] previously returned by `librime_xla.a` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rime_xla_free_buf(buf: RimeXlaBuf) {
    if buf.ptr.is_null() || buf.cap == 0 {
        return;
    }
    if buf.len <= buf.cap {
        // SAFETY: `buf` came from `alloc_buf`, which leaked a `Vec<u8>` with `(ptr, len, cap)`.
        drop(unsafe { Vec::from_raw_parts(buf.ptr, buf.len, buf.cap) });
    }
}

fn status_for_error(err: &XlaError) -> RimeXlaStatus {
    match err {
        XlaError::Wire(_) | XlaError::InvalidContract { .. } | XlaError::UnsupportedLayout(_) => {
            RimeXlaStatus::InvalidInput
        }
        XlaError::Ptx(_) | XlaError::Verification(_) => RimeXlaStatus::CompileFailed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::COMPOSITE_GEMM_BF16_LEAF;
    use crate::wire::{
        ArchSuffix, AttrValue, BufferBinding, CompileKernelResponse, CompiledKernelPayload,
        DeviceTarget, Dtype, OutputAlias, RegionPlanResponse, TensorDesc,
    };
    use crate::RIME_XLA_CUSTOM_CALL_TARGET;

    fn b300_target() -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 160,
            clock_mhz: 2032,
            smem_per_block_optin: 232_448,
            l2_bytes: 132_120_576,
            driver_ptx_major: 8,
            driver_ptx_minor: 8,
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

    #[test]
    fn c_api_end_to_end_plan_layout_folding_and_compile_roundtrip() {
        assert_eq!(rime_xla_abi_version(), RIME_XLA_ABI_VERSION);

        // 1. In-place BF16 GEMM (`C = C_in + A^T @ B`) over C ABI.
        let plan_req = RegionPlanRequest {
            composite_name: COMPOSITE_GEMM_BF16_LEAF.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![19, 17], // K=19, M=17 with transpose_a=true
                    minor_to_major: Vec::new(),
                },
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![19, 33], // K=19, N=33
                    minor_to_major: vec![0, 1], // col-major hint preserved!
                },
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![17, 33], // C_in
                    minor_to_major: Vec::new(),
                },
            ],
            results: vec![TensorDesc {
                dtype: Dtype::Bf16,
                dims: vec![17, 33],
                minor_to_major: Vec::new(),
            }],
            attrs: vec![("transpose_a".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: true,
        };
        let req_bytes = plan_req.encode().unwrap();
        let mut out_plan = RimeXlaBuf::empty();
        let mut out_err = RimeXlaBuf::empty();
        // SAFETY: Valid input slice and writable output buffers.
        let status = unsafe {
            rime_xla_plan_region(
                req_bytes.as_ptr(),
                req_bytes.len(),
                &mut out_plan,
                &mut out_err,
            )
        };
        assert_eq!(status, RimeXlaStatus::Ok as i32);
        assert!(take_buf_bytes(out_err).is_empty());
        let plan_resp = RegionPlanResponse::decode(&take_buf_bytes(out_plan)).unwrap();
        assert_eq!(plan_resp.custom_call_target, RIME_XLA_CUSTOM_CALL_TARGET);
        assert_eq!(
            plan_resp.operand_layouts,
            vec![vec![1, 0], vec![0, 1], vec![1, 0]]
        );
        assert_eq!(plan_resp.result_layouts, vec![vec![1, 0]]);
        assert_eq!(
            plan_resp.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }]
        );

        // 2. Compile with XLA finalized col-major layout on A and B:
        //    A had logical transpose_a=true + physical col-major [0,1] -> phys_trans_a=false!
        //    B had logical transpose_b=false + physical col-major [0,1] -> phys_trans_b=true!
        let compile_req = CompileKernelRequest {
            backend_config: plan_resp.backend_config.clone(),
            target: b300_target(),
            operands: vec![
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![19, 17],
                    minor_to_major: vec![0, 1],
                },
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![19, 33],
                    minor_to_major: vec![0, 1],
                },
                TensorDesc {
                    dtype: Dtype::Bf16,
                    dims: vec![17, 33],
                    minor_to_major: vec![1, 0],
                },
            ],
            results: vec![TensorDesc {
                dtype: Dtype::Bf16,
                dims: vec![17, 33],
                minor_to_major: vec![1, 0],
            }],
            output_aliases: vec![OutputAlias {
                result_index: 0,
                operand_index: 2,
            }],
            ptxas_path: None,
            scratch_dir: None,
        };
        let creq_bytes = compile_req.encode().unwrap();
        let mut out_kernel = RimeXlaBuf::empty();
        let mut cerr = RimeXlaBuf::empty();
        // SAFETY: Valid input slice and writable output buffers.
        let cstatus = unsafe {
            rime_xla_compile_kernel(
                creq_bytes.as_ptr(),
                creq_bytes.len(),
                &mut out_kernel,
                &mut cerr,
            )
        };
        assert_eq!(cstatus, RimeXlaStatus::Ok as i32);
        assert!(take_buf_bytes(cerr).is_empty());
        let kresp = CompileKernelResponse::decode(&take_buf_bytes(out_kernel)).unwrap();
        assert!(kresp.entry_symbol.starts_with("rime_gemm_bf16_xla_"));
        assert_eq!(kresp.grid_dims, [3, 2, 1]);
        assert_eq!(kresp.block_dims, [16, 16, 1]);
        assert_eq!(kresp.cluster_dims, [0, 0, 0]);
        assert_eq!(kresp.shared_memory_bytes, 1024);
        assert_eq!(kresp.metrics, None);
        assert_eq!(
            kresp.buffer_arg_bindings,
            vec![
                BufferBinding::Operand(0),
                BufferBinding::Operand(1),
                BufferBinding::Result(0),
            ]
        );
        let CompiledKernelPayload::Ptx(ptx) = &kresp.payload else {
            panic!("expected PTX payload when ptxas_path is None");
        };
        // flags = FLAG_ACCUMULATE_BF16_ROUNDED (8) | FLAG_TRANSPOSE_B (4) = 12; lda = K = 19, ldb = K = 19
        assert!(ptx.contains("mov.u64 %rd6, 19;"));
        assert!(ptx.contains("mov.u64 %rd7, 19;"));
        assert!(ptx.contains("mov.u32 %r0,  12;"));
        assert!(!ptx.contains("param_meta"));

        // 3. Recompiling an algebraically identical call yields identical entry_symbol & digest
        //    (proving GpuExecutableProto::thunk_payloads deduplicates identical sites to 1 copy).
        let mut out_kernel2 = RimeXlaBuf::empty();
        // SAFETY: Valid input slice and writable output buffer.
        let cstatus2 = unsafe {
            rime_xla_compile_kernel(
                creq_bytes.as_ptr(),
                creq_bytes.len(),
                &mut out_kernel2,
                ptr::null_mut(),
            )
        };
        assert_eq!(cstatus2, RimeXlaStatus::Ok as i32);
        let kresp2 = CompileKernelResponse::decode(&take_buf_bytes(out_kernel2)).unwrap();
        assert_eq!(kresp2.kernel_digest, kresp.kernel_digest);
        assert_eq!(kresp2.entry_symbol, kresp.entry_symbol);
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

        // Declined: sm_75 (pre-Ampere, no bf16 GEMM leaf).
        let mut turing = b300_target();
        turing.sm_major = 7;
        turing.sm_minor = 5;
        turing.arch_suffix = ArchSuffix::Base;
        let turing_req = RegionPlanRequest {
            composite_name: COMPOSITE_GEMM_BF16_LEAF.into(),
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
    }
}
