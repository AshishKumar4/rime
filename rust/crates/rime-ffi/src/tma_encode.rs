//! Capture-safe CUDA `cuTensorMapEncodeTiled` descriptor encoder for Stage 4 TMA kernels.
//!
//! Architecture invariants:
//! - Zero compile-time link dependency on `libcuda`, CUDA headers, or `jaxlib` (keeps the 4-platform
//!   CPU wheel 100% portable).
//! - Lazily resolves ONLY `cuTensorMapEncodeTiled` via `dlopen("libcuda.so.1")` on Linux GPU hosts.
//! - Always runs pure-safe `validate_tma_tiled_spec` (checking target SM, rank, 16B stride alignment,
//!   swizzle/box legality, and 16B/32B base-pointer alignment) BEFORE touching the CUDA driver.
//! - Encodes a stack-owned 128-byte 64B-aligned `RawTensorMap` against the actual live XLA device
//!   buffer pointer on every `EXECUTE` and CUDA Graph `RECORD` (`CREATE` / `UPDATE`) call, passed by
//!   value via `XLA_FFI_KERNEL_ARG_HOST_VALUE` (`size = 128`) for capture-safe lifetime across
//!   relocated buffer replays. Never exports a pointer-bound descriptor to Python.

use std::borrow::Cow;
use std::ffi::c_void;

use rime_facts::TargetSm;
use rime_ptx::codegen::tma::{
    KernelParamBinding, TMA_DESCRIPTOR_BYTES, TMA_MAX_BOX_DIM, TMA_MAX_ELEMENT_STRIDE,
    TMA_MAX_GLOBAL_DIM, TMA_MAX_RANK, TMA_MAX_STRIDE_BYTES, TmaTiledSpec, validate_tma_tiled_spec,
};

const _: () = {
    assert!(TMA_MAX_RANK == 5);
    assert!(TMA_MAX_BOX_DIM == 256);
    assert!(TMA_MAX_ELEMENT_STRIDE == 8);
    assert!(TMA_MAX_GLOBAL_DIM == 4_294_967_296);
    assert!(TMA_MAX_STRIDE_BYTES == 1_099_511_627_776);
};

use crate::FfiError;

/// Exact 128-byte, 64-byte-aligned value representation of CUDA `CUtensorMap`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct RawTensorMap {
    pub bytes: [u8; TMA_DESCRIPTOR_BYTES],
}

impl RawTensorMap {
    pub const fn zeroed() -> Self {
        Self {
            bytes: [0u8; TMA_DESCRIPTOR_BYTES],
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.bytes.as_ptr() as *const c_void
    }
}

#[cfg(target_os = "linux")]
mod linux_driver {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    use super::RawTensorMap;

    const RTLD_LAZY: c_int = 1;
    const RTLD_LOCAL: c_int = 0;

    #[cfg_attr(target_env = "gnu", link(name = "dl"))]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub type CuTensorMapEncodeTiledFn = unsafe extern "C" fn(
        tensor_map: *mut RawTensorMap,
        tensor_data_type: u32,
        tensor_rank: u32,
        global_address: *mut c_void,
        global_dim: *const u64,
        global_strides: *const u64,
        box_dim: *const u32,
        element_strides: *const u32,
        interleave: u32,
        swizzle: u32,
        l2_promotion: u32,
        oob_fill: u32,
    ) -> i32;

    static ENCODE_TILED_FN: OnceLock<Result<CuTensorMapEncodeTiledFn, String>> = OnceLock::new();

    pub fn resolve_encode_tiled() -> Result<CuTensorMapEncodeTiledFn, String> {
        ENCODE_TILED_FN
            .get_or_init(|| {
                // SAFETY: static NUL-terminated library and symbol names passed to POSIX dlopen/dlsym.
                unsafe {
                    let lib = dlopen(c"libcuda.so.1".as_ptr(), RTLD_LAZY | RTLD_LOCAL);
                    if lib.is_null() {
                        return Err("dlopen(libcuda.so.1) failed: CUDA driver unavailable".into());
                    }
                    let sym = dlsym(lib, c"cuTensorMapEncodeTiled".as_ptr());
                    if sym.is_null() {
                        dlclose(lib);
                        return Err(
                            "dlsym(cuTensorMapEncodeTiled) failed: driver lacks TMA support (requires CUDA 12+)".into(),
                        );
                    }
                    // Retain `lib` intentionally for process lifetime so `sym` remains valid.
                    let f: CuTensorMapEncodeTiledFn = std::mem::transmute(sym);
                    Ok(f)
                }
            })
            .clone()
    }
}

/// Validates `spec` + `global_ptr` alignment in pure safe Rust and encodes a capture-safe
/// 128-byte `RawTensorMap` via `cuTensorMapEncodeTiled` against the live XLA device buffer.
///
/// # Safety
/// When `spec` passes validation on Linux CUDA hosts, `global_ptr` must be a valid CUDA device
/// allocation matching `spec`'s extents and strides for the duration of the TMA launch/record.
pub unsafe fn encode_tma_tiled(
    spec: &TmaTiledSpec,
    target: TargetSm,
    global_ptr: *mut c_void,
) -> Result<RawTensorMap, FfiError> {
    validate_tma_tiled_spec(spec, target, Some(global_ptr.addr() as u64)).map_err(|err| {
        FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
            "TMA tiled spec illegal for {target}: {err:?}"
        )))
    })?;
    let req_align = spec.interleave.required_addr_alignment();
    if !crate::ffi_abi::validate_tma_raw_encode_bounds(
        spec.rank,
        global_ptr.addr() as u64,
        req_align,
        &spec.global_dim,
        &spec.global_stride_bytes,
        &spec.box_dim,
        &spec.element_stride,
    ) {
        return Err(FfiError::InvalidLaunchDescriptor(Cow::Borrowed(
            "TMA tiled spec failed Verus raw encode bounds check",
        )));
    }

    #[cfg(target_os = "linux")]
    {
        let encode_fn = linux_driver::resolve_encode_tiled()
            .map_err(|msg| FfiError::InvalidLaunchDescriptor(Cow::Owned(msg)))?;
        let mut out = RawTensorMap::zeroed();
        // Pass the stack-backed stride array unconditionally (even for rank 1 where 0 entries are
        // read) so driver non-null argument checks never reject a valid 1D descriptor.
        let strides_ptr = spec.global_stride_bytes.as_ptr();
        // SAFETY: `out` is 64B-aligned 128B writable storage; `spec` arrays have length >= `spec.rank`
        // (and >= `spec.rank - 1` for strides), verified above by `validate_tma_tiled_spec`;
        // `global_ptr` is the live XLA device buffer pointer verified 16B/32B aligned.
        let cu_res = unsafe {
            encode_fn(
                &mut out as *mut RawTensorMap,
                spec.data_type as u32,
                spec.rank,
                global_ptr,
                spec.global_dim.as_ptr(),
                strides_ptr,
                spec.box_dim.as_ptr(),
                spec.element_stride.as_ptr(),
                spec.interleave as u32,
                spec.swizzle as u32,
                spec.l2_promotion as u32,
                spec.oob_fill as u32,
            )
        };
        if cu_res != 0 {
            return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                "cuTensorMapEncodeTiled failed with CUresult={cu_res} for target {target}"
            ))));
        }
        Ok(out)
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = global_ptr;
        Err(FfiError::InvalidLaunchDescriptor(Cow::Borrowed(
            "cuTensorMapEncodeTiled is only supported on Linux CUDA hosts",
        )))
    }
}

#[derive(Clone, Copy)]
enum EncodedSlot {
    DevicePtr(*const c_void),
    Tmap(usize),
    ScalarU32(usize),
    ScalarU64(usize),
}

/// Single unified capture-safe argument storage backing ANY Stage 4 kernel family (GEMM,
/// FlashAttention fwd/bwd, Recurrence fwd/bwd, Reduction, grouped or fused kernels) across both
/// `EXECUTE` and CUDA Graph `RECORD` (`CREATE` / `UPDATE`).
///
/// Storage layout invariant:
/// - `tmaps` is a fixed-size `Box<[RawTensorMap]>` (`align(64)`, 128 bytes each), encoded against
///   the live XLA device pointers on every `EXECUTE` and `RECORD` (`CREATE` / `UPDATE`).
/// - `scalars_u32` / `scalars_u64` are fixed-size immutable boxed slices for 4-byte / 8-byte
///   `XLA_FFI_KERNEL_ARG_HOST_VALUE` operands.
/// - `slots` records the exact formal `.param` order validated at `encode` time so `kernel_args(&self)`
///   cannot diverge from the encoded descriptors or pointers.
/// - Because all backing boxes are fixed-size and immutable after `encode`, pointers returned
///   by `kernel_args(&self)` remain valid and properly aligned for the lifetime of `self`.
pub struct EncodedKernelArgs {
    slots: Box<[EncodedSlot]>,
    tmaps: Box<[RawTensorMap]>,
    scalars_u32: Box<[u32]>,
    scalars_u64: Box<[u64]>,
}

/// Lifetime-bound slice of `XLA_FFI_KernelArg` entries borrowing `EncodedKernelArgs` storage.
/// Prevents use-after-free of host-value TMA/scalar pointers by construction at compile time
/// (matching the Verus FFI lifetime contract).
pub struct BorrowedKernelArgs<'a> {
    args: Vec<crate::xla_c_api::XLA_FFI_KernelArg>,
    _owner: std::marker::PhantomData<&'a EncodedKernelArgs>,
}

impl BorrowedKernelArgs<'_> {
    #[inline]
    pub fn as_ptr(&self) -> *const crate::xla_c_api::XLA_FFI_KernelArg {
        self.args.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[crate::xla_c_api::XLA_FFI_KernelArg] {
        &self.args
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.args.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.args.is_empty()
    }
}

impl std::ops::Deref for BorrowedKernelArgs<'_> {
    type Target = [crate::xla_c_api::XLA_FFI_KernelArg];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.args
    }
}

impl EncodedKernelArgs {
    /// Validates and encodes all `TmaInput` / `TmaOutput` descriptors and scalar values for one
    /// live `EXECUTE` or `RECORD` (`CREATE` / `UPDATE`) invocation.
    ///
    /// # Safety
    /// Any pointer referenced by a `TmaInput`/`TmaOutput` binding must be a valid CUDA device
    /// pointer for the target buffer when `encode_tma_tiled` invokes `cuTensorMapEncodeTiled`.
    pub unsafe fn encode(
        bindings: &[KernelParamBinding],
        target: TargetSm,
        arg_ptrs: &[*mut c_void],
        ret_ptrs: &[*mut c_void],
    ) -> Result<Self, FfiError> {
        let mut tmap_count = 0usize;
        let mut u32_count = 0usize;
        let mut u64_count = 0usize;
        for b in bindings {
            match b {
                KernelParamBinding::TmaInput { .. } | KernelParamBinding::TmaOutput { .. } => {
                    tmap_count += 1;
                }
                KernelParamBinding::ScalarU32(_) | KernelParamBinding::ScalarF32Bits(_) => {
                    u32_count += 1;
                }
                KernelParamBinding::ScalarU64(_) | KernelParamBinding::ScalarF64Bits(_) => {
                    u64_count += 1;
                }
                KernelParamBinding::DeviceArg(_)
                | KernelParamBinding::DeviceRet(_)
                | KernelParamBinding::Scratch(_) => {}
            }
        }

        let mut slots = Vec::with_capacity(bindings.len());
        let mut tmaps = Vec::with_capacity(tmap_count);
        let mut scalars_u32 = Vec::with_capacity(u32_count);
        let mut scalars_u64 = Vec::with_capacity(u64_count);

        for b in bindings {
            match *b {
                KernelParamBinding::DeviceArg(idx) => {
                    let ptr = *arg_ptrs.get(idx as usize).ok_or_else(|| {
                        FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                            "DeviceArg({idx}) out of bounds for {} args",
                            arg_ptrs.len()
                        )))
                    })?;
                    slots.push(EncodedSlot::DevicePtr(ptr as *const c_void));
                }
                KernelParamBinding::DeviceRet(idx) => {
                    let ptr = *ret_ptrs.get(idx as usize).ok_or_else(|| {
                        FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                            "DeviceRet({idx}) out of bounds for {} rets",
                            ret_ptrs.len()
                        )))
                    })?;
                    slots.push(EncodedSlot::DevicePtr(ptr as *const c_void));
                }
                KernelParamBinding::TmaInput { arg_index, spec } => {
                    let ptr = *arg_ptrs.get(arg_index as usize).ok_or_else(|| {
                        FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                            "TmaInput({arg_index}) out of bounds for {} args",
                            arg_ptrs.len()
                        )))
                    })?;
                    let slot = tmaps.len();
                    tmaps.push(unsafe { encode_tma_tiled(&spec, target, ptr) }?);
                    slots.push(EncodedSlot::Tmap(slot));
                }
                KernelParamBinding::TmaOutput { ret_index, spec } => {
                    let ptr = *ret_ptrs.get(ret_index as usize).ok_or_else(|| {
                        FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                            "TmaOutput({ret_index}) out of bounds for {} rets",
                            ret_ptrs.len()
                        )))
                    })?;
                    let slot = tmaps.len();
                    tmaps.push(unsafe { encode_tma_tiled(&spec, target, ptr) }?);
                    slots.push(EncodedSlot::Tmap(slot));
                }
                KernelParamBinding::ScalarU32(v) | KernelParamBinding::ScalarF32Bits(v) => {
                    let slot = scalars_u32.len();
                    scalars_u32.push(v);
                    slots.push(EncodedSlot::ScalarU32(slot));
                }
                KernelParamBinding::ScalarU64(v) | KernelParamBinding::ScalarF64Bits(v) => {
                    let slot = scalars_u64.len();
                    scalars_u64.push(v);
                    slots.push(EncodedSlot::ScalarU64(slot));
                }
                KernelParamBinding::Scratch(idx) => {
                    return Err(FfiError::InvalidLaunchDescriptor(Cow::Owned(format!(
                        "Scratch({idx}) requires XLA/runtime scratch allocation and is unsupported on rime-ffi single-launch handler"
                    ))));
                }
            }
        }

        Ok(Self {
            slots: slots.into_boxed_slice(),
            tmaps: tmaps.into_boxed_slice(),
            scalars_u32: scalars_u32.into_boxed_slice(),
            scalars_u64: scalars_u64.into_boxed_slice(),
        })
    }

    /// Builds the formal `.param`-ordered `XLA_FFI_KernelArg` table tied to `&self`'s lifetime.
    pub fn kernel_args(&self) -> BorrowedKernelArgs<'_> {
        use crate::xla_c_api::{
            XLA_FFI_KERNEL_ARG_DEVICE_PTR, XLA_FFI_KERNEL_ARG_HOST_VALUE, XLA_FFI_KernelArg,
        };
        let mut out = Vec::with_capacity(self.slots.len());
        for &slot in &self.slots {
            match slot {
                EncodedSlot::DevicePtr(ptr) => {
                    out.push(XLA_FFI_KernelArg {
                        arg_address: ptr,
                        size: 0,
                        arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                    });
                }
                EncodedSlot::Tmap(i) => {
                    out.push(XLA_FFI_KernelArg {
                        arg_address: self.tmaps[i].as_ptr(),
                        size: TMA_DESCRIPTOR_BYTES as i64,
                        arg_type: XLA_FFI_KERNEL_ARG_HOST_VALUE,
                    });
                }
                EncodedSlot::ScalarU32(i) => {
                    out.push(XLA_FFI_KernelArg {
                        arg_address: (&self.scalars_u32[i] as *const u32) as *const c_void,
                        size: std::mem::size_of::<u32>() as i64,
                        arg_type: XLA_FFI_KERNEL_ARG_HOST_VALUE,
                    });
                }
                EncodedSlot::ScalarU64(i) => {
                    out.push(XLA_FFI_KernelArg {
                        arg_address: (&self.scalars_u64[i] as *const u64) as *const c_void,
                        size: std::mem::size_of::<u64>() as i64,
                        arg_type: XLA_FFI_KERNEL_ARG_HOST_VALUE,
                    });
                }
            }
        }
        BorrowedKernelArgs {
            args: out,
            _owner: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_tensor_map_matches_cuda_size_and_alignment() {
        assert_eq!(std::mem::size_of::<RawTensorMap>(), 128);
        assert_eq!(std::mem::align_of::<RawTensorMap>(), 64);
        let tmaps = vec![RawTensorMap::zeroed(); 3].into_boxed_slice();
        for tm in tmaps.iter() {
            assert_eq!(tm.as_ptr().addr() % 64, 0);
        }
    }

    #[test]
    fn encoded_kernel_args_handles_non_tma_bindings_without_driver() {
        let bindings = [
            KernelParamBinding::DeviceArg(0),
            KernelParamBinding::DeviceRet(0),
            KernelParamBinding::ScalarU32(64),
            KernelParamBinding::ScalarF32Bits(1.5f32.to_bits()),
            KernelParamBinding::ScalarU64(4096),
        ];
        let a_ptr = std::ptr::without_provenance_mut::<c_void>(0x2000);
        let r_ptr = std::ptr::without_provenance_mut::<c_void>(0x4000);
        let enc = unsafe { EncodedKernelArgs::encode(&bindings, TargetSm::Sm89, &[a_ptr], &[r_ptr]) }.unwrap();
        let args = enc.kernel_args();
        assert_eq!(args.len(), 5);
        assert_eq!(args[0].arg_address, a_ptr as *const c_void);
        assert_eq!(args[1].arg_address, r_ptr as *const c_void);
        assert_eq!(args[2].size, 4);
        assert_eq!(args[3].size, 4);
        assert_eq!(args[4].size, 8);
    }

    #[test]
    fn encode_rejects_ampere_and_misaligned_pointer_before_driver_call() {
        let spec = rime_ptx::codegen::tma::derive_tma_2d_plan(
            128,
            128,
            true,
            64,
            64,
            rime_ptx::codegen::tma::TmaDataType::BFloat16,
            TargetSm::Sm90a,
        )
        .unwrap()
        .spec;
        // Null pointer MUST fail pure-safe validation without touching libcuda.
        let err_null = unsafe { encode_tma_tiled(&spec, TargetSm::Sm90a, std::ptr::null_mut()) };
        assert!(err_null.is_err());
        // Misaligned pointer MUST fail pure-safe validation without touching libcuda.
        let err = unsafe {
            encode_tma_tiled(&spec, TargetSm::Sm90a, std::ptr::without_provenance_mut(0x1008))
        };
        assert!(err.is_err());
        // Ampere target MUST fail pure-safe validation without touching libcuda.
        let err2 = unsafe {
            encode_tma_tiled(&spec, TargetSm::Sm80, std::ptr::without_provenance_mut(0x1000))
        };
        assert!(err2.is_err());
        // Out-of-bounds arg/ret indices MUST fail loudly before touching libcuda.
        let oob_arg = unsafe {
            EncodedKernelArgs::encode(
                &[KernelParamBinding::DeviceArg(1)],
                TargetSm::Sm90a,
                &[std::ptr::without_provenance_mut(0x1000)],
                &[],
            )
        };
        assert!(oob_arg.is_err());
        let oob_ret = unsafe {
            EncodedKernelArgs::encode(
                &[KernelParamBinding::DeviceRet(0)],
                TargetSm::Sm90a,
                &[],
                &[],
            )
        };
        assert!(oob_ret.is_err());
    }
}
