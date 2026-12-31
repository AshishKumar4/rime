//! Pure-Rust XLA FFI v0.5 handlers for:
//! 1. `rime_kernel_launch` (CUDA): probes XLA `4816cb78`'s `KernelRegistry` (ext 130, exact 0.6)
//!    and `Record` (ext 128, exact 0.7) extensions, verifies full 32-byte image digest in
//!    `INSTANTIATE`, registers CUBIN once per executable/device in `INITIALIZE`, launches via
//!    `KernelRegistry::launch_kernel` with `HostValue` by-value metadata in `EXECUTE`, and records
//!    command buffers via `RecordApi` in `RECORD`.
//! 2. `rime_cpu_abi_handler` (CPU): runs the exact same `INSTANTIATE` / `INITIALIZE` / `EXECUTE`
//!    LaunchDescriptor + verified `ImageRegistry` + layout/alias validation pipeline on CPU CI,
//!    verifying donated in-place buffer pointer aliasing (`rets[0].data == args[2].data`) and
//!    computing exact BF16->FP32->BF16 GEMM reference arithmetic on CPU buffers.

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::bundle::{ImageEntry, LAUNCH_CHECKSUM_BYTES, LAUNCH_HEADER_BYTES, LaunchDescriptor};
use crate::ffi_abi::{
    self, GemmAbiError, GemmBufferCheckInput, GemmBufferSlicePlan, RecordActionKind,
};
use crate::registry;
use crate::tma_encode::EncodedKernelArgs;
use crate::xla_c_api::*;
use rime_ptx::codegen::abi::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z, FormalKernelAbi, decode_formal_abi,
    validate_runtime_buffers, validate_stage4_launch_against_abi,
};

pub(crate) const GEMM_BF16_LEAF_SYMBOL: &str = "rime_gemm_bf16_leaf_v2";
const GEMM_LEAF_TILE: u32 = 16;
const GEMM_LEAF_SMEM_BYTES: u32 = 2 * GEMM_LEAF_TILE * GEMM_LEAF_TILE * 2;
const FLAG_ACCUMULATE_INPLACE: u32 = 1 << 0;
const FLAG_TRANSPOSE_A: u32 = 1 << 1;
const FLAG_TRANSPOSE_B: u32 = 1 << 2;
const FLAG_ACCUMULATE_BF16_ROUNDED: u32 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
struct GemmLeafMeta {
    m: u64,
    n: u64,
    k: u64,
    lda: u64,
    ldb: u64,
    ldc: u64,
    flags: u32,
    _pad: [u32; 3],
}
use rime_ptx::codegen::tma::{
    BufferContract, BufferDType, KernelParamBinding, decode_buffer_contracts,
    decode_param_bindings,
};
use crate::xla_struct_size;

// Compile-time constant parity assertions pinning `ffi_abi` to `rime_ptx::codegen::abi`, `xla_c_api`,
// and `bundle`.
const _: () = {
    assert!(ffi_abi::cuda_max_grid_x() == CUDA_MAX_GRID_X);
    assert!(ffi_abi::cuda_max_grid_y() == CUDA_MAX_GRID_Y);
    assert!(ffi_abi::cuda_max_grid_z() == CUDA_MAX_GRID_Z);
    assert!(ffi_abi::flag_accumulate_inplace() == FLAG_ACCUMULATE_INPLACE);
    assert!(ffi_abi::flag_transpose_a() == FLAG_TRANSPOSE_A);
    assert!(ffi_abi::flag_transpose_b() == FLAG_TRANSPOSE_B);
    assert!(
        ffi_abi::runtime_allowed_flags()
            == (FLAG_ACCUMULATE_INPLACE | FLAG_TRANSPOSE_A | FLAG_TRANSPOSE_B)
    );
    assert!((FLAG_ACCUMULATE_BF16_ROUNDED & ffi_abi::runtime_allowed_flags()) == 0);
    assert!(ffi_abi::xla_ffi_dtype_bf16() == XLA_FFI_DTYPE_BF16);
    assert!(ffi_abi::xla_ffi_record_action_create() == XLA_FFI_RECORD_ACTION_CREATE);
    assert!(ffi_abi::xla_ffi_record_action_update() == XLA_FFI_RECORD_ACTION_UPDATE);
    assert!(ffi_abi::launch_header_bytes() == LAUNCH_HEADER_BYTES);
    assert!(ffi_abi::launch_checksum_bytes() == LAUNCH_CHECKSUM_BYTES);
};

pub const CUDA_TARGET_NAME: &str = "rime_kernel_launch";
pub const CPU_ABI_TARGET_NAME: &str = "rime_cpu_abi_handler";

/// Diagnostic telemetry captured during CUDA plugin extension probing.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtensionProbeSnapshot {
    pub instantiate_calls: u64,
    pub initialize_calls: u64,
    pub execute_calls: u64,
    pub record_calls: u64,
    pub record_create_calls: u64,
    pub record_update_calls: u64,
    pub kernel_registry_v0_6_found: bool,
    pub record_v0_7_found: bool,
    pub kernel_registry_already_loaded_hits: u64,
    pub donated_alias_verified_calls: u64,
}

static INSTANTIATE_CALLS: AtomicU64 = AtomicU64::new(0);
static INITIALIZE_CALLS: AtomicU64 = AtomicU64::new(0);
static EXECUTE_CALLS: AtomicU64 = AtomicU64::new(0);
static RECORD_CALLS: AtomicU64 = AtomicU64::new(0);
static RECORD_CREATE_CALLS: AtomicU64 = AtomicU64::new(0);
static RECORD_UPDATE_CALLS: AtomicU64 = AtomicU64::new(0);
static KERNEL_REGISTRY_FOUND: AtomicBool = AtomicBool::new(false);
static RECORD_FOUND: AtomicBool = AtomicBool::new(false);
static ALREADY_LOADED_HITS: AtomicU64 = AtomicU64::new(0);
static DONATED_ALIAS_CALLS: AtomicU64 = AtomicU64::new(0);

pub fn reset_probe_counters() {
    INSTANTIATE_CALLS.store(0, Ordering::Relaxed);
    INITIALIZE_CALLS.store(0, Ordering::Relaxed);
    EXECUTE_CALLS.store(0, Ordering::Relaxed);
    RECORD_CALLS.store(0, Ordering::Relaxed);
    RECORD_CREATE_CALLS.store(0, Ordering::Relaxed);
    RECORD_UPDATE_CALLS.store(0, Ordering::Relaxed);
    KERNEL_REGISTRY_FOUND.store(false, Ordering::Relaxed);
    RECORD_FOUND.store(false, Ordering::Relaxed);
    ALREADY_LOADED_HITS.store(0, Ordering::Relaxed);
    DONATED_ALIAS_CALLS.store(0, Ordering::Relaxed);
}

pub fn probe_snapshot() -> ExtensionProbeSnapshot {
    ExtensionProbeSnapshot {
        instantiate_calls: INSTANTIATE_CALLS.load(Ordering::Relaxed),
        initialize_calls: INITIALIZE_CALLS.load(Ordering::Relaxed),
        execute_calls: EXECUTE_CALLS.load(Ordering::Relaxed),
        record_calls: RECORD_CALLS.load(Ordering::Relaxed),
        record_create_calls: RECORD_CREATE_CALLS.load(Ordering::Relaxed),
        record_update_calls: RECORD_UPDATE_CALLS.load(Ordering::Relaxed),
        kernel_registry_v0_6_found: KERNEL_REGISTRY_FOUND.load(Ordering::Relaxed),
        record_v0_7_found: RECORD_FOUND.load(Ordering::Relaxed),
        kernel_registry_already_loaded_hits: ALREADY_LOADED_HITS.load(Ordering::Relaxed),
        donated_alias_verified_calls: DONATED_ALIAS_CALLS.load(Ordering::Relaxed),
    }
}

/// Per-call-site executable state owned by XLA and freed via `site_state_deleter`.
type BufferContracts = (Box<[BufferContract]>, Box<[BufferContract]>);

struct SiteState {
    desc: LaunchDescriptor,
    launch_dims: XLA_FFI_LaunchDims,
    image: Arc<ImageEntry>,
    /// Optional unified Stage 4 `.param` bindings (`rime_param_bindings` attr); when `None`,
    /// uses the legacy Stage 1 4-arg `rime_gemm_bf16_leaf` layout.
    param_bindings: Option<Box<[KernelParamBinding]>>,
    /// Typed operand/result buffer contracts (`rime_buffer_contracts` attr), mandatory whenever
    /// `param_bindings` is present and reconciled against every live XLA buffer before launch.
    buffer_contracts: Option<BufferContracts>,
    /// Authenticated formal kernel ABI decoded from `image.record.abi_spec` at `INSTANTIATE`.
    formal_abi: Option<FormalKernelAbi>,
    /// Executable-owned kernel handle returned by XLA `KernelRegistry::register_kernel`.
    xla_kernel: AtomicPtr<XLA_FFI_Kernel>,
}

/// Validates a `LaunchDescriptor` via the single Verus-verified
/// [`ffi_abi::validate_and_pack_launch_dims`] boundary and packs it into `XLA_FFI_LaunchDims`,
/// collapsing trivial `1x1x1` clusters to `(0, 0, 0)`.
fn validate_launch_dims(desc: &LaunchDescriptor) -> Result<XLA_FFI_LaunchDims, String> {
    let packed = desc
        .validate_and_pack_geometry()
        .map_err(|e| e.to_string())?;
    Ok(XLA_FFI_LaunchDims {
        grid: XLA_FFI_Dim3 {
            x: packed.grid[0],
            y: packed.grid[1],
            z: packed.grid[2],
        },
        block: XLA_FFI_Dim3 {
            x: packed.block[0],
            y: packed.block[1],
            z: packed.block[2],
        },
        cluster: XLA_FFI_Dim3 {
            x: packed.cluster[0],
            y: packed.cluster[1],
            z: packed.cluster[2],
        },
    })
}

unsafe extern "C" fn site_state_deleter(ptr: *mut c_void) {
    if !ptr.is_null() {
        // SAFETY: `ptr` was allocated by `Box::into_raw(Box::new(SiteState { ... }))` in `INSTANTIATE`.
        let _ = ffi_abi::catch_unwind_draining(ptr, |p| unsafe {
            drop(Box::from_raw(p as *mut SiteState));
        });
    }
}

/// Cached XLA-assigned `TypeId` for `SiteState`, keyed per PJRT `XLA_FFI_Api` pointer so CPU and
/// CUDA plugins in the same process each maintain their own `TypeIdRegistry` entry safely under
/// concurrent `INSTANTIATE`.
static SITE_STATE_TYPE_IDS: OnceLock<RwLock<HashMap<usize, i64>>> = OnceLock::new();

fn type_id_map() -> &'static RwLock<HashMap<usize, i64>> {
    SITE_STATE_TYPE_IDS.get_or_init(|| RwLock::new(HashMap::new()))
}

unsafe fn ensure_state_type_id(api: *const XLA_FFI_Api) -> Result<XLA_FFI_TypeId, *mut XLA_FFI_Error> {
    let api_key = api as usize;
    if let Ok(guard) = type_id_map().read()
        && let Some(&id) = guard.get(&api_key)
    {
        return Ok(XLA_FFI_TypeId { type_id: id });
    }
    let mut guard = type_id_map()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(&id) = guard.get(&api_key) {
        return Ok(XLA_FFI_TypeId { type_id: id });
    }
    let Some(register_fn) = (unsafe { (*api).type_register }) else {
        return Err(unsafe {
            make_error(api, XLA_FFI_ERR_INTERNAL, "XLA_FFI_Type_Register missing")
        });
    };
    let name_bytes = b"rime.ffi.SiteState.v1";
    let mut type_id = XLA_FFI_TypeId { type_id: 0 };
    let type_info = XLA_FFI_TypeInfo {
        struct_size: xla_struct_size!(XLA_FFI_TypeInfo, deleter),
        extension_start: ptr::null_mut(),
        deleter: Some(site_state_deleter),
    };
    let mut args = XLA_FFI_Type_Register_Args {
        struct_size: xla_struct_size!(XLA_FFI_Type_Register_Args, type_info),
        extension_start: ptr::null_mut(),
        name: XLA_FFI_ByteSpan {
            ptr: name_bytes.as_ptr().cast::<c_char>(),
            len: name_bytes.len(),
        },
        type_id: &mut type_id,
        type_info: &type_info,
    };
    let err = unsafe { register_fn(&mut args) };
    if !err.is_null() {
        return Err(err);
    }
    guard.insert(api_key, type_id.type_id);
    Ok(type_id)
}

unsafe fn make_static_error(
    api: *const XLA_FFI_Api,
    code: i32,
    msg: &std::ffi::CStr,
) -> *mut XLA_FFI_Error {
    if api.is_null() {
        return ptr::null_mut();
    }
    let Some(create_fn) = (unsafe { (*api).error_create }) else {
        return ptr::null_mut();
    };
    let mut args = XLA_FFI_Error_Create_Args {
        struct_size: xla_struct_size!(XLA_FFI_Error_Create_Args, errc),
        extension_start: ptr::null_mut(),
        message: msg.as_ptr(),
        errc: code,
    };
    unsafe { create_fn(&mut args) }
}

unsafe fn make_error(api: *const XLA_FFI_Api, code: i32, msg: &str) -> *mut XLA_FFI_Error {
    let cmsg = CString::new(msg).unwrap_or_else(|_| CString::new("rime-ffi error").unwrap());
    unsafe { make_static_error(api, code, cmsg.as_c_str()) }
}

/// Checks for `XLA_FFI_Extension_Metadata` probe and populates handler metadata if present.
/// Returns `true` if this invocation was a metadata query (caller must return null immediately).
unsafe fn handle_metadata_probe(frame: *mut XLA_FFI_CallFrame, traits: u32) -> bool {
    let mut ext = unsafe { (*frame).extension_start };
    while !ext.is_null() {
        let ext_type = unsafe { (*ext).ext_type };
        if ext_type == XLA_FFI_INTERNAL_EXTENSION_METADATA {
            let meta_ext = ext as *mut XLA_FFI_Metadata_Extension;
            let meta = unsafe { (*meta_ext).metadata };
            if !meta.is_null() {
                unsafe {
                    (*meta).api_version.major_version = XLA_FFI_API_MAJOR;
                    (*meta).api_version.minor_version = XLA_FFI_API_MINOR;
                    (*meta).traits = traits;
                    let api = (*frame).api;
                    if !api.is_null()
                        && (*meta).struct_size >= xla_struct_size!(XLA_FFI_Metadata, state_type_id)
                        && let Ok(tid) = ensure_state_type_id(api)
                    {
                        (*meta).state_type_id = tid;
                    }
                }
            }
            return true;
        }
        ext = unsafe { (*ext).next };
    }
    false
}

/// Extracts a binary XLA FFI attribute (UTF-8 hex `STRING` or `U8` `ARRAY`) by name using
/// Verus-verified raw slice bounds (`ffi_abi::read_raw_byte_slice`).
unsafe fn parse_bytes_attr(
    frame: *mut XLA_FFI_CallFrame,
    attr_name: &str,
    max_raw_bytes: usize,
    max_hex_bytes: usize,
) -> Result<Option<Vec<u8>>, String> {
    let attrs = unsafe { &(*frame).attrs };
    if attrs.size < 0 {
        return Err(format!("negative FFI attribute count {}", attrs.size));
    }
    let count = usize::try_from(attrs.size)
        .map_err(|_| format!("FFI attribute count {} exceeds usize", attrs.size))?;
    if count > 0 && (attrs.names.is_null() || attrs.types.is_null() || attrs.attrs.is_null()) {
        return Err(format!(
            "null XLA FFI attribute table pointer while reading `{attr_name}`"
        ));
    }
    for i in 0..count {
        let name_span = unsafe { *attrs.names.add(i) };
        if name_span.is_null() {
            return Err(format!("null FFI attribute name span at index {i}"));
        }
        let name_slice = unsafe {
            ffi_abi::read_raw_byte_slice(
                (*name_span).ptr.cast::<u8>(),
                (*name_span).len,
                isize::MAX as usize,
                core::marker::PhantomData,
            )
        }
        .map_err(|e| format!("invalid FFI attribute name span at index {i}: {e}"))?;
        if name_slice != attr_name.as_bytes() {
            continue;
        }
        let attr_type = unsafe { *attrs.types.add(i) };
        let val_ptr = unsafe { *attrs.attrs.add(i) };
        if val_ptr.is_null() {
            return Err(format!("null value pointer for FFI attribute `{attr_name}`"));
        }
        if attr_type == XLA_FFI_ATTR_STRING {
            let span = val_ptr as *const XLA_FFI_ByteSpan;
            let raw = unsafe {
                ffi_abi::read_raw_byte_slice(
                    (*span).ptr.cast::<u8>(),
                    (*span).len,
                    max_hex_bytes,
                    core::marker::PhantomData,
                )
            }
            .map_err(|e| format!("invalid `{attr_name}` string span: {e}"))?;
            let hex = std::str::from_utf8(raw)
                .map_err(|_| format!("{attr_name} attribute is not valid UTF-8"))?;
            let decoded = crate::bundle::decode_hex_slice(hex.as_bytes())
                .map_err(|e| format!("{attr_name}: {e}"))?;
            return Ok(Some(decoded));
        }
        if attr_type == XLA_FFI_ATTR_ARRAY {
            let arr = val_ptr as *const XLA_FFI_Array;
            let dtype = unsafe { (*arr).dtype };
            if dtype != XLA_FFI_DTYPE_U8 {
                return Err(format!(
                    "{attr_name} array has dtype {dtype}, expected U8"
                ));
            }
            let raw = unsafe {
                ffi_abi::read_raw_byte_slice(
                    (*arr).data.cast::<u8>(),
                    (*arr).size,
                    max_raw_bytes,
                    core::marker::PhantomData,
                )
            }
            .map_err(|e| format!("invalid `{attr_name}` byte array: {e}"))?;
            return Ok(Some(raw.to_vec()));
        }
        return Err(format!("{attr_name} has unsupported attr type {attr_type}"));
    }
    Ok(None)
}

const MAX_STAGE4_ATTR_RAW_BYTES: usize = 16 * 1024 * 1024;
const MAX_STAGE4_ATTR_HEX_BYTES: usize = MAX_STAGE4_ATTR_RAW_BYTES * 2;

/// Extracts `rime_launch_desc` attribute (supports UTF-8 hex STRING or U8 ARRAY).
unsafe fn parse_launch_desc_attr(frame: *mut XLA_FFI_CallFrame) -> Result<LaunchDescriptor, String> {
    let raw = unsafe {
        parse_bytes_attr(
            frame,
            "rime_launch_desc",
            ffi_abi::launch_desc_max_raw_bytes(),
            ffi_abi::launch_desc_max_hex_bytes(),
        )
    }?
    .ok_or_else(|| "missing required FFI attribute `rime_launch_desc`".to_string())?;
    LaunchDescriptor::decode_bytes(&raw).map_err(|e| e.to_string())
}

/// Extracts optional `rime_param_bindings` attribute (UTF-8 hex STRING or U8 ARRAY).
unsafe fn parse_param_bindings_attr(
    frame: *mut XLA_FFI_CallFrame,
) -> Result<Option<Box<[KernelParamBinding]>>, String> {
    let Some(raw) = (unsafe {
        parse_bytes_attr(
            frame,
            "rime_param_bindings",
            MAX_STAGE4_ATTR_RAW_BYTES,
            MAX_STAGE4_ATTR_HEX_BYTES,
        )
    })?
    else {
        return Ok(None);
    };
    let bindings = decode_param_bindings(&raw)
        .map_err(|e| format!("invalid rime_param_bindings wire format: {e:?}"))?;
    Ok(Some(bindings.into_boxed_slice()))
}

/// Extracts optional `rime_buffer_contracts` attribute (UTF-8 hex STRING or U8 ARRAY).
unsafe fn parse_buffer_contracts_attr(
    frame: *mut XLA_FFI_CallFrame,
) -> Result<Option<BufferContracts>, String> {
    let Some(raw) = (unsafe {
        parse_bytes_attr(
            frame,
            "rime_buffer_contracts",
            MAX_STAGE4_ATTR_RAW_BYTES,
            MAX_STAGE4_ATTR_HEX_BYTES,
        )
    })?
    else {
        return Ok(None);
    };
    let (args, rets) = decode_buffer_contracts(&raw)
        .map_err(|e| format!("invalid rime_buffer_contracts wire format: {e:?}"))?;
    Ok(Some((args.into_boxed_slice(), rets.into_boxed_slice())))
}

#[inline]
const fn buffer_dtype_matches_xla(contract: BufferDType, xla_dtype: i32) -> bool {
    matches!(
        (contract, xla_dtype),
        (BufferDType::Bf16, XLA_FFI_DTYPE_BF16)
            | (BufferDType::F16, XLA_FFI_DTYPE_F16)
            | (BufferDType::F32, XLA_FFI_DTYPE_F32)
            | (BufferDType::F64, XLA_FFI_DTYPE_F64)
            | (BufferDType::F8E4M3Fn, XLA_FFI_DTYPE_F8E4M3FN)
            | (BufferDType::F8E5M2, XLA_FFI_DTYPE_F8E5M2)
            | (BufferDType::F8E8M0Fnu, XLA_FFI_DTYPE_F8E8M0FNU)
            | (BufferDType::S8, XLA_FFI_DTYPE_S8)
            | (BufferDType::U8, XLA_FFI_DTYPE_U8)
            | (BufferDType::U16, XLA_FFI_DTYPE_U16)
            | (BufferDType::S32, XLA_FFI_DTYPE_S32)
            | (BufferDType::U32, XLA_FFI_DTYPE_U32)
            | (BufferDType::S64, XLA_FFI_DTYPE_S64)
            | (BufferDType::U64, XLA_FFI_DTYPE_U64)
            | (BufferDType::F4E2M1Fn, XLA_FFI_DTYPE_F4E2M1FN)
    )
}

/// Common `INSTANTIATE` stage shared by both CUDA and CPU ABI handlers.
unsafe fn instantiate_common(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    INSTANTIATE_CALLS.fetch_add(1, Ordering::Relaxed);
    let api = unsafe { (*frame).api };
    let desc = match unsafe { parse_launch_desc_attr(frame) } {
        Ok(d) => d,
        Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
    };
    let param_bindings = match unsafe { parse_param_bindings_attr(frame) } {
        Ok(b) => b,
        Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
    };
    let buffer_contracts = match unsafe { parse_buffer_contracts_attr(frame) } {
        Ok(c) => c,
        Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
    };

    let launch_dims = match validate_launch_dims(&desc) {
        Ok(dims) => dims,
        Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
    };

    // Resolve immutable registry entry verified at install/load, then verify descriptor binding
    // and formal kernel ABI before accepting the call site.
    let image = match registry::get_verified(&desc.image_digest) {
        Ok(img) => img,
        Err(err) => return unsafe { make_error(api, XLA_FFI_ERR_NOT_FOUND, &err.to_string()) },
    };
    if image.record.target_sm != desc.target_sm {
        let msg = format!(
            "target mismatch: launch descriptor expects {}, verified image is {}",
            desc.target_sm, image.record.target_sm
        );
        return unsafe { make_error(api, XLA_FFI_ERR_FAILED_PRECONDITION, &msg) };
    }
    if image.record.entry_symbol != desc.entry_symbol {
        let msg = format!(
            "entry symbol mismatch: descriptor expects {}, image has {}",
            desc.entry_symbol, image.record.entry_symbol
        );
        return unsafe { make_error(api, XLA_FFI_ERR_FAILED_PRECONDITION, &msg) };
    }
    if image.record.recipe_key != desc.recipe_key {
        return unsafe {
            make_error(
                api,
                XLA_FFI_ERR_FAILED_PRECONDITION,
                "recipe_key mismatch between launch descriptor and verified launch record",
            )
        };
    }

    let formal_abi = if let Some(ref bindings) = param_bindings {
        let Some((ref arg_contracts, ref ret_contracts)) = buffer_contracts else {
            return unsafe {
                make_error(
                    api,
                    XLA_FFI_ERR_INVALID_ARGUMENT,
                    "Stage 4 rime_param_bindings requires typed rime_buffer_contracts attribute",
                )
            };
        };
        if arg_contracts.len() != desc.expected_args as usize
            || ret_contracts.len() != desc.expected_rets as usize
        {
            let msg = format!(
                "buffer contract arity ({}, {}) != launch descriptor ({}, {})",
                arg_contracts.len(),
                ret_contracts.len(),
                desc.expected_args,
                desc.expected_rets,
            );
            return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) };
        }
        if image.record.smem_bytes != desc.smem_bytes {
            let msg = format!(
                "smem_bytes mismatch: descriptor expects {} B, verified image record has {} B",
                desc.smem_bytes, image.record.smem_bytes
            );
            return unsafe { make_error(api, XLA_FFI_ERR_FAILED_PRECONDITION, &msg) };
        }
        if image.record.abi_spec.is_empty() {
            return unsafe {
                make_error(
                    api,
                    XLA_FFI_ERR_FAILED_PRECONDITION,
                    "Stage 4 launch requires an authenticated FormalKernelAbi on the verified image record",
                )
            };
        }
        let abi = match decode_formal_abi(&image.record.abi_spec) {
            Ok(a) => a,
            Err(msg) => {
                return unsafe {
                    make_error(
                        api,
                        XLA_FFI_ERR_FAILED_PRECONDITION,
                        &format!("invalid FormalKernelAbi on verified image: {msg}"),
                    )
                };
            }
        };
        let norm_cluster = if desc.cluster == [0, 0, 0] {
            [1, 1, 1]
        } else {
            desc.cluster
        };
        if let Err(violation) = validate_stage4_launch_against_abi(
            &abi,
            bindings,
            desc.target_sm,
            arg_contracts,
            ret_contracts,
            desc.grid,
            desc.block,
            norm_cluster,
            desc.smem_bytes,
            None,
        ) {
            return unsafe {
                make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &violation.to_string())
            };
        }
        if !abi.zeroed_ret_indices.is_empty() {
            let msg = format!(
                "Stage 4 raw FFI handler cannot pre-zero output buffers {:?}; select an overwrite kernel or use the native XLA thunk emitter",
                abi.zeroed_ret_indices
            );
            return unsafe { make_error(api, XLA_FFI_ERR_UNIMPLEMENTED, &msg) };
        }
        Some(abi)
    } else {
        if desc.entry_symbol != GEMM_BF16_LEAF_SYMBOL {
            let msg = format!(
                "unsupported leaf entry symbol {:?}: handler requires {:?}",
                desc.entry_symbol, GEMM_BF16_LEAF_SYMBOL
            );
            return unsafe { make_error(api, XLA_FFI_ERR_FAILED_PRECONDITION, &msg) };
        }
        if let Err(err) = ffi_abi::validate_gemm_descriptor_arity_and_flags(
            desc.flags,
            desc.expected_args as usize,
            desc.expected_rets as usize,
        ) {
            let msg = format!(
                "invalid GEMM descriptor flags={:#x} or arity ({}, {}): {err:?}",
                desc.flags, desc.expected_args, desc.expected_rets
            );
            return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) };
        }
        if desc.block != [GEMM_LEAF_TILE, GEMM_LEAF_TILE, 1] {
            let msg = format!(
                "unsupported leaf block {:?}: handler requires [{GEMM_LEAF_TILE}, {GEMM_LEAF_TILE}, 1]",
                desc.block
            );
            return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) };
        }
        if desc.smem_bytes < GEMM_LEAF_SMEM_BYTES {
            let msg = format!(
                "insufficient leaf shared memory {} B (requires at least {GEMM_LEAF_SMEM_BYTES} B)",
                desc.smem_bytes
            );
            return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) };
        }
        None
    };

    let mut type_id = match unsafe { ensure_state_type_id(api) } {
        Ok(tid) => tid,
        Err(err) => return err,
    };
    let Some(state_set) = (unsafe { (*api).state_set }) else {
        return unsafe { make_error(api, XLA_FFI_ERR_INTERNAL, "XLA_FFI_State_Set missing") };
    };

    let boxed = Box::into_raw(Box::new(SiteState {
        desc,
        launch_dims,
        image,
        param_bindings,
        buffer_contracts,
        formal_abi,
        xla_kernel: AtomicPtr::new(ptr::null_mut()),
    }));

    let mut set_args = XLA_FFI_State_Set_Args {
        struct_size: xla_struct_size!(XLA_FFI_State_Set_Args, state),
        extension_start: ptr::null_mut(),
        ctx: unsafe { (*frame).ctx },
        stage: XLA_FFI_STAGE_INSTANTIATE,
        type_id: &mut type_id,
        state: boxed as *mut c_void,
    };
    let err = unsafe { state_set(&mut set_args) };
    if !err.is_null() {
        // SAFETY: state ownership was not accepted by XLA, so drop it here.
        unsafe {
            drop(Box::from_raw(boxed));
        }
        return err;
    }
    ptr::null_mut()
}

unsafe fn get_site_state<'a>(
    frame: *mut XLA_FFI_CallFrame,
) -> Result<&'a SiteState, *mut XLA_FFI_Error> {
    let api = unsafe { (*frame).api };
    let mut type_id = unsafe { ensure_state_type_id(api) }?;
    let Some(state_get) = (unsafe { (*api).state_get }) else {
        return Err(unsafe { make_error(api, XLA_FFI_ERR_INTERNAL, "XLA_FFI_State_Get missing") });
    };
    let mut get_args = XLA_FFI_State_Get_Args {
        struct_size: xla_struct_size!(XLA_FFI_State_Get_Args, state),
        extension_start: ptr::null_mut(),
        ctx: unsafe { (*frame).ctx },
        stage: XLA_FFI_STAGE_INSTANTIATE,
        type_id: &mut type_id,
        state: ptr::null_mut(),
    };
    let err = unsafe { state_get(&mut get_args) };
    if !err.is_null() {
        return Err(err);
    }
    if get_args.state.is_null() {
        return Err(unsafe {
            make_error(
                api,
                XLA_FFI_ERR_FAILED_PRECONDITION,
                "rime-ffi SiteState not instantiated before execute/initialize",
            )
        });
    }
    Ok(unsafe { &*(get_args.state as *const SiteState) })
}

unsafe fn find_extension(
    frame: *mut XLA_FFI_CallFrame,
    ext_type: i64,
    expected_major: i32,
    expected_minor: i32,
) -> Result<Option<*const XLA_FFI_Extension>, *mut XLA_FFI_Error> {
    let api = unsafe { (*frame).api };
    let Some(find_fn) = (unsafe { (*api).invoke_context_find_extension }) else {
        return Ok(None);
    };
    let mut args = XLA_FFI_InvokeContext_FindExtension_Args {
        struct_size: xla_struct_size!(XLA_FFI_InvokeContext_FindExtension_Args, extension),
        extension_start: ptr::null_mut(),
        ctx: unsafe { (*frame).ctx },
        extension_type: ext_type,
        extension: ptr::null(),
    };
    let err = unsafe { find_fn(&mut args) };
    if !err.is_null() {
        // Not found / unsupported extension returns an error from FindExtension; destroy it cleanly.
        if let Some(destroy_fn) = unsafe { (*api).error_destroy } {
            #[repr(C)]
            struct DestroyArgs {
                struct_size: usize,
                extension_start: *mut XLA_FFI_InternalExtension,
                error: *mut XLA_FFI_Error,
            }
            let mut dargs = DestroyArgs {
                struct_size: std::mem::size_of::<DestroyArgs>(),
                extension_start: ptr::null_mut(),
                error: err,
            };
            unsafe { destroy_fn(&mut dargs as *mut DestroyArgs as *mut c_void) };
        }
        return Ok(None);
    }
    if args.extension.is_null() {
        return Ok(None);
    }
    let id = unsafe { (*args.extension).id };
    if ffi_abi::check_extension_version(
        id.major_version,
        id.minor_version,
        expected_major,
        expected_minor,
    )
    .is_err()
    {
        let msg = format!(
            "XLA FFI extension {ext_type} version mismatch: runtime has {}.{}, Dew requires exact {}.{}",
            id.major_version, id.minor_version, expected_major, expected_minor
        );
        return Err(unsafe { make_error(api, XLA_FFI_ERR_FAILED_PRECONDITION, &msg) });
    }
    Ok(Some(args.extension))
}

unsafe fn read_rank2_buffer_dims(buf: &XLA_FFI_Buffer, label: &str) -> Result<[i64; 2], String> {
    if buf.rank != 2 {
        return Err(format!("GEMM leaf requires rank-2 buffer {label}, got rank {}", buf.rank));
    }
    if buf.dims.is_null() {
        return Err(format!("GEMM buffer {label} has null dims pointer"));
    }
    let dims = unsafe { std::slice::from_raw_parts(buf.dims, 2) };
    Ok([dims[0], dims[1]])
}

unsafe fn extract_gemm_buffers_and_meta(
    frame: *mut XLA_FFI_CallFrame,
    state: &SiteState,
) -> Result<(*mut c_void, *mut c_void, *mut c_void, GemmLeafMeta, GemmBufferSlicePlan), String> {
    let args = unsafe { &(*frame).args };
    let rets = unsafe { &(*frame).rets };
    let expected_args = state.desc.expected_args as usize;
    let expected_rets = state.desc.expected_rets as usize;

    let required_args = ffi_abi::validate_gemm_descriptor_arity_and_flags(
        state.desc.flags,
        expected_args,
        expected_rets,
    )
    .map_err(|err| {
        format!(
            "invalid GEMM descriptor flags={:#x} or expected arity ({expected_args}, {expected_rets}): {err:?}",
            state.desc.flags
        )
    })?;
    let (n_args, n_rets) = unsafe {
        validate_callframe_buffer_tables(args, rets, required_args, 1, required_args, 1)
    }?;
    let donate = (state.desc.flags & FLAG_ACCUMULATE_INPLACE) != 0;

    let buf_a_ptr = unsafe { *args.args.add(0) as *const XLA_FFI_Buffer };
    let buf_b_ptr = unsafe { *args.args.add(1) as *const XLA_FFI_Buffer };
    let buf_c_ptr = unsafe { *rets.rets.add(0) as *const XLA_FFI_Buffer };
    if buf_a_ptr.is_null() || buf_b_ptr.is_null() || buf_c_ptr.is_null() {
        return Err("null XLA_FFI_Buffer pointer for GEMM operand/result".into());
    }
    let buf_a = unsafe { &*buf_a_ptr };
    let buf_b = unsafe { &*buf_b_ptr };
    let buf_c = unsafe { &*buf_c_ptr };

    let a_dims = unsafe { read_rank2_buffer_dims(buf_a, "A") }?;
    let b_dims = unsafe { read_rank2_buffer_dims(buf_b, "B") }?;
    let c_dims = unsafe { read_rank2_buffer_dims(buf_c, "C") }?;

    let (c_in_present, c_in_dtype, c_in_rank, c_in_dims, c_in_data_matches_c_out) = if donate {
        let buf_c_in_ptr = unsafe { *args.args.add(2) as *const XLA_FFI_Buffer };
        if buf_c_in_ptr.is_null() {
            return Err("null XLA_FFI_Buffer pointer for donated C operand".into());
        }
        let buf_c_in = unsafe { &*buf_c_in_ptr };
        let dims = unsafe { read_rank2_buffer_dims(buf_c_in, "C_in") }?;
        (
            true,
            buf_c_in.dtype,
            buf_c_in.rank,
            dims,
            buf_c_in.data == buf_c.data,
        )
    } else {
        (false, 0, 0, [0, 0], false)
    };

    let check_in = GemmBufferCheckInput {
        n_args,
        n_rets,
        expected_args,
        expected_rets,
        flags: state.desc.flags,
        a_dtype: buf_a.dtype,
        b_dtype: buf_b.dtype,
        c_dtype: buf_c.dtype,
        a_rank: buf_a.rank,
        b_rank: buf_b.rank,
        c_rank: buf_c.rank,
        a_dims,
        b_dims,
        c_dims,
        c_in_present,
        c_in_dtype,
        c_in_rank,
        c_in_dims,
        c_in_data_matches_c_out,
    };
    let geom = ffi_abi::validate_gemm_geometry(&check_in).map_err(|err| match err {
        GemmAbiError::UnsupportedFlags => {
            format!("unsupported GEMM runtime flags {:#x}", state.desc.flags)
        }
        GemmAbiError::ArityMismatch => {
            format!("invalid GEMM buffer arity ({n_args}, {n_rets})")
        }
        GemmAbiError::InvalidDtype => format!(
            "GEMM leaf requires BF16 buffers, got dtypes ({}, {}, {})",
            buf_a.dtype, buf_b.dtype, buf_c.dtype
        ),
        GemmAbiError::InvalidRank => "GEMM leaf requires rank-2 buffers".into(),
        GemmAbiError::NegativeDim => format!(
            "negative GEMM dimension in A={a_dims:?}, B={b_dims:?}, C={c_dims:?}"
        ),
        GemmAbiError::ShapeMismatch => format!(
            "GEMM shape mismatch: A={a_dims:?}, B={b_dims:?}, C={c_dims:?}"
        ),
        GemmAbiError::MissingDonatedOperand => {
            "in-place accumulate flag set without donated C operand".into()
        }
        GemmAbiError::DonatedMetadataMismatch => {
            "donated C operand dtype/rank/dims mismatch output C".into()
        }
        GemmAbiError::DonatedNotAliased => {
            "donated in-place output buffer is not aliased by XLA".into()
        }
        _ => format!("invalid GEMM ABI geometry: {err:?}"),
    })?;

    // Shared verified nonempty-pointer, 2-byte alignment, byte-span, and A/B-vs-C disjointness
    // check enforced before BOTH CUDA (EXECUTE/RECORD) and CPU execution.
    let plan = ffi_abi::validate_gemm_buffer_slices(
        &geom,
        buf_a.data as usize,
        buf_b.data as usize,
        buf_c.data as usize,
    )
    .map_err(|err| format!("invalid GEMM buffer pointers/slices: {err:?}"))?;

    if donate {
        DONATED_ALIAS_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    let meta = GemmLeafMeta {
        m: geom.m,
        n: geom.n,
        k: geom.k,
        lda: geom.lda,
        ldb: geom.ldb,
        ldc: geom.ldc,
        flags: geom.flags,
        _pad: [0; 3],
    };

    Ok((buf_a.data, buf_b.data, buf_c.data, meta, plan))
}

unsafe fn validate_xla_buffer_against_contract(
    buf_ptr: *const XLA_FFI_Buffer,
    contract: &BufferContract,
    kind: &str,
    index: usize,
) -> Result<*mut c_void, String> {
    if buf_ptr.is_null() {
        return Err(format!("null XLA FFI {kind} buffer pointer at index {index}"));
    }
    let buf = unsafe { &*buf_ptr };
    if !buffer_dtype_matches_xla(contract.dtype, buf.dtype) {
        return Err(format!(
            "XLA FFI {kind}[{index}] dtype mismatch: runtime XLA dtype {}, contract expects {:?}",
            buf.dtype, contract.dtype
        ));
    }
    if buf.rank != contract.rank as i64 {
        return Err(format!(
            "XLA FFI {kind}[{index}] rank mismatch: runtime rank {}, contract expects {}",
            buf.rank, contract.rank
        ));
    }
    let rank = contract.rank as usize;
    let dims: &[i64] = if rank > 0 {
        if buf.dims.is_null() {
            return Err(format!("null XLA FFI {kind}[{index}] dims pointer for rank {rank}"));
        }
        unsafe { std::slice::from_raw_parts(buf.dims, rank) }
    } else {
        &[]
    };
    if !ffi_abi::validate_ffi_buffer_contract_dims(buf.rank, contract.rank, dims, &contract.dims) {
        return Err(format!(
            "XLA FFI {kind}[{index}] dims mismatch: runtime {dims:?}, contract expects {:?}",
            &contract.dims[..rank]
        ));
    }
    let byte_len = contract
        .checked_byte_len()
        .ok_or_else(|| format!("XLA FFI {kind}[{index}] contract byte length overflow"))?;
    if byte_len > 0 && buf.data.is_null() {
        return Err(format!(
            "null XLA FFI {kind}[{index}] data pointer for non-empty buffer ({byte_len} B)"
        ));
    }
    Ok(buf.data)
}

/// Shared Verus-backed validation of `XLA_FFI_Args` / `XLA_FFI_Rets` counts, non-null pointer &
/// type-tag tables, byte extents, and `XLA_FFI_{ARG,RET}_BUFFER` tags across both legacy and
/// Stage 4 dispatch before casting any table entry to `*const XLA_FFI_Buffer`.
unsafe fn validate_callframe_buffer_tables(
    args: &XLA_FFI_Args,
    rets: &XLA_FFI_Rets,
    expected_args: usize,
    expected_rets: usize,
    arg_contracts_len: usize,
    ret_contracts_len: usize,
) -> Result<(usize, usize), String> {
    let Some((n_args, n_rets)) = ffi_abi::validate_ffi_callframe_arity_and_tables(
        args.size,
        rets.size,
        expected_args,
        expected_rets,
        arg_contracts_len,
        ret_contracts_len,
        !args.args.is_null(),
        !args.types.is_null(),
        !rets.rets.is_null(),
        !rets.types.is_null(),
        std::mem::size_of::<*mut c_void>(),
        std::mem::size_of::<i32>(),
    ) else {
        return Err(format!(
            "XLA FFI callframe buffer arity/table mismatch: got ({} args, {} rets), expected ({expected_args}, {expected_rets})",
            args.size, rets.size
        ));
    };
    if n_args > 0 {
        let arg_tags = unsafe { std::slice::from_raw_parts(args.types, n_args) };
        if !ffi_abi::validate_ffi_buffer_tags(arg_tags, XLA_FFI_ARG_BUFFER) {
            return Err("XLA FFI arg entry does not carry XLA_FFI_ARG_BUFFER tag".into());
        }
    }
    if n_rets > 0 {
        let ret_tags = unsafe { std::slice::from_raw_parts(rets.types, n_rets) };
        if !ffi_abi::validate_ffi_buffer_tags(ret_tags, XLA_FFI_RET_BUFFER) {
            return Err("XLA FFI ret entry does not carry XLA_FFI_RET_BUFFER tag".into());
        }
    }
    Ok((n_args, n_rets))
}

unsafe fn extract_validated_buffer_ptrs(
    frame: *mut XLA_FFI_CallFrame,
    state: &SiteState,
    arg_contracts: &[BufferContract],
    ret_contracts: &[BufferContract],
) -> Result<(Vec<*mut c_void>, Vec<*mut c_void>), String> {
    let args = unsafe { &(*frame).args };
    let rets = unsafe { &(*frame).rets };
    let expected_args = state.desc.expected_args as usize;
    let expected_rets = state.desc.expected_rets as usize;
    let (n_args, n_rets) = unsafe {
        validate_callframe_buffer_tables(
            args,
            rets,
            expected_args,
            expected_rets,
            arg_contracts.len(),
            ret_contracts.len(),
        )
    }?;
    let mut arg_ptrs = Vec::with_capacity(n_args);
    for (i, contract) in arg_contracts.iter().enumerate() {
        let buf_ptr = unsafe { *args.args.add(i) } as *const XLA_FFI_Buffer;
        arg_ptrs.push(unsafe {
            validate_xla_buffer_against_contract(buf_ptr, contract, "arg", i)
        }?);
    }
    let mut ret_ptrs = Vec::with_capacity(n_rets);
    for (i, contract) in ret_contracts.iter().enumerate() {
        let buf_ptr = unsafe { *rets.rets.add(i) } as *const XLA_FFI_Buffer;
        ret_ptrs.push(unsafe {
            validate_xla_buffer_against_contract(buf_ptr, contract, "ret", i)
        }?);
    }
    Ok((arg_ptrs, ret_ptrs))
}

/// Owned launch-argument backing storage keeping host-value pointers (128B TMA descriptors or
/// inline `GemmLeafMeta`) valid and aligned across `EXECUTE` and `RECORD` (`CREATE` / `UPDATE`).
enum OwnedLaunchArgs {
    Stage4(EncodedKernelArgs),
    LegacyLeaf {
        ptr_a: *const c_void,
        ptr_b: *const c_void,
        ptr_c: *const c_void,
        meta: GemmLeafMeta,
    },
}

/// Zero-clone lifetime-bound `XLA_FFI_KernelArg` table tied to `OwnedLaunchArgs` so host-value
/// pointers (`RawTensorMap`, scalars, `GemmLeafMeta`) cannot outlive their owning storage.
enum BorrowedLaunchArgs<'a> {
    Stage4(crate::tma_encode::BorrowedKernelArgs<'a>),
    LegacyLeaf {
        args: [XLA_FFI_KernelArg; 4],
        _owner: std::marker::PhantomData<&'a OwnedLaunchArgs>,
    },
}

impl BorrowedLaunchArgs<'_> {
    #[inline]
    fn as_ptr(&self) -> *const XLA_FFI_KernelArg {
        match self {
            Self::Stage4(k) => k.as_ptr(),
            Self::LegacyLeaf { args, .. } => args.as_ptr(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Stage4(k) => k.len(),
            Self::LegacyLeaf { args, .. } => args.len(),
        }
    }
}

impl OwnedLaunchArgs {
    unsafe fn build(
        frame: *mut XLA_FFI_CallFrame,
        state: &SiteState,
    ) -> Result<Self, String> {
        if let Some(ref bindings) = state.param_bindings {
            let Some((ref arg_contracts, ref ret_contracts)) = state.buffer_contracts else {
                return Err("missing Stage 4 buffer contracts in SiteState".into());
            };
            let (arg_ptrs, ret_ptrs) = unsafe {
                extract_validated_buffer_ptrs(frame, state, arg_contracts, ret_contracts)
            }?;
            if let Some(ref abi) = state.formal_abi {
                let arg_addrs: Vec<usize> = arg_ptrs.iter().map(|&p| p as usize).collect();
                let ret_addrs: Vec<usize> = ret_ptrs.iter().map(|&p| p as usize).collect();
                validate_runtime_buffers(
                    abi,
                    &arg_addrs,
                    arg_contracts,
                    &ret_addrs,
                    ret_contracts,
                )?;
            }
            let encoded = unsafe {
                EncodedKernelArgs::encode(bindings, state.desc.target_sm, &arg_ptrs, &ret_ptrs)
            }
            .map_err(|e| e.to_string())?;
            Ok(Self::Stage4(encoded))
        } else {
            let (ptr_a, ptr_b, ptr_c, meta, _plan) =
                unsafe { extract_gemm_buffers_and_meta(frame, state) }?;
            Ok(Self::LegacyLeaf {
                ptr_a: ptr_a as *const c_void,
                ptr_b: ptr_b as *const c_void,
                ptr_c: ptr_c as *const c_void,
                meta,
            })
        }
    }

    fn as_kernel_args(&self) -> BorrowedLaunchArgs<'_> {
        match self {
            Self::Stage4(enc) => BorrowedLaunchArgs::Stage4(enc.kernel_args()),
            Self::LegacyLeaf {
                ptr_a,
                ptr_b,
                ptr_c,
                meta,
            } => BorrowedLaunchArgs::LegacyLeaf {
                args: [
                    XLA_FFI_KernelArg {
                        arg_address: *ptr_a,
                        size: 0,
                        arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                    },
                    XLA_FFI_KernelArg {
                        arg_address: *ptr_b,
                        size: 0,
                        arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                    },
                    XLA_FFI_KernelArg {
                        arg_address: *ptr_c,
                        size: 0,
                        arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                    },
                    XLA_FFI_KernelArg {
                        arg_address: (meta as *const GemmLeafMeta) as *const c_void,
                        size: std::mem::size_of::<GemmLeafMeta>() as i64,
                        arg_type: XLA_FFI_KERNEL_ARG_HOST_VALUE,
                    },
                ],
                _owner: std::marker::PhantomData,
            },
        }
    }
}

/// CUDA XLA FFI v0.5 handler bundle (`INSTANTIATE`, `PREPARE`, `INITIALIZE`, `EXECUTE`, `RECORD`).
///
/// # Safety
/// `frame` must be a valid, non-null `XLA_FFI_CallFrame` constructed by XLA FFI v0.5 whose
/// `api`, arguments, results, attributes, and execution context obey the XLA FFI ABI contract.
pub unsafe extern "C" fn rime_cuda_handler(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    if frame.is_null() {
        return ptr::null_mut();
    }
    match ffi_abi::catch_unwind_draining(frame, |f| unsafe { rime_cuda_handler_inner(f) }) {
        Ok(err) => err,
        Err(_) => {
            let api = unsafe { (*frame).api };
            unsafe { make_static_error(api, XLA_FFI_ERR_INTERNAL, c"internal panic in rime_cuda_handler") }
        }
    }
}

unsafe fn rime_cuda_handler_inner(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    let traits =
        XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE | XLA_FFI_HANDLER_TRAITS_INSTANTIATE_CONCURRENTLY;
    if unsafe { handle_metadata_probe(frame, traits) } {
        return ptr::null_mut();
    }

    let api = unsafe { (*frame).api };
    let stage = unsafe { (*frame).stage };

    match stage {
        XLA_FFI_STAGE_INSTANTIATE => unsafe { instantiate_common(frame) },
        XLA_FFI_STAGE_PREPARE => ptr::null_mut(),
        XLA_FFI_STAGE_INITIALIZE => {
            INITIALIZE_CALLS.fetch_add(1, Ordering::Relaxed);
            let state = match unsafe { get_site_state(frame) } {
                Ok(s) => s,
                Err(err) => return err,
            };
            let ext_ptr = match unsafe {
                find_extension(
                    frame,
                    XLA_FFI_EXTENSION_KERNEL_REGISTRY,
                    XLA_FFI_EXTENSION_KERNEL_REGISTRY_MAJOR,
                    XLA_FFI_EXTENSION_KERNEL_REGISTRY_MINOR,
                )
            } {
                Ok(Some(p)) => p as *const XLA_FFI_KernelRegistry_Extension,
                Ok(None) => {
                    return unsafe {
                        make_error(
                            api,
                            XLA_FFI_ERR_UNIMPLEMENTED,
                            "pinned XLA CUDA plugin does not expose XLA_FFI_Extension_KernelRegistry (130) v0.6",
                        )
                    };
                }
                Err(err) => return err,
            };

            KERNEL_REGISTRY_FOUND.store(true, Ordering::Relaxed);
            let reg_api = unsafe { (*ext_ptr).api };
            if reg_api.is_null() {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "KernelRegistry::api is null")
                };
            }
            let Some(reg_fn) = (unsafe { (*reg_api).register_kernel }) else {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "KernelRegistry::register_kernel is null")
                };
            };

            let spec = XLA_FFI_KernelSpec {
                struct_size: xla_struct_size!(XLA_FFI_KernelSpec, format),
                extension_start: ptr::null_mut(),
                name: XLA_FFI_ByteSpan {
                    ptr: state.image.record.entry_symbol.as_ptr().cast::<c_char>(),
                    len: state.image.record.entry_symbol.len(),
                },
                data: state.image.cubin.as_ptr() as *const c_void,
                size: state.image.cubin.len(),
                format: XLA_FFI_SOURCE_FORMAT_CUBIN,
            };
            let mut result = XLA_FFI_KernelRegistry_Register_Result {
                struct_size: xla_struct_size!(
                    XLA_FFI_KernelRegistry_Register_Result,
                    already_loaded
                ),
                extension_start: ptr::null_mut(),
                kernel: ptr::null(),
                already_loaded: 0,
            };
            let cached = state.xla_kernel.load(Ordering::Acquire) as *const XLA_FFI_Kernel;
            let mut reg_args = XLA_FFI_KernelRegistry_Register_Args {
                struct_size: xla_struct_size!(XLA_FFI_KernelRegistry_Register_Args, result),
                extension_start: ptr::null_mut(),
                state: unsafe { (*ext_ptr).state },
                kernel_spec: &spec,
                uses_pdl: i32::from(state.image.record.uses_pdl),
                required_features: state.image.record.required_features,
                existing_kernel: cached,
                result: &mut result,
            };
            let err = unsafe { reg_fn(&mut reg_args) };
            if !err.is_null() {
                return err;
            }
            if result.already_loaded != 0 {
                ALREADY_LOADED_HITS.fetch_add(1, Ordering::Relaxed);
            }
            if cached.is_null() && !result.kernel.is_null() {
                state
                    .xla_kernel
                    .store(result.kernel as *mut XLA_FFI_Kernel, Ordering::Release);
            }
            ptr::null_mut()
        }
        XLA_FFI_STAGE_EXECUTE => {
            EXECUTE_CALLS.fetch_add(1, Ordering::Relaxed);
            let state = match unsafe { get_site_state(frame) } {
                Ok(s) => s,
                Err(err) => return err,
            };
            let kernel = state.xla_kernel.load(Ordering::Acquire) as *const XLA_FFI_Kernel;
            if kernel.is_null() {
                return unsafe {
                    make_error(
                        api,
                        XLA_FFI_ERR_FAILED_PRECONDITION,
                        "kernel handle not registered in INITIALIZE before EXECUTE",
                    )
                };
            }
            let owned_args = match unsafe { OwnedLaunchArgs::build(frame, state) } {
                Ok(v) => v,
                Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
            };

            let ext_ptr = match unsafe {
                find_extension(
                    frame,
                    XLA_FFI_EXTENSION_KERNEL_REGISTRY,
                    XLA_FFI_EXTENSION_KERNEL_REGISTRY_MAJOR,
                    XLA_FFI_EXTENSION_KERNEL_REGISTRY_MINOR,
                )
            } {
                Ok(Some(p)) => p as *const XLA_FFI_KernelRegistry_Extension,
                Ok(None) => {
                    return unsafe {
                        make_error(
                            api,
                            XLA_FFI_ERR_UNIMPLEMENTED,
                            "XLA_FFI_Extension_KernelRegistry v0.6 unavailable in EXECUTE",
                        )
                    };
                }
                Err(err) => return err,
            };

            let reg_api = unsafe { (*ext_ptr).api };
            if reg_api.is_null() {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "KernelRegistry::api is null")
                };
            }
            let Some(launch_fn) = (unsafe { (*reg_api).launch_kernel }) else {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "KernelRegistry::launch_kernel is null")
                };
            };

            let kargs_vec = owned_args.as_kernel_args();
            let kargs = XLA_FFI_KernelArgs {
                args: kargs_vec.as_ptr(),
                num_args: kargs_vec.len() as i64,
            };
            let params = XLA_FFI_KernelLaunchParams {
                struct_size: xla_struct_size!(XLA_FFI_KernelLaunchParams, args),
                extension_start: ptr::null_mut(),
                launch_dims: state.launch_dims,
                shared_mem_bytes: state.desc.smem_bytes,
                args: &kargs,
            };
            let mut launch_args = XLA_FFI_KernelRegistry_Launch_Args {
                struct_size: xla_struct_size!(XLA_FFI_KernelRegistry_Launch_Args, launch_params),
                extension_start: ptr::null_mut(),
                state: unsafe { (*ext_ptr).state },
                kernel,
                launch_params: &params,
            };
            unsafe { launch_fn(&mut launch_args) }
        }
        XLA_FFI_STAGE_RECORD => {
            RECORD_CALLS.fetch_add(1, Ordering::Relaxed);
            let state = match unsafe { get_site_state(frame) } {
                Ok(s) => s,
                Err(err) => return err,
            };
            let kernel = state.xla_kernel.load(Ordering::Acquire) as *const XLA_FFI_Kernel;
            if kernel.is_null() {
                return unsafe {
                    make_error(
                        api,
                        XLA_FFI_ERR_FAILED_PRECONDITION,
                        "kernel handle not registered before RECORD",
                    )
                };
            }
            let owned_args = match unsafe { OwnedLaunchArgs::build(frame, state) } {
                Ok(v) => v,
                Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
            };
            let ext_ptr = match unsafe {
                find_extension(
                    frame,
                    XLA_FFI_EXTENSION_RECORD,
                    XLA_FFI_EXTENSION_RECORD_MAJOR,
                    XLA_FFI_EXTENSION_RECORD_MINOR,
                )
            } {
                Ok(Some(p)) => p as *const XLA_FFI_Record_Extension,
                Ok(None) => {
                    return unsafe {
                        make_error(
                            api,
                            XLA_FFI_ERR_UNIMPLEMENTED,
                            "XLA_FFI_Extension_Record (128) v0.7 unavailable in RECORD",
                        )
                    };
                }
                Err(err) => return err,
            };
            RECORD_FOUND.store(true, Ordering::Relaxed);
            let rframe = unsafe { (*ext_ptr).record_frame };
            if rframe.is_null() {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "RecordExtension::record_frame is null")
                };
            }
            let rapi = unsafe { (*rframe).api };
            if rapi.is_null() {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "RecordFrame::api is null")
                };
            }
            let rctx = unsafe { (*rframe).record_ctx };
            let action = unsafe { (*rframe).action };

            let kargs_vec = owned_args.as_kernel_args();
            let kargs = XLA_FFI_KernelArgs {
                args: kargs_vec.as_ptr(),
                num_args: kargs_vec.len() as i64,
            };

            match ffi_abi::validate_record_action(action) {
                Ok(RecordActionKind::Create) => {
                    RECORD_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
                    let Some(create_fn) = (unsafe { (*rapi).create_launch }) else {
                        return unsafe {
                            make_error(api, XLA_FFI_ERR_INTERNAL, "RecordApi::create_launch is null")
                        };
                    };
                    let commands = unsafe { (*rframe).commands };
                    let num_commands = unsafe { (*rframe).num_commands };
                    let max_commands = unsafe { (*rframe).max_commands };
                    let current_count = if num_commands.is_null() {
                        -1
                    } else {
                        unsafe { *num_commands }
                    };
                    let Ok((slot_idx, next_count)) = ffi_abi::validate_record_create_slot(
                        !commands.is_null(),
                        !num_commands.is_null(),
                        current_count,
                        max_commands,
                        std::mem::size_of::<*const XLA_FFI_Command>(),
                    ) else {
                        return unsafe {
                            make_error(
                                api,
                                XLA_FFI_ERR_INTERNAL,
                                "RecordFrame command storage missing or invalid single-command state before create_launch",
                            )
                        };
                    };
                    let rk = XLA_FFI_RecordKernel {
                        struct_size: xla_struct_size!(XLA_FFI_RecordKernel, kernel),
                        extension_start: ptr::null_mut(),
                        kernel,
                    };
                    let params = XLA_FFI_KernelLaunchParams {
                        struct_size: xla_struct_size!(XLA_FFI_KernelLaunchParams, args),
                        extension_start: ptr::null_mut(),
                        launch_dims: state.launch_dims,
                        shared_mem_bytes: state.desc.smem_bytes,
                        args: &kargs,
                    };
                    let mut out_cmd: *const XLA_FFI_Command = ptr::null();
                    let err =
                        unsafe { create_fn(rctx, &rk, &params, ptr::null(), 0, &mut out_cmd) };
                    if !err.is_null() {
                        return err;
                    }
                    if out_cmd.is_null() {
                        return unsafe {
                            make_error(
                                api,
                                XLA_FFI_ERR_INTERNAL,
                                "RecordApi::create_launch returned null command",
                            )
                        };
                    }
                    unsafe {
                        *commands.add(slot_idx) = out_cmd;
                        *num_commands = next_count;
                    }
                    ptr::null_mut()
                }
                Ok(RecordActionKind::Update) => {
                    RECORD_UPDATE_CALLS.fetch_add(1, Ordering::Relaxed);
                    let Some(update_fn) = (unsafe { (*rapi).update_launch }) else {
                        return unsafe {
                            make_error(api, XLA_FFI_ERR_INTERNAL, "RecordApi::update_launch is null")
                        };
                    };
                    let commands = unsafe { (*rframe).commands };
                    let num_commands = unsafe { (*rframe).num_commands };
                    let max_commands = unsafe { (*rframe).max_commands };
                    let current_count = if num_commands.is_null() {
                        0
                    } else {
                        unsafe { *num_commands }
                    };
                    let Ok(slot_idx) = ffi_abi::validate_record_update_slot(
                        !commands.is_null(),
                        !num_commands.is_null(),
                        current_count,
                        max_commands,
                        std::mem::size_of::<*const XLA_FFI_Command>(),
                    ) else {
                        return unsafe {
                            make_error(
                                api,
                                XLA_FFI_ERR_FAILED_PRECONDITION,
                                "RecordAction_Update requires exactly one prior recorded command in RecordFrame",
                            )
                        };
                    };
                    let cmd = unsafe { *commands.add(slot_idx) };
                    if cmd.is_null() {
                        return unsafe {
                            make_error(
                                api,
                                XLA_FFI_ERR_FAILED_PRECONDITION,
                                "RecordAction_Update found null recorded command[0]",
                            )
                        };
                    }
                    unsafe { update_fn(rctx, cmd, &kargs) }
                }
                Err(_) => unsafe {
                    make_error(
                        api,
                        XLA_FFI_ERR_UNIMPLEMENTED,
                        &format!("unexpected XLA FFI RecordAction {action}"),
                    )
                },
            }
        }
        other => unsafe {
            make_error(
                api,
                XLA_FFI_ERR_UNIMPLEMENTED,
                &format!("unexpected XLA FFI stage {other}"),
            )
        },
    }
}

/// CPU ABI verification XLA FFI v0.5 handler: exercises the exact same `LaunchDescriptor`,
/// `INSTANTIATE` image-digest + ELF64 CUBIN verification, `SiteState` lifecycle, buffer
/// donation aliasing check (`rets[0].data == args[2].data`), and transposed layout indexing
/// directly on CPU workers (distinct from real GPU CUBIN execution).
///
/// # Safety
/// `frame` must be a valid, non-null `XLA_FFI_CallFrame` constructed by XLA FFI v0.5 whose
/// `api`, arguments, results, attributes, and execution context obey the XLA FFI ABI contract.
pub unsafe extern "C" fn rime_cpu_abi_handler(
    frame: *mut XLA_FFI_CallFrame,
) -> *mut XLA_FFI_Error {
    if frame.is_null() {
        return ptr::null_mut();
    }
    match ffi_abi::catch_unwind_draining(frame, |f| unsafe { rime_cpu_abi_handler_inner(f) }) {
        Ok(err) => err,
        Err(_) => {
            let api = unsafe { (*frame).api };
            unsafe {
                make_static_error(api, XLA_FFI_ERR_INTERNAL, c"internal panic in rime_cpu_abi_handler")
            }
        }
    }
}

unsafe fn rime_cpu_abi_handler_inner(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    let traits = XLA_FFI_HANDLER_TRAITS_INSTANTIATE_CONCURRENTLY;
    if unsafe { handle_metadata_probe(frame, traits) } {
        return ptr::null_mut();
    }
    let api = unsafe { (*frame).api };
    match unsafe { (*frame).stage } {
        XLA_FFI_STAGE_INSTANTIATE => unsafe { instantiate_common(frame) },
        XLA_FFI_STAGE_PREPARE | XLA_FFI_STAGE_INITIALIZE => {
            INITIALIZE_CALLS.fetch_add(1, Ordering::Relaxed);
            ptr::null_mut()
        }
        XLA_FFI_STAGE_EXECUTE => {
            EXECUTE_CALLS.fetch_add(1, Ordering::Relaxed);
            let state = match unsafe { get_site_state(frame) } {
                Ok(s) => s,
                Err(err) => return err,
            };
            let (ptr_a, ptr_b, ptr_c, meta, plan) =
                match unsafe { extract_gemm_buffers_and_meta(frame, state) } {
                    Ok(v) => v,
                    Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
                };

            let trans_a = (meta.flags & FLAG_TRANSPOSE_A) != 0;
            let trans_b = (meta.flags & FLAG_TRANSPOSE_B) != 0;
            let accumulate = (meta.flags & FLAG_ACCUMULATE_INPLACE) != 0;

            // SAFETY: `plan` proved non-nullness + 2-byte alignment + `<= isize::MAX` byte length
            // for every non-empty buffer and strict byte-range disjointness between writable `C`
            // and inputs `A`/`B`. Non-donated XLA result buffers may be uninitialized, so `C` is
            // viewed as `&mut [MaybeUninit<u16>]` and only read via `assume_init` on verified
            // donation (`accumulate`). Empty buffers use `&[]`/`&mut []` to avoid null-slice UB.
            let a = if plan.a_len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr_a as *const u16, plan.a_len) }
            };
            let b = if plan.b_len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(ptr_b as *const u16, plan.b_len) }
            };
            let c: &mut [MaybeUninit<u16>] = if plan.c_len == 0 {
                &mut []
            } else {
                unsafe {
                    std::slice::from_raw_parts_mut(ptr_c as *mut MaybeUninit<u16>, plan.c_len)
                }
            };

            for row in 0..plan.m {
                for col in 0..plan.n {
                    let mut acc = 0.0f32;
                    for kk in 0..plan.k {
                        let a_idx = ffi_abi::gemm_a_index(row, kk, plan.m, plan.k, trans_a);
                        let b_idx = ffi_abi::gemm_b_index(kk, col, plan.k, plan.n, trans_b);
                        acc += bf16_to_f32(a[a_idx]) * bf16_to_f32(b[b_idx]);
                    }
                    let c_idx = ffi_abi::gemm_c_index(row, col, plan.m, plan.n);
                    if accumulate {
                        // SAFETY: Verified in-place donation (`FLAG_ACCUMULATE_INPLACE` with
                        // `buf_c_in.data == buf_c.data`) guarantees `C` was passed initialized.
                        acc += bf16_to_f32(unsafe { c[c_idx].assume_init() });
                    }
                    c[c_idx].write(f32_to_bf16_rn(acc));
                }
            }
            ptr::null_mut()
        }
        other => unsafe {
            make_error(
                api,
                XLA_FFI_ERR_UNIMPLEMENTED,
                &format!("unexpected CPU ABI stage {other}"),
            )
        },
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// IEEE round-to-nearest-even `f32 -> bf16`.
#[inline]
fn f32_to_bf16_rn(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::tests::minimal_elf_cubin_for_symbol;
    use rime_facts::TargetSm;

    fn sample_site_state(grid: [u32; 3], flags: u32) -> SiteState {
        let cubin = minimal_elf_cubin_for_symbol(GEMM_BF16_LEAF_SYMBOL);
        let image = Arc::new(ImageEntry::new(
            cubin,
            [0x11; 32],
            TargetSm::Sm90a,
            GEMM_BF16_LEAF_SYMBOL.into(),
            GEMM_LEAF_SMEM_BYTES,
            false,
            0,
            32,
            0,
        ));
        let digest = image.record.image_digest;
        let desc = LaunchDescriptor {
            abi_version: crate::bundle::LAUNCH_ABI_VERSION,
            image_digest: digest,
            recipe_key: [0x11; 32],
            target_sm: TargetSm::Sm90a,
            entry_symbol: GEMM_BF16_LEAF_SYMBOL.into(),
            grid,
            block: [GEMM_LEAF_TILE, GEMM_LEAF_TILE, 1],
            cluster: [0, 0, 0],
            smem_bytes: GEMM_LEAF_SMEM_BYTES,
            flags,
            expected_args: 2,
            expected_rets: 1,
        };
        let launch_dims = validate_launch_dims(&desc).unwrap_or(XLA_FFI_LaunchDims {
            grid: XLA_FFI_Dim3 { x: 0, y: 0, z: 0 },
            block: XLA_FFI_Dim3 { x: 0, y: 0, z: 0 },
            cluster: XLA_FFI_Dim3 { x: 0, y: 0, z: 0 },
        });
        SiteState {
            desc,
            launch_dims,
            image,
            param_bindings: None,
            buffer_contracts: None,
            formal_abi: None,
            xla_kernel: AtomicPtr::new(ptr::null_mut()),
        }
    }

    fn make_buffer(data: *mut c_void, dims: &mut [i64; 2]) -> XLA_FFI_Buffer {
        XLA_FFI_Buffer {
            struct_size: std::mem::size_of::<XLA_FFI_Buffer>(),
            extension_start: ptr::null_mut(),
            dtype: XLA_FFI_DTYPE_BF16,
            data,
            rank: 2,
            dims: dims.as_mut_ptr(),
        }
    }

    #[test]
    fn extract_gemm_meta_preserves_64bit_k_at_u32_max_and_2_pow_32_without_truncation() {
        let state = sample_site_state([1, 1, 1], 0);
        // Synthetic non-overlapping 64-bit GPU device addresses (256 TiB apart, never dereferenced).
        let dev_a = ptr::without_provenance_mut::<c_void>(0x0001_0000_0000_0000);
        let dev_b = ptr::without_provenance_mut::<c_void>(0x0002_0000_0000_0000);
        let dev_c = ptr::without_provenance_mut::<c_void>(0x0003_0000_0000_0000);
        for k_dim in [i64::from(u32::MAX), 1i64 << 32, (1i64 << 32) + 7] {
            let mut a_dims = [1i64, k_dim];
            let mut b_dims = [k_dim, 1i64];
            let mut c_dims = [1i64, 1i64];
            let mut ba = make_buffer(dev_a, &mut a_dims);
            let mut bb = make_buffer(dev_b, &mut b_dims);
            let mut bc = make_buffer(dev_c, &mut c_dims);
            let mut arg_types = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
            let mut arg_ptrs = [
                (&mut ba as *mut XLA_FFI_Buffer).cast::<c_void>(),
                (&mut bb as *mut XLA_FFI_Buffer).cast::<c_void>(),
            ];
            let mut ret_types = [XLA_FFI_RET_BUFFER];
            let mut ret_ptrs = [(&mut bc as *mut XLA_FFI_Buffer).cast::<c_void>()];
            let mut frame = XLA_FFI_CallFrame {
                struct_size: std::mem::size_of::<XLA_FFI_CallFrame>(),
                extension_start: ptr::null_mut(),
                api: ptr::null(),
                ctx: ptr::null_mut(),
                stage: XLA_FFI_STAGE_EXECUTE,
                args: XLA_FFI_Args {
                    struct_size: std::mem::size_of::<XLA_FFI_Args>(),
                    extension_start: ptr::null_mut(),
                    size: 2,
                    types: arg_types.as_mut_ptr(),
                    args: arg_ptrs.as_mut_ptr(),
                },
                rets: XLA_FFI_Rets {
                    struct_size: std::mem::size_of::<XLA_FFI_Rets>(),
                    extension_start: ptr::null_mut(),
                    size: 1,
                    types: ret_types.as_mut_ptr(),
                    rets: ret_ptrs.as_mut_ptr(),
                },
                attrs: XLA_FFI_Attrs {
                    struct_size: std::mem::size_of::<XLA_FFI_Attrs>(),
                    extension_start: ptr::null_mut(),
                    size: 0,
                    types: ptr::null_mut(),
                    names: ptr::null_mut(),
                    attrs: ptr::null_mut(),
                },
                future: ptr::null_mut(),
            };
            let (_, _, _, meta, _) =
                unsafe { extract_gemm_buffers_and_meta(&mut frame, &state) }.unwrap();
            assert_eq!(meta.m, 1);
            assert_eq!(meta.n, 1);
            assert_eq!(meta.k, k_dim as u64);
            assert_eq!(meta.lda, k_dim as u64);
            assert_eq!(meta.ldb, 1);
            assert_eq!(meta.ldc, 1);
        }

        // Mismatch where A[1] = 2^32 vs B[0] = 0 (equal modulo 2^32!) MUST be rejected.
        let mut a_dims = [1i64, 1i64 << 32];
        let mut b_dims = [0i64, 1i64];
        let mut c_dims = [1i64, 1i64];
        let mut ba = make_buffer(dev_a, &mut a_dims);
        let mut bb = make_buffer(dev_b, &mut b_dims);
        let mut bc = make_buffer(dev_c, &mut c_dims);
        let mut arg_types = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
        let mut arg_ptrs = [
            (&mut ba as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut ret_types = [XLA_FFI_RET_BUFFER];
        let mut ret_ptrs = [(&mut bc as *mut XLA_FFI_Buffer).cast::<c_void>()];
        let mut frame = XLA_FFI_CallFrame {
            struct_size: std::mem::size_of::<XLA_FFI_CallFrame>(),
            extension_start: ptr::null_mut(),
            api: ptr::null(),
            ctx: ptr::null_mut(),
            stage: XLA_FFI_STAGE_EXECUTE,
            args: XLA_FFI_Args {
                struct_size: std::mem::size_of::<XLA_FFI_Args>(),
                extension_start: ptr::null_mut(),
                size: 2,
                types: arg_types.as_mut_ptr(),
                args: arg_ptrs.as_mut_ptr(),
            },
            rets: XLA_FFI_Rets {
                struct_size: std::mem::size_of::<XLA_FFI_Rets>(),
                extension_start: ptr::null_mut(),
                size: 1,
                types: ret_types.as_mut_ptr(),
                rets: ret_ptrs.as_mut_ptr(),
            },
            attrs: XLA_FFI_Attrs {
                struct_size: std::mem::size_of::<XLA_FFI_Attrs>(),
                extension_start: ptr::null_mut(),
                size: 0,
                types: ptr::null_mut(),
                names: ptr::null_mut(),
                attrs: ptr::null_mut(),
            },
            future: ptr::null_mut(),
        };
        assert!(unsafe { extract_gemm_buffers_and_meta(&mut frame, &state) }.is_err());
    }

    #[test]
    fn launch_dims_validate_cuda_grid_limits_and_allow_grid_stride_skinny_matrices() {
        // Skinny M = 1_048_561, N = 1, K = 1 maps to legal grid [1, 65_535, 1] and passes FFI check.
        let skinny_grid = [1, CUDA_MAX_GRID_Y, 1];
        let skinny_state = sample_site_state(skinny_grid, 0);
        let dims = validate_launch_dims(&skinny_state.desc).expect("legal skinny grid");
        assert_eq!(dims.grid.x, 1);
        assert_eq!(dims.grid.y, 65_535);
        assert_eq!(dims.grid.z, 1);

        let dev_a = ptr::without_provenance_mut::<c_void>(0x0001_0000_0000_0000);
        let dev_b = ptr::without_provenance_mut::<c_void>(0x0002_0000_0000_0000);
        let dev_c = ptr::without_provenance_mut::<c_void>(0x0003_0000_0000_0000);
        let mut a_dims = [1_048_561i64, 1i64];
        let mut b_dims = [1i64, 1i64];
        let mut c_dims = [1_048_561i64, 1i64];
        let mut ba = make_buffer(dev_a, &mut a_dims);
        let mut bb = make_buffer(dev_b, &mut b_dims);
        let mut bc = make_buffer(dev_c, &mut c_dims);
        let mut arg_types = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
        let mut arg_ptrs = [
            (&mut ba as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut ret_types = [XLA_FFI_RET_BUFFER];
        let mut ret_ptrs = [(&mut bc as *mut XLA_FFI_Buffer).cast::<c_void>()];
        let mut frame = XLA_FFI_CallFrame {
            struct_size: std::mem::size_of::<XLA_FFI_CallFrame>(),
            extension_start: ptr::null_mut(),
            api: ptr::null(),
            ctx: ptr::null_mut(),
            stage: XLA_FFI_STAGE_EXECUTE,
            args: XLA_FFI_Args {
                struct_size: std::mem::size_of::<XLA_FFI_Args>(),
                extension_start: ptr::null_mut(),
                size: 2,
                types: arg_types.as_mut_ptr(),
                args: arg_ptrs.as_mut_ptr(),
            },
            rets: XLA_FFI_Rets {
                struct_size: std::mem::size_of::<XLA_FFI_Rets>(),
                extension_start: ptr::null_mut(),
                size: 1,
                types: ret_types.as_mut_ptr(),
                rets: ret_ptrs.as_mut_ptr(),
            },
            attrs: XLA_FFI_Attrs {
                struct_size: std::mem::size_of::<XLA_FFI_Attrs>(),
                extension_start: ptr::null_mut(),
                size: 0,
                types: ptr::null_mut(),
                names: ptr::null_mut(),
                attrs: ptr::null_mut(),
            },
            future: ptr::null_mut(),
        };
        let (_, _, _, meta, _) =
            unsafe { extract_gemm_buffers_and_meta(&mut frame, &skinny_state) }.unwrap();
        assert_eq!(meta.m, 1_048_561);
        assert_eq!(meta.n, 1);
        // Every byte of the 64-byte HostValue passed by value to CUDA EXECUTE/RECORD must be
        // initialized (Miri flags reading uninitialized tail padding as UB).
        let raw_meta = unsafe {
            std::slice::from_raw_parts(
                (&meta as *const GemmLeafMeta).cast::<u8>(),
                std::mem::size_of::<GemmLeafMeta>(),
            )
        };
        assert_eq!(raw_meta.len(), 64);
        assert_eq!(&raw_meta[52..64], &[0u8; 12]);

        // Exceeding CUDA limits, signed i32 grid.x, or grid.z > 1 on the 2D leaf MUST be rejected.
        for bad_grid in [
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 2],
            [CUDA_MAX_GRID_X + 1, 1, 1],
            [1, CUDA_MAX_GRID_Y + 1, 1],
            [1, 1, CUDA_MAX_GRID_Z + 1],
        ] {
            let bad_state = sample_site_state(bad_grid, 0);
            assert!(
                validate_launch_dims(&bad_state.desc).is_err(),
                "must reject illegal CUDA grid {bad_grid:?}"
            );
        }
    }

    #[test]
    fn stage4_buffer_contract_reconciliation_rejects_dtype_extent_null_and_tma_overrun() {
        use rime_ptx::codegen::tma::encode_buffer_contracts;

        let mut dummy = 0u32;
        let ptr_ok = (&mut dummy as *mut u32).cast::<c_void>();
        let mut dims_ok = [256i64];
        let buf_bf16 = XLA_FFI_Buffer {
            struct_size: std::mem::size_of::<XLA_FFI_Buffer>(),
            extension_start: ptr::null_mut(),
            dtype: XLA_FFI_DTYPE_BF16,
            data: ptr_ok,
            rank: 1,
            dims: dims_ok.as_mut_ptr(),
        };
        let contract = BufferContract { dtype: BufferDType::Bf16, rank: 1, dims: [256, 0, 0, 0, 0] };
        assert!(unsafe { validate_xla_buffer_against_contract(&buf_bf16, &contract, "arg", 1) }.is_ok());

        // FP32 weight passed where BF16 is contracted MUST fail.
        let buf_f32 = XLA_FFI_Buffer { dtype: XLA_FFI_DTYPE_F32, ..buf_bf16 };
        assert!(unsafe { validate_xla_buffer_against_contract(&buf_f32, &contract, "arg", 1) }.is_err());

        // Short 1D extent (128 vs 256) MUST fail.
        let mut dims_short = [128i64];
        let buf_short = XLA_FFI_Buffer { dims: dims_short.as_mut_ptr(), ..buf_bf16 };
        assert!(unsafe { validate_xla_buffer_against_contract(&buf_short, &contract, "arg", 1) }.is_err());

        // Null data pointer on non-empty buffer MUST fail.
        let buf_null = XLA_FFI_Buffer { data: ptr::null_mut(), ..buf_bf16 };
        assert!(unsafe { validate_xla_buffer_against_contract(&buf_null, &contract, "arg", 1) }.is_err());

        // Buffer contract wire roundtrip.
        let full_buf = BufferContract {
            dtype: BufferDType::Bf16,
            rank: 2,
            dims: [128, 64, 0, 0, 0],
        };
        let wire = encode_buffer_contracts(&[full_buf], &[full_buf]).unwrap();
        let (dec_a, dec_r) = decode_buffer_contracts(&wire).unwrap();
        assert_eq!(dec_a, vec![full_buf]);
        assert_eq!(dec_r, vec![full_buf]);
    }

    /// Emits and audits real kernels: all safe code, and too slow to interpret.
    #[cfg(not(miri))]
    #[test]
    fn emitted_abis_reject_launches_that_do_not_fit_their_buffers() {
        use rime_ptx::codegen::tma::{TmaDataType, derive_tma_2d_plan};

        // FormalKernelAbi rejects binding RMSNorm `p_out` to `DeviceArg(0)`, wrong weight dtype,
        // short weight, wrong block geometry, and disallowed runtime aliasing.
        let red_spec = rime_ptx::codegen::reduction::ReductionSpec {
            target_sm: TargetSm::Sm100a,
            kind: rime_ptx::codegen::reduction::ReductionKind::RmsNorm,
            io_dtype: rime_ptx::codegen::reduction::ReductionIoDType::Bf16,
            epilogue: rime_ptx::codegen::reduction::ReductionEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            has_residual: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 256,
            row_width_hint: 256,
        };
        let red_gen = rime_ptx::codegen::reduction::emit_reduction_kernel(red_spec).unwrap();
        let abi_bytes = rime_ptx::codegen::abi::encode_formal_abi(&red_gen.formal_abi).unwrap();
        let abi = decode_formal_abi(&abi_bytes).unwrap();
        assert_eq!(abi, red_gen.formal_abi);
        let x_c = BufferContract { dtype: BufferDType::Bf16, rank: 2, dims: [32, 256, 0, 0, 0] };
        let w_c = BufferContract { dtype: BufferDType::Bf16, rank: 1, dims: [256, 0, 0, 0, 0] };
        let good_bindings = [
            KernelParamBinding::DeviceArg(0),
            KernelParamBinding::DeviceRet(0),
            KernelParamBinding::DeviceArg(1),
            KernelParamBinding::ScalarU32(32),
            KernelParamBinding::ScalarU32(256),
            KernelParamBinding::ScalarF32Bits(1e-6f32.to_bits()),
        ];
        assert!(validate_stage4_launch_against_abi(
            &abi,
            &good_bindings,
            TargetSm::Sm100a,
            &[x_c, w_c],
            &[x_c],
            [32, 1, 1],
            [256, 1, 1],
            [1, 1, 1],
            red_gen.smem_bytes,
            Some(&[]),
        ).is_ok());

        // Remapping `p_out` to `DeviceArg(0)` MUST be rejected (both roles & unwritten ret[0]).
        let mut bad_remap = good_bindings;
        bad_remap[1] = KernelParamBinding::DeviceArg(0);
        assert!(validate_stage4_launch_against_abi(
            &abi,
            &bad_remap,
            TargetSm::Sm100a,
            &[x_c, w_c],
            &[x_c],
            [32, 1, 1],
            [256, 1, 1],
            [1, 1, 1],
            red_gen.smem_bytes,
            Some(&[]),
        ).is_err());

        // FP32 weight, short weight, wrong block, and disallowed runtime alias MUST be rejected.
        let w_f32 = BufferContract { dtype: BufferDType::F32, ..w_c };
        assert!(validate_stage4_launch_against_abi(
            &abi, &good_bindings, TargetSm::Sm100a, &[x_c, w_f32], &[x_c],
            [32, 1, 1], [256, 1, 1], [1, 1, 1], red_gen.smem_bytes, Some(&[]),
        ).is_err());
        let w_short = BufferContract { dims: [128, 0, 0, 0, 0], ..w_c };
        assert!(validate_stage4_launch_against_abi(
            &abi, &good_bindings, TargetSm::Sm100a, &[x_c, w_short], &[x_c],
            [32, 1, 1], [256, 1, 1], [1, 1, 1], red_gen.smem_bytes, Some(&[]),
        ).is_err());
        assert!(validate_stage4_launch_against_abi(
            &abi, &good_bindings, TargetSm::Sm100a, &[x_c, w_c], &[x_c],
            [32, 1, 1], [128, 1, 1], [1, 1, 1], red_gen.smem_bytes, Some(&[]),
        ).is_err());
        assert!(validate_runtime_buffers(&abi, &[0x10000, 0x20000], &[x_c, w_c], &[0x10000], &[x_c]).is_err());
        assert!(validate_runtime_buffers(&abi, &[0x10000, 0x20000], &[x_c, w_c], &[0x30000], &[x_c]).is_ok());
        // Not at a multiple of its elements.
        assert!(validate_runtime_buffers(&abi, &[0x10001, 0x20000], &[x_c, w_c], &[0x30000], &[x_c]).is_err());

        // Packed FP4 U8[128, 64] represents 128 logical K values (64 B row stride, k_tiles=2):
        // partial 32 B stride (`global_dim=[64,128]`) MUST be rejected; 64 B stride accepted.
        let fp4_spec = rime_ptx::codegen::gemm::GemmCodegenSpec {
            symbol: "test_fp4_gemm".into(),
            target_sm: TargetSm::Sm100a,
            dtype: rime_ptx::codegen::ir::MmaDType::NvFp4,
            tile_m: 128,
            tile_n: 64,
            tile_k: 64,
            stages: 2,
            cluster_ctas: 1,
            allow_nonportable_cluster: false,
            uses_cta_group_2: false,
            uses_pdl: false,
            swizzle: rime_ptx::codegen::ir::SwizzleMode::B32,
        };
        let fp4_gen = rime_ptx::codegen::gemm::emit_gemm_ptx(&fp4_spec).unwrap();
        let a_packed = BufferContract { dtype: BufferDType::U8, rank: 2, dims: [128, 64, 0, 0, 0] };
        let b_packed = BufferContract { dtype: BufferDType::U8, rank: 2, dims: [64, 64, 0, 0, 0] };
        let c_out = BufferContract { dtype: BufferDType::F32, rank: 2, dims: [128, 64, 0, 0, 0] };
        let tma_a_buggy = derive_tma_2d_plan(128, 32, true, 128, 32, TmaDataType::Uint8, TargetSm::Sm100a).unwrap().spec;
        let tma_b_buggy = derive_tma_2d_plan(64, 32, true, 64, 32, TmaDataType::Uint8, TargetSm::Sm100a).unwrap().spec;
        let buggy_bindings = [
            KernelParamBinding::TmaInput { arg_index: 0, spec: tma_a_buggy },
            KernelParamBinding::TmaInput { arg_index: 1, spec: tma_b_buggy },
            KernelParamBinding::DeviceRet(0),
            KernelParamBinding::ScalarU32(1),
            KernelParamBinding::ScalarU32(64),
        ];
        assert!(validate_stage4_launch_against_abi(
            &fp4_gen.formal_abi, &buggy_bindings, TargetSm::Sm100a,
            &[a_packed, b_packed], &[c_out], [1, 1, 1], fp4_gen.formal_abi.required_block, [1, 1, 1],
            fp4_gen.smem_bytes, Some(&[]),
        ).is_err());
        let tma_a_ok = derive_tma_2d_plan(128, 64, true, 128, 32, TmaDataType::Uint8, TargetSm::Sm100a).unwrap().spec;
        let tma_b_ok = derive_tma_2d_plan(64, 64, true, 64, 32, TmaDataType::Uint8, TargetSm::Sm100a).unwrap().spec;
        assert_eq!(tma_a_ok.global_stride_bytes[0], 64);
        assert_eq!(tma_b_ok.global_stride_bytes[0], 64);
        let ok_bindings = [
            KernelParamBinding::TmaInput { arg_index: 0, spec: tma_a_ok },
            KernelParamBinding::TmaInput { arg_index: 1, spec: tma_b_ok },
            KernelParamBinding::DeviceRet(0),
            KernelParamBinding::ScalarU32(2),
            KernelParamBinding::ScalarU32(64),
        ];
        assert!(validate_stage4_launch_against_abi(
            &fp4_gen.formal_abi, &ok_bindings, TargetSm::Sm100a,
            &[a_packed, b_packed], &[c_out], [1, 1, 1], fp4_gen.formal_abi.required_block, [1, 1, 1],
            fp4_gen.smem_bytes, Some(&[]),
        ).is_ok());
        // Native F4E2M1Fn[128, 128] (1 logical elem/entry) matches the same 64 B stride TMA;
        // native F4E2M1Fn[128, 64] does NOT match 128 logical K and MUST be rejected.
        let a_native_ok = BufferContract { dtype: BufferDType::F4E2M1Fn, rank: 2, dims: [128, 128, 0, 0, 0] };
        let b_native_ok = BufferContract { dtype: BufferDType::F4E2M1Fn, rank: 2, dims: [64, 128, 0, 0, 0] };
        assert!(validate_stage4_launch_against_abi(
            &fp4_gen.formal_abi, &ok_bindings, TargetSm::Sm100a,
            &[a_native_ok, b_native_ok], &[c_out], [1, 1, 1], fp4_gen.formal_abi.required_block, [1, 1, 1],
            fp4_gen.smem_bytes, Some(&[]),
        ).is_ok());
        let a_native_short = BufferContract { dtype: BufferDType::F4E2M1Fn, rank: 2, dims: [128, 64, 0, 0, 0] };
        let b_native_short = BufferContract { dtype: BufferDType::F4E2M1Fn, rank: 2, dims: [64, 64, 0, 0, 0] };
        assert!(validate_stage4_launch_against_abi(
            &fp4_gen.formal_abi, &ok_bindings, TargetSm::Sm100a,
            &[a_native_short, b_native_short], &[c_out], [1, 1, 1], fp4_gen.formal_abi.required_block, [1, 1, 1],
            fp4_gen.smem_bytes, Some(&[]),
        ).is_err());
    }

    #[test]
    fn ffi_abi_guards_null_frames_aliases_donated_metadata_record_actions_and_drop_chains() {
        // Null CallFrame returns null cleanly without dereferencing.
        assert!(unsafe { rime_cuda_handler(ptr::null_mut()) }.is_null());
        assert!(unsafe { rime_cpu_abi_handler(ptr::null_mut()) }.is_null());

        // Donated C operand with wrong dtype/dims or non-aliased pointer is rejected.
        let mut donate_state = sample_site_state([1, 1, 1], FLAG_ACCUMULATE_INPLACE);
        donate_state.desc.expected_args = 3;
        let mut a_buf = [0u16; 4];
        let mut b_buf = [0u16; 4];
        let mut c_buf = [0u16; 4];
        let mut a_dims = [2i64, 2];
        let mut b_dims = [2i64, 2];
        let mut c_dims = [2i64, 2];
        let mut bad_c_in_dims = [2i64, 3];
        let mut ba = make_buffer(a_buf.as_mut_ptr().cast(), &mut a_dims);
        let mut bb = make_buffer(b_buf.as_mut_ptr().cast(), &mut b_dims);
        let mut bc = make_buffer(c_buf.as_mut_ptr().cast(), &mut c_dims);
        let mut bc_in_bad = make_buffer(c_buf.as_mut_ptr().cast(), &mut bad_c_in_dims);
        let mut arg_types = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
        let mut arg_ptrs = [
            (&mut ba as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bc_in_bad as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut ret_types = [XLA_FFI_RET_BUFFER];
        let mut ret_ptrs = [(&mut bc as *mut XLA_FFI_Buffer).cast::<c_void>()];
        let mut frame = XLA_FFI_CallFrame {
            struct_size: std::mem::size_of::<XLA_FFI_CallFrame>(),
            extension_start: ptr::null_mut(),
            api: ptr::null(),
            ctx: ptr::null_mut(),
            stage: XLA_FFI_STAGE_EXECUTE,
            args: XLA_FFI_Args {
                struct_size: std::mem::size_of::<XLA_FFI_Args>(),
                extension_start: ptr::null_mut(),
                size: 3,
                types: arg_types.as_mut_ptr(),
                args: arg_ptrs.as_mut_ptr(),
            },
            rets: XLA_FFI_Rets {
                struct_size: std::mem::size_of::<XLA_FFI_Rets>(),
                extension_start: ptr::null_mut(),
                size: 1,
                types: ret_types.as_mut_ptr(),
                rets: ret_ptrs.as_mut_ptr(),
            },
            attrs: XLA_FFI_Attrs {
                struct_size: std::mem::size_of::<XLA_FFI_Attrs>(),
                extension_start: ptr::null_mut(),
                size: 0,
                types: ptr::null_mut(),
                names: ptr::null_mut(),
                attrs: ptr::null_mut(),
            },
            future: ptr::null_mut(),
        };
        assert!(unsafe { extract_gemm_buffers_and_meta(&mut frame, &donate_state) }.is_err());

        // Donated 0x0 C_in with a null dims pointer must be rejected, not defaulted to [0, 0].
        let mut za_dims = [0i64, 0];
        let mut zb_dims = [0i64, 0];
        let mut zc_dims = [0i64, 0];
        let mut ba_z = make_buffer(ptr::null_mut(), &mut za_dims);
        let mut bb_z = make_buffer(ptr::null_mut(), &mut zb_dims);
        let mut bc_z = make_buffer(ptr::null_mut(), &mut zc_dims);
        let mut bc_in_null_dims = XLA_FFI_Buffer {
            struct_size: std::mem::size_of::<XLA_FFI_Buffer>(),
            extension_start: ptr::null_mut(),
            dtype: XLA_FFI_DTYPE_BF16,
            data: ptr::null_mut(),
            rank: 2,
            dims: ptr::null_mut(),
        };
        let mut z_arg_ptrs = [
            (&mut ba_z as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb_z as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bc_in_null_dims as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut z_ret_ptrs = [(&mut bc_z as *mut XLA_FFI_Buffer).cast::<c_void>()];
        frame.args.args = z_arg_ptrs.as_mut_ptr();
        frame.rets.rets = z_ret_ptrs.as_mut_ptr();
        assert!(unsafe { extract_gemm_buffers_and_meta(&mut frame, &donate_state) }.is_err());

        // Shared CUDA+CPU buffer extractor rejects aliased A==C, partial overlap, null nonempty,
        // extra operands, and specialized-only/unknown flags.
        let base_state = sample_site_state([1, 1, 1], 0);
        let mut sq_a_dims = [2i64, 2];
        let mut sq_a_null_dims = [2i64, 2];
        let mut sq_b_dims = [2i64, 2];
        let mut sq_c1_dims = [2i64, 2];
        let mut sq_c2_dims = [2i64, 2];
        let mut sq_c3_dims = [2i64, 2];
        let a_raw = a_buf.as_mut_ptr();
        let mut ba_alias = make_buffer(a_raw.cast(), &mut sq_a_dims);
        let mut bb_ok = make_buffer(b_buf.as_mut_ptr().cast(), &mut sq_b_dims);
        let bc_alias_exact = make_buffer(a_raw.cast(), &mut sq_c1_dims);
        let bc_alias_partial = make_buffer(unsafe { a_raw.add(1) }.cast(), &mut sq_c2_dims);
        let ba_null = make_buffer(ptr::null_mut(), &mut sq_a_null_dims);
        let mut bc_ok = make_buffer(c_buf.as_mut_ptr().cast(), &mut sq_c3_dims);

        let mut two_types = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
        let mut two_rets = [XLA_FFI_RET_BUFFER];
        for (a_p, b_p, c_p) in [
            (&ba_alias, &bb_ok, &bc_alias_exact),
            (&ba_alias, &bb_ok, &bc_alias_partial),
            (&ba_null, &bb_ok, &bc_ok),
        ] {
            let mut ap = [
                (a_p as *const XLA_FFI_Buffer).cast_mut().cast::<c_void>(),
                (b_p as *const XLA_FFI_Buffer).cast_mut().cast::<c_void>(),
            ];
            let mut rp = [(c_p as *const XLA_FFI_Buffer).cast_mut().cast::<c_void>()];
            frame.args.size = 2;
            frame.args.types = two_types.as_mut_ptr();
            frame.args.args = ap.as_mut_ptr();
            frame.rets.size = 1;
            frame.rets.types = two_rets.as_mut_ptr();
            frame.rets.rets = rp.as_mut_ptr();
            assert!(unsafe { extract_gemm_buffers_and_meta(&mut frame, &base_state) }.is_err());
        }

        // Extra operands (3 args without accumulate, 4 args with accumulate) and specialized-only
        // or unknown flags are rejected by exact flag-derived arity validation.
        assert_eq!(
            ffi_abi::validate_gemm_descriptor_arity_and_flags(0, 3, 1),
            Err(GemmAbiError::ArityMismatch)
        );
        assert_eq!(
            ffi_abi::validate_gemm_descriptor_arity_and_flags(FLAG_ACCUMULATE_INPLACE, 4, 1),
            Err(GemmAbiError::ArityMismatch)
        );
        assert_eq!(
            ffi_abi::validate_gemm_descriptor_arity_and_flags(
                FLAG_ACCUMULATE_INPLACE | FLAG_ACCUMULATE_BF16_ROUNDED,
                3,
                1
            ),
            Err(GemmAbiError::UnsupportedFlags)
        );
        assert_eq!(
            ffi_abi::validate_gemm_descriptor_arity_and_flags(1 << 12, 2, 1),
            Err(GemmAbiError::UnsupportedFlags)
        );
        let mut extra_arg_state = sample_site_state([1, 1, 1], 0);
        extra_arg_state.desc.expected_args = 3;
        let mut three_types = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
        let mut three_ap = [
            (&mut ba_alias as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb_ok as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bc_ok as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut one_rp = [(&mut bc_ok as *mut XLA_FFI_Buffer).cast::<c_void>()];
        frame.args.size = 3;
        frame.args.types = three_types.as_mut_ptr();
        frame.args.args = three_ap.as_mut_ptr();
        frame.rets.size = 1;
        frame.rets.types = two_rets.as_mut_ptr();
        frame.rets.rets = one_rp.as_mut_ptr();
        assert!(unsafe { extract_gemm_buffers_and_meta(&mut frame, &extra_arg_state) }.is_err());

        // Single-command RECORD lifecycle: CREATE requires count==0, UPDATE requires count==1.
        let cmd_sz = std::mem::size_of::<*const XLA_FFI_Command>();
        assert_eq!(ffi_abi::validate_record_action(99), Err(ffi_abi::RecordAbiError));
        assert_eq!(
            ffi_abi::validate_record_create_slot(true, true, 0, 2, cmd_sz),
            Ok((0, 1))
        );
        assert_eq!(
            ffi_abi::validate_record_create_slot(true, true, 1, 2, cmd_sz),
            Err(ffi_abi::RecordAbiError)
        );
        assert_eq!(
            ffi_abi::validate_record_update_slot(true, true, 1, 2, cmd_sz),
            Ok(0)
        );
        assert_eq!(
            ffi_abi::validate_record_update_slot(true, true, 2, 2, cmd_sz),
            Err(ffi_abi::RecordAbiError)
        );
        assert_eq!(
            ffi_abi::validate_record_update_slot(true, true, 0, 2, cmd_sz),
            Err(ffi_abi::RecordAbiError)
        );

        // Finite panic-on-drop chain drains completely with zero memory leaks under Miri.
        struct DropChain(usize);
        impl Drop for DropChain {
            fn drop(&mut self) {
                if self.0 > 0 {
                    let next = self.0 - 1;
                    std::panic::panic_any(DropChain(next));
                }
            }
        }
        let caught: Result<(), ffi_abi::UnwindCaught> = ffi_abi::catch_unwind_draining((), |()| {
            std::panic::panic_any(DropChain(10));
        });
        assert_eq!(caught, Err(ffi_abi::UnwindCaught));
    }

    #[test]
    fn cpu_abi_handler_executes_uninitialized_k0_and_k2_results_and_donated_accumulate() {
        unsafe extern "C" fn mock_type_register(
            args: *mut XLA_FFI_Type_Register_Args,
        ) -> *mut XLA_FFI_Error {
            unsafe { (*(*args).type_id).type_id = 42 };
            ptr::null_mut()
        }
        unsafe extern "C" fn mock_state_get(
            args: *mut XLA_FFI_State_Get_Args,
        ) -> *mut XLA_FFI_Error {
            unsafe { (*args).state = (*args).ctx.cast::<c_void>() };
            ptr::null_mut()
        }
        unsafe extern "C" fn mock_error_create(
            _args: *mut XLA_FFI_Error_Create_Args,
        ) -> *mut XLA_FFI_Error {
            ptr::without_provenance_mut(1)
        }

        let api = XLA_FFI_Api {
            struct_size: std::mem::size_of::<XLA_FFI_Api>(),
            extension_start: ptr::null_mut(),
            api_version: XLA_FFI_Api_Version {
                struct_size: std::mem::size_of::<XLA_FFI_Api_Version>(),
                extension_start: ptr::null_mut(),
                major_version: XLA_FFI_API_MAJOR,
                minor_version: XLA_FFI_API_MINOR,
            },
            internal_api: ptr::null(),
            error_create: Some(mock_error_create),
            error_get_details: None,
            error_destroy: None,
            handler_register: None,
            stream_get: None,
            type_register: Some(mock_type_register),
            invoke_context_get: None,
            state_set: None,
            state_get: Some(mock_state_get),
            device_memory_allocate: None,
            device_memory_free: None,
            thread_pool_schedule: None,
            thread_pool_num_threads: None,
            future_create: None,
            future_set_available: None,
            future_set_error: None,
            run_id_get: None,
            device_ordinal_get: None,
            invoke_context_find_extension: None,
            custom_options_get: None,
        };

        // 1. Non-donated nonempty UNINITIALIZED C with K=0 and null A/B executes with zero UB.
        let mut state_plain = sample_site_state([1, 1, 1], 0);
        let mut c_uninit_k0: [MaybeUninit<u16>; 4] = [MaybeUninit::uninit(); 4];
        let mut a_k0_dims = [2i64, 0];
        let mut b_k0_dims = [0i64, 2];
        let mut c_k0_dims = [2i64, 2];
        let mut ba = make_buffer(ptr::null_mut(), &mut a_k0_dims);
        let mut bb = make_buffer(ptr::null_mut(), &mut b_k0_dims);
        let mut bc = make_buffer(c_uninit_k0.as_mut_ptr().cast(), &mut c_k0_dims);
        let mut arg_types = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
        let mut arg_ptrs = [
            (&mut ba as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut ret_types = [XLA_FFI_RET_BUFFER];
        let mut ret_ptrs = [(&mut bc as *mut XLA_FFI_Buffer).cast::<c_void>()];
        let mut frame = XLA_FFI_CallFrame {
            struct_size: std::mem::size_of::<XLA_FFI_CallFrame>(),
            extension_start: ptr::null_mut(),
            api: &api,
            ctx: (&mut state_plain as *mut SiteState).cast(),
            stage: XLA_FFI_STAGE_EXECUTE,
            args: XLA_FFI_Args {
                struct_size: std::mem::size_of::<XLA_FFI_Args>(),
                extension_start: ptr::null_mut(),
                size: 2,
                types: arg_types.as_mut_ptr(),
                args: arg_ptrs.as_mut_ptr(),
            },
            rets: XLA_FFI_Rets {
                struct_size: std::mem::size_of::<XLA_FFI_Rets>(),
                extension_start: ptr::null_mut(),
                size: 1,
                types: ret_types.as_mut_ptr(),
                rets: ret_ptrs.as_mut_ptr(),
            },
            attrs: XLA_FFI_Attrs {
                struct_size: std::mem::size_of::<XLA_FFI_Attrs>(),
                extension_start: ptr::null_mut(),
                size: 0,
                types: ptr::null_mut(),
                names: ptr::null_mut(),
                attrs: ptr::null_mut(),
            },
            future: ptr::null_mut(),
        };
        assert!(unsafe { rime_cpu_abi_handler(&mut frame) }.is_null());
        for slot in &c_uninit_k0 {
            assert_eq!(bf16_to_f32(unsafe { slot.assume_init() }), 0.0);
        }

        // 2. Non-donated nonempty UNINITIALIZED C with K=2 computes exact A @ B.
        let mut a_vals = [1.0f32, 2.0, 3.0, 4.0].map(f32_to_bf16_rn);
        let mut b_vals = [5.0f32, 6.0, 7.0, 8.0].map(f32_to_bf16_rn);
        let mut c_uninit_k2: [MaybeUninit<u16>; 4] = [MaybeUninit::uninit(); 4];
        let mut a_k2_dims = [2i64, 2];
        let mut b_k2_dims = [2i64, 2];
        let mut c_k2_dims = [2i64, 2];
        let mut ba2 = make_buffer(a_vals.as_mut_ptr().cast(), &mut a_k2_dims);
        let mut bb2 = make_buffer(b_vals.as_mut_ptr().cast(), &mut b_k2_dims);
        let mut bc2 = make_buffer(c_uninit_k2.as_mut_ptr().cast(), &mut c_k2_dims);
        let mut arg_ptrs2 = [
            (&mut ba2 as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb2 as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut ret_ptrs2 = [(&mut bc2 as *mut XLA_FFI_Buffer).cast::<c_void>()];
        frame.args.args = arg_ptrs2.as_mut_ptr();
        frame.rets.rets = ret_ptrs2.as_mut_ptr();
        assert!(unsafe { rime_cpu_abi_handler(&mut frame) }.is_null());
        let got_k2: Vec<f32> = c_uninit_k2
            .iter()
            .map(|s| bf16_to_f32(unsafe { s.assume_init() }))
            .collect();
        assert_eq!(got_k2, vec![19.0, 22.0, 43.0, 50.0]);

        // 3. Donated initialized C accumulates in-place (`A @ B + C`).
        let mut state_donate = sample_site_state([1, 1, 1], FLAG_ACCUMULATE_INPLACE);
        state_donate.desc.expected_args = 3;
        let mut c_init = [1.0f32, 2.0, 3.0, 4.0].map(f32_to_bf16_rn);
        let mut c_in_dims = [2i64, 2];
        let mut c_out_dims = [2i64, 2];
        let mut bc_in = make_buffer(c_init.as_mut_ptr().cast(), &mut c_in_dims);
        let mut bc_out = make_buffer(c_init.as_mut_ptr().cast(), &mut c_out_dims);
        let mut arg_types3 = [XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER, XLA_FFI_ARG_BUFFER];
        let mut arg_ptrs3 = [
            (&mut ba2 as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bb2 as *mut XLA_FFI_Buffer).cast::<c_void>(),
            (&mut bc_in as *mut XLA_FFI_Buffer).cast::<c_void>(),
        ];
        let mut ret_ptrs3 = [(&mut bc_out as *mut XLA_FFI_Buffer).cast::<c_void>()];
        frame.ctx = (&mut state_donate as *mut SiteState).cast();
        frame.args.size = 3;
        frame.args.types = arg_types3.as_mut_ptr();
        frame.args.args = arg_ptrs3.as_mut_ptr();
        frame.rets.rets = ret_ptrs3.as_mut_ptr();
        assert!(unsafe { rime_cpu_abi_handler(&mut frame) }.is_null());
        let got_acc: Vec<f32> = c_init.iter().copied().map(bf16_to_f32).collect();
        assert_eq!(got_acc, vec![20.0, 24.0, 46.0, 54.0]);
    }

    #[test]
    fn instantiate_rejects_stage4_zeroed_ret_indices_with_unimplemented() {
        use std::sync::atomic::AtomicI32;
        use rime_ptx::codegen::abi::{
            BufferStarts, DimConstraint, FormalBufferSpec, FormalParamRole, GridDimRule, ScalarParamRule,
            dtype_bit, encode_formal_abi,
        };
        use rime_ptx::codegen::tma::{encode_buffer_contracts, encode_param_bindings};

        static LAST_ERRC: AtomicI32 = AtomicI32::new(0);
        unsafe extern "C" fn capture_error_create(
            args: *mut XLA_FFI_Error_Create_Args,
        ) -> *mut XLA_FFI_Error {
            LAST_ERRC.store(unsafe { (*args).errc }, Ordering::SeqCst);
            ptr::without_provenance_mut(1)
        }

        let d_any = DimConstraint::AnyPos;
        let f32_mask = dtype_bit(BufferDType::F32);
        let abi = FormalKernelAbi {
            param_roles: vec![FormalParamRole::DeviceArg(0), FormalParamRole::DeviceRet(0)],
            scalar_rules: vec![ScalarParamRule::Any; 2],
            arg_specs: vec![FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(1),
                dims: [d_any, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            }],
            ret_specs: vec![FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(1),
                dims: [DimConstraint::EqArgDim { arg: 0, dim: 0 }, d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            }],
            scratch_specs: Vec::new(),
            allowed_aliases: Vec::new(),
            zeroed_ret_indices: vec![0],
            required_block: [32, 1, 1],
            required_cluster: [1, 1, 1],
            grid_rules: [GridDimRule::Fixed(1), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
            smem_bytes: 0,
            subbyte_fp4: false,
            tma_expectations: Vec::new(),
            starts: BufferStarts { args: vec![4], rets: vec![4], scratches: Vec::new() },
            ptx_blake3: [0xAB; 32],
        };
        let abi_spec = encode_formal_abi(&abi).unwrap();
        let sym = "rime_test_splitk_zeroed";
        let cubin = minimal_elf_cubin_for_symbol(sym);
        let entry = ImageEntry::new_with_abi(
            cubin,
            [0x42; 32],
            TargetSm::Sm103a,
            sym.into(),
            0,
            false,
            0,
            32,
            0,
            abi_spec,
        );
        let _lock = registry::TEST_CACHE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev_loc = registry::persistent_cache_location();
        registry::set_persistent_cache_location(None, None);
        let digest = registry::install_entry(entry).unwrap();
        let desc = LaunchDescriptor {
            abi_version: crate::bundle::LAUNCH_ABI_VERSION,
            image_digest: digest,
            recipe_key: [0x42; 32],
            target_sm: TargetSm::Sm103a,
            entry_symbol: sym.into(),
            grid: [1, 1, 1],
            block: [32, 1, 1],
            cluster: [0, 0, 0],
            smem_bytes: 0,
            flags: 0,
            expected_args: 1,
            expected_rets: 1,
        };
        let desc_bytes = desc.encode_bytes();
        let bindings_bytes = encode_param_bindings(&[
            KernelParamBinding::DeviceArg(0),
            KernelParamBinding::DeviceRet(0),
        ])
        .unwrap();
        let contracts_bytes = encode_buffer_contracts(
            &[BufferContract { dtype: BufferDType::F32, rank: 1, dims: [16, 0, 0, 0, 0] }],
            &[BufferContract { dtype: BufferDType::F32, rank: 1, dims: [16, 0, 0, 0, 0] }],
        )
        .unwrap();

        let make_name = |s: &'static [u8]| XLA_FFI_ByteSpan {
            ptr: s.as_ptr().cast::<c_char>(),
            len: s.len(),
        };
        let make_arr = |v: &[u8]| XLA_FFI_Array {
            dtype: XLA_FFI_DTYPE_U8,
            size: v.len(),
            data: v.as_ptr().cast::<c_void>().cast_mut(),
        };
        let mut n0 = make_name(b"rime_launch_desc");
        let mut n1 = make_name(b"rime_param_bindings");
        let mut n2 = make_name(b"rime_buffer_contracts");
        let mut a0 = make_arr(&desc_bytes);
        let mut a1 = make_arr(&bindings_bytes);
        let mut a2 = make_arr(&contracts_bytes);
        let mut names = [
            &mut n0 as *mut XLA_FFI_ByteSpan,
            &mut n1 as *mut XLA_FFI_ByteSpan,
            &mut n2 as *mut XLA_FFI_ByteSpan,
        ];
        let mut types = [XLA_FFI_ATTR_ARRAY; 3];
        let mut vals = [
            (&mut a0 as *mut XLA_FFI_Array).cast::<c_void>(),
            (&mut a1 as *mut XLA_FFI_Array).cast::<c_void>(),
            (&mut a2 as *mut XLA_FFI_Array).cast::<c_void>(),
        ];
        let api = XLA_FFI_Api {
            struct_size: std::mem::size_of::<XLA_FFI_Api>(),
            extension_start: ptr::null_mut(),
            api_version: XLA_FFI_Api_Version {
                struct_size: std::mem::size_of::<XLA_FFI_Api_Version>(),
                extension_start: ptr::null_mut(),
                major_version: XLA_FFI_API_MAJOR,
                minor_version: XLA_FFI_API_MINOR,
            },
            internal_api: ptr::null(),
            error_create: Some(capture_error_create),
            error_get_details: None,
            error_destroy: None,
            handler_register: None,
            stream_get: None,
            type_register: None,
            invoke_context_get: None,
            state_set: None,
            state_get: None,
            device_memory_allocate: None,
            device_memory_free: None,
            thread_pool_schedule: None,
            thread_pool_num_threads: None,
            future_create: None,
            future_set_available: None,
            future_set_error: None,
            run_id_get: None,
            device_ordinal_get: None,
            invoke_context_find_extension: None,
            custom_options_get: None,
        };
        let mut frame = XLA_FFI_CallFrame {
            struct_size: std::mem::size_of::<XLA_FFI_CallFrame>(),
            extension_start: ptr::null_mut(),
            api: &api,
            ctx: ptr::null_mut(),
            stage: XLA_FFI_STAGE_INSTANTIATE,
            args: XLA_FFI_Args {
                struct_size: std::mem::size_of::<XLA_FFI_Args>(),
                extension_start: ptr::null_mut(),
                size: 0,
                types: ptr::null_mut(),
                args: ptr::null_mut(),
            },
            rets: XLA_FFI_Rets {
                struct_size: std::mem::size_of::<XLA_FFI_Rets>(),
                extension_start: ptr::null_mut(),
                size: 0,
                types: ptr::null_mut(),
                rets: ptr::null_mut(),
            },
            attrs: XLA_FFI_Attrs {
                struct_size: std::mem::size_of::<XLA_FFI_Attrs>(),
                extension_start: ptr::null_mut(),
                size: 3,
                types: types.as_mut_ptr(),
                names: names.as_mut_ptr(),
                attrs: vals.as_mut_ptr(),
            },
            future: ptr::null_mut(),
        };
        LAST_ERRC.store(0, Ordering::SeqCst);
        let err = unsafe { rime_cuda_handler(&mut frame) };
        match prev_loc {
            Some((r, s)) => registry::set_persistent_cache_location(Some(r), s),
            None => registry::set_persistent_cache_location(None, None),
        }
        assert!(!err.is_null(), "INSTANTIATE must reject non-empty zeroed_ret_indices");
        assert_eq!(LAST_ERRC.load(Ordering::SeqCst), XLA_FFI_ERR_UNIMPLEMENTED);
    }

    #[test]
    fn shared_callframe_table_validator_rejects_null_types_and_non_buffer_tags() {
        let mut arg_ptrs = [ptr::null_mut::<c_void>()];
        let mut ret_ptrs = [ptr::null_mut::<c_void>()];
        let mut bad_arg_types = [0i32]; // not XLA_FFI_ARG_BUFFER (1)
        let mut ok_arg_types = [XLA_FFI_ARG_BUFFER];
        let mut ok_ret_types = [XLA_FFI_RET_BUFFER];
        let mut bad_ret_types = [0i32];
        let arg_ptrs_ptr = arg_ptrs.as_mut_ptr();
        let ret_ptrs_ptr = ret_ptrs.as_mut_ptr();
        let mk_args = |types: *mut i32, size: i64| XLA_FFI_Args {
            struct_size: std::mem::size_of::<XLA_FFI_Args>(),
            extension_start: ptr::null_mut(),
            size,
            types,
            args: arg_ptrs_ptr,
        };
        let mk_rets = |types: *mut i32, size: i64| XLA_FFI_Rets {
            struct_size: std::mem::size_of::<XLA_FFI_Rets>(),
            extension_start: ptr::null_mut(),
            size,
            types,
            rets: ret_ptrs_ptr,
        };

        // Valid buffer tags accepted.
        let ok = unsafe {
            validate_callframe_buffer_tables(
                &mk_args(ok_arg_types.as_mut_ptr(), 1),
                &mk_rets(ok_ret_types.as_mut_ptr(), 1),
                1,
                1,
                1,
                1,
            )
        };
        assert_eq!(ok, Ok((1, 1)));

        // Null args.types rejected before dereferencing.
        assert!(unsafe {
            validate_callframe_buffer_tables(
                &mk_args(ptr::null_mut(), 1),
                &mk_rets(ok_ret_types.as_mut_ptr(), 1),
                1,
                1,
                1,
                1,
            )
        }
        .is_err());

        // Non-BUFFER arg tag rejected before casting args.args[0] to *const XLA_FFI_Buffer.
        assert!(unsafe {
            validate_callframe_buffer_tables(
                &mk_args(bad_arg_types.as_mut_ptr(), 1),
                &mk_rets(ok_ret_types.as_mut_ptr(), 1),
                1,
                1,
                1,
                1,
            )
        }
        .is_err());

        // Non-BUFFER ret tag rejected before casting rets.rets[0] to *const XLA_FFI_Buffer.
        assert!(unsafe {
            validate_callframe_buffer_tables(
                &mk_args(ok_arg_types.as_mut_ptr(), 1),
                &mk_rets(bad_ret_types.as_mut_ptr(), 1),
                1,
                1,
                1,
                1,
            )
        }
        .is_err());

        // Negative size rejected even when expected == 0.
        assert!(unsafe {
            validate_callframe_buffer_tables(
                &mk_args(ptr::null_mut(), -1),
                &mk_rets(ptr::null_mut(), 0),
                0,
                0,
                0,
                0,
            )
        }
        .is_err());
    }
}
