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
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use rime_ptx::leaf::{
    FLAG_ACCUMULATE_INPLACE, FLAG_TRANSPOSE_A, FLAG_TRANSPOSE_B, GEMM_BF16_LEAF_SYMBOL,
    GEMM_LEAF_SMEM_BYTES, GEMM_LEAF_TILE, GemmLeafMeta,
};

use crate::bundle::{ImageEntry, LaunchDescriptor};
use crate::registry;
use crate::xla_c_api::*;
use crate::xla_struct_size;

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
struct SiteState {
    desc: LaunchDescriptor,
    launch_dims: XLA_FFI_LaunchDims,
    image: Arc<ImageEntry>,
    /// Executable-owned kernel handle returned by XLA `KernelRegistry::register_kernel`.
    xla_kernel: AtomicPtr<XLA_FFI_Kernel>,
}

/// Validates a `LaunchDescriptor` via the single shared [`LaunchDescriptor::validate_geometry`]
/// boundary and packs it into `XLA_FFI_LaunchDims`, collapsing trivial `1x1x1` clusters to
/// `(0, 0, 0)`.
fn validate_launch_dims(desc: &LaunchDescriptor) -> Result<XLA_FFI_LaunchDims, String> {
    desc.validate_geometry().map_err(|e| e.to_string())?;
    let [gx, gy, gz] = desc.grid;
    let [bx, by, bz] = desc.block;
    let [cx, cy, cz] = desc.cluster;
    let to_i32 = |v: u32, label: &str| -> Result<i32, String> {
        i32::try_from(v).map_err(|_| format!("launch dimension {label}={v} exceeds i32::MAX"))
    };
    let cluster = if (cx == 0 && cy == 0 && cz == 0) || (cx == 1 && cy == 1 && cz == 1) {
        XLA_FFI_Dim3 { x: 0, y: 0, z: 0 }
    } else {
        XLA_FFI_Dim3 {
            x: to_i32(cx, "cluster.x")?,
            y: to_i32(cy, "cluster.y")?,
            z: to_i32(cz, "cluster.z")?,
        }
    };
    Ok(XLA_FFI_LaunchDims {
        grid: XLA_FFI_Dim3 {
            x: to_i32(gx, "grid.x")?,
            y: to_i32(gy, "grid.y")?,
            z: to_i32(gz, "grid.z")?,
        },
        block: XLA_FFI_Dim3 {
            x: to_i32(bx, "block.x")?,
            y: to_i32(by, "block.y")?,
            z: to_i32(bz, "block.z")?,
        },
        cluster,
    })
}

unsafe extern "C" fn site_state_deleter(ptr: *mut c_void) {
    if !ptr.is_null() {
        // SAFETY: `ptr` was allocated by `Box::into_raw(Box::new(SiteState { ... }))` in `INSTANTIATE`.
        unsafe {
            drop(Box::from_raw(ptr as *mut SiteState));
        }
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
            ptr: name_bytes.as_ptr() as *const c_char,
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

unsafe fn make_error(api: *const XLA_FFI_Api, code: i32, msg: &str) -> *mut XLA_FFI_Error {
    if api.is_null() {
        return ptr::null_mut();
    }
    let Some(create_fn) = (unsafe { (*api).error_create }) else {
        return ptr::null_mut();
    };
    let cmsg = CString::new(msg).unwrap_or_else(|_| CString::new("rime-ffi error").unwrap());
    let mut args = XLA_FFI_Error_Create_Args {
        struct_size: xla_struct_size!(XLA_FFI_Error_Create_Args, errc),
        extension_start: ptr::null_mut(),
        message: cmsg.as_ptr(),
        errc: code,
    };
    unsafe { create_fn(&mut args) }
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

/// Extracts `rime_launch_desc` attribute (supports UTF-8 hex STRING or U8 ARRAY).
unsafe fn parse_launch_desc_attr(frame: *mut XLA_FFI_CallFrame) -> Result<LaunchDescriptor, String> {
    let attrs = unsafe { &(*frame).attrs };
    let count = attrs.size.max(0) as usize;
    for i in 0..count {
        let name_span = unsafe { *attrs.names.add(i) };
        let name_slice =
            unsafe { std::slice::from_raw_parts((*name_span).ptr as *const u8, (*name_span).len) };
        if name_slice != b"rime_launch_desc" {
            continue;
        }
        let attr_type = unsafe { *attrs.types.add(i) };
        let val_ptr = unsafe { *attrs.attrs.add(i) };
        if attr_type == XLA_FFI_ATTR_STRING {
            let span = val_ptr as *const XLA_FFI_ByteSpan;
            let raw = unsafe { std::slice::from_raw_parts((*span).ptr as *const u8, (*span).len) };
            let hex = std::str::from_utf8(raw)
                .map_err(|_| "rime_launch_desc attribute is not valid UTF-8".to_string())?;
            return LaunchDescriptor::decode_hex(hex).map_err(|e| e.to_string());
        }
        if attr_type == XLA_FFI_ATTR_ARRAY {
            let arr = val_ptr as *const XLA_FFI_Array;
            let dtype = unsafe { (*arr).dtype };
            if dtype != XLA_FFI_DTYPE_U8 {
                return Err(format!("rime_launch_desc array has dtype {dtype}, expected U8"));
            }
            let raw = unsafe { std::slice::from_raw_parts((*arr).data as *const u8, (*arr).size) };
            return LaunchDescriptor::decode_bytes(raw).map_err(|e| e.to_string());
        }
        return Err(format!("rime_launch_desc has unsupported attr type {attr_type}"));
    }
    Err("missing required FFI attribute `rime_launch_desc`".into())
}

/// Common `INSTANTIATE` stage shared by both CUDA and CPU ABI handlers.
unsafe fn instantiate_common(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    INSTANTIATE_CALLS.fetch_add(1, Ordering::Relaxed);
    let api = unsafe { (*frame).api };
    let desc = match unsafe { parse_launch_desc_attr(frame) } {
        Ok(d) => d,
        Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
    };

    if desc.entry_symbol != GEMM_BF16_LEAF_SYMBOL {
        let msg = format!(
            "unsupported leaf entry symbol {:?}: handler requires {:?}",
            desc.entry_symbol, GEMM_BF16_LEAF_SYMBOL
        );
        return unsafe { make_error(api, XLA_FFI_ERR_FAILED_PRECONDITION, &msg) };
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
    let launch_dims = match validate_launch_dims(&desc) {
        Ok(dims) => dims,
        Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
    };

    // Resolve immutable registry entry verified at install/load, then verify descriptor binding.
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
    if id.major_version != expected_major || id.minor_version != expected_minor {
        let msg = format!(
            "XLA FFI extension {ext_type} version mismatch: runtime has {}.{}, Dew requires exact {}.{}",
            id.major_version, id.minor_version, expected_major, expected_minor
        );
        return Err(unsafe { make_error(api, XLA_FFI_ERR_FAILED_PRECONDITION, &msg) });
    }
    Ok(Some(args.extension))
}

unsafe fn extract_gemm_buffers_and_meta(
    frame: *mut XLA_FFI_CallFrame,
    state: &SiteState,
) -> Result<(*mut c_void, *mut c_void, *mut c_void, GemmLeafMeta), String> {
    let args = unsafe { &(*frame).args };
    let rets = unsafe { &(*frame).rets };
    let n_args = args.size.max(0) as usize;
    let n_rets = rets.size.max(0) as usize;
    let donate = (state.desc.flags & FLAG_ACCUMULATE_INPLACE) != 0;
    let expected_args = state.desc.expected_args as usize;
    let expected_rets = state.desc.expected_rets as usize;

    if n_args != expected_args || n_rets != expected_rets {
        return Err(format!(
            "buffer arity mismatch: got ({n_args} args, {n_rets} rets), expected ({expected_args}, {expected_rets})"
        ));
    }
    if expected_args < 2 || expected_rets != 1 {
        return Err("GEMM leaf requires at least 2 input buffers and 1 output buffer".into());
    }

    let buf_a = unsafe { &*(*args.args.add(0) as *const XLA_FFI_Buffer) };
    let buf_b = unsafe { &*(*args.args.add(1) as *const XLA_FFI_Buffer) };
    let buf_c = unsafe { &*(*rets.rets.add(0) as *const XLA_FFI_Buffer) };

    if buf_a.dtype != XLA_FFI_DTYPE_BF16
        || buf_b.dtype != XLA_FFI_DTYPE_BF16
        || buf_c.dtype != XLA_FFI_DTYPE_BF16
    {
        return Err(format!(
            "GEMM leaf requires BF16 buffers, got dtypes ({}, {}, {})",
            buf_a.dtype, buf_b.dtype, buf_c.dtype
        ));
    }
    if buf_a.rank != 2 || buf_b.rank != 2 || buf_c.rank != 2 {
        return Err("GEMM leaf requires rank-2 buffers".into());
    }

    let a_dims = unsafe { std::slice::from_raw_parts(buf_a.dims, 2) };
    let b_dims = unsafe { std::slice::from_raw_parts(buf_b.dims, 2) };
    let c_dims = unsafe { std::slice::from_raw_parts(buf_c.dims, 2) };

    let parse_dim = |v: i64, label: &str| -> Result<u64, String> {
        u64::try_from(v).map_err(|_| format!("negative GEMM dimension {label}={v}"))
    };
    let a_m = parse_dim(a_dims[0], "A[0]")?;
    let a_k = parse_dim(a_dims[1], "A[1]")?;
    let b_k = parse_dim(b_dims[0], "B[0]")?;
    let b_n = parse_dim(b_dims[1], "B[1]")?;
    let m = parse_dim(c_dims[0], "C[0]")?;
    let n = parse_dim(c_dims[1], "C[1]")?;
    let k = a_k;

    if a_m != m || b_k != k || b_n != n {
        return Err(format!(
            "GEMM shape mismatch: A={a_dims:?}, B={b_dims:?}, C={c_dims:?}"
        ));
    }

    if donate {
        if n_args < 3 {
            return Err("in-place accumulate flag set without donated C operand".into());
        }
        let buf_c_in = unsafe { &*(*args.args.add(2) as *const XLA_FFI_Buffer) };
        if buf_c_in.data != buf_c.data {
            return Err(format!(
                "donated in-place output buffer is not aliased by XLA (in={:p}, out={:p})",
                buf_c_in.data, buf_c.data
            ));
        }
        DONATED_ALIAS_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    let trans_a = (state.desc.flags & FLAG_TRANSPOSE_A) != 0;
    let trans_b = (state.desc.flags & FLAG_TRANSPOSE_B) != 0;
    let lda = if trans_a { m } else { k };
    let ldb = if trans_b { k } else { n };
    let ldc = n;

    let meta = GemmLeafMeta {
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        flags: state.desc.flags,
        _pad: [0; 3],
    };

    Ok((buf_a.data, buf_b.data, buf_c.data, meta))
}

/// CUDA XLA FFI v0.5 handler bundle (`INSTANTIATE`, `PREPARE`, `INITIALIZE`, `EXECUTE`, `RECORD`).
///
/// # Safety
/// `frame` must be a valid, non-null `XLA_FFI_CallFrame` constructed by XLA FFI v0.5 whose
/// `api`, arguments, results, attributes, and execution context obey the XLA FFI ABI contract.
pub unsafe extern "C" fn rime_cuda_handler(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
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
            let Some(reg_fn) = (unsafe { (*reg_api).register_kernel }) else {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "KernelRegistry::register_kernel is null")
                };
            };

            let spec = XLA_FFI_KernelSpec {
                struct_size: xla_struct_size!(XLA_FFI_KernelSpec, format),
                extension_start: ptr::null_mut(),
                name: XLA_FFI_ByteSpan {
                    ptr: state.image.record.entry_symbol.as_ptr() as *const c_char,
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
            let (ptr_a, ptr_b, ptr_c, meta) =
                match unsafe { extract_gemm_buffers_and_meta(frame, state) } {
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
            let Some(launch_fn) = (unsafe { (*reg_api).launch_kernel }) else {
                return unsafe {
                    make_error(api, XLA_FFI_ERR_INTERNAL, "KernelRegistry::launch_kernel is null")
                };
            };

            let kargs_arr = [
                XLA_FFI_KernelArg {
                    arg_address: ptr_a as *const c_void,
                    size: 0,
                    arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                },
                XLA_FFI_KernelArg {
                    arg_address: ptr_b as *const c_void,
                    size: 0,
                    arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                },
                XLA_FFI_KernelArg {
                    arg_address: ptr_c as *const c_void,
                    size: 0,
                    arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                },
                XLA_FFI_KernelArg {
                    arg_address: (&meta as *const GemmLeafMeta) as *const c_void,
                    size: std::mem::size_of::<GemmLeafMeta>() as i64,
                    arg_type: XLA_FFI_KERNEL_ARG_HOST_VALUE,
                },
            ];
            let kargs = XLA_FFI_KernelArgs {
                args: kargs_arr.as_ptr(),
                num_args: kargs_arr.len() as i64,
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
            let (ptr_a, ptr_b, ptr_c, meta) =
                match unsafe { extract_gemm_buffers_and_meta(frame, state) } {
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
            let rapi = unsafe { (*rframe).api };
            let rctx = unsafe { (*rframe).record_ctx };
            let action = unsafe { (*rframe).action };

            let kargs_arr = [
                XLA_FFI_KernelArg {
                    arg_address: ptr_a as *const c_void,
                    size: 0,
                    arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                },
                XLA_FFI_KernelArg {
                    arg_address: ptr_b as *const c_void,
                    size: 0,
                    arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                },
                XLA_FFI_KernelArg {
                    arg_address: ptr_c as *const c_void,
                    size: 0,
                    arg_type: XLA_FFI_KERNEL_ARG_DEVICE_PTR,
                },
                XLA_FFI_KernelArg {
                    arg_address: (&meta as *const GemmLeafMeta) as *const c_void,
                    size: std::mem::size_of::<GemmLeafMeta>() as i64,
                    arg_type: XLA_FFI_KERNEL_ARG_HOST_VALUE,
                },
            ];
            let kargs = XLA_FFI_KernelArgs {
                args: kargs_arr.as_ptr(),
                num_args: kargs_arr.len() as i64,
            };

            if action == XLA_FFI_RECORD_ACTION_CREATE {
                RECORD_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
                let Some(create_fn) = (unsafe { (*rapi).create_launch }) else {
                    return unsafe {
                        make_error(api, XLA_FFI_ERR_INTERNAL, "RecordApi::create_launch is null")
                    };
                };
                let commands = unsafe { (*rframe).commands };
                let num_commands = unsafe { (*rframe).num_commands };
                let max_commands = unsafe { (*rframe).max_commands };
                if commands.is_null() || num_commands.is_null() {
                    return unsafe {
                        make_error(api, XLA_FFI_ERR_INTERNAL, "RecordFrame command storage is null")
                    };
                }
                let current_count = unsafe { *num_commands };
                if current_count < 0 || current_count >= max_commands {
                    return unsafe {
                        make_error(
                            api,
                            XLA_FFI_ERR_INTERNAL,
                            "RecordFrame command capacity exhausted before create_launch",
                        )
                    };
                }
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
                let err = unsafe { create_fn(rctx, &rk, &params, ptr::null(), 0, &mut out_cmd) };
                if !err.is_null() {
                    return err;
                }
                if out_cmd.is_null() {
                    return unsafe {
                        make_error(api, XLA_FFI_ERR_INTERNAL, "RecordApi::create_launch returned null command")
                    };
                }
                unsafe {
                    *commands.add(current_count as usize) = out_cmd;
                    *num_commands = current_count + 1;
                }
                ptr::null_mut()
            } else {
                RECORD_UPDATE_CALLS.fetch_add(1, Ordering::Relaxed);
                let Some(update_fn) = (unsafe { (*rapi).update_launch }) else {
                    return unsafe {
                        make_error(api, XLA_FFI_ERR_INTERNAL, "RecordApi::update_launch is null")
                    };
                };
                let commands = unsafe { (*rframe).commands };
                let num_commands = unsafe { (*rframe).num_commands };
                if commands.is_null() || num_commands.is_null() || unsafe { *num_commands } < 1 {
                    return unsafe {
                        make_error(
                            api,
                            XLA_FFI_ERR_FAILED_PRECONDITION,
                            "RecordAction_Update called without prior recorded command in RecordFrame",
                        )
                    };
                }
                let cmd = unsafe { *commands.add(0) };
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
            let (ptr_a, ptr_b, ptr_c, meta) =
                match unsafe { extract_gemm_buffers_and_meta(frame, state) } {
                    Ok(v) => v,
                    Err(msg) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, &msg) },
                };

            let m = match usize::try_from(meta.m) {
                Ok(v) => v,
                Err(_) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, "M exceeds usize") },
            };
            let n = match usize::try_from(meta.n) {
                Ok(v) => v,
                Err(_) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, "N exceeds usize") },
            };
            let k = match usize::try_from(meta.k) {
                Ok(v) => v,
                Err(_) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, "K exceeds usize") },
            };
            let lda = match usize::try_from(meta.lda) {
                Ok(v) => v,
                Err(_) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, "lda exceeds usize") },
            };
            let ldb = match usize::try_from(meta.ldb) {
                Ok(v) => v,
                Err(_) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, "ldb exceeds usize") },
            };
            let ldc = match usize::try_from(meta.ldc) {
                Ok(v) => v,
                Err(_) => return unsafe { make_error(api, XLA_FFI_ERR_INVALID_ARGUMENT, "ldc exceeds usize") },
            };
            let (Some(a_len), Some(b_len), Some(c_len)) =
                (m.checked_mul(k), k.checked_mul(n), m.checked_mul(n))
            else {
                return unsafe {
                    make_error(
                        api,
                        XLA_FFI_ERR_INVALID_ARGUMENT,
                        "GEMM buffer element count overflows usize",
                    )
                };
            };
            let trans_a = (meta.flags & FLAG_TRANSPOSE_A) != 0;
            let trans_b = (meta.flags & FLAG_TRANSPOSE_B) != 0;
            let accumulate = (meta.flags & FLAG_ACCUMULATE_INPLACE) != 0;

            // SAFETY: XLA guarantees valid, properly aligned CPU buffers matching validated dims.
            let a = unsafe { std::slice::from_raw_parts(ptr_a as *const u16, a_len) };
            let b = unsafe { std::slice::from_raw_parts(ptr_b as *const u16, b_len) };
            let c = unsafe { std::slice::from_raw_parts_mut(ptr_c as *mut u16, c_len) };

            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        let a_idx = if trans_a { kk * lda + row } else { row * lda + kk };
                        let b_idx = if trans_b { col * ldb + kk } else { kk * ldb + col };
                        acc += bf16_to_f32(a[a_idx]) * bf16_to_f32(b[b_idx]);
                    }
                    let c_idx = row * ldc + col;
                    if accumulate {
                        acc += bf16_to_f32(c[c_idx]);
                    }
                    c[c_idx] = f32_to_bf16_rn(acc);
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
    use rime_ptx::leaf::{CUDA_MAX_GRID_X, CUDA_MAX_GRID_Y, CUDA_MAX_GRID_Z};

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
        let mut dummy_a = 0u16;
        let mut dummy_b = 0u16;
        let mut dummy_c = 0u16;
        for k_dim in [i64::from(u32::MAX), 1i64 << 32, (1i64 << 32) + 7] {
            let mut a_dims = [1i64, k_dim];
            let mut b_dims = [k_dim, 1i64];
            let mut c_dims = [1i64, 1i64];
            let mut ba = make_buffer((&mut dummy_a as *mut u16).cast(), &mut a_dims);
            let mut bb = make_buffer((&mut dummy_b as *mut u16).cast(), &mut b_dims);
            let mut bc = make_buffer((&mut dummy_c as *mut u16).cast(), &mut c_dims);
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
            let (_, _, _, meta) =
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
        let mut ba = make_buffer((&mut dummy_a as *mut u16).cast(), &mut a_dims);
        let mut bb = make_buffer((&mut dummy_b as *mut u16).cast(), &mut b_dims);
        let mut bc = make_buffer((&mut dummy_c as *mut u16).cast(), &mut c_dims);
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
        let skinny_grid = rime_ptx::leaf::gemm_leaf_grid_dims(1_048_561, 1);
        assert_eq!(skinny_grid, [1, CUDA_MAX_GRID_Y, 1]);
        let skinny_state = sample_site_state(skinny_grid, 0);
        let dims = validate_launch_dims(&skinny_state.desc).expect("legal skinny grid");
        assert_eq!(dims.grid.x, 1);
        assert_eq!(dims.grid.y, 65_535);
        assert_eq!(dims.grid.z, 1);

        let mut dummy_a = 0u16;
        let mut dummy_b = 0u16;
        let mut dummy_c = 0u16;
        let mut a_dims = [1_048_561i64, 1i64];
        let mut b_dims = [1i64, 1i64];
        let mut c_dims = [1_048_561i64, 1i64];
        let mut ba = make_buffer((&mut dummy_a as *mut u16).cast(), &mut a_dims);
        let mut bb = make_buffer((&mut dummy_b as *mut u16).cast(), &mut b_dims);
        let mut bc = make_buffer((&mut dummy_c as *mut u16).cast(), &mut c_dims);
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
        let (_, _, _, meta) =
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
}
