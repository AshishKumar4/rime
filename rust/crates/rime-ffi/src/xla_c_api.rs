//! Exact `#[repr(C)]` bindings for OpenXLA FFI C API (`0.5`), `kernel_c_api.h`,
//! `kernel_registry_c_api.h` (extension `130`, exact `0.6`), and `record_c_api.h`
//! (extension `128`, exact `0.7`) at pinned XLA commit `4816cb78`.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_void};

// Base XLA FFI C API version (`c_api.h:123, 138`).
pub const XLA_FFI_API_MAJOR: i32 = 0;
pub const XLA_FFI_API_MINOR: i32 = 5;

// Experimental extension pins — each requires an exact major.minor version match.
pub const XLA_FFI_EXTENSION_RECORD: i64 = 128;
pub const XLA_FFI_EXTENSION_RECORD_MAJOR: i32 = 0;
pub const XLA_FFI_EXTENSION_RECORD_MINOR: i32 = 7;

pub const XLA_FFI_EXTENSION_KERNEL_REGISTRY: i64 = 130;
pub const XLA_FFI_EXTENSION_KERNEL_REGISTRY_MAJOR: i32 = 0;
pub const XLA_FFI_EXTENSION_KERNEL_REGISTRY_MINOR: i32 = 6;

// Handler trait flags (`c_api.h:529-539`).
pub const XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE: u32 = 1 << 0;
pub const XLA_FFI_HANDLER_TRAITS_INSTANTIATE_CONCURRENTLY: u32 = 1 << 1;

// Kernel feature bits (`kernel_registry_c_api.h:60-64`).
pub const XLA_FFI_KERNEL_FEATURE_MULTIMEM: u32 = 1 << 0;

// Internal extension types (`c_api.h:48-50`).
pub const XLA_FFI_INTERNAL_EXTENSION_METADATA: i32 = 1;

// Execution stages (`c_api.h:450-456`).
pub const XLA_FFI_STAGE_INSTANTIATE: i32 = 0;
pub const XLA_FFI_STAGE_PREPARE: i32 = 1;
pub const XLA_FFI_STAGE_INITIALIZE: i32 = 2;
pub const XLA_FFI_STAGE_EXECUTE: i32 = 3;
pub const XLA_FFI_STAGE_RECORD: i32 = 4;

// Error codes (`c_api.h:170-188`).
pub const XLA_FFI_ERR_OK: i32 = 0;
pub const XLA_FFI_ERR_INVALID_ARGUMENT: i32 = 3;
pub const XLA_FFI_ERR_NOT_FOUND: i32 = 5;
pub const XLA_FFI_ERR_FAILED_PRECONDITION: i32 = 9;
pub const XLA_FFI_ERR_UNIMPLEMENTED: i32 = 12;
pub const XLA_FFI_ERR_INTERNAL: i32 = 13;
pub const XLA_FFI_ERR_DATA_LOSS: i32 = 15;

// Data types (`c_api.h:233-267`, exact `xla::PrimitiveType` discriminants).
pub const XLA_FFI_DTYPE_S8: i32 = 2;
pub const XLA_FFI_DTYPE_S32: i32 = 4;
pub const XLA_FFI_DTYPE_S64: i32 = 5;
pub const XLA_FFI_DTYPE_U8: i32 = 6;
pub const XLA_FFI_DTYPE_U16: i32 = 7;
pub const XLA_FFI_DTYPE_U32: i32 = 8;
pub const XLA_FFI_DTYPE_U64: i32 = 9;
pub const XLA_FFI_DTYPE_F16: i32 = 10;
pub const XLA_FFI_DTYPE_F32: i32 = 11;
pub const XLA_FFI_DTYPE_F64: i32 = 12;
pub const XLA_FFI_DTYPE_BF16: i32 = 16;
pub const XLA_FFI_DTYPE_F8E5M2: i32 = 19;
pub const XLA_FFI_DTYPE_F8E4M3FN: i32 = 20;
pub const XLA_FFI_DTYPE_F4E2M1FN: i32 = 32;
pub const XLA_FFI_DTYPE_F8E8M0FNU: i32 = 33;

// Arg/Ret/Attr type tags (`c_api.h:286-307`).
pub const XLA_FFI_ARG_BUFFER: i32 = 1;
pub const XLA_FFI_RET_BUFFER: i32 = 1;
pub const XLA_FFI_ATTR_ARRAY: i32 = 1;
pub const XLA_FFI_ATTR_DICTIONARY: i32 = 2;
pub const XLA_FFI_ATTR_SCALAR: i32 = 3;
pub const XLA_FFI_ATTR_STRING: i32 = 4;

// Source format (`kernel_c_api.h:42-45`).
pub const XLA_FFI_SOURCE_FORMAT_PTX: i32 = 0;
pub const XLA_FFI_SOURCE_FORMAT_CUBIN: i32 = 1;

// Kernel arg types (`kernel_c_api.h:72-75`).
pub const XLA_FFI_KERNEL_ARG_DEVICE_PTR: i32 = 0;
pub const XLA_FFI_KERNEL_ARG_HOST_VALUE: i32 = 1;

// Record actions (`record_c_api.h:62-65`).
pub const XLA_FFI_RECORD_ACTION_CREATE: i32 = 0;
pub const XLA_FFI_RECORD_ACTION_UPDATE: i32 = 1;

#[repr(C)]
pub struct XLA_FFI_InternalApi {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct XLA_FFI_Error {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct XLA_FFI_InvokeContext {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct XLA_FFI_Future {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct XLA_FFI_Kernel {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct XLA_FFI_KernelRegistryState {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct XLA_FFI_RecordContext {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct XLA_FFI_Command {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct XLA_FFI_InternalExtension {
    pub struct_size: usize,
    pub ext_type: i32,
    pub next: *mut XLA_FFI_InternalExtension,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XLA_FFI_ExtensionId {
    pub extension_type: i64,
    pub major_version: i32,
    pub minor_version: i32,
}

#[repr(C)]
pub struct XLA_FFI_Extension {
    pub struct_size: usize,
    pub id: XLA_FFI_ExtensionId,
    pub next: *const XLA_FFI_Extension,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XLA_FFI_Api_Version {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub major_version: i32,
    pub minor_version: i32,
}

#[repr(C)]
pub struct XLA_FFI_Error_Create_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub message: *const c_char,
    pub errc: i32,
}

#[repr(C)]
pub struct XLA_FFI_Buffer {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub dtype: i32,
    pub data: *mut c_void,
    pub rank: i64,
    pub dims: *mut i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XLA_FFI_ByteSpan {
    pub ptr: *const c_char,
    pub len: usize,
}

#[repr(C)]
pub struct XLA_FFI_Array {
    pub dtype: i32,
    pub size: usize,
    pub data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XLA_FFI_TypeId {
    pub type_id: i64,
}

#[repr(C)]
pub struct XLA_FFI_TypeInfo {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub deleter: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
pub struct XLA_FFI_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub size: i64,
    pub types: *mut i32,
    pub args: *mut *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_Rets {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub size: i64,
    pub types: *mut i32,
    pub rets: *mut *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_Attrs {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub size: i64,
    pub types: *mut i32,
    pub names: *mut *mut XLA_FFI_ByteSpan,
    pub attrs: *mut *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_CallFrame {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub api: *const XLA_FFI_Api,
    pub ctx: *mut XLA_FFI_InvokeContext,
    pub stage: i32,
    pub args: XLA_FFI_Args,
    pub rets: XLA_FFI_Rets,
    pub attrs: XLA_FFI_Attrs,
    pub future: *mut XLA_FFI_Future,
}

pub type XLA_FFI_Handler = unsafe extern "C" fn(*mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error;

#[repr(C)]
pub struct XLA_FFI_Type_Register_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub name: XLA_FFI_ByteSpan,
    pub type_id: *mut XLA_FFI_TypeId,
    pub type_info: *const XLA_FFI_TypeInfo,
}

#[repr(C)]
pub struct XLA_FFI_InvokeContext_FindExtension_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub ctx: *mut XLA_FFI_InvokeContext,
    pub extension_type: i64,
    pub extension: *const XLA_FFI_Extension,
}

#[repr(C)]
pub struct XLA_FFI_State_Set_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub ctx: *mut XLA_FFI_InvokeContext,
    pub stage: i32,
    pub type_id: *mut XLA_FFI_TypeId,
    pub state: *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_State_Get_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub ctx: *mut XLA_FFI_InvokeContext,
    pub stage: i32,
    pub type_id: *mut XLA_FFI_TypeId,
    pub state: *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_Stream_Get_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub ctx: *mut XLA_FFI_InvokeContext,
    pub stream: *mut c_void,
}

#[repr(C)]
pub struct XLA_FFI_DeviceOrdinal_Get_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub ctx: *mut XLA_FFI_InvokeContext,
    pub device_ordinal: i32,
}

#[repr(C)]
pub struct XLA_FFI_Metadata {
    pub struct_size: usize,
    pub api_version: XLA_FFI_Api_Version,
    pub traits: u32,
    pub state_type_id: XLA_FFI_TypeId,
}

#[repr(C)]
pub struct XLA_FFI_Metadata_Extension {
    pub extension_base: XLA_FFI_InternalExtension,
    pub metadata: *mut XLA_FFI_Metadata,
}

#[repr(C)]
pub struct XLA_FFI_Api {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub api_version: XLA_FFI_Api_Version,
    pub internal_api: *const XLA_FFI_InternalApi,
    pub error_create:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Error_Create_Args) -> *mut XLA_FFI_Error>,
    pub error_get_details: Option<unsafe extern "C" fn(*mut c_void)>,
    pub error_destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    pub handler_register: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub stream_get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Stream_Get_Args) -> *mut XLA_FFI_Error>,
    pub type_register:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Type_Register_Args) -> *mut XLA_FFI_Error>,
    pub invoke_context_get: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub state_set: Option<unsafe extern "C" fn(*mut XLA_FFI_State_Set_Args) -> *mut XLA_FFI_Error>,
    pub state_get: Option<unsafe extern "C" fn(*mut XLA_FFI_State_Get_Args) -> *mut XLA_FFI_Error>,
    pub device_memory_allocate: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub device_memory_free: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub thread_pool_schedule: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub thread_pool_num_threads: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub future_create: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub future_set_available: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub future_set_error: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub run_id_get: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
    pub device_ordinal_get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_DeviceOrdinal_Get_Args) -> *mut XLA_FFI_Error>,
    pub invoke_context_find_extension: Option<
        unsafe extern "C" fn(*mut XLA_FFI_InvokeContext_FindExtension_Args) -> *mut XLA_FFI_Error,
    >,
    pub custom_options_get: Option<unsafe extern "C" fn(*mut c_void) -> *mut XLA_FFI_Error>,
}

// === kernel_c_api.h ===

#[repr(C)]
pub struct XLA_FFI_KernelSpec {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub name: XLA_FFI_ByteSpan,
    pub data: *const c_void,
    pub size: usize,
    pub format: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XLA_FFI_Dim3 {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XLA_FFI_LaunchDims {
    pub grid: XLA_FFI_Dim3,
    pub block: XLA_FFI_Dim3,
    pub cluster: XLA_FFI_Dim3,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct XLA_FFI_KernelArg {
    pub arg_address: *const c_void,
    pub size: i64,
    pub arg_type: i32,
}

#[repr(C)]
pub struct XLA_FFI_KernelArgs {
    pub args: *const XLA_FFI_KernelArg,
    pub num_args: i64,
}

#[repr(C)]
pub struct XLA_FFI_KernelLaunchParams {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub launch_dims: XLA_FFI_LaunchDims,
    pub shared_mem_bytes: u32,
    pub args: *const XLA_FFI_KernelArgs,
}

// === kernel_registry_c_api.h (exact 0.6) ===

#[repr(C)]
pub struct XLA_FFI_KernelRegistry_Register_Result {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub kernel: *const XLA_FFI_Kernel,
    pub already_loaded: i32,
}

#[repr(C)]
pub struct XLA_FFI_KernelRegistry_Register_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub state: *mut XLA_FFI_KernelRegistryState,
    pub kernel_spec: *const XLA_FFI_KernelSpec,
    pub uses_pdl: i32,
    pub required_features: u32,
    pub existing_kernel: *const XLA_FFI_Kernel,
    pub result: *mut XLA_FFI_KernelRegistry_Register_Result,
}

#[repr(C)]
pub struct XLA_FFI_KernelRegistry_Launch_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub state: *mut XLA_FFI_KernelRegistryState,
    pub kernel: *const XLA_FFI_Kernel,
    pub launch_params: *const XLA_FFI_KernelLaunchParams,
}

#[repr(C)]
pub struct XLA_FFI_KernelRegistryApi {
    pub register_kernel: Option<
        unsafe extern "C" fn(*mut XLA_FFI_KernelRegistry_Register_Args) -> *mut XLA_FFI_Error,
    >,
    pub launch_kernel:
        Option<unsafe extern "C" fn(*mut XLA_FFI_KernelRegistry_Launch_Args) -> *mut XLA_FFI_Error>,
}

#[repr(C)]
pub struct XLA_FFI_KernelRegistry_Extension {
    pub extension_base: XLA_FFI_Extension,
    pub state: *mut XLA_FFI_KernelRegistryState,
    pub api: *const XLA_FFI_KernelRegistryApi,
}

// === record_c_api.h (exact 0.7) ===

#[repr(C)]
pub struct XLA_FFI_RecordKernel {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub kernel: *const XLA_FFI_Kernel,
}

#[repr(C)]
pub struct XLA_FFI_RecordApi {
    pub create_launch: Option<
        unsafe extern "C" fn(
            *mut XLA_FFI_RecordContext,
            *const XLA_FFI_RecordKernel,
            *const XLA_FFI_KernelLaunchParams,
            *const *const XLA_FFI_Command,
            u32,
            *mut *const XLA_FFI_Command,
        ) -> *mut XLA_FFI_Error,
    >,
    pub update_launch: Option<
        unsafe extern "C" fn(
            *mut XLA_FFI_RecordContext,
            *const XLA_FFI_Command,
            *const XLA_FFI_KernelArgs,
        ) -> *mut XLA_FFI_Error,
    >,
    pub create_memcpy_d2d: Option<
        unsafe extern "C" fn(
            *mut XLA_FFI_RecordContext,
            *mut c_void,
            *mut c_void,
            i64,
            *const *const XLA_FFI_Command,
            u32,
            *mut *const XLA_FFI_Command,
        ) -> *mut XLA_FFI_Error,
    >,
    pub update_memcpy_d2d: Option<
        unsafe extern "C" fn(
            *mut XLA_FFI_RecordContext,
            *const XLA_FFI_Command,
            *mut c_void,
            *mut c_void,
            i64,
        ) -> *mut XLA_FFI_Error,
    >,
    pub request_stream_capture:
        Option<unsafe extern "C" fn(*mut XLA_FFI_RecordContext) -> *mut XLA_FFI_Error>,
    pub create_empty_command: Option<
        unsafe extern "C" fn(
            *mut XLA_FFI_RecordContext,
            *const *const XLA_FFI_Command,
            u32,
            *mut *const XLA_FFI_Command,
        ) -> *mut XLA_FFI_Error,
    >,
    pub create_memset: Option<
        unsafe extern "C" fn(
            *mut XLA_FFI_RecordContext,
            *mut c_void,
            u32,
            u32,
            i64,
            *const *const XLA_FFI_Command,
            u32,
            *mut *const XLA_FFI_Command,
        ) -> *mut XLA_FFI_Error,
    >,
    pub update_memset: Option<
        unsafe extern "C" fn(
            *mut XLA_FFI_RecordContext,
            *const XLA_FFI_Command,
            *mut c_void,
            u32,
            u32,
            i64,
        ) -> *mut XLA_FFI_Error,
    >,
}

#[repr(C)]
pub struct XLA_FFI_RecordFrame {
    pub record_ctx: *mut XLA_FFI_RecordContext,
    pub api: *const XLA_FFI_RecordApi,
    pub action: i32,
    pub commands: *mut *const XLA_FFI_Command,
    pub num_commands: *mut i64,
    pub max_commands: i64,
}

#[repr(C)]
pub struct XLA_FFI_Record_Extension {
    pub extension_base: XLA_FFI_Extension,
    pub record_frame: *mut XLA_FFI_RecordFrame,
}

/// Computes `XLA_FFI_STRUCT_SIZE(T, last_field)` matching C `offsetof + sizeof`.
#[macro_export]
macro_rules! xla_struct_size {
    ($ty:ty, $field:ident) => {{
        let offset = std::mem::offset_of!($ty, $field);
        #[allow(unused_unsafe)]
        let field_size = {
            fn size_of_ptr<U>(_: *const U) -> usize {
                std::mem::size_of::<U>()
            }
            let dummy: std::mem::MaybeUninit<$ty> = std::mem::MaybeUninit::uninit();
            let base = dummy.as_ptr();
            // SAFETY: raw field projection does not read uninitialized memory.
            unsafe { size_of_ptr(std::ptr::addr_of!((*base).$field)) }
        };
        offset + field_size
    }};
}
