//! The PJRT C API at version 0.120, as far as this plugin implements it, version 4 of its layouts extension and version 1
//! of that for shardings and version 0 of the stream extension.
//!
//! From `pjrt_c_api.h` and the layouts, shardings and stream headers of openxla/xla at 2c6e89b2879476c2f085e044fa1b80e5aca4ac77.
//! `rime-pjrt-client` compares every size and offset here with what a C compiler makes of those headers.

// Everything has the name it has there, and structs have all their fields, used or not.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_void};

/// The arguments of a function, or a struct they point to. Each starts with the size its caller knows it by.
pub(crate) trait Args {
    /// Bytes up to the end of the last field, which is what a caller built from the same header gives.
    const SIZE: usize;
}

/// What the arguments of every function start with, for those this plugin does not have.
#[repr(C)]
pub(crate) struct Unsupported_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
}

pub(crate) type PJRT_Extension_Type = c_int;
pub(crate) const PJRT_Extension_Type_Gpu_Custom_Call: c_int = 0;
pub(crate) const PJRT_Extension_Type_Profiler: c_int = 1;
pub(crate) const PJRT_Extension_Type_Custom_Partitioner: c_int = 2;
pub(crate) const PJRT_Extension_Type_Stream: c_int = 3;
pub(crate) const PJRT_Extension_Type_Layouts: c_int = 4;
pub(crate) const PJRT_Extension_Type_FFI: c_int = 5;
pub(crate) const PJRT_Extension_Type_MemoryDescriptions: c_int = 6;
pub(crate) const PJRT_Extension_Type_Triton: c_int = 7;
pub(crate) const PJRT_Extension_Type_RawBuffer: c_int = 8;
pub(crate) const PJRT_Extension_Type_PhaseCompile: c_int = 9;
pub(crate) const PJRT_Extension_Type_Example: c_int = 10;
pub(crate) const PJRT_Extension_Type_Unknown: c_int = 11;
pub(crate) const PJRT_Extension_Type_CrossHostTransfers: c_int = 12;
pub(crate) const PJRT_Extension_Type_ExecutableMetadata: c_int = 13;
pub(crate) const PJRT_Extension_Type_Callback: c_int = 14;
pub(crate) const PJRT_Extension_Type_HostAllocator: c_int = 15;
pub(crate) const PJRT_Extension_Type_TpuTopology: c_int = 16;
pub(crate) const PJRT_Extension_Type_TpuExecutable: c_int = 17;
pub(crate) const PJRT_Extension_Type_Megascale: c_int = 18;
pub(crate) const PJRT_Extension_Type_Shardings: c_int = 19;
pub(crate) const PJRT_Extension_Type_AbiVersion: c_int = 20;
pub(crate) const PJRT_Extension_Type_Collectives: c_int = 21;
pub(crate) const PJRT_Extension_Type_MultiSlice: c_int = 22;
pub(crate) const PJRT_Extension_Type_HostMemoryAllocator: c_int = 23;
pub(crate) const PJRT_Extension_Type_XlaTransform: c_int = 24;
pub(crate) type PJRT_Error_Code = c_int;
pub(crate) const PJRT_Error_Code_OK: c_int = 0;
pub(crate) const PJRT_Error_Code_CANCELLED: c_int = 1;
pub(crate) const PJRT_Error_Code_UNKNOWN: c_int = 2;
pub(crate) const PJRT_Error_Code_INVALID_ARGUMENT: c_int = 3;
pub(crate) const PJRT_Error_Code_DEADLINE_EXCEEDED: c_int = 4;
pub(crate) const PJRT_Error_Code_NOT_FOUND: c_int = 5;
pub(crate) const PJRT_Error_Code_ALREADY_EXISTS: c_int = 6;
pub(crate) const PJRT_Error_Code_PERMISSION_DENIED: c_int = 7;
pub(crate) const PJRT_Error_Code_RESOURCE_EXHAUSTED: c_int = 8;
pub(crate) const PJRT_Error_Code_FAILED_PRECONDITION: c_int = 9;
pub(crate) const PJRT_Error_Code_ABORTED: c_int = 10;
pub(crate) const PJRT_Error_Code_OUT_OF_RANGE: c_int = 11;
pub(crate) const PJRT_Error_Code_UNIMPLEMENTED: c_int = 12;
pub(crate) const PJRT_Error_Code_INTERNAL: c_int = 13;
pub(crate) const PJRT_Error_Code_UNAVAILABLE: c_int = 14;
pub(crate) const PJRT_Error_Code_DATA_LOSS: c_int = 15;
pub(crate) const PJRT_Error_Code_UNAUTHENTICATED: c_int = 16;
pub(crate) type PJRT_NamedValue_Type = c_int;
pub(crate) const PJRT_NamedValue_kString: c_int = 0;
pub(crate) const PJRT_NamedValue_kInt64: c_int = 1;
pub(crate) const PJRT_NamedValue_kInt64List: c_int = 2;
pub(crate) const PJRT_NamedValue_kFloat: c_int = 3;
pub(crate) const PJRT_NamedValue_kBool: c_int = 4;
pub(crate) type PJRT_Buffer_Type = c_int;
pub(crate) const PJRT_Buffer_Type_INVALID: c_int = 0;
pub(crate) const PJRT_Buffer_Type_PRED: c_int = 1;
pub(crate) const PJRT_Buffer_Type_S8: c_int = 2;
pub(crate) const PJRT_Buffer_Type_S16: c_int = 3;
pub(crate) const PJRT_Buffer_Type_S32: c_int = 4;
pub(crate) const PJRT_Buffer_Type_S64: c_int = 5;
pub(crate) const PJRT_Buffer_Type_U8: c_int = 6;
pub(crate) const PJRT_Buffer_Type_U16: c_int = 7;
pub(crate) const PJRT_Buffer_Type_U32: c_int = 8;
pub(crate) const PJRT_Buffer_Type_U64: c_int = 9;
pub(crate) const PJRT_Buffer_Type_F16: c_int = 10;
pub(crate) const PJRT_Buffer_Type_F32: c_int = 11;
pub(crate) const PJRT_Buffer_Type_F64: c_int = 12;
pub(crate) const PJRT_Buffer_Type_BF16: c_int = 13;
pub(crate) const PJRT_Buffer_Type_C64: c_int = 14;
pub(crate) const PJRT_Buffer_Type_C128: c_int = 15;
pub(crate) const PJRT_Buffer_Type_F8E5M2: c_int = 16;
pub(crate) const PJRT_Buffer_Type_F8E4M3FN: c_int = 17;
pub(crate) const PJRT_Buffer_Type_F8E4M3B11FNUZ: c_int = 18;
pub(crate) const PJRT_Buffer_Type_F8E5M2FNUZ: c_int = 19;
pub(crate) const PJRT_Buffer_Type_F8E4M3FNUZ: c_int = 20;
pub(crate) const PJRT_Buffer_Type_S4: c_int = 21;
pub(crate) const PJRT_Buffer_Type_U4: c_int = 22;
pub(crate) const PJRT_Buffer_Type_TOKEN: c_int = 23;
pub(crate) const PJRT_Buffer_Type_S2: c_int = 24;
pub(crate) const PJRT_Buffer_Type_U2: c_int = 25;
pub(crate) const PJRT_Buffer_Type_F8E4M3: c_int = 26;
pub(crate) const PJRT_Buffer_Type_F8E3M4: c_int = 27;
pub(crate) const PJRT_Buffer_Type_F8E8M0FNU: c_int = 28;
pub(crate) const PJRT_Buffer_Type_F4E2M1FN: c_int = 29;
pub(crate) const PJRT_Buffer_Type_S1: c_int = 30;
pub(crate) const PJRT_Buffer_Type_U1: c_int = 31;
pub(crate) const PJRT_Buffer_Type_F6E2M3FN: c_int = 32;
pub(crate) const PJRT_Buffer_Type_F6E3M2FN: c_int = 33;
pub(crate) const PJRT_Buffer_Type_F8E5M3FNU: c_int = 34;
pub(crate) type PJRT_HostBufferSemantics = c_int;
pub(crate) const PJRT_HostBufferSemantics_kImmutableOnlyDuringCall: c_int = 0;
pub(crate) const PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes: c_int = 1;
pub(crate) const PJRT_HostBufferSemantics_kImmutableZeroCopy: c_int = 2;
pub(crate) const PJRT_HostBufferSemantics_kMutableZeroCopy: c_int = 3;
pub(crate) type PJRT_Buffer_MemoryLayout_Type = c_int;
pub(crate) const PJRT_Buffer_MemoryLayout_Type_Tiled: c_int = 0;
pub(crate) const PJRT_Buffer_MemoryLayout_Type_Strides: c_int = 1;

#[repr(C)]
pub(crate) struct PJRT_Extension_Base {
    pub(crate) struct_size: usize,
    pub(crate) type_: PJRT_Extension_Type,
    pub(crate) next: *mut PJRT_Extension_Base,
}

#[repr(C)]
pub(crate) struct PJRT_Api_Version {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) major_version: c_int,
    pub(crate) minor_version: c_int,
}

#[repr(C)]
pub(crate) struct PJRT_Error_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) error: *mut PJRT_Error,
}

impl Args for PJRT_Error_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, error) + size_of::<*mut PJRT_Error>();
}

#[repr(C)]
pub(crate) struct PJRT_Error_Message_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) error: *const PJRT_Error,
    pub(crate) message: *const c_char,
    pub(crate) message_size: usize,
}

impl Args for PJRT_Error_Message_Args {
    const SIZE: usize = std::mem::offset_of!(Self, message_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Error_FunctionTable {
    pub(crate) struct_size: usize,
    pub(crate) instance_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) destroy: Option<unsafe extern "C" fn(*mut PJRT_Error)>,
    pub(crate) message: Option<unsafe extern "C" fn(*const PJRT_Error, *mut *const c_char, *mut usize)>,
    pub(crate) get_code: Option<unsafe extern "C" fn(*const PJRT_Error) -> PJRT_Error_Code>,
    pub(crate) for_each_payload: Option<unsafe extern "C" fn(*const PJRT_Error, PJRT_Error_PayloadVisitor, *mut c_void)>,
}

#[repr(C)]
pub(crate) struct PJRT_Error {
    pub(crate) vtable: *const PJRT_Error_FunctionTable,
}

#[repr(C)]
pub(crate) struct PJRT_Error_GetCode_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) error: *const PJRT_Error,
    pub(crate) code: PJRT_Error_Code,
}

impl Args for PJRT_Error_GetCode_Args {
    const SIZE: usize = std::mem::offset_of!(Self, code) + size_of::<PJRT_Error_Code>();
}

#[repr(C)]
pub(crate) struct PJRT_Error_ForEachPayload_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) error: *const PJRT_Error,
    pub(crate) visitor: Option<unsafe extern "C" fn(*const c_char, usize, *const c_char, usize, *mut c_void)>,
    pub(crate) user_arg: *mut c_void,
}

impl Args for PJRT_Error_ForEachPayload_Args {
    const SIZE: usize = std::mem::offset_of!(Self, user_arg) + size_of::<*mut c_void>();
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union PJRT_NamedValue_Value {
    pub(crate) string_value: *const c_char,
    pub(crate) int64_value: i64,
    pub(crate) int64_array_value: *const i64,
    pub(crate) float_value: f32,
    pub(crate) bool_value: bool,
}

#[repr(C)]
pub(crate) struct PJRT_NamedValue {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) name: *const c_char,
    pub(crate) name_size: usize,
    pub(crate) type_: PJRT_NamedValue_Type,
    pub(crate) value: PJRT_NamedValue_Value,
    pub(crate) value_size: usize,
}

impl Args for PJRT_NamedValue {
    const SIZE: usize = std::mem::offset_of!(Self, value_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Plugin_Initialize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
}

impl Args for PJRT_Plugin_Initialize_Args {
    const SIZE: usize = std::mem::offset_of!(Self, extension_start) + size_of::<*mut PJRT_Extension_Base>();
}

#[repr(C)]
pub(crate) struct PJRT_Plugin_Attributes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) attributes: *const PJRT_NamedValue,
    pub(crate) num_attributes: usize,
}

impl Args for PJRT_Plugin_Attributes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_attributes) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Event_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
}

impl Args for PJRT_Event_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_Event_IsReady_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
    pub(crate) is_ready: bool,
}

impl Args for PJRT_Event_IsReady_Args {
    const SIZE: usize = std::mem::offset_of!(Self, is_ready) + size_of::<bool>();
}

#[repr(C)]
pub(crate) struct PJRT_Event_Error_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
}

impl Args for PJRT_Event_Error_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_Event_Await_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
}

impl Args for PJRT_Event_Await_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_Event_OnReady_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
    pub(crate) callback: Option<unsafe extern "C" fn(*mut PJRT_Error, *mut c_void)>,
    pub(crate) user_arg: *mut c_void,
}

impl Args for PJRT_Event_OnReady_Args {
    const SIZE: usize = std::mem::offset_of!(Self, user_arg) + size_of::<*mut c_void>();
}

#[repr(C)]
pub(crate) struct PJRT_Event_Create_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
}

impl Args for PJRT_Event_Create_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_Event_Set_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
    pub(crate) error_code: PJRT_Error_Code,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
}

impl Args for PJRT_Event_Set_Args {
    const SIZE: usize = std::mem::offset_of!(Self, error_message_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Memory_FunctionTable {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) instance_struct_size: usize,
    pub(crate) get_user_data: Option<unsafe extern "C" fn(*mut PJRT_Memory, *const c_void) -> *mut c_void>,
    pub(crate) set_user_data: Option<unsafe extern "C" fn(*mut PJRT_Memory, *const c_void, *mut c_void, Option<unsafe extern "C" fn(*mut c_void)>)>,
}

#[repr(C)]
pub(crate) struct PJRT_Memory {
    pub(crate) vtable: *const PJRT_Memory_FunctionTable,
    pub(crate) local_device_id: i32,
    pub(crate) memory_kind_id: i32,
}

#[repr(C)]
pub(crate) struct PJRT_KeyValueGetCallback_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) key: *const c_char,
    pub(crate) key_size: usize,
    pub(crate) timeout_in_ms: c_int,
    pub(crate) callback_error: Option<unsafe extern "C" fn(PJRT_Error_Code, *const c_char, usize) -> *mut PJRT_Error>,
    pub(crate) user_arg: *mut c_void,
    pub(crate) value: *mut c_char,
    pub(crate) value_size: usize,
    pub(crate) value_deleter_callback: Option<unsafe extern "C" fn(*mut c_char)>,
}

impl Args for PJRT_KeyValueGetCallback_Args {
    const SIZE: usize = std::mem::offset_of!(Self, value_deleter_callback) + size_of::<Option<unsafe extern "C" fn(*mut c_char)>>();
}

#[repr(C)]
pub(crate) struct PJRT_KeyValueTryGetCallback_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) key: *const c_char,
    pub(crate) key_size: usize,
    pub(crate) callback_error: Option<unsafe extern "C" fn(PJRT_Error_Code, *const c_char, usize) -> *mut PJRT_Error>,
    pub(crate) user_arg: *mut c_void,
    pub(crate) value: *mut c_char,
    pub(crate) value_size: usize,
    pub(crate) value_deleter_callback: Option<unsafe extern "C" fn(*mut c_char)>,
}

impl Args for PJRT_KeyValueTryGetCallback_Args {
    const SIZE: usize = std::mem::offset_of!(Self, value_deleter_callback) + size_of::<Option<unsafe extern "C" fn(*mut c_char)>>();
}

#[repr(C)]
pub(crate) struct PJRT_KeyValuePutCallback_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) key: *const c_char,
    pub(crate) key_size: usize,
    pub(crate) value: *const c_char,
    pub(crate) value_size: usize,
    pub(crate) callback_error: Option<unsafe extern "C" fn(PJRT_Error_Code, *const c_char, usize) -> *mut PJRT_Error>,
    pub(crate) user_arg: *mut c_void,
}

impl Args for PJRT_KeyValuePutCallback_Args {
    const SIZE: usize = std::mem::offset_of!(Self, user_arg) + size_of::<*mut c_void>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_Create_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) create_options: *const PJRT_NamedValue,
    pub(crate) num_options: usize,
    pub(crate) kv_get_callback: Option<unsafe extern "C" fn(*mut PJRT_KeyValueGetCallback_Args) -> *mut PJRT_Error>,
    pub(crate) kv_get_user_arg: *mut c_void,
    pub(crate) kv_put_callback: Option<unsafe extern "C" fn(*mut PJRT_KeyValuePutCallback_Args) -> *mut PJRT_Error>,
    pub(crate) kv_put_user_arg: *mut c_void,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) kv_try_get_callback: Option<unsafe extern "C" fn(*mut PJRT_KeyValueTryGetCallback_Args) -> *mut PJRT_Error>,
    pub(crate) kv_try_get_user_arg: *mut c_void,
}

impl Args for PJRT_Client_Create_Args {
    const SIZE: usize = std::mem::offset_of!(Self, kv_try_get_user_arg) + size_of::<*mut c_void>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
}

impl Args for PJRT_Client_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, client) + size_of::<*mut PJRT_Client>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_PlatformName_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) platform_name: *const c_char,
    pub(crate) platform_name_size: usize,
}

impl Args for PJRT_Client_PlatformName_Args {
    const SIZE: usize = std::mem::offset_of!(Self, platform_name_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_ProcessIndex_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) process_index: c_int,
}

impl Args for PJRT_Client_ProcessIndex_Args {
    const SIZE: usize = std::mem::offset_of!(Self, process_index) + size_of::<c_int>();
}

pub(crate) const PJRT_ProcessState_kDisconnected: c_int = 2;
pub(crate) const PJRT_ProcessState_kConnected: c_int = 3;
pub(crate) const PJRT_ProcessState_kError: c_int = 4;

#[repr(C)]
pub(crate) struct PJRT_ProcessInfo {
    pub(crate) struct_size: usize,
    pub(crate) task_id: c_int,
    pub(crate) incarnation_id: u64,
    pub(crate) state: c_int,
    pub(crate) error_code: c_int,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
}

impl Args for PJRT_ProcessInfo {
    const SIZE: usize = std::mem::offset_of!(Self, error_message_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_UpdateGlobalProcessInfo_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) process_infos: *mut PJRT_ProcessInfo,
    pub(crate) num_process_infos: usize,
}

impl Args for PJRT_Client_UpdateGlobalProcessInfo_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_process_infos) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_PlatformVersion_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) platform_version: *const c_char,
    pub(crate) platform_version_size: usize,
}

impl Args for PJRT_Client_PlatformVersion_Args {
    const SIZE: usize = std::mem::offset_of!(Self, platform_version_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_TopologyDescription_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) topology: *mut PJRT_TopologyDescription,
}

impl Args for PJRT_Client_TopologyDescription_Args {
    const SIZE: usize = std::mem::offset_of!(Self, topology) + size_of::<*mut PJRT_TopologyDescription>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_Devices_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) devices: *const *mut PJRT_Device,
    pub(crate) num_devices: usize,
}

impl Args for PJRT_Client_Devices_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_devices) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_AddressableDevices_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) addressable_devices: *const *mut PJRT_Device,
    pub(crate) num_addressable_devices: usize,
}

impl Args for PJRT_Client_AddressableDevices_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_addressable_devices) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_LookupDevice_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) id: c_int,
    pub(crate) device: *mut PJRT_Device,
}

impl Args for PJRT_Client_LookupDevice_Args {
    const SIZE: usize = std::mem::offset_of!(Self, device) + size_of::<*mut PJRT_Device>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_LookupAddressableDevice_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) local_hardware_id: c_int,
    pub(crate) addressable_device: *mut PJRT_Device,
}

impl Args for PJRT_Client_LookupAddressableDevice_Args {
    const SIZE: usize = std::mem::offset_of!(Self, addressable_device) + size_of::<*mut PJRT_Device>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_AddressableMemories_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) addressable_memories: *const *mut PJRT_Memory,
    pub(crate) num_addressable_memories: usize,
}

impl Args for PJRT_Client_AddressableMemories_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_addressable_memories) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Program {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) code: *mut c_char,
    pub(crate) code_size: usize,
    pub(crate) format: *const c_char,
    pub(crate) format_size: usize,
}

impl Args for PJRT_Program {
    const SIZE: usize = std::mem::offset_of!(Self, format_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_Compile_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) program: *const PJRT_Program,
    pub(crate) compile_options: *const c_char,
    pub(crate) compile_options_size: usize,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
}

impl Args for PJRT_Client_Compile_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable) + size_of::<*mut PJRT_LoadedExecutable>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_DefaultDeviceAssignment_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) num_replicas: c_int,
    pub(crate) num_partitions: c_int,
    pub(crate) default_assignment_size: usize,
    pub(crate) default_assignment: *mut c_int,
}

impl Args for PJRT_Client_DefaultDeviceAssignment_Args {
    const SIZE: usize = std::mem::offset_of!(Self, default_assignment) + size_of::<*mut c_int>();
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_Buffer_MemoryLayout_Tiled {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) minor_to_major: *const i64,
    pub(crate) minor_to_major_size: usize,
    pub(crate) tile_dims: *const i64,
    pub(crate) tile_dim_sizes: *const usize,
    pub(crate) num_tiles: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_Buffer_MemoryLayout_Strides {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) byte_strides: *const i64,
    pub(crate) num_byte_strides: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union PJRT_Buffer_MemoryLayout_Value {
    pub(crate) tiled: PJRT_Buffer_MemoryLayout_Tiled,
    pub(crate) strides: PJRT_Buffer_MemoryLayout_Strides,
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_MemoryLayout {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) value: PJRT_Buffer_MemoryLayout_Value,
    pub(crate) type_: PJRT_Buffer_MemoryLayout_Type,
}

impl Args for PJRT_Buffer_MemoryLayout {
    const SIZE: usize = std::mem::offset_of!(Self, type_) + size_of::<PJRT_Buffer_MemoryLayout_Type>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_BufferFromHostBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) data: *const c_void,
    pub(crate) type_: PJRT_Buffer_Type,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) byte_strides: *const i64,
    pub(crate) num_byte_strides: usize,
    pub(crate) host_buffer_semantics: PJRT_HostBufferSemantics,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) device_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) done_with_host_buffer: *mut PJRT_Event,
    pub(crate) buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Client_BufferFromHostBuffer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription_Id_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
    pub(crate) id: c_int,
}

impl Args for PJRT_DeviceDescription_Id_Args {
    const SIZE: usize = std::mem::offset_of!(Self, id) + size_of::<c_int>();
}

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription_ProcessIndex_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
    pub(crate) process_index: c_int,
}

impl Args for PJRT_DeviceDescription_ProcessIndex_Args {
    const SIZE: usize = std::mem::offset_of!(Self, process_index) + size_of::<c_int>();
}

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription_Attributes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
    pub(crate) num_attributes: usize,
    pub(crate) attributes: *const PJRT_NamedValue,
}

impl Args for PJRT_DeviceDescription_Attributes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, attributes) + size_of::<*const PJRT_NamedValue>();
}

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription_Kind_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
    pub(crate) device_kind: *const c_char,
    pub(crate) device_kind_size: usize,
}

impl Args for PJRT_DeviceDescription_Kind_Args {
    const SIZE: usize = std::mem::offset_of!(Self, device_kind_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription_DebugString_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
    pub(crate) debug_string: *const c_char,
    pub(crate) debug_string_size: usize,
}

impl Args for PJRT_DeviceDescription_DebugString_Args {
    const SIZE: usize = std::mem::offset_of!(Self, debug_string_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_DeviceDescription_ToString_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
    pub(crate) to_string: *const c_char,
    pub(crate) to_string_size: usize,
}

impl Args for PJRT_DeviceDescription_ToString_Args {
    const SIZE: usize = std::mem::offset_of!(Self, to_string_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_GetDescription_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
}

impl Args for PJRT_Device_GetDescription_Args {
    const SIZE: usize = std::mem::offset_of!(Self, device_description) + size_of::<*mut PJRT_DeviceDescription>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_IsAddressable_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) is_addressable: bool,
}

impl Args for PJRT_Device_IsAddressable_Args {
    const SIZE: usize = std::mem::offset_of!(Self, is_addressable) + size_of::<bool>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_MemoryStats_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) bytes_in_use: i64,
    pub(crate) peak_bytes_in_use: i64,
    pub(crate) peak_bytes_in_use_is_set: bool,
    pub(crate) num_allocs: i64,
    pub(crate) num_allocs_is_set: bool,
    pub(crate) largest_alloc_size: i64,
    pub(crate) largest_alloc_size_is_set: bool,
    pub(crate) bytes_limit: i64,
    pub(crate) bytes_limit_is_set: bool,
    pub(crate) bytes_reserved: i64,
    pub(crate) bytes_reserved_is_set: bool,
    pub(crate) peak_bytes_reserved: i64,
    pub(crate) peak_bytes_reserved_is_set: bool,
    pub(crate) bytes_reservable_limit: i64,
    pub(crate) bytes_reservable_limit_is_set: bool,
    pub(crate) largest_free_block_bytes: i64,
    pub(crate) largest_free_block_bytes_is_set: bool,
    pub(crate) pool_bytes: i64,
    pub(crate) pool_bytes_is_set: bool,
    pub(crate) peak_pool_bytes: i64,
    pub(crate) peak_pool_bytes_is_set: bool,
    pub(crate) peak_allocated_bytes: i64,
    pub(crate) peak_allocated_bytes_is_set: bool,
}

impl Args for PJRT_Device_MemoryStats_Args {
    const SIZE: usize = std::mem::offset_of!(Self, peak_allocated_bytes_is_set) + size_of::<bool>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_LocalHardwareId_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) local_hardware_id: c_int,
}

impl Args for PJRT_Device_LocalHardwareId_Args {
    const SIZE: usize = std::mem::offset_of!(Self, local_hardware_id) + size_of::<c_int>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_AddressableMemories_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) memories: *const *mut PJRT_Memory,
    pub(crate) num_memories: usize,
}

impl Args for PJRT_Device_AddressableMemories_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_memories) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_DefaultMemory_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) memory: *mut PJRT_Memory,
}

impl Args for PJRT_Device_DefaultMemory_Args {
    const SIZE: usize = std::mem::offset_of!(Self, memory) + size_of::<*mut PJRT_Memory>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_GetAttributes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) attributes: *const PJRT_NamedValue,
    pub(crate) num_attributes: usize,
    pub(crate) device_attributes: *mut PJRT_Device_Attributes,
    pub(crate) attributes_deleter: Option<unsafe extern "C" fn(*mut PJRT_Device_Attributes)>,
}

impl Args for PJRT_Device_GetAttributes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, attributes_deleter) + size_of::<Option<unsafe extern "C" fn(*mut PJRT_Device_Attributes)>>();
}

#[repr(C)]
pub(crate) struct PJRT_Memory_Id_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) id: c_int,
}

impl Args for PJRT_Memory_Id_Args {
    const SIZE: usize = std::mem::offset_of!(Self, id) + size_of::<c_int>();
}

#[repr(C)]
pub(crate) struct PJRT_Memory_Kind_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) kind: *const c_char,
    pub(crate) kind_size: usize,
}

impl Args for PJRT_Memory_Kind_Args {
    const SIZE: usize = std::mem::offset_of!(Self, kind_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Memory_Kind_Id_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) kind_id: c_int,
}

impl Args for PJRT_Memory_Kind_Id_Args {
    const SIZE: usize = std::mem::offset_of!(Self, kind_id) + size_of::<c_int>();
}

#[repr(C)]
pub(crate) struct PJRT_Memory_DebugString_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) debug_string: *const c_char,
    pub(crate) debug_string_size: usize,
}

impl Args for PJRT_Memory_DebugString_Args {
    const SIZE: usize = std::mem::offset_of!(Self, debug_string_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Memory_ToString_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) to_string: *const c_char,
    pub(crate) to_string_size: usize,
}

impl Args for PJRT_Memory_ToString_Args {
    const SIZE: usize = std::mem::offset_of!(Self, to_string_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Memory_AddressableByDevices_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) devices: *const *mut PJRT_Device,
    pub(crate) num_devices: usize,
}

impl Args for PJRT_Memory_AddressableByDevices_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_devices) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_ExecuteContext_Create_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) context: *mut PJRT_ExecuteContext,
}

impl Args for PJRT_ExecuteContext_Create_Args {
    const SIZE: usize = std::mem::offset_of!(Self, context) + size_of::<*mut PJRT_ExecuteContext>();
}

#[repr(C)]
pub(crate) struct PJRT_ExecuteContext_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) context: *mut PJRT_ExecuteContext,
}

impl Args for PJRT_ExecuteContext_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, context) + size_of::<*mut PJRT_ExecuteContext>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
}

impl Args for PJRT_Executable_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable) + size_of::<*mut PJRT_Executable>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
}

impl Args for PJRT_LoadedExecutable_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable) + size_of::<*mut PJRT_LoadedExecutable>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_GetExecutable_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) loaded_executable: *mut PJRT_LoadedExecutable,
    pub(crate) executable: *mut PJRT_Executable,
}

impl Args for PJRT_LoadedExecutable_GetExecutable_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable) + size_of::<*mut PJRT_Executable>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_GetDeviceAssignment_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
    pub(crate) serialized_bytes: *const c_char,
    pub(crate) serialized_bytes_size: usize,
    pub(crate) serialized_device_assignment: *mut PJRT_DeviceAssignmentSerialized,
    pub(crate) serialized_device_assignment_deleter: Option<unsafe extern "C" fn(*mut PJRT_DeviceAssignmentSerialized)>,
}

impl Args for PJRT_LoadedExecutable_GetDeviceAssignment_Args {
    const SIZE: usize = std::mem::offset_of!(Self, serialized_device_assignment_deleter) + size_of::<Option<unsafe extern "C" fn(*mut PJRT_DeviceAssignmentSerialized)>>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_Name_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) executable_name: *const c_char,
    pub(crate) executable_name_size: usize,
}

impl Args for PJRT_Executable_Name_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable_name_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_NumReplicas_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_replicas: usize,
}

impl Args for PJRT_Executable_NumReplicas_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_replicas) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_NumPartitions_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_partitions: usize,
}

impl Args for PJRT_Executable_NumPartitions_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_partitions) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_LogicalDeviceIds {
    pub(crate) replica: c_int,
    pub(crate) partition: c_int,
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_AddressableDevices_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
    pub(crate) addressable_devices: *const *mut PJRT_Device,
    pub(crate) num_addressable_devices: usize,
}

impl Args for PJRT_LoadedExecutable_AddressableDevices_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_addressable_devices) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
    pub(crate) addressable_device_logical_ids: *mut PJRT_LogicalDeviceIds,
    pub(crate) num_addressable_device_logical_ids: usize,
}

impl Args for PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_addressable_device_logical_ids) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_OptimizedProgram_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) program: *mut PJRT_Program,
}

impl Args for PJRT_Executable_OptimizedProgram_Args {
    const SIZE: usize = std::mem::offset_of!(Self, program) + size_of::<*mut PJRT_Program>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_Delete_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
}

impl Args for PJRT_LoadedExecutable_Delete_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable) + size_of::<*mut PJRT_LoadedExecutable>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_IsDeleted_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
    pub(crate) is_deleted: bool,
}

impl Args for PJRT_LoadedExecutable_IsDeleted_Args {
    const SIZE: usize = std::mem::offset_of!(Self, is_deleted) + size_of::<bool>();
}

#[repr(C)]
pub(crate) struct PJRT_CopyToDeviceStream_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) stream: *mut PJRT_CopyToDeviceStream,
}

impl Args for PJRT_CopyToDeviceStream_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, stream) + size_of::<*mut PJRT_CopyToDeviceStream>();
}

#[repr(C)]
pub(crate) struct PJRT_CopyToDeviceStream_AddChunk_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) stream: *mut PJRT_CopyToDeviceStream,
    pub(crate) chunk: *mut PJRT_Chunk,
    pub(crate) transfer_complete: *mut PJRT_Event,
}

impl Args for PJRT_CopyToDeviceStream_AddChunk_Args {
    const SIZE: usize = std::mem::offset_of!(Self, transfer_complete) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_CopyToDeviceStream_TotalBytes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) stream: *mut PJRT_CopyToDeviceStream,
    pub(crate) total_bytes: i64,
}

impl Args for PJRT_CopyToDeviceStream_TotalBytes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, total_bytes) + size_of::<i64>();
}

#[repr(C)]
pub(crate) struct PJRT_CopyToDeviceStream_GranuleSize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) stream: *mut PJRT_CopyToDeviceStream,
    pub(crate) granule_size_in_bytes: i64,
}

impl Args for PJRT_CopyToDeviceStream_GranuleSize_Args {
    const SIZE: usize = std::mem::offset_of!(Self, granule_size_in_bytes) + size_of::<i64>();
}

#[repr(C)]
pub(crate) struct PJRT_CopyToDeviceStream_CurrentBytes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) stream: *mut PJRT_CopyToDeviceStream,
    pub(crate) current_bytes: i64,
}

impl Args for PJRT_CopyToDeviceStream_CurrentBytes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, current_bytes) + size_of::<i64>();
}

#[repr(C)]
pub(crate) struct PJRT_Chunk {
    pub(crate) data: *mut c_void,
    pub(crate) size: usize,
    pub(crate) deleter: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) deleter_arg: *mut c_void,
}

#[repr(C)]
pub(crate) struct PJRT_SendCallbackInfo {
    pub(crate) channel_id: i64,
    pub(crate) user_arg: *mut c_void,
    pub(crate) send_callback: Option<unsafe extern "C" fn(*mut PJRT_Chunk, *mut PJRT_CallbackError, usize, bool, *mut c_void) -> *mut PJRT_Error>,
}

#[repr(C)]
pub(crate) struct PJRT_RecvCallbackInfo {
    pub(crate) channel_id: i64,
    pub(crate) user_arg: *mut c_void,
    pub(crate) recv_callback: Option<unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream, *mut c_void)>,
}

#[repr(C)]
pub(crate) struct PJRT_HloOutputCallbackInfo {
    pub(crate) user_arg: *mut c_void,
    pub(crate) callback: Option<unsafe extern "C" fn(i64, i64, *const c_void, *const i64, usize, PJRT_Buffer_Type, i64, *mut c_void)>,
    pub(crate) callback_id: i64,
    pub(crate) num_operands: usize,
}

#[repr(C)]
pub(crate) struct PJRT_ExecuteOptions {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) send_callbacks: *mut *mut PJRT_SendCallbackInfo,
    pub(crate) recv_callbacks: *mut *mut PJRT_RecvCallbackInfo,
    pub(crate) num_send_ops: usize,
    pub(crate) num_recv_ops: usize,
    pub(crate) launch_id: c_int,
    pub(crate) non_donatable_input_indices: *const i64,
    pub(crate) num_non_donatable_input_indices: usize,
    pub(crate) context: *mut PJRT_ExecuteContext,
    pub(crate) call_location: *const c_char,
    pub(crate) num_tasks: usize,
    pub(crate) task_ids: *mut c_int,
    pub(crate) incarnation_ids: *mut i64,
    pub(crate) multi_slice_config: *mut PJRT_MultiSlice_Config,
    pub(crate) use_major_to_minor_data_layout_for_callbacks: bool,
    pub(crate) hlo_output_callbacks: *mut PJRT_HloOutputCallbackInfo,
    pub(crate) num_hlo_output_callbacks: usize,
    pub(crate) custom_options: *const PJRT_NamedValue,
    pub(crate) num_custom_options: usize,
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_Execute_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
    pub(crate) options: *mut PJRT_ExecuteOptions,
    pub(crate) argument_lists: *const *const *mut PJRT_Buffer,
    pub(crate) num_devices: usize,
    pub(crate) num_args: usize,
    pub(crate) output_lists: *const *mut *mut PJRT_Buffer,
    pub(crate) device_complete_events: *mut *mut PJRT_Event,
    pub(crate) execute_device: *mut PJRT_Device,
}

impl Args for PJRT_LoadedExecutable_Execute_Args {
    const SIZE: usize = std::mem::offset_of!(Self, execute_device) + size_of::<*mut PJRT_Device>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_NumOutputs_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_outputs: usize,
}

impl Args for PJRT_Executable_NumOutputs_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_outputs) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_SizeOfGeneratedCodeInBytes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) size_in_bytes: i64,
}

impl Args for PJRT_Executable_SizeOfGeneratedCodeInBytes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, size_in_bytes) + size_of::<i64>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_Fingerprint_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) executable_fingerprint: *const c_char,
    pub(crate) executable_fingerprint_size: usize,
}

impl Args for PJRT_Executable_Fingerprint_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable_fingerprint_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_GetCostAnalysis_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_properties: usize,
    pub(crate) properties: *const PJRT_NamedValue,
}

impl Args for PJRT_Executable_GetCostAnalysis_Args {
    const SIZE: usize = std::mem::offset_of!(Self, properties) + size_of::<*const PJRT_NamedValue>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_GetCompiledMemoryStats_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) generated_code_size_in_bytes: i64,
    pub(crate) argument_size_in_bytes: i64,
    pub(crate) output_size_in_bytes: i64,
    pub(crate) alias_size_in_bytes: i64,
    pub(crate) temp_size_in_bytes: i64,
    pub(crate) host_generated_code_size_in_bytes: i64,
    pub(crate) host_argument_size_in_bytes: i64,
    pub(crate) host_output_size_in_bytes: i64,
    pub(crate) host_alias_size_in_bytes: i64,
    pub(crate) host_temp_size_in_bytes: i64,
    pub(crate) peak_memory_in_bytes: i64,
    pub(crate) total_size_in_bytes: i64,
    pub(crate) total_allocation_bytes: i64,
    pub(crate) indefinite_allocations: i64,
    pub(crate) peak_unpadded_heap_bytes: i64,
}

impl Args for PJRT_Executable_GetCompiledMemoryStats_Args {
    const SIZE: usize = std::mem::offset_of!(Self, peak_unpadded_heap_bytes) + size_of::<i64>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_OutputElementTypes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) output_types: *mut PJRT_Buffer_Type,
    pub(crate) num_output_types: usize,
}

impl Args for PJRT_Executable_OutputElementTypes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_output_types) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_OutputDimensions_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_outputs: usize,
    pub(crate) dims: *const i64,
    pub(crate) dim_sizes: *const usize,
}

impl Args for PJRT_Executable_OutputDimensions_Args {
    const SIZE: usize = std::mem::offset_of!(Self, dim_sizes) + size_of::<*const usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_ParameterMemoryKinds_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_parameters: usize,
    pub(crate) memory_kinds: *const *const c_char,
    pub(crate) memory_kind_sizes: *const usize,
}

impl Args for PJRT_Executable_ParameterMemoryKinds_Args {
    const SIZE: usize = std::mem::offset_of!(Self, memory_kind_sizes) + size_of::<*const usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_OutputMemoryKinds_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_outputs: usize,
    pub(crate) memory_kinds: *const *const c_char,
    pub(crate) memory_kind_sizes: *const usize,
}

impl Args for PJRT_Executable_OutputMemoryKinds_Args {
    const SIZE: usize = std::mem::offset_of!(Self, memory_kind_sizes) + size_of::<*const usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_Serialize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *const PJRT_Executable,
    pub(crate) serialized_bytes: *const c_char,
    pub(crate) serialized_bytes_size: usize,
    pub(crate) serialized_executable: *mut PJRT_SerializedExecutable,
    pub(crate) serialized_executable_deleter: Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>,
}

impl Args for PJRT_Executable_Serialize_Args {
    const SIZE: usize = std::mem::offset_of!(Self, serialized_executable_deleter)
        + size_of::<Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadOptions {
    pub(crate) struct_size: usize,
    pub(crate) computation_origin: *const i32,
    pub(crate) computation_origin_size: usize,
    pub(crate) multi_slice_config: *mut PJRT_MultiSlice_Config,
}

impl Args for PJRT_LoadOptions {
    const SIZE: usize = std::mem::offset_of!(Self, multi_slice_config) + size_of::<*mut PJRT_MultiSlice_Config>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_DeserializeAndLoad_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) serialized_executable: *const c_char,
    pub(crate) serialized_executable_size: usize,
    pub(crate) loaded_executable: *mut PJRT_LoadedExecutable,
    pub(crate) overridden_serialized_compile_options: *const c_char,
    pub(crate) overridden_serialized_compile_options_size: usize,
    pub(crate) load_options: *mut PJRT_LoadOptions,
}

impl Args for PJRT_Executable_DeserializeAndLoad_Args {
    const SIZE: usize = std::mem::offset_of!(Self, load_options) + size_of::<*mut PJRT_LoadOptions>();
}

#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable_Fingerprint_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
    pub(crate) executable_fingerprint: *const c_char,
    pub(crate) executable_fingerprint_size: usize,
}

impl Args for PJRT_LoadedExecutable_Fingerprint_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable_fingerprint_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_ElementType_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) type_: PJRT_Buffer_Type,
}

impl Args for PJRT_Buffer_ElementType_Args {
    const SIZE: usize = std::mem::offset_of!(Self, type_) + size_of::<PJRT_Buffer_Type>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_Dimensions_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
}

impl Args for PJRT_Buffer_Dimensions_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_dims) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_UnpaddedDimensions_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) unpadded_dims: *const i64,
    pub(crate) num_dims: usize,
}

impl Args for PJRT_Buffer_UnpaddedDimensions_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_dims) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_DynamicDimensionIndices_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) dynamic_dim_indices: *const usize,
    pub(crate) num_dynamic_dims: usize,
}

impl Args for PJRT_Buffer_DynamicDimensionIndices_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_dynamic_dims) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_GetMemoryLayout_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) layout: PJRT_Buffer_MemoryLayout,
}

impl Args for PJRT_Buffer_GetMemoryLayout_Args {
    const SIZE: usize = std::mem::offset_of!(Self, layout) + size_of::<PJRT_Buffer_MemoryLayout>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_ToHostBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) src: *mut PJRT_Buffer,
    pub(crate) host_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) dst: *mut c_void,
    pub(crate) dst_size: usize,
    pub(crate) event: *mut PJRT_Event,
}

impl Args for PJRT_Buffer_ToHostBuffer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_OnDeviceSizeInBytes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) on_device_size_in_bytes: usize,
}

impl Args for PJRT_Buffer_OnDeviceSizeInBytes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, on_device_size_in_bytes) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_Delete_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_Delete_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_IsDeleted_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) is_deleted: bool,
}

impl Args for PJRT_Buffer_IsDeleted_Args {
    const SIZE: usize = std::mem::offset_of!(Self, is_deleted) + size_of::<bool>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_CopyRawToHost_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) dst: *mut c_void,
    pub(crate) offset: i64,
    pub(crate) transfer_size: i64,
    pub(crate) event: *mut PJRT_Event,
}

impl Args for PJRT_Buffer_CopyRawToHost_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_CopyToDevice_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) dst_device: *mut PJRT_Device,
    pub(crate) dst_buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_CopyToDevice_Args {
    const SIZE: usize = std::mem::offset_of!(Self, dst_buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_CopyToMemory_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) dst_memory: *mut PJRT_Memory,
    pub(crate) dst_buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_CopyToMemory_Args {
    const SIZE: usize = std::mem::offset_of!(Self, dst_buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_IsOnCpu_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) is_on_cpu: bool,
}

impl Args for PJRT_Buffer_IsOnCpu_Args {
    const SIZE: usize = std::mem::offset_of!(Self, is_on_cpu) + size_of::<bool>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_Device_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) device: *mut PJRT_Device,
}

impl Args for PJRT_Buffer_Device_Args {
    const SIZE: usize = std::mem::offset_of!(Self, device) + size_of::<*mut PJRT_Device>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_Memory_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) memory: *mut PJRT_Memory,
}

impl Args for PJRT_Buffer_Memory_Args {
    const SIZE: usize = std::mem::offset_of!(Self, memory) + size_of::<*mut PJRT_Memory>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_ReadyEvent_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) event: *mut PJRT_Event,
}

impl Args for PJRT_Buffer_ReadyEvent_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_UnsafePointer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) buffer_pointer: usize,
}

impl Args for PJRT_Buffer_UnsafePointer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer_pointer) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_IncreaseExternalReferenceCount_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_IncreaseExternalReferenceCount_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_DecreaseExternalReferenceCount_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_DecreaseExternalReferenceCount_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) device_memory_ptr: *mut c_void,
}

impl Args for PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, device_memory_ptr) + size_of::<*mut c_void>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_CreateViewOfDeviceBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) device_buffer_ptr: *mut c_void,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) element_type: PJRT_Buffer_Type,
    pub(crate) layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) on_delete_callback: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub(crate) on_delete_callback_arg: *mut c_void,
    pub(crate) stream: isize,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) is_mutable: bool,
}

impl Args for PJRT_Client_CreateViewOfDeviceBuffer_Args {
    // A caller of an older header stops at the buffer it is given; `memory` and `is_mutable` came later.
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_Create_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology_name: *const c_char,
    pub(crate) topology_name_size: usize,
    pub(crate) create_options: *const PJRT_NamedValue,
    pub(crate) num_options: usize,
    pub(crate) topology: *mut PJRT_TopologyDescription,
}

impl Args for PJRT_TopologyDescription_Create_Args {
    const SIZE: usize = std::mem::offset_of!(Self, topology) + size_of::<*mut PJRT_TopologyDescription>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *mut PJRT_TopologyDescription,
}

impl Args for PJRT_TopologyDescription_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, topology) + size_of::<*mut PJRT_TopologyDescription>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_PlatformVersion_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *mut PJRT_TopologyDescription,
    pub(crate) platform_version: *const c_char,
    pub(crate) platform_version_size: usize,
}

impl Args for PJRT_TopologyDescription_PlatformVersion_Args {
    const SIZE: usize = std::mem::offset_of!(Self, platform_version_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_PlatformName_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *const PJRT_TopologyDescription,
    pub(crate) platform_name: *const c_char,
    pub(crate) platform_name_size: usize,
}

impl Args for PJRT_TopologyDescription_PlatformName_Args {
    const SIZE: usize = std::mem::offset_of!(Self, platform_name_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_GetDeviceDescriptions_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *const PJRT_TopologyDescription,
    pub(crate) descriptions: *const *mut PJRT_DeviceDescription,
    pub(crate) num_descriptions: usize,
}

impl Args for PJRT_TopologyDescription_GetDeviceDescriptions_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_descriptions) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_Serialize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *mut PJRT_TopologyDescription,
    pub(crate) serialized_bytes: *const c_char,
    pub(crate) serialized_bytes_size: usize,
    pub(crate) serialized_topology: *mut PJRT_SerializedTopology,
    pub(crate) serialized_topology_deleter: Option<unsafe extern "C" fn(*mut PJRT_SerializedTopology)>,
}

impl Args for PJRT_TopologyDescription_Serialize_Args {
    const SIZE: usize = std::mem::offset_of!(Self, serialized_topology_deleter)
        + size_of::<Option<unsafe extern "C" fn(*mut PJRT_SerializedTopology)>>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_Deserialize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) serialized_topology: *const c_char,
    pub(crate) serialized_topology_size: usize,
    pub(crate) topology: *mut PJRT_TopologyDescription,
}

impl Args for PJRT_TopologyDescription_Deserialize_Args {
    const SIZE: usize = std::mem::offset_of!(Self, topology) + size_of::<*mut PJRT_TopologyDescription>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_Fingerprint_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *const PJRT_TopologyDescription,
    pub(crate) fingerprint: u64,
}

impl Args for PJRT_TopologyDescription_Fingerprint_Args {
    const SIZE: usize = std::mem::offset_of!(Self, fingerprint) + size_of::<u64>();
}

#[repr(C)]
pub(crate) struct PJRT_Compile_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *const PJRT_TopologyDescription,
    pub(crate) program: *const PJRT_Program,
    pub(crate) compile_options: *const c_char,
    pub(crate) compile_options_size: usize,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) executable: *mut PJRT_Executable,
}

impl Args for PJRT_Compile_Args {
    const SIZE: usize = std::mem::offset_of!(Self, executable) + size_of::<*mut PJRT_Executable>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_Attributes_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *mut PJRT_TopologyDescription,
    pub(crate) attributes: *const PJRT_NamedValue,
    pub(crate) num_attributes: usize,
}

impl Args for PJRT_TopologyDescription_Attributes_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_attributes) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Api {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) pjrt_api_version: PJRT_Api_Version,
    pub(crate) Error_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Error_Destroy_Args)>,
    pub(crate) Error_Message: Option<unsafe extern "C" fn(*mut PJRT_Error_Message_Args)>,
    pub(crate) Error_GetCode: Option<unsafe extern "C" fn(*mut PJRT_Error_GetCode_Args) -> *mut PJRT_Error>,
    pub(crate) Plugin_Initialize: Option<unsafe extern "C" fn(*mut PJRT_Plugin_Initialize_Args) -> *mut PJRT_Error>,
    pub(crate) Plugin_Attributes: Option<unsafe extern "C" fn(*mut PJRT_Plugin_Attributes_Args) -> *mut PJRT_Error>,
    pub(crate) Event_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) Event_IsReady: Option<unsafe extern "C" fn(*mut PJRT_Event_IsReady_Args) -> *mut PJRT_Error>,
    pub(crate) Event_Error: Option<unsafe extern "C" fn(*mut PJRT_Event_Error_Args) -> *mut PJRT_Error>,
    pub(crate) Event_Await: Option<unsafe extern "C" fn(*mut PJRT_Event_Await_Args) -> *mut PJRT_Error>,
    pub(crate) Event_OnReady: Option<unsafe extern "C" fn(*mut PJRT_Event_OnReady_Args) -> *mut PJRT_Error>,
    pub(crate) Client_Create: Option<unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error>,
    pub(crate) Client_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) Client_PlatformName: Option<unsafe extern "C" fn(*mut PJRT_Client_PlatformName_Args) -> *mut PJRT_Error>,
    pub(crate) Client_ProcessIndex: Option<unsafe extern "C" fn(*mut PJRT_Client_ProcessIndex_Args) -> *mut PJRT_Error>,
    pub(crate) Client_PlatformVersion: Option<unsafe extern "C" fn(*mut PJRT_Client_PlatformVersion_Args) -> *mut PJRT_Error>,
    pub(crate) Client_Devices: Option<unsafe extern "C" fn(*mut PJRT_Client_Devices_Args) -> *mut PJRT_Error>,
    pub(crate) Client_AddressableDevices: Option<unsafe extern "C" fn(*mut PJRT_Client_AddressableDevices_Args) -> *mut PJRT_Error>,
    pub(crate) Client_LookupDevice: Option<unsafe extern "C" fn(*mut PJRT_Client_LookupDevice_Args) -> *mut PJRT_Error>,
    pub(crate) Client_LookupAddressableDevice: Option<unsafe extern "C" fn(*mut PJRT_Client_LookupAddressableDevice_Args) -> *mut PJRT_Error>,
    pub(crate) Client_AddressableMemories: Option<unsafe extern "C" fn(*mut PJRT_Client_AddressableMemories_Args) -> *mut PJRT_Error>,
    pub(crate) Client_Compile: Option<unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error>,
    pub(crate) Client_DefaultDeviceAssignment: Option<unsafe extern "C" fn(*mut PJRT_Client_DefaultDeviceAssignment_Args) -> *mut PJRT_Error>,
    pub(crate) Client_BufferFromHostBuffer: Option<unsafe extern "C" fn(*mut PJRT_Client_BufferFromHostBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) DeviceDescription_Id: Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_Id_Args) -> *mut PJRT_Error>,
    pub(crate) DeviceDescription_ProcessIndex: Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_ProcessIndex_Args) -> *mut PJRT_Error>,
    pub(crate) DeviceDescription_Attributes: Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_Attributes_Args) -> *mut PJRT_Error>,
    pub(crate) DeviceDescription_Kind: Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_Kind_Args) -> *mut PJRT_Error>,
    pub(crate) DeviceDescription_DebugString: Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_DebugString_Args) -> *mut PJRT_Error>,
    pub(crate) DeviceDescription_ToString: Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_ToString_Args) -> *mut PJRT_Error>,
    pub(crate) Device_GetDescription: Option<unsafe extern "C" fn(*mut PJRT_Device_GetDescription_Args) -> *mut PJRT_Error>,
    pub(crate) Device_IsAddressable: Option<unsafe extern "C" fn(*mut PJRT_Device_IsAddressable_Args) -> *mut PJRT_Error>,
    pub(crate) Device_LocalHardwareId: Option<unsafe extern "C" fn(*mut PJRT_Device_LocalHardwareId_Args) -> *mut PJRT_Error>,
    pub(crate) Device_AddressableMemories: Option<unsafe extern "C" fn(*mut PJRT_Device_AddressableMemories_Args) -> *mut PJRT_Error>,
    pub(crate) Device_DefaultMemory: Option<unsafe extern "C" fn(*mut PJRT_Device_DefaultMemory_Args) -> *mut PJRT_Error>,
    pub(crate) Device_MemoryStats: Option<unsafe extern "C" fn(*mut PJRT_Device_MemoryStats_Args) -> *mut PJRT_Error>,
    pub(crate) Memory_Id: Option<unsafe extern "C" fn(*mut PJRT_Memory_Id_Args) -> *mut PJRT_Error>,
    pub(crate) Memory_Kind: Option<unsafe extern "C" fn(*mut PJRT_Memory_Kind_Args) -> *mut PJRT_Error>,
    pub(crate) Memory_DebugString: Option<unsafe extern "C" fn(*mut PJRT_Memory_DebugString_Args) -> *mut PJRT_Error>,
    pub(crate) Memory_ToString: Option<unsafe extern "C" fn(*mut PJRT_Memory_ToString_Args) -> *mut PJRT_Error>,
    pub(crate) Memory_AddressableByDevices: Option<unsafe extern "C" fn(*mut PJRT_Memory_AddressableByDevices_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_Name: Option<unsafe extern "C" fn(*mut PJRT_Executable_Name_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_NumReplicas: Option<unsafe extern "C" fn(*mut PJRT_Executable_NumReplicas_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_NumPartitions: Option<unsafe extern "C" fn(*mut PJRT_Executable_NumPartitions_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_NumOutputs: Option<unsafe extern "C" fn(*mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_SizeOfGeneratedCodeInBytes: Option<unsafe extern "C" fn(*mut PJRT_Executable_SizeOfGeneratedCodeInBytes_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_GetCostAnalysis: Option<unsafe extern "C" fn(*mut PJRT_Executable_GetCostAnalysis_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_OutputMemoryKinds: Option<unsafe extern "C" fn(*mut PJRT_Executable_OutputMemoryKinds_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_OptimizedProgram: Option<unsafe extern "C" fn(*mut PJRT_Executable_OptimizedProgram_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_Serialize: Option<unsafe extern "C" fn(*mut PJRT_Executable_Serialize_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_Destroy: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_GetExecutable: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_AddressableDevices: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_AddressableDevices_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_Delete: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Delete_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_IsDeleted: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_IsDeleted_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_Execute: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_DeserializeAndLoad: Option<unsafe extern "C" fn(*mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_Fingerprint: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Fingerprint_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_ElementType: Option<unsafe extern "C" fn(*mut PJRT_Buffer_ElementType_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_Dimensions: Option<unsafe extern "C" fn(*mut PJRT_Buffer_Dimensions_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_UnpaddedDimensions: Option<unsafe extern "C" fn(*mut PJRT_Buffer_UnpaddedDimensions_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_DynamicDimensionIndices: Option<unsafe extern "C" fn(*mut PJRT_Buffer_DynamicDimensionIndices_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_GetMemoryLayout: Option<unsafe extern "C" fn(*mut PJRT_Buffer_GetMemoryLayout_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_OnDeviceSizeInBytes: Option<unsafe extern "C" fn(*mut PJRT_Buffer_OnDeviceSizeInBytes_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_Device: Option<unsafe extern "C" fn(*mut PJRT_Buffer_Device_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_Memory: Option<unsafe extern "C" fn(*mut PJRT_Buffer_Memory_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_Delete: Option<unsafe extern "C" fn(*mut PJRT_Buffer_Delete_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_IsDeleted: Option<unsafe extern "C" fn(*mut PJRT_Buffer_IsDeleted_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_CopyToDevice: Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyToDevice_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_ToHostBuffer: Option<unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_IsOnCpu: Option<unsafe extern "C" fn(*mut PJRT_Buffer_IsOnCpu_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_ReadyEvent: Option<unsafe extern "C" fn(*mut PJRT_Buffer_ReadyEvent_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_UnsafePointer: Option<unsafe extern "C" fn(*mut PJRT_Buffer_UnsafePointer_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_IncreaseExternalReferenceCount:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_IncreaseExternalReferenceCount_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_DecreaseExternalReferenceCount:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_DecreaseExternalReferenceCount_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_OpaqueDeviceMemoryDataPointer:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args) -> *mut PJRT_Error>,
    pub(crate) CopyToDeviceStream_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) CopyToDeviceStream_AddChunk:
        Option<unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream_AddChunk_Args) -> *mut PJRT_Error>,
    pub(crate) CopyToDeviceStream_TotalBytes:
        Option<unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream_TotalBytes_Args) -> *mut PJRT_Error>,
    pub(crate) CopyToDeviceStream_GranuleSize:
        Option<unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream_GranuleSize_Args) -> *mut PJRT_Error>,
    pub(crate) CopyToDeviceStream_CurrentBytes:
        Option<unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream_CurrentBytes_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_Create: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_Create_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_Destroy: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_PlatformName: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_PlatformName_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_PlatformVersion: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_PlatformVersion_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_GetDeviceDescriptions: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_GetDeviceDescriptions_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_Serialize: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_Serialize_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_Attributes: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_Attributes_Args) -> *mut PJRT_Error>,
    pub(crate) Compile: Option<unsafe extern "C" fn(*mut PJRT_Compile_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_OutputElementTypes: Option<unsafe extern "C" fn(*mut PJRT_Executable_OutputElementTypes_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_OutputDimensions: Option<unsafe extern "C" fn(*mut PJRT_Executable_OutputDimensions_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_CopyToMemory: Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyToMemory_Args) -> *mut PJRT_Error>,
    pub(crate) Client_CreateViewOfDeviceBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_Client_CreateViewOfDeviceBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_Fingerprint: Option<unsafe extern "C" fn(*mut PJRT_Executable_Fingerprint_Args) -> *mut PJRT_Error>,
    pub(crate) Client_TopologyDescription: Option<unsafe extern "C" fn(*mut PJRT_Client_TopologyDescription_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_GetCompiledMemoryStats: Option<unsafe extern "C" fn(*mut PJRT_Executable_GetCompiledMemoryStats_Args) -> *mut PJRT_Error>,
    pub(crate) Memory_Kind_Id: Option<unsafe extern "C" fn(*mut PJRT_Memory_Kind_Id_Args) -> *mut PJRT_Error>,
    pub(crate) ExecuteContext_Create: Option<unsafe extern "C" fn(*mut PJRT_ExecuteContext_Create_Args) -> *mut PJRT_Error>,
    pub(crate) ExecuteContext_Destroy: Option<unsafe extern "C" fn(*mut PJRT_ExecuteContext_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_CopyRawToHost: Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyRawToHost_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_TransferData:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_TransferData_Args) -> *mut PJRT_Error>,
    pub(crate) Client_CreateBuffersForAsyncHostToDevice:
        Option<unsafe extern "C" fn(*mut PJRT_Client_CreateBuffersForAsyncHostToDevice_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_RetrieveBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_Device:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_Device_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_BufferCount:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_BufferSize:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_SetBufferError:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_AddMetadata:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args) -> *mut PJRT_Error>,
    pub(crate) Client_DmaMap: Option<unsafe extern "C" fn(*mut Unsupported_Args) -> *mut PJRT_Error>,
    pub(crate) Client_DmaUnmap: Option<unsafe extern "C" fn(*mut Unsupported_Args) -> *mut PJRT_Error>,
    pub(crate) Client_CreateUninitializedBuffer: Option<unsafe extern "C" fn(*mut PJRT_Client_CreateUninitializedBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) Client_UpdateGlobalProcessInfo: Option<unsafe extern "C" fn(*mut PJRT_Client_UpdateGlobalProcessInfo_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_Deserialize: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_Deserialize_Args) -> *mut PJRT_Error>,
    pub(crate) Client_CreateAliasBuffer: Option<unsafe extern "C" fn(*mut PJRT_Client_CreateAliasBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) Client_FulfillAliasBuffer: Option<unsafe extern "C" fn(*mut PJRT_Client_FulfillAliasBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_GetDeviceAssignment: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetDeviceAssignment_Args) -> *mut PJRT_Error>,
    pub(crate) Client_CreateErrorBuffer: Option<unsafe extern "C" fn(*mut PJRT_Client_CreateErrorBuffer_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncHostToDeviceTransferManager_TransferLiteral:
        Option<unsafe extern "C" fn(*mut PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_CopyRawToHostFuture: Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyRawToHostFuture_Args) -> *mut PJRT_Error>,
    pub(crate) Device_PoisonExecution: Option<unsafe extern "C" fn(*mut PJRT_Device_PoisonExecution_Args) -> *mut PJRT_Error>,
    pub(crate) Device_CreateAsyncTrackingEvent: Option<unsafe extern "C" fn(*mut PJRT_Device_CreateAsyncTrackingEvent_Args) -> *mut PJRT_Error>,
    pub(crate) AsyncTrackingEvent_Destroy: Option<unsafe extern "C" fn(*mut PJRT_AsyncTrackingEvent_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_GetCompileOptions: Option<unsafe extern "C" fn(*mut PJRT_Executable_GetCompileOptions_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_DonateWithControlDependency:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_DonateWithControlDependency_Args) -> *mut PJRT_Error>,
    pub(crate) Event_Create: Option<unsafe extern "C" fn(*mut PJRT_Event_Create_Args) -> *mut PJRT_Error>,
    pub(crate) Event_Set: Option<unsafe extern "C" fn(*mut PJRT_Event_Set_Args) -> *mut PJRT_Error>,
    pub(crate) Device_GetAttributes: Option<unsafe extern "C" fn(*mut PJRT_Device_GetAttributes_Args) -> *mut PJRT_Error>,
    pub(crate) Client_Load: Option<unsafe extern "C" fn(*mut PJRT_Client_Load_Args) -> *mut PJRT_Error>,
    pub(crate) LoadedExecutable_AddressableDeviceLogicalIds: Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args) -> *mut PJRT_Error>,
    pub(crate) Buffer_Bitcast: Option<unsafe extern "C" fn(*mut PJRT_Buffer_Bitcast_Args) -> *mut PJRT_Error>,
    pub(crate) Error_ForEachPayload: Option<unsafe extern "C" fn(*mut PJRT_Error_ForEachPayload_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_Fingerprint: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_Fingerprint_Args) -> *mut PJRT_Error>,
    pub(crate) Executable_ParameterMemoryKinds: Option<unsafe extern "C" fn(*mut PJRT_Executable_ParameterMemoryKinds_Args) -> *mut PJRT_Error>,
    pub(crate) Device_ClearMemoryStats: Option<unsafe extern "C" fn(*mut PJRT_Device_ClearMemoryStats_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_MakeCanonicalShapeForMemorySpace:
        Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args) -> *mut PJRT_Error>,
    pub(crate) TopologyDescription_GetMemorySpaceKindIds: Option<unsafe extern "C" fn(*mut PJRT_TopologyDescription_GetMemorySpaceKindIds_Args) -> *mut PJRT_Error>,
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_MemoryLayout_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) layout: *mut PJRT_Layouts_MemoryLayout,
}

impl Args for PJRT_Layouts_MemoryLayout_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, layout) + size_of::<*mut PJRT_Layouts_MemoryLayout>();
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_MemoryLayout_Serialize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) layout: *mut PJRT_Layouts_MemoryLayout,
    pub(crate) serialized_bytes: *const c_char,
    pub(crate) serialized_bytes_size: usize,
    pub(crate) serialized_layout: *mut PJRT_Layouts_SerializedLayout,
    pub(crate) serialized_layout_deleter: Option<unsafe extern "C" fn(*mut PJRT_Layouts_SerializedLayout)>,
}

impl Args for PJRT_Layouts_MemoryLayout_Serialize_Args {
    const SIZE: usize = std::mem::offset_of!(Self, serialized_layout_deleter) + size_of::<Option<unsafe extern "C" fn(*mut PJRT_Layouts_SerializedLayout)>>();
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) layout: *mut PJRT_Layouts_MemoryLayout,
}

impl Args for PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args {
    const SIZE: usize = std::mem::offset_of!(Self, layout) + size_of::<*mut PJRT_Layouts_MemoryLayout>();
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) type_: PJRT_Buffer_Type,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) layout: *mut PJRT_Layouts_MemoryLayout,
}

impl Args for PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args {
    const SIZE: usize = std::mem::offset_of!(Self, layout) + size_of::<*mut PJRT_Layouts_MemoryLayout>();
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology_description: *mut PJRT_TopologyDescription,
    pub(crate) type_: PJRT_Buffer_Type,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) layout: *mut PJRT_Layouts_MemoryLayout,
}

impl Args for PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args {
    const SIZE: usize = std::mem::offset_of!(Self, layout) + size_of::<*mut PJRT_Layouts_MemoryLayout>();
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_outputs: usize,
    pub(crate) layouts: *mut *mut PJRT_Layouts_MemoryLayout,
}

impl Args for PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args {
    const SIZE: usize = std::mem::offset_of!(Self, layouts) + size_of::<*mut *mut PJRT_Layouts_MemoryLayout>();
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_parameters: usize,
    pub(crate) layouts: *mut *mut PJRT_Layouts_MemoryLayout,
}

impl Args for PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args {
    const SIZE: usize = std::mem::offset_of!(Self, layouts) + size_of::<*mut *mut PJRT_Layouts_MemoryLayout>();
}

#[repr(C)]
pub(crate) struct PJRT_Layouts_Extension {
    pub(crate) base: PJRT_Extension_Base,
    pub(crate) PJRT_Layouts_MemoryLayout_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Layouts_MemoryLayout_Destroy_Args) -> *mut PJRT_Error>,
    pub(crate) PJRT_Layouts_MemoryLayout_Serialize: Option<unsafe extern "C" fn(*mut PJRT_Layouts_MemoryLayout_Serialize_Args) -> *mut PJRT_Error>,
    pub(crate) PJRT_Layouts_PJRT_Client_GetDefaultLayout: Option<unsafe extern "C" fn(*mut PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args) -> *mut PJRT_Error>,
    pub(crate) PJRT_Layouts_PJRT_Buffer_MemoryLayout: Option<unsafe extern "C" fn(*mut PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args) -> *mut PJRT_Error>,
    pub(crate) PJRT_Layouts_PJRT_Topology_GetDefaultLayout: Option<unsafe extern "C" fn(*mut PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args) -> *mut PJRT_Error>,
    pub(crate) PJRT_Layouts_PJRT_Executable_GetOutputLayouts: Option<unsafe extern "C" fn(*mut PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args) -> *mut PJRT_Error>,
    pub(crate) PJRT_Layouts_PJRT_Executable_GetParameterLayouts: Option<unsafe extern "C" fn(*mut PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args) -> *mut PJRT_Error>,
}

#[repr(C)]
pub(crate) struct PJRT_Shardings_PJRT_Executable_ParameterShardings_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_parameters: usize,
    pub(crate) shardings: *const *const c_char,
    pub(crate) sharding_sizes: *const usize,
}

impl Args for PJRT_Shardings_PJRT_Executable_ParameterShardings_Args {
    const SIZE: usize = std::mem::offset_of!(Self, sharding_sizes) + size_of::<*const usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Shardings_PJRT_Executable_OutputShardings_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_outputs: usize,
    pub(crate) shardings: *const *const c_char,
    pub(crate) sharding_sizes: *const usize,
}

impl Args for PJRT_Shardings_PJRT_Executable_OutputShardings_Args {
    const SIZE: usize = std::mem::offset_of!(Self, sharding_sizes) + size_of::<*const usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Shardings_Extension {
    pub(crate) base: PJRT_Extension_Base,
    pub(crate) PJRT_Shardings_PJRT_Executable_ParameterShardings: Option<unsafe extern "C" fn(*mut PJRT_Shardings_PJRT_Executable_ParameterShardings_Args) -> *mut PJRT_Error>,
    pub(crate) PJRT_Shardings_PJRT_Executable_OutputShardings: Option<unsafe extern "C" fn(*mut PJRT_Shardings_PJRT_Executable_OutputShardings_Args) -> *mut PJRT_Error>,
}

#[repr(C)]
pub(crate) struct PJRT_Get_Stream_For_External_Ready_Events_Args {
    pub(crate) struct_size: usize,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) stream: isize,
}

impl Args for PJRT_Get_Stream_For_External_Ready_Events_Args {
    const SIZE: usize = std::mem::offset_of!(Self, stream) + size_of::<isize>();
}

#[repr(C)]
pub(crate) struct PJRT_Wait_Until_Buffer_Ready_On_Stream_Args {
    pub(crate) struct_size: usize,
    pub(crate) stream: isize,
    pub(crate) buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Wait_Until_Buffer_Ready_On_Stream_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Stream_Extension {
    pub(crate) base: PJRT_Extension_Base,
    pub(crate) get_stream: Option<unsafe extern "C" fn(*mut PJRT_Get_Stream_For_External_Ready_Events_Args) -> *mut PJRT_Error>,
    pub(crate) wait_stream: Option<unsafe extern "C" fn(*mut PJRT_Wait_Until_Buffer_Ready_On_Stream_Args) -> *mut PJRT_Error>,
}

// --- Newly wired core PJRT args -----------------------------------------------------------------

#[repr(C)]
pub(crate) struct PJRT_Client_CreateUninitializedBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) shape_dims: *const i64,
    pub(crate) shape_num_dims: usize,
    pub(crate) shape_element_type: PJRT_Buffer_Type,
    pub(crate) shape_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Client_CreateUninitializedBuffer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_ClearMemoryStats_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
}

impl Args for PJRT_Device_ClearMemoryStats_Args {
    const SIZE: usize = std::mem::offset_of!(Self, device) + size_of::<*mut PJRT_Device>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_Bitcast_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) element_type: PJRT_Buffer_Type,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) device_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) out_buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_Bitcast_Args {
    const SIZE: usize = std::mem::offset_of!(Self, out_buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_GetMemorySpaceKindIds_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *const PJRT_TopologyDescription,
    pub(crate) memory_space_kind_ids: *const c_int,
    pub(crate) num_memory_space_kind_ids: usize,
}

impl Args for PJRT_TopologyDescription_GetMemorySpaceKindIds_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_memory_space_kind_ids) + size_of::<usize>();
}

// --- PJRT_Gpu_Custom_Call extension (version 4) -------------------------------------------------

#[repr(C)]
pub(crate) struct PJRT_Gpu_Register_Custom_Call_Args {
    pub(crate) struct_size: usize,
    pub(crate) function_name: *const c_char,
    pub(crate) function_name_size: usize,
    pub(crate) api_version: c_int,
    pub(crate) handler_instantiate: *mut c_void,
    pub(crate) handler_prepare: *mut c_void,
    pub(crate) handler_initialize: *mut c_void,
    pub(crate) handler_execute: *mut c_void,
    pub(crate) traits: u32,
    pub(crate) handler_record: *mut c_void,
}

impl Args for PJRT_Gpu_Register_Custom_Call_Args {
    // Version 2 callers stop at `handler_execute`; `traits` (v3) and `handler_record` (v4) are read conditionally.
    const SIZE: usize = std::mem::offset_of!(Self, handler_execute) + size_of::<*mut c_void>();
}

#[repr(C)]
pub(crate) struct PJRT_Gpu_Custom_Call {
    pub(crate) base: PJRT_Extension_Base,
    pub(crate) custom_call:
        Option<unsafe extern "C" fn(*mut PJRT_Gpu_Register_Custom_Call_Args) -> *mut PJRT_Error>,
    pub(crate) custom_call_handles_traits: bool,
    pub(crate) custom_call_handles_record: bool,
}

// --- PJRT_FFI_Extension (version 3) -------------------------------------------------------------

pub(crate) type PJRT_FFI_Handler_TraitsBits = c_int;
pub(crate) const PJRT_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE: c_int = 1 << 0;

#[repr(C)]
pub(crate) struct PJRT_FFI_Type_Info {
    pub(crate) deleter: Option<unsafe extern "C" fn(*mut c_void)>,
    pub(crate) serialize: Option<unsafe extern "C" fn()>,
    pub(crate) deserialize: Option<unsafe extern "C" fn()>,
}

#[repr(C)]
pub(crate) struct PJRT_FFI_Type_Register_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) type_name: *const c_char,
    pub(crate) type_name_size: usize,
    pub(crate) type_id: i64,
    pub(crate) type_info: *mut PJRT_FFI_Type_Info,
}

impl Args for PJRT_FFI_Type_Register_Args {
    const SIZE: usize = std::mem::offset_of!(Self, type_info) + size_of::<*mut PJRT_FFI_Type_Info>();
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_FFI_UserData {
    pub(crate) type_id: i64,
    pub(crate) data: *mut c_void,
}

#[repr(C)]
pub(crate) struct PJRT_FFI_UserData_Add_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) context: *mut PJRT_ExecuteContext,
    pub(crate) user_data: PJRT_FFI_UserData,
}

impl Args for PJRT_FFI_UserData_Add_Args {
    const SIZE: usize = std::mem::offset_of!(Self, user_data) + size_of::<PJRT_FFI_UserData>();
}

#[repr(C)]
pub(crate) struct PJRT_FFI_Register_Handler_Args {
    pub(crate) struct_size: usize,
    pub(crate) target_name: *const c_char,
    pub(crate) target_name_size: usize,
    pub(crate) handler: *mut c_void,
    pub(crate) platform_name: *const c_char,
    pub(crate) platform_name_size: usize,
    pub(crate) traits: PJRT_FFI_Handler_TraitsBits,
}

impl Args for PJRT_FFI_Register_Handler_Args {
    const SIZE: usize = std::mem::offset_of!(Self, traits) + size_of::<PJRT_FFI_Handler_TraitsBits>();
}

#[repr(C)]
pub(crate) struct PJRT_FFI_Extension {
    pub(crate) base: PJRT_Extension_Base,
    pub(crate) type_register:
        Option<unsafe extern "C" fn(*mut PJRT_FFI_Type_Register_Args) -> *mut PJRT_Error>,
    pub(crate) user_data_add:
        Option<unsafe extern "C" fn(*mut PJRT_FFI_UserData_Add_Args) -> *mut PJRT_Error>,
    pub(crate) register_handler:
        Option<unsafe extern "C" fn(*mut PJRT_FFI_Register_Handler_Args) -> *mut PJRT_Error>,
}

// --- XLA FFI C API (0.5) ------------------------------------------------------------------------

pub(crate) const XLA_FFI_API_MAJOR: c_int = 0;
pub(crate) const XLA_FFI_API_MINOR: c_int = 5;

pub(crate) type XLA_FFI_InternalExtension_Type = c_int;
pub(crate) const XLA_FFI_Extension_Metadata: c_int = 1;

pub(crate) type XLA_FFI_Error_Code = c_int;
pub(crate) type XLA_FFI_DataType = c_int;
pub(crate) const XLA_FFI_DataType_TOKEN: c_int = 17;

pub(crate) type XLA_FFI_ArgType = c_int;
pub(crate) const XLA_FFI_ArgType_BUFFER: c_int = 1;

pub(crate) type XLA_FFI_RetType = c_int;
pub(crate) const XLA_FFI_RetType_BUFFER: c_int = 1;

pub(crate) type XLA_FFI_AttrType = c_int;
pub(crate) const XLA_FFI_AttrType_ARRAY: c_int = 1;
pub(crate) const XLA_FFI_AttrType_DICTIONARY: c_int = 2;
pub(crate) const XLA_FFI_AttrType_SCALAR: c_int = 3;
pub(crate) const XLA_FFI_AttrType_STRING: c_int = 4;

pub(crate) type XLA_FFI_ExecutionStage = c_int;
pub(crate) const XLA_FFI_ExecutionStage_INSTANTIATE: c_int = 0;
pub(crate) const XLA_FFI_ExecutionStage_PREPARE: c_int = 1;
pub(crate) const XLA_FFI_ExecutionStage_INITIALIZE: c_int = 2;
pub(crate) const XLA_FFI_ExecutionStage_EXECUTE: c_int = 3;
pub(crate) const XLA_FFI_ExecutionStage_RECORD: c_int = 4;

pub(crate) type XLA_FFI_Handler_Traits = u32;
pub(crate) type XLA_FFI_Handler = unsafe extern "C" fn(*mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error;
pub(crate) type XLA_FFI_Task = unsafe extern "C" fn(*mut c_void);

#[repr(C)]
pub(crate) struct XLA_FFI_Error {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct XLA_FFI_InvokeContext {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct XLA_FFI_Future {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct XLA_FFI_InternalApi {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct XLA_FFI_InternalExtension {
    pub(crate) struct_size: usize,
    pub(crate) type_: XLA_FFI_InternalExtension_Type,
    pub(crate) next: *mut XLA_FFI_InternalExtension,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XLA_FFI_ExtensionId {
    pub(crate) extension_type: i64,
    pub(crate) major_version: i32,
    pub(crate) minor_version: i32,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Extension {
    pub(crate) struct_size: usize,
    pub(crate) id: XLA_FFI_ExtensionId,
    pub(crate) next: *const XLA_FFI_Extension,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XLA_FFI_Api_Version {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) major_version: c_int,
    pub(crate) minor_version: c_int,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Error_Create_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) message: *const c_char,
    pub(crate) errc: XLA_FFI_Error_Code,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Error_GetDetails_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) error: *mut XLA_FFI_Error,
    pub(crate) message: *const c_char,
    pub(crate) errc: XLA_FFI_Error_Code,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Error_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) error: *mut XLA_FFI_Error,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Buffer {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) dtype: XLA_FFI_DataType,
    pub(crate) data: *mut c_void,
    pub(crate) rank: i64,
    pub(crate) dims: *mut i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XLA_FFI_ByteSpan {
    pub(crate) ptr: *const c_char,
    pub(crate) len: usize,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Scalar {
    pub(crate) dtype: XLA_FFI_DataType,
    pub(crate) value: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Array {
    pub(crate) dtype: XLA_FFI_DataType,
    pub(crate) size: usize,
    pub(crate) data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XLA_FFI_TypeId {
    pub(crate) type_id: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XLA_FFI_TypeInfo {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) deleter: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Future_Create_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) future: *mut XLA_FFI_Future,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Future_SetAvailable_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) future: *mut XLA_FFI_Future,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Future_SetError_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) future: *mut XLA_FFI_Future,
    pub(crate) error: *mut XLA_FFI_Error,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) size: i64,
    pub(crate) types: *mut XLA_FFI_ArgType,
    pub(crate) args: *mut *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Rets {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) size: i64,
    pub(crate) types: *mut XLA_FFI_RetType,
    pub(crate) rets: *mut *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Attrs {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) size: i64,
    pub(crate) types: *mut XLA_FFI_AttrType,
    pub(crate) names: *mut *mut XLA_FFI_ByteSpan,
    pub(crate) attrs: *mut *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_CallFrame {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) api: *const XLA_FFI_Api,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) stage: XLA_FFI_ExecutionStage,
    pub(crate) args: XLA_FFI_Args,
    pub(crate) rets: XLA_FFI_Rets,
    pub(crate) attrs: XLA_FFI_Attrs,
    pub(crate) future: *mut XLA_FFI_Future,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct XLA_FFI_Handler_Bundle {
    pub(crate) instantiate: Option<XLA_FFI_Handler>,
    pub(crate) prepare: Option<XLA_FFI_Handler>,
    pub(crate) initialize: Option<XLA_FFI_Handler>,
    pub(crate) execute: Option<XLA_FFI_Handler>,
    pub(crate) record: Option<XLA_FFI_Handler>,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Handler_Register_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) name: XLA_FFI_ByteSpan,
    pub(crate) platform: XLA_FFI_ByteSpan,
    pub(crate) bundle: XLA_FFI_Handler_Bundle,
    pub(crate) traits: XLA_FFI_Handler_Traits,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Type_Register_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) name: XLA_FFI_ByteSpan,
    pub(crate) type_id: *mut XLA_FFI_TypeId,
    pub(crate) type_info: *const XLA_FFI_TypeInfo,
}

#[repr(C)]
pub(crate) struct XLA_FFI_InvokeContext_FindExtension_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) extension_type: i64,
    pub(crate) extension: *const XLA_FFI_Extension,
}

#[repr(C)]
pub(crate) struct XLA_FFI_InvokeContext_Get_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) type_id: *mut XLA_FFI_TypeId,
    pub(crate) data: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_CustomOptions_Get_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) attrs: *const XLA_FFI_Attrs,
}

#[repr(C)]
pub(crate) struct XLA_FFI_State_Set_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) stage: XLA_FFI_ExecutionStage,
    pub(crate) type_id: *mut XLA_FFI_TypeId,
    pub(crate) state: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_State_Get_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) stage: XLA_FFI_ExecutionStage,
    pub(crate) type_id: *mut XLA_FFI_TypeId,
    pub(crate) state: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Stream_Get_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) stream: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_DeviceMemory_Allocate_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) size: usize,
    pub(crate) alignment: usize,
    pub(crate) data: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_DeviceMemory_Free_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) size: usize,
    pub(crate) data: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_ThreadPool_Schedule_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) task: Option<XLA_FFI_Task>,
    pub(crate) data: *mut c_void,
}

#[repr(C)]
pub(crate) struct XLA_FFI_ThreadPool_NumThreads_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) num_threads: *mut i64,
}

#[repr(C)]
pub(crate) struct XLA_FFI_RunId_Get_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) run_id: i64,
}

#[repr(C)]
pub(crate) struct XLA_FFI_DeviceOrdinal_Get_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) ctx: *mut XLA_FFI_InvokeContext,
    pub(crate) device_ordinal: i32,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Metadata {
    pub(crate) struct_size: usize,
    pub(crate) api_version: XLA_FFI_Api_Version,
    pub(crate) traits: XLA_FFI_Handler_Traits,
    pub(crate) state_type_id: XLA_FFI_TypeId,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Metadata_Extension {
    pub(crate) extension_base: XLA_FFI_InternalExtension,
    pub(crate) metadata: *mut XLA_FFI_Metadata,
}

#[repr(C)]
pub(crate) struct XLA_FFI_Api {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut XLA_FFI_InternalExtension,
    pub(crate) api_version: XLA_FFI_Api_Version,
    pub(crate) internal_api: *const XLA_FFI_InternalApi,
    pub(crate) XLA_FFI_Error_Create:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Error_Create_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_Error_GetDetails:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Error_GetDetails_Args)>,
    pub(crate) XLA_FFI_Error_Destroy:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Error_Destroy_Args)>,
    pub(crate) XLA_FFI_Handler_Register:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Handler_Register_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_Stream_Get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Stream_Get_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_Type_Register:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Type_Register_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_InvokeContext_Get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_InvokeContext_Get_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_State_Set:
        Option<unsafe extern "C" fn(*mut XLA_FFI_State_Set_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_State_Get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_State_Get_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_DeviceMemory_Allocate:
        Option<unsafe extern "C" fn(*mut XLA_FFI_DeviceMemory_Allocate_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_DeviceMemory_Free:
        Option<unsafe extern "C" fn(*mut XLA_FFI_DeviceMemory_Free_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_ThreadPool_Schedule:
        Option<unsafe extern "C" fn(*mut XLA_FFI_ThreadPool_Schedule_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_ThreadPool_NumThreads:
        Option<unsafe extern "C" fn(*mut XLA_FFI_ThreadPool_NumThreads_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_Future_Create:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Future_Create_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_Future_SetAvailable:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Future_SetAvailable_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_Future_SetError:
        Option<unsafe extern "C" fn(*mut XLA_FFI_Future_SetError_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_RunId_Get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_RunId_Get_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_DeviceOrdinal_Get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_DeviceOrdinal_Get_Args) -> *mut XLA_FFI_Error>,
    pub(crate) XLA_FFI_InvokeContext_FindExtension: Option<
        unsafe extern "C" fn(*mut XLA_FFI_InvokeContext_FindExtension_Args) -> *mut XLA_FFI_Error,
    >,
    pub(crate) XLA_FFI_CustomOptions_Get:
        Option<unsafe extern "C" fn(*mut XLA_FFI_CustomOptions_Get_Args) -> *mut XLA_FFI_Error>,
}

pub(crate) type PJRT_CallbackError = Option<unsafe extern "C" fn(PJRT_Error_Code, *const c_char, usize) -> *mut PJRT_Error>;

pub(crate) type PJRT_Error_PayloadVisitor = Option<unsafe extern "C" fn(*const c_char, usize, *const c_char, usize, *mut c_void)>;

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Buffer {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Client {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_CopyToDeviceStream {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Device {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_DeviceAssignmentSerialized {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_DeviceDescription {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Device_Attributes {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Event {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Executable {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_ExecuteContext {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Layouts_MemoryLayout {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_Layouts_SerializedLayout {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_LoadedExecutable {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_MultiSlice_Config {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_SerializedExecutable {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_SerializedTopology {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_TopologyDescription {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_FulfillAliasBufferCallback {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_AsyncTrackingEvent {
    _opaque: [u8; 0],
}

/// Only ever behind a pointer.
#[repr(C)]
pub(crate) struct PJRT_SerializedCompileOptions {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PJRT_Client_Load_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) compile_options: *const c_char,
    pub(crate) compile_options_size: usize,
    pub(crate) loaded_executable: *mut PJRT_LoadedExecutable,
}

impl Args for PJRT_Client_Load_Args {
    const SIZE: usize = std::mem::offset_of!(Self, loaded_executable) + size_of::<*mut PJRT_LoadedExecutable>();
}

#[repr(C)]
pub(crate) struct PJRT_Executable_GetCompileOptions_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) serialized_bytes: *const c_char,
    pub(crate) serialized_bytes_size: usize,
    pub(crate) serialized_compile_options: *mut PJRT_SerializedCompileOptions,
    pub(crate) serialized_compile_options_deleter: Option<unsafe extern "C" fn(*mut PJRT_SerializedCompileOptions)>,
}

impl Args for PJRT_Executable_GetCompileOptions_Args {
    const SIZE: usize = std::mem::offset_of!(Self, serialized_compile_options_deleter)
        + size_of::<Option<unsafe extern "C" fn(*mut PJRT_SerializedCompileOptions)>>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_CreateErrorBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) error_code: PJRT_Error_Code,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
    pub(crate) shape_dims: *const i64,
    pub(crate) shape_num_dims: usize,
    pub(crate) shape_element_type: PJRT_Buffer_Type,
    pub(crate) shape_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) payload: *const PJRT_NamedValue,
    pub(crate) num_payload: usize,
    pub(crate) device_layout: *mut PJRT_Buffer_MemoryLayout,
}

impl Args for PJRT_Client_CreateErrorBuffer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_CreateAliasBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) shape_dims: *const i64,
    pub(crate) shape_num_dims: usize,
    pub(crate) shape_element_type: PJRT_Buffer_Type,
    pub(crate) shape_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) alias_buffer: *mut PJRT_Buffer,
    pub(crate) fulfill_alias_buffer_cb: *mut PJRT_FulfillAliasBufferCallback,
}

impl Args for PJRT_Client_CreateAliasBuffer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, fulfill_alias_buffer_cb)
        + size_of::<*mut PJRT_FulfillAliasBufferCallback>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_FulfillAliasBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) status_code: PJRT_Error_Code,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
    pub(crate) fulfill_alias_buffer_cb: *mut PJRT_FulfillAliasBufferCallback,
}

impl Args for PJRT_Client_FulfillAliasBuffer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, fulfill_alias_buffer_cb)
        + size_of::<*mut PJRT_FulfillAliasBufferCallback>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_CopyRawToHostFuture_Callback_Args {
    pub(crate) struct_size: usize,
    pub(crate) callback_data: *mut c_void,
    pub(crate) error_code: PJRT_Error_Code,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
    pub(crate) dst: *mut c_void,
}

impl Args for PJRT_Buffer_CopyRawToHostFuture_Callback_Args {
    const SIZE: usize = std::mem::offset_of!(Self, dst) + size_of::<*mut c_void>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_CopyRawToHostFuture_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) offset: i64,
    pub(crate) transfer_size: i64,
    pub(crate) event: *mut PJRT_Event,
    pub(crate) callback_data: *mut c_void,
    pub(crate) future_ready_callback:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyRawToHostFuture_Callback_Args)>,
}

impl Args for PJRT_Buffer_CopyRawToHostFuture_Args {
    const SIZE: usize = std::mem::offset_of!(Self, future_ready_callback)
        + size_of::<Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyRawToHostFuture_Callback_Args)>>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_DonateWithControlDependency_Callback_Args {
    pub(crate) struct_size: usize,
    pub(crate) callback_data: *mut c_void,
    pub(crate) error_code: PJRT_Error_Code,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
}

impl Args for PJRT_Buffer_DonateWithControlDependency_Callback_Args {
    const SIZE: usize = std::mem::offset_of!(Self, error_message_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_Buffer_DonateWithControlDependency_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
    pub(crate) callback_data: *mut c_void,
    pub(crate) dependency_ready_callback:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_DonateWithControlDependency_Callback_Args)>,
    pub(crate) out_buffer: *mut PJRT_Buffer,
}

impl Args for PJRT_Buffer_DonateWithControlDependency_Args {
    const SIZE: usize = std::mem::offset_of!(Self, out_buffer) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_PoisonExecution_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) launch_id: i32,
    pub(crate) error_code: PJRT_Error_Code,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
    pub(crate) poisoned: bool,
    pub(crate) payload: *const PJRT_NamedValue,
    pub(crate) num_payload: usize,
}

impl Args for PJRT_Device_PoisonExecution_Args {
    const SIZE: usize = std::mem::offset_of!(Self, poisoned) + size_of::<bool>();
}

#[repr(C)]
pub(crate) struct PJRT_Device_CreateAsyncTrackingEvent_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) description: *const c_char,
    pub(crate) description_size: usize,
    pub(crate) event: *mut PJRT_AsyncTrackingEvent,
}

impl Args for PJRT_Device_CreateAsyncTrackingEvent_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_AsyncTrackingEvent>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncTrackingEvent_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_AsyncTrackingEvent,
}

impl Args for PJRT_AsyncTrackingEvent_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, event) + size_of::<*mut PJRT_AsyncTrackingEvent>();
}

#[repr(C)]
pub(crate) struct PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) topology: *const PJRT_TopologyDescription,
    pub(crate) memory_space_kind_id: c_int,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) element_type: PJRT_Buffer_Type,
    pub(crate) layout: *const PJRT_Buffer_MemoryLayout,
    pub(crate) serialized_shape: *const c_char,
    pub(crate) serialized_shape_size: usize,
    pub(crate) serialized_shape_deleter: Option<unsafe extern "C" fn(*const c_char)>,
}

impl Args for PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
    const SIZE: usize = std::mem::offset_of!(Self, serialized_shape_deleter)
        + size_of::<Option<unsafe extern "C" fn(*const c_char)>>();
}

#[repr(C)]
pub(crate) struct PJRT_ShapeSpec {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) element_type: PJRT_Buffer_Type,
}

impl Args for PJRT_ShapeSpec {
    const SIZE: usize = std::mem::offset_of!(Self, element_type) + size_of::<PJRT_Buffer_Type>();
}

#[repr(C)]
pub(crate) struct PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) shape_specs: *mut PJRT_ShapeSpec,
    pub(crate) num_shape_specs: usize,
    pub(crate) device_layouts: *mut *mut PJRT_Buffer_MemoryLayout,
    pub(crate) num_device_layouts: usize,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
}

impl Args for PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
    const SIZE: usize = std::mem::offset_of!(Self, transfer_manager)
        + size_of::<*mut PJRT_AsyncHostToDeviceTransferManager>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_Destroy_Args {
    const SIZE: usize = std::mem::offset_of!(Self, transfer_manager)
        + size_of::<*mut PJRT_AsyncHostToDeviceTransferManager>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) buffer_index: c_int,
    pub(crate) data: *const c_void,
    pub(crate) offset: i64,
    pub(crate) transfer_size: i64,
    pub(crate) is_last_transfer: bool,
    pub(crate) done_with_h2d_transfer: *mut PJRT_Event,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
    const SIZE: usize =
        std::mem::offset_of!(Self, done_with_h2d_transfer) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) buffer_index: c_int,
    pub(crate) data: *const c_void,
    pub(crate) shape_dims: *const i64,
    pub(crate) shape_num_dims: usize,
    pub(crate) shape_element_type: PJRT_Buffer_Type,
    pub(crate) shape_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) done_with_h2d_transfer: *mut PJRT_Event,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args {
    const SIZE: usize =
        std::mem::offset_of!(Self, done_with_h2d_transfer) + size_of::<*mut PJRT_Event>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) buffer_index: c_int,
    pub(crate) buffer_out: *mut PJRT_Buffer,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer_out) + size_of::<*mut PJRT_Buffer>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_Device_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) device_out: *mut PJRT_Device,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_Device_Args {
    const SIZE: usize = std::mem::offset_of!(Self, device_out) + size_of::<*mut PJRT_Device>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) buffer_count: usize,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer_count) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) buffer_index: c_int,
    pub(crate) buffer_size: usize,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args {
    const SIZE: usize = std::mem::offset_of!(Self, buffer_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) buffer_index: c_int,
    pub(crate) error_code: PJRT_Error_Code,
    pub(crate) error_message: *const c_char,
    pub(crate) error_message_size: usize,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
    const SIZE: usize = std::mem::offset_of!(Self, error_message_size) + size_of::<usize>();
}

#[repr(C)]
pub(crate) struct PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) transfer_manager: *mut PJRT_AsyncHostToDeviceTransferManager,
    pub(crate) transfer_metadata: *const PJRT_NamedValue,
    pub(crate) num_metadata: usize,
}

impl Args for PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args {
    const SIZE: usize = std::mem::offset_of!(Self, num_metadata) + size_of::<usize>();
}

pub(crate) const PJRT_Client_Load_Args_STRUCT_SIZE: usize = PJRT_Client_Load_Args::SIZE;
pub(crate) const PJRT_Executable_GetCompileOptions_Args_STRUCT_SIZE: usize =
    PJRT_Executable_GetCompileOptions_Args::SIZE;
pub(crate) const PJRT_Client_CreateErrorBuffer_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Client_CreateErrorBuffer_Args, device_layout)
        + size_of::<*mut PJRT_Buffer_MemoryLayout>();
pub(crate) const PJRT_Client_CreateAliasBuffer_Args_STRUCT_SIZE: usize =
    PJRT_Client_CreateAliasBuffer_Args::SIZE;
pub(crate) const PJRT_Client_FulfillAliasBuffer_Args_STRUCT_SIZE: usize =
    PJRT_Client_FulfillAliasBuffer_Args::SIZE;
pub(crate) const PJRT_Buffer_CopyRawToHostFuture_Callback_Args_STRUCT_SIZE: usize =
    PJRT_Buffer_CopyRawToHostFuture_Callback_Args::SIZE;
pub(crate) const PJRT_Buffer_CopyRawToHostFuture_Args_STRUCT_SIZE: usize =
    PJRT_Buffer_CopyRawToHostFuture_Args::SIZE;
pub(crate) const PJRT_Buffer_DonateWithControlDependency_Callback_Args_STRUCT_SIZE: usize =
    PJRT_Buffer_DonateWithControlDependency_Callback_Args::SIZE;
pub(crate) const PJRT_Buffer_DonateWithControlDependency_Args_STRUCT_SIZE: usize =
    PJRT_Buffer_DonateWithControlDependency_Args::SIZE;
pub(crate) const PJRT_Device_PoisonExecution_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Device_PoisonExecution_Args, num_payload) + size_of::<usize>();
pub(crate) const PJRT_Device_CreateAsyncTrackingEvent_Args_STRUCT_SIZE: usize =
    PJRT_Device_CreateAsyncTrackingEvent_Args::SIZE;
pub(crate) const PJRT_AsyncTrackingEvent_Destroy_Args_STRUCT_SIZE: usize =
    PJRT_AsyncTrackingEvent_Destroy_Args::SIZE;
pub(crate) const PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args_STRUCT_SIZE: usize =
    PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args::SIZE;
pub(crate) const PJRT_ShapeSpec_STRUCT_SIZE: usize = PJRT_ShapeSpec::SIZE;
pub(crate) const PJRT_Client_CreateBuffersForAsyncHostToDevice_Args_STRUCT_SIZE: usize =
    PJRT_Client_CreateBuffersForAsyncHostToDevice_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_Destroy_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_Destroy_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_TransferData_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_TransferData_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_Device_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_Device_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args::SIZE;
pub(crate) const PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args_STRUCT_SIZE: usize =
    PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args::SIZE;

// Published `*_STRUCT_SIZE` constants from `pjrt_c_api_{gpu,ffi}_extension.h` and `xla/ffi/api/c_api.h`.
// Each entry below is verified against the C compiler in `rime-pjrt-client/build.rs`.
pub(crate) const PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Gpu_Register_Custom_Call_Args, handler_record) + size_of::<*mut c_void>();
pub(crate) const PJRT_Gpu_Custom_Call_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Gpu_Custom_Call, custom_call_handles_record) + size_of::<bool>();
pub(crate) const PJRT_FFI_Type_Register_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_FFI_Type_Register_Args, type_info) + size_of::<*mut PJRT_FFI_Type_Info>();
pub(crate) const PJRT_FFI_UserData_Add_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_FFI_UserData_Add_Args, user_data) + size_of::<PJRT_FFI_UserData>();
pub(crate) const PJRT_FFI_Register_Handler_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_FFI_Register_Handler_Args, traits) + size_of::<c_int>();
pub(crate) const PJRT_FFI_Extension_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_FFI_Extension, register_handler)
        + size_of::<Option<unsafe extern "C" fn(*mut PJRT_FFI_Register_Handler_Args) -> *mut PJRT_Error>>();
pub(crate) const XLA_FFI_Api_Version_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Api_Version, minor_version) + size_of::<c_int>();
pub(crate) const XLA_FFI_Error_Create_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Error_Create_Args, errc) + size_of::<XLA_FFI_Error_Code>();
pub(crate) const XLA_FFI_Error_GetDetails_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Error_GetDetails_Args, errc) + size_of::<XLA_FFI_Error_Code>();
pub(crate) const XLA_FFI_Error_Destroy_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Error_Destroy_Args, error) + size_of::<*mut XLA_FFI_Error>();
pub(crate) const XLA_FFI_Buffer_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Buffer, dims) + size_of::<*mut i64>();
pub(crate) const XLA_FFI_TypeInfo_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_TypeInfo, deleter) + size_of::<Option<unsafe extern "C" fn(*mut c_void)>>();
pub(crate) const XLA_FFI_Future_Create_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Future_Create_Args, extension_start) + size_of::<*mut XLA_FFI_InternalExtension>();
pub(crate) const XLA_FFI_Future_SetAvailable_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Future_SetAvailable_Args, future) + size_of::<*mut XLA_FFI_Future>();
pub(crate) const XLA_FFI_Future_SetError_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Future_SetError_Args, error) + size_of::<*mut XLA_FFI_Error>();
pub(crate) const XLA_FFI_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Args, args) + size_of::<*mut *mut c_void>();
pub(crate) const XLA_FFI_Rets_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Rets, rets) + size_of::<*mut *mut c_void>();
pub(crate) const XLA_FFI_Attrs_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Attrs, attrs) + size_of::<*mut *mut c_void>();
pub(crate) const XLA_FFI_CallFrame_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_CallFrame, attrs) + size_of::<XLA_FFI_Attrs>();
pub(crate) const XLA_FFI_Handler_Register_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Handler_Register_Args, traits) + size_of::<XLA_FFI_Handler_Traits>();
pub(crate) const XLA_FFI_Type_Register_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Type_Register_Args, type_id) + size_of::<*mut XLA_FFI_TypeId>();
pub(crate) const XLA_FFI_InvokeContext_FindExtension_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_InvokeContext_FindExtension_Args, extension) + size_of::<*const XLA_FFI_Extension>();
pub(crate) const XLA_FFI_InvokeContext_Get_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_InvokeContext_Get_Args, data) + size_of::<*mut c_void>();
pub(crate) const XLA_FFI_CustomOptions_Get_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_CustomOptions_Get_Args, attrs) + size_of::<*const XLA_FFI_Attrs>();
pub(crate) const XLA_FFI_State_Set_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_State_Set_Args, state) + size_of::<*mut c_void>();
pub(crate) const XLA_FFI_State_Get_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_State_Get_Args, state) + size_of::<*mut c_void>();
pub(crate) const XLA_FFI_Stream_Get_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Stream_Get_Args, stream) + size_of::<*mut c_void>();
pub(crate) const XLA_FFI_DeviceMemory_Allocate_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_DeviceMemory_Allocate_Args, data) + size_of::<*mut c_void>();
pub(crate) const XLA_FFI_DeviceMemory_Free_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_DeviceMemory_Free_Args, data) + size_of::<*mut c_void>();
pub(crate) const XLA_FFI_ThreadPool_Schedule_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_ThreadPool_Schedule_Args, data) + size_of::<*mut c_void>();
pub(crate) const XLA_FFI_ThreadPool_NumThreads_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_ThreadPool_NumThreads_Args, num_threads) + size_of::<*mut i64>();
pub(crate) const XLA_FFI_RunId_Get_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_RunId_Get_Args, run_id) + size_of::<i64>();
pub(crate) const XLA_FFI_DeviceOrdinal_Get_Args_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_DeviceOrdinal_Get_Args, device_ordinal) + size_of::<i32>();
pub(crate) const XLA_FFI_Metadata_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Metadata, traits) + size_of::<XLA_FFI_Handler_Traits>();
pub(crate) const XLA_FFI_Metadata_Extension_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Metadata_Extension, metadata) + size_of::<*mut XLA_FFI_Metadata>();
pub(crate) const XLA_FFI_Api_STRUCT_SIZE: usize =
    std::mem::offset_of!(XLA_FFI_Api, XLA_FFI_CustomOptions_Get)
        + size_of::<Option<unsafe extern "C" fn(*mut XLA_FFI_CustomOptions_Get_Args) -> *mut XLA_FFI_Error>>();

/// The size of every struct declared here and the offset of every field, by its name in C.
pub(crate) fn layout() -> Vec<(&'static str, usize)> {
    macro_rules! of {
        ($($ty:ident { $($field:ident)* })*) => {
            vec![$(
                (stringify!($ty), size_of::<$ty>()),
                $((concat!(stringify!($ty), ".", stringify!($field)), std::mem::offset_of!($ty, $field)),)*
            )*]
        };
    }
    let mut entries = of! {
        PJRT_Extension_Base { struct_size type_ next }
        PJRT_Api_Version { struct_size extension_start major_version minor_version }
        PJRT_Error_Destroy_Args { struct_size extension_start error }
        PJRT_Error_Message_Args { struct_size extension_start error message message_size }
        PJRT_Error_FunctionTable {
            struct_size instance_size extension_start destroy message get_code for_each_payload
        }
        PJRT_Error { vtable }
        PJRT_Error_GetCode_Args { struct_size extension_start error code }
        PJRT_Error_ForEachPayload_Args { struct_size extension_start error visitor user_arg }
        PJRT_NamedValue { struct_size extension_start name name_size type_ value value_size }
        PJRT_Plugin_Initialize_Args { struct_size extension_start }
        PJRT_Plugin_Attributes_Args { struct_size extension_start attributes num_attributes }
        PJRT_Event_Destroy_Args { struct_size extension_start event }
        PJRT_Event_IsReady_Args { struct_size extension_start event is_ready }
        PJRT_Event_Error_Args { struct_size extension_start event }
        PJRT_Event_Await_Args { struct_size extension_start event }
        PJRT_Event_OnReady_Args { struct_size extension_start event callback user_arg }
        PJRT_Event_Create_Args { struct_size extension_start event }
        PJRT_Event_Set_Args { struct_size extension_start event error_code error_message error_message_size }
        PJRT_Memory_FunctionTable { struct_size extension_start instance_struct_size get_user_data set_user_data }
        PJRT_Memory { vtable local_device_id memory_kind_id }
        PJRT_KeyValueGetCallback_Args {
            struct_size extension_start key key_size timeout_in_ms callback_error user_arg value value_size
            value_deleter_callback
        }
        PJRT_KeyValueTryGetCallback_Args {
            struct_size extension_start key key_size callback_error user_arg value value_size value_deleter_callback
        }
        PJRT_KeyValuePutCallback_Args {
            struct_size extension_start key key_size value value_size callback_error user_arg
        }
        PJRT_Client_Create_Args {
            struct_size extension_start create_options num_options kv_get_callback kv_get_user_arg kv_put_callback
            kv_put_user_arg client kv_try_get_callback kv_try_get_user_arg
        }
        PJRT_Client_Destroy_Args { struct_size extension_start client }
        PJRT_Client_PlatformName_Args { struct_size extension_start client platform_name platform_name_size }
        PJRT_Client_ProcessIndex_Args { struct_size extension_start client process_index }
        PJRT_ProcessInfo { struct_size task_id incarnation_id state error_code error_message error_message_size }
        PJRT_Client_UpdateGlobalProcessInfo_Args { struct_size extension_start client process_infos num_process_infos }
        PJRT_Client_PlatformVersion_Args { struct_size extension_start client platform_version platform_version_size }
        PJRT_Client_TopologyDescription_Args { struct_size extension_start client topology }
        PJRT_Client_Devices_Args { struct_size extension_start client devices num_devices }
        PJRT_Client_AddressableDevices_Args {
            struct_size extension_start client addressable_devices num_addressable_devices
        }
        PJRT_Client_LookupDevice_Args { struct_size extension_start client id device }
        PJRT_Client_LookupAddressableDevice_Args {
            struct_size extension_start client local_hardware_id addressable_device
        }
        PJRT_Client_AddressableMemories_Args {
            struct_size extension_start client addressable_memories num_addressable_memories
        }
        PJRT_Program { struct_size extension_start code code_size format format_size }
        PJRT_Client_Compile_Args {
            struct_size extension_start client program compile_options compile_options_size executable
        }
        PJRT_Client_DefaultDeviceAssignment_Args {
            struct_size extension_start client num_replicas num_partitions default_assignment_size
            default_assignment
        }
        PJRT_Buffer_MemoryLayout_Tiled {
            struct_size extension_start minor_to_major minor_to_major_size tile_dims tile_dim_sizes num_tiles
        }
        PJRT_Buffer_MemoryLayout_Strides { struct_size extension_start byte_strides num_byte_strides }
        PJRT_Buffer_MemoryLayout { struct_size extension_start value type_ }
        PJRT_Client_BufferFromHostBuffer_Args {
            struct_size extension_start client data type_ dims num_dims byte_strides num_byte_strides
            host_buffer_semantics device memory device_layout done_with_host_buffer buffer
        }
        PJRT_DeviceDescription_Id_Args { struct_size extension_start device_description id }
        PJRT_DeviceDescription_ProcessIndex_Args { struct_size extension_start device_description process_index }
        PJRT_DeviceDescription_Attributes_Args {
            struct_size extension_start device_description num_attributes attributes
        }
        PJRT_DeviceDescription_Kind_Args {
            struct_size extension_start device_description device_kind device_kind_size
        }
        PJRT_DeviceDescription_DebugString_Args {
            struct_size extension_start device_description debug_string debug_string_size
        }
        PJRT_DeviceDescription_ToString_Args {
            struct_size extension_start device_description to_string to_string_size
        }
        PJRT_Device_GetDescription_Args { struct_size extension_start device device_description }
        PJRT_Device_IsAddressable_Args { struct_size extension_start device is_addressable }
        PJRT_Device_MemoryStats_Args {
            struct_size extension_start device bytes_in_use peak_bytes_in_use peak_bytes_in_use_is_set num_allocs num_allocs_is_set largest_alloc_size largest_alloc_size_is_set bytes_limit bytes_limit_is_set bytes_reserved bytes_reserved_is_set peak_bytes_reserved peak_bytes_reserved_is_set bytes_reservable_limit bytes_reservable_limit_is_set largest_free_block_bytes largest_free_block_bytes_is_set pool_bytes pool_bytes_is_set peak_pool_bytes peak_pool_bytes_is_set peak_allocated_bytes peak_allocated_bytes_is_set
        }
        PJRT_Device_LocalHardwareId_Args { struct_size extension_start device local_hardware_id }
        PJRT_Device_AddressableMemories_Args { struct_size extension_start device memories num_memories }
        PJRT_Device_DefaultMemory_Args { struct_size extension_start device memory }
        PJRT_Device_GetAttributes_Args {
            struct_size extension_start device attributes num_attributes device_attributes attributes_deleter
        }
        PJRT_Memory_Id_Args { struct_size extension_start memory id }
        PJRT_Memory_Kind_Args { struct_size extension_start memory kind kind_size }
        PJRT_Memory_Kind_Id_Args { struct_size extension_start memory kind_id }
        PJRT_Memory_DebugString_Args { struct_size extension_start memory debug_string debug_string_size }
        PJRT_Memory_ToString_Args { struct_size extension_start memory to_string to_string_size }
        PJRT_Memory_AddressableByDevices_Args { struct_size extension_start memory devices num_devices }
        PJRT_ExecuteContext_Create_Args { struct_size extension_start context }
        PJRT_ExecuteContext_Destroy_Args { struct_size extension_start context }
        PJRT_Executable_Destroy_Args { struct_size extension_start executable }
        PJRT_LoadedExecutable_Destroy_Args { struct_size extension_start executable }
        PJRT_LoadedExecutable_GetExecutable_Args { struct_size extension_start loaded_executable executable }
        PJRT_LoadedExecutable_GetDeviceAssignment_Args {
            struct_size extension_start executable serialized_bytes serialized_bytes_size
            serialized_device_assignment serialized_device_assignment_deleter
        }
        PJRT_Executable_Name_Args { struct_size extension_start executable executable_name executable_name_size }
        PJRT_Executable_NumReplicas_Args { struct_size extension_start executable num_replicas }
        PJRT_Executable_NumPartitions_Args { struct_size extension_start executable num_partitions }
        PJRT_LogicalDeviceIds { replica partition }
        PJRT_LoadedExecutable_AddressableDevices_Args {
            struct_size extension_start executable addressable_devices num_addressable_devices
        }
        PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args {
            struct_size extension_start executable addressable_device_logical_ids num_addressable_device_logical_ids
        }
        PJRT_Executable_OptimizedProgram_Args { struct_size extension_start executable program }
        PJRT_LoadedExecutable_Delete_Args { struct_size extension_start executable }
        PJRT_LoadedExecutable_IsDeleted_Args { struct_size extension_start executable is_deleted }
        PJRT_CopyToDeviceStream_Destroy_Args { struct_size extension_start stream }
        PJRT_CopyToDeviceStream_AddChunk_Args { struct_size extension_start stream chunk transfer_complete }
        PJRT_CopyToDeviceStream_TotalBytes_Args { struct_size extension_start stream total_bytes }
        PJRT_CopyToDeviceStream_GranuleSize_Args { struct_size extension_start stream granule_size_in_bytes }
        PJRT_CopyToDeviceStream_CurrentBytes_Args { struct_size extension_start stream current_bytes }
        PJRT_Chunk { data size deleter deleter_arg }
        PJRT_SendCallbackInfo { channel_id user_arg send_callback }
        PJRT_RecvCallbackInfo { channel_id user_arg recv_callback }
        PJRT_HloOutputCallbackInfo { user_arg callback callback_id num_operands }
        PJRT_ExecuteOptions {
            struct_size extension_start send_callbacks recv_callbacks num_send_ops num_recv_ops launch_id
            non_donatable_input_indices num_non_donatable_input_indices context call_location num_tasks task_ids
            incarnation_ids multi_slice_config use_major_to_minor_data_layout_for_callbacks hlo_output_callbacks
            num_hlo_output_callbacks custom_options num_custom_options
        }
        PJRT_LoadedExecutable_Execute_Args {
            struct_size extension_start executable options argument_lists num_devices num_args output_lists
            device_complete_events execute_device
        }
        PJRT_Executable_NumOutputs_Args { struct_size extension_start executable num_outputs }
        PJRT_Executable_SizeOfGeneratedCodeInBytes_Args { struct_size extension_start executable size_in_bytes }
        PJRT_Executable_Fingerprint_Args {
            struct_size extension_start executable executable_fingerprint executable_fingerprint_size
        }
        PJRT_Executable_GetCostAnalysis_Args { struct_size extension_start executable num_properties properties }
        PJRT_Executable_GetCompiledMemoryStats_Args {
            struct_size extension_start executable generated_code_size_in_bytes argument_size_in_bytes
            output_size_in_bytes alias_size_in_bytes temp_size_in_bytes host_generated_code_size_in_bytes
            host_argument_size_in_bytes host_output_size_in_bytes host_alias_size_in_bytes host_temp_size_in_bytes
            peak_memory_in_bytes total_size_in_bytes total_allocation_bytes indefinite_allocations
            peak_unpadded_heap_bytes
        }
        PJRT_Executable_OutputElementTypes_Args {
            struct_size extension_start executable output_types num_output_types
        }
        PJRT_Executable_OutputDimensions_Args { struct_size extension_start executable num_outputs dims dim_sizes }
        PJRT_Executable_ParameterMemoryKinds_Args {
            struct_size extension_start executable num_parameters memory_kinds memory_kind_sizes
        }
        PJRT_Executable_OutputMemoryKinds_Args {
            struct_size extension_start executable num_outputs memory_kinds memory_kind_sizes
        }
        PJRT_Executable_Serialize_Args {
            struct_size extension_start executable serialized_bytes serialized_bytes_size serialized_executable
            serialized_executable_deleter
        }
        PJRT_LoadOptions { struct_size computation_origin computation_origin_size multi_slice_config }
        PJRT_Executable_DeserializeAndLoad_Args {
            struct_size extension_start client serialized_executable serialized_executable_size loaded_executable
            overridden_serialized_compile_options overridden_serialized_compile_options_size load_options
        }
        PJRT_LoadedExecutable_Fingerprint_Args {
            struct_size extension_start executable executable_fingerprint executable_fingerprint_size
        }
        PJRT_Buffer_Destroy_Args { struct_size extension_start buffer }
        PJRT_Buffer_ElementType_Args { struct_size extension_start buffer type_ }
        PJRT_Buffer_Dimensions_Args { struct_size extension_start buffer dims num_dims }
        PJRT_Buffer_UnpaddedDimensions_Args { struct_size extension_start buffer unpadded_dims num_dims }
        PJRT_Buffer_DynamicDimensionIndices_Args {
            struct_size extension_start buffer dynamic_dim_indices num_dynamic_dims
        }
        PJRT_Buffer_GetMemoryLayout_Args { struct_size extension_start buffer layout }
        PJRT_Buffer_ToHostBuffer_Args { struct_size extension_start src host_layout dst dst_size event }
        PJRT_Buffer_OnDeviceSizeInBytes_Args { struct_size extension_start buffer on_device_size_in_bytes }
        PJRT_Buffer_Delete_Args { struct_size extension_start buffer }
        PJRT_Buffer_IsDeleted_Args { struct_size extension_start buffer is_deleted }
        PJRT_Buffer_CopyRawToHost_Args { struct_size extension_start buffer dst offset transfer_size event }
        PJRT_Buffer_CopyToDevice_Args { struct_size extension_start buffer dst_device dst_buffer }
        PJRT_Buffer_CopyToMemory_Args { struct_size extension_start buffer dst_memory dst_buffer }
        PJRT_Buffer_IsOnCpu_Args { struct_size extension_start buffer is_on_cpu }
        PJRT_Buffer_Device_Args { struct_size extension_start buffer device }
        PJRT_Buffer_Memory_Args { struct_size extension_start buffer memory }
        PJRT_Buffer_ReadyEvent_Args { struct_size extension_start buffer event }
        PJRT_Buffer_UnsafePointer_Args { struct_size extension_start buffer buffer_pointer }
        PJRT_Buffer_IncreaseExternalReferenceCount_Args { struct_size extension_start buffer }
        PJRT_Buffer_DecreaseExternalReferenceCount_Args { struct_size extension_start buffer }
        PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args { struct_size extension_start buffer device_memory_ptr }
        PJRT_Client_CreateViewOfDeviceBuffer_Args {
            struct_size extension_start client device_buffer_ptr dims num_dims element_type layout device
            on_delete_callback on_delete_callback_arg stream buffer memory is_mutable
        }
        PJRT_TopologyDescription_Create_Args {
            struct_size extension_start topology_name topology_name_size create_options num_options topology
        }
        PJRT_TopologyDescription_Destroy_Args { struct_size extension_start topology }
        PJRT_TopologyDescription_PlatformVersion_Args {
            struct_size extension_start topology platform_version platform_version_size
        }
        PJRT_TopologyDescription_PlatformName_Args {
            struct_size extension_start topology platform_name platform_name_size
        }
        PJRT_TopologyDescription_GetDeviceDescriptions_Args {
            struct_size extension_start topology descriptions num_descriptions
        }
        PJRT_TopologyDescription_Serialize_Args {
            struct_size extension_start topology serialized_bytes serialized_bytes_size serialized_topology
            serialized_topology_deleter
        }
        PJRT_TopologyDescription_Deserialize_Args {
            struct_size extension_start serialized_topology serialized_topology_size topology
        }
        PJRT_TopologyDescription_Fingerprint_Args { struct_size extension_start topology fingerprint }
        PJRT_Compile_Args {
            struct_size extension_start topology program compile_options compile_options_size client executable
        }
        PJRT_TopologyDescription_Attributes_Args { struct_size extension_start topology attributes num_attributes }
        PJRT_Api {
            struct_size extension_start pjrt_api_version Error_Destroy Error_Message Error_GetCode Plugin_Initialize
            Plugin_Attributes Event_Destroy Event_IsReady Event_Error Event_Await Event_OnReady Client_Create
            Client_Destroy Client_PlatformName Client_ProcessIndex Client_PlatformVersion Client_Devices
            Client_AddressableDevices Client_LookupDevice Client_LookupAddressableDevice Client_AddressableMemories
            Client_Compile Client_DefaultDeviceAssignment Client_BufferFromHostBuffer DeviceDescription_Id
            DeviceDescription_ProcessIndex DeviceDescription_Attributes DeviceDescription_Kind
            DeviceDescription_DebugString DeviceDescription_ToString Device_GetDescription Device_IsAddressable
            Device_LocalHardwareId Device_AddressableMemories Device_DefaultMemory Device_MemoryStats Memory_Id
            Memory_Kind Memory_DebugString Memory_ToString Memory_AddressableByDevices Executable_Destroy
            Executable_Name Executable_NumReplicas Executable_NumPartitions Executable_NumOutputs
            Executable_SizeOfGeneratedCodeInBytes Executable_GetCostAnalysis Executable_OutputMemoryKinds
            Executable_OptimizedProgram Executable_Serialize LoadedExecutable_Destroy LoadedExecutable_GetExecutable
            LoadedExecutable_AddressableDevices LoadedExecutable_Delete LoadedExecutable_IsDeleted
            LoadedExecutable_Execute Executable_DeserializeAndLoad LoadedExecutable_Fingerprint Buffer_Destroy
            Buffer_ElementType Buffer_Dimensions Buffer_UnpaddedDimensions Buffer_DynamicDimensionIndices
            Buffer_GetMemoryLayout Buffer_OnDeviceSizeInBytes Buffer_Device Buffer_Memory Buffer_Delete
            Buffer_IsDeleted Buffer_CopyToDevice Buffer_ToHostBuffer Buffer_IsOnCpu Buffer_ReadyEvent
            Buffer_UnsafePointer Buffer_IncreaseExternalReferenceCount Buffer_DecreaseExternalReferenceCount
            Buffer_OpaqueDeviceMemoryDataPointer CopyToDeviceStream_Destroy CopyToDeviceStream_AddChunk
            CopyToDeviceStream_TotalBytes CopyToDeviceStream_GranuleSize CopyToDeviceStream_CurrentBytes
            TopologyDescription_Create TopologyDescription_Destroy TopologyDescription_PlatformName
            TopologyDescription_PlatformVersion TopologyDescription_GetDeviceDescriptions
            TopologyDescription_Serialize TopologyDescription_Attributes Compile Executable_OutputElementTypes
            Executable_OutputDimensions Buffer_CopyToMemory Client_CreateViewOfDeviceBuffer Executable_Fingerprint
            Client_TopologyDescription Executable_GetCompiledMemoryStats Memory_Kind_Id ExecuteContext_Create
            ExecuteContext_Destroy Buffer_CopyRawToHost AsyncHostToDeviceTransferManager_Destroy
            AsyncHostToDeviceTransferManager_TransferData Client_CreateBuffersForAsyncHostToDevice
            AsyncHostToDeviceTransferManager_RetrieveBuffer AsyncHostToDeviceTransferManager_Device
            AsyncHostToDeviceTransferManager_BufferCount AsyncHostToDeviceTransferManager_BufferSize
            AsyncHostToDeviceTransferManager_SetBufferError AsyncHostToDeviceTransferManager_AddMetadata
            Client_DmaMap Client_DmaUnmap Client_CreateUninitializedBuffer Client_UpdateGlobalProcessInfo
            TopologyDescription_Deserialize Client_CreateAliasBuffer Client_FulfillAliasBuffer
            LoadedExecutable_GetDeviceAssignment Client_CreateErrorBuffer
            AsyncHostToDeviceTransferManager_TransferLiteral Buffer_CopyRawToHostFuture Device_PoisonExecution
            Device_CreateAsyncTrackingEvent AsyncTrackingEvent_Destroy Executable_GetCompileOptions
            Buffer_DonateWithControlDependency Event_Create Event_Set Device_GetAttributes Client_Load
            LoadedExecutable_AddressableDeviceLogicalIds Buffer_Bitcast Error_ForEachPayload
            TopologyDescription_Fingerprint Executable_ParameterMemoryKinds Device_ClearMemoryStats
            TopologyDescription_MakeCanonicalShapeForMemorySpace TopologyDescription_GetMemorySpaceKindIds
        }
        PJRT_Layouts_MemoryLayout_Destroy_Args { struct_size extension_start layout }
        PJRT_Layouts_MemoryLayout_Serialize_Args {
            struct_size extension_start layout serialized_bytes serialized_bytes_size serialized_layout
            serialized_layout_deleter
        }
        PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args { struct_size extension_start buffer layout }
        PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args {
            struct_size extension_start client type_ dims num_dims layout
        }
        PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args {
            struct_size extension_start topology_description type_ dims num_dims layout
        }
        PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args {
            struct_size extension_start executable num_outputs layouts
        }
        PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args {
            struct_size extension_start executable num_parameters layouts
        }
        PJRT_Layouts_Extension {
            base PJRT_Layouts_MemoryLayout_Destroy PJRT_Layouts_MemoryLayout_Serialize
            PJRT_Layouts_PJRT_Client_GetDefaultLayout PJRT_Layouts_PJRT_Buffer_MemoryLayout
            PJRT_Layouts_PJRT_Topology_GetDefaultLayout PJRT_Layouts_PJRT_Executable_GetOutputLayouts
            PJRT_Layouts_PJRT_Executable_GetParameterLayouts
        }
        PJRT_Shardings_PJRT_Executable_ParameterShardings_Args {
            struct_size extension_start executable num_parameters shardings sharding_sizes
        }
        PJRT_Shardings_PJRT_Executable_OutputShardings_Args {
            struct_size extension_start executable num_outputs shardings sharding_sizes
        }
        PJRT_Shardings_Extension {
            base PJRT_Shardings_PJRT_Executable_ParameterShardings
            PJRT_Shardings_PJRT_Executable_OutputShardings
        }
        PJRT_Get_Stream_For_External_Ready_Events_Args { struct_size device stream }
        PJRT_Wait_Until_Buffer_Ready_On_Stream_Args { struct_size stream buffer }
        PJRT_Stream_Extension { base get_stream wait_stream }
        PJRT_Client_CreateUninitializedBuffer_Args {
            struct_size extension_start client shape_dims shape_num_dims shape_element_type shape_layout device
            memory buffer
        }
        PJRT_Device_ClearMemoryStats_Args { struct_size extension_start device }
        PJRT_Buffer_Bitcast_Args {
            struct_size extension_start buffer element_type dims num_dims device_layout out_buffer
        }
        PJRT_TopologyDescription_GetMemorySpaceKindIds_Args {
            struct_size extension_start topology memory_space_kind_ids num_memory_space_kind_ids
        }
        PJRT_Gpu_Register_Custom_Call_Args {
            struct_size function_name function_name_size api_version handler_instantiate handler_prepare
            handler_initialize handler_execute traits handler_record
        }
        PJRT_Gpu_Custom_Call { base custom_call custom_call_handles_traits custom_call_handles_record }
        PJRT_FFI_Type_Info { deleter serialize deserialize }
        PJRT_FFI_Type_Register_Args { struct_size extension_start type_name type_name_size type_id type_info }
        PJRT_FFI_UserData { type_id data }
        PJRT_FFI_UserData_Add_Args { struct_size extension_start context user_data }
        PJRT_FFI_Register_Handler_Args {
            struct_size target_name target_name_size handler platform_name platform_name_size traits
        }
        PJRT_FFI_Extension { base type_register user_data_add register_handler }
        XLA_FFI_InternalExtension { struct_size type_ next }
        XLA_FFI_ExtensionId { extension_type major_version minor_version }
        XLA_FFI_Extension { struct_size id next }
        XLA_FFI_Api_Version { struct_size extension_start major_version minor_version }
        XLA_FFI_Error_Create_Args { struct_size extension_start message errc }
        XLA_FFI_Error_GetDetails_Args { struct_size extension_start error message errc }
        XLA_FFI_Error_Destroy_Args { struct_size extension_start error }
        XLA_FFI_Buffer { struct_size extension_start dtype data rank dims }
        XLA_FFI_ByteSpan { ptr len }
        XLA_FFI_Scalar { dtype value }
        XLA_FFI_Array { dtype size data }
        XLA_FFI_TypeId { type_id }
        XLA_FFI_TypeInfo { struct_size extension_start deleter }
        XLA_FFI_Future_Create_Args { struct_size extension_start future }
        XLA_FFI_Future_SetAvailable_Args { struct_size extension_start future }
        XLA_FFI_Future_SetError_Args { struct_size extension_start future error }
        XLA_FFI_Args { struct_size extension_start size types args }
        XLA_FFI_Rets { struct_size extension_start size types rets }
        XLA_FFI_Attrs { struct_size extension_start size types names attrs }
        XLA_FFI_CallFrame { struct_size extension_start api ctx stage args rets attrs future }
        XLA_FFI_Handler_Bundle { instantiate prepare initialize execute record }
        XLA_FFI_Handler_Register_Args { struct_size extension_start name platform bundle traits }
        XLA_FFI_Type_Register_Args { struct_size extension_start name type_id type_info }
        XLA_FFI_InvokeContext_FindExtension_Args { struct_size extension_start ctx extension_type extension }
        XLA_FFI_InvokeContext_Get_Args { struct_size extension_start ctx type_id data }
        XLA_FFI_CustomOptions_Get_Args { struct_size extension_start ctx attrs }
        XLA_FFI_State_Set_Args { struct_size extension_start ctx stage type_id state }
        XLA_FFI_State_Get_Args { struct_size extension_start ctx stage type_id state }
        XLA_FFI_Stream_Get_Args { struct_size extension_start ctx stream }
        XLA_FFI_DeviceMemory_Allocate_Args { struct_size extension_start ctx size alignment data }
        XLA_FFI_DeviceMemory_Free_Args { struct_size extension_start ctx size data }
        XLA_FFI_ThreadPool_Schedule_Args { struct_size extension_start ctx task data }
        XLA_FFI_ThreadPool_NumThreads_Args { struct_size extension_start ctx num_threads }
        XLA_FFI_RunId_Get_Args { struct_size extension_start ctx run_id }
        XLA_FFI_DeviceOrdinal_Get_Args { struct_size extension_start ctx device_ordinal }
        XLA_FFI_Metadata { struct_size api_version traits state_type_id }
        XLA_FFI_Metadata_Extension { extension_base metadata }
        XLA_FFI_Api {
            struct_size extension_start api_version internal_api XLA_FFI_Error_Create XLA_FFI_Error_GetDetails
            XLA_FFI_Error_Destroy XLA_FFI_Handler_Register XLA_FFI_Stream_Get XLA_FFI_Type_Register
            XLA_FFI_InvokeContext_Get XLA_FFI_State_Set XLA_FFI_State_Get XLA_FFI_DeviceMemory_Allocate
            XLA_FFI_DeviceMemory_Free XLA_FFI_ThreadPool_Schedule XLA_FFI_ThreadPool_NumThreads
            XLA_FFI_Future_Create XLA_FFI_Future_SetAvailable XLA_FFI_Future_SetError XLA_FFI_RunId_Get
            XLA_FFI_DeviceOrdinal_Get XLA_FFI_InvokeContext_FindExtension XLA_FFI_CustomOptions_Get
        }
        PJRT_Client_Load_Args {
            struct_size extension_start client executable compile_options compile_options_size loaded_executable
        }
        PJRT_Executable_GetCompileOptions_Args {
            struct_size extension_start executable serialized_bytes serialized_bytes_size serialized_compile_options
            serialized_compile_options_deleter
        }
        PJRT_Client_CreateErrorBuffer_Args {
            struct_size extension_start client error_code error_message error_message_size shape_dims shape_num_dims
            shape_element_type shape_layout memory buffer payload num_payload device_layout
        }
        PJRT_Client_CreateAliasBuffer_Args {
            struct_size extension_start client memory shape_dims shape_num_dims shape_element_type shape_layout
            alias_buffer fulfill_alias_buffer_cb
        }
        PJRT_Client_FulfillAliasBuffer_Args {
            struct_size extension_start client buffer status_code error_message error_message_size
            fulfill_alias_buffer_cb
        }
        PJRT_Buffer_CopyRawToHostFuture_Callback_Args {
            struct_size callback_data error_code error_message error_message_size dst
        }
        PJRT_Buffer_CopyRawToHostFuture_Args {
            struct_size extension_start buffer offset transfer_size event callback_data future_ready_callback
        }
        PJRT_Buffer_DonateWithControlDependency_Callback_Args {
            struct_size callback_data error_code error_message error_message_size
        }
        PJRT_Buffer_DonateWithControlDependency_Args {
            struct_size extension_start buffer callback_data dependency_ready_callback out_buffer
        }
        PJRT_Device_PoisonExecution_Args {
            struct_size extension_start device launch_id error_code error_message error_message_size poisoned payload
            num_payload
        }
        PJRT_Device_CreateAsyncTrackingEvent_Args {
            struct_size extension_start device description description_size event
        }
        PJRT_AsyncTrackingEvent_Destroy_Args { struct_size extension_start event }
        PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
            struct_size extension_start topology memory_space_kind_id dims num_dims element_type layout
            serialized_shape serialized_shape_size serialized_shape_deleter
        }
        PJRT_ShapeSpec { struct_size extension_start dims num_dims element_type }
        PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
            struct_size extension_start client shape_specs num_shape_specs device_layouts num_device_layouts memory
            transfer_manager
        }
        PJRT_AsyncHostToDeviceTransferManager_Destroy_Args { struct_size extension_start transfer_manager }
        PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
            struct_size extension_start transfer_manager buffer_index data offset transfer_size is_last_transfer
            done_with_h2d_transfer
        }
        PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args {
            struct_size extension_start transfer_manager buffer_index data shape_dims shape_num_dims shape_element_type
            shape_layout done_with_h2d_transfer
        }
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
            struct_size extension_start transfer_manager buffer_index buffer_out
        }
        PJRT_AsyncHostToDeviceTransferManager_Device_Args {
            struct_size extension_start transfer_manager device_out
        }
        PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args {
            struct_size extension_start transfer_manager buffer_count
        }
        PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args {
            struct_size extension_start transfer_manager buffer_index buffer_size
        }
        PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
            struct_size extension_start transfer_manager buffer_index error_code error_message error_message_size
        }
        PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args {
            struct_size extension_start transfer_manager transfer_metadata num_metadata
        }
    };
    entries.extend([
        ("PJRT_Client_Load_Args_STRUCT_SIZE", PJRT_Client_Load_Args_STRUCT_SIZE),
        ("PJRT_Executable_GetCompileOptions_Args_STRUCT_SIZE", PJRT_Executable_GetCompileOptions_Args_STRUCT_SIZE),
        ("PJRT_Client_CreateErrorBuffer_Args_STRUCT_SIZE", PJRT_Client_CreateErrorBuffer_Args_STRUCT_SIZE),
        ("PJRT_Client_CreateAliasBuffer_Args_STRUCT_SIZE", PJRT_Client_CreateAliasBuffer_Args_STRUCT_SIZE),
        ("PJRT_Client_FulfillAliasBuffer_Args_STRUCT_SIZE", PJRT_Client_FulfillAliasBuffer_Args_STRUCT_SIZE),
        (
            "PJRT_Buffer_CopyRawToHostFuture_Callback_Args_STRUCT_SIZE",
            PJRT_Buffer_CopyRawToHostFuture_Callback_Args_STRUCT_SIZE,
        ),
        ("PJRT_Buffer_CopyRawToHostFuture_Args_STRUCT_SIZE", PJRT_Buffer_CopyRawToHostFuture_Args_STRUCT_SIZE),
        (
            "PJRT_Buffer_DonateWithControlDependency_Callback_Args_STRUCT_SIZE",
            PJRT_Buffer_DonateWithControlDependency_Callback_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_Buffer_DonateWithControlDependency_Args_STRUCT_SIZE",
            PJRT_Buffer_DonateWithControlDependency_Args_STRUCT_SIZE,
        ),
        ("PJRT_Device_PoisonExecution_Args_STRUCT_SIZE", PJRT_Device_PoisonExecution_Args_STRUCT_SIZE),
        (
            "PJRT_Device_CreateAsyncTrackingEvent_Args_STRUCT_SIZE",
            PJRT_Device_CreateAsyncTrackingEvent_Args_STRUCT_SIZE,
        ),
        ("PJRT_AsyncTrackingEvent_Destroy_Args_STRUCT_SIZE", PJRT_AsyncTrackingEvent_Destroy_Args_STRUCT_SIZE),
        (
            "PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args_STRUCT_SIZE",
            PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args_STRUCT_SIZE,
        ),
        ("PJRT_ShapeSpec_STRUCT_SIZE", PJRT_ShapeSpec_STRUCT_SIZE),
        (
            "PJRT_Client_CreateBuffersForAsyncHostToDevice_Args_STRUCT_SIZE",
            PJRT_Client_CreateBuffersForAsyncHostToDevice_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_Destroy_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_Destroy_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_TransferData_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_TransferData_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_Device_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_Device_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args_STRUCT_SIZE,
        ),
        (
            "PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args_STRUCT_SIZE",
            PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args_STRUCT_SIZE,
        ),
        ("PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE", PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE),
        ("PJRT_Gpu_Custom_Call_STRUCT_SIZE", PJRT_Gpu_Custom_Call_STRUCT_SIZE),
        ("PJRT_FFI_Type_Register_Args_STRUCT_SIZE", PJRT_FFI_Type_Register_Args_STRUCT_SIZE),
        ("PJRT_FFI_UserData_Add_Args_STRUCT_SIZE", PJRT_FFI_UserData_Add_Args_STRUCT_SIZE),
        ("PJRT_FFI_Register_Handler_Args_STRUCT_SIZE", PJRT_FFI_Register_Handler_Args_STRUCT_SIZE),
        ("PJRT_FFI_Extension_STRUCT_SIZE", PJRT_FFI_Extension_STRUCT_SIZE),
        ("XLA_FFI_Api_Version_STRUCT_SIZE", XLA_FFI_Api_Version_STRUCT_SIZE),
        ("XLA_FFI_Error_Create_Args_STRUCT_SIZE", XLA_FFI_Error_Create_Args_STRUCT_SIZE),
        ("XLA_FFI_Error_GetDetails_Args_STRUCT_SIZE", XLA_FFI_Error_GetDetails_Args_STRUCT_SIZE),
        ("XLA_FFI_Error_Destroy_Args_STRUCT_SIZE", XLA_FFI_Error_Destroy_Args_STRUCT_SIZE),
        ("XLA_FFI_Buffer_STRUCT_SIZE", XLA_FFI_Buffer_STRUCT_SIZE),
        ("XLA_FFI_TypeInfo_STRUCT_SIZE", XLA_FFI_TypeInfo_STRUCT_SIZE),
        ("XLA_FFI_Future_Create_Args_STRUCT_SIZE", XLA_FFI_Future_Create_Args_STRUCT_SIZE),
        ("XLA_FFI_Future_SetAvailable_Args_STRUCT_SIZE", XLA_FFI_Future_SetAvailable_Args_STRUCT_SIZE),
        ("XLA_FFI_Future_SetError_Args_STRUCT_SIZE", XLA_FFI_Future_SetError_Args_STRUCT_SIZE),
        ("XLA_FFI_Args_STRUCT_SIZE", XLA_FFI_Args_STRUCT_SIZE),
        ("XLA_FFI_Rets_STRUCT_SIZE", XLA_FFI_Rets_STRUCT_SIZE),
        ("XLA_FFI_Attrs_STRUCT_SIZE", XLA_FFI_Attrs_STRUCT_SIZE),
        ("XLA_FFI_CallFrame_STRUCT_SIZE", XLA_FFI_CallFrame_STRUCT_SIZE),
        ("XLA_FFI_Handler_Register_Args_STRUCT_SIZE", XLA_FFI_Handler_Register_Args_STRUCT_SIZE),
        ("XLA_FFI_Type_Register_Args_STRUCT_SIZE", XLA_FFI_Type_Register_Args_STRUCT_SIZE),
        ("XLA_FFI_InvokeContext_FindExtension_Args_STRUCT_SIZE", XLA_FFI_InvokeContext_FindExtension_Args_STRUCT_SIZE),
        ("XLA_FFI_InvokeContext_Get_Args_STRUCT_SIZE", XLA_FFI_InvokeContext_Get_Args_STRUCT_SIZE),
        ("XLA_FFI_CustomOptions_Get_Args_STRUCT_SIZE", XLA_FFI_CustomOptions_Get_Args_STRUCT_SIZE),
        ("XLA_FFI_State_Set_Args_STRUCT_SIZE", XLA_FFI_State_Set_Args_STRUCT_SIZE),
        ("XLA_FFI_State_Get_Args_STRUCT_SIZE", XLA_FFI_State_Get_Args_STRUCT_SIZE),
        ("XLA_FFI_Stream_Get_Args_STRUCT_SIZE", XLA_FFI_Stream_Get_Args_STRUCT_SIZE),
        ("XLA_FFI_DeviceMemory_Allocate_Args_STRUCT_SIZE", XLA_FFI_DeviceMemory_Allocate_Args_STRUCT_SIZE),
        ("XLA_FFI_DeviceMemory_Free_Args_STRUCT_SIZE", XLA_FFI_DeviceMemory_Free_Args_STRUCT_SIZE),
        ("XLA_FFI_ThreadPool_Schedule_Args_STRUCT_SIZE", XLA_FFI_ThreadPool_Schedule_Args_STRUCT_SIZE),
        ("XLA_FFI_ThreadPool_NumThreads_Args_STRUCT_SIZE", XLA_FFI_ThreadPool_NumThreads_Args_STRUCT_SIZE),
        ("XLA_FFI_RunId_Get_Args_STRUCT_SIZE", XLA_FFI_RunId_Get_Args_STRUCT_SIZE),
        ("XLA_FFI_DeviceOrdinal_Get_Args_STRUCT_SIZE", XLA_FFI_DeviceOrdinal_Get_Args_STRUCT_SIZE),
        ("XLA_FFI_Metadata_STRUCT_SIZE", XLA_FFI_Metadata_STRUCT_SIZE),
        ("XLA_FFI_Metadata_Extension_STRUCT_SIZE", XLA_FFI_Metadata_Extension_STRUCT_SIZE),
        ("XLA_FFI_Api_STRUCT_SIZE", XLA_FFI_Api_STRUCT_SIZE),
    ]);
    entries
}
