//! XLA FFI 0.5 C-ABI runtime and PJRT `PJRT_FFI_Extension` / `PJRT_Gpu_Custom_Call` registries.
//!
//! All raw pointer assembly and `extern "C"` dispatch for external FFI / custom-call handlers is
//! isolated inside this module under `abi`'s `unsafe_code` boundary. Callers in `rime-pjrt`,
//! `rime-pjrt-cuda`, and `rime-pjrt-host` interact solely through the safe types exported here.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::offset_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{null, null_mut};
use std::sync::{Arc, Condvar, LazyLock, Mutex, PoisonError, RwLock};

use crate::abi::types::*;
use crate::compile::{Action, Compiled, Step};
use crate::program::{Composite, CustomCall, CustomConfig, FfiAttr, Op, Shape};
use crate::{Code, Element, Error};

/// Device scratch allocator hook supplied by GPU backends (`cuMemAllocFromPoolAsync` /
/// `cuMemFreeAsync` on the active execution stream).
pub trait ScratchAllocator: Send + Sync {
    fn allocate(&self, size: usize, alignment: usize) -> Result<u64, Error>;
    fn free(&self, ptr: u64, size: usize) -> Result<(), Error>;
}

// ------------------------------------------------------------------------------------------------
// Process-wide TypeRegistry & HandlerRegistry
// ------------------------------------------------------------------------------------------------

type DeleterFn = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct TypeEntry {
    deleter: Option<DeleterFn>,
}

struct TypeRegistry {
    next_id: i64,
    by_name: HashMap<String, i64>,
    by_id: HashMap<i64, TypeEntry>,
}

impl Default for TypeRegistry {
    fn default() -> Self {
        Self { next_id: 1, by_name: HashMap::new(), by_id: HashMap::new() }
    }
}

static TYPE_REGISTRY: LazyLock<Mutex<TypeRegistry>> = LazyLock::new(Mutex::default);

/// Registers an external type in the process-wide FFI type registry.
/// If `type_id == 0`, assigns and returns a fresh unique positive type ID; otherwise validates
/// consistency with any prior registration of `name`.
pub(crate) fn register_type(
    name: &str,
    type_id: i64,
    deleter: Option<DeleterFn>,
) -> Result<i64, Error> {
    let mut reg = TYPE_REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
    if type_id == 0 {
        if let Some(&existing) = reg.by_name.get(name) {
            return Err(Error::internal(format!(
                "Type name {name} already registered with type id {existing}"
            )));
        }
        let mut id = reg.next_id;
        while id == 0 || reg.by_id.contains_key(&id) {
            id = id.checked_add(1).ok_or_else(|| Error::internal("FFI type id space exhausted"))?;
        }
        reg.next_id = id.saturating_add(1);
        reg.by_name.insert(name.to_owned(), id);
        reg.by_id.insert(id, TypeEntry { deleter });
        return Ok(id);
    }
    if let Some(&existing) = reg.by_name.get(name) {
        if existing != type_id {
            return Err(Error::internal(format!(
                "Type name {name} already registered with type id {existing} vs {type_id}"
            )));
        }
        return Ok(type_id);
    }
    if reg.by_id.contains_key(&type_id) {
        return Err(Error::internal(format!(
            "Type id {type_id} is already registered under another name"
        )));
    }
    reg.by_name.insert(name.to_owned(), type_id);
    reg.by_id.insert(type_id, TypeEntry { deleter });
    Ok(type_id)
}

fn lookup_type_deleter(type_id: i64) -> Result<Option<DeleterFn>, Error> {
    let reg = TYPE_REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
    reg.by_id
        .get(&type_id)
        .map(|entry| entry.deleter)
        .ok_or_else(|| Error::internal(format!("Type id {type_id} is not registered with static registry")))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FfiPlatform {
    Host,
    Gpu,
}

impl FfiPlatform {
    pub(crate) const fn from_is_gpu(is_gpu: bool) -> Self {
        if is_gpu { Self::Gpu } else { Self::Host }
    }

    pub(crate) fn parse(name: &str) -> Result<Self, Error> {
        match name.to_ascii_lowercase().as_str() {
            "cuda" | "gpu" | "rime_cuda" => Ok(Self::Gpu),
            "host" | "cpu" | "rime_host" => Ok(Self::Host),
            _ => Err(Error::invalid(format!("unknown FFI platform `{name}`"))),
        }
    }
}

/// XLA FFI trait bit declaring a pure stream-ordered GPU handler safe for CUDA graph capture.
pub const COMMAND_BUFFER_COMPATIBLE: u32 = PJRT_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE as u32;

#[derive(Clone, Copy)]
struct RegisteredTyped {
    bundle: XLA_FFI_Handler_Bundle,
    traits: u32,
}

type LegacyCustomCallFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void, *const c_char, usize);

#[derive(Default)]
struct HandlerRegistry {
    typed: HashMap<(FfiPlatform, String), RegisteredTyped>,
    legacy: HashMap<(FfiPlatform, String), LegacyCustomCallFn>,
}

static HANDLER_REGISTRY: LazyLock<RwLock<HandlerRegistry>> = LazyLock::new(RwLock::default);

pub(crate) fn register_typed_handler(
    platform: FfiPlatform,
    name: &str,
    bundle: XLA_FFI_Handler_Bundle,
    traits: u32,
) -> Result<(), Error> {
    if bundle.execute.is_none() {
        return Err(Error::invalid(format!("FFI handler `{name}` requires a non-null execute function")));
    }
    let mut reg = HANDLER_REGISTRY.write().unwrap_or_else(PoisonError::into_inner);
    reg.typed.insert((platform, name.to_owned()), RegisteredTyped { bundle, traits });
    Ok(())
}

pub(crate) fn register_legacy_handler(
    platform: FfiPlatform,
    name: &str,
    handler: *mut c_void,
) -> Result<(), Error> {
    if handler.is_null() {
        return Err(Error::invalid(format!("custom call `{name}` handler cannot be null")));
    }
    // SAFETY: caller registered a C function pointer matching the untyped custom-call ABI.
    let func: LegacyCustomCallFn = unsafe { std::mem::transmute(handler) };
    let mut reg = HANDLER_REGISTRY.write().unwrap_or_else(PoisonError::into_inner);
    reg.legacy.insert((platform, name.to_owned()), func);
    Ok(())
}

const fn typed_handler_command_buffer_compatible(
    traits: u32,
    bundle: &XLA_FFI_Handler_Bundle,
) -> bool {
    (traits & COMMAND_BUFFER_COMPATIBLE) != 0
        && bundle.prepare.is_none()
        && bundle.initialize.is_none()
        && bundle.record.is_none()
}

/// Whether `target` is registered in this process for the selected backend (`is_gpu`) as typed FFI
/// (`typed == true`) or legacy custom call (`typed == false`).
pub fn is_registered(target: &str, typed: bool, is_gpu: bool) -> bool {
    let platform = FfiPlatform::from_is_gpu(is_gpu);
    let reg = HANDLER_REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    if typed {
        reg.typed.contains_key(&(platform, target.to_owned()))
    } else {
        reg.legacy.contains_key(&(platform, target.to_owned()))
    }
}

/// Whether `target` is registered on the GPU FFI platform with `COMMAND_BUFFER_COMPATIBLE` and an
/// execute-only handler bundle (no `prepare`/`initialize`/`record` host stages).
pub fn is_gpu_command_buffer_compatible(target: &str) -> bool {
    let reg = HANDLER_REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    reg.typed
        .get(&(FfiPlatform::Gpu, target.to_owned()))
        .is_some_and(|entry| typed_handler_command_buffer_compatible(entry.traits, &entry.bundle))
}

/// Single source of truth for whether an `Action::CustomCall` can be captured into a monolithic
/// GPU CUDA graph without host cuts (`api_version == 4`, `!has_side_effect`, and registered as a
/// stream-only `COMMAND_BUFFER_COMPATIBLE` GPU FFI handler).
pub fn is_capturable_gpu_custom_call(call: &CustomCall) -> bool {
    call.api_version == 4
        && !call.has_side_effect
        && is_gpu_command_buffer_compatible(&call.target)
}

#[cfg(test)]
pub(crate) fn register_noop_gpu_handler_for_test(name: &str, traits: u32) {
    unsafe extern "C" fn noop_exec(_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        null_mut()
    }
    let bundle = XLA_FFI_Handler_Bundle {
        instantiate: None,
        prepare: None,
        initialize: None,
        execute: Some(noop_exec),
        record: None,
    };
    let _ = register_typed_handler(FfiPlatform::Gpu, name, bundle, traits);
}

#[cfg(test)]
pub(crate) fn xla_ffi_api() -> &'static XLA_FFI_Api {
    &XLA_FFI_API.0
}

// ------------------------------------------------------------------------------------------------
// Per-execution FFI context (`PJRT_ExecuteContext`)
// ------------------------------------------------------------------------------------------------

/// Raw opaque pointer carried across thread-safe FFI context/state maps while preserving
/// strict pointer provenance (avoiding integer-to-pointer casts under Miri).
#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);

// SAFETY: XLA FFI user data and stage state pointers are opaque handles synchronized by the FFI
// runtime lifecycle and handler contract.
unsafe impl Send for SendPtr {}
// SAFETY: same as `Send`.
unsafe impl Sync for SendPtr {}

/// Named PJRT execution options carrying live bounded work. The shape
/// extents and per-stage launch geometry remain owned by the executable.
#[derive(Default)]
pub struct Workload {
    pub rows: Option<Vec<[u32; 3]>>,
    pub decode_steps: Option<u32>,
    pub loop_passes: Option<u32>,
    pub early_exit: Option<u32>,
    pub branch_selector: Option<u32>,
    pub moe_counts: Option<[u32; 2]>,
}

impl Workload {
    fn read(attrs: &[(String, FfiAttr)]) -> Result<Option<Self>, Error> {
        use crate::program::WorkField;
        let mut workload = None;
        for (name, value) in attrs {
            let Some(field) = WorkField::parse(name)? else { continue };
            let work = workload.get_or_insert_with(Self::default);
            let bad = || Error::invalid(format!("invalid {name}"));
            let word = |bytes: [u8; 8]| u32::try_from(i64::from_le_bytes(bytes)).map_err(|_| bad());
            let scalar = || match value {
                FfiAttr::Scalar { element: Element::S64, bytes } => word(bytes.as_slice().try_into().map_err(|_| bad())?),
                _ => Err(bad()),
            };
            let list = || {
                let FfiAttr::Array { element: Element::S64, count, bytes } = value else { return Err(bad()) };
                let (words, tail) = bytes.as_chunks::<8>();
                if !tail.is_empty() || words.len() != *count { return Err(bad()); }
                words.iter().copied().map(word).collect::<Result<Vec<_>, _>>()
            };
            match field {
                WorkField::DecodeSteps => work.decode_steps = Some(scalar()?),
                WorkField::LoopPasses => work.loop_passes = Some(scalar()?),
                WorkField::EarlyExit => work.early_exit = Some(scalar()?),
                WorkField::BranchSelector => work.branch_selector = Some(scalar()?),
                WorkField::MoeCounts => work.moe_counts = Some(list()?.try_into().map_err(|_| bad())?),
                WorkField::Rows => {
                    let values = list()?;
                    let (rows, tail) = values.as_chunks::<3>();
                    if !tail.is_empty() { return Err(bad()); }
                    work.rows = Some(rows.to_vec());
                }
            }
        }
        Ok(workload)
    }
}

/// Per-execution opaque FFI context holding `PJRT_FFI_UserData` entries and optional
/// per-execution custom options (`XLA_FFI_CustomOptions_Get`).
pub struct ExecutionContext {
    user_data: Mutex<HashMap<i64, SendPtr>>,
    custom_options: Option<Arc<EncodedAttrs>>,
    pub workload: Option<Workload>,
}

impl Default for ExecutionContext {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionContext {
    pub fn new() -> Self {
        Self { user_data: Mutex::default(), custom_options: None, workload: None }
    }

    pub(crate) fn insert_user_data(&self, type_id: i64, data: *mut c_void) -> Result<(), Error> {
        let mut map = self.user_data.lock().unwrap_or_else(PoisonError::into_inner);
        if map.contains_key(&type_id) {
            return Err(Error::with_code(
                Code::AlreadyExists,
                format!("user data for type id {type_id} is already set in execute context"),
            ));
        }
        map.insert(type_id, SendPtr(data));
        Ok(())
    }

    pub(crate) fn lookup_user_data(&self, type_id: i64) -> Result<*mut c_void, Error> {
        let map = self.user_data.lock().unwrap_or_else(PoisonError::into_inner);
        map.get(&type_id)
            .map(|p| p.0)
            .ok_or_else(|| Error::not_found(format!("user data for type id {type_id} not found")))
    }

    pub(crate) fn with_custom_options(&self, options: Vec<(String, FfiAttr)>) -> Result<Arc<Self>, Error> {
        Self::with_data(options, self.user_data.lock().unwrap_or_else(PoisonError::into_inner).clone())
    }

    pub fn from_custom_options(options: Vec<(String, FfiAttr)>) -> Result<Arc<Self>, Error> {
        Self::with_data(options, HashMap::new())
    }

    fn with_data(mut options: Vec<(String, FfiAttr)>, data: HashMap<i64, SendPtr>) -> Result<Arc<Self>, Error> {
        options.sort_by(|a, b| a.0.cmp(&b.0));
        if options.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Error::invalid("duplicate execution option"));
        }
        Ok(Arc::new(Self {
            user_data: Mutex::new(data),
            workload: Workload::read(&options)?,
            custom_options: Some(Arc::new(EncodedAttrs::try_new(&options)?)),
        }))
    }
}

// ------------------------------------------------------------------------------------------------
// Stable heap-pinned encoding of `XLA_FFI_Attrs`
// ------------------------------------------------------------------------------------------------

/// Converts little-endian bytes into an 8-byte-aligned raw allocation (`ptr`, `words`) via
/// `Box::into_raw` so moving the handle never invalidates pointers derived from it under Miri.
fn alloc_aligned_bytes(bytes: &[u8]) -> (*mut u64, usize) {
    let words = bytes.len().div_ceil(8).max(1);
    let mut out = vec![0u64; words].into_boxed_slice();
    // SAFETY: `out` has `words * 8 >= bytes.len()` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes.len());
    }
    let len = out.len();
    let ptr = Box::into_raw(out).cast::<u64>();
    (ptr, len)
}

fn alloc_raw_str(text: &str) -> (*mut u8, usize) {
    let boxed: Box<[u8]> = text.as_bytes().to_vec().into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed).cast::<u8>();
    (ptr, len)
}

/// Stable, read-only C-ABI encoding of a sorted `XLA_FFI_Attrs` dictionary.
/// All child allocations are held as raw pointers from `Box::into_raw` and freed in `Drop` so
/// moving `EncodedAttrs` never retags pointed-to heap memory under Miri Stacked Borrows.
struct EncodedAttrs {
    raw: *mut XLA_FFI_Attrs,
    types: (*mut XLA_FFI_AttrType, usize),
    name_ptrs: (*mut *mut XLA_FFI_ByteSpan, usize),
    attr_ptrs: (*mut *mut c_void, usize),
    raw_strs: Vec<(*mut u8, usize)>,
    raw_spans: Vec<*mut XLA_FFI_ByteSpan>,
    raw_words: Vec<(*mut u64, usize)>,
    raw_scalars: Vec<*mut XLA_FFI_Scalar>,
    raw_arrays: Vec<*mut XLA_FFI_Array>,
    _dicts: Vec<EncodedAttrs>,
}

// SAFETY: `EncodedAttrs` is immutable after construction; raw pointers inside exclusively own
// disjoint heap allocations released in `Drop`.
unsafe impl Send for EncodedAttrs {}
// SAFETY: same as `Send`; handlers only read attributes.
unsafe impl Sync for EncodedAttrs {}

impl Drop for EncodedAttrs {
    fn drop(&mut self) {
        // SAFETY: every pointer was created once by `Box::into_raw` in `EncodedAttrs::new`.
        unsafe {
            drop(Box::from_raw(self.raw));
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.types.0, self.types.1)));
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.name_ptrs.0,
                self.name_ptrs.1,
            )));
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.attr_ptrs.0,
                self.attr_ptrs.1,
            )));
            for &ptr in &self.raw_scalars {
                drop(Box::from_raw(ptr));
            }
            for &ptr in &self.raw_arrays {
                drop(Box::from_raw(ptr));
            }
            for &ptr in &self.raw_spans {
                drop(Box::from_raw(ptr));
            }
            for &(ptr, len) in &self.raw_words {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
            }
            for &(ptr, len) in &self.raw_strs {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
            }
        }
    }
}

fn validate_attrs(attrs: &[(String, FfiAttr)]) -> Result<(), Error> {
    let mut prev: Option<&str> = None;
    for (name, attr) in attrs {
        if let Some(p) = prev
            && name.as_str() <= p
        {
            return Err(Error::invalid(format!(
                "FFI attributes must be strictly sorted and unique (`{p}`, `{name}`)"
            )));
        }
        prev = Some(name.as_str());
        match attr {
            FfiAttr::Scalar { element, bytes } => {
                let want = element.bytes();
                if want == 0 || bytes.len() != want {
                    return Err(Error::invalid(format!(
                        "FFI scalar attribute `{name}` has {} bytes for {element} ({want} expected)",
                        bytes.len()
                    )));
                }
            }
            FfiAttr::Array { element, count, bytes } => {
                if !crate::abi::pjrt_abi::validate_ffi_array_bytes(element.bytes(), *count, bytes.len()) {
                    return Err(Error::invalid(format!(
                        "FFI array attribute `{name}` has {} bytes for {count} x {element}",
                        bytes.len()
                    )));
                }
            }
            FfiAttr::String(_) => {}
            FfiAttr::Dict(nested) => validate_attrs(nested)?,
        }
    }
    Ok(())
}

impl EncodedAttrs {
    fn try_new(sorted_attrs: &[(String, FfiAttr)]) -> Result<Self, Error> {
        validate_attrs(sorted_attrs)?;
        Ok(Self::new_validated(sorted_attrs))
    }

    fn new_validated(sorted_attrs: &[(String, FfiAttr)]) -> Self {
        let len = sorted_attrs.len();
        let (mut types, mut name_ptrs, mut attr_ptrs) =
            (Vec::with_capacity(len), Vec::with_capacity(len), Vec::with_capacity(len));
        let (mut raw_strs, mut raw_spans, mut raw_words, mut raw_scalars, mut raw_arrays, mut dicts) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

        for (name, attr) in sorted_attrs {
            let (name_ptr, name_len) = alloc_raw_str(name);
            raw_strs.push((name_ptr, name_len));
            let span_ptr = Box::into_raw(Box::new(XLA_FFI_ByteSpan {
                ptr: name_ptr.cast::<c_char>(),
                len: name_len,
            }));
            raw_spans.push(span_ptr);
            name_ptrs.push(span_ptr);

            match attr {
                FfiAttr::Scalar { element, bytes } => {
                    let (word_ptr, word_len) = alloc_aligned_bytes(bytes);
                    raw_words.push((word_ptr, word_len));
                    let scalar_ptr = Box::into_raw(Box::new(XLA_FFI_Scalar {
                        dtype: element.xla_ffi_dtype(),
                        value: word_ptr.cast::<c_void>(),
                    }));
                    raw_scalars.push(scalar_ptr);
                    types.push(XLA_FFI_AttrType_SCALAR);
                    attr_ptrs.push(scalar_ptr.cast::<c_void>());
                }
                FfiAttr::Array { element, count, bytes } => {
                    let (word_ptr, word_len) = alloc_aligned_bytes(bytes);
                    raw_words.push((word_ptr, word_len));
                    let array_ptr = Box::into_raw(Box::new(XLA_FFI_Array {
                        dtype: element.xla_ffi_dtype(),
                        size: *count,
                        data: if *count == 0 { null_mut() } else { word_ptr.cast::<c_void>() },
                    }));
                    raw_arrays.push(array_ptr);
                    types.push(XLA_FFI_AttrType_ARRAY);
                    attr_ptrs.push(array_ptr.cast::<c_void>());
                }
                FfiAttr::String(text) => {
                    let (str_ptr, str_len) = alloc_raw_str(text);
                    raw_strs.push((str_ptr, str_len));
                    let val_span = Box::into_raw(Box::new(XLA_FFI_ByteSpan {
                        ptr: str_ptr.cast::<c_char>(),
                        len: str_len,
                    }));
                    raw_spans.push(val_span);
                    types.push(XLA_FFI_AttrType_STRING);
                    attr_ptrs.push(val_span.cast::<c_void>());
                }
                FfiAttr::Dict(nested) => {
                    let encoded = Self::new_validated(nested);
                    let dict_ptr = encoded.raw;
                    dicts.push(encoded);
                    types.push(XLA_FFI_AttrType_DICTIONARY);
                    attr_ptrs.push(dict_ptr.cast::<c_void>());
                }
            }
        }

        let types_box = types.into_boxed_slice();
        let types_len = types_box.len();
        let types_ptr = Box::into_raw(types_box).cast::<XLA_FFI_AttrType>();

        let name_ptrs_box = name_ptrs.into_boxed_slice();
        let name_ptrs_len = name_ptrs_box.len();
        let name_ptrs_ptr = Box::into_raw(name_ptrs_box).cast::<*mut XLA_FFI_ByteSpan>();

        let attr_ptrs_box = attr_ptrs.into_boxed_slice();
        let attr_ptrs_len = attr_ptrs_box.len();
        let attr_ptrs_ptr = Box::into_raw(attr_ptrs_box).cast::<*mut c_void>();

        let raw = Box::into_raw(Box::new(XLA_FFI_Attrs {
            struct_size: XLA_FFI_Attrs_STRUCT_SIZE,
            extension_start: null_mut(),
            size: len as i64,
            types: if len == 0 { null_mut() } else { types_ptr },
            names: if len == 0 { null_mut() } else { name_ptrs_ptr },
            attrs: if len == 0 { null_mut() } else { attr_ptrs_ptr },
        }));
        Self {
            raw,
            types: (types_ptr, types_len),
            name_ptrs: (name_ptrs_ptr, name_ptrs_len),
            attr_ptrs: (attr_ptrs_ptr, attr_ptrs_len),
            raw_strs,
            raw_spans,
            raw_words,
            raw_scalars,
            raw_arrays,
            _dicts: dicts,
        }
    }

    fn as_raw(&self) -> XLA_FFI_Attrs {
        // SAFETY: `self.raw` is valid and immutable for `&self`.
        unsafe {
            let r = &*self.raw;
            XLA_FFI_Attrs {
                struct_size: r.struct_size,
                extension_start: r.extension_start,
                size: r.size,
                types: r.types,
                names: r.names,
                attrs: r.attrs,
            }
        }
    }

    fn as_ptr(&self) -> *const XLA_FFI_Attrs {
        self.raw.cast_const()
    }
}

static EMPTY_ATTRS: LazyLock<EncodedAttrs> = LazyLock::new(|| EncodedAttrs::new_validated(&[]));

// ------------------------------------------------------------------------------------------------
// Stage execution state (`XLA_FFI_State_Set` / `XLA_FFI_State_Get`) and async futures
// ------------------------------------------------------------------------------------------------

#[derive(Default)]
struct StageState {
    slot: Mutex<Option<(i64, SendPtr)>>,
}

impl StageState {
    fn set(&self, type_id: i64, ptr: *mut c_void) -> Result<(), Error> {
        let _ = lookup_type_deleter(type_id)?;
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_some() {
            return Err(Error::with_code(Code::AlreadyExists, "FFI execution state is already set"));
        }
        *slot = Some((type_id, SendPtr(ptr)));
        Ok(())
    }

    fn get(&self, type_id: i64) -> Result<*mut c_void, Error> {
        let slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        match *slot {
            Some((stored_id, ptr)) if stored_id == type_id => Ok(ptr.0),
            Some((stored_id, _)) => Err(Error::invalid(format!(
                "FFI execution state has type id {stored_id}, requested {type_id}"
            ))),
            None => Err(Error::not_found(format!(
                "FFI execution state for type id {type_id} is not set"
            ))),
        }
    }
}

impl Drop for StageState {
    fn drop(&mut self) {
        if let Some((type_id, ptr)) = self.slot.get_mut().unwrap_or_else(PoisonError::into_inner).take()
            && !ptr.0.is_null()
            && let Ok(Some(deleter)) = lookup_type_deleter(type_id)
        {
            // SAFETY: `ptr` was installed with `type_id` via `XLA_FFI_State_Set` and is deleted once on drop.
            unsafe { deleter(ptr.0) };
        }
    }
}

struct FfiFutureState {
    result: Mutex<Option<Result<(), Error>>>,
    ready: Condvar,
}

impl FfiFutureState {
    fn new() -> Arc<Self> {
        Arc::new(Self { result: Mutex::new(None), ready: Condvar::new() })
    }

    fn finish(&self, outcome: Result<(), Error>) {
        let mut guard = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(outcome);
        self.ready.notify_all();
    }

    fn wait(&self) -> Result<(), Error> {
        let mut guard = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.is_none() {
            guard = self.ready.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        guard.take().unwrap_or(Ok(()))
    }
}

// ------------------------------------------------------------------------------------------------
// Error object & `XLA_FFI_Api` vtable (0.5)
// ------------------------------------------------------------------------------------------------

struct FfiError {
    code: Code,
    message: CString,
}

fn give_ffi_error(err: Error) -> *mut XLA_FFI_Error {
    let sanitized = err.message.replace('\0', " ");
    let message = CString::new(sanitized).unwrap_or_default();
    Box::into_raw(Box::new(FfiError { code: err.code, message })).cast()
}

fn take_ffi_error(err: *mut XLA_FFI_Error) -> Result<(), Error> {
    if err.is_null() {
        return Ok(());
    }
    // SAFETY: every non-null `XLA_FFI_Error*` comes from `give_ffi_error` / `ffi_error_create`.
    let boxed = unsafe { Box::from_raw(err.cast::<FfiError>()) };
    Err(Error::with_code(boxed.code, boxed.message.to_string_lossy().into_owned()))
}

struct InvokeContext<'a> {
    device_ordinal: i32,
    run_id: i64,
    stream: Option<*mut c_void>,
    scratch: Option<&'a dyn ScratchAllocator>,
    exec_ctx: Option<&'a ExecutionContext>,
    instantiate_state: Option<&'a StageState>,
    prepare_state: Option<&'a StageState>,
    initialize_state: Option<&'a StageState>,
}

impl InvokeContext<'_> {
    fn stage_state(&self, stage: XLA_FFI_ExecutionStage) -> Result<&StageState, Error> {
        match stage {
            XLA_FFI_ExecutionStage_INSTANTIATE => self
                .instantiate_state
                .ok_or_else(|| Error::precondition("instantiate state is unavailable")),
            XLA_FFI_ExecutionStage_PREPARE => self
                .prepare_state
                .ok_or_else(|| Error::precondition("prepare state is unavailable")),
            XLA_FFI_ExecutionStage_INITIALIZE => self
                .initialize_state
                .ok_or_else(|| Error::precondition("initialize state is unavailable")),
            other => Err(Error::invalid(format!("execution stage {other} has no state"))),
        }
    }
}

fn ffi_call(body: impl FnOnce() -> Result<(), Error>) -> *mut XLA_FFI_Error {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => null_mut(),
        Ok(Err(err)) => give_ffi_error(err),
        Err(_) => give_ffi_error(Error::internal("FFI runtime callback panicked")),
    }
}

unsafe fn check_ffi_size(actual: usize, min_expected: usize, what: &str) -> Result<(), Error> {
    if !crate::abi::pjrt_abi::validate_struct_size(actual, min_expected) {
        return Err(Error::invalid(format!(
            "Unexpected {what} size: expected at least {min_expected}, got {actual}"
        )));
    }
    Ok(())
}

unsafe fn byte_span_str(span: XLA_FFI_ByteSpan) -> Result<String, Error> {
    // SAFETY: caller provides `span.len` readable bytes at `span.ptr` when `span.len > 0`.
    let bytes = unsafe {
        crate::abi::pjrt_abi::read_raw_byte_slice(
            span.ptr.cast::<u8>(),
            span.len,
            isize::MAX as usize,
            core::marker::PhantomData,
        )
    }
    .map_err(Error::invalid)?;
    String::from_utf8(bytes.to_vec()).map_err(|_| Error::invalid("FFI byte span is not UTF-8"))
}

unsafe extern "C" fn ffi_error_create(args: *mut XLA_FFI_Error_Create_Args) -> *mut XLA_FFI_Error {
    if args.is_null() {
        return give_ffi_error(Error::invalid("XLA_FFI_Error_Create_Args is null"));
    }
    // SAFETY: caller provides valid `XLA_FFI_Error_Create_Args`.
    unsafe {
        if let Err(err) = check_ffi_size(
            (*args).struct_size,
            XLA_FFI_Error_Create_Args_STRUCT_SIZE,
            "XLA_FFI_Error_Create_Args",
        ) {
            return give_ffi_error(err);
        }
        let code = Code::from_i32((*args).errc).unwrap_or(Code::Internal);
        let msg = if (*args).message.is_null() {
            String::new()
        } else {
            CStr::from_ptr((*args).message).to_string_lossy().into_owned()
        };
        give_ffi_error(Error::with_code(code, msg))
    }
}

unsafe extern "C" fn ffi_error_get_details(args: *mut XLA_FFI_Error_GetDetails_Args) {
    if args.is_null() {
        return;
    }
    // SAFETY: caller provides at least the v0.3 prefix `{ struct_size, extension_start, error, message }`.
    unsafe {
        let v03 = offset_of!(XLA_FFI_Error_GetDetails_Args, message) + size_of::<*const c_char>();
        let size = (*args).struct_size;
        if size < v03 || (*args).error.is_null() {
            return;
        }
        let err = &*(*args).error.cast::<FfiError>();
        (*args).message = err.message.as_ptr();
        if size >= XLA_FFI_Error_GetDetails_Args_STRUCT_SIZE {
            (*args).errc = err.code as XLA_FFI_Error_Code;
        }
    }
}

unsafe extern "C" fn ffi_error_destroy(args: *mut XLA_FFI_Error_Destroy_Args) {
    if args.is_null() {
        return;
    }
    // SAFETY: caller owns `args.error` created by `ffi_error_create` and destroys it once.
    unsafe {
        if (*args).struct_size >= XLA_FFI_Error_Destroy_Args_STRUCT_SIZE && !(*args).error.is_null() {
            drop(Box::from_raw((*args).error.cast::<FfiError>()));
        }
    }
}

#[repr(C)]
struct HandlerBundleV0 {
    instantiate: Option<XLA_FFI_Handler>,
    prepare: Option<XLA_FFI_Handler>,
    initialize: Option<XLA_FFI_Handler>,
    execute: Option<XLA_FFI_Handler>,
}

#[repr(C)]
struct HandlerRegisterArgsV0 {
    struct_size: usize,
    extension_start: *mut XLA_FFI_InternalExtension,
    name: XLA_FFI_ByteSpan,
    platform: XLA_FFI_ByteSpan,
    bundle: HandlerBundleV0,
    traits: XLA_FFI_Handler_Traits,
}

unsafe extern "C" fn ffi_handler_register(
    args: *mut XLA_FFI_Handler_Register_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_Handler_Register_Args is null"));
        }
        // SAFETY: caller passes either V0 (4-slot bundle) or current (5-slot bundle) args.
        unsafe {
            let v0_size = offset_of!(HandlerRegisterArgsV0, traits) + size_of::<XLA_FFI_Handler_Traits>();
            let size = (*args).struct_size;
            check_ffi_size(size, v0_size, "XLA_FFI_Handler_Register_Args")?;
            let (name_span, platform_span, bundle, traits) = if size == v0_size {
                let v0 = args.cast::<HandlerRegisterArgsV0>().read_unaligned();
                (
                    v0.name,
                    v0.platform,
                    XLA_FFI_Handler_Bundle {
                        instantiate: v0.bundle.instantiate,
                        prepare: v0.bundle.prepare,
                        initialize: v0.bundle.initialize,
                        execute: v0.bundle.execute,
                        record: None,
                    },
                    v0.traits,
                )
            } else {
                check_ffi_size(
                    size,
                    XLA_FFI_Handler_Register_Args_STRUCT_SIZE,
                    "XLA_FFI_Handler_Register_Args",
                )?;
                ((*args).name, (*args).platform, (*args).bundle, (*args).traits)
            };
            let name = byte_span_str(name_span)?;
            let platform = FfiPlatform::parse(&byte_span_str(platform_span)?)?;
            register_typed_handler(platform, &name, bundle, traits)
        }
    })
}

unsafe extern "C" fn ffi_stream_get(args: *mut XLA_FFI_Stream_Get_Args) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_Stream_Get_Args is null"));
        }
        // SAFETY: `ctx` is an `InvokeContext` live for the duration of the FFI invocation.
        unsafe {
            check_ffi_size((*args).struct_size, XLA_FFI_Stream_Get_Args_STRUCT_SIZE, "XLA_FFI_Stream_Get_Args")?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            let stream = ctx.stream.ok_or_else(|| Error::unimplemented("XLA FFI GPU stream on this backend"))?;
            (*args).stream = stream;
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_type_register(args: *mut XLA_FFI_Type_Register_Args) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_Type_Register_Args is null"));
        }
        // SAFETY: caller provides `name`, `type_id`, and `type_info`; upstream `c_api.h` defines
        // `XLA_FFI_Type_Register_Args_STRUCT_SIZE` through `type_id` while `Ffi::RegisterTypeId`
        // populates `type_info` on the full struct.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_Type_Register_Args_STRUCT_SIZE,
                "XLA_FFI_Type_Register_Args",
            )?;
            if (*args).type_id.is_null() {
                return Err(Error::invalid("XLA_FFI_Type_Register_Args.type_id is null"));
            }
            let name = byte_span_str((*args).name)?;
            let deleter = if !(*args).type_info.is_null() {
                let info = &*(*args).type_info;
                if info.struct_size >= XLA_FFI_TypeInfo_STRUCT_SIZE { info.deleter } else { None }
            } else {
                None
            };
            let assigned = register_type(&name, (*(*args).type_id).type_id, deleter)?;
            (*(*args).type_id).type_id = assigned;
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_invoke_context_get(
    args: *mut XLA_FFI_InvokeContext_Get_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_InvokeContext_Get_Args is null"));
        }
        // SAFETY: `ctx` is a live `InvokeContext` and `type_id` is a valid pointer.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_InvokeContext_Get_Args_STRUCT_SIZE,
                "XLA_FFI_InvokeContext_Get_Args",
            )?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            let type_id = (*args).type_id.as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_TypeId is null"))?.type_id;
            let exec_ctx = ctx.exec_ctx.ok_or_else(|| {
                Error::not_found(format!("no execute context user data for type id {type_id}"))
            })?;
            (*args).data = exec_ctx.lookup_user_data(type_id)?;
            Ok(())
        }
    })
}

#[repr(C)]
struct StateArgsV02 {
    struct_size: usize,
    extension_start: *mut XLA_FFI_InternalExtension,
    ctx: *mut XLA_FFI_InvokeContext,
    type_id: *mut XLA_FFI_TypeId,
    state: *mut c_void,
}

unsafe extern "C" fn ffi_state_set(args: *mut XLA_FFI_State_Set_Args) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_State_Set_Args is null"));
        }
        // SAFETY: handles both v0.2 (implicit INSTANTIATE stage) and current struct layout.
        unsafe {
            let v02_size = offset_of!(StateArgsV02, state) + size_of::<*mut c_void>();
            let size = (*args).struct_size;
            let (ctx_ptr, stage, type_id_ptr, state_ptr) = if size == v02_size {
                let v02 = args.cast::<StateArgsV02>().read_unaligned();
                (v02.ctx, XLA_FFI_ExecutionStage_INSTANTIATE, v02.type_id, v02.state)
            } else {
                check_ffi_size(size, XLA_FFI_State_Set_Args_STRUCT_SIZE, "XLA_FFI_State_Set_Args")?;
                ((*args).ctx, (*args).stage, (*args).type_id, (*args).state)
            };
            let ctx = ctx_ptr.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            let type_id = type_id_ptr.as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_TypeId is null"))?.type_id;
            ctx.stage_state(stage)?.set(type_id, state_ptr)
        }
    })
}

unsafe extern "C" fn ffi_state_get(args: *mut XLA_FFI_State_Get_Args) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_State_Get_Args is null"));
        }
        // SAFETY: handles both v0.2 (implicit INSTANTIATE stage) and current struct layout.
        unsafe {
            let v02_size = offset_of!(StateArgsV02, state) + size_of::<*mut c_void>();
            let size = (*args).struct_size;
            if size == v02_size {
                let mut v02 = args.cast::<StateArgsV02>().read_unaligned();
                let ctx = v02.ctx.cast::<InvokeContext<'_>>().as_ref()
                    .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
                let type_id = v02.type_id.as_ref()
                    .ok_or_else(|| Error::invalid("XLA_FFI_TypeId is null"))?.type_id;
                v02.state = ctx.stage_state(XLA_FFI_ExecutionStage_INSTANTIATE)?.get(type_id)?;
                args.cast::<StateArgsV02>().write_unaligned(v02);
                return Ok(());
            }
            check_ffi_size(size, XLA_FFI_State_Get_Args_STRUCT_SIZE, "XLA_FFI_State_Get_Args")?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            let type_id = (*args).type_id.as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_TypeId is null"))?.type_id;
            (*args).state = ctx.stage_state((*args).stage)?.get(type_id)?;
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_device_memory_allocate(
    args: *mut XLA_FFI_DeviceMemory_Allocate_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_DeviceMemory_Allocate_Args is null"));
        }
        // SAFETY: `ctx` is a live `InvokeContext` for this FFI call.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_DeviceMemory_Allocate_Args_STRUCT_SIZE,
                "XLA_FFI_DeviceMemory_Allocate_Args",
            )?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            let scratch = ctx.scratch.ok_or_else(|| {
                Error::unimplemented("device scratch allocation on this backend")
            })?;
            let align = (*args).alignment.max(1);
            if !align.is_power_of_two() {
                return Err(Error::invalid(format!("unsupported scratch alignment {align}")));
            }
            let ptr = scratch.allocate((*args).size, align)?;
            (*args).data = ptr as *mut c_void;
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_device_memory_free(
    args: *mut XLA_FFI_DeviceMemory_Free_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_DeviceMemory_Free_Args is null"));
        }
        // SAFETY: `ctx` is a live `InvokeContext` for this FFI call.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_DeviceMemory_Free_Args_STRUCT_SIZE,
                "XLA_FFI_DeviceMemory_Free_Args",
            )?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            let scratch = ctx.scratch.ok_or_else(|| {
                Error::unimplemented("device scratch deallocation on this backend")
            })?;
            scratch.free((*args).data as u64, (*args).size)
        }
    })
}

unsafe extern "C" fn ffi_thread_pool_schedule(
    args: *mut XLA_FFI_ThreadPool_Schedule_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_ThreadPool_Schedule_Args is null"));
        }
        // SAFETY: XLA FFI explicitly permits running scheduled tasks inline on the caller thread.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_ThreadPool_Schedule_Args_STRUCT_SIZE,
                "XLA_FFI_ThreadPool_Schedule_Args",
            )?;
            let task = (*args).task.ok_or_else(|| Error::invalid("XLA_FFI_Task is null"))?;
            task((*args).data);
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_thread_pool_num_threads(
    args: *mut XLA_FFI_ThreadPool_NumThreads_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_ThreadPool_NumThreads_Args is null"));
        }
        // SAFETY: caller provides writable `num_threads` output pointer.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_ThreadPool_NumThreads_Args_STRUCT_SIZE,
                "XLA_FFI_ThreadPool_NumThreads_Args",
            )?;
            if (*args).num_threads.is_null() {
                return Err(Error::invalid("num_threads pointer is null"));
            }
            (*args).num_threads.write(1);
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_future_create(
    args: *mut XLA_FFI_Future_Create_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_Future_Create_Args is null"));
        }
        // SAFETY: `Arc::into_raw` hands one refcount to the future settler (`SetAvailable`/`SetError`),
        // while `call_frame->future` lookup uses the same pointer address as key into `FUTURE_WAITERS`.
        // Note: upstream `c_api.h` defines `XLA_FFI_Future_Create_Args_STRUCT_SIZE` through
        // `extension_start` while callers pass a full `XLA_FFI_Future_Create_Args` struct.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_Future_Create_Args_STRUCT_SIZE,
                "XLA_FFI_Future_Create_Args",
            )?;
            let state = FfiFutureState::new();
            let raw = Arc::into_raw(Arc::clone(&state)) as *mut XLA_FFI_Future;
            FUTURE_WAITERS.lock().unwrap_or_else(PoisonError::into_inner).insert(raw as usize, state);
            (*args).future = raw;
            Ok(())
        }
    })
}

static FUTURE_WAITERS: LazyLock<Mutex<HashMap<usize, Arc<FfiFutureState>>>> = LazyLock::new(Mutex::default);

unsafe extern "C" fn ffi_future_set_available(
    args: *mut XLA_FFI_Future_SetAvailable_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_Future_SetAvailable_Args is null"));
        }
        // SAFETY: consumes the settler `Arc` refcount allocated by `ffi_future_create`.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_Future_SetAvailable_Args_STRUCT_SIZE,
                "XLA_FFI_Future_SetAvailable_Args",
            )?;
            if (*args).future.is_null() {
                return Err(Error::invalid("XLA_FFI_Future is null"));
            }
            let state = Arc::from_raw((*args).future.cast::<FfiFutureState>());
            state.finish(Ok(()));
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_future_set_error(
    args: *mut XLA_FFI_Future_SetError_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_Future_SetError_Args is null"));
        }
        // SAFETY: consumes both the settler `Arc` refcount and the `XLA_FFI_Error*` ownership.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_Future_SetError_Args_STRUCT_SIZE,
                "XLA_FFI_Future_SetError_Args",
            )?;
            if (*args).future.is_null() {
                return Err(Error::invalid("XLA_FFI_Future is null"));
            }
            let outcome = take_ffi_error((*args).error);
            if outcome.is_ok() {
                return Err(Error::invalid("XLA_FFI_Future_SetError requires a non-null error"));
            }
            let state = Arc::from_raw((*args).future.cast::<FfiFutureState>());
            state.finish(outcome);
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_run_id_get(args: *mut XLA_FFI_RunId_Get_Args) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_RunId_Get_Args is null"));
        }
        // SAFETY: `ctx` is a live `InvokeContext`.
        unsafe {
            check_ffi_size((*args).struct_size, XLA_FFI_RunId_Get_Args_STRUCT_SIZE, "XLA_FFI_RunId_Get_Args")?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            (*args).run_id = ctx.run_id;
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_device_ordinal_get(
    args: *mut XLA_FFI_DeviceOrdinal_Get_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_DeviceOrdinal_Get_Args is null"));
        }
        // SAFETY: `ctx` is a live `InvokeContext`.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_DeviceOrdinal_Get_Args_STRUCT_SIZE,
                "XLA_FFI_DeviceOrdinal_Get_Args",
            )?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            (*args).device_ordinal = ctx.device_ordinal;
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_invoke_context_find_extension(
    args: *mut XLA_FFI_InvokeContext_FindExtension_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_InvokeContext_FindExtension_Args is null"));
        }
        // SAFETY: caller provides writable `extension` output pointer.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_InvokeContext_FindExtension_Args_STRUCT_SIZE,
                "XLA_FFI_InvokeContext_FindExtension_Args",
            )?;
            (*args).extension = null();
            Ok(())
        }
    })
}

unsafe extern "C" fn ffi_custom_options_get(
    args: *mut XLA_FFI_CustomOptions_Get_Args,
) -> *mut XLA_FFI_Error {
    ffi_call(|| {
        if args.is_null() {
            return Err(Error::invalid("XLA_FFI_CustomOptions_Get_Args is null"));
        }
        // SAFETY: `ctx` and its `custom_options` (or `EMPTY_ATTRS`) outlive this invocation.
        unsafe {
            check_ffi_size(
                (*args).struct_size,
                XLA_FFI_CustomOptions_Get_Args_STRUCT_SIZE,
                "XLA_FFI_CustomOptions_Get_Args",
            )?;
            let ctx = (*args).ctx.cast::<InvokeContext<'_>>().as_ref()
                .ok_or_else(|| Error::invalid("XLA_FFI_InvokeContext is null"))?;
            let ptr = ctx
                .exec_ctx
                .and_then(|ec| ec.custom_options.as_deref())
                .map_or_else(|| EMPTY_ATTRS.as_ptr(), EncodedAttrs::as_ptr);
            (*args).attrs = ptr;
            Ok(())
        }
    })
}

#[repr(transparent)]
struct SyncFfiApi(XLA_FFI_Api);

// SAFETY: `XLA_FFI_Api` holds only immutable function pointers and static version metadata.
unsafe impl Sync for SyncFfiApi {}

static XLA_FFI_API: SyncFfiApi = SyncFfiApi(XLA_FFI_Api {
    struct_size: XLA_FFI_Api_STRUCT_SIZE,
    extension_start: null_mut(),
    api_version: XLA_FFI_Api_Version {
        struct_size: XLA_FFI_Api_Version_STRUCT_SIZE,
        extension_start: null_mut(),
        major_version: XLA_FFI_API_MAJOR,
        minor_version: XLA_FFI_API_MINOR,
    },
    internal_api: null(),
    XLA_FFI_Error_Create: Some(ffi_error_create),
    XLA_FFI_Error_GetDetails: Some(ffi_error_get_details),
    XLA_FFI_Error_Destroy: Some(ffi_error_destroy),
    XLA_FFI_Handler_Register: Some(ffi_handler_register),
    XLA_FFI_Stream_Get: Some(ffi_stream_get),
    XLA_FFI_Type_Register: Some(ffi_type_register),
    XLA_FFI_InvokeContext_Get: Some(ffi_invoke_context_get),
    XLA_FFI_State_Set: Some(ffi_state_set),
    XLA_FFI_State_Get: Some(ffi_state_get),
    XLA_FFI_DeviceMemory_Allocate: Some(ffi_device_memory_allocate),
    XLA_FFI_DeviceMemory_Free: Some(ffi_device_memory_free),
    XLA_FFI_ThreadPool_Schedule: Some(ffi_thread_pool_schedule),
    XLA_FFI_ThreadPool_NumThreads: Some(ffi_thread_pool_num_threads),
    XLA_FFI_Future_Create: Some(ffi_future_create),
    XLA_FFI_Future_SetAvailable: Some(ffi_future_set_available),
    XLA_FFI_Future_SetError: Some(ffi_future_set_error),
    XLA_FFI_RunId_Get: Some(ffi_run_id_get),
    XLA_FFI_DeviceOrdinal_Get: Some(ffi_device_ordinal_get),
    XLA_FFI_InvokeContext_FindExtension: Some(ffi_invoke_context_find_extension),
    XLA_FFI_CustomOptions_Get: Some(ffi_custom_options_get),
});

// ------------------------------------------------------------------------------------------------
// Executable-lifetime `FfiInstance` (instantiate once on load, execute per run, destroy on drop)
// ------------------------------------------------------------------------------------------------

struct BufferMeta {
    dtype: XLA_FFI_DataType,
    dims: Box<[i64]>,
    bytes: usize,
}

impl BufferMeta {
    fn from_shape(shape: &Shape, is_token: bool, logical_dims: Option<&[u64]>) -> Self {
        if is_token {
            return Self { dtype: XLA_FFI_DataType_TOKEN, dims: Box::new([]), bytes: 0 };
        }
        let dims: Vec<i64> = logical_dims.unwrap_or(&shape.dims).iter().map(|&d| d as i64).collect();
        Self { dtype: shape.element.xla_ffi_dtype(), dims: dims.into_boxed_slice(), bytes: shape.bytes() }
    }
}

struct TypedHandler {
    bundle: XLA_FFI_Handler_Bundle,
    traits: u32,
    attrs: EncodedAttrs,
    instantiate_state: StageState,
}

enum ResolvedHandler {
    Typed(Box<TypedHandler>),
    Legacy {
        func: LegacyCustomCallFn,
        opaque: Box<[u8]>,
    },
}

struct CallEnv<'a> {
    device_ordinal: i32,
    run_id: i64,
    stream: Option<*mut c_void>,
    scratch: Option<&'a dyn ScratchAllocator>,
    exec_ctx: Option<&'a ExecutionContext>,
}

/// Runtime environment for a GPU-stream FFI custom call invocation.
pub struct GpuCall<'a> {
    pub device_ordinal: i32,
    pub run_id: i64,
    pub stream: *mut c_void,
    pub scratch: &'a dyn ScratchAllocator,
    pub exec_ctx: Option<&'a ExecutionContext>,
}

/// Instantiated custom call handler owned by a loaded executable. Runs any `instantiate` handler
/// once at load time and destroys its state cleanly via the registered type deleter on drop.
pub struct FfiInstance {
    target: String,
    operands: Vec<BufferMeta>,
    results: Vec<BufferMeta>,
    handler: ResolvedHandler,
}

// SAFETY: `FfiInstance` contains immutable C function pointers, immutable `EncodedAttrs`, and
// mutex-guarded `StageState`; concurrent execution only reads `attrs` and `instantiate_state`.
unsafe impl Send for FfiInstance {}
// SAFETY: same as `Send`.
unsafe impl Sync for FfiInstance {}

/// All instantiated FFI / custom-call handlers belonging to one loaded executable.
///
/// Every call site is instantiated once per executable load (shared across all ranks, concurrent
/// worker instances, and control-flow iterations) and destroyed when the executable drops.
#[derive(Default)]
pub struct CompiledFfi {
    steps: Vec<Arc<FfiInstance>>,
    nodes: HashMap<(usize, usize), Arc<FfiInstance>>,
}

impl CompiledFfi {
    /// Instantiates every custom call in `compiled` once per call site.
    pub fn instantiate(compiled: &Compiled, is_gpu: bool) -> Result<Arc<Self>, Error> {
        let mut steps = Vec::new();
        let mut body_roots = Vec::new();
        fn walk_steps(
            compiled: &Compiled,
            list: &[Step],
            is_gpu: bool,
            steps: &mut Vec<Arc<FfiInstance>>,
            body_roots: &mut Vec<usize>,
        ) -> Result<(), Error> {
            for step in list {
                match &step.action {
                    Action::CustomCall(call) => {
                        let operands: Vec<_> = step.reads.iter().map(|&id| compiled.tensors[id].shape.clone()).collect();
                        let results: Vec<_> = step.writes.iter().map(|&id| compiled.tensors[id].shape.clone()).collect();
                        steps.push(instantiate(call, &operands, &results, is_gpu)?);
                    }
                    Action::Loop { steps: inner, .. } => walk_steps(compiled, inner, is_gpu, steps, body_roots)?,
                    Action::Define(node) if !is_gpu => {
                        if let Op::Call { function } | Op::Composite(Composite { function, .. }) = node.op {
                            body_roots.push(compiled.program.functions[function].body);
                        }
                        body_roots.extend(node.op.bodies());
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        walk_steps(compiled, &compiled.steps, is_gpu, &mut steps, &mut body_roots)?;

        let mut nodes = HashMap::new();
        if !is_gpu && !body_roots.is_empty() {
            for body_idx in crate::frames::within(&compiled.program, &body_roots) {
                for (node_idx, node) in compiled.program.bodies[body_idx].nodes.iter().enumerate() {
                    if let Op::CustomCall(call) = &node.op {
                        let operands: Vec<_> =
                            node.operands.iter().map(|&v| compiled.program.values[v].clone()).collect();
                        let results: Vec<_> =
                            node.results.iter().map(|&v| compiled.program.values[v].clone()).collect();
                        nodes.insert((body_idx, node_idx), instantiate(call, &operands, &results, false)?);
                    }
                }
            }
        }
        Ok(Arc::new(Self { steps, nodes }))
    }

    /// Whether this executable contains no custom-call instances.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty() && self.nodes.is_empty()
    }

    /// Instantiated handlers for `Action::CustomCall` steps in recursive pre-order of `compiled.steps`.
    pub fn steps(&self) -> &[Arc<FfiInstance>] {
        &self.steps
    }

    /// Instantiated handler for a nested `Op::CustomCall` node inside `compiled.program.bodies`.
    pub(crate) fn node(&self, body: usize, node: usize) -> Option<&Arc<FfiInstance>> {
        self.nodes.get(&(body, node))
    }
}

/// Instantiates a registered handler for `call` at executable load time.
pub(crate) fn instantiate(
    call: &CustomCall,
    operand_shapes: &[Shape],
    result_shapes: &[Shape],
    is_gpu: bool,
) -> Result<Arc<FfiInstance>, Error> {
    if operand_shapes.len() != call.operand_tokens.len() || result_shapes.len() != call.result_tokens.len() {
        return Err(Error::internal(format!("custom call `{}` operand/result shape mismatch", call.target)));
    }
    let platform = FfiPlatform::from_is_gpu(is_gpu);
    let operands: Vec<BufferMeta> = operand_shapes
        .iter()
        .zip(&call.operand_tokens)
        .enumerate()
        .map(|(i, (s, &tok))| {
            let logical = call.operand_logical_dims.get(i).and_then(Option::as_deref);
            BufferMeta::from_shape(s, tok, logical)
        })
        .collect();
    let results: Vec<BufferMeta> = result_shapes
        .iter()
        .zip(&call.result_tokens)
        .enumerate()
        .map(|(i, (s, &tok))| {
            let logical = call.result_logical_dims.get(i).and_then(Option::as_deref);
            BufferMeta::from_shape(s, tok, logical)
        })
        .collect();

    if call.api_version == 4 {
        let registered = {
            let reg = HANDLER_REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
            reg.typed.get(&(platform, call.target.clone())).copied()
        }
        .ok_or_else(|| Error::unimplemented(format!("stablehlo.custom_call to {}", call.target)))?;
        let attrs = match &call.config {
            CustomConfig::Attrs(list) => EncodedAttrs::try_new(list)?,
            CustomConfig::Opaque(_) => EncodedAttrs::new_validated(&[]),
        };
        let instantiate_state = StageState::default();
        if let Some(init_fn) = registered.bundle.instantiate {
            let mut invoke_ctx = InvokeContext {
                device_ordinal: 0,
                run_id: 0,
                stream: None,
                scratch: None,
                exec_ctx: None,
                instantiate_state: Some(&instantiate_state),
                prepare_state: None,
                initialize_state: None,
            };
            invoke_stage(
                init_fn,
                XLA_FFI_ExecutionStage_INSTANTIATE,
                &mut invoke_ctx,
                &attrs,
                &mut [],
                &mut [],
            )?;
        }
        return Ok(Arc::new(FfiInstance {
            target: call.target.clone(),
            operands,
            results,
            handler: ResolvedHandler::Typed(Box::new(TypedHandler {
                bundle: registered.bundle,
                traits: registered.traits,
                attrs,
                instantiate_state,
            })),
        }));
    }

    if call.api_version != 1 {
        return Err(Error::unimplemented(format!(
            "stablehlo.custom_call to {} with legacy api_version {}",
            call.target, call.api_version
        )));
    }
    let func = {
        let reg = HANDLER_REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
        reg.legacy.get(&(platform, call.target.clone())).copied()
    }
    .ok_or_else(|| Error::unimplemented(format!("stablehlo.custom_call to {}", call.target)))?;
    let opaque = match &call.config {
        CustomConfig::Opaque(bytes) => bytes.clone().into_boxed_slice(),
        CustomConfig::Attrs(_) => Box::new([]),
    };
    Ok(Arc::new(FfiInstance {
        target: call.target.clone(),
        operands,
        results,
        handler: ResolvedHandler::Legacy { func, opaque },
    }))
}

fn invoke_stage(
    handler: XLA_FFI_Handler,
    stage: XLA_FFI_ExecutionStage,
    invoke_ctx: &mut InvokeContext<'_>,
    attrs: &EncodedAttrs,
    arg_bufs: &mut [XLA_FFI_Buffer],
    ret_bufs: &mut [XLA_FFI_Buffer],
) -> Result<(), Error> {
    let mut arg_types = vec![XLA_FFI_ArgType_BUFFER; arg_bufs.len()];
    let mut arg_ptrs: Vec<*mut c_void> = arg_bufs.iter_mut().map(|b| (&raw mut *b).cast::<c_void>()).collect();
    let mut ret_types = vec![XLA_FFI_RetType_BUFFER; ret_bufs.len()];
    let mut ret_ptrs: Vec<*mut c_void> = ret_bufs.iter_mut().map(|b| (&raw mut *b).cast::<c_void>()).collect();
    let mut frame = XLA_FFI_CallFrame {
        struct_size: XLA_FFI_CallFrame_STRUCT_SIZE,
        extension_start: null_mut(),
        api: &raw const XLA_FFI_API.0,
        ctx: (invoke_ctx as *mut InvokeContext<'_>).cast::<XLA_FFI_InvokeContext>(),
        stage,
        args: XLA_FFI_Args {
            struct_size: XLA_FFI_Args_STRUCT_SIZE,
            extension_start: null_mut(),
            size: arg_bufs.len() as i64,
            types: if arg_types.is_empty() { null_mut() } else { arg_types.as_mut_ptr() },
            args: if arg_ptrs.is_empty() { null_mut() } else { arg_ptrs.as_mut_ptr() },
        },
        rets: XLA_FFI_Rets {
            struct_size: XLA_FFI_Rets_STRUCT_SIZE,
            extension_start: null_mut(),
            size: ret_bufs.len() as i64,
            types: if ret_types.is_empty() { null_mut() } else { ret_types.as_mut_ptr() },
            rets: if ret_ptrs.is_empty() { null_mut() } else { ret_ptrs.as_mut_ptr() },
        },
        attrs: attrs.as_raw(),
        future: null_mut(),
    };
    // SAFETY: `frame`, `invoke_ctx`, `attrs`, `arg_bufs`, and `ret_bufs` remain pinned on the stack
    // through both the synchronous call and any async `frame.future` completion below.
    let err = unsafe { handler(&raw mut frame) };
    let sync_result = take_ffi_error(err);
    if !frame.future.is_null() {
        let waiter = FUTURE_WAITERS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&(frame.future as usize));
        let future_result = match waiter {
            Some(state) => state.wait(),
            None => Err(Error::internal("FFI handler returned an unknown future handle")),
        };
        sync_result?;
        return future_result;
    }
    sync_result
}

impl FfiInstance {
    /// Whether this instantiated handler declared `COMMAND_BUFFER_COMPATIBLE` and runs purely via
    /// its stream-ordered `execute` stage (no per-execution host `prepare`, `initialize`, or
    /// custom `record` stages), so GPU backends may capture it directly into a CUDA child graph.
    pub fn command_buffer_compatible(&self) -> bool {
        matches!(
            &self.handler,
            ResolvedHandler::Typed(typed)
                if typed_handler_command_buffer_compatible(typed.traits, &typed.bundle)
        )
    }

    fn build_buffers(metas: &[BufferMeta], ptrs: &[*mut c_void]) -> Vec<XLA_FFI_Buffer> {
        metas
            .iter()
            .zip(ptrs)
            .map(|(meta, &data)| XLA_FFI_Buffer {
                struct_size: XLA_FFI_Buffer_STRUCT_SIZE,
                extension_start: null_mut(),
                dtype: meta.dtype,
                data,
                rank: meta.dims.len() as i64,
                dims: if meta.dims.is_empty() { null_mut() } else { meta.dims.as_ptr().cast_mut() },
            })
            .collect()
    }

    fn execute_raw(
        &self,
        env: CallEnv<'_>,
        input_ptrs: &[*mut c_void],
        output_ptrs: &[*mut c_void],
    ) -> Result<(), Error> {
        if input_ptrs.len() != self.operands.len() || output_ptrs.len() != self.results.len() {
            return Err(Error::internal(format!(
                "custom call `{}` pointer count mismatch ({} vs {}, {} vs {})",
                self.target,
                input_ptrs.len(),
                self.operands.len(),
                output_ptrs.len(),
                self.results.len()
            )));
        }
        match &self.handler {
            ResolvedHandler::Typed(typed) => {
                let TypedHandler { bundle, traits: _, attrs, instantiate_state } = typed.as_ref();
                let mut arg_bufs = Self::build_buffers(&self.operands, input_ptrs);
                let mut ret_bufs = Self::build_buffers(&self.results, output_ptrs);
                let prepare_state = StageState::default();
                let initialize_state = StageState::default();
                let mut invoke_ctx = InvokeContext {
                    device_ordinal: env.device_ordinal,
                    run_id: env.run_id,
                    stream: env.stream,
                    scratch: env.scratch,
                    exec_ctx: env.exec_ctx,
                    instantiate_state: Some(instantiate_state),
                    prepare_state: Some(&prepare_state),
                    initialize_state: Some(&initialize_state),
                };
                if let Some(prepare) = bundle.prepare {
                    invoke_stage(
                        prepare,
                        XLA_FFI_ExecutionStage_PREPARE,
                        &mut invoke_ctx,
                        attrs,
                        &mut arg_bufs,
                        &mut ret_bufs,
                    )?;
                }
                if let Some(initialize) = bundle.initialize {
                    invoke_stage(
                        initialize,
                        XLA_FFI_ExecutionStage_INITIALIZE,
                        &mut invoke_ctx,
                        attrs,
                        &mut arg_bufs,
                        &mut ret_bufs,
                    )?;
                }
                let execute = bundle
                    .execute
                    .ok_or_else(|| Error::internal(format!("FFI handler `{}` has no execute function", self.target)))?;
                invoke_stage(
                    execute,
                    XLA_FFI_ExecutionStage_EXECUTE,
                    &mut invoke_ctx,
                    attrs,
                    &mut arg_bufs,
                    &mut ret_bufs,
                )
            }
            ResolvedHandler::Legacy { func, opaque } => {
                let mut buffers: Vec<*mut c_void> = Vec::with_capacity(input_ptrs.len() + output_ptrs.len());
                buffers.extend_from_slice(input_ptrs);
                buffers.extend_from_slice(output_ptrs);
                let stream_ptr = env.stream.unwrap_or(null_mut());
                let buf_ptr = if buffers.is_empty() { null_mut() } else { buffers.as_mut_ptr() };
                let opaque_ptr = if opaque.is_empty() { null() } else { opaque.as_ptr().cast::<c_char>() };
                // SAFETY: caller registered legacy 4-arg handler and buffers match declared shapes.
                unsafe { func(stream_ptr, buf_ptr, opaque_ptr, opaque.len()) };
                Ok(())
            }
        }
    }

    /// Executes the instantiated FFI / custom-call handler on host-resident byte slices (used by
    /// `Host` backend and Miri tests), honoring `output_operand_aliases` in place with zero UB.
    pub(crate) fn execute_host(
        &self,
        device_ordinal: i32,
        run_id: i64,
        inputs: &[&[u8]],
        aliases: &[(usize, usize)],
        exec_ctx: Option<&ExecutionContext>,
    ) -> Result<Vec<Vec<u8>>, Error> {
        if inputs.len() != self.operands.len() {
            return Err(Error::invalid(format!(
                "custom call `{}` input count mismatch ({} vs {})",
                self.target,
                inputs.len(),
                self.operands.len()
            )));
        }
        for (i, (buf, meta)) in inputs.iter().zip(&self.operands).enumerate() {
            if buf.len() != meta.bytes {
                return Err(Error::invalid(format!(
                    "custom call `{}` input {i} byte length {} != expected {}",
                    self.target,
                    buf.len(),
                    meta.bytes
                )));
            }
        }
        let mut seen_res = vec![false; self.results.len()];
        let mut seen_op = vec![false; self.operands.len()];
        for &(res_idx, op_idx) in aliases {
            if res_idx >= self.results.len()
                || op_idx >= self.operands.len()
                || seen_res[res_idx]
                || seen_op[op_idx]
                || self.results[res_idx].dtype == XLA_FFI_DataType_TOKEN
                || self.operands[op_idx].dtype == XLA_FFI_DataType_TOKEN
                || self.results[res_idx].bytes != self.operands[op_idx].bytes
            {
                return Err(Error::invalid(format!(
                    "custom call `{}` invalid alias ({res_idx}, {op_idx})",
                    self.target
                )));
            }
            seen_res[res_idx] = true;
            seen_op[op_idx] = true;
        }
        // Stage inputs and outputs in 16-byte-aligned `u128` backing storage so C/C++ XLA FFI
        // handlers receive properly aligned element pointers for every dtype up to `C128`.
        fn alloc_aligned(bytes: usize) -> Result<Vec<u128>, Error> {
            let words = bytes.div_ceil(size_of::<u128>());
            let mut buf = Vec::new();
            buf.try_reserve_exact(words)
                .map_err(|_| Error::unavailable(format!("the host has no memory for a tensor of {bytes} bytes")))?;
            buf.resize(words, 0);
            Ok(buf)
        }
        let mut aligned_outputs: Vec<Vec<u128>> = self
            .results
            .iter()
            .map(|meta| alloc_aligned(meta.bytes))
            .collect::<Result<_, _>>()?;
        for &(res_idx, op_idx) in aliases {
            let src = inputs[op_idx];
            if !src.is_empty() {
                // SAFETY: `aligned_outputs[res_idx]` has at least `src.len()` bytes of disjoint storage.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        aligned_outputs[res_idx].as_mut_ptr().cast::<u8>(),
                        src.len(),
                    );
                }
            }
        }
        let mut aligned_inputs: Vec<Option<Vec<u128>>> = inputs
            .iter()
            .enumerate()
            .map(|(op_idx, buf)| {
                if seen_op[op_idx] || buf.is_empty() {
                    Ok(None)
                } else {
                    let mut staged = alloc_aligned(buf.len())?;
                    // SAFETY: `staged` has at least `buf.len()` bytes of disjoint storage.
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr(), staged.as_mut_ptr().cast::<u8>(), buf.len());
                    }
                    Ok(Some(staged))
                }
            })
            .collect::<Result<_, Error>>()?;
        // Acquire each output raw pointer once so aliased (arg, ret) pairs share the exact same
        // mutable provenance without intervening reborrows.
        let output_ptrs: Vec<*mut c_void> = aligned_outputs
            .iter_mut()
            .zip(&self.results)
            .map(|(buf, meta)| if meta.bytes == 0 { null_mut() } else { buf.as_mut_ptr().cast::<c_void>() })
            .collect();
        let input_ptrs: Vec<*mut c_void> = aligned_inputs
            .iter_mut()
            .enumerate()
            .map(|(op_idx, staged)| {
                if let Some(&(res_idx, _)) = aliases.iter().find(|&&(_, o)| o == op_idx) {
                    output_ptrs[res_idx]
                } else if let Some(buf) = staged.as_mut() {
                    buf.as_mut_ptr().cast::<c_void>()
                } else {
                    null_mut()
                }
            })
            .collect();
        let env = CallEnv { device_ordinal, run_id, stream: None, scratch: None, exec_ctx };
        self.execute_raw(env, &input_ptrs, &output_ptrs)?;
        let mut outputs = Vec::with_capacity(self.results.len());
        for (staged, meta) in aligned_outputs.iter().zip(&self.results) {
            let mut out = crate::eval::zeroed(meta.bytes)?;
            if meta.bytes > 0 {
                // SAFETY: `staged` holds at least `meta.bytes` initialized bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(staged.as_ptr().cast::<u8>(), out.as_mut_ptr(), meta.bytes);
                }
            }
            outputs.push(out);
        }
        Ok(outputs)
    }

    /// Executes the instantiated FFI / custom-call handler on GPU device addresses on `stream`.
    ///
    /// # Safety
    /// - `call.stream` must be a valid CUDA stream handle for `call.device_ordinal`.
    /// - Each `Some(addr)` in `inputs` and `outputs` must point to accessible device memory on
    ///   `call.device_ordinal` of at least the declared operand/result byte length, with no
    ///   overlapping mutable aliases outside the call's declared `output_operand_aliases`.
    pub unsafe fn execute_gpu(
        &self,
        call: GpuCall<'_>,
        inputs: &[Option<u64>],
        outputs: &[Option<u64>],
    ) -> Result<(), Error> {
        if inputs.len() != self.operands.len() || outputs.len() != self.results.len() {
            return Err(Error::invalid(format!(
                "custom call `{}` GPU pointer count mismatch ({} vs {}, {} vs {})",
                self.target,
                inputs.len(),
                self.operands.len(),
                outputs.len(),
                self.results.len()
            )));
        }
        for (i, (addr, meta)) in inputs.iter().zip(&self.operands).enumerate() {
            if meta.bytes > 0 && addr.is_none() {
                return Err(Error::invalid(format!(
                    "custom call `{}` missing GPU address for non-empty input {i}",
                    self.target
                )));
            }
        }
        for (i, (addr, meta)) in outputs.iter().zip(&self.results).enumerate() {
            if meta.bytes > 0 && addr.is_none() {
                return Err(Error::invalid(format!(
                    "custom call `{}` missing GPU address for non-empty output {i}",
                    self.target
                )));
            }
        }
        let to_ptr = |addr: Option<u64>| addr.map_or(null_mut(), |a| a as *mut c_void);
        let input_ptrs: Vec<*mut c_void> = inputs.iter().copied().map(to_ptr).collect();
        let output_ptrs: Vec<*mut c_void> = outputs.iter().copied().map(to_ptr).collect();
        let env = CallEnv {
            device_ordinal: call.device_ordinal,
            run_id: call.run_id,
            stream: Some(call.stream),
            scratch: Some(call.scratch),
            exec_ctx: call.exec_ctx,
        };
        self.execute_raw(env, &input_ptrs, &output_ptrs)
    }
}
