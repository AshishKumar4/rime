//! The PJRT C API over [`crate::client`]: the only unsafe code of this crate.
//!
//! Every function here does the same three things: checks that its caller knows the arguments as this version does
//! ([`call`]), turns pointers into references or values, and writes back what the client says. What it relies on is
//! the C API's own contract, which every `SAFETY` comment below stands on:
//!
//! * **Arguments.** A function is given a pointer to its arguments, which only it uses until it returns. An array in
//!   them is as long as the count beside it says, and an output may be written. Outputs may hold nothing before, so
//!   arguments are only used field by field, and never as a whole.
//! * **Versions.** Arguments, and the structs they point to, start with their size, which tells how many of the fields
//!   declared here are there.
//! * **Handles.** A client, buffer, executable, event or error a caller passes is one this plugin gave out and the
//!   caller has not destroyed. A caller destroys a client after everything made from it.
//! * **Threads.** Handles may be used from many threads at once, so nothing behind one is changed but through a lock.
//!
//! Nothing unwinds into C: a panic becomes an error.

pub mod ffi;
pub(crate) mod pjrt_abi;
#[cfg(test)]
mod tests;
mod types;

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::ffi::{c_char, c_int, c_void};
use std::mem::offset_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, null, null_mut};
use std::slice;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use types::*;

use rime_canon::framing::DigestWriter;
use rime_xla::wire::DeviceTarget;

use crate::client::{
    AliasFulfill, AsyncH2DManager, Backend, Buffer, Client, ControlDependency, CopyRawFuture, Event, Executable, Held,
    MetadataValue, Transfers, is_row_major_contiguous, strided,
};
use crate::cluster::{Location, Processes, Store};
use crate::compile::Target;
use crate::program::{Shape, Space};
use crate::sharding::Split;
use crate::{Code, Element, Error};

/// Offline topology description built without a live device client.
pub struct TopologyInfo {
    pub name: String,
    pub version: String,
    pub target: Target,
}

/// What a plugin has to say about itself: how to make its backend and optional offline topologies.
pub trait Plugin {
    /// Whether the backend can order buffer readiness on external streams.
    const STREAMS: bool = false;

    /// Opens the backend, with the options its caller gave.
    fn open(options: &[(String, Value)]) -> Result<Box<dyn Backend>, Error>;

    /// Creates an offline topology description for AOT compilation without opening live devices.
    fn topology(_name: &str, _options: &[(String, Value)]) -> Result<TopologyInfo, Error> {
        Err(Error::unimplemented("this plugin does not support offline topology descriptions"))
    }
}

/// The value of an option.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Text(String),
    Integer(i64),
    Integers(Vec<i64>),
    Float(f32),
    Bool(bool),
}

/// The table of functions that `GetPjrtApi` returns a pointer to.
#[repr(transparent)]
pub struct Api(PJRT_Api);

// SAFETY: the table holds function pointers and a pointer to a constant, and nothing changes it.
unsafe impl Sync for Api {}

#[repr(transparent)]
struct Constant<T>(T);

// SAFETY: only used for constants whose pointers are to other constants.
unsafe impl<T> Sync for Constant<T> {}

// ------------------------------------------------------------------------------------------------
// Calls and errors
// ------------------------------------------------------------------------------------------------

/// What `PJRT_Error*` points to.
#[repr(C)]
struct ErrorHandle {
    base: PJRT_Error,
    error: Error,
}

static ERROR_FUNCTIONS: Constant<PJRT_Error_FunctionTable> = Constant(PJRT_Error_FunctionTable {
    struct_size: size_of::<PJRT_Error_FunctionTable>(),
    instance_size: size_of::<PJRT_Error>(),
    extension_start: null_mut(),
    destroy: Some(destroy_error),
    message: Some(error_message),
    get_code: Some(error_code),
    for_each_payload: Some(error_payloads),
});

fn give_error(error: Error) -> *mut PJRT_Error {
    let base = PJRT_Error { vtable: &raw const ERROR_FUNCTIONS.0 };
    Box::into_raw(Box::new(ErrorHandle { base, error })).cast()
}

/// `from`, if whoever made it knows all the fields that are declared here.
///
/// # Safety
///
/// `from` is null, or points to a struct that starts with its size.
unsafe fn whole<A: Args>(from: *const A) -> Result<*const A, Error> {
    present(from)?;
    // SAFETY: the size is there, whatever else is.
    let size = unsafe { from.cast::<usize>().read() };
    if !pjrt_abi::validate_struct_size(size, A::SIZE) {
        let wanted = A::SIZE;
        return Err(Error::invalid(format!("the caller has {size} bytes where this plugin has {wanted}")));
    }
    Ok(from)
}

/// The field of `from` that is `at` bytes into it, if whoever made it knows that one. `_of` says which it is.
///
/// # Safety
///
/// `from` points to a struct that starts with its size, and the field is an input.
unsafe fn field<S, F: Copy>(from: *const S, at: usize, _of: fn(&S) -> &F) -> Option<F> {
    // SAFETY: the size is there, and so is every field that ends within it.
    unsafe {
        let size = from.cast::<usize>().read();
        pjrt_abi::field_within_struct(size, at, size_of::<F>())
            .then(|| from.byte_add(at).cast::<F>().read())
    }
}

/// An error if `pointer` is null.
fn present<T>(pointer: *const T) -> Result<(), Error> {
    if pointer.is_null() { Err(Error::invalid("a pointer is null")) } else { Ok(()) }
}

/// Runs `body` on the arguments of a function; what it returns is the function's result.
///
/// # Safety
///
/// `args` is null, or points to arguments as the module's documentation says.
unsafe fn call<A: Args>(args: *mut A, body: impl FnOnce(*mut A) -> Result<(), Error>) -> *mut PJRT_Error {
    let run = || {
        // SAFETY: as the caller of this says.
        unsafe { whole(args)? };
        body(args)
    };
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(())) => null_mut(),
        Ok(Err(error)) => give_error(error),
        Err(_) => give_error(Error::internal("the plugin panicked")),
    }
}

/// The thing behind a handle.
///
/// # Safety
///
/// `handle` is null or points to a live `H`.
unsafe fn behind<'a, O, H>(handle: *const O) -> Result<&'a H, Error> {
    // SAFETY: as the caller of this says.
    unsafe { handle.cast::<H>().as_ref() }.ok_or_else(|| Error::invalid("a handle is null"))
}

/// The `count` elements from `first` on; none where there are none, whatever `first` is.
///
/// # Safety
///
/// `first` points to `count` elements that live as long as `'a`, or `count` is 0.
unsafe fn elements<'a, T>(first: *const T, count: usize) -> Result<&'a [T], Error> {
    if count == 0 {
        return Ok(&[]);
    }
    if !pjrt_abi::validate_slice_bytes(size_of::<T>(), count) {
        return Err(Error::invalid(format!("a list of {count} exceeds addressable memory")));
    }
    if first.is_null() {
        return Err(Error::invalid(format!("a list of {count} is null")));
    }
    // SAFETY: `count > 0`, `first` is non-null, and `count * size_of::<T>() <= isize::MAX`.
    Ok(unsafe { slice::from_raw_parts(first, count) })
}

/// # Safety
///
/// As for [`elements`].
unsafe fn text(first: *const c_char, count: usize) -> Result<String, Error> {
    // SAFETY: as the caller of this says; a `char` is a byte.
    let bytes = unsafe { elements(first.cast::<u8>(), count)? };
    String::from_utf8(bytes.to_vec()).map_err(|_| Error::invalid("a text is not UTF-8"))
}

/// Takes back a handle that was given out by [`Box::into_raw`], if there is one.
///
/// # Safety
///
/// `handle` is null, or was given out for an `H` and is not used again.
unsafe fn drop_handle<O, H>(handle: *mut O) {
    if !handle.is_null() {
        // SAFETY: as the caller of this says.
        drop(unsafe { Box::from_raw(handle.cast::<H>()) });
    }
}

unsafe extern "C" fn destroy_error(error: *mut PJRT_Error) {
    // SAFETY: errors are `ErrorHandle`s, and a caller destroys each once.
    unsafe { drop_handle::<_, ErrorHandle>(error) };
}

unsafe extern "C" fn error_message(error: *const PJRT_Error, message: *mut *const c_char, size: *mut usize) {
    // SAFETY: errors are `ErrorHandle`s, and both outputs may be written.
    unsafe {
        let error = &(*error.cast::<ErrorHandle>()).error;
        message.write(error.message.as_ptr().cast());
        size.write(error.message.len());
    }
}

unsafe extern "C" fn error_code(error: *const PJRT_Error) -> PJRT_Error_Code {
    // SAFETY: errors are `ErrorHandle`s.
    unsafe { (*error.cast::<ErrorHandle>()).error.code as c_int }
}

unsafe fn visit_payloads(
    error: &Error,
    visitor: unsafe extern "C" fn(*const c_char, usize, *const c_char, usize, *mut c_void),
    user_arg: *mut c_void,
) {
    for (key, value) in &error.payloads {
        // SAFETY: key and value slices live for the duration of the visitor call.
        unsafe {
            visitor(key.as_ptr().cast(), key.len(), value.as_ptr().cast(), value.len(), user_arg);
        }
    }
}

unsafe extern "C" fn error_payloads(
    error: *const PJRT_Error,
    visitor: PJRT_Error_PayloadVisitor,
    user_arg: *mut c_void,
) {
    let Some(visitor) = visitor else {
        return;
    };
    if error.is_null() {
        return;
    }
    // SAFETY: non-null errors are `ErrorHandle`s.
    unsafe { visit_payloads(&(*error.cast::<ErrorHandle>()).error, visitor, user_arg) };
}

unsafe extern "C" fn api_error_destroy(args: *mut PJRT_Error_Destroy_Args) {
    // SAFETY: the arguments are there, and hold an error or null.
    unsafe { destroy_error((*args).error) };
}

unsafe extern "C" fn api_error_message(args: *mut PJRT_Error_Message_Args) {
    // SAFETY: the arguments are there and hold an error, and their outputs may be written.
    unsafe { error_message((*args).error, &raw mut (*args).message, &raw mut (*args).message_size) };
}

unsafe extern "C" fn api_error_code(args: *mut PJRT_Error_GetCode_Args) -> *mut PJRT_Error {
    // SAFETY: arguments and handles are as the module says.
    unsafe {
        call(args, |args| {
            (*args).code = behind::<_, ErrorHandle>((*args).error)?.error.code as c_int;
            Ok(())
        })
    }
}

unsafe extern "C" fn api_error_payloads(args: *mut PJRT_Error_ForEachPayload_Args) -> *mut PJRT_Error {
    // SAFETY: arguments and handles are as the module says.
    unsafe {
        call(args, |args| {
            let error = behind::<_, ErrorHandle>((*args).error)?;
            let Some(visitor) = (*args).visitor else {
                return Err(Error::invalid("missing error payload visitor"));
            };
            visit_payloads(&error.error, visitor, (*args).user_arg);
            Ok(())
        })
    }
}

/// A function this plugin does not have.
unsafe extern "C" fn unsupported(_: *mut Unsupported_Args) -> *mut PJRT_Error {
    give_error(Error::unimplemented("this part of the PJRT API"))
}

/// Defines functions of the C API, each from what it does with its arguments.
macro_rules! functions {
    ($($(#[$doc:meta])* fn $name:ident($args:ident: $ty:ty) $body:block)*) => {$(
        $(#[$doc])*
        unsafe extern "C" fn $name(args: *mut $ty) -> *mut PJRT_Error {
            // SAFETY: arguments, and the handles and lists in them, are as the module says.
            unsafe {
                call(args, |$args| {
                    $body
                    #[allow(unreachable_code)]
                    Ok(())
                })
            }
        }
    )*};
}

// ------------------------------------------------------------------------------------------------
// What the handles are
// ------------------------------------------------------------------------------------------------

struct SyncAttrs(Vec<PJRT_NamedValue>);

// SAFETY: every string pointer inside `SyncAttrs` targets immutable `String` fields owned by the
// enclosing pinned `TopologyHandle` (initialized lazily via `OnceLock` after boxing) or `'static`
// attribute-name slices, and `TopologyHandle` is never mutated after construction.
unsafe impl Send for SyncAttrs {}
// SAFETY: see above; read-only shared access after `OnceLock` publication is data-race free.
unsafe impl Sync for SyncAttrs {}

struct TopologyHandle {
    name: String,
    version: String,
    target: Target,
    capability: String,
    attributes: OnceLock<SyncAttrs>,
    descriptions: Vec<*mut PJRT_DeviceDescription>,
    /// True for standalone offline topologies (`TopologyDescription_Create` / `Deserialize`),
    /// false when borrowed from a `ClientHandle` (whose `devices` own the `DeviceHandle`s).
    owned_descriptions: bool,
}

impl Drop for TopologyHandle {
    fn drop(&mut self) {
        if self.owned_descriptions {
            // SAFETY: standalone topologies own each DeviceHandle in `descriptions`.
            unsafe {
                self.descriptions
                    .drain(..)
                    .for_each(|desc| drop_handle::<_, DeviceHandle>(desc));
            }
        }
    }
}

impl TopologyHandle {
    fn new_borrowed(name: String, version: String, target: Target) -> Self {
        let capability = target
            .device
            .as_ref()
            .map_or_else(String::new, |t| format!("{}.{}", t.sm_major, t.sm_minor));
        Self {
            name,
            version,
            target,
            capability,
            attributes: OnceLock::new(),
            descriptions: vec![],
            owned_descriptions: false,
        }
    }

    fn standalone(name: String, version: String, target: Target) -> Result<Self, Error> {
        let capability = target
            .device
            .as_ref()
            .map_or_else(String::new, |t| format!("{}.{}", t.sm_major, t.sm_minor));
        let mut descriptions = Vec::with_capacity(target.devices.len());
        for &id in &target.devices {
            let location = target
                .topology
                .location(id)
                .ok_or_else(|| Error::invalid(format!("no device {id}")))?;
            let (dev_cap, attrs) = device_attributes_for(&target, id, location);
            let device = DeviceHandle {
                client: None,
                id,
                location,
                kind: target.model.clone(),
                text: format!("{name}:{id}"),
                memories: [null_mut(); 2],
                attributes: attrs,
                _capability: dev_cap,
            };
            descriptions.push(Box::into_raw(Box::new(device)).cast());
        }
        Ok(Self {
            name,
            version,
            target,
            capability,
            attributes: OnceLock::new(),
            descriptions,
            owned_descriptions: true,
        })
    }

    fn attributes(&self) -> &[PJRT_NamedValue] {
        &self
            .attributes
            .get_or_init(|| {
                let mut attrs = Vec::with_capacity(5);
                if let Ok(n) = i64::try_from(self.target.devices.len()) {
                    attrs.push(named_attr(
                        "device_count",
                        PJRT_NamedValue_kInt64,
                        PJRT_NamedValue_Value { int64_value: n },
                        1,
                    ));
                }
                if !self.target.model.is_empty() {
                    attrs.push(named_attr(
                        "device_kind",
                        PJRT_NamedValue_kString,
                        PJRT_NamedValue_Value { string_value: self.target.model.as_ptr().cast() },
                        self.target.model.len(),
                    ));
                }
                attrs.extend(attributes(self.target.device.as_ref(), &self.capability));
                if let Some(bytes) = self.target.memory.filter(|&b| b > 0).and_then(|b| i64::try_from(b).ok()) {
                    attrs.push(named_attr(
                        "memory_bytes",
                        PJRT_NamedValue_kInt64,
                        PJRT_NamedValue_Value { int64_value: bytes },
                        1,
                    ));
                }
                SyncAttrs(attrs)
            })
            .0
    }
}

struct ClientHandle {
    client: Arc<Client>,
    local: std::ops::Range<usize>,
    devices: Vec<*mut PJRT_Device>,
    memories: Vec<*mut PJRT_Memory>,
    topology: TopologyHandle,
}

struct DeviceHandle {
    client: Option<Arc<Client>>,
    id: i64,
    location: Location,
    kind: String,
    text: String,
    /// Its memories, one of each space (`Space::ALL`), its own first.
    memories: [*mut PJRT_Memory; 2],
    /// What it says of itself by name, whose texts `_capability` holds.
    attributes: Vec<PJRT_NamedValue>,
    _capability: String,
}

impl DeviceHandle {
    fn client(&self) -> Result<&Arc<Client>, Error> {
        self.client
            .as_ref()
            .ok_or_else(|| Error::invalid("an offline device description has no live client"))
    }
}

fn named_attr(
    name: &'static str,
    type_: PJRT_NamedValue_Type,
    value: PJRT_NamedValue_Value,
    value_size: usize,
) -> PJRT_NamedValue {
    PJRT_NamedValue {
        struct_size: PJRT_NamedValue::SIZE,
        extension_start: null_mut(),
        name: name.as_ptr().cast(),
        name_size: name.len(),
        type_,
        value,
        value_size,
    }
}

/// Builds the `PJRT_NamedValue` attribute list and backing capability string for one device.
fn device_attributes_for(target: &Target, device_id: i64, location: Location) -> (String, Vec<PJRT_NamedValue>) {
    let dev = target.device.as_ref();
    let capability = dev.map_or_else(String::new, |t| format!("{}.{}", t.sm_major, t.sm_minor));
    let mut attrs = attributes(dev, &capability);
    if let Some(bytes) = target.memory_of(device_id).filter(|&b| b > 0).and_then(|b| i64::try_from(b).ok()) {
        attrs.push(named_attr(
            "memory_bytes",
            PJRT_NamedValue_kInt64,
            PJRT_NamedValue_Value { int64_value: bytes },
            1,
        ));
    }
    if target.topology.described() {
        attrs.push(named_attr(
            "slice_index",
            PJRT_NamedValue_kInt64,
            PJRT_NamedValue_Value { int64_value: location.partition.into() },
            1,
        ));
    }
    (capability, attrs)
}

/// What a device of `target` says of itself by name, as XLA's CUDA devices do: its compute capability, `major.minor`
/// (in `capability`, whose bytes stay where they are as long as it does), and how many multiprocessors it has.
fn attributes(target: Option<&DeviceTarget>, capability: &str) -> Vec<PJRT_NamedValue> {
    target.map_or_else(Vec::new, |target| {
        vec![
            named_attr(
                "compute_capability",
                PJRT_NamedValue_kString,
                PJRT_NamedValue_Value { string_value: capability.as_ptr().cast() },
                capability.len(),
            ),
            named_attr("core_count", PJRT_NamedValue_kInt64, PJRT_NamedValue_Value { int64_value: target.sm_count.into() }, 1),
        ]
    })
}

type Destructor = Option<unsafe extern "C" fn(*mut c_void)>;

/// What a caller attached to a memory, and how to let go of it.
struct Attached(*mut c_void, Destructor);

// SAFETY: the caller that attaches it hands it over to whichever thread destroys the client.
unsafe impl Send for Attached {}

/// The caller's memory that a copy to the host writes once its event is over, which the caller keeps until then.
struct Destination(*mut u8);

// SAFETY: the caller hands the memory over until the copy's event is over, and nothing else writes it meanwhile.
unsafe impl Send for Destination {}

impl Destination {
    /// Where its byte `offset` is.
    ///
    /// # Safety
    /// The byte is inside the caller's memory.
    unsafe fn at(&self, offset: isize) -> *mut u8 {
        // SAFETY: the caller's promise.
        unsafe { self.0.offset(offset) }
    }
}

#[repr(C)]
struct MemoryHandle {
    base: PJRT_Memory,
    text: String,
    devices: [*mut PJRT_Device; 1],
    client: Arc<Client>,
    /// Its own, which no other memory of the client has, and its device's.
    id: i64,
    device: i64,
    space: Space,
    /// By the address of the key.
    attached: Mutex<HashMap<usize, Attached>>,
}

struct BufferHandle {
    buffer: Buffer,
    device: *mut PJRT_Device,
    memory: *mut PJRT_Memory,
    element_type: PJRT_Buffer_Type,
    dims: Vec<i64>,
    unpadded_dims: OnceLock<Vec<i64>>,
    dynamic_dim_indices: Vec<usize>,
    minor_to_major: Vec<i64>,
}

struct LoadedHandle {
    executable: Arc<Executable>,
    /// Its devices in the order the program numbers them, with their memories and those numbers.
    devices: Vec<*mut PJRT_Device>,
    memories: Vec<[*mut PJRT_Memory; 2]>,
    numbers: Vec<PJRT_LogicalDeviceIds>,
}

/// Messages of `OpSharding`, as C takes a list of them.
struct Shardings {
    messages: Vec<Vec<u8>>,
    starts: Vec<*const c_char>,
    sizes: Vec<usize>,
}

impl Shardings {
    fn new(splits: &[Option<Split>]) -> Self {
        Self::of(splits.iter().map(|split| split.as_ref().map_or_else(Vec::new, sharding)).collect())
    }

    /// Of a program's results: XLA has a program of none return the empty tuple, whose sharding is the one sharding of
    /// type `TUPLE` that holds none.
    fn of_results(splits: &[Option<Split>]) -> Self {
        if splits.is_empty() { Self::of(vec![vec![0x08, 2]]) } else { Self::new(splits) }
    }

    fn of(messages: Vec<Vec<u8>>) -> Self {
        let starts = messages.iter().map(|message| message.as_ptr().cast()).collect();
        let sizes = messages.iter().map(Vec::len).collect();
        Self { messages, starts, sizes }
    }
}

/// Owned array of PJRT cost-analysis properties pointing at `'static` keys and
/// `ExecutableHandle::executable.compiled().fingerprint`.
struct CostProperties(Vec<PJRT_NamedValue>);

// SAFETY: `CostProperties` holds immutable pointers to `'static` keys and to the immutable
// fingerprint string owned by `ExecutableHandle::executable` (which drops after `cost_properties`).
unsafe impl Send for CostProperties {}
unsafe impl Sync for CostProperties {}

struct ExecutableHandle {
    code_bytes: usize,
    types: Vec<PJRT_Buffer_Type>,
    /// The extents of all results one after the other, and how many each has.
    dims: Vec<i64>,
    ranks: Vec<usize>,
    /// The memory kind of each argument, and of each result.
    kinds: [Vec<*const c_char>; 2],
    kind_sizes: [Vec<usize>; 2],
    input_layouts: Vec<*mut PJRT_Layouts_MemoryLayout>,
    output_layouts: Vec<*mut PJRT_Layouts_MemoryLayout>,
    input_shardings: Shardings,
    output_shardings: Shardings,
    /// Declared before `executable` so it drops before the fingerprint buffer it borrows.
    cost_properties: OnceLock<CostProperties>,
    executable: Arc<Executable>,
}

impl Drop for ExecutableHandle {
    fn drop(&mut self) {
        for layout in self.input_layouts.drain(..).chain(self.output_layouts.drain(..)) {
            // SAFETY: they were made with this handle, which alone owns them.
            unsafe { drop_handle::<_, String>(layout) };
        }
    }
}

impl Drop for ClientHandle {
    fn drop(&mut self) {
        // SAFETY: these were made with this handle, which alone owns them, and nothing is left that uses them.
        unsafe {
            for memory in self.memories.drain(..) {
                let memory = Box::from_raw(memory.cast::<MemoryHandle>());
                let attached = memory.attached.into_inner().unwrap_or_else(PoisonError::into_inner);
                attached.into_values().for_each(let_go);
            }
            self.devices.drain(..).for_each(|device| drop_handle::<_, DeviceHandle>(device));
        }
    }
}

fn let_go(Attached(data, destructor): Attached) {
    if let Some(destructor) = destructor {
        // SAFETY: the caller gave this function for exactly this data, and it is called once.
        unsafe { destructor(data) };
    }
}

static MEMORY_FUNCTIONS: Constant<PJRT_Memory_FunctionTable> = Constant(PJRT_Memory_FunctionTable {
    struct_size: size_of::<PJRT_Memory_FunctionTable>(),
    extension_start: null_mut(),
    instance_struct_size: size_of::<PJRT_Memory>(),
    get_user_data: Some(attached),
    set_user_data: Some(attach),
});

unsafe extern "C" fn attached(memory: *mut PJRT_Memory, key: *const c_void) -> *mut c_void {
    // SAFETY: memories are `MemoryHandle`s.
    let memory = unsafe { &*memory.cast::<MemoryHandle>() };
    let attached = memory.attached.lock().unwrap_or_else(PoisonError::into_inner);
    attached.get(&key.addr()).map_or(null_mut(), |attached| attached.0)
}

unsafe extern "C" fn attach(
    memory: *mut PJRT_Memory,
    key: *const c_void,
    data: *mut c_void,
    destructor: Destructor,
) {
    // SAFETY: memories are `MemoryHandle`s.
    let memory = unsafe { &*memory.cast::<MemoryHandle>() };
    let mut attached = memory.attached.lock().unwrap_or_else(PoisonError::into_inner);
    let before = attached.insert(key.addr(), Attached(data, destructor));
    drop(attached);
    before.into_iter().for_each(let_go);
}

impl ClientHandle {
    fn new(client: Client) -> Result<Self, Error> {
        let backend = client.backend();
        // A frontend keys what it keeps compiled by the version, which names the build that compiled it.
        let (name, version) = (backend.name().to_owned(), format!("{} (build {})", backend.version(), crate::BUILD));
        let target = backend.target().clone();
        let mut handle = Self {
            devices: vec![],
            memories: vec![],
            topology: TopologyHandle::new_borrowed(name, version, target),
            client: Arc::new(client),
            local: 0..0,
        };
        for (nth, id) in handle.client.devices().iter().enumerate() {
            let topology = &handle.client.backend().target().topology;
            let location = topology.location(*id).ok_or_else(|| Error::invalid(format!("no device {id}")))?;
            let local = location.process == topology.process;
            if local {
                if handle.local.is_empty() { handle.local.start = nth; }
                handle.local.end = nth + 1;
            }
            let kind = handle.client.backend().kind(*id).to_owned();
            let memories: [*mut MemoryHandle; 2] = Space::ALL.map(|space| {
                let local_device_id = if local { location.ordinal } else { -1 };
                let base = PJRT_Memory { vtable: &raw const MEMORY_FUNCTIONS.0, local_device_id, memory_kind_id: space as i32 };
                Box::into_raw(Box::new(MemoryHandle {
                    base,
                    text: format!("{}:{id} {}", handle.topology.name, space.name()),
                    devices: [null_mut()],
                    client: Arc::clone(&handle.client),
                    id: (nth * Space::ALL.len() + space as usize) as i64,
                    device: *id,
                    space,
                    attached: Mutex::default(),
                }))
            });
            let text = format!("{}:{id}", handle.topology.name);
            let client = Arc::clone(&handle.client);
            let (capability, attributes) = device_attributes_for(handle.client.backend().target(), *id, location);
            let device = DeviceHandle {
                client: Some(client),
                id: *id,
                location,
                kind,
                text,
                memories: memories.map(<*mut MemoryHandle>::cast),
                attributes,
                _capability: capability,
            };
            let device: *mut PJRT_Device = Box::into_raw(Box::new(device)).cast();
            for memory in memories {
                // SAFETY: the memory was just made, and nothing else has it yet.
                unsafe { (*memory).devices = [device] };
                handle.memories.push(memory.cast());
            }
            handle.devices.push(device);
            // A device is its own description.
            handle.topology.descriptions.push(device.cast());
        }
        Ok(handle)
    }

    /// The handles of `device` and of its memories.
    fn place(&self, device: i64) -> Result<(*mut PJRT_Device, [*mut PJRT_Memory; 2]), Error> {
        let nth = self.client.devices().iter().position(|known| *known == device);
        let nth = nth.ok_or_else(|| Error::not_found(format!("there is no device {device}")))?;
        // Each device's, one of each space, one device after another.
        let memories = std::array::from_fn(|space| self.memories[nth * Space::ALL.len() + space]);
        Ok((self.devices[nth], memories))
    }

    /// The handle of `executable`, one of this client's, on its devices.
    fn loaded(&self, executable: Executable) -> Result<*mut PJRT_LoadedExecutable, Error> {
        let executable = Arc::new(executable);
        let places = executable.local_devices().iter().map(|device| self.place(*device));
        let (devices, memories) = places.collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
        let topology = &self.client.backend().target().topology;
        let partitions = executable.compiled().program.partitions as c_int;
        let numbers = (0 as c_int..).zip(executable.devices()).filter_map(|(rank, &id)| {
            (topology.location(id)?.process == topology.process).then_some(PJRT_LogicalDeviceIds {
                replica: rank / partitions,
                partition: rank % partitions,
            })
        });
        let numbers = numbers.collect();
        Ok(Box::into_raw(Box::new(LoadedHandle { executable, devices, memories, numbers })).cast())
    }
}

struct ExecuteContextHandle {
    ctx: Arc<ffi::ExecutionContext>,
}

impl BufferHandle {
    fn give_in_memory(buffer: Buffer, device: *mut PJRT_Device, memory: *mut PJRT_Memory) -> *mut PJRT_Buffer {
        let element_type = buffer.shape().element.code();
        let dims: Vec<i64> = buffer.shape().dims.iter().map(|size| *size as i64).collect();
        let unpadded_dims = OnceLock::new();
        if let Some(known) = buffer.known_unpadded_dims() {
            let _ = unpadded_dims.set(known.iter().map(|size| *size as i64).collect());
        }
        let dynamic_dim_indices: Vec<usize> = buffer.dynamic_dim_indices().to_vec();
        let minor_to_major = match buffer.minor_to_major() {
            Some(order) => order.iter().map(|&d| d as i64).collect(),
            None => (0..dims.len() as i64).rev().collect(),
        };
        Box::into_raw(Box::new(Self {
            buffer,
            device,
            memory,
            element_type,
            dims,
            unpadded_dims,
            dynamic_dim_indices,
            minor_to_major,
        }))
        .cast()
    }

    fn give_token_in_memory(buffer: Buffer, device: *mut PJRT_Device, memory: *mut PJRT_Memory) -> *mut PJRT_Buffer {
        let unpadded_dims = OnceLock::new();
        let _ = unpadded_dims.set(Vec::new());
        Box::into_raw(Box::new(Self {
            buffer,
            device,
            memory,
            element_type: PJRT_Buffer_Type_TOKEN,
            dims: Vec::new(),
            unpadded_dims,
            dynamic_dim_indices: Vec::new(),
            minor_to_major: Vec::new(),
        }))
        .cast()
    }

    fn give_like(
        buffer: Buffer,
        template: &Self,
        device: *mut PJRT_Device,
        memory: *mut PJRT_Memory,
    ) -> *mut PJRT_Buffer {
        if template.element_type == PJRT_Buffer_Type_TOKEN {
            Self::give_token_in_memory(buffer, device, memory)
        } else {
            Self::give_in_memory(buffer, device, memory)
        }
    }

    fn give_token(buffer: Buffer, (device, memories): (*mut PJRT_Device, [*mut PJRT_Memory; 2])) -> *mut PJRT_Buffer {
        let memory = memories[buffer.space() as usize];
        Self::give_token_in_memory(buffer, device, memory)
    }

    /// Its handle on `device`, in whichever of `memories` it is in.
    fn give(buffer: Buffer, (device, memories): (*mut PJRT_Device, [*mut PJRT_Memory; 2])) -> *mut PJRT_Buffer {
        let memory = memories[buffer.space() as usize];
        Self::give_in_memory(buffer, device, memory)
    }
}

type SendCallback =
    Option<unsafe extern "C" fn(*mut PJRT_Chunk, *mut PJRT_CallbackError, usize, bool, *mut c_void) -> *mut PJRT_Error>;
type RecvCallback = Option<unsafe extern "C" fn(*mut PJRT_CopyToDeviceStream, *mut c_void)>;

/// What a program run through the C API sends to the host and receives from there: the caller's callbacks of one
/// device, by channel, each with what it is called with. The caller keeps them until the execute it gave them to
/// returns, and a run's transfers are over before that.
struct Callbacks {
    sends: Vec<(i64, *mut c_void, SendCallback)>,
    recvs: Vec<(i64, *mut c_void, RecvCallback)>,
}

// SAFETY: the caller hands its callbacks over for the execute, which calls them from the thread that runs it.
unsafe impl Send for Callbacks {}
// SAFETY: as above; nothing here changes after it is made.
unsafe impl Sync for Callbacks {}

impl Transfers for Callbacks {
    fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), Error> {
        let found = self.sends.iter().find(|(own, ..)| *own == channel);
        let none = || Error::invalid(format!("no callback takes what is sent on channel {channel}"));
        let (_, user, call) = found.ok_or_else(none)?;
        let call = call.ok_or_else(|| Error::invalid(format!("the callback of channel {channel} is null")))?;
        // The callback takes the chunk over, and lets go of its bytes through `drop_chunk`.
        let data = Box::into_raw(Box::<[u8]>::from(bytes));
        let mut chunk = PJRT_Chunk {
            data: data.cast(),
            size: bytes.len(),
            deleter: Some(drop_chunk),
            deleter_arg: ptr::without_provenance_mut(bytes.len()),
        };
        let mut error: PJRT_CallbackError = Some(callback_error);
        // SAFETY: the caller's callback, which it keeps until the execute returns.
        taken(unsafe { call(&raw mut chunk, &raw mut error, bytes.len(), true, *user) })
    }

    fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), Error> {
        let found = self.recvs.iter().find(|(own, ..)| *own == channel);
        let none = || Error::invalid(format!("no callback gives what is received on channel {channel}"));
        let (_, user, call) = found.ok_or_else(none)?;
        let call = call.ok_or_else(|| Error::invalid(format!("the callback of channel {channel} is null")))?;
        let held = Mutex::new((Vec::new(), false));
        let stream = Arc::new(Received { total: into.len(), held, changed: Condvar::new() });
        // The callback takes the stream over, and lets go of it through `stream_destroy`.
        let handle = Box::into_raw(Box::new(Arc::clone(&stream)));
        // SAFETY: as above.
        unsafe { call(handle.cast(), *user) };
        stream.wait_into(into)
    }
}

/// Each device's list of the callbacks `lists` has, of `each` each.
///
/// # Safety
/// `lists` is null or holds `count` lists of `each`, where `each` is not zero.
unsafe fn per_device<'a, T>(lists: Option<*mut *mut T>, (count, each): (usize, usize)) -> Result<Vec<&'a [T]>, Error> {
    match (lists, each) {
        (_, 0) => Ok(vec![&[][..]; count]),
        (Some(lists), _) => {
            // SAFETY: the caller's promise.
            let lists = unsafe { elements(lists, count) }?;
            // SAFETY: as above.
            lists.iter().map(|list| unsafe { elements(*list, each) }).collect()
        }
        (None, _) => Err(Error::invalid("callbacks are counted that are not given")),
    }
}

/// Lets go of the bytes of a chunk of `length` that a send gave its callback.
unsafe extern "C" fn drop_chunk(data: *mut c_void, length: *mut c_void) {
    // SAFETY: `Callbacks::send` made them so, of that length, and the callback lets go of them once.
    drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(data.cast::<u8>(), length.addr())) });
}

/// The error a callback says it met, as it makes one.
unsafe extern "C" fn callback_error(code_of: PJRT_Error_Code, message: *const c_char, size: usize) -> *mut PJRT_Error {
    // SAFETY: the callback gives a message of `size` bytes.
    let message = unsafe { text(message, size) }.unwrap_or_default();
    let code = code(code_of).unwrap_or(Code::Unknown);
    give_error(Error::with_code(code, message))
}

/// What a callback returned: nothing, or an error it made through `callback_error`, taken back.
fn taken(error: *mut PJRT_Error) -> Result<(), Error> {
    if error.is_null() {
        return Ok(());
    }
    // SAFETY: the callback made it through `callback_error`, and gives it up by returning it.
    Err(unsafe { Box::from_raw(error.cast::<ErrorHandle>()) }.error)
}

/// What a receive takes from the host through a stream (`PJRT_CopyToDeviceStream`): the bytes so far, and whether the
/// callback that had the stream let go of it.
struct Received {
    total: usize,
    held: Mutex<(Vec<u8>, bool)>,
    changed: Condvar,
}

impl Received {
    fn held(&self) -> std::sync::MutexGuard<'_, (Vec<u8>, bool)> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn current(&self) -> usize {
        self.held().0.len()
    }

    fn add(&self, bytes: &[u8]) -> Result<(), Error> {
        let mut held = self.held();
        if held.0.len() + bytes.len() > self.total {
            let (had, total) = (held.0.len(), self.total);
            let more = bytes.len();
            return Err(Error::invalid(format!("{more} bytes more than the {total} a receive takes, after {had}")));
        }
        held.0.extend_from_slice(bytes);
        self.changed.notify_all();
        Ok(())
    }

    fn let_go(&self) {
        self.held().1 = true;
        self.changed.notify_all();
    }

    /// Waits for all of its bytes, which it puts in `into`, or for the callback to let go of it without them.
    fn wait_into(&self, into: &mut [u8]) -> Result<(), Error> {
        let mut held = self.held();
        while held.0.len() < self.total && !held.1 {
            held = self.changed.wait(held).unwrap_or_else(PoisonError::into_inner);
        }
        if held.0.len() < self.total {
            let (had, total) = (held.0.len(), self.total);
            let message = format!("the host let go of a receive of {total} bytes after {had}");
            return Err(Error::with_code(Code::Aborted, message));
        }
        into.copy_from_slice(&held.0);
        Ok(())
    }
}

fn give_event(event: Event) -> *mut PJRT_Event {
    Box::into_raw(Box::new(event)).cast()
}

/// The layout of tensors of `rank` dimensions, as XLA writes it down.
fn give_layout(rank: usize) -> *mut PJRT_Layouts_MemoryLayout {
    give_layout_order(None, rank)
}

fn give_layout_order(minor_to_major: Option<&[usize]>, rank: usize) -> *mut PJRT_Layouts_MemoryLayout {
    let dims: Vec<String> = match minor_to_major {
        Some(order) => order.iter().map(|dim| dim.to_string()).collect(),
        None => (0..rank).rev().map(|dim| dim.to_string()).collect(),
    };
    Box::into_raw(Box::new(format!("{{{}}}", dims.join(",")))).cast()
}

fn give_layout_from_i64(minor_to_major: &[i64]) -> *mut PJRT_Layouts_MemoryLayout {
    let dims: Vec<String> = minor_to_major.iter().map(|dim| dim.to_string()).collect();
    Box::into_raw(Box::new(format!("{{{}}}", dims.join(",")))).cast()
}

impl ExecutableHandle {
    fn new(executable: Arc<Executable>) -> Self {
        let compiled = executable.compiled();
        let outputs = executable.outputs();
        let (inputs, outputs_in) = executable.spaces();
        let kinds = [&inputs[..], outputs_in].map(|spaces| spaces.iter().map(|space| space.name()).collect::<Vec<_>>());
        Self {
            code_bytes: executable.code_bytes(),
            types: outputs.iter().map(|shape| shape.element.code()).collect(),
            dims: outputs.iter().flat_map(|shape| &shape.dims).map(|size| *size as i64).collect(),
            ranks: outputs.iter().map(|shape| shape.dims.len()).collect(),
            kinds: kinds.clone().map(|names| names.iter().map(|name| name.as_ptr().cast()).collect()),
            kind_sizes: kinds.map(|names| names.iter().map(|name| name.len()).collect()),
            input_layouts: compiled
                .inputs
                .iter()
                .enumerate()
                .map(|(i, input)| give_layout_order(compiled.input_layout(i), compiled.tensors[*input].shape.dims.len()))
                .collect(),
            output_layouts: outputs
                .iter()
                .enumerate()
                .map(|(j, shape)| give_layout_order(compiled.output_layout(j), shape.dims.len()))
                .collect(),
            input_shardings: Shardings::new(&compiled.splits.0),
            output_shardings: Shardings::of_results(&compiled.splits.1[..compiled.user_outputs()]),
            cost_properties: OnceLock::new(),
            executable,
        }
    }

    fn cost_analysis(&self) -> &[PJRT_NamedValue] {
        let properties = self.cost_properties.get_or_init(|| {
            let compiled = self.executable.compiled();
            let cost = crate::plan::cost_analysis(compiled);
            let float_prop = |name: &'static str, value: f64| PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: null_mut(),
                name: name.as_ptr().cast(),
                name_size: name.len(),
                type_: PJRT_NamedValue_kFloat,
                value: PJRT_NamedValue_Value { float_value: value as f32 },
                value_size: 1,
            };
            let mut props = Vec::with_capacity(6);
            let plan_id = self.executable.plan_id();
            props.push(PJRT_NamedValue {
                struct_size: size_of::<PJRT_NamedValue>(),
                extension_start: null_mut(),
                name: crate::plan::PLAN_ID_COST_ANALYSIS_KEY.as_ptr().cast(),
                name_size: crate::plan::PLAN_ID_COST_ANALYSIS_KEY.len(),
                type_: PJRT_NamedValue_kString,
                value: PJRT_NamedValue_Value { string_value: plan_id.as_ptr().cast() },
                value_size: plan_id.len(),
            });
            props.push(float_prop(crate::plan::FLOPS_KEY, cost.hardware_flops));
            props.push(float_prop(crate::plan::HARDWARE_FLOPS_KEY, cost.hardware_flops));
            props.push(float_prop(crate::plan::BOUNDED_FLOPS_KEY, cost.bounded_flops));
            props.push(float_prop(crate::plan::UNSIZED_LAUNCHES_KEY, cost.unsized_launches));
            if let Some(model_flops) = cost.model_flops {
                props.push(float_prop(crate::plan::MODEL_FLOPS_KEY, model_flops));
            }
            CostProperties(props)
        });
        &properties.0
    }
}

/// Return codes of [`memory_plan_lookup`].
pub const MEMORY_PLAN_LOOKUP_MISSING: u8 = 0;
pub const MEMORY_PLAN_LOOKUP_UNIQUE: u8 = 1;
pub const MEMORY_PLAN_LOOKUP_AMBIGUOUS: u8 = 2;

/// Status-preserving lookup of a live executable's compact binary `RMPL` memory plan by unique
/// `rime.memory_plan_id` or `executable.fingerprint`.
///
/// Returns [`MEMORY_PLAN_LOOKUP_MISSING`] (`0`), [`MEMORY_PLAN_LOOKUP_UNIQUE`] (`1`, writing a
/// heap-allocated byte buffer into `out_ptr`/`out_len` released via [`free_memory_plan_bytes`]),
/// or [`MEMORY_PLAN_LOOKUP_AMBIGUOUS`] (`2`) when multiple live executables share `id`.
///
/// # Safety
///
/// `id` must be valid for reads of `id_len` bytes when `id_len > 0`; `out_ptr` and `out_len` must
/// be valid aligned writable pointers.
pub unsafe extern "C" fn memory_plan_lookup(
    id: *const u8,
    id_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> u8 {
    if out_ptr.is_null() || out_len.is_null() {
        return MEMORY_PLAN_LOOKUP_MISSING;
    }
    // SAFETY: caller guarantees `id` is valid for reads of `id_len` bytes when `id_len > 0`.
    let Ok(slice) = (unsafe {
        pjrt_abi::read_raw_byte_slice(id, id_len, isize::MAX as usize, core::marker::PhantomData)
    }) else {
        return MEMORY_PLAN_LOOKUP_MISSING;
    };
    let Ok(key) = std::str::from_utf8(slice) else {
        return MEMORY_PLAN_LOOKUP_MISSING;
    };
    let bytes = match crate::plan::lookup_live_plan_bytes(key) {
        crate::plan::LivePlanLookup::Missing => return MEMORY_PLAN_LOOKUP_MISSING,
        crate::plan::LivePlanLookup::Ambiguous => return MEMORY_PLAN_LOOKUP_AMBIGUOUS,
        crate::plan::LivePlanLookup::Unique(bytes) => bytes,
    };
    let boxed: Box<[u8]> = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed).cast::<u8>();
    // SAFETY: caller guarantees `out_ptr` and `out_len` are valid writable pointers.
    unsafe {
        *out_ptr = ptr;
        *out_len = len;
    }
    MEMORY_PLAN_LOOKUP_UNIQUE
}

/// Looks up a live compiled, cache-hit deserialized, or compile-only executable's compact binary
/// `RMPL` memory plan by its fingerprint (`rime.memory_plan_id` or `executable.fingerprint`).
///
/// On unique hit, writes a heap-allocated byte buffer into `out_ptr`/`out_len` (released via
/// [`free_memory_plan_bytes`]) and returns `true`.
///
/// # Safety
///
/// `id` must be valid for reads of `id_len` bytes when `id_len > 0`; `out_ptr` and `out_len` must
/// be valid aligned writable pointers.
pub unsafe extern "C" fn memory_plan_bytes(
    id: *const u8,
    id_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> bool {
    // SAFETY: delegates pointer contract unchanged to `memory_plan_lookup`.
    unsafe { memory_plan_lookup(id, id_len, out_ptr, out_len) == MEMORY_PLAN_LOOKUP_UNIQUE }
}

/// Releases a byte buffer previously returned by [`memory_plan_bytes`].
///
/// # Safety
///
/// `(ptr, len)` must come from a successful [`memory_plan_bytes`] call and be freed at most once.
pub unsafe extern "C" fn free_memory_plan_bytes(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
    // SAFETY: `(ptr, len)` came from `Box::into_raw(Box<[u8]>)` in `memory_plan_bytes`.
    unsafe { drop(Box::from_raw(slice)) };
}

// ------------------------------------------------------------------------------------------------
// Plugin and client
// ------------------------------------------------------------------------------------------------

/// The StableHLO versions this plugin reads.
static NEWEST_STABLEHLO: [i64; 3] = [1, 27, 3];
static OLDEST_STABLEHLO: [i64; 3] = [0, 9, 0];

const fn versions(name: &'static str, version: &'static [i64; 3]) -> PJRT_NamedValue {
    PJRT_NamedValue {
        struct_size: size_of::<PJRT_NamedValue>(),
        extension_start: null_mut(),
        name: name.as_ptr().cast(),
        name_size: name.len(),
        type_: PJRT_NamedValue_kInt64List,
        value: PJRT_NamedValue_Value { int64_array_value: version.as_ptr() },
        value_size: version.len(),
    }
}

static ATTRIBUTES: Constant<[PJRT_NamedValue; 2]> = Constant([
    versions("stablehlo_current_version", &NEWEST_STABLEHLO),
    versions("stablehlo_minimum_version", &OLDEST_STABLEHLO),
]);

const _: () = assert!(PJRT_NamedValue::SIZE == size_of::<PJRT_NamedValue>());
const _: () = assert!(PJRT_ProcessInfo::SIZE == size_of::<PJRT_ProcessInfo>());

/// A slice of versioned C-ABI structs whose caller element size matches this plugin's layout.
///
/// # Safety
///
/// `first` is null or points to `count` versioned structs starting with `struct_size`.
unsafe fn sized_elements<'a, A: Args>(first: *const A, count: usize, what: &str) -> Result<&'a [A], Error> {
    if count == 0 {
        return Ok(&[]);
    }
    present(first)?;
    // SAFETY: `first` is non-null; verify element 0's `struct_size` and total byte stride before stepping.
    let first_size = unsafe { whole(first)?.cast::<usize>().read() };
    if !pjrt_abi::validate_struct_array_stride(first_size, A::SIZE, size_of::<A>(), count) {
        return Err(Error::invalid(format!(
            "{what} of {first_size} bytes each (count {count}) do not match this plugin's layout ({} bytes)",
            size_of::<A>()
        )));
    }
    // Validate every remaining element's `struct_size` header via raw pointers BEFORE borrowing `&[A]`
    // so a shorter trailing element is never borrowed as a full `A`.
    for i in 1..count {
        // SAFETY: `count * size_of::<A>() <= isize::MAX` and each prior element matched `size_of::<A>()`.
        let item = unsafe { first.add(i) };
        let size = unsafe { whole(item)?.cast::<usize>().read() };
        if size != size_of::<A>() {
            return Err(Error::invalid(format!(
                "{what} of {size} bytes each do not match this plugin's layout ({} bytes)",
                size_of::<A>()
            )));
        }
    }
    // SAFETY: every element header in `0..count` matched `size_of::<A>()` and total bytes fit `isize::MAX`.
    unsafe { elements(first, count) }
}

/// The options a caller gives, by name.
///
/// # Safety
///
/// `first` points to `count` named values as the module's documentation says.
unsafe fn options(first: *const PJRT_NamedValue, count: usize) -> Result<Vec<(String, Value)>, Error> {
    // SAFETY: as the caller of this says.
    let values = unsafe { sized_elements(first, count, "options")? };
    let option = |value: &PJRT_NamedValue| {
        // SAFETY: the name is there, and the value is of the kind its type says.
        unsafe {
            let name = text(value.name, value.name_size)?;
            let value = match value.type_ {
                PJRT_NamedValue_kString => Value::Text(text(value.value.string_value, value.value_size)?),
                PJRT_NamedValue_kInt64 => Value::Integer(value.value.int64_value),
                PJRT_NamedValue_kInt64List => {
                    Value::Integers(elements(value.value.int64_array_value, value.value_size)?.to_vec())
                }
                PJRT_NamedValue_kFloat => Value::Float(value.value.float_value),
                PJRT_NamedValue_kBool => Value::Bool(value.value.bool_value),
                other => return Err(Error::invalid(format!("the option {name} is of an unknown type {other}"))),
            };
            Ok((name, value))
        }
    };
    values.iter().map(option).collect()
}

/// These pointers are borrowed only for the duration of Client_Create.
struct Bootstrap {
    get: unsafe extern "C" fn(*mut PJRT_KeyValueGetCallback_Args) -> *mut PJRT_Error,
    get_arg: *mut c_void,
    put: unsafe extern "C" fn(*mut PJRT_KeyValuePutCallback_Args) -> *mut PJRT_Error,
    put_arg: *mut c_void,
}

/// Active IP addresses that other network namespaces can reach. A
/// hostname can resolve only to a loopback alias inside a container.
pub(crate) fn interfaces() -> Result<Vec<String>, Error> {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    let mut head = null_mut();
    // SAFETY: getifaddrs initializes a list that lives until freeifaddrs.
    if unsafe { libc::getifaddrs(&mut head) } != 0 {
        return Err(Error::unavailable(std::io::Error::last_os_error().to_string()));
    }
    let mut found = Vec::new();
    let mut next = head;
    // SAFETY: each entry and its optional address belong to this list.
    // The family tag determines the concrete sockaddr representation.
    unsafe {
        while let Some(entry) = next.as_ref() {
            next = entry.ifa_next;
            if entry.ifa_flags & libc::IFF_UP as u32 == 0 || entry.ifa_addr.is_null() { continue; }
            let ip = match i32::from((*entry.ifa_addr).sa_family) {
                libc::AF_INET => {
                    let addr = (*entry.ifa_addr.cast::<libc::sockaddr_in>()).sin_addr.s_addr;
                    let ip = Ipv4Addr::from(addr.to_ne_bytes());
                    if ip.is_link_local() { continue; }
                    IpAddr::V4(ip)
                }
                libc::AF_INET6 => {
                    let addr = (*entry.ifa_addr.cast::<libc::sockaddr_in6>()).sin6_addr;
                    let ip = Ipv6Addr::from(addr.s6_addr);
                    if ip.is_unicast_link_local() { continue; }
                    IpAddr::V6(ip)
                }
                _ => continue,
            };
            if !ip.is_loopback() && !ip.is_unspecified() { found.push(ip.to_string()); }
        }
        libc::freeifaddrs(head);
    }
    Ok(found)
}

impl Store for Bootstrap {
    fn get(&self, key: &str) -> Result<Vec<u8>, Error> {
        let mut args = PJRT_KeyValueGetCallback_Args {
            struct_size: PJRT_KeyValueGetCallback_Args::SIZE, extension_start: null_mut(),
            key: key.as_ptr().cast(), key_size: key.len(), callback_error: Some(callback_error),
            user_arg: self.get_arg, value: null_mut(), value_size: 0, value_deleter_callback: None,
            // The distributed service owns the job's timeout. Allow it
            // the whole interval representable by this API.
            timeout_in_ms: c_int::MAX,
        };
        // SAFETY: the callback and its data are live throughout creation.
        taken(unsafe { (self.get)(&mut args) })?;
        let delete = args.value_deleter_callback.ok_or_else(|| Error::invalid("a PJRT value needs its deleter"))?;
        // SAFETY: a successful get supplies these bytes until its deleter is called.
        let bytes = unsafe { elements(args.value.cast::<u8>(), args.value_size) }.map(<[u8]>::to_vec);
        // SAFETY: return exactly the pointer supplied by this get, once.
        unsafe { delete(args.value) };
        bytes
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<(), Error> {
        let mut args = PJRT_KeyValuePutCallback_Args {
            struct_size: PJRT_KeyValuePutCallback_Args::SIZE, extension_start: null_mut(),
            key: key.as_ptr().cast(), key_size: key.len(), callback_error: Some(callback_error),
            user_arg: self.put_arg, value: value.as_ptr().cast(), value_size: value.len(),
        };
        // SAFETY: the callback borrows both slices only for the call.
        taken(unsafe { (self.put)(&mut args) })
    }
}

unsafe extern "C" fn client_create<P: Plugin>(args: *mut PJRT_Client_Create_Args) -> *mut PJRT_Error {
    // SAFETY: arguments are as the module says.
    unsafe {
        call(args, |args| {
            let mut options = options((*args).create_options, (*args).num_options)?;
            let nodes = Processes::parse(&mut options)?;
            let backend = P::open(&options)?;
            // A single-process client need not initialize the callback fields.
            let client = if nodes.count == 1 {
                Client::standalone(backend, nodes.partition)
            } else {
                let (Some(get), Some(put)) = ((*args).kv_get_callback, (*args).kv_put_callback) else {
                    return Err(Error::invalid("multiple processes need PJRT key-value get and put callbacks"));
                };
                let store = Bootstrap { get, get_arg: (*args).kv_get_user_arg, put, put_arg: (*args).kv_put_user_arg };
                Client::join(backend, nodes.process, nodes.count, nodes.partition, &store)?
            };
            (*args).client = Box::into_raw(Box::new(ClientHandle::new(client)?)).cast();
            Ok(())
        })
    }
}

unsafe extern "C" fn topology_create<P: Plugin>(
    args: *mut PJRT_TopologyDescription_Create_Args,
) -> *mut PJRT_Error {
    // SAFETY: arguments are as the module says.
    unsafe {
        call(args, |args| {
            let name = if (*args).topology_name.is_null() && (*args).topology_name_size == 0 {
                String::new()
            } else {
                text((*args).topology_name, (*args).topology_name_size)?
            };
            let options = options((*args).create_options, (*args).num_options)?;
            let TopologyInfo { name, version, target } = P::topology(&name, &options)?;
            let version = format!("{version} (build {})", crate::BUILD);
            let handle = TopologyHandle::standalone(name, version, target)?;
            (*args).topology = Box::into_raw(Box::new(handle)).cast();
            Ok(())
        })
    }
}

/// Resolves `(device_id, space)` for a buffer creation API accepting either `memory`, `device`, or
/// both, verifying client ownership and device/memory consistency.
unsafe fn resolve_buffer_target(
    client: &ClientHandle,
    device: *mut PJRT_Device,
    memory: *mut PJRT_Memory,
    what: &str,
) -> Result<(i64, Space), Error> {
    // SAFETY: caller provides valid handles or null per PJRT contract.
    unsafe {
        let (of, dev_id, space) = if memory.is_null() {
            let dev: &DeviceHandle = behind(device)?;
            (dev.client()?, dev.id, Space::Device)
        } else {
            let mem: &MemoryHandle = behind(memory)?;
            if !device.is_null() {
                let dev: &DeviceHandle = behind(device)?;
                if !Arc::ptr_eq(dev.client()?, &mem.client) || dev.id != mem.device {
                    return Err(Error::invalid(format!("{what} memory does not belong to the given device")));
                }
            }
            (&mem.client, mem.device, mem.space)
        };
        if !Arc::ptr_eq(of, &client.client) {
            return Err(Error::invalid(format!("{what} is to be made on a device of another client")));
        }
        Ok((dev_id, space))
    }
}

struct AsyncTrackingEventHandle {
    _description: String,
}

struct AsyncH2DHandle {
    manager: AsyncH2DManager,
    device: *mut PJRT_Device,
    memory: *mut PJRT_Memory,
}

struct OwnedBytes(*mut [u8]);

// SAFETY: `OwnedBytes` uniquely owns the heap allocation created by `Box::into_raw` and only
// releases it when removed from `CANONICAL_SHAPES` on `delete_canonical_shape`.
unsafe impl Send for OwnedBytes {}

impl Drop for OwnedBytes {
    fn drop(&mut self) {
        // SAFETY: `self.0` was created via `Box::into_raw` and is dropped at most once.
        unsafe { drop(Box::from_raw(self.0)) };
    }
}

/// Keeps serialized canonical `ShapeProto` byte slices alive until `serialized_shape_deleter`
/// frees them by data pointer (since PJRT's deleter takes only `const char*` without a length).
static CANONICAL_SHAPES: Mutex<Option<HashMap<usize, OwnedBytes>>> = Mutex::new(None);
static EMPTY_CANONICAL_SHAPE: [u8; 0] = [];

unsafe extern "C" fn delete_canonical_shape(ptr: *const c_char) {
    if ptr.is_null() || std::ptr::eq(ptr.cast::<u8>(), EMPTY_CANONICAL_SHAPE.as_ptr()) {
        return;
    }
    let mut guard = CANONICAL_SHAPES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(map) = guard.as_mut() {
        map.remove(&ptr.addr());
    }
}

/// Parses a non-OK PJRT error with optional binary `PJRT_NamedValue` status payloads.
unsafe fn parse_error_with_payloads(
    error_code: PJRT_Error_Code,
    msg: *const c_char,
    msg_size: usize,
    payloads: *const PJRT_NamedValue,
    num_payloads: usize,
) -> Result<Error, Error> {
    // SAFETY: caller provides `msg` of `msg_size` bytes and `payloads` of `num_payloads` entries.
    unsafe {
        let mut err = Error::with_code(code(error_code)?, text(msg, msg_size)?);
        for entry in sized_elements(payloads, num_payloads, "status payloads")? {
            let key = text(entry.name, entry.name_size)?;
            if entry.type_ != PJRT_NamedValue_kString {
                return Err(Error::invalid(format!("status payload `{key}` must be a string/byte value")));
            }
            let val = elements(entry.value.string_value.cast::<u8>(), entry.value_size)?.to_vec();
            err = err.with_payload(key, val);
        }
        Ok(err)
    }
}

/// Decodes a non-OK error inside a void C callback (never panicking on malformed caller inputs).
unsafe fn decode_callback_error(error_code: PJRT_Error_Code, msg: *const c_char, msg_size: usize) -> Error {
    // SAFETY: caller provides `msg` valid for `msg_size` bytes when `msg_size > 0`.
    let code = code(error_code).unwrap_or(Code::Unknown);
    let message = unsafe { text(msg, msg_size) }.unwrap_or_default();
    Error::with_code(code, message)
}

unsafe extern "C" fn copy_raw_future_callback(args: *mut PJRT_Buffer_CopyRawToHostFuture_Callback_Args) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if args.is_null() {
            return;
        }
        // SAFETY: caller passes a valid `PJRT_Buffer_CopyRawToHostFuture_Callback_Args` with the
        // one-shot `callback_data` returned by `buffer_copy_raw_future`.
        unsafe {
            if (*args).struct_size < PJRT_Buffer_CopyRawToHostFuture_Callback_Args::SIZE
                || (*args).callback_data.is_null()
            {
                return;
            }
            let future = *Box::from_raw((*args).callback_data.cast::<CopyRawFuture>());
            if (*args).error_code != PJRT_Error_Code_OK {
                future.complete(Err(decode_callback_error(
                    (*args).error_code,
                    (*args).error_message,
                    (*args).error_message_size,
                )));
                return;
            }
            let size = future.transfer_size();
            if size > 0 && (*args).dst.is_null() {
                future.complete(Err(Error::invalid("null destination for raw host copy")));
                return;
            }
            let into = Destination((*args).dst.cast::<u8>());
            future.complete(Ok(Box::new(move |bytes: &[u8]| {
                if !bytes.is_empty() {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), into.at(0), bytes.len());
                }
            })));
        }
    }));
}

unsafe extern "C" fn control_dependency_callback(args: *mut PJRT_Buffer_DonateWithControlDependency_Callback_Args) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if args.is_null() {
            return;
        }
        // SAFETY: caller passes a valid `PJRT_Buffer_DonateWithControlDependency_Callback_Args`
        // with the one-shot `callback_data` returned by `buffer_donate_with_control_dependency`.
        unsafe {
            if (*args).struct_size < PJRT_Buffer_DonateWithControlDependency_Callback_Args::SIZE
                || (*args).callback_data.is_null()
            {
                return;
            }
            let dep = *Box::from_raw((*args).callback_data.cast::<ControlDependency>());
            if (*args).error_code == PJRT_Error_Code_OK {
                dep.complete(Ok(()));
            } else {
                dep.complete(Err(decode_callback_error(
                    (*args).error_code,
                    (*args).error_message,
                    (*args).error_message_size,
                )));
            }
        }
    }));
}

/// Validates a host transfer slice `(offset, transfer_size)` against `buffer_bytes` and returns `(offset, size)`.
fn validate_transfer_span(buffer_bytes: usize, offset: i64, transfer_size: i64) -> Result<(usize, usize), Error> {
    if offset < 0 || transfer_size < 0 {
        return Err(Error::invalid("a part of a buffer has a negative place or size"));
    }
    pjrt_abi::validate_raw_copy_range(buffer_bytes, offset, transfer_size)
        .ok_or_else(|| Error::invalid(format!("{transfer_size} bytes from byte {offset} of a buffer of {buffer_bytes}")))
}

/// Copies host bytes laid out according to `strides` (or contiguous row-major if `strides` is empty)
/// into row-major order for `(shape, bytes)`.
unsafe fn read_host_bytes<'a>(
    data: *const u8,
    shape: &Shape,
    bytes: usize,
    strides: &[i64],
    staging: &'a mut Vec<u8>,
) -> Result<&'a [u8], Error> {
    // SAFETY: caller guarantees `data` covers the requested elements per `strides` or `bytes`.
    unsafe {
        if strides.is_empty() || is_row_major_contiguous(shape.element, &shape.dims, strides) {
            return elements(data, bytes);
        }
        // Validate rank match and non-overflowing `i64`/`isize` offset bounds before touching `data`.
        extent(shape.element, &shape.dims, strides)?;
        *staging = crate::eval::zeroed(bytes)?;
        if bytes > 0 {
            present(data)?;
        }
        strided((shape.element, &shape.dims), strides, |at, there, count| {
            // The caller's strides lead from `data` to each of its elements.
            staging[at..at + count].copy_from_slice(slice::from_raw_parts(data.offset(there), count));
        })?;
        Ok(staging.as_slice())
    }
}

fn buffer_index(raw: c_int) -> Result<usize, Error> {
    usize::try_from(raw).map_err(|_| Error::invalid(format!("negative buffer index {raw}")))
}

/// Validates a shape's `(element_type, dims)` and returns its `(Shape, byte_size)`.
unsafe fn validate_shape_dims(
    element_type: PJRT_Buffer_Type,
    dims_ptr: *const i64,
    num_dims: usize,
) -> Result<(Shape, usize), Error> {
    // SAFETY: caller provides `dims_ptr` of `num_dims` elements.
    unsafe {
        let element = Element::from_code(element_type)
            .ok_or_else(|| Error::unimplemented(format!("buffers of the PJRT type {element_type}")))?;
        let raw_dims = elements(dims_ptr, num_dims)?;
        let bytes = match pjrt_abi::validate_raw_shape_dims(element.bytes(), raw_dims) {
            Ok(bytes) => bytes,
            Err(pjrt_abi::ShapeDimError::NegativeDim) => return Err(Error::invalid("an extent is negative")),
            Err(pjrt_abi::ShapeDimError::Overflow) => {
                return Err(Error::invalid(format!("a buffer of {raw_dims:?} is larger than memory can be")));
            }
        };
        let dims: Vec<u64> = raw_dims.iter().map(|&size| size as u64).collect();
        Ok((Shape { element, dims }, bytes))
    }
}

/// Copies host bytes laid out according to `strides` (or contiguous row-major if `strides` is empty)
/// into the physical device order `minor_to_major` (`None` = canonical row-major) for `(shape, bytes)`.
unsafe fn read_host_bytes_for_layout<'a>(
    data: *const u8,
    shape: &Shape,
    bytes: usize,
    strides: &[i64],
    minor_to_major: Option<&[usize]>,
    staging: &'a mut Vec<u8>,
) -> Result<&'a [u8], Error> {
    // SAFETY: caller guarantees `data` covers the requested elements per `strides` or `bytes`.
    unsafe {
        let Some(m2m) = minor_to_major else {
            return read_host_bytes(data, shape, bytes, strides, staging);
        };
        let logical_strides: Cow<'_, [i64]> = if strides.is_empty() {
            let canon: Vec<i64> = (0..shape.dims.len() as i64).rev().collect();
            Cow::Owned(dense(shape.element, &shape.dims, &canon))
        } else {
            extent(shape.element, &shape.dims, strides)?;
            Cow::Borrowed(strides)
        };
        let p = crate::options::major_to_minor(m2m);
        let phys_shape = Shape { element: shape.element, dims: crate::options::permute_dims(&shape.dims, m2m) };
        let permuted_strides: Vec<i64> = p.iter().map(|&d| logical_strides[d]).collect();
        read_host_bytes(data, &phys_shape, bytes, &permuted_strides, staging)
    }
}

/// Infers a dense `minor_to_major` permutation from explicit byte strides, returning `None` for
/// canonical row-major, `Some(order)` for a non-canonical dense permutation, or `Err(Unimplemented)`
/// for non-dense (padded/broadcast/negative) strides. Unit axes (`dims[d] == 1`) only index `0`, so
/// their stride does not affect density: matching strides preserve supplied order where recoverable,
/// and other unit axes (such as stride-0 `newaxis` dimensions) are appended deterministically.
fn dense_order_from_strides(element: Element, dims: &[u64], strides: &[i64]) -> Result<Option<Vec<usize>>, Error> {
    if strides.len() != dims.len() {
        return Err(Error::invalid(format!("{} strides for {} dimensions", strides.len(), dims.len())));
    }
    if is_dense_row_major_strides(element, dims, strides) {
        return Ok(None);
    }
    let rank = dims.len();
    let has_zero = dims.contains(&0);
    let mut used = vec![false; rank];
    let mut order = Vec::with_capacity(rank);
    let mut expected = element.bytes() as i64;
    loop {
        while let Some(dim) = (0..rank).find(|&d| !used[d] && dims[d] == 1 && strides[d] == expected) {
            used[dim] = true;
            order.push(dim);
        }
        if let Some(dim) = (0..rank).find(|&d| !used[d] && dims[d] > 1 && strides[d] == expected) {
            used[dim] = true;
            order.push(dim);
            expected = expected.wrapping_mul(dims[dim] as i64);
            continue;
        }
        if !has_zero && (0..rank).any(|d| !used[d] && dims[d] > 1) {
            return Err(Error::unimplemented("non-dense strided buffers on a device"));
        }
        break;
    }
    for d in (0..rank).rev() {
        if !used[d] {
            used[d] = true;
            order.push(d);
        }
    }
    Ok((!crate::options::is_canonical_minor_to_major(&order)).then_some(order))
}

/// Validates a device buffer's `(element_type, dims, optional device_layout)` and returns its
/// `(logical_shape, byte_size, optional_non_canonical_minor_to_major)`.
unsafe fn validate_device_shape(
    element_type: PJRT_Buffer_Type,
    dims_ptr: *const i64,
    num_dims: usize,
    layout: *const PJRT_Buffer_MemoryLayout,
) -> Result<(Shape, usize, Option<Vec<usize>>), Error> {
    // SAFETY: caller provides `dims_ptr` of `num_dims` elements and null or valid `layout`.
    unsafe {
        let (shape, bytes) = validate_shape_dims(element_type, dims_ptr, num_dims)?;
        if layout.is_null() {
            return Ok((shape, bytes, None));
        }
        present(layout)?;
        let order = if (*layout).type_ == PJRT_Buffer_MemoryLayout_Type_Strides {
            let s = (*layout).value.strides;
            let strides = elements(s.byte_strides, s.num_byte_strides)?;
            dense_order_from_strides(shape.element, &shape.dims, strides)?
        } else {
            let tiled = (*layout).value.tiled;
            if tiled.num_tiles != 0 {
                return Err(Error::unimplemented("layouts with tiles"));
            }
            let raw = elements(tiled.minor_to_major, tiled.minor_to_major_size)?;
            crate::options::validate_minor_to_major(raw, shape.dims.len())?
        };
        Ok((shape, bytes, order))
    }
}

fn named_value_to_ffi_attr(value: Value) -> crate::program::FfiAttr {
    use crate::program::FfiAttr;
    match value {
        Value::Text(s) => FfiAttr::String(s),
        Value::Integer(v) => FfiAttr::Scalar { element: Element::S64, bytes: v.to_le_bytes().to_vec() },
        Value::Integers(vs) => {
            let count = vs.len();
            let mut bytes = Vec::with_capacity(count * 8);
            for v in vs {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            FfiAttr::Array { element: Element::S64, count, bytes }
        }
        Value::Float(v) => FfiAttr::Scalar { element: Element::F32, bytes: v.to_le_bytes().to_vec() },
        Value::Bool(v) => FfiAttr::Scalar { element: Element::Pred, bytes: vec![u8::from(v)] },
    }
}

fn as_ffi_handler(ptr: *mut c_void) -> Option<XLA_FFI_Handler> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller passed a C function pointer matching `XLA_FFI_Handler`.
    Some(unsafe { std::mem::transmute::<*mut c_void, XLA_FFI_Handler>(ptr) })
}

/// Finds a device by its number.
fn lookup(client: &ClientHandle, id: c_int) -> Result<*mut PJRT_Device, Error> {
    client.place(id.into()).map(|(device, _)| device)
}

functions! {
    fn plugin_initialize(_args: PJRT_Plugin_Initialize_Args) {}

    fn plugin_attributes(args: PJRT_Plugin_Attributes_Args) {
        ((*args).attributes, (*args).num_attributes) = (ATTRIBUTES.0.as_ptr(), ATTRIBUTES.0.len());
    }

    fn client_destroy(args: PJRT_Client_Destroy_Args) {
        drop_handle::<_, ClientHandle>((*args).client);
    }

    fn client_platform_name(args: PJRT_Client_PlatformName_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        ((*args).platform_name, (*args).platform_name_size) =
            (client.topology.name.as_ptr().cast(), client.topology.name.len());
    }

    fn client_platform_version(args: PJRT_Client_PlatformVersion_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        ((*args).platform_version, (*args).platform_version_size) =
            (client.topology.version.as_ptr().cast(), client.topology.version.len());
    }

    fn client_process_index(args: PJRT_Client_ProcessIndex_Args) {
        let handle: &ClientHandle = behind((*args).client)?;
        (*args).process_index = handle.client.backend().target().topology.process;
    }

    fn client_processes(args: PJRT_Client_UpdateGlobalProcessInfo_Args) {
        let handle: &ClientHandle = behind((*args).client)?;
        let infos = sized_elements((*args).process_infos, (*args).num_process_infos, "process infos")?;
        for info in infos {
            match info.state {
                PJRT_ProcessState_kConnected => handle.client.update_process(info.task_id, Some(info.incarnation_id)),
                PJRT_ProcessState_kDisconnected | PJRT_ProcessState_kError => handle.client.update_process(info.task_id, None),
                // An uninitialized task has yet to report an incarnation.
                _ => {}
            }
        }
    }

    fn client_topology(args: PJRT_Client_TopologyDescription_Args) {
        // The client owns its topology description for its lifetime.
        let client: &ClientHandle = behind((*args).client)?;
        (*args).topology = (&raw const client.topology).cast_mut().cast();
    }

    fn client_devices(args: PJRT_Client_Devices_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        ((*args).devices, (*args).num_devices) = (client.devices.as_ptr(), client.devices.len());
    }

    fn client_addressable_devices(args: PJRT_Client_AddressableDevices_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let local = &client.devices[client.local.clone()];
        ((*args).addressable_devices, (*args).num_addressable_devices) = (local.as_ptr(), local.len());
    }

    fn client_lookup_device(args: PJRT_Client_LookupDevice_Args) {
        (*args).device = lookup(behind((*args).client)?, (*args).id)?;
    }

    fn client_lookup_addressable_device(args: PJRT_Client_LookupAddressableDevice_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let local = &client.devices[client.local.clone()];
        let device = usize::try_from((*args).local_hardware_id).ok().and_then(|nth| local.get(nth));
        let missing = || Error::not_found(format!("there is no device in place {}", (*args).local_hardware_id));
        (*args).addressable_device = *device.ok_or_else(missing)?;
    }

    fn client_addressable_memories(args: PJRT_Client_AddressableMemories_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let count = Space::ALL.len();
        let local = &client.memories[client.local.start * count..client.local.end * count];
        ((*args).addressable_memories, (*args).num_addressable_memories) = (local.as_ptr(), local.len());
    }

    fn client_default_assignment(args: PJRT_Client_DefaultDeviceAssignment_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let count = usize::try_from((*args).num_replicas).ok().zip(usize::try_from((*args).num_partitions).ok());
        let count = count.and_then(|(replicas, partitions)| replicas.checked_mul(partitions));
        let devices = client.client.devices();
        let count = count.filter(|count| *count <= devices.len() && *count <= (*args).default_assignment_size);
        let count = count.ok_or_else(|| Error::invalid(format!(
            "{} replicas of {} partitions do not fit {} devices",
            (*args).num_replicas, (*args).num_partitions, devices.len(),
        )))?;
        if count > 0 {
            present((*args).default_assignment)?;
        }
        for (nth, device) in devices[..count].iter().enumerate() {
            (*args).default_assignment.add(nth).write(*device as c_int);
        }
    }

    fn client_compile(args: PJRT_Client_Compile_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let program = whole((*args).program)?;
        let format = text((*program).format, (*program).format_size)?;
        if format != "mlir" {
            return Err(Error::unimplemented(format!("programs in the format {format}")));
        }
        let code = elements((*program).code.cast_const().cast::<u8>(), (*program).code_size)?;
        let options = elements((*args).compile_options.cast::<u8>(), (*args).compile_options_size)?;
        (*args).executable = client.loaded(client.client.compile(code, options)?)?;
    }

    fn client_load(args: PJRT_Client_Load_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let executable: &ExecutableHandle = behind((*args).executable)?;
        let (opts, size) = ((*args).compile_options, (*args).compile_options_size);
        let options = if opts.is_null() && size == 0 { None } else { Some(elements(opts.cast::<u8>(), size)?) };
        let loaded = client.client.load_executable(&executable.executable, options)?;
        (*args).loaded_executable = client.loaded(loaded)?;
    }

    fn executable_deserialize(args: PJRT_Executable_DeserializeAndLoad_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let load = (*args).load_options;
        if !load.is_null() {
            let load = whole(load)?;
            if (*load).computation_origin_size > 0 || !(*load).multi_slice_config.is_null() {
                return Err(Error::unimplemented("executables loaded at an origin or over slices"));
            }
        }
        let bytes = elements((*args).serialized_executable.cast::<u8>(), (*args).serialized_executable_size)?;
        let options = (*args).overridden_serialized_compile_options;
        let size = (*args).overridden_serialized_compile_options_size;
        let options = if options.is_null() { None } else { Some(elements(options.cast::<u8>(), size)?) };
        let executable = client.client.deserialize(bytes, options)?;
        (*args).loaded_executable = client.loaded(executable)?;
    }

    fn client_buffer_from_host(args: PJRT_Client_BufferFromHostBuffer_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let (device, space) = resolve_buffer_target(client, (*args).device, (*args).memory, "a buffer")?;
        let (shape, bytes, order) =
            validate_device_shape((*args).type_, (*args).dims, (*args).num_dims, (*args).device_layout)?;
        let strides = elements((*args).byte_strides, (*args).num_byte_strides)?;
        let mut held = Vec::new();
        let content =
            read_host_bytes_for_layout((*args).data.cast::<u8>(), &shape, bytes, strides, order.as_deref(), &mut held)?;
        let buffer = client.client.buffer_with_layout(device, space, shape, order, content)?;
        drop(held);
        (*args).buffer = BufferHandle::give(buffer, client.place(device)?);
        // The content was copied, so the caller's is no longer needed.
        (*args).done_with_host_buffer = give_event(Event::over(Ok(())));
    }

    fn client_create_uninitialized_buffer(args: PJRT_Client_CreateUninitializedBuffer_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let (device, space) = resolve_buffer_target(client, (*args).device, (*args).memory, "a buffer")?;
        let (shape, _, order) = validate_device_shape(
            (*args).shape_element_type,
            (*args).shape_dims,
            (*args).shape_num_dims,
            (*args).shape_layout,
        )?;
        let buffer = client.client.uninitialized_with_layout(device, space, shape, order)?;
        (*args).buffer = BufferHandle::give(buffer, client.place(device)?);
    }

    fn client_create_error_buffer(args: PJRT_Client_CreateErrorBuffer_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let (device, space) = resolve_buffer_target(client, null_mut(), (*args).memory, "an error buffer")?;
        let payload = field(args, offset_of!(PJRT_Client_CreateErrorBuffer_Args, payload), |a| &a.payload)
            .unwrap_or(null());
        let num_payload = field(args, offset_of!(PJRT_Client_CreateErrorBuffer_Args, num_payload), |a| &a.num_payload)
            .unwrap_or(0);
        let device_layout = field(
            args,
            offset_of!(PJRT_Client_CreateErrorBuffer_Args, device_layout),
            |a| &a.device_layout,
        )
        .unwrap_or(null_mut());
        let layout = if !device_layout.is_null() { device_layout } else { (*args).shape_layout };
        let error = parse_error_with_payloads(
            (*args).error_code,
            (*args).error_message,
            (*args).error_message_size,
            payload,
            num_payload,
        )?;
        if (*args).shape_element_type == PJRT_Buffer_Type_TOKEN {
            if (*args).shape_num_dims != 0 || !layout.is_null() {
                return Err(Error::invalid("token error buffers do not carry dimensions or a layout"));
            }
            let buffer = client.client.error_buffer(device, space, Shape::token(), error);
            (*args).buffer = BufferHandle::give_token(buffer, client.place(device)?);
        } else {
            let (shape, _, order) = validate_device_shape(
                (*args).shape_element_type,
                (*args).shape_dims,
                (*args).shape_num_dims,
                layout,
            )?;
            let buffer = client.client.error_buffer_with_layout(device, space, shape, order, error)?;
            (*args).buffer = BufferHandle::give(buffer, client.place(device)?);
        }
    }

    fn client_create_alias_buffer(args: PJRT_Client_CreateAliasBuffer_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let (device, space) = resolve_buffer_target(client, null_mut(), (*args).memory, "an alias buffer")?;
        let (shape, _, order) = validate_device_shape(
            (*args).shape_element_type,
            (*args).shape_dims,
            (*args).shape_num_dims,
            (*args).shape_layout,
        )?;
        let (buffer, fulfill) = client.client.create_alias_buffer_with_layout(device, space, shape, order)?;
        (*args).alias_buffer = BufferHandle::give(buffer, client.place(device)?);
        (*args).fulfill_alias_buffer_cb = Box::into_raw(Box::new(fulfill)).cast();
    }

    fn client_fulfill_alias_buffer(args: PJRT_Client_FulfillAliasBuffer_Args) {
        // Upstream OpenXLA's C API client omits `args.client`, initializing only the callback,
        // status, and buffer/message fields (`pjrt_c_api_client.cc`). Do not read `args.client`;
        // `fulfill.fulfill_buffer` validates source client identity against the alias's backend.
        present((*args).fulfill_alias_buffer_cb)?;
        let fulfill = *Box::from_raw((*args).fulfill_alias_buffer_cb.cast::<AliasFulfill>());
        if (*args).status_code == PJRT_Error_Code_OK {
            let source: &BufferHandle = behind((*args).buffer)?;
            fulfill.fulfill_buffer(&source.buffer)?;
        } else {
            let err = Error::with_code(code((*args).status_code)?, text((*args).error_message, (*args).error_message_size)?);
            fulfill.fulfill_error(err);
        }
    }

    fn client_create_buffers_for_async_h2d(args: PJRT_Client_CreateBuffersForAsyncHostToDevice_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let (device, space) = resolve_buffer_target(client, null_mut(), (*args).memory, "an async transfer manager")?;
        let specs = elements((*args).shape_specs, (*args).num_shape_specs)?;
        let num_layouts = (*args).num_device_layouts;
        if num_layouts != 0 && num_layouts != specs.len() {
            return Err(Error::invalid(format!(
                "{num_layouts} device layouts do not match {} shape specs",
                specs.len()
            )));
        }
        let layouts = if num_layouts > 0 { elements((*args).device_layouts, num_layouts)? } else { &[] };
        let mut shapes = Vec::with_capacity(specs.len());
        for (nth, spec) in specs.iter().enumerate() {
            if spec.struct_size < PJRT_ShapeSpec::SIZE {
                return Err(Error::invalid("a PJRT_ShapeSpec is smaller than this PJRT version expects"));
            }
            let layout = layouts.get(nth).copied().unwrap_or(null_mut());
            let (shape, _, order) = validate_device_shape(spec.element_type, spec.dims, spec.num_dims, layout)?;
            shapes.push((shape, order));
        }
        let (dev_ptr, mems) = client.place(device)?;
        let manager = client.client.create_async_h2d_manager_with_layouts(device, space, shapes)?;
        let handle = AsyncH2DHandle { manager, device: dev_ptr, memory: mems[space as usize] };
        (*args).transfer_manager = Box::into_raw(Box::new(handle)).cast();
    }

    fn async_h2d_destroy(args: PJRT_AsyncHostToDeviceTransferManager_Destroy_Args) {
        if !(*args).transfer_manager.is_null() {
            drop_handle::<_, AsyncH2DHandle>((*args).transfer_manager);
        }
    }

    fn async_h2d_device(args: PJRT_AsyncHostToDeviceTransferManager_Device_Args) {
        (*args).device_out = behind::<_, AsyncH2DHandle>((*args).transfer_manager)?.device;
    }

    fn async_h2d_buffer_count(args: PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args) {
        (*args).buffer_count = behind::<_, AsyncH2DHandle>((*args).transfer_manager)?.manager.buffer_count();
    }

    fn async_h2d_buffer_size(args: PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args) {
        let handle: &AsyncH2DHandle = behind((*args).transfer_manager)?;
        (*args).buffer_size = handle.manager.buffer_size(buffer_index((*args).buffer_index)?)?;
    }

    fn async_h2d_retrieve_buffer(args: PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args) {
        let handle: &AsyncH2DHandle = behind((*args).transfer_manager)?;
        let buffer = handle.manager.retrieve_buffer(buffer_index((*args).buffer_index)?)?;
        (*args).buffer_out = BufferHandle::give_in_memory(buffer, handle.device, handle.memory);
    }

    fn async_h2d_transfer_data(args: PJRT_AsyncHostToDeviceTransferManager_TransferData_Args) {
        let handle: &AsyncH2DHandle = behind((*args).transfer_manager)?;
        let idx = buffer_index((*args).buffer_index)?;
        let total = handle.manager.buffer_size(idx)?;
        let (offset, size) = validate_transfer_span(total, (*args).offset, (*args).transfer_size)?;
        let bytes = elements((*args).data.cast::<u8>(), size)?;
        let done = handle.manager.transfer_data(idx, offset, bytes, (*args).is_last_transfer)?;
        (*args).done_with_h2d_transfer = give_event(done);
    }

    fn async_h2d_transfer_literal(args: PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args) {
        let handle: &AsyncH2DHandle = behind((*args).transfer_manager)?;
        let idx = buffer_index((*args).buffer_index)?;
        let (shape, bytes) = validate_shape_dims((*args).shape_element_type, (*args).shape_dims, (*args).shape_num_dims)?;
        let (slot_shape, dst_layout) = handle.manager.buffer_shape_and_layout(idx)?;
        if slot_shape != shape {
            return Err(Error::invalid(format!(
                "literal shape {shape:?} does not match expected buffer shape {slot_shape:?}"
            )));
        }
        let strides: Cow<'_, [i64]> = if (*args).shape_layout.is_null() {
            Cow::Borrowed(&[])
        } else {
            match layout_strides((*args).shape_layout, shape.element, &shape.dims)? {
                LayoutStrides::CanonicalRowMajor => Cow::Borrowed(&[]),
                LayoutStrides::Custom(s) => s,
            }
        };
        let mut held = Vec::new();
        let content = read_host_bytes_for_layout(
            (*args).data.cast::<u8>(),
            &shape,
            bytes,
            strides.as_ref(),
            dst_layout.as_deref(),
            &mut held,
        )?;
        let done = handle.manager.transfer_literal(idx, &shape, content)?;
        drop(held);
        (*args).done_with_h2d_transfer = give_event(done);
    }

    fn async_h2d_set_buffer_error(args: PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args) {
        let handle: &AsyncH2DHandle = behind((*args).transfer_manager)?;
        let idx = buffer_index((*args).buffer_index)?;
        let err = Error::with_code(code((*args).error_code)?, text((*args).error_message, (*args).error_message_size)?);
        handle.manager.set_buffer_error(idx, err)?;
    }

    fn async_h2d_add_metadata(args: PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args) {
        let handle: &AsyncH2DHandle = behind((*args).transfer_manager)?;
        let raw = sized_elements((*args).transfer_metadata, (*args).num_metadata, "transfer metadata")?;
        let mut parsed = Vec::with_capacity(raw.len());
        for entry in raw {
            let key = text(entry.name, entry.name_size)?;
            let val = match entry.type_ {
                PJRT_NamedValue_kString => {
                    MetadataValue::Bytes(elements(entry.value.string_value.cast::<u8>(), entry.value_size)?.to_vec())
                }
                PJRT_NamedValue_kInt64 => MetadataValue::Integer(entry.value.int64_value),
                PJRT_NamedValue_kInt64List => {
                    MetadataValue::Integers(elements(entry.value.int64_array_value, entry.value_size)?.to_vec())
                }
                PJRT_NamedValue_kFloat => MetadataValue::Float(entry.value.float_value),
                PJRT_NamedValue_kBool => MetadataValue::Bool(entry.value.bool_value),
                other => return Err(Error::invalid(format!("unknown transfer metadata value type {other}"))),
            };
            parsed.push((key, val));
        }
        handle.manager.add_metadata(parsed);
    }

    fn client_view(args: PJRT_Client_CreateViewOfDeviceBuffer_Args) {
        let client: &ClientHandle = behind((*args).client)?;
        let memory = field(args, offset_of!(PJRT_Client_CreateViewOfDeviceBuffer_Args, memory), |args| &args.memory)
            .unwrap_or(null_mut());
        let (device, space) = resolve_buffer_target(client, (*args).device, memory, "a view")?;
        let (shape, _, order) = validate_device_shape((*args).element_type, (*args).dims, (*args).num_dims, (*args).layout)?;
        present((*args).device_buffer_ptr)?;
        let at = (*args).device_buffer_ptr.expose_provenance();
        // The caller's callback, with what it gave, once nothing here holds its memory.
        let (callback, given) = ((*args).on_delete_callback, (*args).on_delete_callback_arg.expose_provenance());
        let release: crate::client::Release = Box::new(move || {
            if let Some(callback) = callback {
                // The caller asked to be called so, with the memory it gave and its own argument.
                callback(ptr::with_exposed_provenance_mut(at), ptr::with_exposed_provenance_mut(given));
            }
        });
        let address = at as u64;
        let stream = u64::try_from((*args).stream).ok().filter(|stream| *stream != 0);
        let buffer = client.client.view_with_layout((device, space), shape, order, address, (release, stream))?;
        (*args).buffer = BufferHandle::give(buffer, client.place(device)?);
    }

    fn topology_destroy(args: PJRT_TopologyDescription_Destroy_Args) {
        if !(*args).topology.is_null() {
            drop_handle::<_, TopologyHandle>((*args).topology);
        }
    }

    fn topology_name(args: PJRT_TopologyDescription_PlatformName_Args) {
        let topology: &TopologyHandle = behind((*args).topology)?;
        ((*args).platform_name, (*args).platform_name_size) =
            (topology.name.as_ptr().cast(), topology.name.len());
    }

    fn topology_version(args: PJRT_TopologyDescription_PlatformVersion_Args) {
        let topology: &TopologyHandle = behind((*args).topology)?;
        ((*args).platform_version, (*args).platform_version_size) =
            (topology.version.as_ptr().cast(), topology.version.len());
    }

    fn topology_devices(args: PJRT_TopologyDescription_GetDeviceDescriptions_Args) {
        let topology: &TopologyHandle = behind((*args).topology)?;
        ((*args).descriptions, (*args).num_descriptions) =
            (topology.descriptions.as_ptr(), topology.descriptions.len());
    }

    fn topology_serialize(args: PJRT_TopologyDescription_Serialize_Args) {
        unsafe extern "C" fn delete(serialized: *mut PJRT_SerializedTopology) {
            // SAFETY: the caller got it from here and calls this once.
            unsafe { drop_handle::<_, Vec<u8>>(serialized) };
        }
        let topology: &TopologyHandle = behind((*args).topology)?;
        let payload = crate::serial::write_topology(
            &topology.name,
            &topology.version,
            &topology.target,
        )?;
        let serialized = Box::new(crate::options::write_topology_proto(
            &topology.name,
            &topology.version,
            &payload,
        ));
        ((*args).serialized_bytes, (*args).serialized_bytes_size) =
            (serialized.as_ptr().cast(), serialized.len());
        (*args).serialized_topology = Box::into_raw(serialized).cast();
        (*args).serialized_topology_deleter = Some(delete);
    }

    fn topology_deserialize(args: PJRT_TopologyDescription_Deserialize_Args) {
        let bytes = elements((*args).serialized_topology.cast::<u8>(), (*args).serialized_topology_size)?;
        let env = crate::options::read_topology_proto(bytes)?;
        let (name, version, target) = crate::serial::read_topology(env.payload)?;
        if env.name.is_some_and(|n| n != name) || env.version.is_some_and(|v| v != version) {
            return Err(Error::invalid("topology proto header disagrees with Rime topology payload"));
        }
        let handle = TopologyHandle::standalone(name, version, target)?;
        (*args).topology = Box::into_raw(Box::new(handle)).cast();
    }

    fn topology_fingerprint(args: PJRT_TopologyDescription_Fingerprint_Args) {
        let topology: &TopologyHandle = behind((*args).topology)?;
        let bytes = crate::serial::write_topology(&topology.name, &topology.version, &topology.target)?;
        let mut hasher = DigestWriter::new(b"rime.pjrt.topology.v1");
        hasher.write_bytes(&bytes);
        let digest = hasher.finalize().0;
        (*args).fingerprint = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
    }

    fn topology_attributes(args: PJRT_TopologyDescription_Attributes_Args) {
        let topology: &TopologyHandle = behind((*args).topology)?;
        let attrs = topology.attributes();
        ((*args).attributes, (*args).num_attributes) = (attrs.as_ptr(), attrs.len());
    }

    fn topology_memory_space_kind_ids(args: PJRT_TopologyDescription_GetMemorySpaceKindIds_Args) {
        static KIND_IDS: [c_int; 2] = [Space::ALL[0] as c_int, Space::ALL[1] as c_int];
        let _: &TopologyHandle = behind((*args).topology)?;
        ((*args).memory_space_kind_ids, (*args).num_memory_space_kind_ids) = (KIND_IDS.as_ptr(), KIND_IDS.len());
    }

    fn topology_make_canonical_shape(args: PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args) {
        let _: &TopologyHandle = behind((*args).topology)?;
        let xla_memory_space = match (*args).memory_space_kind_id {
            id if id == Space::Device as c_int => 0i64,
            id if id == Space::PinnedHost as c_int => crate::options::XLA_HOST_MEMORY_SPACE,
            other => {
                return Err(Error::invalid(format!(
                    "MakeCanonicalShapeForMemorySpace: invalid memory space kind ID {other}"
                )));
            }
        };
        let bytes = if (*args).element_type == PJRT_Buffer_Type_TOKEN {
            if !(*args).layout.is_null() || (*args).num_dims != 0 {
                return Err(Error::invalid("token shapes do not carry dimensions or a layout"));
            }
            crate::options::write_shape_proto_with_layout(XLA_FFI_DataType_TOKEN, &[], None, None)
        } else {
            let (shape, _, order) = validate_device_shape(
                (*args).element_type,
                (*args).dims,
                (*args).num_dims,
                (*args).layout,
            )?;
            crate::options::write_shape_proto_with_layout(
                shape.element.xla_ffi_dtype(),
                &shape.dims,
                order.as_deref(),
                Some(xla_memory_space),
            )
        };
        if bytes.is_empty() {
            ((*args).serialized_shape, (*args).serialized_shape_size) =
                (EMPTY_CANONICAL_SHAPE.as_ptr().cast(), 0);
        } else {
            let len = bytes.len();
            let raw = Box::into_raw(bytes.into_boxed_slice());
            let ptr = raw.cast::<c_char>();
            let mut guard = CANONICAL_SHAPES.lock().unwrap_or_else(PoisonError::into_inner);
            guard.get_or_insert_with(HashMap::new).insert(ptr.addr(), OwnedBytes(raw));
            ((*args).serialized_shape, (*args).serialized_shape_size) = (ptr, len);
        }
        (*args).serialized_shape_deleter = Some(delete_canonical_shape);
    }

    fn offline_compile(args: PJRT_Compile_Args) {
        let topology: &TopologyHandle = behind((*args).topology)?;
        let program = whole((*args).program)?;
        let format = text((*program).format, (*program).format_size)?;
        if format != "mlir" {
            return Err(Error::unimplemented(format!("programs in the format {format}")));
        }
        let code = elements((*program).code.cast_const().cast::<u8>(), (*program).code_size)?;
        let options = elements((*args).compile_options.cast::<u8>(), (*args).compile_options_size)?;
        let executable = Executable::compile_offline(&topology.target, code, options)?;
        (*args).executable = Box::into_raw(Box::new(ExecutableHandle::new(Arc::new(executable)))).cast();
    }

    // --- devices and memories -------------------------------------------------------------------

    fn description_id(args: PJRT_DeviceDescription_Id_Args) {
        (*args).id = behind::<_, DeviceHandle>((*args).device_description)?.id as c_int;
    }

    fn description_process(args: PJRT_DeviceDescription_ProcessIndex_Args) {
        (*args).process_index = behind::<_, DeviceHandle>((*args).device_description)?.location.process;
    }

    fn description_attributes(args: PJRT_DeviceDescription_Attributes_Args) {
        let device: &DeviceHandle = behind((*args).device_description)?;
        ((*args).attributes, (*args).num_attributes) = (device.attributes.as_ptr(), device.attributes.len());
    }

    fn description_kind(args: PJRT_DeviceDescription_Kind_Args) {
        let device: &DeviceHandle = behind((*args).device_description)?;
        ((*args).device_kind, (*args).device_kind_size) = (device.kind.as_ptr().cast(), device.kind.len());
    }

    fn description_debug(args: PJRT_DeviceDescription_DebugString_Args) {
        let device: &DeviceHandle = behind((*args).device_description)?;
        ((*args).debug_string, (*args).debug_string_size) = (device.text.as_ptr().cast(), device.text.len());
    }

    fn description_text(args: PJRT_DeviceDescription_ToString_Args) {
        let device: &DeviceHandle = behind((*args).device_description)?;
        ((*args).to_string, (*args).to_string_size) = (device.text.as_ptr().cast(), device.text.len());
    }

    fn device_description(args: PJRT_Device_GetDescription_Args) {
        (*args).device_description = (*args).device.cast();
    }

    fn device_addressable(args: PJRT_Device_IsAddressable_Args) {
        let device: &DeviceHandle = behind((*args).device)?;
        (*args).is_addressable = device.location.process == device.client()?.backend().target().topology.process;
    }

    fn device_local_id(args: PJRT_Device_LocalHardwareId_Args) {
        let device: &DeviceHandle = behind((*args).device)?;
        let local = device.location.process == device.client()?.backend().target().topology.process;
        (*args).local_hardware_id = if local { device.location.ordinal } else { -1 };
    }

    /// What the backend says is held of the device's memory, where it can: every flag a caller of this header reads is
    /// set or said not to be.
    fn device_memory_stats(args: PJRT_Device_MemoryStats_Args) {
        let device: &DeviceHandle = behind((*args).device)?;
        let Some(Held { in_use, peak, limit, pool, reserved, peak_allocated }) =
            device.client()?.backend().memory(device.id)?
        else {
            return Err(Error::unimplemented("statistics of the memory of this device"));
        };
        // Each field by itself, as the caller sets only the header and the device: no reference to the whole. What is
        // free is the device's sum, not its largest block, so that is said not to be known.
        let bytes = |bytes: u64| i64::try_from(bytes).map_err(|_| Error::internal("a device of more bytes than an i64 counts"));
        let known = |bytes_of: Option<u64>| -> Result<(i64, bool), Error> {
            Ok((bytes_of.map(bytes).transpose()?.unwrap_or(0), bytes_of.is_some()))
        };
        (*args).bytes_in_use = bytes(in_use)?;
        ((*args).bytes_limit, (*args).bytes_limit_is_set) = known(limit)?;
        ((*args).peak_bytes_in_use, (*args).peak_bytes_in_use_is_set) = known(peak)?;
        ((*args).pool_bytes, (*args).pool_bytes_is_set) = known(pool.map(|(now, _)| now))?;
        ((*args).peak_pool_bytes, (*args).peak_pool_bytes_is_set) = known(pool.map(|(_, most)| most))?;
        ((*args).num_allocs_is_set, (*args).largest_alloc_size_is_set) = (false, false);
        ((*args).bytes_reserved, (*args).bytes_reserved_is_set) = known(reserved.map(|(now, _)| now))?;
        ((*args).peak_bytes_reserved, (*args).peak_bytes_reserved_is_set) = known(reserved.map(|(_, most)| most))?;
        ((*args).bytes_reservable_limit_is_set, (*args).largest_free_block_bytes_is_set) = (false, false);
        ((*args).peak_allocated_bytes, (*args).peak_allocated_bytes_is_set) = known(peak_allocated)?;
    }

    fn device_clear_memory_stats(args: PJRT_Device_ClearMemoryStats_Args) {
        let device: &DeviceHandle = behind((*args).device)?;
        device.client()?.backend().clear_memory_stats(device.id)?;
    }

    fn device_poison_execution(args: PJRT_Device_PoisonExecution_Args) {
        let device: &DeviceHandle = behind((*args).device)?;
        let payload = field(args, offset_of!(PJRT_Device_PoisonExecution_Args, payload), |a| &a.payload)
            .unwrap_or(null());
        let num_payload = field(args, offset_of!(PJRT_Device_PoisonExecution_Args, num_payload), |a| &a.num_payload)
            .unwrap_or(0);
        let error = parse_error_with_payloads(
            (*args).error_code,
            (*args).error_message,
            (*args).error_message_size,
            payload,
            num_payload,
        )?;
        (*args).poisoned = device.client()?.poison_execution(device.id, (*args).launch_id, error);
    }

    fn device_create_async_tracking_event(args: PJRT_Device_CreateAsyncTrackingEvent_Args) {
        let _: &DeviceHandle = behind((*args).device)?;
        let description = text((*args).description, (*args).description_size)?;
        let handle = AsyncTrackingEventHandle { _description: description };
        (*args).event = Box::into_raw(Box::new(handle)).cast();
    }

    fn async_tracking_event_destroy(args: PJRT_AsyncTrackingEvent_Destroy_Args) {
        if !(*args).event.is_null() {
            drop_handle::<_, AsyncTrackingEventHandle>((*args).event);
        }
    }

    fn device_memories(args: PJRT_Device_AddressableMemories_Args) {
        let device: &DeviceHandle = behind((*args).device)?;
        ((*args).memories, (*args).num_memories) = (device.memories.as_ptr(), device.memories.len());
    }

    fn device_default_memory(args: PJRT_Device_DefaultMemory_Args) {
        (*args).memory = behind::<_, DeviceHandle>((*args).device)?.memories[0];
    }

    /// What its description says: XLA's client of API 0.92 and later asks the device, not its description.
    fn device_attributes(args: PJRT_Device_GetAttributes_Args) {
        // The device holds them for as long as the client is.
        unsafe extern "C" fn nothing(_: *mut PJRT_Device_Attributes) {}
        let device: &DeviceHandle = behind((*args).device)?;
        ((*args).attributes, (*args).num_attributes) = (device.attributes.as_ptr(), device.attributes.len());
        (*args).device_attributes = null_mut();
        (*args).attributes_deleter = Some(nothing);
    }

    fn memory_id(args: PJRT_Memory_Id_Args) {
        (*args).id = behind::<_, MemoryHandle>((*args).memory)?.id as c_int;
    }

    fn memory_kind(args: PJRT_Memory_Kind_Args) {
        let kind = behind::<_, MemoryHandle>((*args).memory)?.space.name();
        ((*args).kind, (*args).kind_size) = (kind.as_ptr().cast(), kind.len());
    }

    fn memory_kind_id(args: PJRT_Memory_Kind_Id_Args) {
        (*args).kind_id = behind::<_, MemoryHandle>((*args).memory)?.base.memory_kind_id;
    }

    fn memory_debug(args: PJRT_Memory_DebugString_Args) {
        let memory: &MemoryHandle = behind((*args).memory)?;
        ((*args).debug_string, (*args).debug_string_size) = (memory.text.as_ptr().cast(), memory.text.len());
    }

    fn memory_text(args: PJRT_Memory_ToString_Args) {
        let memory: &MemoryHandle = behind((*args).memory)?;
        ((*args).to_string, (*args).to_string_size) = (memory.text.as_ptr().cast(), memory.text.len());
    }

    fn memory_devices(args: PJRT_Memory_AddressableByDevices_Args) {
        let memory: &MemoryHandle = behind((*args).memory)?;
        ((*args).devices, (*args).num_devices) = (memory.devices.as_ptr(), memory.devices.len());
    }

    // --- events ---------------------------------------------------------------------------------

    fn event_create(args: PJRT_Event_Create_Args) {
        (*args).event = give_event(Event::default());
    }

    fn event_set(args: PJRT_Event_Set_Args) {
        // Those it calls may destroy the caller's handle, so that is not used from here on.
        let event = behind::<_, Event>((*args).event)?.clone();
        let outcome = if (*args).error_code == PJRT_Error_Code_OK {
            Ok(())
        } else {
            let message = text((*args).error_message, (*args).error_message_size)?;
            Err(Error::with_code(code((*args).error_code)?, message))
        };
        if !event.set(outcome) {
            return Err(Error::precondition("the event was over already"));
        }
    }

    fn event_destroy(args: PJRT_Event_Destroy_Args) {
        drop_handle::<_, Event>((*args).event);
    }

    fn event_ready(args: PJRT_Event_IsReady_Args) {
        (*args).is_ready = behind::<_, Event>((*args).event)?.outcome().is_some();
    }

    fn event_error(args: PJRT_Event_Error_Args) {
        let outcome = behind::<_, Event>((*args).event)?.outcome();
        return outcome.unwrap_or_else(|| Err(Error::precondition("the event is not over")));
    }

    fn event_await(args: PJRT_Event_Await_Args) {
        let event = behind::<_, Event>((*args).event)?.clone();
        return event.wait();
    }

    fn event_on_ready(args: PJRT_Event_OnReady_Args) {
        // As in `event_set`.
        let event = behind::<_, Event>((*args).event)?.clone();
        let callback = (*args).callback.ok_or_else(|| Error::invalid("there is nothing to call back"))?;
        let user = Attached((*args).user_arg, None);
        event.on_over(move |outcome| {
            let Attached(user, _) = { user };
            callback(outcome.err().map_or(null_mut(), give_error), user);
        });
    }

    // --- executables ----------------------------------------------------------------------------

    fn loaded_destroy(args: PJRT_LoadedExecutable_Destroy_Args) {
        drop_handle::<_, LoadedHandle>((*args).executable);
    }

    fn loaded_executable(args: PJRT_LoadedExecutable_GetExecutable_Args) {
        let loaded: &LoadedHandle = behind((*args).loaded_executable)?;
        (*args).executable = Box::into_raw(Box::new(ExecutableHandle::new(Arc::clone(&loaded.executable)))).cast();
    }

    fn loaded_devices(args: PJRT_LoadedExecutable_AddressableDevices_Args) {
        let loaded: &LoadedHandle = behind((*args).executable)?;
        ((*args).addressable_devices, (*args).num_addressable_devices) = (loaded.devices.as_ptr(), loaded.devices.len());
    }

    fn loaded_logical_ids(args: PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args) {
        let numbers = &behind::<_, LoadedHandle>((*args).executable)?.numbers;
        (*args).addressable_device_logical_ids = numbers.as_ptr().cast_mut();
        (*args).num_addressable_device_logical_ids = numbers.len();
    }

    fn loaded_assignment(args: PJRT_LoadedExecutable_GetDeviceAssignment_Args) {
        unsafe extern "C" fn delete(assignment: *mut PJRT_DeviceAssignmentSerialized) {
            // SAFETY: the caller got it from here and calls this once.
            unsafe { drop_handle::<_, Vec<u8>>(assignment) };
        }
        let loaded: &LoadedHandle = behind((*args).executable)?;
        let compiled = loaded.executable.compiled();
        let assignment = Box::new(assignment(
            compiled.program.replicas,
            compiled.program.partitions,
            loaded.executable.devices(),
        ));
        ((*args).serialized_bytes, (*args).serialized_bytes_size) = (assignment.as_ptr().cast(), assignment.len());
        (*args).serialized_device_assignment = Box::into_raw(assignment).cast();
        (*args).serialized_device_assignment_deleter = Some(delete);
    }

    fn executable_serialize(args: PJRT_Executable_Serialize_Args) {
        unsafe extern "C" fn delete(serialized: *mut PJRT_SerializedExecutable) {
            // SAFETY: the caller got it from here and calls this once.
            unsafe { drop_handle::<_, Vec<u8>>(serialized) };
        }
        let executable: &ExecutableHandle = behind((*args).executable)?;
        let serialized = Box::new(executable.executable.serialize()?);
        ((*args).serialized_bytes, (*args).serialized_bytes_size) = (serialized.as_ptr().cast(), serialized.len());
        (*args).serialized_executable = Box::into_raw(serialized).cast();
        (*args).serialized_executable_deleter = Some(delete);
    }

    fn executable_get_compile_options(args: PJRT_Executable_GetCompileOptions_Args) {
        unsafe extern "C" fn delete(serialized: *mut PJRT_SerializedCompileOptions) {
            // SAFETY: the caller got it from here and calls this once.
            unsafe { drop_handle::<_, Vec<u8>>(serialized) };
        }
        let executable: &ExecutableHandle = behind((*args).executable)?;
        let serialized = Box::new(executable.executable.options().to_vec());
        ((*args).serialized_bytes, (*args).serialized_bytes_size) = (serialized.as_ptr().cast(), serialized.len());
        (*args).serialized_compile_options = Box::into_raw(serialized).cast();
        (*args).serialized_compile_options_deleter = Some(delete);
    }

    fn loaded_delete(args: PJRT_LoadedExecutable_Delete_Args) {
        behind::<_, LoadedHandle>((*args).executable)?.executable.delete();
    }

    fn loaded_is_deleted(args: PJRT_LoadedExecutable_IsDeleted_Args) {
        (*args).is_deleted = behind::<_, LoadedHandle>((*args).executable)?.executable.is_deleted();
    }

    fn loaded_fingerprint(args: PJRT_LoadedExecutable_Fingerprint_Args) {
        let fingerprint = &behind::<_, LoadedHandle>((*args).executable)?.executable.compiled().fingerprint;
        ((*args).executable_fingerprint, (*args).executable_fingerprint_size) =
            (fingerprint.as_ptr().cast(), fingerprint.len());
    }

    fn loaded_execute(args: PJRT_LoadedExecutable_Execute_Args) {
        let loaded: &LoadedHandle = behind((*args).executable)?;
        let options = (*args).options.cast_const();
        present(options)?;
        // What an older caller does not know of, it does not ask for.
        macro_rules! option {
            ($name:ident) => {
                field(options, offset_of!(PJRT_ExecuteOptions, $name), |options| &options.$name)
            };
        }
        let invocation = loaded.executable.begin(option!(launch_id).unwrap_or_default());
        let count = loaded.devices.len();
        let (sends, recvs) = (option!(num_send_ops).unwrap_or(0), option!(num_recv_ops).unwrap_or(0));
        let mut transfers: Vec<Arc<dyn Transfers>> = Vec::new();
        if sends > 0 || recvs > 0 {
            let own_sends = per_device(option!(send_callbacks), (count, sends))?;
            let own_recvs = per_device(option!(recv_callbacks), (count, recvs))?;
            for (sends, recvs) in own_sends.into_iter().zip(own_recvs) {
                let sends = sends.iter().map(|info| (info.channel_id, info.user_arg, info.send_callback)).collect();
                let recvs = recvs.iter().map(|info| (info.channel_id, info.user_arg, info.recv_callback)).collect();
                transfers.push(Arc::new(Callbacks { sends, recvs }));
            }
        }
        if (*args).num_devices != count {
            return Err(Error::invalid(format!("a program for {count} devices is run on {}", (*args).num_devices)));
        }
        // It names one device where the program could run on any.
        if !(*args).execute_device.is_null() && loaded.devices != [(*args).execute_device] {
            return Err(Error::invalid("a program is run on another device than it was compiled for"));
        }
        let mut buffers: Vec<&Buffer> = Vec::with_capacity(count * (*args).num_args);
        for list in elements((*args).argument_lists, count)? {
            for arg in elements(*list, (*args).num_args)? {
                buffers.push(&behind::<_, BufferHandle>(*arg)?.buffer);
            }
        }
        let keep = option!(non_donatable_input_indices).zip(option!(num_non_donatable_input_indices));
        let keep = keep.map_or(Ok(&[][..]), |(first, count)| elements(first, count))?;
        let base_ctx = match option!(context).filter(|ptr| !ptr.is_null()) {
            Some(ptr) => Some(Arc::clone(&behind::<_, ExecuteContextHandle>(ptr)?.ctx)),
            None => None,
        };
        let custom_opts = match option!(custom_options).zip(option!(num_custom_options)) {
            Some((ptr, n)) if n > 0 => Some(
                self::options(ptr, n)?
                    .into_iter()
                    .map(|(k, v)| (k, named_value_to_ffi_attr(v)))
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        };
        let exec_ctx = match (base_ctx, custom_opts) {
            (Some(ctx), Some(opts)) => Some(ctx.with_custom_options(opts)?),
            (Some(ctx), None) => Some(ctx),
            (None, Some(opts)) => Some(ffi::ExecutionContext::from_custom_options(opts)?),
            (None, None) => None,
        };
        // Before the program takes any argument over.
        let lists = elements((*args).output_lists, count)?;
        if !loaded.executable.outputs().is_empty() {
            lists.iter().try_for_each(|list| present(*list))?;
        }
        let places = loaded.devices.iter().copied().zip(loaded.memories.iter().copied());
        let outputs = loaded.executable.execute_with(invocation, &buffers, keep, &transfers, exec_ctx)?;
        for (nth, ((results, done), place)) in outputs.into_iter().zip(places).enumerate() {
            for (result, buffer) in results.into_iter().enumerate() {
                lists[nth].add(result).write(BufferHandle::give(buffer, place));
            }
            if !(*args).device_complete_events.is_null() {
                (*args).device_complete_events.add(nth).write(give_event(done));
            }
        }
    }

    // --- streams to a device ---------------------------------------------------------------------

    fn stream_destroy(args: PJRT_CopyToDeviceStream_Destroy_Args) {
        let stream = (*args).stream.cast::<Arc<Received>>();
        if !stream.is_null() {
            let stream = Box::from_raw(stream);
            stream.let_go();
        }
    }

    fn stream_add_chunk(args: PJRT_CopyToDeviceStream_AddChunk_Args) {
        let stream: &Arc<Received> = behind((*args).stream)?;
        present((*args).chunk)?;
        let PJRT_Chunk { data, size, deleter, deleter_arg } = (*args).chunk.read();
        let added = pjrt_abi::read_raw_byte_slice(
            data.cast::<u8>(),
            size,
            isize::MAX as usize,
            core::marker::PhantomData,
        )
        .map_err(Error::invalid)
        .and_then(|bytes| stream.add(bytes));
        // The chunk is the stream's now, whatever comes of it.
        if let Some(deleter) = deleter {
            deleter(data, deleter_arg);
        }
        added?;
        (*args).transfer_complete = give_event(Event::over(Ok(())));
    }

    fn stream_total_bytes(args: PJRT_CopyToDeviceStream_TotalBytes_Args) {
        (*args).total_bytes = behind::<_, Arc<Received>>((*args).stream)?.total as i64;
    }

    fn stream_granule_size(args: PJRT_CopyToDeviceStream_GranuleSize_Args) {
        // A chunk may be of any number of bytes.
        behind::<_, Arc<Received>>((*args).stream)?;
        (*args).granule_size_in_bytes = 1;
    }

    fn stream_current_bytes(args: PJRT_CopyToDeviceStream_CurrentBytes_Args) {
        (*args).current_bytes = behind::<_, Arc<Received>>((*args).stream)?.current() as i64;
    }

    fn executable_destroy(args: PJRT_Executable_Destroy_Args) {
        drop_handle::<_, ExecutableHandle>((*args).executable);
    }

    fn executable_name(args: PJRT_Executable_Name_Args) {
        let name = &behind::<_, ExecutableHandle>((*args).executable)?.executable.compiled().program.name;
        ((*args).executable_name, (*args).executable_name_size) = (name.as_ptr().cast(), name.len());
    }

    fn executable_replicas(args: PJRT_Executable_NumReplicas_Args) {
        let compiled = behind::<_, ExecutableHandle>((*args).executable)?.executable.compiled();
        (*args).num_replicas = compiled.program.replicas as usize;
    }

    fn executable_partitions(args: PJRT_Executable_NumPartitions_Args) {
        let compiled = behind::<_, ExecutableHandle>((*args).executable)?.executable.compiled();
        (*args).num_partitions = compiled.program.partitions as usize;
    }

    fn executable_outputs(args: PJRT_Executable_NumOutputs_Args) {
        (*args).num_outputs = behind::<_, ExecutableHandle>((*args).executable)?.types.len();
    }

    fn executable_code_size(args: PJRT_Executable_SizeOfGeneratedCodeInBytes_Args) {
        (*args).size_in_bytes = behind::<_, ExecutableHandle>((*args).executable)?.code_bytes as i64;
    }

    fn executable_cost(args: PJRT_Executable_GetCostAnalysis_Args) {
        let executable: &ExecutableHandle = behind((*args).executable)?;
        let properties = executable.cost_analysis();
        ((*args).num_properties, (*args).properties) = (properties.len(), properties.as_ptr());
    }

    fn executable_output_types(args: PJRT_Executable_OutputElementTypes_Args) {
        let executable: &ExecutableHandle = behind((*args).executable)?;
        ((*args).output_types, (*args).num_output_types) = (executable.types.as_ptr().cast_mut(), executable.types.len());
    }

    fn executable_output_dims(args: PJRT_Executable_OutputDimensions_Args) {
        let executable: &ExecutableHandle = behind((*args).executable)?;
        (*args).num_outputs = executable.ranks.len();
        ((*args).dims, (*args).dim_sizes) = (executable.dims.as_ptr(), executable.ranks.as_ptr());
    }

    fn executable_output_memories(args: PJRT_Executable_OutputMemoryKinds_Args) {
        let executable: &ExecutableHandle = behind((*args).executable)?;
        (*args).num_outputs = executable.kinds[1].len();
        ((*args).memory_kinds, (*args).memory_kind_sizes) = (executable.kinds[1].as_ptr(), executable.kind_sizes[1].as_ptr());
    }

    fn executable_parameter_memories(args: PJRT_Executable_ParameterMemoryKinds_Args) {
        let executable: &ExecutableHandle = behind((*args).executable)?;
        (*args).num_parameters = executable.kinds[0].len();
        ((*args).memory_kinds, (*args).memory_kind_sizes) = (executable.kinds[0].as_ptr(), executable.kind_sizes[0].as_ptr());
    }

    fn executable_fingerprint(args: PJRT_Executable_Fingerprint_Args) {
        let fingerprint = &behind::<_, ExecutableHandle>((*args).executable)?.executable.compiled().fingerprint;
        ((*args).executable_fingerprint, (*args).executable_fingerprint_size) =
            (fingerprint.as_ptr().cast(), fingerprint.len());
    }

    fn executable_memory(args: PJRT_Executable_GetCompiledMemoryStats_Args) {
        let executable: &ExecutableHandle = behind((*args).executable)?;
        let compiled = executable.executable.compiled();
        // Of the device's memory, and of the host's pinned memory.
        let size = |tensors: &[usize]| -> [i64; 2] {
            let bytes = |on_host: bool| {
                let hosted = |tensor: &&usize| compiled.tensors[**tensor].space == Space::PinnedHost;
                let there = tensors.iter().filter(|tensor| hosted(tensor) == on_host);
                there.map(|tensor| compiled.tensors[*tensor].shape.bytes() as i64).sum()
            };
            [bytes(false), bytes(true)]
        };
        let shared = compiled.inputs.iter().zip(&compiled.aliases).filter(|(_, alias)| alias.is_some());
        let shared: Vec<usize> = shared.map(|(input, _)| *input).collect();
        let (inputs, outputs, alias) = (size(&compiled.inputs), size(&compiled.outputs), size(&shared));
        let workspace = compiled.workspace as i64;
        let all = inputs[0] + outputs[0] - alias[0] + workspace;
        (*args).generated_code_size_in_bytes = executable.code_bytes as i64;
        ((*args).argument_size_in_bytes, (*args).output_size_in_bytes) = (inputs[0], outputs[0]);
        ((*args).alias_size_in_bytes, (*args).temp_size_in_bytes) = (alias[0], workspace);
        ((*args).host_generated_code_size_in_bytes, (*args).host_argument_size_in_bytes) = (0, inputs[1]);
        ((*args).host_output_size_in_bytes, (*args).host_alias_size_in_bytes) = (outputs[1], alias[1]);
        // What the program offloads to the host, which the executable holds there.
        let given: BTreeSet<usize> = compiled.inputs.iter().chain(&compiled.outputs).copied().collect();
        let held = (0..compiled.tensors.len()).filter(|tensor| !given.contains(tensor));
        (*args).host_temp_size_in_bytes = size(&held.collect::<Vec<usize>>())[1];
        ((*args).peak_memory_in_bytes, (*args).total_size_in_bytes, (*args).total_allocation_bytes) = (all, all, all);
        ((*args).indefinite_allocations, (*args).peak_unpadded_heap_bytes) = (inputs[0] + outputs[0] - alias[0], workspace);
    }

    /// The program as it was given. Its size is asked for first, with no place to put it.
    fn executable_program(args: PJRT_Executable_OptimizedProgram_Args) {
        const FORMAT: &str = "mlir";
        let code = behind::<_, ExecutableHandle>((*args).executable)?.executable.code();
        let program = whole((*args).program)?.cast_mut();
        ((*program).format, (*program).format_size) = (FORMAT.as_ptr().cast(), FORMAT.len());
        if (*program).code.is_null() {
            (*program).code_size = code.len();
        } else if (*program).code_size < code.len() {
            let size = (*program).code_size;
            return Err(Error::invalid(format!("{size} bytes do not hold a program of {}", code.len())));
        } else {
            ptr::copy_nonoverlapping(code.as_ptr(), (*program).code.cast(), code.len());
        }
    }

    fn context_create(args: PJRT_ExecuteContext_Create_Args) {
        let handle = ExecuteContextHandle { ctx: Arc::new(ffi::ExecutionContext::new()) };
        (*args).context = Box::into_raw(Box::new(handle)).cast();
    }

    fn context_destroy(args: PJRT_ExecuteContext_Destroy_Args) {
        drop_handle::<_, ExecuteContextHandle>((*args).context);
    }

    // --- buffers --------------------------------------------------------------------------------

    fn buffer_destroy(args: PJRT_Buffer_Destroy_Args) {
        drop_handle::<_, BufferHandle>((*args).buffer);
    }

    fn buffer_type(args: PJRT_Buffer_ElementType_Args) {
        (*args).type_ = behind::<_, BufferHandle>((*args).buffer)?.element_type;
    }

    fn buffer_dims(args: PJRT_Buffer_Dimensions_Args) {
        let buffer: &BufferHandle = behind((*args).buffer)?;
        ((*args).dims, (*args).num_dims) = (buffer.dims.as_ptr(), buffer.dims.len());
    }

    fn buffer_unpadded_dims(args: PJRT_Buffer_UnpaddedDimensions_Args) {
        let buffer: &BufferHandle = behind((*args).buffer)?;
        let unpadded = match buffer.unpadded_dims.get() {
            Some(dims) => dims,
            None => {
                let resolved: Vec<i64> = buffer.buffer.unpadded_dims_result()?.iter().map(|s| *s as i64).collect();
                let _ = buffer.unpadded_dims.set(resolved);
                buffer.unpadded_dims.get().expect("just set")
            }
        };
        ((*args).unpadded_dims, (*args).num_dims) = (unpadded.as_ptr(), unpadded.len());
    }

    fn buffer_dynamic_dims(args: PJRT_Buffer_DynamicDimensionIndices_Args) {
        let buffer: &BufferHandle = behind((*args).buffer)?;
        if buffer.dynamic_dim_indices.is_empty() {
            ((*args).dynamic_dim_indices, (*args).num_dynamic_dims) = (null(), 0);
        } else {
            ((*args).dynamic_dim_indices, (*args).num_dynamic_dims) =
                (buffer.dynamic_dim_indices.as_ptr(), buffer.dynamic_dim_indices.len());
        }
    }

    fn buffer_layout(args: PJRT_Buffer_GetMemoryLayout_Args) {
        let buffer: &BufferHandle = behind((*args).buffer)?;
        let tiled = PJRT_Buffer_MemoryLayout_Tiled {
            struct_size: size_of::<PJRT_Buffer_MemoryLayout_Tiled>(),
            extension_start: null_mut(),
            minor_to_major: buffer.minor_to_major.as_ptr(),
            minor_to_major_size: buffer.minor_to_major.len(),
            tile_dims: null(),
            tile_dim_sizes: null(),
            num_tiles: 0,
        };
        (*args).layout = PJRT_Buffer_MemoryLayout {
            struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
            extension_start: null_mut(),
            value: PJRT_Buffer_MemoryLayout_Value { tiled },
            type_: PJRT_Buffer_MemoryLayout_Type_Tiled,
        };
    }

    fn buffer_size(args: PJRT_Buffer_OnDeviceSizeInBytes_Args) {
        (*args).on_device_size_in_bytes = behind::<_, BufferHandle>((*args).buffer)?.buffer.shape().bytes();
    }

    fn buffer_device(args: PJRT_Buffer_Device_Args) {
        (*args).device = behind::<_, BufferHandle>((*args).buffer)?.device;
    }

    fn buffer_memory(args: PJRT_Buffer_Memory_Args) {
        (*args).memory = behind::<_, BufferHandle>((*args).buffer)?.memory;
    }

    fn buffer_delete(args: PJRT_Buffer_Delete_Args) {
        behind::<_, BufferHandle>((*args).buffer)?.buffer.delete();
    }

    fn buffer_is_deleted(args: PJRT_Buffer_IsDeleted_Args) {
        (*args).is_deleted = behind::<_, BufferHandle>((*args).buffer)?.buffer.is_deleted();
    }

    fn buffer_copy_to_device(args: PJRT_Buffer_CopyToDevice_Args) {
        let device: &DeviceHandle = behind((*args).dst_device)?;
        let place = ((*args).dst_device, device.memories);
        (*args).dst_buffer = copy(behind((*args).buffer)?, (device.client()?, device.id, Space::Device), place)?;
    }

    fn buffer_copy_to_memory(args: PJRT_Buffer_CopyToMemory_Args) {
        let memory: &MemoryHandle = behind((*args).dst_memory)?;
        let place = (memory.devices[0], behind::<_, DeviceHandle>(memory.devices[0])?.memories);
        (*args).dst_buffer = copy(behind((*args).buffer)?, (&memory.client, memory.device, memory.space), place)?;
    }

    fn buffer_to_host(args: PJRT_Buffer_ToHostBuffer_Args) {
        let buffer = &behind::<_, BufferHandle>((*args).src)?.buffer;
        let Shape { element, dims } = buffer.shape();
        let dev_layout = buffer.minor_to_major();
        // Per `PJRT_Buffer_ToHostBuffer_Args`, a null `host_layout` uses the source buffer's layout.
        let (size, phys_dims, strides) = if (*args).host_layout.is_null() {
            (buffer.shape().bytes(), Cow::Borrowed(dims.as_slice()), None)
        } else if dev_layout.is_none() {
            let (size, strides) = match layout_strides((*args).host_layout, *element, dims)? {
                LayoutStrides::CanonicalRowMajor => (buffer.shape().bytes(), None),
                LayoutStrides::Custom(strides) => {
                    let size = extent(*element, dims, &strides)?;
                    let strided_opt = (!is_row_major_contiguous(*element, dims, &strides)).then_some(strides);
                    (size, strided_opt)
                }
            };
            (size, Cow::Borrowed(dims.as_slice()), strides)
        } else {
            let m2m = dev_layout.expect("checked Some");
            let (size, logical_host_strides) = match layout_strides((*args).host_layout, *element, dims)? {
                LayoutStrides::CanonicalRowMajor => {
                    let canon: Vec<i64> = (0..dims.len() as i64).rev().collect();
                    (buffer.shape().bytes(), Cow::Owned(dense(*element, dims, &canon)))
                }
                LayoutStrides::Custom(strides) => {
                    let size = extent(*element, dims, &strides)?;
                    (size, strides)
                }
            };
            let p = crate::options::major_to_minor(m2m);
            let phys = crate::options::permute_dims(dims, m2m);
            let permuted: Vec<i64> = p.iter().map(|&d| logical_host_strides[d]).collect();
            let strided_opt =
                (!is_row_major_contiguous(*element, &phys, &permuted)).then_some(Cow::Owned(permuted));
            (size, Cow::Owned(phys), strided_opt)
        };
        if (*args).dst.is_null() {
            ((*args).dst_size, (*args).event) = (size, null_mut());
            return Ok(());
        }
        if (*args).dst_size < size {
            return Err(Error::invalid(format!("{} bytes do not hold a buffer of {size}", (*args).dst_size)));
        }
        let into = Destination((*args).dst.cast::<u8>());
        let copied = match strides {
            None => buffer.read_then(0, size, Box::new(move |bytes: &[u8]| {
                // `dst_size >= size` and row-major contiguous layout fills `dst[0..size]` directly.
                ptr::copy_nonoverlapping(bytes.as_ptr(), into.at(0), bytes.len());
            }))?,
            Some(strides) => {
                let mut runs = Vec::new();
                strided((*element, &phys_dims), &strides, |at, there, count| runs.push((at, there, count)))?;
                buffer.read_then(0, buffer.shape().bytes(), Box::new(move |bytes: &[u8]| {
                    for (at, there, count) in runs {
                        // `extent` checked that all of it is inside the caller's memory, which it keeps until the event is over.
                        ptr::copy_nonoverlapping(bytes[at..at + count].as_ptr(), into.at(there), count);
                    }
                }))?
            }
        };
        (*args).event = give_event(copied);
    }

    fn buffer_copy_raw(args: PJRT_Buffer_CopyRawToHost_Args) {
        let buffer = &behind::<_, BufferHandle>((*args).buffer)?.buffer;
        let (offset, size) = validate_transfer_span(buffer.shape().bytes(), (*args).offset, (*args).transfer_size)?;
        if size > 0 {
            present((*args).dst)?;
        }
        let into = Destination((*args).dst.cast::<u8>());
        let copied = buffer.read_then(offset, size, Box::new(move |bytes: &[u8]| {
            // The caller's memory holds `size` bytes, which it keeps until the event is over.
            if !bytes.is_empty() {
                ptr::copy_nonoverlapping(bytes.as_ptr(), into.at(0), bytes.len());
            }
        }))?;
        (*args).event = give_event(copied);
    }

    fn buffer_copy_raw_future(args: PJRT_Buffer_CopyRawToHostFuture_Args) {
        let buffer = &behind::<_, BufferHandle>((*args).buffer)?.buffer;
        let (offset, size) = validate_transfer_span(buffer.shape().bytes(), (*args).offset, (*args).transfer_size)?;
        let (event, future) = buffer.copy_raw_future(offset, size)?;
        (*args).event = give_event(event);
        (*args).callback_data = Box::into_raw(Box::new(future)).cast();
        (*args).future_ready_callback = Some(copy_raw_future_callback);
    }

    fn buffer_donate_with_control_dependency(args: PJRT_Buffer_DonateWithControlDependency_Args) {
        let src: &BufferHandle = behind((*args).buffer)?;
        let (out, dep) = src.buffer.donate_with_control_dependency()?;
        (*args).out_buffer = BufferHandle::give_like(out, src, src.device, src.memory);
        (*args).callback_data = Box::into_raw(Box::new(dep)).cast();
        (*args).dependency_ready_callback = Some(control_dependency_callback);
    }

    fn buffer_on_host(args: PJRT_Buffer_IsOnCpu_Args) {
        // Its buffers are in a device's memory, which the host does not read in place.
        (*args).is_on_cpu = false;
    }

    fn get_stream(args: PJRT_Get_Stream_For_External_Ready_Events_Args) {
        let device: &DeviceHandle = behind((*args).device)?;
        (*args).stream = device.client()?.backend().external_stream(device.id)?;
    }

    fn wait_stream(args: PJRT_Wait_Until_Buffer_Ready_On_Stream_Args) {
        let handle: &BufferHandle = behind((*args).buffer)?;
        handle.buffer.ready().wait_on(crate::client::ExternalStream(&(*args).stream))?;
    }

    fn buffer_ready(args: PJRT_Buffer_ReadyEvent_Args) {
        (*args).event = give_event(behind::<_, BufferHandle>((*args).buffer)?.buffer.ready());
    }

    fn buffer_address(args: PJRT_Buffer_UnsafePointer_Args) {
        let address = behind::<_, BufferHandle>((*args).buffer)?.buffer.address()?;
        (*args).buffer_pointer = usize::try_from(address).map_err(|_| Error::internal("an address past the host's"))?;
    }

    fn buffer_memory_address(args: PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args) {
        let address = behind::<_, BufferHandle>((*args).buffer)?.buffer.address()?;
        let address = usize::try_from(address).map_err(|_| Error::internal("an address past the host's"))?;
        (*args).device_memory_ptr = ptr::with_exposed_provenance_mut(address);
    }

    fn buffer_hold(args: PJRT_Buffer_IncreaseExternalReferenceCount_Args) {
        behind::<_, BufferHandle>((*args).buffer)?.buffer.hold()?;
    }

    fn buffer_let_go(args: PJRT_Buffer_DecreaseExternalReferenceCount_Args) {
        behind::<_, BufferHandle>((*args).buffer)?.buffer.let_go()?;
    }

    fn buffer_bitcast(args: PJRT_Buffer_Bitcast_Args) {
        let src: &BufferHandle = behind((*args).buffer)?;
        let (shape, _, order) =
            validate_device_shape((*args).element_type, (*args).dims, (*args).num_dims, (*args).device_layout)?;
        let out = src.buffer.bitcast_with_layout(shape, order)?;
        (*args).out_buffer = BufferHandle::give_in_memory(out, src.device, src.memory);
    }

    // --- FFI & GPU custom call extensions -------------------------------------------------------

    fn ffi_type_register(args: PJRT_FFI_Type_Register_Args) {
        let name = text((*args).type_name, (*args).type_name_size)?;
        let deleter = if (*args).type_info.is_null() { None } else { (*(*args).type_info).deleter };
        (*args).type_id = ffi::register_type(&name, (*args).type_id, deleter)?;
    }

    fn ffi_user_data_add(args: PJRT_FFI_UserData_Add_Args) {
        let ctx: &ExecuteContextHandle = behind((*args).context)?;
        ctx.ctx.insert_user_data((*args).user_data.type_id, (*args).user_data.data)?;
    }

    fn ffi_register_handler(args: PJRT_FFI_Register_Handler_Args) {
        let name = text((*args).target_name, (*args).target_name_size)?;
        let platform = ffi::FfiPlatform::parse(&text((*args).platform_name, (*args).platform_name_size)?)?;
        let execute = as_ffi_handler((*args).handler)
            .ok_or_else(|| Error::invalid("FFI handler cannot be null"))?;
        let bundle = XLA_FFI_Handler_Bundle {
            instantiate: None,
            prepare: None,
            initialize: None,
            execute: Some(execute),
            record: None,
        };
        ffi::register_typed_handler(platform, &name, bundle, (*args).traits as u32)?;
    }

    fn gpu_register_custom_call(args: PJRT_Gpu_Register_Custom_Call_Args) {
        let name = text((*args).function_name, (*args).function_name_size)?;
        let traits = field(args, offset_of!(PJRT_Gpu_Register_Custom_Call_Args, traits), |a| &a.traits).unwrap_or(0);
        let record_ptr = field(
            args,
            offset_of!(PJRT_Gpu_Register_Custom_Call_Args, handler_record),
            |a| &a.handler_record,
        )
        .unwrap_or(null_mut());
        match (*args).api_version {
            0 => ffi::register_legacy_handler(ffi::FfiPlatform::Gpu, &name, (*args).handler_execute)?,
            1 => {
                let bundle = XLA_FFI_Handler_Bundle {
                    instantiate: as_ffi_handler((*args).handler_instantiate),
                    prepare: as_ffi_handler((*args).handler_prepare),
                    initialize: as_ffi_handler((*args).handler_initialize),
                    execute: as_ffi_handler((*args).handler_execute),
                    record: as_ffi_handler(record_ptr),
                };
                ffi::register_typed_handler(ffi::FfiPlatform::Gpu, &name, bundle, traits)?;
            }
            other => {
                return Err(Error::unimplemented(format!(
                    "custom call registration API version {other} (supported: 0 and 1)"
                )));
            }
        }
    }

    // --- layouts --------------------------------------------------------------------------------

    fn layout_destroy(args: PJRT_Layouts_MemoryLayout_Destroy_Args) {
        drop_handle::<_, String>((*args).layout);
    }

    fn layout_serialize(args: PJRT_Layouts_MemoryLayout_Serialize_Args) {
        unsafe extern "C" fn delete(text: *mut PJRT_Layouts_SerializedLayout) {
            // SAFETY: it is the `String` given out below.
            unsafe { drop_handle::<_, String>(text) };
        }
        let text = Box::new(behind::<_, String>((*args).layout)?.clone());
        ((*args).serialized_bytes, (*args).serialized_bytes_size) = (text.as_ptr().cast(), text.len());
        (*args).serialized_layout = Box::into_raw(text).cast();
        (*args).serialized_layout_deleter = Some(delete);
    }

    fn layout_of_client(args: PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args) {
        (*args).layout = give_layout((*args).num_dims);
    }

    fn layout_of_topology(args: PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args) {
        (*args).layout = give_layout((*args).num_dims);
    }

    fn layout_of_buffer(args: PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args) {
        let handle = behind::<_, BufferHandle>((*args).buffer)?;
        (*args).layout = give_layout_from_i64(&handle.minor_to_major);
    }

    fn layouts_of_outputs(args: PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args) {
        let layouts = &behind::<_, ExecutableHandle>((*args).executable)?.output_layouts;
        ((*args).layouts, (*args).num_outputs) = (layouts.as_ptr().cast_mut(), layouts.len());
    }

    fn layouts_of_parameters(args: PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args) {
        let layouts = &behind::<_, ExecutableHandle>((*args).executable)?.input_layouts;
        ((*args).layouts, (*args).num_parameters) = (layouts.as_ptr().cast_mut(), layouts.len());
    }

    // --- shardings ------------------------------------------------------------------------------

    fn shardings_of_parameters(args: PJRT_Shardings_PJRT_Executable_ParameterShardings_Args) {
        let shardings = &behind::<_, ExecutableHandle>((*args).executable)?.input_shardings;
        (*args).num_parameters = shardings.messages.len();
        ((*args).shardings, (*args).sharding_sizes) = (shardings.starts.as_ptr(), shardings.sizes.as_ptr());
    }

    fn shardings_of_outputs(args: PJRT_Shardings_PJRT_Executable_OutputShardings_Args) {
        let shardings = &behind::<_, ExecutableHandle>((*args).executable)?.output_shardings;
        (*args).num_outputs = shardings.messages.len();
        ((*args).shardings, (*args).sharding_sizes) = (shardings.starts.as_ptr(), shardings.sizes.as_ptr());
    }
}

// ------------------------------------------------------------------------------------------------
// Small conversions
// ------------------------------------------------------------------------------------------------

/// What `code` of the C API is here.
fn code(code: PJRT_Error_Code) -> Result<Code, Error> {
    let known = Code::ALL.into_iter().find(|known| *known as c_int == code);
    known.ok_or_else(|| Error::invalid(format!("there is no error of code {code}")))
}

fn copy(
    from: &BufferHandle,
    (client, device, space): (&Client, i64, Space),
    (dst_device, dst_memories): (*mut PJRT_Device, [*mut PJRT_Memory; 2]),
) -> Result<*mut PJRT_Buffer, Error> {
    if !from.buffer.is_of(client) {
        return Err(Error::invalid("a buffer is to be copied to another client"));
    }
    let copied = from.buffer.copy_to(device, space)?;
    let dst_memory = dst_memories[copied.space() as usize];
    Ok(BufferHandle::give_like(copied, from, dst_device, dst_memory))
}

/// XLA's `DeviceAssignmentProto` for `replicas` replicas of `partitions` partitions laid out
/// replica-major in `devices` (`devices[r * partitions + p]`).
fn assignment(replicas: u32, partitions: u32, devices: &[i64]) -> Vec<u8> {
    let mut message = Vec::new();
    crate::options::write_varint_field(&mut message, 1, u64::from(replicas));
    crate::options::write_varint_field(&mut message, 2, u64::from(partitions));
    for p in 0..partitions as usize {
        let mut one = Vec::new();
        crate::options::write_packed_varint_field(
            &mut one,
            1,
            (0..replicas as usize).map(|r| devices[r * partitions as usize + p] as u64),
        );
        crate::options::write_bytes_field(&mut message, 3, &one);
    }
    message
}

/// XLA's `OpSharding` for `split`: for each part, by rows, the devices that have it. A message that says nothing is for
/// a tensor of which each device has all.
fn sharding(split: &Split) -> Vec<u8> {
    let mut devices: Vec<usize> = (0..split.places.len()).collect();
    devices.sort_by_key(|&device| (&split.places[device], split.shares.get(device)));
    let parts: u64 = split.counts.iter().product();
    let shares = split.shares.iter().copied().max().map_or(1, |n| n + 1);
    let copies = split.places.len() as u64 / (parts * shares);
    if shares > 1 && parts == 1 && copies == 1 {
        return vec![0x08, 6]; // OpSharding::UNREDUCED
    }
    // Of the type `OTHER`, which the next two fields explain.
    let mut message = vec![0x08, 3];
    let subgroups = [shares, copies].into_iter().filter(|&n| n > 1);
    crate::options::write_packed_varint_field(&mut message, 3, split.counts.iter().copied().chain(subgroups));
    crate::options::write_packed_varint_field(&mut message, 4, devices.into_iter().map(|device| device as u64));
    if shares > 1 {
        // Subgroup dimensions in OpSharding order, unreduced then replicated.
        crate::options::write_packed_varint_field(&mut message, 8, [6].into_iter().chain((copies > 1).then_some(0)));
    } else if copies > 1 {
        // The last dimension counts copies.
        message.extend([0x30, 1]);
    }
    message
}

/// Whether `strides` lays out `(element, dims)` in dense canonical row-major order without
/// allocating a stride vector. Unit axes (`dims[d] == 1`) only index `0` and are ignored.
fn is_dense_row_major_strides(element: Element, dims: &[u64], strides: &[i64]) -> bool {
    if strides.len() != dims.len() {
        return false;
    }
    if dims.contains(&0) {
        return true;
    }
    let mut expected = element.bytes() as i64;
    for (&size, &stride) in dims.iter().zip(strides).rev() {
        if size == 1 {
            continue;
        }
        if stride != expected {
            return false;
        }
        expected = expected.wrapping_mul(size as i64);
    }
    true
}

/// Bytes from each element to the next along each dimension, with dimensions stored `minor_to_major`.
fn dense(element: Element, dims: &[u64], minor_to_major: &[i64]) -> Vec<i64> {
    let mut strides = vec![0; dims.len()];
    let mut stride = element.bytes() as i64;
    for dim in minor_to_major {
        strides[*dim as usize] = stride;
        stride = stride.wrapping_mul(dims[*dim as usize].max(1) as i64);
    }
    strides
}

/// Decoded host/device layout strides without allocating on canonical row-major tiled layouts
/// or borrowed explicit byte-stride descriptors.
enum LayoutStrides<'a> {
    CanonicalRowMajor,
    Custom(Cow<'a, [i64]>),
}

/// The strides that `layout` gives a tensor.
///
/// # Safety
///
/// `layout` is as the module's documentation says.
unsafe fn layout_strides<'a>(
    layout: *const PJRT_Buffer_MemoryLayout,
    element: Element,
    dims: &[u64],
) -> Result<LayoutStrides<'a>, Error> {
    // SAFETY: its type says which of the two it is, and its lists are as long as it says. Its size is not read: XLA's
    // client leaves it unset (`ConvertToBufferMemoryLayoutData`), and the struct has had these fields from the first.
    unsafe {
        present(layout)?;
        if (*layout).type_ == PJRT_Buffer_MemoryLayout_Type_Strides {
            let strides = (*layout).value.strides;
            return Ok(LayoutStrides::Custom(Cow::Borrowed(elements(
                strides.byte_strides,
                strides.num_byte_strides,
            )?)));
        }
        let tiled = (*layout).value.tiled;
        if tiled.num_tiles != 0 {
            return Err(Error::unimplemented("layouts with tiles"));
        }
        let order = elements(tiled.minor_to_major, tiled.minor_to_major_size)?;
        if order.iter().copied().eq((0..dims.len() as i64).rev()) {
            return Ok(LayoutStrides::CanonicalRowMajor);
        }
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        if !sorted.iter().copied().eq(0..dims.len() as i64) {
            return Err(Error::invalid(format!("{order:?} is no order of {} dimensions", dims.len())));
        }
        Ok(LayoutStrides::Custom(Cow::Owned(dense(element, dims, order))))
    }
}

/// The bytes that a tensor with these strides takes, from the lowest of its elements to the highest. The first is
/// between them where strides lead backwards.
fn extent(element: Element, dims: &[u64], strides: &[i64]) -> Result<usize, Error> {
    match pjrt_abi::validate_strided_span(element.bytes(), dims, strides) {
        Ok(span) => Ok(span.total_bytes),
        Err(pjrt_abi::StridedLayoutError::RankMismatch) => {
            Err(Error::invalid(format!("{} strides for {} dimensions", strides.len(), dims.len())))
        }
        Err(pjrt_abi::StridedLayoutError::Overflow) => {
            Err(Error::invalid(format!("the strides {strides:?} lead outside of any buffer")))
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The table
// ------------------------------------------------------------------------------------------------

static FFI: Constant<PJRT_FFI_Extension> = Constant(PJRT_FFI_Extension {
    base: PJRT_Extension_Base {
        struct_size: PJRT_FFI_Extension_STRUCT_SIZE,
        type_: PJRT_Extension_Type_FFI,
        next: null_mut(),
    },
    type_register: Some(ffi_type_register),
    user_data_add: Some(ffi_user_data_add),
    register_handler: Some(ffi_register_handler),
});

static SHARDINGS: Constant<PJRT_Shardings_Extension> = Constant(PJRT_Shardings_Extension {
    base: PJRT_Extension_Base {
        struct_size: size_of::<PJRT_Shardings_Extension>(),
        type_: PJRT_Extension_Type_Shardings,
        next: (&raw const FFI).cast_mut().cast(),
    },
    PJRT_Shardings_PJRT_Executable_ParameterShardings: Some(shardings_of_parameters),
    PJRT_Shardings_PJRT_Executable_OutputShardings: Some(shardings_of_outputs),
});

static LAYOUTS: Constant<PJRT_Layouts_Extension> = Constant(PJRT_Layouts_Extension {
    base: PJRT_Extension_Base {
        struct_size: size_of::<PJRT_Layouts_Extension>(),
        type_: PJRT_Extension_Type_Layouts,
        next: (&raw const SHARDINGS).cast_mut().cast(),
    },
    PJRT_Layouts_MemoryLayout_Destroy: Some(layout_destroy),
    PJRT_Layouts_MemoryLayout_Serialize: Some(layout_serialize),
    PJRT_Layouts_PJRT_Client_GetDefaultLayout: Some(layout_of_client),
    PJRT_Layouts_PJRT_Buffer_MemoryLayout: Some(layout_of_buffer),
    PJRT_Layouts_PJRT_Topology_GetDefaultLayout: Some(layout_of_topology),
    PJRT_Layouts_PJRT_Executable_GetOutputLayouts: Some(layouts_of_outputs),
    PJRT_Layouts_PJRT_Executable_GetParameterLayouts: Some(layouts_of_parameters),
});

static GPU_CUSTOM_CALL: Constant<PJRT_Gpu_Custom_Call> = Constant(PJRT_Gpu_Custom_Call {
    base: PJRT_Extension_Base {
        struct_size: PJRT_Gpu_Custom_Call_STRUCT_SIZE,
        type_: PJRT_Extension_Type_Gpu_Custom_Call,
        next: (&raw const LAYOUTS).cast_mut().cast(),
    },
    custom_call: Some(gpu_register_custom_call),
    custom_call_handles_traits: true,
    custom_call_handles_record: true,
});

static STREAMS: Constant<PJRT_Stream_Extension> = Constant(PJRT_Stream_Extension {
    base: PJRT_Extension_Base {
        struct_size: size_of::<PJRT_Stream_Extension>(),
        type_: PJRT_Extension_Type_Stream,
        next: (&raw const GPU_CUSTOM_CALL).cast_mut().cast(),
    },
    get_stream: Some(get_stream),
    wait_stream: Some(wait_stream),
});

/// The PJRT API for the backend that `P` opens.
pub const fn api<P: Plugin>() -> Api {
    Api(PJRT_Api {
        struct_size: size_of::<PJRT_Api>(),
        extension_start: if P::STREAMS { (&raw const STREAMS).cast_mut().cast() } else { (&raw const LAYOUTS).cast_mut().cast() },
        pjrt_api_version: PJRT_Api_Version {
            struct_size: size_of::<PJRT_Api_Version>(),
            extension_start: null_mut(),
            major_version: 0,
            minor_version: 120,
        },
        Error_Destroy: Some(api_error_destroy),
        Error_Message: Some(api_error_message),
        Error_GetCode: Some(api_error_code),
        Plugin_Initialize: Some(plugin_initialize),
        Plugin_Attributes: Some(plugin_attributes),
        Event_Destroy: Some(event_destroy),
        Event_IsReady: Some(event_ready),
        Event_Error: Some(event_error),
        Event_Await: Some(event_await),
        Event_OnReady: Some(event_on_ready),
        Client_Create: Some(client_create::<P>),
        Client_Destroy: Some(client_destroy),
        Client_PlatformName: Some(client_platform_name),
        Client_ProcessIndex: Some(client_process_index),
        Client_PlatformVersion: Some(client_platform_version),
        Client_Devices: Some(client_devices),
        Client_AddressableDevices: Some(client_addressable_devices),
        Client_LookupDevice: Some(client_lookup_device),
        Client_LookupAddressableDevice: Some(client_lookup_addressable_device),
        Client_AddressableMemories: Some(client_addressable_memories),
        Client_Compile: Some(client_compile),
        Client_DefaultDeviceAssignment: Some(client_default_assignment),
        Client_BufferFromHostBuffer: Some(client_buffer_from_host),
        DeviceDescription_Id: Some(description_id),
        DeviceDescription_ProcessIndex: Some(description_process),
        DeviceDescription_Attributes: Some(description_attributes),
        DeviceDescription_Kind: Some(description_kind),
        DeviceDescription_DebugString: Some(description_debug),
        DeviceDescription_ToString: Some(description_text),
        Device_GetDescription: Some(device_description),
        Device_IsAddressable: Some(device_addressable),
        Device_LocalHardwareId: Some(device_local_id),
        Device_AddressableMemories: Some(device_memories),
        Device_DefaultMemory: Some(device_default_memory),
        Device_MemoryStats: Some(device_memory_stats),
        Memory_Id: Some(memory_id),
        Memory_Kind: Some(memory_kind),
        Memory_DebugString: Some(memory_debug),
        Memory_ToString: Some(memory_text),
        Memory_AddressableByDevices: Some(memory_devices),
        Executable_Destroy: Some(executable_destroy),
        Executable_Name: Some(executable_name),
        Executable_NumReplicas: Some(executable_replicas),
        Executable_NumPartitions: Some(executable_partitions),
        Executable_NumOutputs: Some(executable_outputs),
        Executable_SizeOfGeneratedCodeInBytes: Some(executable_code_size),
        Executable_GetCostAnalysis: Some(executable_cost),
        Executable_OutputMemoryKinds: Some(executable_output_memories),
        Executable_OptimizedProgram: Some(executable_program),
        Executable_Serialize: Some(executable_serialize),
        LoadedExecutable_Destroy: Some(loaded_destroy),
        LoadedExecutable_GetExecutable: Some(loaded_executable),
        LoadedExecutable_AddressableDevices: Some(loaded_devices),
        LoadedExecutable_Delete: Some(loaded_delete),
        LoadedExecutable_IsDeleted: Some(loaded_is_deleted),
        LoadedExecutable_Execute: Some(loaded_execute),
        Executable_DeserializeAndLoad: Some(executable_deserialize),
        LoadedExecutable_Fingerprint: Some(loaded_fingerprint),
        Buffer_Destroy: Some(buffer_destroy),
        Buffer_ElementType: Some(buffer_type),
        Buffer_Dimensions: Some(buffer_dims),
        Buffer_UnpaddedDimensions: Some(buffer_unpadded_dims),
        Buffer_DynamicDimensionIndices: Some(buffer_dynamic_dims),
        Buffer_GetMemoryLayout: Some(buffer_layout),
        Buffer_OnDeviceSizeInBytes: Some(buffer_size),
        Buffer_Device: Some(buffer_device),
        Buffer_Memory: Some(buffer_memory),
        Buffer_Delete: Some(buffer_delete),
        Buffer_IsDeleted: Some(buffer_is_deleted),
        Buffer_CopyToDevice: Some(buffer_copy_to_device),
        Buffer_ToHostBuffer: Some(buffer_to_host),
        Buffer_IsOnCpu: Some(buffer_on_host),
        Buffer_ReadyEvent: Some(buffer_ready),
        Buffer_UnsafePointer: Some(buffer_address),
        Buffer_IncreaseExternalReferenceCount: Some(buffer_hold),
        Buffer_DecreaseExternalReferenceCount: Some(buffer_let_go),
        Buffer_OpaqueDeviceMemoryDataPointer: Some(buffer_memory_address),
        CopyToDeviceStream_Destroy: Some(stream_destroy),
        CopyToDeviceStream_AddChunk: Some(stream_add_chunk),
        CopyToDeviceStream_TotalBytes: Some(stream_total_bytes),
        CopyToDeviceStream_GranuleSize: Some(stream_granule_size),
        CopyToDeviceStream_CurrentBytes: Some(stream_current_bytes),
        TopologyDescription_Create: Some(topology_create::<P>),
        TopologyDescription_Destroy: Some(topology_destroy),
        TopologyDescription_PlatformName: Some(topology_name),
        TopologyDescription_PlatformVersion: Some(topology_version),
        TopologyDescription_GetDeviceDescriptions: Some(topology_devices),
        TopologyDescription_Serialize: Some(topology_serialize),
        TopologyDescription_Attributes: Some(topology_attributes),
        Compile: Some(offline_compile),
        Executable_OutputElementTypes: Some(executable_output_types),
        Executable_OutputDimensions: Some(executable_output_dims),
        Buffer_CopyToMemory: Some(buffer_copy_to_memory),
        Client_CreateViewOfDeviceBuffer: Some(client_view),
        Executable_Fingerprint: Some(executable_fingerprint),
        Client_TopologyDescription: Some(client_topology),
        Executable_GetCompiledMemoryStats: Some(executable_memory),
        Memory_Kind_Id: Some(memory_kind_id),
        ExecuteContext_Create: Some(context_create),
        ExecuteContext_Destroy: Some(context_destroy),
        Buffer_CopyRawToHost: Some(buffer_copy_raw),
        AsyncHostToDeviceTransferManager_Destroy: Some(async_h2d_destroy),
        AsyncHostToDeviceTransferManager_TransferData: Some(async_h2d_transfer_data),
        Client_CreateBuffersForAsyncHostToDevice: Some(client_create_buffers_for_async_h2d),
        AsyncHostToDeviceTransferManager_RetrieveBuffer: Some(async_h2d_retrieve_buffer),
        AsyncHostToDeviceTransferManager_Device: Some(async_h2d_device),
        AsyncHostToDeviceTransferManager_BufferCount: Some(async_h2d_buffer_count),
        AsyncHostToDeviceTransferManager_BufferSize: Some(async_h2d_buffer_size),
        AsyncHostToDeviceTransferManager_SetBufferError: Some(async_h2d_set_buffer_error),
        AsyncHostToDeviceTransferManager_AddMetadata: Some(async_h2d_add_metadata),
        Client_DmaMap: Some(unsupported),
        Client_DmaUnmap: Some(unsupported),
        Client_CreateUninitializedBuffer: Some(client_create_uninitialized_buffer),
        Client_UpdateGlobalProcessInfo: Some(client_processes),
        TopologyDescription_Deserialize: Some(topology_deserialize),
        Client_CreateAliasBuffer: Some(client_create_alias_buffer),
        Client_FulfillAliasBuffer: Some(client_fulfill_alias_buffer),
        LoadedExecutable_GetDeviceAssignment: Some(loaded_assignment),
        Client_CreateErrorBuffer: Some(client_create_error_buffer),
        AsyncHostToDeviceTransferManager_TransferLiteral: Some(async_h2d_transfer_literal),
        Buffer_CopyRawToHostFuture: Some(buffer_copy_raw_future),
        Device_PoisonExecution: Some(device_poison_execution),
        Device_CreateAsyncTrackingEvent: Some(device_create_async_tracking_event),
        AsyncTrackingEvent_Destroy: Some(async_tracking_event_destroy),
        Executable_GetCompileOptions: Some(executable_get_compile_options),
        Buffer_DonateWithControlDependency: Some(buffer_donate_with_control_dependency),
        Event_Create: Some(event_create),
        Event_Set: Some(event_set),
        Device_GetAttributes: Some(device_attributes),
        Client_Load: Some(client_load),
        LoadedExecutable_AddressableDeviceLogicalIds: Some(loaded_logical_ids),
        Buffer_Bitcast: Some(buffer_bitcast),
        Error_ForEachPayload: Some(api_error_payloads),
        TopologyDescription_Fingerprint: Some(topology_fingerprint),
        Executable_ParameterMemoryKinds: Some(executable_parameter_memories),
        Device_ClearMemoryStats: Some(device_clear_memory_stats),
        TopologyDescription_MakeCanonicalShapeForMemorySpace: Some(topology_make_canonical_shape),
        TopologyDescription_GetMemorySpaceKindIds: Some(topology_memory_space_kind_ids),
    })
}

/// Sizes and offsets of everything declared here, by its name in C, to compare with what a C compiler says.
#[doc(hidden)]
pub fn layout() -> Vec<(&'static str, usize)> {
    types::layout()
}
