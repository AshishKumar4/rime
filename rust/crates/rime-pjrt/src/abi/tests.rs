//! The C API called through its table, as C would, so that Miri can watch every pointer. What the functions say is
//! checked by a client in C (`rime-pjrt-client`).

use super::*;
use crate::host::Host;

struct TwoHosts;

impl Plugin for TwoHosts {
    fn open(options: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
        let given = [
            ("text".to_owned(), Value::Text("a b".into())),
            ("list".to_owned(), Value::Integers(vec![3, 1])),
            ("flag".to_owned(), Value::Bool(true)),
            ("ratio".to_owned(), Value::Float(0.5)),
        ];
        assert_eq!(options, given);
        Ok(Box::new(Host::new(2)))
    }
}

static API: Api = api::<TwoHosts>();

/// What a function returned, and why.
fn outcome(error: *mut PJRT_Error) -> Result<(), (c_int, String)> {
    if error.is_null() {
        return Ok(());
    }
    let (mut message, mut size) = (null(), 0);
    // SAFETY: the error was just given out, and is destroyed only here.
    unsafe {
        let functions = &*(*error).vtable;
        functions.message.expect("a function")(error, &raw mut message, &raw mut size);
        let found = (functions.get_code.expect("a function")(error), text(message, size).expect("text"));
        functions.destroy.expect("a function")(error);
        Err(found)
    }
}

/// Calls a function of the table with the fields given and all others zero: its arguments then, and what it returned.
macro_rules! ask {
    (@ $field:ident) => { $field };
    (@ $field:ident $value:expr) => { $value };
    ($function:ident($args:ident { $($field:ident $(: $value:expr)?),* $(,)? })) => {{
        // SAFETY: arguments are numbers and pointers, all of which may be zero.
        let mut args: $args = unsafe { std::mem::zeroed() };
        args.struct_size = size_of::<$args>();
        $(args.$field = ask!(@ $field $($value)?);)*
        // SAFETY: the arguments are of the function's own type, and the handles in them are live.
        let error = unsafe { API.0.$function.expect("a function")(&raw mut args) };
        (args, outcome(error))
    }};
}

/// The same for a call that has to succeed.
macro_rules! get {
    ($function:ident($args:ident { $($field:ident $(: $value:expr)?),* $(,)? })) => {{
        let (args, outcome) = ask!($function($args { $($field $(: $value)?),* }));
        assert_eq!(outcome, Ok(()), stringify!($function));
        args
    }};
}

/// The elements a function said there are.
fn list<'a, T>(first: *const T, count: usize) -> &'a [T] {
    // SAFETY: only used for what a function gave with its count, while the handle it came from is live.
    unsafe { elements(first, count) }.expect("a list")
}

fn string(first: *const c_char, count: usize) -> String {
    String::from_utf8(list(first.cast(), count).to_vec()).expect("text")
}

fn open() -> *mut PJRT_Client {
    let option = |name: &'static str, type_, value, value_size| PJRT_NamedValue {
        struct_size: size_of::<PJRT_NamedValue>(),
        extension_start: null_mut(),
        name: name.as_ptr().cast(),
        name_size: name.len(),
        type_,
        value,
        value_size,
    };
    let numbers = [3i64, 1];
    let options = [
        option("text", PJRT_NamedValue_kString, PJRT_NamedValue_Value { string_value: c"a b".as_ptr() }, 3),
        option("list", PJRT_NamedValue_kInt64List, PJRT_NamedValue_Value { int64_array_value: numbers.as_ptr() }, 2),
        option("flag", PJRT_NamedValue_kBool, PJRT_NamedValue_Value { bool_value: true }, 1),
        option("ratio", PJRT_NamedValue_kFloat, PJRT_NamedValue_Value { float_value: 0.5 }, 1),
    ];
    get!(Client_Create(PJRT_Client_Create_Args { create_options: options.as_ptr(), num_options: options.len() })).client
}

fn buffer(client: *mut PJRT_Client, values: &[f32], dims: &[i64], strides: &[i64]) -> *mut PJRT_Buffer {
    let device = list(get!(Client_Devices(PJRT_Client_Devices_Args { client })).devices, 1)[0];
    let made = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: values.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        byte_strides: strides.as_ptr(),
        num_byte_strides: strides.len(),
        device,
    }));
    get!(Event_Await(PJRT_Event_Await_Args { event: made.done_with_host_buffer }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: made.done_with_host_buffer }));
    made.buffer
}

fn values(buffer: *mut PJRT_Buffer) -> Vec<f32> {
    let size = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args { src: buffer })).dst_size;
    let mut found = vec![0f32; size / 4];
    let read = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
        src: buffer,
        dst: found.as_mut_ptr().cast(),
        dst_size: size,
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: read.event }));
    found
}

#[test]
fn devices_and_memories_are_there_until_the_client_is_not() {
    let client = open();
    let devices = get!(Client_Devices(PJRT_Client_Devices_Args { client }));
    let memories = get!(Client_AddressableMemories(PJRT_Client_AddressableMemories_Args { client }));
    let memories = list(memories.addressable_memories, memories.num_addressable_memories);
    for (device, memory) in list(devices.devices, devices.num_devices).iter().zip(memories) {
        let own = get!(Device_AddressableMemories(PJRT_Device_AddressableMemories_Args { device: *device }));
        assert_eq!(list(own.memories, own.num_memories), [*memory]);
        let by = get!(Memory_AddressableByDevices(PJRT_Memory_AddressableByDevices_Args { memory: *memory }));
        assert_eq!(list(by.devices, by.num_devices), [*device]);
        let description = get!(Device_GetDescription(PJRT_Device_GetDescription_Args { device: *device }));
        let named = get!(DeviceDescription_ToString(PJRT_DeviceDescription_ToString_Args {
            device_description: description.device_description,
        }));
        assert!(string(named.to_string, named.to_string_size).starts_with("rime_host:"));
        let named = get!(Memory_ToString(PJRT_Memory_ToString_Args { memory: *memory }));
        assert!(string(named.to_string, named.to_string_size).ends_with(MEMORY_KIND));
    }

    unsafe extern "C" fn count(data: *mut c_void) {
        // SAFETY: only given counters that outlive the client.
        unsafe { *data.cast::<u32>() += 1 };
    }
    let (mut let_go, key) = ([0u32; 2], 0u8);
    let slots = let_go.as_mut_ptr();
    // SAFETY: the memory is live, and so are both counters until the client is destroyed.
    unsafe {
        let functions = &*(*memories[1]).vtable;
        let (get, set) = (functions.get_user_data.expect("one"), functions.set_user_data.expect("one"));
        let key = (&raw const key).cast();
        assert!(get(memories[1], key).is_null());
        set(memories[1], key, slots.cast(), Some(count));
        assert_eq!(get(memories[1], key), slots.cast());
        set(memories[1], key, slots.add(1).cast(), Some(count));
        assert_eq!(slots.read(), 1);
    }
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
    assert_eq!(let_go, [1, 1]);
}

#[test]
fn a_program_runs_and_everything_it_gave_is_let_go_of() {
    let client = open();
    let code = include_str!("../../tests/fixtures/add_one.generic.mlir");
    let mut program = PJRT_Program {
        struct_size: size_of::<PJRT_Program>(),
        extension_start: null_mut(),
        code: code.as_ptr().cast_mut().cast(),
        code_size: code.len(),
        format: c"mlir".as_ptr(),
        format_size: 4,
    };
    let compiled = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const program }));
    let loaded = compiled.executable;

    let own = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
        loaded_executable: loaded,
    }));
    let executable = own.executable;
    let types = get!(Executable_OutputElementTypes(PJRT_Executable_OutputElementTypes_Args { executable }));
    assert_eq!(list(types.output_types, types.num_output_types), [Element::F32.code()]);
    let dims = get!(Executable_OutputDimensions(PJRT_Executable_OutputDimensions_Args { executable }));
    assert_eq!((list(dims.dim_sizes, 1), list(dims.dims, 1)), (&[1][..], &[3][..]));
    let kinds = get!(Executable_OutputMemoryKinds(PJRT_Executable_OutputMemoryKinds_Args { executable }));
    assert_eq!(string(list(kinds.memory_kinds, 1)[0], list(kinds.memory_kind_sizes, 1)[0]), MEMORY_KIND);
    let mut copy = vec![0u8; code.len()];
    program.code = null_mut();
    get!(Executable_OptimizedProgram(PJRT_Executable_OptimizedProgram_Args {
        executable,
        program: &raw mut program,
    }));
    assert_eq!(program.code_size, code.len());
    program.code = copy.as_mut_ptr().cast();
    get!(Executable_OptimizedProgram(PJRT_Executable_OptimizedProgram_Args {
        executable,
        program: &raw mut program,
    }));
    assert_eq!(copy, code.as_bytes());
    // SAFETY: the extension of this type is this struct.
    let layouts = unsafe { &*API.0.extension_start.cast::<PJRT_Layouts_Extension>() };
    let ask_layout = |layout| {
        // SAFETY: as in `ask`.
        unsafe {
            let mut args: PJRT_Layouts_MemoryLayout_Serialize_Args = std::mem::zeroed();
            (args.struct_size, args.layout) = (size_of_val(&args), layout);
            let serialize = layouts.PJRT_Layouts_MemoryLayout_Serialize.expect("a function");
            assert_eq!(outcome(serialize(&raw mut args)), Ok(()));
            let found = string(args.serialized_bytes, args.serialized_bytes_size);
            args.serialized_layout_deleter.expect("a function")(args.serialized_layout);
            found
        }
    };
    // SAFETY: as in `ask`.
    let of_output = unsafe {
        let mut args: PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args = std::mem::zeroed();
        (args.struct_size, args.executable) = (size_of_val(&args), executable);
        let get = layouts.PJRT_Layouts_PJRT_Executable_GetOutputLayouts.expect("a function");
        assert_eq!(outcome(get(&raw mut args)), Ok(()));
        list(args.layouts, args.num_outputs)[0]
    };
    assert_eq!(ask_layout(of_output), "{0}");
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));

    let assigned = get!(LoadedExecutable_GetDeviceAssignment(PJRT_LoadedExecutable_GetDeviceAssignment_Args {
        executable: loaded,
    }));
    assert_eq!(list(assigned.serialized_bytes.cast::<u8>(), assigned.serialized_bytes_size), assignment(0));
    // SAFETY: it was just given out, and is not used again.
    unsafe {
        assigned.serialized_device_assignment_deleter.expect("a function")(assigned.serialized_device_assignment);
    };

    let argument = buffer(client, &[1.0, 2.5, -1.0], &[3], &[]);
    let arguments = [argument];
    let mut results = [null_mut::<PJRT_Buffer>()];
    let mut done = [null_mut::<PJRT_Event>()];
    // SAFETY: options are numbers and pointers, all of which may be zero.
    let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    options.struct_size = size_of::<PJRT_ExecuteOptions>();
    let (given, wanted) = (arguments.as_ptr(), results.as_mut_ptr());
    get!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: loaded,
        options: &raw mut options,
        argument_lists: &raw const given,
        num_devices: 1,
        num_args: 1,
        output_lists: &raw const wanted,
        device_complete_events: done.as_mut_ptr(),
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: done[0] }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: argument }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    assert_eq!(values(results[0]), [2.0, 3.5, 0.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: results[0] }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

/// Strides may lead backwards from the first element, and between elements that nothing reads.
#[test]
fn only_the_elements_are_read_and_written() {
    let client = open();
    let host = [9.0f32, 3.0, 9.0, 2.0, 9.0, 1.0, 9.0];
    let device = list(get!(Client_Devices(PJRT_Client_Devices_Args { client })).devices, 1)[0];
    let (dims, strides) = ([3i64], [-8i64]);
    let made = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: host.as_ptr().wrapping_add(5).cast(),
        type_: Element::F32.code(),
        dims: dims.as_ptr(),
        num_dims: 1,
        byte_strides: strides.as_ptr(),
        num_byte_strides: 1,
        device,
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: made.done_with_host_buffer }));
    assert_eq!(values(made.buffer), [1.0, 2.0, 3.0]);

    let apart = [12i64];
    let layout = PJRT_Buffer_MemoryLayout {
        struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
        extension_start: null_mut(),
        value: PJRT_Buffer_MemoryLayout_Value {
            strides: PJRT_Buffer_MemoryLayout_Strides {
                struct_size: size_of::<PJRT_Buffer_MemoryLayout_Strides>(),
                extension_start: null_mut(),
                byte_strides: apart.as_ptr(),
                num_byte_strides: 1,
            },
        },
        type_: PJRT_Buffer_MemoryLayout_Type_Strides,
    };
    let mut wide = [0f32; 7];
    let read = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
        src: made.buffer,
        host_layout: (&raw const layout).cast_mut(),
        dst: wide.as_mut_ptr().cast(),
        dst_size: size_of_val(&wide),
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: read.event }));
    assert_eq!(wide, [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: made.buffer }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn events_reach_another_thread() {
    unsafe extern "C" fn note(error: *mut PJRT_Error, codes: *mut c_void) {
        let code = outcome(error).err().map_or(0, |(code, _)| code);
        // SAFETY: only given the list below, which outlives the event.
        unsafe { &*codes.cast::<Mutex<Vec<c_int>>>() }.lock().expect("no panic").push(code);
    }
    let codes = Mutex::new(Vec::<c_int>::new());
    let event = get!(Event_Create(PJRT_Event_Create_Args {})).event;
    get!(Event_OnReady(PJRT_Event_OnReady_Args {
        event,
        callback: Some(note),
        user_arg: (&raw const codes).cast_mut().cast(),
    }));
    struct Handle(*mut PJRT_Event);
    // SAFETY: handles may be used from many threads at once.
    unsafe impl Send for Handle {}
    let handle = Handle(event);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let Handle(event) = { handle };
            get!(Event_Set(PJRT_Event_Set_Args {
                event,
                error_code: PJRT_Error_Code_NOT_FOUND,
                error_message: c"gone".as_ptr(),
                error_message_size: 4,
            }));
        });
        let (_, waited) = ask!(Event_Await(PJRT_Event_Await_Args { event }));
        assert_eq!(waited, Err((PJRT_Error_Code_NOT_FOUND, "gone".into())));
    });
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event }));
    assert_eq!(*codes.lock().expect("no panic"), [PJRT_Error_Code_NOT_FOUND]);
}

#[test]
fn what_a_caller_leaves_out_is_not_read() {
    let invalid = |outcome: Result<(), (c_int, String)>| outcome.err().map(|(code, _)| code);
    let (_, found) = ask!(Client_Devices(PJRT_Client_Devices_Args {}));
    assert_eq!(invalid(found), Some(PJRT_Error_Code_INVALID_ARGUMENT));
    // SAFETY: no arguments at all are an error, not a mistake of the caller's.
    let found = outcome(unsafe { API.0.Client_Devices.expect("a function")(null_mut()) });
    assert_eq!(invalid(found), Some(PJRT_Error_Code_INVALID_ARGUMENT));
    // Of an older caller's arguments there may be no more than their size.
    let mut size = size_of::<usize>();
    // SAFETY: the size says that nothing comes after it.
    let found = outcome(unsafe { API.0.Client_Devices.expect("a function")((&raw mut size).cast()) });
    assert_eq!(invalid(found), Some(PJRT_Error_Code_INVALID_ARGUMENT));
}
