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

    fn topology(name: &str, options: &[(String, Value)]) -> Result<TopologyInfo, Error> {
        let mut count = match name {
            "offline_host:2" => 2usize,
            "" => return Err(Error::invalid("empty topology name")),
            _ => return Err(Error::invalid(format!("unknown test topology {name:?}"))),
        };
        for (k, v) in options {
            if let ("num_devices", Value::Integer(n)) = (k.as_str(), v) {
                count = usize::try_from(*n).map_err(|_| Error::invalid("bad num_devices"))?;
            }
        }
        Ok(TopologyInfo {
            name: "rime_host".into(),
            version: "rime offline host".into(),
            target: Target { model: "host".into(), devices: (0..count as i64).collect(), ..Target::default() },
        })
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
    // Each device's own memory, then the host's pinned memory it reaches, which a buffer is put in by its handle. No two
    // memories of the client have one id.
    let mut seen = std::collections::HashSet::new();
    for (device, theirs) in list(devices.devices, devices.num_devices).iter().zip(memories.chunks(Space::ALL.len())) {
        let own = get!(Device_AddressableMemories(PJRT_Device_AddressableMemories_Args { device: *device }));
        assert_eq!(list(own.memories, own.num_memories), theirs);
        let first = get!(Device_DefaultMemory(PJRT_Device_DefaultMemory_Args { device: *device }));
        assert_eq!(first.memory, theirs[0]);
        let ids = theirs.iter().map(|memory| get!(Memory_Id(PJRT_Memory_Id_Args { memory: *memory })).id);
        ids.for_each(|id| assert!(seen.insert(id), "memory {id} is two"));
        for (memory, space) in theirs.iter().zip(Space::ALL) {
            let by = get!(Memory_AddressableByDevices(PJRT_Memory_AddressableByDevices_Args { memory: *memory }));
            assert_eq!(list(by.devices, by.num_devices), [*device]);
            let kind = get!(Memory_Kind(PJRT_Memory_Kind_Args { memory: *memory }));
            assert_eq!(string(kind.kind, kind.kind_size), space.name());
        }
        let description = get!(Device_GetDescription(PJRT_Device_GetDescription_Args { device: *device }));
        let named = get!(DeviceDescription_ToString(PJRT_DeviceDescription_ToString_Args {
            device_description: description.device_description,
        }));
        assert!(string(named.to_string, named.to_string_size).starts_with("rime_host:"));
        let held = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
            client,
            data: [1.0f32, 2.0].as_ptr().cast(),
            type_: Element::F32.code(),
            dims: [2i64].as_ptr(),
            num_dims: 1,
            host_buffer_semantics: PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
            memory: theirs[1],
        }));
        let there = get!(Buffer_Memory(PJRT_Buffer_Memory_Args { buffer: held.buffer }));
        assert_eq!((there.memory, values(held.buffer)), (theirs[1], vec![1.0, 2.0]));
        let moved = get!(Buffer_CopyToMemory(PJRT_Buffer_CopyToMemory_Args { buffer: held.buffer, dst_memory: theirs[0] }));
        let there = get!(Buffer_Memory(PJRT_Buffer_Memory_Args { buffer: moved.dst_buffer }));
        assert_eq!((there.memory, values(moved.dst_buffer)), (theirs[0], vec![1.0, 2.0]));
        for buffer in [held.buffer, moved.dst_buffer] {
            get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
        }
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: held.done_with_host_buffer }));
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

fn mlir_program(code: &str) -> PJRT_Program {
    PJRT_Program {
        struct_size: size_of::<PJRT_Program>(),
        extension_start: null_mut(),
        code: code.as_ptr().cast_mut().cast(),
        code_size: code.len(),
        format: c"mlir".as_ptr(),
        format_size: 4,
    }
}

/// The program that adds one to three numbers, and that program on the first device.
fn add_one(client: *mut PJRT_Client) -> (*mut PJRT_Executable, *mut PJRT_LoadedExecutable) {
    let program = mlir_program(include_str!("../../tests/fixtures/add_one.generic.mlir"));
    let loaded = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const program })).executable;
    let own = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args { loaded_executable: loaded }));
    (own.executable, loaded)
}

/// The one result of `loaded` for `argument`, whose place nothing was in before.
fn run(
    loaded: *mut PJRT_LoadedExecutable,
    options: *mut PJRT_ExecuteOptions,
    argument: *mut PJRT_Buffer,
) -> *mut PJRT_Buffer {
    let arguments = [argument];
    let mut results = [std::mem::MaybeUninit::<*mut PJRT_Buffer>::uninit()];
    let mut done = [std::mem::MaybeUninit::<*mut PJRT_Event>::uninit()];
    let (given, wanted) = (arguments.as_ptr(), results.as_mut_ptr().cast());
    get!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: loaded,
        options,
        argument_lists: &raw const given,
        num_devices: 1,
        num_args: 1,
        output_lists: &raw const wanted,
        device_complete_events: done.as_mut_ptr().cast(),
    }));
    // SAFETY: the call succeeded, so it wrote both.
    let (result, done) = unsafe { (results[0].assume_init(), done[0].assume_init()) };
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: done }));
    result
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
    assert_eq!(string(list(kinds.memory_kinds, 1)[0], list(kinds.memory_kind_sizes, 1)[0]), Space::Device.name());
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
    // SAFETY: the extension after that one is of this type, and the rest as in `ask`.
    unsafe {
        let shardings = &*layouts.base.next.cast::<PJRT_Shardings_Extension>();
        assert_eq!(shardings.base.type_, PJRT_Extension_Type_Shardings);
        let mut args: PJRT_Shardings_PJRT_Executable_ParameterShardings_Args = std::mem::zeroed();
        (args.struct_size, args.executable) = (size_of_val(&args), executable);
        let get = shardings.PJRT_Shardings_PJRT_Executable_ParameterShardings.expect("a function");
        assert_eq!(outcome(get(&raw mut args)), Ok(()));
        // The device has all of it, which an empty message says.
        assert_eq!(list(args.sharding_sizes, args.num_parameters), [0]);
        assert!(!list(args.shardings, args.num_parameters)[0].is_null());
    }
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));

    let assigned = get!(LoadedExecutable_GetDeviceAssignment(PJRT_LoadedExecutable_GetDeviceAssignment_Args {
        executable: loaded,
    }));
    assert_eq!(list(assigned.serialized_bytes.cast::<u8>(), assigned.serialized_bytes_size), assignment(&[0]));
    // SAFETY: it was just given out, and is not used again.
    unsafe {
        assigned.serialized_device_assignment_deleter.expect("a function")(assigned.serialized_device_assignment);
    };

    let argument = buffer(client, &[1.0, 2.5, -1.0], &[3], &[]);
    // SAFETY: options are numbers and pointers, all of which may be zero.
    let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    options.struct_size = size_of::<PJRT_ExecuteOptions>();
    let result = run(loaded, &raw mut options, argument);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: argument }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    assert_eq!(values(result), [2.0, 3.5, 0.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: result }));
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

    // Contiguous row-major explicit `byte_strides` (including arbitrary stride on a size-1 dim)
    // take the zero-copy fast path on upload and readback, while mismatched stride counts still fail.
    let contig_host = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    let contig_dims = [2i64, 1, 3];
    let contig_strides = [12i64, 9999, 4];
    let contig = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: contig_host.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: contig_dims.as_ptr(),
        num_dims: 3,
        byte_strides: contig_strides.as_ptr(),
        num_byte_strides: 3,
        device,
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: contig.done_with_host_buffer }));
    assert_eq!(values(contig.buffer), contig_host);
    let strided_layout = |strides: &[i64]| PJRT_Buffer_MemoryLayout {
        struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
        extension_start: null_mut(),
        value: PJRT_Buffer_MemoryLayout_Value {
            strides: PJRT_Buffer_MemoryLayout_Strides {
                struct_size: size_of::<PJRT_Buffer_MemoryLayout_Strides>(),
                extension_start: null_mut(),
                byte_strides: strides.as_ptr(),
                num_byte_strides: strides.len(),
            },
        },
        type_: PJRT_Buffer_MemoryLayout_Type_Strides,
    };
    let read_with_layout = |layout: &PJRT_Buffer_MemoryLayout| {
        let mut out = [0f32; 6];
        let done = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
            src: contig.buffer,
            host_layout: (&raw const *layout).cast_mut(),
            dst: out.as_mut_ptr().cast(),
            dst_size: size_of_val(&out),
        }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: done.event }));
        out
    };
    let contig_layout = strided_layout(&contig_strides);
    assert_eq!(read_with_layout(&contig_layout), contig_host);
    // Canonical row-major tiled layout also hits the zero-allocation contiguous D2H fast path.
    let minor_to_major = [2i64, 1, 0];
    let tiled_layout = PJRT_Buffer_MemoryLayout {
        struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
        extension_start: null_mut(),
        value: PJRT_Buffer_MemoryLayout_Value {
            tiled: PJRT_Buffer_MemoryLayout_Tiled {
                struct_size: size_of::<PJRT_Buffer_MemoryLayout_Tiled>(),
                extension_start: null_mut(),
                minor_to_major: minor_to_major.as_ptr(),
                minor_to_major_size: 3,
                tile_dims: null_mut(),
                tile_dim_sizes: null_mut(),
                num_tiles: 0,
            },
        },
        type_: PJRT_Buffer_MemoryLayout_Type_Tiled,
    };
    assert_eq!(read_with_layout(&tiled_layout), contig_host);
    // Explicit device_layout accepts exact dense row-major strides and rejects non-dense strides.
    let dev_strides = [12i64, 12, 4];
    let dev_layout = strided_layout(&dev_strides);
    let explicit_dev = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: contig_host.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: contig_dims.as_ptr(),
        num_dims: 3,
        device_layout: (&raw const dev_layout).cast_mut(),
        device,
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: explicit_dev.done_with_host_buffer }));
    assert_eq!(values(explicit_dev.buffer), contig_host);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: explicit_dev.buffer }));
    let bad_dev_strides = [12i64, 999, 4];
    let bad_dev_layout = strided_layout(&bad_dev_strides);
    let mut bad_dev_args = PJRT_Client_BufferFromHostBuffer_Args {
        struct_size: size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
        client,
        data: contig_host.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: contig_dims.as_ptr(),
        num_dims: 3,
        device_layout: (&raw const bad_dev_layout).cast_mut(),
        device,
        ..unsafe { std::mem::zeroed() }
    };
    assert_eq!(
        outcome(unsafe { API.0.Client_BufferFromHostBuffer.unwrap()(&raw mut bad_dev_args) }).unwrap_err().0,
        PJRT_Error_Code_UNIMPLEMENTED
    );
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: contig.buffer }));
    let empty_dims = [0i64, 4];
    let bad_strides = [16i64];
    let mut bad_args = PJRT_Client_BufferFromHostBuffer_Args {
        struct_size: size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
        client,
        type_: Element::F32.code(),
        dims: empty_dims.as_ptr(),
        num_dims: 2,
        byte_strides: bad_strides.as_ptr(),
        num_byte_strides: 1,
        device,
        ..unsafe { std::mem::zeroed() }
    };
    assert_eq!(
        outcome(unsafe { API.0.Client_BufferFromHostBuffer.unwrap()(&raw mut bad_args) }).map_err(|(c, _)| c),
        Err(PJRT_Error_Code_INVALID_ARGUMENT)
    );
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

/// Structs of an older caller end where it knows no more fields, in memory that ends there too.
#[test]
fn an_older_caller_gives_less() {
    let client = open();
    let refused = |outcome: Result<(), (c_int, String)>| {
        assert_eq!(outcome.err().map(|(code, _)| code), Some(PJRT_Error_Code_INVALID_ARGUMENT));
    };
    let mut short = [size_of::<[usize; 2]>(), 0];
    let program = short.as_mut_ptr().cast::<PJRT_Program>();
    refused(ask!(Client_Compile(PJRT_Client_Compile_Args { client, program })).1);
    let (executable, loaded) = add_one(client);
    refused(ask!(Executable_OptimizedProgram(PJRT_Executable_OptimizedProgram_Args { executable, program })).1);
    assert_eq!(short, [16, 0]);
    let argument = buffer(client, &[1.0, 2.5, -1.0], &[3], &[]);

    // Options that end with `launch_id` say nothing of arguments to keep.
    const END: usize = offset_of!(PJRT_ExecuteOptions, non_donatable_input_indices);
    let mut options = [0usize; END / size_of::<usize>()];
    options[0] = END;
    let result = run(loaded, options.as_mut_ptr().cast(), argument);
    assert_eq!(values(result), [2.0, 3.5, 0.0]);
    for buffer in [argument, result] {
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
    }
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

/// A buffer that is gone is ready with an error, whatever it was before, and stays on its device and in its client. One
/// copied into its own memory is a copy apart from it, as `jax.device_put(..., may_alias=False)` asks.
#[test]
fn buffers_say_where_they_are_and_when_they_are_gone() {
    let (client, other) = (open(), open());
    let code = |outcome: Result<(), (c_int, String)>| outcome.err().map(|(code, _)| code);
    let device = |client, nth: usize| list(get!(Client_Devices(PJRT_Client_Devices_Args { client })).devices, 2)[nth];
    let memory = |client, nth: usize| {
        list(get!(Client_AddressableMemories(PJRT_Client_AddressableMemories_Args { client })).addressable_memories, 2)[nth]
    };
    let first = buffer(client, &[1.0, 2.0], &[2], &[]);
    let dst_device = device(other, 1);
    let (_, found) = ask!(Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args { buffer: first, dst_device }));
    assert_eq!(code(found), Some(PJRT_Error_Code_INVALID_ARGUMENT));
    let dst_memory = memory(other, 1);
    let (_, found) = ask!(Buffer_CopyToMemory(PJRT_Buffer_CopyToMemory_Args { buffer: first, dst_memory }));
    assert_eq!(code(found), Some(PJRT_Error_Code_INVALID_ARGUMENT));
    let dst_device = device(client, 0);
    let apart = get!(Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args { buffer: first, dst_device })).dst_buffer;
    let dst_device = device(client, 1);
    let second = get!(Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args { buffer: first, dst_device })).dst_buffer;
    assert_eq!(values(second), [1.0, 2.0]);

    let before = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: first })).event;
    get!(Buffer_Delete(PJRT_Buffer_Delete_Args { buffer: first }));
    let after = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: first })).event;
    get!(Event_Await(PJRT_Event_Await_Args { event: before }));
    let (_, found) = ask!(Event_Await(PJRT_Event_Await_Args { event: after }));
    assert_eq!(code(found), Some(PJRT_Error_Code_FAILED_PRECONDITION));
    for event in [before, after] {
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event }));
    }
    assert_eq!(values(apart), [1.0, 2.0]);
    for buffer in [first, second, apart] {
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
    }
    for client in [client, other] {
        get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
    }
}

/// Another library reaches a buffer's memory where the buffer says it is, and holds it through a delete, while no
/// program takes it over; memory another framework owns is a buffer there, whose owner is called back once nothing
/// holds it.
#[test]
fn memory_is_reached_where_it_is_and_lives_while_others_hold_it() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static RELEASED: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn released(_: *mut c_void, given: *mut c_void) {
        RELEASED.fetch_add(given.addr(), Ordering::SeqCst);
    }
    let client = open();
    let code = |outcome: Result<(), (c_int, String)>| outcome.err().map(|(code, _)| code);
    let device = list(get!(Client_Devices(PJRT_Client_Devices_Args { client })).devices, 1)[0];
    let first = buffer(client, &[1.0, 2.0, 3.0], &[3], &[]);
    let address = get!(Buffer_UnsafePointer(PJRT_Buffer_UnsafePointer_Args { buffer: first })).buffer_pointer;
    let opaque = get!(Buffer_OpaqueDeviceMemoryDataPointer(PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args { buffer: first }));
    assert_eq!(opaque.device_memory_ptr.addr(), address);

    // Another framework's memory, as a buffer: read where it is, and its owner told once the buffer is gone.
    let mut theirs = vec![4.0f32, 5.0, 6.0];
    let dims = [3i64];
    let view = get!(Client_CreateViewOfDeviceBuffer(PJRT_Client_CreateViewOfDeviceBuffer_Args {
        client,
        device_buffer_ptr: theirs.as_mut_ptr().cast(),
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        element_type: Element::F32.code(),
        device,
        on_delete_callback: Some(released),
        on_delete_callback_arg: ptr::without_provenance_mut(7),
    }))
    .buffer;
    assert_eq!(values(view), [4.0, 5.0, 6.0]);
    assert_eq!(get!(Buffer_UnsafePointer(PJRT_Buffer_UnsafePointer_Args { buffer: view })).buffer_pointer, theirs.as_ptr().addr());
    // SAFETY: options are numbers and pointers, all of which may be zero.
    let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    options.struct_size = size_of::<PJRT_ExecuteOptions>();
    let (executable, loaded) = add_one(client);
    let added = run(loaded, &raw mut options, view);
    assert_eq!(values(added), [5.0, 6.0, 7.0]);
    assert_eq!(RELEASED.load(Ordering::SeqCst), 0);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: view }));
    assert_eq!(RELEASED.load(Ordering::SeqCst), 7);

    // Held outside, a buffer is taken over by no program, and its memory lives through its delete until let go of.
    get!(Buffer_IncreaseExternalReferenceCount(PJRT_Buffer_IncreaseExternalReferenceCount_Args { buffer: first }));
    let donor = donating(client);
    let arguments = [first];
    let mut results = [std::mem::MaybeUninit::<*mut PJRT_Buffer>::uninit()];
    let (given, wanted) = (arguments.as_ptr(), results.as_mut_ptr().cast());
    let (_, taken) = ask!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: donor,
        options: &raw mut options,
        argument_lists: &raw const given,
        num_devices: 1,
        num_args: 1,
        output_lists: &raw const wanted,
    }));
    assert_eq!(code(taken), Some(PJRT_Error_Code_INVALID_ARGUMENT));
    get!(Buffer_Delete(PJRT_Buffer_Delete_Args { buffer: first }));
    let (_, gone) = ask!(Buffer_UnsafePointer(PJRT_Buffer_UnsafePointer_Args { buffer: first }));
    assert_eq!(code(gone), Some(PJRT_Error_Code_FAILED_PRECONDITION));
    get!(Buffer_DecreaseExternalReferenceCount(PJRT_Buffer_DecreaseExternalReferenceCount_Args { buffer: first }));
    let (_, none) = ask!(Buffer_DecreaseExternalReferenceCount(PJRT_Buffer_DecreaseExternalReferenceCount_Args { buffer: first }));
    assert_eq!(code(none), Some(PJRT_Error_Code_FAILED_PRECONDITION));
    for buffer in [first, added] {
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
    }
    for executable in [loaded, donor] {
        get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable }));
    }
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

/// A program whose result takes over the memory of its argument, which it reads only before it writes the result.
fn donating(client: *mut PJRT_Client) -> *mut PJRT_LoadedExecutable {
    let ty = "tensor<3xf32>";
    let negate = |from: &str, to: &str| format!("{to} = \"stablehlo.negate\"({from}) : ({ty}) -> {ty}\n");
    let body = negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%r");
    let code = format!(
        "\"builtin.module\"() ({{
           \"func.func\"() <{{sym_name = \"main\", function_type = ({ty}) -> {ty}, arg_attrs = [{{tf.aliasing_output = 0 : i32}}]}}> ({{
             ^bb0(%a: {ty}):
             {body}
             \"func.return\"(%r) : ({ty}) -> ()
           }}) : () -> ()
         }}) {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"
    );
    let program = PJRT_Program {
        struct_size: size_of::<PJRT_Program>(),
        extension_start: null_mut(),
        code: code.as_ptr().cast_mut().cast(),
        code_size: code.len(),
        format: c"mlir".as_ptr(),
        format_size: 4,
    };
    get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const program })).executable
}

/// A caller writes only what it gives, and leaves the rest as its memory was.
#[test]
fn what_a_function_gives_is_not_read_before() {
    use std::mem::MaybeUninit;
    let event = get!(Event_Create(PJRT_Event_Create_Args {})).event;
    let mut args = MaybeUninit::<PJRT_Event_IsReady_Args>::uninit();
    let args = args.as_mut_ptr();
    // SAFETY: these are all the inputs there are, and `is_ready` is written before it is read.
    unsafe {
        (&raw mut (*args).struct_size).write(size_of::<PJRT_Event_IsReady_Args>());
        (&raw mut (*args).extension_start).write(null_mut());
        (&raw mut (*args).event).write(event);
        assert_eq!(outcome(API.0.Event_IsReady.expect("a function")(args)), Ok(()));
        assert!(!(*args).is_ready);
    }

    /// Destroys the event that calls it.
    unsafe extern "C" fn end(error: *mut PJRT_Error, event: *mut c_void) {
        assert_eq!(outcome(error).map_err(|(code, _)| code), Err(PJRT_Error_Code_CANCELLED));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: event.cast() }));
    }
    get!(Event_OnReady(PJRT_Event_OnReady_Args { event, callback: Some(end), user_arg: event.cast() }));
    get!(Event_Set(PJRT_Event_Set_Args {
        event,
        error_code: PJRT_Error_Code_CANCELLED,
        error_message: c"no".as_ptr(),
        error_message_size: 2,
    }));
}

/// Elements may go backwards from the first, which then is inside the caller's memory.
#[test]
fn elements_are_written_backwards() {
    let client = open();
    let made = buffer(client, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &[]);
    let strides = [12i64, -4];
    let mut layout = PJRT_Buffer_MemoryLayout {
        struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
        extension_start: null_mut(),
        value: PJRT_Buffer_MemoryLayout_Value {
            strides: PJRT_Buffer_MemoryLayout_Strides {
                struct_size: size_of::<PJRT_Buffer_MemoryLayout_Strides>(),
                extension_start: null_mut(),
                byte_strides: strides.as_ptr(),
                num_byte_strides: 2,
            },
        },
        type_: PJRT_Buffer_MemoryLayout_Type_Strides,
    };
    let host_layout = &raw mut layout;
    let asked = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args { src: made, host_layout }));
    assert_eq!((asked.dst_size, asked.event.is_null()), (24, true));
    let mut back = [0f32; 6];
    let read = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
        src: made,
        host_layout,
        dst: back.as_mut_ptr().wrapping_add(2).cast(),
        dst_size: 24,
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: read.event }));
    assert_eq!(back, [3.0, 2.0, 1.0, 6.0, 5.0, 4.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: made }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn every_code_comes_back() {
    for code in PJRT_Error_Code_CANCELLED..=PJRT_Error_Code_UNAUTHENTICATED {
        let event = get!(Event_Create(PJRT_Event_Create_Args {})).event;
        get!(Event_Set(PJRT_Event_Set_Args { event, error_code: code, error_message: c"a".as_ptr(), error_message_size: 1 }));
        let (_, found) = ask!(Event_Error(PJRT_Event_Error_Args { event }));
        assert_eq!(found, Err((code, "a".into())));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event }));
    }
}

/// As XLA writes them down: numbers of fields, and lengths of what is packed.
#[test]
fn messages_say_which_device_has_what() {
    assert_eq!(assignment(&[2, 300]), [8, 1, 16, 2, 26, 3, 10, 1, 2, 26, 4, 10, 2, 172, 2]);
    // Four devices, of which the first and third have the first half of the rows.
    let split = Split { counts: vec![2, 1], places: vec![vec![0, 0], vec![1, 0], vec![0, 0], vec![1, 0]], shares: Vec::new() };
    assert_eq!(sharding(&split), [8, 3, 26, 3, 2, 1, 2, 34, 4, 0, 2, 1, 3, 48, 1]);
    let split = Split { counts: vec![1, 2], places: vec![vec![0, 1], vec![0, 0]], shares: Vec::new() };
    assert_eq!(sharding(&split), [8, 3, 26, 2, 1, 2, 34, 2, 1, 0]);
    // UNREDUCED is a subgroup, not a replica. The two contributions
    // for each tile are consecutive in summand order.
    let split = Split { counts: vec![2], places: vec![vec![0], vec![1], vec![0], vec![1]], shares: vec![1, 0, 0, 1] };
    assert_eq!(sharding(&split), [8, 3, 26, 2, 2, 2, 34, 4, 2, 0, 1, 3, 66, 1, 6]);
}

/// What a program serializes to loads as that program again, in place of compiling it; bytes that are not whole are
/// refused.
#[test]
fn a_program_loads_again_from_its_bytes() {
    let client = open();
    let (executable, loaded) = add_one(client);
    let serialized = get!(Executable_Serialize(PJRT_Executable_Serialize_Args { executable }));
    let bytes = list(serialized.serialized_bytes.cast::<u8>(), serialized.serialized_bytes_size).to_vec();
    // SAFETY: it was just given out, and is not used again.
    unsafe { serialized.serialized_executable_deleter.expect("a function")(serialized.serialized_executable) };
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));

    let load = |bytes: &[u8]| {
        ask!(Executable_DeserializeAndLoad(PJRT_Executable_DeserializeAndLoad_Args {
            client,
            serialized_executable: bytes.as_ptr().cast(),
            serialized_executable_size: bytes.len(),
        }))
    };
    let (_, cut) = load(&bytes[..bytes.len() - 1]);
    assert_eq!(cut.err().map(|(code, _)| code), Some(PJRT_Error_Code_INVALID_ARGUMENT));
    let (loaded, outcome) = load(&bytes);
    assert_eq!(outcome, Ok(()));
    let loaded = loaded.loaded_executable;
    let argument = buffer(client, &[1.0, 2.5, -1.0], &[3], &[]);
    // SAFETY: options are numbers and pointers, all of which may be zero.
    let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    options.struct_size = size_of::<PJRT_ExecuteOptions>();
    let result = run(loaded, &raw mut options, argument);
    assert_eq!(values(result), [2.0, 3.5, 0.0]);
    for buffer in [argument, result] {
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
    }
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

/// Offline topology creation, serialization, fingerprinting, and `PJRT_Compile` work through the
/// C API without opening a live client, and the serialized executable loads onto a live client.
#[test]
fn offline_topology_and_compile_roundtrip_through_c_api() {
    let name = b"offline_host:2";
    let topo = get!(TopologyDescription_Create(PJRT_TopologyDescription_Create_Args {
        topology_name: name.as_ptr().cast(),
        topology_name_size: name.len(),
    }))
    .topology;
    let pname = get!(TopologyDescription_PlatformName(PJRT_TopologyDescription_PlatformName_Args { topology: topo }));
    assert_eq!(string(pname.platform_name, pname.platform_name_size), "rime_host");
    let devs = get!(TopologyDescription_GetDeviceDescriptions(
        PJRT_TopologyDescription_GetDeviceDescriptions_Args { topology: topo }
    ));
    assert_eq!(devs.num_descriptions, 2);
    let fp1 = get!(TopologyDescription_Fingerprint(PJRT_TopologyDescription_Fingerprint_Args { topology: topo })).fingerprint;
    let ser = get!(TopologyDescription_Serialize(PJRT_TopologyDescription_Serialize_Args { topology: topo }));
    let topo_bytes = list(ser.serialized_bytes.cast::<u8>(), ser.serialized_bytes_size).to_vec();
    // SAFETY: returned by TopologyDescription_Serialize and destroyed once here.
    unsafe { ser.serialized_topology_deleter.expect("deleter")(ser.serialized_topology) };
    let env = crate::options::read_topology_proto(&topo_bytes).expect("PjRtTopologyDescriptionProto envelope");
    assert_eq!(env.name, Some("rime_host"));
    assert!(env.version.is_some());
    // Mismatched envelope header must be refused by TopologyDescription_Deserialize.
    let tampered = crate::options::write_topology_proto("wrong_platform", env.version.unwrap(), env.payload);
    assert!(ask!(TopologyDescription_Deserialize(PJRT_TopologyDescription_Deserialize_Args {
        serialized_topology: tampered.as_ptr().cast(),
        serialized_topology_size: tampered.len(),
    }))
    .1
    .is_err());
    let topo2 = get!(TopologyDescription_Deserialize(PJRT_TopologyDescription_Deserialize_Args {
        serialized_topology: topo_bytes.as_ptr().cast(),
        serialized_topology_size: topo_bytes.len(),
    }))
    .topology;
    let fp2 = get!(TopologyDescription_Fingerprint(PJRT_TopologyDescription_Fingerprint_Args { topology: topo2 })).fingerprint;
    assert_eq!(fp1, fp2);

    let program = mlir_program(include_str!("../../tests/fixtures/add_one.generic.mlir"));
    let executable = get!(Compile(PJRT_Compile_Args {
        topology: topo2,
        program: &raw const program,
    }))
    .executable;
    let stats = get!(Executable_GetCompiledMemoryStats(
        PJRT_Executable_GetCompiledMemoryStats_Args { executable }
    ));
    assert!(stats.argument_size_in_bytes > 0 && stats.output_size_in_bytes > 0);
    let ser_exec = get!(Executable_Serialize(PJRT_Executable_Serialize_Args { executable }));
    let exec_bytes = list(ser_exec.serialized_bytes.cast::<u8>(), ser_exec.serialized_bytes_size).to_vec();
    // SAFETY: returned by Executable_Serialize and destroyed once here.
    unsafe { ser_exec.serialized_executable_deleter.expect("deleter")(ser_exec.serialized_executable) };
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));
    get!(TopologyDescription_Destroy(PJRT_TopologyDescription_Destroy_Args { topology: topo2 }));
    get!(TopologyDescription_Destroy(PJRT_TopologyDescription_Destroy_Args { topology: topo }));

    // Load the offline-compiled executable onto a live client and execute it.
    let client = open();
    let loaded = get!(Executable_DeserializeAndLoad(PJRT_Executable_DeserializeAndLoad_Args {
        client,
        serialized_executable: exec_bytes.as_ptr().cast(),
        serialized_executable_size: exec_bytes.len(),
    }))
    .loaded_executable;
    let argument = buffer(client, &[4.0, 5.5, -2.0], &[3], &[]);
    // SAFETY: PJRT_ExecuteOptions holds only integers and pointers.
    let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    options.struct_size = size_of::<PJRT_ExecuteOptions>();
    let result = run(loaded, &raw mut options, argument);
    assert_eq!(values(result), [5.0, 6.5, -1.0]);
    for buf in [argument, result] {
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: buf }));
    }
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn device_memory_stats_reports_separate_and_combined_peaks() {
    struct StatsBackend(Host);
    impl Backend for StatsBackend {
        fn name(&self) -> &str { self.0.name() }
        fn version(&self) -> &str { self.0.version() }
        fn target(&self) -> &Target { self.0.target() }
        fn target_mut(&mut self) -> &mut Target { self.0.target_mut() }
        fn kind(&self, device: i64) -> &str { self.0.kind(device) }
        fn memory(&self, _: i64) -> Result<Option<Held>, Error> {
            Ok(Some(Held {
                in_use: 2 << 20,
                peak: Some(10 << 20),
                limit: 80 << 30,
                pool: Some((12 << 20, 16 << 20)),
                reserved: Some((0, 4 << 20)),
                peak_allocated: Some(14 << 20),
            }))
        }
        fn allocate(&self, d: i64, s: Space, b: usize) -> Result<Arc<dyn crate::client::Memory>, Error> {
            self.0.allocate(d, s, b)
        }
        fn load(
            &self, c: Arc<crate::compile::Compiled>, t: crate::cluster::Team,
        ) -> Result<Arc<dyn crate::client::Loaded>, Error> {
            self.0.load(c, t)
        }
        fn view(
            &self, p: (i64, Space), span: (u64, usize), r: crate::client::Release, st: Option<u64>,
        ) -> Result<(Arc<dyn crate::client::Memory>, crate::client::Event), Error> {
            self.0.view(p, span, r, st)
        }
    }
    struct StatsPlugin;
    impl Plugin for StatsPlugin {
        fn open(_: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
            Ok(Box::new(StatsBackend(Host::new(1))))
        }
    }
    static STATS_API: Api = api::<StatsPlugin>();
    // SAFETY: arguments are initialized zeroed PJRT C-ABI structs with valid `struct_size`.
    unsafe {
        let mut create: PJRT_Client_Create_Args = std::mem::zeroed();
        create.struct_size = size_of::<PJRT_Client_Create_Args>();
        assert_eq!(outcome(STATS_API.0.Client_Create.unwrap()(&raw mut create)), Ok(()));
        let mut devs: PJRT_Client_Devices_Args = std::mem::zeroed();
        devs.struct_size = size_of::<PJRT_Client_Devices_Args>();
        devs.client = create.client;
        assert_eq!(outcome(STATS_API.0.Client_Devices.unwrap()(&raw mut devs)), Ok(()));
        let device = list(devs.devices, devs.num_devices)[0];
        let mut stats: PJRT_Device_MemoryStats_Args = std::mem::zeroed();
        stats.struct_size = size_of::<PJRT_Device_MemoryStats_Args>();
        stats.device = device;
        assert_eq!(outcome(STATS_API.0.Device_MemoryStats.unwrap()(&raw mut stats)), Ok(()));
        assert_eq!(stats.bytes_in_use, 2 << 20);
        assert!(stats.peak_bytes_in_use_is_set);
        assert_eq!(stats.peak_bytes_in_use, 10 << 20);
        assert!(stats.bytes_reserved_is_set);
        assert_eq!(stats.bytes_reserved, 0);
        assert!(stats.peak_bytes_reserved_is_set);
        assert_eq!(stats.peak_bytes_reserved, 4 << 20);
        assert!(stats.peak_allocated_bytes_is_set);
        assert_eq!(stats.peak_allocated_bytes, 14 << 20);
        let mut destroy: PJRT_Client_Destroy_Args = std::mem::zeroed();
        destroy.struct_size = size_of::<PJRT_Client_Destroy_Args>();
        destroy.client = create.client;
        assert_eq!(outcome(STATS_API.0.Client_Destroy.unwrap()(&raw mut destroy)), Ok(()));
    }
}

#[test]
fn executable_cost_analysis_exposes_memory_plan_across_live_cached_offline_and_empty() {
    let fetch_live_plan = |id: &str| -> Option<crate::plan::Plan> {
        let mut ptr = std::ptr::null_mut();
        let mut len = 0usize;
        // SAFETY: `id` is a valid UTF-8 slice and `ptr`/`len` are valid stack outputs.
        let found = unsafe { super::memory_plan_bytes(id.as_ptr(), id.len(), &raw mut ptr, &raw mut len) };
        if !found {
            return None;
        }
        // SAFETY: `memory_plan_bytes` returned `true`, populating `(ptr, len)` for `free_memory_plan_bytes`.
        let raw = if len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
        };
        unsafe { super::free_memory_plan_bytes(ptr, len) };
        Some(crate::plan::decode_report_bytes(&raw).expect("valid binary RMPL report"))
    };
    let read_cost = |executable: *mut PJRT_Executable| -> (String, HashMap<String, f32>) {
        let first = get!(Executable_GetCostAnalysis(PJRT_Executable_GetCostAnalysis_Args { executable }));
        let second = get!(Executable_GetCostAnalysis(PJRT_Executable_GetCostAnalysis_Args { executable }));
        assert_eq!(first.num_properties, second.num_properties);
        assert_eq!(first.properties, second.properties, "lazy OnceLock must return stable pointer");
        let props = list(first.properties, first.num_properties);
        let mut plan_id = None;
        let mut floats = HashMap::new();
        for prop in props {
            let key = string(prop.name, prop.name_size);
            assert_ne!(
                key,
                crate::plan::COST_ANALYSIS_KEY,
                "cost_analysis must not eagerly build/base64-encode full rime.memory_plan"
            );
            if key == crate::plan::PLAN_ID_COST_ANALYSIS_KEY {
                assert_eq!(prop.type_, PJRT_NamedValue_kString);
                // SAFETY: `type_` was just checked to be `PJRT_NamedValue_kString`.
                plan_id = Some(string(unsafe { prop.value.string_value }, prop.value_size));
            } else {
                assert_eq!(prop.type_, PJRT_NamedValue_kFloat, "unexpected non-float property `{key}`");
                // SAFETY: `type_` was just checked to be `PJRT_NamedValue_kFloat`.
                floats.insert(key, unsafe { prop.value.float_value });
            }
        }
        (plan_id.expect("cost_analysis must carry rime.memory_plan_id"), floats)
    };
    let read_plan = |executable: *mut PJRT_Executable| -> (String, crate::plan::Plan) {
        let (plan_id, floats) = read_cost(executable);
        assert_eq!(floats.get(crate::plan::FLOPS_KEY), Some(&0.0));
        assert_eq!(floats.get(crate::plan::HARDWARE_FLOPS_KEY), Some(&0.0));
        assert_eq!(floats.get(crate::plan::MODEL_FLOPS_KEY), Some(&0.0));
        assert_eq!(floats.get(crate::plan::BOUNDED_FLOPS_KEY), Some(&0.0));
        assert_eq!(floats.get(crate::plan::UNSIZED_LAUNCHES_KEY), Some(&0.0));
        let plan = fetch_live_plan(&plan_id).expect("live executable must resolve via memory_plan_bytes");
        (plan_id, plan)
    };

    // 1. Live compiled executable.
    let client = open();
    let (live_exec, live_loaded) = add_one(client);
    let fp_args = get!(LoadedExecutable_Fingerprint(PJRT_LoadedExecutable_Fingerprint_Args {
        executable: live_loaded,
    }));
    let live_fp = string(fp_args.executable_fingerprint, fp_args.executable_fingerprint_size);
    let (live_id, live_plan) = read_plan(live_exec);
    assert_ne!(live_id, live_fp, "executable plan_id must be executable-specific");
    assert_eq!(
        fetch_live_plan(&live_fp),
        Some(live_plan.clone()),
        "unambiguous single live executable must resolve directly by fingerprint"
    );
    assert_eq!(live_plan.format, crate::plan::FORMAT);
    assert!(!live_plan.tensors.is_empty());

    // 2. Serialize and compare against offline `plan::of_serialized` + `plan::plan` JSON rendering.
    let ser = get!(Executable_Serialize(PJRT_Executable_Serialize_Args { executable: live_exec }));
    let bytes = list(ser.serialized_bytes.cast::<u8>(), ser.serialized_bytes_size).to_vec();
    // SAFETY: returned by `Executable_Serialize` and released once here.
    unsafe { ser.serialized_executable_deleter.expect("deleter")(ser.serialized_executable) };
    let from_bytes = crate::plan::of_serialized(&bytes).expect("plan from serialized bytes");
    assert_eq!(live_plan, from_bytes);
    assert_eq!(crate::plan::json(&live_plan), crate::plan::plan(&bytes).expect("json plan"));

    // 3. Cache-hit deserialized executable (`Executable_DeserializeAndLoad`).
    let cached_loaded = get!(Executable_DeserializeAndLoad(PJRT_Executable_DeserializeAndLoad_Args {
        client,
        serialized_executable: bytes.as_ptr().cast(),
        serialized_executable_size: bytes.len(),
    }))
    .loaded_executable;
    let cached_exec = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
        loaded_executable: cached_loaded,
    }))
    .executable;
    let (cached_id, cached_plan) = read_plan(cached_exec);
    assert_ne!(cached_id, live_id, "distinct live handles must receive distinct plan IDs");
    assert_eq!(cached_plan, live_plan);
    assert!(
        fetch_live_plan(&live_fp).is_none(),
        "ambiguous fingerprint with two live handles must return None so callers fall through to plan_id"
    );
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: cached_exec }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: cached_loaded }));
    assert!(fetch_live_plan(&cached_id).is_none());
    assert_eq!(
        fetch_live_plan(&live_fp),
        Some(live_plan.clone()),
        "once duplicate handle drops, remaining live handle resolves cleanly by fingerprint again"
    );
    assert!(
        fetch_live_plan(&live_id).is_some(),
        "destroying duplicate cached handle must keep live handle registered"
    );
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: live_exec }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: live_loaded }));
    assert!(
        fetch_live_plan(&live_id).is_none() && fetch_live_plan(&live_fp).is_none(),
        "destroying all handles for an executable must unregister its live memory plan"
    );

    // 4. Offline compile-only executable (`TopologyDescription_Create` + `PJRT_Compile`), plus
    //    disambiguation of two concurrent executables sharing one fingerprint with distinct origins.
    let topo_name = "offline_host:2";
    let topo = get!(TopologyDescription_Create(PJRT_TopologyDescription_Create_Args {
        topology_name: topo_name.as_ptr().cast(),
        topology_name_size: topo_name.len(),
    }))
    .topology;
    let program = mlir_program(include_str!("../../tests/fixtures/add_one.generic.mlir"));
    let offline_exec = get!(Compile(PJRT_Compile_Args {
        topology: topo,
        program: &raw const program,
    }))
    .executable;
    let (offline_id, offline_plan) = read_plan(offline_exec);
    assert_eq!(offline_plan, live_plan);

    let mlir_with_origin = |tag: &str| {
        format!(
            r#""builtin.module"() ({{
              "func.func"() <{{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}}> ({{
                ^bb0(%x: tensor<4xf32>):
                %y = "stablehlo.add"(%x, %x) {{mhlo.frontend_attributes = {{checkpoint_name.0.{tag} = ""}}}} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                "func.return"(%y) : (tensor<4xf32>) -> ()
              }}) : () -> ()
            }}) : () -> ()"#
        )
    };
    let src_a = mlir_with_origin("alpha_ckpt");
    let src_b = mlir_with_origin("beta_ckpt");
    let prog_a = mlir_program(&src_a);
    let prog_b = mlir_program(&src_b);
    let exec_a = get!(Compile(PJRT_Compile_Args { topology: topo, program: &raw const prog_a })).executable;
    let exec_b = get!(Compile(PJRT_Compile_Args { topology: topo, program: &raw const prog_b })).executable;
    let (id_a, plan_a) = read_plan(exec_a);
    let (id_b, plan_b) = read_plan(exec_b);
    assert_ne!(id_a, id_b);
    let fp_a = id_a.split_once(':').expect("plan id format").1;
    let fp_b = id_b.split_once(':').expect("plan id format").1;
    assert_eq!(fp_a, fp_b, "origin-only difference shares fingerprint");
    assert!(fetch_live_plan(fp_a).is_none(), "ambiguous shared fingerprint must not guess between plans");
    let names_of = |p: &crate::plan::Plan| -> Vec<String> {
        p.tensors.iter().flat_map(|t| t.lifetimes.iter().flat_map(|l| l.origin.names.clone())).collect()
    };
    assert!(names_of(&plan_a).contains(&"alpha_ckpt".to_owned()) && !names_of(&plan_a).contains(&"beta_ckpt".to_owned()));
    assert!(names_of(&plan_b).contains(&"beta_ckpt".to_owned()) && !names_of(&plan_b).contains(&"alpha_ckpt".to_owned()));
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: exec_a }));
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: exec_b }));
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: offline_exec }));
    assert!(fetch_live_plan(&offline_id).is_none());

    // 5. Zero-tensor executable produces an empty MemoryPlan, not an error.
    let empty_prog = mlir_program(
        r#""builtin.module"() ({
        "func.func"() <{function_type = () -> (), sym_name = "main"}> ({
            "func.return"() : () -> ()
        }) : () -> ()
    }) : () -> ()"#,
    );
    let empty_exec = get!(Compile(PJRT_Compile_Args {
        topology: topo,
        program: &raw const empty_prog,
    }))
    .executable;
    let (empty_id, empty_plan) = read_plan(empty_exec);
    assert_eq!(empty_plan.format, crate::plan::FORMAT);
    assert_eq!(empty_plan.temporary_bytes, 0);
    assert!(empty_plan.tensors.is_empty());
    assert!(empty_plan.steps.is_empty());
    assert!(empty_plan.loops.is_empty());
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: empty_exec }));
    assert!(fetch_live_plan(&empty_id).is_none());
    get!(TopologyDescription_Destroy(PJRT_TopologyDescription_Destroy_Args { topology: topo }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn device_description_exposes_memory_bytes_attribute_when_target_states_memory() {
    struct OfflineCudaPlugin;
    impl Plugin for OfflineCudaPlugin {
        fn open(_: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
            Err(Error::unimplemented("offline only"))
        }
        fn topology(name: &str, options: &[(String, Value)]) -> Result<TopologyInfo, Error> {
            Ok(TopologyInfo {
                name: "rime_cuda".into(),
                version: "rime offline cuda".into(),
                target: Target::cuda_offline(name, options)?,
            })
        }
    }
    static CUDA_API: Api = api::<OfflineCudaPlugin>();

    let read_attrs = |topo: *mut PJRT_TopologyDescription| -> HashMap<String, (PJRT_NamedValue_Type, i64, String)> {
        // SAFETY: zero-initialized C-ABI structs with valid `struct_size` and non-null topology.
        unsafe {
            let mut devs: PJRT_TopologyDescription_GetDeviceDescriptions_Args = std::mem::zeroed();
            devs.struct_size = size_of::<PJRT_TopologyDescription_GetDeviceDescriptions_Args>();
            devs.topology = topo;
            assert_eq!(outcome(CUDA_API.0.TopologyDescription_GetDeviceDescriptions.unwrap()(&raw mut devs)), Ok(()));
            let desc = list(devs.descriptions, devs.num_descriptions)[0];
            let mut attr_args: PJRT_DeviceDescription_Attributes_Args = std::mem::zeroed();
            attr_args.struct_size = size_of::<PJRT_DeviceDescription_Attributes_Args>();
            attr_args.device_description = desc;
            assert_eq!(outcome(CUDA_API.0.DeviceDescription_Attributes.unwrap()(&raw mut attr_args)), Ok(()));
            let mut out = HashMap::new();
            for prop in list(attr_args.attributes, attr_args.num_attributes) {
                let key = string(prop.name, prop.name_size);
                let (i, s) = if prop.type_ == PJRT_NamedValue_kInt64 {
                    (prop.value.int64_value, String::new())
                } else if prop.type_ == PJRT_NamedValue_kString {
                    (0, string(prop.value.string_value, prop.value_size))
                } else {
                    (0, String::new())
                };
                out.insert(key, (prop.type_, i, s));
            }
            out
        }
    };

    let create_topo = |spec: &str, mem: Option<i64>| -> *mut PJRT_TopologyDescription {
        let mut opts = Vec::new();
        if let Some(bytes) = mem {
            opts.push(PJRT_NamedValue {
                struct_size: PJRT_NamedValue::SIZE,
                extension_start: null_mut(),
                name: b"memory_bytes".as_ptr().cast(),
                name_size: b"memory_bytes".len(),
                type_: PJRT_NamedValue_kInt64,
                value: PJRT_NamedValue_Value { int64_value: bytes },
                value_size: 1,
            });
        }
        // SAFETY: valid C-ABI args with live slices for the call duration.
        unsafe {
            let mut args: PJRT_TopologyDescription_Create_Args = std::mem::zeroed();
            args.struct_size = size_of::<PJRT_TopologyDescription_Create_Args>();
            args.topology_name = spec.as_ptr().cast();
            args.topology_name_size = spec.len();
            args.create_options = opts.as_ptr();
            args.num_options = opts.len();
            assert_eq!(outcome(CUDA_API.0.TopologyDescription_Create.unwrap()(&raw mut args)), Ok(()));
            args.topology
        }
    };

    let destroy_topo = |topo: *mut PJRT_TopologyDescription| unsafe {
        let mut args: PJRT_TopologyDescription_Destroy_Args = std::mem::zeroed();
        args.struct_size = size_of::<PJRT_TopologyDescription_Destroy_Args>();
        args.topology = topo;
        assert_eq!(outcome(CUDA_API.0.TopologyDescription_Destroy.unwrap()(&raw mut args)), Ok(()));
    };

    // 1. Explicit `memory_bytes` option surfaces as int64 attribute and survives serialize/deserialize.
    let explicit_bytes: i64 = 192 * (1 << 30);
    let topo = create_topo("h100:1", Some(explicit_bytes));
    let attrs = read_attrs(topo);
    assert_eq!(attrs.get("compute_capability").map(|v| v.2.as_str()), Some("9.0"));
    assert!(attrs.get("core_count").is_some_and(|v| v.0 == PJRT_NamedValue_kInt64 && v.1 > 0));
    assert_eq!(attrs.get("memory_bytes").map(|v| (v.0, v.1)), Some((PJRT_NamedValue_kInt64, explicit_bytes)));

    // SAFETY: valid C-ABI serialize + deserialize round-trip.
    let topo2 = unsafe {
        let mut ser: PJRT_TopologyDescription_Serialize_Args = std::mem::zeroed();
        ser.struct_size = size_of::<PJRT_TopologyDescription_Serialize_Args>();
        ser.topology = topo;
        assert_eq!(outcome(CUDA_API.0.TopologyDescription_Serialize.unwrap()(&raw mut ser)), Ok(()));
        let bytes = list(ser.serialized_bytes.cast::<u8>(), ser.serialized_bytes_size).to_vec();
        ser.serialized_topology_deleter.expect("deleter")(ser.serialized_topology);
        let mut des: PJRT_TopologyDescription_Deserialize_Args = std::mem::zeroed();
        des.struct_size = size_of::<PJRT_TopologyDescription_Deserialize_Args>();
        des.serialized_topology = bytes.as_ptr().cast();
        des.serialized_topology_size = bytes.len();
        assert_eq!(outcome(CUDA_API.0.TopologyDescription_Deserialize.unwrap()(&raw mut des)), Ok(()));
        des.topology
    };
    let attrs2 = read_attrs(topo2);
    assert_eq!(attrs2.get("memory_bytes").map(|v| (v.0, v.1)), Some((PJRT_NamedValue_kInt64, explicit_bytes)));
    destroy_topo(topo2);
    destroy_topo(topo);

    // 2. Catalog default memory populates `memory_bytes` even without explicit option.
    let catalog_topo = create_topo("h100:1", None);
    let catalog_attrs = read_attrs(catalog_topo);
    assert!(catalog_attrs.get("memory_bytes").is_some_and(|v| v.0 == PJRT_NamedValue_kInt64 && v.1 > 0));
    destroy_topo(catalog_topo);

    // 3. Clearing memory (`memory_bytes = 0` -> `Target.memory = None`) omits `memory_bytes`.
    let no_mem_topo = create_topo("h100:1", Some(0));
    let no_mem_attrs = read_attrs(no_mem_topo);
    assert!(!no_mem_attrs.contains_key("memory_bytes"));
    destroy_topo(no_mem_topo);

    // 4. Bare generation names (`sm90`, `sm100`, `sm103`, `sm86`) and explicit `sm_90a` resolve
    //    to accelerated/valid targets with catalog memory, while explicit `sm_90` never promotes.
    for (spec, want_cc) in [("sm90", "9.0"), ("sm100", "10.0"), ("sm103", "10.3"), ("sm86", "8.6"), ("sm_90a", "9.0")] {
        let t = create_topo(spec, None);
        let a = read_attrs(t);
        assert_eq!(a.get("compute_capability").map(|v| v.2.as_str()), Some(want_cc), "{spec}");
        assert!(a.get("memory_bytes").is_some_and(|v| v.0 == PJRT_NamedValue_kInt64 && v.1 > 0), "{spec}");
        destroy_topo(t);
    }
    let err = Target::cuda_offline("sm_90", &[]).expect_err("explicit sm_90 must not silently promote to sm_90a");
    assert_eq!(err.code, crate::Code::InvalidArgument);
}

fn int_opt(name: &'static str, value: i64) -> PJRT_NamedValue {
    PJRT_NamedValue {
        struct_size: size_of::<PJRT_NamedValue>(),
        extension_start: null_mut(),
        name: name.as_ptr().cast(),
        name_size: name.len(),
        type_: PJRT_NamedValue_kInt64,
        value: PJRT_NamedValue_Value { int64_value: value },
        value_size: 1,
    }
}

#[test]
fn multi_process_c_abi_guards_callbacks_and_process_info_struct_size() {
    let client = open();
    let mut bad_small: PJRT_ProcessInfo = unsafe { std::mem::zeroed() };
    bad_small.struct_size = PJRT_ProcessInfo::SIZE - 1;
    let (_, small_err) = ask!(Client_UpdateGlobalProcessInfo(PJRT_Client_UpdateGlobalProcessInfo_Args {
        client,
        process_infos: &raw mut bad_small,
        num_process_infos: 1,
    }));
    assert_eq!(small_err.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

    let mut bad_large: PJRT_ProcessInfo = unsafe { std::mem::zeroed() };
    bad_large.struct_size = size_of::<PJRT_ProcessInfo>() + 8;
    let (_, large_err) = ask!(Client_UpdateGlobalProcessInfo(PJRT_Client_UpdateGlobalProcessInfo_Args {
        client,
        process_infos: &raw mut bad_large,
        num_process_infos: 1,
    }));
    assert_eq!(large_err.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

    let mut good = [
        PJRT_ProcessInfo {
            struct_size: size_of::<PJRT_ProcessInfo>(),
            task_id: 0,
            incarnation_id: 1,
            state: PJRT_ProcessState_kConnected,
            error_code: 0,
            error_message: null(),
            error_message_size: 0,
        },
        PJRT_ProcessInfo {
            struct_size: size_of::<PJRT_ProcessInfo>(),
            task_id: 1,
            incarnation_id: 0,
            state: PJRT_ProcessState_kDisconnected,
            error_code: 0,
            error_message: null(),
            error_message_size: 0,
        },
    ];
    get!(Client_UpdateGlobalProcessInfo(PJRT_Client_UpdateGlobalProcessInfo_Args {
        client,
        process_infos: good.as_mut_ptr(),
        num_process_infos: good.len(),
    }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));

    // Multi-process client creation without KV callbacks fails cleanly with InvalidArgument.
    let numbers = [3i64, 1];
    let opts = [
        PJRT_NamedValue {
            struct_size: size_of::<PJRT_NamedValue>(),
            extension_start: null_mut(),
            name: b"text".as_ptr().cast(),
            name_size: 4,
            type_: PJRT_NamedValue_kString,
            value: PJRT_NamedValue_Value { string_value: c"a b".as_ptr() },
            value_size: 3,
        },
        PJRT_NamedValue {
            struct_size: size_of::<PJRT_NamedValue>(),
            extension_start: null_mut(),
            name: b"list".as_ptr().cast(),
            name_size: 4,
            type_: PJRT_NamedValue_kInt64List,
            value: PJRT_NamedValue_Value { int64_array_value: numbers.as_ptr() },
            value_size: 2,
        },
        PJRT_NamedValue {
            struct_size: size_of::<PJRT_NamedValue>(),
            extension_start: null_mut(),
            name: b"flag".as_ptr().cast(),
            name_size: 4,
            type_: PJRT_NamedValue_kBool,
            value: PJRT_NamedValue_Value { bool_value: true },
            value_size: 1,
        },
        PJRT_NamedValue {
            struct_size: size_of::<PJRT_NamedValue>(),
            extension_start: null_mut(),
            name: b"ratio".as_ptr().cast(),
            name_size: 5,
            type_: PJRT_NamedValue_kFloat,
            value: PJRT_NamedValue_Value { float_value: 0.5 },
            value_size: 1,
        },
        int_opt("node_id", 0),
        int_opt("num_nodes", 2),
    ];
    let (_, missing_kv) = ask!(Client_Create(PJRT_Client_Create_Args {
        create_options: opts.as_ptr(),
        num_options: opts.len(),
    }));
    assert_eq!(missing_kv.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
}

#[cfg(not(miri))]
#[test]
fn multi_process_c_abi_exposes_process_indices_addressable_ranks_and_zero_kv_on_replay() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct OneHost;
    impl Plugin for OneHost {
        fn open(_: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
            Ok(Box::new(Host::new(1)))
        }
    }
    static MULTI_API: Api = api::<OneHost>();

    #[derive(Default)]
    struct KvState {
        map: Mutex<HashMap<String, Vec<u8>>>,
        changed: Condvar,
        gets: AtomicUsize,
        puts: AtomicUsize,
        sealed: AtomicBool,
    }

    unsafe extern "C" fn delete_value(ptr: *mut c_char) {
        if !ptr.is_null() {
            // SAFETY: allocated with `libc::malloc` by `kv_get` and released once by PJRT.
            unsafe { libc::free(ptr.cast()) };
        }
    }

    unsafe extern "C" fn kv_put(args: *mut PJRT_KeyValuePutCallback_Args) -> *mut PJRT_Error {
        // SAFETY: test owns `KvState` for the duration of `thread::scope`.
        unsafe {
            let state = &*(*args).user_arg.cast::<KvState>();
            assert!(!state.sealed.load(Ordering::Acquire), "unexpected KV put after Client_Create");
            state.puts.fetch_add(1, Ordering::AcqRel);
            let key = text((*args).key, (*args).key_size).expect("utf8 key");
            let val = elements((*args).value.cast::<u8>(), (*args).value_size).expect("val").to_vec();
            state.map.lock().unwrap().insert(key, val);
            state.changed.notify_all();
            null_mut()
        }
    }

    unsafe extern "C" fn kv_get(args: *mut PJRT_KeyValueGetCallback_Args) -> *mut PJRT_Error {
        // SAFETY: test owns `KvState` for the duration of `thread::scope`.
        unsafe {
            let state = &*(*args).user_arg.cast::<KvState>();
            assert!(!state.sealed.load(Ordering::Acquire), "unexpected KV get after Client_Create");
            state.gets.fetch_add(1, Ordering::AcqRel);
            let key = text((*args).key, (*args).key_size).expect("utf8 key");
            let guard = state.changed.wait_while(state.map.lock().unwrap(), |m| !m.contains_key(&key)).unwrap();
            let val = &guard[&key];
            let buf = libc::malloc(val.len().max(1)).cast::<u8>();
            assert!(!buf.is_null());
            if !val.is_empty() {
                ptr::copy_nonoverlapping(val.as_ptr(), buf, val.len());
            }
            (*args).value = buf.cast();
            (*args).value_size = val.len();
            (*args).value_deleter_callback = Some(delete_value);
            null_mut()
        }
    }

    let kv = KvState::default();
    let created = std::sync::Barrier::new(2);
    let mlir = r#""builtin.module"() ({
      "sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}> : () -> ()
      "func.func"() <{sym_name = "main", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
      ^bb0(%x: tensor<2xf32>):
        %y = "sdy.manual_computation"(%x) <{
          in_shardings = #sdy.sharding_per_value<[<@m, [{"d"}]>]>,
          manual_axes = #sdy<manual_axes{"d"}>,
          out_shardings = #sdy.sharding_per_value<[<@m, [{"d"}]>]>}> ({
        ^bb0(%a: tensor<1xf32>):
          %s = "stablehlo.all_reduce"(%a) <{
            channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
            replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
            use_global_device_ids
          }> ({
          ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
            %sum = "stablehlo.add"(%lhs, %rhs) : (tensor<f32>, tensor<f32>) -> tensor<f32>
            "stablehlo.return"(%sum) : (tensor<f32>) -> ()
          }) : (tensor<1xf32>) -> tensor<1xf32>
          "sdy.return"(%s) : (tensor<1xf32>) -> ()
        }) : (tensor<2xf32>) -> tensor<2xf32>
        "func.return"(%y) : (tensor<2xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let compile_opts = [0x1a_u8, 7, 0x28, 2, 0x60, 1, 0x90, 1, 1];

    std::thread::scope(|scope| {
        let workers = [0i32, 1].map(|process| {
            let kv_ref = &kv;
            let barrier = &created;
            scope.spawn(move || unsafe {
                let opts = [int_opt("node_id", i64::from(process)), int_opt("num_nodes", 2)];
                let kv_ptr = std::ptr::from_ref(kv_ref).cast_mut().cast::<c_void>();
                let mut create: PJRT_Client_Create_Args = std::mem::zeroed();
                create.struct_size = size_of::<PJRT_Client_Create_Args>();
                create.create_options = opts.as_ptr();
                create.num_options = opts.len();
                create.kv_get_callback = Some(kv_get);
                create.kv_get_user_arg = kv_ptr;
                create.kv_put_callback = Some(kv_put);
                create.kv_put_user_arg = kv_ptr;
                assert_eq!(outcome(MULTI_API.0.Client_Create.unwrap()(&raw mut create)), Ok(()));
                let client = create.client;

                // Seal the KV store once both processes finish Client_Create so any KV traffic
                // during compile, execute, or replay fails immediately.
                barrier.wait();
                if process == 0 {
                    kv_ref.sealed.store(true, Ordering::Release);
                }
                barrier.wait();
                let gets_at_create = kv_ref.gets.load(Ordering::Acquire);
                let puts_at_create = kv_ref.puts.load(Ordering::Acquire);
                assert!(gets_at_create > 0 && puts_at_create > 0);

                // Verify process index, global devices, per-device process indices, and addressable rank.
                let mut pidx: PJRT_Client_ProcessIndex_Args = std::mem::zeroed();
                pidx.struct_size = size_of::<PJRT_Client_ProcessIndex_Args>();
                pidx.client = client;
                assert_eq!(outcome(MULTI_API.0.Client_ProcessIndex.unwrap()(&raw mut pidx)), Ok(()));
                assert_eq!(pidx.process_index, process);

                let mut devs: PJRT_Client_Devices_Args = std::mem::zeroed();
                devs.struct_size = size_of::<PJRT_Client_Devices_Args>();
                devs.client = client;
                assert_eq!(outcome(MULTI_API.0.Client_Devices.unwrap()(&raw mut devs)), Ok(()));
                let global = list(devs.devices, devs.num_devices);
                assert_eq!(global.len(), 2);

                let mut seen_procs = Vec::new();
                for &dev in global {
                    let mut gd: PJRT_Device_GetDescription_Args = std::mem::zeroed();
                    gd.struct_size = size_of::<PJRT_Device_GetDescription_Args>();
                    gd.device = dev;
                    assert_eq!(outcome(MULTI_API.0.Device_GetDescription.unwrap()(&raw mut gd)), Ok(()));
                    let mut dp: PJRT_DeviceDescription_ProcessIndex_Args = std::mem::zeroed();
                    dp.struct_size = size_of::<PJRT_DeviceDescription_ProcessIndex_Args>();
                    dp.device_description = gd.device_description;
                    assert_eq!(outcome(MULTI_API.0.DeviceDescription_ProcessIndex.unwrap()(&raw mut dp)), Ok(()));
                    seen_procs.push(dp.process_index);

                    let mut addr: PJRT_Device_IsAddressable_Args = std::mem::zeroed();
                    addr.struct_size = size_of::<PJRT_Device_IsAddressable_Args>();
                    addr.device = dev;
                    assert_eq!(outcome(MULTI_API.0.Device_IsAddressable.unwrap()(&raw mut addr)), Ok(()));
                    assert_eq!(addr.is_addressable, dp.process_index == process);

                    let mut lhid: PJRT_Device_LocalHardwareId_Args = std::mem::zeroed();
                    lhid.struct_size = size_of::<PJRT_Device_LocalHardwareId_Args>();
                    lhid.device = dev;
                    assert_eq!(outcome(MULTI_API.0.Device_LocalHardwareId.unwrap()(&raw mut lhid)), Ok(()));
                    assert_eq!(lhid.local_hardware_id, if dp.process_index == process { 0 } else { -1 });
                }
                assert_eq!(seen_procs, [0, 1]);

                let mut local_devs: PJRT_Client_AddressableDevices_Args = std::mem::zeroed();
                local_devs.struct_size = size_of::<PJRT_Client_AddressableDevices_Args>();
                local_devs.client = client;
                assert_eq!(outcome(MULTI_API.0.Client_AddressableDevices.unwrap()(&raw mut local_devs)), Ok(()));
                let addressable = list(local_devs.addressable_devices, local_devs.num_addressable_devices);
                assert_eq!(addressable, &[global[process as usize]]);

                // Compile and execute twice (initial + replay) across processes with KV sealed.
                let mut prog = PJRT_Program {
                    struct_size: size_of::<PJRT_Program>(),
                    extension_start: null_mut(),
                    code: mlir.as_ptr().cast_mut().cast(),
                    code_size: mlir.len(),
                    format: c"mlir".as_ptr(),
                    format_size: 4,
                };
                let mut comp: PJRT_Client_Compile_Args = std::mem::zeroed();
                comp.struct_size = size_of::<PJRT_Client_Compile_Args>();
                comp.client = client;
                comp.program = &raw mut prog;
                comp.compile_options = compile_opts.as_ptr().cast();
                comp.compile_options_size = compile_opts.len();
                assert_eq!(outcome(MULTI_API.0.Client_Compile.unwrap()(&raw mut comp)), Ok(()));
                let exec = comp.executable;

                for step in [1.0f32, 5.0] {
                    let val = [step * (process as f32 + 1.0)];
                    let dims = [1i64];
                    let mut mk: PJRT_Client_BufferFromHostBuffer_Args = std::mem::zeroed();
                    mk.struct_size = size_of::<PJRT_Client_BufferFromHostBuffer_Args>();
                    mk.client = client;
                    mk.data = val.as_ptr().cast();
                    mk.type_ = Element::F32.code();
                    mk.dims = dims.as_ptr();
                    mk.num_dims = 1;
                    mk.device = addressable[0];
                    assert_eq!(outcome(MULTI_API.0.Client_BufferFromHostBuffer.unwrap()(&raw mut mk)), Ok(()));
                    let mut await_ev: PJRT_Event_Await_Args = std::mem::zeroed();
                    await_ev.struct_size = size_of::<PJRT_Event_Await_Args>();
                    await_ev.event = mk.done_with_host_buffer;
                    assert_eq!(outcome(MULTI_API.0.Event_Await.unwrap()(&raw mut await_ev)), Ok(()));
                    let mut drop_ev: PJRT_Event_Destroy_Args = std::mem::zeroed();
                    drop_ev.struct_size = size_of::<PJRT_Event_Destroy_Args>();
                    drop_ev.event = mk.done_with_host_buffer;
                    assert_eq!(outcome(MULTI_API.0.Event_Destroy.unwrap()(&raw mut drop_ev)), Ok(()));

                    let in_buf = mk.buffer;
                    let arg_list: *const *mut PJRT_Buffer = &raw const in_buf;
                    let mut out_buf: *mut PJRT_Buffer = null_mut();
                    let mut out_list = &raw mut out_buf;
                    let mut done_ev: *mut PJRT_Event = null_mut();
                    let mut exec_opts: PJRT_ExecuteOptions = std::mem::zeroed();
                    exec_opts.struct_size = size_of::<PJRT_ExecuteOptions>();
                    exec_opts.launch_id = step as i32;
                    let mut run: PJRT_LoadedExecutable_Execute_Args = std::mem::zeroed();
                    run.struct_size = size_of::<PJRT_LoadedExecutable_Execute_Args>();
                    run.executable = exec;
                    run.options = &raw mut exec_opts;
                    run.argument_lists = &raw const arg_list;
                    run.num_devices = 1;
                    run.num_args = 1;
                    run.output_lists = &raw mut out_list;
                    run.device_complete_events = &raw mut done_ev;
                    assert_eq!(outcome(MULTI_API.0.LoadedExecutable_Execute.unwrap()(&raw mut run)), Ok(()));
                    let mut w: PJRT_Event_Await_Args = std::mem::zeroed();
                    w.struct_size = size_of::<PJRT_Event_Await_Args>();
                    w.event = done_ev;
                    assert_eq!(outcome(MULTI_API.0.Event_Await.unwrap()(&raw mut w)), Ok(()));
                    let mut de: PJRT_Event_Destroy_Args = std::mem::zeroed();
                    de.struct_size = size_of::<PJRT_Event_Destroy_Args>();
                    de.event = done_ev;
                    assert_eq!(outcome(MULTI_API.0.Event_Destroy.unwrap()(&raw mut de)), Ok(()));

                    let mut got = [0.0f32];
                    let mut read: PJRT_Buffer_ToHostBuffer_Args = std::mem::zeroed();
                    read.struct_size = size_of::<PJRT_Buffer_ToHostBuffer_Args>();
                    read.src = out_buf;
                    read.dst = got.as_mut_ptr().cast();
                    read.dst_size = 4;
                    assert_eq!(outcome(MULTI_API.0.Buffer_ToHostBuffer.unwrap()(&raw mut read)), Ok(()));
                    let mut rw: PJRT_Event_Await_Args = std::mem::zeroed();
                    rw.struct_size = size_of::<PJRT_Event_Await_Args>();
                    rw.event = read.event;
                    assert_eq!(outcome(MULTI_API.0.Event_Await.unwrap()(&raw mut rw)), Ok(()));
                    let mut rde: PJRT_Event_Destroy_Args = std::mem::zeroed();
                    rde.struct_size = size_of::<PJRT_Event_Destroy_Args>();
                    rde.event = read.event;
                    assert_eq!(outcome(MULTI_API.0.Event_Destroy.unwrap()(&raw mut rde)), Ok(()));
                    assert_eq!(got[0], step * 3.0);

                    for buf in [in_buf, out_buf] {
                        let mut db: PJRT_Buffer_Destroy_Args = std::mem::zeroed();
                        db.struct_size = size_of::<PJRT_Buffer_Destroy_Args>();
                        db.buffer = buf;
                        assert_eq!(outcome(MULTI_API.0.Buffer_Destroy.unwrap()(&raw mut db)), Ok(()));
                    }
                }

                assert_eq!(kv_ref.gets.load(Ordering::Acquire), gets_at_create);
                assert_eq!(kv_ref.puts.load(Ordering::Acquire), puts_at_create);

                let mut dex: PJRT_LoadedExecutable_Destroy_Args = std::mem::zeroed();
                dex.struct_size = size_of::<PJRT_LoadedExecutable_Destroy_Args>();
                dex.executable = exec;
                assert_eq!(outcome(MULTI_API.0.LoadedExecutable_Destroy.unwrap()(&raw mut dex)), Ok(()));
                let mut dc: PJRT_Client_Destroy_Args = std::mem::zeroed();
                dc.struct_size = size_of::<PJRT_Client_Destroy_Args>();
                dc.client = client;
                assert_eq!(outcome(MULTI_API.0.Client_Destroy.unwrap()(&raw mut dc)), Ok(()));
            })
        });
        for w in workers {
            w.join().unwrap();
        }
    });
}

#[test]
fn compile_memory_refusal_carries_memory_allocation_failure_payload() {
    struct TinyCudaPlugin;
    impl Plugin for TinyCudaPlugin {
        fn open(_: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
            Err(Error::unimplemented("offline only"))
        }
        fn topology(name: &str, options: &[(String, Value)]) -> Result<TopologyInfo, Error> {
            Ok(TopologyInfo {
                name: "rime_cuda".into(),
                version: "rime offline cuda".into(),
                target: Target::cuda_offline(name, options)?,
            })
        }
    }
    static TINY_API: Api = api::<TinyCudaPlugin>();

    unsafe extern "C" fn collect_payload(
        key: *const c_char,
        key_size: usize,
        value: *const c_char,
        value_size: usize,
        user_arg: *mut c_void,
    ) {
        // SAFETY: visitor receives valid slices for this call and `user_arg` points to `Vec<(String, Vec<u8>)>`.
        unsafe {
            let out = &mut *user_arg.cast::<Vec<(String, Vec<u8>)>>();
            let key = string(key, key_size);
            let value = elements(value.cast::<u8>(), value_size).expect("payload bytes").to_vec();
            out.push((key, value));
        }
    }

    let mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<256xf32>) -> tensor<256xf32>}> ({
      ^bb0(%x: tensor<256xf32>):
        %y = "stablehlo.add"(%x, %x) : (tensor<256xf32>, tensor<256xf32>) -> tensor<256xf32>
        "func.return"(%y) : (tensor<256xf32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let mem_opt = int_opt("memory_bytes", 64);

    // SAFETY: valid C-ABI structs with matching `struct_size` and owned pointers for each call.
    unsafe {
        let mut topo_args: PJRT_TopologyDescription_Create_Args = std::mem::zeroed();
        topo_args.struct_size = size_of::<PJRT_TopologyDescription_Create_Args>();
        topo_args.topology_name = b"h100:1".as_ptr().cast();
        topo_args.topology_name_size = b"h100:1".len();
        topo_args.create_options = &raw const mem_opt;
        topo_args.num_options = 1;
        assert_eq!(outcome(TINY_API.0.TopologyDescription_Create.unwrap()(&raw mut topo_args)), Ok(()));
        let topo = topo_args.topology;

        let mut prog: PJRT_Program = std::mem::zeroed();
        prog.struct_size = size_of::<PJRT_Program>();
        prog.code = mlir.as_ptr().cast_mut().cast();
        prog.code_size = mlir.len();
        prog.format = b"mlir".as_ptr().cast();
        prog.format_size = 4;

        let mut compile_args: PJRT_Compile_Args = std::mem::zeroed();
        compile_args.struct_size = size_of::<PJRT_Compile_Args>();
        compile_args.topology = topo;
        compile_args.program = &raw const prog;
        let err = TINY_API.0.Compile.unwrap()(&raw mut compile_args);
        assert!(!err.is_null(), "compile over 64 B limit must fail");

        let mut code_args: PJRT_Error_GetCode_Args = std::mem::zeroed();
        code_args.struct_size = size_of::<PJRT_Error_GetCode_Args>();
        code_args.error = err;
        assert_eq!(outcome(TINY_API.0.Error_GetCode.unwrap()(&raw mut code_args)), Ok(()));
        assert_eq!(code_args.code, PJRT_Error_Code_RESOURCE_EXHAUSTED);

        // Both PJRT_Api::Error_ForEachPayload and PJRT_Error::vtable->for_each_payload must expose the payload.
        let mut via_api: Vec<(String, Vec<u8>)> = Vec::new();
        let mut fe_args: PJRT_Error_ForEachPayload_Args = std::mem::zeroed();
        fe_args.struct_size = size_of::<PJRT_Error_ForEachPayload_Args>();
        fe_args.error = err;
        fe_args.visitor = Some(collect_payload);
        fe_args.user_arg = (&raw mut via_api).cast();
        assert_eq!(outcome(TINY_API.0.Error_ForEachPayload.unwrap()(&raw mut fe_args)), Ok(()));

        let mut via_vtable: Vec<(String, Vec<u8>)> = Vec::new();
        let vtable = &*(*err).vtable;
        vtable.for_each_payload.unwrap()(err, Some(collect_payload), (&raw mut via_vtable).cast());

        assert_eq!(via_api, via_vtable);
        assert_eq!(via_api.len(), 1);
        assert_eq!(via_api[0].0, crate::options::MEMORY_ALLOCATION_FAILURE_KEY);
        let (device_ordinal, requested_bytes, host, allocator) =
            crate::options::read_memory_allocation_failure(&via_api[0].1).expect("valid proto");
        assert_eq!(device_ordinal, 0);
        assert!(requested_bytes >= 2048, "expected >= 2048 B for 2x tensor<256xf32>, got {requested_bytes}");
        assert!(!host);
        assert_eq!(allocator, "rime");

        // Null visitor on Error_ForEachPayload returns INVALID_ARGUMENT cleanly.
        let mut bad_fe: PJRT_Error_ForEachPayload_Args = std::mem::zeroed();
        bad_fe.struct_size = size_of::<PJRT_Error_ForEachPayload_Args>();
        bad_fe.error = err;
        assert_eq!(
            outcome(TINY_API.0.Error_ForEachPayload.unwrap()(&raw mut bad_fe)).unwrap_err().0,
            PJRT_Error_Code_INVALID_ARGUMENT
        );

        let mut de: PJRT_Error_Destroy_Args = std::mem::zeroed();
        de.struct_size = size_of::<PJRT_Error_Destroy_Args>();
        de.error = err;
        TINY_API.0.Error_Destroy.unwrap()(&raw mut de);
        let mut dt: PJRT_TopologyDescription_Destroy_Args = std::mem::zeroed();
        dt.struct_size = size_of::<PJRT_TopologyDescription_Destroy_Args>();
        dt.topology = topo;
        assert_eq!(outcome(TINY_API.0.TopologyDescription_Destroy.unwrap()(&raw mut dt)), Ok(()));
    }

    // Multi-host assigned-device ordinal selection:
    // - process 1 with owners [p0:0, p1:0] and partitions=1 default selects device 0 (remote) -> ordinal -1;
    // - process 0 with explicit remote device [1] -> ordinal -1;
    // - process 1 with partitions=2 default selects [0, 1] -> local device 1 has ordinal 0.
    let prog = crate::program::Program::read(mlir.as_bytes()).expect("valid mlir");
    let owners = vec![
        crate::cluster::Location { process: 0, ordinal: 0, partition: 0 },
        crate::cluster::Location { process: 1, ordinal: 0, partition: 1 },
    ];
    let make_target = |process: i32| {
        let mut t = Target::cuda_offline("h100:2", &[("memory_bytes".into(), Value::Integer(64))]).unwrap();
        t.topology = crate::cluster::Topology::with_owners(process, owners.clone());
        t
    };
    let check_ord = |target: &Target, opts: &crate::options::Options, want_ord: i64| {
        let err = crate::compile::compile(prog.clone(), opts, target).unwrap_err();
        assert_eq!(err.code, Code::ResourceExhausted);
        assert_eq!(err.payloads.len(), 1);
        assert_eq!(err.payloads[0].0, crate::options::MEMORY_ALLOCATION_FAILURE_KEY);
        let (ord, req, host, alloc) = crate::options::read_memory_allocation_failure(&err.payloads[0].1).unwrap();
        assert_eq!((ord, host, alloc.as_str()), (want_ord, false, "rime"));
        assert!(req >= 2048);
    };
    check_ord(&make_target(1), &crate::options::Options::default(), -1);
    check_ord(&make_target(0), &crate::options::Options { devices: vec![1], ..crate::options::Options::default() }, -1);
    check_ord(&make_target(1), &crate::options::Options { devices: vec![1], ..crate::options::Options::default() }, 0);

    // Per-device memory limits survive topology serialization round trip and select per-device memory_of.
    let mut asym = Target::cuda_offline("h100:2", &[("memory_bytes".into(), Value::Integer(1024))]).unwrap();
    asym.device_memory.insert(0, 1024);
    asym.device_memory.insert(1, 8192);
    let bytes = crate::serial::write_topology("rime_cuda", "test", &asym).expect("serialize asym topology");
    let (_, _, back) = crate::serial::read_topology(&bytes).expect("deserialize asym topology");
    assert_eq!(back.memory_of(0), Some(1024));
    assert_eq!(back.memory_of(1), Some(8192));
    assert_eq!(back.memory_for(&[1]), (Some(8192), 1));
    assert_eq!(back.memory_for(&[0, 1]), (Some(1024), 0));
}
