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

fn strided_layout(strides: &[i64]) -> PJRT_Buffer_MemoryLayout {
    PJRT_Buffer_MemoryLayout {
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
    }
}

#[test]
fn broadcast_literal_reads_may_share_source_bytes() {
    let client = open();
    let mems = get!(Client_AddressableMemories(PJRT_Client_AddressableMemories_Args { client }));
    let dims = [2i64, 3];
    let mut shape = PJRT_ShapeSpec {
        struct_size: size_of::<PJRT_ShapeSpec>(), extension_start: null_mut(),
        element_type: Element::F32.code(), dims: dims.as_ptr(), num_dims: dims.len(),
    };
    let transfer_manager = get!(Client_CreateBuffersForAsyncHostToDevice(
        PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
            client, shape_specs: &raw mut shape, num_shape_specs: 1,
            memory: list(mems.addressable_memories, mems.num_addressable_memories)[0],
        }
    )).transfer_manager;
    let buffer = get!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args { transfer_manager, buffer_index: 0 }
    )).buffer_out;
    let row = [1.0f32, 2.0, 3.0];
    let mut layout = strided_layout(&[0, 4]);
    let event = get!(AsyncHostToDeviceTransferManager_TransferLiteral(
        PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args {
            transfer_manager, buffer_index: 0, data: row.as_ptr().cast(),
            shape_dims: dims.as_ptr(), shape_num_dims: dims.len(),
            shape_element_type: Element::F32.code(), shape_layout: &raw mut layout,
        }
    )).done_with_h2d_transfer;
    get!(Event_Await(PJRT_Event_Await_Args { event }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event }));
    assert_eq!(values(buffer), row.repeat(2));
    let (_, bad) = ask!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
        src: buffer, host_layout: &raw mut layout,
    }));
    assert_eq!(bad.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
    get!(AsyncHostToDeviceTransferManager_Destroy(
        PJRT_AsyncHostToDeviceTransferManager_Destroy_Args { transfer_manager }
    ));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn padded_stride_exports_retain_the_raw_span_and_diagnose_unrepresentable_xla_layouts() {
    let client = open();
    let devs = get!(Client_Devices(PJRT_Client_Devices_Args { client }));
    let device = list(devs.devices, devs.num_devices)[0];
    let dims = [2i64, 3];
    let strides = [16i64, 4];
    let mut layout = strided_layout(&strides);
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let upload = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client, device, data: data.as_ptr().cast(), type_: Element::F32.code(),
        dims: dims.as_ptr(), num_dims: dims.len(), device_layout: &raw mut layout,
    }));
    let buffer = upload.buffer;
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: upload.done_with_host_buffer }));
    assert_eq!(get!(Buffer_OnDeviceSizeInBytes(PJRT_Buffer_OnDeviceSizeInBytes_Args { buffer })).on_device_size_in_bytes, 28);
    let raw = get!(Buffer_GetMemoryLayout(PJRT_Buffer_GetMemoryLayout_Args { buffer })).layout;
    assert_eq!(raw.type_, PJRT_Buffer_MemoryLayout_Type_Strides);
    // SAFETY: the raw strides belong to the live buffer. The extension
    // and its registration have the lifetime of the static API.
    unsafe {
        let declared = raw.value.strides;
        assert_eq!(list(declared.byte_strides, declared.num_byte_strides), strides);
        let ext = &*find_ext(API.0.extension_start, PJRT_Extension_Type_Layouts).cast::<PJRT_Layouts_Extension>();
        let mut args = PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args {
            struct_size: size_of::<PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args>(),
            extension_start: null_mut(), buffer, layout: null_mut(),
        };
        let status = outcome(ext.PJRT_Layouts_PJRT_Buffer_MemoryLayout.unwrap()(&raw mut args));
        assert_eq!(status.unwrap_err().0, PJRT_Error_Code_UNIMPLEMENTED);
    }
    let topology = get!(Client_TopologyDescription(PJRT_Client_TopologyDescription_Args { client })).topology;
    let (_, status) = ask!(TopologyDescription_MakeCanonicalShapeForMemorySpace(
        PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
            topology, dims: dims.as_ptr(), num_dims: dims.len(), element_type: Element::F32.code(),
            memory_space_kind_id: Space::Device as c_int, layout: &raw mut layout,
        }
    ));
    assert_eq!(status.unwrap_err().0, PJRT_Error_Code_UNIMPLEMENTED);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn canonical_shape_retains_the_tiled_allocation() {
    let client = open();
    let topology = get!(Client_TopologyDescription(PJRT_Client_TopologyDescription_Args { client })).topology;
    let dims = [2i64, 3];
    let mut layout = tiled_memory_layout(&[1, 0]);
    let tile = [1i64, 2];
    let ranks = [tile.len()];
    // SAFETY: tiled_memory_layout initialized this member.
    let tiled = unsafe { &mut layout.value.tiled };
    tiled.tile_dims = tile.as_ptr();
    tiled.tile_dim_sizes = ranks.as_ptr();
    tiled.num_tiles = 1;
    let shape = get!(TopologyDescription_MakeCanonicalShapeForMemorySpace(
        PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
            topology, dims: dims.as_ptr(), num_dims: dims.len(), element_type: Element::F32.code(),
            memory_space_kind_id: Space::Device as c_int, layout: &raw mut layout,
        }
    ));
    let mut options = Vec::new();
    let bytes = list(shape.serialized_shape.cast::<u8>(), shape.serialized_shape_size);
    crate::options::write_bytes_field(&mut options, 1, bytes);
    // SAFETY: the serialization was copied before invoking its deleter.
    unsafe { shape.serialized_shape_deleter.unwrap()(shape.serialized_shape) };
    let decoded = crate::options::Options::read(&options).unwrap();
    let tensor = Shape { element: Element::F32, dims: vec![2, 3] };
    let stored = decoded.argument_layouts[0].resolve(&tensor).unwrap();
    assert_eq!(stored.bytes(&tensor), 32);
    assert_eq!(stored.tile_dims, tile);
    assert_eq!(stored.tile_sizes, ranks);
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

fn tiled_memory_layout(m2m: &[i64]) -> PJRT_Buffer_MemoryLayout {
    PJRT_Buffer_MemoryLayout {
        struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
        extension_start: null_mut(),
        value: PJRT_Buffer_MemoryLayout_Value {
            tiled: PJRT_Buffer_MemoryLayout_Tiled {
                struct_size: size_of::<PJRT_Buffer_MemoryLayout_Tiled>(),
                extension_start: null_mut(),
                minor_to_major: m2m.as_ptr(),
                minor_to_major_size: m2m.len(),
                tile_dims: null(),
                tile_dim_sizes: null(),
                num_tiles: 0,
            },
        },
        type_: PJRT_Buffer_MemoryLayout_Type_Tiled,
    }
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

fn mlir_program_bytes(code: &[u8]) -> PJRT_Program {
    PJRT_Program {
        struct_size: size_of::<PJRT_Program>(),
        extension_start: null_mut(),
        code: code.as_ptr().cast_mut().cast(),
        code_size: code.len(),
        format: c"mlir".as_ptr(),
        format_size: 4,
    }
}

fn mlir_program(code: &str) -> PJRT_Program {
    mlir_program_bytes(code.as_bytes())
}

#[test]
fn portable_stablehlo_is_the_same_program_online_and_offline() {
    let client = open();
    let topology = get!(Client_TopologyDescription(PJRT_Client_TopologyDescription_Args { client })).topology;
    let code = include_bytes!("../../tests/fixtures/add_one.1.27.3.plain.mlirbc");
    for name in [c"mlir", c"stablehlo", c"vhlo"] {
        let mut program = mlir_program_bytes(code);
        program.format = name.as_ptr();
        program.format_size = name.to_bytes().len();
        let loaded = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const program })).executable;
        let live = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
            loaded_executable: loaded,
        })).executable;
        let offline = get!(Compile(PJRT_Compile_Args { topology, program: &raw const program })).executable;
        let mut fingerprints = Vec::new();
        for executable in [offline, live] {
            let fp = get!(Executable_Fingerprint(PJRT_Executable_Fingerprint_Args { executable }));
            fingerprints.push(string(fp.executable_fingerprint, fp.executable_fingerprint_size));
            get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));
        }
        assert_eq!(fingerprints[0], fingerprints[1]);
        get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    }
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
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
fn token_and_empty_predicate_have_distinct_executable_and_buffer_types() {
    let client = open();
    let program = mlir_program(r#""builtin.module"() ({
      "func.func"() <{function_type = () -> (!stablehlo.token, tensor<0xi1>), sym_name = "main"}> ({
        %token = "stablehlo.create_token"() : () -> !stablehlo.token
        %empty = "stablehlo.constant"() <{value = dense<> : tensor<0xi1>}> : () -> tensor<0xi1>
        "func.return"(%token, %empty) : (!stablehlo.token, tensor<0xi1>) -> ()
      }) : () -> ()
    }) : () -> ()"#);
    let loaded = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const program })).executable;
    let executable = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
        loaded_executable: loaded,
    })).executable;
    let types = get!(Executable_OutputElementTypes(PJRT_Executable_OutputElementTypes_Args { executable }));
    let expected = [PJRT_Buffer_Type_TOKEN, Element::Pred.code()];
    assert_eq!(list(types.output_types, types.num_output_types), expected);
    let dims = get!(Executable_OutputDimensions(PJRT_Executable_OutputDimensions_Args { executable }));
    assert_eq!(list(dims.dim_sizes, 2), [0, 1]);
    assert_eq!(list(dims.dims, 1), [0]);
    let mut outputs = [null_mut(); 2];
    let out = outputs.as_mut_ptr();
    let args = null();
    // SAFETY: every optional callback and extension may be null.
    let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    options.struct_size = size_of::<PJRT_ExecuteOptions>();
    get!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: loaded, num_devices: 1, argument_lists: &raw const args, output_lists: &raw const out,
        options: &raw mut options,
    }));
    for (index, buffer) in outputs.into_iter().enumerate() {
        assert_eq!(get!(Buffer_ElementType(PJRT_Buffer_ElementType_Args { buffer })).type_, expected[index]);
        assert_eq!(get!(Buffer_Dimensions(PJRT_Buffer_Dimensions_Args { buffer })).num_dims, index);
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer }));
    }
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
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
    assert_eq!(list(assigned.serialized_bytes.cast::<u8>(), assigned.serialized_bytes_size), assignment(1, 1, &[0]));
    // SAFETY: it was just given out, and is not used again.
    unsafe {
        assigned.serialized_device_assignment_deleter.expect("a function")(assigned.serialized_device_assignment);
    };

    let argument = buffer(client, &[1.0, 2.5, -1.0], &[3], &[]);
    // SAFETY: options are numbers and pointers, all of which may be zero.
    let mut options: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    options.struct_size = size_of::<PJRT_ExecuteOptions>();
    // An invalid empty domain owns zero callback lists. Miri checks that
    // no part of the empty list is borrowed using the executable width.
    let mut empty: [*mut PJRT_SendCallbackInfo; 0] = [];
    options.num_send_ops = 1;
    options.send_callbacks = empty.as_mut_ptr();
    let (_, status) = ask!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: loaded, options: &raw mut options, num_devices: 0,
    }));
    assert_eq!(status.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    options.num_send_ops = 0;
    options.send_callbacks = null_mut();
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
    // Padded and reversed strides round-trip through the same layout codec as dense permutations.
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
    let tile = [1i64, 2];
    let sizes = [2usize];
    let mut tiled = unsafe { tiled_layout.value.tiled };
    tiled.tile_dims = tile.as_ptr();
    tiled.tile_dim_sizes = sizes.as_ptr();
    tiled.num_tiles = 1;
    let blocked = PJRT_Buffer_MemoryLayout {
        struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
        extension_start: null_mut(),
        value: PJRT_Buffer_MemoryLayout_Value { tiled },
        type_: PJRT_Buffer_MemoryLayout_Type_Tiled,
    };
    let padded = [16i64, 12, 4];
    let reversed = [-16i64, 12, 4];
    for (layout, bytes) in [(strided_layout(&padded), 28), (strided_layout(&reversed), 28), (blocked, 32)] {
        let upload = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
            client,
            data: contig_host.as_ptr().cast(),
            type_: Element::F32.code(),
            dims: contig_dims.as_ptr(),
            num_dims: 3,
            device_layout: (&raw const layout).cast_mut(),
            device,
        }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: upload.done_with_host_buffer }));
        let storage = get!(Buffer_OnDeviceSizeInBytes(PJRT_Buffer_OnDeviceSizeInBytes_Args { buffer: upload.buffer }));
        assert_eq!(storage.on_device_size_in_bytes, bytes);
        let mut values = [0f32; 6];
        let read = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
            src: upload.buffer, host_layout: (&raw const tiled_layout).cast_mut(),
            dst: values.as_mut_ptr().cast(), dst_size: size_of_val(&values),
        }));
        get!(Event_Await(PJRT_Event_Await_Args { event: read.event }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: read.event }));
        assert_eq!(values, contig_host);
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: upload.buffer }));
    }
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

#[test]
fn op_sharding_retains_gspmd_placement_and_subgroup_order() {
    let client = Client::new(Box::new(Host::new(2)));
    let code = br#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<2xi32>) -> tensor<2xi32>,
        arg_attrs = [{mhlo.sharding = "{maximal device=1}"}], res_attrs = [{mhlo.sharding = "{manual}"}]}> ({
      ^bb0(%x: tensor<2xi32>):
        "func.return"(%x) : (tensor<2xi32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let exec = client.compile(code, &[]).unwrap();
    let reloaded = client.deserialize(&exec.serialize().unwrap(), None).unwrap();
    for compiled in [exec.compiled(), reloaded.compiled()] {
        assert_eq!(Shardings::new(&compiled.splits.0, &compiled.placements.0).messages,
            [vec![8, 1, 26, 1, 1, 34, 1, 1]]);
        assert_eq!(Shardings::of_results(&compiled.splits.1, &compiled.placements.1).messages, [vec![8, 4]]);
    }
    let client = Client::new(Box::new(Host::new(8)));
    let input = "{devices=[2,2,2]<=[2,4]T(1,0) last_tile_dims={manual,replicated}}";
    let output = "{devices=[2,2,2]<=[8] last_tile_dims={replicated, replicated}}";
    let program = format!(r#""builtin.module"() ({{
      "func.func"() <{{sym_name = "main", function_type = (tensor<8xi32>) -> tensor<8xi32>,
        arg_attrs = [{{mhlo.sharding = "{input}"}}], res_attrs = [{{mhlo.sharding = "{output}"}}]}}> ({{
      ^bb0(%x: tensor<8xi32>):
        "func.return"(%x) : (tensor<8xi32>) -> ()
      }}) : () -> ()
    }}) {{mhlo.num_partitions = 8 : i32}} : () -> ()"#);
    let exec = client.compile(program.as_bytes(), &[26, 2, 40, 8]).unwrap();
    let reloaded = client.deserialize(&exec.serialize().unwrap(), None).unwrap();
    for e in [exec, reloaded] {
        let handle = ExecutableHandle::new(Arc::new(e)).unwrap();
        assert_eq!(handle.input_shardings.messages,
            [vec![8, 3, 26, 3, 2, 2, 2, 34, 8, 0, 4, 1, 5, 2, 6, 3, 7, 66, 2, 4, 0]]);
        assert_eq!(handle.output_shardings.messages,
            [vec![8, 3, 26, 3, 2, 2, 2, 34, 8, 0, 1, 2, 3, 4, 5, 6, 7, 66, 2, 0, 0]]);
    }
}

/// As XLA writes them down: numbers of fields, and lengths of what is packed.
#[test]
fn messages_say_which_device_has_what() {
    assert_eq!(assignment(1, 2, &[2, 300]), [8, 1, 16, 2, 26, 3, 10, 1, 2, 26, 4, 10, 2, 172, 2]);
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
                limit: Some(80 << 30),
                pool: Some((12 << 20, 16 << 20)),
                reserved: Some((0, 4 << 20)),
                peak_allocated: Some(14 << 20),
            }))
        }
        fn relayout(
            &self, memory: &Arc<dyn crate::client::Memory>, transfer: &crate::client::LayoutTransfer,
            place: (i64, Space), after: &Event,
        ) -> Result<(Arc<dyn crate::client::Memory>, Event), Error> {
            self.0.relayout(memory, transfer, place, after)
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
        assert!(stats.bytes_limit_is_set);
        assert_eq!(stats.bytes_limit, 80 << 30);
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
    // Default Host backend has no configured memory cap: `bytes_limit_is_set` must stay false.
    let host_client = open();
    let host_devs = get!(Client_Devices(PJRT_Client_Devices_Args { client: host_client }));
    let host_dev = list(host_devs.devices, host_devs.num_devices)[0];
    let host_stats = get!(Device_MemoryStats(PJRT_Device_MemoryStats_Args { device: host_dev }));
    assert!(!host_stats.bytes_limit_is_set);
    assert_eq!(host_stats.bytes_limit, 0);
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client: host_client }));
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

    // 1. Live compiled executable (distinct shape/constant from `add_one` so parallel tests cannot
    //    register a second live executable under the same fingerprint while this test runs).
    let client = open();
    let unique_mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<5xf32>) -> tensor<5xf32>}> ({
      ^bb0(%x: tensor<5xf32>):
        %two = "stablehlo.constant"() <{value = dense<2.0> : tensor<5xf32>}> : () -> tensor<5xf32>
        %y = "stablehlo.add"(%x, %two) : (tensor<5xf32>, tensor<5xf32>) -> tensor<5xf32>
        "func.return"(%y) : (tensor<5xf32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let mut unique_prog = mlir_program(unique_mlir);
    let live_loaded = get!(Client_Compile(PJRT_Client_Compile_Args {
        client,
        program: &raw mut unique_prog,
    }))
    .executable;
    let live_exec = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
        loaded_executable: live_loaded,
    }))
    .executable;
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
    let program = mlir_program(unique_mlir);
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
            decode_named_attrs(attr_args.attributes, attr_args.num_attributes)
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
    use rime_facts::TargetSm;
    use rime_xla::wire::ArchSuffix;
    for (spec, suffix, sm) in [
        ("sm_90", ArchSuffix::Base, TargetSm::Sm90),
        ("sm_90a", ArchSuffix::Accelerated, TargetSm::Sm90a),
        ("sm90", ArchSuffix::Accelerated, TargetSm::Sm90a),
        ("h100:1", ArchSuffix::Accelerated, TargetSm::Sm90a),
        ("sm_100", ArchSuffix::Base, TargetSm::Sm100),
        ("sm_100a", ArchSuffix::Accelerated, TargetSm::Sm100a),
    ] {
        let device = Target::cuda_offline(spec, &[]).unwrap().device.unwrap();
        assert_eq!(device.arch_suffix, suffix, "{spec}");
        assert_eq!(device.to_target_sm(), Some(sm), "{spec}");
    }

    // 5. `num_slices` + `devices_per_slice` derives total device count, rejects conflicting counts,
    //    and `PJRT_TopologyDescription_Attributes` exposes `device_count`, `device_kind`,
    //    `compute_capability`, `core_count`, and `memory_bytes` (Miri-safe).
    let read_topo_attrs = |topo: *mut PJRT_TopologyDescription| -> HashMap<String, (PJRT_NamedValue_Type, i64, String)> {
        // SAFETY: valid standalone topology handle.
        unsafe {
            let mut a: PJRT_TopologyDescription_Attributes_Args = std::mem::zeroed();
            a.struct_size = size_of::<PJRT_TopologyDescription_Attributes_Args>();
            a.topology = topo;
            assert_eq!(outcome(CUDA_API.0.TopologyDescription_Attributes.unwrap()(&raw mut a)), Ok(()));
            decode_named_attrs(a.attributes, a.num_attributes)
        }
    };
    let slice_opts = [int_opt("num_slices", 2), int_opt("devices_per_slice", 4)];
    let multi_slice = unsafe {
        let mut args: PJRT_TopologyDescription_Create_Args = std::mem::zeroed();
        args.struct_size = size_of::<PJRT_TopologyDescription_Create_Args>();
        args.topology_name = c"b300".as_ptr();
        args.topology_name_size = 4;
        args.create_options = slice_opts.as_ptr();
        args.num_options = slice_opts.len();
        assert_eq!(outcome(CUDA_API.0.TopologyDescription_Create.unwrap()(&raw mut args)), Ok(()));
        args.topology
    };
    let topo_attrs = read_topo_attrs(multi_slice);
    assert_eq!(topo_attrs.get("device_count").map(|v| (v.0, v.1)), Some((PJRT_NamedValue_kInt64, 8)));
    assert_eq!(topo_attrs.get("compute_capability").map(|v| v.2.as_str()), Some("10.3"));
    assert!(topo_attrs.get("core_count").is_some_and(|v| v.0 == PJRT_NamedValue_kInt64 && v.1 > 0));
    assert!(topo_attrs.get("memory_bytes").is_some_and(|v| v.0 == PJRT_NamedValue_kInt64 && v.1 > 0));
    assert!(topo_attrs.get("device_kind").is_some_and(|v| v.0 == PJRT_NamedValue_kString && !v.2.is_empty()));
    destroy_topo(multi_slice);

    let bad_slices = Target::cuda_offline(
        "b300:2",
        &[("num_slices".into(), Value::Integer(2)), ("devices_per_slice".into(), Value::Integer(4))],
    )
    .expect_err("conflicting device count and num_slices * devices_per_slice must fail");
    assert_eq!(bad_slices.code, crate::Code::InvalidArgument);
    let bad_override = Target::cuda_offline(
        "b300:2",
        &[
            ("num_devices".into(), Value::Integer(8)),
            ("num_slices".into(), Value::Integer(2)),
            ("devices_per_slice".into(), Value::Integer(4)),
        ],
    )
    .expect_err("num_devices must not silently overwrite explicit spec count");
    assert_eq!(bad_override.code, crate::Code::InvalidArgument);
    let bad_spec_opt = Target::cuda_offline("b300:2", &[("num_devices".into(), Value::Integer(4))])
        .expect_err("conflicting spec count and num_devices must fail");
    assert_eq!(bad_spec_opt.code, crate::Code::InvalidArgument);
    let bad_slice_alias = Target::cuda_offline(
        "b300",
        &[
            ("num_slices".into(), Value::Integer(2)),
            ("devices_per_slice".into(), Value::Integer(4)),
            ("slice_size".into(), Value::Integer(8)),
        ],
    )
    .expect_err("conflicting devices_per_slice and slice_size must fail");
    assert_eq!(bad_slice_alias.code, crate::Code::InvalidArgument);
}

unsafe fn decode_named_attrs(
    attrs: *const PJRT_NamedValue,
    num_attrs: usize,
) -> HashMap<String, (PJRT_NamedValue_Type, i64, String)> {
    let mut out = HashMap::new();
    for prop in list(attrs, num_attrs) {
        let key = string(prop.name, prop.name_size);
        let (i, s) = if prop.type_ == PJRT_NamedValue_kInt64 {
            // SAFETY: union variant matches `PJRT_NamedValue_kInt64`.
            (unsafe { prop.value.int64_value }, String::new())
        } else if prop.type_ == PJRT_NamedValue_kString {
            // SAFETY: union variant matches `PJRT_NamedValue_kString`.
            (0, string(unsafe { prop.value.string_value }, prop.value_size))
        } else {
            (0, String::new())
        };
        out.insert(key, (prop.type_, i, s));
    }
    out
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

#[test]
fn core_pjrt_buffer_bitcast_uninitialized_clear_stats_and_topology_kind_ids() {
    let client = open();
    let devs = get!(Client_AddressableDevices(PJRT_Client_AddressableDevices_Args { client }));
    let dev0 = list(devs.addressable_devices, devs.num_addressable_devices)[0];
    let dev1 = list(devs.addressable_devices, devs.num_addressable_devices)[1];
    let mems0 = get!(Device_AddressableMemories(PJRT_Device_AddressableMemories_Args { device: dev0 }));
    let mems0 = list(mems0.memories, mems0.num_memories);
    let pinned0 = mems0[1];

    // 1. TopologyDescription_GetMemorySpaceKindIds matches Memory_Kind_Id on live and offline topologies.
    let topo = get!(Client_TopologyDescription(PJRT_Client_TopologyDescription_Args { client })).topology;
    let kinds = get!(TopologyDescription_GetMemorySpaceKindIds(
        PJRT_TopologyDescription_GetMemorySpaceKindIds_Args { topology: topo }
    ));
    let kind_ids = list(kinds.memory_space_kind_ids, kinds.num_memory_space_kind_ids);
    let dev_kind_id = get!(Memory_Kind_Id(PJRT_Memory_Kind_Id_Args { memory: mems0[0] })).kind_id;
    let pin_kind_id = get!(Memory_Kind_Id(PJRT_Memory_Kind_Id_Args { memory: pinned0 })).kind_id;
    assert_eq!(kind_ids, &[dev_kind_id, pin_kind_id]);

    let off_name = "offline_host:2";
    let off_topo = get!(TopologyDescription_Create(PJRT_TopologyDescription_Create_Args {
        topology_name: off_name.as_ptr().cast(),
        topology_name_size: off_name.len(),
    }))
    .topology;
    let off_kinds = get!(TopologyDescription_GetMemorySpaceKindIds(
        PJRT_TopologyDescription_GetMemorySpaceKindIds_Args { topology: off_topo }
    ));
    assert_eq!(list(off_kinds.memory_space_kind_ids, off_kinds.num_memory_space_kind_ids), kind_ids);
    get!(TopologyDescription_Destroy(PJRT_TopologyDescription_Destroy_Args { topology: off_topo }));

    // 2. Client_CreateUninitializedBuffer on default device memory and on explicit pinned_host memory.
    let dims = [2i64, 3];
    let u_dev = get!(Client_CreateUninitializedBuffer(PJRT_Client_CreateUninitializedBuffer_Args {
        client,
        shape_dims: dims.as_ptr(),
        shape_num_dims: dims.len(),
        shape_element_type: Element::F32.code(),
        device: dev0,
    }))
    .buffer;
    assert_eq!(get!(Buffer_OnDeviceSizeInBytes(PJRT_Buffer_OnDeviceSizeInBytes_Args { buffer: u_dev })).on_device_size_in_bytes, 24);
    assert_eq!(get!(Buffer_Memory(PJRT_Buffer_Memory_Args { buffer: u_dev })).memory, mems0[0]);
    let u_pin = get!(Client_CreateUninitializedBuffer(PJRT_Client_CreateUninitializedBuffer_Args {
        client,
        shape_dims: dims.as_ptr(),
        shape_num_dims: dims.len(),
        shape_element_type: Element::U16.code(),
        memory: pinned0,
    }))
    .buffer;
    assert_eq!(get!(Buffer_Memory(PJRT_Buffer_Memory_Args { buffer: u_pin })).memory, pinned0);
    assert_eq!(get!(Buffer_OnDeviceSizeInBytes(PJRT_Buffer_OnDeviceSizeInBytes_Args { buffer: u_pin })).on_device_size_in_bytes, 12);
    // Conflicting (device, memory) pair is rejected cleanly.
    let (_, mismatch) = ask!(Client_CreateUninitializedBuffer(PJRT_Client_CreateUninitializedBuffer_Args {
        client,
        shape_dims: dims.as_ptr(),
        shape_num_dims: dims.len(),
        shape_element_type: Element::F32.code(),
        device: dev1,
        memory: pinned0,
    }));
    assert_eq!(mismatch.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: u_dev }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: u_pin }));

    // 3. Buffer_Bitcast: zero-copy metadata-only reinterpretation donating source buffer.
    let src_vals = [1.5f32, -2.25, 4.0, 0.5];
    let src = buffer(client, &src_vals, &[2, 2], &[]);
    let bad_dims = [3i64];
    let (_, bad_size) = ask!(Buffer_Bitcast(PJRT_Buffer_Bitcast_Args {
        buffer: src,
        element_type: Element::U32.code(),
        dims: bad_dims.as_ptr(),
        num_dims: bad_dims.len(),
    }));
    assert_eq!(bad_size.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    assert!(!get!(Buffer_IsDeleted(PJRT_Buffer_IsDeleted_Args { buffer: src })).is_deleted);

    // External reference blocks donation during bitcast until released.
    get!(Buffer_IncreaseExternalReferenceCount(PJRT_Buffer_IncreaseExternalReferenceCount_Args { buffer: src }));
    let flat_dims = [4i64];
    let (_, held_err) = ask!(Buffer_Bitcast(PJRT_Buffer_Bitcast_Args {
        buffer: src,
        element_type: Element::U32.code(),
        dims: flat_dims.as_ptr(),
        num_dims: flat_dims.len(),
    }));
    assert_eq!(held_err.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    get!(Buffer_DecreaseExternalReferenceCount(PJRT_Buffer_DecreaseExternalReferenceCount_Args { buffer: src }));

    let cast = get!(Buffer_Bitcast(PJRT_Buffer_Bitcast_Args {
        buffer: src,
        element_type: Element::U32.code(),
        dims: flat_dims.as_ptr(),
        num_dims: flat_dims.len(),
    }))
    .out_buffer;
    assert!(get!(Buffer_IsDeleted(PJRT_Buffer_IsDeleted_Args { buffer: src })).is_deleted);
    assert_eq!(get!(Buffer_ElementType(PJRT_Buffer_ElementType_Args { buffer: cast })).type_, Element::U32.code());
    let d_args = get!(Buffer_Dimensions(PJRT_Buffer_Dimensions_Args { buffer: cast }));
    assert_eq!(list(d_args.dims, d_args.num_dims), &[4i64]);
    let mut raw = [0u32; 4];
    let rd = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
        src: cast,
        dst: raw.as_mut_ptr().cast(),
        dst_size: size_of_val(&raw),
    }));
    get!(Event_Await(PJRT_Event_Await_Args { event: rd.event }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: rd.event }));
    assert_eq!(raw, src_vals.map(f32::to_bits));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: src }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: cast }));

    // 4. Device_MemoryStats reports live/peak usage on Host, and Device_ClearMemoryStats resets peak.
    let stats_before = get!(Device_MemoryStats(PJRT_Device_MemoryStats_Args { device: dev0 }));
    assert_eq!(stats_before.bytes_in_use, 0);
    assert!(stats_before.peak_bytes_in_use_is_set);
    assert!(stats_before.peak_bytes_in_use >= 16);
    get!(Device_ClearMemoryStats(PJRT_Device_ClearMemoryStats_Args { device: dev0 }));
    let stats_after = get!(Device_MemoryStats(PJRT_Device_MemoryStats_Args { device: dev0 }));
    assert_eq!(stats_after.bytes_in_use, 0);
    assert_eq!(stats_after.peak_bytes_in_use, 0);
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

unsafe fn ffi_reg_type_via_api(
    api: &XLA_FFI_Api,
    name: &str,
    existing: i64,
    deleter: Option<unsafe extern "C" fn(*mut c_void)>,
) -> i64 {
    let mut tid = XLA_FFI_TypeId { type_id: existing };
    let tinfo = XLA_FFI_TypeInfo {
        struct_size: XLA_FFI_TypeInfo_STRUCT_SIZE,
        extension_start: null_mut(),
        deleter,
    };
    let mut treg = XLA_FFI_Type_Register_Args {
        struct_size: XLA_FFI_Type_Register_Args_STRUCT_SIZE,
        extension_start: null_mut(),
        name: XLA_FFI_ByteSpan { ptr: name.as_ptr().cast(), len: name.len() },
        type_id: &raw mut tid,
        type_info: &raw const tinfo,
    };
    // SAFETY: caller passes a valid `XLA_FFI_Api` and stack-pinned args.
    assert!(unsafe { api.XLA_FFI_Type_Register.unwrap()(&raw mut treg) }.is_null());
    assert!(tid.type_id > 0);
    tid.type_id
}

unsafe fn ffi_set_stage_state(
    api: &XLA_FFI_Api,
    ctx: *mut XLA_FFI_InvokeContext,
    stage: XLA_FFI_ExecutionStage,
    type_id: i64,
    state: *mut c_void,
) -> *mut XLA_FFI_Error {
    let mut tid = XLA_FFI_TypeId { type_id };
    let mut args = XLA_FFI_State_Set_Args {
        struct_size: XLA_FFI_State_Set_Args_STRUCT_SIZE,
        extension_start: null_mut(),
        ctx,
        stage,
        type_id: &raw mut tid,
        state,
    };
    // SAFETY: caller passes live `api`, `ctx`, and ownership of `state`.
    unsafe { api.XLA_FFI_State_Set.unwrap()(&raw mut args) }
}

unsafe fn ffi_get_stage_state(
    api: &XLA_FFI_Api,
    ctx: *mut XLA_FFI_InvokeContext,
    stage: XLA_FFI_ExecutionStage,
    type_id: i64,
) -> *mut c_void {
    let mut tid = XLA_FFI_TypeId { type_id };
    let mut args = XLA_FFI_State_Get_Args {
        struct_size: XLA_FFI_State_Get_Args_STRUCT_SIZE,
        extension_start: null_mut(),
        ctx,
        stage,
        type_id: &raw mut tid,
        state: null_mut(),
    };
    // SAFETY: caller passes live `api` and `ctx`.
    assert!(unsafe { api.XLA_FFI_State_Get.unwrap()(&raw mut args) }.is_null());
    args.state
}

unsafe fn ffi_run_and_device(api: &XLA_FFI_Api, ctx: *mut XLA_FFI_InvokeContext) -> (i32, i64) {
    let mut oa = XLA_FFI_DeviceOrdinal_Get_Args {
        struct_size: XLA_FFI_DeviceOrdinal_Get_Args_STRUCT_SIZE,
        extension_start: null_mut(),
        ctx,
        device_ordinal: -1,
    };
    let mut ra = XLA_FFI_RunId_Get_Args {
        struct_size: XLA_FFI_RunId_Get_Args_STRUCT_SIZE,
        extension_start: null_mut(),
        ctx,
        run_id: 0,
    };
    // SAFETY: caller passes live `api` and `ctx`.
    unsafe {
        assert!(api.XLA_FFI_DeviceOrdinal_Get.unwrap()(&raw mut oa).is_null());
        assert!(api.XLA_FFI_RunId_Get.unwrap()(&raw mut ra).is_null());
    }
    (oa.device_ordinal, ra.run_id)
}

unsafe fn ffi_reg_host_bundle(name: &str, bundle: XLA_FFI_Handler_Bundle, traits: u32) {
    let plat = "HOST";
    let mut reg = XLA_FFI_Handler_Register_Args {
        struct_size: XLA_FFI_Handler_Register_Args_STRUCT_SIZE,
        extension_start: null_mut(),
        name: XLA_FFI_ByteSpan { ptr: name.as_ptr().cast(), len: name.len() },
        platform: XLA_FFI_ByteSpan { ptr: plat.as_ptr().cast(), len: plat.len() },
        bundle,
        traits,
    };
    // SAFETY: registers a valid HOST handler bundle on the static `XLA_FFI_Api`.
    assert!(unsafe { ffi::xla_ffi_api().XLA_FFI_Handler_Register.unwrap()(&raw mut reg) }.is_null());
}

struct StreamHost;
impl Plugin for StreamHost {
    const STREAMS: bool = true;
    fn open(_options: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
        Ok(Box::new(Host::new(1)))
    }
}
static STREAM_API: Api = api::<StreamHost>();

unsafe fn find_ext(mut cur: *mut PJRT_Extension_Base, want: PJRT_Extension_Type) -> *mut PJRT_Extension_Base {
    while !cur.is_null() {
        // SAFETY: extension chain nodes are static constants.
        let base = unsafe { &*cur };
        if base.type_ == want {
            return cur;
        }
        cur = base.next;
    }
    null_mut()
}

#[test]
fn pjrt_ffi_and_gpu_custom_call_extensions_round_trip_lifecycle_attrs_context_aliases_and_futures() {
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    static INST_DELETER_CALLS: AtomicUsize = AtomicUsize::new(0);
    static STAGE_DELETER_CALLS: AtomicUsize = AtomicUsize::new(0);
    static SIDE_EFFECT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static INST_TYPE_ID: AtomicI64 = AtomicI64::new(0);
    static STAGE_TYPE_ID: AtomicI64 = AtomicI64::new(0);
    static USER_TYPE_ID: AtomicI64 = AtomicI64::new(0);

    struct InstState {
        bias: f32,
        weights: [f32; 4],
    }

    unsafe extern "C" fn inst_deleter(ptr: *mut c_void) {
        if !ptr.is_null() {
            INST_DELETER_CALLS.fetch_add(1, Ordering::AcqRel);
            // SAFETY: allocated by `ffi_test_instantiate`.
            drop(unsafe { Box::from_raw(ptr.cast::<InstState>()) });
        }
    }

    unsafe extern "C" fn stage_deleter(ptr: *mut c_void) {
        if !ptr.is_null() {
            STAGE_DELETER_CALLS.fetch_add(1, Ordering::AcqRel);
            // SAFETY: allocated by `ffi_test_prepare`/`ffi_test_initialize`.
            drop(unsafe { Box::from_raw(ptr.cast::<i32>()) });
        }
    }

    unsafe fn attr_lookup(attrs: &XLA_FFI_Attrs, key: &str) -> (XLA_FFI_AttrType, *mut c_void) {
        let n = attrs.size as usize;
        // SAFETY: `attrs` arrays have length `n` and are sorted by name.
        unsafe {
            let types = slice::from_raw_parts(attrs.types, n);
            let names = slice::from_raw_parts(attrs.names, n);
            let vals = slice::from_raw_parts(attrs.attrs, n);
            let mut prev: Option<&str> = None;
            let mut found = None;
            for i in 0..n {
                let sp = &*names[i];
                let s = std::str::from_utf8(slice::from_raw_parts(sp.ptr.cast::<u8>(), sp.len)).unwrap();
                if let Some(p) = prev {
                    assert!(p < s, "FFI attributes must be strictly sorted: {p} vs {s}");
                }
                prev = Some(s);
                if s == key {
                    found = Some((types[i], vals[i]));
                }
            }
            found.unwrap_or_else(|| panic!("missing FFI attr `{key}`"))
        }
    }

    unsafe extern "C" fn ffi_test_instantiate(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: `frame` and `api` are valid per XLA FFI contract.
        unsafe {
            let f = &mut *frame;
            assert_eq!(f.struct_size, XLA_FFI_CallFrame_STRUCT_SIZE);
            assert_eq!(f.args.struct_size, XLA_FFI_Args_STRUCT_SIZE);
            assert_eq!(f.rets.struct_size, XLA_FFI_Rets_STRUCT_SIZE);
            assert_eq!(f.attrs.struct_size, XLA_FFI_Attrs_STRUCT_SIZE);
            assert_eq!(f.stage, XLA_FFI_ExecutionStage_INSTANTIATE);
            let api = &*f.api;
            assert_eq!(api.struct_size, XLA_FFI_Api_STRUCT_SIZE);
            assert_eq!(api.api_version.struct_size, XLA_FFI_Api_Version_STRUCT_SIZE);
            assert_eq!((api.api_version.major_version, api.api_version.minor_version), (0, 5));

            // Exercise `XLA_FFI_Type_Register` with the exact published C constant
            // `XLA_FFI_Type_Register_Args_STRUCT_SIZE` (which excludes `type_info` in upstream
            // `c_api.h`) so `inst_deleter` below proves deleters are preserved.
            let tid = ffi_reg_type_via_api(
                api,
                "rime_test_inst_state_v1",
                INST_TYPE_ID.load(Ordering::Acquire),
                Some(inst_deleter),
            );
            INST_TYPE_ID.store(tid, Ordering::Release);

            let (ty_flag, p_flag) = attr_lookup(&f.attrs, "flag");
            assert_eq!(ty_flag, XLA_FFI_AttrType_SCALAR);
            let flag = *(*p_flag.cast::<XLA_FFI_Scalar>()).value.cast::<u8>() != 0;
            assert!(flag);

            let (ty_scale, p_scale) = attr_lookup(&f.attrs, "scale");
            assert_eq!(ty_scale, XLA_FFI_AttrType_SCALAR);
            let scale = *(*p_scale.cast::<XLA_FFI_Scalar>()).value.cast::<f64>();

            let (ty_tag, p_tag) = attr_lookup(&f.attrs, "tag");
            assert_eq!(ty_tag, XLA_FFI_AttrType_STRING);
            let sp = &*p_tag.cast::<XLA_FFI_ByteSpan>();
            assert_eq!(slice::from_raw_parts(sp.ptr.cast::<u8>(), sp.len), b"ok");

            let (ty_nested, p_nested) = attr_lookup(&f.attrs, "nested");
            assert_eq!(ty_nested, XLA_FFI_AttrType_DICTIONARY);
            let (ty_off, p_off) = attr_lookup(&*p_nested.cast::<XLA_FFI_Attrs>(), "offset");
            assert_eq!(ty_off, XLA_FFI_AttrType_SCALAR);
            let offset = *(*p_off.cast::<XLA_FFI_Scalar>()).value.cast::<i64>();

            let (ty_w, p_w) = attr_lookup(&f.attrs, "weights");
            assert_eq!(ty_w, XLA_FFI_AttrType_ARRAY);
            let arr = &*p_w.cast::<XLA_FFI_Array>();
            assert_eq!((arr.dtype, arr.size), (Element::F32.xla_ffi_dtype(), 4));
            let ws = slice::from_raw_parts(arr.data.cast::<f32>(), 4);
            let state = Box::into_raw(Box::new(InstState {
                bias: scale as f32 + offset as f32,
                weights: [ws[0], ws[1], ws[2], ws[3]],
            }));
            ffi_set_stage_state(api, f.ctx, XLA_FFI_ExecutionStage_INSTANTIATE, tid, state.cast())
        }
    }

    unsafe fn set_stage_int(
        frame: *mut XLA_FFI_CallFrame,
        stage: XLA_FFI_ExecutionStage,
        v: i32,
    ) -> *mut XLA_FFI_Error {
        // SAFETY: `frame` is valid during `stage`.
        unsafe {
            let f = &mut *frame;
            assert_eq!(f.struct_size, XLA_FFI_CallFrame_STRUCT_SIZE);
            assert_eq!(f.stage, stage);
            let val = Box::into_raw(Box::new(v));
            ffi_set_stage_state(&*f.api, f.ctx, stage, STAGE_TYPE_ID.load(Ordering::Acquire), val.cast())
        }
    }

    unsafe extern "C" fn ffi_test_prepare(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: delegates to `set_stage_int`.
        unsafe { set_stage_int(frame, XLA_FFI_ExecutionStage_PREPARE, 7) }
    }

    unsafe extern "C" fn ffi_test_initialize(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: delegates to `set_stage_int`.
        unsafe { set_stage_int(frame, XLA_FFI_ExecutionStage_INITIALIZE, 3) }
    }

    static SEEN_RUN_IDS: std::sync::Mutex<Vec<i64>> = std::sync::Mutex::new(Vec::new());

    unsafe extern "C" fn ffi_test_execute(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: `frame`, `args`, `rets`, and `api` are valid during EXECUTE.
        unsafe {
            let f = &mut *frame;
            assert_eq!(f.struct_size, XLA_FFI_CallFrame_STRUCT_SIZE);
            assert_eq!(f.stage, XLA_FFI_ExecutionStage_EXECUTE);
            let api = &*f.api;

            let inst = &*ffi_get_stage_state(
                api,
                f.ctx,
                XLA_FFI_ExecutionStage_INSTANTIATE,
                INST_TYPE_ID.load(Ordering::Acquire),
            )
            .cast::<InstState>();
            let prep = *ffi_get_stage_state(
                api,
                f.ctx,
                XLA_FFI_ExecutionStage_PREPARE,
                STAGE_TYPE_ID.load(Ordering::Acquire),
            )
            .cast::<i32>();
            let init = *ffi_get_stage_state(
                api,
                f.ctx,
                XLA_FFI_ExecutionStage_INITIALIZE,
                STAGE_TYPE_ID.load(Ordering::Acquire),
            )
            .cast::<i32>();
            assert_eq!((prep, init), (7, 3));

            let mut utid = XLA_FFI_TypeId { type_id: USER_TYPE_ID.load(Ordering::Acquire) };
            let mut uget = XLA_FFI_InvokeContext_Get_Args {
                struct_size: XLA_FFI_InvokeContext_Get_Args_STRUCT_SIZE,
                extension_start: null_mut(),
                ctx: f.ctx,
                type_id: &raw mut utid,
                data: null_mut(),
            };
            assert!(api.XLA_FFI_InvokeContext_Get.unwrap()(&raw mut uget).is_null());
            let mult = *uget.data.cast::<f32>();

            let mut copt = XLA_FFI_CustomOptions_Get_Args {
                struct_size: XLA_FFI_CustomOptions_Get_Args_STRUCT_SIZE,
                extension_start: null_mut(),
                ctx: f.ctx,
                attrs: null(),
            };
            assert!(api.XLA_FFI_CustomOptions_Get.unwrap()(&raw mut copt).is_null());
            let (_, p_boost) = attr_lookup(&*copt.attrs, "boost");
            let boost = *(*p_boost.cast::<XLA_FFI_Scalar>()).value.cast::<i64>() as f32;

            let (ordinal, run_id) = ffi_run_and_device(api, f.ctx);
            assert_eq!(ordinal, 0);
            assert!(run_id > 0);
            SEEN_RUN_IDS.lock().unwrap().push(run_id);

            assert_eq!((f.args.size, f.rets.size), (3, 3));
            let arg_tok = &*(*f.args.args).cast::<XLA_FFI_Buffer>();
            let arg_x = &*(*f.args.args.add(1)).cast::<XLA_FFI_Buffer>();
            let arg_alias = &*(*f.args.args.add(2)).cast::<XLA_FFI_Buffer>();
            let ret_tok = &*(*f.rets.rets).cast::<XLA_FFI_Buffer>();
            let ret_y = &*(*f.rets.rets.add(1)).cast::<XLA_FFI_Buffer>();
            let ret_alias = &*(*f.rets.rets.add(2)).cast::<XLA_FFI_Buffer>();
            assert_eq!((arg_tok.dtype, ret_tok.dtype), (XLA_FFI_DataType_TOKEN, XLA_FFI_DataType_TOKEN));
            assert_eq!(arg_alias.data, ret_alias.data, "output_operand_aliases must alias pointer");

            let xs = slice::from_raw_parts(arg_x.data.cast::<f32>(), 4);
            let ys = slice::from_raw_parts_mut(ret_y.data.cast::<f32>(), 4);
            let aliased = slice::from_raw_parts_mut(ret_alias.data.cast::<f32>(), 4);
            for i in 0..4 {
                ys[i] = xs[i] * mult + inst.bias + inst.weights[i] + boost + (prep + init) as f32;
                aliased[i] += 10.0;
            }

            // Exercise `XLA_FFI_Future_Create` using the exact published C constant
            // `XLA_FFI_Future_Create_Args_STRUCT_SIZE` (which stops at `extension_start`).
            let mut fc = XLA_FFI_Future_Create_Args {
                struct_size: XLA_FFI_Future_Create_Args_STRUCT_SIZE,
                extension_start: null_mut(),
                future: null_mut(),
            };
            assert!(api.XLA_FFI_Future_Create.unwrap()(&raw mut fc).is_null());
            let mut fs = XLA_FFI_Future_SetAvailable_Args {
                struct_size: XLA_FFI_Future_SetAvailable_Args_STRUCT_SIZE,
                extension_start: null_mut(),
                future: fc.future,
            };
            assert!(api.XLA_FFI_Future_SetAvailable.unwrap()(&raw mut fs).is_null());
            f.future = fc.future;
            null_mut()
        }
    }

    unsafe extern "C" fn ffi_test_err(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: `frame.api` is valid.
        unsafe {
            let mut e = XLA_FFI_Error_Create_Args {
                struct_size: XLA_FFI_Error_Create_Args_STRUCT_SIZE,
                extension_start: null_mut(),
                message: c"bad ffi arg".as_ptr(),
                errc: PJRT_Error_Code_INVALID_ARGUMENT,
            };
            (*(*frame).api).XLA_FFI_Error_Create.unwrap()(&raw mut e)
        }
    }

    unsafe extern "C" fn ffi_test_gpu_sentinel(_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        panic!("GPU-registered handler must never be dispatched on HOST backend");
    }

    unsafe extern "C" fn ffi_test_side_effect(_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        SIDE_EFFECT_CALLS.fetch_add(1, Ordering::AcqRel);
        null_mut()
    }

    unsafe extern "C" fn legacy_test_scale(
        _stream: *mut c_void,
        buffers: *mut *mut c_void,
        opaque: *const c_char,
        opaque_len: usize,
    ) {
        // SAFETY: test passes 2 `f32[4]` buffers and ASCII factor in `opaque`.
        unsafe {
            let factor: f32 = std::str::from_utf8(slice::from_raw_parts(opaque.cast::<u8>(), opaque_len))
                .unwrap()
                .parse()
                .unwrap();
            let xs = slice::from_raw_parts((*buffers).cast::<f32>(), 4);
            let ys = slice::from_raw_parts_mut((*buffers.add(1)).cast::<f32>(), 4);
            for i in 0..4 {
                ys[i] = xs[i] * factor;
            }
        }
    }

    // 1. Discover both extensions on `STREAM_API` and `PJRT_FFI_Extension` on `API`.
    let (ffi_ext, gpu_ext) = unsafe {
        let ffi_ptr = find_ext(API.0.extension_start, PJRT_Extension_Type_FFI);
        assert!(!ffi_ptr.is_null());
        let gpu_ptr = find_ext(STREAM_API.0.extension_start, PJRT_Extension_Type_Gpu_Custom_Call);
        assert!(!gpu_ptr.is_null());
        let g = &*gpu_ptr.cast::<PJRT_Gpu_Custom_Call>();
        assert!(g.custom_call_handles_traits && g.custom_call_handles_record);
        (&*ffi_ptr.cast::<PJRT_FFI_Extension>(), g)
    };

    // 2. Register FFI types (auto-assigned + explicit idempotent + mismatch refusal).
    unsafe {
        let reg_type = |name: &str, id: i64, deleter: Option<unsafe extern "C" fn(*mut c_void)>| {
            let mut info = PJRT_FFI_Type_Info { deleter, serialize: None, deserialize: None };
            let mut a = PJRT_FFI_Type_Register_Args {
                struct_size: PJRT_FFI_Type_Register_Args_STRUCT_SIZE,
                extension_start: null_mut(),
                type_name: name.as_ptr().cast(),
                type_name_size: name.len(),
                type_id: id,
                type_info: &raw mut info,
            };
            let res = outcome(ffi_ext.type_register.unwrap()(&raw mut a));
            (a.type_id, res)
        };
        let (stage_id, res) = reg_type("rime_test_stage_state_v1", 0, Some(stage_deleter));
        assert_eq!(res, Ok(()));
        assert!(stage_id > 0);
        STAGE_TYPE_ID.store(stage_id, Ordering::Release);
        // Same name + same ID succeeds idempotently; conflicting ID fails cleanly.
        assert_eq!(reg_type("rime_test_stage_state_v1", stage_id, Some(stage_deleter)).1, Ok(()));
        assert!(reg_type("rime_test_stage_state_v1", stage_id + 99, Some(stage_deleter)).1.is_err());

        let mut registered = XLA_FFI_TypeId { type_id: 0 };
        API.register_type("rime_test_user_data_v1", (&raw mut registered).cast(), null()).unwrap();
        let user_id = registered.type_id;
        assert!(user_id > 0);
        USER_TYPE_ID.store(user_id, Ordering::Release);

        // Register full multi-stage typed bundle on HOST via `XLA_FFI_Api::XLA_FFI_Handler_Register`.
        let target = "rime_test_ffi_full";
        ffi_reg_host_bundle(
            target,
            XLA_FFI_Handler_Bundle {
                instantiate: Some(ffi_test_instantiate),
                prepare: Some(ffi_test_prepare),
                initialize: Some(ffi_test_initialize),
                execute: Some(ffi_test_execute),
                record: None,
            },
            PJRT_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE as u32,
        );

        // Register the SAME target name on GPU via `PJRT_Gpu_Custom_Call` with a panicking sentinel
        // to prove GPU registration never clobbers the HOST handler.
        let mut handlers = [null_mut(); 5];
        assert!(STREAM_API.register_call(target.as_bytes(), 1, 0, handlers).is_err());
        assert!(!ffi::is_registered(target, true, true));
        handlers[3] = ffi_test_gpu_sentinel as *mut c_void;
        STREAM_API.register_call(target.as_bytes(), 1, ffi::COMMAND_BUFFER_COMPATIBLE, handlers).unwrap();
        assert!(ffi::is_registered(target, true, true) && ffi::is_registered(target, true, false));

        // Register error + side-effect handlers via PJRT_FFI_Extension::register_handler.
        for (name, func) in [
            ("rime_test_ffi_err", ffi_test_err as *mut c_void),
            ("rime_test_ffi_side_effect", ffi_test_side_effect as *mut c_void),
        ] {
            let mut rh = PJRT_FFI_Register_Handler_Args {
                struct_size: PJRT_FFI_Register_Handler_Args_STRUCT_SIZE,
                target_name: name.as_ptr().cast(),
                target_name_size: name.len(),
                handler: func,
                platform_name: b"HOST".as_ptr().cast(),
                platform_name_size: 4,
                traits: 0,
            };
            assert_eq!(outcome(ffi_ext.register_handler.unwrap()(&raw mut rh)), Ok(()));
        }
        let mut bad_plat = PJRT_FFI_Register_Handler_Args {
            struct_size: PJRT_FFI_Register_Handler_Args_STRUCT_SIZE,
            target_name: b"rime_test_bad_plat".as_ptr().cast(),
            target_name_size: 18,
            handler: ffi_test_side_effect as *mut c_void,
            platform_name: b"UNKNOWN_PLAT".as_ptr().cast(),
            platform_name_size: 12,
            traits: 0,
        };
        assert_eq!(
            outcome(ffi_ext.register_handler.unwrap()(&raw mut bad_plat)).unwrap_err().0,
            PJRT_Error_Code_INVALID_ARGUMENT
        );

        // Register legacy untyped handler on GPU (v2 prefix `struct_size`) and separately on HOST.
        let leg = "rime_test_legacy_scale";
        let mut reg_leg = PJRT_Gpu_Register_Custom_Call_Args {
            struct_size: offset_of!(PJRT_Gpu_Register_Custom_Call_Args, handler_execute) + size_of::<*mut c_void>(),
            function_name: leg.as_ptr().cast(),
            function_name_size: leg.len(),
            api_version: 0,
            handler_instantiate: null_mut(),
            handler_prepare: null_mut(),
            handler_initialize: null_mut(),
            handler_execute: legacy_test_scale as *mut c_void,
            traits: 0,
            handler_record: null_mut(),
        };
        assert_eq!(outcome(gpu_ext.custom_call.unwrap()(&raw mut reg_leg)), Ok(()));
        assert!(ffi::is_registered(leg, false, true) && !ffi::is_registered(leg, false, false));
        ffi::register_legacy_handler(ffi::FfiPlatform::Host, leg, legacy_test_scale as *mut c_void).unwrap();
    }

    // 3. Compile, execute (with ExecuteContext user data + custom_options), serialize/deserialize,
    //    and verify state deleters fire on executable destruction.
    let client = open();
    let mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)}> ({
      ^bb0(%x: tensor<4xf32>, %a: tensor<4xf32>):
        %t0 = "stablehlo.create_token"() : () -> !stablehlo.token
        %r:3 = "stablehlo.custom_call"(%t0, %x, %a) <{
          api_version = 4 : i32,
          call_target_name = "rime_test_ffi_full",
          has_side_effect = false,
          operand_layouts = [dense<> : tensor<0xindex>, dense<[0]> : tensor<1xindex>, dense<[0]> : tensor<1xindex>],
          result_layouts = [dense<> : tensor<0xindex>, dense<[0]> : tensor<1xindex>, dense<[0]> : tensor<1xindex>],
          output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 2, operand_tuple_indices = []>],
          backend_config = {
            flag = true,
            nested = {offset = 2 : i64},
            scale = 1.5 : f64,
            tag = "ok",
            weights = array<f32: 0.25, 0.5, 0.75, 1.0>
          }
        }> : (!stablehlo.token, tensor<4xf32>, tensor<4xf32>) -> (!stablehlo.token, tensor<4xf32>, tensor<4xf32>)
        "stablehlo.custom_call"() <{
          api_version = 4 : i32,
          call_target_name = "rime_test_ffi_side_effect",
          has_side_effect = true
        }> : () -> ()
        %s = "stablehlo.custom_call"(%r#1) <{
          api_version = 1 : i32,
          call_target_name = "rime_test_legacy_scale",
          backend_config = "2.0",
          operand_layouts = [],
          result_layouts = [],
          result_tilings = []
        }> : (tensor<4xf32>) -> tensor<4xf32>
        "func.return"(%s, %r#2) : (tensor<4xf32>, tensor<4xf32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;

    let mut prog = mlir_program(mlir);
    let loaded = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw mut prog })).executable;
    let exec_handle = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
        loaded_executable: loaded,
    }))
    .executable;
    let ser = get!(Executable_Serialize(PJRT_Executable_Serialize_Args { executable: exec_handle }));
    let ser_bytes = list(ser.serialized_bytes.cast::<u8>(), ser.serialized_bytes_size).to_vec();
    unsafe { ser.serialized_executable_deleter.unwrap()(ser.serialized_executable) };
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: exec_handle }));

    let reloaded = get!(Executable_DeserializeAndLoad(PJRT_Executable_DeserializeAndLoad_Args {
        client,
        serialized_executable: ser_bytes.as_ptr().cast(),
        serialized_executable_size: ser_bytes.len(),
    }))
    .loaded_executable;

    let ctx = get!(ExecuteContext_Create(PJRT_ExecuteContext_Create_Args {})).context;
    let mut mult_val = 2.0f32;
    unsafe {
        let mut add = PJRT_FFI_UserData_Add_Args {
            struct_size: PJRT_FFI_UserData_Add_Args_STRUCT_SIZE,
            extension_start: null_mut(),
            context: ctx,
            user_data: PJRT_FFI_UserData {
                type_id: USER_TYPE_ID.load(Ordering::Acquire),
                data: (&raw mut mult_val).cast(),
            },
        };
        assert_eq!(outcome(ffi_ext.user_data_add.unwrap()(&raw mut add)), Ok(()));
        // Duplicate user_data insertion fails with AlreadyExists.
        assert_eq!(outcome(ffi_ext.user_data_add.unwrap()(&raw mut add)).unwrap_err().0, PJRT_Error_Code_ALREADY_EXISTS);
    }

    let boost_opt = int_opt("boost", 5);
    let x_buf = buffer(client, &[1.0, 2.0, 3.0, 4.0], &[4], &[]);
    let a_buf = buffer(client, &[10.0, 20.0, 30.0, 40.0], &[4], &[]);
    for exe in [loaded, reloaded] {
        let arg_arr = [x_buf, a_buf];
        let arg_list = arg_arr.as_ptr();
        let mut out_arr = [null_mut(); 2];
        let mut out_list = out_arr.as_mut_ptr();
        let mut done: *mut PJRT_Event = null_mut();
        let mut opts: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
        opts.struct_size = size_of::<PJRT_ExecuteOptions>();
        opts.context = ctx;
        opts.custom_options = &raw const boost_opt;
        opts.num_custom_options = 1;
        get!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
            executable: exe,
            options: &raw mut opts,
            argument_lists: &raw const arg_list,
            num_devices: 1,
            num_args: 2,
            output_lists: &raw mut out_list,
            device_complete_events: &raw mut done,
        }));
        get!(Event_Await(PJRT_Event_Await_Args { event: done }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: done }));
        // y[i] = 2 * (x[i]*2 + 3.5 + weights[i] + 5 + 10) = 2 * (2*x[i] + 18.5 + weights[i])
        assert_eq!(values(out_arr[0]), [41.5, 46.0, 50.5, 55.0]);
        assert_eq!(values(out_arr[1]), [20.0, 30.0, 40.0, 50.0]);
        // Input `a_buf` was NOT donated by caller, so its original bytes stayed intact.
        assert_eq!(values(a_buf), [10.0, 20.0, 30.0, 40.0]);
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: out_arr[0] }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: out_arr[1] }));
    }
    assert_eq!(SIDE_EFFECT_CALLS.load(Ordering::Acquire), 2);
    assert_eq!(STAGE_DELETER_CALLS.load(Ordering::Acquire), 4);
    let rids = SEEN_RUN_IDS.lock().unwrap().clone();
    assert_eq!(rids.len(), 2);
    assert_ne!(rids[0], rids[1], "each logical execution must receive a distinct run_id");
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: reloaded }));
    assert_eq!(INST_DELETER_CALLS.load(Ordering::Acquire), 2);

    // 4. The physical result can include padding beyond the handler’s logical shape.
    let tiled_mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
      ^bb0(%x: tensor<4xf32>):
        %y = "stablehlo.custom_call"(%x) <{
          api_version = 4 : i32,
          call_target_name = "rime_test_ffi_err",
          result_tilings = [[dense<[8]> : tensor<1xindex>]]
        }> : (tensor<4xf32>) -> tensor<4xf32>
        "func.return"(%y) : (tensor<4xf32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let tiled_prog = mlir_program(tiled_mlir);
    let tiled = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const tiled_prog })).executable;
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: tiled }));
    let bad_tile = tiled_mlir.replace("[8]", "[0]");
    let invalid = mlir_program(&bad_tile);
    assert_eq!(ask!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const invalid }))
        .1.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

    // 5. Lossless FFI error code + message propagation.
    let err_mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
      ^bb0(%x: tensor<4xf32>):
        %y = "stablehlo.custom_call"(%x) <{api_version = 4 : i32, call_target_name = "rime_test_ffi_err"}> : (tensor<4xf32>) -> tensor<4xf32>
        "func.return"(%y) : (tensor<4xf32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let mut err_prog = mlir_program(err_mlir);
    let err_exe = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw mut err_prog })).executable;
    let arg_list = &raw const x_buf;
    let mut out_buf: *mut PJRT_Buffer = null_mut();
    let mut out_list = &raw mut out_buf;
    let mut opts: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    opts.struct_size = size_of::<PJRT_ExecuteOptions>();
    let (_, exec_err) = ask!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: err_exe,
        options: &raw mut opts,
        argument_lists: &raw const arg_list,
        num_devices: 1,
        num_args: 1,
        output_lists: &raw mut out_list,
    }));
    let (err_code, err_msg) = exec_err.unwrap_err();
    assert_eq!(err_code, PJRT_Error_Code_INVALID_ARGUMENT);
    assert!(err_msg.contains("bad ffi arg"), "{err_msg}");

    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: err_exe }));
    get!(ExecuteContext_Destroy(PJRT_ExecuteContext_Destroy_Args { context: ctx }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: x_buf }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: a_buf }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn ffi_per_executable_lifetime_shared_run_ids_and_bitcast_reader_lease() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    // Part 1: 2-device executable with a 3-iteration `stablehlo.while` calling a stateful FFI
    // handler proves instantiate runs ONCE per executable (not per rank or iteration), deleter runs
    // ONCE on drop, and all ranks + iterations of one logical execution share the same `run_id`.
    static INST_COUNT: AtomicUsize = AtomicUsize::new(0);
    static DROP_COUNT: AtomicUsize = AtomicUsize::new(0);
    static LOOP_TYPE_ID: AtomicI64 = AtomicI64::new(0);
    static EVENTS: Mutex<Vec<(i32, i64)>> = Mutex::new(Vec::new());

    unsafe extern "C" fn loop_deleter(ptr: *mut c_void) {
        if !ptr.is_null() {
            DROP_COUNT.fetch_add(1, Ordering::AcqRel);
            // SAFETY: allocated by `loop_instantiate`.
            drop(unsafe { Box::from_raw(ptr.cast::<i32>()) });
        }
    }

    unsafe extern "C" fn loop_instantiate(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: `frame` and `frame.api` are valid during INSTANTIATE.
        unsafe {
            INST_COUNT.fetch_add(1, Ordering::AcqRel);
            let f = &*frame;
            let api = &*f.api;
            let tid = ffi_reg_type_via_api(
                api,
                "rime_test_loop_state_v1",
                LOOP_TYPE_ID.load(Ordering::Acquire),
                Some(loop_deleter),
            );
            LOOP_TYPE_ID.store(tid, Ordering::Release);
            let val = Box::into_raw(Box::new(10i32));
            ffi_set_stage_state(api, f.ctx, XLA_FFI_ExecutionStage_INSTANTIATE, tid, val.cast())
        }
    }

    unsafe extern "C" fn loop_execute(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: `frame`, `args`, `rets`, and `api` are valid during EXECUTE.
        unsafe {
            let f = &*frame;
            let api = &*f.api;
            let delta = *ffi_get_stage_state(
                api,
                f.ctx,
                XLA_FFI_ExecutionStage_INSTANTIATE,
                LOOP_TYPE_ID.load(Ordering::Acquire),
            )
            .cast::<i32>();
            EVENTS.lock().unwrap().push(ffi_run_and_device(api, f.ctx));
            let arg = &*(*f.args.args).cast::<XLA_FFI_Buffer>();
            let ret = &*(*f.rets.rets).cast::<XLA_FFI_Buffer>();
            *ret.data.cast::<i32>() = *arg.data.cast::<i32>() + delta;
            null_mut()
        }
    }

    // SAFETY: registers a valid HOST handler bundle on the static `XLA_FFI_Api`.
    unsafe {
        ffi_reg_host_bundle(
            "rime_test_loop_add",
            XLA_FFI_Handler_Bundle {
                instantiate: Some(loop_instantiate),
                prepare: None,
                initialize: None,
                execute: Some(loop_execute),
                record: None,
            },
            0,
        );
    }

    let client = Client::new(Box::new(Host::new(2)));
    let loop_mlir = br#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<i32>) -> tensor<i32>}> ({
      ^bb0(%init: tensor<i32>):
        %c0 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
        %r:2 = "stablehlo.while"(%c0, %init) ({
        ^bb0(%i: tensor<i32>, %acc: tensor<i32>):
          %three = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
          %go = "stablehlo.compare"(%i, %three) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
          "stablehlo.return"(%go) : (tensor<i1>) -> ()
        }, {
        ^bb0(%i: tensor<i32>, %acc: tensor<i32>):
          %next = "stablehlo.composite"(%acc) <{composite_attributes = {}, decomposition = @step_add, name = "test.step_add", version = 1 : i32}> : (tensor<i32>) -> tensor<i32>
          %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
          %j = "stablehlo.add"(%i, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
          "stablehlo.return"(%j, %next) : (tensor<i32>, tensor<i32>) -> ()
        }) : (tensor<i32>, tensor<i32>) -> (tensor<i32>, tensor<i32>)
        "func.return"(%r#1) : (tensor<i32>) -> ()
      }) : () -> ()
      "func.func"() <{sym_name = "step_add", function_type = (tensor<i32>) -> tensor<i32>, sym_visibility = "private"}> ({
      ^bb0(%x: tensor<i32>):
        %y = "stablehlo.custom_call"(%x) <{api_version = 4 : i32, call_target_name = "rime_test_loop_add"}> : (tensor<i32>) -> tensor<i32>
        "func.return"(%y) : (tensor<i32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;

    let compile_opts = [0x1a_u8, 7, 0x28, 2, 0x60, 1, 0x90, 1, 1];
    let exe = client.compile(loop_mlir, &compile_opts).expect("compile 2-device while custom call");
    assert_eq!(INST_COUNT.load(Ordering::Acquire), 1, "instantiate must run once per executable");
    let shape_s32 = Shape { element: Element::S32, dims: vec![] };
    let b0 = client.buffer(0, Space::Device, shape_s32.clone(), &5i32.to_le_bytes()).unwrap();
    let b1 = client.buffer(1, Space::Device, shape_s32.clone(), &7i32.to_le_bytes()).unwrap();

    for (expected0, expected1) in [(35i32, 37i32), (35i32, 37i32)] {
        let outs = exe.execute(&[&b0, &b1], &[], &[]).unwrap();
        for (idx, (bufs, done)) in outs.into_iter().enumerate() {
            done.wait().unwrap();
            let mut got = [0u8; 4];
            bufs[0].read(0, &mut got).unwrap();
            assert_eq!(i32::from_le_bytes(got), if idx == 0 { expected0 } else { expected1 });
        }
    }
    assert_eq!(INST_COUNT.load(Ordering::Acquire), 1);
    let evs = EVENTS.lock().unwrap().clone();
    assert_eq!(evs.len(), 12);
    let run1 = evs[0].1;
    let run2 = evs[6].1;
    assert!(run1 > 0 && run2 > 0 && run1 != run2);
    assert!(evs[..6].iter().all(|&(_, r)| r == run1));
    assert!(evs[6..].iter().all(|&(_, r)| r == run2));
    assert!(evs[..6].iter().any(|&(d, _)| d == 0) && evs[..6].iter().any(|&(d, _)| d == 1));
    drop(exe);
    assert_eq!(DROP_COUNT.load(Ordering::Acquire), 1, "instantiate state must drop once with executable");

    // Part 2: bitcasting an in-flight buffer inside a callback and donating the new handle must
    // inherit the active reader lease and trigger a private copy instead of corrupting the live read.
    struct BitcastOnCallback {
        live: Arc<Buffer>,
        clobber: Executable,
    }
    impl crate::client::Transfers for BitcastOnCallback {
        fn send(&self, _: i64, _: &[u8]) -> Result<(), Error> {
            let bitcasted = self.live.bitcast(Shape { element: Element::U32, dims: vec![4] })?;
            let (_, done) = self.clobber.execute(&[&bitcasted], &[], &[])?.remove(0);
            done.wait()
        }
        fn receive(&self, _: i64, _: &mut [u8]) -> Result<(), Error> {
            Ok(())
        }
    }

    let c1 = Client::new(Box::new(Host::new(1)));
    let clobber_mlir = br#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4xui32>) -> tensor<4xui32>, arg_attrs = [{tf.aliasing_output = 0 : i32}]}> ({
      ^bb0(%x: tensor<4xui32>):
        %k = "stablehlo.constant"() <{value = dense<99> : tensor<4xui32>}> : () -> tensor<4xui32>
        "func.return"(%k) : (tensor<4xui32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let clobber = c1.compile(clobber_mlir, &[]).expect("compile donating clobber");
    let outer_mlir = br#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
      ^bb0(%x: tensor<4xf32>):
        %t0 = "stablehlo.create_token"() : () -> !stablehlo.token
        %one = "stablehlo.constant"() <{value = dense<1.0> : tensor<4xf32>}> : () -> tensor<4xf32>
        %t1 = "stablehlo.send"(%one, %t0) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>, is_host_transfer = true}> : (tensor<4xf32>, !stablehlo.token) -> !stablehlo.token
        %b:2 = "stablehlo.optimization_barrier"(%x, %t1) : (tensor<4xf32>, !stablehlo.token) -> (tensor<4xf32>, !stablehlo.token)
        %y = "stablehlo.add"(%b#0, %one) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
        "func.return"(%y) : (tensor<4xf32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let outer = c1.compile(outer_mlir, &[]).expect("compile outer transfer reader");
    let fvals = [1.0f32, 2.0, 3.0, 4.0];
    let fbytes: Vec<u8> = fvals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x_buf = Arc::new(c1.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, &fbytes).unwrap());
    let cb = Arc::new(BitcastOnCallback { live: Arc::clone(&x_buf), clobber });
    let (outs, done) = outer.execute(&[x_buf.as_ref()], &[], &[cb as Arc<dyn crate::client::Transfers>]).unwrap().remove(0);
    done.wait().unwrap();
    let mut out_bytes = [0u8; 16];
    outs[0].read(0, &mut out_bytes).unwrap();
    let got: Vec<f32> = out_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    assert_eq!(got, [2.0, 3.0, 4.0, 5.0]);
}

fn launch_single_input(
    loaded: *mut PJRT_LoadedExecutable,
    input: *mut PJRT_Buffer,
    launch_id: i32,
) -> Result<(*mut PJRT_Buffer, *mut PJRT_Event), (c_int, String)> {
    let arguments = [input];
    let mut results = [null_mut()];
    let mut done = [null_mut()];
    let (given, wanted) = (arguments.as_ptr(), results.as_mut_ptr());
    let mut exec_opts: PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
    exec_opts.struct_size = size_of::<PJRT_ExecuteOptions>();
    exec_opts.launch_id = launch_id;
    let (_, res) = ask!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: loaded,
        options: &raw mut exec_opts,
        argument_lists: &raw const given,
        num_devices: 1,
        num_args: 1,
        output_lists: &raw const wanted,
        device_complete_events: done.as_mut_ptr(),
    }));
    res?;
    Ok((results[0], done[0]))
}

fn run_single_input(loaded: *mut PJRT_LoadedExecutable, input: *mut PJRT_Buffer) -> Result<Vec<f32>, (c_int, String)> {
    let (result, done) = launch_single_input(loaded, input, 0)?;
    let (_, wait_res) = ask!(Event_Await(PJRT_Event_Await_Args { event: done }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: done }));
    if let Err(err) = wait_res {
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: result }));
        return Err(err);
    }
    let out = values(result);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: result }));
    Ok(out)
}

#[test]
fn client_load_compile_options_canonical_shape_tracking_and_poison() {
    let client = open();
    let devices = get!(Client_Devices(PJRT_Client_Devices_Args { client }));
    let dev0 = list(devices.devices, devices.num_devices)[0];

    // 1. Offline compile with non-empty CompileOptionsProto -> Executable_GetCompileOptions -> Client_Load -> Execute.
    let topo_name = "offline_host:2";
    let topo = get!(TopologyDescription_Create(PJRT_TopologyDescription_Create_Args {
        topology_name: topo_name.as_ptr().cast(),
        topology_name_size: topo_name.len(),
    }))
    .topology;
    let mlir = include_bytes!("../../tests/fixtures/add_one.1.27.3.mixed.mlirbc");
    let prog = mlir_program_bytes(mlir);
    let compile_opts: &[u8] = include_bytes!("../../tests/fixtures/compile_options.pb");
    let offline = get!(Compile(PJRT_Compile_Args {
        topology: topo,
        program: &raw const prog,
        compile_options: compile_opts.as_ptr().cast(),
        compile_options_size: compile_opts.len(),
    }))
    .executable;

    let got_opts = get!(Executable_GetCompileOptions(PJRT_Executable_GetCompileOptions_Args {
        executable: offline,
    }));
    let opts_bytes = list(got_opts.serialized_bytes.cast::<u8>(), got_opts.serialized_bytes_size);
    assert_eq!(opts_bytes, compile_opts);
    // SAFETY: `serialized_compile_options` and its deleter came directly from `Executable_GetCompileOptions`.
    unsafe {
        got_opts.serialized_compile_options_deleter.expect("deleter")(got_opts.serialized_compile_options);
    }

    // Load directly onto the live client (reusing stored options when `compile_options` is null).
    let loaded = get!(Client_Load(PJRT_Client_Load_Args { client, executable: offline })).loaded_executable;
    let input = buffer(client, &[1.0, 2.5, -1.0], &[3], &[]);
    assert_eq!(run_single_input(loaded, input), Ok(vec![2.0, 3.5, 0.0]));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: input }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: offline }));

    // 2. TopologyDescription_MakeCanonicalShapeForMemorySpace (device, pinned_host, scalar, token, invalid).
    let check_shape = |kind_id: c_int, elem: PJRT_Buffer_Type, dims: &[i64]| {
        let out = get!(TopologyDescription_MakeCanonicalShapeForMemorySpace(
            PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
                topology: topo,
                memory_space_kind_id: kind_id,
                dims: if dims.is_empty() { null() } else { dims.as_ptr() },
                num_dims: dims.len(),
                element_type: elem,
            }
        ));
        let bytes = list(out.serialized_shape.cast::<u8>(), out.serialized_shape_size).to_vec();
        // SAFETY: `serialized_shape` and its deleter came directly from MakeCanonicalShapeForMemorySpace.
        unsafe { out.serialized_shape_deleter.expect("deleter")(out.serialized_shape) };
        crate::options::read_shape_proto(&bytes).expect("valid ShapeProto")
    };
    assert_eq!(
        check_shape(Space::Device as c_int, Element::Bf16.code(), &[2, 4, 8]),
        (Element::Bf16.xla_ffi_dtype(), vec![2, 4, 8], Some((vec![2, 1, 0], 0)))
    );
    assert_eq!(
        check_shape(Space::PinnedHost as c_int, Element::F32.code(), &[3, 5]),
        (Element::F32.xla_ffi_dtype(), vec![3, 5], Some((vec![1, 0], crate::options::XLA_HOST_MEMORY_SPACE)))
    );
    assert_eq!(
        check_shape(Space::Device as c_int, Element::F32.code(), &[]),
        (Element::F32.xla_ffi_dtype(), vec![], Some((vec![], 0)))
    );
    assert_eq!(check_shape(Space::Device as c_int, PJRT_Buffer_Type_TOKEN, &[]), (XLA_FFI_DataType_TOKEN, vec![], None));
    let (_, bad_kind) = ask!(TopologyDescription_MakeCanonicalShapeForMemorySpace(
        PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace_Args {
            topology: topo,
            memory_space_kind_id: 99,
            element_type: Element::F32.code(),
        }
    ));
    assert_eq!(bad_kind.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    get!(TopologyDescription_Destroy(PJRT_TopologyDescription_Destroy_Args { topology: topo }));

    // 3. Device_CreateAsyncTrackingEvent / Destroy + Device_PoisonExecution.
    let desc = "step-trace";
    let tracked = get!(Device_CreateAsyncTrackingEvent(PJRT_Device_CreateAsyncTrackingEvent_Args {
        device: dev0,
        description: desc.as_ptr().cast(),
        description_size: desc.len(),
    }))
    .event;
    assert!(!tracked.is_null());
    get!(AsyncTrackingEvent_Destroy(PJRT_AsyncTrackingEvent_Destroy_Args { event: tracked }));

    let msg = "aborted launch";
    let poisoned = get!(Device_PoisonExecution(PJRT_Device_PoisonExecution_Args {
        device: dev0,
        launch_id: 7,
        error_code: PJRT_Error_Code_ABORTED,
        error_message: msg.as_ptr().cast(),
        error_message_size: msg.len(),
    }));
    assert!(!poisoned.poisoned);
    let (_, ok_poison) = ask!(Device_PoisonExecution(PJRT_Device_PoisonExecution_Args {
        device: dev0,
        launch_id: 7,
        error_code: PJRT_Error_Code_OK,
    }));
    assert_eq!(ok_poison.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn error_alias_control_dependency_raw_future_and_async_h2d_buffers() {
    let client = open();
    let devices = get!(Client_Devices(PJRT_Client_Devices_Args { client }));
    let dev0 = list(devices.devices, devices.num_devices)[0];
    let mem0 = get!(Device_DefaultMemory(PJRT_Device_DefaultMemory_Args { device: dev0 })).memory;

    let mlir = include_bytes!("../../tests/fixtures/add_one.1.27.3.mixed.mlirbc");
    let prog = mlir_program_bytes(mlir);
    let loaded = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const prog })).executable;
    let donate_mlir = r#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<3xf32>) -> tensor<3xf32>, arg_attrs = [{tf.aliasing_output = 0 : i32}]}> ({
      ^bb0(%x: tensor<3xf32>):
        %k = "stablehlo.constant"() <{value = dense<99.0> : tensor<3xf32>}> : () -> tensor<3xf32>
        %y = "stablehlo.add"(%x, %k) : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
        "func.return"(%y) : (tensor<3xf32>) -> ()
      }) : () -> ()
    }) : () -> ()"#;
    let donate_prog = mlir_program(donate_mlir);
    let donating_loaded = get!(Client_Compile(PJRT_Client_Compile_Args {
        client,
        program: &raw const donate_prog,
    }))
    .executable;

    // 1. Client_CreateErrorBuffer (full struct with binary payload + older pre-payload struct_size).
    let err_msg = "injected error";
    let key = "rime.test.payload";
    let val = b"\x01\x02\x00\xff";
    let payload = PJRT_NamedValue {
        struct_size: size_of::<PJRT_NamedValue>(),
        extension_start: null_mut(),
        name: key.as_ptr().cast(),
        name_size: key.len(),
        type_: PJRT_NamedValue_kString,
        value: PJRT_NamedValue_Value { string_value: val.as_ptr().cast() },
        value_size: val.len(),
    };
    let dims3 = [3i64];
    let err_buf = get!(Client_CreateErrorBuffer(PJRT_Client_CreateErrorBuffer_Args {
        client,
        error_code: PJRT_Error_Code_RESOURCE_EXHAUSTED,
        error_message: err_msg.as_ptr().cast(),
        error_message_size: err_msg.len(),
        shape_dims: dims3.as_ptr(),
        shape_num_dims: 1,
        shape_element_type: Element::F32.code(),
        memory: mem0,
        payload: &raw const payload,
        num_payload: 1,
    }))
    .buffer;
    let ready_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: err_buf })).event;
    assert!(get!(Event_IsReady(PJRT_Event_IsReady_Args { event: ready_ev })).is_ready);
    // Inspect payload directly on the PJRT_Error from Event_Error.
    let collect_error_payloads = |event: *mut PJRT_Event| -> (c_int, String, Vec<(String, Vec<u8>)>) {
        let mut err_args: PJRT_Event_Error_Args = unsafe { std::mem::zeroed() };
        err_args.struct_size = size_of::<PJRT_Event_Error_Args>();
        err_args.event = event;
        let raw_err = unsafe { API.0.Event_Error.unwrap()(&raw mut err_args) };
        assert!(!raw_err.is_null());
        let mut seen: Vec<(String, Vec<u8>)> = Vec::new();
        unsafe extern "C" fn collect_payload(
            k: *const c_char,
            ks: usize,
            v: *const c_char,
            vs: usize,
            user: *mut c_void,
        ) {
            // SAFETY: `user` points to `seen` for the duration of `Error_ForEachPayload`.
            unsafe {
                let out = &mut *user.cast::<Vec<(String, Vec<u8>)>>();
                out.push((string(k, ks), list(v.cast::<u8>(), vs).to_vec()));
            }
        }
        get!(Error_ForEachPayload(PJRT_Error_ForEachPayload_Args {
            error: raw_err,
            visitor: Some(collect_payload),
            user_arg: (&raw mut seen).cast(),
        }));
        let (code, msg) = outcome(raw_err).unwrap_err();
        (code, msg, seen)
    };
    let (ecode, emsg, seen_payloads) = collect_error_payloads(ready_ev);
    assert_eq!(seen_payloads, vec![(key.to_owned(), val.to_vec())]);
    assert_eq!((ecode, emsg), (PJRT_Error_Code_RESOURCE_EXHAUSTED, err_msg.to_owned()));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: ready_ev }));
    assert_eq!(run_single_input(loaded, err_buf), Err((PJRT_Error_Code_RESOURCE_EXHAUSTED, err_msg.to_owned())));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: err_buf }));

    // TOKEN CreateErrorBuffer preserves TOKEN metadata through CopyToDevice and DonateWithControlDependency.
    let tok_err = get!(Client_CreateErrorBuffer(PJRT_Client_CreateErrorBuffer_Args {
        client,
        error_code: PJRT_Error_Code_INTERNAL,
        error_message: err_msg.as_ptr().cast(),
        error_message_size: err_msg.len(),
        shape_element_type: PJRT_Buffer_Type_TOKEN,
        memory: mem0,
    }))
    .buffer;
    assert_eq!(get!(Buffer_ElementType(PJRT_Buffer_ElementType_Args { buffer: tok_err })).type_, PJRT_Buffer_Type_TOKEN);
    assert_eq!(get!(Buffer_Dimensions(PJRT_Buffer_Dimensions_Args { buffer: tok_err })).num_dims, 0);
    let dev1 = list(devices.devices, devices.num_devices)[1];
    let tok_copy = get!(Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args { buffer: tok_err, dst_device: dev1 })).dst_buffer;
    assert_eq!(get!(Buffer_ElementType(PJRT_Buffer_ElementType_Args { buffer: tok_copy })).type_, PJRT_Buffer_Type_TOKEN);
    let fire_dep = |donated: &PJRT_Buffer_DonateWithControlDependency_Args, code: c_int| {
        let mut cb = PJRT_Buffer_DonateWithControlDependency_Callback_Args {
            struct_size: size_of::<PJRT_Buffer_DonateWithControlDependency_Callback_Args>(),
            callback_data: donated.callback_data,
            error_code: code,
            error_message: if code == PJRT_Error_Code_OK { null() } else { err_msg.as_ptr().cast() },
            error_message_size: if code == PJRT_Error_Code_OK { 0 } else { err_msg.len() },
        };
        unsafe { donated.dependency_ready_callback.unwrap()(&raw mut cb) };
    };
    let tok_dep = get!(Buffer_DonateWithControlDependency(PJRT_Buffer_DonateWithControlDependency_Args {
        buffer: tok_copy,
    }));
    assert_eq!(
        get!(Buffer_ElementType(PJRT_Buffer_ElementType_Args { buffer: tok_dep.out_buffer })).type_,
        PJRT_Buffer_Type_TOKEN
    );
    fire_dep(&tok_dep, PJRT_Error_Code_OK);
    let tok_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: tok_dep.out_buffer })).event;
    assert_eq!(ask!(Event_Await(PJRT_Event_Await_Args { event: tok_ev })).1.unwrap_err().0, PJRT_Error_Code_INTERNAL);
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: tok_ev }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: tok_dep.out_buffer }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: tok_copy }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: tok_err }));

    // Pre-payload struct_size caller must still succeed.
    let mut old_err_args: PJRT_Client_CreateErrorBuffer_Args = unsafe { std::mem::zeroed() };
    old_err_args.struct_size = PJRT_Client_CreateErrorBuffer_Args::SIZE;
    old_err_args.client = client;
    old_err_args.error_code = PJRT_Error_Code_ABORTED;
    old_err_args.error_message = err_msg.as_ptr().cast();
    old_err_args.error_message_size = err_msg.len();
    old_err_args.shape_dims = dims3.as_ptr();
    old_err_args.shape_num_dims = 1;
    old_err_args.shape_element_type = Element::F32.code();
    old_err_args.memory = mem0;
    assert_eq!(outcome(unsafe { API.0.Client_CreateErrorBuffer.unwrap()(&raw mut old_err_args) }), Ok(()));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: old_err_args.buffer }));

    let finish_raw = |fut: PJRT_Buffer_CopyRawToHostFuture_Args, code: c_int, dst: *mut c_void| {
        let mut cb = PJRT_Buffer_CopyRawToHostFuture_Callback_Args {
            struct_size: size_of::<PJRT_Buffer_CopyRawToHostFuture_Callback_Args>(),
            callback_data: fut.callback_data,
            error_code: code,
            error_message: if code == PJRT_Error_Code_OK { null() } else { err_msg.as_ptr().cast() },
            error_message_size: if code == PJRT_Error_Code_OK { 0 } else { err_msg.len() },
            dst,
        };
        unsafe { fut.future_ready_callback.unwrap()(&raw mut cb) };
        let (_, wait_res) = ask!(Event_Await(PJRT_Event_Await_Args { event: fut.event }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: fut.event }));
        wait_res
    };

    // 2. Client_CreateAliasBuffer + Client_FulfillAliasBuffer:
    //    - `MaybeUninit` leaving `args.client` UNINITIALIZED (matching upstream OpenXLA client)
    //    - symmetric copy-on-write on source/alias/sister-alias donation & CopyRawFuture
    //    - atomic transitive cycle (`A <- B <- A`) rejection without closure retention
    let fulfill_without_client = |cb: *mut PJRT_FulfillAliasBufferCallback, src: *mut PJRT_Buffer| {
        let mut args = std::mem::MaybeUninit::<PJRT_Client_FulfillAliasBuffer_Args>::uninit();
        let ptr = args.as_mut_ptr();
        // SAFETY: writes every field OpenXLA initializes while deliberately leaving `client` uninitialized.
        unsafe {
            (&raw mut (*ptr).struct_size).write(PJRT_Client_FulfillAliasBuffer_Args_STRUCT_SIZE);
            (&raw mut (*ptr).extension_start).write(null_mut());
            (&raw mut (*ptr).buffer).write(src);
            (&raw mut (*ptr).status_code).write(PJRT_Error_Code_OK);
            (&raw mut (*ptr).error_message).write(null());
            (&raw mut (*ptr).error_message_size).write(0);
            (&raw mut (*ptr).fulfill_alias_buffer_cb).write(cb);
            outcome(API.0.Client_FulfillAliasBuffer.unwrap()(ptr))
        }
    };
    let make_alias = || {
        get!(Client_CreateAliasBuffer(PJRT_Client_CreateAliasBuffer_Args {
            client,
            memory: mem0,
            shape_dims: dims3.as_ptr(),
            shape_num_dims: 1,
            shape_element_type: Element::F32.code(),
        }))
    };
    let alias1 = make_alias();
    let ev_a1 = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: alias1.alias_buffer })).event;
    assert!(!get!(Event_IsReady(PJRT_Event_IsReady_Args { event: ev_a1 })).is_ready);
    let alias_chain = make_alias();
    assert_eq!(fulfill_without_client(alias_chain.fulfill_alias_buffer_cb, alias1.alias_buffer), Ok(()));
    let real1 = buffer(client, &[4.0, 5.0, 6.0], &[3], &[]);
    assert_eq!(fulfill_without_client(alias1.fulfill_alias_buffer_cb, real1), Ok(()));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: real1 }));
    get!(Event_Await(PJRT_Event_Await_Args { event: ev_a1 }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: ev_a1 }));
    assert_eq!(values(alias1.alias_buffer), vec![4.0, 5.0, 6.0]);
    assert_eq!(run_single_input(loaded, alias_chain.alias_buffer), Ok(vec![5.0, 6.0, 7.0]));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: alias1.alias_buffer }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: alias_chain.alias_buffer }));

    // Symmetric COW witness: Fulfill A and sister A2 from S, start CopyRawFuture(A), donate S
    // in-place -> S must copy-on-write without mutating A/A2/CopyRawFuture; then donate A in-place
    // -> A must copy-on-write without mutating sister A2.
    let shared_src = buffer(client, &[10.0, 20.0, 30.0], &[3], &[]);
    let alias_a = make_alias();
    let alias_a2 = make_alias();
    assert_eq!(fulfill_without_client(alias_a.fulfill_alias_buffer_cb, shared_src), Ok(()));
    assert_eq!(fulfill_without_client(alias_a2.fulfill_alias_buffer_cb, shared_src), Ok(()));
    let raw_alias_fut = get!(Buffer_CopyRawToHostFuture(PJRT_Buffer_CopyRawToHostFuture_Args {
        buffer: alias_a.alias_buffer,
        offset: 0,
        transfer_size: 12,
    }));
    assert_eq!(run_single_input(donating_loaded, shared_src), Ok(vec![109.0, 119.0, 129.0]));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: shared_src }));
    let mut alias_dst = [0f32; 3];
    assert_eq!(finish_raw(raw_alias_fut, PJRT_Error_Code_OK, alias_dst.as_mut_ptr().cast()), Ok(()));
    assert_eq!(alias_dst, [10.0, 20.0, 30.0]);
    assert_eq!(run_single_input(donating_loaded, alias_a.alias_buffer), Ok(vec![109.0, 119.0, 129.0]));
    assert_eq!(values(alias_a2.alias_buffer), vec![10.0, 20.0, 30.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: alias_a.alias_buffer }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: alias_a2.alias_buffer }));

    // Transitive cycle `A <- B <- A` rejected atomically without leaking closures.
    let cyc_a = make_alias();
    let cyc_b = make_alias();
    assert_eq!(fulfill_without_client(cyc_a.fulfill_alias_buffer_cb, cyc_b.alias_buffer), Ok(()));
    assert_eq!(
        fulfill_without_client(cyc_b.fulfill_alias_buffer_cb, cyc_a.alias_buffer).unwrap_err().0,
        PJRT_Error_Code_INVALID_ARGUMENT
    );
    let cyc_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: cyc_a.alias_buffer })).event;
    assert_eq!(
        ask!(Event_Await(PJRT_Event_Await_Args { event: cyc_ev })).1.unwrap_err().0,
        PJRT_Error_Code_INVALID_ARGUMENT
    );
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: cyc_ev }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: cyc_a.alias_buffer }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: cyc_b.alias_buffer }));

    let alias_dropped = make_alias();
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: alias_dropped.alias_buffer }));
    get!(Client_FulfillAliasBuffer(PJRT_Client_FulfillAliasBuffer_Args {
        status_code: PJRT_Error_Code_ABORTED,
        error_message: err_msg.as_ptr().cast(),
        error_message_size: err_msg.len(),
        fulfill_alias_buffer_cb: alias_dropped.fulfill_alias_buffer_cb,
    }));

    // 3. Buffer_DonateWithControlDependency: non-blocking Execute + ToHostBuffer BEFORE
    //    dependency_ready_callback, plus real Device_PoisonExecution on an in-flight launch_id.
    let src_dep = buffer(client, &[10.0, 20.0, 30.0], &[3], &[]);
    let donated = get!(Buffer_DonateWithControlDependency(PJRT_Buffer_DonateWithControlDependency_Args {
        buffer: src_dep,
    }));
    assert!(get!(Buffer_IsDeleted(PJRT_Buffer_IsDeleted_Args { buffer: src_dep })).is_deleted);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: src_dep }));
    let dep_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: donated.out_buffer })).event;
    assert!(!get!(Event_IsReady(PJRT_Event_IsReady_Args { event: dep_ev })).is_ready);
    // Start BOTH Buffer_ToHostBuffer and LoadedExecutable_Execute BEFORE dependency_ready_callback fires!
    let mut async_host = [0f32; 3];
    let async_d2h = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
        src: donated.out_buffer,
        dst: async_host.as_mut_ptr().cast(),
        dst_size: 12,
    }))
    .event;
    assert!(!get!(Event_IsReady(PJRT_Event_IsReady_Args { event: async_d2h })).is_ready);
    let (dep_run_out, dep_run_done) = launch_single_input(loaded, donated.out_buffer, 11).unwrap();
    assert!(!get!(Event_IsReady(PJRT_Event_IsReady_Args { event: dep_run_done })).is_ready);
    fire_dep(&donated, PJRT_Error_Code_OK);
    get!(Event_Await(PJRT_Event_Await_Args { event: dep_ev }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: dep_ev }));
    get!(Event_Await(PJRT_Event_Await_Args { event: async_d2h }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: async_d2h }));
    assert_eq!(async_host, [10.0, 20.0, 30.0]);
    get!(Event_Await(PJRT_Event_Await_Args { event: dep_run_done }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: dep_run_done }));
    assert_eq!(values(dep_run_out), vec![11.0, 21.0, 31.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: dep_run_out }));

    // Fulfilling an alias from a pending control-donated buffer preserves host_gated across Execute & CopyTo.
    let gated_src = buffer(client, &[2.0, 3.0, 4.0], &[3], &[]);
    let gated_dep = get!(Buffer_DonateWithControlDependency(PJRT_Buffer_DonateWithControlDependency_Args {
        buffer: gated_src,
    }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: gated_src }));
    let gated_alias = make_alias();
    assert_eq!(fulfill_without_client(gated_alias.fulfill_alias_buffer_cb, gated_dep.out_buffer), Ok(()));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: gated_dep.out_buffer }));
    let (ga_out, ga_done) = launch_single_input(loaded, gated_alias.alias_buffer, 0).unwrap();
    let ga_copy = get!(Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args {
        buffer: gated_alias.alias_buffer,
        dst_device: dev1,
    }))
    .dst_buffer;
    let ga_copy_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: ga_copy })).event;
    assert!(!get!(Event_IsReady(PJRT_Event_IsReady_Args { event: ga_done })).is_ready);
    assert!(!get!(Event_IsReady(PJRT_Event_IsReady_Args { event: ga_copy_ev })).is_ready);
    fire_dep(&gated_dep, PJRT_Error_Code_OK);
    get!(Event_Await(PJRT_Event_Await_Args { event: ga_done }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: ga_done }));
    get!(Event_Await(PJRT_Event_Await_Args { event: ga_copy_ev }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: ga_copy_ev }));
    assert_eq!(values(ga_out), vec![3.0, 4.0, 5.0]);
    assert_eq!(values(ga_copy), vec![2.0, 3.0, 4.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: ga_out }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: ga_copy }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: gated_alias.alias_buffer }));

    // Device_PoisonExecution poisons the earliest unfinished launch matching `launch_id=42` with payload,
    // without holding the launches lock across re-entrant `Event_OnReady` callbacks and with output
    // buffer readiness already visible to the callback (no deadlock awaiting output inside OnReady).
    let poison_src = buffer(client, &[1.0, 2.0, 3.0], &[3], &[]);
    let poison_dep = get!(Buffer_DonateWithControlDependency(PJRT_Buffer_DonateWithControlDependency_Args {
        buffer: poison_src,
    }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: poison_src }));
    let (poison_out, poison_done) = launch_single_input(loaded, poison_dep.out_buffer, 42).unwrap();
    let mut reentrant_called = false;
    struct ReentrantCtx {
        dev: *mut PJRT_Device,
        out: *mut PJRT_Buffer,
        called: *mut bool,
    }
    let mut rctx = ReentrantCtx { dev: dev0, out: poison_out, called: &raw mut reentrant_called };
    unsafe extern "C" fn on_poison_reenter(err: *mut PJRT_Error, user: *mut c_void) {
        let _ = outcome(err);
        // SAFETY: `user` points to `rctx` on stack until `poison_call` returns.
        let (dev, out, called) = unsafe {
            let ctx = &*user.cast::<ReentrantCtx>();
            (ctx.dev, ctx.out, ctx.called)
        };
        let out_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: out })).event;
        assert_eq!(
            ask!(Event_Await(PJRT_Event_Await_Args { event: out_ev })).1.unwrap_err().0,
            PJRT_Error_Code_ABORTED
        );
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: out_ev }));
        let msg = "reentrant";
        let poisoned = get!(Device_PoisonExecution(PJRT_Device_PoisonExecution_Args {
            device: dev,
            launch_id: 42,
            error_code: PJRT_Error_Code_ABORTED,
            error_message: msg.as_ptr().cast(),
            error_message_size: msg.len(),
        }))
        .poisoned;
        assert!(!poisoned);
        // SAFETY: `called` points to `reentrant_called` on stack until `poison_call` returns.
        unsafe {
            *called = true;
        }
    }
    get!(Event_OnReady(PJRT_Event_OnReady_Args {
        event: poison_done,
        callback: Some(on_poison_reenter),
        user_arg: (&raw mut rctx).cast(),
    }));
    let poison_call = |id: i32, with_payload: bool| {
        get!(Device_PoisonExecution(PJRT_Device_PoisonExecution_Args {
            device: dev0,
            launch_id: id,
            error_code: PJRT_Error_Code_ABORTED,
            error_message: err_msg.as_ptr().cast(),
            error_message_size: err_msg.len(),
            payload: if with_payload { &raw const payload } else { null() },
            num_payload: usize::from(with_payload),
        }))
        .poisoned
    };
    assert!(poison_call(42, true));
    assert!(reentrant_called);
    let poison_out_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: poison_out })).event;
    let (pcode, pmsg, ppayloads) = collect_error_payloads(poison_out_ev);
    assert_eq!(
        (pcode, pmsg, ppayloads),
        (PJRT_Error_Code_ABORTED, err_msg.to_owned(), vec![(key.to_owned(), val.to_vec())])
    );
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: poison_out_ev }));
    fire_dep(&poison_dep, PJRT_Error_Code_OK);
    assert!(!poison_call(42, false));
    assert_eq!(ask!(Event_Await(PJRT_Event_Await_Args { event: poison_done })).1.unwrap_err().0, PJRT_Error_Code_ABORTED);
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: poison_done }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: poison_out }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: poison_dep.out_buffer }));

    // 4. Buffer_CopyRawToHostFuture: survives deletion of source buffer before callback fires + 0-byte + error callback.
    let raw_fut = get!(Buffer_CopyRawToHostFuture(PJRT_Buffer_CopyRawToHostFuture_Args {
        buffer: donated.out_buffer,
        offset: 4,
        transfer_size: 8,
    }));
    let zero_fut = get!(Buffer_CopyRawToHostFuture(PJRT_Buffer_CopyRawToHostFuture_Args {
        buffer: donated.out_buffer,
        offset: 0,
        transfer_size: 0,
    }));
    let err_fut = get!(Buffer_CopyRawToHostFuture(PJRT_Buffer_CopyRawToHostFuture_Args {
        buffer: donated.out_buffer,
        offset: 0,
        transfer_size: 4,
    }));
    get!(Buffer_Delete(PJRT_Buffer_Delete_Args { buffer: donated.out_buffer }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: donated.out_buffer }));
    let mut dst_slice = [0f32; 2];
    assert_eq!(finish_raw(raw_fut, PJRT_Error_Code_OK, dst_slice.as_mut_ptr().cast()), Ok(()));
    assert_eq!(dst_slice, [20.0, 30.0]);
    assert_eq!(finish_raw(zero_fut, PJRT_Error_Code_OK, null_mut()), Ok(()));
    assert_eq!(
        finish_raw(err_fut, PJRT_Error_Code_DEADLINE_EXCEEDED, null_mut()).unwrap_err().0,
        PJRT_Error_Code_DEADLINE_EXCEEDED
    );

    // 5. AsyncHostToDeviceTransferManager: single-shot, multi-chunk, strided TransferLiteral, SetBufferError, incomplete Destroy.
    let dims4 = [4i64];
    let dims23 = [2i64, 3];
    let dims2 = [2i64];
    let make_spec = |dims: &[i64]| PJRT_ShapeSpec {
        struct_size: size_of::<PJRT_ShapeSpec>(),
        extension_start: null_mut(),
        dims: dims.as_ptr(),
        num_dims: dims.len(),
        element_type: Element::F32.code(),
    };
    let mut specs = [make_spec(&dims3), make_spec(&dims4), make_spec(&dims23), make_spec(&dims2), make_spec(&dims2)];
    let mgr = get!(Client_CreateBuffersForAsyncHostToDevice(
        PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
            client,
            shape_specs: specs.as_mut_ptr(),
            num_shape_specs: specs.len(),
            memory: mem0,
        }
    ))
    .transfer_manager;
    assert_eq!(
        get!(AsyncHostToDeviceTransferManager_Device(PJRT_AsyncHostToDeviceTransferManager_Device_Args {
            transfer_manager: mgr,
        }))
        .device_out,
        dev0
    );
    assert_eq!(
        get!(AsyncHostToDeviceTransferManager_BufferCount(
            PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args { transfer_manager: mgr }
        ))
        .buffer_count,
        5
    );
    assert_eq!(
        get!(AsyncHostToDeviceTransferManager_BufferSize(
            PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args { transfer_manager: mgr, buffer_index: 2 }
        ))
        .buffer_size,
        24
    );
    get!(AsyncHostToDeviceTransferManager_AddMetadata(
        PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args {
            transfer_manager: mgr,
            transfer_metadata: &raw const payload,
            num_metadata: 1,
        }
    ));
    // Verify metadata was retained rather than discarded.
    assert_eq!(
        unsafe { behind::<_, AsyncH2DHandle>(mgr).unwrap().manager.metadata() },
        vec![(key.to_owned(), MetadataValue::Bytes(val.to_vec()))]
    );
    let bufs: Vec<*mut PJRT_Buffer> = (0..5)
        .map(|i| {
            get!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
                PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
                    transfer_manager: mgr,
                    buffer_index: i,
                }
            ))
            .buffer_out
        })
        .collect();
    // Second retrieve on same slot fails with FailedPrecondition.
    let (_, dup_ret) = ask!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args { transfer_manager: mgr, buffer_index: 0 }
    ));
    assert_eq!(dup_ret.unwrap_err().0, PJRT_Error_Code_FAILED_PRECONDITION);

    // Single-threaded RetrieveBuffer -> Execute -> TransferData (must return async without deadlocking!).
    let (h2d_out, h2d_done) = launch_single_input(loaded, bufs[0], 0).unwrap();
    assert!(!get!(Event_IsReady(PJRT_Event_IsReady_Args { event: h2d_done })).is_ready);
    let send_chunk = |idx: c_int, data: &[f32], offset: i64, is_last: bool| {
        let td = get!(AsyncHostToDeviceTransferManager_TransferData(
            PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
                transfer_manager: mgr,
                buffer_index: idx,
                data: data.as_ptr().cast(),
                offset,
                transfer_size: size_of_val(data) as i64,
                is_last_transfer: is_last,
            }
        ));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: td.done_with_h2d_transfer }));
    };
    send_chunk(0, &[7.0, 8.0, 9.0], 0, true);
    get!(Event_Await(PJRT_Event_Await_Args { event: h2d_done }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: h2d_done }));
    assert_eq!(values(h2d_out), vec![8.0, 9.0, 10.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: h2d_out }));
    send_chunk(1, &[1.0, 2.0], 0, false);
    send_chunk(1, &[3.0, 4.0], 8, true);

    // Buffer 2: TransferLiteral with column-major [2, 3] layout (`minor_to_major = [0, 1]`).
    let col_major = [1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0];
    let m2m = [0i64, 1];
    let mut col_layout = tiled_memory_layout(&m2m);
    let tl2 = get!(AsyncHostToDeviceTransferManager_TransferLiteral(
        PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args {
            transfer_manager: mgr,
            buffer_index: 2,
            data: col_major.as_ptr().cast(),
            shape_dims: dims23.as_ptr(),
            shape_num_dims: 2,
            shape_element_type: Element::F32.code(),
            shape_layout: &raw mut col_layout,
        }
    ));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: tl2.done_with_h2d_transfer }));

    // Buffer 3: SetBufferError.
    get!(AsyncHostToDeviceTransferManager_SetBufferError(
        PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
            transfer_manager: mgr,
            buffer_index: 3,
            error_code: PJRT_Error_Code_DATA_LOSS,
            error_message: err_msg.as_ptr().cast(),
            error_message_size: err_msg.len(),
        }
    ));

    // Buffer 4 left incomplete when manager is destroyed -> auto-cancels with CANCELLED.
    get!(AsyncHostToDeviceTransferManager_Destroy(
        PJRT_AsyncHostToDeviceTransferManager_Destroy_Args { transfer_manager: mgr }
    ));

    assert_eq!(run_single_input(loaded, bufs[0]), Ok(vec![8.0, 9.0, 10.0]));
    assert_eq!(values(bufs[1]), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(values(bufs[2]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    for (buf, want_code) in [(bufs[3], PJRT_Error_Code_DATA_LOSS), (bufs[4], PJRT_Error_Code_CANCELLED)] {
        let ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: buf })).event;
        let (_, res) = ask!(Event_Await(PJRT_Event_Await_Args { event: ev }));
        assert_eq!(res.unwrap_err().0, want_code);
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: ev }));
    }
    for buf in bufs {
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: buf }));
    }

    // 6. PJRT_Stream_Extension::wait_stream on pending Buffer_DonateWithControlDependency and
    //    AsyncHostToDeviceTransferManager buffers before callback / final transfer completion:
    //    orders the wait instead of rejecting for lacking a producer and propagates errors.
    let wait_stream_fn = unsafe {
        let ptr = find_ext(STREAM_API.0.extension_start, PJRT_Extension_Type_Stream);
        assert!(!ptr.is_null());
        (&*ptr.cast::<PJRT_Stream_Extension>()).wait_stream.expect("stream extension wait_stream")
    };
    #[derive(Clone, Copy)]
    struct SendBuf(*mut PJRT_Buffer);
    impl SendBuf {
        fn into_ptr(self) -> *mut PJRT_Buffer {
            self.0
        }
    }
    // SAFETY: `PJRT_Buffer` handles are thread-safe `Arc`-backed handles kept alive until joined.
    unsafe impl Send for SendBuf {}
    let wait_until_parked = |buf: *mut PJRT_Buffer| {
        // SAFETY: `buf` is a live `BufferHandle` owned by this test until after the waiter joins.
        unsafe { behind::<_, BufferHandle>(buf).unwrap().buffer.ready() }.wait_until_stream_waiter_blocked();
    };
    let spawn_wait_stream = |buf: *mut PJRT_Buffer, fired: &std::sync::Arc<std::sync::atomic::AtomicBool>| {
        let send_buf = SendBuf(buf);
        let fired = std::sync::Arc::clone(fired);
        std::thread::spawn(move || {
            let ptr = send_buf.into_ptr();
            let mut args = PJRT_Wait_Until_Buffer_Ready_On_Stream_Args {
                struct_size: size_of::<PJRT_Wait_Until_Buffer_Ready_On_Stream_Args>(),
                stream: 0x1234,
                buffer: ptr,
            };
            let res = outcome(unsafe { wait_stream_fn(&raw mut args) });
            assert!(
                fired.load(std::sync::atomic::Ordering::Acquire),
                "wait_stream must wait for pending host dependency rather than returning early"
            );
            res
        })
    };

    // 6a. DonateWithControlDependency: Ok completion and Err propagation.
    for dep_code in [PJRT_Error_Code_OK, PJRT_Error_Code_ABORTED] {
        let src = buffer(client, &[5.0, 6.0, 7.0], &[3], &[]);
        let dep = get!(Buffer_DonateWithControlDependency(PJRT_Buffer_DonateWithControlDependency_Args {
            buffer: src,
        }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: src }));
        let fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let waiter = spawn_wait_stream(dep.out_buffer, &fired);
        wait_until_parked(dep.out_buffer);
        fired.store(true, std::sync::atomic::Ordering::Release);
        fire_dep(&dep, dep_code);
        let res = waiter.join().expect("no panic");
        if dep_code == PJRT_Error_Code_OK {
            assert_eq!(res, Ok(()));
        } else {
            assert_eq!(res.unwrap_err().0, dep_code);
        }
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: dep.out_buffer }));
    }

    // 6b. AsyncHostToDeviceTransferManager: multi-chunk final transfer, SetBufferError propagation,
    //     and reentrant OnReady(A) / OnReady(copy_b) -> wait_stream(...) across direct control
    //     donation, sibling CopyToDevice copies, read_then delivery, and deferred Execute —
    //     tested on BOTH failure (SetBufferError) AND success (TransferData is_last=true).
    let mut stream_specs = [
        make_spec(&dims4),
        make_spec(&dims2),
        make_spec(&dims3),
        make_spec(&dims3),
        make_spec(&dims3),
    ];
    let stream_mgr = get!(Client_CreateBuffersForAsyncHostToDevice(
        PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
            client,
            shape_specs: stream_specs.as_mut_ptr(),
            num_shape_specs: stream_specs.len(),
            memory: mem0,
        }
    ))
    .transfer_manager;
    let h2d_ok_buf = get!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
            transfer_manager: stream_mgr,
            buffer_index: 0,
        }
    ))
    .buffer_out;
    let h2d_err_buf = get!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
            transfer_manager: stream_mgr,
            buffer_index: 1,
        }
    ))
    .buffer_out;
    let h2d_reent_a = get!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
            transfer_manager: stream_mgr,
            buffer_index: 2,
        }
    ))
    .buffer_out;
    let h2d_dag_a = get!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
            transfer_manager: stream_mgr,
            buffer_index: 3,
        }
    ))
    .buffer_out;
    let h2d_ok_dag = get!(AsyncHostToDeviceTransferManager_RetrieveBuffer(
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
            transfer_manager: stream_mgr,
            buffer_index: 4,
        }
    ))
    .buffer_out;
    // Register Event_OnReady on A BEFORE donating A -> B and completing the control dependency.
    let h2d_reent_a_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: h2d_reent_a })).event;
    let h2d_reent_dep = get!(Buffer_DonateWithControlDependency(PJRT_Buffer_DonateWithControlDependency_Args {
        buffer: h2d_reent_a,
    }));
    struct ReentWaitCtx {
        wait_fn: unsafe extern "C" fn(*mut PJRT_Wait_Until_Buffer_Ready_On_Stream_Args) -> *mut PJRT_Error,
        bufs: std::cell::Cell<[*mut PJRT_Buffer; 3]>,
        count: std::cell::Cell<usize>,
        await_ev: std::cell::Cell<*mut PJRT_Event>,
        codes_out: std::cell::RefCell<Vec<c_int>>,
        ev_code_out: std::cell::Cell<Option<c_int>>,
    }
    let reent_ctx = ReentWaitCtx {
        wait_fn: wait_stream_fn,
        bufs: std::cell::Cell::new([h2d_reent_dep.out_buffer, null_mut(), null_mut()]),
        count: std::cell::Cell::new(1),
        await_ev: std::cell::Cell::new(null_mut()),
        codes_out: std::cell::RefCell::new(Vec::new()),
        ev_code_out: std::cell::Cell::new(None),
    };
    unsafe extern "C" fn on_h2d_reent_wait(err: *mut PJRT_Error, user: *mut c_void) {
        let _ = outcome(err);
        // SAFETY: `user` points to a shared `&ReentWaitCtx` alive through the trigger call.
        let ctx = unsafe { &*user.cast::<ReentWaitCtx>() };
        let bufs = ctx.bufs.get();
        let count = ctx.count.get();
        for &buf in &bufs[..count] {
            let mut args = PJRT_Wait_Until_Buffer_Ready_On_Stream_Args {
                struct_size: size_of::<PJRT_Wait_Until_Buffer_Ready_On_Stream_Args>(),
                stream: 0x5678,
                buffer: buf,
            };
            let code = match outcome(unsafe { (ctx.wait_fn)(&raw mut args) }) {
                Ok(()) => PJRT_Error_Code_OK,
                Err((c, _)) => c,
            };
            ctx.codes_out.borrow_mut().push(code);
        }
        let ev = ctx.await_ev.get();
        if !ev.is_null() {
            let code = match ask!(Event_Await(PJRT_Event_Await_Args { event: ev })).1 {
                Ok(()) => PJRT_Error_Code_OK,
                Err((c, _)) => c,
            };
            ctx.ev_code_out.set(Some(code));
        }
    }
    get!(Event_OnReady(PJRT_Event_OnReady_Args {
        event: h2d_reent_a_ev,
        callback: Some(on_h2d_reent_wait),
        user_arg: (&raw const reent_ctx).cast_mut().cast(),
    }));
    fire_dep(&h2d_reent_dep, PJRT_Error_Code_OK);
    get!(AsyncHostToDeviceTransferManager_SetBufferError(
        PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
            transfer_manager: stream_mgr,
            buffer_index: 2,
            error_code: PJRT_Error_Code_ABORTED,
            error_message: err_msg.as_ptr().cast(),
            error_message_size: err_msg.len(),
        }
    ));
    assert_eq!(*reent_ctx.codes_out.borrow(), vec![PJRT_Error_Code_ABORTED]);
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: h2d_reent_a_ev }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: h2d_reent_a }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: h2d_reent_dep.out_buffer }));

    // Reentrancy through internal continuations on BOTH failure AND success:
    // OnReady(src) registered before Buffer_ToHostBuffer(d2h_ev), CopyToDevice(copy_b),
    // CopyToDevice(copy_c), and Execute(exec_d) directly awaits d2h_ev and wait_stream(copy_b,
    // copy_c, exec_d_out); OnReady(copy_b) registered before sibling copy_c & exec_d awaits
    // d2h_ev and wait_stream(copy_c, exec_d_out) — zero deadlock in either Ok or Err.
    for (buf_idx, src_buf, expect_code) in [
        (3, h2d_dag_a, PJRT_Error_Code_ABORTED),
        (4, h2d_ok_dag, PJRT_Error_Code_OK),
    ] {
        let dag_a_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: src_buf })).event;
        let dag_a_ctx = ReentWaitCtx {
            wait_fn: wait_stream_fn,
            bufs: std::cell::Cell::new([null_mut(); 3]),
            count: std::cell::Cell::new(0),
            await_ev: std::cell::Cell::new(null_mut()),
            codes_out: std::cell::RefCell::new(Vec::new()),
            ev_code_out: std::cell::Cell::new(None),
        };
        get!(Event_OnReady(PJRT_Event_OnReady_Args {
            event: dag_a_ev,
            callback: Some(on_h2d_reent_wait),
            user_arg: (&raw const dag_a_ctx).cast_mut().cast(),
        }));
        let mut host_copy_dst = [0f32; 3];
        let d2h_ev = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
            src: src_buf,
            dst: host_copy_dst.as_mut_ptr().cast(),
            dst_size: 12,
        }))
        .event;
        let copy_b = get!(Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args {
            buffer: src_buf,
            dst_device: dev1,
        }))
        .dst_buffer;
        let copy_b_ev = get!(Buffer_ReadyEvent(PJRT_Buffer_ReadyEvent_Args { buffer: copy_b })).event;
        let dag_b_ctx = ReentWaitCtx {
            wait_fn: wait_stream_fn,
            bufs: std::cell::Cell::new([null_mut(); 3]),
            count: std::cell::Cell::new(0),
            await_ev: std::cell::Cell::new(null_mut()),
            codes_out: std::cell::RefCell::new(Vec::new()),
            ev_code_out: std::cell::Cell::new(None),
        };
        get!(Event_OnReady(PJRT_Event_OnReady_Args {
            event: copy_b_ev,
            callback: Some(on_h2d_reent_wait),
            user_arg: (&raw const dag_b_ctx).cast_mut().cast(),
        }));
        let copy_c = get!(Buffer_CopyToDevice(PJRT_Buffer_CopyToDevice_Args {
            buffer: src_buf,
            dst_device: dev0,
        }))
        .dst_buffer;
        let (exec_d_out, exec_d_done) = launch_single_input(loaded, copy_c, 0).unwrap();
        dag_a_ctx.bufs.set([copy_b, copy_c, exec_d_out]);
        dag_a_ctx.count.set(3);
        dag_a_ctx.await_ev.set(d2h_ev);
        dag_b_ctx.bufs.set([copy_c, exec_d_out, null_mut()]);
        dag_b_ctx.count.set(2);
        dag_b_ctx.await_ev.set(d2h_ev);
        if expect_code == PJRT_Error_Code_OK {
            let vals = [10.0f32, 20.0, 30.0];
            let td = get!(AsyncHostToDeviceTransferManager_TransferData(
                PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
                    transfer_manager: stream_mgr,
                    buffer_index: buf_idx,
                    data: vals.as_ptr().cast(),
                    offset: 0,
                    transfer_size: size_of_val(&vals) as i64,
                    is_last_transfer: true,
                }
            ));
            get!(Event_Destroy(PJRT_Event_Destroy_Args { event: td.done_with_h2d_transfer }));
            assert_eq!(host_copy_dst, vals);
            assert_eq!(values(exec_d_out), vec![11.0, 21.0, 31.0]);
        } else {
            get!(AsyncHostToDeviceTransferManager_SetBufferError(
                PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
                    transfer_manager: stream_mgr,
                    buffer_index: buf_idx,
                    error_code: expect_code,
                    error_message: err_msg.as_ptr().cast(),
                    error_message_size: err_msg.len(),
                }
            ));
        }
        assert_eq!(*dag_a_ctx.codes_out.borrow(), vec![expect_code; 3]);
        assert_eq!(dag_a_ctx.ev_code_out.get(), Some(expect_code));
        assert_eq!(*dag_b_ctx.codes_out.borrow(), vec![expect_code; 2]);
        assert_eq!(dag_b_ctx.ev_code_out.get(), Some(expect_code));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: d2h_ev }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: dag_a_ev }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: copy_b_ev }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: exec_d_done }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: src_buf }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: copy_b }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: copy_c }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: exec_d_out }));
    }
    let h2d_ok_fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let h2d_ok_waiter = spawn_wait_stream(h2d_ok_buf, &h2d_ok_fired);
    let h2d_err_fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let h2d_err_waiter = spawn_wait_stream(h2d_err_buf, &h2d_err_fired);
    wait_until_parked(h2d_ok_buf);
    wait_until_parked(h2d_err_buf);
    let send_stream_chunk = |data: &[f32], offset: i64, is_last: bool| {
        let td = get!(AsyncHostToDeviceTransferManager_TransferData(
            PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
                transfer_manager: stream_mgr,
                buffer_index: 0,
                data: data.as_ptr().cast(),
                offset,
                transfer_size: size_of_val(data) as i64,
                is_last_transfer: is_last,
            }
        ));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: td.done_with_h2d_transfer }));
    };
    send_stream_chunk(&[1.0, 2.0], 0, false);
    h2d_ok_fired.store(true, std::sync::atomic::Ordering::Release);
    send_stream_chunk(&[3.0, 4.0], 8, true);
    h2d_err_fired.store(true, std::sync::atomic::Ordering::Release);
    get!(AsyncHostToDeviceTransferManager_SetBufferError(
        PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args {
            transfer_manager: stream_mgr,
            buffer_index: 1,
            error_code: PJRT_Error_Code_DATA_LOSS,
            error_message: err_msg.as_ptr().cast(),
            error_message_size: err_msg.len(),
        }
    ));
    assert_eq!(h2d_ok_waiter.join().expect("no panic"), Ok(()));
    assert_eq!(h2d_err_waiter.join().expect("no panic").unwrap_err().0, PJRT_Error_Code_DATA_LOSS);
    assert_eq!(values(h2d_ok_buf), vec![1.0, 2.0, 3.0, 4.0]);
    get!(AsyncHostToDeviceTransferManager_Destroy(
        PJRT_AsyncHostToDeviceTransferManager_Destroy_Args { transfer_manager: stream_mgr }
    ));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: h2d_ok_buf }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: h2d_err_buf }));

    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: donating_loaded }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn multi_replica_pjrt_abi_assignment_and_counts() {
    let encode_opts = |replicas: u32, partitions: u32, devices: &[i64]| -> (Vec<u8>, Vec<u8>) {
        let da = assignment(replicas, partitions, devices);
        let mut ebo = Vec::new();
        crate::options::write_varint_field(&mut ebo, 4, u64::from(replicas));
        crate::options::write_varint_field(&mut ebo, 5, u64::from(partitions));
        crate::options::write_bytes_field(&mut ebo, 9, &da);
        let mut opts_bytes = Vec::new();
        crate::options::write_bytes_field(&mut opts_bytes, 3, &ebo);
        (da, opts_bytes)
    };

    // 1. Live 2-device `R = 2, P = 1` (`pmap`) through `Client_DefaultDeviceAssignment`,
    //    `Client_Compile`, `Executable_NumReplicas`/`NumPartitions`, and `GetDeviceAssignment`.
    let client = open();
    let mut default_ids = [-1i32; 2];
    get!(Client_DefaultDeviceAssignment(PJRT_Client_DefaultDeviceAssignment_Args {
        client,
        num_replicas: 2,
        num_partitions: 1,
        default_assignment_size: default_ids.len(),
        default_assignment: default_ids.as_mut_ptr(),
    }));
    assert_eq!(default_ids, [0, 1]);

    let pmap_mlir = br#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<f32>) -> (tensor<ui32>, tensor<f32>)}> ({
      ^bb0(%x: tensor<f32>):
        %r = "stablehlo.replica_id"() : () -> tensor<ui32>
        %s = "stablehlo.all_reduce"(%x) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%c) : (tensor<f32>) -> ()
        }) : (tensor<f32>) -> tensor<f32>
        "func.return"(%r, %s) : (tensor<ui32>, tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} : () -> ()"#;
    let (da21, opts21) = encode_opts(2, 1, &[0, 1]);
    assert_eq!(crate::options::Options::read(&opts21).expect("read 2x1 opts").devices, vec![0, 1]);
    let prog21 = mlir_program_bytes(pmap_mlir);
    let loaded = get!(Client_Compile(PJRT_Client_Compile_Args {
        client,
        program: &raw const prog21,
        compile_options: opts21.as_ptr().cast(),
        compile_options_size: opts21.len(),
    }))
    .executable;
    let exe21 = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
        loaded_executable: loaded,
    }))
    .executable;
    assert_eq!(get!(Executable_NumReplicas(PJRT_Executable_NumReplicas_Args { executable: exe21 })).num_replicas, 2);
    assert_eq!(get!(Executable_NumPartitions(PJRT_Executable_NumPartitions_Args { executable: exe21 })).num_partitions, 1);
    let logical = get!(LoadedExecutable_AddressableDeviceLogicalIds(
        PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args { executable: loaded }
    ));
    let pairs: Vec<(i32, i32)> = list(logical.addressable_device_logical_ids, logical.num_addressable_device_logical_ids)
        .iter()
        .map(|id| (id.replica, id.partition))
        .collect();
    assert_eq!(pairs, vec![(0, 0), (1, 0)]);
    let assigned = get!(LoadedExecutable_GetDeviceAssignment(
        PJRT_LoadedExecutable_GetDeviceAssignment_Args { executable: loaded }
    ));
    assert_eq!(list(assigned.serialized_bytes.cast::<u8>(), assigned.serialized_bytes_size), da21);
    // SAFETY: `serialized_device_assignment` and deleter came directly from GetDeviceAssignment.
    unsafe { assigned.serialized_device_assignment_deleter.expect("deleter")(assigned.serialized_device_assignment) };
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: exe21 }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));

    // 2. Offline 4-device hybrid `R = 2, P = 2` through `Compile`, checking `NumReplicas == 2`,
    //    `NumPartitions == 2`, and `Options::read` round-trip of the 2x2 `DeviceAssignmentProto`.
    let topo_name = "offline_host:2";
    let opt_name = "num_devices";
    let topo_opt = PJRT_NamedValue {
        struct_size: size_of::<PJRT_NamedValue>(),
        extension_start: null_mut(),
        name: opt_name.as_ptr().cast(),
        name_size: opt_name.len(),
        type_: PJRT_NamedValue_kInt64,
        value: PJRT_NamedValue_Value { int64_value: 4 },
        value_size: 1,
    };
    let topo = get!(TopologyDescription_Create(PJRT_TopologyDescription_Create_Args {
        topology_name: topo_name.as_ptr().cast(),
        topology_name_size: topo_name.len(),
        create_options: &raw const topo_opt,
        num_options: 1,
    }))
    .topology;
    let hybrid_mlir = br#""builtin.module"() ({
      "func.func"() <{sym_name = "main", function_type = (tensor<f32>) -> (tensor<ui32>, tensor<ui32>, tensor<f32>)}> ({
      ^bb0(%x: tensor<f32>):
        %r = "stablehlo.replica_id"() : () -> tensor<ui32>
        %p = "stablehlo.partition_id"() : () -> tensor<ui32>
        %s = "stablehlo.all_reduce"(%x) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%c) : (tensor<f32>) -> ()
        }) : (tensor<f32>) -> tensor<f32>
        "func.return"(%r, %p, %s) : (tensor<ui32>, tensor<ui32>, tensor<f32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 2 : i32} : () -> ()"#;
    let (_, opts22) = encode_opts(2, 2, &[0, 1, 2, 3]);
    let parsed22 = crate::options::Options::read(&opts22).expect("read 2x2 opts");
    assert_eq!((parsed22.replicas, parsed22.partitions, parsed22.devices), (2, 2, vec![0, 1, 2, 3]));
    let prog22 = mlir_program_bytes(hybrid_mlir);
    let exe22 = get!(Compile(PJRT_Compile_Args {
        topology: topo,
        program: &raw const prog22,
        compile_options: opts22.as_ptr().cast(),
        compile_options_size: opts22.len(),
    }))
    .executable;
    assert_eq!(get!(Executable_NumReplicas(PJRT_Executable_NumReplicas_Args { executable: exe22 })).num_replicas, 2);
    assert_eq!(get!(Executable_NumPartitions(PJRT_Executable_NumPartitions_Args { executable: exe22 })).num_partitions, 2);
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: exe22 }));
    get!(TopologyDescription_Destroy(PJRT_TopologyDescription_Destroy_Args { topology: topo }));
}

#[test]
fn verified_pjrt_abi_rejects_overflowing_strides_copy_ranges_and_mismatched_struct_arrays() {
    let client = open();
    let device = list(get!(Client_Devices(PJRT_Client_Devices_Args { client })).devices, 1)[0];

    // 1. Overflowing host-upload strides must be rejected cleanly before touching `data`.
    let host = [1.0f32, 2.0, 3.0, 4.0];
    let dims2 = [2i64, 2];
    let overflow_pos = [i64::MAX, 4i64];
    let (_, pos_res) = ask!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: host.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: dims2.as_ptr(),
        num_dims: 2,
        byte_strides: overflow_pos.as_ptr(),
        num_byte_strides: 2,
        device,
    }));
    assert_eq!(pos_res.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

    let dims1 = [2i64];
    let overflow_neg = [i64::MIN];
    let (_, neg_res) = ask!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: host.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: dims1.as_ptr(),
        num_dims: 1,
        byte_strides: overflow_neg.as_ptr(),
        num_byte_strides: 1,
        device,
    }));
    assert_eq!(neg_res.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

    // 2. Raw copy range checks reject negative, overflowing, and past-the-end spans on both
    //    `Buffer_CopyRawToHost` and `Buffer_CopyRawToHostFuture`.
    let buf = buffer(client, &host, &[4], &[]);
    let mut dst = [0u8; 16];
    for (offset, transfer_size) in [(-1i64, 4i64), (0, -4), (12, 8), (i64::MAX, 1)] {
        let (_, res) = ask!(Buffer_CopyRawToHost(PJRT_Buffer_CopyRawToHost_Args {
            buffer: buf,
            dst: dst.as_mut_ptr().cast(),
            offset,
            transfer_size,
        }));
        assert_eq!(res.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

        let (_, fut_res) = ask!(Buffer_CopyRawToHostFuture(PJRT_Buffer_CopyRawToHostFuture_Args {
            buffer: buf,
            offset,
            transfer_size,
        }));
        assert_eq!(fut_res.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    }

    // 3. Generic slice byte-length overflow in `elements` is rejected before `slice::from_raw_parts`.
    let (_, ovf_dims) = ask!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: host.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: dims1.as_ptr(),
        num_dims: usize::MAX,
        device,
    }));
    assert_eq!(ovf_dims.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);

    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: buf }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));

    // 4. Versioned struct arrays with a mismatched second entry `struct_size` are rejected cleanly.
    let opts = [
        PJRT_NamedValue {
            struct_size: size_of::<PJRT_NamedValue>(),
            extension_start: null_mut(),
            name: c"a".as_ptr(),
            name_size: 1,
            type_: PJRT_NamedValue_kInt64,
            value: PJRT_NamedValue_Value { int64_value: 1 },
            value_size: 1,
        },
        PJRT_NamedValue {
            struct_size: size_of::<PJRT_NamedValue>() + 8,
            extension_start: null_mut(),
            name: c"b".as_ptr(),
            name_size: 1,
            type_: PJRT_NamedValue_kInt64,
            value: PJRT_NamedValue_Value { int64_value: 2 },
            value_size: 1,
        },
    ];
    let (_, opt_res) = ask!(Client_Create(PJRT_Client_Create_Args {
        create_options: opts.as_ptr(),
        num_options: opts.len(),
    }));
    assert_eq!(opt_res.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
}

#[test]
fn pjrt_c_api_bounded_dynamic_unpadded_and_dynamic_dims() {
    let client = open();
    let mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?x4xf32, #stablehlo.bounds<8, ?>>) -> tensor<?x4xf32, #stablehlo.bounds<8, ?>>,
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<?x4xf32, #stablehlo.bounds<8, ?>>):
        %y = "stablehlo.add"(%x, %x) : (tensor<?x4xf32, #stablehlo.bounds<8, ?>>, tensor<?x4xf32, #stablehlo.bounds<8, ?>>) -> tensor<?x4xf32, #stablehlo.bounds<8, ?>>
        "func.return"(%y) : (tensor<?x4xf32, #stablehlo.bounds<8, ?>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let program = mlir_program(mlir);
    let loaded = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const program })).executable;
    for actual in [2i64, 5, 8] {
        let vals: Vec<f32> = (0..(actual * 4) as usize).map(|i| i as f32 + 1.0).collect();
        let in_buf = buffer(client, &vals, &[actual, 4], &[]);
        let mut options = PJRT_ExecuteOptions {
            struct_size: size_of::<PJRT_ExecuteOptions>(),
            ..unsafe { std::mem::zeroed() }
        };
        let out_buf = run(loaded, &raw mut options, in_buf);
        let dims_args = get!(Buffer_Dimensions(PJRT_Buffer_Dimensions_Args { buffer: out_buf }));
        let dims = list(dims_args.dims, dims_args.num_dims);
        assert_eq!(dims, &[8, 4], "padded backing dims must remain [8, 4]");
        let unpad_args = get!(Buffer_UnpaddedDimensions(PJRT_Buffer_UnpaddedDimensions_Args { buffer: out_buf }));
        let unpad = list(unpad_args.unpadded_dims, unpad_args.num_dims);
        assert_eq!(unpad, &[actual, 4], "unpadded dims must reflect runtime actual={actual}");
        let dyn_args = get!(Buffer_DynamicDimensionIndices(PJRT_Buffer_DynamicDimensionIndices_Args { buffer: out_buf }));
        let dyn_idx = list(dyn_args.dynamic_dim_indices, dyn_args.num_dynamic_dims);
        assert_eq!(dyn_idx, &[0], "dynamic_dim_indices must report [0]");
        let got = values(out_buf);
        for i in 0..(actual * 4) as usize {
            assert_eq!(got[i], vals[i] * 2.0);
        }
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: out_buf }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: in_buf }));
    }
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));

    // Direct `If` data-dependent dynamic output resolved lazily via `PJRT_Buffer_UnpaddedDimensions`.
    let if_mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<?xf32, #stablehlo.bounds<12>>) -> tensor<?xf32, #stablehlo.bounds<12>>,
        sym_name = "main"
      }> ({
      ^bb0(%v: tensor<?xf32, #stablehlo.bounds<12>>):
        %len = "stablehlo.get_dimension_size"(%v) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<12>>) -> tensor<i32>
        %mid = "stablehlo.constant"() <{value = dense<4> : tensor<i32>}> : () -> tensor<i32>
        %lo = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
        %hi = "stablehlo.constant"() <{value = dense<7> : tensor<i32>}> : () -> tensor<i32>
        %small = "stablehlo.compare"(%len, %mid) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
        %out = "stablehlo.if"(%small) ({
          %dbl = "stablehlo.add"(%v, %v) : (tensor<?xf32, #stablehlo.bounds<12>>, tensor<?xf32, #stablehlo.bounds<12>>) -> tensor<?xf32, #stablehlo.bounds<12>>
          %a = "stablehlo.set_dimension_size"(%dbl, %lo) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<12>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<12>>
          "stablehlo.return"(%a) : (tensor<?xf32, #stablehlo.bounds<12>>) -> ()
        }, {
          %b = "stablehlo.set_dimension_size"(%v, %hi) <{dimension = 0 : i64}> : (tensor<?xf32, #stablehlo.bounds<12>>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<12>>
          "stablehlo.return"(%b) : (tensor<?xf32, #stablehlo.bounds<12>>) -> ()
        }) : (tensor<i1>) -> tensor<?xf32, #stablehlo.bounds<12>>
        "func.return"(%out) : (tensor<?xf32, #stablehlo.bounds<12>>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let if_prog = mlir_program(if_mlir);
    let if_loaded = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const if_prog })).executable;
    for (in_len, want_len, want_val) in [(2i64, 3i64, 6.0f32), (8, 7, 3.0)] {
        let vals = vec![3.0f32; in_len as usize];
        let in_buf = buffer(client, &vals, &[in_len], &[]);
        let mut options = PJRT_ExecuteOptions {
            struct_size: size_of::<PJRT_ExecuteOptions>(),
            ..unsafe { std::mem::zeroed() }
        };
        let out_buf = run(if_loaded, &raw mut options, in_buf);
        let unpad_args = get!(Buffer_UnpaddedDimensions(PJRT_Buffer_UnpaddedDimensions_Args { buffer: out_buf }));
        assert_eq!(list(unpad_args.unpadded_dims, unpad_args.num_dims), &[want_len]);
        assert_eq!(values(out_buf)[0], want_val);
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: out_buf }));
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: in_buf }));
    }
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: if_loaded }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}

#[test]
fn pjrt_c_api_caller_chosen_dense_layouts_and_custom_call_layouts() {
    let client = open();
    let devs = get!(Client_Devices(PJRT_Client_Devices_Args { client }));
    let device = list(devs.devices, devs.num_devices)[0];
    let layouts_ext = unsafe {
        let p = find_ext(API.0.extension_start, PJRT_Extension_Type_Layouts);
        assert!(!p.is_null());
        &*(p as *const PJRT_Layouts_Extension)
    };

    let serialize_layout = |layout: *mut PJRT_Layouts_MemoryLayout| -> String {
        let mut s: PJRT_Layouts_MemoryLayout_Serialize_Args = unsafe { std::mem::zeroed() };
        s.struct_size = size_of::<PJRT_Layouts_MemoryLayout_Serialize_Args>();
        s.layout = layout;
        assert_eq!(outcome(unsafe { layouts_ext.PJRT_Layouts_MemoryLayout_Serialize.unwrap()(&raw mut s) }), Ok(()));
        let text = unsafe { std::slice::from_raw_parts(s.serialized_bytes.cast::<u8>(), s.serialized_bytes_size) };
        let out = std::str::from_utf8(text).expect("utf8 layout").to_owned();
        unsafe { s.serialized_layout_deleter.unwrap()(s.serialized_layout) };
        out
    };

    // 1. Caller-chosen column-major [2, 3] argument layout (`{0,1}`) and non-canonical 3D [2, 1, 3]
    //    result layout (`{1,0,2}`), round-tripped through Serialize/DeserializeAndLoad.
    let mlir = r#""builtin.module"() ({
      "func.func"() <{
        function_type = (tensor<2x3xf32>) -> tensor<2x1x3xf32>,
        sym_name = "main"
      }> ({
      ^bb0(%x: tensor<2x3xf32>):
        %two = "stablehlo.constant"() <{value = dense<2.0> : tensor<2x3xf32>}> : () -> tensor<2x3xf32>
        %y = "stablehlo.multiply"(%x, %two) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
        %r = "stablehlo.reshape"(%y) : (tensor<2x3xf32>) -> tensor<2x1x3xf32>
        "func.return"(%r) : (tensor<2x1x3xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let arg_shape = crate::options::write_shape_proto_with_layout(11, &[2, 3], Some(&crate::options::BoundaryLayout { order: Some(vec![0, 1]), ..Default::default() }));
    let res_shape = crate::options::write_shape_proto_with_layout(11, &[2, 1, 3], Some(&crate::options::BoundaryLayout { order: Some(vec![1, 0, 2]), ..Default::default() }));
    let mut build_opts = Vec::new();
    crate::options::write_bytes_field(&mut build_opts, 2, &res_shape);
    let mut compile_opts = Vec::new();
    crate::options::write_bytes_field(&mut compile_opts, 1, &arg_shape);
    crate::options::write_bytes_field(&mut compile_opts, 3, &build_opts);

    let prog = mlir_program(mlir);
    let loaded = get!(Client_Compile(PJRT_Client_Compile_Args {
        client,
        program: &raw const prog,
        compile_options: compile_opts.as_ptr().cast(),
        compile_options_size: compile_opts.len(),
    }))
    .executable;

    // Serialize + DeserializeAndLoad preserves caller-chosen layouts.
    let exec_handle = get!(LoadedExecutable_GetExecutable(PJRT_LoadedExecutable_GetExecutable_Args {
        loaded_executable: loaded,
    }))
    .executable;
    let mut p_args: PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args = unsafe { std::mem::zeroed() };
    p_args.struct_size = size_of::<PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args>();
    p_args.executable = exec_handle;
    assert_eq!(outcome(unsafe { layouts_ext.PJRT_Layouts_PJRT_Executable_GetParameterLayouts.unwrap()(&raw mut p_args) }), Ok(()));
    assert_eq!(serialize_layout(list(p_args.layouts, p_args.num_parameters)[0]), "{0,1}");
    let mut o_args: PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args = unsafe { std::mem::zeroed() };
    o_args.struct_size = size_of::<PJRT_Layouts_PJRT_Executable_GetOutputLayouts_Args>();
    o_args.executable = exec_handle;
    assert_eq!(outcome(unsafe { layouts_ext.PJRT_Layouts_PJRT_Executable_GetOutputLayouts.unwrap()(&raw mut o_args) }), Ok(()));
    assert_eq!(serialize_layout(list(o_args.layouts, o_args.num_outputs)[0]), "{1,0,2}");

    let ser = get!(Executable_Serialize(PJRT_Executable_Serialize_Args { executable: exec_handle }));
    let ser_bytes = unsafe { std::slice::from_raw_parts(ser.serialized_bytes.cast::<u8>(), ser.serialized_bytes_size) }.to_vec();
    unsafe { ser.serialized_executable_deleter.unwrap()(ser.serialized_executable) };
    get!(Executable_Destroy(PJRT_Executable_Destroy_Args { executable: exec_handle }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: loaded }));

    let reloaded = get!(Executable_DeserializeAndLoad(PJRT_Executable_DeserializeAndLoad_Args {
        client,
        serialized_executable: ser_bytes.as_ptr().cast(),
        serialized_executable_size: ser_bytes.len(),
    }))
    .loaded_executable;

    // Upload row-major host `[1, 2, 3; 4, 5, 6]` into a column-major `{0,1}` device buffer.
    let host_in = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let dims_2x3 = [2i64, 3];
    let col_m2m = [0i64, 1];
    let col_dev_layout = tiled_memory_layout(&col_m2m);
    let in_made = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
        client,
        data: host_in.as_ptr().cast(),
        type_: Element::F32.code(),
        dims: dims_2x3.as_ptr(),
        num_dims: dims_2x3.len(),
        device_layout: (&raw const col_dev_layout).cast_mut(),
        device,
    }));
    get!(Event_Destroy(PJRT_Event_Destroy_Args { event: in_made.done_with_host_buffer }));
    let in_buf = in_made.buffer;
    let in_l = get!(Buffer_GetMemoryLayout(PJRT_Buffer_GetMemoryLayout_Args { buffer: in_buf })).layout;
    assert_eq!(list(unsafe { in_l.value.tiled.minor_to_major }, unsafe { in_l.value.tiled.minor_to_major_size }), &[0, 1]);
    let mut bl_args: PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args = unsafe { std::mem::zeroed() };
    bl_args.struct_size = size_of::<PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args>();
    bl_args.buffer = in_buf;
    assert_eq!(outcome(unsafe { layouts_ext.PJRT_Layouts_PJRT_Buffer_MemoryLayout.unwrap()(&raw mut bl_args) }), Ok(()));
    assert_eq!(serialize_layout(bl_args.layout), "{0,1}");
    let mut d_args: PJRT_Layouts_MemoryLayout_Destroy_Args = unsafe { std::mem::zeroed() };
    d_args.struct_size = size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>();
    d_args.layout = bl_args.layout;
    assert_eq!(outcome(unsafe { layouts_ext.PJRT_Layouts_MemoryLayout_Destroy.unwrap()(&raw mut d_args) }), Ok(()));

    // Passing a canonical row-major buffer to a column-major executable fails cleanly.
    let bad_row_buf = buffer(client, &host_in, &[2, 3], &[]);
    let mut exec_opts = PJRT_ExecuteOptions {
        struct_size: size_of::<PJRT_ExecuteOptions>(),
        ..unsafe { std::mem::zeroed() }
    };
    let mut bad_arg_list = [bad_row_buf];
    let bad_arg_lists = [bad_arg_list.as_mut_ptr()];
    let mut bad_out = [null_mut()];
    let mut bad_out_lists = [bad_out.as_mut_ptr()];
    let (_, mismatch_res) = ask!(LoadedExecutable_Execute(PJRT_LoadedExecutable_Execute_Args {
        executable: reloaded,
        options: &raw mut exec_opts,
        argument_lists: bad_arg_lists.as_ptr().cast(),
        num_devices: 1,
        num_args: 1,
        output_lists: bad_out_lists.as_mut_ptr(),
    }));
    assert_eq!(mismatch_res.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: bad_row_buf }));

    let out_buf = run(reloaded, &raw mut exec_opts, in_buf);
    let out_l = get!(Buffer_GetMemoryLayout(PJRT_Buffer_GetMemoryLayout_Args { buffer: out_buf })).layout;
    assert_eq!(list(unsafe { out_l.value.tiled.minor_to_major }, unsafe { out_l.value.tiled.minor_to_major_size }), &[1, 0, 2]);
    // Per `PJRT_Buffer_ToHostBuffer_Args`, null `host_layout` copies the source buffer's physical layout (`{1,0,2}`):
    // `[2, 8, 4, 10, 6, 12]`.
    assert_eq!(values(out_buf), vec![2.0, 8.0, 4.0, 10.0, 6.0, 12.0]);
    let read_with_layout = |m2m: &[i64]| -> [f32; 6] {
        let host_l = tiled_memory_layout(m2m);
        let mut out = [0.0f32; 6];
        let rd = get!(Buffer_ToHostBuffer(PJRT_Buffer_ToHostBuffer_Args {
            src: out_buf,
            host_layout: (&raw const host_l).cast_mut(),
            dst: out.as_mut_ptr().cast(),
            dst_size: size_of_val(&out),
        }));
        get!(Event_Await(PJRT_Event_Await_Args { event: rd.event }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: rd.event }));
        out
    };
    // Explicit canonical row-major `{2,1,0}` host layout unpermutes to logical `[2, 4, 6, 8, 10, 12]`.
    assert_eq!(read_with_layout(&[2, 1, 0]), [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
    // Explicit matching `{1,0,2}` host layout copies physical `[2, 8, 4, 10, 6, 12]`.
    assert_eq!(read_with_layout(&[1, 0, 2]), [2.0, 8.0, 4.0, 10.0, 6.0, 12.0]);

    // Dense strided device layouts with singleton axes: both explicit matching stride
    // (`[4, 4, 8]` -> `[1, 0, 2]`) and stride-0 `newaxis` (`[4, 0, 8]` -> `[0, 2, 1]`) on
    // `f32 [2, 1, 3]` must be accepted and preserve physical order `[1, 4, 2, 5, 3, 6]`.
    let strided_dims = [2i64, 1, 3];
    for (strided_bytes, want_order) in [([4i64, 4, 8], [1i64, 0, 2]), ([4i64, 0, 8], [0i64, 2, 1])] {
        let strided_dev_layout = PJRT_Buffer_MemoryLayout {
            struct_size: size_of::<PJRT_Buffer_MemoryLayout>(),
            extension_start: null_mut(),
            value: PJRT_Buffer_MemoryLayout_Value {
                strides: PJRT_Buffer_MemoryLayout_Strides {
                    struct_size: size_of::<PJRT_Buffer_MemoryLayout_Strides>(),
                    extension_start: null_mut(),
                    byte_strides: strided_bytes.as_ptr(),
                    num_byte_strides: strided_bytes.len(),
                },
            },
            type_: PJRT_Buffer_MemoryLayout_Type_Strides,
        };
        let strided_made = get!(Client_BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args {
            client,
            data: host_in.as_ptr().cast(),
            type_: Element::F32.code(),
            dims: strided_dims.as_ptr(),
            num_dims: strided_dims.len(),
            device_layout: (&raw const strided_dev_layout).cast_mut(),
            device,
        }));
        get!(Event_Destroy(PJRT_Event_Destroy_Args { event: strided_made.done_with_host_buffer }));
        let strided_l = get!(Buffer_GetMemoryLayout(PJRT_Buffer_GetMemoryLayout_Args {
            buffer: strided_made.buffer,
        }))
        .layout;
        assert_eq!(
            list(unsafe { strided_l.value.tiled.minor_to_major }, unsafe { strided_l.value.tiled.minor_to_major_size }),
            &want_order,
        );
        assert_eq!(values(strided_made.buffer), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: strided_made.buffer }));
    }

    // AsyncH2D TransferLiteral into a [2, 3] col-major slot with a mismatched rank-1 [6] literal
    // must return INVALID_ARGUMENT rather than panicking in layout permutation.
    let mems = get!(Client_AddressableMemories(PJRT_Client_AddressableMemories_Args { client }));
    let dev_mem = list(mems.addressable_memories, mems.num_addressable_memories)[0];
    let mut spec_2x3 = PJRT_ShapeSpec {
        struct_size: size_of::<PJRT_ShapeSpec>(),
        extension_start: null_mut(),
        dims: dims_2x3.as_ptr(),
        num_dims: dims_2x3.len(),
        element_type: Element::F32.code(),
    };
    let mut slot_col_layout = tiled_memory_layout(&col_m2m);
    let slot_layouts = [&raw mut slot_col_layout];
    let mgr = get!(Client_CreateBuffersForAsyncHostToDevice(
        PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
            client,
            shape_specs: &raw mut spec_2x3,
            num_shape_specs: 1,
            device_layouts: slot_layouts.as_ptr().cast_mut(),
            num_device_layouts: 1,
            memory: dev_mem,
        }
    ))
    .transfer_manager;
    let bad_dims_6 = [6i64];
    let (_, bad_tl) = ask!(AsyncHostToDeviceTransferManager_TransferLiteral(
        PJRT_AsyncHostToDeviceTransferManager_TransferLiteral_Args {
            transfer_manager: mgr,
            buffer_index: 0,
            data: host_in.as_ptr().cast(),
            shape_dims: bad_dims_6.as_ptr(),
            shape_num_dims: bad_dims_6.len(),
            shape_element_type: Element::F32.code(),
            shape_layout: null_mut(),
        }
    ));
    assert_eq!(bad_tl.unwrap_err().0, PJRT_Error_Code_INVALID_ARGUMENT);
    get!(AsyncHostToDeviceTransferManager_Destroy(
        PJRT_AsyncHostToDeviceTransferManager_Destroy_Args { transfer_manager: mgr }
    ));

    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: out_buf }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: in_buf }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: reloaded }));

    // 2. Typed XLA FFI `custom_call` with column-major `operand_layouts`/`result_layouts`:
    //    handler observes logical dims `[2, 3]` while raw bytes arrive in col-major order.
    unsafe extern "C" fn col_major_ffi(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        // SAFETY: valid execute call frame with 1 F32[2,3] arg and 1 F32[2,3] ret.
        unsafe {
            let arg = &*(*(*frame).args.args).cast::<XLA_FFI_Buffer>();
            let ret = &*(*(*frame).rets.rets).cast::<XLA_FFI_Buffer>();
            let arg_dims = std::slice::from_raw_parts(arg.dims, arg.rank as usize);
            let ret_dims = std::slice::from_raw_parts(ret.dims, ret.rank as usize);
            assert_eq!(arg_dims, &[2, 3], "FFI operand dims must stay logical [2, 3]");
            assert_eq!(ret_dims, &[2, 3], "FFI result dims must stay logical [2, 3]");
            let src = std::slice::from_raw_parts(arg.data.cast::<f32>(), 6);
            let dst = std::slice::from_raw_parts_mut(ret.data.cast::<f32>(), 6);
            // Input `[1,2,3; 4,5,6]` in col-major order must be `[1,4,2,5,3,6]`.
            assert_eq!(src, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
            for i in 0..6 {
                dst[i] = src[i] + 10.0 * (i as f32);
            }
            null_mut()
        }
    }
    let ffi_ext = unsafe {
        let p = find_ext(API.0.extension_start, PJRT_Extension_Type_FFI);
        assert!(!p.is_null());
        &*(p as *const PJRT_FFI_Extension)
    };
    let target_name = "rime_test_col_major_ffi";
    let platform = "Host";
    let mut reg: PJRT_FFI_Register_Handler_Args = unsafe { std::mem::zeroed() };
    reg.struct_size = size_of::<PJRT_FFI_Register_Handler_Args>();
    reg.target_name = target_name.as_ptr().cast();
    reg.target_name_size = target_name.len();
    reg.platform_name = platform.as_ptr().cast();
    reg.platform_name_size = platform.len();
    reg.handler = col_major_ffi as *mut c_void;
    assert_eq!(outcome(unsafe { ffi_ext.register_handler.unwrap()(&raw mut reg) }), Ok(()));

    let cc_mlir = r#""builtin.module"() ({
      "func.func"() <{function_type = (tensor<2x3xf32>) -> tensor<2x3xf32>, sym_name = "main"}> ({
      ^bb0(%x: tensor<2x3xf32>):
        %y = "stablehlo.custom_call"(%x) <{
          api_version = 4 : i32,
          call_target_name = "rime_test_col_major_ffi",
          operand_layouts = [dense<[0, 1]> : tensor<2xindex>],
          result_layouts = [dense<[0, 1]> : tensor<2xindex>]
        }> : (tensor<2x3xf32>) -> tensor<2x3xf32>
        "func.return"(%y) : (tensor<2x3xf32>) -> ()
      }) : () -> ()
    }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
    let cc_prog = mlir_program(cc_mlir);
    let cc_exec = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const cc_prog })).executable;
    let cc_in = buffer(client, &host_in, &[2, 3], &[]);
    let cc_out = run(cc_exec, &raw mut exec_opts, cc_in);
    // Col-major written `[1, 14, 22, 35, 43, 56]` unpermuted back to row-major `[2, 3]` -> `[1, 22, 43, 14, 35, 56]`.
    assert_eq!(values(cc_out), vec![1.0, 22.0, 43.0, 14.0, 35.0, 56.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: cc_out }));
    // Tiling the [3, 2] physical plane by [3, 1] interleaves
    // columns back into row order. FFI still receives [2, 3].
    let tiled = cc_mlir.replace("result_layouts =",
        "result_tilings = [[dense<[3, 1]> : tensor<2xindex>]], result_layouts =");
    let tiled_prog = mlir_program(&tiled);
    let tiled_exec = get!(Client_Compile(PJRT_Client_Compile_Args { client, program: &raw const tiled_prog })).executable;
    let tiled_out = run(tiled_exec, &raw mut exec_opts, cc_in);
    assert_eq!(values(tiled_out), vec![1.0, 14.0, 22.0, 35.0, 43.0, 56.0]);
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: tiled_out }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: tiled_exec }));
    get!(Buffer_Destroy(PJRT_Buffer_Destroy_Args { buffer: cc_in }));
    get!(LoadedExecutable_Destroy(PJRT_LoadedExecutable_Destroy_Args { executable: cc_exec }));
    get!(Client_Destroy(PJRT_Client_Destroy_Args { client }));
}
