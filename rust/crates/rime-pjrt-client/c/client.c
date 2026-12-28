/* Goes through the life of a PJRT client as frontends do, with nothing but the API's own header.
 *
 * `CHECK` returns the line it is on when something is not as the API says, which is what the caller gets to know. */

#include <string.h>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_layouts_extension.h"

#define CHECK(what) \
  do {              \
    if (!(what)) return __LINE__; \
  } while (0)

/* Declares the arguments of a function, all else zero, and calls it. */
#define ARGS(function, name)          \
  function##_Args name;               \
  memset(&name, 0, sizeof(name));     \
  name.struct_size = function##_Args_STRUCT_SIZE
#define CALL(function, name) CHECK(succeeded(api, api->function(&name)))

static void destroy(const PJRT_Api* api, PJRT_Error* error) {
  PJRT_Error_Destroy_Args args;
  memset(&args, 0, sizeof(args));
  args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  args.error = error;
  api->PJRT_Error_Destroy(&args);
}

static bool succeeded(const PJRT_Api* api, PJRT_Error* error) {
  if (error != NULL) destroy(api, error);
  return error == NULL;
}

/* Whether `error` is one of `code` that says why, both by the table's functions and by its own. */
static bool failed(const PJRT_Api* api, PJRT_Error* error, PJRT_Error_Code code) {
  PJRT_Error_GetCode_Args found;
  PJRT_Error_Message_Args message;
  const char* own_message = NULL;
  size_t own_size = 0;
  bool as_expected;
  if (error == NULL) return false;
  memset(&found, 0, sizeof(found));
  found.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  found.error = error;
  memset(&message, 0, sizeof(message));
  message.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  message.error = error;
  api->PJRT_Error_Message(&message);
  error->vtable->message(error, &own_message, &own_size);
  as_expected = succeeded(api, api->PJRT_Error_GetCode(&found)) && found.code == code &&
                error->vtable->get_code(error) == code && message.message_size > 0 &&
                own_size == message.message_size && memcmp(own_message, message.message, own_size) == 0;
  destroy(api, error);
  return as_expected;
}

static int await(const PJRT_Api* api, PJRT_Event* event) {
  ARGS(PJRT_Event_Await, wait);
  ARGS(PJRT_Event_IsReady, ready);
  ARGS(PJRT_Event_Error, error);
  ARGS(PJRT_Event_Destroy, end);
  CHECK(event != NULL);
  wait.event = ready.event = error.event = end.event = event;
  CALL(PJRT_Event_Await, wait);
  CALL(PJRT_Event_IsReady, ready);
  CHECK(ready.is_ready);
  CALL(PJRT_Event_Error, error);
  CALL(PJRT_Event_Destroy, end);
  return 0;
}

struct called {
  int times;
  PJRT_Error_Code code;
};

static void on_ready(PJRT_Error* error, void* user) {
  struct called* called = user;
  called->times++;
  if (error != NULL) {
    called->code = error->vtable->get_code(error);
    error->vtable->destroy(error);
  }
}

static int check_events(const PJRT_Api* api) {
  struct called called = {0, PJRT_Error_Code_OK};
  ARGS(PJRT_Event_Create, create);
  ARGS(PJRT_Event_OnReady, callback);
  ARGS(PJRT_Event_IsReady, ready);
  ARGS(PJRT_Event_Error, error);
  ARGS(PJRT_Event_Set, set);
  ARGS(PJRT_Event_Destroy, end);
  CALL(PJRT_Event_Create, create);
  callback.event = ready.event = error.event = set.event = end.event = create.event;
  callback.callback = on_ready;
  callback.user_arg = &called;
  CALL(PJRT_Event_OnReady, callback);
  CALL(PJRT_Event_IsReady, ready);
  CHECK(!ready.is_ready && called.times == 0);
  CHECK(failed(api, api->PJRT_Event_Error(&error), PJRT_Error_Code_FAILED_PRECONDITION));
  set.error_code = PJRT_Error_Code_NOT_FOUND;
  set.error_message = "gone";
  set.error_message_size = 4;
  CALL(PJRT_Event_Set, set);
  CHECK(called.times == 1 && called.code == PJRT_Error_Code_NOT_FOUND);
  CALL(PJRT_Event_OnReady, callback);
  CHECK(called.times == 2);
  CHECK(failed(api, api->PJRT_Event_Set(&set), PJRT_Error_Code_FAILED_PRECONDITION));
  CHECK(failed(api, api->PJRT_Event_Error(&error), PJRT_Error_Code_NOT_FOUND));
  CALL(PJRT_Event_Destroy, end);
  return 0;
}

static int check_devices(const PJRT_Api* api, PJRT_Client* client, PJRT_Device** device, PJRT_Memory** memory) {
  size_t i;
  ARGS(PJRT_Client_Devices, devices);
  ARGS(PJRT_Client_AddressableDevices, addressable);
  ARGS(PJRT_Client_AddressableMemories, memories);
  ARGS(PJRT_Client_PlatformName, name);
  ARGS(PJRT_Client_TopologyDescription, topology);
  ARGS(PJRT_TopologyDescription_PlatformName, topology_name);
  ARGS(PJRT_TopologyDescription_GetDeviceDescriptions, descriptions);
  devices.client = addressable.client = memories.client = name.client = topology.client = client;
  CALL(PJRT_Client_Devices, devices);
  CALL(PJRT_Client_AddressableDevices, addressable);
  CALL(PJRT_Client_AddressableMemories, memories);
  CALL(PJRT_Client_PlatformName, name);
  CHECK(devices.num_devices == 2 && addressable.num_addressable_devices == 2);
  /* Each device's own memory, and the host's pinned memory beside it. */
  CHECK(memories.num_addressable_memories == 2 * devices.num_devices && name.platform_name_size > 0);
  CALL(PJRT_Client_TopologyDescription, topology);
  topology_name.topology = descriptions.topology = topology.topology;
  CALL(PJRT_TopologyDescription_PlatformName, topology_name);
  CHECK(topology_name.platform_name_size == name.platform_name_size);
  CALL(PJRT_TopologyDescription_GetDeviceDescriptions, descriptions);
  CHECK(descriptions.num_descriptions == 2);
  for (i = 0; i < devices.num_devices; i++) {
    ARGS(PJRT_Device_GetDescription, description);
    ARGS(PJRT_DeviceDescription_Id, id);
    ARGS(PJRT_DeviceDescription_Kind, kind);
    ARGS(PJRT_Client_LookupDevice, lookup);
    ARGS(PJRT_Device_DefaultMemory, own);
    ARGS(PJRT_Memory_AddressableByDevices, by);
    ARGS(PJRT_Memory_Kind, memory_kind);
    ARGS(PJRT_Device_GetAttributes, attributes);
    description.device = own.device = attributes.device = devices.devices[i];
    CALL(PJRT_Device_GetDescription, description);
    id.device_description = kind.device_description = description.device_description;
    CALL(PJRT_DeviceDescription_Id, id);
    CALL(PJRT_DeviceDescription_Kind, kind);
    CHECK(kind.device_kind_size > 0);
    lookup.client = client;
    lookup.id = id.id;
    CALL(PJRT_Client_LookupDevice, lookup);
    CHECK(lookup.device == devices.devices[i]);
    CALL(PJRT_Device_DefaultMemory, own);
    /* Its own memory comes first of its two. */
    CHECK(own.memory == memories.addressable_memories[2 * i]);
    by.memory = memory_kind.memory = own.memory;
    CALL(PJRT_Memory_AddressableByDevices, by);
    CHECK(by.num_devices == 1 && by.devices[0] == devices.devices[i]);
    CALL(PJRT_Memory_Kind, memory_kind);
    CHECK(memory_kind.kind_size > 0);
    CALL(PJRT_Device_GetAttributes, attributes);
    attributes.attributes_deleter(attributes.device_attributes);
  }
  {
    ARGS(PJRT_Client_LookupDevice, lookup);
    lookup.client = client;
    lookup.id = 77;
    CHECK(failed(api, api->PJRT_Client_LookupDevice(&lookup), PJRT_Error_Code_NOT_FOUND));
  }
  *device = devices.devices[0];
  /* The host's pinned memory beside the first device's. */
  *memory = memories.addressable_memories[1];
  return 0;
}

/* Counts how often what is attached to a memory was let go of. */
static void release(void* data) { *(int*)data += 1; }

static int to_device(const PJRT_Api* api, PJRT_Client* client, PJRT_Device* device, const void* data,
                     const int64_t* dims, size_t num_dims, const int64_t* strides, PJRT_Buffer** buffer) {
  ARGS(PJRT_Client_BufferFromHostBuffer, args);
  args.client = client;
  args.data = data;
  args.type = PJRT_Buffer_Type_F32;
  args.dims = dims;
  args.num_dims = num_dims;
  args.byte_strides = strides;
  args.num_byte_strides = strides == NULL ? 0 : num_dims;
  args.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
  args.device = device;
  CALL(PJRT_Client_BufferFromHostBuffer, args);
  *buffer = args.buffer;
  return await(api, args.done_with_host_buffer);
}

static int to_host(const PJRT_Api* api, PJRT_Buffer* buffer, PJRT_Buffer_MemoryLayout* layout, void* data,
                   size_t size) {
  ARGS(PJRT_Buffer_ToHostBuffer, args);
  args.src = buffer;
  args.host_layout = layout;
  CALL(PJRT_Buffer_ToHostBuffer, args);
  CHECK(args.dst_size == size && args.event == NULL);
  args.dst = data;
  args.dst_size = size - 1;
  CHECK(failed(api, api->PJRT_Buffer_ToHostBuffer(&args), PJRT_Error_Code_INVALID_ARGUMENT));
  args.dst_size = size;
  CALL(PJRT_Buffer_ToHostBuffer, args);
  return await(api, args.event);
}

static int destroy_buffer(const PJRT_Api* api, PJRT_Buffer* buffer) {
  ARGS(PJRT_Buffer_Destroy, args);
  args.buffer = buffer;
  CALL(PJRT_Buffer_Destroy, args);
  return 0;
}

/* A matrix given by columns comes back by rows, by columns, and as a copy elsewhere. */
static int check_buffers(const PJRT_Api* api, PJRT_Client* client, PJRT_Device* device, PJRT_Memory* memory) {
  const float columns[6] = {1, 4, 2, 5, 3, 6};
  const float rows[6] = {1, 2, 3, 4, 5, 6};
  const int64_t dims[2] = {2, 3};
  const int64_t strides[2] = {4, 8};
  const int64_t column_major[2] = {0, 1};
  float back[6] = {0};
  PJRT_Buffer* buffer = NULL;
  PJRT_Buffer_MemoryLayout layout;
  int line;
  ARGS(PJRT_Buffer_Dimensions, shape);
  ARGS(PJRT_Buffer_ElementType, type);
  ARGS(PJRT_Buffer_GetMemoryLayout, own);
  ARGS(PJRT_Buffer_OnDeviceSizeInBytes, size);
  ARGS(PJRT_Buffer_Device, where);
  ARGS(PJRT_Buffer_CopyToMemory, copy);
  ARGS(PJRT_Buffer_Delete, delete);
  ARGS(PJRT_Buffer_IsDeleted, deleted);
  ARGS(PJRT_Buffer_ToHostBuffer, gone);
  line = to_device(api, client, device, columns, dims, 2, strides, &buffer);
  if (line != 0) return line;
  shape.buffer = type.buffer = own.buffer = size.buffer = where.buffer = copy.buffer = buffer;
  delete.buffer = deleted.buffer = gone.src = buffer;
  CALL(PJRT_Buffer_Dimensions, shape);
  CHECK(shape.num_dims == 2 && shape.dims[0] == 2 && shape.dims[1] == 3);
  CALL(PJRT_Buffer_ElementType, type);
  CHECK(type.type == PJRT_Buffer_Type_F32);
  CALL(PJRT_Buffer_GetMemoryLayout, own);
  CHECK(own.layout.type == PJRT_Buffer_MemoryLayout_Type_Tiled && own.layout.tiled.minor_to_major_size == 2);
  CHECK(own.layout.tiled.minor_to_major[0] == 1 && own.layout.tiled.minor_to_major[1] == 0);
  CALL(PJRT_Buffer_OnDeviceSizeInBytes, size);
  CHECK(size.on_device_size_in_bytes == sizeof(rows));
  CALL(PJRT_Buffer_Device, where);
  CHECK(where.device == device);
  line = to_host(api, buffer, NULL, back, sizeof(back));
  if (line != 0) return line;
  CHECK(memcmp(back, rows, sizeof(rows)) == 0);
  memset(&layout, 0, sizeof(layout));
  layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
  layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
  layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
  layout.tiled.minor_to_major = column_major;
  layout.tiled.minor_to_major_size = 2;
  line = to_host(api, buffer, &layout, back, sizeof(back));
  if (line != 0) return line;
  CHECK(memcmp(back, columns, sizeof(columns)) == 0);
  copy.dst_memory = memory;
  CALL(PJRT_Buffer_CopyToMemory, copy);
  CALL(PJRT_Buffer_Delete, delete);
  CALL(PJRT_Buffer_IsDeleted, deleted);
  CHECK(deleted.is_deleted);
  gone.dst = back;
  gone.dst_size = sizeof(back);
  CHECK(failed(api, api->PJRT_Buffer_ToHostBuffer(&gone), PJRT_Error_Code_FAILED_PRECONDITION));
  line = to_host(api, copy.dst_buffer, NULL, back, sizeof(back));
  if (line != 0) return line;
  CHECK(memcmp(back, rows, sizeof(rows)) == 0);
  line = destroy_buffer(api, copy.dst_buffer);
  return line != 0 ? line : destroy_buffer(api, buffer);
}

static int check_layouts(const PJRT_Api* api, PJRT_Client* client, PJRT_Executable* executable) {
  const PJRT_Extension_Base* extension = api->extension_start;
  const PJRT_Layouts_Extension* layouts;
  while (extension != NULL && extension->type != PJRT_Extension_Type_Layouts) extension = extension->next;
  CHECK(extension != NULL);
  layouts = (const PJRT_Layouts_Extension*)extension;
  {
    ARGS(PJRT_Layouts_PJRT_Client_GetDefaultLayout, own);
    ARGS(PJRT_Layouts_MemoryLayout_Serialize, text);
    ARGS(PJRT_Layouts_MemoryLayout_Destroy, end);
    ARGS(PJRT_Layouts_PJRT_Executable_GetOutputLayouts, outputs);
    own.client = client;
    own.type = PJRT_Buffer_Type_F32;
    own.num_dims = 3;
    CHECK(succeeded(api, layouts->PJRT_Layouts_PJRT_Client_GetDefaultLayout(&own)));
    text.layout = end.layout = own.layout;
    CHECK(succeeded(api, layouts->PJRT_Layouts_MemoryLayout_Serialize(&text)));
    CHECK(text.serialized_bytes_size == 7 && memcmp(text.serialized_bytes, "{2,1,0}", 7) == 0);
    text.serialized_layout_deleter(text.serialized_layout);
    CHECK(succeeded(api, layouts->PJRT_Layouts_MemoryLayout_Destroy(&end)));
    outputs.executable = executable;
    CHECK(succeeded(api, layouts->PJRT_Layouts_PJRT_Executable_GetOutputLayouts(&outputs)));
    CHECK(outputs.num_outputs == 1);
    text.layout = outputs.layouts[0];
    CHECK(succeeded(api, layouts->PJRT_Layouts_MemoryLayout_Serialize(&text)));
    CHECK(text.serialized_bytes_size == 3 && memcmp(text.serialized_bytes, "{0}", 3) == 0);
    text.serialized_layout_deleter(text.serialized_layout);
  }
  return 0;
}

static int check_program(const PJRT_Api* api, PJRT_Client* client, PJRT_Device* device, char* code, size_t size) {
  const float before[3] = {1, 2.5, -1};
  const float after[3] = {2, 3.5, 0};
  const int64_t three = 3;
  float back[3] = {0};
  PJRT_Buffer* argument = NULL;
  PJRT_Buffer* result = NULL;
  PJRT_Buffer* const* arguments;
  PJRT_Buffer** results = &result;
  PJRT_Event* done = NULL;
  PJRT_ExecuteOptions options;
  PJRT_Program program;
  PJRT_Executable* executable;
  int line;
  ARGS(PJRT_Client_Compile, compile);
  ARGS(PJRT_LoadedExecutable_GetExecutable, get);
  ARGS(PJRT_LoadedExecutable_Execute, execute);
  ARGS(PJRT_LoadedExecutable_Delete, delete);
  ARGS(PJRT_LoadedExecutable_Destroy, end);
  ARGS(PJRT_LoadedExecutable_AddressableDevices, devices);
  ARGS(PJRT_LoadedExecutable_GetDeviceAssignment, assignment);
  ARGS(PJRT_Executable_Destroy, end_executable);
  ARGS(PJRT_Executable_NumOutputs, count);
  ARGS(PJRT_Executable_OutputElementTypes, types);
  ARGS(PJRT_Executable_OutputDimensions, dims);
  ARGS(PJRT_Executable_OutputMemoryKinds, kinds);
  ARGS(PJRT_Executable_Fingerprint, fingerprint);
  ARGS(PJRT_Executable_OptimizedProgram, optimized);
  ARGS(PJRT_Executable_GetCompiledMemoryStats, memory);
  memset(&program, 0, sizeof(program));
  program.struct_size = PJRT_Program_STRUCT_SIZE;
  program.code = code;
  program.code_size = size;
  program.format = "hlo";
  program.format_size = 3;
  compile.client = client;
  compile.program = &program;
  CHECK(failed(api, api->PJRT_Client_Compile(&compile), PJRT_Error_Code_UNIMPLEMENTED));
  program.format = "mlir";
  program.format_size = 4;
  program.code_size = size / 2;
  CHECK(failed(api, api->PJRT_Client_Compile(&compile), PJRT_Error_Code_INVALID_ARGUMENT));
  program.code_size = size;
  CALL(PJRT_Client_Compile, compile);

  get.loaded_executable = compile.executable;
  CALL(PJRT_LoadedExecutable_GetExecutable, get);
  executable = get.executable;
  count.executable = types.executable = dims.executable = kinds.executable = executable;
  fingerprint.executable = optimized.executable = memory.executable = end_executable.executable = executable;
  CALL(PJRT_Executable_NumOutputs, count);
  CHECK(count.num_outputs == 1);
  CALL(PJRT_Executable_OutputElementTypes, types);
  CHECK(types.num_output_types == 1 && types.output_types[0] == PJRT_Buffer_Type_F32);
  CALL(PJRT_Executable_OutputDimensions, dims);
  CHECK(dims.num_outputs == 1 && dims.dim_sizes[0] == 1 && dims.dims[0] == 3);
  CALL(PJRT_Executable_OutputMemoryKinds, kinds);
  CHECK(kinds.num_outputs == 1 && kinds.memory_kind_sizes[0] > 0);
  CALL(PJRT_Executable_Fingerprint, fingerprint);
  CHECK(fingerprint.executable_fingerprint_size == 64);
  CALL(PJRT_Executable_GetCompiledMemoryStats, memory);
  CHECK(memory.argument_size_in_bytes == 12 && memory.output_size_in_bytes == 12);
  memset(&program, 0, sizeof(program));
  program.struct_size = PJRT_Program_STRUCT_SIZE;
  optimized.program = &program;
  CALL(PJRT_Executable_OptimizedProgram, optimized);
  CHECK(program.code_size == size && program.format_size == 4);
  line = check_layouts(api, client, executable);
  if (line != 0) return line;
  /* An executable is of its own, and outlives neither more nor less than what it is destroyed for. */
  CALL(PJRT_Executable_Destroy, end_executable);

  devices.executable = assignment.executable = compile.executable;
  CALL(PJRT_LoadedExecutable_AddressableDevices, devices);
  CHECK(devices.num_addressable_devices == 1 && devices.addressable_devices[0] == device);
  CALL(PJRT_LoadedExecutable_GetDeviceAssignment, assignment);
  CHECK(assignment.serialized_bytes_size > 0);
  assignment.serialized_device_assignment_deleter(assignment.serialized_device_assignment);

  line = to_device(api, client, device, before, &three, 1, NULL, &argument);
  if (line != 0) return line;
  memset(&options, 0, sizeof(options));
  options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
  arguments = &argument;
  execute.executable = compile.executable;
  execute.options = &options;
  execute.argument_lists = &arguments;
  execute.num_devices = 1;
  execute.num_args = 0;
  execute.output_lists = &results;
  execute.device_complete_events = &done;
  CHECK(failed(api, api->PJRT_LoadedExecutable_Execute(&execute), PJRT_Error_Code_INVALID_ARGUMENT));
  CHECK(result == NULL && done == NULL);
  execute.num_args = 1;
  CALL(PJRT_LoadedExecutable_Execute, execute);
  line = await(api, done);
  if (line != 0) return line;
  line = to_host(api, result, NULL, back, sizeof(back));
  if (line != 0) return line;
  CHECK(memcmp(back, after, sizeof(after)) == 0);
  delete.executable = end.executable = compile.executable;
  CALL(PJRT_LoadedExecutable_Delete, delete);
  CHECK(failed(api, api->PJRT_LoadedExecutable_Execute(&execute), PJRT_Error_Code_FAILED_PRECONDITION));
  CALL(PJRT_LoadedExecutable_Destroy, end);
  /* Buffers outlive the program that made them. */
  line = to_host(api, result, NULL, back, sizeof(back));
  if (line != 0) return line;
  line = destroy_buffer(api, result);
  return line != 0 ? line : destroy_buffer(api, argument);
}

int rime_run_client(const PJRT_Api* api, const char* program, size_t size) {
  int data[2] = {0, 0};
  int key = 0;
  int line;
  PJRT_Device* device = NULL;
  PJRT_Memory* memory = NULL;
  PJRT_NamedValue option;
  ARGS(PJRT_Plugin_Initialize, initialize);
  ARGS(PJRT_Plugin_Attributes, attributes);
  ARGS(PJRT_Client_Create, create);
  ARGS(PJRT_Client_Destroy, end);
  ARGS(PJRT_Client_DefaultDeviceAssignment, assignment);
  int devices[2] = {-1, -1};
  CHECK(api != NULL && api->struct_size >= PJRT_Api_STRUCT_SIZE);
  CHECK(api->pjrt_api_version.major_version == PJRT_API_MAJOR);
  CHECK(api->pjrt_api_version.minor_version == PJRT_API_MINOR);
  CALL(PJRT_Plugin_Initialize, initialize);
  CALL(PJRT_Plugin_Attributes, attributes);
  CHECK(attributes.num_attributes > 0);

  /* Arguments of an older caller that lack what this plugin needs, and none at all. */
  create.struct_size = 8;
  CHECK(failed(api, api->PJRT_Client_Create(&create), PJRT_Error_Code_INVALID_ARGUMENT));
  CHECK(failed(api, api->PJRT_Client_Create(NULL), PJRT_Error_Code_INVALID_ARGUMENT));
  CHECK(failed(api, api->PJRT_Client_Destroy(NULL), PJRT_Error_Code_INVALID_ARGUMENT));
  {
    ARGS(PJRT_Client_Devices, nobody);
    CHECK(failed(api, api->PJRT_Client_Devices(&nobody), PJRT_Error_Code_INVALID_ARGUMENT));
  }
  {
    /* An executable or buffer that is not there serializes to nothing and lies nowhere; a function the plugin lacks
       says so. */
    ARGS(PJRT_Executable_Serialize, missing);
    CHECK(failed(api, api->PJRT_Executable_Serialize(&missing), PJRT_Error_Code_INVALID_ARGUMENT));
    ARGS(PJRT_Buffer_UnsafePointer, unsafe_pointer);
    CHECK(failed(api, api->PJRT_Buffer_UnsafePointer(&unsafe_pointer), PJRT_Error_Code_INVALID_ARGUMENT));
    ARGS(PJRT_Client_DmaMap, dma_map);
    CHECK(failed(api, api->PJRT_Client_DmaMap(&dma_map), PJRT_Error_Code_UNIMPLEMENTED));
    ARGS(PJRT_TopologyDescription_Create, topology);
    CALL(PJRT_TopologyDescription_Create, topology);
    CHECK(topology.topology != NULL);
    ARGS(PJRT_TopologyDescription_Destroy, topology_destroy);
    topology_destroy.topology = topology.topology;
    CALL(PJRT_TopologyDescription_Destroy, topology_destroy);
  }

  create.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  memset(&option, 0, sizeof(option));
  option.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  option.name = "num_devices";
  option.name_size = 11;
  option.type = PJRT_NamedValue_kInt64;
  option.int64_value = 0;
  option.value_size = 1;
  create.create_options = &option;
  create.num_options = 1;
  CHECK(failed(api, api->PJRT_Client_Create(&create), PJRT_Error_Code_INVALID_ARGUMENT));
  option.int64_value = 2;
  CALL(PJRT_Client_Create, create);
  CHECK(create.client != NULL);

  assignment.client = create.client;
  assignment.num_replicas = 2;
  assignment.num_partitions = 1;
  assignment.default_assignment = devices;
  assignment.default_assignment_size = 1;
  CHECK(failed(api, api->PJRT_Client_DefaultDeviceAssignment(&assignment), PJRT_Error_Code_INVALID_ARGUMENT));
  assignment.default_assignment_size = 2;
  CALL(PJRT_Client_DefaultDeviceAssignment, assignment);
  CHECK(devices[0] == 0 && devices[1] == 1);

  line = check_events(api);
  if (line != 0) return line;
  line = check_devices(api, create.client, &device, &memory);
  if (line != 0) return line;
  line = check_buffers(api, create.client, device, memory);
  if (line != 0) return line;
  line = check_program(api, create.client, device, (char*)program, size);
  if (line != 0) return line;

  /* What a caller attaches to a memory is let go of when it is replaced, and when the client ends. */
  CHECK(memory->vtable->get_user_data(memory, &key) == NULL);
  memory->vtable->set_user_data(memory, &key, &data[0], release);
  CHECK(memory->vtable->get_user_data(memory, &key) == &data[0]);
  memory->vtable->set_user_data(memory, &key, &data[1], release);
  CHECK(data[0] == 1 && data[1] == 0);
  end.client = create.client;
  CALL(PJRT_Client_Destroy, end);
  CHECK(data[0] == 1 && data[1] == 1);
  return 0;
}
