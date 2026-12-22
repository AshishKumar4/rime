// A libcuda for tests on machines without a GPU. Compiled against the real cuda.h, so a signature or
// struct that differs from CUDA's does not build.
//
// Memory is host memory. Work runs, in order, when it is put on a stream, and is written to a journal
// the tests read. A held stream leaves its work undone until the stream is finished or waited for. A
// kernel launch computes nothing: it is journalled with the exact bytes of its parameters.
#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Op = std::function<void()>;

struct Stream {
    uint64_t submitted = 0, completed = 0;
    bool held = false, capturing = false;
    std::vector<Op> captured;
    std::deque<Op> waiting;
};
struct Event {
    Stream* stream = nullptr;
    uint64_t position = 0;
};
struct Param {
    size_t bytes, align;
};
struct Function {
    std::string name;
    std::vector<Param> params;
    int opted_in_smem = 0;
};
struct Module {
    bool cubin = false;
    std::map<std::string, Function> functions;
};
struct Graph {
    std::vector<Op> ops;
};
struct Block {
    size_t bytes;
    bool live;
    CUcontext context;
};
struct Descriptor {
    uint64_t address;
    uint32_t type, rank;
    uint64_t dims[5];
    uint32_t box[5], swizzle;
};
static_assert(sizeof(Descriptor) <= sizeof(CUtensorMap));

constexpr unsigned kPortableSmem = 48 * 1024;

std::recursive_mutex lock;
std::string journal;
std::map<CUdeviceptr, Block> memory;  // Freed blocks stay, so a late access is seen.
int capability[2] = {10, 3};
bool refusing_launches = false;
int primary_context, host_context;
thread_local CUcontext current = nullptr;

using Guard = std::lock_guard<std::recursive_mutex>;

template <class... T>
void note(const T&... parts) {
    std::ostringstream line;
    (line << ... << parts);
    journal += line.str() + "\n";
}

Stream* of(CUstream handle) { return reinterpret_cast<Stream*>(handle); }
uint64_t id(const void* handle) { return reinterpret_cast<uint64_t>(handle); }

void step(Stream* stream) {
    Op op = std::move(stream->waiting.front());
    stream->waiting.pop_front();
    op();
    ++stream->completed;
}

void finish(Stream* stream) {
    while (!stream->waiting.empty()) step(stream);
}

CUresult submit(CUstream handle, Op op) {
    Stream* stream = of(handle);
    if (stream->capturing) {
        stream->captured.push_back(std::move(op));
        return CUDA_SUCCESS;
    }
    ++stream->submitted;
    stream->waiting.push_back(std::move(op));
    if (!stream->held) finish(stream);
    return CUDA_SUCCESS;
}

const Block* find(CUdeviceptr address) {
    auto after = memory.upper_bound(address);
    if (after == memory.begin()) return nullptr;
    const auto& [start, block] = *std::prev(after);
    return address < start + block.bytes ? &block : nullptr;
}

// Checked when work runs.
void touch(const char* what, CUdeviceptr address) {
    const Block* block = find(address);
    if (block && !block->live) note("use-after-free ", what, " ", address);
}

// Checked when work is put on a stream, recording or not.
void name(const char* what, CUdeviceptr address) {
    const Block* block = find(address);
    if (block && block->context != current) note("wrong-context ", what, " ", address);
}

CUresult allocate(CUdeviceptr* out, size_t bytes) {
    if (bytes == 0) return CUDA_ERROR_INVALID_VALUE;
    void* block = std::aligned_alloc(512, (bytes + 511) / 512 * 512);
    std::memset(block, 0xCD, bytes);
    *out = reinterpret_cast<CUdeviceptr>(block);
    memory[*out] = {bytes, true, current};
    return CUDA_SUCCESS;
}

void release(CUdeviceptr address) {
    Block& block = memory.at(address);
    if (!block.live) note("double-free ", address);
    block.live = false;
    std::memset(reinterpret_cast<void*>(address), 0xDD, block.bytes);
}

// The entry points of PTX text, with the size and alignment of each parameter.
void parse(const std::string& text, Module& module) {
    for (size_t at = text.find(".entry "); at != std::string::npos; at = text.find(".entry ", at + 1)) {
        size_t open = text.find('(', at), close = text.find(')', open);
        Function function;
        std::istringstream(text.substr(at + 7, open - at - 7)) >> function.name;
        std::istringstream params(text.substr(open + 1, close - open - 1));
        for (std::string param; std::getline(params, param, ',');) {
            std::istringstream words(param);
            std::string word, type;
            size_t align = 0;
            words >> word >> type;
            if (type == ".align") words >> align >> type;
            words >> word;
            size_t width = std::stoul(type.substr(type.find_first_of("0123456789"))) / 8;
            size_t bracket = word.find('[');
            size_t count = bracket == std::string::npos ? 1 : std::stoul(word.substr(bracket + 1));
            function.params.push_back({width * count, align ? align : width});
        }
        module.functions[function.name] = function;
    }
}

struct Shape {
    unsigned x, y, z;
};
std::ostream& operator<<(std::ostream& out, const Shape& shape) {
    return out << shape.x << "," << shape.y << "," << shape.z;
}

CUresult launch(CUfunction handle, Shape grid, Shape block, Shape cluster, unsigned smem,
                CUstream stream, void** values) {
    if (refusing_launches) return CUDA_ERROR_LAUNCH_FAILED;
    auto* function = reinterpret_cast<Function*>(handle);
    if (smem > kPortableSmem && smem > unsigned(function->opted_in_smem)) return CUDA_ERROR_INVALID_VALUE;
    if (grid.x % cluster.x || grid.y % cluster.y || grid.z % cluster.z) return CUDA_ERROR_INVALID_VALUE;
    std::vector<std::vector<uint8_t>> params;
    for (size_t i = 0; i < function->params.size(); ++i) {
        const auto* value = static_cast<const uint8_t*>(values[i]);
        if (function->params[i].bytes >= sizeof(CUdeviceptr)) {
            CUdeviceptr address;
            std::memcpy(&address, value, sizeof address);
            name("launch", address);
        }
        if (reinterpret_cast<uintptr_t>(value) % function->params[i].align) note("misaligned parameter ", i);
        params.emplace_back(value, value + function->params[i].bytes);
    }
    std::string symbol = function->name;
    return submit(stream, [=] {
        std::ostringstream bytes;
        for (const auto& param : params) {
            CUdeviceptr address = 0;
            if (param.size() >= sizeof address) std::memcpy(&address, param.data(), sizeof address);
            touch("launch", address);
            bytes << " ";
            for (uint8_t byte : param) bytes << "0123456789abcdef"[byte >> 4] << "0123456789abcdef"[byte & 15];
        }
        note("launch ", symbol, " ", grid, " ", block, " ", cluster, " ", smem, " ", id(stream), bytes.str());
    });
}

}  // namespace

extern "C" {

// What the tests use beside CUDA's own functions.

// Copies the journal out and clears it, or only returns its size when `capacity` is too small.
size_t stand_in_journal(char* out, size_t capacity) {
    Guard guard(lock);
    size_t bytes = journal.size();
    if (bytes <= capacity) {
        std::memcpy(out, journal.data(), bytes);
        journal.clear();
    }
    return bytes;
}
void stand_in_set_capability(int major, int minor) {
    Guard guard(lock);
    capability[0] = major;
    capability[1] = minor;
}
void stand_in_refuse_launches(int refuse) {
    Guard guard(lock);
    refusing_launches = refuse;
}
void stand_in_hold(CUstream stream) {
    Guard guard(lock);
    of(stream)->held = true;
}
// Runs the first piece of work a held stream has left undone.
void stand_in_step(CUstream stream) {
    Guard guard(lock);
    step(of(stream));
}
void stand_in_finish(CUstream stream) {
    Guard guard(lock);
    of(stream)->held = false;
    finish(of(stream));
}
// A context and a stream some other runtime made.
CUcontext stand_in_host_context() { return reinterpret_cast<CUcontext>(&host_context); }
CUstream stand_in_host_stream() { return reinterpret_cast<CUstream>(new Stream); }

CUresult CUDAAPI cuInit(unsigned int) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuDriverGetVersion(int* version) {
    *version = CUDA_VERSION;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDeviceGetCount(int* count) {
    *count = 1;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDeviceGet(CUdevice* device, int ordinal) {
    *device = ordinal;
    return ordinal == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}
CUresult CUDAAPI cuDeviceGetName(char* name, int length, CUdevice) {
    std::strncpy(name, "stand-in", length);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDeviceGetAttribute(int* value, CUdevice_attribute attribute, CUdevice) {
    Guard guard(lock);
    switch (attribute) {
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *value = capability[0]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *value = capability[1]; return CUDA_SUCCESS;
        default: return CUDA_ERROR_INVALID_VALUE;
    }
}

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext* context, CUdevice) {
    *context = reinterpret_cast<CUcontext>(&primary_context);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDevicePrimaryCtxRelease(CUdevice) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuCtxGetCurrent(CUcontext* context) {
    *context = current;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxSetCurrent(CUcontext context) {
    current = context;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxSynchronize(void) { return CUDA_SUCCESS; }

CUresult CUDAAPI cuStreamCreate(CUstream* stream, unsigned int) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    *stream = reinterpret_cast<CUstream>(new Stream);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamDestroy(CUstream stream) {
    Guard guard(lock);
    note("destroy-stream ", id(stream));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamSynchronize(CUstream stream) {
    Guard guard(lock);
    if (of(stream)->capturing) return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    finish(of(stream));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamQuery(CUstream stream) {
    Guard guard(lock);
    return of(stream)->completed == of(stream)->submitted ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}
CUresult CUDAAPI cuStreamGetPriority(CUstream, int* priority) {
    *priority = 0;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWaitEvent(CUstream, CUevent, unsigned int) { return CUDA_SUCCESS; }

CUresult CUDAAPI cuEventCreate(CUevent* event, unsigned int) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    *event = reinterpret_cast<CUevent>(new Event);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream) {
    Guard guard(lock);
    *reinterpret_cast<Event*>(event) = {of(stream), of(stream)->submitted};
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventQuery(CUevent handle) {
    Guard guard(lock);
    auto* event = reinterpret_cast<Event*>(handle);
    bool done = !event->stream || event->stream->completed >= event->position;
    return done ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}
CUresult CUDAAPI cuEventSynchronize(CUevent handle) {
    Guard guard(lock);
    auto* event = reinterpret_cast<Event*>(handle);
    if (event->stream) finish(event->stream);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventDestroy(CUevent event) {
    Guard guard(lock);
    delete reinterpret_cast<Event*>(event);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolCreate(CUmemoryPool* pool, const CUmemPoolProps*) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    *pool = reinterpret_cast<CUmemoryPool>(new int);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPoolDestroy(CUmemoryPool pool) {
    delete reinterpret_cast<int*>(pool);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPoolSetAttribute(CUmemoryPool, CUmemPool_attribute, void*) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuMemAllocFromPoolAsync(CUdeviceptr* out, size_t bytes, CUmemoryPool, CUstream stream) {
    Guard guard(lock);
    // CUDA would give the graph this memory. The runtime must never let that happen.
    if (of(stream)->capturing) return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    CUresult allocated = allocate(out, bytes);
    return allocated == CUDA_SUCCESS ? submit(stream, [] {}) : allocated;
}
CUresult CUDAAPI cuMemFreeAsync(CUdeviceptr address, CUstream stream) {
    Guard guard(lock);
    note("free ", address);
    return submit(stream, [=] { release(address); });
}
CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr address, unsigned char value, size_t bytes, CUstream stream) {
    Guard guard(lock);
    name("memset", address);
    return submit(stream, [=] {
        touch("memset", address);
        std::memset(reinterpret_cast<void*>(address), value, bytes);
        note("memset ", address, " ", int(value), " ", bytes, " ", id(stream));
    });
}
CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr to, const void* from, size_t bytes, CUstream stream) {
    Guard guard(lock);
    name("upload", to);
    return submit(stream, [=] {
        touch("upload", to);
        std::memcpy(reinterpret_cast<void*>(to), from, bytes);
    });
}
CUresult CUDAAPI cuMemcpyDtoHAsync(void* to, CUdeviceptr from, size_t bytes, CUstream stream) {
    Guard guard(lock);
    name("download", from);
    return submit(stream, [=] {
        touch("download", from);
        std::memcpy(to, reinterpret_cast<const void*>(from), bytes);
    });
}

CUresult CUDAAPI cuModuleLoadData(CUmodule* module, const void* image) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    auto* loaded = new Module;
    loaded->cubin = std::memcmp(image, "\x7f" "ELF", 4) == 0;
    if (!loaded->cubin) parse(static_cast<const char*>(image), *loaded);
    *module = reinterpret_cast<CUmodule>(loaded);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuModuleUnload(CUmodule) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuModuleGetFunction(CUfunction* function, CUmodule handle, const char* name) {
    Guard guard(lock);
    auto* module = reinterpret_cast<Module*>(handle);
    // A cubin's parameters are not parsed here, so its launches are journalled without them.
    if (module->cubin) module->functions[name].name = name;
    auto found = module->functions.find(name);
    if (found == module->functions.end()) return CUDA_ERROR_NOT_FOUND;
    *function = reinterpret_cast<CUfunction>(&found->second);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuFuncSetAttribute(CUfunction function, CUfunction_attribute attribute, int value) {
    if (attribute != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) return CUDA_ERROR_INVALID_VALUE;
    reinterpret_cast<Function*>(function)->opted_in_smem = value;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchKernel(CUfunction function, unsigned int gx, unsigned int gy, unsigned int gz,
                                unsigned int bx, unsigned int by, unsigned int bz, unsigned int smem,
                                CUstream stream, void** params, void**) {
    Guard guard(lock);
    return launch(function, {gx, gy, gz}, {bx, by, bz}, {1, 1, 1}, smem, stream, params);
}
CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction function, void** params, void**) {
    Guard guard(lock);
    Shape cluster = {1, 1, 1};
    for (unsigned i = 0; i < config->numAttrs; ++i) {
        const CUlaunchAttribute& attribute = config->attrs[i];
        if (attribute.id != CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) return CUDA_ERROR_INVALID_VALUE;
        cluster = {attribute.value.clusterDim.x, attribute.value.clusterDim.y, attribute.value.clusterDim.z};
    }
    return launch(function, {config->gridDimX, config->gridDimY, config->gridDimZ},
                  {config->blockDimX, config->blockDimY, config->blockDimZ}, cluster,
                  config->sharedMemBytes, config->hStream, params);
}

CUresult CUDAAPI cuTensorMapEncodeTiled(CUtensorMap* out, CUtensorMapDataType type, cuuint32_t rank,
                                        void* address, const cuuint64_t* dims, const cuuint64_t*,
                                        const cuuint32_t* box, const cuuint32_t*, CUtensorMapInterleave,
                                        CUtensorMapSwizzle swizzle, CUtensorMapL2promotion,
                                        CUtensorMapFloatOOBfill) {
    if (reinterpret_cast<uintptr_t>(out) % 64 || rank == 0 || rank > 5) return CUDA_ERROR_INVALID_VALUE;
    Descriptor descriptor = {};
    descriptor.address = reinterpret_cast<uint64_t>(address);
    descriptor.type = type;
    descriptor.rank = rank;
    std::copy_n(dims, rank, descriptor.dims);
    std::copy_n(box, rank, descriptor.box);
    descriptor.swizzle = swizzle;
    // The C type declares 128-byte alignment; the function requires 64.
    std::memcpy(static_cast<void*>(out), &descriptor, sizeof descriptor);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamBeginCapture(CUstream stream, CUstreamCaptureMode) {
    Guard guard(lock);
    of(stream)->capturing = true;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamIsCapturing(CUstream stream, CUstreamCaptureStatus* status) {
    Guard guard(lock);
    *status = of(stream)->capturing ? CU_STREAM_CAPTURE_STATUS_ACTIVE : CU_STREAM_CAPTURE_STATUS_NONE;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamEndCapture(CUstream stream, CUgraph* graph) {
    Guard guard(lock);
    of(stream)->capturing = false;
    *graph = reinterpret_cast<CUgraph>(new Graph{std::move(of(stream)->captured)});
    of(stream)->captured.clear();
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphInstantiate(CUgraphExec* exec, CUgraph graph, unsigned long long) {
    *exec = reinterpret_cast<CUgraphExec>(new Graph(*reinterpret_cast<Graph*>(graph)));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphUpload(CUgraphExec, CUstream) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuGraphLaunch(CUgraphExec exec, CUstream stream) {
    Guard guard(lock);
    std::vector<Op> ops = reinterpret_cast<Graph*>(exec)->ops;
    return submit(stream, [ops] {
        for (const Op& op : ops) op();
    });
}
CUresult CUDAAPI cuGraphExecDestroy(CUgraphExec exec) {
    delete reinterpret_cast<Graph*>(exec);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphDestroy(CUgraph graph) {
    delete reinterpret_cast<Graph*>(graph);
    return CUDA_SUCCESS;
}

}  // extern "C"
