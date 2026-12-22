// A libcuda for tests on machines without a GPU. Compiled against the real cuda.h, so a signature or
// struct that differs from CUDA's does not build.
//
// Memory is host memory. Work runs, in order, when it is put on a stream, and is written to a journal
// the tests read. A held stream leaves its work undone until the stream is finished or waited for. A
// kernel launch computes nothing: it is journalled with the exact bytes of its parameters. Only the
// kernels that steer loops do their work.
//
// A graph runs its nodes as late in the program as their waits allow: of those that can run, always the
// last one added.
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
    bool held = false;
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
struct Shape {
    unsigned x, y, z;
};
struct Graph;
struct Node {
    std::vector<Node*> waits;
    Op run;
    // A kernel's.
    CUfunction function = nullptr;
    Shape grid = {1, 1, 1}, cluster = {1, 1, 1};
    unsigned smem = 0;
    // A loop's: the word that steers it, and the graph of one turn.
    uint32_t* condition = nullptr;
    CUgraph turn = nullptr;
};
struct Graph {
    std::vector<Node*> nodes;
    std::vector<uint32_t*> conditions;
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
constexpr uint32_t kUnset = 0xdeadbeef;  // A condition no kernel has set since the graph was launched.

std::recursive_mutex lock;
std::string journal;
std::map<CUdeviceptr, Block> memory;  // Freed blocks stay, so a late access is seen.
int capability[2] = {10, 3};
bool refusing_launches = false, refusing_events = false;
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
    note("allocate ", *out, " ", bytes);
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

std::ostream& operator<<(std::ostream& out, const Shape& shape) {
    return out << shape.x << "," << shape.y << "," << shape.z;
}

// Whether CUDA would launch `function` with this shape.
CUresult launchable(CUfunction handle, Shape grid, Shape cluster, unsigned smem) {
    if (refusing_launches) return CUDA_ERROR_LAUNCH_FAILED;
    auto* function = reinterpret_cast<Function*>(handle);
    if (smem > kPortableSmem && smem > unsigned(function->opted_in_smem)) return CUDA_ERROR_INVALID_VALUE;
    if (grid.x % cluster.x || grid.y % cluster.y || grid.z % cluster.z) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

template <class T>
T parameter(const std::vector<uint8_t>& bytes) {
    T value;
    std::memcpy(&value, bytes.data(), sizeof value);
    return value;
}

// The work of one launch, its parameters copied now. `where` is the stream it is on, or 0 in a graph.
std::function<void(Shape)> launch(CUfunction handle, Shape grid, Shape block, unsigned smem, uint64_t where,
                                  void** values) {
    auto* function = reinterpret_cast<Function*>(handle);
    std::vector<std::vector<uint8_t>> params;
    for (size_t i = 0; i < function->params.size(); ++i) {
        const auto* value = static_cast<const uint8_t*>(values[i]);
        if (reinterpret_cast<uintptr_t>(value) % function->params[i].align) note("misaligned parameter ", i);
        params.emplace_back(value, value + function->params[i].bytes);
        if (params[i].size() >= sizeof(CUdeviceptr)) name("launch", parameter<CUdeviceptr>(params[i]));
    }
    std::string symbol = function->name;
    return [=](Shape cluster) {
        std::ostringstream bytes;
        for (const auto& param : params) {
            if (param.size() >= sizeof(CUdeviceptr)) touch("launch", parameter<CUdeviceptr>(param));
            bytes << " ";
            for (uint8_t byte : param) bytes << "0123456789abcdef"[byte >> 4] << "0123456789abcdef"[byte & 15];
        }
        note("launch ", symbol, " ", grid, " ", block, " ", cluster, " ", smem, " ", where, bytes.str());
        // What `cudaGraphSetConditional` does in these kernels.
        if (symbol == "rime_count") {
            uint32_t count = ++*parameter<uint32_t*>(params[1]);
            *parameter<uint32_t*>(params[0]) = count < parameter<uint32_t>(params[2]);
        } else if (symbol == "rime_test") {
            *parameter<uint32_t*>(params[0]) = *parameter<uint32_t*>(params[1]);
        }
    };
}

Graph* of(CUgraph handle) { return reinterpret_cast<Graph*>(handle); }

void start(Graph* graph) {
    for (uint32_t* condition : graph->conditions) *condition = kUnset;
    for (Node* node : graph->nodes)
        if (node->turn) start(of(node->turn));
}

void run(Graph* graph) {
    std::vector<Node*> done;
    auto is_done = [&](Node* node) { return std::find(done.begin(), done.end(), node) != done.end(); };
    while (done.size() < graph->nodes.size()) {
        auto next = std::find_if(graph->nodes.rbegin(), graph->nodes.rend(), [&](Node* node) {
            return !is_done(node) && std::all_of(node->waits.begin(), node->waits.end(), is_done);
        });
        (*next)->run();
        done.push_back(*next);
    }
}

CUresult complete(Graph* graph) {
    for (Node* node : graph->nodes) {
        CUresult result = node->turn       ? complete(of(node->turn))
                          : node->function ? launchable(node->function, node->grid, node->cluster, node->smem)
                                           : CUDA_SUCCESS;
        if (result != CUDA_SUCCESS) return result;
    }
    return CUDA_SUCCESS;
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
void stand_in_refuse_events(int refuse) {
    Guard guard(lock);
    refusing_events = refuse;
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
    if (refusing_events) return CUDA_ERROR_OUT_OF_MEMORY;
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
    CUresult allocated = allocate(out, bytes);
    return allocated == CUDA_SUCCESS ? submit(stream, [] {}) : allocated;
}
CUresult CUDAAPI cuMemFreeAsync(CUdeviceptr address, CUstream stream) {
    Guard guard(lock);
    // CUDA asks for the context only on the default stream, which a borrowed one may be.
    name("free", address);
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
    Guard guard(lock);
    note("load ", id(loaded));
    *module = reinterpret_cast<CUmodule>(loaded);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuModuleUnload(CUmodule module) {
    Guard guard(lock);
    note("unload ", id(module));
    return CUDA_SUCCESS;
}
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
    CUresult result = launchable(function, {gx, gy, gz}, {1, 1, 1}, smem);
    if (result != CUDA_SUCCESS) return result;
    auto work = launch(function, {gx, gy, gz}, {bx, by, bz}, smem, id(stream), params);
    return submit(stream, [=] { work({1, 1, 1}); });
}
CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction function, void** params, void**) {
    Guard guard(lock);
    Shape cluster = {1, 1, 1};
    for (unsigned i = 0; i < config->numAttrs; ++i) {
        const CUlaunchAttribute& attribute = config->attrs[i];
        if (attribute.id != CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) return CUDA_ERROR_INVALID_VALUE;
        cluster = {attribute.value.clusterDim.x, attribute.value.clusterDim.y, attribute.value.clusterDim.z};
    }
    Shape grid = {config->gridDimX, config->gridDimY, config->gridDimZ};
    CUresult result = launchable(function, grid, cluster, config->sharedMemBytes);
    if (result != CUDA_SUCCESS) return result;
    auto work = launch(function, grid, {config->blockDimX, config->blockDimY, config->blockDimZ},
                       config->sharedMemBytes, id(config->hStream), params);
    return submit(config->hStream, [=] { work(cluster); });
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

CUresult CUDAAPI cuGraphCreate(CUgraph* graph, unsigned int) {
    Guard guard(lock);
    *graph = reinterpret_cast<CUgraph>(new Graph);
    note("create-graph ", id(*graph));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphConditionalHandleCreate(CUgraphConditionalHandle* handle, CUgraph graph, CUcontext context,
                                                unsigned int, unsigned int flags) {
    Guard guard(lock);
    if (context != current || flags != 0) return CUDA_ERROR_INVALID_VALUE;
    auto* condition = new uint32_t(kUnset);
    of(graph)->conditions.push_back(condition);
    *handle = reinterpret_cast<CUgraphConditionalHandle>(condition);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphAddNode(CUgraphNode* out, CUgraph graph, const CUgraphNode* waits, const CUgraphEdgeData* edges,
                                size_t count, CUgraphNodeParams* params) {
    Guard guard(lock);
    if (edges || params->reserved0[0] || params->reserved0[1] || params->reserved0[2] || params->reserved2)
        return CUDA_ERROR_INVALID_VALUE;
    auto* node = new Node;
    for (size_t i = 0; i < count; ++i) {
        auto* first = reinterpret_cast<Node*>(waits[i]);
        const auto& nodes = of(graph)->nodes;
        bool twice = std::find(node->waits.begin(), node->waits.end(), first) != node->waits.end();
        // CUDA takes no wait twice, and only on nodes of the same graph.
        if (twice || std::find(nodes.begin(), nodes.end(), first) == nodes.end()) return CUDA_ERROR_INVALID_VALUE;
        node->waits.push_back(first);
    }
    switch (params->type) {
        case CU_GRAPH_NODE_TYPE_KERNEL: {
            if (refusing_launches) return CUDA_ERROR_LAUNCH_FAILED;
            const auto& kernel = params->kernel;
            node->function = kernel.func;
            node->grid = {kernel.gridDimX, kernel.gridDimY, kernel.gridDimZ};
            node->smem = kernel.sharedMemBytes;
            auto work = launch(kernel.func, node->grid, {kernel.blockDimX, kernel.blockDimY, kernel.blockDimZ},
                               node->smem, 0, kernel.kernelParams);
            node->run = [=] { work(node->cluster); };
            break;
        }
        case CU_GRAPH_NODE_TYPE_MEMSET: {
            CUDA_MEMSET_NODE_PARAMS_v2 set = params->memset;
            if (set.elementSize != 1 || set.height != 1 || set.ctx != current) return CUDA_ERROR_INVALID_VALUE;
            name("memset", set.dst);
            node->run = [=] {
                touch("memset", set.dst);
                std::memset(reinterpret_cast<void*>(set.dst), int(set.value), set.width);
                note("memset ", set.dst, " ", set.value, " ", set.width, " 0");
            };
            break;
        }
        case CU_GRAPH_NODE_TYPE_MEMCPY: {
            CUDA_MEMCPY3D copy = params->memcpy.copyParams;
            bool device = copy.srcMemoryType == CU_MEMORYTYPE_DEVICE && copy.dstMemoryType == CU_MEMORYTYPE_DEVICE;
            if (!device || copy.Height != 1 || copy.Depth != 1 || params->memcpy.copyCtx != current)
                return CUDA_ERROR_INVALID_VALUE;
            name("copy", copy.srcDevice);
            name("copy", copy.dstDevice);
            node->run = [=] {
                touch("copy", copy.srcDevice);
                touch("copy", copy.dstDevice);
                std::memcpy(reinterpret_cast<void*>(copy.dstDevice), reinterpret_cast<void*>(copy.srcDevice),
                            copy.WidthInBytes);
                note("copy ", copy.srcDevice, " ", copy.dstDevice, " ", copy.WidthInBytes);
            };
            break;
        }
        case CU_GRAPH_NODE_TYPE_CONDITIONAL: {
            auto& loop = params->conditional;
            const auto& conditions = of(graph)->conditions;
            auto* condition = reinterpret_cast<uint32_t*>(loop.handle);
            bool ours = std::find(conditions.begin(), conditions.end(), condition) != conditions.end();
            if (!ours || loop.type != CU_GRAPH_COND_TYPE_WHILE || loop.size != 1 || loop.ctx != current)
                return CUDA_ERROR_INVALID_VALUE;
            node->condition = condition;
            cuGraphCreate(&node->turn, 0);
            loop.phGraph_out = &node->turn;
            node->run = [=] {
                if (*node->condition == kUnset) return note("unset-condition");
                while (*node->condition) {
                    note("turn");
                    run(of(node->turn));
                }
            };
            break;
        }
        default: return CUDA_ERROR_NOT_SUPPORTED;
    }
    of(graph)->nodes.push_back(node);
    *out = reinterpret_cast<CUgraphNode>(node);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphKernelNodeSetAttribute(CUgraphNode node, CUkernelNodeAttrID attribute,
                                               const CUkernelNodeAttrValue* value) {
    if (attribute != CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) return CUDA_ERROR_INVALID_VALUE;
    reinterpret_cast<Node*>(node)->cluster = {value->clusterDim.x, value->clusterDim.y, value->clusterDim.z};
    return CUDA_SUCCESS;
}
// The executable graph is the graph itself, which outlives it here.
CUresult CUDAAPI cuGraphInstantiate(CUgraphExec* exec, CUgraph graph, unsigned long long) {
    Guard guard(lock);
    *exec = reinterpret_cast<CUgraphExec>(graph);
    return complete(of(graph));
}
CUresult CUDAAPI cuGraphLaunch(CUgraphExec exec, CUstream stream) {
    Guard guard(lock);
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    auto* graph = reinterpret_cast<Graph*>(exec);
    return submit(stream, [=] {
        start(graph);
        run(graph);
    });
}
CUresult CUDAAPI cuGraphExecDestroy(CUgraphExec exec) {
    Guard guard(lock);
    note("destroy-exec ", id(exec));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphDestroy(CUgraph graph) {
    Guard guard(lock);
    note("destroy-graph ", id(graph));
    return CUDA_SUCCESS;
}

}  // extern "C"
