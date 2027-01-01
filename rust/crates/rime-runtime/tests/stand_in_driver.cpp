// A libcuda for tests on machines without a GPU. Compiled against the real cuda.h, so a signature or
// struct that differs from CUDA's does not build.
//
// Memory is host memory. Work runs, in order, as soon as it can when it is put on a stream, and is written
// to a journal the tests read. A held stream leaves its work undone until the stream is finished or waited
// for. A kernel launch computes nothing: it is journalled with the exact bytes of its parameters. Only the
// kernels that steer loops do their work.
//
// A graph runs its nodes as late in the program as their waits allow: of those that can run, always the
// last one added. Only a collective ever waits for something else: the other ranks. Whatever puts work on a
// stream, or waits for one, runs what it can of all streams.
#include <cuda.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

// A piece of work. It returns whether it is done, and is called again where it is not.
using Op = std::function<bool()>;

struct Graph;
struct Node;
struct Stream {
    uint64_t submitted = 0, completed = 0;
    bool held = false;
    bool timed_out = false;
    std::deque<Op> waiting;
    // The graph its work is captured in, and the nodes the next would wait for.
    Graph* capture = nullptr;
    std::vector<Node*> last;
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
struct Node {
    CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
    std::vector<Node*> waits;
    std::vector<CUgraphEdgeData> wait_edges;
    std::function<void()> run = [] {};
    // A kernel's.
    CUfunction function = nullptr;
    Shape grid = {1, 1, 1}, cluster = {1, 1, 1};
    unsigned smem = 0;
    // A conditional node's: the word that steers it, its type, and its body graphs.
    uint32_t* condition = nullptr;
    CUgraphConditionalNodeType cond_type = CU_GRAPH_COND_TYPE_WHILE;
    std::vector<CUgraph> cond_graphs;
    Graph* child = nullptr;
    // A collective's: comes to the other ranks, and returns what says whether they are done.
    std::function<Op()> meet;
    // Its number in the journal, where graphs' edges are journalled (`stand_in_journal_edges`).
    uint64_t number = 0;
};
struct Comm;
struct Graph {
    std::vector<Node*> nodes;
    std::vector<uint32_t*> conditions;
    std::vector<Comm*> comms;  // One for each of its collectives.
    bool moved = false;        // Whether it is part of another.
};
struct Pool {
    uint64_t used = 0;
    uint64_t used_high = 0;
};
struct Block {
    size_t bytes;
    bool live;
    CUcontext context;
    Pool* pool = nullptr;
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

constexpr int kDevices = 8;

std::recursive_mutex lock;
std::vector<Stream*> streams;
uint64_t moves = 0;  // Counts all that was done, to see whether anything was.
std::string journal;
std::map<CUdeviceptr, Block> memory;  // Freed blocks stay, so a late access is seen.
int capability[2] = {10, 3};
bool refusing_launches = false, refusing_events = false;
// Whether each node added to a graph is journalled, numbered, with the nodes it waits for.
bool journalling_edges = false;
uint64_t nodes_journalled = 0;
std::atomic<int> refusing_allocs{0};  // bitmask: 1=pool/vmm cuMemCreate, 2=pinned host, 4=cuMemSetAccess, 8=cuMemMap
thread_local bool refusing_graphs = false;
thread_local bool refusing_node_updates = false;
thread_local bool refusing_child_updates = false;
thread_local bool refusing_child_updates_invalid = false;
int primary_contexts[kDevices], host_context;
thread_local CUcontext current = nullptr;

using Guard = std::lock_guard<std::recursive_mutex>;

template <class... T>
void note(const T&... parts) {
    std::ostringstream line;
    (line << ... << parts);
    journal += line.str() + "\n";
}

Stream* of(CUstream handle) {
    if (handle && handle != CU_STREAM_LEGACY && handle != CU_STREAM_PER_THREAD)
        return reinterpret_cast<Stream*>(handle);
    // CUDA's special handles are not Stream pointers. The legacy queue
    // belongs to the context, the per-thread queue to this context/thread.
    Guard guard(lock);
    static std::map<std::pair<CUcontext, std::thread::id>, Stream> defaults;
    auto thread = handle == CU_STREAM_PER_THREAD ? std::this_thread::get_id() : std::thread::id{};
    auto [found, fresh] = defaults.try_emplace(std::make_pair(current, thread));
    if (fresh) streams.push_back(&found->second);
    return &found->second;
}
uint64_t id(const void* handle) { return reinterpret_cast<uint64_t>(handle); }

bool step(Stream* stream) {
    if (!stream->waiting.front()()) return false;
    stream->waiting.pop_front();
    ++stream->completed;
    ++moves;
    return true;
}

// Runs all that can run of what is on streams that are not held.
void run_streams() {
    for (uint64_t before = moves + 1; before != moves;) {
        before = moves;
        for (size_t i = 0; i < streams.size(); ++i)
            while (!streams[i]->held && !streams[i]->waiting.empty() && step(streams[i])) {}
    }
}

template <class F>
CUresult submit(CUstream handle, F work) {
    Stream* stream = of(handle);
    ++stream->submitted;
    stream->waiting.push_back([work]() mutable {
        if constexpr (std::is_void_v<decltype(work())>) return work(), true;
        else return work();
    });
    run_streams();
    return CUDA_SUCCESS;
}

// Records `work` as a captured graph node while `handle` is under stream capture, or submits it directly.
template <class F>
CUresult record_or_submit(CUstream handle, CUgraphNodeType type, F work) {
    Stream* stream = of(handle);
    if (stream->capture) {
        auto* node = new Node;
        node->type = type;
        node->waits = stream->last;
        node->wait_edges.assign(stream->last.size(), CUgraphEdgeData{});
        node->run = [work]() mutable { work(); };
        stream->capture->nodes.push_back(node);
        stream->last = {node};
        return CUDA_SUCCESS;
    }
    return submit(handle, std::move(work));
}

// Waits for what is on a stream up to `position`, held or not. Other threads may have to do their part.
CUresult wait(Stream* stream, uint64_t position) {
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;; std::this_thread::sleep_for(std::chrono::microseconds(200))) {
        Guard guard(lock);
        stream->held = false;
        if (stream->timed_out) return CUDA_ERROR_LAUNCH_TIMEOUT;
        run_streams();
        if (stream->completed >= position) return CUDA_SUCCESS;
        if (std::chrono::steady_clock::now() > end) {
            note("stuck ", id(stream));
            stream->timed_out = true;
            return CUDA_ERROR_LAUNCH_TIMEOUT;
        }
    }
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
    if (block.pool) {
        block.pool->used -= block.bytes;
        block.pool = nullptr;
    }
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
        } else if (symbol == "rime_dyn_count") {
            uint32_t count = ++*parameter<uint32_t*>(params[1]);
            uint32_t limit = *parameter<uint32_t*>(params[2]);
            auto* early = parameter<uint32_t*>(params[3]);
            auto* stop = parameter<uint32_t*>(params[4]);
            bool halted = (early && *early != 0) || (stop && __atomic_load_n(stop, __ATOMIC_ACQUIRE) != 0);
            *parameter<uint32_t*>(params[0]) = (!halted && count < limit) ? 1u : 0u;
        } else if (symbol == "rime_test") {
            auto* stop = parameter<uint32_t*>(params[2]);
            *parameter<uint32_t*>(params[0]) =
                stop && __atomic_load_n(stop, __ATOMIC_ACQUIRE) ? 0 : *parameter<uint32_t*>(params[1]);
        } else if (symbol == "rime_peer_reduce" && params.size() >= 8) {
            const auto* skip = parameter<const uint32_t*>(params[2]);
            if (skip && __atomic_load_n(skip, __ATOMIC_ACQUIRE) != 0) return;
            uint64_t dst_addr = parameter<uint64_t>(params[0]);
            const auto* table = parameter<const uint64_t*>(params[1]);
            uint32_t ranks = parameter<uint32_t>(params[3]);
            uint32_t start_peer = parameter<uint32_t>(params[4]);
            uint64_t slice_offset = parameter<uint64_t>(params[5]);
            uint64_t count = parameter<uint64_t>(params[6]);
            uint32_t op_dtype = parameter<uint32_t>(params[7]);
            uint32_t dtype = op_dtype & 7u;
            uint32_t op = (op_dtype >> 3) & 3u;
            auto peer_ptr = [&](uint32_t r) -> const uint8_t* {
                uint64_t base = table[(start_peer + r) % ranks];
                return reinterpret_cast<const uint8_t*>(base + slice_offset);
            };
            if (dst_addr && table && ranks > 0 && count > 0) {
                if (dtype == 0) {
                    auto* dst = reinterpret_cast<float*>(dst_addr);
                    for (uint64_t i = 0; i < count; ++i) {
                        float acc = reinterpret_cast<const float*>(peer_ptr(0))[i];
                        for (uint32_t r = 1; r < ranks; ++r) {
                            float v = reinterpret_cast<const float*>(peer_ptr(r))[i];
                            acc = op == 0 ? acc + v : (op == 1 ? (v > acc ? v : acc) : (v < acc ? v : acc));
                        }
                        dst[i] = acc;
                    }
                } else if (dtype == 3) {
                    auto* dst = reinterpret_cast<int32_t*>(dst_addr);
                    for (uint64_t i = 0; i < count; ++i) {
                        int32_t acc = reinterpret_cast<const int32_t*>(peer_ptr(0))[i];
                        for (uint32_t r = 1; r < ranks; ++r) {
                            int32_t v = reinterpret_cast<const int32_t*>(peer_ptr(r))[i];
                            acc = op == 0 ? static_cast<int32_t>(static_cast<uint32_t>(acc) + static_cast<uint32_t>(v))
                                          : (op == 1 ? (v > acc ? v : acc) : (v < acc ? v : acc));
                        }
                        dst[i] = acc;
                    }
                } else if (dtype == 4) {
                    auto* dst = reinterpret_cast<uint32_t*>(dst_addr);
                    for (uint64_t i = 0; i < count; ++i) {
                        uint32_t acc = reinterpret_cast<const uint32_t*>(peer_ptr(0))[i];
                        for (uint32_t r = 1; r < ranks; ++r) {
                            uint32_t v = reinterpret_cast<const uint32_t*>(peer_ptr(r))[i];
                            acc = op == 0 ? acc + v : (op == 1 ? (v > acc ? v : acc) : (v < acc ? v : acc));
                        }
                        dst[i] = acc;
                    }
                }
            }
        }
    };
}

Graph* of(CUgraph handle) { return reinterpret_cast<Graph*>(handle); }

// One run of a graph, or of a loop's turn.
struct Run {
    Graph* graph;
    // What the nodes do that can be changed, as it was when the graph was launched.
    std::map<Node*, std::function<void()>> work;
    std::set<Node*> done;
    std::map<Node*, std::shared_ptr<Run>> turns;
    std::map<Node*, Op> met;
};

std::map<Node*, std::function<void()>> works(Graph* graph) {
    std::map<Node*, std::function<void()>> found;
    for (Node* node : graph->nodes) found[node] = node->run;
    return found;
}

void start(Graph* graph) {
    for (uint32_t* condition : graph->conditions) *condition = kUnset;
    for (Node* node : graph->nodes)
        for (CUgraph sub : node->cond_graphs) start(of(sub));
}

// Does what it can of a graph, and returns whether that was all.
bool advance(Run& run);

bool attempt(Run& run, Node* node) {
    if (!node->cond_graphs.empty()) {
        if (node->cond_type == CU_GRAPH_COND_TYPE_WHILE) {
            for (auto& turn = run.turns[node];; turn = nullptr) {
                if (!turn) {
                    if (*node->condition == kUnset) return note("unset-condition"), true;
                    if (!*node->condition) return true;
                    note("turn");
                    turn = std::make_shared<Run>(Run{of(node->cond_graphs[0]), {}, {}, {}, {}});
                }
                if (!advance(*turn)) return false;
            }
        } else if (node->cond_type == CU_GRAPH_COND_TYPE_IF) {
            auto& active = run.turns[node];
            if (!active) {
                if (*node->condition == kUnset) return note("unset-condition"), true;
                if (*node->condition) {
                    note("if-then");
                    active = std::make_shared<Run>(Run{of(node->cond_graphs[0]), {}, {}, {}, {}});
                } else if (node->cond_graphs.size() == 2) {
                    note("if-else");
                    active = std::make_shared<Run>(Run{of(node->cond_graphs[1]), {}, {}, {}, {}});
                } else {
                    return true;
                }
            }
            return advance(*active);
        } else {
            // CU_GRAPH_COND_TYPE_SWITCH (enum value 2, CUDA 12.8+).
            auto& active = run.turns[node];
            if (!active) {
                if (*node->condition == kUnset) return note("unset-condition"), true;
                uint32_t sel = *node->condition;
                if (sel >= node->cond_graphs.size()) return true;
                note("switch ", sel);
                active = std::make_shared<Run>(Run{of(node->cond_graphs[sel]), {}, {}, {}, {}});
            }
            return advance(*active);
        }
    }
    if (node->child) {
        auto& run_of_child = run.turns[node];
        if (!run_of_child) run_of_child = std::make_shared<Run>(Run{node->child, {}, {}, {}, {}});
        return advance(*run_of_child);
    }
    if (node->meet) {
        auto [met, first] = run.met.try_emplace(node);
        if (first) met->second = node->meet(), ++moves;
        return met->second();
    }
    auto launched = run.work.find(node);
    launched == run.work.end() ? node->run() : launched->second();
    return true;
}

bool advance(Run& run) {
    const auto& nodes = run.graph->nodes;
    auto is_done = [&](Node* node) { return run.done.count(node) > 0; };
    auto next = [&](Node* node) {
        bool ready = !is_done(node) && std::all_of(node->waits.begin(), node->waits.end(), is_done);
        return ready && attempt(run, node);
    };
    for (;;) {
        auto found = std::find_if(nodes.rbegin(), nodes.rend(), next);
        if (found == nodes.rend()) return run.done.size() == nodes.size();
        run.done.insert(*found);
        ++moves;
    }
}

CUresult complete(Graph* graph);

// Of a loop's graph CUDA takes only these.
CUresult complete_turn(Graph* graph) {
    for (Node* node : graph->nodes)
        if (node->type == CU_GRAPH_NODE_TYPE_HOST || node->type == CU_GRAPH_NODE_TYPE_EVENT_RECORD ||
            node->type == CU_GRAPH_NODE_TYPE_WAIT_EVENT ||
            (node->child && complete_turn(node->child) != CUDA_SUCCESS))
            return CUDA_ERROR_INVALID_VALUE;
    return complete(graph);
}

CUresult complete(Graph* graph) {
    for (Node* node : graph->nodes) {
        if (!node->cond_graphs.empty()) {
            for (CUgraph sub : node->cond_graphs) {
                CUresult result = complete_turn(of(sub));
                if (result != CUDA_SUCCESS) return result;
            }
        } else if (node->function) {
            CUresult result = launchable(node->function, node->grid, node->cluster, node->smem);
            if (result != CUDA_SUCCESS) return result;
        }
    }
    return CUDA_SUCCESS;
}

// Makes `node` one of these: a kernel, a fill or a copy.
CUresult become(Node* node, CUgraphNodeParams* params) {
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
            bool valid_size = set.elementSize == 1 || set.elementSize == 2 || set.elementSize == 4;
            if (!valid_size || (set.dst % set.elementSize) != 0 || set.height != 1 || set.ctx != current)
                return CUDA_ERROR_INVALID_VALUE;
            size_t total_bytes = set.width * set.elementSize;
            name("memset", set.dst);
            node->run = [=] {
                touch("memset", set.dst);
                if (set.elementSize == 1) {
                    std::memset(reinterpret_cast<void*>(set.dst), int(set.value & 0xFFu), set.width);
                } else if (set.elementSize == 2) {
                    std::fill_n(reinterpret_cast<uint16_t*>(set.dst), set.width, static_cast<uint16_t>(set.value & 0xFFFFu));
                } else {
                    std::fill_n(reinterpret_cast<uint32_t*>(set.dst), set.width, static_cast<uint32_t>(set.value));
                }
                note("memset ", set.dst, " ", set.value, " ", total_bytes, " 0");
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
        default: return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_SUCCESS;
}

// Tells the communicators of a graph, and of its loops, that it is gone.
void forget(Graph* graph);
bool graph_blocks_launch(const Graph* graph);
Graph* copied(const Graph* graph);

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
// Journals each node added to a graph from now on as `node N NAME` (a kernel's function, or its type), then
// `edge M N` for each node M it waits for.
void stand_in_journal_edges(int journal_them) {
    Guard guard(lock);
    journalling_edges = journal_them;
}
void stand_in_refuse_allocs(int mask) {
    refusing_allocs.store(mask, std::memory_order_release);
}
// On the calling thread alone.
void stand_in_refuse_graphs(int refuse) { refusing_graphs = refuse; }
void stand_in_refuse_node_updates(int refuse) { refusing_node_updates = refuse; }
void stand_in_refuse_child_updates(int refuse) { refusing_child_updates = refuse; }
void stand_in_refuse_child_updates_invalid(int refuse) { refusing_child_updates_invalid = refuse; }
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
    run_streams();
}
// A context and a stream some other runtime made.
CUcontext stand_in_host_context() { return reinterpret_cast<CUcontext>(&host_context); }
CUstream stand_in_host_stream() {
    Guard guard(lock);
    return reinterpret_cast<CUstream>(streams.emplace_back(new Stream));
}

CUresult CUDAAPI cuInit(unsigned int) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuDriverGetVersion(int* version) {
    *version = CUDA_VERSION;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDeviceGetCount(int* count) {
    *count = kDevices;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDeviceGet(CUdevice* device, int ordinal) {
    *device = ordinal;
    return ordinal < kDevices ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}
CUresult CUDAAPI cuDeviceCanAccessPeer(int* can, CUdevice from, CUdevice to) {
    // Devices in adjacent pairs have a peer link. Other pairs use staging.
    *can = (from / 2 == to / 2) && from != to;
    return CUDA_SUCCESS;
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
        // As a B200 has them.
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *value = 148; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: *value = 232448; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: *value = 132644864; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED: *value = 1; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED: *value = 1; return CUDA_SUCCESS;
        default: return CUDA_ERROR_INVALID_VALUE;
    }
}

CUresult CUDAAPI cuDeviceTotalMem(size_t* bytes, CUdevice) {
    // As a B200 has it.
    *bytes = size_t{180} << 30;
    return CUDA_SUCCESS;
}
// Virtual memory as the host's own: a reservation is addresses no page backs, and a mapping backs some with zeros.
CUresult CUDAAPI cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp*,
                                               CUmemAllocationGranularity_flags) {
    *granularity = size_t{2} << 20;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemAddressReserve(CUdeviceptr* base, size_t bytes, size_t, CUdeviceptr, unsigned long long) {
    void* at = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (at == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
    *base = reinterpret_cast<CUdeviceptr>(at);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemAddressFree(CUdeviceptr base, size_t bytes) {
    return munmap(reinterpret_cast<void*>(base), bytes) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
CUresult CUDAAPI cuMemCreate(CUmemGenericAllocationHandle* handle, size_t bytes, const CUmemAllocationProp* prop,
                             unsigned long long) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    if (refusing_allocs.load(std::memory_order_acquire) & 1) return CUDA_ERROR_OUT_OF_MEMORY;
    // Device capability doesn't grant this process access to IMEX.
    if (prop->requestedHandleTypes & CU_MEM_HANDLE_TYPE_FABRIC) return CUDA_ERROR_NOT_PERMITTED;
    if (prop->requestedHandleTypes && !prop->allocFlags.gpuDirectRDMACapable) return CUDA_ERROR_INVALID_VALUE;
    *handle = reinterpret_cast<uintptr_t>(new size_t(bytes));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle handle) {
    delete reinterpret_cast<size_t*>(handle);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemMap(CUdeviceptr at, size_t bytes, size_t, CUmemGenericAllocationHandle, unsigned long long) {
    if (refusing_allocs.load(std::memory_order_acquire) & 8) return CUDA_ERROR_OUT_OF_MEMORY;
    void* mapped = mmap(reinterpret_cast<void*>(at), bytes, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS,
                        -1, 0);
    return mapped == MAP_FAILED ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemUnmap(CUdeviceptr at, size_t bytes) {
    void* reserved = mmap(reinterpret_cast<void*>(at), bytes, PROT_NONE,
                          MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return reserved == MAP_FAILED ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) {
    if (refusing_allocs.load(std::memory_order_acquire) & 4) return CUDA_ERROR_OUT_OF_MEMORY;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemGetInfo(size_t* available, size_t* total) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    // All of it, which a device opened has free.
    *available = *total = size_t{180} << 30;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxGetDevice(CUdevice* device) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    // Another runtime's context is on the first.
    *device = 0;
    for (int nth = 0; nth < kDevices; ++nth)
        if (current == reinterpret_cast<CUcontext>(&primary_contexts[nth])) *device = nth;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuDevicePrimaryCtxRetain(CUcontext* context, CUdevice device) {
    *context = reinterpret_cast<CUcontext>(&primary_contexts[device]);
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
    Guard guard(lock);
    *stream = reinterpret_cast<CUstream>(streams.emplace_back(new Stream));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamDestroy(CUstream stream) {
    Guard guard(lock);
    note("destroy-stream ", id(stream));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamSynchronize(CUstream stream) { return wait(of(stream), of(stream)->submitted); }
CUresult CUDAAPI cuStreamQuery(CUstream stream) {
    Guard guard(lock);
    run_streams();
    return of(stream)->completed == of(stream)->submitted ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}
CUresult CUDAAPI cuStreamGetPriority(CUstream, int* priority) {
    *priority = 0;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamWaitEvent(CUstream stream, CUevent event, unsigned int) {
    Guard guard(lock);
    const Event ready = *reinterpret_cast<Event*>(event);
    return submit(stream, [=] { return !ready.stream || ready.stream->completed >= ready.position; });
}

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
CUresult CUDAAPI cuEventRecordWithFlags(CUevent event, CUstream stream, unsigned int flags) {
    Guard guard(lock);
    Stream* target = of(stream);
    if (flags & CU_EVENT_RECORD_EXTERNAL) {
        if (!target->capture) return CUDA_ERROR_INVALID_VALUE;
        return record_or_submit(stream, CU_GRAPH_NODE_TYPE_EVENT_RECORD, [] {});
    }
    *reinterpret_cast<Event*>(event) = {target, target->submitted};
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventQuery(CUevent handle) {
    Guard guard(lock);
    run_streams();
    auto* event = reinterpret_cast<Event*>(handle);
    bool done = !event->stream || event->stream->completed >= event->position;
    return done ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}
CUresult CUDAAPI cuEventSynchronize(CUevent handle) {
    auto* event = reinterpret_cast<Event*>(handle);
    return event->stream ? wait(event->stream, event->position) : CUDA_SUCCESS;
}
CUresult CUDAAPI cuEventDestroy(CUevent event) {
    Guard guard(lock);
    delete reinterpret_cast<Event*>(event);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemPoolCreate(CUmemoryPool* pool, const CUmemPoolProps*) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    *pool = reinterpret_cast<CUmemoryPool>(new Pool{});
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPoolDestroy(CUmemoryPool pool) {
    Guard guard(lock);
    Pool* doomed = reinterpret_cast<Pool*>(pool);
    for (auto& [_, block] : memory) {
        if (block.pool == doomed) block.pool = nullptr;
    }
    delete doomed;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPoolGetAttribute(CUmemoryPool handle, CUmemPool_attribute attr, void* value) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    Guard guard(lock);
    Pool* pool = reinterpret_cast<Pool*>(handle);
    uint64_t out = 0;
    switch (attr) {
        case CU_MEMPOOL_ATTR_USED_MEM_CURRENT:
        case CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT:
            out = pool->used;
            break;
        case CU_MEMPOOL_ATTR_USED_MEM_HIGH:
        case CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH:
            out = pool->used_high;
            break;
        default:
            out = 0;
            break;
    }
    *reinterpret_cast<uint64_t*>(value) = out;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPoolSetAttribute(CUmemoryPool handle, CUmemPool_attribute attr, void* value) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    Guard guard(lock);
    Pool* pool = reinterpret_cast<Pool*>(handle);
    if (pool && value &&
        (attr == CU_MEMPOOL_ATTR_USED_MEM_HIGH || attr == CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH) &&
        *reinterpret_cast<uint64_t*>(value) == 0) {
        pool->used_high = pool->used;
    }
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemPoolSetAccess(CUmemoryPool, const CUmemAccessDesc*, size_t) { return CUDA_SUCCESS; }
// What a pool keeps of what was let go of goes back to the host's allocator at once here.
CUresult CUDAAPI cuMemPoolTrimTo(CUmemoryPool, size_t) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuMemAllocFromPoolAsync(CUdeviceptr* out, size_t bytes, CUmemoryPool handle, CUstream stream) {
    Guard guard(lock);
    if (refusing_allocs.load(std::memory_order_acquire) & 1) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult allocated = allocate(out, bytes);
    if (allocated != CUDA_SUCCESS) return allocated;
    Pool* pool = reinterpret_cast<Pool*>(handle);
    memory[*out].pool = pool;
    pool->used += bytes;
    if (pool->used > pool->used_high) pool->used_high = pool->used;
    return submit(stream, [] {});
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
    return record_or_submit(stream, CU_GRAPH_NODE_TYPE_MEMSET, [=] {
        touch("memset", address);
        std::memset(reinterpret_cast<void*>(address), value, bytes);
        note("memset ", address, " ", int(value), " ", bytes, " ", id(stream));
    });
}
CUresult CUDAAPI cuMemcpyHtoDAsync(CUdeviceptr to, const void* from, size_t bytes, CUstream stream) {
    Guard guard(lock);
    name("upload", to);
    return record_or_submit(stream, CU_GRAPH_NODE_TYPE_MEMCPY, [=] {
        touch("upload", to);
        std::memcpy(reinterpret_cast<void*>(to), from, bytes);
        note("upload ", to, " ", bytes, " ", id(stream));
    });
}
CUresult CUDAAPI cuMemcpyDtoHAsync(void* to, CUdeviceptr from, size_t bytes, CUstream stream) {
    Guard guard(lock);
    name("download", from);
    return record_or_submit(stream, CU_GRAPH_NODE_TYPE_MEMCPY, [=] {
        touch("download", from);
        std::memcpy(to, reinterpret_cast<const void*>(from), bytes);
        note("download ", from, " ", bytes, " ", id(stream));
    });
}
CUresult CUDAAPI cuMemcpyPeerAsync(CUdeviceptr to, CUcontext target, CUdeviceptr from, CUcontext source,
                                   size_t bytes, CUstream stream) {
    Guard guard(lock);
    const Block* input = find(from);
    const Block* output = find(to);
    if (!input || !output) return CUDA_ERROR_INVALID_VALUE;
    if (current != source || input->context != source || output->context != target)
        return CUDA_ERROR_INVALID_CONTEXT;
    return submit(stream, [=] {
        touch("peer", from);
        touch("peer", to);
        std::memcpy(reinterpret_cast<void*>(to), reinterpret_cast<const void*>(from), bytes);
    });
}
CUresult CUDAAPI cuMemcpyDtoDAsync(CUdeviceptr to, CUdeviceptr from, size_t bytes, CUstream stream) {
    Guard guard(lock);
    name("copy", from);
    name("copy", to);
    return record_or_submit(stream, CU_GRAPH_NODE_TYPE_MEMCPY, [=] {
        touch("copy", from);
        touch("copy", to);
        std::memcpy(reinterpret_cast<void*>(to), reinterpret_cast<const void*>(from), bytes);
    });
}
// The host's pinned memory is the host's here, at the same address for the device.
CUresult CUDAAPI cuMemHostAlloc(void** host, size_t bytes, unsigned int) {
    if (!current) return CUDA_ERROR_INVALID_CONTEXT;
    Guard guard(lock);
    if (refusing_allocs.load(std::memory_order_acquire) & 2) return CUDA_ERROR_OUT_OF_MEMORY;
    note("pin ", bytes);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes == 0 ? 64 : bytes) != 0) {
        *host = nullptr;
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    *host = ptr;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemHostGetDevicePointer(CUdeviceptr* address, void* host, unsigned int) {
    *address = reinterpret_cast<CUdeviceptr>(host);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuMemFreeHost(void* host) {
    std::free(host);
    return CUDA_SUCCESS;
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
    Stream* target = of(stream);
    if (target->capture) {
        auto* node = new Node;
        node->type = CU_GRAPH_NODE_TYPE_KERNEL;
        node->function = function;
        node->grid = {gx, gy, gz};
        node->smem = smem;
        node->waits = target->last;
        node->wait_edges.assign(target->last.size(), CUgraphEdgeData{});
        node->run = [=] { work({1, 1, 1}); };
        target->capture->nodes.push_back(node);
        target->last = {node};
        return CUDA_SUCCESS;
    }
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
    Stream* target = of(config->hStream);
    if (target->capture) {
        auto* node = new Node;
        node->type = CU_GRAPH_NODE_TYPE_KERNEL;
        node->function = function;
        node->grid = grid;
        node->cluster = cluster;
        node->smem = config->sharedMemBytes;
        node->waits = target->last;
        node->wait_edges.assign(target->last.size(), CUgraphEdgeData{});
        node->run = [=] { work(cluster); };
        target->capture->nodes.push_back(node);
        target->last = {node};
        return CUDA_SUCCESS;
    }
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
    if (refusing_graphs) return CUDA_ERROR_OUT_OF_MEMORY;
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
    if (params->reserved0[0] || params->reserved0[1] || params->reserved0[2] || params->reserved2)
        return CUDA_ERROR_INVALID_VALUE;
    auto* node = new Node;
    node->type = params->type;
    std::vector<Node*> pdl_sources;
    for (size_t i = 0; i < count; ++i) {
        auto* first = reinterpret_cast<Node*>(waits[i]);
        const auto& nodes = of(graph)->nodes;
        bool twice = std::find(node->waits.begin(), node->waits.end(), first) != node->waits.end();
        // CUDA takes no wait twice, and only on nodes of the same graph.
        if (twice || std::find(nodes.begin(), nodes.end(), first) == nodes.end()) {
            delete node;
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (edges) {
            const CUgraphEdgeData& edge = edges[i];
            if (edge.to_port != 0 || edge.reserved[0] || edge.reserved[1] || edge.reserved[2] || edge.reserved[3] ||
                edge.reserved[4]) {
                delete node;
                return CUDA_ERROR_INVALID_VALUE;
            }
            if (edge.type == CU_GRAPH_DEPENDENCY_TYPE_DEFAULT) {
                if (edge.from_port != 0) {
                    delete node;
                    return CUDA_ERROR_INVALID_VALUE;
                }
            } else if (edge.type == CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC) {
                bool valid_port = edge.from_port == CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC ||
                                  edge.from_port == CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER;
                if (!valid_port || capability[0] < 9 || first->type != CU_GRAPH_NODE_TYPE_KERNEL ||
                    params->type != CU_GRAPH_NODE_TYPE_KERNEL) {
                    delete node;
                    return CUDA_ERROR_INVALID_VALUE;
                }
                pdl_sources.push_back(first);
            } else {
                delete node;
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        node->waits.push_back(first);
        node->wait_edges.push_back(edges ? edges[i] : CUgraphEdgeData{});
    }
    switch (params->type) {
        case CU_GRAPH_NODE_TYPE_KERNEL:
        case CU_GRAPH_NODE_TYPE_MEMSET:
        case CU_GRAPH_NODE_TYPE_MEMCPY: {
            CUresult result = become(node, params);
            if (result != CUDA_SUCCESS) {
                delete node;
                return result;
            }
            if (params->type == CU_GRAPH_NODE_TYPE_KERNEL) {
                auto* dst_fn = reinterpret_cast<Function*>(node->function);
                for (Node* src : pdl_sources) {
                    auto* src_fn = reinterpret_cast<Function*>(src->function);
                    note("pdl-edge ", src_fn->name, " -> ", dst_fn->name);
                }
            }
            break;
        }
        case CU_GRAPH_NODE_TYPE_CONDITIONAL: {
            auto& cond = params->conditional;
            const auto& conditions = of(graph)->conditions;
            auto* condition = reinterpret_cast<uint32_t*>(cond.handle);
            bool ours = std::find(conditions.begin(), conditions.end(), condition) != conditions.end();
            bool valid_kind =
                (cond.type == CU_GRAPH_COND_TYPE_WHILE && cond.size == 1) ||
                (cond.type == CU_GRAPH_COND_TYPE_IF && (cond.size == 1 || cond.size == 2)) ||
                (static_cast<unsigned>(cond.type) == 2 && cond.size >= 1);
            if (!ours || !valid_kind || cond.ctx != current) {
                delete node;
                return CUDA_ERROR_INVALID_VALUE;
            }
            node->condition = condition;
            node->cond_type = cond.type;
            node->cond_graphs.resize(cond.size, nullptr);
            for (unsigned i = 0; i < cond.size; ++i) {
                CUresult r = cuGraphCreate(&node->cond_graphs[i], 0);
                if (r != CUDA_SUCCESS) {
                    delete node;
                    return r;
                }
            }
            cond.phGraph_out = node->cond_graphs.data();
            break;
        }
        case CU_GRAPH_NODE_TYPE_EMPTY: note("empty-node"); break;
        case CU_GRAPH_NODE_TYPE_GRAPH: {
            auto* child = of(params->graph.graph);
            auto ownership = params->graph.ownership;
            // CUDA does not say that it takes an empty one, or one that is part of another.
            if ((ownership != CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE && ownership != CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE) ||
                child->moved || child->nodes.empty())
                return CUDA_ERROR_INVALID_VALUE;
            // A copy is a graph of its own, and the one copied is still the caller's to destroy.
            if (ownership == CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE && !(child = copied(child)))
                return CUDA_ERROR_INVALID_VALUE;
            child->moved = true;
            node->child = child;
            break;
        }
        default: return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (journalling_edges) {
        node->number = ++nodes_journalled;
        if (node->type == CU_GRAPH_NODE_TYPE_KERNEL) {
            note("node ", node->number, " ", reinterpret_cast<Function*>(node->function)->name);
        } else {
            note("node ", node->number, " type-", int(node->type));
        }
        for (Node* first : node->waits) note("edge ", first->number, " ", node->number);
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
// Whether `node` is of `graph`, or of the body of a conditional node in it.
static bool has(const Graph* graph, const Node* node) {
    return std::any_of(graph->nodes.begin(), graph->nodes.end(), [&](const Node* own) {
        return own == node || std::any_of(own->cond_graphs.begin(), own->cond_graphs.end(),
                                          [&](CUgraph sub) { return has(of(sub), node); });
    });
}
CUresult CUDAAPI cuGraphExecNodeSetParams(CUgraphExec exec, CUgraphNode handle, CUgraphNodeParams* params) {
    Guard guard(lock);
    if (refusing_node_updates) return CUDA_ERROR_OUT_OF_MEMORY;
    auto* node = reinterpret_cast<Node*>(handle);
    // What it is, CUDA does not let change, nor which function it launches here.
    if (!has(reinterpret_cast<Graph*>(exec), node) || node->type != params->type) return CUDA_ERROR_INVALID_VALUE;
    if (node->function && node->function != params->kernel.func) return CUDA_ERROR_INVALID_VALUE;
    note("set-node ", id(exec));
    return become(node, params);
}
CUresult CUDAAPI cuGraphExecChildGraphNodeSetParams(CUgraphExec exec, CUgraphNode handle, CUgraph childGraph) {
    Guard guard(lock);
    if (refusing_child_updates) return CUDA_ERROR_OUT_OF_MEMORY;
    if (refusing_child_updates_invalid) return CUDA_ERROR_INVALID_VALUE;
    auto* node = reinterpret_cast<Node*>(handle);
    if (!has(reinterpret_cast<Graph*>(exec), node) || node->type != CU_GRAPH_NODE_TYPE_GRAPH || !node->child ||
        !childGraph)
        return CUDA_ERROR_INVALID_VALUE;
    Graph* dst = node->child;
    Graph* src = of(childGraph);
    if (dst->nodes.size() != src->nodes.size()) return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; i < dst->nodes.size(); ++i) {
        if (dst->nodes[i]->type != src->nodes[i]->type) return CUDA_ERROR_INVALID_VALUE;
        if (dst->nodes[i]->function && dst->nodes[i]->function != src->nodes[i]->function)
            return CUDA_ERROR_INVALID_VALUE;
    }
    for (size_t i = 0; i < dst->nodes.size(); ++i) {
        dst->nodes[i]->run = src->nodes[i]->run;
        dst->nodes[i]->cluster = src->nodes[i]->cluster;
    }
    note("set-child-graph ", id(exec));
    return CUDA_SUCCESS;
}
// The executable graph is the graph itself, which outlives it here.
CUresult CUDAAPI cuGraphInstantiate(CUgraphExec* exec, CUgraph graph, unsigned long long) {
    Guard guard(lock);
    *exec = reinterpret_cast<CUgraphExec>(graph);
    return complete(of(graph));
}
CUresult CUDAAPI cuGraphLaunch(CUgraphExec exec, CUstream stream) {
    uint64_t target = 0;
    bool block = false;
    {
        Guard guard(lock);
        if (!current) return CUDA_ERROR_INVALID_CONTEXT;
        auto* graph = reinterpret_cast<Graph*>(exec);
        CUresult res = submit(stream, [=, run = Run{graph, works(graph), {}, {}, {}}, started = false]() mutable {
            if (!started) start(graph);
            started = true;
            return advance(run);
        });
        if (res != CUDA_SUCCESS) return res;
        target = of(stream)->submitted;
        block = graph_blocks_launch(graph);
    }
    if (block) return wait(of(stream), target);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphGetNodes(CUgraph graph, CUgraphNode* out, size_t* count) {
    Guard guard(lock);
    const auto& nodes = of(graph)->nodes;
    if (out) std::copy_n(reinterpret_cast<const CUgraphNode*>(nodes.data()), std::min(*count, nodes.size()), out);
    *count = nodes.size();
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphNodeGetType(CUgraphNode node, CUgraphNodeType* type) {
    *type = reinterpret_cast<Node*>(node)->type;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphChildGraphNodeGetGraph(CUgraphNode node, CUgraph* graph) {
    *graph = reinterpret_cast<CUgraph>(reinterpret_cast<Node*>(node)->child);
    return *graph ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
CUresult CUDAAPI cuGraphGetEdges(CUgraph graph, CUgraphNode* from, CUgraphNode* to, CUgraphEdgeData* edges,
                                 size_t* count) {
    Guard guard(lock);
    size_t total = 0;
    bool has_non_default = false;
    for (Node* dst : of(graph)->nodes) {
        total += dst->waits.size();
        for (const CUgraphEdgeData& edge : dst->wait_edges) {
            if (edge.type != CU_GRAPH_DEPENDENCY_TYPE_DEFAULT || edge.from_port != 0 || edge.to_port != 0)
                has_non_default = true;
        }
    }
    if (!from && !to) {
        *count = total;
        return CUDA_SUCCESS;
    }
    if (!edges && has_non_default) return CUDA_ERROR_LOSSY_QUERY;
    size_t cap = *count;
    size_t out = 0;
    for (Node* dst : of(graph)->nodes) {
        for (size_t i = 0; i < dst->waits.size(); ++i) {
            if (out >= cap) break;
            if (from) from[out] = reinterpret_cast<CUgraphNode>(dst->waits[i]);
            if (to) to[out] = reinterpret_cast<CUgraphNode>(dst);
            if (edges) edges[out] = i < dst->wait_edges.size() ? dst->wait_edges[i] : CUgraphEdgeData{};
            ++out;
        }
    }
    *count = out;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphKernelNodeGetParams(CUgraphNode handle, CUDA_KERNEL_NODE_PARAMS* params) {
    Guard guard(lock);
    Node* node = reinterpret_cast<Node*>(handle);
    if (!node || !params || node->type != CU_GRAPH_NODE_TYPE_KERNEL) return CUDA_ERROR_INVALID_VALUE;
    *params = {};
    params->func = node->function;
    params->gridDimX = node->grid.x;
    params->gridDimY = node->grid.y;
    params->gridDimZ = node->grid.z;
    params->sharedMemBytes = node->smem;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuStreamBeginCapture(CUstream stream, CUstreamCaptureMode mode) {
    Guard guard(lock);
    // Any other mode keeps other threads from allocating meanwhile.
    if (!current || of(stream)->capture || mode != CU_STREAM_CAPTURE_MODE_RELAXED) return CUDA_ERROR_INVALID_VALUE;
    note("capture");
    of(stream)->last.clear();
    of(stream)->capture = new Graph;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuStreamEndCapture(CUstream stream, CUgraph* graph) {
    Guard guard(lock);
    if (!of(stream)->capture) return CUDA_ERROR_ILLEGAL_STATE;
    *graph = reinterpret_cast<CUgraph>(of(stream)->capture);
    of(stream)->capture = nullptr;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGraphExecDestroy(CUgraphExec exec) {
    Guard guard(lock);
    note("destroy-exec ", id(exec));
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphDestroy(CUgraph graph) {
    Guard guard(lock);
    note(of(graph)->moved ? "destroy-moved-graph " : "destroy-graph ", id(graph));
    forget(of(graph));
    return CUDA_SUCCESS;
}

}  // extern "C"

#include "stand_in_nccl.h"
