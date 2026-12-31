// An NCCL beside the stand-in libcuda, and in the same library, compiled against the real nccl.h. The ranks
// are threads of one process, each with a device of its own.
//
// A collective is only ever captured. It moves and reduces real bytes once every rank has come to it, and
// notes in the journal what the real one might hang on: ranks that come to different ones, and a device with
// two under way at once.
#include <nccl.h>

#include <atomic>
#include <utility>

namespace {

enum class Kind { AllReduce, AllGather, ReduceScatter, AllToAll, Send, Receive };
struct Call {
    Kind kind;
    const uint8_t* from;
    uint8_t* to;
    size_t count;
    ncclDataType_t type;
    ncclRedOp_t op;
    int peer = -1;  // Who gets what is sent, or sends what is received.

    bool like(const Call& other) const {
        return kind == other.kind && count == other.count && type == other.type && op == other.op;
    }
};
struct Meeting {
    std::map<int, std::vector<Call>> calls;  // By rank.
    // What each rank is to have, by rank and call.
    std::map<int, std::vector<std::vector<uint8_t>>> left;
    bool over = false;
};
struct World {
    int joined = 0, connected = 0, left = 0;
    std::map<uint64_t, int> registrations;
    std::map<uint64_t, Meeting> meetings;
    // All that was sent, by who sent it and to whom, and how often it was asked for.
    std::map<std::pair<int, int>, std::vector<std::pair<Call, std::vector<uint8_t>>>> sent;
    std::map<std::pair<int, int>, size_t> asked;
    bool blocking_launch = false;
};
struct Comm {
    World* world;
    int rank, ranks;
    CUcontext context;
    bool one_graph;      // Whether graphs need no events of it.
    uint64_t met = 0;
    uint64_t registered = 0;
    std::map<void*, size_t> windows{};
    int captured = 0;    // Collectives in graphs that are still there.
    bool connected = false;
    bool aborted = false;
    std::deque<Call> posted{};  // What the host was called for, for the collectives to come.
    std::atomic<ncclResult_t> error{ncclSuccess};
};

std::map<std::string, World*> worlds;  // The last of each id.
std::map<CUcontext, int> under_way;
bool delaying = false;      // Whether NCCL returns at once, and goes on by itself.
bool refusing = false;      // Whether no one can join.
// The plugin runs with an asymmetric capture: only device 0 needs a host node.
// The runtime tests select their own masks with stand_in_reach_out.
unsigned reaching_out = 1;
thread_local int depth = 0;
thread_local ncclResult_t grouped_error = ncclSuccess;
thread_local std::vector<std::pair<Comm*, Call>> grouped;
thread_local cudaStream_t grouped_on = nullptr;

Comm* of(ncclComm_t handle) { return reinterpret_cast<Comm*>(handle); }

size_t width(ncclDataType_t type) {
    switch (type) {
        case ncclInt8: case ncclUint8: case ncclFloat8e4m3: case ncclFloat8e5m2: return 1;
        case ncclFloat16: case ncclBfloat16: return 2;
        case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
        default: return 8;
    }
}

template <class T>
void reduce(std::vector<uint8_t>& into, const uint8_t* from, ncclRedOp_t op) {
    auto* a = reinterpret_cast<T*>(into.data());
    const auto* b = reinterpret_cast<const T*>(from);
    for (size_t i = 0; i < into.size() / sizeof(T); ++i) switch (op) {
        case ncclSum: a[i] += b[i]; break;
        case ncclProd: a[i] *= b[i]; break;
        case ncclMax: a[i] = std::max(a[i], b[i]); break;
        case ncclMin: a[i] = std::min(a[i], b[i]); break;
        default: note("unknown reduction");
    }
}

// Notes a buffer that goes past the end of its memory.
void within(const uint8_t* start, size_t bytes) {
    auto address = reinterpret_cast<CUdeviceptr>(start);
    auto after = memory.upper_bound(address);
    if (after == memory.begin()) return;
    const auto& [block, what] = *std::prev(after);
    // Allocations have room to spare, which must not hide it.
    if (address < block + what.bytes && address + bytes > block + what.bytes) note("out-of-bounds ", address);
}

// The reduction of `bytes` bytes of every rank.
std::vector<uint8_t> reduced(const std::vector<Call>& calls, size_t bytes) {
    std::vector<uint8_t> all(calls[0].from, calls[0].from + bytes);
    for (size_t rank = 1; rank < calls.size(); ++rank) switch (calls[0].type) {
        case ncclInt32: reduce<int32_t>(all, calls[rank].from, calls[0].op); break;
        case ncclUint32: reduce<uint32_t>(all, calls[rank].from, calls[0].op); break;
        case ncclFloat32: reduce<float>(all, calls[rank].from, calls[0].op); break;
        default: note("unknown type");
    }
    return all;
}

// What each rank is to have of `calls`, one of each rank.
std::vector<std::vector<uint8_t>> exchange(const std::vector<Call>& calls) {
    size_t ranks = calls.size(), part = calls[0].count * width(calls[0].type);
    std::vector<std::vector<uint8_t>> left(ranks);
    for (size_t rank = 0; rank < ranks; ++rank) {
        const Call& call = calls[rank];
        size_t in = call.kind == Kind::ReduceScatter || call.kind == Kind::AllToAll ? part * ranks : part;
        size_t out = call.kind == Kind::AllGather || call.kind == Kind::AllToAll ? part * ranks : part;
        within(call.from, in);
        within(call.to, out);
        touch("collective", reinterpret_cast<CUdeviceptr>(call.from));
        touch("collective", reinterpret_cast<CUdeviceptr>(call.to));
        switch (call.kind) {
            case Kind::AllReduce: left[rank] = reduced(calls, part); break;
            case Kind::ReduceScatter: {
                auto all = reduced(calls, part * ranks);
                left[rank].assign(all.begin() + rank * part, all.begin() + (rank + 1) * part);
                break;
            }
            case Kind::AllGather:
                for (const Call& from : calls) left[rank].insert(left[rank].end(), from.from, from.from + part);
                break;
            case Kind::AllToAll:
                for (const Call& from : calls)
                    left[rank].insert(left[rank].end(), from.from + rank * part, from.from + (rank + 1) * part);
                break;
            case Kind::Send: case Kind::Receive: note("mismatched-collective");
        }
    }
    return left;
}

bool is_sent(const Call& call) { return call.kind == Kind::Send || call.kind == Kind::Receive; }

// Sends and receives of one group. Only the ranks they name have to come. A send ends no sooner than its receive has
// come: a real one can wait for that, and so ranks that send in turn would all wait.
Op trade(Comm* comm, const std::vector<Call>& calls, Meeting** out) {
    if (comm->error != ncclSuccess) note("used-after-error");
    auto* meeting = *out = new Meeting;
    meeting->left[comm->rank].resize(calls.size());
    auto own = calls[0].to ? calls[0].to : calls[0].from;
    note("collective-starts ", id(comm->context), " ", id(own));
    if (under_way[comm->context]++) note("overlapping-collectives");
    World* world = comm->world;
    // Which send or receive of its two ranks each is.
    std::vector<size_t> nth;
    for (const Call& call : calls) {
        size_t bytes = call.count * width(call.type);
        const uint8_t* buffer = call.kind == Kind::Send ? call.from : call.to;
        within(buffer, bytes);
        touch("collective", reinterpret_cast<CUdeviceptr>(buffer));
        if (call.kind == Kind::Send) {
            auto& sent = world->sent[{comm->rank, call.peer}];
            nth.push_back(sent.size());
            sent.push_back({call, {buffer, buffer + bytes}});
        } else {
            nth.push_back(world->asked[{call.peer, comm->rank}]++);
        }
    }
    return [=] {
        for (size_t i = 0; i < calls.size() && !comm->aborted; ++i) {
            bool sends = calls[i].kind == Kind::Send;
            size_t met = sends ? world->asked[{comm->rank, calls[i].peer}] : world->sent[{calls[i].peer, comm->rank}].size();
            if (met <= nth[i]) return false;
        }
        for (size_t i = 0; i < calls.size() && !comm->aborted; ++i) {
            if (calls[i].kind != Kind::Receive) continue;
            const auto& [call, bytes] = world->sent[{calls[i].peer, comm->rank}][nth[i]];
            if (call.count != calls[i].count || call.type != calls[i].type) note("mismatched-collective");
            else meeting->left[comm->rank][i] = bytes;
        }
        --under_way[comm->context];
        note("collective-ends ", id(comm->context), " ", id(own));
        return true;
    };
}

Op come(Comm* comm, const std::vector<Call>& calls, bool posts, Meeting** out) {
    if (comm->error != ncclSuccess) note("used-after-error");
    // Reversed calls to the host have NCCL send what is meant for another collective.
    if (posts) {
        if (comm->posted.empty() || !comm->posted.front().like(calls[0])) note("wrong-post");
        if (!comm->posted.empty()) comm->posted.pop_front();
    }
    Meeting& meeting = comm->world->meetings[comm->met++];
    *out = &meeting;
    meeting.calls[comm->rank] = calls;
    note("collective-starts ", id(comm->context), " ", id(calls[0].to));
    if (under_way[comm->context]++) note("overlapping-collectives");
    if (int(meeting.calls.size()) == comm->ranks) {
        bool same = true;
        for (auto& [rank, theirs] : meeting.calls) {
            same = same && theirs.size() == calls.size();
            for (size_t i = 0; same && i < calls.size(); ++i) same = theirs[i].like(calls[i]);
        }
        if (!same) note("mismatched-collective");
        for (size_t i = 0; same && i < calls.size(); ++i) {
            std::vector<Call> one;
            for (auto& [rank, theirs] : meeting.calls) one.push_back(theirs[i]);
            auto left = exchange(one);
            for (size_t rank = 0; rank < left.size(); ++rank) meeting.left[rank].push_back(left[rank]);
        }
        meeting.over = true;
    }
    return [=, &meeting] {
        if (!meeting.over && !comm->aborted) return false;
        --under_way[comm->context];
        note("collective-ends ", id(comm->context), " ", id(calls[0].to));
        return true;
    };
}

// Waits for other ranks.
template <class F>
ncclResult_t until(F done) {
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;; std::this_thread::sleep_for(std::chrono::microseconds(200))) {
        Guard guard(lock);
        if (done()) return ncclSuccess;
        if (std::chrono::steady_clock::now() > end) return ncclTimeout;
    }
}

ncclResult_t capture(Comm* comm, const std::vector<Call>& calls, cudaStream_t handle) {
    // This one has no products, and a communicator is of no use after an error.
    if (std::any_of(calls.begin(), calls.end(), [](auto& call) { return call.op == ncclProd; }))
        return comm->error = ncclSystemError;
    bool trades = is_sent(calls[0]);
    if (std::any_of(calls.begin(), calls.end(), [=](auto& call) { return is_sent(call) != trades; }))
        return ncclInvalidUsage;
    // The first collective of a communicator connects its ranks, which each has to come for. Sending connects two.
    if (!trades && !std::exchange(comm->connected, true)) {
        {
            Guard guard(lock);
            ++comm->world->connected;
        }
        ncclResult_t connected = until([=] { return comm->world->connected >= comm->ranks; });
        if (connected != ncclSuccess) return connected;
    }
    Guard guard(lock);
    Stream* stream = of(handle);
    if (!stream->capture) return ncclInvalidUsage;
    auto add = [&](CUgraphNodeType type, std::vector<Node*> waits) {
        auto* node = new Node;
        node->type = type;
        node->waits = std::move(waits);
        stream->capture->nodes.push_back(node);
        return node;
    };
    for (const Call& call : calls) {
        if (call.from) name("collective", reinterpret_cast<CUdeviceptr>(call.from));
        if (call.to) name("collective", reinterpret_cast<CUdeviceptr>(call.to));
    }
    ++comm->captured;
    stream->capture->comms.push_back(comm);
    // One rank has nothing to do where its result is its input.
    if (comm->ranks == 1 && std::all_of(calls.begin(), calls.end(), [](auto& call) { return call.from == call.to; }))
        return ncclSuccess;
    if (!comm->one_graph) add(CU_GRAPH_NODE_TYPE_WAIT_EVENT, {});
    // The call to the host waits for nothing, not even what the stream had before.
    auto device = reinterpret_cast<int*>(comm->context) - primary_contexts;
    bool posts = device >= 0 && device < kDevices && reaching_out >> device & 1;
    posts = posts && !trades;
    if (posts) {
        stream->last.push_back(add(CU_GRAPH_NODE_TYPE_HOST, {}));
        stream->last.back()->run = [=] { comm->posted.push_back(calls[0]); };
    }
    Node* node = add(CU_GRAPH_NODE_TYPE_KERNEL, stream->last);
    auto* meeting = new Meeting*;
    node->meet = [=] { return trades ? trade(comm, calls, meeting) : come(comm, calls, posts, meeting); };
    // Its results are there once its last nodes have run, of which NCCL may have several.
    size_t ends = std::min<size_t>(calls.size(), 2);
    stream->last.assign(ends, nullptr);
    // The first is added last, and so runs before the others.
    for (size_t end = ends; end-- > 0;) {
        stream->last[end] = add(CU_GRAPH_NODE_TYPE_KERNEL, {node});
        stream->last[end]->run = [=] {
            const auto& left = (*meeting)->left[comm->rank];
            for (size_t i = end; i < left.size(); i += ends)
                if (!left[i].empty()) std::memcpy(calls[i].to, left[i].data(), left[i].size());
        };
    }
    if (!comm->one_graph) add(CU_GRAPH_NODE_TYPE_EVENT_RECORD, {node});
    return ncclSuccess;
}

ncclResult_t call(ncclComm_t handle, cudaStream_t stream, Call call) {
    if (of(handle)->error != ncclSuccess) {
        Guard guard(lock);
        note("used-after-error");
    }
    if (!depth) return capture(of(handle), {call}, stream);
    // The crate groups only what is of one communicator.
    if (!grouped.empty() && (grouped[0].first != of(handle) || grouped_on != stream)) return ncclInvalidArgument;
    if (call.count == 0) return grouped_error = ncclInvalidArgument;
    grouped.emplace_back(of(handle), call);
    grouped_on = stream;
    return ncclSuccess;
}

// Does something on a thread of NCCL's, after a while.
template <class F>
void later(Comm* comm, F work) {
    std::thread([=] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        current = comm->context;
        comm->error = work();
    }).detach();
}

void forget(Graph* graph) {
    for (Comm* comm : graph->comms) --comm->captured;
    for (Node* node : graph->nodes) {
        for (CUgraph sub : node->cond_graphs) forget(of(sub));
        if (node->child) forget(node->child);
    }
}

bool graph_blocks_launch(const Graph* graph) {
    for (Comm* comm : graph->comms)
        if (comm->world && comm->world->blocking_launch) return true;
    for (const Node* node : graph->nodes) {
        for (CUgraph sub : node->cond_graphs)
            if (graph_blocks_launch(of(sub))) return true;
        if (node->child && graph_blocks_launch(node->child)) return true;
    }
    return false;
}

// A copy of `graph`, its nodes and children with it, as CUDA makes of a child graph it is not given; none of one
// with a conditional node, which CUDA copies into no other.
Graph* copied(const Graph* graph) {
    auto* copy = new Graph(*graph);
    copy->moved = false;
    std::map<const Node*, Node*> made;
    for (Node*& node : copy->nodes) {
        if (!node->cond_graphs.empty()) return nullptr;
        auto* own = new Node(*node);
        if (own->child && !(own->child = copied(own->child))) return nullptr;
        made[node] = own;
        node = own;
    }
    for (Node* node : copy->nodes)
        for (Node*& first : node->waits) first = made.at(first);
    for (Comm* comm : copy->comms) ++comm->captured;
    return copy;
}

}  // namespace

extern "C" {

void stand_in_reach_out(int devices) {
    Guard guard(lock);
    reaching_out = devices;
}
void stand_in_delay(int delay) {
    Guard guard(lock);
    delaying = delay;
}
void stand_in_refuse_joining(int refuse) {
    Guard guard(lock);
    refusing = refuse;
}
// A communicator of one rank some other runtime made.
ncclComm_t stand_in_host_communicator() {
    return reinterpret_cast<ncclComm_t>(new Comm{new World, 0, 1, current, true});
}
void stand_in_break(ncclComm_t comm) { of(comm)->error = ncclRemoteError; }

ncclResult_t ncclGetVersion(int* version) {
    *version = NCCL_VERSION_CODE;
    return ncclSuccess;
}
ncclResult_t ncclGetUniqueId(ncclUniqueId* out) {
    static uint64_t made = 0;
    Guard guard(lock);
    *out = {};
    std::snprintf(out->internal, sizeof out->internal, "stand-in %llu", static_cast<unsigned long long>(++made));
    return ncclSuccess;
}
ncclResult_t ncclCommInitRankConfig(ncclComm_t* out, int ranks, ncclUniqueId unique, int rank, ncclConfig_t* config) {
    const ncclConfig_t real = NCCL_CONFIG_INITIALIZER;
    // As NCCL does: what is not in the caller's version is as if it were not set.
    if (config->magic != real.magic || config->version < 22900 || config->size > sizeof real) return ncclInvalidArgument;
    for (int unset : {config->blocking, config->maxCTAs, config->splitShare, config->trafficClass,
                      config->collnetEnable, config->nvlinkCentricSched, config->numRmaCtx})
        if (unset != NCCL_CONFIG_UNDEF_INT) return ncclInvalidArgument;
    if (config->netName || config->commName || !current || rank < 0 || rank >= ranks) return ncclInvalidArgument;
    World* world;
    {
        Guard guard(lock);
        World*& last = worlds[std::string(unique.internal, sizeof unique.internal)];
        // One id may do for several, one after another.
        if (!last || last->joined == ranks) last = new World;
        world = last;
        ++world->joined;
    }
    auto* comm = new Comm{world, rank, ranks, current, config->graphUsageMode == 1};
    *out = reinterpret_cast<ncclComm_t>(comm);
    {
        Guard guard(lock);
        note("create-communicator ", id(comm));
        // It would only be made when the group of the calling thread ends.
        if (depth) note("put-off");
    }
    auto join = [=, refused = refusing] {
        return refused ? ncclSystemError : until([=] { return world->joined == ranks; });
    };
    if (!delaying) return join();
    comm->error = ncclInProgress;
    later(comm, join);
    return ncclInProgress;
}
ncclResult_t ncclCommWindowRegister(ncclComm_t handle, void* address, size_t bytes, ncclWindow_t* window, int flags) {
    auto* comm = of(handle);
    uint64_t round;
    {
        Guard guard(lock);
        if (!address || !bytes || !window || comm->context != current || flags != NCCL_WIN_COLL_SYMMETRIC)
            return ncclInvalidArgument;
        if (!comm->windows.emplace(address, bytes).second) return ncclInvalidUsage;
        if (depth) note("put-off");
        round = comm->registered++;
        ++comm->world->registrations[round];
        *window = reinterpret_cast<ncclWindow_t>(address);
        note("register-window ", id(comm));
    }
    return until([=] { return comm->world->registrations[round] == comm->ranks; });
}
ncclResult_t ncclCommWindowDeregister(ncclComm_t handle, ncclWindow_t window) {
    Guard guard(lock);
    auto* comm = of(handle);
    if (comm->context != current || !comm->windows.erase(window)) return ncclInvalidArgument;
    note("deregister-window ", id(comm));
    return ncclSuccess;
}
ncclResult_t ncclCommDestroy(ncclComm_t handle) {
    Comm* comm = of(handle);
    {
        Guard guard(lock);
        if (comm->error != ncclSuccess) note("used-after-error");
        if (comm->captured) note("communicator-destroyed-early");
        if (!comm->windows.empty()) note("window-leaked");
        ++comm->world->left;
    }
    ncclResult_t left = until([=] { return comm->world->left >= comm->ranks; });
    Guard guard(lock);
    note("destroy-communicator ", id(comm));
    return left;
}
ncclResult_t ncclCommAbort(ncclComm_t handle) {
    Guard guard(lock);
    note("abort-communicator ", id(handle));
    of(handle)->aborted = true;
    return ncclSuccess;
}
ncclResult_t ncclCommCount(const ncclComm_t comm, int* count) {
    *count = of(comm)->ranks;
    return ncclSuccess;
}
ncclResult_t ncclCommUserRank(const ncclComm_t comm, int* rank) {
    *rank = of(comm)->rank;
    return ncclSuccess;
}
ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t* error) {
    *error = of(comm)->error;
    return ncclSuccess;
}
const char* ncclGetErrorString(ncclResult_t code) { return code == ncclRemoteError ? "remote error" : "an error"; }

ncclResult_t ncclGroupStart() {
    ++depth;
    return ncclSuccess;
}
ncclResult_t ncclGroupEnd() {
    if (depth == 0) return ncclInvalidUsage;
    if (--depth > 0 || grouped.empty()) return ncclSuccess;
    std::vector<Call> calls;
    for (auto& [comm, one] : grouped) calls.push_back(one);
    Comm* comm = grouped[0].first;
    grouped.clear();
    ncclResult_t error = std::exchange(grouped_error, ncclSuccess);
    if (error != ncclSuccess) return error;
    if (!delaying) return capture(comm, calls, grouped_on);
    comm->error = ncclInProgress;
    later(comm, [=, on = grouped_on] { return capture(comm, calls, on); });
    return ncclInProgress;
}
ncclResult_t ncclAllReduce(const void* from, void* to, size_t count, ncclDataType_t type, ncclRedOp_t op,
                           ncclComm_t comm, cudaStream_t stream) {
    return call(comm, stream, {Kind::AllReduce, static_cast<const uint8_t*>(from), static_cast<uint8_t*>(to), count, type, op});
}
ncclResult_t ncclAllGather(const void* from, void* to, size_t count, ncclDataType_t type, ncclComm_t comm,
                           cudaStream_t stream) {
    return call(comm, stream, {Kind::AllGather, static_cast<const uint8_t*>(from), static_cast<uint8_t*>(to), count, type, ncclSum});
}
ncclResult_t ncclReduceScatter(const void* from, void* to, size_t count, ncclDataType_t type, ncclRedOp_t op,
                               ncclComm_t comm, cudaStream_t stream) {
    return call(comm, stream, {Kind::ReduceScatter, static_cast<const uint8_t*>(from), static_cast<uint8_t*>(to), count, type, op});
}
ncclResult_t ncclAlltoAll(const void* from, void* to, size_t count, ncclDataType_t type, ncclComm_t comm,
                          cudaStream_t stream) {
    return call(comm, stream, {Kind::AllToAll, static_cast<const uint8_t*>(from), static_cast<uint8_t*>(to), count, type, ncclSum});
}

ncclResult_t ncclSend(const void* from, size_t count, ncclDataType_t type, int peer, ncclComm_t comm,
                      cudaStream_t stream) {
    if (peer < 0 || peer >= of(comm)->ranks) return ncclInvalidArgument;
    return call(comm, stream, {Kind::Send, static_cast<const uint8_t*>(from), nullptr, count, type, ncclSum, peer});
}
ncclResult_t ncclRecv(void* to, size_t count, ncclDataType_t type, int peer, ncclComm_t comm, cudaStream_t stream) {
    if (peer < 0 || peer >= of(comm)->ranks) return ncclInvalidArgument;
    return call(comm, stream, {Kind::Receive, nullptr, static_cast<uint8_t*>(to), count, type, ncclSum, peer});
}

int stand_in_blocking_graph_launch_world(const char* unique_id_128, int block) {
    Guard guard(lock);
    auto found = worlds.find(std::string(unique_id_128, sizeof(ncclUniqueId::internal)));
    if (found == worlds.end() || !found->second) return 0;
    found->second->blocking_launch = block != 0;
    return 1;
}

}  // extern "C"
