# rime-runtime

Loads Rime kernels on a CUDA device and launches them, one at a time or a whole step in one CUDA graph, on
`cuda-core` from NVIDIA's [cuda-rust](https://github.com/NVIDIA/cuda-rust). `cuda-core` owns contexts, streams,
pools and access tracking; this crate adds the kernels, the checks their ABIs ask for, and graphs. `src/lib.rs` and
`Step` in `src/step.rs` have examples.

Tensors, graphs and streams can be dropped at any time. Each `Gpu` has a thread that lets go of them once the device is
done with them. Where CUDA fails and cannot show that work is done, what the work uses is leaked rather than freed.

## What the caller promises, and what is checked

| `unsafe` in the public API | The caller promises |
| --- | --- |
| `Kernel::load`, `Kernel::load_ptx` | The image is whole. In every launch its ABI accepts, its code stays within the buffers the launch describes, writes only its results and all of each, uses nothing a result held before unless it is zeroed or shared with an argument, and has no data races. |
| `Gpu::borrow`, `Gpu::borrow_stream` | The other runtime's handles are live while `owner` is. A borrowed stream is one stream on every thread, is left alone while a call here uses it, and records no graph until `owner` is released. |
| `Gpu::borrow_communicator` | The NCCL communicator is of this device, live while `owner` is, and allows graphs. Nothing else calls NCCL with it during a call here, and its other work is ordered with the graphs that use it. |
| `Tensor::from_storage` | Other users of the memory are ordered with the streams that use the tensor, and accept any bytes written to it. Every byte is initialized when it is read. |

Launching is safe, alone or in a graph:

| A launch needs | Where it comes from |
| --- | --- |
| Parameters that match the kernel's signature | `FormalKernelAbi::eval_launch`, from the buffers' types and shapes |
| A legal grid, block, cluster and shared memory size | The same evaluation, and the ABI's own constants |
| A stream or graph in the kernel's context | `Stream::run`, `Stream::replay` and `Gpu::compile`, before anything runs |
| Buffers that outlive the work | `Stream::submit` leases every buffer before any work, and holds the leases until an event shows the work is done |
| No forbidden overlap or race | `validate_runtime_buffers` on the real addresses; cuda-core's leases between streams; `&mut Stream` within one; the plan's waits within a graph |

A `Stream` never gives out its CUDA handle, and every submission borrows it mutably, so two launches that each zero
a result and then add into it cannot interleave.

## Steps

A `Step` is launches, copies and loops, written in an order that is correct one at a time. `Gpu::compile` turns it into
one CUDA graph:

1. `rime-graph` finds which operations need that order, and places the step's workspace.
2. `rime_graph::check` checks the plan against the operations. No plan is used that it does not accept.
   Lean 4 proves of that check, not of the planner, that it accepts exactly the right plans. For the operations as
   declared, starting each as soon as its waits finish is optimal, however long they take; reused workspace has disjoint
   lifetimes; and every accepted plan of them needs at least the reported bound. When CUDA starts a node is its own.
3. The graph uses the plan's waits. Collective buffers occupy one contiguous allocation.
   Other workspace may use gaps in that allocation when both placements pass the lifetime check.

`Graph::plan` returns the plan. Its `certificate` is the operations and the plan as JSON, for a checker elsewhere.

A loop is a CUDA conditional node, which takes its turns without the host: `Step::repeat` a fixed number,
`Step::repeat_while` for as long as a word on the device is not zero. Each turn has a plan of its own and uses the same
workspace.

A tensor that is another each time is an argument: `Step::argument` gives its type and shape, and `Stream::replay_with`
the tensors, whatever earlier replays still run on. They are checked as those of a launch are, and share no memory that
the step writes. CUDA takes the addresses with the graph, so `Gpu::compile` does all but build it, and the first replay
does that. Later ones change the nodes that use an argument, if any has moved: `cuda.h` promises that this leaves alone
what already runs. Nodes in loops are changed in the same way. That is XLA's precedent and not `cuda.h`'s word, which
speaks only of nodes of the graph itself. `tests/numerics.rs` checks it on a device. NCCL captures fixed addresses.
Direct peer transfers can read a new argument on each replay.

The plan never makes an operation wait for one it does not need. Which of the operations that may run at once do is up to
CUDA.

## Ranks

`Step::collective` runs an all-reduce, all-gather, reduce-scatter or all-to-all among the ranks of a `Communicator`.
NVIDIA's NCCL does the work, captured into the step's one graph. Compute that needs nothing of a collective runs beside it.

Ranks that run collectives in different orders wait for each other forever. So `Gpu::compile_among` has them compare first:

1. Every rank makes its plan and all else that could fail on it alone.
2. The ranks exchange the collectives they are about to run, through a function the caller gives.
3. `rime_graph::agree` checks that these fit together: that no rank would wait forever for another. If not, its error names
   a rank that cannot go on and the one it needs. Ranks whose loops are written differently are refused too, even where
   they would come to the same.
   Lean 4 proves of this check that ranks it accepts never get stuck, given that an all-reduce leaves the same on all its
   ranks: whatever order they go in, all are done or some rank can go on. How NCCL and CUDA run them is not part of that.
4. For each communicator the ranks compare allocation sizes and the offsets of every input and output. Where they match
   and all ranks can register a fresh physical allocation, the capture thread requests a symmetric NCCL window.
   Otherwise it captures ordinary NCCL collectives. Each capture becomes part of the step's graph.
5. The ranks tell each other whether their graphs were built. If one was not, every rank gets an error.

NCCL chooses the algorithm for the topology, including NVLink SHARP where available. Registration runs once during
graph construction. The window remains live through the last submission. Borrowed communicators keep their caller's
registration and abort lifecycle. A device runs one collective at a time, in step order, across all its streams.

What this does not cover, and the caller has to:

- **Threads.** One thread and one `Gpu` for each device. CUDA may hold up a thread that launches a graph until other ranks
  launch theirs.
- **Joining.** Ranks join communicators in the same order, and give the ranks of each in the same order.
- **Replays.** Ranks replay graphs they compiled together in the same order, and all of them do. A replay fails with
  `CUDA_ERROR_NOT_READY` where another stream has yet to be found finished with what it uses, or with another error where
  its arguments do not fit. That rank has started nothing,
  and the others wait for it: synchronize the other stream, and replay the graph after all. To avoid it, synchronize the
  stream a graph was compiled on before replaying it on another.
- **Endless work.** `agree` takes for granted that what a rank does by itself ends, and that loops do.
- **Failures once the ranks have agreed.** They then wait for each other in NCCL. If CUDA or NCCL fails on one of them, or
  one is lost, the others may wait there for good. `Communicator::status` tells of an error NCCL has met. Nothing here ends
  such a wait but ending the process.

CUDA conditional graphs cannot contain host callbacks or event nodes. When an NCCL capture needs one, the runtime
writes out a counted loop or lets the host test a data-dependent loop. Explicit host transfers also require host
participation. `Graph::waits_for_host` tells the launcher when ranks need independent submission threads.

The ranks of a loop must take the same number of turns. One that goes on while a word is not zero needs an all-reduce to be
the last to write that word, before the loop and in every turn.

## Building and testing

Building reads CUDA 13 headers through `CUDA_TOOLKIT_PATH` and needs libclang. Nothing links to CUDA or NCCL. The driver
is loaded when first used, and must be version 13 or later. NCCL is loaded for the first communicator, and must be 2.29 or
later. Cargo builds the crate only where it is named, so the rest of `rust/` builds without any of this.

`sh test.sh` needs no GPU. It launches kernels `rime-ptx` emits against a stand-in driver that records each call, which
shows the driver is asked for the right thing. The stand-in runs a graph's nodes in as different an order from the
program's as their waits allow. A stand-in NCCL moves and reduces real bytes for two to eight ranks, each a thread, and
reports what the real one could hang on. It is built from NVIDIA's own `nccl.h`, and the real library is loaded once to
check that it has every function by the name used here. `NCCL_PATH` names one.

`cargo test --test numerics` checks the numbers those kernels compute, on whichever device the process sees. CI runs it on
the B200, H100 and A100 that [nvgpu-lean](https://github.com/AshishKumar4/nvgpu-lean) emulates, one node at a time: it
shows a graph computes what its launches do, not how fast. No test has run collectives on real devices yet.
