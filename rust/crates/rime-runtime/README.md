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
| `Tensor::from_storage` | Other users of the memory are ordered with the streams that use the tensor, and accept any bytes written to it. Every byte is initialized when it is read. |

Launching is safe, alone or in a graph:

| A launch needs | Where it comes from |
| --- | --- |
| Parameters that match the kernel's signature | `FormalKernelAbi::eval_launch`, from the buffers' types and shapes |
| A legal grid, block, cluster and shared memory size | The same evaluation, and the ABI's own constants |
| A stream or graph in the kernel's context | `Stream::run`, `Stream::replay` and `Gpu::compile`, before anything runs |
| Buffers that outlive the work | `Stream::submit` leases every buffer before any work, and holds the leases until an event shows the work is done |
| No forbidden overlap or race | `validate_runtime_buffer_aliases` on the real addresses; cuda-core's leases between streams; `&mut Stream` within one; the plan's waits within a graph |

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
3. The graph is built node by node with exactly the plan's waits, and its workspace is one allocation.

`Graph::plan` returns the plan. Its `certificate` is the operations and the plan as JSON, for a checker elsewhere.

A loop is a CUDA conditional node, which takes its turns without the host: `Step::repeat` a fixed number,
`Step::repeat_while` for as long as a word on the device is not zero. Each turn has a plan of its own and uses the same
workspace.

The plan never makes an operation wait for one it does not need. Which of the operations that may run at once do is up to
CUDA.

## Building and testing

Building reads CUDA 13 headers through `CUDA_TOOLKIT_PATH` and needs libclang. Nothing links to CUDA: the driver is
loaded when first used, and must be version 13 or later. The crate is its own workspace so that the rest of `rust/` keeps
building without any of this.

`sh test.sh` needs no GPU. It launches kernels `rime-ptx` emits against a stand-in driver that records each call, which
shows the driver is asked for the right thing. The stand-in runs a graph's nodes in as different an order from the
program's as their waits allow.

`cargo test --test numerics` checks the numbers those kernels compute, on whichever device the process sees. CI runs it on
[nvgpu-lean](https://github.com/AshishKumar4/nvgpu-lean)'s emulated B200, which runs one node at a time: it shows a graph
computes what its launches do, not how fast.
