# rime-runtime

Loads Rime kernels on a CUDA device and launches them, on NVIDIA's
[cuda-rust](https://github.com/NVIDIA/cuda-rust). `cuda-core` and `cuda-async` own contexts, streams,
pools, access tracking and graph replay; this crate adds the kernels and the checks their ABIs ask for.
`src/lib.rs` has an example.

## What the caller promises, and what is checked

| `unsafe` in the public API | The caller promises |
| --- | --- |
| `Kernel::load`, `Kernel::load_ptx` | The image is whole, and in every launch its ABI accepts, its code stays within the buffers the launch describes, writes only results, and has no data races. |
| `Gpu::borrow`, `Gpu::borrow_stream` | The other runtime's handles are live while `owner` is. A borrowed stream is one stream on every thread, is left alone while a call here uses it, and records no graph until `owner` is released. |
| `Tensor::from_storage` | Other users of the memory are ordered with the streams that use the tensor, and accept any bytes written to it. Every byte is initialized when it is read. |

Launching is safe. cuda-async asks for five things of a raw launch, and each has one owner here:

| A raw launch needs | Where it comes from |
| --- | --- |
| Parameters that match the kernel's signature | `FormalKernelAbi::eval_launch`, from the buffers' types and shapes |
| A legal grid, block, cluster and shared memory size | The same evaluation, and the ABI's own constants |
| A stream in the kernel's context | `Launch::enqueue`, before it puts anything on the stream or in a graph |
| Buffers that outlive the work | `Stream::submit` leases every buffer before any work, and holds the leases until an event shows the work is done |
| No forbidden overlap or race | `validate_runtime_buffer_aliases` on the real addresses; cuda-core's leases between streams; `&mut Stream` within one |

Two choices keep cuda-async's own sharp edges out of reach:

- **A `Stream` never gives out its CUDA handle, and every submission borrows it mutably.** cuda-async lets
  threads share a stream, so two launches that each zero a result and then add into it could interleave.
- **A graph is recorded on a stream made for it alone.** CUDA records whatever reaches a recording stream,
  so work from elsewhere on a shared one would join the graph without the graph keeping its buffers.

So a `Launch` is not a cuda-async operation, and cannot be awaited as one.

## Building and testing

Building reads CUDA 13 headers through `CUDA_TOOLKIT_PATH` and needs libclang. Nothing links to CUDA:
the driver is loaded when first used, and must be version 13 or later. The crate is its own workspace so
that the rest of `rust/` keeps building without any of this.

`sh test.sh` needs no GPU. It launches kernels `rime-ptx` emits against a stand-in driver that records
each call, which shows the driver is asked for the right thing.

`cargo test --test numerics` checks the numbers those kernels compute, on whichever device the process
sees. CI runs it on [nvgpu-lean](https://github.com/AshishKumar4/nvgpu-lean)'s emulated B200.
