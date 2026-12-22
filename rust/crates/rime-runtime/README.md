# rime-runtime

Loads Rime kernels on a CUDA device and launches them, on NVIDIA's
[cuda-rust](https://github.com/NVIDIA/cuda-rust). `cuda-core` and `cuda-async` own contexts, streams,
pools, access tracking and graph replay; this crate adds the kernels and the checks their ABIs ask for.
`src/lib.rs` has an example.

## What the caller promises, and what is checked

| `unsafe` in the public API | The caller promises |
| --- | --- |
| `Kernel::load`, `Kernel::load_ptx` | In every launch the image's ABI accepts, its code touches only the buffers that launch describes. |
| `Gpu::borrow`, `Gpu::borrow_stream` | The other runtime's handles are live, and stay live while `owner` does. |
| `Tensor::from_storage` | Whatever else uses the memory is ordered with the streams that use the tensor. |

Launching is safe. cuda-async asks for four things of a raw launch, and `Kernel::launch` gives each one:

| A raw launch needs | Where it comes from |
| --- | --- |
| Parameters that match the kernel's signature | `FormalKernelAbi::eval_launch`, from the buffers' types and shapes |
| A legal grid, block, cluster and shared memory size | The same evaluation, and the ABI's own constants |
| Buffers that outlive the work | The launch holds them; cuda-async keeps them until the work, or the graph, is done |
| No forbidden overlap or race | `validate_runtime_buffer_aliases` on the real addresses; cuda-core's leases between streams |

Two streams that use one buffer are not ordered for you. If the other stream's work is unfinished, the
launch fails with `CUDA_ERROR_NOT_READY` instead of racing it.

## Building and testing

Building reads CUDA 13 headers through `CUDA_TOOLKIT_PATH` and needs libclang. Nothing links to CUDA:
the driver is loaded when first used, and must be version 13 or later. The crate is its own workspace so
that the rest of `rust/` keeps building without any of this.

`sh test.sh` needs no GPU. It launches kernels `rime-ptx` emits against a stand-in driver that records
each call, which shows the driver is asked for the right thing.

`cargo test --test numerics` checks the numbers those kernels compute, on whichever device the process
sees. CI runs it on [nvgpu-lean](https://github.com/AshishKumar4/nvgpu-lean)'s emulated B200.
