//! Loads Rime kernels on a CUDA device and launches them.
//!
//! `cuda-core` and `cuda-async` own contexts, streams, memory pools, access tracking and graph
//! replay. This crate adds what they cannot know: which image a Rime kernel is, what its
//! [`FormalKernelAbi`](rime_ptx::codegen::abi::FormalKernelAbi) demands of a launch, and how its
//! buffers are shaped.
//!
//! ```no_run
//! use cuda_async::device_operation::DeviceOp;
//! use rime_runtime::{BufferDType, Gpu, Kernel, Scalar};
//!
//! # fn run(image: &rime_ffi::bundle::ImageEntry) -> Result<(), rime_runtime::RuntimeError> {
//! let gpu = Gpu::open(0)?;
//! let stream = gpu.stream()?;
//! // SAFETY: `image` is a row-norm kernel this program built with rime-ptx.
//! let norm = unsafe { Kernel::load(&gpu, image)? };
//!
//! let x = gpu.from_host(&stream, BufferDType::F32, &[2, 4], &[1.0f32; 8])?;
//! let y = gpu.zeros(&stream, BufferDType::F32, &[2, 4])?;
//! let scale = gpu.zeros(&stream, BufferDType::F32, &[2])?;
//! norm.launch(&[&x], &[&y, &scale], &[Scalar::F32(1e-6)])?.sync_on(&stream)?;
//! let rows: Vec<f32> = y.to_host(&stream)?;
//! # Ok(())
//! # }
//! ```
//!
//! # What is unsafe
//!
//! Three promises cannot be checked, so the caller makes them:
//!
//! - [`Kernel::load`] and [`Kernel::load_ptx`]: the image's code does what the ABI it carries says.
//! - [`Gpu::borrow`] and [`Gpu::borrow_stream`]: another runtime's handles are what they claim.
//! - [`Tensor::from_storage`]: that runtime's own use of the memory is ordered with this one's.
//!
//! Every launch after that is safe: [`Kernel::launch`] checks each thing the ABI demands.

mod error;
mod gpu;
mod kernel;
mod tensor;

pub use cuda_async;
pub use cuda_core;
pub use rime_ptx::codegen::tma::{BufferContract, BufferDType};

pub use error::RuntimeError;
pub use gpu::Gpu;
pub use kernel::{Kernel, Launch, Scalar};
pub use tensor::Tensor;
