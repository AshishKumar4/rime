//! Loads Rime kernels on a CUDA device and launches them.
//!
//! `cuda-core` owns contexts, streams, memory pools and access tracking. This crate adds what it cannot
//! know: which image a Rime kernel is, what its
//! [`FormalKernelAbi`](rime_ptx::codegen::abi::FormalKernelAbi) demands of a launch, and how its
//! buffers are shaped. A [`Step`] puts many launches in one CUDA graph, ordered and packed by
//! [`rime_graph`].
//!
//! ```no_run
//! use rime_runtime::{BufferDType, Gpu, Kernel, Scalar};
//!
//! # fn run(image: &rime_ffi::bundle::ImageEntry) -> Result<(), rime_runtime::RuntimeError> {
//! let gpu = Gpu::open(0)?;
//! let mut stream = gpu.stream()?;
//! // SAFETY: `image` is a row-norm kernel this program built with rime-ptx.
//! let norm = unsafe { Kernel::load(&gpu, image)? };
//!
//! let x = gpu.from_host(&mut stream, BufferDType::F32, &[2, 4], &[1.0f32; 8])?;
//! let y = gpu.zeros(&mut stream, BufferDType::F32, &[2, 4])?;
//! let scale = gpu.zeros(&mut stream, BufferDType::F32, &[2])?;
//! stream.run(norm.launch(&[&x], &[&y, &scale], &[Scalar::F32(1e-6)])?)?;
//! let rows: Vec<f32> = y.to_host(&mut stream)?;
//! # Ok(())
//! # }
//! ```
//!
//! # What is unsafe
//!
//! Three promises cannot be checked, so the caller makes them:
//!
//! - [`Kernel::load`] and [`Kernel::load_ptx`]: the image's code does what the ABI it carries says.
//! - [`Gpu::borrow`], [`Gpu::borrow_stream`] and [`Gpu::borrow_communicator`]: another runtime's handles
//!   are what they claim.
//! - [`Tensor::from_storage`]: other users of the memory are ordered with this one and accept
//!   whatever is written there, and its bytes are initialized.
//!
//! Every launch after that is safe. [`Kernel::launch`] checks each thing the ABI demands, and a
//! [`Stream`] takes one submission at a time from whoever holds it mutably.

mod capture;
mod communicator;
mod error;
mod gpu;
mod graph;
mod kernel;
mod nccl;
mod owned;
mod retire;
pub(crate) mod runtime_abi;
mod schedule;
mod step;
mod stream;
mod tensor;
mod work;
mod workspace;

pub use cuda_core;
pub use rime_graph;
pub use rime_ptx::codegen::abi::{PdlRoles, ptx_entry_pdl_roles};
pub use rime_ptx::codegen::tma::{BufferContract, BufferDType};
pub use rime_ptx::dynamic_work::{self, DynamicWorkBinding, DynamicWorkHeader};

pub use rime_graph::{Kind as Collective, Reduction};

pub use communicator::Communicator;
pub use error::RuntimeError;
pub use gpu::{
    CHILD_GRAPH_MOVE_CUDA_VERSION, Gpu, PoolHeld, Staging, WorkspaceMemory, driver_version,
};
pub use graph::{Cancellation, DynamicWorkBytes, Graph, Host, Rendezvous, StepPlan};
pub use kernel::{Kernel, Launch, Scalar};
pub use nccl::CommunicatorId;
pub use step::{ExternalCall, ExternalContext, Index, Ragged, Step, SwitchArm, Value};
pub use stream::{DynamicWorkPatch, Marker, Stream};
pub use tensor::{PinnedReadLease, Tensor};
