use cuda_core::{DriverError, sys};
use rime_facts::TargetSm;
use rime_ffi::FfiError;
use rime_graph::{Disagreement, PlanError, Violation};
use rime_ptx::codegen::abi::AbiError;
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("CUDA driver: {0}")]
    Driver(#[from] DriverError),
    #[error("CUDA {space} out of memory on device {device} requesting {bytes} bytes", space = if *host { "pinned host" } else { "device" })]
    OutOfMemory { device: i32, bytes: u64, host: bool },
    #[error("no thread to let go of dropped streams: {0}")]
    Thread(std::io::Error),
    #[error("NCCL cannot be used: {0}")]
    NoNccl(String),
    #[error("{call} failed with {code}: {message}")]
    Nccl {
        call: &'static str,
        code: i32,
        message: String,
    },
    #[error("the ranks of a communicator: {0}")]
    Ranks(String),
    #[error("a collective: {0}")]
    Collective(String),
    #[error(
        "a step with a collective must be compiled by all ranks together, with `Gpu::compile_among`"
    )]
    Alone,
    #[error("the ranks could not reach each other: {0}")]
    Exchange(std::io::Error),
    #[error("rank {rank} could not compile its step")]
    Peer { rank: usize },
    #[error(transparent)]
    Disagreement(#[from] Disagreement),
    #[error(
        "a loop with a collective in it goes on for as long as a word is not zero, and the ranks may not see the \
         same word: an all-reduce must be the last to write it, before the loop and in each turn"
    )]
    OwnWord,
    #[error(transparent)]
    Image(#[from] FfiError),
    #[error("kernel ABI: {0}")]
    Abi(String),
    #[error("{0}")]
    Launch(AbiError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Violation(#[from] Violation),
    #[error("a value belongs to another step, or to a loop that has ended")]
    OutOfScope,
    #[error(
        "{0} cannot be an argument of the step, whose address changes: copy it to workspace first"
    )]
    ArgumentIn(&'static str),
    #[error("an argument of a step is named before or after its loops, not in one")]
    ArgumentOfLoop,
    #[error("a step takes {expected} arguments, not {got}")]
    Arguments { expected: usize, got: usize },
    #[error("argument {index} of a step is {expected:?}, not {got:?}")]
    Argument {
        index: usize,
        expected: BufferContract,
        got: BufferContract,
    },
    #[error("CUDA could not make the graph of this step when it first ran")]
    Unbuilt,
    #[error("a step's loop was left unfinished")]
    UnfinishedLoop,
    #[error("a copy from {from:?} to {to:?}: the types or shapes differ")]
    Copy {
        from: BufferContract,
        to: BufferContract,
    },
    #[error("launch buffers: {0}")]
    Buffers(String),
    #[error("a transfer to or from the host on channel {channel}: {why}")]
    Transfer { channel: i64, why: String },
    #[error("external call failed: {message}")]
    External { code: i32, message: String },
    #[error("{len} bytes from byte {at} are not all inside {bytes}")]
    Outside { at: usize, len: usize, bytes: usize },
    #[error("a {target} kernel cannot run on a device of compute capability {}.{}", .device.0, .device.1)]
    Target {
        target: TargetSm,
        device: (i32, i32),
    },
    #[error("no {dtype:?} buffer has shape {dims:?}: it needs one to four nonzero dimensions")]
    Shape { dtype: BufferDType, dims: Vec<u64> },
    #[error("a {dtype:?} buffer of shape {dims:?} takes {expected} bytes, not {got}")]
    Bytes {
        dtype: BufferDType,
        dims: Vec<u64>,
        expected: usize,
        got: usize,
    },
    #[error("a {dtype:?} buffer at {address:#x} is not aligned to its elements")]
    Misaligned { dtype: BufferDType, address: u64 },
    #[error("{dtype:?} elements are {expected} bytes wide, the host type is {got}")]
    HostType {
        dtype: BufferDType,
        expected: usize,
        got: usize,
    },
}

pub(crate) const INVALID_CONTEXT: DriverError =
    DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT);

pub(crate) fn oom(err: DriverError, device: i32, bytes: u64, host: bool) -> RuntimeError {
    if err == DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY) {
        RuntimeError::OutOfMemory { device, bytes, host }
    } else {
        RuntimeError::Driver(err)
    }
}

impl From<AbiError> for RuntimeError {
    fn from(error: AbiError) -> Self {
        Self::Launch(error)
    }
}
