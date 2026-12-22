use cuda_async::error::DeviceError;
use cuda_core::{DriverError, sys};
use rime_facts::TargetSm;
use rime_ffi::FfiError;
use rime_ptx::codegen::abi::AbiError;
use rime_ptx::codegen::tma::BufferDType;

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Device(#[from] DeviceError),
    #[error(transparent)]
    Image(#[from] FfiError),
    #[error("kernel ABI: {0}")]
    Abi(String),
    #[error("{0}")]
    Launch(AbiError),
    #[error("launch buffers: {0}")]
    Aliasing(String),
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

impl RuntimeError {
    pub(crate) fn invalid_context() -> Self {
        DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT).into()
    }
}

impl From<DriverError> for RuntimeError {
    fn from(error: DriverError) -> Self {
        Self::Device(error.into())
    }
}

impl From<AbiError> for RuntimeError {
    fn from(error: AbiError) -> Self {
        Self::Launch(error)
    }
}
