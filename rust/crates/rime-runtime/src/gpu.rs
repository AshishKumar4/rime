use std::ffi::{c_int, c_void};
use std::sync::Arc;

use cuda_async::device_context::with_device;
use cuda_core::bytemuck::NoUninit;
use cuda_core::{
    Context, DriverError, ForeignOwner, MemPool, RawDeviceBuffer, Stream, malloc_from_pool_async,
    sys,
};
use rime_ptx::codegen::tma::BufferDType;

use crate::RuntimeError;
use crate::tensor::{Tensor, contract};

/// A CUDA device: its context, and the memory pool [`Tensor`]s are allocated from.
#[derive(Clone, Debug)]
pub struct Gpu {
    context: Arc<Context>,
    pool: Arc<MemPool>,
}

impl Gpu {
    /// The device `ordinal`, through the primary context every CUDA library in the process shares.
    pub fn open(ordinal: usize) -> Result<Self, RuntimeError> {
        Self::with_context(with_device(ordinal, Arc::clone)?)
    }

    /// Another runtime's context, used in place. `owner` is kept until nothing here needs it.
    ///
    /// # Safety
    /// `context` must be a live CUDA context on `device`, which is device `ordinal`, and must stay
    /// live while `owner` does.
    pub unsafe fn borrow(
        context: *mut c_void,
        device: c_int,
        ordinal: usize,
        owner: Arc<dyn ForeignOwner>,
    ) -> Result<Self, RuntimeError> {
        // SAFETY: the caller's promise is this function's own.
        Self::with_context(unsafe { Context::borrow_with_owner(context, device, ordinal, owner) })
    }

    fn with_context(context: Arc<Context>) -> Result<Self, RuntimeError> {
        let pool = context.new_mem_pool()?;
        // A pool returns its free memory to the driver at every synchronize unless told to keep it.
        pool.set_release_threshold(u64::MAX)?;
        Ok(Self { context, pool })
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    /// The pool behind [`zeros`](Self::zeros) and [`from_host`](Self::from_host). It keeps what is
    /// freed; lower its release threshold to share the device with another allocator.
    pub fn pool(&self) -> &Arc<MemPool> {
        &self.pool
    }

    pub fn stream(&self) -> Result<Arc<Stream>, RuntimeError> {
        Ok(self.context.new_stream()?)
    }

    /// Another runtime's stream, used in place: work put on it here runs in order with that
    /// runtime's own. `owner` is kept until nothing here needs it.
    ///
    /// # Safety
    /// `stream` must be a live stream of this device's context, and must stay live while `owner`
    /// does.
    pub unsafe fn borrow_stream(
        &self,
        stream: *mut c_void,
        owner: Arc<dyn ForeignOwner>,
    ) -> Arc<Stream> {
        // SAFETY: the caller's promise is this function's own.
        unsafe { Stream::borrow_with_owner(stream, &self.context, owner) }
    }

    /// A tensor of zeros, ready for work on `stream`. Another stream can use it once `stream` has
    /// reached this point; before that its launch fails with `CUDA_ERROR_NOT_READY`.
    pub fn zeros(
        &self,
        stream: &Arc<Stream>,
        dtype: BufferDType,
        dims: &[u64],
    ) -> Result<Tensor, RuntimeError> {
        let tensor = self.allocate(stream, dtype, dims)?;
        tensor.zero(stream)?;
        Ok(tensor)
    }

    /// A tensor holding a copy of `data`, which must be exactly its size.
    pub fn from_host<T: NoUninit>(
        &self,
        stream: &Arc<Stream>,
        dtype: BufferDType,
        dims: &[u64],
        data: &[T],
    ) -> Result<Tensor, RuntimeError> {
        let tensor = self.allocate(stream, dtype, dims)?;
        tensor.write(stream, data)?;
        Ok(tensor)
    }

    /// Memory `stream` has yet to allocate. The caller writes it on `stream` before it is seen, and
    /// that write's lease keeps other streams off it until then.
    fn allocate(
        &self,
        stream: &Arc<Stream>,
        dtype: BufferDType,
        dims: &[u64],
    ) -> Result<Tensor, RuntimeError> {
        let (contract, bytes) = contract(dtype, dims)?;
        if stream.context() != &self.context {
            return Err(DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT).into());
        }
        // SAFETY: `stream` and the pool are live and belong to the same context.
        let address = unsafe { malloc_from_pool_async(bytes, &self.pool, stream) }?;
        // SAFETY: `address` is that allocation, owned by nothing else, made in order on `stream`.
        let storage =
            unsafe { RawDeviceBuffer::from_raw_parts_async(address, bytes, stream.clone()) };
        Tensor::new(contract, storage)
    }
}
