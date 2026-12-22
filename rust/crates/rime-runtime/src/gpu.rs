use std::ffi::{c_int, c_void};
use std::sync::Arc;

use cuda_core::bytemuck::NoUninit;
use cuda_core::{
    Context, DeviceAllocation, ForeignOwner, MemPool, RawDeviceBuffer, malloc_from_pool_async, sys,
};
use rime_ptx::codegen::tma::BufferDType;

use crate::error::INVALID_CONTEXT;
use crate::owned::Owned;
use crate::retire::{RawStream, Retired, Retirement};
use crate::tensor::contract;
use crate::{Graph, RuntimeError, Step, Stream, Tensor};

/// A CUDA device: its context, the memory pool [`Tensor`]s are allocated from, and a thread that lets go of
/// what was dropped before the device was done with it.
#[derive(Clone, Debug)]
pub struct Gpu {
    context: Arc<Context>,
    pool: Arc<Owned<Arc<MemPool>>>,
    retirement: Retirement,
}

impl Gpu {
    /// The device `ordinal`, through the primary context every CUDA library in the process shares.
    pub fn open(ordinal: usize) -> Result<Self, RuntimeError> {
        Self::with_context(Context::new(ordinal)?)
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
        let pool = Arc::new(Owned::new(context.clone(), context.new_mem_pool()?));
        // A pool returns its free memory to the driver at every synchronize unless told to keep it.
        pool.set_release_threshold(u64::MAX)?;
        let retirement = Retirement::start().map_err(RuntimeError::Thread)?;
        Ok(Self {
            context,
            pool,
            retirement,
        })
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    /// The pool behind [`zeros`](Self::zeros) and [`from_host`](Self::from_host). It keeps what is
    /// freed; lower its release threshold to share the device with another allocator.
    pub fn pool(&self) -> &MemPool {
        &self.pool
    }

    pub fn stream(&self) -> Result<Stream, RuntimeError> {
        Ok(Stream::new(self.context.new_stream()?, &self.retirement))
    }

    /// Another runtime's stream, used in place: work put on it here runs in order with that
    /// runtime's own. `owner` is kept until nothing here needs it and the stream has been idle.
    ///
    /// # Safety
    /// - `stream` must be a stream of this device's context, live while `owner` is, and the same
    ///   stream on every thread, so not `CU_STREAM_PER_THREAD`.
    /// - While a call here uses it, nothing else may put work on it.
    /// - It must not record a graph until `owner` is released. Memory allocated on the stream is
    ///   freed on it, from another thread, some time after its last use.
    pub unsafe fn borrow_stream(
        &self,
        stream: *mut c_void,
        owner: Arc<dyn ForeignOwner>,
    ) -> Stream {
        // SAFETY: the caller's promise covers this function's.
        let raw = unsafe { cuda_core::Stream::borrow_with_owner(stream, &self.context, owner) };
        Stream::new(raw, &self.retirement)
    }

    /// Plans `step` and builds the graph that runs it. Its workspace is allocated on `stream`, and
    /// nothing of the step runs yet: see [`Stream::replay`].
    pub fn compile(&self, stream: &mut Stream, step: Step) -> Result<Graph, RuntimeError> {
        Graph::compile(self, stream, step)
    }

    /// A tensor of zeros, ready for work on `stream`.
    pub fn zeros(
        &self,
        stream: &mut Stream,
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
        stream: &mut Stream,
        dtype: BufferDType,
        dims: &[u64],
        data: &[T],
    ) -> Result<Tensor, RuntimeError> {
        let tensor = self.allocate(stream, dtype, dims)?;
        tensor.write(stream, data)?;
        Ok(tensor)
    }

    /// Memory `stream` has yet to allocate. The caller writes it on `stream` before anyone sees it,
    /// and that submission keeps other streams off it until then.
    fn allocate(
        &self,
        stream: &mut Stream,
        dtype: BufferDType,
        dims: &[u64],
    ) -> Result<Tensor, RuntimeError> {
        let (contract, bytes) = contract(dtype, dims)?;
        let stream = stream.raw();
        if stream.context() != &self.context {
            return Err(INVALID_CONTEXT.into());
        }
        // SAFETY: `stream` and the pool are live and belong to the same context.
        let address = unsafe { malloc_from_pool_async(bytes, &self.pool, stream) }?;
        let memory = Arc::new(PoolMemory {
            address,
            bytes,
            stream: stream.clone(),
        });
        Tensor::new(contract, RawDeviceBuffer::foreign(memory, bytes))
    }
}

/// Memory allocated on `stream`, and freed on it.
struct PoolMemory {
    address: sys::CUdeviceptr,
    bytes: usize,
    stream: Arc<RawStream>,
}

// SAFETY: it owns `bytes` bytes at `address`, of the stream's context, until it is dropped.
unsafe impl DeviceAllocation for PoolMemory {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.address
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<Context> {
        self.stream.context().clone()
    }
}

impl Drop for PoolMemory {
    fn drop(&mut self) {
        self.stream
            .retirement()
            .take(Retired::Memory(self.address, self.stream.clone()));
    }
}
