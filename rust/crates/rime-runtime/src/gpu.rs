use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use cuda_core::bytemuck::{NoUninit, cast_slice};
use cuda_core::{
    Context, DeviceAllocation, DriverError, Event, ForeignOwner, IntoResult, MemPool,
    RawDeviceBuffer, malloc_from_pool_async, sys,
};
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

use crate::communicator::Network;
use crate::error::{INVALID_CONTEXT, oom};
use crate::owned::Owned;
use crate::retire::{RawStream, Retired, Retirement};
use crate::tensor::{check_bytes, check_host_type, contract};
pub use crate::workspace::WorkspaceMemory;
use crate::workspace::{MemoryTracker, Workspace};
use crate::{Communicator, CommunicatorId, Graph, RuntimeError, Step, Stream, Tensor};

/// CUDA driver version that introduced `CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE` (CUDA 12.9).
pub const CHILD_GRAPH_MOVE_CUDA_VERSION: i32 = 12_090;

/// Returns the live CUDA driver version (`major * 1000 + minor * 10`, e.g. `13000` for CUDA 13.0),
/// cached once after the first successful query.
pub fn driver_version() -> Result<i32, DriverError> {
    static VERSION: OnceLock<i32> = OnceLock::new();
    if let Some(&version) = VERSION.get() {
        return Ok(version);
    }
    let mut version: c_int = 0;
    // SAFETY: `version` is a valid out-pointer for `cuDriverGetVersion`.
    unsafe { sys::cuDriverGetVersion(&mut version) }.result()?;
    let _ = VERSION.set(version);
    Ok(version)
}

/// A CUDA device: its context, the memory pool [`Tensor`]s are allocated from, and a thread that lets go of
/// what was dropped before the device was done with it.
///
/// Clones are one `Gpu`. Open a device once: of two, neither knows of the other's collectives, which a device
/// must run one at a time.
#[derive(Clone, Debug)]
pub struct Gpu {
    context: Arc<Context>,
    pub(crate) pool: Arc<Pool>,
    kept: Arc<Kept>,
    retirement: Retirement,
    network: Arc<Network>,
    /// The workspace its graphs share, where whoever runs them runs them one at a time: see
    /// [`share_workspace`](Self::share_workspace).
    workspace: Arc<Mutex<Option<Arc<Workspace>>>>,
    tracker: Arc<MemoryTracker>,
    transfers: Arc<Transfers>,
    events: Arc<EventPool>,
    /// Dedicated never-submitted stream identity for CPU reads of `Space::PinnedHost` tensors,
    /// distinct from every user stream so read leases exclude all GPU writers (same or other stream).
    host_read: Arc<Mutex<Option<Arc<cuda_core::Stream>>>>,
}

/// Peer access belongs to a pool, even if another GPU handle in the
/// same CUDA context builds the graph that receives into it.
#[derive(Debug)]
pub(crate) struct Pool {
    raw: Arc<Owned<Arc<MemPool>>>,
    peers: Mutex<HashMap<sys::CUdevice, bool>>,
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
        let network = Arc::default();
        let kept = Arc::new(Kept::new(RawStream::new(context.new_stream()?, retirement.clone())));
        Ok(Self {
            context,
            pool: Arc::new(Pool { raw: pool, peers: Mutex::default() }),
            kept,
            retirement,
            network,
            workspace: Arc::default(),
            tracker: Arc::default(),
            transfers: Arc::default(),
            events: Arc::default(),
            host_read: Arc::default(),
        })
    }

    fn host_read_stream(&self) -> Result<Arc<cuda_core::Stream>, RuntimeError> {
        let mut slot = self.host_read.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(stream) = slot.as_ref() {
            return Ok(Arc::clone(stream));
        }
        let stream = self.context.new_stream()?;
        *slot = Some(Arc::clone(&stream));
        Ok(stream)
    }

    /// Has the graphs compiled after this share one workspace, as large as the largest of them needs, which grows and
    /// shrinks at the same addresses as they come and go, in place of one each that each holds for as long as it is
    /// there. Graphs with host transfers have private storage so their callbacks may run other graphs.
    /// Run the sharing graphs one at a time, on one stream.
    pub fn share_workspace(&self) -> Result<(), RuntimeError> {
        let mut shared = self.workspace.lock().unwrap_or_else(PoisonError::into_inner);
        if shared.is_none() {
            let pool = (Arc::clone(&self.pool.raw), Arc::clone(&self.kept), Arc::clone(&self.tracker));
            *shared = Some(Arc::new(Workspace::new(&self.context, self.total_memory()?, pool)?));
        }
        Ok(())
    }

    /// The workspace its graphs share, if they do.
    pub(crate) fn shared_workspace(&self) -> Option<Arc<Workspace>> {
        self.workspace.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub(crate) fn tracker(&self) -> &Arc<MemoryTracker> {
        &self.tracker
    }

    /// Physical workspace outside the pool, counting every live collective allocation once.
    pub fn workspace_bytes(&self) -> Option<u64> {
        self.shared_workspace().map(|_| self.tracker.snapshot().mapped)
    }

    /// Live and high-water byte snapshot across pool tensors and physical workspaces.
    pub fn workspace_memory(&self) -> WorkspaceMemory {
        self.tracker.snapshot()
    }

    /// Whether this device uses a shared VMM workspace outside `cuMemPool`.
    pub fn has_shared_workspace(&self) -> bool {
        self.shared_workspace().is_some()
    }

    /// Releases idle physical workspace pages not held by any in-flight execution back to the driver.
    pub fn trim_workspace(&self) -> Result<bool, RuntimeError> {
        Ok(self.shared_workspace().map_or(Ok(false), |workspace| workspace.trim())?)
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    /// The bytes of the device's memory that nothing holds now, this process or another.
    pub fn free_memory(&self) -> Result<u64, RuntimeError> {
        self.context.bind_to_thread()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: the context is current on this thread, and both pointers are to values that outlive the call.
        unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total).result()? };
        Ok(free as u64)
    }

    /// The bytes of memory the device has. That is all of them and not what is free, so that what goes by it is the same
    /// whatever else runs there; what the driver and other programs keep is for the caller to take off.
    pub fn total_memory(&self) -> Result<u64, RuntimeError> {
        self.context.bind_to_thread()?;
        let (mut device, mut bytes) = (0, 0);
        // SAFETY: the context is current on this thread, and both pointers are to values that outlive the calls.
        unsafe {
            sys::cuCtxGetDevice(&mut device).result()?;
            sys::cuDeviceTotalMem_v2(&mut bytes, device).result()?;
        }
        Ok(bytes as u64)
    }

    /// The bytes of the device's second-level cache, as its driver says.
    pub fn l2_bytes(&self) -> Result<u64, RuntimeError> {
        let mut bytes = 0;
        let attribute = sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE;
        // SAFETY: the driver writes one integer, of the device the context is of.
        unsafe { sys::cuDeviceGetAttribute(&mut bytes, attribute, self.context.cu_device()) }.result()?;
        Ok(u64::from(bytes.unsigned_abs()))
    }

    /// The device's compute capability `(major, minor)`.
    pub(crate) fn compute_capability(&self) -> Result<(i32, i32), DriverError> {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: the driver writes one integer per attribute for the context's device.
        unsafe {
            sys::cuDeviceGetAttribute(
                &mut major,
                sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                self.context.cu_device(),
            )
            .result()?;
            sys::cuDeviceGetAttribute(
                &mut minor,
                sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                self.context.cu_device(),
            )
            .result()?;
        }
        Ok((major, minor))
    }

    /// The pool behind [`zeros`](Self::zeros) and [`from_host`](Self::from_host). It keeps what is
    /// freed; lower its release threshold to share the device with another allocator.
    pub fn pool(&self) -> &MemPool {
        &self.pool.raw
    }

    pub fn stream(&self) -> Result<Stream, RuntimeError> {
        Ok(Stream::new(self.context.new_stream()?, &self.retirement, &self.transfers, &self.events))
    }

    /// Another runtime's stream, used in place: work put on it here runs in order with that
    /// runtime's own. `owner` is kept until nothing here needs it and the stream has been idle.
    ///
    /// # Safety
    /// - `stream` must be a stream of this device's context, live while `owner` is, and the same
    ///   stream on every thread, so not `CU_STREAM_PER_THREAD`.
    /// - While a call here uses it, nothing else may put work on it.
    /// - It must not record a graph until `owner` is released. Memory allocated on the stream is
    ///   kept for any stream's tensors after its last use, and freed on a stream of the device's own.
    pub unsafe fn borrow_stream(
        &self,
        stream: *mut c_void,
        owner: Arc<dyn ForeignOwner>,
    ) -> Stream {
        // SAFETY: the caller's promise covers this function's.
        let raw = unsafe { cuda_core::Stream::borrow_with_owner(stream, &self.context, owner) };
        Stream::new(raw, &self.retirement, &self.transfers, &self.events)
    }

    /// Joins the communicator `id` once every one of `ranks` has. `ranks` are its ranks in its own order, by
    /// the numbers all ranks of the job know each other by, and `rank` is this process's.
    ///
    /// This waits for the others, which must give the same `ranks` in the same order. Ranks that have several
    /// communicators to join must do so in the same order, each with an id of its own.
    ///
    /// Each device needs a rank with a thread and a [`Gpu`] of its own. NCCL uses the device's primary context,
    /// which is what [`open`](Self::open) gives.
    pub fn join(
        &self,
        id: &CommunicatorId,
        ranks: &[usize],
        rank: usize,
    ) -> Result<Communicator, RuntimeError> {
        Communicator::join(&self.context, &self.network, id, ranks, rank, None)
    }

    /// Join a distributed communicator. While NCCL is starting, a
    /// process failure can interrupt the join through `stop`. Once joined,
    /// the caller also aborts each live communicator on failure.
    pub fn join_cancellable(
        &self, id: &CommunicatorId, ranks: &[usize], rank: usize, stop: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Communicator, RuntimeError> {
        Communicator::join(&self.context, &self.network, id, ranks, rank, Some(stop))
    }

    /// Another runtime's NCCL communicator, used in place. `name` tells it from others of the same `ranks`, to
    /// all of them. `ranks` are as for [`join`](Self::join). `owner` is kept until nothing here needs it.
    ///
    /// # Safety
    /// - `communicator` must be an `ncclComm_t` of this device, live while `owner` is.
    /// - Nothing else may call NCCL with it during a call here.
    /// - It must allow graphs (`graphUsageMode`), and what else runs on it must be done before a graph that
    ///   uses it is replayed, and start after.
    pub unsafe fn borrow_communicator(
        &self,
        communicator: *mut c_void,
        name: u64,
        ranks: &[usize],
        owner: Arc<dyn ForeignOwner>,
    ) -> Result<Communicator, RuntimeError> {
        // SAFETY: the caller's promise covers this function's.
        unsafe {
            Communicator::borrow(
                &self.context,
                &self.network,
                communicator,
                name,
                ranks,
                owner,
            )
        }
    }

    pub(crate) fn network(&self) -> &Arc<Network> {
        &self.network
    }

    /// Plans `step` and builds the graph that runs it. Its workspace is allocated on `stream`, and
    /// nothing of the step runs yet: see [`Stream::replay`].
    ///
    /// A step with a [`collective`](Step::collective) needs [`compile_among`](Self::compile_among).
    pub fn compile(&self, stream: &mut Stream, step: Step) -> Result<Graph, RuntimeError> {
        Graph::compile(self, stream, step, None)
    }

    /// As [`compile`](Self::compile), for a step that ranks run together, each with a step of its own. All
    /// ranks of the job must call this, those whose step has no collective too.
    ///
    /// Every rank first learns what collectives the others will run, and [`rime_graph::agree`] finds whether they
    /// fit together. Where they do not, or where a rank has failed by itself until then, every rank gets an
    /// error and none waits for another. Once they agree, each has NCCL make its collectives ready, in which
    /// they wait for each other. A rank on which CUDA or NCCL then fails, or `exchange`, tells the others if it
    /// can, but some may wait in NCCL for good. The graph of a step with arguments is built only at its first replay,
    /// so what fails there is not told.
    ///
    /// `exchange` gives some bytes to every other rank and returns what each rank gave, by its number, its own
    /// included. The rounds cover schedule agreement, peer mapping and graph construction.
    ///
    /// Ranks that replay graphs they compiled together must replay them in the same order.
    pub fn compile_among(
        &self,
        stream: &mut Stream,
        step: Step,
        mut exchange: impl FnMut(&[u8]) -> std::io::Result<Vec<Vec<u8>>>,
    ) -> Result<Graph, RuntimeError> {
        Graph::compile(self, stream, step, Some(&mut exchange))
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

    /// A tensor whose bytes are whatever the memory held, for work on `stream` that writes all of them before anything
    /// reads them.
    pub fn uninitialized(
        &self,
        stream: &mut Stream,
        dtype: BufferDType,
        dims: &[u64],
    ) -> Result<Tensor, RuntimeError> {
        self.allocate(stream, dtype, dims)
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

    /// What the pool of [`zeros`](Self::zeros) holds of the device's memory: what tensors let go of and are kept for
    /// the next of their size to have is not theirs.
    pub fn pool_held(&self) -> Result<PoolHeld, RuntimeError> {
        self.context.bind_to_thread()?;
        let attribute = |attribute| -> Result<u64, RuntimeError> {
            let mut value = 0u64;
            // SAFETY: the pool is live, and of these attributes the driver writes one 64-bit integer.
            unsafe { sys::cuMemPoolGetAttribute(self.pool().cu_pool(), attribute, (&raw mut value).cast()) }.result()?;
            Ok(value)
        };
        let tracked = self.tracker.snapshot();
        Ok(PoolHeld {
            used: tracked.pool_live,
            used_most: tracked.peak_pool,
            reserved: attribute(sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
            reserved_most: attribute(sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?,
        })
    }

    /// Resets peak memory statistics to current live bytes across pool tensors and workspaces.
    pub fn clear_memory_stats(&self) -> Result<(), RuntimeError> {
        self.tracker.clear_peaks();
        self.context.bind_to_thread()?;
        let mut zero = 0u64;
        for attr in [
            sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
            sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_USED_MEM_HIGH,
        ] {
            // SAFETY: the pool is live and resetting high-water attributes takes a pointer to zero `u64`.
            unsafe { sys::cuMemPoolSetAttribute(self.pool().cu_pool(), attr, (&raw mut zero).cast()) }.result()?;
        }
        Ok(())
    }

    fn make_pinned_tensor(&self, contract: BufferContract, bytes: usize, memory: Arc<PinnedMemory>) -> Result<Tensor, RuntimeError> {
        let host = memory.host.cast::<u8>();
        let reader = self.host_read_stream()?;
        let mut tensor = Tensor::new(contract, RawDeviceBuffer::foreign(memory, bytes))?;
        tensor.set_host(host, reader);
        tensor.portable = true;
        Ok(tensor)
    }

    /// A tensor of zeros in the host's memory, pinned and mapped into the device's addresses, which its kernels and
    /// copies reach as they do its own (CUDA's unified addressing).
    pub fn pinned(&self, dtype: BufferDType, dims: &[u64]) -> Result<Tensor, RuntimeError> {
        let (contract, bytes) = contract(dtype, dims)?;
        let memory = Self::pinned_memory(&self.context, bytes, Weak::new(), true)?;
        self.make_pinned_tensor(contract, bytes, memory)
    }

    /// A tensor in pinned, device-mapped host memory initialized directly from `data` on the CPU
    /// without allocating a second staging buffer or enqueuing a stream copy.
    pub fn pinned_from_host<T: NoUninit>(
        &self,
        dtype: BufferDType,
        dims: &[u64],
        data: &[T],
    ) -> Result<Tensor, RuntimeError> {
        check_host_type::<T>(dtype)?;
        let (contract, bytes) = contract(dtype, dims)?;
        check_bytes(contract, bytes, size_of_val(data))?;
        let memory = Self::pinned_memory(&self.context, bytes, Weak::new(), false)?;
        let src = cast_slice(data);
        // SAFETY: `memory` is freshly allocated with `bytes == src.len()` bytes and not yet shared.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), memory.host.cast::<u8>(), bytes) };
        self.make_pinned_tensor(contract, bytes, memory)
    }

    /// `bytes` bytes of the host's memory that copies from the device's go to, and the host reads: see [`Staging`].
    pub fn staging(&self, bytes: usize) -> Result<Staging, RuntimeError> {
        Staging::new(&self.context, bytes, Weak::new())
    }

    /// Take a pinned DMA buffer. It returns to the pool when the last
    /// submission using it completes, even for a cross-context handoff.
    pub fn transfer_staging(&self, bytes: usize) -> Result<Staging, RuntimeError> {
        self.transfers.take(&self.context, bytes)
    }

    /// Whether this GPU can write the other GPU's mapped allocations.
    pub fn can_write(&self, other: &Gpu) -> Result<bool, RuntimeError> {
        Self::access(self.context.cu_device(), other.context.cu_device())
    }

    fn access(writer: sys::CUdevice, owner: sys::CUdevice) -> Result<bool, RuntimeError> {
        let mut can = 0;
        // SAFETY: both device IDs came from CUDA, which writes one integer.
        unsafe { sys::cuDeviceCanAccessPeer(&mut can, writer, owner) }.result()?;
        Ok(can != 0)
    }

    /// Enable a directional peer mapping once per device pair. The device
    /// issuing the stores, rather than the one owning the memory, must
    /// reach the other device.
    pub(crate) fn expose_to(&self, pool: &Pool, peer: sys::CUdevice) -> Result<bool, RuntimeError> {
        let mut peers = pool.peers.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&enabled) = peers.get(&peer) {
            return Ok(enabled);
        }
        let can = Self::access(peer, self.context.cu_device())?;
        if can {
            self.map_pool(pool, peer)?;
        }
        peers.insert(peer, can);
        Ok(can)
    }

    /// Duplicate on this device without a host wait. Issue the peer copy
    /// on the source stream, after allocation and before later writes to
    /// the source. The destination stream waits for the transfer. The
    /// destination is private until both dependencies have been recorded.
    /// `to_host` requests a portable pinned destination on this device.
    pub fn from_peer(
        &self,
        target: &mut Stream,
        source: &mut Stream,
        value: &Tensor,
        to_host: bool,
    ) -> Result<Tensor, RuntimeError> {
        let from = value.storage();
        let origin = from.context();
        let bytes = from.len_bytes();
        let contract = value.contract();
        let dims = &contract.dims[..contract.rank as usize];
        let tensor = if to_host {
            self.pinned(contract.dtype, dims)?
        } else {
            self.allocate(target, contract.dtype, dims)?
        };
        let to = tensor.storage();
        if value.portable && !to_host {
            // The source is already portable. The destination engine
            // pulls it directly, including across a PCIe-only pair. Its
            // submission holds both leases. Future writes on the source
            // stream must wait until the DMA has consumed the old bytes.
            let read = from.acquire(source.raw(), false, false)?;
            target.after(&source.mark()?)?;
            let sent = target.submit(&self.context, [(to, true)], read, |raw| {
                // SAFETY: the mapped source and fresh destination cover
                // the same span and are retained through completion.
                unsafe { sys::cuMemcpyDtoDAsync_v2(to.cu_deviceptr(), from.cu_deviceptr(), bytes, raw.cu_stream()) }.result()
            });
            source.join_transfer(target, sent)?;
        } else if to_host || self.expose_to(&self.pool, origin.cu_device())? {
            source.after(&target.mark()?)?;
            source.submit(origin, [(from, false)], to.clone(), |raw| {
                // SAFETY: source owns the read and retains the fresh destination
                // through completion. The allocation marker precedes the DMA.
                // Pinned allocations are portable across all CUDA contexts.
                unsafe {
                    if to_host {
                        sys::cuMemcpyDtoDAsync_v2(to.cu_deviceptr(), from.cu_deviceptr(), bytes, raw.cu_stream())
                    } else {
                        sys::cuMemcpyPeerAsync(
                            to.cu_deviceptr(), self.context.cu_ctx(), from.cu_deviceptr(), origin.cu_ctx(),
                            bytes, raw.cu_stream(),
                        )
                    }
                }.result()
            })?;
            let copied = source.mark()?;
            target.submit(&self.context, [(to, true)], (), |raw| {
                copied.enqueue(raw)
            })?;
        } else {
            // No peer fabric: the two DMA engines hand off a portable
            // pinned allocation through a cross-context event.
            let staging = self.transfer_staging(bytes)?;
            // A mapped host allocation is portable. The receiving context
            // owns its cache, while this DMA runs in the sending context.
            source.submit(origin, [(from, false)], staging.memory.clone(), |raw| {
                // SAFETY: both regions hold these bytes and the submission
                // keeps the two allocations for the duration of the copy.
                unsafe { sys::cuMemcpyDtoHAsync_v2(staging.host(), from.cu_deviceptr(), bytes, raw.cu_stream()) }.result()
            })?;
            target.after(&source.mark()?)?;
            staging.copy_to(target, &tensor)?;
        }
        Ok(tensor)
    }

    fn map_pool(&self, pool: &Pool, device: sys::CUdevice) -> Result<(), RuntimeError> {
        self.context.bind_to_thread()?;
        // SAFETY: all of a CUmemAccessDesc's bytes zero are one, then filled in.
        let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        access.location.type_ = sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE;
        sys::set_mem_location_id(&mut access.location, device);
        access.flags = sys::CUmemAccess_flags_enum_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        // SAFETY: the live pool is current and the description outlives the call.
        unsafe { sys::cuMemPoolSetAccess(pool.raw.cu_pool(), &access, 1) }.result()?;
        Ok(())
    }

    /// Allocates a fresh portable, device-mapped pinned host buffer via `cuMemHostAlloc`.
    fn alloc_pinned_memory(
        context: &Arc<Context>,
        bytes: usize,
        pool: Weak<Transfers>,
        zero: bool,
    ) -> Result<Arc<PinnedMemory>, RuntimeError> {
        context.bind_to_thread()?;
        let mut memory = PinnedMemory {
            host: std::ptr::null_mut(),
            address: 0,
            bytes,
            context: context.clone(),
            pool: Weak::new(),
        };
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
        // SAFETY: the context is current, and the driver writes one pointer.
        unsafe { sys::cuMemHostAlloc(&mut memory.host, bytes, flags) }
            .result()
            .map_err(|err| oom(err, context.cu_device(), bytes as u64, true))?;
        // SAFETY: the driver gave `bytes` bytes there, mapped, which nothing else has yet.
        unsafe {
            if zero {
                std::ptr::write_bytes(memory.host.cast::<u8>(), 0, bytes);
            }
            sys::cuMemHostGetDevicePointer_v2(&mut memory.address, memory.host, 0).result()?;
        }
        memory.pool = pool;
        Ok(Arc::new(memory))
    }

    /// Ordinary pinned tensors and control words start at zero (`zero == true`). Transfer
    /// scratch and `pinned_from_host` overwrite all bytes before being read.
    fn pinned_memory(
        context: &Arc<Context>,
        bytes: usize,
        pool: Weak<Transfers>,
        zero: bool,
    ) -> Result<Arc<PinnedMemory>, RuntimeError> {
        if let Some(cache) = pool.upgrade()
            && let Some(cached) = cache.take_cached_or_idle_slab(bytes..=usize::MAX, context, pool.clone())
        {
            return Ok(cached);
        }
        Self::alloc_pinned_memory(context, bytes, pool, zero)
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
        if stream.raw().context() != &self.context {
            return Err(INVALID_CONTEXT.into());
        }
        let address = match self.kept.take(bytes) {
            Some(address) => address,
            None => {
                let raw = stream.raw_for_enqueue();
                // SAFETY: `raw` and the pool are live and belong to the same context.
                let asked = || unsafe { malloc_from_pool_async(bytes, &self.pool.raw, raw) };
                let reclaim = || -> Result<bool, DriverError> {
                    let pool = self.kept.free()?;
                    let ws = self.shared_workspace().map_or(Ok(false), |workspace| workspace.trim())?;
                    Ok(pool || ws)
                };
                match asked() {
                    // Reclaim both deferred pool frees and idle workspace pages before failing OOM.
                    Err(DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY)) if reclaim()? => asked(),
                    asked => asked,
                }
                .map_err(|err| oom(err, self.context.cu_device(), bytes as u64, false))?
            }
        };
        self.tracker.add_pool(bytes as u64);
        let memory = Arc::new(PoolMemory {
            address,
            bytes,
            context: self.context.clone(),
            kept: Arc::clone(&self.kept),
            tracker: Arc::clone(&self.tracker),
        });
        let mut tensor = Tensor::new(contract, RawDeviceBuffer::foreign(memory, bytes))?;
        tensor.pool = Some(self.pool.clone());
        Ok(tensor)
    }
}

/// Memory of the pool. Let go of, it is kept for the next tensor of its size, which a step's outputs are of as the step
/// before's were, without the pool: CUDA's calls to allocate and free cost more than a launch.
struct PoolMemory {
    address: sys::CUdeviceptr,
    bytes: usize,
    context: Arc<Context>,
    kept: Arc<Kept>,
    tracker: Arc<MemoryTracker>,
}

/// The pool's memory that tensors let go of, by its size, for others to have. A tensor lets go of its memory once all
/// the device's work with it is done, so any stream's work may have it next; and what it keeps goes back to the pool on
/// a stream of its own, where it waits for nothing.
pub(crate) struct Kept {
    held: Mutex<Held>,
    stream: Arc<RawStream>,
}

#[derive(Default)]
struct Held {
    by_size: HashMap<usize, Vec<sys::CUdeviceptr>>,
    bytes: usize,
}

impl std::fmt::Debug for Kept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kept").field("bytes", &self.bytes()).finish_non_exhaustive()
    }
}

impl Kept {
    fn new(stream: Arc<RawStream>) -> Self {
        Self { held: Mutex::default(), stream }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The bytes it keeps.
    fn bytes(&self) -> usize {
        self.lock().bytes
    }

    fn put(&self, bytes: usize, address: sys::CUdeviceptr) {
        let mut held = self.lock();
        held.by_size.entry(bytes).or_default().push(address);
        held.bytes += bytes;
    }

    fn take(&self, bytes: usize) -> Option<sys::CUdeviceptr> {
        let mut held = self.lock();
        let address = held.by_size.get_mut(&bytes)?.pop()?;
        held.bytes -= bytes;
        Some(address)
    }

    /// Gives all it keeps back to the pool, after which the pool may give it to any stream, and says whether there was
    /// any.
    pub(crate) fn free(&self) -> Result<bool, DriverError> {
        let all = std::mem::take(&mut *self.lock());
        if all.bytes == 0 {
            return Ok(false);
        }
        self.stream.context().bind_to_thread()?;
        for address in all.by_size.into_values().flatten() {
            // SAFETY: the stream is live, and the device is done with the memory.
            unsafe { sys::cuMemFreeAsync(address, self.stream.cu_stream()) }.result()?;
        }
        Ok(true)
    }

    /// As [`free`](Self::free), and waits until the pool has it, for what the pool keeps to go back to the device.
    pub(crate) fn free_now(&self) -> Result<(), DriverError> {
        if self.free()? {
            // SAFETY: the stream is live; it has nothing but the frees to wait for.
            unsafe { sys::cuStreamSynchronize(self.stream.cu_stream()) }.result()?;
        }
        Ok(())
    }
}

impl Drop for Kept {
    /// Once no tensor has its memory: the device's thread that lets go of what was dropped frees it.
    fn drop(&mut self) {
        let all = std::mem::take(&mut self.lock().by_size);
        for address in all.into_values().flatten() {
            self.stream.retirement().take(Retired::Memory(address, self.stream.clone()));
        }
    }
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
        self.context.clone()
    }
}

/// What a device's pool holds of its memory, in bytes ([`Gpu::pool_held`]): for tensors now and at most, and in all now
/// and at most, which is theirs and what it keeps of what they let go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolHeld {
    pub used: u64,
    pub used_most: u64,
    pub reserved: u64,
    pub reserved_most: u64,
}

#[derive(Default)]
pub(crate) struct EventPool {
    blocking: Mutex<Vec<Owned<Event>>>,
    non_blocking: Mutex<Vec<Owned<Event>>>,
}

impl std::fmt::Debug for EventPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventPool").finish_non_exhaustive()
    }
}

impl EventPool {
    /// Takes a pooled event (making `context` current) or creates one with `CU_EVENT_DISABLE_TIMING`
    /// and optional `CU_EVENT_BLOCKING_SYNC`.
    pub(crate) fn take(
        self: &Arc<Self>,
        context: &Arc<Context>,
        blocking: bool,
    ) -> Result<PooledEvent, DriverError> {
        let bucket = if blocking { &self.blocking } else { &self.non_blocking };
        let cached = bucket.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let event = match cached {
            Some(event) => {
                context.bind_to_thread()?;
                event
            }
            None => {
                let mut flags = sys::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING;
                if blocking {
                    flags |= sys::CUevent_flags_enum_CU_EVENT_BLOCKING_SYNC;
                }
                Owned::new(context.clone(), context.new_event_with_flags(Some(flags))?)
            }
        };
        Ok(PooledEvent {
            event: Some(event),
            pool: Arc::downgrade(self),
            blocking,
            completed: AtomicBool::new(false),
        })
    }
}

/// A CUDA event recycled into [`EventPool`] on drop only once it is known complete, preventing
/// per-submission `cuEventCreate`/`cuEventDestroy` overhead while never reusing an in-flight handle.
pub(crate) struct PooledEvent {
    event: Option<Owned<Event>>,
    pool: Weak<EventPool>,
    blocking: bool,
    completed: AtomicBool,
}

impl PooledEvent {
    fn raw(&self) -> &Owned<Event> {
        self.event.as_ref().expect("event live until drop")
    }

    pub(crate) fn cu_event(&self) -> sys::CUevent {
        self.raw().cu_event()
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        self.raw().context()
    }

    pub(crate) fn mark_completed(&self) {
        self.completed.store(true, Ordering::Release);
    }

    pub(crate) fn query(&self) -> Result<bool, DriverError> {
        if self.completed.load(Ordering::Acquire) {
            return Ok(true);
        }
        let done = self.raw().query()?;
        if done {
            self.completed.store(true, Ordering::Release);
        }
        Ok(done)
    }

    pub(crate) fn wait(&self) -> Result<(), RuntimeError> {
        // Not through cuda-core, which would take an error the context has yet to report for this call's own.
        // SAFETY: the context is live. Only this thread's current context changes.
        unsafe { sys::cuCtxSetCurrent(self.context().cu_ctx()) }.result()?;
        if self.completed.load(Ordering::Acquire) {
            return Ok(());
        }
        // SAFETY: the event is live.
        unsafe { sys::cuEventSynchronize(self.cu_event()) }.result()?;
        self.completed.store(true, Ordering::Release);
        Ok(())
    }
}

impl Drop for PooledEvent {
    fn drop(&mut self) {
        let Some(event) = self.event.take() else {
            return;
        };
        // Recycle only when the GPU has already reached the event (never hijack an in-flight mark),
        // recording any unexpected driver error on the owning context without consuming `check_err`.
        let done = if self.completed.load(Ordering::Acquire) {
            true
        } else {
            // SAFETY: `event` is a live `CUevent` owned exclusively by this `PooledEvent` during
            // drop, and `cuEventQuery` does not require a current context.
            match unsafe { sys::cuEventQuery(event.cu_event()) } {
                sys::cudaError_enum_CUDA_SUCCESS => true,
                sys::cudaError_enum_CUDA_ERROR_NOT_READY => false,
                other => {
                    event.context().record_err(Err::<(), _>(DriverError(other)));
                    false
                }
            }
        };
        if done && let Some(pool) = self.pool.upgrade() {
            let bucket = if self.blocking { &pool.blocking } else { &pool.non_blocking };
            bucket.lock().unwrap_or_else(PoisonError::into_inner).push(event);
        }
    }
}

/// Cache-line alignment for slices inside a pinned H2D upload slab so concurrent CPU writes
/// and in-flight DMA reads never share a cache line.
const UPLOAD_SLAB_ALIGN: usize = 64;
/// Size of one pinned bump slab for small back-to-back H2D uploads (amortizes `cuMemHostAlloc`
/// across up to 1,024 small uploads without hijacking larger transfer buffers).
const UPLOAD_SLAB_BYTES: usize = 64 * 1024;

#[derive(Default, Debug)]
pub(crate) struct Transfers {
    free: Mutex<BTreeMap<usize, Vec<PinnedMemory>>>,
    slab: Mutex<Option<ActiveSlab>>,
}

#[derive(Debug)]
struct ActiveSlab {
    memory: Arc<PinnedMemory>,
    offset: usize,
}

/// Exclusive sub-slice of a pinned host buffer for one async H2D upload.
pub(crate) struct UploadSlice {
    memory: Arc<PinnedMemory>,
    offset: usize,
    len: usize,
}

impl UploadSlice {
    pub(crate) fn upload(self, stream: &mut Stream, to: &Tensor, data: &[u8]) -> Result<(), RuntimeError> {
        if data.len() != to.storage().len_bytes() || data.len() != self.len {
            return Err(RuntimeError::Outside {
                at: 0,
                len: data.len(),
                bytes: self.len.min(to.storage().len_bytes()),
            });
        }
        // SAFETY: `self.offset + self.len <= self.memory.bytes` and this `UploadSlice` owns
        // `[self.offset, self.offset + self.len)` exclusively on a 64-byte-aligned span disjoint
        // from every other live slice in `self.memory`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.memory.host.cast::<u8>().add(self.offset),
                data.len(),
            );
        }
        copy_slice_to(self.memory, self.offset, stream, to)
    }
}

impl Transfers {
    fn take_cached_in(
        &self,
        range: std::ops::RangeInclusive<usize>,
        pool: Weak<Transfers>,
    ) -> Option<Arc<PinnedMemory>> {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        let (_, buffers) = free.range_mut(range).find(|(_, buffers)| !buffers.is_empty())?;
        let mut buffer = buffers.pop().expect("a nonempty size class");
        buffer.pool = pool;
        Some(Arc::new(buffer))
    }

    /// Reuses a cached buffer from `self.free`, or lends an idle uniquely owned active upload
    /// slab (`Arc::strong_count == 1`) so D2H transfers never pin a duplicate buffer or OOM
    /// while an idle slab sits unused.
    fn take_cached_or_idle_slab(
        &self,
        range: std::ops::RangeInclusive<usize>,
        context: &Arc<Context>,
        pool: Weak<Transfers>,
    ) -> Option<Arc<PinnedMemory>> {
        if let Some(cached) = self.take_cached_in(range.clone(), pool) {
            return Some(cached);
        }
        let mut guard = self.slab.lock().unwrap_or_else(PoisonError::into_inner);
        let can_lend = guard.as_ref().is_some_and(|active| {
            range.contains(&active.memory.bytes)
                && Arc::ptr_eq(&active.memory.context, context)
                && Arc::strong_count(&active.memory) == 1
        });
        can_lend.then(|| guard.take().expect("checked").memory)
    }

    pub(crate) fn take(self: &Arc<Self>, context: &Arc<Context>, bytes: usize) -> Result<Staging, RuntimeError> {
        // Growing requests with one live transfer hold less than twice
        // the largest size class across all smaller classes together.
        let capacity = bytes.checked_next_power_of_two().ok_or(RuntimeError::Shape {
            dtype: BufferDType::U8, dims: vec![bytes as u64],
        })?;
        Staging::new(context, capacity, Arc::downgrade(self))
    }

    /// Acquires an exclusive pinned slice for an H2D upload. Small uploads (`<= 32 KiB`) bump-pack
    /// into a reusable `64 KiB` pinned slab on 64-byte boundaries so bursts of concurrent small
    /// uploads avoid repeated `cuMemHostAlloc` driver calls.
    pub(crate) fn upload_slice(
        self: &Arc<Self>,
        context: &Arc<Context>,
        bytes: usize,
    ) -> Result<UploadSlice, RuntimeError> {
        if bytes == 0 {
            return Err(RuntimeError::Shape { dtype: BufferDType::U8, dims: vec![0] });
        }
        if bytes > UPLOAD_SLAB_BYTES / 2 {
            let capacity = bytes.checked_next_power_of_two().ok_or(RuntimeError::Shape {
                dtype: BufferDType::U8, dims: vec![bytes as u64],
            })?;
            let memory = Gpu::pinned_memory(context, capacity, Arc::downgrade(self), false)?;
            return Ok(UploadSlice { memory, offset: 0, len: bytes });
        }
        let Some(stride) = crate::runtime_abi::align_up_granularity(bytes, UPLOAD_SLAB_ALIGN) else {
            return Err(RuntimeError::Shape { dtype: BufferDType::U8, dims: vec![bytes as u64] });
        };
        let mut old_slab = None;
        let slice = {
            let mut guard = self.slab.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(active) = guard.as_mut()
                && Arc::ptr_eq(&active.memory.context, context)
            {
                let unique = Arc::strong_count(&active.memory) == 1;
                if let Some((offset, next_offset)) = crate::runtime_abi::plan_slab_bump(
                    active.offset,
                    active.memory.bytes,
                    bytes,
                    UPLOAD_SLAB_ALIGN,
                    unique,
                ) {
                    active.offset = next_offset;
                    return Ok(UploadSlice { memory: Arc::clone(&active.memory), offset, len: bytes });
                }
            }
            let pool = Arc::downgrade(self);
            if let Some(cached) = self.take_cached_in(bytes..=UPLOAD_SLAB_BYTES, pool.clone()) {
                if cached.bytes >= stride * 2 && Arc::ptr_eq(&cached.context, context) {
                    let memory = Arc::clone(&cached);
                    old_slab = guard.replace(ActiveSlab { memory: cached, offset: stride });
                    UploadSlice { memory, offset: 0, len: bytes }
                } else {
                    UploadSlice { memory: cached, offset: 0, len: bytes }
                }
            } else {
                match Gpu::alloc_pinned_memory(context, UPLOAD_SLAB_BYTES, pool.clone(), false) {
                    Ok(fresh) => {
                        let memory = Arc::clone(&fresh);
                        old_slab = guard.replace(ActiveSlab { memory: fresh, offset: stride });
                        UploadSlice { memory, offset: 0, len: bytes }
                    }
                    Err(err @ RuntimeError::OutOfMemory { .. }) => {
                        let Some(fallback) = self.take_cached_in(bytes..=usize::MAX, pool) else {
                            return Err(err);
                        };
                        UploadSlice { memory: fallback, offset: 0, len: bytes }
                    }
                    Err(err) => return Err(err),
                }
            }
        };
        drop(old_slab);
        Ok(slice)
    }
}

/// The host's memory, pinned and mapped into a device's addresses at `address`: see [`Gpu::pinned`].
#[derive(Debug)]
struct PinnedMemory {
    host: *mut c_void,
    address: sys::CUdeviceptr,
    bytes: usize,
    context: Arc<Context>,
    pool: Weak<Transfers>,
}

// SAFETY: the driver lets any thread use and free host memory it allocated.
unsafe impl Send for PinnedMemory {}
// SAFETY: as above; nothing here changes it but through the device's work.
unsafe impl Sync for PinnedMemory {}

// SAFETY: it owns `bytes` bytes at `address`, of its context, until it is dropped.
unsafe impl DeviceAllocation for PinnedMemory {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.address
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<Context> {
        self.context.clone()
    }
}

/// Pinned memory of the host that a stream copies a device's bytes into ([`copy_from`](Self::copy_from)), for the host
/// to read once the stream is past the copy ([`bytes`](Self::bytes)), while the stream goes on with other work.
pub struct Staging {
    pub(crate) tensor: Tensor,
    memory: Arc<PinnedMemory>,
}

fn copy_slice_to(
    memory: Arc<PinnedMemory>,
    offset: usize,
    stream: &mut Stream,
    to: &Tensor,
) -> Result<(), RuntimeError> {
    let storage = to.storage();
    let bytes = storage.len_bytes();
    if crate::runtime_abi::checked_slice_span(offset, bytes, memory.bytes).is_none() {
        return Err(RuntimeError::Outside { at: offset, len: bytes, bytes: memory.bytes });
    }
    // SAFETY: `offset + bytes <= memory.bytes` and `[offset, offset + bytes)` is exclusively
    // owned by this upload and disjoint from every other live slice in `memory`.
    let host = unsafe { memory.host.cast::<u8>().add(offset).cast::<c_void>() };
    stream.submit(storage.context(), [(storage, true)], memory, |raw| {
        // SAFETY: the caller filled these bytes. The submission retains
        // the host allocation and the destination until the copy is over.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(storage.cu_deviceptr(), host, bytes, raw.cu_stream())
        }
        .result()
    })
}

impl Staging {
    fn new(context: &Arc<Context>, bytes: usize, pool: Weak<Transfers>) -> Result<Self, RuntimeError> {
        let zero = pool.strong_count() == 0;
        let memory = Gpu::pinned_memory(context, bytes, pool, zero)?;
        let (contract, bytes) = contract(BufferDType::U8, &[memory.bytes as u64])?;
        let tensor = Tensor::new(contract, RawDeviceBuffer::foreign(memory.clone(), bytes))?;
        Ok(Self { tensor, memory })
    }

    /// Fill this pinned buffer and enqueue a transfer into `to`.
    ///
    /// # Safety
    /// The stream must have completed every previous use of this staging
    /// buffer before the CPU writes it.
    pub unsafe fn upload(&mut self, stream: &mut Stream, to: &Tensor, data: &[u8]) -> Result<(), RuntimeError> {
        if data.len() != to.storage().len_bytes() || data.len() > self.len() {
            return Err(RuntimeError::Outside { at: 0, len: data.len(), bytes: self.len().min(to.storage().len_bytes()) });
        }
        // SAFETY: only the caller owns this staging buffer and no transfer
        // can still be using its pinned allocation.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.host().cast(), data.len()) };
        self.copy_to(stream, to)
    }

    fn copy_to(&self, stream: &mut Stream, to: &Tensor) -> Result<(), RuntimeError> {
        copy_slice_to(self.memory.clone(), 0, stream, to)
    }

    pub(crate) fn host(&self) -> *mut c_void {
        self.memory.host
    }

    pub fn len(&self) -> usize {
        self.memory.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Puts a copy of `len` bytes of `from`, from its byte `at` on, into its first bytes on `stream`, without waiting
    /// for it.
    pub fn copy_from(&self, stream: &mut Stream, from: &Tensor, at: usize, len: usize) -> Result<(), RuntimeError> {
        let storage = from.storage();
        if crate::runtime_abi::checked_slice_span(at, len, storage.len_bytes()).is_none() {
            return Err(RuntimeError::Outside { at, len, bytes: storage.len_bytes() });
        }
        if len > self.len() {
            return Err(RuntimeError::Outside { at: 0, len, bytes: self.len() });
        }
        let Some(address) = crate::runtime_abi::checked_device_offset(
            storage.cu_deviceptr(),
            at as u64,
            len as u64,
        ) else {
            return Err(RuntimeError::Outside { at, len, bytes: storage.len_bytes() });
        };
        let host = self.memory.host;
        let buffers = [(storage, false), (self.tensor.storage(), true)];
        stream.submit(storage.context(), buffers, (), |raw| {
            // SAFETY: both hold `len` bytes there, the host's is pinned, and the submission holds them until the
            // copy is done.
            unsafe { sys::cuMemcpyDtoHAsync_v2(host, address, len, raw.cu_stream()) }.result()
        })
    }

    /// Its first `len` bytes.
    ///
    /// # Safety
    /// The caller initialized these bytes, and the stream is past every
    /// copy into them. A transfer allocation can contain old data.
    pub unsafe fn bytes(&self, len: usize) -> &[u8] {
        // SAFETY: the driver gave `self.len()` bytes there, which the caller's promise leaves alone.
        unsafe { std::slice::from_raw_parts(self.memory.host.cast::<u8>(), len.min(self.len())) }
    }
}

impl Drop for PinnedMemory {
    /// Once nothing holds it, which a submission that uses it does until the device is done with it.
    fn drop(&mut self) {
        if self.host.is_null() {
            return;
        }
        if let Some(cache) = self.pool.upgrade() {
            let buffer = Self {
                host: std::mem::replace(&mut self.host, std::ptr::null_mut()),
                address: self.address,
                bytes: self.bytes,
                context: self.context.clone(),
                pool: Weak::new(),
            };
            let mut free = cache.free.lock().unwrap_or_else(PoisonError::into_inner);
            free.entry(self.bytes).or_default().push(buffer);
            return;
        }
        // SAFETY: the driver allocated it, and nothing else has it now.
        let freed = unsafe { sys::cuMemFreeHost(self.host) };
        self.context.record_err(freed.result());
    }
}

impl Drop for PoolMemory {
    fn drop(&mut self) {
        self.tracker.sub_pool(self.bytes as u64);
        self.kept.put(self.bytes, self.address);
    }
}
