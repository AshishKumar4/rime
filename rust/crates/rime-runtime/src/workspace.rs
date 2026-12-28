//! One workspace for the graphs of a device that run one after another: memory at one range of the device's addresses,
//! which grows to what the largest graph that leases it needs and shrinks as they go, its addresses the same all the
//! while, so that no graph is made again when another needs more.
//!
//! It is mapped a piece at a time, as it grows, and a graph's lease of it starts at its first address. The buffers of a
//! graph's collectives are not in it but in memory in [`OnePiece`] of their own: NCCL registers the memory of a buffer
//! that a collective uses with the other ranks, and where that buffer spans two pieces and the other ranks are of this
//! process, it asks its own proxy for the file descriptors of pieces it never exported and waits for an answer that
//! does not come (NCCL 2.32, `src/transport/p2p.cc`, `ipcHandleMultiSegmentRegistration`). Memory of their own is in
//! one piece whatever else is mapped, and no lease of the workspace moves to keep them whole.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use cuda_core::{Context, DeviceAllocation, DriverError, IntoResult, MemPool, sys};

use crate::RuntimeError;
use crate::gpu::Kept;
use crate::owned::Owned;

/// See the module. A graph's lease of it is the memory of its workspace ([`Gpu::share_workspace`](crate::Gpu)).
#[derive(Debug)]
pub(crate) struct Workspace {
    context: Arc<Context>,
    /// The pool the device's tensors are of, which keeps what they let go of until it is trimmed, and what of it they
    /// let go of is kept for others.
    pool: Arc<Owned<Arc<MemPool>>>,
    kept: Arc<Kept>,
    base: sys::CUdeviceptr,
    /// The addresses from `base` on that are its, as many as the device has bytes.
    reserved: usize,
    /// What the device maps memory in pieces of.
    granularity: usize,
    held: Mutex<Held>,
}

#[derive(Debug, Default)]
struct Held {
    /// The memory mapped from `base` on, one piece after another.
    pieces: Vec<(sys::CUmemGenericAllocationHandle, usize)>,
    /// Where each lease ends.
    leases: Vec<usize>,
    /// The devices that reach it besides its own.
    peers: Vec<sys::CUdevice>,
    /// One entry per physical allocation, including older buckets and
    /// private graphs. Each graph can have its own virtual mapping.
    collective: Vec<(Weak<Backing>, bool)>,
    /// High-water mark of physical workspace bytes mapped (VMM pieces + live collective backings).
    peak_mapped: u64,
    /// High-water mark of simultaneous `(pool live tensors + physical workspace)` bytes.
    peak_total: u64,
}

/// Snapshot of physical workspace bytes outside `cuMemPool`, including process high-water marks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceMemory {
    pub mapped: u64,
    pub peak_mapped: u64,
    pub peak_total: u64,
}

fn lock(held: &Mutex<Held>) -> MutexGuard<'_, Held> {
    // Nothing here panics halfway through a change, so what a panicking thread leaves is whole.
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What `context`'s device maps memory in pieces of, best, with `context` current.
fn granularity(context: &Context) -> Result<usize, DriverError> {
    context.bind_to_thread()?;
    recommended(&on_device(context.cu_device()))
}

fn recommended(prop: &sys::CUmemAllocationProp) -> Result<usize, DriverError> {
    let mut granularity = 0;
    let recommended = sys::CUmemAllocationGranularity_flags_enum_CU_MEM_ALLOC_GRANULARITY_RECOMMENDED;
    // SAFETY: the context is current, and the driver writes one integer.
    unsafe { sys::cuMemGetAllocationGranularity(&mut granularity, prop, recommended) }
        .result()?;
    Ok(granularity)
}

/// Lets `devices` read and write the `bytes` mapped at `at`.
fn grant(at: sys::CUdeviceptr, bytes: usize, devices: &[sys::CUdevice]) -> Result<(), DriverError> {
    let access: Vec<sys::CUmemAccessDesc> = (devices.iter())
        .map(|device| {
            // SAFETY: all of a `CUmemAccessDesc`'s bytes zero are one, which is then filled in.
            let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
            access.location.type_ = sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE;
            sys::set_mem_location_id(&mut access.location, *device);
            access.flags = sys::CUmemAccess_flags_enum_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            access
        })
        .collect();
    // SAFETY: the range is mapped, and the descriptions outlive the call.
    unsafe { sys::cuMemSetAccess(at, bytes, access.as_ptr(), access.len()) }.result()
}

/// Memory of a device's own, pinned, as `cuMemCreate` makes it.
fn on_device(device: sys::CUdevice) -> sys::CUmemAllocationProp {
    // SAFETY: all of a `CUmemAllocationProp`'s bytes zero are one, which is then filled in.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType_enum_CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE;
    sys::set_mem_location_id(&mut prop.location, device);
    prop
}

impl Workspace {
    /// The range of addresses of `context`'s device, as many as it has bytes, and none of its memory yet, beside the
    /// pool of its tensors.
    pub(crate) fn new(
        context: &Arc<Context>,
        device_bytes: u64,
        (pool, kept): (Arc<Owned<Arc<MemPool>>>, Arc<Kept>),
    ) -> Result<Self, RuntimeError> {
        let granularity = granularity(context)?;
        let reserved = usize::try_from(device_bytes).unwrap_or(usize::MAX).next_multiple_of(granularity);
        let mut base = 0;
        // SAFETY: as above; the driver writes one address.
        unsafe { sys::cuMemAddressReserve(&mut base, reserved, 0, 0, 0) }.result()?;
        Ok(Self { context: context.clone(), pool, kept, base, reserved, granularity, held: Mutex::default() })
    }

    pub(crate) fn base(&self) -> sys::CUdeviceptr {
        self.base
    }

    /// Releases physical pieces past the largest active in-flight lease back to the driver
    /// without changing `self.base`. Returns whether any physical memory was unmapped.
    pub(crate) fn trim(&self) -> Result<bool, DriverError> {
        self.context.bind_to_thread()?;
        let mut held = lock(&self.held);
        let before = mapped(&held);
        self.shrink(&mut held);
        Ok(mapped(&held) < before)
    }

    /// `bytes` of it from its first address, until the lease is dropped.
    pub(crate) fn lease(self: &Arc<Self>, bytes: usize) -> Result<Lease, RuntimeError> {
        let mut held = lock(&self.held);
        let (wanted, mapped) = (bytes.next_multiple_of(self.granularity), mapped(&held));
        if wanted > mapped {
            self.map(&mut held, mapped, wanted - mapped)?;
        }
        held.leases.push(bytes);
        Ok(Lease { workspace: Arc::clone(self), bytes })
    }

    /// The smallest live allocation that can hold this graph's collectives.
    /// A graph that can run nested work needs its own backing.
    pub(crate) fn collective(&self, bytes: usize, private: bool) -> Result<Arc<OnePiece>, RuntimeError> {
        let mut held = lock(&self.held);
        held.collective.retain(|(allocation, _)| allocation.strong_count() > 0);
        let reusable = held.collective.iter().filter(|(_, exclusive)| !private && !*exclusive)
            .filter_map(|(allocation, _)| allocation.upgrade()).filter(|b| b.mapped >= bytes);
        let physical = match reusable.min_by_key(|b| b.mapped) {
            Some(backing) => backing,
            None => {
                self.shrink(&mut held);
                self.room()?;
                let backing = Backing::allocate(&self.context, bytes)?;
                held.collective.push((Arc::downgrade(&backing), private));
                self.record_peak(&mut held);
                backing
            }
        };
        Ok(Arc::new(OnePiece::map(physical, bytes)?))
    }

    /// Lets go of what the pool keeps of what tensors let go of, which is no tensor's, so that the device has room for
    /// it: with its context current.
    fn room(&self) -> Result<(), RuntimeError> {
        self.kept.free_now()?;
        self.context.bind_to_thread()?;
        // SAFETY: the pool is live, and of its context, which is current.
        unsafe { sys::cuMemPoolTrimTo(self.pool.cu_pool(), 0) }.result()?;
        Ok(())
    }

    /// Maps `bytes` more of the device's memory at `at`, reachable from its device and its peers.
    fn map(&self, held: &mut Held, at: usize, bytes: usize) -> Result<(), RuntimeError> {
        if at + bytes > self.reserved {
            return Err(RuntimeError::from(DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY)));
        }
        self.room()?;
        let mut handle = 0;
        // SAFETY: the context is current, and the driver writes one handle.
        unsafe { sys::cuMemCreate(&mut handle, bytes, &on_device(self.context.cu_device()), 0) }.result()?;
        // SAFETY: the addresses are this range's, past all that is mapped, and the memory was just made.
        let mapped = unsafe { sys::cuMemMap(self.base + at as u64, bytes, 0, handle, 0) }.result();
        if let Err(why) = mapped {
            // SAFETY: nothing maps it.
            self.context.record_err(unsafe { sys::cuMemRelease(handle) }.result());
            return Err(why.into());
        }
        held.pieces.push((handle, bytes));
        let devices: Vec<sys::CUdevice> = [self.context.cu_device()].into_iter().chain(held.peers.iter().copied()).collect();
        grant(self.base + at as u64, bytes, &devices)?;
        self.record_peak(held);
        Ok(())
    }

    /// Updates high-water marks for workspace-only and simultaneous `(pool + workspace)` memory
    /// whenever physical workspace grows. Context must already be current on the calling thread.
    fn record_peak(&self, held: &mut Held) {
        let ws_now = total_mapped(held) as u64;
        held.peak_mapped = held.peak_mapped.max(ws_now);
        let mut pool_used = 0u64;
        // SAFETY: `self.pool` is live and the context is current; driver writes one `u64`.
        let status = unsafe {
            sys::cuMemPoolGetAttribute(
                self.pool.cu_pool(),
                sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&raw mut pool_used).cast(),
            )
        };
        if status == sys::cudaError_enum_CUDA_SUCCESS {
            let live_pool = pool_used.saturating_sub(self.kept.bytes() as u64);
            held.peak_total = held.peak_total.max(live_pool.saturating_add(ws_now));
        } else {
            held.peak_total = held.peak_total.max(ws_now);
        }
    }

    /// Lets `devices` reach all of it, what is mapped now and later: the other ranks' devices, which write into it.
    pub(crate) fn reach(&self, devices: &[sys::CUdevice]) -> Result<(), RuntimeError> {
        let mut held = lock(&self.held);
        let own = self.context.cu_device();
        let new: Vec<sys::CUdevice> = (devices.iter().copied())
            .filter(|device| *device != own && !held.peers.contains(device))
            .collect();
        let mut at = 0;
        for &(_, bytes) in &held.pieces {
            grant(self.base + at as u64, bytes, &new)?;
            at += bytes;
        }
        held.peers.extend(new);
        Ok(())
    }

    /// Unmaps the pieces at its end that no lease reaches. Nothing runs that uses them: each lease is held by every
    /// submission of the graph whose it is, until it is done.
    fn shrink(&self, held: &mut Held) {
        let keep = held.leases.iter().max().map_or(0, |end| end.next_multiple_of(self.granularity));
        while let Some(&(handle, bytes)) = held.pieces.last() {
            let mapped = mapped(held);
            if mapped - bytes < keep {
                break;
            }
            // SAFETY: the piece is mapped there, and nothing uses it.
            let unmapped = unsafe { sys::cuMemUnmap(self.base + (mapped - bytes) as u64, bytes) };
            self.context.record_err(unmapped.result());
            // SAFETY: nothing maps it now.
            self.context.record_err(unsafe { sys::cuMemRelease(handle) }.result());
            held.pieces.pop();
        }
    }
}

fn mapped(held: &Held) -> usize {
    held.pieces.iter().map(|(_, bytes)| bytes).sum()
}

fn total_mapped(held: &Held) -> usize {
    mapped(held) + held.collective.iter().filter_map(|(weak, _)| weak.upgrade()).map(|b| b.mapped).sum::<usize>()
}

impl Workspace {
    /// Physical workspace bytes now mapped and their process high-water marks.
    pub(crate) fn memory(&self) -> WorkspaceMemory {
        let held = lock(&self.held);
        let now = total_mapped(&held) as u64;
        WorkspaceMemory {
            mapped: now,
            peak_mapped: held.peak_mapped.max(now),
            peak_total: held.peak_total.max(now),
        }
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let mut held = std::mem::take(self.held.get_mut().unwrap_or_else(PoisonError::into_inner));
        held.leases.clear();
        self.shrink(&mut held);
        // SAFETY: nothing is mapped there now, and the range was reserved by this.
        self.context.record_err(unsafe { sys::cuMemAddressFree(self.base, self.reserved) }.result());
    }
}

/// A graph's workspace: the first `bytes` of a [`Workspace`], until it is dropped.
pub(crate) struct Lease {
    workspace: Arc<Workspace>,
    bytes: usize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut held = lock(&self.workspace.held);
        if let Some(nth) = held.leases.iter().position(|end| *end == self.bytes) {
            held.leases.swap_remove(nth);
        }
    }
}

// SAFETY: it is the first `bytes` bytes of the workspace, of its context, mapped for as long as it is held.
unsafe impl DeviceAllocation for Lease {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.workspace.base
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<Context> {
        self.workspace.context.clone()
    }
}

/// The physical allocation shared by graphs run in series. Each graph
/// maps it at its own address so one graph's NCCL window never applies
/// to unrelated collective offsets in another graph.
#[derive(Debug)]
struct Backing {
    context: Arc<Context>,
    handle: sys::CUmemGenericAllocationHandle,
    alignment: usize,
    mapped: usize,
}

impl Backing {
    fn allocate(context: &Arc<Context>, bytes: usize) -> Result<Arc<Self>, DriverError> {
        context.bind_to_thread()?;
        let device = context.cu_device();
        let mut prop = on_device(device);
        // NCCL user-buffer registration requires an exportable physical
        // allocation and recommended granularity for both size and base.
        let fd = sys::CUmemAllocationHandleType_enum_CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        let fabric = sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED;
        let rdma = sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED;
        let supports = |feature| {
            let mut flag = 0;
            // SAFETY: the context names a live device and the output is one integer.
            unsafe { sys::cuDeviceGetAttribute(&mut flag, feature, device) }.result()?;
            Ok::<_, DriverError>(flag != 0)
        };
        prop.allocFlags.gpuDirectRDMACapable = u8::from(supports(rdma)?);
        let mut allocate = |handles| {
            prop.requestedHandleTypes = handles;
            let alignment = recommended(&prop)?;
            let mapped = bytes.next_multiple_of(alignment);
            let mut handle = 0;
            // SAFETY: the driver writes one handle to the new allocation.
            unsafe { sys::cuMemCreate(&mut handle, mapped, &prop, 0) }.result()?;
            Ok(Arc::new(Self { context: context.clone(), handle, alignment, mapped }))
        };
        // Like ncclMemAlloc, negotiate the process's IMEX entitlement
        // separately from device capability. A POSIX-only allocation is
        // still exportable. Never turn an allocation error into a retry.
        if supports(fabric)? {
            let both = fd | sys::CUmemAllocationHandleType_enum_CU_MEM_HANDLE_TYPE_FABRIC;
            match allocate(both) {
                Err(DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_PERMITTED | sys::cudaError_enum_CUDA_ERROR_NOT_SUPPORTED)) => {}
                result => return result,
            }
        }
        allocate(fd)
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        // SAFETY: all mappings and their windows have retired.
        self.context.record_err(unsafe { sys::cuMemRelease(self.handle) }.result());
    }
}

pub(crate) struct OnePiece {
    backing: Arc<Backing>,
    base: sys::CUdeviceptr,
    bytes: usize,
}

impl OnePiece {
    pub(crate) fn mapped(&self) -> usize { self.backing.mapped }

    /// NCCL 2.29 keys its symmetric-memory cache by physical handle,
    /// even if a different virtual range names that allocation.
    pub(crate) fn physical(&self) -> sys::CUmemGenericAllocationHandle { self.backing.handle }

    /// A registered receive can also serve as a direct destination.
    pub(crate) fn reach(&self, devices: &[sys::CUdevice]) -> Result<(), DriverError> {
        grant(self.base, self.mapped(), devices)
    }

    pub(crate) fn new(context: &Arc<Context>, bytes: usize) -> Result<Self, DriverError> {
        Self::map(Backing::allocate(context, bytes)?, bytes)
    }

    fn map(backing: Arc<Backing>, bytes: usize) -> Result<Self, DriverError> {
        let Backing { context, handle, mapped, alignment } = &*backing;
        let mut base = 0;
        // SAFETY: the context is current and the driver writes one address.
        unsafe { sys::cuMemAddressReserve(&mut base, *mapped, *alignment, 0, 0) }.result()?;
        // SAFETY: the range was just reserved for this physical allocation.
        if let Err(why) = unsafe { sys::cuMemMap(base, *mapped, 0, *handle, 0) }.result() {
            // SAFETY: the address is reserved and nothing is mapped there.
            context.record_err(unsafe { sys::cuMemAddressFree(base, *mapped) }.result());
            return Err(why);
        }
        let piece = Self { backing, base, bytes };
        piece.reach(&[piece.backing.context.cu_device()])?;
        Ok(piece)
    }
}

impl Drop for OnePiece {
    fn drop(&mut self) {
        let context = &self.backing.context;
        // SAFETY: nothing uses the piece once it is dropped: a graph that holds it holds it while it runs.
        context.record_err(unsafe { sys::cuMemUnmap(self.base, self.mapped()) }.result());
        // SAFETY: the range was reserved by this, and nothing is mapped there.
        context.record_err(unsafe { sys::cuMemAddressFree(self.base, self.mapped()) }.result());
    }
}

// SAFETY: it is `bytes` bytes at `base`, of its context, mapped for as long as it is held.
unsafe impl DeviceAllocation for OnePiece {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.base
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<Context> {
        self.backing.context.clone()
    }
}
