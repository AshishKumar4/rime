//! One workspace for the graphs of a device that run one after another: memory at one range of the device's addresses,
//! which grows to what the largest graph that leases it needs and shrinks as they go, its addresses the same all the
//! while, so that no graph is made again when another needs more.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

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
    /// The bytes each lease asks for.
    leases: Vec<usize>,
    /// The devices that reach it besides its own.
    peers: Vec<sys::CUdevice>,
}

fn lock(held: &Mutex<Held>) -> MutexGuard<'_, Held> {
    // Nothing here panics halfway through a change, so what a panicking thread leaves is whole.
    held.lock().unwrap_or_else(PoisonError::into_inner)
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
        context.bind_to_thread()?;
        let prop = on_device(context.cu_device());
        let mut granularity = 0;
        let recommended = sys::CUmemAllocationGranularity_flags_enum_CU_MEM_ALLOC_GRANULARITY_RECOMMENDED;
        // SAFETY: the context is current, and the driver writes one integer.
        unsafe { sys::cuMemGetAllocationGranularity(&mut granularity, &prop, recommended) }.result()?;
        let reserved = usize::try_from(device_bytes).unwrap_or(usize::MAX).next_multiple_of(granularity);
        let mut base = 0;
        // SAFETY: as above; the driver writes one address.
        unsafe { sys::cuMemAddressReserve(&mut base, reserved, 0, 0, 0) }.result()?;
        Ok(Self { context: context.clone(), pool, kept, base, reserved, granularity, held: Mutex::default() })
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

    /// Maps `bytes` more of the device's memory at `at`, reachable from its device and its peers.
    fn map(&self, held: &mut Held, at: usize, bytes: usize) -> Result<(), RuntimeError> {
        if at + bytes > self.reserved {
            return Err(RuntimeError::from(DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY)));
        }
        // What the pool keeps of what tensors let go of is no tensor's, and memory that the device has room for.
        self.kept.free_now()?;
        self.context.bind_to_thread()?;
        // SAFETY: the pool is live, and of its context, which is current.
        unsafe { sys::cuMemPoolTrimTo(self.pool.cu_pool(), 0) }.result()?;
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
        self.grant(at, bytes, &devices)?;
        Ok(())
    }

    /// Lets `devices` read and write the `bytes` mapped at `at`.
    fn grant(&self, at: usize, bytes: usize, devices: &[sys::CUdevice]) -> Result<(), DriverError> {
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
        unsafe { sys::cuMemSetAccess(self.base + at as u64, bytes, access.as_ptr(), access.len()) }.result()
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
            self.grant(at, bytes, &new)?;
            at += bytes;
        }
        held.peers.extend(new);
        Ok(())
    }

    /// Unmaps the pieces at its end that no lease reaches. Nothing runs that uses them: each lease is held by every
    /// submission of the graph whose it is, until it is done.
    fn shrink(&self, held: &mut Held) {
        let keep = held.leases.iter().max().map_or(0, |bytes| bytes.next_multiple_of(self.granularity));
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

impl Workspace {
    /// The bytes it has mapped now.
    pub(crate) fn mapped(&self) -> usize {
        mapped(&lock(&self.held))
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
        if let Some(nth) = held.leases.iter().position(|bytes| *bytes == self.bytes) {
            held.leases.swap_remove(nth);
        }
        self.workspace.shrink(&mut held);
    }
}

// SAFETY: it is `bytes` bytes at the workspace's first address, of its context, mapped for as long as it is held.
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
