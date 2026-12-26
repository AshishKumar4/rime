//! One workspace for the graphs of a device that run one after another: memory at one range of the device's addresses,
//! which grows to what the largest graph that leases it needs and shrinks as they go, its addresses the same all the
//! while, so that no graph is made again when another needs more.
//!
//! It is mapped a piece at a time, as it grows, and a buffer of a collective lies in one piece. NCCL registers the memory
//! of a buffer that a graph's collective uses with the other ranks, and where that buffer spans two pieces and the other
//! ranks are of this process, it asks its own proxy for the file descriptors of pieces it never exported and waits for an
//! answer that does not come (NCCL 2.32, `src/transport/p2p.cc`, `ipcHandleMultiSegmentRegistration`).

use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cuda_core::{Context, DeviceAllocation, DriverError, IntoResult, MemPool, sys};

use rime_graph::ALIGN;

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

    /// `bytes` of it, until the lease is dropped, from the first place where each of `whole`, ranges of those bytes, is
    /// in one piece of its memory: from its first address, unless one of them would span the end of a piece mapped before.
    pub(crate) fn lease(self: &Arc<Self>, bytes: usize, whole: &[Range<usize>]) -> Result<Lease, RuntimeError> {
        let mut held = lock(&self.held);
        let ends: Vec<usize> = (held.pieces.iter())
            .scan(0, |end, (_, bytes)| {
                *end += bytes;
                Some(*end)
            })
            .collect();
        let start = first_whole(&ends, whole);
        let end = start + bytes;
        let (wanted, mapped) = (end.next_multiple_of(self.granularity), mapped(&held));
        if wanted > mapped {
            self.map(&mut held, mapped, wanted - mapped)?;
        }
        held.leases.push(end);
        Ok(Lease { workspace: Arc::clone(self), start, bytes })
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

/// The least start, a multiple of [`ALIGN`], from which none of `whole` spans any of `ends`: none begins before one and
/// ends after it. From any start past the last end, none does.
fn first_whole(ends: &[usize], whole: &[Range<usize>]) -> usize {
    let mut start = 0;
    loop {
        // A range that spans an end from `start` spans it from every start before the one that has it begin at that
        // end, so none before the last such start will do.
        let past = (ends.iter())
            .flat_map(|&end| {
                (whole.iter())
                    .filter(move |span| start + span.start < end && end < start + span.end)
                    .map(move |span| end - span.start)
            })
            .max();
        match past {
            Some(past) => start = past.next_multiple_of(ALIGN as usize),
            None => return start,
        }
    }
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

/// A graph's workspace: `bytes` of a [`Workspace`] from `start`, until it is dropped.
pub(crate) struct Lease {
    workspace: Arc<Workspace>,
    start: usize,
    bytes: usize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut held = lock(&self.workspace.held);
        if let Some(nth) = held.leases.iter().position(|end| *end == self.start + self.bytes) {
            held.leases.swap_remove(nth);
        }
        self.workspace.shrink(&mut held);
    }
}

// SAFETY: it is `bytes` bytes at `start` of the workspace, of its context, mapped for as long as it is held.
unsafe impl DeviceAllocation for Lease {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.workspace.base + self.start as u64
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<Context> {
        self.workspace.context.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether, from `start`, none of `whole` begins before one of `ends` and ends after it.
    fn apart(start: usize, ends: &[usize], whole: &[Range<usize>]) -> bool {
        let spans = |span: &Range<usize>, end: usize| start + span.start < end && end < start + span.end;
        ends.iter().all(|&end| !whole.iter().any(|span| spans(span, end)))
    }

    /// Of ends of pieces and ranges that cross them in many ways, the start is the least of [`ALIGN`]'s multiples from
    /// which no range spans an end.
    #[test]
    fn a_lease_starts_at_the_first_place_where_no_range_spans_two_pieces() {
        let at = |pages: usize| pages * ALIGN as usize;
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        for _ in 0..2000 {
            let ends: Vec<usize> = (0..next(4)).map(|_| at(1 + next(64))).collect();
            let whole: Vec<Range<usize>> = (0..next(5))
                .map(|_| {
                    let begin = at(next(48)) + next(2) * 64;
                    begin..begin + 1 + next(at(24))
                })
                .collect();
            let start = first_whole(&ends, &whole);
            assert_eq!(start % ALIGN as usize, 0);
            assert!(apart(start, &ends, &whole), "{ends:?} {whole:?} from {start}");
            let earlier = (0..start).step_by(ALIGN as usize).find(|&earlier| apart(earlier, &ends, &whole));
            assert_eq!(earlier, None, "{ends:?} {whole:?}: {start}");
        }
    }

    #[test]
    fn a_range_that_begins_or_ends_at_a_pieces_end_is_in_one_piece() {
        let piece = 4 * ALIGN as usize;
        assert_eq!(first_whole(&[piece], &[0..piece, piece..2 * piece]), 0);
        // One past the end moves the range to begin at it, the start a multiple of ALIGN all the same.
        let past = ALIGN as usize..piece + 1;
        assert_eq!(first_whole(&[piece], std::slice::from_ref(&past)), piece - ALIGN as usize);
    }
}
