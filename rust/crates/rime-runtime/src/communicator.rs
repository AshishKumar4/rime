use std::ffi::c_void;
use std::sync::{Arc, Mutex, PoisonError};

use cuda_core::{Context, DeviceAllocation, ForeignOwner, RawDeviceBuffer, sys};
use rime_graph::{Group, Kind};

use crate::nccl::{Handle, Nccl, Part};
use crate::retire::{Retired, Retirement};
use crate::{CommunicatorId, RuntimeError};

/// Ranks that can run collectives together, and this process's place among them: a communicator of NCCL's.
///
/// Clones are one communicator. It is destroyed when the last is gone, and every graph that uses it.
#[derive(Clone)]
pub struct Communicator(Arc<Joined>);

struct Joined {
    nccl: &'static Nccl,
    /// NCCL takes one call at a time.
    handle: Mutex<Handle>,
    group: Group,
    network: RawDeviceBuffer,
    context: Arc<Context>,
    end: End,
}

/// What happens to a communicator that is let go of.
enum End {
    /// Destroying one waits for other ranks of the same machine to destroy theirs, so each has a thread for it.
    Destroy(Retirement),
    Owner(#[expect(dead_code, reason = "held, for its drop")] Arc<dyn ForeignOwner>),
}

impl Communicator {
    /// # Safety
    /// As for [`Nccl::join`].
    pub(crate) unsafe fn join(
        context: &Arc<Context>,
        network: &RawDeviceBuffer,
        id: &CommunicatorId,
        ranks: &[usize],
        rank: usize,
    ) -> Result<Self, RuntimeError> {
        let own = ranks.iter().position(|&other| other == rank);
        let own = own.ok_or(RuntimeError::NotInGroup { rank })?;
        let nccl = Nccl::get()?;
        let retirement = Retirement::start().map_err(RuntimeError::Thread)?;
        // SAFETY: the caller's promise.
        let handle = unsafe { nccl.join(id, ranks.len(), own) }?;
        // FNV-1a of what tells this communicator from others.
        let name = id.0.iter().fold(0xcbf2_9ce4_8422_2325, |hash: u64, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
        let group = Group {
            name,
            ranks: ranks.to_vec(),
        };
        Ok(Self::new(
            nccl,
            handle,
            group,
            context,
            network,
            End::Destroy(retirement),
        ))
    }

    /// # Safety
    /// `handle` must be live while `owner` is, and a communicator of the device `network` is of.
    pub(crate) unsafe fn borrow(
        context: &Arc<Context>,
        network: &RawDeviceBuffer,
        handle: *mut c_void,
        name: u64,
        ranks: &[usize],
        owner: Arc<dyn ForeignOwner>,
    ) -> Result<Self, RuntimeError> {
        let (nccl, handle) = (Nccl::get()?, Handle(handle));
        // SAFETY: the caller's promise.
        let (count, _) = unsafe { nccl.place(handle) }?;
        if count != ranks.len() {
            return Err(RuntimeError::Ranks {
                expected: count,
                got: ranks.len(),
            });
        }
        let group = Group {
            name,
            ranks: ranks.to_vec(),
        };
        Ok(Self::new(
            nccl,
            handle,
            group,
            context,
            network,
            End::Owner(owner),
        ))
    }

    fn new(
        nccl: &'static Nccl,
        handle: Handle,
        group: Group,
        context: &Arc<Context>,
        network: &RawDeviceBuffer,
        end: End,
    ) -> Self {
        let (handle, network, context) = (Mutex::new(handle), network.clone(), context.clone());
        Self(Arc::new(Joined {
            nccl,
            handle,
            group,
            network,
            context,
            end,
        }))
    }

    /// The ranks it is among, in its own order.
    pub fn ranks(&self) -> &[usize] {
        &self.0.group.ranks
    }

    /// The error one of its collectives has met, such as a rank that is gone. The others may then never end.
    pub fn status(&self) -> Result<(), RuntimeError> {
        // SAFETY: the handle is live until `self` is dropped.
        self.with(|handle| unsafe { self.0.nccl.status(handle) })
    }

    pub(crate) fn group(&self) -> &Group {
        &self.0.group
    }

    /// The network of the device it is of: see [`Network`].
    pub(crate) fn network(&self) -> &RawDeviceBuffer {
        &self.0.network
    }

    /// # Safety
    /// As for [`Nccl::collective`], but for the communicator.
    pub(crate) unsafe fn start(
        &self,
        kind: Kind,
        parts: &[Part],
        stream: sys::CUstream,
    ) -> Result<(), RuntimeError> {
        // SAFETY: the handle is live until `self` is dropped, and no other thread uses it now.
        self.with(|handle| unsafe { self.0.nccl.collective(handle, kind, parts, stream) })
    }

    fn with<T>(&self, call: impl FnOnce(Handle) -> T) -> T {
        call(*self.0.handle.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl Drop for Joined {
    fn drop(&mut self) {
        if let End::Destroy(retirement) = &self.end {
            let handle = *self
                .handle
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner);
            retirement.take(Retired::Communicator(
                self.nccl,
                handle,
                self.context.clone(),
            ));
        }
    }
}

/// What all collectives of a device use, whichever ranks they are among. NCCL can hang where two of them are
/// under way in a different order on another device, so a submission with a collective leases this to write.
/// That keeps two streams from having one at once.
pub(crate) struct Network(pub(crate) Arc<Context>);

impl Network {
    pub(crate) fn of(context: &Arc<Context>) -> RawDeviceBuffer {
        RawDeviceBuffer::foreign(Arc::new(Self(context.clone())), 1)
    }
}

// SAFETY: no one reads or writes the byte this says it has. It is only leased.
unsafe impl DeviceAllocation for Network {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        1
    }
    fn len_bytes(&self) -> usize {
        1
    }
    fn context(&self) -> Arc<Context> {
        self.0.clone()
    }
}
