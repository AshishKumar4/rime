use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use cuda_core::{Context, DeviceAllocation, DriverError, ForeignOwner, sys};
use rime_graph::{Group, Kind};

use crate::nccl::{self, Handle, Nccl, Part, Peers};
use crate::retire::{Retired, Retirement};
use crate::workspace::OnePiece;
use crate::{CommunicatorId, RuntimeError};

/// Ranks that can exchange tensors, and this process's place among them.
/// A group used only for peer stores needs no NCCL resources.
///
/// Clones are one communicator. It is destroyed when the last is gone, and every graph that uses it.
#[derive(Clone)]
pub struct Communicator(Arc<Joined>);

/// Kept by the graph after its captures and by all outstanding
/// submissions. Deregistration is local, registration is collective.
pub(crate) struct Window {
    among: Communicator,
    _memory: Arc<OnePiece>,
    handle: std::ptr::NonNull<c_void>,
}

// SAFETY: the opaque handle is only passed to NCCL in Drop, under
// exclusive ownership and with the communicator locked.
unsafe impl Send for Window {}

impl Drop for Window {
    fn drop(&mut self) {
        let transport = self.among.0.transport.as_ref().expect("a registered communicator");
        // A failed communicator is only aborted. Otherwise with records
        // the first NCCL failure for status and subsequent submissions.
        let _ = transport.with(|comm| {
            transport.context.bind_to_thread()?;
            // SAFETY: the graph and every submission have retired. The
            // mapping stays live until this window has been released.
            unsafe { transport.nccl.deregister(comm, self.handle.as_ptr()) }
        });
    }
}

struct Joined {
    group: Group,
    own: usize,
    network: Arc<Network>,
    transport: Option<Transport>,
}

struct Transport {
    nccl: &'static Nccl,
    /// NCCL takes one call at a time. There is none once it was aborted.
    handle: Mutex<Option<Handle>>,
    /// The first call that failed, with NCCL's code for it. After one a communicator can only be aborted.
    failed: OnceLock<(&'static str, i32)>,
    context: Arc<Context>,
    end: End,
}

/// What happens to a communicator that is let go of.
enum End {
    /// Destroying one waits for other ranks of the same machine to destroy theirs, so each has a thread for it.
    Destroy(Retirement),
    Owner(#[expect(dead_code, reason = "held, for its drop")] Arc<dyn ForeignOwner>),
}

/// The communicators the process destroys itself: how many it has joined and not let go of, and how many of their
/// destroys are under way, each on a thread of its own. NCCL's exit handler unloads what an unfinished destroy still
/// uses, so whoever lets go of the process's last one waits for every destroy to end: all are under way by then, and
/// so meet.
struct Destroys {
    joined: usize,
    under_way: usize,
}

static DESTROYS: (Mutex<Destroys>, Condvar) = (
    Mutex::new(Destroys {
        joined: 0,
        under_way: 0,
    }),
    Condvar::new(),
);

fn destroys() -> std::sync::MutexGuard<'static, Destroys> {
    DESTROYS.0.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A destroy under way, until the communicator is freed or left as it is.
pub(crate) struct Destroying(AtomicBool);

impl Destroying {
    fn begin() -> Self {
        destroys().under_way += 1;
        Self(AtomicBool::new(false))
    }

    /// Ends it, once.
    pub(crate) fn end(&self) {
        if !self.0.swap(true, Ordering::AcqRel) {
            destroys().under_way -= 1;
            DESTROYS.1.notify_all();
        }
    }
}

impl Drop for Destroying {
    fn drop(&mut self) {
        self.end();
    }
}

impl Communicator {
    /// A group for direct device writes only. Ordered ranks identify it
    /// consistently across participants without joining a transport.
    pub fn direct(gpu: &crate::Gpu, ranks: &[usize], rank: usize) -> Result<Self, RuntimeError> {
        let own = position(ranks, rank)?;
        let group = Group { name: name(ranks.iter().flat_map(|r| r.to_le_bytes()), false), ranks: ranks.to_vec() };
        Ok(Self(Arc::new(Joined { group, own, network: gpu.network().clone(), transport: None })))
    }

    pub(crate) fn join(
        context: &Arc<Context>,
        network: &Arc<Network>,
        id: &CommunicatorId,
        ranks: &[usize],
        rank: usize,
    ) -> Result<Self, RuntimeError> {
        let own = position(ranks, rank)?;
        let nccl = Nccl::get()?;
        let retirement = Retirement::start().map_err(RuntimeError::Thread)?;
        let name = name(id.to_bytes(), true);
        let handle = nccl::apart(|| {
            context.bind_to_thread()?;
            // SAFETY: the context was made current above.
            unsafe { nccl.join(id, ranks.len(), own) }
        })??;
        let group = Group {
            name,
            ranks: ranks.to_vec(),
        };
        let joined = Self::new(
            nccl,
            handle,
            (group, own),
            context,
            network,
            End::Destroy(retirement),
        );
        destroys().joined += 1;
        Ok(joined)
    }

    /// # Safety
    /// `handle` must be live while `owner` is, and a communicator of the device `network` is of.
    pub(crate) unsafe fn borrow(
        context: &Arc<Context>,
        network: &Arc<Network>,
        handle: *mut c_void,
        name: u64,
        ranks: &[usize],
        owner: Arc<dyn ForeignOwner>,
    ) -> Result<Self, RuntimeError> {
        let (nccl, handle) = (Nccl::get()?, Handle(handle));
        // SAFETY: the caller's promise.
        let (count, own) = unsafe { nccl.place(handle) }?;
        check_ranks(ranks)?;
        if count != ranks.len() {
            let what = format!("the communicator is among {count}, not {ranks:?}");
            return Err(RuntimeError::Ranks(what));
        }
        let group = Group {
            name: self::name(name.to_le_bytes(), false),
            ranks: ranks.to_vec(),
        };
        Ok(Self::new(
            nccl,
            handle,
            (group, own),
            context,
            network,
            End::Owner(owner),
        ))
    }

    fn new(
        nccl: &'static Nccl,
        handle: Handle,
        (group, own): (Group, usize),
        context: &Arc<Context>,
        network: &Arc<Network>,
        end: End,
    ) -> Self {
        let transport = Transport {
            nccl,
            handle: Mutex::new(Some(handle)),
            failed: OnceLock::new(),
            context: context.clone(),
            end,
        };
        Self(Arc::new(Joined { group, own, network: network.clone(), transport: Some(transport) }))
    }

    /// The ranks it is among, in its own order.
    pub fn ranks(&self) -> &[usize] {
        &self.0.group.ranks
    }

    /// The error it has met, such as a rank that is gone. Its collectives may then never end, and it is of no
    /// more use: graphs with its collectives are no longer replayed. The owner of a borrowed one is to abort it.
    pub fn status(&self) -> Result<(), RuntimeError> {
        self.0.transport.as_ref().map_or(Ok(()), Transport::status)
    }

    /// Only NCCL capture needs a transport, and all ranks must agree
    /// whether it is usable before any rank enters capture.
    pub(crate) fn capture_status(&self) -> Result<(), RuntimeError> {
        self.transport()?.status()
    }

    /// Called once by the capture thread, after all ranks agree on the
    /// sequence of offsets in this graph. Leave transport and algorithm
    /// selection to NCCL, including where it supplies no window.
    pub(crate) fn register(&self, memory: &Arc<OnePiece>) -> Result<Option<Window>, RuntimeError> {
        let transport = self.transport()?;
        let mut result = None;
        transport.with(|comm| {
            // SAFETY: OnePiece maps one exportable allocation for this
            // graph. The caller checked all participating offsets.
            let raw = unsafe { transport.nccl.register(comm, memory.device_ptr(), memory.mapped()) }?;
            result = std::ptr::NonNull::new(raw).map(|handle| Window {
                among: self.clone(), _memory: memory.clone(), handle,
            });
            Ok(())
        })?;
        Ok(result)
    }

    /// Ends the collectives that wait for a rank which will not come, whose results are then anything. It is of no
    /// more use after that, as after an error. A borrowed one is only marked so, for its owner to abort.
    pub fn abort(&self) {
        let Some(transport) = &self.0.transport else { return };
        let mut handle = transport.handle.lock().unwrap_or_else(PoisonError::into_inner);
        // Where it has met an error already, that stays.
        let _ = transport.failed.set(("ncclCommAbort", nccl::REMOTE_ERROR));
        if matches!(transport.end, End::Destroy(_)) {
            transport.retire(handle.take());
        }
    }

    /// The place of this process's rank among them.
    pub(crate) fn own(&self) -> usize {
        self.0.own
    }

    pub(crate) fn group(&self) -> &Group {
        &self.0.group
    }

    /// The network of the device it is of: see [`Network`].
    pub(crate) fn network(&self) -> &Arc<Network> {
        &self.0.network
    }

    /// # Safety
    /// As for [`Nccl::collective`], but for the communicator.
    pub(crate) unsafe fn start(
        &self,
        kind: Kind,
        from: &[usize],
        parts: &[Part],
        stream: sys::CUstream,
    ) -> Result<(), RuntimeError> {
        let transport = self.transport()?;
        let peers = Peers {
            gives: from.iter().position(|&giver| giver == self.0.own),
            gets: (from.get(self.0.own).copied()).filter(|&giver| giver < from.len()),
        };
        // SAFETY: the handle is live until `self` is dropped, and no other thread uses it now.
        transport.with(|handle| unsafe { transport.nccl.collective(handle, kind, peers, parts, stream) })
    }

    fn transport(&self) -> Result<&Transport, RuntimeError> {
        self.0.transport.as_ref().ok_or_else(|| RuntimeError::Collective("a peer-only group cannot call NCCL".into()))
    }

    /// The error it is known to have met. Unlike [`status`](Self::status) this never waits for a thread that is
    /// in NCCL with it.
    pub(crate) fn check(&self) -> Result<(), RuntimeError> {
        self.transport()?.check()
    }
}

impl Transport {
    fn status(&self) -> Result<(), RuntimeError> {
        // SAFETY: the handle is live until `self` is dropped.
        self.with(|handle| unsafe { self.nccl.status(handle) })
    }

    fn check(&self) -> Result<(), RuntimeError> {
        match self.failed.get() {
            Some(&(call, code)) => self.nccl.check(call, code),
            None => Ok(()),
        }
    }

    fn with(
        &self,
        call: impl FnOnce(Handle) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        let handle = self.handle.lock().unwrap_or_else(PoisonError::into_inner);
        self.check()?;
        let outcome = handle.map_or(Ok(()), call);
        if let Err(RuntimeError::Nccl { call, code, .. }) = outcome {
            // It is unset, as was just checked, and set only here, by one thread at a time.
            let _ = self.failed.set((call, code));
        }
        outcome
    }

    /// Has the communicator's own thread end it.
    fn retire(&self, handle: Option<Handle>) {
        if let (End::Destroy(retirement), Some(handle)) = (&self.end, handle) {
            let failed = self.failed.get().is_some();
            let context = self.context.clone();
            let destroying = Destroying::begin();
            retirement.take(Retired::Communicator(self.nccl, handle, failed, context, destroying));
        }
    }
}

impl Drop for Transport {
    fn drop(&mut self) {
        let handle = self
            .handle
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        let handle = handle.take();
        self.retire(handle);
        if matches!(self.end, End::Destroy(_)) {
            let mut left = destroys();
            left.joined -= 1;
            if left.joined == 0 {
                let ended = DESTROYS.1.wait_while(left, |left| left.under_way > 0);
                drop(ended.unwrap_or_else(PoisonError::into_inner));
            }
        }
    }
}

/// What a `Gpu` and its clones know of their collectives.
///
/// NCCL can hang where two collectives are under way on a device in a different order than on another,
/// whichever ranks they are among. So the submissions that have any must all be on one stream at a time.
#[derive(Debug, Default)]
pub(crate) struct Network {
    /// The stream that has some, by its handle, and how many submissions.
    busy: Mutex<(usize, usize)>,
}

/// Held by a submission with collectives until it is finished.
pub(crate) struct Turn(Arc<Network>);

impl Network {
    pub(crate) fn take(self: &Arc<Self>, stream: sys::CUstream) -> Result<Turn, DriverError> {
        let mut busy = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
        let (on, submissions) = *busy;
        if submissions > 0 && on != stream as usize {
            return Err(DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY));
        }
        *busy = (stream as usize, submissions + 1);
        Ok(Turn(self.clone()))
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.0.busy.lock().unwrap_or_else(PoisonError::into_inner).1 -= 1;
    }
}

/// FNV-1a of `bytes`, with its highest bit as `owned`: no communicator joined here has the name of another
/// runtime's.
fn name(bytes: impl IntoIterator<Item = u8>, owned: bool) -> u64 {
    let hash = (bytes.into_iter()).fold(0xcbf2_9ce4_8422_2325, |hash: u64, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    hash >> 1 | u64::from(owned) << 63
}

fn position(ranks: &[usize], rank: usize) -> Result<usize, RuntimeError> {
    check_ranks(ranks)?;
    ranks.iter().position(|&other| other == rank)
        .ok_or_else(|| RuntimeError::Ranks(format!("{ranks:?} does not have {rank}")))
}

/// Refuses a list of ranks that has one twice.
fn check_ranks(ranks: &[usize]) -> Result<(), RuntimeError> {
    let once = (1..ranks.len()).all(|i| !ranks[..i].contains(&ranks[i]));
    if once {
        Ok(())
    } else {
        Err(RuntimeError::Ranks(format!("{ranks:?} has one twice")))
    }
}
