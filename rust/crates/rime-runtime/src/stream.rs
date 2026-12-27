use std::collections::VecDeque;
use std::mem::{ManuallyDrop, take};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cuda_core::{Context, DriverError, Event, IntoResult, RawDeviceBuffer, memset_d8_async, sys};

use crate::error::INVALID_CONTEXT;
use crate::gpu::Transfers;
use crate::graph::{Host, Hosted};
use crate::owned::Owned;
use crate::retire::{RawStream, Retired, Retirement};
use crate::{Graph, Launch, RuntimeError, Tensor};

/// A queue of work on one device, run in the order it is put there.
///
/// Every submission borrows the stream mutably, so one submission is never split by another, and
/// the CUDA handle never leaves this type.
///
/// A submission holds its buffers until the stream finds it finished, in
/// [`synchronize`](Self::synchronize) or any later call. Until then another stream may read what it
/// reads, but using what it writes fails there with `CUDA_ERROR_NOT_READY`.
pub struct Stream {
    raw: Arc<RawStream>,
    running: VecDeque<Submission>,
    uploads: Arc<Transfers>,
}

pub(crate) struct Submission {
    pub(crate) finished: Event,
    /// Leases on its buffers, and whatever else its work reads.
    _held: Box<dyn Send>,
}

impl Stream {
    pub(crate) fn new(raw: Arc<cuda_core::Stream>, retirement: &Retirement, uploads: &Arc<Transfers>) -> Self {
        Self {
            raw: RawStream::new(raw, retirement.clone()),
            running: VecDeque::new(),
            uploads: uploads.clone(),
        }
    }

    pub(crate) fn upload(&mut self, tensor: &Tensor, data: &[u8]) -> Result<(), RuntimeError> {
        let mut staging = self.uploads.take(self.raw.context(), data.len())?;
        // SAFETY: a buffer returns to the pool only when the last submission
        // using it has retired. This call owns its exclusive lease.
        unsafe { staging.upload(self, tensor, data) }
    }

    pub(crate) fn raw(&self) -> &Arc<RawStream> {
        &self.raw
    }

    /// Puts `launch` on the stream and returns without waiting for it. A launch refused because the
    /// stream is another device's, or because a buffer is in use, has changed nothing.
    pub fn run(&mut self, launch: Launch) -> Result<(), RuntimeError> {
        let Launch {
            context,
            buffers,
            zeroed,
            work,
        } = launch;
        self.submit(&context, buffers.iter().map(|(buffer, write)| (buffer, *write)), work.function.clone(), |raw| {
            for storage in zeroed {
                let (address, bytes) = (storage.cu_deviceptr(), storage.len_bytes());
                // SAFETY: the storage is `bytes` long, and is one of the buffers the submission holds.
                unsafe { memset_d8_async(address, 0, bytes, raw) }?;
            }
            // SAFETY: the stream is of the kernel's context, and the submission holds its buffers.
            unsafe { work.launch(raw) }
        })
    }

    /// Puts `graph` on the stream as one submission, without waiting for it.
    ///
    /// Where another stream has yet to be found finished with what the graph uses, this fails with
    /// `CUDA_ERROR_NOT_READY` and puts nothing on the stream. Of a graph that ranks compiled together, the
    /// others then still wait for this one: [`synchronize`](Self::synchronize) the other stream, and replay
    /// the graph after all.
    ///
    /// It also fails where a communicator of the graph is known to have failed: see
    /// [`Communicator::status`](crate::Communicator::status).
    pub fn replay(&mut self, graph: &mut Graph) -> Result<(), RuntimeError> {
        self.replay_with(graph, &[], None)
    }

    /// Replays the graph of a step with [arguments](crate::Step::argument) on `arguments`, in the order the step has
    /// them. Each may be another tensor every time, whatever earlier replays still run on.
    ///
    /// Two of them may be the same memory only if the step writes neither. The first replay finishes building the
    /// graph. Where that fails, or `arguments` do not fit, ranks that compiled the step with this one are not told, and
    /// may wait for it in NCCL.
    ///
    /// The step's transfers ([`Step::transfer`](crate::Step::transfer)) call `host`, each when all before it is done:
    /// a replay of a step that has them returns once the last has.
    pub fn replay_with(
        &mut self,
        graph: &mut Graph,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
    ) -> Result<(), RuntimeError> {
        graph.check_communicators()?;
        let executable = graph.give(arguments)?;
        let buffers = graph.buffers(arguments, &executable);
        let network = graph.network.as_ref();
        let turn = network
            .map(|network| network.take(self.raw.cu_stream()))
            .transpose()?;
        self.submit(
            graph.context(),
            buffers,
            (executable.clone(), turn, graph.peers.clone()),
            |raw| {
                raw.context().bind_to_thread()?;
                let hosted = Hosted { context: graph.context(), host, addresses: graph.addresses() };
                // SAFETY: the submission holds the graphs and their buffers, and the context is current. CUDA wants
                // one thread at a time on a graph, which `&mut` gives.
                unsafe { executable.launch(raw.cu_stream(), hosted) }
            },
        )
    }

    /// Run a graph with synchronous transfers on an independent stream,
    /// ordered after prior device work and before consumers of the result.
    /// The caller's queue is free while the host services the transfers.
    /// `submitted` meets the other ranks before rejoining that queue.
    ///
    /// # Safety
    /// `self` is the private stream of this graph. The caller owns all
    /// writable bindings and excludes writes to the read-only bindings
    /// until this method returns. Rank submissions on `queue` remain
    /// ordered as a group. No other stream may use the graph meanwhile.
    pub unsafe fn replay_hosted<'q>(
        &mut self,
        queue: &'q Mutex<Self>,
        graph: &mut Graph,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
        submitted: impl FnOnce(),
    ) -> Result<MutexGuard<'q, Self>, RuntimeError> {
        graph.check_communicators()?;
        let executable = graph.give(arguments)?;
        let mut work = queue.lock().unwrap_or_else(PoisonError::into_inner);
        let turn = graph.network.as_ref().map(|n| n.take(work.raw.cu_stream())).transpose()?;
        // The two event edges make the submission part of the original
        // stream's access order. Register leases there, not on a second
        // stream that cuda-core would see as an independent writer.
        let leases = graph.buffers(arguments, &executable)
            .map(|(buffer, write)| buffer.acquire(&work.raw, write, false))
            .collect::<Result<Vec<_>, _>>()?;
        self.after(&work.mark()?)?;
        drop(work);
        let held = (leases, executable.clone(), turn, graph.peers.clone());
        let launched = self.submit(graph.context(), [], held, |raw| {
            raw.context().bind_to_thread()?;
            let hosted = Hosted { context: graph.context(), host, addresses: graph.addresses() };
            // SAFETY: this stream is exclusive and retains every graph
            // resource, also on an error after partial submission.
            unsafe { executable.launch(raw.cu_stream(), hosted) }
        });
        match launched {
            // A peer may still need to submit work on our device.
            Ok(()) => submitted(),
            Err(error) if self.running.is_empty() => {
                // No completion event was recorded. Nothing may outlive
                // this call on the detached stream in that case.
                self.synchronize()?;
                return Err(error);
            }
            Err(_) => {}
        }
        // Join even on partial failure. Retire leases with the primary
        // queue, before the caller can report the output event ready.
        let mut work = queue.lock().unwrap_or_else(PoisonError::into_inner);
        work.join_transfer(self, Ok(()))?;
        work.running.append(&mut self.running);
        launched.map(|()| work)
    }

    /// A mark behind everything put on the stream so far, for another thread to wait at while this stream takes
    /// more work.
    pub fn mark(&mut self) -> Result<Marker, RuntimeError> {
        let context = self.raw.context();
        // Whoever waits may wait long, so it sleeps.
        let flags = sys::CUevent_flags_enum_CU_EVENT_BLOCKING_SYNC
            | sys::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING;
        let event = Owned::new(context.clone(), context.new_event_with_flags(Some(flags))?);
        // SAFETY: the event and the stream are live, and making the event made their context current.
        unsafe { sys::cuEventRecord(event.cu_event(), self.raw.cu_stream()) }.result()?;
        Ok(Marker(event))
    }

    /// Order subsequent work after a marker, including one recorded in a
    /// peer context. CUDA takes the marker's current recording by value.
    pub fn after(&mut self, marker: &Marker) -> Result<(), RuntimeError> {
        self.raw.context().bind_to_thread()?;
        marker.enqueue(&self.raw)?;
        Ok(())
    }

    /// Join the transfer just submitted on `peer`, reusing its completion
    /// event. On failure the caller still owns the source and may write it
    /// again, so no outstanding read may outlive the failed join.
    pub(crate) fn join_transfer(&mut self, peer: &mut Stream, sent: Result<(), RuntimeError>) -> Result<(), RuntimeError> {
        let joined = sent.and_then(|()| {
            let copy = peer.running.back().expect("a submitted transfer has its completion event");
            self.raw.context().bind_to_thread()?;
            // SAFETY: both the event and stream live through this call.
            unsafe { sys::cuStreamWaitEvent(self.raw.cu_stream(), copy.finished.cu_event(), 0) }.result()?;
            Ok(())
        });
        if joined.is_err() {
            peer.synchronize()?;
        }
        joined
    }

    /// Puts on the stream a wait for what is on `other`, a stream of the same context that another library made, so
    /// far: what is put on this one after starts once that is done.
    ///
    /// # Safety
    ///
    /// `other` is a live stream of this stream's context, or one of CUDA's own (the legacy or per-thread default).
    pub unsafe fn wait_for(&mut self, other: sys::CUstream) -> Result<(), RuntimeError> {
        let context = self.raw.context();
        let event = Owned::new(context.clone(), context.new_event_with_flags(Some(sys::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING))?);
        // SAFETY: the event and this stream are live, `other` is as the caller says, and making the event made their
        // context current. The wait holds what the event was when it was asked for, so the event may go after.
        unsafe {
            sys::cuEventRecord(event.cu_event(), other).result()?;
            sys::cuStreamWaitEvent(self.raw.cu_stream(), event.cu_event(), 0).result()?;
        }
        Ok(())
    }

    /// Lets go of the buffers of what is finished, for other streams to use, without waiting for the rest.
    pub fn release_finished(&mut self) -> Result<(), RuntimeError> {
        while let Some(submission) = self.running.front() {
            if !submission.finished.query()? {
                break;
            }
            self.running.pop_front();
        }
        Ok(())
    }

    /// Waits for everything put on the stream so far.
    pub fn synchronize(&mut self) -> Result<(), RuntimeError> {
        self.wait_with(cuda_core::Stream::synchronize)
    }

    /// Calls `wait`, which returns `Ok` only when everything put on the stream is done.
    pub(crate) fn wait_with<T>(
        &mut self,
        wait: impl FnOnce(&cuda_core::Stream) -> Result<T, DriverError>,
    ) -> Result<T, RuntimeError> {
        let waited = wait(&self.raw)?;
        self.running.clear();
        Ok(waited)
    }

    /// Takes a lease on each of `buffers`, to write it where the flag says so, then calls `enqueue`
    /// to put work of `context` on the stream. The leases and `kept` are held until that work is
    /// finished.
    pub(crate) fn submit<'a, E>(
        &mut self,
        context: &Arc<Context>,
        buffers: impl IntoIterator<Item = (&'a RawDeviceBuffer, bool)>,
        kept: impl Send + 'static,
        enqueue: impl FnOnce(&Arc<cuda_core::Stream>) -> Result<(), E>,
    ) -> Result<(), RuntimeError>
    where
        RuntimeError: From<E>,
    {
        if context != self.raw.context() {
            return Err(INVALID_CONTEXT.into());
        }
        // An error here is an earlier failure, reported before any new work goes on.
        self.release_finished()?;
        // Without an event the work could never be let go of, so there is one before there is work.
        let finished = context.new_event_with_flags(None)?;
        let buffers = buffers.into_iter();
        let mut leases = Vec::with_capacity(buffers.size_hint().0);
        for (storage, written) in buffers {
            leases.push(storage.acquire(&self.raw, written, false)?);
        }
        // Leaked where nothing will show that the work is done: a panic, or an event that fails.
        let held = ManuallyDrop::new((leases, kept));
        // This may have put work on the stream even where it failed, so it is held either way.
        let enqueued = enqueue(&self.raw);
        // SAFETY: the event and the stream are live, and their context is current: making the event made it so.
        let recorded = unsafe { sys::cuEventRecord(finished.cu_event(), self.raw.cu_stream()) };
        match recorded.result() {
            Ok(()) => self.running.push_back(Submission {
                finished,
                _held: Box::new(ManuallyDrop::into_inner(held)),
            }),
            Err(error) => {
                enqueued?;
                return Err(error.into());
            }
        }
        Ok(enqueued?)
    }
}

/// A place in a [`Stream`]'s work: see [`Stream::mark`].
pub struct Marker(Owned<Event>);

impl Marker {
    pub(crate) fn enqueue(&self, stream: &cuda_core::Stream) -> Result<(), DriverError> {
        // SAFETY: the stream is live and the caller made its context current.
        unsafe { self.enqueue_raw(stream.cu_stream()) }
    }

    /// Order an external consumer after this recording without waiting
    /// on the host. CUDA takes the current recording by value.
    ///
    /// # Safety
    /// `stream` must be a live CUDA stream of this device or a CUDA
    /// default stream handle.
    pub unsafe fn wait_on(&self, stream: sys::CUstream) -> Result<(), RuntimeError> {
        self.0.context().bind_to_thread()?;
        // SAFETY: the caller owns the stream through this call.
        Ok(unsafe { self.enqueue_raw(stream) }?)
    }

    unsafe fn enqueue_raw(&self, stream: sys::CUstream) -> Result<(), DriverError> {
        // SAFETY: the stream and recorded event are both live. CUDA
        // permits cuStreamWaitEvent across device contexts.
        unsafe { sys::cuStreamWaitEvent(stream, self.0.cu_event(), 0) }.result()
    }

    /// Waits until the work before the mark is done. An error is the device's: that work may not have run.
    ///
    /// The mark's CUDA context is the calling thread's current one after this.
    pub fn wait(&self) -> Result<(), RuntimeError> {
        // Not through cuda-core, which would take an error the context has yet to report for this call's own.
        // SAFETY: the context is live. Only this thread's current context changes.
        unsafe { sys::cuCtxSetCurrent(self.0.context().cu_ctx()) }.result()?;
        // SAFETY: the event is live.
        Ok(unsafe { sys::cuEventSynchronize(self.0.cu_event()) }.result()?)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.running.is_empty() {
            // Even finished submissions wait for the last: dropping one runs its buffers' owners, which may
            // take long or panic.
            let work = Retired::Work(take(&mut self.running), self.raw.clone());
            self.raw.retirement().take(work);
        }
    }
}
