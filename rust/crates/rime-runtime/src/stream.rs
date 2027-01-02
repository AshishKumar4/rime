use std::collections::VecDeque;
use std::mem::take;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use cuda_core::{Context, DriverError, IntoResult, RawDeviceBuffer, memset_d8_async, sys};

use crate::error::INVALID_CONTEXT;
use crate::gpu::{EventPool, PooledEvent, Transfers};
use crate::graph::{Host, Hosted, Rendezvous};
use crate::retire::{RawStream, Retired, Retirement};
use crate::{Graph, Launch, RuntimeError, Tensor};

/// What [`Stream::replay_with_dynamic_work`] lets a replay change: its header, and the entries of its tables, whose
/// lengths are the capacities the step asked for ([`Step::dynamic_work_header_with`](crate::Step)).
pub struct DynamicWorkPatch<'a> {
    pub header: &'a mut crate::DynamicWorkHeader,
    pub rows: &'a mut [crate::dynamic_work::RowKv],
    pub stages: &'a mut [u32],
    pub aux: &'a mut [u32],
}

struct PreparedDynamicWork {
    header: crate::DynamicWorkHeader,
    header_changed: bool,
    tables_changed: bool,
}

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
    events: Arc<EventPool>,
    /// Whether `running.back().finished` marks the exact tail of `raw` with nothing enqueued since.
    tail_marked: bool,
}

pub(crate) struct Submission {
    pub(crate) finished: Option<Marker>,
    /// Leases on its buffers, and whatever else its work reads.
    _held: Box<dyn Send>,
}

struct Reserved {
    finished: Marker,
    resources: Box<dyn Send>,
}

impl Stream {
    pub(crate) fn new(
        raw: Arc<cuda_core::Stream>,
        retirement: &Retirement,
        uploads: &Arc<Transfers>,
        events: &Arc<EventPool>,
    ) -> Self {
        Self {
            raw: RawStream::new(raw, retirement.clone()),
            running: VecDeque::new(),
            uploads: uploads.clone(),
            events: events.clone(),
            tail_marked: false,
        }
    }

    pub(crate) fn upload(&mut self, tensor: &Tensor, data: &[u8]) -> Result<(), RuntimeError> {
        self.uploads.upload_slice(self.raw.context(), data.len())?.upload(self, tensor, data)
    }

    pub(crate) fn raw(&self) -> &Arc<RawStream> {
        &self.raw
    }

    /// Clears tail-mark reuse before work is enqueued directly on the underlying stream.
    pub(crate) fn invalidate_tail_mark(&mut self) {
        self.tail_marked = false;
    }

    /// Returns the underlying stream for a direct enqueue outside `submit`, clearing tail-mark reuse.
    pub(crate) fn raw_for_enqueue(&mut self) -> &Arc<RawStream> {
        self.invalidate_tail_mark();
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
    fn submit_given(
        &mut self,
        graph: &Graph,
        executable: Arc<crate::graph::Run>,
        ws_lease: Option<crate::workspace::Lease>,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
    ) -> Result<(), RuntimeError> {
        let buffers = graph.buffers(arguments, &executable);
        let network = graph.network.as_ref();
        let turn = network
            .map(|network| network.take(self.raw.cu_stream()))
            .transpose()?;
        self.submit(
            graph.context(),
            buffers,
            (executable.clone(), turn, graph.peers.clone(), ws_lease),
            |raw| {
                raw.context().bind_to_thread()?;
                let hosted = Hosted {
                    queue: None,
                    ranks: None,
                    context: graph.context(),
                    device: graph.gpu().context().cu_device(),
                    pool: graph.gpu().pool().cu_pool(),
                    host,
                    addresses: graph.addresses(),
                };
                // SAFETY: the submission holds the graphs and their buffers, and the context is current. CUDA wants
                // one thread at a time on a graph, which `&mut` gives.
                unsafe { executable.launch(raw.cu_stream(), hosted) }
            },
        )
    }

    pub fn replay_with(
        &mut self,
        graph: &mut Graph,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
    ) -> Result<(), RuntimeError> {
        graph.check_communicators()?;
        let (executable, ws_lease) = graph.give(arguments)?;
        self.submit_given(graph, executable, ws_lease, arguments, host)
    }

    fn prepare_dynamic_work(
        graph: &mut Graph,
        patch: impl FnOnce(&mut DynamicWorkPatch<'_>),
    ) -> Result<PreparedDynamicWork, RuntimeError> {
        let work = graph.dynamic_work_mut().ok_or(RuntimeError::OutOfScope)?;
        let mut header = *work.header;
        work.scratch_rows.copy_from_slice(&work.rows);
        work.scratch_stages.copy_from_slice(&work.stages);
        work.scratch_aux.copy_from_slice(&work.aux);
        patch(&mut DynamicWorkPatch {
            header: &mut header,
            rows: &mut work.scratch_rows,
            stages: &mut work.scratch_stages,
            aux: &mut work.scratch_aux,
        });
        if header.tables() != work.header.tables() || !header.validate() {
            return Err(RuntimeError::Buffers(format!(
                "a dynamic work header kernels cannot read: {header:?}"
            )));
        }
        let header_changed = header != *work.header || work.written;
        let tables_changed = work.scratch_rows != work.rows
            || work.scratch_stages != work.stages
            || work.scratch_aux != work.aux
            || work.tables_written;
        Ok(PreparedDynamicWork { header, header_changed, tables_changed })
    }

    fn apply_dynamic_work(
        &mut self,
        graph: &mut Graph,
        prepared: PreparedDynamicWork,
    ) -> Result<(), RuntimeError> {
        self.release_finished()?;
        let work = graph.dynamic_work_mut().ok_or(RuntimeError::OutOfScope)?;
        let mut write = |tensor: &Tensor, bytes: &[u8]| -> Result<(), RuntimeError> {
            if !tensor.try_write_pinned_direct(bytes)? {
                self.upload(tensor, bytes)?;
            }
            Ok(())
        };
        if prepared.header_changed {
            write(&work.memory, &prepared.header.to_le_bytes())?;
        }
        if prepared.tables_changed
            && let Some(tables) = work.tables.as_ref()
        {
            crate::graph::write_table_bytes(
                &work.scratch_rows,
                &work.scratch_stages,
                &work.scratch_aux,
                &mut work.table_bytes_buf,
            );
            write(tables, &work.table_bytes_buf)?;
        }
        *work.header = prepared.header;
        std::mem::swap(&mut work.rows, &mut work.scratch_rows);
        std::mem::swap(&mut work.stages, &mut work.scratch_stages);
        std::mem::swap(&mut work.aux, &mut work.scratch_aux);
        Ok(())
    }

    /// Replays `graph` after `patch` changes its [`DynamicWorkHeader`](crate::DynamicWorkHeader) and tables: no node
    /// is set again. Where no replay still reads them, the host writes their mapped memory directly; otherwise what
    /// changed is uploaded on the stream, after the replays before it. The tables stay where the step placed them.
    pub fn replay_with_dynamic_work(
        &mut self,
        graph: &mut Graph,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
        patch: impl FnOnce(&mut DynamicWorkPatch<'_>),
    ) -> Result<(), RuntimeError> {
        if graph.context() != self.raw.context() {
            return Err(INVALID_CONTEXT.into());
        }
        graph.check_communicators()?;
        let prepared = Self::prepare_dynamic_work(graph, patch)?;
        let (executable, ws_lease) = graph.give(arguments)?;
        self.apply_dynamic_work(graph, prepared)?;
        self.submit_given(graph, executable, ws_lease, arguments, host)
    }

    /// Hosted counterpart of [`Self::replay_with_dynamic_work`]: patches the graph's
    /// [`DynamicWorkHeader`](crate::DynamicWorkHeader) and tables on `queue`, then runs either
    /// directly or via [`Self::replay_hosted`] for multi-rank/hosted graphs.
    ///
    /// # Safety
    /// As for [`Self::replay_hosted`].
    pub unsafe fn replay_hosted_with_dynamic_work<'q>(
        queue: &'q Mutex<Self>,
        graph: &mut Graph,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
        ranks: Option<(&Rendezvous, usize)>,
        patch: impl FnOnce(&mut DynamicWorkPatch<'_>),
    ) -> Result<MutexGuard<'q, Self>, RuntimeError> {
        let prepared = Self::prepare_dynamic_work(graph, patch)?;
        // SAFETY: caller holds the same exclusive graph/buffer contract as `replay_hosted`.
        unsafe { Self::replay_hosted_inner(queue, graph, arguments, host, ranks, Some(prepared)) }
    }

    /// Order graph work on the primary queue but release it between
    /// submissions. A callback may use this device or the whole mesh.
    ///
    /// When `graph.give()` demotes a deferred single-rank capture to `Control::Device`
    /// (`!graph.waits_for_host()`), submits directly under one lock without releasing the stream.
    ///
    /// # Safety
    /// The caller holds exclusive access to the graph, its workspace and
    /// every writable binding, and prevents writes to the read-only inputs
    /// through the last submission. All ranks of a communicating program
    /// use the same rendezvous and the queues it names.
    pub unsafe fn replay_hosted<'q>(
        queue: &'q Mutex<Self>,
        graph: &mut Graph,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
        ranks: Option<(&Rendezvous, usize)>,
    ) -> Result<MutexGuard<'q, Self>, RuntimeError> {
        // SAFETY: forwarded directly to `replay_hosted_inner` under identical caller contract.
        unsafe { Self::replay_hosted_inner(queue, graph, arguments, host, ranks, None) }
    }

    unsafe fn replay_hosted_inner<'q>(
        queue: &'q Mutex<Self>,
        graph: &mut Graph,
        arguments: &[&Tensor],
        host: Option<&dyn Host>,
        ranks: Option<(&Rendezvous, usize)>,
        prepared: Option<PreparedDynamicWork>,
    ) -> Result<MutexGuard<'q, Self>, RuntimeError> {
        graph.check_communicators()?;
        let (executable, ws_lease) = graph.give(arguments)?;
        let lock = || queue.lock().unwrap_or_else(PoisonError::into_inner);
        if !graph.waits_for_host() && ranks.is_none() {
            let mut work = lock();
            if let Some(prepared) = prepared {
                if graph.context() != work.raw.context() {
                    return Err(INVALID_CONTEXT.into());
                }
                work.apply_dynamic_work(graph, prepared)?;
            }
            work.submit_given(graph, executable, ws_lease, arguments, host)?;
            return Ok(work);
        }
        let mut work = lock();
        if let Some(prepared) = prepared {
            if graph.context() != work.raw.context() {
                return Err(INVALID_CONTEXT.into());
            }
            work.apply_dynamic_work(graph, prepared)?;
        }
        let stream = work.raw.cu_stream();
        let turn = graph.network.as_ref().map(|n| n.take(stream)).transpose()?;
        let buffers = graph.buffers(arguments, &executable);
        let kept = (executable.clone(), turn, graph.peers.clone(), ws_lease);
        let held = work.reserve(graph.context(), buffers, kept)?;
        work.tail_marked = false;
        drop(work);
        let hosted = Hosted {
            queue: Some(queue),
            ranks,
            context: graph.context(),
            device: graph.gpu().context().cu_device(),
            pool: graph.gpu().pool().cu_pool(),
            host,
            addresses: graph.addresses(),
        };
        let launched = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            graph.context().bind_to_thread()?;
            // SAFETY: the queue outlives this call and the reservation
            // holds the graph and every binding. Only this invocation
            // can access its private buffers between submissions.
            unsafe { executable.launch(stream, hosted) }
        }));
        let mut work = lock();
        work.tail_marked = false;
        work.running.push_back(Submission { finished: None, _held: held.resources });
        let recorded = graph.context().bind_to_thread().and_then(|()| work.record(held.finished));
        match launched {
            Ok(result) => result?,
            Err(panic) => std::panic::resume_unwind(panic),
        }
        recorded?;
        work.tail_marked = true;
        Ok(work)
    }

    /// A mark behind everything put on the stream so far, for another thread to wait at while this stream takes
    /// more work. Reuses the tail submission's completion event when nothing else has been enqueued since.
    pub fn mark(&mut self) -> Result<Marker, RuntimeError> {
        if self.tail_marked
            && let Some(marker) = self.running.back().and_then(|submission| submission.finished.as_ref())
        {
            return Ok(marker.clone());
        }
        let context = self.raw.context();
        // Whoever waits may wait long, so it sleeps.
        let event = self.events.take(context, true)?;
        // SAFETY: the event and the stream are live, and taking the event made their context current.
        unsafe { sys::cuEventRecord(event.cu_event(), self.raw.cu_stream()) }.result()?;
        Ok(Marker(Arc::new(event)))
    }

    /// Order subsequent work after a marker, including one recorded in a
    /// peer context. CUDA takes the marker's current recording by value.
    pub fn after(&mut self, marker: &Marker) -> Result<(), RuntimeError> {
        self.raw.context().bind_to_thread()?;
        self.tail_marked = false;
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
            self.tail_marked = false;
            copy.finished.as_ref().expect("a successful copy has an event").enqueue(&self.raw)?;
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
        self.tail_marked = false;
        let context = self.raw.context();
        let event = self.events.take(context, false)?;
        // SAFETY: the event and this stream are live, `other` is as the caller says, and taking the event made their
        // context current. The wait holds what the event was when it was asked for, so the event may go after.
        unsafe {
            sys::cuEventRecord(event.cu_event(), other).result()?;
            sys::cuStreamWaitEvent(self.raw.cu_stream(), event.cu_event(), 0).result()?;
        }
        Ok(())
    }

    /// Lets go of the buffers of what is finished, for other streams to use, without waiting for the rest.
    pub fn release_finished(&mut self) -> Result<(), RuntimeError> {
        while let Some((at, marker)) = self.running.iter().enumerate()
            .find_map(|(at, submission)| Some((at, submission.finished.as_ref()?)))
        {
            if !marker.0.query()? { break; }
            for _ in 0..=at { self.running.pop_front(); }
        }
        if self.running.is_empty() {
            self.tail_marked = false;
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
        self.tail_marked = false;
        let waited = wait(&self.raw)?;
        for submission in &self.running {
            if let Some(marker) = &submission.finished {
                marker.0.mark_completed();
            }
        }
        self.running.clear();
        Ok(waited)
    }

    /// An async allocation is the first writer. Retain the storage even if
    /// acquiring or recording its completion event fails after allocation.
    pub(crate) fn allocated(&mut self, storage: &RawDeviceBuffer) -> Result<(), RuntimeError> {
        self.tail_marked = false;
        self.running.push_back(Submission { finished: None, _held: Box::new(storage.clone()) });
        let lease = storage.acquire(&self.raw, true, false)?;
        self.running.back_mut().unwrap()._held = Box::new(lease);
        let marker = Marker(Arc::new(self.events.take(self.raw.context(), true)?));
        self.record(marker)?;
        self.tail_marked = true;
        Ok(())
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
        let held = self.reserve(context, buffers, kept)?;
        self.tail_marked = false;
        // Keep ownership even if the driver cannot record the end. A
        // later event, a drain, or stream retirement can still release it.
        self.running.push_back(Submission { finished: None, _held: held.resources });
        let enqueued = enqueue(&self.raw);
        let recorded = self.record(held.finished);
        enqueued?;
        recorded?;
        self.tail_marked = true;
        Ok(())
    }

    fn reserve<'a>(
        &mut self,
        context: &Arc<Context>,
        buffers: impl IntoIterator<Item = (&'a RawDeviceBuffer, bool)>,
        kept: impl Send + 'static,
    ) -> Result<Reserved, RuntimeError> {
        if context != self.raw.context() {
            return Err(INVALID_CONTEXT.into());
        }
        self.release_finished()?;
        let finished = Marker(Arc::new(self.events.take(context, true)?));
        let buffers = buffers.into_iter();
        let mut leases = Vec::with_capacity(buffers.size_hint().0);
        for (storage, written) in buffers {
            leases.push(storage.acquire(&self.raw, written, false)?);
        }
        Ok(Reserved { finished, resources: Box::new((leases, kept)) })
    }

    fn record(&mut self, finished: Marker) -> Result<(), DriverError> {
        // SAFETY: the event and the stream are live in the current context.
        unsafe { sys::cuEventRecord(finished.0.cu_event(), self.raw.cu_stream()) }.result()?;
        self.running.back_mut().expect("just submitted").finished = Some(finished);
        Ok(())
    }
}

/// A place in a [`Stream`]'s work: see [`Stream::mark`].
#[derive(Clone)]
pub struct Marker(Arc<PooledEvent>);

impl Marker {
    pub(crate) fn cu_event(&self) -> sys::CUevent {
        self.0.cu_event()
    }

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
        self.0.wait()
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
