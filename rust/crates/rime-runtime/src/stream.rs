use std::collections::VecDeque;
use std::mem::{ManuallyDrop, take};
use std::sync::Arc;

use cuda_core::completion::retain_until_complete;
use cuda_core::{Context, DriverError, Event, IntoResult, RawDeviceBuffer, memset_d8_async, sys};

use crate::error::INVALID_CONTEXT;
use crate::owned::{Owned, Unreported};
use crate::{Graph, Launch, RuntimeError};

/// A queue of work on one device, run in the order it is put there.
///
/// Every submission borrows the stream mutably, so one submission is never split by another, and
/// the CUDA handle never leaves this type.
///
/// A submission holds its buffers until the stream finds it finished, in
/// [`synchronize`](Self::synchronize) or any later call. Until then another stream may read what it
/// reads, but using what it writes fails there with `CUDA_ERROR_NOT_READY`.
pub struct Stream {
    raw: Owned<Arc<cuda_core::Stream>>,
    running: VecDeque<Submission>,
}

struct Submission {
    finished: Event,
    /// Leases on its buffers, and whatever else its work reads.
    _held: Box<dyn Send>,
}

impl Stream {
    pub(crate) fn new(raw: Arc<cuda_core::Stream>) -> Self {
        Self {
            raw: Owned::new(raw.context().clone(), raw),
            running: VecDeque::new(),
        }
    }

    pub(crate) fn raw(&self) -> &Arc<cuda_core::Stream> {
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
        self.submit(&context, &buffers, work.function.clone(), |raw| {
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
    pub fn replay(&mut self, graph: &mut Graph) -> Result<(), RuntimeError> {
        let executable = graph.executable.clone();
        self.submit(
            graph.context(),
            &graph.buffers,
            graph.executable.clone(),
            |raw| {
                raw.context().bind_to_thread()?;
                // SAFETY: the submission holds the graph and its buffers. CUDA wants one thread at a time on
                // a graph, which `&mut` gives.
                unsafe { sys::cuGraphLaunch(executable.launchable(), raw.cu_stream()) }.result()
            },
        )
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
    pub(crate) fn submit(
        &mut self,
        context: &Arc<Context>,
        buffers: &[(RawDeviceBuffer, bool)],
        kept: impl Send + 'static,
        enqueue: impl FnOnce(&Arc<cuda_core::Stream>) -> Result<(), DriverError>,
    ) -> Result<(), RuntimeError> {
        if context != self.raw.context() {
            return Err(INVALID_CONTEXT.into());
        }
        while let Some(submission) = self.running.front() {
            // An error here is an earlier failure, reported before any new work goes on.
            if !submission.finished.query()? {
                break;
            }
            self.running.pop_front();
        }
        let mut leases = Vec::with_capacity(buffers.len());
        for (storage, written) in buffers {
            leases.push(storage.acquire(&self.raw, *written, false)?);
        }
        // Leaked where nothing will show that the work is done: a panic, or an event that fails.
        let held = ManuallyDrop::new((leases, kept));
        // This may have put work on the stream even where it failed, so it is held either way.
        let enqueued = enqueue(&self.raw);
        match self.raw.record_event(None) {
            Ok(finished) => self.running.push_back(Submission {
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

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.running.is_empty() {
            // With an error still to report the call below would fail, and leak.
            let _unreported = Unreported::take(self.raw.context());
            // Even finished submissions go along: dropping one runs its buffers' owners, and if one
            // panicked here, the unfinished ones would be dropped too. If this call fails it has
            // leaked what it was given, which is all that is safe.
            let _ = retain_until_complete((take(&mut self.running), self.raw.clone()), &self.raw);
        }
    }
}
