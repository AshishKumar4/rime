use std::collections::VecDeque;
use std::mem::{ManuallyDrop, take};
use std::sync::Arc;

use cuda_async::cuda_graph::CudaGraph;
use cuda_async::device_operation::{DeviceOp, ExecutionContext, value, with_context};
use cuda_async::error::DeviceError;
use cuda_core::completion::retain_until_complete;
use cuda_core::{Context, DriverError, Event, RawDeviceBuffer};

use crate::{Launch, RuntimeError};

/// A queue of work on one device, run in the order it is put there.
///
/// Every submission borrows the stream mutably, so one submission is never split by another, and
/// the CUDA handle never leaves this type.
///
/// A submission holds its buffers until the stream finds it finished, in
/// [`synchronize`](Self::synchronize) or any later call. Until then another stream may read what it
/// reads, but using what it writes fails there with `CUDA_ERROR_NOT_READY`.
pub struct Stream {
    raw: Arc<cuda_core::Stream>,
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
            raw,
            running: VecDeque::new(),
        }
    }

    pub(crate) fn raw(&self) -> &Arc<cuda_core::Stream> {
        &self.raw
    }

    /// Puts `launch` on the stream and returns without waiting for it. A launch refused because the
    /// stream is another device's, or because a buffer is in use, has changed nothing.
    pub fn run(&mut self, mut launch: Launch) -> Result<(), RuntimeError> {
        let buffers = take(&mut launch.buffers);
        self.submit(&buffers, (), |raw| {
            launch.enqueue(&ExecutionContext::new(raw.clone()))
        })
    }

    /// Puts every launch in `graph` on the stream as one submission, without waiting for it.
    pub fn replay(&mut self, graph: &mut Graph) -> Result<(), RuntimeError> {
        let recorded = graph.recorded.launch();
        self.submit(&graph.buffers, (), |raw| {
            // SAFETY: the submission holds the graph's buffers. CUDA wants one thread at a time on a
            // graph, which `&mut` gives.
            unsafe { recorded.execute(&ExecutionContext::new(raw.clone())) }
        })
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
    /// to put work on the stream. The leases and `kept` are held until that work is finished.
    pub(crate) fn submit(
        &mut self,
        buffers: &[(RawDeviceBuffer, bool)],
        kept: impl Send + 'static,
        enqueue: impl FnOnce(&Arc<cuda_core::Stream>) -> Result<(), DeviceError>,
    ) -> Result<(), RuntimeError> {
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
            // Even finished submissions go along: dropping one runs its buffers' owners, and if one
            // panicked here, the unfinished ones would be dropped too. If this call fails it has
            // leaked what it was given, which is all that is safe.
            let _ = retain_until_complete((take(&mut self.running), self.raw.clone()), &self.raw);
        }
    }
}

/// Launches recorded once into a CUDA graph, to be put on a stream together.
///
/// It holds the kernels and buffers of its launches. A replay reads whatever the buffers hold by
/// then, so [`Tensor::write`](crate::Tensor::write) changes its inputs.
pub struct Graph {
    recorded: CudaGraph<Result<(), DeviceError>>,
    buffers: Vec<(RawDeviceBuffer, bool)>,
}

impl Graph {
    pub(crate) fn record(
        context: &Arc<Context>,
        mut launches: Vec<Launch>,
    ) -> Result<Self, RuntimeError> {
        let mut buffers = Vec::new();
        for launch in &mut launches {
            buffers.append(&mut launch.buffers);
        }
        if (buffers.iter()).any(|(storage, _)| storage.context() != context) {
            return Err(RuntimeError::invalid_context());
        }
        // CUDA records whatever reaches the stream meanwhile, so it is one nothing else can reach.
        let stream = context.new_stream()?;
        let record = with_context(move |context| {
            let mut launches = launches.into_iter();
            value(launches.try_for_each(|launch| launch.enqueue(context)))
        });
        let mut recorded = CudaGraph::capture(stream, record)?;
        recorded.take_output().transpose()?;
        Ok(Self { recorded, buffers })
    }
}
