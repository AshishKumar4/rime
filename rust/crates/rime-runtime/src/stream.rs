use std::sync::Arc;

use cuda_async::cuda_graph::CudaGraph;
use cuda_async::device_operation::{DeviceOp, ExecutionContext, value, with_context};
use cuda_async::error::DeviceError;
use cuda_core::Context;

use crate::{Launch, RuntimeError};

/// A queue of work on one device, run in the order it is put there.
///
/// Every submission borrows the stream mutably, so one submission is never split by another, and
/// the CUDA handle never leaves this type. Work that shares a tensor across two streams is not
/// ordered: while one stream is writing it, using it on the other fails with
/// `CUDA_ERROR_NOT_READY`.
#[derive(Debug)]
pub struct Stream {
    raw: Arc<cuda_core::Stream>,
}

impl Stream {
    pub(crate) fn new(raw: Arc<cuda_core::Stream>) -> Self {
        Self { raw }
    }

    pub(crate) fn raw(&self) -> &Arc<cuda_core::Stream> {
        &self.raw
    }

    /// Puts `launch` on the stream and returns without waiting for it. A launch that is refused
    /// because a buffer or the device is not usable here has changed nothing.
    pub fn run(&mut self, launch: Launch) -> Result<(), RuntimeError> {
        Ok(launch.enqueue(&ExecutionContext::new(self.raw.clone()))?)
    }

    /// Puts every launch in `graph` on the stream as one submission, without waiting for it.
    pub fn replay(&mut self, graph: &mut Graph) -> Result<(), RuntimeError> {
        let context = ExecutionContext::new(self.raw.clone());
        // SAFETY: `context` takes the graph and its buffers' leases, and keeps them until this
        // stream is done. CUDA wants one thread at a time on a graph, which `&mut` gives.
        Ok(unsafe { graph.recorded.launch().execute(&context) }?)
    }

    /// Waits for everything put on the stream so far.
    pub fn synchronize(&mut self) -> Result<(), RuntimeError> {
        Ok(self.raw.synchronize()?)
    }
}

/// Launches recorded once into a CUDA graph, to be put on a stream together.
///
/// It holds the kernels and buffers of its launches. A replay reads whatever the buffers hold by
/// then, so [`Tensor::write`](crate::Tensor::write) changes its inputs.
pub struct Graph {
    recorded: CudaGraph<Result<(), DeviceError>>,
}

impl Graph {
    pub(crate) fn record(
        context: &Arc<Context>,
        launches: Vec<Launch>,
    ) -> Result<Self, RuntimeError> {
        // CUDA records whatever reaches the stream meanwhile, so it is one nothing else can reach.
        let stream = context.new_stream()?;
        let record = with_context(move |context| {
            let mut launches = launches.into_iter();
            value(launches.try_for_each(|launch| launch.enqueue(context)))
        });
        let mut recorded = CudaGraph::capture(stream, record)?;
        recorded.take_output().transpose()?;
        Ok(Self { recorded })
    }
}
