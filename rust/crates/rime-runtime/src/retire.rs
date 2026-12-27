use std::collections::VecDeque;
use std::mem::{ManuallyDrop, take};
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::Duration;

use cuda_core::{Context, DriverError, IntoResult, sys};

use crate::communicator::{Active, Destroying};
use crate::nccl::Nccl;
use crate::owned::Owned;
use crate::stream::Submission;

/// A device's thread that streams, their unfinished work and their memory go to when they are dropped. It lets
/// go of each once CUDA has finished with it.
///
/// cuda-core has one too, but that one calls CUDA through the context, so it takes an error the context has yet
/// to report for the call's own: the error may be lost, and what was to be let go of never is.
#[derive(Clone, Debug)]
pub(crate) struct Retirement(Sender<ManuallyDrop<Retired>>);

pub(crate) enum Retired {
    /// Submissions in the order they were made, and the stream they are on.
    Work(VecDeque<Submission>, Arc<RawStream>),
    /// Memory allocated on the stream, for the stream to free.
    Memory(sys::CUdeviceptr, Arc<RawStream>),
    Stream(Owned<Arc<cuda_core::Stream>>),
    /// One of the context's device that no graph uses any more.
    /// With whether it has failed.
    Communicator(&'static Nccl, Active, bool, Arc<Context>, Destroying),
}

impl Retirement {
    pub(crate) fn start() -> std::io::Result<Self> {
        let (sender, queue) = channel();
        let thread = std::thread::Builder::new().name("rime-retirement".into());
        thread.spawn(move || retire(&queue))?;
        Ok(Self(sender))
    }

    pub(crate) fn take(&self, retired: Retired) {
        // The thread ends after the last sender is gone. Were it not there, this would leak `retired`.
        let _ = self.0.send(ManuallyDrop::new(retired));
    }
}

fn retire(queue: &Receiver<ManuallyDrop<Retired>>) {
    const PAUSE: Duration = Duration::from_millis(1);
    let mut waiting = Vec::new();
    loop {
        let next = if waiting.is_empty() {
            queue.recv().map_err(|_| RecvTimeoutError::Disconnected)
        } else {
            queue.recv_timeout(PAUSE)
        };
        match next {
            Ok(retired) => waiting.push(retired),
            Err(RecvTimeoutError::Disconnected) if waiting.is_empty() => return,
            Err(RecvTimeoutError::Disconnected) => std::thread::sleep(PAUSE),
            Err(RecvTimeoutError::Timeout) => {}
        }
        for retired in take(&mut waiting) {
            match retired.finish() {
                Err(DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY)) => waiting.push(retired),
                Ok(()) => {
                    // Owners of buffers and streams run here. One that panics ends only itself.
                    let let_go = AssertUnwindSafe(|| drop(ManuallyDrop::into_inner(retired)));
                    let _ = catch_unwind(let_go);
                }
                // Nothing will show that it is finished, so it is leaked.
                Err(error) => {
                    retired.context().record_err(Err::<(), _>(error));
                    if let Retired::Communicator(.., destroying) = &*retired {
                        destroying.end();
                    }
                }
            }
        }
    }
}

impl Retired {
    fn context(&self) -> &Arc<Context> {
        match self {
            Self::Work(_, stream) | Self::Memory(_, stream) => stream.context(),
            Self::Stream(stream) => stream.context(),
            Self::Communicator(_, _, _, context, _) => context,
        }
    }

    /// Does what is left to do, and says whether CUDA has finished with this.
    fn finish(&self) -> Result<(), DriverError> {
        // SAFETY: the context is live. Only this thread's current context changes.
        unsafe { sys::cuCtxSetCurrent(self.context().cu_ctx()) }.result()?;
        match self {
            // Work on a stream ends in order, so all of it is finished once the last is.
            Self::Work(work, stream) => {
                // SAFETY: the event or, after a recording failure, the
                // stream itself is retained until this query succeeds.
                unsafe {
                    match work.back().and_then(|last| last.finished.as_ref()) {
                        Some(event) => sys::cuEventQuery(event.cu_event()),
                        None => sys::cuStreamQuery(stream.cu_stream()),
                    }
                }.result()
            }
            Self::Memory(address, stream) => {
                // SAFETY: the stream is live, and whatever used the memory held it until it was done.
                unsafe { sys::cuMemFreeAsync(*address, stream.cu_stream()) }.result()
            }
            // SAFETY: the stream is live.
            Self::Stream(stream) => unsafe { sys::cuStreamQuery(stream.cu_stream()) }.result(),
            Self::Communicator(nccl, handle, failed, _, _) => {
                // SAFETY: nothing else has the handle now.
                unsafe { nccl.destroy(handle.handle, *failed) }
                    .map_err(|_| DriverError(sys::cudaError_enum_CUDA_ERROR_UNKNOWN))
            }
        }
    }
}

/// A stream of cuda-core's. Its last use over, it goes to the device's retirement thread, which drops it once
/// it is idle: one still busy cuda-core would hand to its own.
pub(crate) struct RawStream {
    stream: ManuallyDrop<Owned<Arc<cuda_core::Stream>>>,
    retirement: Retirement,
}

impl RawStream {
    pub(crate) fn new(stream: Arc<cuda_core::Stream>, retirement: Retirement) -> Arc<Self> {
        Arc::new(Self {
            stream: ManuallyDrop::new(Owned::new(stream.context().clone(), stream)),
            retirement,
        })
    }

    pub(crate) fn retirement(&self) -> &Retirement {
        &self.retirement
    }
}

impl Deref for RawStream {
    type Target = Arc<cuda_core::Stream>;

    fn deref(&self) -> &Self::Target {
        &self.stream
    }
}

impl Drop for RawStream {
    fn drop(&mut self) {
        // SAFETY: nothing uses the field after this.
        let stream = unsafe { ManuallyDrop::take(&mut self.stream) };
        self.retirement.take(Retired::Stream(stream));
    }
}
