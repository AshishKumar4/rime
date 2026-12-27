use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use cuda_core::{Context, DriverError, IntoResult, sys};
use rime_graph::Kind;

use crate::nccl::Part;
use crate::communicator::Window;
use crate::workspace::OnePiece;
use crate::{Communicator, Gpu, RuntimeError, Stream};

/// A collective for NCCL to make a graph of.
pub(crate) struct Uncaptured {
    pub(crate) among: Communicator,
    pub(crate) kind: Kind,
    /// Whom each rank gets from, for a permutation.
    pub(crate) from: Vec<usize>,
    pub(crate) parts: Vec<Part>,
}

/// A thread that will have NCCL make a graph of each of some collectives.
///
/// It has all it needs before the ranks agree: once they have, others wait in NCCL for each of its captures.
/// And NCCL is asked on a thread of its own because it puts off what a thread asks within a group
/// (`ncclGroupStart`) until the group ends, and the caller's thread may be in one.
pub(crate) struct Capture {
    enroll: Sender<Vec<Communicator>>,
    registered: Receiver<Result<Vec<Window>, RuntimeError>>,
    go: Sender<()>,
    thread: JoinHandle<Option<Result<Vec<Captured>, RuntimeError>>>,
}

impl Capture {
    pub(crate) fn ready(
        gpu: &Gpu, collectives: Vec<Uncaptured>, memory: Option<Arc<OnePiece>>,
    ) -> Result<Self, RuntimeError> {
        // Nothing runs on it. NCCL puts the collectives there while they are captured.
        let stream = gpu.stream()?;
        let context = gpu.context().clone();
        let (go, wait) = channel();
        let (enroll, groups) = channel::<Vec<Communicator>>();
        let (report, registered) = channel();
        let (tell, ready) = channel();
        let thread = std::thread::Builder::new().name("rime-capture".into());
        let run = move || {
            let bound = context.bind_to_thread();
            let is_bound = bound.is_ok();
            // Neither end is gone but where the caller has given up.
            let _ = tell.send(bound);
            if !is_bound { return None; }
            let groups = groups.recv().ok()?;
            let mut windows = Vec::new();
            let mut outcome = Ok(());
            // Visit every group even on failure. Peers of other groups
            // may already be in their registration calls.
            for among in groups {
                let memory = memory.as_ref().expect("an agreed collective allocation");
                match among.register(memory) {
                    Ok(window) => windows.extend(window),
                    Err(error) => outcome = outcome.and(Err(error)),
                }
            }
            report.send(outcome.map(|()| windows)).ok()?;
            let told = wait.recv().is_ok();
            // SAFETY: `go` takes the caller's promise, and only it has this go on.
            told.then(|| unsafe { capture(&context, &stream, &collectives) })
        };
        let thread = thread.spawn(run).map_err(RuntimeError::Thread)?;
        ready.recv().expect("the thread says whether it is ready")?;
        Ok(Self { enroll, registered, go, thread })
    }

    pub(crate) fn register(&self, groups: Vec<Communicator>) -> Result<Vec<Window>, RuntimeError> {
        self.enroll.send(groups).expect("the thread is ready");
        self.registered.recv().expect("the thread reports registration")
    }

    /// Captures the collectives, in their order.
    ///
    /// # Safety
    /// As for [`Communicator::start`], of the parts of each.
    pub(crate) unsafe fn go(self) -> Result<Vec<Captured>, RuntimeError> {
        self.go.send(()).expect("the thread waits for this");
        match self.thread.join() {
            Ok(captured) => captured.expect("it was told to go on"),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

/// Captures each of `collectives`, or returns the first failure. The rest are captured all the same: other
/// ranks may be waiting in NCCL for this one to come to them.
///
/// # Safety
/// As for [`Capture::go`]. `context` must be current, and `stream` be of it.
unsafe fn capture(
    context: &Arc<Context>,
    stream: &Stream,
    collectives: &[Uncaptured],
) -> Result<Vec<Captured>, RuntimeError> {
    let mut captured = Vec::with_capacity(collectives.len());
    let mut outcome = Ok(());
    for collective in collectives {
        // SAFETY: the caller's promise, and nothing else uses the stream.
        let graph = unsafe { Captured::new(context, collective, stream.raw().cu_stream()) };
        match graph {
            Ok(graph) => captured.push(graph),
            Err(error) if outcome.is_ok() => outcome = Err(error),
            Err(_) => {}
        }
    }
    outcome.map(|()| captured)
}

/// The graph NCCL makes of a collective, until it is part of a step's.
///
/// Each collective has one of its own. NCCL may call the host before the collective runs, and gives such a call
/// nothing to wait for beyond the graph it is captured in, not even the one of the collective before.
pub(crate) struct Captured {
    /// Null once it is part of a step's.
    pub(crate) graph: sys::CUgraph,
    pub(crate) among: Communicator,
    /// Whether it calls the host or uses events, which CUDA runs in no loop of a graph: NCCL's graph does where it
    /// reaches another machine.
    pub(crate) calls_host: bool,
    pub(crate) empty: bool,
    context: Arc<Context>,
}

// SAFETY: the driver lets any thread use a graph, one at a time.
unsafe impl Send for Captured {}

impl Captured {
    /// # Safety
    /// As for [`Communicator::start`]. `stream` must be idle and no other thread may use it, and its context,
    /// `context`, must be current.
    unsafe fn new(
        context: &Arc<Context>,
        collective: &Uncaptured,
        stream: sys::CUstream,
    ) -> Result<Self, RuntimeError> {
        let Uncaptured {
            among,
            kind,
            from,
            parts,
            ..
        } = collective;
        // Relaxed, as NCCL may allocate and connect while it is captured, and other threads go on as ever.
        let mode = sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
        // SAFETY: the caller's promise.
        unsafe { sys::cuStreamBeginCapture_v2(stream, mode) }.result()?;
        // SAFETY: the caller's promise.
        let started = unsafe { among.start(*kind, from, parts, stream) };
        let mut graph = null_mut();
        // SAFETY: this ends what began above, whatever became of it.
        let ended = unsafe { sys::cuStreamEndCapture(stream, &mut graph) }.result();
        let mut captured = Self {
            graph,
            among: among.clone(),
            calls_host: false,
            empty: false,
            context: context.clone(),
        };
        started?;
        ended?;
        if graph.is_null() {
            // CUDA's way to say that something invalidated the capture.
            let invalidated = sys::cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
            return Err(DriverError(invalidated).into());
        }
        let nodes = Self::nodes(graph)?;
        captured.empty = nodes.is_empty();
        captured.calls_host = Self::calls_host(nodes)?;
        Ok(captured)
    }

    fn nodes(graph: sys::CUgraph) -> Result<Vec<sys::CUgraphNode>, DriverError> {
        let mut count = 0;
        // SAFETY: the graph is live, and given no array CUDA writes only the count.
        unsafe { sys::cuGraphGetNodes(graph, null_mut(), &mut count) }.result()?;
        let mut nodes = vec![null_mut(); count];
        if count > 0 {
            // SAFETY: the array has room for `count` nodes.
            unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count) }.result()?;
        }
        Ok(nodes)
    }

    /// CUDA's conditional-body restrictions extend to all child graphs in the capture.
    fn calls_host(mut nodes: Vec<sys::CUgraphNode>) -> Result<bool, DriverError> {
        while let Some(node) = nodes.pop() {
            let mut kind = 0;
            // SAFETY: the node is of a live graph.
            unsafe { sys::cuGraphNodeGetType(node, &mut kind) }.result()?;
            if kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_GRAPH {
                let mut child = null_mut();
                // SAFETY: this is a child graph node, still owned by the live capture.
                unsafe { sys::cuGraphChildGraphNodeGetGraph(node, &mut child) }.result()?;
                nodes.extend(Self::nodes(child)?);
            }
            if matches!(
                kind,
                sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_HOST
                    | sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EVENT_RECORD
                    | sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_WAIT_EVENT
            ) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl Drop for Captured {
    fn drop(&mut self) {
        if !self.graph.is_null() {
            // SAFETY: nothing else has the graph, and it is part of no other.
            let destroyed = unsafe { sys::cuGraphDestroy(self.graph) };
            self.context.record_err(destroyed.result());
        }
    }
}
