use std::collections::HashMap;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use cuda_core::{Context, DriverError, IntoResult, sys};
use rime_graph::Kind;

use crate::nccl::Part;
use crate::communicator::Window;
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
    enroll: Sender<Vec<Window>>,
    registered: Receiver<Result<Vec<Window>, RuntimeError>>,
    go: Sender<()>,
    thread: JoinHandle<Option<Result<Vec<Captured>, RuntimeError>>>,
}

impl Capture {
    pub(crate) fn ready(
        gpu: &Gpu, collectives: Vec<Uncaptured>,
    ) -> Result<Self, RuntimeError> {
        // Nothing runs on it. NCCL puts the collectives there while they are captured.
        let stream = gpu.stream()?;
        let context = gpu.context().clone();
        let (go, wait) = channel();
        let (enroll, groups) = channel::<Vec<Window>>();
        let (report, registered) = channel();
        let (tell, ready) = channel();
        let thread = std::thread::Builder::new().name("rime-capture".into());
        let run = move || {
            let bound = context.bind_to_thread();
            let is_bound = bound.is_ok();
            // Neither end is gone but where the caller has given up.
            let _ = tell.send(bound);
            if !is_bound { return None; }
            let mut windows = groups.recv().ok()?;
            let mut outcome = Ok(());
            // Visit every group even on failure. Peers of other groups
            // may already be in their registration calls.
            for window in &mut windows { outcome = outcome.and(window.register()); }
            report.send(outcome.map(|()| windows)).ok()?;
            let told = wait.recv().is_ok();
            // SAFETY: `go` takes the caller's promise, and only it has this go on.
            told.then(|| unsafe { capture(&context, &stream, &collectives) })
        };
        let thread = thread.spawn(run).map_err(RuntimeError::Thread)?;
        ready.recv().expect("the thread says whether it is ready")?;
        Ok(Self { enroll, registered, go, thread })
    }

    pub(crate) fn register(&self, groups: Vec<Window>) -> Result<Vec<Window>, RuntimeError> {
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

/// Complete structural fingerprint of a captured child graph (including nested child graphs):
/// ordered node `(depth, CUgraphNodeType, kernel CUfunction)` entries and canonical dependency
/// edges `(depth, sub_graph_ordinal, from_idx, to_idx)`.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct ChildTopology {
    nodes: Vec<(u32, sys::CUgraphNodeType, usize)>,
    edges: Vec<(u32, usize, usize, usize)>,
}

/// A stream-captured child CUDA graph (NCCL collective or pure-GPU [`Step::captured_external_call`]),
/// held until embedded into a step's monolithic graph.
pub(crate) struct Captured {
    /// Null once moved into a parent graph.
    pub(crate) graph: sys::CUgraph,
    /// NCCL destroys a communicator only after its last graph has gone (`None` for external captures).
    _among: Option<Communicator>,
    /// Whether it calls the host or uses events, which CUDA runs in no conditional graph body:
    /// NCCL's graph does where it reaches another machine.
    pub(crate) calls_host: bool,
    pub(crate) empty: bool,
    /// Exact topology fingerprint (node types, kernel functions, edges, nested child graphs) for
    /// deterministic topology-change detection before `cuGraphExecChildGraphNodeSetParams`.
    pub(crate) topology: ChildTopology,
    context: Arc<Context>,
}

// SAFETY: the driver lets any thread use a graph, one at a time.
unsafe impl Send for Captured {}
// SAFETY: immutable after construction; `graph` is cleared only under unique ownership
// (`Arc::get_mut` when moving into a parent graph or in `Drop`).
unsafe impl Sync for Captured {}

impl Captured {
    /// Captures stream-ordered work emitted by `record` on `stream` under relaxed capture mode,
    /// inspecting the resulting graph for emptiness and host/event nodes.
    ///
    /// # Safety
    /// `stream` must be idle and unused by other threads, and `context` must be current on this thread.
    pub(crate) unsafe fn capture_on_stream(
        context: &Arc<Context>,
        stream: sys::CUstream,
        among: Option<Communicator>,
        record: impl FnOnce(sys::CUstream) -> Result<(), RuntimeError>,
    ) -> Result<Self, RuntimeError> {
        // Relaxed, as NCCL or external GPU libraries may allocate/init while captured without blocking other threads.
        let mode = sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
        // SAFETY: the caller's promise.
        unsafe { sys::cuStreamBeginCapture_v2(stream, mode) }.result()?;
        let started = record(stream);
        context.bind_to_thread()?;
        let mut graph = null_mut();
        // SAFETY: this ends what began above, whatever became of `record`.
        let ended = unsafe { sys::cuStreamEndCapture(stream, &mut graph) }.result();
        let mut captured = Self {
            graph,
            _among: among,
            calls_host: false,
            empty: false,
            topology: ChildTopology::default(),
            context: context.clone(),
        };
        started?;
        ended?;
        if graph.is_null() {
            // CUDA's way to say that something invalidated the capture.
            let invalidated = sys::cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
            return Err(DriverError(invalidated).into());
        }
        let (calls_host, topology) = Self::inspect(graph)?;
        captured.empty = topology.nodes.is_empty();
        captured.calls_host = calls_host;
        captured.topology = topology;
        Ok(captured)
    }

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
        // SAFETY: the caller's promise.
        unsafe {
            Self::capture_on_stream(context, stream, Some(among.clone()), |raw| {
                among.start(*kind, from, parts, raw)
            })
        }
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

    fn edges(graph: sys::CUgraph) -> Result<Vec<(sys::CUgraphNode, sys::CUgraphNode)>, DriverError> {
        let mut count = 0;
        // SAFETY: `graph` is live; passing null buffers queries only the edge count.
        unsafe { sys::cuGraphGetEdges_v2(graph, null_mut(), null_mut(), null_mut(), &mut count) }.result()?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut from = vec![null_mut(); count];
        let mut to = vec![null_mut(); count];
        // SAFETY: `from` and `to` each have capacity for `count` node handles.
        unsafe { sys::cuGraphGetEdges_v2(graph, from.as_mut_ptr(), to.as_mut_ptr(), null_mut(), &mut count) }.result()?;
        from.truncate(count);
        to.truncate(count);
        Ok(from.into_iter().zip(to).collect())
    }

    /// Walks `graph` (recursing into nested child graphs) to check CUDA's conditional-body
    /// restrictions and record its complete [`ChildTopology`] (node types, kernel `CUfunction`s,
    /// and dependency edges).
    fn inspect(graph: sys::CUgraph) -> Result<(bool, ChildTopology), DriverError> {
        let mut calls_host = false;
        let mut topology = ChildTopology::default();
        let mut next_graph_ord = 0usize;
        let mut graphs = vec![(0u32, graph)];
        while let Some((depth, current)) = graphs.pop() {
            let graph_ord = next_graph_ord;
            next_graph_ord += 1;
            let nodes = Self::nodes(current)?;
            let mut index_of = HashMap::with_capacity(nodes.len());
            for (idx, &node) in nodes.iter().enumerate() {
                index_of.insert(node as usize, idx);
            }
            let mut graph_edges = Vec::new();
            for (src, dst) in Self::edges(current)? {
                let Some(&src_i) = index_of.get(&(src as usize)) else { continue };
                let Some(&dst_i) = index_of.get(&(dst as usize)) else { continue };
                graph_edges.push((src_i, dst_i));
            }
            graph_edges.sort_unstable();
            for (src_i, dst_i) in graph_edges {
                topology.edges.push((depth, graph_ord, src_i, dst_i));
            }
            let mut child_graphs = Vec::new();
            for node in nodes {
                let mut kind = 0;
                // SAFETY: the node is of a live graph.
                unsafe { sys::cuGraphNodeGetType(node, &mut kind) }.result()?;
                let func_addr = if kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL {
                    // SAFETY: zero-initialized POD struct populated by `cuGraphKernelNodeGetParams_v2`.
                    let mut params: sys::CUDA_KERNEL_NODE_PARAMS_v2 = unsafe { std::mem::zeroed() };
                    // SAFETY: `node` is a live `CU_GRAPH_NODE_TYPE_KERNEL` node in `current`.
                    unsafe { sys::cuGraphKernelNodeGetParams_v2(node, &mut params) }.result()?;
                    params.func as usize
                } else {
                    0
                };
                topology.nodes.push((depth, kind, func_addr));
                if kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_GRAPH {
                    let mut child = null_mut();
                    // SAFETY: this is a child graph node, still owned by the live capture.
                    unsafe { sys::cuGraphChildGraphNodeGetGraph(node, &mut child) }.result()?;
                    child_graphs.push((depth + 1, child));
                }
                if matches!(
                    kind,
                    sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_HOST
                        | sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EVENT_RECORD
                        | sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_WAIT_EVENT
                ) {
                    calls_host = true;
                }
            }
            for child in child_graphs.into_iter().rev() {
                graphs.push(child);
            }
        }
        Ok((calls_host, topology))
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
