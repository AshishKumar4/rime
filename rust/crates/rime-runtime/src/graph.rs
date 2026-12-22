use std::ptr::null_mut;
use std::sync::Arc;

use cuda_core::{Context, DriverError, IntoResult, RawDeviceBuffer, sys};
use rime_graph::{Access, Kind, Memory, Plan, Program, Schedule};
use rime_ptx::codegen::tma::BufferDType;

use crate::communicator::Network;
use crate::error::INVALID_CONTEXT;
use crate::kernel::Buffer;
use crate::nccl::Part;
use crate::owned::Owned;
use crate::schedule::schedule;
use crate::step::{Action, Frame, Pair, Slot};
use crate::work::{EntryPoint, Param, Work, add_node, zeroed_node};
use crate::{Communicator, Gpu, RuntimeError, Step, Stream};

/// A [`Step`] built into one CUDA graph, to be put on a stream again and again.
///
/// It holds the step's kernels, tensors and workspace. A replay reads whatever the tensors hold by then,
/// so [`Tensor::write`](crate::Tensor::write) changes its inputs.
pub struct Graph {
    pub(crate) executable: Arc<Executable>,
    /// The tensors it uses and its workspace, and whether it writes each.
    pub(crate) buffers: Vec<(RawDeviceBuffer, bool)>,
    /// That of its device, if it has collectives.
    pub(crate) network: Option<Arc<Network>>,
    plan: StepPlan,
}

/// The checked plan of a [`Step`], or of one turn of a loop in it.
pub struct StepPlan {
    pub program: Program,
    pub plan: Plan,
    /// The plan of each loop's turn, by the loop's place among the operations.
    pub loops: Vec<(usize, StepPlan)>,
    /// The step's slot for each of the program's tensors.
    pub(crate) slots: Vec<usize>,
}

impl StepPlan {
    /// The program and plan as JSON, with those of each loop in `loops`: see
    /// [`rime_graph::certificate`].
    pub fn certificate(&self) -> String {
        let loops: Vec<String> = (self.loops.iter())
            .map(|(op, turn)| format!("[{op}, {}]", turn.certificate()))
            .collect();
        let own = rime_graph::certificate(&self.program, &self.plan);
        format!("{{\"step\": {own}, \"loops\": [{}]}}", loops.join(", "))
    }

    /// Plans `frame`, its loops first, and checks each plan against its operations.
    fn make(slots: &mut [Slot], frame: &Frame) -> Result<Self, RuntimeError> {
        let mut loops = Vec::new();
        for (op, node) in frame.nodes.iter().enumerate() {
            if let Action::Loop {
                workspace, body, ..
            } = &node.action
            {
                let turn = Self::make(slots, body)?;
                // A turn is over before the next, so every turn can use the same memory.
                slots[*workspace].bytes = turn.plan.bytes;
                slots[*workspace].least = turn.plan.bound.bytes;
                loops.push((op, turn));
            }
        }
        let mut program = Program {
            tensors: Vec::new(),
            ops: Vec::new(),
        };
        let mut used = Vec::new();
        let mut places = vec![None; slots.len()];
        for node in &frame.nodes {
            let mut accesses = node.accesses.clone();
            for access in &mut accesses {
                let slot = access.tensor;
                access.tensor = *places[slot].get_or_insert_with(|| {
                    program.tensors.push(match &slots[slot] {
                        Slot {
                            tensor: Some(tensor),
                            bytes,
                            ..
                        } => Memory::At {
                            start: tensor.storage().cu_deviceptr(),
                            bytes: *bytes,
                        },
                        Slot {
                            frame: owner,
                            bytes,
                            least,
                            ..
                        } if *owner == frame.id => Memory::Workspace {
                            bytes: *bytes,
                            least: *least,
                        },
                        // Workspace of a frame around this one. The loop there uses it, and its other
                        // such workspace, all at once, so none of them share memory.
                        _ => Memory::Elsewhere,
                    });
                    used.push(slot);
                    used.len() - 1
                });
            }
            program.ops.push(accesses);
        }
        let plan = rime_graph::plan(&program)?;
        rime_graph::check(&program, &plan)?;
        Ok(Self {
            program,
            plan,
            loops,
            slots: used,
        })
    }

    /// Fills in the address of all workspace, the step's starting at `base`.
    fn place(&self, base: u64, frame: &Frame, addresses: &mut [u64]) {
        for (tensor, &slot) in self.slots.iter().enumerate() {
            if let Memory::Workspace { .. } = self.program.tensors[tensor] {
                addresses[slot] = base + self.plan.offsets[tensor];
            }
        }
        for (op, turn) in &self.loops {
            if let Action::Loop {
                workspace, body, ..
            } = &frame.nodes[*op].action
            {
                turn.place(addresses[*workspace], body, addresses);
            }
        }
    }
}

/// CUDA's side of a graph.
pub(crate) struct Executable {
    context: Arc<Context>,
    graph: sys::CUgraph,
    /// Null until the graph is complete.
    launchable: sys::CUgraphExec,
    /// The kernels its nodes launch.
    functions: Vec<Arc<EntryPoint>>,
    /// Those its collectives are run with. NCCL waits for the graph to be gone before it destroys one.
    communicators: Vec<Communicator>,
}

// SAFETY: the handles belong to the driver, which lets any thread use them, one at a time. They are used
// while building, through `&mut Graph`, and in `drop`.
unsafe impl Send for Executable {}
// SAFETY: as above: a shared `Executable` only gives out its handle, to code that has `&mut Graph`.
unsafe impl Sync for Executable {}

impl Executable {
    /// An empty graph.
    fn new(context: &Arc<Context>) -> Result<Self, DriverError> {
        context.bind_to_thread()?;
        let mut graph = null_mut();
        // SAFETY: the driver is loaded and writes one handle.
        unsafe { sys::cuGraphCreate(&mut graph, 0) }.result()?;
        Ok(Self {
            context: context.clone(),
            graph,
            launchable: null_mut(),
            functions: Vec::new(),
            communicators: Vec::new(),
        })
    }

    pub(crate) fn launchable(&self) -> sys::CUgraphExec {
        self.launchable
    }
}

impl Drop for Executable {
    fn drop(&mut self) {
        // Both are destroyed by handle alone. Making the context current would first take an error it has
        // yet to report.
        if !self.launchable.is_null() {
            // SAFETY: nothing else has the handle now, and CUDA lets a launch under way finish first.
            let destroyed = unsafe { sys::cuGraphExecDestroy(self.launchable) };
            self.context.record_err(destroyed.result());
        }
        // SAFETY: nothing else has the handle now.
        let destroyed = unsafe { sys::cuGraphDestroy(self.graph) };
        self.context.record_err(destroyed.result());
    }
}

impl Graph {
    /// How the step was ordered and its workspace packed.
    pub fn plan(&self) -> &StepPlan {
        &self.plan
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.executable.context
    }

    pub(crate) fn compile(
        gpu: &Gpu,
        stream: &mut Stream,
        step: Step,
        exchange: Option<Exchange>,
    ) -> Result<Self, RuntimeError> {
        let prepared = Prepared::new(gpu, stream, step);
        let Some(exchange) = exchange else {
            let prepared = prepared?;
            if !prepared.schedule.events.is_empty() {
                return Err(RuntimeError::Alone);
            }
            return prepared.build(gpu);
        };
        // NCCL may wait for the other ranks as soon as it is asked for a collective. So all that can fail on
        // one rank by itself has by now, and none goes on unless all can.
        let mine = (prepared.as_ref()).map_or(Vec::new(), |own| own.schedule.to_bytes());
        let schedules = all_well(exchange, &mine);
        let prepared = prepared?;
        let schedules: Vec<Schedule> = (schedules?.iter().enumerate())
            .map(|(rank, bytes)| Schedule::from_bytes(bytes).ok_or(RuntimeError::Peer { rank }))
            .collect::<Result<_, _>>()?;
        rime_graph::agree(&schedules)?;
        let built = prepared.build(gpu);
        let built_too = all_well(exchange, if built.is_ok() { b"built" } else { b"" });
        let built = built?;
        built_too?;
        Ok(built)
    }
}

/// Gives some bytes to every rank, and returns what each gave.
pub(crate) type Exchange<'a> = &'a mut dyn FnMut(&[u8]) -> std::io::Result<Vec<Vec<u8>>>;

/// What each rank gives, where all give something. One that has failed gives nothing.
fn all_well(exchange: Exchange, mine: &[u8]) -> Result<Vec<Vec<u8>>, RuntimeError> {
    let theirs = exchange(mine).map_err(RuntimeError::Exchange)?;
    if !theirs.iter().any(|bytes| bytes == mine) {
        let lost = "what this rank gave is not among what came back";
        return Err(RuntimeError::Exchange(std::io::Error::other(lost)));
    }
    match theirs.iter().position(Vec::is_empty) {
        Some(rank) => Err(RuntimeError::Peer { rank }),
        None => Ok(theirs),
    }
}

/// A step with its plan, its workspace, its kernels' parameters and an empty graph: all that a rank can make
/// by itself.
struct Prepared {
    slots: Vec<Slot>,
    frame: Frame,
    plan: StepPlan,
    /// Where each slot is, for those that are memory.
    addresses: Vec<u64>,
    buffers: Vec<(RawDeviceBuffer, bool)>,
    /// Its launches, in the order [`bind`](Self::bind) comes to them.
    works: Vec<Work>,
    schedule: Schedule,
    /// Where its loops need them.
    conditions: Option<ConditionKernels>,
    /// Where it has collectives, a stream nothing runs on, for NCCL to put them on while they are captured.
    capture: Option<Stream>,
    executable: Executable,
}

impl Prepared {
    fn new(gpu: &Gpu, stream: &mut Stream, step: Step) -> Result<Self, RuntimeError> {
        let (mut slots, network, frame) = step.finish()?;
        let context = gpu.context();
        if !of_device(&frame, gpu) {
            return Err(INVALID_CONTEXT.into());
        }
        let plan = StepPlan::make(&mut slots, &frame)?;
        let schedule = schedule(&plan, &frame, &slots, network)?;

        let mut buffers = Vec::new();
        let mut addresses = vec![0; slots.len()];
        for (slot, address) in slots.iter().zip(&mut addresses) {
            if let Some(tensor) = &slot.tensor {
                *address = tensor.storage().cu_deviceptr();
            }
        }
        for (tensor, &slot) in plan.slots.iter().enumerate() {
            if let Some(bound) = &slots[slot].tensor {
                if bound.storage().context() != context {
                    return Err(INVALID_CONTEXT.into());
                }
                let mut uses = plan.program.ops.iter().flatten();
                let written = uses.any(|access| access.tensor == tensor && access.writes());
                buffers.push((bound.storage().clone(), written));
            }
        }
        if plan.plan.bytes > 0 {
            let workspace = gpu.zeros(stream, BufferDType::U8, &[plan.plan.bytes])?;
            plan.place(workspace.storage().cu_deviceptr(), &frame, &mut addresses);
            buffers.push((workspace.storage().clone(), true));
        }
        let capture = match schedule.events.is_empty() {
            true => None,
            false => Some(gpu.stream()?),
        };
        let conditions = match plan.loops.is_empty() {
            true => None,
            false => Some(ConditionKernels::load(context)?),
        };
        let mut prepared = Self {
            slots,
            frame,
            plan,
            addresses,
            buffers,
            works: Vec::new(),
            schedule,
            conditions,
            capture,
            executable: Executable::new(context)?,
        };
        let mut works = Vec::new();
        prepared.bind(&prepared.frame, &mut works)?;
        prepared.works = works;
        Ok(prepared)
    }

    /// Adds the launches of `frame` and its loops to `works`, and checks that what each operation writes is
    /// apart from what else it uses.
    fn bind(&self, frame: &Frame, works: &mut Vec<Work>) -> Result<(), RuntimeError> {
        let buffers = |slots: &[usize]| -> Vec<Buffer> {
            let buffer = |&slot: &usize| Buffer {
                contract: self.slots[slot].contract.expect("an operand has a shape"),
                address: self.addresses[slot],
            };
            slots.iter().map(buffer).collect()
        };
        for node in &frame.nodes {
            match &node.action {
                // The ABI says what a kernel's buffers may share.
                Action::Launch {
                    kernel,
                    certified,
                    args,
                    rets,
                } => {
                    works.push(kernel.bind(certified, &buffers(args), &buffers(rets))?);
                }
                Action::Copy { .. } | Action::Collective { .. } => {
                    self.check_apart(&node.accesses)?
                }
                Action::Loop { body, .. } => self.bind(body, works)?,
                Action::Fill { .. } | Action::Count { .. } | Action::Test { .. } => {}
            }
        }
        Ok(())
    }

    fn check_apart(&self, accesses: &[Access]) -> Result<(), RuntimeError> {
        let range = |access: &Access| {
            (
                self.addresses[access.tensor],
                self.slots[access.tensor].bytes,
            )
        };
        for (i, second) in accesses.iter().enumerate() {
            for first in &accesses[..i] {
                let ((a, a_bytes), (b, b_bytes)) = (range(first), range(second));
                let shared = a < b + b_bytes && b < a + a_bytes;
                if shared && (first.writes() || second.writes()) {
                    return Err(RuntimeError::Aliasing(format!(
                        "an operation writes one of {a_bytes} bytes at {a:#x} and {b_bytes} bytes at {b:#x}, \
                         which overlap"
                    )));
                }
            }
        }
        Ok(())
    }

    fn build(mut self, gpu: &Gpu) -> Result<Graph, RuntimeError> {
        let context = gpu.context();
        context.bind_to_thread()?;
        let mut captured = Vec::new();
        let stream = self.capture.take();
        if let Some(stream) = &stream {
            let mut outcome = Ok(());
            self.capture(
                &self.frame,
                false,
                stream.raw().cu_stream(),
                &mut captured,
                &mut outcome,
            );
            outcome?;
        }
        let Self {
            slots,
            frame,
            plan,
            addresses,
            buffers,
            works,
            conditions,
            executable,
            ..
        } = self;
        let graph = executable.graph;
        let mut builder = Builder {
            gpu,
            slots: &slots,
            addresses: &addresses,
            works: works.into_iter(),
            captured: captured.into_iter(),
            conditions: vec![0; slots.len()],
            condition_kernels: conditions,
            executable,
        };
        builder.add(graph, frame, &plan)?;
        let mut executable = builder.executable;
        let mut launchable = null_mut();
        // SAFETY: the graph is complete, and no other thread has it.
        unsafe { sys::cuGraphInstantiateWithFlags(&mut launchable, graph, 0) }.result()?;
        executable.launchable = launchable;
        Ok(Graph {
            executable: Arc::new(executable),
            buffers,
            network: stream.map(|_| gpu.network().clone()),
            plan,
        })
    }

    /// Has NCCL make a graph of each collective of `frame` and its loops, in the order all ranks have them. The
    /// first failure is left in `outcome`. The rest are captured all the same: other ranks may be waiting in
    /// NCCL for this one to come to them.
    fn capture(
        &self,
        frame: &Frame,
        in_loop: bool,
        stream: sys::CUstream,
        captured: &mut Vec<Captured>,
        outcome: &mut Result<(), RuntimeError>,
    ) {
        for node in &frame.nodes {
            match &node.action {
                Action::Collective { among, kind, pairs } => {
                    let part = |pair: &Pair| Part {
                        from: self.addresses[pair.from],
                        to: self.addresses[pair.to],
                        element: pair.element,
                        count: pair.count,
                    };
                    let parts: Vec<Part> = pairs.iter().map(part).collect();
                    // SAFETY: the stream is idle and no one else's, and its context is current. The slots are
                    // as long as `exchange` in step.rs found them, and the `Graph` made of this holds them.
                    let graph = unsafe { Captured::new(among, *kind, &parts, stream) };
                    let graph = graph.and_then(|graph| match in_loop {
                        true => graph.check_for_loop().map(|()| graph),
                        false => Ok(graph),
                    });
                    match graph {
                        Ok(graph) => captured.push(graph),
                        Err(error) if outcome.is_ok() => *outcome = Err(error),
                        Err(_) => {}
                    }
                }
                Action::Loop { body, .. } => self.capture(body, true, stream, captured, outcome),
                _ => {}
            }
        }
    }
}

/// The graph NCCL makes of a collective, until it is part of a step's.
///
/// Each collective has one of its own. NCCL may call the host before the collective runs, and gives such a call
/// nothing to wait for beyond the graph it is captured in, not even the one of the collective before.
struct Captured {
    graph: sys::CUgraph,
    among: Communicator,
}

impl Captured {
    /// # Safety
    /// As for [`Communicator::start`]. `stream` must be idle and no other thread may use it, and its context
    /// must be current.
    unsafe fn new(
        among: &Communicator,
        kind: Kind,
        parts: &[Part],
        stream: sys::CUstream,
    ) -> Result<Self, RuntimeError> {
        // Relaxed, as NCCL may allocate and connect while it is captured, and other threads go on as ever.
        let mode = sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED;
        // SAFETY: the caller's promise.
        unsafe { sys::cuStreamBeginCapture_v2(stream, mode) }.result()?;
        // SAFETY: the caller's promise.
        let started = unsafe { among.start(kind, parts, stream) };
        let mut graph = null_mut();
        // SAFETY: this ends what began above, whatever became of it.
        let ended = unsafe { sys::cuStreamEndCapture(stream, &mut graph) }.result();
        let captured = Self {
            graph,
            among: among.clone(),
        };
        started?;
        ended?;
        if graph.is_null() {
            // CUDA's way to say that something invalidated the capture.
            let invalidated = sys::cudaError_enum_CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
            return Err(DriverError(invalidated).into());
        }
        Ok(captured)
    }

    fn nodes(&self) -> Result<Vec<sys::CUgraphNode>, DriverError> {
        let mut count = 0;
        // SAFETY: the graph is live, and given no array CUDA writes only the count.
        unsafe { sys::cuGraphGetNodes(self.graph, null_mut(), &mut count) }.result()?;
        let mut nodes = vec![null_mut(); count];
        if count > 0 {
            // SAFETY: the array has room for `count` nodes.
            unsafe { sys::cuGraphGetNodes(self.graph, nodes.as_mut_ptr(), &mut count) }.result()?;
        }
        Ok(nodes)
    }

    /// CUDA runs no graph in a loop that calls the host or uses events, and says no more than that it is
    /// invalid.
    fn check_for_loop(&self) -> Result<(), RuntimeError> {
        for node in self.nodes()? {
            let mut kind = 0;
            // SAFETY: the node is of a live graph.
            unsafe { sys::cuGraphNodeGetType(node, &mut kind) }.result()?;
            match kind {
                sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_HOST => {
                    return Err(RuntimeError::Loop("a call to the host"));
                }
                sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EVENT_RECORD
                | sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_WAIT_EVENT => {
                    return Err(RuntimeError::Loop("an event"));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl Drop for Captured {
    fn drop(&mut self) {
        if !self.graph.is_null() {
            // SAFETY: nothing else has the graph, and it is part of no other.
            let destroyed = unsafe { sys::cuGraphDestroy(self.graph) };
            self.among.context().record_err(destroyed.result());
        }
    }
}

/// Whether the kernels and communicators of `frame` are of the device of `gpu`.
fn of_device(frame: &Frame, gpu: &Gpu) -> bool {
    frame.nodes.iter().all(|node| match &node.action {
        Action::Launch { kernel, .. } => kernel.context() == gpu.context(),
        // Not only of its context, but one that shares what keeps its collectives in order.
        Action::Collective { among, .. } => Arc::ptr_eq(among.network(), gpu.network()),
        Action::Loop { body, .. } => of_device(body, gpu),
        Action::Fill { .. } | Action::Copy { .. } | Action::Count { .. } | Action::Test { .. } => {
            true
        }
    })
}

/// The kernels of `conditions.ptx`.
struct ConditionKernels {
    count: Arc<EntryPoint>,
    test: Arc<EntryPoint>,
}

impl ConditionKernels {
    fn load(context: &Arc<Context>) -> Result<Self, DriverError> {
        let module = context.load_module_from_ptx_src(include_str!("conditions.ptx"))?;
        let module = Owned::new(context.clone(), module);
        let function = |name| -> Result<_, DriverError> {
            let function = module.load_function(name)?;
            Ok(Arc::new(EntryPoint::new(context.clone(), function)))
        };
        Ok(Self {
            count: function("rime_count")?,
            test: function("rime_test")?,
        })
    }
}

struct Builder<'a> {
    gpu: &'a Gpu,
    slots: &'a [Slot],
    addresses: &'a [u64],
    works: std::vec::IntoIter<Work>,
    captured: std::vec::IntoIter<Captured>,
    /// CUDA's handle for each slot that is a loop's condition.
    conditions: Vec<sys::CUgraphConditionalHandle>,
    condition_kernels: Option<ConditionKernels>,
    executable: Executable,
}

impl Builder<'_> {
    /// Adds the operations of `frame` to `graph`, with the waits of `plan`.
    fn add(
        &mut self,
        graph: sys::CUgraph,
        frame: Frame,
        plan: &StepPlan,
    ) -> Result<(), RuntimeError> {
        // An operation before a loop may set its condition, so the handles come first.
        for node in &frame.nodes {
            if let Action::Loop { condition, .. } = node.action {
                self.conditions[condition] = self.condition(graph)?;
            }
        }
        let mut nodes: Vec<sys::CUgraphNode> = Vec::with_capacity(frame.nodes.len());
        let mut loops = plan.loops.iter();
        for (node, waits) in frame.nodes.into_iter().zip(&plan.plan.waits) {
            let waits: Vec<sys::CUgraphNode> = waits.iter().map(|&first| nodes[first]).collect();
            nodes.push(match node.action {
                Action::Collective { .. } => self.collective(graph, &waits)?,
                Action::Launch { .. } => {
                    let work = self.works.next().expect("every launch was bound");
                    self.launch(graph, &waits, work)?
                }
                Action::Fill { slot, byte } => self.fill(graph, &waits, slot, byte)?,
                Action::Copy { from, to } => self.copy(graph, &waits, from, to)?,
                Action::Count {
                    condition,
                    counter,
                    limit,
                } => {
                    let params = vec![
                        Param::U64(self.conditions[condition]),
                        Param::U64(self.addresses[counter]),
                        Param::U32(limit),
                    ];
                    let function = self.condition_kernels().count.clone();
                    self.launch(graph, &waits, one_thread(function, params))?
                }
                Action::Test { condition, flag } => {
                    let params = vec![
                        Param::U64(self.conditions[condition]),
                        Param::U64(self.addresses[flag]),
                    ];
                    let function = self.condition_kernels().test.clone();
                    self.launch(graph, &waits, one_thread(function, params))?
                }
                Action::Loop {
                    condition, body, ..
                } => {
                    let (added, turn) =
                        self.while_node(graph, &waits, self.conditions[condition])?;
                    let (_, plan) = loops.next().expect("every loop has a plan");
                    self.add(turn, body, plan)?;
                    added
                }
            });
        }
        Ok(())
    }

    fn condition_kernels(&self) -> &ConditionKernels {
        (self.condition_kernels.as_ref()).expect("a step with loops has them")
    }

    /// Makes the next captured collective a node of `graph`.
    fn collective(
        &mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
    ) -> Result<sys::CUgraphNode, DriverError> {
        let mut captured = self.captured.next().expect("every collective was captured");
        self.executable.communicators.push(captured.among.clone());
        // Where NCCL had nothing to do, there is still something for others to wait for.
        let empty = captured.nodes()?.is_empty();
        let kind = match empty {
            true => sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EMPTY,
            false => sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_GRAPH,
        };
        let mut node = zeroed_node(kind);
        if !empty {
            node.__bindgen_anon_1.graph = sys::CUDA_CHILD_GRAPH_NODE_PARAMS {
                graph: captured.graph,
                ownership:
                    sys::CUgraphChildGraphNodeOwnership_enum_CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE,
            };
        }
        // SAFETY: as in `launch`; the captured graph is no part of another.
        let added = unsafe { add_node(graph, waits, &mut node) }?;
        if !empty {
            // It is `graph`'s now, and destroyed with it.
            captured.graph = null_mut();
        }
        Ok(added)
    }

    fn launch(
        &mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        work: Work,
    ) -> Result<sys::CUgraphNode, DriverError> {
        self.executable.functions.push(work.function.clone());
        // SAFETY: `graph` is being built, `waits` are nodes of it, its context is current, and the
        // `Graph` made of it holds every slot and is held by each submission.
        unsafe { work.add_to(graph, waits) }
    }

    fn fill(
        &self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        slot: usize,
        byte: u8,
    ) -> Result<sys::CUgraphNode, DriverError> {
        let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMSET);
        node.__bindgen_anon_1.memset = sys::CUDA_MEMSET_NODE_PARAMS_v2 {
            dst: self.addresses[slot],
            pitch: 0,
            value: byte.into(),
            elementSize: 1,
            width: self.slots[slot].bytes as usize,
            height: 1,
            ctx: self.gpu.context().cu_ctx(),
        };
        // SAFETY: as in `launch`; the slot is `bytes` long.
        unsafe { add_node(graph, waits, &mut node) }
    }

    fn copy(
        &self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        from: usize,
        to: usize,
    ) -> Result<sys::CUgraphNode, DriverError> {
        let (source, target) = (self.addresses[from], self.addresses[to]);
        let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY);
        let mut params = sys::CUDA_MEMCPY_NODE_PARAMS {
            copyCtx: self.gpu.context().cu_ctx(),
            // SAFETY: a C struct of integers and pointers, all of which may be zero.
            ..unsafe { std::mem::zeroed() }
        };
        params.copyParams.srcMemoryType = sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
        params.copyParams.srcDevice = source;
        params.copyParams.dstMemoryType = sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE;
        params.copyParams.dstDevice = target;
        params.copyParams.WidthInBytes = self.slots[from].bytes as usize;
        params.copyParams.Height = 1;
        params.copyParams.Depth = 1;
        node.__bindgen_anon_1.memcpy = params;
        // SAFETY: as in `launch`; both slots are `bytes` long, being of one shape.
        unsafe { add_node(graph, waits, &mut node) }
    }

    /// A handle for the condition of a loop in `graph`, undefined until a kernel sets it.
    fn condition(&self, graph: sys::CUgraph) -> Result<sys::CUgraphConditionalHandle, DriverError> {
        let mut handle = 0;
        // SAFETY: `graph` is being built, in this context.
        unsafe {
            sys::cuGraphConditionalHandleCreate(
                &mut handle,
                graph,
                self.gpu.context().cu_ctx(),
                0,
                0,
            )
        }
        .result()?;
        Ok(handle)
    }

    /// A node that runs a graph, returned empty beside it, while `condition` is not zero.
    fn while_node(
        &self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        condition: sys::CUgraphConditionalHandle,
    ) -> Result<(sys::CUgraphNode, sys::CUgraph), DriverError> {
        let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_CONDITIONAL);
        node.__bindgen_anon_1.conditional = sys::CUDA_CONDITIONAL_NODE_PARAMS {
            handle: condition,
            type_: sys::CUgraphConditionalNodeType_enum_CU_GRAPH_COND_TYPE_WHILE,
            size: 1,
            phGraph_out: null_mut(),
            ctx: self.gpu.context().cu_ctx(),
        };
        // SAFETY: as in `launch`; `condition` was made for this graph.
        let added = unsafe { add_node(graph, waits, &mut node) }?;
        // SAFETY: the driver has set this to an array of `size` graphs, which live as long as the node.
        let turn = unsafe { *node.__bindgen_anon_1.conditional.phGraph_out };
        Ok((added, turn))
    }
}

fn one_thread(function: Arc<EntryPoint>, params: Vec<Param>) -> Work {
    Work {
        function,
        grid: [1; 3],
        block: [1; 3],
        cluster: [1; 3],
        smem_bytes: 0,
        params,
    }
}
