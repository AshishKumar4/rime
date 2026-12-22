use std::ptr::null_mut;
use std::sync::Arc;

use cuda_core::{Context, DriverError, IntoResult, RawDeviceBuffer, sys};
use rime_graph::{Access, Kind, Memory, Plan, Program, Schedule};
use rime_ptx::codegen::abi::CertifiedLaunch;
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

use crate::communicator::Network;
use crate::error::INVALID_CONTEXT;
use crate::kernel::Buffer;
use crate::nccl::Part;
use crate::owned::Owned;
use crate::schedule::schedule;
use crate::step::{Action, Frame, Node, Operand, Pair, Slot};
use crate::work::{EntryPoint, Param, Work, add_node, copy_node, fill_node, set_node, zeroed_node};
use crate::{Communicator, Gpu, Kernel, RuntimeError, Step, Stream, Tensor};

/// A [`Step`] built into one CUDA graph, to be put on a stream again and again.
///
/// It holds the step's kernels, tensors and workspace. A replay reads whatever the tensors hold by then,
/// so [`Tensor::write`](crate::Tensor::write) changes its inputs. The step's arguments are given to each
/// replay: see [`Stream::replay_with`](crate::Stream::replay_with).
pub struct Graph {
    gpu: Gpu,
    state: State,
    /// Where all of it is. Of arguments, where they were the last time.
    layout: Layout,
    arguments: Vec<Argument>,
    /// The tensors it uses and its workspace, and whether it writes each.
    pub(crate) buffers: Vec<(RawDeviceBuffer, bool)>,
    /// That of its device, if it has collectives.
    pub(crate) network: Option<Arc<Network>>,
    plan: Arc<StepPlan>,
}

/// CUDA is given addresses with each node, so a step with arguments has no graph before it is first given some.
enum State {
    Unbuilt(Box<Prepared>),
    Built {
        executable: Arc<Executable>,
        /// The operations that use arguments, and their nodes.
        uses: Vec<(sys::CUgraphNode, Action)>,
        /// Whether the nodes have the addresses of the layout, all of them.
        current: bool,
    },
    /// CUDA failed to build it.
    Lost,
}

// SAFETY: the nodes are the driver's, of the graph beside them: see `Executable`.
unsafe impl Send for State {}
// SAFETY: as above: a shared `Graph` uses none of them.
unsafe impl Sync for State {}

struct Argument {
    slot: usize,
    contract: BufferContract,
    /// Whether the step writes it.
    written: bool,
}

/// The memory of a step.
struct Layout {
    slots: Vec<Slot>,
    /// Where each slot is, for those that are memory and are known.
    addresses: Vec<u64>,
}

impl Layout {
    /// The launch of `kernel` on `args` and `rets`, where they are. The ABI says what they may share.
    fn bind(
        &self,
        kernel: &Kernel,
        certified: &CertifiedLaunch,
        args: &[Operand],
        rets: &[Operand],
    ) -> Result<Work, RuntimeError> {
        let buffers = |operands: &[Operand]| -> Result<Vec<Buffer>, RuntimeError> {
            let buffer = |&Operand { slot, contract }: &Operand| {
                let address = self.addresses[slot];
                // A tensor is aligned to its own elements, and may be seen as wider ones.
                if !address.is_multiple_of(contract.dtype.element_bytes()) {
                    let dtype = contract.dtype;
                    return Err(RuntimeError::Misaligned { dtype, address });
                }
                Ok(Buffer { contract, address })
            };
            operands.iter().map(buffer).collect()
        };
        kernel.bind(certified, &buffers(args)?, &buffers(rets)?)
    }

    /// Checks that what an operation writes is apart from what else it uses.
    fn check_apart(&self, accesses: &[Access]) -> Result<(), RuntimeError> {
        for (i, second) in accesses.iter().enumerate() {
            for first in &accesses[..i] {
                if first.writes() || second.writes() {
                    let range = |access: &Access| {
                        let slot = access.tensor;
                        (self.addresses[slot], self.slots[slot].bytes)
                    };
                    apart(range(first), range(second))?;
                }
            }
        }
        Ok(())
    }

    fn is_argument(&self, slot: usize) -> bool {
        self.slots[slot].argument.is_some()
    }

    fn uses_arguments(&self, node: &Node) -> bool {
        (node.accesses.iter()).any(|access| self.is_argument(access.tensor))
    }

    fn fill(&self, context: &Context, slot: usize, byte: u8) -> sys::CUgraphNodeParams {
        fill_node(context, self.addresses[slot], byte, self.slots[slot].bytes)
    }

    fn copy(&self, context: &Context, from: usize, to: usize) -> sys::CUgraphNodeParams {
        let (source, target) = (self.addresses[from], self.addresses[to]);
        copy_node(context, source, target, self.slots[from].bytes)
    }
}

/// Checks that two ranges of memory, one of which is written, share none of it.
fn apart((a, a_bytes): (u64, u64), (b, b_bytes): (u64, u64)) -> Result<(), RuntimeError> {
    if a < b + b_bytes && b < a + a_bytes {
        return Err(RuntimeError::Aliasing(format!(
            "of {a_bytes} bytes at {a:#x} and {b_bytes} bytes at {b:#x}, which overlap, one is written"
        )));
    }
    Ok(())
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
                        // An argument is given apart from all that is written: see `Graph::give`.
                        Slot {
                            argument: Some(_), ..
                        } => Memory::Elsewhere,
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
        self.gpu.context()
    }

    /// All that a replay on `arguments` uses, and whether it writes each.
    pub(crate) fn buffers(&self, arguments: &[&Tensor]) -> Vec<(RawDeviceBuffer, bool)> {
        let given = arguments.iter().zip(&self.arguments);
        let given = given.map(|(tensor, argument)| (tensor.storage().clone(), argument.written));
        self.buffers.iter().cloned().chain(given).collect()
    }

    /// Makes the graph one of the step on `arguments`, and returns it.
    ///
    /// The plan was made without their addresses, for arguments that share no memory that is written. That is
    /// checked here.
    pub(crate) fn give(&mut self, arguments: &[&Tensor]) -> Result<Arc<Executable>, RuntimeError> {
        let (expected, got) = (self.arguments.len(), arguments.len());
        if expected != got {
            return Err(RuntimeError::Arguments { expected, got });
        }
        let mut ranges: Vec<((u64, u64), bool)> = (self.buffers.iter())
            .map(|(storage, written)| {
                (
                    (storage.cu_deviceptr(), storage.len_bytes() as u64),
                    *written,
                )
            })
            .collect();
        let mut addresses = self.layout.addresses.clone();
        for (index, (argument, tensor)) in self.arguments.iter().zip(arguments).enumerate() {
            let (expected, got) = (argument.contract, tensor.contract());
            if expected != got {
                return Err(RuntimeError::Argument {
                    index,
                    expected,
                    got,
                });
            }
            let storage = tensor.storage();
            if storage.context() != self.gpu.context() {
                return Err(INVALID_CONTEXT.into());
            }
            let range = (storage.cu_deviceptr(), storage.len_bytes() as u64);
            for (other, written) in &ranges {
                if argument.written || *written {
                    apart(*other, range)?;
                }
            }
            ranges.push((range, argument.written));
            addresses[argument.slot] = range.0;
        }
        let moved = addresses != self.layout.addresses;
        self.layout.addresses = addresses;
        match &mut self.state {
            // Nothing is lost if the arguments do not fit.
            State::Unbuilt(prepared) => {
                prepared.bind(&self.layout, true)?;
                self.build()?;
            }
            State::Built {
                executable,
                uses,
                current,
            } => {
                *current &= !moved;
                if !*current {
                    rebind(&self.gpu, &self.layout, executable, uses)?;
                    *current = true;
                }
            }
            State::Lost => {}
        }
        match &self.state {
            State::Built { executable, .. } => Ok(executable.clone()),
            _ => Err(RuntimeError::Unbuilt),
        }
    }

    fn build(&mut self) -> Result<(), RuntimeError> {
        if let State::Unbuilt(prepared) = std::mem::replace(&mut self.state, State::Lost) {
            self.state = prepared.build(&self.gpu, &self.layout, &self.plan)?;
        }
        Ok(())
    }

    /// All of a step's graph that a rank can make by itself, and the collectives in it.
    fn prepare(
        gpu: &Gpu,
        stream: &mut Stream,
        step: Step,
    ) -> Result<(Self, Schedule), RuntimeError> {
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
        let written = |slot: usize| {
            let tensor = plan.slots.iter().position(|&used| used == slot);
            let mut uses = plan.program.ops.iter().flatten();
            uses.any(|access| Some(access.tensor) == tensor && access.writes())
        };
        for &slot in &plan.slots {
            if let Some(bound) = &slots[slot].tensor {
                if bound.storage().context() != context {
                    return Err(INVALID_CONTEXT.into());
                }
                buffers.push((bound.storage().clone(), written(slot)));
            }
        }
        let arguments = (slots.iter().enumerate())
            .filter_map(|(slot, of)| {
                Some(Argument {
                    slot,
                    contract: of.argument?,
                    written: written(slot),
                })
            })
            .collect();
        if plan.plan.bytes > 0 {
            let workspace = gpu.zeros(stream, BufferDType::U8, &[plan.plan.bytes])?;
            plan.place(workspace.storage().cu_deviceptr(), &frame, &mut addresses);
            buffers.push((workspace.storage().clone(), true));
        }
        let collective = !schedule.events.is_empty();
        let conditions = match plan.loops.is_empty() {
            true => None,
            false => Some(ConditionKernels::load(context)?),
        };
        let layout = Layout { slots, addresses };
        let mut prepared = Prepared {
            frame,
            works: Vec::new(),
            conditions,
            capture: match collective {
                true => Some(gpu.stream()?),
                false => None,
            },
            captured: Vec::new(),
            executable: Executable::new(context)?,
        };
        prepared.bind(&layout, false)?;
        let graph = Self {
            gpu: gpu.clone(),
            state: State::Unbuilt(Box::new(prepared)),
            layout,
            arguments,
            buffers,
            network: collective.then(|| gpu.network().clone()),
            plan: Arc::new(plan),
        };
        Ok((graph, schedule))
    }

    /// Has NCCL make its part, and CUDA all of the graph unless it has to wait for arguments.
    fn complete(&mut self) -> Result<(), RuntimeError> {
        if let State::Unbuilt(prepared) = &mut self.state {
            prepared.capture_all(self.gpu.context(), &self.layout)?;
        }
        match self.arguments.is_empty() {
            true => self.build(),
            false => Ok(()),
        }
    }

    pub(crate) fn compile(
        gpu: &Gpu,
        stream: &mut Stream,
        step: Step,
        exchange: Option<Exchange>,
    ) -> Result<Self, RuntimeError> {
        let prepared = Self::prepare(gpu, stream, step);
        let Some(exchange) = exchange else {
            let (mut graph, schedule) = prepared?;
            if !schedule.events.is_empty() {
                return Err(RuntimeError::Alone);
            }
            graph.complete()?;
            return Ok(graph);
        };
        // NCCL may wait for the other ranks as soon as it is asked for a collective. So all that can fail on
        // one rank by itself has by now, and none goes on unless all can.
        let mine = (prepared.as_ref()).map_or(Vec::new(), |(_, schedule)| schedule.to_bytes());
        let schedules = all_well(exchange, &mine);
        let (mut graph, _) = prepared?;
        let schedules: Vec<Schedule> = (schedules?.iter().enumerate())
            .map(|(rank, bytes)| Schedule::from_bytes(bytes).ok_or(RuntimeError::Peer { rank }))
            .collect::<Result<_, _>>()?;
        rime_graph::agree(&schedules)?;
        let built = graph.complete();
        let built_too = all_well(exchange, if built.is_ok() { b"built" } else { b"" });
        built?;
        built_too?;
        Ok(graph)
    }
}

/// Gives the nodes of `uses` in `executable` the addresses of `layout`.
fn rebind(
    gpu: &Gpu,
    layout: &Layout,
    executable: &Executable,
    uses: &[(sys::CUgraphNode, Action)],
) -> Result<(), RuntimeError> {
    let launchable = executable.launchable();
    // All that can be wrong with the arguments is found before any node changes.
    let mut works = Vec::new();
    for (_, action) in uses {
        if let Action::Launch {
            kernel,
            certified,
            args,
            rets,
        } = action
        {
            works.push(layout.bind(kernel, certified, args, rets)?);
        }
    }
    let mut works = works.into_iter();
    let context = gpu.context();
    context.bind_to_thread()?;
    for &(node, ref action) in uses {
        let mut params = match *action {
            Action::Launch { .. } => {
                let work = works.next().expect("every launch was bound");
                // SAFETY: as below. The node was made of this launch, elsewhere.
                unsafe { work.set(launchable, node) }?;
                continue;
            }
            Action::Fill { slot, byte } => layout.fill(context, slot, byte),
            Action::Copy { from, to } => layout.copy(context, from, to),
            _ => unreachable!("no other operation can use an argument"),
        };
        // SAFETY: the node is of the graph that `executable` was made of, and of no loop. `&mut Graph` keeps
        // other threads off both. The context is current, only addresses change, and the submission that runs it
        // holds what is there.
        unsafe { set_node(launchable, node, &mut params) }?;
    }
    Ok(())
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

/// The operations of a step, its kernels' parameters and an empty graph.
struct Prepared {
    frame: Frame,
    /// Its launches, in the order [`bind`](Self::bind) comes to them, but for those whose arguments are not known.
    works: Vec<Option<Work>>,
    /// Where its loops need them.
    conditions: Option<ConditionKernels>,
    /// Where it has collectives, a stream nothing runs on, for NCCL to put them on while they are captured.
    capture: Option<Stream>,
    /// Its collectives, once they are.
    captured: Vec<Captured>,
    executable: Executable,
}

impl Prepared {
    /// Finds the parameters of all launches, and checks that what each operation writes is apart from what else it
    /// uses. Operations that use arguments are left out unless those are `given`.
    fn bind(&mut self, layout: &Layout, given: bool) -> Result<(), RuntimeError> {
        self.works.clear();
        bind_all(layout, &self.frame, given, &mut self.works)
    }

    /// Has NCCL make its part of the graph.
    fn capture_all(&mut self, context: &Arc<Context>, layout: &Layout) -> Result<(), RuntimeError> {
        let Some(stream) = self.capture.take() else {
            return Ok(());
        };
        context.bind_to_thread()?;
        let mut captured = Vec::new();
        let mut outcome = Ok(());
        capture(
            layout,
            &self.frame,
            false,
            stream.raw().cu_stream(),
            &mut captured,
            &mut outcome,
        );
        self.captured = captured;
        outcome
    }

    fn build(self, gpu: &Gpu, layout: &Layout, plan: &StepPlan) -> Result<State, RuntimeError> {
        gpu.context().bind_to_thread()?;
        let Self {
            frame,
            works,
            conditions,
            captured,
            executable,
            ..
        } = self;
        let graph = executable.graph;
        let mut builder = Builder {
            gpu,
            layout,
            works: works.into_iter(),
            captured: captured.into_iter(),
            conditions: vec![0; layout.slots.len()],
            condition_kernels: conditions,
            executable,
            uses: Vec::new(),
        };
        builder.add(graph, frame, plan)?;
        let Builder {
            mut executable,
            uses,
            ..
        } = builder;
        let mut launchable = null_mut();
        // SAFETY: the graph is complete, and no other thread has it.
        unsafe { sys::cuGraphInstantiateWithFlags(&mut launchable, graph, 0) }.result()?;
        executable.launchable = launchable;
        Ok(State::Built {
            executable: Arc::new(executable),
            uses,
            current: true,
        })
    }
}

fn bind_all(
    layout: &Layout,
    frame: &Frame,
    given: bool,
    works: &mut Vec<Option<Work>>,
) -> Result<(), RuntimeError> {
    for node in &frame.nodes {
        let known = given || !layout.uses_arguments(node);
        match &node.action {
            Action::Launch {
                kernel,
                certified,
                args,
                rets,
            } => {
                let bound = known.then(|| layout.bind(kernel, certified, args, rets));
                works.push(bound.transpose()?);
            }
            Action::Copy { .. } | Action::Collective { .. } if known => {
                layout.check_apart(&node.accesses)?
            }
            Action::Loop { body, .. } => bind_all(layout, body, given, works)?,
            _ => {}
        }
    }
    Ok(())
}

/// Has NCCL make a graph of each collective of `frame` and its loops, in the order all ranks have them. The
/// first failure is left in `outcome`. The rest are captured all the same: other ranks may be waiting in
/// NCCL for this one to come to them.
fn capture(
    layout: &Layout,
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
                    from: layout.addresses[pair.from],
                    to: layout.addresses[pair.to],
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
            Action::Loop { body, .. } => capture(layout, body, true, stream, captured, outcome),
            _ => {}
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
    layout: &'a Layout,
    works: std::vec::IntoIter<Option<Work>>,
    captured: std::vec::IntoIter<Captured>,
    /// CUDA's handle for each slot that is a loop's condition.
    conditions: Vec<sys::CUgraphConditionalHandle>,
    condition_kernels: Option<ConditionKernels>,
    executable: Executable,
    /// The nodes of operations that use arguments.
    uses: Vec<(sys::CUgraphNode, Action)>,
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
            if self.layout.uses_arguments(&node) {
                let added = self.plain(graph, &waits, &node.action)?;
                self.uses.push((added, node.action));
                nodes.push(added);
                continue;
            }
            nodes.push(match node.action {
                Action::Collective { .. } => self.collective(graph, &waits)?,
                Action::Launch { .. } | Action::Fill { .. } | Action::Copy { .. } => {
                    self.plain(graph, &waits, &node.action)?
                }
                Action::Count {
                    condition,
                    counter,
                    limit,
                } => {
                    let params = vec![
                        Param::U64(self.conditions[condition]),
                        Param::U64(self.layout.addresses[counter]),
                        Param::U32(limit),
                    ];
                    let function = self.condition_kernels().count.clone();
                    self.launch(graph, &waits, one_thread(function, params))?
                }
                Action::Test { condition, flag } => {
                    let params = vec![
                        Param::U64(self.conditions[condition]),
                        Param::U64(self.layout.addresses[flag]),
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

    /// Adds a launch, a fill or a copy.
    fn plain(
        &mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        action: &Action,
    ) -> Result<sys::CUgraphNode, DriverError> {
        let context = self.gpu.context();
        let mut node = match *action {
            Action::Fill { slot, byte } => self.layout.fill(context, slot, byte),
            Action::Copy { from, to } => self.layout.copy(context, from, to),
            _ => {
                let work = self.works.next().flatten().expect("every launch was bound");
                return self.launch(graph, waits, work);
            }
        };
        // SAFETY: as in `launch`; the slots are as long as the node says, those of a copy being of one shape.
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
