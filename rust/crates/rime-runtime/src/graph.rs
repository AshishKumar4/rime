use std::ops::Range;
use std::ptr::null_mut;
use std::sync::Arc;

use cuda_core::{Context, DriverError, IntoResult, RawDeviceBuffer, sys};
use rime_graph::{Access, AccessKind, Memory, Plan, PlanError, Program, Schedule};
use rime_ptx::codegen::abi::CertifiedLaunch;
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

use crate::capture::{Capture, Captured, Uncaptured};
use crate::communicator::Network;
use crate::error::INVALID_CONTEXT;
use crate::kernel::Buffer;
use crate::nccl::Part;
use crate::owned::Owned;
use crate::schedule::schedule;
use crate::step::{Action, Frame, Node, Operand, Pair, ScratchView, Slot, Until};
use crate::work::{EntryPoint, Param, Work, add_node, copy_node, fill_node, set_node, zeroed_node};
use crate::workspace::OnePiece;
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
        executable: Arc<Run>,
        /// The operations that use arguments, in loops and out of them, and their nodes, each of the graph of its
        /// number among the run's.
        uses: Vec<(usize, sys::CUgraphNode, Action)>,
        /// Of each slot, the places among `uses` of those that use it.
        users: Vec<Vec<usize>>,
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
        scratch: &[ScratchView],
    ) -> Result<Work, RuntimeError> {
        let buffers = |operands: &[Operand]| -> Result<Vec<Buffer>, RuntimeError> {
            let buffer = |&Operand { slot, contract }: &Operand| {
                let address = self.addresses[slot];
                // An argument is aligned to its own elements, and may be seen as wider ones.
                if !address.is_multiple_of(contract.dtype.element_bytes()) {
                    let dtype = contract.dtype;
                    return Err(RuntimeError::Misaligned { dtype, address });
                }
                Ok(Buffer { contract, address })
            };
            operands.iter().map(buffer).collect()
        };
        let (args, rets) = (buffers(args)?, buffers(rets)?);
        // A scratch view is apart from every buffer of the launch that either writes, wherever each one is.
        let range = |buffer: &Buffer| {
            let bytes = buffer.contract.checked_byte_len();
            bytes.map(|bytes| (buffer.address, bytes)).ok_or_else(|| RuntimeError::Buffers("a buffer of no size".into()))
        };
        let viewed = |view: &ScratchView| (self.addresses[view.slot] + view.first, view.span);
        for (nth, view) in scratch.iter().enumerate() {
            for ret in &rets {
                apart(viewed(view), range(ret)?)?;
            }
            for arg in args.iter().filter(|_| view.writes) {
                apart(viewed(view), range(arg)?)?;
            }
            for other in scratch[..nth].iter().filter(|other| view.writes || other.writes) {
                apart(viewed(view), viewed(other))?;
            }
        }
        let addresses: Vec<u64> = scratch.iter().map(|view| self.addresses[view.slot] + view.first).collect();
        kernel.bind(certified, &args, &rets, &addresses)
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

    fn fill(&self, context: &Context, slot: usize, byte: u8, span: Option<(u64, u64)>) -> sys::CUgraphNodeParams {
        let (offset, bytes) = span.unwrap_or((0, self.slots[slot].bytes));
        fill_node(context, self.addresses[slot] + offset, byte, bytes)
    }

    fn copy(&self, context: &Context, from: usize, to: usize) -> sys::CUgraphNodeParams {
        let (source, target) = (self.addresses[from], self.addresses[to]);
        copy_node(context, source, target, self.slots[from].bytes)
    }
}

/// Checks that two ranges of memory, one of which is written, share none of it.
fn apart((a, a_bytes): (u64, u64), (b, b_bytes): (u64, u64)) -> Result<(), RuntimeError> {
    if a < b + b_bytes && b < a + a_bytes {
        return Err(RuntimeError::Buffers(format!(
            "of {a_bytes} bytes at {a:#x} and {b_bytes} bytes at {b:#x}, which overlap, one is written"
        )));
    }
    Ok(())
}

/// Memory that a replay uses: its place and length, whether the step writes it, and whether it is an argument's.
#[derive(Clone, Copy)]
struct Span {
    at: u64,
    bytes: u64,
    written: bool,
    argument: bool,
}

/// Checks that no argument of `spans` shares memory with another span where either is written. Spans that are no
/// argument's are the step's own, which were checked when it was planned.
///
/// In the order they start, a span overlaps one before it exactly when the furthest reaching of those reaches past its
/// start: so that one is all there is to look at, of all spans and of arguments', and of those written.
fn arguments_apart(spans: &mut [Span]) -> Result<(), RuntimeError> {
    spans.sort_unstable_by_key(|span| span.at);
    let end = |span: &Span| span.at + span.bytes;
    // Of the spans so far, the furthest reaching, and the furthest reaching of those written.
    let further = |kept: &mut [Option<Span>; 2], span: &Span| {
        for kept in &mut kept[..1 + usize::from(span.written)] {
            if kept.is_none_or(|kept| end(&kept) < end(span)) {
                *kept = Some(*span);
            }
        }
    };
    let (mut arguments, mut all) = ([None; 2], [None; 2]);
    // What is of no bytes shares no memory.
    for span in spans.iter().filter(|span| span.bytes > 0) {
        let before = if span.argument { &all } else { &arguments };
        if let Some(other) = before[usize::from(!span.written)].filter(|other| end(other) > span.at) {
            apart((other.at, other.bytes), (span.at, span.bytes))?;
        }
        further(&mut all, span);
        if span.argument {
            further(&mut arguments, span);
        }
    }
    Ok(())
}

/// The checked plan of a [`Step`], or of one turn of a loop in it.
pub struct StepPlan {
    pub program: Program,
    pub plan: Plan,
    /// The program again, of the buffers of its collectives, which are in memory of their own ([`OnePiece`]), and of
    /// each loop's turn's after its own tensors; and their plan. Its other workspace is elsewhere to it, as they are to
    /// `program`.
    pub collective: Program,
    pub collective_plan: Plan,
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

    /// Plans `frame`, its loops first, and checks each plan against its operations: the slots that `collective` says
    /// are apart from the rest.
    fn make(slots: &mut [Slot], frame: &Frame, collective: &[bool]) -> Result<Self, RuntimeError> {
        let mut loops = Vec::new();
        for (op, node) in frame.nodes.iter().enumerate() {
            if let Action::Loop {
                workspace, body, ..
            } = &node.action
            {
                let turn = Self::make(slots, body, collective)?;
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
        let mut apart = program.clone();
        for (tensor, &slot) in used.iter().enumerate() {
            if let Memory::Workspace { .. } = program.tensors[tensor] {
                let other = if collective[slot] { &mut program } else { &mut apart };
                other.tensors[tensor] = Memory::Elsewhere;
            }
        }
        // A turn's buffers are its loop's while it runs.
        for (nth, (op, turn)) in loops.iter().enumerate() {
            let (bytes, least) = (turn.collective_plan.bytes, turn.collective_plan.bound.bytes);
            apart.tensors.push(Memory::Workspace { bytes, least });
            let kind = AccessKind::Write { reads: false, all: true };
            apart.ops[*op].push(Access { tensor: used.len() + nth, kind });
        }
        let plan = rime_graph::plan(&program)?;
        rime_graph::check(&program, &plan)?;
        let collective_plan = rime_graph::plan(&apart)?;
        rime_graph::check(&apart, &collective_plan)?;
        Ok(Self {
            program,
            plan,
            collective: apart,
            collective_plan,
            loops,
            slots: used,
        })
    }

    /// Fills in the address of all workspace: the step's from `base`, and the buffers of its collectives from
    /// `collective`.
    fn place(&self, (base, collective): (u64, u64), frame: &Frame, addresses: &mut [u64]) {
        for (tensor, &slot) in self.slots.iter().enumerate() {
            if let Memory::Workspace { .. } = self.program.tensors[tensor] {
                addresses[slot] = base + self.plan.offsets[tensor];
            }
            if let Memory::Workspace { .. } = self.collective.tensors[tensor] {
                addresses[slot] = collective + self.collective_plan.offsets[tensor];
            }
        }
        for (nth, (op, turn)) in self.loops.iter().enumerate() {
            if let Action::Loop {
                workspace, body, ..
            } = &frame.nodes[*op].action
            {
                let turns = collective + self.collective_plan.offsets[self.slots.len() + nth];
                turn.place((addresses[*workspace], turns), body, addresses);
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

/// What a replay runs: graphs one after another, and loops of them that the host turns, where their collectives call
/// the host, which no loop of a graph may (`hosted_loops`).
pub(crate) struct Run {
    executables: Vec<Executable>,
    pieces: Vec<Piece>,
    /// The graphs NCCL made of its collectives that its own hold copies of, in loops written out, gone after them as
    /// what NCCL keeps for them may be theirs.
    #[expect(dead_code, reason = "held, for its drop")]
    captured: Vec<Captured>,
}

// SAFETY: as for `Executable`: the handles are the driver's, used while building through `&mut Graph`, launched by
// one thread at a time (`Stream::replay_with`), and destroyed in `drop`.
unsafe impl Send for Run {}
// SAFETY: as above: a shared `Run` only launches, from code that has `&mut Graph`.
unsafe impl Sync for Run {}

/// A graph of a run's, by its number, a loop of them, or a transfer to or from the host (`Step::transfer`).
enum Piece {
    Graph(usize),
    Loop { until: Turned, body: Vec<Piece> },
    Transfer { channel: i64, slot: Option<usize>, bytes: usize, to_host: bool },
}

/// Where a replay's transfers go ([`Step::transfer`]): the host's own calls, by channel.
pub trait Host {
    /// Takes what the replay sends on `channel`.
    fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), String>;
    /// Fills `into` with what the replay receives on `channel`.
    fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), String>;
}

/// A replay's host, and where the step's slots are for it.
#[derive(Clone, Copy)]
pub(crate) struct Hosted<'h> {
    pub(crate) host: Option<&'h dyn Host>,
    pub(crate) addresses: &'h [sys::CUdeviceptr],
}

/// How long a loop the host turns goes on: so many turns, or while the word at this address is not zero.
#[derive(Clone, Copy)]
enum Turned {
    Turns(u32),
    Zero(sys::CUdeviceptr),
}

impl Run {
    /// Puts it on `stream`, waiting there for the word that says whether a loop goes on, and for what is before each
    /// transfer, which `hosted` takes or gives.
    ///
    /// # Safety
    /// `stream` must be of its context, which must be current, and nothing else may launch its graphs meanwhile.
    pub(crate) unsafe fn launch(&self, stream: sys::CUstream, hosted: Hosted<'_>) -> Result<(), RuntimeError> {
        // SAFETY: the caller's promise.
        unsafe { self.run(&self.pieces, stream, hosted) }
    }

    /// # Safety
    /// As for [`launch`](Self::launch).
    unsafe fn run(&self, pieces: &[Piece], stream: sys::CUstream, hosted: Hosted<'_>) -> Result<(), RuntimeError> {
        for piece in pieces {
            match piece {
                // SAFETY: the caller's promise, and the graph is complete.
                Piece::Graph(nth) => unsafe { sys::cuGraphLaunch(self.executables[*nth].launchable, stream) }.result()?,
                Piece::Loop { until: Turned::Turns(turns), body } => {
                    for _ in 0..*turns {
                        // SAFETY: as above.
                        unsafe { self.run(body, stream, hosted) }?;
                    }
                }
                Piece::Loop { until: Turned::Zero(flag), body } => {
                    // SAFETY: as above, and the word is the step's, which its graphs write.
                    while unsafe { word(*flag, stream) }? != 0 {
                        // SAFETY: as above.
                        unsafe { self.run(body, stream, hosted) }?;
                    }
                }
                &Piece::Transfer { channel, slot, bytes, to_host } => {
                    let failed = |why: String| RuntimeError::Transfer { channel, why };
                    let host = hosted.host.ok_or_else(|| failed("the replay has no host".into()))?;
                    let address = slot.map(|slot| hosted.addresses[slot]);
                    let mut on_host = vec![0u8; bytes];
                    if to_host {
                        if let Some(address) = address {
                            // SAFETY: the slot holds `bytes` bytes, as does `on_host`, which the wait keeps.
                            unsafe { copied(stream, || sys::cuMemcpyDtoHAsync_v2(on_host.as_mut_ptr().cast(), address, bytes, stream)) }?;
                        }
                        host.send(channel, &on_host).map_err(failed)?;
                    } else {
                        host.receive(channel, &mut on_host).map_err(failed)?;
                        if let Some(address) = address {
                            // SAFETY: as above.
                            unsafe { copied(stream, || sys::cuMemcpyHtoDAsync_v2(address, on_host.as_ptr().cast(), bytes, stream)) }?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Puts the copy `copy` on `stream` and waits for all on it to be done.
///
/// # Safety
/// The copy's memory must be there until it is done, and `stream` must be of the current context.
unsafe fn copied(stream: sys::CUstream, copy: impl FnOnce() -> sys::CUresult) -> Result<(), DriverError> {
    copy().result()?;
    // SAFETY: the caller's promise.
    unsafe { sys::cuStreamSynchronize(stream) }.result()
}

/// The word at `at` once all that is on `stream` is done.
///
/// # Safety
/// `at` must be four bytes of `stream`'s context, which must be current.
unsafe fn word(at: sys::CUdeviceptr, stream: sys::CUstream) -> Result<u32, DriverError> {
    let mut word = 0u32;
    // SAFETY: the caller's promise; the copy writes four bytes into `word`, which the wait keeps until it has.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2((&raw mut word).cast(), at, size_of::<u32>(), stream).result()?;
        sys::cuStreamSynchronize(stream).result()?;
    }
    Ok(word)
}

impl Graph {
    /// How the step was ordered and its workspace packed.
    pub fn plan(&self) -> &StepPlan {
        &self.plan
    }

    /// Where each slot is, of those that are memory and are known: after a replay, its arguments too.
    pub(crate) fn addresses(&self) -> &[u64] {
        &self.layout.addresses
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        self.gpu.context()
    }

    /// Does all of a replay on `arguments` that can fail before anything is put on a stream, building the graph
    /// where no replay has yet. Ranks that all see each other succeed at it can then start together: only CUDA
    /// itself can still refuse one, and the others are then to be let go by
    /// [`Communicator::abort`](crate::Communicator::abort).
    pub fn ready(&mut self, arguments: &[&Tensor]) -> Result<(), RuntimeError> {
        self.check_communicators()?;
        self.give(arguments).map(drop)
    }

    /// The error that a communicator of the step is known to have met.
    pub(crate) fn check_communicators(&self) -> Result<(), RuntimeError> {
        match &self.state {
            State::Unbuilt(prepared) => {
                let mut captured = prepared.captured.iter();
                captured.try_for_each(|captured| captured.among.check())
            }
            State::Built { executable, .. } => {
                let mut communicators = executable.executables.iter().flat_map(|own| &own.communicators);
                communicators.try_for_each(Communicator::check)
            }
            State::Lost => Err(RuntimeError::Unbuilt),
        }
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
    pub(crate) fn give(&mut self, arguments: &[&Tensor]) -> Result<Arc<Run>, RuntimeError> {
        let (expected, got) = (self.arguments.len(), arguments.len());
        if expected != got {
            return Err(RuntimeError::Arguments { expected, got });
        }
        let mut spans: Vec<Span> = (self.buffers.iter())
            .map(|(storage, written)| Span {
                at: storage.cu_deviceptr(),
                bytes: storage.len_bytes() as u64,
                written: *written,
                argument: false,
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
            let at = storage.cu_deviceptr();
            spans.push(Span {
                at,
                bytes: storage.len_bytes() as u64,
                written: argument.written,
                argument: true,
            });
            addresses[argument.slot] = at;
        }
        arguments_apart(&mut spans)?;
        located(&self.layout.slots, &mut addresses);
        // Of the slots of arguments and their views, those somewhere else than in the last replay.
        let moved: Vec<usize> =
            (0..addresses.len()).filter(|slot| addresses[*slot] != self.layout.addresses[*slot]).collect();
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
                users,
                current,
            } => {
                // Only the nodes that use what moved change: a decode step's weights and caches stay where they are.
                let mut changed = vec![!*current; uses.len()];
                for slot in moved {
                    users[slot].iter().for_each(|nth| changed[*nth] = true);
                }
                let uses: Vec<&(usize, sys::CUgraphNode, Action)> = (uses.iter().zip(changed))
                    .filter_map(|(used, changed)| changed.then_some(used))
                    .collect();
                if !uses.is_empty() {
                    *current = false;
                    rebind(&self.gpu, &self.layout, executable, &uses)?;
                }
                *current = true;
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
        let mut collective = vec![false; slots.len()];
        collective_slots(&slots, &frame, &mut collective);
        let plan = StepPlan::make(&mut slots, &frame, &collective)?;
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
        let size = |plan: &Plan| usize::try_from(plan.bytes).map_err(|_| PlanError::TooLarge);
        let shared = gpu.shared_workspace();
        let mut bases = (0, 0);
        if plan.plan.bytes > 0 {
            let bytes = size(&plan.plan)?;
            let workspace = match &shared {
                Some(shared) => RawDeviceBuffer::foreign(Arc::new(shared.lease(bytes)?), bytes),
                None => gpu.zeros(stream, BufferDType::U8, &[plan.plan.bytes])?.storage().clone(),
            };
            bases.0 = workspace.cu_deviceptr();
            buffers.push((workspace, true));
        }
        if plan.collective_plan.bytes > 0 {
            let bytes = size(&plan.collective_plan)?;
            let piece = match &shared {
                Some(shared) => shared.collective(bytes)?,
                None => Arc::new(OnePiece::new(context, bytes)?),
            };
            let piece = RawDeviceBuffer::foreign(piece, bytes);
            bases.1 = piece.cu_deviceptr();
            buffers.push((piece, true));
        }
        plan.place(bases, &frame, &mut addresses);
        located(&slots, &mut addresses);
        let collective = !schedule.events.is_empty();
        let conditions = match plan.loops.is_empty() {
            true => None,
            false => Some(ConditionKernels::load(context)?),
        };
        let mut found = Vec::new();
        ragged(&frame, &mut found);
        let ragged = match found.is_empty() {
            true => None,
            false => {
                let module = context.load_module_from_ptx_src(include_str!("ragged.ptx"))?;
                let module = Owned::new(context.clone(), module);
                let function = |name| -> Result<_, DriverError> {
                    Ok(Arc::new(EntryPoint::new(context.clone(), module.load_function(name)?)))
                };
                let kernels = RaggedKernels { send: function("rime_ragged")?, barrier: function("rime_ragged_barrier")? };
                let mut tables = Vec::with_capacity(found.len());
                for (received, among, _) in found {
                    let words = among.as_ref().map_or(1, |among| table_words(among.ranks().len() as u64));
                    let table = gpu.zeros(stream, BufferDType::U64, &[words])?;
                    // This rank's own is the whole table of one alone. The others' are given in `compile`.
                    if among.is_none() {
                        table.write(stream, &[addresses[received]])?;
                    }
                    buffers.push((table.storage().clone(), false));
                    tables.push(table);
                }
                Some((kernels, tables))
            }
        };
        let layout = Layout { slots, addresses };
        let mut prepared = Prepared {
            frame,
            works: Vec::new(),
            conditions,
            ragged,
            capture: None,
            captured: Vec::new(),
            hosted: vec![false; layout.slots.len()],
            first: Executable::new(context)?,
        };
        prepared.bind(&layout, false)?;
        if collective {
            // No argument is among their tensors, so all their addresses are known.
            let mut found = Vec::new();
            collectives(&layout, &prepared.frame, &mut found);
            for collective in &found {
                collective.among.status()?;
            }
            prepared.capture = Some(Capture::ready(gpu, found)?);
        }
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
            prepared.capture_all()?;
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
        graph.find_peers(stream, exchange)?;
        let built = graph.complete();
        let built_too = all_well(exchange, if built.is_ok() { b"built" } else { b"" });
        built?;
        built_too?;
        Ok(graph)
    }
}

/// Gives the nodes of `uses` in the graphs of `run` the addresses of `layout`.
fn rebind(
    gpu: &Gpu,
    layout: &Layout,
    run: &Run,
    uses: &[&(usize, sys::CUgraphNode, Action)],
) -> Result<(), RuntimeError> {
    // All that can be wrong with the arguments is found before any node changes.
    let mut works = Vec::new();
    for (_, _, action) in uses {
        if let Action::Launch {
            kernel,
            certified,
            args,
            rets,
            scratch,
        } = action
        {
            works.push(layout.bind(kernel, certified, args, rets, scratch)?);
        }
    }
    let mut works = works.into_iter();
    let context = gpu.context();
    context.bind_to_thread()?;
    for &&(nth, node, ref action) in uses {
        let launchable = run.executables[nth].launchable();
        let mut params = match *action {
            Action::Launch { .. } => {
                let work = works.next().expect("every launch was bound");
                // SAFETY: as below. The node was made of this launch, elsewhere.
                unsafe { work.set(launchable, node) }?;
                continue;
            }
            Action::Fill { slot, byte, span } => layout.fill(context, slot, byte, span),
            Action::Copy { from, to } => layout.copy(context, from, to),
            _ => unreachable!("no other operation can use an argument"),
        };
        // SAFETY: the node is of the graph that this executable was made of, or of a loop in it: see `set_node`.
        // `&mut Graph` keeps other threads off both. The context is current, only addresses change, and the
        // submission that runs it holds what is there.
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
    /// Where it has ragged all-to-alls, their kernels, and the table of each, in the order [`ragged`] has them.
    ragged: Option<(RaggedKernels, Vec<Tensor>)>,
    /// Where it has collectives, until they are captured.
    capture: Option<Capture>,
    /// Its collectives, once they are.
    captured: Vec<Captured>,
    /// Whether each slot is the condition of a loop the host turns: see [`hosted_loops`].
    hosted: Vec<bool>,
    /// The graph of its run's first piece, made before any rank waits for another, as one that cannot be made fails by
    /// itself. Of a run with loops the host turns, the others are made as it is built.
    first: Executable,
}

impl Prepared {
    /// Finds the parameters of all launches, and checks that what each operation writes is apart from what else it
    /// uses. Operations that use arguments are left out unless those are `given`.
    fn bind(&mut self, layout: &Layout, given: bool) -> Result<(), RuntimeError> {
        self.works.clear();
        bind_all(layout, &self.frame, given, &mut self.works)
    }

    /// Has NCCL make its part of the graph. Nothing that could fail comes before it, which would leave other ranks
    /// waiting for this one in NCCL.
    fn capture_all(&mut self) -> Result<(), RuntimeError> {
        if let Some(capture) = self.capture.take() {
            // SAFETY: the slots are as long as `exchange` in step.rs found them, and the `Graph` this is part of holds
            // them.
            self.captured = unsafe { capture.go() }?;
        }
        hosted_loops(&self.frame, &self.captured, &mut 0, &mut self.hosted);
        Ok(())
    }

    fn build(self, gpu: &Gpu, layout: &Layout, plan: &StepPlan) -> Result<State, RuntimeError> {
        gpu.context().bind_to_thread()?;
        let Self {
            frame,
            works,
            conditions,
            ragged,
            captured,
            hosted,
            first,
            ..
        } = self;
        let (ragged_kernels, tables) = match ragged {
            Some((kernels, tables)) => (Some(kernels), tables),
            None => (None, Vec::new()),
        };
        let tables: Vec<u64> = tables.iter().map(|table| table.storage().cu_deviceptr()).collect();
        let mut builder = Builder {
            gpu,
            layout,
            works,
            captured,
            conditions: vec![0; layout.slots.len()],
            condition_kernels: conditions,
            ragged_kernels,
            tables,
            at: Cursor::default(),
            writing_out: false,
            written: vec![false; layout.slots.len()],
            hosted,
            first: Some(first),
            executables: Vec::new(),
            current: 0,
            uses: Vec::new(),
        };
        let pieces = builder.pieces(&frame, plan)?;
        let Builder {
            mut executables,
            uses,
            captured,
            ..
        } = builder;
        for executable in &mut executables {
            // SAFETY: the graph is complete, and no other thread has it.
            unsafe { sys::cuGraphInstantiateWithFlags(&mut executable.launchable, executable.graph, 0) }.result()?;
        }
        let mut users = vec![Vec::new(); layout.slots.len()];
        for (nth, (_, _, action)) in uses.iter().enumerate() {
            for slot in action.slots() {
                let of: &mut Vec<usize> = &mut users[slot];
                if of.last() != Some(&nth) {
                    of.push(nth);
                }
            }
        }
        Ok(State::Built {
            executable: Arc::new(Run { executables, pieces, captured }),
            uses,
            users,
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
                scratch,
            } => {
                let bound = known.then(|| layout.bind(kernel, certified, args, rets, scratch));
                works.push(bound.transpose()?);
            }
            Action::Copy { .. } | Action::Collective { .. } | Action::Ragged { .. } if known => {
                layout.check_apart(&node.accesses)?
            }
            Action::Loop { body, .. } => bind_all(layout, body, given, works)?,
            _ => {}
        }
    }
    Ok(())
}

/// Has each view among `slots` where the bytes it is of are in `addresses` ([`Step::within`](crate::Step::within)).
fn located(slots: &[Slot], addresses: &mut [u64]) {
    for (slot, view) in slots.iter().enumerate() {
        if let Some((of, at)) = view.within {
            addresses[slot] = addresses[of] + at;
        }
    }
}

/// Marks in `found` the slot of each buffer of a collective in `frame` and its loops, or that a view of it is of.
fn collective_slots(slots: &[Slot], frame: &Frame, found: &mut [bool]) {
    for node in &frame.nodes {
        match &node.action {
            Action::Collective { pairs, .. } => {
                for slot in pairs.iter().flat_map(|pair| [pair.from, pair.to]) {
                    found[slots[slot].within.map_or(slot, |(of, _)| of)] = true;
                }
            }
            Action::Loop { body, .. } => collective_slots(slots, body, found),
            _ => {}
        }
    }
}

/// Adds the collectives of `frame` and its loops to `found`, in the order all ranks have them.
fn collectives(layout: &Layout, frame: &Frame, found: &mut Vec<Uncaptured>) {
    for node in &frame.nodes {
        match &node.action {
            Action::Collective {
                among,
                kind,
                from,
                pairs,
            } => {
                let part = |pair: &Pair| Part {
                    from: layout.addresses[pair.from],
                    to: layout.addresses[pair.to],
                    element: pair.element,
                    count: pair.count,
                };
                found.push(Uncaptured {
                    among: among.clone(),
                    kind: *kind,
                    from: from.clone(),
                    parts: pairs.iter().map(part).collect(),
                });
            }
            Action::Loop { body, .. } => collectives(layout, body, found),
            _ => {}
        }
    }
}

/// Whether the kernels and communicators of `frame` are of the device of `gpu`.
fn of_device(frame: &Frame, gpu: &Gpu) -> bool {
    frame.nodes.iter().all(|node| match &node.action {
        Action::Launch { kernel, .. } => kernel.context() == gpu.context(),
        // Not only of its context, but one that shares what keeps its collectives in order.
        Action::Collective { among, .. } => Arc::ptr_eq(among.network(), gpu.network()),
        Action::Ragged { among, .. } => {
            among.as_ref().is_none_or(|among| Arc::ptr_eq(among.network(), gpu.network()))
        }
        Action::Loop { body, .. } => of_device(body, gpu),
        Action::Fill { .. } | Action::Copy { .. } | Action::Count { .. } | Action::Test { .. } | Action::Transfer { .. } => {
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
    works: Vec<Option<Work>>,
    captured: Vec<Captured>,
    /// CUDA's handle for each slot that is a loop's condition.
    conditions: Vec<sys::CUgraphConditionalHandle>,
    condition_kernels: Option<ConditionKernels>,
    ragged_kernels: Option<RaggedKernels>,
    /// The address of the table of each ragged all-to-all, in the order the builder comes to them.
    tables: Vec<u64>,
    /// The next of `works`, `captured` and `tables`, which a loop written out comes to again each turn.
    at: Cursor,
    /// Whether it is writing out a loop, whose collectives' graphs it copies for each turn, and whether each slot is the
    /// condition of a loop written out, or of one the host turns.
    writing_out: bool,
    written: Vec<bool>,
    hosted: Vec<bool>,
    /// The graph made first, until a piece takes it; the graphs of the run, and the one it is adding to.
    first: Option<Executable>,
    executables: Vec<Executable>,
    current: usize,
    /// The nodes of operations that use arguments, those in loops among them, each of its graph's number.
    uses: Vec<(usize, sys::CUgraphNode, Action)>,
}

impl Builder<'_> {
    /// The run of `frame`: graphs of its operations, and between them the loops the host turns, each of which is a run
    /// of its own (`hosted_loops`). What comes after such a loop waits for it, as the run goes on only once it is over.
    fn pieces(&mut self, frame: &Frame, plan: &StepPlan) -> Result<Vec<Piece>, RuntimeError> {
        let mut pieces = Vec::new();
        let (mut start, mut loops) = (0, plan.loops.iter());
        // Each graph is built in the order of the operations, as what it takes of the step's launches and collectives
        // comes in that order (`Cursor`): what is before a piece, before what is in it.
        for (nth, node) in frame.nodes.iter().enumerate() {
            let piece = match node.action {
                Action::Transfer { channel, slot, to_host } => {
                    self.graph_before(&mut pieces, (frame, plan), start..nth)?;
                    let bytes = slot.map_or(0, |slot| self.layout.slots[slot].bytes as usize);
                    Piece::Transfer { channel, slot, bytes, to_host }
                }
                Action::Loop { condition, until, ref body, .. } => {
                    let (_, turn) = loops.next().expect("every loop has a plan");
                    if !self.hosted[condition] {
                        continue;
                    }
                    self.graph_before(&mut pieces, (frame, plan), start..nth)?;
                    let until = match until {
                        Until::Turns(turns) => Turned::Turns(turns),
                        Until::Zero(flag) => Turned::Zero(self.layout.addresses[flag]),
                    };
                    Piece::Loop { until, body: self.pieces(body, turn)? }
                }
                _ => continue,
            };
            pieces.push(piece);
            start = nth + 1;
        }
        if start < frame.nodes.len() {
            pieces.push(self.graph_of(frame, plan, start..frame.nodes.len())?);
        }
        Ok(pieces)
    }

    /// Adds to `pieces` a graph of the operations `range` of `frame`, where there are any.
    fn graph_before(
        &mut self,
        pieces: &mut Vec<Piece>,
        (frame, plan): (&Frame, &StepPlan),
        range: Range<usize>,
    ) -> Result<(), RuntimeError> {
        if !range.is_empty() {
            pieces.push(self.graph_of(frame, plan, range)?);
        }
        Ok(())
    }

    /// A graph of its own of the operations `range` of `frame`.
    fn graph_of(&mut self, frame: &Frame, plan: &StepPlan, range: Range<usize>) -> Result<Piece, RuntimeError> {
        let made = match self.first.take() {
            Some(first) => first,
            None => Executable::new(self.gpu.context())?,
        };
        self.executables.push(made);
        self.current = self.executables.len() - 1;
        let graph = self.executables[self.current].graph;
        self.add(graph, frame, plan, &[], range)?;
        Ok(Piece::Graph(self.current))
    }

    /// Adds the operations `range` of `frame` to `graph`, with the waits of `plan` among them, those that wait for
    /// none of them after `after`. Returns those of them that none waits for.
    fn add(
        &mut self,
        graph: sys::CUgraph,
        frame: &Frame,
        plan: &StepPlan,
        after: &[sys::CUgraphNode],
        range: Range<usize>,
    ) -> Result<Vec<sys::CUgraphNode>, RuntimeError> {
        // CUDA runs no graph in a loop that calls the host or uses events, as NCCL's do where it reaches another
        // machine, and says no more than that it is invalid: a loop of a fixed number of turns whose collectives do is
        // written out, with no condition and nothing that counts its turns. One whose turns its data decides the host
        // turns (`pieces`).
        let mut seen = self.at.collective;
        for node in &frame.nodes[range.clone()] {
            match &node.action {
                Action::Collective { .. } => seen += 1,
                Action::Loop { condition, until, body, .. } => {
                    let within = collectives_in(body);
                    let calls_host = self.captured[seen..][..within].iter().any(|captured| captured.calls_host);
                    self.written[*condition] = calls_host && matches!(until, Until::Turns(_));
                    seen += within;
                }
                _ => {}
            }
        }
        // An operation before a loop may set its condition, so the handles come first.
        for node in &frame.nodes[range.clone()] {
            if let Action::Loop { condition, .. } = node.action
                && !self.written[condition]
            {
                self.conditions[condition] = self.condition(graph)?;
            }
        }
        let mut nodes: Vec<sys::CUgraphNode> = Vec::with_capacity(frame.nodes.len());
        let mut waited = vec![false; frame.nodes.len()];
        let mut loops = plan.loops.iter();
        for (nth, (node, waits)) in frame.nodes.iter().zip(&plan.plan.waits).enumerate() {
            // Of another graph of the run, before this one.
            if !range.contains(&nth) {
                if matches!(node.action, Action::Loop { .. }) {
                    loops.next();
                }
                nodes.push(null_mut());
                continue;
            }
            let waits: Vec<usize> = waits.iter().copied().filter(|first| range.contains(first)).collect();
            waits.iter().for_each(|&first| waited[first] = true);
            let waits: Vec<sys::CUgraphNode> = match waits.is_empty() {
                true => after.to_vec(),
                false => waits.iter().map(|&first| nodes[first]).collect(),
            };
            let given = self.layout.uses_arguments(node);
            nodes.push(match node.action {
                Action::Collective { .. } => self.collective(graph, &waits)?,
                // The host's, between the graphs of a run (`pieces`).
                Action::Transfer { .. } => self.empty(graph, &waits)?,
                Action::Launch { .. } | Action::Fill { .. } | Action::Copy { .. } => {
                    let added = self.plain(graph, &waits, &node.action)?;
                    if given {
                        self.uses.push((self.current, added, node.action.clone()));
                    }
                    added
                }
                Action::Count { condition, .. } | Action::Test { condition, .. }
                    if self.written[condition] || self.hosted[condition] =>
                {
                    self.empty(graph, &waits)?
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
                Action::Ragged {
                    operand,
                    offsets,
                    kinds,
                    updates,
                    per_peer,
                    row_bytes,
                    rows,
                    ref among,
                    ..
                } => {
                    let at = |slot: usize| Param::U64(self.layout.addresses[slot]);
                    let table = self.tables[self.at.table];
                    self.at.table += 1;
                    let kernels = (self.ragged_kernels.clone()).expect("a step with ragged all-to-alls has its kernels");
                    let params = vec![
                        at(operand),
                        at(offsets[0]),
                        at(offsets[1]),
                        at(offsets[2]),
                        Param::U64(table),
                        Param::U32(kinds),
                        Param::U32(per_peer),
                        Param::U64(row_bytes),
                        Param::U64(rows[0]),
                        Param::U64(rows[1]),
                    ];
                    // A block of threads for each update.
                    let work = Work {
                        function: kernels.send,
                        grid: [updates, 1, 1],
                        block: [RAGGED_THREADS, 1, 1],
                        cluster: [1; 3],
                        smem_bytes: 0,
                        params,
                    };
                    match among {
                        // Of one rank alone, nothing waits for the others.
                        None => self.launch(graph, &waits, work)?,
                        // The others' results are free before any is written, and all are written before any is read.
                        Some(among) => {
                            let ranks = u32::try_from(among.ranks().len()).expect("a group's ranks are counted in a u32");
                            let own = u32::try_from(among.own()).expect("as are its places");
                            let barrier = || {
                                let params = vec![Param::U64(table), Param::U32(ranks), Param::U32(own)];
                                one_thread(kernels.barrier.clone(), params)
                            };
                            let ready = self.launch(graph, &waits, barrier())?;
                            let sent = self.launch(graph, &[ready], work)?;
                            self.launch(graph, &[sent], barrier())?
                        }
                    }
                }
                Action::Loop {
                    condition,
                    until,
                    ref body,
                    ..
                } => {
                    let (_, plan) = loops.next().expect("every loop has a plan");
                    match until {
                        // Its turns written out, each after the one before.
                        Until::Turns(turns) if self.written[condition] => {
                            let (first, mut last) = (self.at, waits);
                            let outer = std::mem::replace(&mut self.writing_out, true);
                            for _ in 0..turns {
                                self.at = first;
                                let ends = self.add(graph, body, plan, &last, 0..body.nodes.len())?;
                                last = vec![self.empty(graph, &ends)?];
                            }
                            self.writing_out = outer;
                            last[0]
                        }
                        _ => {
                            let (added, turn) = self.while_node(graph, &waits, self.conditions[condition])?;
                            self.add(turn, body, plan, &[], 0..body.nodes.len())?;
                            added
                        }
                    }
                }
            });
        }
        let ends = (nodes.iter().zip(waited).enumerate())
            .filter(|(nth, (_, waited))| range.contains(nth) && !waited)
            .map(|(_, (node, _))| *node);
        Ok(ends.collect())
    }

    /// A node of `graph` that does nothing, after `waits`.
    fn empty(&self, graph: sys::CUgraph, waits: &[sys::CUgraphNode]) -> Result<sys::CUgraphNode, DriverError> {
        let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EMPTY);
        // SAFETY: as in `launch`.
        unsafe { add_node(graph, waits, &mut node) }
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
        let captured = &mut self.captured[self.at.collective];
        self.at.collective += 1;
        self.executables[self.current].communicators.push(captured.among.clone());
        // Where NCCL had nothing to do, there is still something for others to wait for.
        let empty = captured.nodes()?.is_empty();
        let kind = match empty {
            true => sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EMPTY,
            false => sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_GRAPH,
        };
        let mut node = zeroed_node(kind);
        // A copy for each turn of a loop written out, else the captured graph itself.
        let ownership = match self.writing_out {
            true => sys::CUgraphChildGraphNodeOwnership_enum_CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE,
            false => sys::CUgraphChildGraphNodeOwnership_enum_CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE,
        };
        if !empty {
            node.__bindgen_anon_1.graph = sys::CUDA_CHILD_GRAPH_NODE_PARAMS { graph: captured.graph, ownership };
        }
        // SAFETY: as in `launch`; the captured graph is no part of another.
        let added = unsafe { add_node(graph, waits, &mut node) }?;
        if !empty && !self.writing_out {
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
        self.executables[self.current].functions.push(work.function.clone());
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
            Action::Fill { slot, byte, span } => self.layout.fill(context, slot, byte, span),
            Action::Copy { from, to } => self.layout.copy(context, from, to),
            _ => {
                let work = self.works[self.at.work].clone().expect("every launch was bound");
                self.at.work += 1;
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

/// The threads of a block of the ragged all-to-all's kernel, each moving sixteen bytes at a time where it can.
const RAGGED_THREADS: u32 = 256;

/// Where a [`Builder`] is in the launches, collectives and ragged all-to-alls of a step, in the order it comes to them.
#[derive(Clone, Copy, Default)]
struct Cursor {
    work: usize,
    collective: usize,
    table: usize,
}

/// Marks, by its condition, each loop of `frame` that the host turns: one whose turns its data decides with a
/// collective in it that calls the host (`Captured::calls_host`), which CUDA runs in no loop of a graph, and one with
/// such a loop in it. One of a fixed number of turns whose collectives call the host is written out instead. Each of
/// `captured` is of the collective of `frame` and its loops that `at` comes to in turn. Whether `frame` has a collective
/// that calls the host, and whether it has a loop the host turns.
fn hosted_loops(frame: &Frame, captured: &[Captured], at: &mut usize, hosted: &mut [bool]) -> (bool, bool) {
    let (mut calls_host, mut turned) = (false, false);
    for node in &frame.nodes {
        match &node.action {
            Action::Collective { .. } => {
                calls_host |= captured[*at].calls_host;
                *at += 1;
            }
            // The host takes part in each turn of a loop around a transfer.
            Action::Transfer { .. } => turned = true,
            Action::Loop { condition, until, body, .. } => {
                let (calls, within) = hosted_loops(body, captured, at, hosted);
                hosted[*condition] = within || (calls && matches!(until, Until::Zero(_)));
                (calls_host, turned) = (calls_host || calls, turned || hosted[*condition]);
            }
            _ => {}
        }
    }
    (calls_host, turned)
}

/// The collectives of `frame` and its loops.
fn collectives_in(frame: &Frame) -> usize {
    let each = |node: &Node| match &node.action {
        Action::Collective { .. } => 1,
        Action::Loop { body, .. } => collectives_in(body),
        _ => 0,
    };
    frame.nodes.iter().map(each).sum()
}

/// The kernels of `ragged.ptx`: one that sends a rank's rows, and one its group's devices wait for each other at.
#[derive(Clone)]
struct RaggedKernels {
    send: Arc<EntryPoint>,
    barrier: Arc<EntryPoint>,
}

/// The words of the table of a ragged all-to-all among `ranks` ranks: the address of each rank's received buffer and
/// of its counts, then this rank's count of each, and how many times it waited for them (`rime_ragged_barrier`).
const fn table_words(ranks: u64) -> u64 {
    3 * ranks + 1
}

/// The received buffer of each ragged all-to-all of `frame` and its loops, with the ranks it is among and the bytes of
/// its rows and its updates, in the order the graph is built.
fn ragged(frame: &Frame, found: &mut Vec<(usize, Option<Communicator>, (u64, u32))>) {
    for node in &frame.nodes {
        match &node.action {
            Action::Ragged { received, among, row_bytes, updates, .. } => {
                found.push((*received, among.clone(), (*row_bytes, *updates)));
            }
            Action::Loop { body, .. } => ragged(body, found),
            _ => {}
        }
    }
}

/// What tells one process from another, as alike as two can be: its number, and when it first asked.
fn process() -> [u8; 16] {
    static PROCESS: std::sync::OnceLock<[u8; 16]> = std::sync::OnceLock::new();
    *PROCESS.get_or_init(|| {
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let since = u64::try_from(since.as_nanos()).unwrap_or(u64::MAX);
        let mut own = [0; 16];
        own[..8].copy_from_slice(&u64::from(std::process::id()).to_le_bytes());
        own[8..].copy_from_slice(&since.to_le_bytes());
        own
    })
}

impl Graph {
    /// Gives each ragged all-to-all among ranks the received buffer of each rank of its group, and has this rank's
    /// memory reachable from the devices that write there. Every rank calls `exchange` here, those too that have none,
    /// before any makes its collectives: first to give where each of its own is, by its communicator and how many of
    /// its own came before it among those of that communicator, with what it moves; then, where any rank has one,
    /// whether all could reach the others and write their tables. A rank of another process than its peers, a device
    /// that cannot reach another's memory, or one that moves other sizes than its peers is refused on every rank.
    fn find_peers(&self, stream: &mut Stream, exchange: Exchange) -> Result<(), RuntimeError> {
        let mut found = Vec::new();
        let tables = match &self.state {
            State::Unbuilt(prepared) => {
                ragged(&prepared.frame, &mut found);
                prepared.ragged.as_ref().map(|(_, tables)| tables)
            }
            State::Built { .. } | State::Lost => None,
        };
        let mut mine = Shared {
            process: process(),
            device: self.gpu.context().cu_device(),
            own: Vec::new(),
        };
        // By the table of each, those among others.
        let mut among = Vec::new();
        for (nth, (received, of, moved)) in found.into_iter().enumerate() {
            let Some(of) = of else { continue };
            let name = of.group().name;
            let before = mine.own.iter().filter(|own| own.name == name).count() as u32;
            let at = self.layout.addresses[received];
            let table = tables.expect("a step with ragged all-to-alls has their tables")[nth].storage().cu_deviceptr();
            // Its counts of the others, after the addresses of theirs and of their counts.
            let counts = table + 2 * size_of::<u64>() as u64 * of.ranks().len() as u64;
            mine.own.push(Own { name, before, at, counts, bytes: self.layout.slots[received].bytes, moved });
            among.push((nth, of));
        }
        let given = mine.to_bytes();
        let theirs: Vec<Shared> = (all_well(exchange, &given)?.iter().enumerate())
            .map(|(rank, bytes)| Shared::from_bytes(bytes).ok_or(RuntimeError::Peer { rank }))
            .collect::<Result<_, _>>()?;
        if theirs.iter().all(|shared| shared.own.is_empty()) {
            return Ok(());
        }
        let placed = |stream: &mut Stream| -> Result<(), RuntimeError> {
            let mut reached = Vec::new();
            for ((nth, of), own) in among.iter().zip(&mine.own) {
                let ranks = of.ranks().len();
                let (mut table, mut counts) = (Vec::with_capacity(table_words(ranks as u64) as usize), Vec::new());
                for &rank in of.ranks() {
                    let theirs = &theirs[rank];
                    let peer = theirs.own.iter().find(|peer| peer.name == own.name && peer.before == own.before);
                    let what = match peer {
                        _ if theirs.process != mine.process => "is of another process: ranks of several need NCCL's \
                            symmetric memory",
                        None => "has no ragged all-to-all there",
                        Some(peer) if (peer.bytes, peer.moved) != (own.bytes, own.moved) => "moves other sizes there",
                        Some(peer) => {
                            table.push(peer.at);
                            counts.push(peer.counts);
                            reached.push(theirs.device);
                            continue;
                        }
                    };
                    let what = format!("rank {rank} of ragged all-to-all {} among {:?} {what}", own.before, of.ranks());
                    return Err(RuntimeError::Collective(what));
                }
                // Its own counts start at none, as all the others' do, before any of them runs.
                table.extend(counts);
                table.resize(table_words(ranks as u64) as usize, 0);
                let tables = tables.expect("a step with ragged all-to-alls has their tables");
                tables[*nth].write(stream, &table)?;
            }
            reached.sort_unstable();
            reached.dedup();
            reach(&self.gpu, &reached)?;
            // Where its workspace is shared, the others write into that too.
            if let Some(shared) = self.gpu.shared_workspace() {
                shared.reach(&reached)?;
            }
            // Its counts are none before any other is told it may go on, and so writes there.
            stream.synchronize()
        };
        // All go on, or none, before any makes its collectives, in which the others would wait for it.
        let placed = placed(stream);
        let all = all_well(exchange, if placed.is_ok() { b"placed" } else { b"" });
        placed?;
        all.map(drop)
    }
}

/// A ragged all-to-all of this rank's among others, as it tells them of it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Own {
    /// Its communicator's name, which all its ranks know it by, and how many of this rank's among it came before.
    name: u64,
    before: u32,
    /// Where its received buffer is, where its counts of the others are, and how many bytes the buffer has.
    at: u64,
    counts: u64,
    bytes: u64,
    /// Its rows' bytes and its updates.
    moved: (u64, u32),
}

/// What a rank tells all the others of its ragged all-to-alls: its process, its device and each of them.
struct Shared {
    process: [u8; 16],
    device: sys::CUdevice,
    own: Vec<Own>,
}

impl Shared {
    fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = self.process.to_vec();
        bytes.extend(self.device.to_le_bytes());
        for own in &self.own {
            bytes.extend(own.name.to_le_bytes());
            bytes.extend(own.before.to_le_bytes());
            bytes.extend(own.at.to_le_bytes());
            bytes.extend(own.counts.to_le_bytes());
            bytes.extend(own.bytes.to_le_bytes());
            bytes.extend(own.moved.0.to_le_bytes());
            bytes.extend(own.moved.1.to_le_bytes());
        }
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let (process, rest) = bytes.split_first_chunk::<16>()?;
        let (device, rest) = rest.split_first_chunk::<4>()?;
        let (entries, left) = rest.as_chunks::<48>();
        if !left.is_empty() {
            return None;
        }
        let word = |entry: &[u8; 48], at: usize| u64::from_le_bytes(entry[at..at + 8].try_into().expect("eight bytes"));
        let half = |entry: &[u8; 48], at: usize| u32::from_le_bytes(entry[at..at + 4].try_into().expect("four bytes"));
        let own = entries.iter().map(|entry| Own {
            name: word(entry, 0),
            before: half(entry, 8),
            at: word(entry, 12),
            counts: word(entry, 20),
            bytes: word(entry, 28),
            moved: (word(entry, 36), half(entry, 44)),
        });
        Some(Self { process: *process, device: i32::from_le_bytes(*device), own: own.collect() })
    }
}

/// Has the memory of `gpu`'s pool reachable from each of `devices`, which `gpu`'s own device must reach in turn.
fn reach(gpu: &Gpu, devices: &[sys::CUdevice]) -> Result<(), RuntimeError> {
    let own = gpu.context().cu_device();
    gpu.context().bind_to_thread()?;
    for &device in devices.iter().filter(|device| **device != own) {
        let mut can = 0;
        // SAFETY: both are devices of the driver, which writes one integer.
        unsafe { sys::cuDeviceCanAccessPeer(&mut can, own, device) }.result()?;
        if can == 0 {
            let what = format!(
                "a ragged all-to-all writes into the memory of the other ranks' devices, and device {own} cannot reach \
                 device {device}'s: devices that are not peers need NCCL's symmetric memory"
            );
            return Err(RuntimeError::Collective(what));
        }
        // SAFETY: all of a `CUmemAccessDesc`'s bytes zero are one, which is then filled in.
        let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        access.location.type_ = sys::CUmemLocationType_enum_CU_MEM_LOCATION_TYPE_DEVICE;
        sys::set_mem_location_id(&mut access.location, device);
        access.flags = sys::CUmemAccess_flags_enum_CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        // SAFETY: the pool is the device's, whose context is current, and the one description outlives the call.
        unsafe { sys::cuMemPoolSetAccess(gpu.pool().cu_pool(), &access, 1) }.result()?;
    }
    Ok(())
}
