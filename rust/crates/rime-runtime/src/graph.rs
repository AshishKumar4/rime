use std::ops::Range;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use cuda_core::{Context, DriverError, Event, IntoResult, RawDeviceBuffer, sys};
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
use crate::{Communicator, Gpu, Kernel, RuntimeError, Staging, Step, Stream, Tensor};

/// A [`Step`] built into one CUDA graph, to be put on a stream again and again.
///
/// It holds the step's kernels, tensors and workspace. A replay reads whatever the tensors hold by then,
/// so [`Tensor::write`](crate::Tensor::write) changes its inputs. The step's arguments are given to each
/// replay: see [`Stream::replay_with`](crate::Stream::replay_with).
pub struct Graph {
    gpu: Gpu,
    state: State,
    /// Capture determines which loops can be controlled entirely by the device.
    waits_for_host: bool,
    cancel: Option<Cancellation>,
    /// A submission that can still address a peer keeps that peer's allocations.
    pub(crate) peers: Option<Arc<[RawDeviceBuffer]>>,
    peer_writes: bool,
    /// Where all of it is. Of arguments, where they were the last time.
    layout: Layout,
    arguments: Vec<Argument>,
    bindings: Bindings,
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
        uses: Vec<(usize, sys::CUgraphNode, Patch)>,
        /// Of each slot, the places among `uses` of those that use it.
        users: Vec<Vec<usize>>,
        /// Nodes awaiting an update. Kept across driver errors until every update succeeds.
        dirty: Vec<usize>,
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
    /// Views rooted here, including views of views. Step::within already composed their offsets.
    views: Vec<(usize, u64)>,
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
                crate::tensor::aligned(address, contract.dtype)?;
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

    fn uses_arguments(&self, node: &Node) -> bool {
        node.accesses.iter().any(|access| Slot::argument_root(&self.slots, access.tensor).is_some())
    }

    fn flag(&self, slot: usize) -> Result<u64, RuntimeError> {
        let word = self.addresses[slot];
        crate::tensor::aligned(word, BufferDType::U32)?;
        Ok(word)
    }

    /// Copy and fill parameters are identical at construction and after a relocation.
    fn memory_node(&self, context: &Context, action: &Action) -> Option<sys::CUgraphNodeParams> {
        Some(match *action {
            Action::Fill { slot, byte, span } => {
                let (offset, bytes) = span.unwrap_or((0, self.slots[slot].bytes));
                fill_node(context, self.addresses[slot] + offset, byte, bytes)
            }
            Action::Copy { from, to } => {
                copy_node(context, self.addresses[from], self.addresses[to], self.slots[from].bytes)
            }
            _ => return None,
        })
    }
}

/// Checks that two ranges of memory, one of which is written, share none of it.
pub(crate) fn apart((a, a_bytes): (u64, u64), (b, b_bytes): (u64, u64)) -> Result<(), RuntimeError> {
    if rime_graph::overlap(a, a_bytes, b, b_bytes) {
        return Err(RuntimeError::Buffers(format!(
            "of {a_bytes} bytes at {a:#x} and {b_bytes} bytes at {b:#x}, which overlap, one is written"
        )));
    }
    Ok(())
}

/// A nonempty range a replay uses.
#[derive(Clone, Copy)]
struct Span {
    at: u64,
    bytes: u64,
    written: bool,
}

/// The union of fixed spans, once for all buffers and once for writers. The disjoint ranges in each
/// index end in the order they start, so only the first extending past a new argument can overlap it.
struct Bindings {
    fixed: [Vec<Range<u64>>; 2],
    moved: Vec<(usize, u64)>,
    spans: Vec<Span>,
}

impl Bindings {
    fn new(buffers: &[(RawDeviceBuffer, bool)], count: usize) -> Self {
        let fixed = std::array::from_fn(|writers| {
            let mut ranges: Vec<_> = buffers.iter()
                .filter(|(_, written)| writers == 0 || *written)
                .map(|(storage, _)| {
                    let at = storage.cu_deviceptr();
                    at..at + storage.len_bytes() as u64
                })
                .filter(|range| !range.is_empty())
                .collect();
            ranges.sort_unstable_by_key(|range| range.start);
            ranges.dedup_by(|next, prev| {
                let joins = next.start <= prev.end;
                if joins {
                    prev.end = prev.end.max(next.end);
                }
                joins
            });
            ranges
        });
        Self { fixed, moved: Vec::with_capacity(count), spans: Vec::with_capacity(count) }
    }

    /// Nothing in the layout changes until every new binding is valid. A replay with stable addresses
    /// needs only the contract, context and address check on each external argument.
    fn locate(&mut self, layout: &mut Layout, args: &[Argument], given: &[&Tensor], context: &Arc<Context>) -> Result<(), RuntimeError> {
        self.moved.clear();
        for (index, (arg, tensor)) in args.iter().zip(given).enumerate() {
            let (expected, got) = (arg.contract, tensor.contract());
            if expected != got {
                return Err(RuntimeError::Argument { index, expected, got });
            }
            let storage = tensor.storage();
            if storage.context() != context {
                return Err(INVALID_CONTEXT.into());
            }
            let at = storage.cu_deviceptr();
            if at != layout.addresses[arg.slot] {
                let ranges = &self.fixed[usize::from(!arg.written)];
                if let Some(range) = ranges.get(ranges.partition_point(|range| range.end <= at)) {
                    apart((at, layout.slots[arg.slot].bytes), (range.start, range.end - range.start))?;
                }
                self.moved.push((index, at));
            }
        }
        if self.moved.is_empty() {
            return Ok(());
        }
        // Validate simultaneous swaps against the new set. In start order, only the previous span
        // reaching furthest matters, among writers for a read and among all for a write.
        self.spans.clear();
        self.spans.extend(args.iter().zip(given).map(|(arg, tensor)| Span {
            at: tensor.storage().cu_deviceptr(), bytes: layout.slots[arg.slot].bytes, written: arg.written,
        }));
        self.spans.sort_unstable_by_key(|span| span.at);
        let mut furthest: [Option<Span>; 2] = [None; 2];
        for span in &self.spans {
            if let Some(other) = furthest[usize::from(!span.written)] {
                apart((other.at, other.bytes), (span.at, span.bytes))?;
            }
            for kept in &mut furthest[..1 + usize::from(span.written)] {
                if kept.is_none_or(|prev| prev.at + prev.bytes < span.at + span.bytes) {
                    *kept = Some(*span);
                }
            }
        }
        for &(index, at) in &self.moved {
            layout.addresses[args[index].slot] = at;
            for &(view, offset) in &args[index].views {
                layout.addresses[view] = at + offset;
            }
        }
        Ok(())
    }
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
            let mut accesses = crate::step::of_whole(&node.accesses, slots);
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
/// the host, which no loop of a graph may (`controls`).
pub(crate) struct Run {
    executables: Vec<Executable>,
    pieces: Vec<Piece>,
    bridge: Option<Bridge>,
    cancel: Option<Cancellation>,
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

/// How long a loop the host turns goes on: so many turns, or while the word in this slot is not zero.
#[derive(Clone, Copy)]
enum Turned {
    Turns(u32),
    Zero(usize),
}

/// A rank's stop word, visible to its host and device without a stream or
/// graph lock. Submissions keep it alive as long as a kernel can poll it.
#[derive(Clone)]
pub struct Cancellation(Arc<Staging>);

impl Cancellation {
    fn word(&self) -> &AtomicU32 {
        // SAFETY: the word occupies its own naturally aligned, zeroed pinned
        // allocation. Its only accesses are atomic, at system scope on CUDA.
        unsafe { AtomicU32::from_ptr(self.0.host().cast()) }
    }

    fn address(&self) -> u64 {
        self.0.tensor.storage().cu_deviceptr()
    }

    /// Permanently stop a program's ranks. Forbid new peer sends on every
    /// rank before any receiver may stop waiting for a missing one. Already
    /// issued sends still rendezvous at the second barrier (ragged.ptx).
    pub fn stop_all<'a>(ranks: impl Iterator<Item = &'a Self> + Clone) {
        for rank in ranks.clone() {
            rank.word().store(1, Ordering::SeqCst);
        }
        for rank in ranks {
            rank.word().store(2, Ordering::SeqCst);
        }
    }

    /// Whether the graph was stopped while its submissions could still be in flight.
    pub fn stopped(&self) -> bool {
        self.word().load(Ordering::Acquire) != 0
    }

    fn check(stop: Option<&Self>) -> Result<(), RuntimeError> {
        if stop.is_some_and(Self::stopped) {
            return Err(RuntimeError::Collective("a rank failed during submission".into()));
        }
        Ok(())
    }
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
            Cancellation::check(self.cancel.as_ref())?;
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
                    let bridge = self.bridge.as_ref().expect("a host loop has staging");
                    loop {
                        // SAFETY: the flag is a word. The event precedes the host read, and the stream
                        // holds a write lease on staging even if the event reports a failure.
                        let more = unsafe {
                            bridge.arrive(stream, Some(hosted.addresses[*flag]), size_of::<u32>())?;
                            Cancellation::check(self.cancel.as_ref())?;
                            bridge.staging.host().cast::<u32>().read_unaligned()
                        };
                        if more == 0 {
                            break;
                        }
                        // SAFETY: as above.
                        unsafe { self.run(body, stream, hosted) }?;
                    }
                }
                &Piece::Transfer { channel, slot, bytes, to_host } => {
                    let failed = |why: String| RuntimeError::Transfer { channel, why };
                    let host = hosted.host.ok_or_else(|| failed("the replay has no host".into()))?;
                    let address = slot.map(|slot| hosted.addresses[slot]);
                    let bridge = self.bridge.as_ref().expect("a transfer has staging");
                    let source = if to_host { address } else { None };
                    // SAFETY: the largest transfer fits. No other launch can touch the pinned buffer:
                    // other streams cannot obtain its lease and this stream is past its last access.
                    let on_host = unsafe {
                        bridge.arrive(stream, source, bytes)?;
                        Cancellation::check(self.cancel.as_ref())?;
                        std::slice::from_raw_parts_mut(bridge.staging.host().cast::<u8>(), bytes)
                    };
                    if to_host {
                        host.send(channel, on_host).map_err(failed)?;
                    } else {
                        on_host.fill(0);
                        host.receive(channel, on_host).map_err(failed)?;
                        if let Some(address) = address {
                            // SAFETY: the submission keeps both buffers. Stream order carries this
                            // dependency to the consumer without a second wait on the host.
                            unsafe { sys::cuMemcpyHtoDAsync_v2(address, on_host.as_ptr().cast(), bytes, stream) }.result()?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// One pinned buffer and completion event for the boundaries at which the host must participate. A
/// submission leases the buffer for writing through its last device read. On one stream, the next
/// device copy is ordered after that read and the host only touches the bytes after the event.
struct Bridge {
    staging: Staging,
    ready: Owned<Event>,
}

impl Bridge {
    fn new(gpu: &Gpu, bytes: usize) -> Result<Self, RuntimeError> {
        let context = gpu.context();
        let staging = gpu.staging(bytes)?;
        let flags = sys::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING;
        let ready = Owned::new(context.clone(), context.new_event_with_flags(Some(flags))?);
        Ok(Self { staging, ready })
    }

    /// Record readiness after the producer, including any device-to-host copy. A receive orders its
    /// callback after all earlier work too, even for a token with no payload.
    ///
    /// # Safety
    /// The stream is current and owns the staging lease. The source, if given, holds `bytes`
    /// bytes, which fit in the staging buffer.
    unsafe fn arrive(&self, stream: sys::CUstream, source: Option<sys::CUdeviceptr>, bytes: usize) -> Result<(), DriverError> {
        // SAFETY: the caller holds the pinned allocation and the source until the stream is past this event.
        unsafe {
            if let Some(address) = source {
                sys::cuMemcpyDtoHAsync_v2(self.staging.host(), address, bytes, stream).result()?;
            }
            sys::cuEventRecord(self.ready.cu_event(), stream).result()?;
            sys::cuEventSynchronize(self.ready.cu_event()).result()
        }
    }
}

impl Graph {
    /// Bind the lifetimes of graphs that send directly into peers' memory.
    /// A stream retiring late after a failed rank may still write another
    /// rank's table or received tensor. Keep the allocations themselves,
    /// without retaining the peer streams or the graphs that own them.
    pub fn retain_peers(graphs: &mut [&mut Self]) {
        let shared: Arc<[RawDeviceBuffer]> = graphs.iter().filter(|graph| graph.peer_writes)
            .flat_map(|graph| graph.buffers.iter().map(|(storage, _)| storage.clone())).collect();
        for graph in graphs.iter_mut().filter(|graph| graph.peer_writes) {
            graph.peers = Some(Arc::clone(&shared));
        }
    }

    /// A handle an independent launcher can use even during a blocked replay.
    pub fn cancellation(&self) -> Option<Cancellation> {
        self.cancel.clone()
    }

    /// Whether replay can wait for queued work before it finishes submitting the
    /// graph. If any rank does, its peers must be able to submit independently.
    /// This is known after NCCL capture, before the first argument binding.
    pub fn waits_for_host(&self) -> bool {
        self.waits_for_host
    }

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
        Cancellation::check(self.cancel.as_ref())?;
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

    /// Borrow the buffers directly. The stream takes a lease on each for the life of its submission.
    pub(crate) fn buffers<'a>(&'a self, arguments: &'a [&Tensor], run: &'a Run) -> impl Iterator<Item = (&'a RawDeviceBuffer, bool)> {
        let fixed = self.buffers.iter().map(|(storage, written)| (storage, *written));
        let given = arguments.iter().zip(&self.arguments).map(|(tensor, arg)| (tensor.storage(), arg.written));
        let pinned = run.bridge.iter().map(|bridge| (bridge.staging.tensor.storage(), true));
        fixed.chain(given).chain(pinned)
    }

    /// Makes the graph one of the step on `arguments`, and returns it.
    pub(crate) fn give(&mut self, arguments: &[&Tensor]) -> Result<Arc<Run>, RuntimeError> {
        let (expected, got) = (self.arguments.len(), arguments.len());
        if expected != got {
            return Err(RuntimeError::Arguments { expected, got });
        }
        self.bindings.locate(&mut self.layout, &self.arguments, arguments, self.gpu.context())?;
        match &mut self.state {
            State::Unbuilt(prepared) => {
                prepared.bind(&self.layout, true)?;
                self.build()?;
            }
            State::Built { executable, uses, users, dirty } => {
                for &(index, _) in &self.bindings.moved {
                    dirty.extend_from_slice(&users[self.arguments[index].slot]);
                }
                if !dirty.is_empty() {
                    dirty.sort_unstable();
                    dirty.dedup();
                    rebind(&self.gpu, &self.layout, executable, dirty.iter().map(|&nth| &uses[nth]))?;
                    dirty.clear();
                }
            }
            State::Lost => return Err(RuntimeError::Unbuilt),
        }
        match &self.state {
            State::Built { executable, .. } => Ok(executable.clone()),
            _ => Err(RuntimeError::Unbuilt),
        }
    }

    fn build(&mut self) -> Result<(), RuntimeError> {
        if let State::Unbuilt(prepared) = std::mem::replace(&mut self.state, State::Lost) {
            self.state = prepared.build(&self.gpu, &self.layout, &self.plan, self.cancellation())?;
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
        let mut written = vec![false; slots.len()];
        for access in plan.program.ops.iter().flatten().filter(|access| access.writes()) {
            written[plan.slots[access.tensor]] = true;
        }
        for &slot in &plan.slots {
            if let Some(bound) = &slots[slot].tensor {
                if bound.storage().context() != context {
                    return Err(INVALID_CONTEXT.into());
                }
                buffers.push((bound.storage().clone(), written[slot]));
            }
        }
        let mut arguments: Vec<_> = (slots.iter().enumerate())
            .filter_map(|(slot, of)| {
                Some(Argument {
                    slot,
                    contract: of.argument?,
                    written: written[slot],
                    views: Vec::new(),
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
        for (slot, view) in slots.iter().enumerate() {
            if let Some((root, offset)) = view.within {
                if let Ok(index) = arguments.binary_search_by_key(&root, |arg| arg.slot) {
                    arguments[index].views.push((slot, offset));
                } else {
                    addresses[slot] = addresses[root] + offset;
                }
            }
        }
        let collective = !schedule.events.is_empty();
        let conditions = match plan.loops.is_empty() {
            true => None,
            false => Some(ConditionKernels::load(context)?),
        };
        let mut found = Vec::new();
        ragged(&frame, &mut found);
        let peer_writes = found.iter().any(|(_, among, _)| among.is_some());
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
            control: vec![Control::Device; layout.slots.len()],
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
            waits_for_host: false,
            peer_writes,
            peers: None,
            cancel: collective.then(|| gpu.staging(size_of::<u32>()).map(|word| Cancellation(Arc::new(word)))).transpose()?,
            layout,
            bindings: Bindings::new(&buffers, arguments.len()),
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
            self.waits_for_host = prepared.capture_all()? == Control::Host;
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

/// A flag uses the conditional handle made for its own graph, including each copy of a written turn.
enum Patch {
    Plain(Box<Action>),
    Test { function: Arc<EntryPoint>, handle: sys::CUgraphConditionalHandle, flag: usize },
}

fn test_flag(function: &Arc<EntryPoint>, handle: sys::CUgraphConditionalHandle, word: u64, stop: u64) -> Work {
    one_thread(function.clone(), vec![Param::U64(handle), Param::U64(word), Param::U64(stop)])
}

/// Gives the nodes of `uses` in the graphs of `run` the addresses of `layout`.
fn rebind<'a>(
    gpu: &Gpu,
    layout: &Layout,
    run: &Run,
    uses: impl Iterator<Item = &'a (usize, sys::CUgraphNode, Patch)> + Clone,
) -> Result<(), RuntimeError> {
    // All that can be wrong with the arguments is found before any node changes.
    let mut works = Vec::new();
    for (_, _, patch) in uses.clone() {
        let work = match patch {
            Patch::Test { function, handle, flag } =>
                test_flag(function, *handle, layout.flag(*flag)?, run.cancel.as_ref().map_or(0, Cancellation::address)),
            Patch::Plain(action) => match action.as_ref() {
                Action::Launch { kernel, certified, args, rets, scratch } => layout.bind(kernel, certified, args, rets, scratch)?,
                _ => continue,
            },
        };
        works.push(work);
    }
    let mut works = works.into_iter();
    let context = gpu.context();
    context.bind_to_thread()?;
    for &(nth, node, ref patch) in uses {
        let launchable = run.executables[nth].launchable();
        if let Patch::Plain(action) = patch
            && let Some(mut params) = layout.memory_node(context, action)
        {
            // SAFETY: the node belongs to this graph or a loop in it. The context is current,
            // only addresses change, and the submission holds what is there.
            unsafe { set_node(launchable, node, &mut params) }?;
        } else {
            let work = works.next().expect("every launch was bound");
            // SAFETY: as above, with the same function as the original node.
            unsafe { work.set(launchable, node) }?;
        }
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
    /// Whether each slot is the condition of a loop the host turns: see [`controls`].
    control: Vec<Control>,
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
    fn capture_all(&mut self) -> Result<Control, RuntimeError> {
        if let Some(capture) = self.capture.take() {
            // SAFETY: the slots are as long as `exchange` in step.rs found them, and the `Graph` this is part of holds
            // them.
            self.captured = unsafe { capture.go() }?;
        }
        Ok(controls(&self.frame, &mut self.captured.iter(), &mut self.control))
    }

    fn build(self, gpu: &Gpu, layout: &Layout, plan: &StepPlan, cancel: Option<Cancellation>) -> Result<State, RuntimeError> {
        gpu.context().bind_to_thread()?;
        let Self {
            frame,
            works,
            conditions,
            ragged,
            captured,
            control,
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
            staging_bytes: 0,
            stop: cancel.as_ref().map_or(0, Cancellation::address),
            control,
            first: Some(first),
            executables: Vec::new(),
            current: 0,
            uses: Vec::new(),
            users: vec![Vec::new(); layout.slots.len()],
        };
        let pieces = builder.pieces(&frame, plan)?;
        let bridge = (builder.staging_bytes > 0).then(|| Bridge::new(gpu, builder.staging_bytes)).transpose()?;
        let Builder {
            mut executables,
            uses,
            users,
            captured,
            ..
        } = builder;
        for executable in &mut executables {
            // SAFETY: the graph is complete, and no other thread has it.
            unsafe { sys::cuGraphInstantiateWithFlags(&mut executable.launchable, executable.graph, 0) }.result()?;
        }
        Ok(State::Built {
            executable: Arc::new(Run { executables, pieces, captured, bridge, cancel }),
            uses,
            users,
            dirty: Vec::new(),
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
            Action::Test { flag, .. } if known => {
                layout.flag(*flag)?;
            }
            Action::Loop { body, .. } => bind_all(layout, body, given, works)?,
            _ => {}
        }
    }
    Ok(())
}

/// Marks in `found` the slot of each buffer of a collective in `frame` and its loops, or that a view of it is of.
fn collective_slots(slots: &[Slot], frame: &Frame, found: &mut [bool]) {
    for node in &frame.nodes {
        match &node.action {
            Action::Collective { pairs, .. } => {
                for slot in pairs.iter().flat_map(|pair| [pair.from, pair.to]) {
                    found[Slot::root(slots, slot)] = true;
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
    /// Whether it is writing out a loop, whose collectives' graphs it copies for each turn.
    writing_out: bool,
    /// The largest payload or condition crossing a host boundary.
    staging_bytes: usize,
    stop: u64,
    control: Vec<Control>,
    /// The graph made first, until a piece takes it; the graphs of the run, and the one it is adding to.
    first: Option<Executable>,
    executables: Vec<Executable>,
    current: usize,
    /// The nodes of operations that use arguments, those in loops among them, each of its graph's number.
    uses: Vec<(usize, sys::CUgraphNode, Patch)>,
    users: Vec<Vec<usize>>,
}

impl Builder<'_> {
    /// Register each node against the argument whose relocation changes it, including through nested views.
    fn remember(&mut self, node: &Node, added: sys::CUgraphNode, patch: Patch) {
        let nth = self.uses.len();
        for access in &node.accesses {
            let Some(root) = Slot::argument_root(&self.layout.slots, access.tensor) else { continue };
            let users = &mut self.users[root];
            if users.last() != Some(&nth) {
                users.push(nth);
            }
        }
        self.uses.push((self.current, added, patch));
    }

    /// The run of `frame`: graphs of its operations, and between them the loops the host turns, each of which is a run
    /// of its own (`controls`). What comes after such a loop waits for it, as the run goes on only once it is over.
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
                    // A token needs the event too. Even an empty Rust slice requires a non-null pointer.
                    self.staging_bytes = self.staging_bytes.max(bytes.max(1));
                    Piece::Transfer { channel, slot, bytes, to_host }
                }
                Action::Loop { condition, until, ref body, .. } => {
                    let (_, turn) = loops.next().expect("every loop has a plan");
                    if self.control[condition] != Control::Host {
                        continue;
                    }
                    self.graph_before(&mut pieces, (frame, plan), start..nth)?;
                    let until = match until {
                        Until::Turns(turns) => Turned::Turns(turns),
                        Until::Zero(flag) => {
                            self.staging_bytes = self.staging_bytes.max(size_of::<u32>());
                            Turned::Zero(flag)
                        }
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
        // An operation before a loop may set its condition, so the handles come first.
        for node in &frame.nodes[range.clone()] {
            if let Action::Loop { condition, .. } = node.action
                && self.control[condition] == Control::Device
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
                        self.remember(node, added, Patch::Plain(Box::new(node.action.clone())));
                    }
                    added
                }
                Action::Count { condition, .. } | Action::Test { condition, .. }
                    if self.control[condition] != Control::Device =>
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
                    let handle = self.conditions[condition];
                    let function = self.condition_kernels().test.clone();
                    let work = test_flag(&function, handle, self.layout.addresses[flag], self.stop);
                    let added = self.launch(graph, &waits, work)?;
                    if given {
                        self.remember(node, added, Patch::Test { function, handle, flag });
                    }
                    added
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
                        Param::U64(among.as_ref().map_or(0, |group| {
                            table + (table_words(group.ranks().len() as u64) - 1) * size_of::<u64>() as u64
                        })),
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
                            let stop = self.stop;
                            let barrier = || {
                                let params = vec![Param::U64(table), Param::U32(ranks), Param::U32(own), Param::U64(stop)];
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
                        Until::Turns(turns) if self.control[condition] == Control::Written => {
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
        let empty = captured.empty;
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
        let Some(mut node) = self.layout.memory_node(context, action) else {
            let work = self.works[self.at.work].clone().expect("every launch was bound");
            self.at.work += 1;
            return self.launch(graph, waits, work);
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

/// CUDA conditional bodies can include captured device work. Host and event nodes require an
/// ordinary graph, which a counted loop can use by writing out its turns. Only explicit transfers
/// and data-dependent loops around host nodes require replay to return to the host.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Control {
    Device,
    Written,
    Host,
}

/// Visit each capture once in execution order. The strongest constraint in a body also applies
/// to the enclosing loop. Sibling loops retain their own choices.
fn controls(frame: &Frame, captured: &mut std::slice::Iter<'_, Captured>, loops: &mut [Control]) -> Control {
    let mut needed = Control::Device;
    for node in &frame.nodes {
        let mode = match &node.action {
            Action::Collective { .. } => {
                let capture = captured.next().expect("each collective has a capture");
                if capture.calls_host { Control::Written } else { Control::Device }
            }
            Action::Transfer { .. } => Control::Host,
            Action::Loop { condition, until, body, .. } => {
                let within = controls(body, captured, loops);
                loops[*condition] = match (within, until) {
                    (Control::Written, Until::Zero(_)) => Control::Host,
                    _ => within,
                };
                loops[*condition]
            }
            _ => Control::Device,
        };
        needed = needed.max(mode);
    }
    needed
}

/// The kernels of `ragged.ptx`: one that sends a rank's rows, and one its group's devices wait for each other at.
#[derive(Clone)]
struct RaggedKernels {
    send: Arc<EntryPoint>,
    barrier: Arc<EntryPoint>,
}

/// The words of the table of a ragged all-to-all among `ranks` ranks: the address of each rank's received buffer and
/// of its counts, then this rank's count of each, how many times it waited for them
/// (`rime_ragged_barrier`), and the word that inhibits a send after cancellation.
const fn table_words(ranks: u64) -> u64 {
    3 * ranks + 2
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
