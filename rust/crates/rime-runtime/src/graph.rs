use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ops::Range;
use std::ptr::null_mut;
use std::sync::{Arc, Condvar, LazyLock, Mutex, PoisonError};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use cuda_core::{Context, DeviceAllocation, DriverError, Event, IntoResult, RawDeviceBuffer, sys};
use rime_graph::placement::Placement;
use rime_graph::{Access, Memory, Plan, PlanError, Program, Schedule, Violation};
use rime_ptx::codegen::abi::CertifiedLaunch;
use rime_ptx::codegen::tma::{BufferContract, BufferDType, KernelParamBinding, TmaTiledSpec};
use rime_ptx::dynamic_work::{DYNAMIC_WORK_HEADER_BYTES, DynamicWorkHeader, DynamicWorkTables, RowKv};

use crate::capture::{Capture, Captured, ChildTopology, Uncaptured};
use crate::communicator::{Network, Window};
use crate::error::INVALID_CONTEXT;
use crate::kernel::Buffer;
use crate::nccl::Part;
use crate::owned::Owned;
use crate::schedule::schedule;
use crate::step::{
    Action, ConditionalKind, DynamicSlot, ExternalCall, ExternalContext, Frame, Node, Operand,
    Pair, Route, ScratchView, Slot, Until,
};
use crate::work::{
    EntryPoint, Param, Work, add_node, copy_node, default_edge, fill_node, programmatic_edge,
    set_node, zeroed_node,
};
use crate::workspace::OnePiece;
use crate::{Communicator, Gpu, Kernel, RuntimeError, Staging, Step, Stream, Tensor};

/// A [`Step`] built into one CUDA graph, to be put on a stream again and again.
///
/// It holds the step's kernels, tensors and workspace. A replay reads whatever the tensors hold by then,
/// so [`Tensor::write`](crate::Tensor::write) changes its inputs. The step's arguments are given to each
/// replay: see [`Stream::replay_with`](crate::Stream::replay_with).
/// Read-only copy of a graph's pinned `(header_bytes, optional_tables_bytes)`.
pub type DynamicWorkBytes = (Vec<u8>, Option<Vec<u8>>);

pub struct Graph {
    gpu: Gpu,
    state: State,
    /// Check each independent transport once, however often a collective
    /// uses it. The run's captures retain it past the last submission.
    communicators: Vec<Communicator>,
    /// Capture determines which loops can be controlled entirely by the device.
    waits_for_host: bool,
    cancel: Option<Cancellation>,
    /// A submission that can still address a peer keeps that peer's allocations.
    pub(crate) peers: Option<Arc<[RemoteBuffers]>>,
    /// Where all of it is. Of arguments, where they were the last time.
    layout: Layout,
    arguments: Vec<Argument>,
    bindings: Bindings,
    /// The tensors it uses and its workspace, and whether it writes each.
    pub(crate) buffers: Vec<(RawDeviceBuffer, bool)>,
    /// Shared serial workspace leased per execution so idle executables pin no physical HBM.
    shared_workspace: Option<(Arc<crate::workspace::Workspace>, usize)>,
    /// Its [`DynamicWorkHeader`] and tables, where the step has them.
    dynamic_work: Option<DynamicWork>,
    /// That of its device, if it has collectives.
    pub(crate) network: Option<Arc<Network>>,
    plan: Arc<StepPlan>,
    /// Number of times this graph was instantiated (`cuGraphInstantiate`).
    build_count: u64,
    /// Number of replays that invoked `rebind` (`cuGraphExecKernelNodeSetParams` / node updates).
    rebind_count: u64,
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
        /// Retained only when argument-bound captured externals exist, so a child-graph topology
        /// change (`CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE`) rebuilds a new `Run` cleanly while the
        /// previous `Arc<Run>` stays alive in any in-flight stream submissions.
        rebuild: Option<Box<Prepared>>,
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
    alignment: BufferDType,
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
        apart_writes(accesses, |slot| ((), (self.addresses[slot], self.slots[slot].bytes)))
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
                let addr = crate::runtime_abi::checked_device_offset(self.addresses[slot], offset, bytes)
                    .expect("validated fill span does not wrap u64");
                fill_node(context, addr, byte, bytes)
            }
            Action::Copy { from, to } => {
                copy_node(context, self.addresses[from], self.addresses[to], self.slots[from].bytes)
            }
            _ => return None,
        })
    }
}

/// Compare concrete addresses or intervals in the same symbolic allocation.
pub(crate) fn apart_writes<T: Eq>(
    accesses: &[Access],
    range: impl Fn(usize) -> (T, (u64, u64)),
) -> Result<(), RuntimeError> {
    for (i, second) in accesses.iter().enumerate() {
        let (base, span) = range(second.tensor);
        for first in &accesses[..i] {
            if first.writes() || second.writes() {
                let (other, before) = range(first.tensor);
                if base == other { apart(before, span)?; }
            }
        }
    }
    Ok(())
}

fn overlap_error((a, a_bytes): (u64, u64), (b, b_bytes): (u64, u64)) -> RuntimeError {
    RuntimeError::Buffers(format!(
        "of {a_bytes} bytes at {a:#x} and {b_bytes} bytes at {b:#x}, which overlap, one is written"
    ))
}

/// Checks that two ranges of memory, one of which is written, share none of it.
pub(crate) fn apart((a, a_bytes): (u64, u64), (b, b_bytes): (u64, u64)) -> Result<(), RuntimeError> {
    if rime_graph::overlap(a, a_bytes, b, b_bytes) {
        return Err(overlap_error((a, a_bytes), (b, b_bytes)));
    }
    Ok(())
}

/// The union of fixed spans, once for all buffers and once for writers. The disjoint ranges in each
/// index end in the order they start, so only the first extending past a new argument can overlap it.
struct Bindings {
    fixed: [Vec<(u64, u64)>; 2],
    moved: Vec<(usize, u64)>,
    spans: Vec<(u64, u64, bool)>,
}

impl Bindings {
    fn new(buffers: &[(RawDeviceBuffer, bool)], shared_workspace: Option<Range<u64>>, count: usize) -> Self {
        let fixed = std::array::from_fn(|writers| {
            let mut ranges: Vec<(u64, u64)> = buffers
                .iter()
                .filter(|(_, written)| writers == 0 || *written)
                .filter_map(|(storage, _)| {
                    let len = storage.len_bytes() as u64;
                    if len == 0 {
                        return None;
                    }
                    let at = storage.cu_deviceptr();
                    let end = at.checked_add(len).expect("device buffer range fits in u64");
                    Some((at, end))
                })
                .chain(shared_workspace.clone().filter(|range| range.start < range.end).map(|r| (r.start, r.end)))
                .collect();
            ranges.sort_unstable_by_key(|&(start, _)| start);
            crate::runtime_abi::merge_sorted_nonempty_ranges(&ranges)
        });
        Self { fixed, moved: Vec::with_capacity(count), spans: Vec::with_capacity(count) }
    }

    /// Validates new external bindings against fixed buffers and simultaneous swaps without mutating
    /// `layout.addresses`, recording changed slots in `self.moved` for atomic commit after
    /// workspace admission succeeds.
    fn validate(
        &mut self,
        layout: &Layout,
        args: &[Argument],
        given: &[&Tensor],
        context: &Arc<Context>,
    ) -> Result<(), RuntimeError> {
        self.moved.clear();
        self.spans.clear();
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
            let bytes = layout.slots[arg.slot].bytes;
            if crate::runtime_abi::checked_device_offset(at, 0, bytes).is_none() {
                return Err(RuntimeError::Buffers(format!(
                    "buffer of {bytes} bytes at {at:#x} wraps 64-bit address space"
                )));
            }
            if at != layout.addresses[arg.slot] {
                crate::tensor::aligned(at, arg.alignment)?;
                let ranges = &self.fixed[usize::from(!arg.written)];
                if let Some((start, end)) = crate::runtime_abi::find_sorted_range_overlap(ranges, at, bytes) {
                    return Err(overlap_error((at, bytes), (start, end - start)));
                }
                self.moved.push((index, at));
            }
            self.spans.push((at, bytes, arg.written));
        }
        if self.moved.is_empty() {
            return Ok(());
        }
        // Validate simultaneous swaps against the new set. In start order, only the previous span
        // reaching furthest matters, among writers for a read and among all for a write.
        self.spans.sort_unstable_by_key(|&(at, _, _)| at);
        if let Some(ov) = crate::runtime_abi::find_sorted_spans_write_overlap(&self.spans) {
            return Err(overlap_error((ov.a, ov.a_bytes), (ov.b, ov.b_bytes)));
        }
        Ok(())
    }

    /// Commits the previously validated `self.moved` addresses into `layout`. Infallible so
    /// address publication and dirty-node registration happen together as one atomic step.
    fn commit(&self, layout: &mut Layout, args: &[Argument]) {
        for &(index, at) in &self.moved {
            layout.addresses[args[index].slot] = at;
            for &(view, offset) in &args[index].views {
                layout.addresses[view] = at + offset;
            }
        }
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
    /// The plans of each multi-arm conditional (`if_else` / `switch`), by the conditional's place
    /// among the operations.
    pub branches: Vec<(usize, Vec<StepPlan>)>,
    /// The step's slot for each of the program's tensors.
    pub(crate) slots: Vec<usize>,
    /// Placed base device addresses of this frame's local and collective workspace arenas.
    pub(crate) local_base: u64,
    pub(crate) collective_base: u64,
}

impl StepPlan {
    /// The program and plan as JSON, with those of each loop in `loops`: see
    /// [`rime_graph::certificate`].
    pub fn certificate(&self) -> String {
        let loops: Vec<String> = (self.loops.iter())
            .map(|(op, turn)| format!("[{op}, {}]", turn.certificate()))
            .collect();
        let own = rime_graph::certificate(&self.program, &self.plan);
        let exchange = rime_graph::certificate(&self.collective, &self.collective_plan);
        format!("{{\"step\": {own}, \"collective\": {exchange}, \"loops\": [{}]}}", loops.join(", "))
    }

    /// Plans `frame`, its loops and conditionals first, and checks each plan against its
    /// operations: the slots that `collective` says are apart from the rest.
    fn make(
        slots: &[Slot],
        frame: &Frame,
        collective: &[bool],
        placements: &mut Option<std::vec::IntoIter<Placement>>,
    ) -> Result<(Self, u64), RuntimeError> {
        let mut loops = Vec::new();
        let mut branches: Vec<(usize, Vec<StepPlan>)> = Vec::new();
        let mut branch_envelopes: Vec<(usize, Plan, Plan)> = Vec::new();
        let mut children = Vec::new();
        for (op, node) in frame.nodes.iter().enumerate() {
            match &node.action {
                Action::Loop { body, .. } => {
                    let (child, before) = Self::make(slots, body, collective, placements)?;
                    loops.push((op, child));
                    if placements.is_none() {
                        children.push(before);
                    }
                }
                Action::Conditional { bodies, .. } => {
                    let mut arm_plans = Vec::with_capacity(bodies.len());
                    let mut max_before = 0u64;
                    let (mut max_local, mut max_local_least) = (0u64, 0u64);
                    let (mut max_coll, mut max_coll_least) = (0u64, 0u64);
                    for body in bodies {
                        let (child, before) = Self::make(slots, body, collective, placements)?;
                        max_before = max_before.max(before);
                        max_local = max_local.max(child.plan.bytes);
                        max_local_least = max_local_least.max(child.plan.bound.bytes);
                        max_coll = max_coll.max(child.collective_plan.bytes);
                        max_coll_least = max_coll_least.max(child.collective_plan.bound.bytes);
                        arm_plans.push(child);
                    }
                    let env_plan = |bytes: u64, least: u64| Plan {
                        waits: Vec::new(),
                        offsets: Vec::new(),
                        bytes,
                        bound: rime_graph::Bound { bytes: least, tensors: Vec::new() },
                    };
                    // Mutually exclusive arms share one workspace envelope sized to the largest arm.
                    branch_envelopes.push((
                        op,
                        env_plan(max_local, max_local_least),
                        env_plan(max_coll, max_coll_least),
                    ));
                    branches.push((op, arm_plans));
                    if placements.is_none() {
                        children.push(max_before);
                    }
                }
                _ => {}
            }
        }
        let ops = frame.nodes.iter().map(|node| crate::step::of_whole(node.for_placement(), slots)).collect();
        let memory = |id: usize| {
            let slot = &slots[id];
            let place = if let Some(tensor) = &slot.tensor {
                Memory::At { start: tensor.storage().cu_deviceptr(), bytes: slot.bytes }
            } else if slot.argument.is_some()
                || slot.dynamic_slot != DynamicSlot::None
                || slot.frame != frame.id
            {
                Memory::Elsewhere
            } else {
                Memory::Workspace { bytes: slot.bytes, least: slot.least }
            };
            (place, collective[id])
        };
        let mut turns: Vec<(usize, &Plan, &Plan)> = Vec::with_capacity(loops.len() + branch_envelopes.len());
        let (mut li, mut bi) = (0usize, 0usize);
        while li < loops.len() || bi < branch_envelopes.len() {
            let take_loop = match (loops.get(li), branch_envelopes.get(bi)) {
                (Some((lo, _)), Some((bo, _, _))) => lo < bo,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if take_loop {
                let (op, child) = &loops[li];
                turns.push((*op, &child.plan, &child.collective_plan));
                li += 1;
            } else {
                let (op, lp, cp) = &branch_envelopes[bi];
                turns.push((*op, lp, cp));
                bi += 1;
            }
        }
        let (used, mut program, mut apart) = Placement::split(ops, memory, turns);
        let (placement, before) = match placements {
            Some(plans) => {
                let plan = plans.next().ok_or(Violation::Shape)?;
                let bytes = plan.local.bytes;
                (plan, bytes)
            }
            None => Placement::make(&program, &apart, &children)?,
        };
        placement.check(&mut program, &mut apart)?;
        let Placement { local: plan, exchanged: collective_plan, .. } = placement;
        Ok((Self {
            program,
            plan,
            collective: apart,
            collective_plan,
            loops,
            branches,
            slots: used,
            local_base: 0,
            collective_base: 0,
        }, before))
    }

    /// Fills in the address of all workspace: the step's from `base`, and the buffers of its collectives from
    /// `collective`.
    fn place(&mut self, (base, collective): (u64, u64), frame: &Frame, addresses: &mut [u64]) {
        self.local_base = base;
        self.collective_base = collective;
        for (tensor, &slot) in self.slots.iter().enumerate() {
            if let Memory::Workspace { .. } = self.program.tensors[tensor] {
                addresses[slot] = base + self.plan.offsets[tensor];
            }
            if let Memory::Workspace { .. } = self.collective.tensors[tensor] {
                addresses[slot] = collective + self.collective_plan.offsets[tensor];
            }
        }
        let (mut li, mut bi, mut nth) = (0usize, 0usize, 0usize);
        while li < self.loops.len() || bi < self.branches.len() {
            let take_loop = match (self.loops.get(li), self.branches.get(bi)) {
                (Some((lo, _)), Some((bo, _))) => lo < bo,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            let at = self.slots.len() + nth;
            let bases = (base + self.plan.offsets[at], collective + self.collective_plan.offsets[at]);
            if take_loop {
                let (op, turn) = &mut self.loops[li];
                if let Action::Loop { body, .. } = &frame.nodes[*op].action {
                    turn.place(bases, body, addresses);
                }
                li += 1;
            } else {
                let (op, arms) = &mut self.branches[bi];
                if let Action::Conditional { bodies, .. } = &frame.nodes[*op].action {
                    for (arm, body) in arms.iter_mut().zip(bodies) {
                        arm.place(bases, body, addresses);
                    }
                }
                bi += 1;
            }
            nth += 1;
        }
    }
}

/// CUDA's side of a graph.
pub(crate) struct Executable {
    context: Arc<Context>,
    graph: sys::CUgraph,
    /// Null until the graph is complete.
    launchable: sys::CUgraphExec,
    /// Participating ranks in this uninterrupted piece of a host replay.
    participants: Option<Participants>,
    /// The kernels its nodes launch.
    functions: Vec<Arc<EntryPoint>>,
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
            participants: None,
            functions: Vec::new(),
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
    /// The graphs NCCL and stream-captured externals made that its own hold copies of, in loops
    /// written out, gone after them as what NCCL keeps for them may be theirs.
    #[expect(dead_code, reason = "held, for its drop")]
    captured: Vec<Arc<Captured>>,
    /// Retained after `executables` and `captured` drop so device resources owned by any
    /// stream-captured external callback closure outlive the built `CUgraphExec`.
    #[expect(dead_code, reason = "held, for its drop")]
    captured_callbacks: Vec<ExternalCall>,
    // Destroy both the executable and all of NCCL's captures first.
    _windows: Arc<Vec<Window>>,
}

// SAFETY: as for `Executable`: the handles are the driver's, used while building through `&mut Graph`, launched by
// one thread at a time (`Stream::replay_with`), and destroyed in `drop`.
unsafe impl Send for Run {}
// SAFETY: as above: a shared `Run` only launches, from code that has `&mut Graph`.
unsafe impl Sync for Run {}

/// A graph of a run's, by its number, a loop/conditional of them, a host transfer, or an external stream call.
enum Piece {
    Graph(usize),
    Loop { until: Turned, body: Vec<Piece> },
    Conditional { selector: usize, kind: ConditionalKind, bodies: Vec<Vec<Piece>> },
    Transfer { channel: i64, slot: Option<usize>, bytes: usize, to_host: bool },
    External { reads: Vec<Option<usize>>, writes: Vec<Option<usize>>, call: ExternalCall },
}

/// Where a replay's transfers go ([`Step::transfer`]): the host's own calls, by channel.
pub trait Host {
    /// Takes what the replay sends on `channel`.
    fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), String>;
    /// Fills `into` with what the replay receives on `channel`.
    fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), String>;
    /// Optional per-execution user context forwarded to [`Step::external_call`] callbacks.
    fn user_context(&self) -> Option<&(dyn std::any::Any + Send + Sync)> {
        None
    }
}

/// A replay's host, and where the step's slots are for it.
#[derive(Clone, Copy)]
pub(crate) struct Hosted<'h> {
    pub(crate) queue: Option<&'h Mutex<Stream>>,
    pub(crate) ranks: Option<(&'h Rendezvous, usize)>,
    pub(crate) context: &'h Context,
    pub(crate) device: i32,
    pub(crate) pool: sys::CUmemoryPool,
    pub(crate) host: Option<&'h dyn Host>,
    pub(crate) addresses: &'h [sys::CUdeviceptr],
}

/// How long a loop the host turns goes on: so many turns, while the word in this slot is not zero,
/// or at most once if non-zero (`CU_GRAPH_COND_TYPE_IF` host fallback).
#[derive(Clone, Copy)]
enum Turned {
    Turns(u32),
    Zero(usize),
    OnceIf(usize),
    DynamicCount { limit: usize, early_exit: Option<usize> },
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
            // A partial group submission publishes cancellation before
            // the batch handles its error. A second publisher must not
            // move an already released rank back to the first phase.
            rank.word().fetch_max(1, Ordering::SeqCst);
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

/// Rendezvous of the ranks executing one transfer program. Each
/// synchronous callback may start another such program, with its own
/// rendezvous. The shared order is held only while enqueueing a complete
/// group of launches, never while waiting for a rank or for the host.
pub struct Rendezvous {
    order: Arc<Mutex<()>>,
    queues: Vec<Arc<Mutex<Stream>>>,
    abort: Box<dyn Fn() + Send + Sync>,
    arrivals: Mutex<RendezvousState>,
    distributed: Option<Box<Admit>>,
    changed: Condvar,
}

type Admit = dyn Fn(usize, &[usize], usize) -> Result<Box<dyn Send>, RuntimeError> + Send + Sync;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RendezvousPhase {
    Waiting,
    Admitting,
    Launching,
    Done,
}

struct Arrival {
    run: Arc<Run>,
    nth: usize,
    phase: RendezvousPhase,
}

type AbortPanic = Option<Box<dyn std::any::Any + Send>>;

struct RendezvousState {
    arrivals: Vec<Option<Arrival>>,
    stopped: bool,
}

impl Rendezvous {
    pub fn new(
        order: Arc<Mutex<()>>, queues: Vec<Arc<Mutex<Stream>>>, abort: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let state = RendezvousState {
            arrivals: (0..queues.len()).map(|_| None).collect(),
            stopped: false,
        };
        Self { order, queues, abort: Box::new(abort), arrivals: Mutex::new(state), changed: Condvar::new(), distributed: None }
    }

    /// The returned grant keeps this queue's place in the global
    /// submission order until the driver has accepted the launch.
    pub fn distributed(mut self, admit: impl Fn(usize, &[usize], usize) -> Result<Box<dyn Send>, RuntimeError> + Send + Sync + 'static) -> Self {
        self.distributed = Some(Box::new(admit));
        self
    }

    /// Release all arrivals when any participant fails to submit.
    pub fn stop(&self) {
        let mut state = self.arrivals.lock().unwrap_or_else(PoisonError::into_inner);
        state.stopped = true;
        self.changed.notify_all();
    }

    fn enqueue(&self, rank: usize, run: &Run, nth: usize) -> Result<(), DriverError> {
        let exec = &run.executables[nth];
        exec.context.bind_to_thread()?;
        let mut queue = self.queues[rank].lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: each caller retains its run, leases and graph lock until
        // this component has submitted its work.
        unsafe { sys::cuGraphLaunch(exec.launchable, queue.raw_for_enqueue().cu_stream()) }.result()
    }

    fn run_enqueue<'a>(
        &'a self,
        rank: usize,
        run: &Run,
        nth: usize,
    ) -> (std::sync::MutexGuard<'a, RendezvousState>, Result<(), DriverError>, AbortPanic) {
        let own_res = self.enqueue(rank, run, nth);
        let mut abort_panic = None;
        if own_res.is_err() {
            {
                let mut state = self.arrivals.lock().unwrap_or_else(PoisonError::into_inner);
                state.stopped = true;
                self.changed.notify_all();
            }
            // A peer may already be spinning in this collective; cancel before waiting for peers.
            // Defer any unwind from `self.abort` until this rank publishes `Done` and the leader
            // finishes clearing the group, so sibling threads never block forever in `wait_while`.
            abort_panic =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.abort)())).err();
        }
        let mut state = self.arrivals.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = state.arrivals[rank].as_mut() {
            slot.phase = RendezvousPhase::Done;
        }
        self.changed.notify_all();
        (state, own_res, abort_panic)
    }

    fn finish_submit(
        own_res: Result<(), DriverError>,
        abort_panic: AbortPanic,
        aborted: bool,
        rank: usize,
    ) -> Result<(), RuntimeError> {
        if let Some(payload) = abort_panic {
            std::panic::resume_unwind(payload);
        }
        own_res?;
        if aborted {
            return Err(RuntimeError::Peer { rank });
        }
        Ok(())
    }

    fn submit(&self, rank: usize, run: &Arc<Run>, nth: usize, members: &Participants) -> Result<(), RuntimeError> {
        let boundary = members.boundary;
        // All local arrivals retain their grants until every local rank in `group` has finished
        // enqueueing concurrently under the shared global submission order lock.
        let _grant = self.distributed.as_ref().map(|admit| admit(rank, &members.global, boundary)).transpose()?;
        let group = &members.local;
        let stopped = || RuntimeError::Peer { rank };
        let mut state = self.arrivals.lock().unwrap_or_else(PoisonError::into_inner);
        if state.stopped {
            return Err(stopped());
        }
        state.arrivals[rank] = Some(Arrival { run: run.clone(), nth, phase: RendezvousPhase::Waiting });
        // A participant may still be waiting in an earlier, overlapping
        // group. The logical boundary is independent of per-rank
        // executable numbering and CUDA graph object identity.
        let here = |&r: &usize| {
            state.arrivals[r].as_ref().is_some_and(|a| {
                a.phase == RendezvousPhase::Waiting && {
                    let other = &a.run.executables[a.nth];
                    other.participants.as_ref().is_some_and(|p| p.boundary == boundary && p.global == members.global)
                }
            })
        };
        let is_leader = group.iter().all(here);
        if is_leader {
            for &r in group.iter() {
                state.arrivals[r].as_mut().expect("all ranks present").phase = RendezvousPhase::Admitting;
            }
            drop(state);
            let _order = self.order.lock().unwrap_or_else(PoisonError::into_inner);
            {
                let mut state = self.arrivals.lock().unwrap_or_else(PoisonError::into_inner);
                if state.stopped {
                    for &r in group.iter() {
                        state.arrivals[r] = None;
                    }
                    self.changed.notify_all();
                    return Err(stopped());
                }
                for &r in group.iter() {
                    state.arrivals[r].as_mut().expect("all ranks present").phase = RendezvousPhase::Launching;
                }
                self.changed.notify_all();
            }
            // Every rank in `group` calls `cuGraphLaunch` concurrently on its own OS thread so
            // GPFIFO backpressure on one GPU waiting in a peer barrier never blocks sibling GPUs.
            let (mut state, own_res, abort_panic) = self.run_enqueue(rank, run, nth);
            // Hold `_order` until every local peer in `group` has exited `enqueue` (or exited early on stop).
            state = self
                .changed
                .wait_while(state, |s| {
                    group.iter().any(|&r| {
                        s.arrivals[r].as_ref().is_some_and(|a| a.phase != RendezvousPhase::Done)
                    })
                })
                .unwrap_or_else(PoisonError::into_inner);
            let aborted = state.stopped;
            for &r in group.iter() {
                state.arrivals[r] = None;
            }
            self.changed.notify_all();
            drop(state);
            drop(_order);
            return Self::finish_submit(own_res, abort_panic, aborted, rank);
        }

        // Follower: wait for the leader to acquire `self.order` and release the group to launch.
        state = self
            .changed
            .wait_while(state, |s| {
                !s.stopped
                    && s.arrivals[rank]
                        .as_ref()
                        .is_some_and(|a| matches!(a.phase, RendezvousPhase::Waiting | RendezvousPhase::Admitting))
            })
            .unwrap_or_else(PoisonError::into_inner);
        if state.stopped {
            state.arrivals[rank] = None;
            self.changed.notify_all();
            return Err(stopped());
        }
        drop(state);
        let (mut state, own_res, abort_panic) = self.run_enqueue(rank, run, nth);
        // Wait until the leader clears our slot (holding `_order` until all peers finish enqueue).
        state = self
            .changed
            .wait_while(state, |s| s.arrivals[rank].is_some())
            .unwrap_or_else(PoisonError::into_inner);
        let aborted = state.stopped;
        drop(state);
        Self::finish_submit(own_res, abort_panic, aborted, rank)
    }
}

impl Hosted<'_> {
    fn lock(&self) -> Option<std::sync::MutexGuard<'_, Stream>> {
        self.queue.map(|queue| {
            let mut guard = queue.lock().unwrap_or_else(PoisonError::into_inner);
            guard.invalidate_tail_mark();
            guard
        })
    }
}

impl Run {
    /// Puts it on `stream`, waiting there for the word that says whether a loop goes on, and for what is before each
    /// transfer, which `hosted` takes or gives.
    ///
    /// # Safety
    /// `stream` must be of its context, which must be current, and nothing else may launch its graphs meanwhile.
    pub(crate) unsafe fn launch(self: &Arc<Self>, stream: sys::CUstream, hosted: Hosted<'_>) -> Result<(), RuntimeError> {
        // SAFETY: the caller's promise.
        unsafe { self.run(&self.pieces, stream, hosted) }
    }

    /// # Safety
    /// As for [`launch`](Self::launch).
    unsafe fn run(self: &Arc<Self>, pieces: &[Piece], stream: sys::CUstream, hosted: Hosted<'_>) -> Result<(), RuntimeError> {
        for piece in pieces {
            Cancellation::check(self.cancel.as_ref())?;
            match piece {
                Piece::Graph(nth) => {
                    let exec = &self.executables[*nth];
                    if let (Some((ranks, rank)), Some(group)) = (hosted.ranks, &exec.participants) {
                        ranks.submit(rank, self, *nth, group)?;
                        hosted.context.bind_to_thread()?;
                    } else {
                        let _queue = hosted.lock();
                        // SAFETY: the caller's promise, and the graph is complete.
                        unsafe { sys::cuGraphLaunch(exec.launchable, stream) }.result()?;
                    }
                }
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
                            bridge.arrive(stream, hosted, Some(hosted.addresses[*flag]), size_of::<u32>())?;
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
                Piece::Loop { until: Turned::OnceIf(flag), body } => {
                    let bridge = self.bridge.as_ref().expect("a host conditional has staging");
                    // SAFETY: as above.
                    let cond = unsafe {
                        bridge.arrive(stream, hosted, Some(hosted.addresses[*flag]), size_of::<u32>())?;
                        Cancellation::check(self.cancel.as_ref())?;
                        bridge.staging.host().cast::<u32>().read_unaligned()
                    };
                    if cond != 0 {
                        // SAFETY: as above.
                        unsafe { self.run(body, stream, hosted) }?;
                    }
                }
                Piece::Loop { until: Turned::DynamicCount { limit, early_exit }, body } => {
                    let bridge = self.bridge.as_ref().expect("a host loop has staging");
                    let mut iter = 0u32;
                    loop {
                        // SAFETY: `limit` is a 4-byte aligned u32 word and staging fits >= 4 bytes.
                        let max_turns = unsafe {
                            bridge.arrive(stream, hosted, Some(hosted.addresses[*limit]), size_of::<u32>())?;
                            Cancellation::check(self.cancel.as_ref())?;
                            bridge.staging.host().cast::<u32>().read_unaligned()
                        };
                        if iter >= max_turns {
                            break;
                        }
                        if let Some(early) = early_exit {
                            // SAFETY: `early` is a 4-byte aligned u32 word and staging fits >= 4 bytes.
                            let halted = unsafe {
                                bridge.arrive(stream, hosted, Some(hosted.addresses[*early]), size_of::<u32>())?;
                                Cancellation::check(self.cancel.as_ref())?;
                                bridge.staging.host().cast::<u32>().read_unaligned()
                            };
                            if halted != 0 {
                                break;
                            }
                        }
                        // SAFETY: as above.
                        unsafe { self.run(body, stream, hosted) }?;
                        iter = iter.saturating_add(1);
                    }
                }
                Piece::Conditional { selector, kind, bodies } => {
                    let bridge = self.bridge.as_ref().expect("a host conditional has staging");
                    // SAFETY: as above.
                    let value = unsafe {
                        bridge.arrive(stream, hosted, Some(hosted.addresses[*selector]), size_of::<u32>())?;
                        Cancellation::check(self.cancel.as_ref())?;
                        bridge.staging.host().cast::<u32>().read_unaligned()
                    };
                    let chosen = match kind {
                        ConditionalKind::IfElse => {
                            if value != 0 { bodies.first() } else { bodies.get(1) }
                        }
                        ConditionalKind::Switch => bodies.get(value as usize),
                    };
                    if let Some(arm) = chosen {
                        // SAFETY: as above.
                        unsafe { self.run(arm, stream, hosted) }?;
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
                        bridge.arrive(stream, hosted, source, bytes)?;
                        Cancellation::check(self.cancel.as_ref())?;
                        std::slice::from_raw_parts_mut(bridge.staging.host().cast::<u8>(), bytes)
                    };
                    let result = if to_host {
                        host.send(channel, on_host)
                    } else {
                        on_host.fill(0);
                        host.receive(channel, on_host)
                    };
                    // Host code may have submitted work in a different CUDA context.
                    hosted.context.bind_to_thread()?;
                    result.map_err(failed)?;
                    if !to_host && let Some(address) = address {
                        let _queue = hosted.lock();
                        // SAFETY: the submission keeps both buffers. Stream order carries this
                        // dependency to the consumer without a second wait on the host.
                        unsafe { sys::cuMemcpyHtoDAsync_v2(address, on_host.as_ptr().cast(), bytes, stream) }.result()?;
                    }
                }
                Piece::External { reads, writes, call } => {
                    let inputs: Vec<Option<u64>> = reads.iter().map(|slot| slot.map(|s| hosted.addresses[s])).collect();
                    let outputs: Vec<Option<u64>> = writes.iter().map(|slot| slot.map(|s| hosted.addresses[s])).collect();
                    hosted.context.bind_to_thread()?;
                    let ctx = ExternalContext {
                        device: hosted.device,
                        stream,
                        pool: hosted.pool,
                        inputs: &inputs,
                        outputs: &outputs,
                        user_context: hosted.host.and_then(Host::user_context),
                    };
                    let result = (call)(&ctx);
                    // External code may have submitted work in another CUDA context.
                    hosted.context.bind_to_thread()?;
                    result?;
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
    unsafe fn arrive(
        &self, stream: sys::CUstream, hosted: Hosted<'_>, source: Option<sys::CUdeviceptr>, bytes: usize,
    ) -> Result<(), DriverError> {
        // SAFETY: the caller holds the pinned allocation and the source until the stream is past this event.
        unsafe {
            let queue = hosted.lock();
            if let Some(address) = source {
                sys::cuMemcpyDtoHAsync_v2(self.staging.host(), address, bytes, stream).result()?;
            }
            sys::cuEventRecord(self.ready.cu_event(), stream).result()?;
            drop(queue);
            sys::cuEventSynchronize(self.ready.cu_event()).result()
        }
    }
}

impl Graph {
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

    /// Number of times this graph's executable has been instantiated.
    pub fn build_count(&self) -> u64 {
        self.build_count
    }

    /// Number of replays that patched moved buffer addresses on graph nodes via `rebind`.
    pub fn rebind_count(&self) -> u64 {
        self.rebind_count
    }

    /// The [`DynamicWorkHeader`] the last replay was given, where the step has one ([`Step::dynamic_work_header`]).
    pub fn dynamic_work_header(&self) -> Option<&DynamicWorkHeader> {
        self.dynamic_work.as_ref().map(|work| &*work.header)
    }

    /// Device addresses `(header_ptr, tables_ptr)` of the pinned dynamic-work buffers, read-only.
    pub fn dynamic_work_addresses(&self) -> Option<(u64, Option<u64>)> {
        self.dynamic_work.as_ref().map(|work| {
            (
                work.memory.storage().cu_deviceptr(),
                work.tables.as_ref().map(|t| t.storage().cu_deviceptr()),
            )
        })
    }

    /// Read-only snapshot of the `(rows, stages, aux)` dynamic-work tables from the last replay.
    pub fn dynamic_work_tables_snapshot(&self) -> Option<(&[RowKv], &[u32], &[u32])> {
        self.dynamic_work
            .as_ref()
            .map(|work| (work.rows.as_slice(), work.stages.as_slice(), work.aux.as_slice()))
    }

    /// Read-only copy of the live pinned `(header_bytes, tables_bytes)` once no replay writes them.
    pub fn read_dynamic_work_bytes(&self) -> Result<Option<DynamicWorkBytes>, RuntimeError> {
        let Some(work) = self.dynamic_work.as_ref() else {
            return Ok(None);
        };
        let read_pinned = |tensor: &Tensor| -> Result<Vec<u8>, RuntimeError> {
            let lease = tensor
                .try_lease_pinned_read(0, tensor.storage().len_bytes())?
                .ok_or_else(|| RuntimeError::Buffers("dynamic work pinned memory is busy".into()))?;
            Ok(lease.as_slice().to_vec())
        };
        let hdr = read_pinned(&work.memory)?;
        let tbl = work.tables.as_ref().map(read_pinned).transpose()?;
        Ok(Some((hdr, tbl)))
    }

    pub(crate) fn dynamic_work_mut(&mut self) -> Option<&mut DynamicWork> {
        self.dynamic_work.as_mut()
    }

    /// Where each slot is, of those that are memory and are known: after a replay, its arguments too.
    pub(crate) fn addresses(&self) -> &[u64] {
        &self.layout.addresses
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        self.gpu.context()
    }

    pub(crate) fn gpu(&self) -> &Gpu {
        &self.gpu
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
        if matches!(self.state, State::Lost) {
            return Err(RuntimeError::Unbuilt);
        }
        self.communicators.iter().try_for_each(Communicator::check)
    }

    /// Leases the graph's shared serial workspace for one execution (mapping pages at the
    /// fixed VMM base if trimmed while idle).
    fn lease_workspace(&self) -> Result<Option<crate::workspace::Lease>, RuntimeError> {
        self.shared_workspace.as_ref().map(|(ws, bytes)| ws.lease(*bytes)).transpose()
    }

    /// Borrow the buffers directly. The stream takes a lease on each for the life of its submission.
    pub(crate) fn buffers<'a>(&'a self, arguments: &'a [&Tensor], run: &'a Run) -> impl Iterator<Item = (&'a RawDeviceBuffer, bool)> {
        let fixed = self.buffers.iter().map(|(storage, written)| (storage, *written));
        let given = arguments.iter().zip(&self.arguments).map(|(tensor, arg)| (tensor.storage(), arg.written));
        let pinned = run.bridge.iter().map(|bridge| (bridge.staging.tensor.storage(), true));
        fixed.chain(given).chain(pinned)
    }

    /// Makes the graph one of the step on `arguments`, leasing its shared workspace across
    /// build/rebind and returning both the executable and the active lease.
    pub(crate) fn give(
        &mut self,
        arguments: &[&Tensor],
    ) -> Result<(Arc<Run>, Option<crate::workspace::Lease>), RuntimeError> {
        let (expected, got) = (self.arguments.len(), arguments.len());
        if expected != got {
            return Err(RuntimeError::Arguments { expected, got });
        }
        self.bindings.validate(&self.layout, &self.arguments, arguments, self.gpu.context())?;
        let lease = self.lease_workspace()?;
        let cancel = self.cancellation();
        match &mut self.state {
            State::Unbuilt(prepared) => {
                self.bindings.commit(&mut self.layout, &self.arguments);
                let bound = prepared
                    .bind(&self.layout, true)
                    .and_then(|()| prepared.capture_externals(&self.gpu, &self.layout, true));
                if let Err(err) = bound {
                    prepared.clear_argument_external_captures();
                    for arg in &self.arguments {
                        self.layout.addresses[arg.slot] = 0;
                        for &(view, _) in &arg.views {
                            self.layout.addresses[view] = 0;
                        }
                    }
                    return Err(err);
                }
                // For single-rank steps (no SPMD cut synchronization), now that deferred
                // argument-bound FFI calls are captured, re-resolve controls so pure-GPU FFI
                // calls inside `IF`/`SWITCH`/`WHILE` run inside one monolithic `Control::Device`
                // CUDA graph without host splits.
                if !prepared.spmd && !prepared.arg_external_indices.is_empty() {
                    self.waits_for_host = prepared.resolve_controls() == Control::Host;
                }
                self.build()?;
            }
            State::Built { executable, uses, users, dirty, rebuild } => {
                // Commit moved addresses and mark all affected graph nodes atomically after
                // workspace admission succeeds, so a failed workspace remap never desyncs
                // `layout.addresses` from the live CUDA graph parameters.
                self.bindings.commit(&mut self.layout, &self.arguments);
                let was_empty = dirty.is_empty();
                for &(index, _) in &self.bindings.moved {
                    dirty.extend_from_slice(&users[self.arguments[index].slot]);
                }
                if !dirty.is_empty() {
                    if !was_empty || self.bindings.moved.len() > 1 {
                        dirty.sort_unstable();
                        dirty.dedup();
                    }
                    match rebind(&self.gpu, &self.layout, executable, uses, dirty)? {
                        RebindOutcome::Updated(updated) => {
                            self.rebind_count += 1;
                            if let Some(prepared) = rebuild.as_deref_mut() {
                                for (ext_idx, cap) in updated {
                                    prepared.captured_externals[ext_idx] = Some(cap);
                                }
                            }
                            dirty.clear();
                        }
                        RebindOutcome::TopologyChanged(new_captures) => {
                            let Some(prepared) = rebuild.as_deref_mut() else {
                                return Err(RuntimeError::Unbuilt);
                            };
                            let saved: Vec<(usize, Option<Arc<Captured>>)> = new_captures
                                .iter()
                                .map(|(ext_idx, _)| (*ext_idx, prepared.captured_externals[*ext_idx].clone()))
                                .collect();
                            let saved_control = prepared.control.clone();
                            let saved_waits = self.waits_for_host;
                            for (ext_idx, cap) in new_captures {
                                prepared.captured_externals[ext_idx] = Some(cap);
                            }
                            if !prepared.spmd {
                                self.waits_for_host = prepared.resolve_controls() == Control::Host;
                            }
                            let rebuilt = prepared.bind(&self.layout, true).and_then(|()| {
                                prepared.build_state(
                                    true,
                                    &self.gpu,
                                    &self.layout,
                                    &self.plan,
                                    cancel.clone(),
                                )
                            });
                            match rebuilt {
                                Ok(BuiltParts { executable: new_run, uses: new_uses, users: new_users }) => {
                                    self.build_count += 1;
                                    self.rebind_count += 1;
                                    *executable = new_run;
                                    *uses = new_uses;
                                    *users = new_users;
                                    dirty.clear();
                                }
                                Err(err) => {
                                    prepared.control = saved_control;
                                    self.waits_for_host = saved_waits;
                                    for (ext_idx, prev) in saved {
                                        prepared.captured_externals[ext_idx] = prev;
                                    }
                                    return Err(err);
                                }
                            }
                        }
                    }
                }
            }
            State::Lost => return Err(RuntimeError::Unbuilt),
        }
        match &self.state {
            State::Built { executable, .. } => Ok((executable.clone(), lease)),
            _ => Err(RuntimeError::Unbuilt),
        }
    }

    fn build(&mut self) -> Result<(), RuntimeError> {
        if let State::Unbuilt(prepared) = std::mem::replace(&mut self.state, State::Lost) {
            self.state = prepared.build(&self.gpu, &self.layout, &self.plan, self.cancellation())?;
            self.build_count += 1;
        }
        Ok(())
    }

    /// Step 1 of compilation: validates device, computes placement & collective schedule, checks
    /// communicator health (so an already-failed communicator fails before the first SPMD exchange),
    /// and inspects worst-case control without allocating workspace.
    fn plan_step(gpu: &Gpu, mut step: Step) -> Result<PlannedStep, RuntimeError> {
        let mut placements = step.placement.take().map(Vec::into_iter);
        let placement_token = step.placement_token();
        let flatten_counted = step.should_flatten_counted();
        let dynamic_tables = step.dynamic_work_tables();
        let (slots, network, frame) = step.finish()?;
        if !of_device(&frame, gpu) {
            return Err(INVALID_CONTEXT.into());
        }
        let mut collective = vec![false; slots.len()];
        collective_slots(&slots, &frame, &mut collective);
        let (plan, _) = StepPlan::make(&slots, &frame, &collective, &mut placements)?;
        if placements.is_some_and(|mut plans| plans.next().is_some()) {
            return Err(Violation::Shape.into());
        }
        let schedule = schedule(&plan, &frame, &slots, network)?;
        let communicators = if !schedule.events.is_empty() {
            let mut raw = Vec::new();
            collect_communicators(&frame, &mut raw);
            let distinct = Communicator::distinct(raw.into_iter());
            distinct.iter().try_for_each(Communicator::capture_status)?;
            distinct
        } else {
            Vec::new()
        };
        let may_host = may_run_on_host(&frame);
        Ok(PlannedStep {
            slots,
            frame,
            plan,
            schedule,
            communicators,
            may_host,
            placement_token,
            flatten_counted,
            dynamic_tables,
        })
    }

    /// Step 2 of compilation: allocates ordinary/collective workspace (private whenever any rank
    /// in the SPMD group may promote to `Control::Host`), binds non-argument kernels, and builds
    /// the initial empty executable before any rank enters NCCL capture.
    fn allocate(
        gpu: &Gpu,
        stream: &mut Stream,
        planned: PlannedStep,
        may_host: bool,
        spmd: bool,
    ) -> Result<(Self, Schedule), RuntimeError> {
        let PlannedStep {
            slots,
            frame,
            mut plan,
            schedule,
            communicators,
            placement_token,
            flatten_counted,
            dynamic_tables,
            ..
        } = planned;
        let collective = !schedule.events.is_empty();
        let context = gpu.context();

        let mut buffers = Vec::new();
        let mut addresses = vec![0; slots.len()];
        for (slot, address) in slots.iter().zip(&mut addresses) {
            if let Some(tensor) = &slot.tensor {
                *address = tensor.storage().cu_deviceptr();
            }
        }
        let mut written = vec![false; slots.len()];
        for access in plan.program.ops.iter().flatten().filter(|access| access.writes()) {
            if let Some(&slot) = plan.slots.get(access.tensor) {
                written[slot] = true;
            }
        }
        let mut dynamic_work = None;
        if let Some(hdr_slot) = slots.iter().position(|s| s.dynamic_slot == DynamicSlot::Header) {
            let tbl_slot = slots.iter().position(|s| s.dynamic_slot == DynamicSlot::Tables);
            let tables_written = tbl_slot.is_some_and(|s| written[s]);
            let work = DynamicWork::new(gpu, dynamic_tables, written[hdr_slot], tables_written)?;
            addresses[hdr_slot] = work.memory.storage().cu_deviceptr();
            buffers.push((work.memory.storage().clone(), work.written));
            if let Some(tables) = &work.tables {
                if let Some(tbl_slot) = tbl_slot {
                    addresses[tbl_slot] = tables.storage().cu_deviceptr();
                }
                buffers.push((tables.storage().clone(), work.tables_written));
            }
            dynamic_work = Some(work);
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
                let (contract, alignment) = of.argument?;
                Some(Argument {
                    slot,
                    contract,
                    alignment,
                    written: written[slot],
                    views: Vec::new(),
                })
            })
            .collect();
        let size = |plan: &Plan| usize::try_from(plan.bytes).map_err(|_| PlanError::TooLarge);
        let shared = gpu.shared_workspace();
        // A transfer, non-captured external call, or a conditional/data-dependent loop containing
        // a collective or captured external call (on this rank or any SPMD peer) can promote to
        // `Control::Host` and run under `Stream::replay_hosted` (releasing the device submission
        // queue between segments). Allocate exclusive private ordinary and collective workspace
        // before capture so concurrent hosted invocations can never overwrite each other's buffers.
        let private = may_host;
        let mut bases = (0, 0);
        let mut deferred_shared: Option<(Arc<crate::workspace::Workspace>, usize)> = None;
        if plan.plan.bytes > 0 {
            let bytes = size(&plan.plan)?;
            match shared.as_ref().filter(|_| !private) {
                Some(shared) => {
                    bases.0 = shared.validate_reservation(bytes)?;
                    deferred_shared = Some((Arc::clone(shared), bytes));
                }
                None => {
                    let workspace = gpu.uninitialized(stream, BufferDType::U8, &[plan.plan.bytes])?.storage().clone();
                    bases.0 = workspace.cu_deviceptr();
                    buffers.push((workspace, true));
                }
            }
        }
        let mut registered = None;
        if plan.collective_plan.bytes > 0 {
            let bytes = size(&plan.collective_plan)?;
            let piece = match &shared {
                Some(shared) => shared.collective(bytes, private)?,
                None => Arc::new(OnePiece::new(context, bytes, gpu.tracker())?),
            };
            registered = Some(Arc::clone(&piece));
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
        let conditions = match plan.loops.is_empty() && plan.branches.is_empty() {
            true => None,
            false => Some(ConditionKernels::load(context)?),
        };
        let sends = PeerTables::prepare(gpu, stream, &frame)?;
        let peer_writes = sends.as_ref().is_some_and(PeerTables::shared);
        if let Some(memory) = sends.as_ref().and_then(|tables| tables.memory.as_ref()) {
            buffers.push((memory.storage().clone(), peer_writes));
        }
        // Peer-published graphs keep a live lease in `buffers` so remote ranks' direct writes
        // stay backed across `Publication`; all other graphs lease strictly per execution.
        let shared_workspace = match deferred_shared {
            Some((ws, bytes)) if peer_writes => {
                let lease = RawDeviceBuffer::foreign(Arc::new(ws.lease(bytes)?), bytes);
                buffers.push((lease, true));
                None
            }
            other => other,
        };
        let shared_span = shared_workspace.as_ref().map(|(ws, bytes)| ws.base()..ws.base() + *bytes as u64);
        let has_captured_externals = frame.has_captured_externals();
        let layout = Layout { slots, addresses };
        let mut prepared = Prepared {
            frame,
            registered,
            works: Vec::new(),
            conditions,
            sends,
            capture: None,
            captured: Vec::new(),
            captured_externals: Vec::new(),
            arg_external_indices: Vec::new(),
            captured_callbacks: Vec::new(),
            registrations: Vec::new(),
            windows: Arc::new(Vec::new()),
            control: vec![Control::Device; layout.slots.len()],
            may_host,
            spmd,
            placement_token,
            flatten_counted,
            groups: Vec::new(),
            first: Some(Executable::new(context)?),
        };
        prepared.bind(&layout, false)?;
        if collective {
            // No argument is among their tensors, so all their addresses are known.
            let mut found = Vec::new();
            collectives(&layout, &prepared.frame, &mut found);
            if !found.is_empty() {
                prepared.registrations = Registration::groups(&found, prepared.registered.as_ref())?;
                prepared.capture = Some(Capture::ready(gpu, found)?);
            }
        }
        // Collective graphs share `gpu.network()`; unguarded captured-external graphs take a
        // private zero-allocation `Network` turn lock so concurrent launches from a second
        // stream return `CUDA_ERROR_NOT_READY` instead of racing callback-owned scratch.
        let network = if collective {
            Some(gpu.network().clone())
        } else if has_captured_externals && !buffers.iter().any(|(_, is_written)| *is_written) {
            Some(Arc::default())
        } else {
            None
        };
        let graph = Self {
            gpu: gpu.clone(),
            state: State::Unbuilt(Box::new(prepared)),
            communicators,
            waits_for_host: false,
            peers: None,
            cancel: collective.then(|| gpu.staging(size_of::<u32>()).map(|word| Cancellation(Arc::new(word)))).transpose()?,
            layout,
            bindings: Bindings::new(&buffers, shared_span, arguments.len()),
            arguments,
            buffers,
            shared_workspace,
            dynamic_work,
            network,
            plan: Arc::new(plan),
            build_count: 0,
            rebind_count: 0,
        };
        Ok((graph, schedule))
    }

    /// Has NCCL and any captured external calls make their parts, and CUDA all of the graph
    /// unless it has to wait for arguments. NCCL capture runs first so a rank-local workspace
    /// mapping error or external capture failure can never strand peers inside NCCL.
    fn complete(&mut self) -> Result<(), RuntimeError> {
        let mut _ws_lease = None;
        let has_captured_externals = match &mut self.state {
            State::Unbuilt(prepared) => {
                prepared.capture_collectives()?;
                prepared.frame.has_captured_externals()
            }
            State::Built { .. } => false,
            State::Lost => return Err(RuntimeError::Unbuilt),
        };
        if has_captured_externals {
            // Keep shared VMM workspace pages mapped while stream-capturing external GPU calls.
            _ws_lease = self.lease_workspace()?;
        }
        if let State::Unbuilt(prepared) = &mut self.state {
            if has_captured_externals {
                prepared.capture_externals(&self.gpu, &self.layout, false)?;
            }
            self.waits_for_host = prepared.resolve_controls() == Control::Host;
            // SPMD callers coordinate host boundaries before binding.
            if prepared.may_host { return Ok(()); }
        }
        match self.arguments.is_empty() {
            true => {
                if _ws_lease.is_none() {
                    _ws_lease = self.lease_workspace()?;
                }
                self.build()
            }
            false => Ok(()),
        }
    }

    /// Align the pieces between transfers of one SPMD program. NCCL can
    /// capture a host node on just one participant. Such a loop needs
    /// the same submission boundaries everywhere, even on ranks where
    /// the local capture alone could run in a conditional graph.
    pub fn coordinate(graphs: &mut [&mut Self]) -> Result<(), RuntimeError> {
        if graphs.is_empty() { return Ok(()); }
        let mut plans = Vec::with_capacity(graphs.len());
        for graph in graphs {
            let State::Unbuilt(plan) = &mut graph.state else { return Err(RuntimeError::Unbuilt) };
            plan.spmd = true;
            plans.push(plan.as_mut());
        }
        coordinate(&mut plans)
    }

    /// Compute the same control components on all processes. Membership
    /// is global, including indirect paths through another process.
    pub fn coordinate_distributed(
        &mut self, rank: usize, local: &[u32], mut exchange: impl FnMut(&[u8]) -> std::io::Result<Vec<Vec<u8>>>,
    ) -> Result<(), RuntimeError> {
        let State::Unbuilt(plan) = &mut self.state else { return Err(RuntimeError::Unbuilt) };
        plan.spmd = true;
        let mine = contacts(plan);
        let mut message = Vec::new();
        for piece in &mine {
            let mut put = |n: usize| message.extend_from_slice(&(n as u64).to_le_bytes());
            put(piece.len());
            for contact in piece {
                put(contact.node);
                put(contact.ranks.len());
                contact.ranks.iter().copied().for_each(&mut put);
            }
        }
        let all = all_well(&mut exchange, &message)?;
        let count = all.len();
        let mut peers = Vec::with_capacity(count);
        for (source, bytes) in all.iter().enumerate() {
            let bad = || RuntimeError::Peer { rank: source };
            let (words, tail) = bytes.as_chunks::<8>();
            if !tail.is_empty() { return Err(bad()); }
            let mut words = words.iter().map(|word| u64::from_le_bytes(*word) as usize);
            let mut groups = Vec::new();
            while let Some(n) = words.next() {
                let mut piece = Vec::new();
                for _ in 0..n {
                    let node = words.next().ok_or_else(bad)?;
                    let len = words.next().ok_or_else(bad)?;
                    if len > words.len() { return Err(bad()); }
                    let ranks: Vec<_> = words.by_ref().take(len).collect();
                    if !ranks.contains(&source) || ranks.iter().any(|&id| id >= count) {
                        return Err(bad());
                    }
                    piece.push(Contact { node, ranks });
                }
                groups.push(piece);
            }
            peers.push(groups);
        }
        let mut components = components(&peers, Some(local))?;
        if rank >= count { return Err(RuntimeError::Peer { rank }); }
        plan.groups = components.swap_remove(rank);
        Ok(())
    }

    pub(crate) fn compile(
        gpu: &Gpu,
        stream: &mut Stream,
        step: Step,
        exchange: Option<Exchange>,
    ) -> Result<Self, RuntimeError> {
        let planned = Self::plan_step(gpu, step);
        let Some(exchange) = exchange else {
            let planned = planned?;
            if !planned.schedule.events.is_empty() {
                return Err(RuntimeError::Alone);
            }
            let may_host = planned.may_host;
            let (mut graph, _) = Self::allocate(gpu, stream, planned, may_host, false)?;
            graph.complete()?;
            return Ok(graph);
        };
        // Pre-agree schedules AND whether any rank may promote to `Control::Host` (e.g. uneven
        // SPMD groups where a singleton rank lowered a collective to a copy inside `repeat_while`)
        // before allocating storage, so every rank agrees on private workspace and cut sync.
        let mine = planned.as_ref().map_or_else(
            |_| Vec::new(),
            |p| {
                let mut bytes = p.schedule.to_bytes();
                bytes.push(u8::from(p.may_host));
                bytes
            },
        );
        let packets = all_well(exchange, &mine);
        let planned = planned?;
        let packets = packets?;
        let mut agreed_may_host = planned.may_host;
        let schedules: Vec<Schedule> = (packets.iter().enumerate())
            .map(|(rank, bytes)| {
                let (&host_flag, sched_bytes) = bytes.split_last().ok_or(RuntimeError::Peer { rank })?;
                if host_flag > 1 {
                    return Err(RuntimeError::Peer { rank });
                }
                agreed_may_host |= host_flag != 0;
                Schedule::from_bytes(sched_bytes).ok_or(RuntimeError::Peer { rank })
            })
            .collect::<Result<_, _>>()?;
        rime_graph::agree(&schedules)?;
        // NCCL may wait for the other ranks as soon as it is asked for a collective. Complete all
        // rank-local storage/kernel allocation and confirm every rank succeeded before capture.
        let allocated = Self::allocate(gpu, stream, planned, agreed_may_host, true);
        let ready = all_well(exchange, if allocated.is_ok() { b"ready" } else { b"" });
        let (mut graph, schedule) = allocated?;
        ready?;
        graph.find_peers(stream, exchange, &schedule, &schedules)?;
        let built = graph.complete();
        // The successful completion packet includes cuts required by
        // the local capture. One exchange covers every process.
        const BUILT: &[u8] = b"built";
        let mut cuts = Vec::new();
        let mut slots = Vec::new();
        if built.is_ok() {
            cuts.extend_from_slice(BUILT);
            if let State::Unbuilt(plan) = &graph.state && plan.may_host {
                loop_slots(&plan.frame, &mut slots);
                cuts.extend(slots.iter().map(|&slot| u8::from(plan.control[slot] == Control::Host)));
            }
        }
        let built_too = all_well(exchange, &cuts);
        built?;
        for other in built_too? {
            if other.len() != cuts.len() || !other.starts_with(BUILT) {
                return Err(RuntimeError::Collective("different SPMD control regions".into()));
            }
            if let State::Unbuilt(plan) = &mut graph.state {
                for (&slot, &host) in slots.iter().zip(&other[BUILT.len()..]) {
                    if host != 0 {
                        plan.control[slot] = Control::Host;
                        graph.waits_for_host = true;
                    }
                }
            }
        }
        Ok(graph)
    }
}

/// One argument-rooted parameter or alignment check on a cached launch [`Work`].
struct ParamUpdate {
    /// Index in `Work.params`, or `None` for an unbound operand whose alignment must still hold.
    param_index: Option<usize>,
    slot: usize,
    offset: u64,
    dtype: BufferDType,
    abi_start: u32,
    tma: Option<TmaTiledSpec>,
    last_addr: u64,
}

/// A flag uses the conditional handle made for its own graph, including each copy of a written turn.
enum Patch {
    Launch {
        work: Work,
        kernel: Kernel,
        updates: Vec<ParamUpdate>,
    },
    Memory(Box<Action>),
    Send { work: Work, slots: Vec<usize> },
    Test { function: Arc<EntryPoint>, handle: sys::CUgraphConditionalHandle, flag: usize },
    DynCount {
        function: Arc<EntryPoint>,
        handle: sys::CUgraphConditionalHandle,
        counter: usize,
        limit: usize,
        early_exit: Option<usize>,
    },
    CapturedExternal {
        ext_idx: usize,
        reads: Vec<Option<usize>>,
        writes: Vec<Option<usize>>,
        call: ExternalCall,
        last_inputs: Vec<Option<u64>>,
        last_outputs: Vec<Option<u64>>,
        /// Complete topology fingerprint (nodes, kernel functions, edges) of the embedded child graph.
        last_topology: ChildTopology,
        /// Whether the embedded child graph captured a host callback or event node.
        last_calls_host: bool,
        /// Additional unrolled sibling child-graph nodes sharing this logical external call.
        extra_nodes: Vec<(usize, sys::CUgraphNode)>,
    },
}

struct PreparedExternal {
    use_idx: usize,
    ext_idx: usize,
    captured: Arc<Captured>,
    inputs: Vec<Option<u64>>,
    outputs: Vec<Option<u64>>,
}

enum RebindOutcome {
    Updated(Vec<(usize, Arc<Captured>)>),
    TopologyChanged(Vec<(usize, Arc<Captured>)>),
}

fn test_flag(function: &Arc<EntryPoint>, handle: sys::CUgraphConditionalHandle, word: u64, stop: u64) -> Work {
    one_thread(function.clone(), vec![Param::U64(handle), Param::U64(word), Param::U64(stop)])
}

fn dyn_count_work(
    function: &Arc<EntryPoint>,
    handle: sys::CUgraphConditionalHandle,
    counter: u64,
    limit: u64,
    early_exit: u64,
    stop: u64,
) -> Work {
    one_thread(
        function.clone(),
        vec![
            Param::U64(handle),
            Param::U64(counter),
            Param::U64(limit),
            Param::U64(early_exit),
            Param::U64(stop),
        ],
    )
}

/// Updates every dirty node in `uses` in place with the addresses of `layout`, validating all moved
/// alignments and encoding only moved TMA descriptors before mutating any CUDA graph node.
fn rebind(
    gpu: &Gpu,
    layout: &Layout,
    run: &Run,
    uses: &mut [(usize, sys::CUgraphNode, Patch)],
    dirty: &[usize],
) -> Result<RebindOutcome, RuntimeError> {
    // Phase 1: validate every moved argument's alignment, encode moved TMA descriptors, and
    // re-capture moved argument-bound external child graphs before mutating any node so a
    // rejected replay leaves the executable intact.
    let mut prepared_tmas: Vec<(usize, usize, Param)> = Vec::new();
    let mut prepared_externals: Vec<PreparedExternal> = Vec::new();
    let mut capture_stream: Option<Stream> = None;
    for (dirty_pos, &use_idx) in dirty.iter().enumerate() {
        match &uses[use_idx].2 {
            Patch::Launch { kernel, updates, .. } => {
                for (u_idx, u) in updates.iter().enumerate() {
                    let addr = layout.addresses[u.slot] + u.offset;
                    if addr == u.last_addr {
                        continue;
                    }
                    crate::tensor::aligned(addr, u.dtype)?;
                    if !addr.is_multiple_of(u64::from(u.abi_start)) {
                        return Err(RuntimeError::Buffers(format!(
                            "buffer at {addr:#x} has to start at a multiple of {} bytes",
                            u.abi_start
                        )));
                    }
                    if let Some(spec) = &u.tma {
                        prepared_tmas.push((dirty_pos, u_idx, kernel.tensor_map(spec, addr)?));
                    }
                }
            }
            Patch::Test { flag, .. } => {
                layout.flag(*flag)?;
            }
            Patch::DynCount { limit, early_exit, .. } => {
                layout.flag(*limit)?;
                if let Some(early) = early_exit {
                    layout.flag(*early)?;
                }
            }
            Patch::CapturedExternal { ext_idx, reads, writes, call, last_inputs, last_outputs, .. } => {
                let inputs: Vec<Option<u64>> = reads.iter().map(|s| s.map(|id| layout.addresses[id])).collect();
                let outputs: Vec<Option<u64>> = writes.iter().map(|s| s.map(|id| layout.addresses[id])).collect();
                if inputs == *last_inputs && outputs == *last_outputs {
                    continue;
                }
                let captured = Arc::new(capture_one_external(gpu, &mut capture_stream, &inputs, &outputs, call)?);
                prepared_externals.push(PreparedExternal {
                    use_idx,
                    ext_idx: *ext_idx,
                    captured,
                    inputs,
                    outputs,
                });
            }
            Patch::Memory(_) | Patch::Send { .. } => {}
        }
    }
    // Phase 2a: patch all non-child-graph nodes first so no Launch/Memory/Send/Test failure can
    // ever occur after a `CapturedExternal` child graph update.
    let context = gpu.context();
    context.bind_to_thread()?;
    let mut ptrs: Vec<*mut c_void> = Vec::new();
    let mut tmas = prepared_tmas.into_iter();
    let cancel_addr = run.cancel.as_ref().map_or(0, Cancellation::address);
    for (dirty_pos, &use_idx) in dirty.iter().enumerate() {
        let (nth, node, patch) = &mut uses[use_idx];
        let launchable = run.executables[*nth].launchable();
        match patch {
            Patch::Launch { work, updates, .. } => {
                let mut changed = false;
                for (u_idx, u) in updates.iter_mut().enumerate() {
                    let addr = layout.addresses[u.slot] + u.offset;
                    if addr == u.last_addr {
                        continue;
                    }
                    if let Some(p_idx) = u.param_index {
                        changed = true;
                        work.params[p_idx] = if u.tma.is_some() {
                            let (dp, ui, map) = tmas.next().expect("TMA prepared in phase 1");
                            debug_assert_eq!((dp, ui), (dirty_pos, u_idx));
                            map
                        } else {
                            Param::U64(addr)
                        };
                    }
                }
                if changed {
                    // SAFETY: the node belongs to this graph or a loop in it. The context is current,
                    // only addresses change, and the submission holds what is there.
                    if let Err(err) = unsafe { work.set_with_scratch(launchable, *node, &mut ptrs) } {
                        // Force every parameter on this node to refresh on retry so `work.params`
                        // can never lag behind a subsequent relocation back to an old address.
                        for u in updates.iter_mut() {
                            u.last_addr = u64::MAX;
                        }
                        return Err(err.into());
                    }
                }
                for u in updates.iter_mut() {
                    u.last_addr = layout.addresses[u.slot] + u.offset;
                }
            }
            Patch::Memory(action) => {
                let mut params = layout.memory_node(context, action).expect("memory node");
                // SAFETY: as above.
                unsafe { set_node(launchable, *node, &mut params) }?;
            }
            Patch::Send { work, slots } => {
                for (&slot, param) in slots.iter().zip(&mut work.params) {
                    *param = Param::U64(layout.addresses[slot]);
                }
                // SAFETY: as above, with the same function as the original node.
                unsafe { work.set_with_scratch(launchable, *node, &mut ptrs) }?;
            }
            Patch::Test { function, handle, flag } => {
                let mut work = test_flag(function, *handle, layout.addresses[*flag], cancel_addr);
                // SAFETY: as above, with the same function as the original node.
                unsafe { work.set_with_scratch(launchable, *node, &mut ptrs) }?;
            }
            Patch::DynCount { function, handle, counter, limit, early_exit } => {
                let early_addr = early_exit.map_or(0, |slot| layout.addresses[slot]);
                let mut work = dyn_count_work(
                    function,
                    *handle,
                    layout.addresses[*counter],
                    layout.addresses[*limit],
                    early_addr,
                    cancel_addr,
                );
                // SAFETY: as above, with the same function as the original node.
                unsafe { work.set_with_scratch(launchable, *node, &mut ptrs) }?;
            }
            Patch::CapturedExternal { .. } => {}
        }
    }
    // Phase 2b: apply all child-graph updates last, leaving every `last_inputs`/`last_outputs`
    // uncommitted until all child updates succeed so `last_*` can never advance ahead of
    // `Prepared::captured_externals`.
    let poison_externals = |uses: &mut [(usize, sys::CUgraphNode, Patch)], preps: &[PreparedExternal]| {
        for p in preps {
            if let Patch::CapturedExternal { last_inputs, last_outputs, .. } = &mut uses[p.use_idx].2 {
                for slot in last_inputs.iter_mut().chain(last_outputs.iter_mut()) {
                    if slot.is_some() {
                        *slot = Some(u64::MAX);
                    }
                }
            }
        }
    };
    for prep in &prepared_externals {
        let (nth, node, patch) = &uses[prep.use_idx];
        let Patch::CapturedExternal { last_topology, last_calls_host, extra_nodes, .. } = patch else {
            unreachable!("prepared external references a CapturedExternal patch");
        };
        // Detect empty<->non-empty, node-count, node-type, nested child-graph topology, or
        // host-callback capability changes upfront before invoking `cuGraphExecChildGraphNodeSetParams`.
        if prep.captured.topology != *last_topology || prep.captured.calls_host != *last_calls_host {
            poison_externals(uses, &prepared_externals);
            let changed = prepared_externals
                .into_iter()
                .map(|p| (p.ext_idx, p.captured))
                .collect();
            return Ok(RebindOutcome::TopologyChanged(changed));
        }
        // Empty -> empty transition has no CUDA child-graph node to patch; commit in Phase 2c.
        if node.is_null() {
            continue;
        }
        let launchable = run.executables[*nth].launchable();
        // SAFETY: `*node` and every `e_node` are `CU_GRAPH_NODE_TYPE_GRAPH` child nodes in
        // their respective `launchable`, `prep.captured.graph` is a live freshly captured
        // child graph, and CUDA copies updated parameters before `prep.captured` drops.
        let mut update_err = unsafe {
            sys::cuGraphExecChildGraphNodeSetParams(launchable, *node, prep.captured.graph)
        }
        .result()
        .err();
        if update_err.is_none() {
            for &(e_nth, e_node) in extra_nodes.iter() {
                let e_launch = run.executables[e_nth].launchable();
                // SAFETY: `e_node` is a `CU_GRAPH_NODE_TYPE_GRAPH` sibling child node belonging
                // to `e_launch`, and `prep.captured.graph` is a live child graph.
                if let Err(err) = unsafe {
                    sys::cuGraphExecChildGraphNodeSetParams(e_launch, e_node, prep.captured.graph)
                }
                .result()
                {
                    update_err = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = update_err {
            poison_externals(uses, &prepared_externals);
            // Complete topology (nodes, types, kernel `CUfunction`s, dependency edges, and nested
            // child graphs) was verified equal above, so any driver error from
            // `cuGraphExecChildGraphNodeSetParams` (including `CUDA_ERROR_INVALID_VALUE` or `OOM`)
            // is an unrelated failure and must propagate directly rather than rebuilding.
            return Err(err.into());
        }
    }
    let mut updated = Vec::with_capacity(prepared_externals.len());
    for prep in prepared_externals {
        if let Patch::CapturedExternal { last_inputs, last_outputs, last_topology, last_calls_host, .. } = &mut uses[prep.use_idx].2 {
            *last_inputs = prep.inputs;
            *last_outputs = prep.outputs;
            *last_topology = prep.captured.topology.clone();
            *last_calls_host = prep.captured.calls_host;
        }
        updated.push((prep.ext_idx, prep.captured));
    }
    Ok(RebindOutcome::Updated(updated))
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

/// Pre-allocation planning output produced by [`Graph::plan_step`] before SPMD pre-agreement.
struct PlannedStep {
    slots: Vec<Slot>,
    frame: Frame,
    plan: StepPlan,
    schedule: Schedule,
    communicators: Vec<Communicator>,
    may_host: bool,
    placement_token: Option<usize>,
    flatten_counted: bool,
    dynamic_tables: DynamicWorkTables,
}

/// A graph's [`DynamicWorkHeader`] and the tables beside it, pinned and mapped, with what the last replay gave them.
pub(crate) struct DynamicWork {
    pub(crate) memory: Tensor,
    pub(crate) header: Box<DynamicWorkHeader>,
    /// Whether an operation of the graph writes the header, so that each replay writes it again.
    pub(crate) written: bool,
    pub(crate) tables: Option<Tensor>,
    /// Whether an operation of the graph writes the tables, so that each replay writes them again.
    pub(crate) tables_written: bool,
    pub(crate) rows: Vec<RowKv>,
    pub(crate) stages: Vec<u32>,
    pub(crate) aux: Vec<u32>,
    /// Preallocated scratch buffers reused across replays so patching allocates zero heap memory.
    pub(crate) scratch_rows: Vec<RowKv>,
    pub(crate) scratch_stages: Vec<u32>,
    pub(crate) scratch_aux: Vec<u32>,
    pub(crate) table_bytes_buf: Vec<u8>,
}

impl DynamicWork {
    /// A header, zeroed but for its version and the tables it points to, which are zeroed.
    fn new(
        gpu: &Gpu,
        capacity: DynamicWorkTables,
        written: bool,
        tables_written: bool,
    ) -> Result<Self, RuntimeError> {
        let rows = vec![RowKv::default(); capacity.rows as usize];
        let (stages, aux) = (vec![0; capacity.stages as usize], vec![0; capacity.aux as usize]);
        let mut header = DynamicWorkHeader::new();
        let (stages_at, aux_at, total_bytes) = crate::runtime_abi::dynamic_work_table_layout(
            capacity.rows,
            capacity.stages,
            capacity.aux,
        );
        let mut table_bytes_buf = Vec::with_capacity(total_bytes as usize);
        let tables = if total_bytes > 0 {
            write_table_bytes(&rows, &stages, &aux, &mut table_bytes_buf);
            let tables = gpu.pinned_from_host(BufferDType::U8, &[total_bytes], &table_bytes_buf)?;
            let base = tables.storage().cu_deviceptr();
            (header.row_kv_table, header.row_kv_capacity) = (base, capacity.rows);
            (header.stage_tiles_table, header.stage_tiles_capacity) = (base + stages_at, capacity.stages);
            (header.aux_table, header.aux_capacity) = (base + aux_at, capacity.aux);
            Some(tables)
        } else {
            None
        };
        let memory = gpu.pinned_from_host(BufferDType::U8, &[DYNAMIC_WORK_HEADER_BYTES as u64], &header.to_le_bytes())?;
        Ok(Self {
            memory,
            header: Box::new(header),
            written,
            tables,
            tables_written,
            scratch_rows: rows.clone(),
            scratch_stages: stages.clone(),
            scratch_aux: aux.clone(),
            rows,
            stages,
            aux,
            table_bytes_buf,
        })
    }
}

/// Encodes tables' bytes as kernels read them (rows, then stage tiles, then aux words, little-endian)
/// into reusable `out` without reallocating.
pub(crate) fn write_table_bytes(rows: &[RowKv], stages: &[u32], aux: &[u32], out: &mut Vec<u8>) {
    out.clear();
    for row in rows {
        out.extend_from_slice(&row.reads.to_le_bytes());
        out.extend_from_slice(&row.start.to_le_bytes());
        out.extend_from_slice(&row.page_offset.to_le_bytes());
    }
    for &s in stages {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for &a in aux {
        out.extend_from_slice(&a.to_le_bytes());
    }
}

/// Collects every communicator referenced by `Action::Collective` in `frame` and nested bodies.
fn collect_communicators<'a>(frame: &'a Frame, out: &mut Vec<&'a Communicator>) {
    for node in &frame.nodes {
        match &node.action {
            Action::Collective { among, .. } => out.push(among),
            Action::Loop { body, .. } => collect_communicators(body, out),
            Action::Conditional { bodies, .. } => {
                for body in bodies {
                    collect_communicators(body, out);
                }
            }
            _ => {}
        }
    }
}

/// The operations of a step, its kernels' parameters and an empty graph.
struct Prepared {
    frame: Frame,
    registered: Option<Arc<OnePiece>>,
    /// Its launches, in the order [`bind`](Self::bind) comes to them, but for those whose arguments are not known.
    works: Vec<Option<Work>>,
    /// Where its loops need them.
    conditions: Option<ConditionKernels>,
    sends: Option<PeerTables>,
    /// Where it has collectives, until they are captured.
    capture: Option<Capture>,
    /// Its collectives, once they are.
    captured: Vec<Arc<Captured>>,
    /// Its stream-captured pure-GPU external calls, in execution order (`None` for argument-bound
    /// calls deferred until first replay argument binding).
    captured_externals: Vec<Option<Arc<Captured>>>,
    /// Which indices in `captured_externals` were deferred for argument binding (for rollback on
    /// failed first `give()`).
    arg_external_indices: Vec<usize>,
    /// Retained closures for `captured_externals` so callback-owned device resources outlive the graph.
    captured_callbacks: Vec<ExternalCall>,
    registrations: Vec<Registration>,
    windows: Arc<Vec<Window>>,
    /// Whether each slot is the condition of a loop the host turns: see [`controls`].
    control: Vec<Control>,
    /// Pre-agreed across SPMD ranks: whether this rank (or any peer) may promote to `Control::Host`.
    may_host: bool,
    /// Whether this graph was compiled with multi-rank SPMD cut agreement (`compile_among`).
    spmd: bool,
    /// The zero-byte token of [`Step::serial_placement`], which orders placement, not the graph: its waits are
    /// those of the bytes each operation touches (`compute_physical_waits`).
    placement_token: Option<usize>,
    /// Whether counted loops the device would turn are written out instead ([`Step::flatten_counted_loops`]).
    flatten_counted: bool,
    groups: Boundaries,
    /// The graph of its run's first piece, made before any rank waits for another, as one that cannot be made fails by
    /// itself. Of a run with loops the host turns, the others are made as it is built.
    first: Option<Executable>,
}

/// Ranks have the same logical loops and transfers, but can have
/// different tensor slots, captures, and local copies in place of a
/// singleton collective. Number boundaries by control flow alone.
fn loop_slots(frame: &Frame, into: &mut Vec<usize>) {
    for node in &frame.nodes {
        match &node.action {
            Action::Loop { condition, body, .. } => {
                into.push(*condition);
                loop_slots(body, into);
            }
            Action::Conditional { condition, bodies, .. } => {
                into.push(*condition);
                for body in bodies {
                    loop_slots(body, into);
                }
            }
            _ => {}
        }
    }
}

/// Each contact is one jointly scheduled operation (joined operands share
/// the meeting). The node index is local and only used to cut a graph.
#[derive(Clone)]
struct Contact {
    node: usize,
    ranks: Vec<usize>,
}

type Contacts = Vec<Vec<Contact>>;

fn contacts(plan: &Prepared) -> Contacts {
    fn visit(frame: &Frame, control: &[Control], enclosing: Option<usize>, groups: &mut Contacts) {
        for (nth, node) in frame.nodes.iter().enumerate() {
            let at = enclosing.unwrap_or(nth);
            match &node.action {
                Action::Transfer { .. } | Action::External { capture: false, .. } => groups.push(Vec::new()),
                Action::Loop { condition, body, .. } => {
                    let cut = control[*condition] == Control::Host;
                    if cut { groups.push(Vec::new()); }
                    visit(body, control, (!cut).then_some(at), groups);
                    if cut { groups.push(Vec::new()); }
                }
                Action::Conditional { condition, bodies, .. } => {
                    let cut = control[*condition] == Control::Host;
                    for body in bodies {
                        if cut { groups.push(Vec::new()); }
                        visit(body, control, (!cut).then_some(at), groups);
                    }
                    if cut { groups.push(Vec::new()); }
                }
                Action::Collective { among, .. } | Action::Send { among: Some(among), .. } => {
                    groups.last_mut().unwrap().push(Contact { node: at, ranks: among.ranks().to_vec() });
                }
                _ => {}
            }
        }
    }
    let mut groups = vec![Vec::new()];
    visit(&plan.frame, &plan.control, None, &mut groups);
    groups
}

fn coordinate(plans: &mut [&mut Prepared]) -> Result<(), RuntimeError> {
    let mismatch = || RuntimeError::Collective("different SPMD control regions".into());
    let conditions: Vec<_> = plans.iter().map(|p| {
        let mut slots = Vec::new();
        loop_slots(&p.frame, &mut slots);
        slots
    }).collect();
    let mut host = vec![false; conditions[0].len()];
    for (plan, slots) in plans.iter().zip(&conditions) {
        if host.len() != slots.len() { return Err(mismatch()); }
        for (cut, &slot) in host.iter_mut().zip(slots) {
            *cut |= plan.control[slot] == Control::Host;
        }
    }
    let mut peers = Vec::with_capacity(plans.len());
    for (plan, slots) in plans.iter_mut().zip(conditions) {
        for (&cut, slot) in host.iter().zip(slots) {
            if cut { plan.control[slot] = Control::Host; }
        }
        peers.push(contacts(plan));
    }
    for (plan, groups) in plans.iter_mut().zip(components(&peers, None)?) { plan.groups = groups; }
    Ok(())
}

#[derive(Clone)]
struct Participants {
    boundary: usize,
    global: Arc<[usize]>,
    local: Arc<[usize]>,
}

type Boundaries = Vec<Vec<(usize, Participants)>>;

/// Project the order already checked by agree() onto host submissions. A
/// meeting inherits the latest cut of any participant. Adjacent meetings
/// with no intervening cut may share a graph and hence a rendezvous.
fn components(peers: &[Contacts], ranks: Option<&[u32]>) -> Result<Vec<Boundaries>, RuntimeError> {
    let mut plans: Vec<Boundaries> = peers.iter().map(|p| vec![Vec::new(); p.len()]).collect();
    let mut queues: Vec<_> = peers.iter().map(|pieces| {
        pieces.iter().enumerate().flat_map(|(i, part)| part.iter().map(move |c| (i, c))).peekable()
    }).collect();
    let mut last = vec![None; peers.len()];
    let mut meetings: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut parents = Vec::new();
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    loop {
        let mut pending = false;
        let before = meetings.len();
        for rank in 0..peers.len() {
            let Some(&(_, contact)) = queues[rank].peek() else { continue };
            pending = true;
            let group = &contact.ranks;
            // The agreed communicator order distinguishes successive
            // occurrences even when group membership repeats.
            if group.first() != Some(&rank) || !group.iter().all(|&r| {
                queues[r].peek().is_some_and(|(_, c)| c.ranks == *group)
            }) {
                continue;
            }
            let mut meeting = Vec::with_capacity(group.len());
            let mut level = 0;
            for &r in group {
                let (piece, c) = queues[r].next().ok_or(RuntimeError::Peer { rank: r })?;
                if let Some((prev, depth, _)) = last[r] {
                    level = level.max(depth + usize::from(prev != piece));
                }
                meeting.push((r, piece, c.node));
            }
            let id = meetings.len();
            parents.push(id);
            for &(r, piece, _) in &meeting {
                if let Some((_, depth, prev)) = last[r] && depth == level {
                    let a = root(&mut parents, prev);
                    let b = root(&mut parents, id);
                    parents[a] = b;
                }
                last[r] = Some((piece, level, id));
            }
            meetings.push(meeting);
        }
        if !pending { break; }
        if meetings.len() == before {
            return Err(RuntimeError::Collective("inconsistent hosted collective order".into()));
        }
    }
    let mut joined = vec![Vec::new(); meetings.len()];
    for (i, meeting) in meetings.into_iter().enumerate() {
        joined[root(&mut parents, i)].extend(meeting);
    }
    for (boundary, mut participants) in joined.into_iter().enumerate() {
        if participants.is_empty() { continue; }
        participants.sort_unstable();
        participants.dedup_by_key(|(rank, ..)| *rank);
        let global: Arc<[usize]> = participants.iter().map(|&(r, ..)| r).collect();
        let local = match ranks {
            Some(ids) => global.iter().filter_map(|&id| ids.binary_search(&(id as u32)).ok()).collect(),
            None => global.clone(),
        };
        let group = Participants { global, local, boundary };
        for (rank, piece, node) in participants {
            plans[rank][piece].push((node, group.clone()));
        }
    }
    for part in plans.iter_mut().flatten() {
        part.sort_unstable_by_key(|(node, _)| *node);
        if part.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(RuntimeError::Collective("host cut inside a device-controlled region".into()));
        }
    }
    Ok(plans)
}

impl Prepared {
    /// Finds the parameters of all launches, and checks that what each operation writes is apart from what else it
    /// uses. When `given` is false (`Graph::prepare`), binds every non-argument operation once and reserves `None`
    /// slots for argument operations. When `given` is true (first replay), binds and validates only argument-using
    /// operations in place so static non-argument launches are never re-bound.
    fn bind(&mut self, layout: &Layout, given: bool) -> Result<(), RuntimeError> {
        if !given {
            self.works.clear();
            return bind_all(layout, &self.frame, false, &mut self.works, &mut 0);
        }
        let mut cursor = 0;
        bind_all(layout, &self.frame, true, &mut self.works, &mut cursor)
    }

    /// Has NCCL make its part of the graph. Nothing that could fail rank-locally comes before it,
    /// which would leave other ranks waiting for this one in NCCL.
    fn capture_collectives(&mut self) -> Result<(), RuntimeError> {
        if let Some(capture) = self.capture.take() {
            // SAFETY: the slots are as long as `exchange` in step.rs found them, and the `Graph` this is part of holds
            // them.
            self.captured = unsafe { capture.go() }?.into_iter().map(Arc::new).collect();
        }
        Ok(())
    }

    /// Stream-captures pure-GPU external calls in execution order: fixed calls when `given == false`
    /// (`Graph::complete`), and argument-bound calls when `given == true` (first `Graph::give`).
    fn capture_externals(&mut self, gpu: &Gpu, layout: &Layout, given: bool) -> Result<(), RuntimeError> {
        let mut capture_stream: Option<Stream> = None;
        if !given {
            self.captured_externals.clear();
            self.captured_callbacks.clear();
            self.arg_external_indices.clear();
            capture_externals(
                gpu,
                layout,
                &self.frame,
                false,
                &mut capture_stream,
                &mut self.captured_externals,
                &mut self.captured_callbacks,
                &mut self.arg_external_indices,
                &mut 0,
            )
        } else {
            if self.arg_external_indices.is_empty() {
                return Ok(());
            }
            capture_externals(
                gpu,
                layout,
                &self.frame,
                true,
                &mut capture_stream,
                &mut self.captured_externals,
                &mut self.captured_callbacks,
                &mut self.arg_external_indices,
                &mut 0,
            )
        }
    }

    fn clear_argument_external_captures(&mut self) {
        for &idx in &self.arg_external_indices {
            if let Some(slot) = self.captured_externals.get_mut(idx) {
                *slot = None;
            }
        }
    }

    fn resolve_controls(&mut self) -> Control {
        controls(
            &self.frame,
            &mut self.captured.iter(),
            &mut self.captured_externals.iter(),
            &mut self.control,
            self.flatten_counted,
        )
    }

    fn build(mut self, gpu: &Gpu, layout: &Layout, plan: &StepPlan, cancel: Option<Cancellation>) -> Result<State, RuntimeError> {
        let keep_for_rebuild = !self.arg_external_indices.is_empty();
        let BuiltParts { executable, uses, users } = self.build_state(keep_for_rebuild, gpu, layout, plan, cancel)?;
        Ok(State::Built {
            executable,
            uses,
            users,
            dirty: Vec::new(),
            rebuild: keep_for_rebuild.then(|| Box::new(self)),
        })
    }

    fn build_state(
        &mut self,
        keep_for_rebuild: bool,
        gpu: &Gpu,
        layout: &Layout,
        plan: &StepPlan,
        cancel: Option<Cancellation>,
    ) -> Result<BuiltParts, RuntimeError> {
        gpu.context().bind_to_thread()?;
        let (peer_kernels, tables) = match &self.sends {
            Some(sends) => (Some(sends.kernels.clone()), sends.tables.iter().map(|table| table.address).collect()),
            None => (None, Vec::new()),
        };
        let (major, _) = gpu.context().compute_capability()?;
        let pdl_capable = major >= 9;
        let first = match self.first.take() {
            Some(exec) => exec,
            None => Executable::new(gpu.context())?,
        };
        let mut captured = if keep_for_rebuild {
            self.captured.clone()
        } else {
            std::mem::take(&mut self.captured)
        };
        let mut captured_externals: Vec<Arc<Captured>> = if keep_for_rebuild {
            self.captured_externals
                .iter()
                .map(|c| Arc::clone(c.as_ref().expect("every captured external was captured before build")))
                .collect()
        } else {
            std::mem::take(&mut self.captured_externals)
                .into_iter()
                .map(|c| c.expect("every captured external was captured before build"))
                .collect()
        };
        let mut builder = Builder {
            gpu,
            layout,
            works: &self.works,
            captured: &mut captured,
            captured_externals: &mut captured_externals,
            conditions: vec![0; layout.slots.len()],
            condition_kernels: self.conditions.clone(),
            peer_kernels,
            tables,
            at: Cursor::default(),
            writing_out: false,
            clone_children: keep_for_rebuild,
            pdl_capable,
            pdl_producers: HashSet::new(),
            placement_token: self.placement_token,
            suppress_cond_test: None,
            staging_bytes: 0,
            stop: cancel.as_ref().map_or(0, Cancellation::address),
            control: &self.control,
            groups: self.groups.clone().into_iter(),
            first: Some(first),
            executables: Vec::new(),
            current: 0,
            uses: Vec::new(),
            users: vec![Vec::new(); layout.slots.len()],
            external_patch_idx: HashMap::new(),
        };
        let pieces = builder.pieces(&self.frame, plan)?;
        let bridge = (builder.staging_bytes > 0).then(|| Bridge::new(gpu, builder.staging_bytes)).transpose()?;
        let Builder {
            mut executables,
            uses,
            users,
            ..
        } = builder;
        captured.extend(captured_externals);
        for executable in &mut executables {
            // SAFETY: the graph is complete, and no other thread has it.
            unsafe { sys::cuGraphInstantiateWithFlags(&mut executable.launchable, executable.graph, 0) }.result()?;
        }
        let captured_callbacks = if keep_for_rebuild {
            self.captured_callbacks.clone()
        } else {
            std::mem::take(&mut self.captured_callbacks)
        };
        let windows = Arc::clone(&self.windows);
        Ok(BuiltParts {
            executable: Arc::new(Run {
                executables,
                pieces,
                captured,
                captured_callbacks,
                bridge,
                cancel,
                _windows: windows,
            }),
            uses,
            users,
        })
    }
}

struct BuiltParts {
    executable: Arc<Run>,
    uses: Vec<(usize, sys::CUgraphNode, Patch)>,
    users: Vec<Vec<usize>>,
}

fn bind_all(
    layout: &Layout,
    frame: &Frame,
    given: bool,
    works: &mut Vec<Option<Work>>,
    cursor: &mut usize,
) -> Result<(), RuntimeError> {
    for node in &frame.nodes {
        let uses_args = layout.uses_arguments(node);
        let check_now = if given { uses_args } else { !uses_args };
        match &node.action {
            Action::Launch {
                kernel,
                certified,
                args,
                rets,
                scratch,
            } => {
                if !given {
                    let bound = (!uses_args).then(|| layout.bind(kernel, certified, args, rets, scratch));
                    works.push(bound.transpose()?);
                } else {
                    let slot = *cursor;
                    *cursor += 1;
                    if uses_args {
                        works[slot] = Some(layout.bind(kernel, certified, args, rets, scratch)?);
                    } else {
                        debug_assert!(works[slot].is_some(), "non-argument launch must be bound in prepare");
                    }
                }
            }
            Action::Copy { from, to } if check_now => {
                if !is_identity_copy(layout, *from, *to) {
                    layout.check_apart(&node.accesses)?;
                }
            }
            Action::Collective { .. } | Action::Send { .. } | Action::External { .. } if check_now => {
                layout.check_apart(&node.accesses)?
            }
            Action::Test { flag, .. } if check_now => {
                layout.flag(*flag)?;
            }
            Action::DynCount { limit, early_exit, .. } if check_now => {
                layout.flag(*limit)?;
                if let Some(early) = early_exit {
                    layout.flag(*early)?;
                }
            }
            Action::Loop { body, .. } => bind_all(layout, body, given, works, cursor)?,
            Action::Conditional { bodies, .. } => {
                for body in bodies {
                    bind_all(layout, body, given, works, cursor)?;
                }
            }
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
            Action::Conditional { bodies, .. } => {
                for body in bodies {
                    collective_slots(slots, body, found);
                }
            }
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
            Action::Conditional { bodies, .. } => {
                for body in bodies {
                    collectives(layout, body, found);
                }
            }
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
        Action::Send { among, .. } => {
            among.as_ref().is_none_or(|among| Arc::ptr_eq(among.network(), gpu.network()))
        }
        Action::Loop { body, .. } => of_device(body, gpu),
        Action::Conditional { bodies, .. } => bodies.iter().all(|body| of_device(body, gpu)),
        Action::Barrier
        | Action::Fill { .. }
        | Action::Copy { .. }
        | Action::Count { .. }
        | Action::DynCount { .. }
        | Action::Test { .. }
        | Action::Transfer { .. }
        | Action::External { .. } => true,
    })
}

/// The kernels of `conditions.ptx`.
#[derive(Clone)]
struct ConditionKernels {
    count: Arc<EntryPoint>,
    dyn_count: Arc<EntryPoint>,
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
            dyn_count: function("rime_dyn_count")?,
            test: function("rime_test")?,
        })
    }
}

struct Builder<'a> {
    gpu: &'a Gpu,
    layout: &'a Layout,
    works: &'a [Option<Work>],
    captured: &'a mut [Arc<Captured>],
    captured_externals: &'a mut [Arc<Captured>],
    /// CUDA's handle for each slot that is a loop's condition.
    conditions: Vec<sys::CUgraphConditionalHandle>,
    condition_kernels: Option<ConditionKernels>,
    peer_kernels: Option<PeerKernels>,
    /// The address of the table of each ragged all-to-all, in the order the builder comes to them.
    tables: Vec<u64>,
    /// The next of `works`, `captured` and `tables`, which a loop written out comes to again each turn.
    at: Cursor,
    /// Whether it is writing out a loop, whose collectives' graphs it copies for each turn.
    writing_out: bool,
    /// Whether child graphs must be cloned (rather than moved) so `Prepared` can rebuild cleanly
    /// if a relocated captured external changes topology.
    clone_children: bool,
    /// Whether the target device supports Hopper/Blackwell PDL programmatic graph edges (`sm >= 90`).
    pdl_capable: bool,
    /// Kernel nodes added so far that signal `griddepcontrol.launch_dependents` (persisted across
    /// flattened counted-loop turns so PDL spans turn boundaries).
    pdl_producers: HashSet<usize>,
    /// The token of [`Step::serial_placement`], in place of whose waits the graph has physical ones.
    placement_token: Option<usize>,
    /// Condition slot of the enclosing `CU_GRAPH_COND_TYPE_IF` (`Until::OnceIf`) body whose
    /// trailing re-test `Action::Test` is redundant and pruned during graph construction.
    suppress_cond_test: Option<usize>,
    /// The largest payload or condition crossing a host boundary.
    staging_bytes: usize,
    stop: u64,
    control: &'a [Control],
    groups: std::vec::IntoIter<Vec<(usize, Participants)>>,
    /// The graph made first, until a piece takes it; the graphs of the run, and the one it is adding to.
    first: Option<Executable>,
    executables: Vec<Executable>,
    current: usize,
    /// The nodes of operations that use arguments, those in loops among them, each of its graph's number.
    uses: Vec<(usize, sys::CUgraphNode, Patch)>,
    users: Vec<Vec<usize>>,
    /// Deduplicates unrolled counted-loop turns sharing one logical argument-bound captured external.
    external_patch_idx: HashMap<usize, usize>,
}

impl Builder<'_> {
    /// Register each node against the argument whose relocation changes it, including through nested views.
    fn remember(&mut self, node: &Node, added: sys::CUgraphNode, patch: Patch) {
        let nth = self.uses.len();
        let mut record = |slot| {
            let Some(root) = Slot::argument_root(&self.layout.slots, slot) else { return };
            let users = &mut self.users[root];
            if users.last() != Some(&nth) {
                users.push(nth);
            }
        };
        match &patch {
            // A grouped send has several independent kernels. Relocating
            // one operand changes only that piece's kernel parameters.
            Patch::Send { slots, .. } => slots.iter().copied().for_each(record),
            _ => node.accesses.iter().for_each(|access| record(access.tensor)),
        }
        self.uses.push((self.current, added, patch));
    }

    /// The run of `frame`: graphs of its operations, and between them the loops the host turns, each of which is a run
    /// of its own (`controls`). What comes after such a loop waits for it, as the run goes on only once it is over.
    fn pieces(&mut self, frame: &Frame, plan: &StepPlan) -> Result<Vec<Piece>, RuntimeError> {
        let mut pieces = Vec::new();
        let (mut start, mut loops, mut branches) = (0, plan.loops.iter(), plan.branches.iter());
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
                Action::External { ref reads, ref writes, ref call, capture: false } => {
                    self.graph_before(&mut pieces, (frame, plan), start..nth)?;
                    Piece::External { reads: reads.clone(), writes: writes.clone(), call: Arc::clone(call) }
                }
                Action::External { capture: true, .. } => continue,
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
                        Until::OnceIf(flag) => {
                            self.staging_bytes = self.staging_bytes.max(size_of::<u32>());
                            Turned::OnceIf(flag)
                        }
                        Until::DynamicCount { limit, early_exit } => {
                            self.staging_bytes = self.staging_bytes.max(size_of::<u32>());
                            Turned::DynamicCount { limit, early_exit }
                        }
                    };
                    Piece::Loop { until, body: self.pieces(body, turn)? }
                }
                Action::Conditional { condition, selector, kind, ref bodies } => {
                    let (_, arm_plans) = branches.next().expect("every conditional has arm plans");
                    if self.control[condition] != Control::Host {
                        continue;
                    }
                    self.graph_before(&mut pieces, (frame, plan), start..nth)?;
                    self.staging_bytes = self.staging_bytes.max(size_of::<u32>());
                    let mut piece_bodies = Vec::with_capacity(bodies.len());
                    for (body, arm_plan) in bodies.iter().zip(arm_plans) {
                        piece_bodies.push(self.pieces(body, arm_plan)?);
                    }
                    Piece::Conditional { selector, kind, bodies: piece_bodies }
                }
                _ => continue,
            };
            pieces.push(piece);
            start = nth + 1;
        }
        self.graph_before(&mut pieces, (frame, plan), start..frame.nodes.len())?;
        Ok(pieces)
    }

    /// Adds to `pieces` a graph of the operations `range` of `frame`, where there are any.
    fn graph_before(
        &mut self,
        pieces: &mut Vec<Piece>,
        (frame, plan): (&Frame, &StepPlan),
        range: Range<usize>,
    ) -> Result<(), RuntimeError> {
        let mut groups = self.groups.next().unwrap_or_default().into_iter().peekable();
        let mut start = range.start;
        while start < range.end {
            let participants = groups.next().map(|(_, members)| members);
            let end = groups.peek().map_or(range.end, |(next, _)| *next);
            pieces.push(self.graph_of(frame, plan, start..end)?);
            self.executables[self.current].participants = participants;
            start = end;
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
        // An operation before a loop or conditional may set its condition, so the handles come first.
        for node in &frame.nodes[range.clone()] {
            match node.action {
                Action::Loop { condition, .. } | Action::Conditional { condition, .. }
                    if self.control[condition] == Control::Device =>
                {
                    self.conditions[condition] = self.condition(graph)?;
                }
                _ => {}
            }
        }
        let pruned = compute_pruned_nodes(
            frame,
            self.layout,
            range.clone(),
            self.control,
            self.suppress_cond_test,
        );
        let physical_waits = self.placement_token.map(|token| {
            compute_physical_waits(
                frame,
                plan,
                self.layout,
                range.clone(),
                token,
                self.control,
                self.suppress_cond_test,
            )
        });
        let frame_waits: &[Vec<usize>] = physical_waits.as_deref().unwrap_or(&plan.plan.waits);
        let mut consumers = vec![0usize; frame.nodes.len()];
        for (nth, waits) in frame_waits.iter().enumerate() {
            if !range.contains(&nth) {
                continue;
            }
            for &first in waits {
                if range.contains(&first) {
                    consumers[first] += 1;
                }
            }
        }
        let mut frontier: Vec<Vec<sys::CUgraphNode>> = Vec::with_capacity(frame.nodes.len());
        let mut waited = vec![false; frame.nodes.len()];
        let mut loops = plan.loops.iter();
        let mut branches = plan.branches.iter();
        for (nth, (node, waits)) in frame.nodes.iter().zip(frame_waits).enumerate() {
            // Of another graph of the run, before this one.
            if !range.contains(&nth) {
                match node.action {
                    Action::Loop { .. } => {
                        loops.next();
                    }
                    Action::Conditional { .. } => {
                        branches.next();
                    }
                    _ => {}
                }
                frontier.push(Vec::new());
                continue;
            }
            let mut deps: Vec<sys::CUgraphNode> = Vec::new();
            let mut has_in_range_wait = false;
            for &first in waits {
                if range.contains(&first) {
                    has_in_range_wait = true;
                    waited[first] = true;
                    deps.extend_from_slice(&frontier[first]);
                }
            }
            if !has_in_range_wait {
                deps.extend_from_slice(after);
            }
            dedup_nodes(&mut deps);
            let waits = deps;
            let given = self.layout.uses_arguments(node);
            // Collapse a multi-predecessor frontier behind one `CU_GRAPH_NODE_TYPE_EMPTY` join
            // node only when it feeds multiple consumers (`M >= 2 && N >= 2`, keeping `M + N`
            // edges instead of `M * N`); otherwise propagate real predecessor nodes directly.
            let passthrough = |this: &Self, deps: Vec<sys::CUgraphNode>| -> Result<Vec<sys::CUgraphNode>, DriverError> {
                if deps.len() >= 2 && consumers[nth] >= 2 {
                    Ok(vec![this.empty(graph, &deps)?])
                } else {
                    Ok(deps)
                }
            };
            if pruned[nth] {
                frontier.push(passthrough(self, waits)?);
                continue;
            }
            frontier.push(match node.action {
                Action::Collective { .. } => match self.collective(graph, &waits)? {
                    Some(added) => vec![added],
                    None => passthrough(self, waits)?,
                },
                Action::External { ref reads, ref writes, ref call, capture: true } => {
                    let ext_idx = self.at.external;
                    let added = self.captured_external(graph, &waits)?;
                    if given {
                        if let Some(&existing_use) = self.external_patch_idx.get(&ext_idx) {
                            if let Some(child_node) = added
                                && let Patch::CapturedExternal { extra_nodes, .. } = &mut self.uses[existing_use].2
                            {
                                extra_nodes.push((self.current, child_node));
                            }
                        } else {
                            let use_idx = self.uses.len();
                            let last_inputs = reads.iter().map(|s| s.map(|id| self.layout.addresses[id])).collect();
                            let last_outputs = writes.iter().map(|s| s.map(|id| self.layout.addresses[id])).collect();
                            let last_topology = self.captured_externals[ext_idx].topology.clone();
                            let last_calls_host = self.captured_externals[ext_idx].calls_host;
                            self.remember(
                                node,
                                added.unwrap_or(null_mut()),
                                Patch::CapturedExternal {
                                    ext_idx,
                                    reads: reads.clone(),
                                    writes: writes.clone(),
                                    call: Arc::clone(call),
                                    last_inputs,
                                    last_outputs,
                                    last_topology,
                                    last_calls_host,
                                    extra_nodes: Vec::new(),
                                },
                            );
                            self.external_patch_idx.insert(ext_idx, use_idx);
                        }
                    }
                    match added {
                        Some(child_node) => vec![child_node],
                        None => passthrough(self, waits)?,
                    }
                }
                // The host's, between the graphs of a run (`pieces`), or a pure dependency fence.
                Action::Transfer { .. } | Action::External { capture: false, .. } | Action::Barrier => {
                    passthrough(self, waits)?
                }
                Action::Launch { ref kernel, ref certified, ref args, ref rets, ref scratch } => {
                    let work = self.works[self.at.work].clone().expect("every launch was bound");
                    self.at.work += 1;
                    let is_pdl_producer = work.pdl_producer;
                    let added = self.launch_pdl(graph, &waits, work.clone())?;
                    if is_pdl_producer {
                        self.pdl_producers.insert(added as usize);
                    }
                    if given {
                        let patch = Self::launch_patch(
                            self.layout,
                            work,
                            kernel.clone(),
                            certified,
                            args,
                            rets,
                            scratch,
                        );
                        self.remember(node, added, patch);
                    }
                    vec![added]
                }
                Action::Fill { .. } | Action::Copy { .. } => {
                    let mut params = self.layout.memory_node(self.gpu.context(), &node.action).expect("memory node");
                    // SAFETY: as in `launch`; the slots are as long as the node says, those of a copy being of one shape.
                    let added = unsafe { add_node(graph, &waits, &mut params) }?;
                    if given {
                        self.remember(node, added, Patch::Memory(Box::new(node.action.clone())));
                    }
                    vec![added]
                }
                Action::Count { condition, .. }
                | Action::DynCount { condition, .. }
                | Action::Test { condition, .. }
                    if self.control[condition] != Control::Device
                        || self.suppress_cond_test == Some(condition) =>
                {
                    passthrough(self, waits)?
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
                    vec![self.launch(graph, &waits, one_thread(function, params))?]
                }
                Action::DynCount {
                    condition,
                    counter,
                    limit,
                    early_exit,
                } => {
                    let handle = self.conditions[condition];
                    let function = self.condition_kernels().dyn_count.clone();
                    let early_addr = early_exit.map_or(0, |slot| self.layout.addresses[slot]);
                    let work = dyn_count_work(
                        &function,
                        handle,
                        self.layout.addresses[counter],
                        self.layout.addresses[limit],
                        early_addr,
                        self.stop,
                    );
                    let added = self.launch(graph, &waits, work)?;
                    if given {
                        self.remember(
                            node,
                            added,
                            Patch::DynCount { function, handle, counter, limit, early_exit },
                        );
                    }
                    vec![added]
                }
                Action::Test { condition, flag } => {
                    let handle = self.conditions[condition];
                    let function = self.condition_kernels().test.clone();
                    let work = test_flag(&function, handle, self.layout.addresses[flag], self.stop);
                    let added = self.launch(graph, &waits, work)?;
                    if given {
                        self.remember(node, added, Patch::Test { function, handle, flag });
                    }
                    vec![added]
                }
                Action::Send { ref pieces, ref among, .. } => {
                    let kernels = self.peer_kernels.clone().expect("a step with peer writes has its kernels");
                    let ranks = among.as_ref().map_or(1, |group| group.ranks().len() as u32);
                    let own = among.as_ref().map_or(0, |group| group.own() as u32);
                    let (table0, skip) = match among {
                        Some(_) => {
                            let t = self.tables[self.at.table];
                            let skip_off = crate::runtime_abi::peer_table_skip_offset(u64::from(ranks))
                                .expect("peer table skip offset fits u64");
                            (t, t + skip_off)
                        }
                        None => (0, 0),
                    };
                    let stop = self.stop;
                    let barrier = || {
                        let params = vec![Param::U64(table0), Param::U32(ranks), Param::U32(own), Param::U64(stop)];
                        one_thread(kernels.barrier.clone(), params)
                    };
                    let first;
                    let waits = if among.is_some() {
                        first = [self.launch(graph, &waits, barrier())?];
                        &first[..]
                    } else { &waits[..] };
                    let mut sent = Vec::with_capacity(pieces.len());
                    for piece in pieces {
                        let table = among.as_ref().map(|_| {
                            let t = self.tables[self.at.table];
                            self.at.table += 1;
                            t
                        });
                        let Some((work, slots)) = kernels.send(self.layout, piece, table, skip, [own, ranks]) else {
                            continue;
                        };
                        let moves = given && slots.iter().any(|&slot| Slot::argument_root(&self.layout.slots, slot).is_some());
                        let patch = moves.then(|| Patch::Send { work: work.clone(), slots });
                        let added = self.launch(graph, waits, work)?;
                        if let Some(patch) = patch { self.remember(node, added, patch); }
                        sent.push(added);
                    }
                    // The exit rendezvous makes every sender's word
                    // visible. Reduction is local, so the next entry
                    // rendezvous can reuse the same inbox safely.
                    let done = if among.is_some() {
                        let after_send = if sent.is_empty() { waits } else { &sent[..] };
                        self.launch(graph, after_send, barrier())?
                    } else {
                        sent[0]
                    };
                    let added = if let [piece] = pieces.as_slice()
                        && let Route::Maximum { result, signed } = piece.route
                    {
                        let params = vec![
                            Param::U64(self.layout.addresses[result]),
                            Param::U64(self.layout.addresses[piece.received]),
                            Param::U32(ranks),
                            Param::U32(if signed { 1 << 31 } else { 0 }),
                            Param::U64(stop),
                        ];
                        let work = one_thread(kernels.maximum.clone(), params);
                        let added = self.launch(graph, &[done], work.clone())?;
                        if Slot::argument_root(&self.layout.slots, result).is_some() {
                            self.remember(node, added, Patch::Send { work, slots: vec![result] });
                        }
                        added
                    } else {
                        done
                    };
                    vec![added]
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
                            let next_turn_roots = plan.plan.waits.iter().filter(|w| w.is_empty()).count();
                            for turn_idx in 0..turns {
                                self.at = first;
                                let ends = self.add(graph, body, plan, &last, 0..body.nodes.len())?;
                                last = if turn_idx + 1 < turns && ends.len() >= 2 && next_turn_roots >= 2 {
                                    vec![self.empty(graph, &ends)?]
                                } else {
                                    ends
                                };
                            }
                            self.writing_out = outer;
                            passthrough(self, last)?
                        }
                        Until::OnceIf(_) => {
                            let (added, mut graphs) = self.conditional_node(
                                graph,
                                &waits,
                                self.conditions[condition],
                                sys::CUgraphConditionalNodeType_enum_CU_GRAPH_COND_TYPE_IF,
                                1,
                            )?;
                            let prev_suppress = self.suppress_cond_test.replace(condition);
                            let res = self.add(graphs.remove(0), body, plan, &[], 0..body.nodes.len());
                            self.suppress_cond_test = prev_suppress;
                            res?;
                            vec![added]
                        }
                        _ => {
                            let (added, mut graphs) = self.conditional_node(
                                graph,
                                &waits,
                                self.conditions[condition],
                                sys::CUgraphConditionalNodeType_enum_CU_GRAPH_COND_TYPE_WHILE,
                                1,
                            )?;
                            self.add(graphs.remove(0), body, plan, &[], 0..body.nodes.len())?;
                            vec![added]
                        }
                    }
                }
                Action::Conditional { condition, kind, ref bodies, .. } => {
                    let (_, arm_plans) = branches.next().expect("every conditional has arm plans");
                    let cond_type = match kind {
                        ConditionalKind::IfElse => sys::CUgraphConditionalNodeType_enum_CU_GRAPH_COND_TYPE_IF,
                        // `CU_GRAPH_COND_TYPE_SWITCH = 2` (CUDA 12.8+).
                        ConditionalKind::Switch => 2 as sys::CUgraphConditionalNodeType,
                    };
                    let is_switch = matches!(kind, ConditionalKind::Switch);
                    let size = crate::runtime_abi::validate_conditional_arm_count(is_switch, bodies.len())
                        .expect("conditional arm count validated at Step construction");
                    let (added, graphs) = self.conditional_node(
                        graph,
                        &waits,
                        self.conditions[condition],
                        cond_type,
                        size,
                    )?;
                    for ((arm_graph, body), arm_plan) in graphs.into_iter().zip(bodies).zip(arm_plans) {
                        self.add(arm_graph, body, arm_plan, &[], 0..body.nodes.len())?;
                    }
                    vec![added]
                }
            });
        }
        let mut ends = Vec::new();
        for (nth, (deps, waited)) in frontier.into_iter().zip(waited).enumerate() {
            if range.contains(&nth) && !waited {
                ends.extend(deps);
            }
        }
        dedup_nodes(&mut ends);
        Ok(ends)
    }

    /// A node of `graph` that does nothing, after `waits`.
    fn empty(&self, graph: sys::CUgraph, waits: &[sys::CUgraphNode]) -> Result<sys::CUgraphNode, DriverError> {
        let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_EMPTY);
        // SAFETY: as in `launch`.
        unsafe { add_node(graph, waits, &mut node) }
    }
}

/// Removes duplicate `CUgraphNode` handles while preserving deterministic insertion order.
fn dedup_nodes(nodes: &mut Vec<sys::CUgraphNode>) {
    if nodes.len() <= 1 {
        return;
    }
    if nodes.len() <= 16 {
        let mut out = 0;
        for i in 0..nodes.len() {
            let node = nodes[i];
            if !nodes[..out].contains(&node) {
                nodes[out] = node;
                out += 1;
            }
        }
        nodes.truncate(out);
    } else {
        let mut seen = HashSet::with_capacity(nodes.len());
        nodes.retain(|&node| seen.insert(node as usize));
    }
}

impl Builder<'_> {

    fn condition_kernels(&self) -> &ConditionKernels {
        (self.condition_kernels.as_ref()).expect("a step with loops has them")
    }

    /// Makes the next captured collective a node of `graph`, returning `None` when NCCL captured
    /// no operations so the caller can forward its dependencies without an empty node.
    fn collective(
        &mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
    ) -> Result<Option<sys::CUgraphNode>, DriverError> {
        let idx = self.at.collective;
        self.at.collective += 1;
        add_child_graph(self.writing_out || self.clone_children, graph, waits, &mut self.captured[idx])
    }

    /// Makes the next non-empty stream-captured external GPU call a child graph node of `graph`,
    /// returning `None` when the callback captured zero CUDA operations.
    fn captured_external(
        &mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
    ) -> Result<Option<sys::CUgraphNode>, DriverError> {
        let idx = self.at.external;
        self.at.external += 1;
        add_child_graph(
            self.writing_out || self.clone_children,
            graph,
            waits,
            &mut self.captured_externals[idx],
        )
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
        unsafe { work.add_to_with_edges(graph, waits, None) }
    }

    fn launch_pdl(
        &mut self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        work: Work,
    ) -> Result<sys::CUgraphNode, DriverError> {
        self.executables[self.current].functions.push(work.function.clone());
        let use_pdl = self.pdl_capable
            && work.pdl_consumer
            && waits.iter().any(|&w| self.pdl_producers.contains(&(w as usize)));
        let edges: Option<Vec<sys::CUgraphEdgeData>> = use_pdl.then(|| {
            waits
                .iter()
                .map(|&w| {
                    if crate::runtime_abi::should_emit_pdl_edge(
                        self.pdl_capable,
                        work.pdl_consumer,
                        self.pdl_producers.contains(&(w as usize)),
                    ) {
                        programmatic_edge()
                    } else {
                        default_edge()
                    }
                })
                .collect()
        });
        // SAFETY: `graph` is being built, `waits` are nodes of it, its context is current, and
        // `edges` (when `Some`) has length `waits.len()`.
        unsafe { work.add_to_with_edges(graph, waits, edges.as_deref()) }
    }

    /// Builds a cached in-place launch patch recording only argument-rooted parameter slots so
    /// relocations skip static weights/workspace validation and TMA re-encoding.
    fn launch_patch(
        layout: &Layout,
        work: Work,
        kernel: Kernel,
        certified: &CertifiedLaunch,
        args: &[Operand],
        rets: &[Operand],
        scratch: &[ScratchView],
    ) -> Patch {
        let abi = kernel.abi();
        let mut arg_bound = vec![false; args.len()];
        let mut ret_bound = vec![false; rets.len()];
        let mut updates = Vec::new();
        let make_operand = |param_index: Option<usize>,
                            op: &Operand,
                            abi_start: u8,
                            tma: Option<TmaTiledSpec>,
                            bound: Option<&mut bool>|
         -> Option<ParamUpdate> {
            Slot::argument_root(&layout.slots, op.slot)?;
            if let Some(flag) = bound {
                *flag = true;
            }
            Some(ParamUpdate {
                param_index,
                slot: op.slot,
                offset: 0,
                dtype: op.contract.dtype,
                abi_start: u32::from(abi_start),
                tma,
                last_addr: layout.addresses[op.slot],
            })
        };
        for (param_idx, binding) in certified.bindings().iter().enumerate() {
            let entry = match *binding {
                KernelParamBinding::DeviceArg(i) => {
                    let idx = usize::from(i);
                    make_operand(Some(param_idx), &args[idx], abi.starts.args[idx], None, Some(&mut arg_bound[idx]))
                }
                KernelParamBinding::DeviceRet(i) => {
                    let idx = usize::from(i);
                    make_operand(Some(param_idx), &rets[idx], abi.starts.rets[idx], None, Some(&mut ret_bound[idx]))
                }
                KernelParamBinding::TmaInput { arg_index, spec } => {
                    let idx = usize::from(arg_index);
                    make_operand(Some(param_idx), &args[idx], abi.starts.args[idx], Some(spec), Some(&mut arg_bound[idx]))
                }
                KernelParamBinding::TmaOutput { ret_index, spec } => {
                    let idx = usize::from(ret_index);
                    make_operand(Some(param_idx), &rets[idx], abi.starts.rets[idx], Some(spec), Some(&mut ret_bound[idx]))
                }
                KernelParamBinding::Scratch(i) => {
                    let idx = usize::from(i);
                    let view = &scratch[idx];
                    Slot::argument_root(&layout.slots, view.slot).map(|_| ParamUpdate {
                        param_index: Some(param_idx),
                        slot: view.slot,
                        offset: view.first,
                        dtype: BufferDType::U8,
                        abi_start: abi.scratch_specs[idx].min_align,
                        tma: None,
                        last_addr: layout.addresses[view.slot] + view.first,
                    })
                }
                KernelParamBinding::ScalarU32(_)
                | KernelParamBinding::ScalarU64(_)
                | KernelParamBinding::ScalarF32Bits(_)
                | KernelParamBinding::ScalarF64Bits(_) => None,
            };
            if let Some(update) = entry {
                updates.push(update);
            }
        }
        for (idx, (op, &bound)) in args.iter().zip(&arg_bound).enumerate() {
            if !bound
                && let Some(update) = make_operand(None, op, abi.starts.args[idx], None, None)
            {
                updates.push(update);
            }
        }
        for (idx, (op, &bound)) in rets.iter().zip(&ret_bound).enumerate() {
            if !bound
                && let Some(update) = make_operand(None, op, abi.starts.rets[idx], None, None)
            {
                updates.push(update);
            }
        }
        Patch::Launch { work, kernel, updates }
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

    /// A device-side conditional node (`WHILE` size 1, `IF` size 1|2, or `SWITCH` size `N`),
    /// returning the node handle and its `size` empty child graphs.
    fn conditional_node(
        &self,
        graph: sys::CUgraph,
        waits: &[sys::CUgraphNode],
        condition: sys::CUgraphConditionalHandle,
        cond_type: sys::CUgraphConditionalNodeType,
        size: u32,
    ) -> Result<(sys::CUgraphNode, Vec<sys::CUgraph>), DriverError> {
        let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_CONDITIONAL);
        node.__bindgen_anon_1.conditional = sys::CUDA_CONDITIONAL_NODE_PARAMS {
            handle: condition,
            type_: cond_type,
            size,
            phGraph_out: null_mut(),
            ctx: self.gpu.context().cu_ctx(),
        };
        // SAFETY: as in `launch`; `condition` was made for this graph.
        let added = unsafe { add_node(graph, waits, &mut node) }?;
        // SAFETY: the driver sets `phGraph_out` to an array of `size` graphs owned by the node.
        let graphs = unsafe {
            std::slice::from_raw_parts(node.__bindgen_anon_1.conditional.phGraph_out, size as usize)
        }
        .to_vec();
        Ok((added, graphs))
    }
}

/// Replay-invariant identity copy check shared between `bind_all` (exempting exact self-copies
/// while still rejecting partial overlaps) and `compute_pruned_nodes` (pruning to zero nodes).
fn is_identity_copy(layout: &Layout, from: usize, to: usize) -> bool {
    let slots = &layout.slots;
    if from == to {
        return true;
    }
    let span = |slot: usize| -> (Option<usize>, u64) {
        if let Some(arg_root) = Slot::argument_root(slots, slot) {
            let base_off = slots[slot].within.map_or(0, |(_, o)| o);
            (Some(arg_root), base_off)
        } else {
            (None, layout.addresses[slot])
        }
    };
    span(from) == span(to) && slots[from].bytes == slots[to].bytes
}

/// Whether `action` is a skipped control-condition op whose node is elided during `Builder::add`.
fn is_skipped_condition_op(
    action: &Action,
    control: &[Control],
    suppress_cond_test: Option<usize>,
) -> bool {
    matches!(
        action,
        Action::Count { condition, .. }
            | Action::DynCount { condition, .. }
            | Action::Test { condition, .. }
            if control[*condition] != Control::Device || suppress_cond_test == Some(*condition)
    )
}

/// The last writer of each byte of one address space, and the ops that read it since, as disjoint spans
/// ([`compute_physical_waits`]): an access finds what it must wait for in the spans it touches alone.
#[derive(Default)]
struct Hazards {
    /// Each span by its first byte: its end, the op that last wrote it, and the ops that have read it since.
    spans: std::collections::BTreeMap<u64, (u64, Option<usize>, Vec<usize>)>,
}

impl Hazards {
    /// Has a span start at `at`, splitting the one across it.
    fn split(&mut self, at: u64) {
        let Some((&start, &(end, writer, ref readers))) = self.spans.range(..at).next_back() else {
            return;
        };
        if end <= at {
            return;
        }
        let readers = readers.clone();
        self.spans.insert(start, (at, writer, readers.clone()));
        self.spans.insert(at, (end, writer, readers));
    }

    /// `op` reads `[start, end)`: it waits for the last writer of each byte, and the next writer of any byte waits for it.
    /// An empty span touches no byte.
    fn read(&mut self, (start, end): (u64, u64), op: usize, waits: &mut Vec<usize>) {
        if start == end {
            return;
        }
        self.split(start);
        self.split(end);
        let mut at = start;
        let mut unwritten = Vec::new();
        for (&first, (last, writer, readers)) in self.spans.range_mut(start..end) {
            if first > at {
                unwritten.push((at, first));
            }
            waits.extend(*writer);
            readers.push(op);
            at = *last;
        }
        if at < end {
            unwritten.push((at, end));
        }
        for (first, last) in unwritten {
            self.spans.insert(first, (last, None, vec![op]));
        }
    }

    /// `op` writes `[start, end)`: it waits for the last writer and every reader since of each byte, and becomes
    /// their last writer. An empty span touches no byte, and so replaces no writer.
    fn write(&mut self, (start, end): (u64, u64), op: usize, waits: &mut Vec<usize>) {
        if start == end {
            return;
        }
        self.split(start);
        self.split(end);
        let covered: Vec<u64> = self.spans.range(start..end).map(|(&first, _)| first).collect();
        for first in covered {
            let (_, writer, readers) = self.spans.remove(&first).expect("a span just listed");
            waits.extend(writer);
            waits.extend(readers);
        }
        self.spans.insert(start, (end, Some(op), Vec::new()));
    }
}

/// The [`Hazards`] of the memory a frame's operations touch: placed device addresses, each argument's bytes from its
/// start, and the zero-byte tokens that order by name.
#[derive(Default)]
struct Touched {
    placed: Hazards,
    arguments: HashMap<usize, Hazards>,
    tokens: HashMap<usize, (Option<usize>, Vec<usize>)>,
}

impl Touched {
    /// `op` reads and/or writes the `len` bytes of `slot` from its byte `first`, `slot` where `addresses` has it: it
    /// waits for what it must and is waited for.
    fn touch(
        &mut self,
        (slots, addresses): (&[Slot], &[u64]),
        slot: usize,
        (first, len): (u64, u64),
        (reads, writes): (bool, bool),
        op: usize,
        waits: &mut Vec<usize>,
    ) {
        if slots[slot].bytes == 0 {
            let (writer, readers) = self.tokens.entry(slot).or_default();
            waits.extend(*writer);
            if writes {
                waits.append(readers);
                *writer = Some(op);
            } else {
                readers.push(op);
            }
            return;
        }
        let (hazards, start) = match Slot::argument_root(slots, slot) {
            Some(root) => (self.arguments.entry(root).or_default(), slots[slot].within.map_or(0, |(_, at)| at) + first),
            None => (&mut self.placed, addresses[slot] + first),
        };
        let span = (start, start + len);
        if reads {
            hazards.read(span, op, waits);
        }
        if writes {
            hazards.write(span, op, waits);
        }
    }
}

/// The waits of `frame.nodes[range]` under [`Step::serial_placement`]: each RAW/WAR/WAW hazard on the bytes an
/// operation names (a view's, a partial fill's, each scratch view's, a loop's or conditional's child envelope) where
/// the plan placed them, in place of the placement token's total order; real tokens order as the plan does, and host
/// transfers and external calls keep the plan's waits and their own order.
fn compute_physical_waits(
    frame: &Frame,
    plan: &StepPlan,
    layout: &Layout,
    range: Range<usize>,
    placement_token: usize,
    control: &[Control],
    suppress_cond_test: Option<usize>,
) -> Vec<Vec<usize>> {
    let at = (&layout.slots[..], &layout.addresses[..]);
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); frame.nodes.len()];
    let mut touched = Touched::default();
    let mut last_external: Option<usize> = None;
    for nth in range.clone() {
        let node = &frame.nodes[nth];
        if is_skipped_condition_op(&node.action, control, suppress_cond_test) {
            continue;
        }
        let mut waits: Vec<usize> = Vec::new();
        if matches!(node.action, Action::External { .. } | Action::Transfer { .. }) {
            // Host transfers and external calls keep the plan's order (callback-owned scratch, stream semantics).
            waits.extend(plan.plan.waits[nth].iter().copied().filter(|w| range.contains(w)));
            waits.extend(last_external);
            last_external = Some(nth);
        }
        let part = match &node.action {
            Action::Fill { slot, span: Some(span), .. } => Some((*slot, *span)),
            _ => None,
        };
        let scratch: &[ScratchView] = match &node.action {
            Action::Launch { scratch, .. } => scratch,
            _ => &[],
        };
        for access in &node.accesses {
            let slot = access.tensor;
            if slot == placement_token {
                continue;
            }
            if scratch.iter().any(|view| view.slot == slot) {
                // A scratch view is read where it is not written: what it reads, no plan says.
                for view in scratch.iter().filter(|view| view.slot == slot) {
                    touched.touch(at, slot, (view.first, view.span), (true, view.writes), nth, &mut waits);
                }
                continue;
            }
            let within = match part {
                Some((filled, span)) if filled == slot => span,
                _ => (0, layout.slots[slot].bytes),
            };
            touched.touch(at, slot, within, (access.reads(), access.writes()), nth, &mut waits);
        }
        // A loop's or conditional's child frame's envelope, in either arena: only the plan has it.
        for access in plan.program.ops[nth].iter().filter(|access| access.tensor >= plan.slots.len()) {
            let t = access.tensor;
            for (memory, base, offsets) in [
                (&plan.program.tensors[t], plan.local_base, &plan.plan.offsets),
                (&plan.collective.tensors[t], plan.collective_base, &plan.collective_plan.offsets),
            ] {
                if let Memory::Workspace { bytes, .. } = *memory
                    && bytes > 0
                {
                    let span = (base + offsets[t], base + offsets[t] + bytes);
                    if access.writes() {
                        touched.placed.write(span, nth, &mut waits);
                    } else {
                        touched.placed.read(span, nth, &mut waits);
                    }
                }
            }
        }
        waits.sort_unstable();
        waits.dedup();
        waits.retain(|&w| w != nth);
        out[nth] = waits;
    }
    out
}

/// Whether `frame` (or any nested loop/conditional inside it) contains a live non-skipped
/// operation whose reads overlap `[t_start, t_start + t_len)`.
fn frame_reads_span(
    frame: &Frame,
    layout: &Layout,
    control: &[Control],
    suppress_cond_test: Option<usize>,
    t_start: u64,
    t_len: u64,
) -> bool {
    let slots = &layout.slots;
    let slot_overlaps = |slot: usize| -> bool {
        if Slot::argument_root(slots, slot).is_some() {
            return false;
        }
        rime_graph::overlap(layout.addresses[slot], slots[slot].bytes, t_start, t_len)
    };
    for node in &frame.nodes {
        if is_skipped_condition_op(&node.action, control, suppress_cond_test) {
            continue;
        }
        match &node.action {
            Action::Transfer { .. } | Action::External { .. } => return true,
            Action::Loop { condition, until, body } => {
                if control[*condition] == Control::Host {
                    let host_reads = match *until {
                        Until::Zero(flag) | Until::OnceIf(flag) => slot_overlaps(flag),
                        Until::DynamicCount { limit, early_exit } => {
                            slot_overlaps(limit) || early_exit.is_some_and(slot_overlaps)
                        }
                        Until::Turns(_) => false,
                    };
                    if host_reads {
                        return true;
                    }
                }
                let child_suppress = if matches!(until, Until::OnceIf(_))
                    && control[*condition] == Control::Device
                {
                    Some(*condition)
                } else {
                    None
                };
                if frame_reads_span(body, layout, control, child_suppress, t_start, t_len) {
                    return true;
                }
            }
            Action::Conditional { condition, selector, bodies, .. } => {
                if control[*condition] == Control::Host && slot_overlaps(*selector) {
                    return true;
                }
                if bodies
                    .iter()
                    .any(|b| frame_reads_span(b, layout, control, None, t_start, t_len))
                {
                    return true;
                }
            }
            _ => {
                if node
                    .accesses
                    .iter()
                    .any(|a| a.reads() && slot_overlaps(a.tensor))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Computes a replay-safe post-placement pruning mask for `frame.nodes[range]`, identifying
/// zero-byte fills/copies, replay-invariant identity copies, redundant consecutive identical fills
/// (tracked over physical byte intervals for non-argument buffers and root slots for arguments),
/// and dead overwritten/unread frame-local private workspace fills/copies (including dead loop
/// counter fills when a counted loop flattens into the parent graph).
fn compute_pruned_nodes(
    frame: &Frame,
    layout: &Layout,
    range: Range<usize>,
    control: &[Control],
    suppress_cond_test: Option<usize>,
) -> Vec<bool> {
    let mut pruned = vec![false; frame.nodes.len()];
    let slots = &layout.slots;

    let slot_span = |slot: usize, span: Option<(u64, u64)>| -> (Option<usize>, u64, u64) {
        let (off, len) = span.unwrap_or((0, slots[slot].bytes));
        if let Some(arg_root) = Slot::argument_root(slots, slot) {
            let base_off = slots[slot].within.map_or(0, |(_, o)| o);
            (Some(arg_root), base_off + off, len)
        } else {
            (None, layout.addresses[slot] + off, len)
        }
    };
    let is_private_ws = |slot: usize| -> bool {
        let root = Slot::root(slots, slot);
        slots[root].tensor.is_none()
            && slots[root].argument.is_none()
            && slots[root].dynamic_slot == DynamicSlot::None
            && slots[root].frame == frame.id
    };

    // Active known fills: `(arg_root_opt, start, len, byte)`.
    let mut known_fills: Vec<(Option<usize>, u64, u64, u8)> = Vec::new();
    let invalidate_fills = |fills: &mut Vec<(Option<usize>, u64, u64, u8)>,
                            written_root: Option<usize>,
                            w_start: u64,
                            w_len: u64| {
        fills.retain(|&(f_root, f_start, f_len, _)| {
            f_root != written_root || !rime_graph::overlap(f_start, f_len, w_start, w_len)
        });
    };

    for nth in range.clone() {
        let node = &frame.nodes[nth];
        match &node.action {
            Action::Fill { slot, byte, span } => {
                let (key_root, start, len) = slot_span(*slot, *span);
                if len == 0 {
                    pruned[nth] = true;
                    continue;
                }
                let already_filled = known_fills.iter().any(|&(fr, fs, fl, fb)| {
                    fr == key_root && fb == *byte && fs <= start && start + len <= fs + fl
                });
                if already_filled {
                    pruned[nth] = true;
                    continue;
                }
                invalidate_fills(&mut known_fills, key_root, start, len);
                known_fills.push((key_root, start, len, *byte));
            }
            Action::Copy { from, to } => {
                let bytes = slots[*from].bytes;
                if bytes == 0 || is_identity_copy(layout, *from, *to) {
                    pruned[nth] = true;
                    continue;
                }
                let (fr, fs, _) = slot_span(*from, None);
                let (tr, ts, _) = slot_span(*to, None);
                let src_fill = known_fills.iter().find_map(|&(kr, ks, kl, kb)| {
                    (kr == fr && ks <= fs && fs + bytes <= ks + kl).then_some(kb)
                });
                if let Some(byte) = src_fill {
                    let dst_same = known_fills.iter().any(|&(kr, ks, kl, kb)| {
                        kr == tr && kb == byte && ks <= ts && ts + bytes <= ks + kl
                    });
                    if dst_same {
                        pruned[nth] = true;
                        continue;
                    }
                }
                invalidate_fills(&mut known_fills, tr, ts, bytes);
                if let Some(byte) = src_fill {
                    known_fills.push((tr, ts, bytes, byte));
                }
            }
            Action::Transfer { .. } | Action::External { .. } => {
                known_fills.clear();
            }
            Action::Loop { .. } | Action::Conditional { .. } => {
                // Nested control flow may reuse physical workspace addresses; drop physical fill
                // tracking and invalidate any written argument roots.
                known_fills.retain(|(r, _, _, _)| r.is_some());
                for access in &node.accesses {
                    if access.writes() {
                        let (wr, ws, wl) = slot_span(access.tensor, None);
                        invalidate_fills(&mut known_fills, wr, ws, wl);
                    }
                }
            }
            _ => {
                for access in &node.accesses {
                    if access.writes() {
                        let (wr, ws, wl) = slot_span(access.tensor, None);
                        invalidate_fills(&mut known_fills, wr, ws, wl);
                    }
                }
            }
        }
    }

    // Dead overwritten / unread private frame-local workspace fills and copies.
    let reaches_frame_end = range.end == frame.nodes.len();
    for nth in range.clone() {
        if pruned[nth] {
            continue;
        }
        let target_span = match &frame.nodes[nth].action {
            Action::Fill { slot, span, .. } if is_private_ws(*slot) => Some(slot_span(*slot, *span)),
            Action::Copy { to, .. } if is_private_ws(*to) => Some(slot_span(*to, None)),
            _ => None,
        };
        let Some((None, t_start, t_len)) = target_span else {
            continue;
        };
        if t_len == 0 {
            pruned[nth] = true;
            continue;
        }
        let mut dead = false;
        let mut observed = false;
        for later_idx in (nth + 1)..range.end {
            if pruned[later_idx] {
                continue;
            }
            let later = &frame.nodes[later_idx];
            if is_skipped_condition_op(&later.action, control, suppress_cond_test) {
                continue;
            }
            if matches!(later.action, Action::Transfer { .. } | Action::External { .. }) {
                observed = true;
                break;
            }
            match &later.action {
                Action::Loop { condition, until, body } => {
                    let host_reads = control[*condition] == Control::Host
                        && match *until {
                            Until::Zero(flag) | Until::OnceIf(flag) => {
                                let (rr, rs, rl) = slot_span(flag, None);
                                rr.is_none() && rime_graph::overlap(rs, rl, t_start, t_len)
                            }
                            Until::DynamicCount { limit, early_exit } => {
                                [Some(limit), early_exit].into_iter().flatten().any(|s| {
                                    let (rr, rs, rl) = slot_span(s, None);
                                    rr.is_none() && rime_graph::overlap(rs, rl, t_start, t_len)
                                })
                            }
                            Until::Turns(_) => false,
                        };
                    let child_suppress = if matches!(until, Until::OnceIf(_))
                        && control[*condition] == Control::Device
                    {
                        Some(*condition)
                    } else {
                        None
                    };
                    if host_reads
                        || frame_reads_span(body, layout, control, child_suppress, t_start, t_len)
                    {
                        observed = true;
                        break;
                    }
                    continue;
                }
                Action::Conditional { condition, selector, bodies, .. } => {
                    let host_reads = control[*condition] == Control::Host && {
                        let (rr, rs, rl) = slot_span(*selector, None);
                        rr.is_none() && rime_graph::overlap(rs, rl, t_start, t_len)
                    };
                    if host_reads
                        || bodies
                            .iter()
                            .any(|b| frame_reads_span(b, layout, control, None, t_start, t_len))
                    {
                        observed = true;
                        break;
                    }
                    continue;
                }
                _ => {}
            }
            let reads_overlap = later.accesses.iter().any(|a| {
                if !a.reads() {
                    return false;
                }
                let (rr, rs, rl) = slot_span(a.tensor, None);
                rr.is_none() && rime_graph::overlap(rs, rl, t_start, t_len)
            });
            if reads_overlap {
                observed = true;
                break;
            }
            let fully_overwritten = match &later.action {
                Action::Fill { slot, span, .. } => {
                    let (wr, ws, wl) = slot_span(*slot, *span);
                    wr.is_none() && ws <= t_start && t_start + t_len <= ws + wl
                }
                Action::Copy { to, .. } => {
                    let (wr, ws, wl) = slot_span(*to, None);
                    wr.is_none() && ws <= t_start && t_start + t_len <= ws + wl
                }
                Action::Launch { .. } => later.accesses.iter().any(|a| {
                    if !a.writes_all() {
                        return false;
                    }
                    let (wr, ws, wl) = slot_span(a.tensor, None);
                    wr.is_none() && ws <= t_start && t_start + t_len <= ws + wl
                }),
                _ => false,
            };
            if fully_overwritten {
                dead = true;
                break;
            }
        }
        if dead || (!observed && reaches_frame_end) {
            pruned[nth] = true;
        }
    }
    pruned
}

fn one_thread(function: Arc<EntryPoint>, params: Vec<Param>) -> Work {
    Work {
        function,
        grid: [1; 3],
        block: [1; 3],
        cluster: [1; 3],
        smem_bytes: 0,
        params,
        pdl_producer: false,
        pdl_consumer: false,
    }
}

/// The threads of a block of the ragged all-to-all's kernel, each moving sixteen bytes at a time where it can.
const RAGGED_THREADS: u32 = 256;

/// Where a [`Builder`] is in the launches, collectives, captured externals and ragged all-to-alls
/// of a step, in the order it comes to them.
#[derive(Clone, Copy, Default)]
struct Cursor {
    work: usize,
    collective: usize,
    external: usize,
    table: usize,
}

/// Embeds a non-empty stream-captured child `CUgraph` into `graph` (`MOVE` on CUDA 12.9+ when
/// uniquely owned and not cloning for unrolled loops or rebuildable graphs, `CLONE` otherwise).
fn add_child_graph(
    clone_only: bool,
    graph: sys::CUgraph,
    waits: &[sys::CUgraphNode],
    captured: &mut Arc<Captured>,
) -> Result<Option<sys::CUgraphNode>, DriverError> {
    if captured.empty {
        return Ok(None);
    }
    let mut node = zeroed_node(sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_GRAPH);
    // CUDA 12.9+ supports moving child graph ownership (`CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE = 1`);
    // on CUDA 12.8 drivers, unrolled loop writes, or rebuildable graphs, clone the child graph
    // (`ownership = 0`) so `Captured::drop` releases the original cleanly. Writing the shared
    // `{ CUgraph, u32 }` layout into `node.__bindgen_anon_1` compiles identically against CUDA
    // 12.8 headers (where `graph` is `CUgraph` followed by zeroed union bytes) and CUDA 12.9+/13.x
    // headers (`CUDA_CHILD_GRAPH_NODE_PARAMS`).
    #[repr(C)]
    struct ChildGraphNodeParams {
        graph: sys::CUgraph,
        ownership: u32,
        reserved: u32,
    }
    const { assert!(size_of::<ChildGraphNodeParams>() == 16) };
    const CHILD_GRAPH_OWNERSHIP_CLONE: u32 = 0;
    const CHILD_GRAPH_OWNERSHIP_MOVE: u32 = 1;
    let can_move = !clone_only
        && Arc::strong_count(captured) == 1
        && crate::driver_version()? >= crate::CHILD_GRAPH_MOVE_CUDA_VERSION;
    let ownership = if can_move { CHILD_GRAPH_OWNERSHIP_MOVE } else { CHILD_GRAPH_OWNERSHIP_CLONE };
    assert!(size_of::<ChildGraphNodeParams>() <= size_of_val(&node.__bindgen_anon_1));
    assert!(align_of::<ChildGraphNodeParams>() <= align_of_val(&node.__bindgen_anon_1));
    // SAFETY: `node` is zero-initialized, `ChildGraphNodeParams` has no padding bytes
    // (explicit zeroed `reserved` tail) and fits/aligns inside `node.__bindgen_anon_1`,
    // matching both CUDA 12.8 (`CUgraph` at offset 0 with zeroed tail) and CUDA 12.9+
    // (`CUDA_CHILD_GRAPH_NODE_PARAMS`).
    unsafe {
        (&raw mut node.__bindgen_anon_1)
            .cast::<ChildGraphNodeParams>()
            .write(ChildGraphNodeParams { graph: captured.graph, ownership, reserved: 0 });
    }
    // SAFETY: as in `launch`; the captured graph is no part of another.
    let added = unsafe { add_node(graph, waits, &mut node) }?;
    if can_move {
        // It is `graph`'s now, and destroyed with it.
        Arc::get_mut(captured).expect("uniquely owned capture").graph = null_mut();
    }
    Ok(Some(added))
}

/// Captures one pure-GPU external callback on `stream` at the bound `(inputs, outputs)` addresses.
fn capture_one_external(
    gpu: &Gpu,
    stream: &mut Option<Stream>,
    inputs: &[Option<u64>],
    outputs: &[Option<u64>],
    call: &ExternalCall,
) -> Result<Captured, RuntimeError> {
    let cap_stream = match stream {
        Some(s) => s,
        None => stream.insert(gpu.stream()?),
    };
    gpu.context().bind_to_thread()?;
    let device = gpu.context().cu_device();
    let pool = gpu.pool().cu_pool();
    // SAFETY: `cap_stream` is a private idle stream owned by this capture pass and `gpu.context()`
    // was bound above; `inputs`/`outputs` hold valid live device addresses for this graph.
    unsafe {
        Captured::capture_on_stream(gpu.context(), cap_stream.raw().cu_stream(), None, |raw| {
            let ctx = ExternalContext {
                device,
                stream: raw,
                pool,
                inputs,
                outputs,
                user_context: None,
            };
            (call)(&ctx)
        })
    }
}

/// Stream-captures `Action::External { capture: true, .. }` nodes in execution order: when
/// `given == false`, captures fixed-buffer externals and pushes `None` placeholders for
/// argument-bound ones; when `given == true`, fills every `None` slot once argument addresses are
/// bound into `layout`.
#[allow(clippy::too_many_arguments)]
fn capture_externals(
    gpu: &Gpu,
    layout: &Layout,
    frame: &Frame,
    given: bool,
    stream: &mut Option<Stream>,
    out: &mut Vec<Option<Arc<Captured>>>,
    callbacks: &mut Vec<ExternalCall>,
    arg_indices: &mut Vec<usize>,
    cursor: &mut usize,
) -> Result<(), RuntimeError> {
    for node in &frame.nodes {
        match &node.action {
            Action::External { reads, writes, call, capture: true } => {
                let uses_args = layout.uses_arguments(node);
                if !given {
                    let idx = out.len();
                    callbacks.push(Arc::clone(call));
                    if uses_args {
                        arg_indices.push(idx);
                        out.push(None);
                    } else {
                        let inputs: Vec<Option<u64>> = reads.iter().map(|s| s.map(|id| layout.addresses[id])).collect();
                        let outputs: Vec<Option<u64>> = writes.iter().map(|s| s.map(|id| layout.addresses[id])).collect();
                        out.push(Some(Arc::new(capture_one_external(gpu, stream, &inputs, &outputs, call)?)));
                    }
                } else {
                    let idx = *cursor;
                    *cursor += 1;
                    if uses_args {
                        let inputs: Vec<Option<u64>> = reads.iter().map(|s| s.map(|id| layout.addresses[id])).collect();
                        let outputs: Vec<Option<u64>> = writes.iter().map(|s| s.map(|id| layout.addresses[id])).collect();
                        out[idx] = Some(Arc::new(capture_one_external(gpu, stream, &inputs, &outputs, call)?));
                    }
                }
            }
            Action::Loop { body, .. } => {
                capture_externals(gpu, layout, body, given, stream, out, callbacks, arg_indices, cursor)?;
            }
            Action::Conditional { bodies, .. } => {
                for body in bodies {
                    capture_externals(gpu, layout, body, given, stream, out, callbacks, arg_indices, cursor)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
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

impl Control {
    const fn rank(self) -> u8 {
        match self {
            Self::Device => 0,
            Self::Written => 1,
            Self::Host => 2,
        }
    }

    const fn from_rank(r: u8) -> Self {
        match r {
            0 => Self::Device,
            1 => Self::Written,
            _ => Self::Host,
        }
    }

    const fn join(self, other: Self) -> Self {
        Self::from_rank(crate::runtime_abi::control_join(self.rank(), other.rank()))
    }

    const fn enclosing_loop(self, until: &Until) -> Self {
        let dynamic = matches!(until, Until::Zero(_) | Until::OnceIf(_) | Until::DynamicCount { .. });
        Self::from_rank(crate::runtime_abi::control_loop_mode(self.rank(), dynamic))
    }

    const fn enclosing_conditional(self) -> Self {
        Self::from_rank(crate::runtime_abi::control_conditional_mode(self.rank()))
    }
}

/// Worst-case [`Control`] before stream capture (assuming any collective or captured external
/// call may capture a host or event node, i.e. `Control::Written`). Single source of truth for
/// private workspace allocation, deferred graph build, and SPMD cut synchronization so every
/// graph that can promote to `Control::Host` after capture already owns exclusive storage.
fn max_possible_control(frame: &Frame) -> Control {
    let mut needed = Control::Device;
    for node in &frame.nodes {
        let mode = match &node.action {
            Action::Collective { .. } | Action::External { capture: true, .. } => Control::Written,
            Action::Transfer { .. } | Action::External { capture: false, .. } => Control::Host,
            Action::Loop { until, body, .. } => max_possible_control(body).enclosing_loop(until),
            Action::Conditional { bodies, .. } => {
                let within = bodies.iter().fold(Control::Device, |acc, b| acc.join(max_possible_control(b)));
                within.enclosing_conditional()
            }
            _ => Control::Device,
        };
        needed = needed.join(mode);
    }
    needed
}

fn may_run_on_host(frame: &Frame) -> bool {
    max_possible_control(frame) == Control::Host
}

/// Visit each capture once in execution order. The strongest constraint in a body also applies
/// to the enclosing loop. Sibling loops retain their own choices.
fn controls(
    frame: &Frame,
    captured: &mut std::slice::Iter<'_, Arc<Captured>>,
    captured_externals: &mut std::slice::Iter<'_, Option<Arc<Captured>>>,
    loops: &mut [Control],
    flatten_counted: bool,
) -> Control {
    let mut needed = Control::Device;
    for node in &frame.nodes {
        let mode = match &node.action {
            Action::Collective { .. } => {
                let capture = captured.next().expect("each collective has a capture");
                if capture.calls_host { Control::Written } else { Control::Device }
            }
            Action::External { capture: true, .. } => {
                match captured_externals.next().expect("each captured external has a capture") {
                    Some(capture) if capture.calls_host => Control::Written,
                    Some(_) => Control::Device,
                    // Argument-bound captures defer until first `give()`.
                    None => Control::Written,
                }
            }
            Action::Transfer { .. } | Action::External { capture: false, .. } => Control::Host,
            Action::Loop { condition, until, body, .. } => {
                let within = controls(body, captured, captured_externals, loops, flatten_counted);
                let mode = within.enclosing_loop(until);
                // A counted loop the device could turn is written out instead (`Step::flatten_counted_loops`):
                // its turns are the launches it runs anyway, without a count kernel and a conditional
                // relaunch each, and edges (programmatic ones too) join each turn to the next. Its
                // enclosing loops and conditionals see it as one of the device's.
                loops[*condition] = if flatten_counted && mode == Control::Device && matches!(until, Until::Turns(_)) {
                    Control::Written
                } else {
                    mode
                };
                mode
            }
            Action::Conditional { condition, bodies, .. } => {
                let mut within = Control::Device;
                for body in bodies {
                    within = within.join(controls(body, captured, captured_externals, loops, flatten_counted));
                }
                loops[*condition] = within.enclosing_conditional();
                loops[*condition]
            }
            _ => Control::Device,
        };
        needed = needed.join(mode);
    }
    needed
}

/// The kernels of `ragged.ptx`: one that sends a rank's rows, and one its group's devices wait for each other at.
#[derive(Clone)]
struct PeerKernels {
    send: Arc<EntryPoint>,
    reduce: Arc<EntryPoint>,
    barrier: Arc<EntryPoint>,
    maximum: Arc<EntryPoint>,
    sms: u32,
}

impl PeerKernels {
    /// Stripes `rime_ragged` CTAs across `target_ctas` (4 resident 256-thread CTAs per SM) so
    /// every stripe executes at least one full 4x-unrolled 16B pass (`16 KiB`) while saturating
    /// NVLink bandwidth instead of launching 1 CTA per update or thousands of 1-iteration blocks.
    fn stripes(max_bytes: u64, groups: u32, sms: u32, cap: u32) -> u32 {
        const { assert!(4 * 16 * (RAGGED_THREADS as u64) == 16_384) };
        crate::runtime_abi::peer_ragged_stripes(max_bytes, groups, sms, cap)
    }

    /// One or more `grid.y` stripes per indexed update; uniform transfers stripe across `grid.x`
    /// with one row per destination, and pull-reduces read peers directly into local output.
    /// Returns `None` for a `Permute` rank that sends to no destination peer.
    fn send(
        &self,
        layout: &Layout,
        piece: &crate::step::Piece,
        table: Option<u64>,
        skip: u64,
        [own, ranks]: [u32; 2],
    ) -> Option<(Work, Vec<usize>)> {
        if let Route::Reduce { desc, count, slice_offset, output } = piece.route {
            let out_bytes = count.saturating_mul(desc.element_bytes());
            let blocks = Self::stripes(out_bytes, 1, self.sms, i32::MAX as u32);
            let start_peer = if desc.scatter { own } else { 0 };
            let params = vec![
                Param::U64(layout.addresses[output]),
                Param::U64(table.expect("peer_reduce requires a peer table")),
                Param::U64(skip),
                Param::U32(ranks),
                Param::U32(start_peer),
                Param::U64(slice_offset),
                Param::U64(count),
                Param::U32(desc.kernel_mode()),
            ];
            let work = Work {
                function: self.reduce.clone(),
                grid: [blocks, 1, 1],
                block: [RAGGED_THREADS, 1, 1],
                cluster: [1; 3],
                smem_bytes: 0,
                params,
                pdl_producer: false,
                pdl_consumer: false,
            };
            return Some((work, vec![output]));
        }
        let mut slots = vec![piece.operand];
        let (kinds, per_peer, row_bytes, rows, grid, sender_arg, source_stride) = match piece.route {
            Route::Indexed { offsets, kinds, updates, per_peer, row_bytes, rows, source_stride } => {
                slots.extend(offsets);
                let max_bytes = row_bytes.saturating_mul(rows[0].min(rows[1]));
                let stripes = Self::stripes(max_bytes, updates, self.sms, 65_535);
                (kinds, per_peer, row_bytes, rows, [updates, stripes, 1], own, source_stride)
            }
            Route::Maximum { .. } => (0, 0, 4, [1, u64::from(ranks)], [1, ranks, 1], own, 0),
            Route::Uniform { kind, bytes } => {
                let blocks = Self::stripes(bytes, ranks, self.sms, i32::MAX as u32);
                let source = if kind == rime_graph::Kind::AllGather { 1 } else { u64::from(ranks) };
                (0, 0, bytes, [source, u64::from(ranks)], [blocks, ranks, 1], own, 0)
            }
            Route::Permute { dest, bytes } => {
                let dest_peer = dest?;
                let blocks = Self::stripes(bytes, 1, self.sms, i32::MAX as u32);
                (0, 0, bytes, [0, 1], [blocks, 1, 1], dest_peer, 0)
            }
            Route::Reduce { .. } => unreachable!(),
        };
        let mut params: Vec<_> = slots.iter().map(|&slot| Param::U64(layout.addresses[slot])).collect();
        params.resize(4, Param::U64(0));
        let table = match table {
            Some(ptr) => ptr,
            None => {
                debug_assert_eq!(slots.len(), 4, "local direct destination applies only to 4-input indexed sends");
                slots.push(piece.received);
                layout.addresses[piece.received]
            }
        };
        params.extend([
            Param::U64(table), Param::U64(skip), Param::U32(kinds), Param::U32(per_peer),
            Param::U64(row_bytes), Param::U64(rows[0]), Param::U64(rows[1]), Param::U32(sender_arg),
            Param::U64(source_stride),
        ]);
        let work = Work {
            function: self.send.clone(),
            grid,
            block: [RAGGED_THREADS, 1, 1],
            cluster: [1; 3],
            smem_bytes: 0,
            params,
            pdl_producer: false,
            pdl_consumer: false,
        };
        Some((work, slots))
    }
}

/// The words of the table of a ragged all-to-all among `ranks` ranks: the address of each rank's received buffer and
/// of its counts, then this rank's count of each, how many times it waited for them
/// (`rime_ragged_barrier`), and the word that inhibits a send after cancellation.
const fn table_words(ranks: u64) -> u64 {
    match crate::runtime_abi::peer_table_words(ranks) {
        Some(w) => w,
        None => panic!("peer table word count overflow"),
    }
}

/// One pinned upload initializes every rendezvous on a device. A table
/// contains private progress counters, even if its output aliases the
/// workspace of a previous send.
struct PeerTables {
    kernels: PeerKernels,
    tables: Vec<Table>,
    memory: Option<Tensor>,
}

struct Table {
    received: usize,
    group: Communicator,
    /// Only the first table of a group holds its barrier counters.
    leader: bool,
    occurrence: usize,
    moved: (u64, u32),
    first: usize,
    address: u64,
}

impl PeerTables {
    fn shared(&self) -> bool {
        !self.tables.is_empty()
    }

    fn prepare(gpu: &Gpu, stream: &mut Stream, frame: &Frame) -> Result<Option<Self>, RuntimeError> {
        fn collect(frame: &Frame, tables: &mut Vec<Table>, words: &mut usize, has_send: &mut bool) {
            for node in &frame.nodes {
                match &node.action {
                    Action::Send { pieces, among, .. } => {
                        *has_send = true;
                        let Some(group) = among else { continue };
                        for (index, piece) in pieces.iter().enumerate() {
                            let (_, bytes, updates) = piece.route.description();
                            let leader = index == 0;
                            tables.push(Table {
                                received: piece.received, group: group.clone(), leader, occurrence: 0,
                                moved: (bytes, updates), first: *words, address: 0,
                            });
                            *words += if leader {
                                table_words(group.ranks().len() as u64) as usize
                            } else {
                                group.ranks().len()
                            };
                        }
                    }
                    Action::Loop { body, .. } => collect(body, tables, words, has_send),
                    Action::Conditional { bodies, .. } => {
                        for body in bodies {
                            collect(body, tables, words, has_send);
                        }
                    }
                    _ => {}
                }
            }
        }

        let (mut tables, mut words, mut has_send) = (Vec::new(), 0, false);
        collect(frame, &mut tables, &mut words, &mut has_send);
        if !has_send { return Ok(None); }
        let context = gpu.context();
        let module = Owned::new(context.clone(), context.load_module_from_ptx_src(include_str!("ragged.ptx"))?);
        let function = |name| -> Result<_, DriverError> {
            Ok(Arc::new(EntryPoint::new(context.clone(), module.load_function(name)?)))
        };
        let kernels = PeerKernels {
            send: function("rime_ragged")?,
            reduce: function("rime_peer_reduce")?,
            barrier: function("rime_ragged_barrier")?,
            maximum: function("rime_word_maximum")?,
            sms: context.multiprocessor_count()?.max(1),
        };
        let memory = if words > 0 {
            let tensor = gpu.uninitialized(stream, BufferDType::U64, &[words as u64])?;
            let base = tensor.storage().cu_deviceptr();
            let mut sequence = HashMap::new();
            for table in &mut tables {
                table.address = base + (table.first * size_of::<u64>()) as u64;
                let next = sequence.entry(table.group.group().name).or_insert(0);
                table.occurrence = *next;
                *next += 1;
            }
            Some(tensor)
        } else {
            None
        };
        Ok(Some(Self { kernels, tables, memory }))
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

/// Record all offsets used by a communicator, in capture order. The
/// NCCL_WIN_COLL_SYMMETRIC promise applies to the whole window, not
/// just its first collective. External tensors have no such promise.
struct Registration {
    window: Window,
    offsets: Vec<u8>,
}

impl Registration {
    fn groups(calls: &[Uncaptured], memory: Option<&Arc<OnePiece>>) -> Result<Vec<Self>, RuntimeError> {
        let Some(memory) = memory else { return Ok(Vec::new()) };
        let mut groups = Vec::<(&Communicator, Option<Vec<u8>>)>::new();
        for call in calls {
            let group = call.among.group();
            let known = groups.iter().position(|(among, _)| among.group() == group);
            let nth = known.unwrap_or_else(|| {
                // NCCL 2.29 maps remote segments using the local size.
                groups.push((&call.among, Some((memory.mapped() as u64).to_le_bytes().to_vec())));
                groups.len() - 1
            });
            for part in &call.parts {
                let Some(offsets) = &mut groups[nth].1 else { break };
                let offset = |address: u64| address.checked_sub(memory.device_ptr())
                    .filter(|&at| at < memory.len_bytes() as u64);
                let Some((from, to)) = offset(part.from).zip(offset(part.to)) else {
                    groups[nth].1 = None;
                    break;
                };
                offsets.extend(from.to_le_bytes());
                offsets.extend(to.to_le_bytes());
            }
        }
        let mut registrations = Vec::new();
        for (among, offsets) in groups {
            if let Some(offsets) = offsets && let Some(window) = among.reserve(memory)? {
                registrations.push(Self { window, offsets });
            }
        }
        Ok(registrations)
    }

    /// Encode one length per group in the already agreed schedule.
    /// Nothing in this message is a device pointer.
    fn offer(groups: &[Self], schedule: &Schedule, publication: Option<&Publication>) -> Vec<u8> {
        let mut bytes = Vec::new();
        for group in &schedule.groups {
            let offsets = groups.iter().find(|r| r.window.among.group() == group)
                .map(|r| r.offsets.as_slice()).unwrap_or_default();
            bytes.extend((offsets.len() as u64).to_le_bytes());
            bytes.extend(offsets);
        }
        bytes.extend(publication.map_or(&[0][..], |p| &p.0[..]));
        bytes
    }

    fn read<'a>(mut bytes: &'a [u8], schedule: &Schedule) -> Option<(Vec<&'a [u8]>, &'a [u8])> {
        let mut offsets = Vec::with_capacity(schedule.groups.len());
        for _ in &schedule.groups {
            let (len, rest) = bytes.split_first_chunk::<8>()?;
            let size = usize::try_from(u64::from_le_bytes(*len)).ok()?;
            let (group, rest) = rest.split_at_checked(size)?;
            offsets.push(group);
            bytes = rest;
        }
        (bytes == [0] || bytes.len() == size_of::<Publication>()).then_some((offsets, bytes))
    }
}

impl Graph {
    /// Exchange receive addresses and collective offsets once per load.
    /// No peer may begin a replay until every rank has initialized its
    /// counters, mappings and collective windows.
    fn find_peers(
        &mut self, stream: &mut Stream, exchange: Exchange, schedule: &Schedule, schedules: &[Schedule],
    ) -> Result<(), RuntimeError> {
        let State::Unbuilt(prepared) = &mut self.state else { unreachable!("before graph construction") };
        let shared = prepared.sends.as_ref().filter(|tables| tables.shared());
        let publication = shared.map(|tables| {
            let mut sends = HashMap::new();
            for table in &tables.tables {
                let group = &table.group;
                let name = group.group().name;
                let counts = table.leader.then(|| table.address + 2 * size_of::<u64>() as u64 * group.ranks().len() as u64);
                sends.insert((name, table.occurrence), Destination {
                    sender: group.own(), at: self.layout.addresses[table.received], counts,
                    bytes: self.layout.slots[table.received].bytes, moved: table.moved,
                });
            }
            let peer_ptrs: HashSet<u64> = tables
                .tables
                .iter()
                .filter_map(|table| {
                    let root = Slot::root(&self.layout.slots, table.received);
                    self.layout.slots[root].tensor.as_ref().map(|t| t.storage().cu_deviceptr())
                })
                .collect();
            let buffers = self
                .buffers
                .iter()
                .filter(|(storage, written)| *written || peer_ptrs.contains(&storage.cu_deviceptr()))
                .map(|(storage, _)| storage.clone())
                .collect();
            Publication::new(Shared { device: self.gpu.context().cu_device(), sends, buffers })
        });
        let given = Registration::offer(&prepared.registrations, schedule, publication.as_ref());
        let offers = all_well(exchange, &given)?;
        if offers.len() != schedules.len() {
            return Err(RuntimeError::Collective("the rank count changed during graph preparation".into()));
        }
        let mut offsets = Vec::new();
        let mut ids = Vec::new();
        for (rank, (bytes, schedule)) in offers.iter().zip(schedules).enumerate() {
            let (offered, id) = Registration::read(bytes, schedule).ok_or(RuntimeError::Peer { rank })?;
            offsets.push(offered);
            ids.push(id);
        }
        let symmetric = |group: &rime_graph::Group| {
            let mut layouts = group.ranks.iter().map(|&rank| {
                let pos = schedules[rank].groups.iter().position(|known| known == group)?;
                Some(offsets[rank][pos])
            });
            let Some(Some(first)) = layouts.next() else { return false };
            !first.is_empty() && layouts.all(|other| other == Some(first))
        };
        // All ranks derive the same need for an agreement round, even
        // ranks which do not belong to any of the symmetric groups.
        let windows = schedules.iter().flat_map(|s| &s.groups).any(symmetric);
        let registration = if let Some(capture) = &prepared.capture {
            let groups = prepared.registrations.drain(..).map(|r| r.window)
                .filter(|w| symmetric(w.among.group())).collect();
            capture.register(groups)
        } else { Ok(Vec::new()) };
        if !windows && ids.iter().all(|id| *id == [0]) {
            prepared.windows = Arc::new(registration?);
            return Ok(());
        }

        let mut place = || -> Result<Option<Arc<[RemoteBuffers]>>, RuntimeError> {
            let Some(tables) = shared else { return Ok(None) };
            let memory = tables.memory.as_ref().expect("shared peer tables allocate memory");
            let mut peers = HashMap::new();
            let mut entries = vec![0u64; memory.storage().len_bytes() / size_of::<u64>()];
            let mut reached = std::collections::BTreeSet::new();
            for table in &tables.tables {
                let group = &table.group;
                let name = group.group().name;
                let next = table.occurrence;
                let slot = &self.layout.slots[table.received];
                let root = Slot::root(&self.layout.slots, table.received);
                let pool = self.layout.slots[root].tensor.as_ref().and_then(|tensor| tensor.pool.as_ref());
                for (index, &rank) in group.ranks().iter().enumerate() {
                    if let std::collections::hash_map::Entry::Vacant(entry) = peers.entry(rank) {
                        let id = ids.get(rank).ok_or(RuntimeError::Peer { rank })?;
                        entry.insert(Publication::get(id, rank)?);
                    }
                    let peer = &peers[&rank];
                    let problem = match peer.sends.get(&(name, next)) {
                        None => "has no matching send",
                        Some(dst) if dst.sender != index => "claimed another rank's slot",
                        Some(dst) if (dst.bytes, dst.moved) != (slot.bytes, table.moved) => "moves other sizes",
                        Some(dst) => {
                            entries[table.first + index] = dst.at;
                            if let Some(counts) = dst.counts {
                                entries[table.first + group.ranks().len() + index] = counts;
                            }
                            if let Some(pool) = pool {
                                reach(&self.gpu, pool, peer.device)?;
                            }
                            reached.insert(peer.device);
                            continue;
                        }
                    };
                    let what = format!("rank {rank} of send {next} among {:?} {problem}", group.ranks());
                    return Err(RuntimeError::Collective(what));
                }
            }
            let reached: Vec<_> = reached.into_iter().collect();
            for &device in &reached { reach(&self.gpu, &self.gpu.pool, device)?; }
            if let Some(shared) = self.gpu.shared_workspace() {
                shared.reach(&reached)?;
            }
            if let Some(registered) = &prepared.registered {
                registered.reach(&reached)?;
            }
            memory.write(stream, &entries)?;
            // Its counts are zero before any other device can write them.
            stream.synchronize()?;
            Ok(Some(peers.into_values().map(|peer| peer.buffers.clone()).collect()))
        };
        // Keep the publication live until all ranks have taken ownership.
        let placed = registration.and_then(|windows| {
            prepared.windows = Arc::new(windows);
            place()
        });
        let all = all_well(exchange, if placed.is_ok() { b"placed" } else { b"" });
        self.peers = placed?;
        all.map(drop)
    }
}

struct Destination {
    /// Index used by the sender both for its slice and its barrier signal.
    sender: usize,
    at: u64,
    counts: Option<u64>,
    bytes: u64,
    moved: (u64, u32),
}

type RemoteBuffers = Arc<[RawDeviceBuffer]>;

struct Shared {
    device: sys::CUdevice,
    sends: HashMap<(u64, usize), Destination>,
    buffers: RemoteBuffers,
}

/// Peer writes are process-local. Publish a handle only during compilation,
/// never raw addresses in the caller's exchange. Every participating graph
/// and each in-flight replay retains the allocations its sends can reach,
/// without retaining other graphs or streams.
struct Publication([u8; 24]);

static PUBLISHED: LazyLock<Mutex<HashMap<[u8; 24], Arc<Shared>>>> = LazyLock::new(Mutex::default);

impl Publication {
    fn new(shared: Shared) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let mut id = [0; 24];
        id[..16].copy_from_slice(&process());
        id[16..].copy_from_slice(&NEXT.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        PUBLISHED.lock().unwrap_or_else(PoisonError::into_inner).insert(id, Arc::new(shared));
        Self(id)
    }

    fn get(id: &[u8], rank: usize) -> Result<Arc<Shared>, RuntimeError> {
        PUBLISHED.lock().unwrap_or_else(PoisonError::into_inner).get(id).cloned()
            .ok_or_else(|| RuntimeError::Collective(format!("rank {rank} has no peer buffers in this process")))
    }
}

impl Drop for Publication {
    fn drop(&mut self) {
        let removed = PUBLISHED.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.0);
        drop(removed);
    }
}

/// Grant the sender access to the actual receiving pool.
fn reach(gpu: &Gpu, pool: &crate::gpu::Pool, device: sys::CUdevice) -> Result<(), RuntimeError> {
    let own = gpu.context().cu_device();
    if device != own && !gpu.expose_to(pool, device)? {
        return Err(RuntimeError::Collective(format!("device {device} cannot address device {own}'s memory")));
    }
    Ok(())
}
