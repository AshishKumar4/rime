use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cuda_core::sys;
use rime_graph::placement::{Placement, read, update, write};
use rime_graph::{Access, AccessKind, Kind};
use rime_ptx::codegen::abi::CertifiedLaunch;
use rime_ptx::codegen::tma::{BufferContract, BufferDType};
use rime_ptx::dynamic_work::DynamicWorkTables;

use crate::tensor::contract;
use crate::{Communicator, Kernel, RuntimeError, Scalar, Tensor, nccl};

/// Work to run as one CUDA graph, written down in an order that is correct one operation at a time.
///
/// [`Gpu::compile`](crate::Gpu::compile) finds which operations really need that order, from what each
/// reads and writes, and leaves CUDA free to run the others at once.
///
/// An operation works on [`Value`]s: tensors that exist already ([`tensor`](Self::tensor)), or
/// workspace the step only needs while it runs ([`workspace`](Self::workspace)), which shares memory
/// where that costs no waiting. Tensors that are others each time are its arguments
/// ([`argument`](Self::argument)).
///
/// ```no_run
/// use rime_runtime::{BufferDType, Gpu, Kernel, RuntimeError, Scalar, Step, Stream, Tensor};
///
/// # fn run(gpu: &Gpu, stream: &mut Stream, norm: &Kernel, gemm: &Kernel, x: &Tensor, w: &Tensor, y: &Tensor)
/// # -> Result<(), RuntimeError> {
/// let mut step = Step::new();
/// let (x, w, y) = (step.tensor(x), step.tensor(w), step.tensor(y));
/// let normed = step.workspace(BufferDType::Bf16, &[128, 1024])?;
/// let scale = step.workspace(BufferDType::F32, &[128])?;
/// step.launch(norm, &[x], &[normed, scale], &[Scalar::F32(1e-6)])?;
/// step.launch(gemm, &[normed, w], &[y], &[])?;
/// let mut graph = gpu.compile(stream, step)?;
/// stream.replay(&mut graph)?;
/// # Ok(())
/// # }
/// ```
pub struct Step {
    pub(crate) placement: Option<Vec<Placement>>,
    pub(crate) slots: Vec<Slot>,
    /// What every collective writes, which keeps them in order: see [`rime_graph::Schedule`]. No memory.
    network: Option<usize>,
    /// What compute operations write when [`Self::serial_compute`] is enabled, allowing linear workspace
    /// reuse across data-independent compute launches while keeping collectives and transfers concurrent.
    compute: Option<usize>,
    serial_compute: bool,
    /// Whether the graph orders compute operations only by the bytes they touch ([`Self::serial_placement`]).
    physical_order: bool,
    /// Whether counted loops (`Until::Turns`) the device would turn are written out turn by turn in the
    /// enclosing graph instead (no `CU_GRAPH_COND_TYPE_WHILE`, no `rime_count`).
    flatten_counted: bool,
    /// The slot of the step's [`DynamicWorkHeader`](crate::DynamicWorkHeader), if it has one, the slot of its tables
    /// beside it (when non-empty), and their capacities.
    dynamic_header_slot: Option<usize>,
    dynamic_tables_slot: Option<usize>,
    dynamic_tables: DynamicWorkTables,
    /// The step's own operations, then those of each loop now being written, outermost first.
    frames: Vec<Frame>,
}

/// A tensor of a [`Step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    step: u64,
    slot: usize,
    /// What its memory is seen as.
    contract: BufferContract,
}

/// A buffer of a launch.
#[derive(Clone, Copy)]
pub(crate) struct Operand {
    pub(crate) slot: usize,
    pub(crate) contract: BufferContract,
}

/// Fixed-address mapped/pinned dynamic-work buffer owned by the compiled [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DynamicSlot {
    None,
    Header,
    Tables,
}

/// Memory the step names.
pub(crate) struct Slot {
    pub(crate) bytes: u64,
    /// The least `bytes` could be: see [`rime_graph::Memory::Workspace`].
    pub(crate) least: u64,
    /// The tensor it is, or none where the plan places it.
    pub(crate) tensor: Option<Tensor>,
    /// What each run has to give for it, if it is an argument. They are numbered in the order of the slots.
    /// Its declared type and the strongest alignment needed by typed loads.
    pub(crate) argument: Option<(BufferContract, BufferDType)>,
    /// Whether this slot is the graph's mapped/pinned [`DynamicWorkHeader`] or its tables.
    pub(crate) dynamic_slot: DynamicSlot,
    /// The frame it lives in.
    pub(crate) frame: u64,
    /// The slot whose bytes it is from the byte that says on, where it is a view of that one ([`Step::within`]).
    pub(crate) within: Option<(usize, u64)>,
}

impl Slot {
    pub(crate) fn root(slots: &[Self], slot: usize) -> usize {
        slots[slot].within.map_or(slot, |(root, _)| root)
    }

    pub(crate) fn argument_root(slots: &[Self], slot: usize) -> Option<usize> {
        let root = Self::root(slots, slot);
        slots[root].argument.as_ref().map(|_| root)
    }

    /// Identity of a logical range before workspace is placed. Two
    /// fixed tensors may name the same physical interval.
    pub(crate) fn range(slots: &[Self], id: usize) -> (Option<usize>, (u64, u64)) {
        let slot = &slots[id];
        let (root, offset) = slot.within.unwrap_or((id, 0));
        match &slots[root].tensor {
            Some(t) => (None, (t.storage().cu_deviceptr() + offset, slot.bytes)),
            None => (Some(root), (offset, slot.bytes)),
        }
    }

    fn check_view(&self, offset: u64, dtype: BufferDType) -> Result<(), RuntimeError> {
        if let Some(tensor) = &self.tensor {
            crate::tensor::aligned(tensor.storage().cu_deviceptr() + offset, dtype)?;
        }
        Ok(())
    }
}

/// Operations that run in one graph: the step's, or one turn of a loop's.
#[derive(Clone)]
pub(crate) struct Frame {
    /// No other frame has it, of this step or another.
    pub(crate) id: u64,
    pub(crate) nodes: Vec<Node>,
    /// Last optimization barrier for each root slot in this frame.
    barriers: HashMap<usize, usize>,
    assembly: rime_graph::placement::Assembly,
}

/// Runtime context delivered to an external stream-ordered callback ([`Step::external_call`]).
pub struct ExternalContext<'a> {
    pub device: i32,
    pub stream: sys::CUstream,
    pub pool: sys::CUmemoryPool,
    pub inputs: &'a [Option<u64>],
    pub outputs: &'a [Option<u64>],
    pub user_context: Option<&'a (dyn Any + Send + Sync)>,
}

/// Host callback invoked between CUDA graph segments on the active execution stream.
pub type ExternalCall = Arc<dyn Fn(&ExternalContext<'_>) -> Result<(), RuntimeError> + Send + Sync>;

impl Frame {
    pub(crate) fn transfers(&self) -> bool {
        self.nodes.iter().any(|node| match &node.action {
            Action::Transfer { .. } => true,
            Action::Loop { body, .. } => body.transfers(),
            Action::Conditional { bodies, .. } => bodies.iter().any(Self::transfers),
            _ => false,
        })
    }

    pub(crate) fn has_host_work(&self) -> bool {
        self.nodes.iter().any(|node| match &node.action {
            Action::Transfer { .. } | Action::External { capture: false, .. } => true,
            Action::Loop { body, .. } => body.has_host_work(),
            Action::Conditional { bodies, .. } => bodies.iter().any(Self::has_host_work),
            _ => false,
        })
    }

    pub(crate) fn has_captured_externals(&self) -> bool {
        self.nodes.iter().any(|node| match &node.action {
            Action::External { capture: true, .. } => true,
            Action::Loop { body, .. } => body.has_captured_externals(),
            Action::Conditional { bodies, .. } => bodies.iter().any(Self::has_captured_externals),
            _ => false,
        })
    }

    fn new() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        Self {
            id: MADE.fetch_add(1, Ordering::Relaxed),
            nodes: Vec::new(),
            barriers: HashMap::new(),
            assembly: rime_graph::placement::Assembly::default(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Node {
    /// Only this operation's physical accesses, before assembly joins views.
    pub(crate) accesses: Vec<Access>,
    initialization: Option<Vec<Access>>,
    pub(crate) action: Action,
}

impl Node {
    pub(crate) fn for_placement(&self) -> &[Access] {
        self.initialization.as_deref().unwrap_or(&self.accesses)
    }

    fn initialization_mut(&mut self) -> &mut Vec<Access> {
        self.initialization.get_or_insert_with(|| self.accesses.clone())
    }
}

#[derive(Clone)]
pub(crate) enum Action {
    Barrier,
    Launch {
        kernel: Kernel,
        certified: CertifiedLaunch,
        args: Vec<Operand>,
        rets: Vec<Operand>,
        /// The memory of each of its scratch parameters.
        scratch: Vec<ScratchView>,
    },
    /// Sets every byte of `slot`, or of the bytes `span` says, by the first and how many.
    Fill {
        slot: usize,
        byte: u8,
        span: Option<(u64, u64)>,
    },
    Copy {
        from: usize,
        to: usize,
    },
    /// Runs `body` again and again while `condition` is not zero, looking before each turn. An operation
    /// before it must set `condition`: CUDA's defaults hold for a graph's launch, not for each turn of a
    /// loop around this one.
    Loop {
        condition: usize,
        until: Until,
        body: Frame,
    },
    /// Runs one of `bodies` on device according to `condition` (`CU_GRAPH_COND_TYPE_IF` with 2
    /// bodies for `IfElse`, or `CU_GRAPH_COND_TYPE_SWITCH` with `N` bodies for `Switch`).
    Conditional {
        condition: usize,
        selector: usize,
        kind: ConditionalKind,
        bodies: Vec<Frame>,
    },
    Collective {
        among: Communicator,
        /// Which permutation of the ranks' schedule a [`Kind::Permute`] is turns out when that is written.
        kind: Kind,
        /// Whom each rank gets from, for a permutation: see [`rime_graph::Schedule::permutations`].
        from: Vec<usize>,
        pairs: Vec<Pair>,
    },
    /// Hands the bytes of `slot` to the host on `channel`, or takes them from there where it is not `to_host`: see
    /// [`Step::transfer`]. A slot of none is `None`.
    Transfer {
        channel: i64,
        slot: Option<usize>,
        to_host: bool,
    },
    /// Invokes a host-dispatched external call (e.g. XLA FFI handler) on the active stream
    /// between CUDA graph segments.
    External {
        reads: Vec<Option<usize>>,
        writes: Vec<Option<usize>>,
        call: ExternalCall,
        capture: bool,
    },
    /// Adds one to `counter`, and sets `condition` to whether it is still below `limit`.
    Count {
        condition: usize,
        counter: usize,
        limit: u32,
    },
    /// Adds one to `counter`, loads live limit from `limit` (and optional `early_exit` flag),
    /// and sets `condition` to `1` while `counter < *limit && !early_exit && !stop`.
    DynCount {
        condition: usize,
        counter: usize,
        limit: usize,
        early_exit: Option<usize>,
    },
    /// Sets `condition` to the word in `flag`.
    Test {
        condition: usize,
        flag: usize,
    },
    /// Sends each slice directly between two system-scope rendezvous.
    Send {
        pieces: Vec<Piece>,
        among: Option<Communicator>,
        /// Permutation source map (`from[rank].unwrap_or(ranks)`) for `Route::Permute`, interned
        /// into `Schedule::permutations` identically to `Action::Collective::from`.
        from: Vec<usize>,
    },
}

#[derive(Clone, Copy)]
pub(crate) struct Piece {
    pub(crate) operand: usize,
    pub(crate) route: Route,
    pub(crate) received: usize,
}

/// Supported element types for direct NVLink pull-reduction (`rime_peer_reduce`).
/// Single source of truth for both schedule agreement element tags and kernel `mode` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum PeerReduceDType {
    F32 = 0,
    Bf16 = 1,
    F16 = 2,
    S32 = 3,
    U32 = 4,
}

impl PeerReduceDType {
    pub(crate) fn from_buffer_dtype(dtype: BufferDType) -> Option<Self> {
        match dtype {
            BufferDType::F32 => Some(Self::F32),
            BufferDType::Bf16 => Some(Self::Bf16),
            BufferDType::F16 => Some(Self::F16),
            BufferDType::S32 => Some(Self::S32),
            BufferDType::U32 => Some(Self::U32),
            _ => None,
        }
    }

    pub(crate) const fn code(self) -> u32 {
        self as u32
    }

    pub(crate) const fn buffer_dtype(self) -> BufferDType {
        match self {
            Self::F32 => BufferDType::F32,
            Self::Bf16 => BufferDType::Bf16,
            Self::F16 => BufferDType::F16,
            Self::S32 => BufferDType::S32,
            Self::U32 => BufferDType::U32,
        }
    }
}

/// Supported reduction operators for direct NVLink pull-reduction (`rime_peer_reduce`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum PeerReduceOp {
    Sum = 0,
    Max = 1,
    Min = 2,
}

impl PeerReduceOp {
    pub(crate) const fn from_reduction(red: rime_graph::Reduction) -> Option<Self> {
        match red {
            rime_graph::Reduction::Sum => Some(Self::Sum),
            rime_graph::Reduction::Max => Some(Self::Max),
            rime_graph::Reduction::Min => Some(Self::Min),
            _ => None,
        }
    }

    pub(crate) const fn code(self) -> u32 {
        self as u32
    }

    pub(crate) const fn reduction(self) -> rime_graph::Reduction {
        match self {
            Self::Sum => rime_graph::Reduction::Sum,
            Self::Max => rime_graph::Reduction::Max,
            Self::Min => rime_graph::Reduction::Min,
        }
    }
}

/// Validated typed descriptor for one `rime_peer_reduce` piece, owning its schedule agreement
/// representation and `ragged.ptx` kernel `mode` bitfield from one source of truth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PeerReduceDesc {
    pub(crate) op: PeerReduceOp,
    pub(crate) scatter: bool,
    pub(crate) dtype: PeerReduceDType,
}

impl PeerReduceDesc {
    pub(crate) fn parse_kind(kind: Kind) -> Result<(PeerReduceOp, bool), RuntimeError> {
        let (red, scatter) = match kind {
            Kind::AllReduce(r) => (r, false),
            Kind::ReduceScatter(r) => (r, true),
            _ => return Err(RuntimeError::Collective(format!("peer_reduce does not support {kind:?}"))),
        };
        let op = PeerReduceOp::from_reduction(red)
            .ok_or_else(|| RuntimeError::Collective(format!("peer_reduce does not support {kind:?}")))?;
        Ok((op, scatter))
    }

    pub(crate) fn new(op: PeerReduceOp, scatter: bool, dtype: BufferDType) -> Result<Self, RuntimeError> {
        let dtype = PeerReduceDType::from_buffer_dtype(dtype)
            .ok_or_else(|| RuntimeError::Collective(format!("peer_reduce does not support dtype {dtype:?}")))?;
        Ok(Self { op, scatter, dtype })
    }

    pub(crate) const fn kind(self) -> Kind {
        let red = self.op.reduction();
        if self.scatter { Kind::ReduceScatter(red) } else { Kind::AllReduce(red) }
    }

    pub(crate) const fn schedule_element(self) -> u32 {
        u32::MAX - 16 - self.dtype.code()
    }

    pub(crate) const fn kernel_mode(self) -> u32 {
        (self.op.code() << 3) | self.dtype.code()
    }

    pub(crate) const fn element_bytes(self) -> u64 {
        self.dtype.buffer_dtype().element_bytes()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Route {
    /// Each rank writes one equally sized interval of every result.
    Uniform { kind: Kind, bytes: u64 },
    /// Point-to-point direct peer write of `bytes` to `dest` (`None` when this rank sends nothing).
    Permute { dest: Option<u32>, bytes: u64 },
    /// Direct NVLink pull-reduce (`AllReduce` or `ReduceScatter`) reading peers' published source
    /// buffers (`piece.received`) and writing `count` reduced elements into local `output`.
    Reduce {
        desc: PeerReduceDesc,
        count: u64,
        slice_offset: u64,
        output: usize,
    },
    /// One 32-bit word per rank, followed by a local maximum.
    Maximum { result: usize, signed: bool },
    /// Each rank supplies table entries for the rows it sends.
    Indexed {
        /// Its updates' offsets in it, their sizes, and their offsets in the buffers they are written into.
        offsets: [usize; 3],
        /// The kind of integer of each of those, three bits each: see `ragged.ptx`.
        kinds: u32,
        updates: u32,
        per_peer: u32,
        row_bytes: u64,
        /// Rows between senders for a receive-side indexed copy.
        /// A direct send reads a single source.
        source_stride: u64,
        /// Those of the operand, and of a received buffer.
        rows: [u64; 2],
    },
}

impl Route {
    /// The schedule compares these dimensions before exposing peer addresses.
    pub(crate) fn description(self) -> (Kind, u64, u32) {
        match self {
            Self::Indexed { row_bytes, updates, .. } => (Kind::RaggedAllToAll, row_bytes, updates),
            // Byte counts, distinguished from NCCL's typed element counts
            // even when a group uses both mechanisms on the same stream.
            Self::Uniform { kind, bytes } => (kind, bytes, u32::MAX),
            Self::Permute { bytes, .. } => (Kind::Permute(0), bytes, u32::MAX - 2),
            Self::Reduce { desc, count, .. } => (desc.kind(), count, desc.schedule_element()),
            Self::Maximum { signed, .. } => (Kind::AllReduce(rime_graph::Reduction::Max), 1, u32::MAX - u32::from(signed)),
        }
    }
}


/// The tensors of a ragged all-to-all: see [`Step::ragged_all_to_all`].
#[derive(Clone, Copy, Debug)]
pub struct Ragged {
    /// The rows this rank sends.
    pub operand: Value,
    /// What its result is where no rows land.
    pub output: Value,
    /// For each update, where its rows start in the operand, how many there are, and where they start in the
    /// result of the rank it is for: as many integers each, of the kinds `indices` says.
    pub offsets: [Value; 3],
    pub indices: [Index; 3],
    pub result: Value,
    /// The bytes of one row of the operand, the output and the result.
    pub row_bytes: u64,
}

/// An integer of a ragged all-to-all's offsets or sizes: its bytes, 1, 2, 4 or 8, and whether it has a sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index {
    pub bytes: u8,
    pub signed: bool,
}

/// Kind of multi-arm CUDA graph conditional node (`Action::Conditional`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConditionalKind {
    /// Two-arm `CU_GRAPH_COND_TYPE_IF` (`size = 2`): `bodies[0]` when non-zero, `bodies[1]` when zero.
    IfElse,
    /// Multi-arm `CU_GRAPH_COND_TYPE_SWITCH` (`size = bodies.len()`): `bodies[selector]` when `< len`.
    Switch,
}

/// How long a loop goes on.
#[derive(Clone, Copy)]
pub(crate) enum Until {
    Turns(u32),
    /// Until the word in this slot is zero (`CU_GRAPH_COND_TYPE_WHILE`).
    Zero(usize),
    /// Execute once if the word in this slot is non-zero (`CU_GRAPH_COND_TYPE_IF`, `size = 1`).
    OnceIf(usize),
    /// Until a counter reaches the live `u32` word at `limit` (or optional `early_exit` is non-zero),
    /// driven on device by `rime_dyn_count` inside `CU_GRAPH_COND_TYPE_WHILE`.
    DynamicCount {
        limit: usize,
        early_exit: Option<usize>,
    },
}

/// The buffers of a collective, as slots, with the element type and count to ask NCCL for.
#[derive(Clone, Copy)]
pub(crate) struct Pair {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) element: i32,
    pub(crate) count: u64,
    /// What it is taken from, as the step sees it.
    pub(crate) shape: BufferContract,
}

pub(crate) use rime_graph::placement::ScratchView;

/// `accesses`, what each does with a view ([`Step::within`]) done with the slot it is of: of which a write keeps the
/// rest. What one does with a view and another with the slot it is of, or with another view of it, is one access.
pub(crate) fn of_whole(accesses: &[Access], slots: &[Slot]) -> Vec<Access> {
    rime_graph::placement::whole(accesses, |id| Slot::root(slots, id))
}

impl Default for Step {
    fn default() -> Self {
        Self::new()
    }
}

/// One arm callback passed to [`Step::switch`].
pub type SwitchArm<'a> = &'a mut dyn FnMut(&mut Step) -> Result<(), RuntimeError>;

impl Step {
    /// Whether a replay calls its host, including transfers nested in loops.
    pub fn has_transfers(&self) -> bool {
        self.frames.iter().any(Frame::transfers)
    }

    /// Whether a replay returns to the host for transfers or external stream callbacks.
    pub fn has_host_work(&self) -> bool {
        self.frames.iter().any(Frame::has_host_work)
    }

    /// Whether this step contains any stream-captured external call (`captured_external_call`).
    pub fn has_captured_externals(&self) -> bool {
        self.frames.iter().any(Frame::has_captured_externals)
    }

    /// Whether `value` resolves to fixed device/workspace storage (not a per-replay caller
    /// `Argument`), matching fixed-address capture contracts.
    pub fn is_fixed(&self, value: Value) -> Result<bool, RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        Ok(!self.is_argument(slots[0]))
    }

    /// Whether an external call reading `reads` and writing `writes` can be captured into the
    /// monolithic CUDA graph: fixed-buffer calls capture at compile time, and argument-bound calls
    /// (both straight-line and inside `IF`/`SWITCH`/`WHILE`) defer capture until first argument
    /// binding and rebind in place via `cuGraphExecChildGraphNodeSetParams`.
    pub fn can_capture_external(
        &self,
        reads: &[Option<Value>],
        writes: &[Option<Value>],
    ) -> Result<bool, RuntimeError> {
        for v in reads.iter().chain(writes).flatten() {
            let _ = self.is_fixed(*v)?;
        }
        Ok(true)
    }

    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            placement: None,
            network: None,
            compute: None,
            serial_compute: false,
            physical_order: false,
            flatten_counted: false,
            dynamic_header_slot: None,
            dynamic_tables_slot: None,
            dynamic_tables: DynamicWorkTables::default(),
            frames: vec![Frame::new()],
        }
    }

    /// Serialize compute launches, fills, copies, and local row lands on a zero-byte compute stream
    /// token while leaving collectives, host transfers, and barriers concurrent.
    pub fn serial_compute(mut self) -> Self {
        self.serial_compute = true;
        self.physical_order = false;
        self
    }

    /// Writes counted loops ([`repeat`](Self::repeat)) out turn by turn in the enclosing graph wherever the device
    /// would turn them: each turn's launches follow the last's by ordinary (or programmatic) edges, with no
    /// `CU_GRAPH_COND_TYPE_WHILE` node, `rime_count` launch or counter fill. The graph holds as many launches as
    /// the replay runs.
    pub fn flatten_counted_loops(mut self) -> Self {
        self.flatten_counted = true;
        self
    }

    /// Plans as [`Self::serial_compute`] does, each launch, fill, copy and local row land placed as though it ran after
    /// the one before, so that workspace is reused as a serial run would; but the graph orders them only as the bytes
    /// each touches where the plan placed it need (and by the step's real tokens): operations that touch none of each
    /// other's bytes run at once. Of it and [`Self::serial_compute`], the one called last holds.
    pub fn serial_placement(mut self) -> Self {
        self.serial_compute = true;
        self.physical_order = true;
        self
    }

    /// The zero-byte token that orders the compute operations of [`Self::serial_placement`]'s plan but not its graph.
    pub(crate) fn placement_token(&self) -> Option<usize> {
        self.compute.filter(|_| self.physical_order)
    }

    pub(crate) fn should_flatten_counted(&self) -> bool {
        self.flatten_counted
    }

    pub(crate) fn dynamic_work_tables(&self) -> DynamicWorkTables {
        self.dynamic_tables
    }

    /// Reuse placements from a compile-only recording, in postorder.
    /// Graph construction checks both arenas against its actual operations.
    pub fn with_placement(mut self, placement: Vec<Placement>) -> Self {
        self.placement = Some(placement);
        self
    }

    /// The step's own frame outlives every loop's, so its id is the step's.
    fn id(&self) -> u64 {
        self.frames[0].id
    }

    /// `tensor`, for operations to read and write. The graph holds it.
    pub fn tensor(&mut self, tensor: &Tensor) -> Value {
        let bytes = tensor.storage().len_bytes() as u64;
        self.slots.push(Slot {
            bytes,
            least: bytes,
            tensor: Some(tensor.clone()),
            argument: None,
            dynamic_slot: DynamicSlot::None,
            // Usable everywhere, loops included.
            frame: self.id(),
            within: None,
        });
        self.last_value(tensor.contract())
    }

    /// The step's [`DynamicWorkHeader`](crate::DynamicWorkHeader) (`U8[4096]`, pinned and mapped), its tables holding what the step asked with
    /// [`Self::dynamic_work_header_with`], if it asked first, else none: kernels read their shape from it, and loops
    /// and conditionals their words through [`Self::dynamic_work_field`].
    pub fn dynamic_work_header(&mut self) -> Result<Value, RuntimeError> {
        self.dynamic_work_header_with(self.dynamic_tables)
    }

    /// [`Self::dynamic_work_header`], with tables beside it of `tables`' capacities: as many as the program's shapes
    /// need, which the host fills before each replay ([`Stream::replay_with_dynamic_work`](crate::Stream)).
    pub fn dynamic_work_header_with(&mut self, tables: DynamicWorkTables) -> Result<Value, RuntimeError> {
        if self.dynamic_header_slot.is_some() && tables != self.dynamic_tables {
            return Err(RuntimeError::Buffers(format!(
                "the dynamic work tables are {:?} already, not {tables:?}",
                self.dynamic_tables
            )));
        }
        self.dynamic_tables = tables;
        let (hdr_contract, hdr_bytes) = contract(
            BufferDType::U8,
            &[rime_ptx::dynamic_work::DYNAMIC_WORK_HEADER_BYTES as u64],
        )?;
        if let Some(slot) = self.dynamic_header_slot {
            return Ok(Value {
                step: self.id(),
                slot,
                contract: hdr_contract,
            });
        }
        let bytes = hdr_bytes as u64;
        self.slots.push(Slot {
            bytes,
            least: bytes,
            tensor: None,
            argument: None,
            dynamic_slot: DynamicSlot::Header,
            frame: self.id(),
            within: None,
        });
        let slot = self.slots.len() - 1;
        self.dynamic_header_slot = Some(slot);
        let (_, _, table_bytes) =
            crate::runtime_abi::dynamic_work_table_layout(tables.rows, tables.stages, tables.aux);
        if table_bytes > 0 {
            self.slots.push(Slot {
                bytes: table_bytes,
                least: table_bytes,
                tensor: None,
                argument: None,
                dynamic_slot: DynamicSlot::Tables,
                frame: self.id(),
                within: None,
            });
            self.dynamic_tables_slot = Some(self.slots.len() - 1);
        }
        Ok(Value {
            step: self.id(),
            slot,
            contract: hdr_contract,
        })
    }

    /// Views the `U32[1]` word of [`Self::dynamic_work_header`] at `byte_offset` (e.g. `OFF_DECODE_STEPS`,
    /// `OFF_LOOP_PASSES`, `OFF_BRANCH_SELECTOR`, `OFF_EARLY_EXIT_FLAG`): the flag or limit of a loop or conditional.
    /// The header's words lie where a word may, not where a tensor does.
    pub fn dynamic_work_field(
        &mut self,
        header: Value,
        byte_offset: u64,
    ) -> Result<Value, RuntimeError> {
        self.dynamic_work_words(header, byte_offset, 1)
    }

    /// Adjacent header fields are one input for kernels consuming a tuple
    /// of counters (e.g. active token and expert counts).
    pub fn dynamic_work_words(
        &mut self, header: Value, byte_offset: u64, words: u64,
    ) -> Result<Value, RuntimeError> {
        let (_, slots) = self.operands(&[header])?;
        if self.slots[slots[0]].dynamic_slot != DynamicSlot::Header {
            return Err(RuntimeError::OutOfScope);
        }
        self.view_from(header, byte_offset, BufferDType::U32, &[words], size_of::<u32>() as u64)
    }

    fn dynamic_work_tables_value(&self) -> Result<Value, RuntimeError> {
        let slot = self.dynamic_tables_slot.ok_or(RuntimeError::OutOfScope)?;
        let (table_contract, _) = contract(BufferDType::U8, &[self.slots[slot].bytes])?;
        Ok(Value {
            step: self.id(),
            slot,
            contract: table_contract,
        })
    }

    /// A single work word at a stable graph address. The same source
    /// selector drives both header-based and pre-bound loop projections.
    pub fn dynamic_work_word(
        &mut self, source: crate::dynamic_work::WorkSource, dtype: BufferDType,
    ) -> Result<Value, RuntimeError> {
        use crate::dynamic_work::{RowKv, WorkSource};
        if dtype.element_bytes() != size_of::<u32>() as u64 {
            return Err(RuntimeError::Buffers(format!("work word dtype {dtype:?} is not 4 bytes")));
        }
        let tables = self.dynamic_tables;
        let at = match source {
            WorkSource::Header(binding) => {
                if !binding.is_valid() {
                    return Err(RuntimeError::Buffers("invalid dynamic work header word".into()));
                }
                let header = self.dynamic_work_header()?;
                return self.view_from(header, binding.tile_limit_offset.into(), dtype, &[1], size_of::<u32>() as u64);
            }
            WorkSource::Stage(index) => crate::runtime_abi::dynamic_work_stage_offset(
                tables.rows, tables.stages, tables.aux, index,
            ),
            WorkSource::Auxiliary(index) => crate::runtime_abi::dynamic_work_aux_offset(
                tables.rows, tables.stages, tables.aux, index,
            ),
            WorkSource::RowReads(index) => (index < tables.rows)
                .then_some(u64::from(index) * size_of::<RowKv>() as u64),
        }.ok_or_else(|| RuntimeError::Buffers(format!("work source {source:?} outside the allocated table")))?;
        let base = self.dynamic_work_tables_value()?;
        self.view_from(base, at, dtype, &[1], size_of::<u32>() as u64)
    }

    /// A live vector in the same graph-owned auxiliary table as extents.
    pub fn dynamic_work_aux_view(
        &mut self, index: u32, count: u32, dtype: BufferDType,
    ) -> Result<Value, RuntimeError> {
        if index.checked_add(count).is_none_or(|end| end > self.dynamic_tables.aux) {
            return Err(RuntimeError::Buffers("dynamic work auxiliary range exceeds the table".into()));
        }
        if dtype.element_bytes() != size_of::<u32>() as u64 {
            return Err(RuntimeError::Buffers(format!(
                "dynamic work aux field dtype {dtype:?} is not 4 bytes"
            )));
        }
        let tables = self.dynamic_tables;
        let offset = crate::runtime_abi::dynamic_work_aux_offset(
            tables.rows,
            tables.stages,
            tables.aux,
            index,
        )
        .ok_or_else(|| {
            RuntimeError::Buffers(format!(
                "dynamic work aux index {index} out of range (capacity {})",
                tables.aux
            ))
        })?;
        let base = self.dynamic_work_tables_value()?;
        self.view_from(base, offset, dtype, &[u64::from(count)], size_of::<u32>() as u64)
    }

    /// Views the `U32[rows * 3]` row-KV descriptor table at the start of the dynamic-work tables.
    pub fn dynamic_work_rows_view(&mut self) -> Result<Value, RuntimeError> {
        let rows = self.dynamic_tables.rows;
        if rows == 0 {
            return Err(RuntimeError::Buffers("dynamic work row table capacity is 0".into()));
        }
        let base = self.dynamic_work_tables_value()?;
        self.view_from(base, 0, BufferDType::U32, &[u64::from(rows) * 3], size_of::<u32>() as u64)
    }

    /// A tensor that is named each time the step runs, in [`Stream::replay_with`](crate::Stream::replay_with), which
    /// takes them in the order of these calls.
    ///
    /// Loops can use one, including as their flag, but none can be added in a loop.
    /// Peer stores can read one. NCCL captures fixed addresses.
    pub fn argument(&mut self, dtype: BufferDType, dims: &[u64]) -> Result<Value, RuntimeError> {
        if self.frames.len() > 1 {
            return Err(RuntimeError::ArgumentOfLoop);
        }
        let (contract, bytes) = contract(dtype, dims)?;
        self.slots.push(Slot {
            bytes: bytes as u64,
            least: bytes as u64,
            tensor: None,
            argument: Some((contract, dtype)),
            dynamic_slot: DynamicSlot::None,
            frame: self.id(),
            within: None,
        });
        Ok(self.last_value(contract))
    }

    /// The memory of `value` as a `dtype` array of `dims`, which must be exactly its size and aligned to `dtype`. An
    /// argument's is looked at once it is given.
    pub fn view(
        &self,
        value: Value,
        dtype: BufferDType,
        dims: &[u64],
    ) -> Result<Value, RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        let (contract, expected) = contract(dtype, dims)?;
        let slot = &self.slots[slots[0]];
        let got = slot.bytes as usize;
        if got != expected {
            return Err(RuntimeError::Bytes {
                dtype,
                dims: dims.to_vec(),
                expected,
                got,
            });
        }
        let (root, offset) = slot.within.unwrap_or((slots[0], 0));
        self.slots[root].check_view(offset, dtype)?;
        Ok(Value { contract, ..value })
    }

    /// The bytes of `value` from its byte `from` on, as a `dtype` array of `dims`: a view, in the memory of `value`,
    /// which what is launched on it reads and writes there. What an operation does with it counts as done with
    /// `value`, so that whatever else reads or writes `value` waits for it as it would for `value`, and the memory
    /// lives as long. It starts where any tensor may ([`rime_graph::ALIGN`]), and lies within `value`.
    pub fn within(&mut self, value: Value, from: u64, dtype: BufferDType, dims: &[u64]) -> Result<Value, RuntimeError> {
        self.view_from(value, from, dtype, dims, rime_graph::ALIGN)
    }

    /// The view [`Self::within`] makes, from a multiple of `align`.
    fn view_from(&mut self, value: Value, from: u64, dtype: BufferDType, dims: &[u64], align: u64) -> Result<Value, RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        let (contract, bytes) = contract(dtype, dims)?;
        let whole = &self.slots[slots[0]];
        let inside = from.checked_add(bytes as u64).is_some_and(|end| end <= whole.bytes);
        if !inside || !from.is_multiple_of(align) {
            let of = whole.bytes;
            return Err(RuntimeError::Buffers(format!("a view of {bytes} bytes from byte {from} of {of}")));
        }
        // A view of a view is one of what that is of.
        let (of, at) = whole.within.map_or((slots[0], from), |(of, at)| (of, at + from));
        self.slots[of].check_view(at, dtype)?;
        let frame = self.slots[of].frame;
        let bytes = bytes as u64;
        self.slots.push(Slot { bytes, least: bytes, tensor: None, argument: None, dynamic_slot: DynamicSlot::None, frame, within: Some((of, at)) });
        Ok(self.last_value(contract))
    }

    /// A tensor only the step sees. All of it must be written before anything reads it, and a loop that
    /// may take no turns does not count as writing it. One made while a loop is being written lasts one
    /// turn of it.
    pub fn workspace(&mut self, dtype: BufferDType, dims: &[u64]) -> Result<Value, RuntimeError> {
        let (contract, bytes) = contract(dtype, dims)?;
        self.place(bytes as u64);
        Ok(self.last_value(contract))
    }

    /// Launches `kernel` as [`Kernel::launch`] does.
    pub fn launch(
        &mut self,
        kernel: &Kernel,
        args: &[Value],
        rets: &[Value],
        scalars: &[Scalar],
    ) -> Result<(), RuntimeError> {
        self.launch_with_scratch(kernel, args, rets, &[], scalars)
    }

    /// Launches `kernel` as [`Self::launch`] does, its scratch parameters `scratch` in order: each the memory of a
    /// value from the byte it says on, which the kernel reads only where something before it wrote.
    pub fn launch_with_scratch(
        &mut self,
        kernel: &Kernel,
        args: &[Value],
        rets: &[Value],
        scratch: &[(Value, u64)],
        scalars: &[Scalar],
    ) -> Result<(), RuntimeError> {
        let (_, scratch_slots) = self.operands(&scratch.iter().map(|(value, _)| *value).collect::<Vec<_>>())?;
        let scratch: Vec<(usize, u64)> = scratch_slots.into_iter().zip(scratch.iter().map(|(_, offset)| *offset)).collect();
        let (arg_contracts, args) = self.operands(args)?;
        let (ret_contracts, rets) = self.operands(rets)?;
        let certified = kernel.certify(&arg_contracts, &ret_contracts, scalars)?;
        // Each scratch parameter's view lies in its memory, from a byte its ABI aligns.
        let specs = &kernel.abi().scratch_specs;
        if specs.len() != scratch.len() {
            return Err(RuntimeError::Buffers(format!("{} scratch views for a kernel of {}", scratch.len(), specs.len())));
        }
        let mut views: Vec<(ScratchView, bool)> = Vec::with_capacity(scratch.len());
        for (spec, &(slot, first)) in specs.iter().zip(&scratch) {
            let span = spec.eval_size_bytes(&arg_contracts, &ret_contracts, certified.grid());
            let span = span.map_err(RuntimeError::Buffers)?;
            let bytes = self.slots[slot].bytes;
            if !first.is_multiple_of(u64::from(spec.min_align)) || first.checked_add(span).is_none_or(|end| end > bytes) {
                let align = spec.min_align;
                return Err(RuntimeError::Buffers(format!(
                    "a scratch view of {span} bytes aligned to {align} from byte {first} of {bytes}"
                )));
            }
            let view = ScratchView { slot, first, span, writes: spec.writes_output };
            // Its memory is none of the launch's tensors', nor another view's that either writes.
            if args.contains(&slot) || rets.contains(&slot) || views.iter().any(|(other, _)| view.collides(other)) {
                return Err(RuntimeError::Buffers(format!(
                    "a scratch view of {span} bytes from byte {first} shares memory with another of the launch's buffers"
                )));
            }
            views.push((view, spec.needs_initialized));
        }
        let effects = rime_graph::placement::launch(&args, &rets, kernel.zeroed(), &views, |slot| self.slots[slot].bytes)
            .map_err(|why| RuntimeError::Buffers(why.into()))?;
        for edge in effects.initialize {
            self.push(vec![edge], Action::Fill { slot: edge.tensor, byte: 0, span: None });
        }
        let accesses = effects.execute;
        let kernel = kernel.clone();
        let operands = |slots: Vec<usize>, contracts: Vec<BufferContract>| -> Vec<Operand> {
            let pairs = slots.into_iter().zip(contracts);
            pairs
                .map(|(slot, contract)| Operand { slot, contract })
                .collect()
        };
        self.push(
            accesses,
            Action::Launch {
                kernel,
                certified,
                args: operands(args, arg_contracts),
                rets: operands(rets, ret_contracts),
                scratch: views.into_iter().map(|(view, _)| view).collect(),
            },
        );
        Ok(())
    }

    /// Fills `bytes` bytes of `value` from its byte `offset` on with zeros, as a kernel that adds into part of its
    /// scratch may need.
    pub fn zero_part(&mut self, value: Value, offset: u64, bytes: u64) -> Result<(), RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        let whole = self.slots[slots[0]].bytes;
        if offset.checked_add(bytes).is_none_or(|end| end > whole) {
            return Err(RuntimeError::Buffers(format!("{bytes} bytes from byte {offset} of {whole}")));
        }
        // All of it is written; a part, which holds what nothing wrote around it, is not.
        let access = Access { tensor: slots[0], kind: AccessKind::Write { reads: false, all: offset == 0 && bytes == whole } };
        self.push(vec![access], Action::Fill { slot: slots[0], byte: 0, span: Some((offset, bytes)) });
        Ok(())
    }

    /// Fills `value` with zeros, as a kernel that adds into one of its arguments may need.
    pub fn zero(&mut self, value: Value) -> Result<(), RuntimeError> {
        let (_, slots) = self.operands(&[value])?;
        self.push(
            vec![write(slots[0])],
            Action::Fill {
                slot: slots[0],
                byte: 0,
                span: None,
            },
        );
        Ok(())
    }

    /// Require all producers of these values before any of their consumers,
    /// without touching their bytes or acquiring a write lease on a read-only input.
    pub fn barrier(&mut self, values: &[Value]) -> Result<(), RuntimeError> {
        let (_, slots) = self.operands(values)?;
        let token = self.place(0);
        let frame = self.frames.last().expect("a step has a frame");
        let waits = slots.iter().map(|&id| frame.assembly.dependency(id, Slot::root(&self.slots, id)));
        let accesses = waits.chain([write(token)]).collect();
        self.push(accesses, Action::Barrier);
        for slot in slots {
            let root = Slot::root(&self.slots, slot);
            self.innermost().barriers.insert(root, token);
        }
        Ok(())
    }

    /// Sends `value` to the host on `channel`, or receives it from there where it is not `to_host`, `None` for a value of
    /// no bytes: the replay calls its host ([`Stream::replay_with`](crate::Stream::replay_with)) when all before is
    /// done, and goes on with what comes after once the call has returned. A loop with one is turned by the host.
    pub fn transfer(&mut self, channel: i64, value: Option<Value>, to_host: bool) -> Result<(), RuntimeError> {
        let slot = match value {
            Some(value) => Some(self.operands(&[value])?.1[0]),
            None => None,
        };
        let accesses = slot.map(|slot| if to_host { read(slot) } else { write(slot) }).into_iter().collect();
        self.push(accesses, Action::Transfer { channel, slot, to_host });
        Ok(())
    }

    fn add_external_call(
        &mut self,
        reads: &[Option<Value>],
        writes: &[Option<Value>],
        aliases: &[(usize, usize)],
        call: ExternalCall,
        capture: bool,
    ) -> Result<(), RuntimeError> {
        let resolve = |values: &[Option<Value>]| -> Result<Vec<Option<usize>>, RuntimeError> {
            values
                .iter()
                .map(|val| match val {
                    Some(v) => Ok(Some(self.operands(&[*v])?.1[0])),
                    None => Ok(None),
                })
                .collect()
        };
        let read_slots = resolve(reads)?;
        let write_slots = resolve(writes)?;
        let mut seen_res = vec![false; write_slots.len()];
        let mut seen_op = vec![false; read_slots.len()];
        for &(res, op) in aliases {
            let (Some(&w), Some(&r)) = (write_slots.get(res), read_slots.get(op)) else {
                return Err(RuntimeError::Buffers(format!(
                    "external call alias ({res}, {op}) out of range ({} outputs, {} inputs)",
                    write_slots.len(),
                    read_slots.len(),
                )));
            };
            if seen_res[res] || seen_op[op] {
                return Err(RuntimeError::Buffers(format!(
                    "external call alias ({res}, {op}) duplicates an aliased operand or result"
                )));
            }
            seen_res[res] = true;
            seen_op[op] = true;
            match (w, r) {
                (Some(w_slot), Some(r_slot)) => {
                    if Slot::range(&self.slots, w_slot) != Slot::range(&self.slots, r_slot) {
                        return Err(RuntimeError::Buffers(format!(
                            "external call alias ({res}, {op}) points to distinct buffer ranges"
                        )));
                    }
                }
                (None, None) => {}
                _ => {
                    return Err(RuntimeError::Buffers(format!(
                        "external call alias ({res}, {op}) pairs an empty slot with a non-empty buffer"
                    )));
                }
            }
        }
        let accesses = rime_graph::placement::external_call(&read_slots, &write_slots, aliases);
        self.push(accesses, Action::External { reads: read_slots, writes: write_slots, call, capture });
        Ok(())
    }

    /// Runs an external stream-ordered callback (such as an XLA FFI handler) between CUDA graph
    /// segments. `aliases` names `(result_index, operand_index)` pairs that share storage in place.
    pub fn external_call(
        &mut self,
        reads: &[Option<Value>],
        writes: &[Option<Value>],
        aliases: &[(usize, usize)],
        call: ExternalCall,
    ) -> Result<(), RuntimeError> {
        self.add_external_call(reads, writes, aliases, call, false)
    }

    /// Captures a pure-GPU external stream callback (such as cuBLAS, cuDNN, or FlashAttention on
    /// fixed/workspace buffers) directly into a CUDA child graph node (`CU_GRAPH_NODE_TYPE_GRAPH`)
    /// inside the monolithic `CUgraphExec`, avoiding any `Piece::External` host split.
    ///
    /// The callback runs once at compile time on a relaxed capture stream (`user_context = None`)
    /// and must enqueue only stream-ordered GPU work with no per-replay host side effects.
    pub fn captured_external_call(
        &mut self,
        reads: &[Option<Value>],
        writes: &[Option<Value>],
        aliases: &[(usize, usize)],
        call: ExternalCall,
    ) -> Result<(), RuntimeError> {
        self.add_external_call(reads, writes, aliases, call, true)
    }

    /// Copies `from` over `to`, which must be of the same type and shape.
    pub fn copy(&mut self, from: Value, to: Value) -> Result<(), RuntimeError> {
        let (contracts, slots) = self.operands(&[from, to])?;
        if contracts[0] != contracts[1] {
            return Err(RuntimeError::Copy {
                from: contracts[0],
                to: contracts[1],
            });
        }
        self.deliver(slots[0], slots[1]);
        Ok(())
    }

    /// Runs a collective among the ranks of `among`, from the first tensor of each pair to the second. All of
    /// them must run it, on tensors of the same types and sizes. Several pairs are run as one, which costs
    /// less than one after another.
    ///
    /// Of `n` ranks, an all-reduce keeps the number of elements, an all-gather makes `n` times as many, a
    /// reduce-scatter leaves an `n`th, and an all-to-all keeps them, in `n` parts. Only an all-reduce can have
    /// the same tensor as both.
    ///
    /// The collectives of a step run one at a time, in the order they are added, whichever ranks they are
    /// among: NCCL can hang otherwise. Other operations run beside them where nothing makes them wait.
    ///
    /// In a loop, a collective that NCCL calls the host for, as it does where it reaches another machine, has the loop
    /// written out where its turns are counted, and turned by the host where its data decides them.
    pub fn collective(
        &mut self,
        among: &Communicator,
        kind: Kind,
        pairs: &[(Value, Value)],
    ) -> Result<(), RuntimeError> {
        let what = match kind {
            Kind::Permute(_) => "a permutation says who gets from whom: see `Step::permute`",
            Kind::RaggedAllToAll => "a ragged all-to-all says where each row lands: see `Step::ragged_all_to_all`",
            _ => "",
        };
        if !what.is_empty() {
            return Err(RuntimeError::Collective(what.into()));
        }
        self.exchange(among, kind, Vec::new(), pairs, Vec::new())
    }

    /// Has each rank of `among` get a tensor of another: the one at place `i` gets what the one at place `from[i]` has,
    /// which may be itself, or zeros where that is `None`. No rank gives to two.
    ///
    /// For each pair, a rank's first tensor is what it gives and the second where it gets the other's. All else is as
    /// for [`collective`](Self::collective): every rank of `among` must run it, those too that neither give nor get.
    fn validate_permute_from(from: &[Option<usize>], ranks: usize) -> Result<(), RuntimeError> {
        let mut givers: Vec<usize> = from.iter().copied().flatten().collect();
        givers.sort_unstable();
        let once = givers.windows(2).all(|pair| pair[0] != pair[1]);
        if from.len() != ranks || givers.last().is_some_and(|&last| last >= ranks) || !once {
            let what = format!("{from:?} does not say whom each of {ranks} ranks gets from");
            return Err(RuntimeError::Collective(what));
        }
        Ok(())
    }

    pub fn permute(
        &mut self,
        among: &Communicator,
        from: &[Option<usize>],
        pairs: &[(Value, Value)],
    ) -> Result<(), RuntimeError> {
        let ranks = among.ranks().len();
        Self::validate_permute_from(from, ranks)?;
        let places = from.iter().map(|from| from.unwrap_or(ranks)).collect();
        self.exchange(among, Kind::Permute(0), places, pairs, Vec::new())?;
        if from[among.own()].is_none() {
            for &(_, to) in pairs {
                self.zero(to)?;
            }
        }
        Ok(())
    }

    /// Direct NVLink point-to-point permutation between two `rime_ragged_barrier` rendezvous,
    /// avoiding NCCL capture and keeping dynamic loops device-resident.
    pub fn peer_permute(
        &mut self,
        among: &Communicator,
        from: &[Option<usize>],
        pairs: &[(Value, Value)],
    ) -> Result<(), RuntimeError> {
        let ranks = among.ranks().len();
        Self::validate_permute_from(from, ranks)?;
        if pairs.is_empty() {
            return Ok(());
        }
        let own = among.own();
        let dest = from.iter().position(|&src| src == Some(own)).map(|i| i as u32);
        let mut pieces = Vec::with_capacity(pairs.len());
        for &(given, got) in pairs {
            let (_, slots) = self.operands(&[given, got])?;
            let (operand, received) = (slots[0], slots[1]);
            let bytes = self.slots[operand].bytes;
            if bytes != self.slots[received].bytes {
                return Err(RuntimeError::Collective(format!(
                    "peer permute source ({bytes} B) and destination ({} B) differ",
                    self.slots[received].bytes
                )));
            }
            pieces.push(Piece { operand, route: Route::Permute { dest, bytes }, received });
        }
        let pairs_slots = pieces.iter().map(|p| (p.operand, p.received));
        let mut accesses = rime_graph::placement::distribution(pairs_slots, self.network());
        if pieces.iter().any(|p| self.needs_staging(p.received)) {
            crate::graph::apart_writes(&accesses, |slot| Slot::range(&self.slots, slot))?;
        }
        let mut copies = Vec::new();
        for piece in &mut pieces {
            let to = piece.received;
            piece.received = self.receiver(to);
            if piece.received != to {
                copies.push((piece.received, to));
            }
        }
        if !copies.is_empty() {
            let pairs_slots = pieces.iter().map(|p| (p.operand, p.received));
            accesses = rime_graph::placement::distribution(pairs_slots, self.network());
        }
        let places: Vec<usize> = from.iter().map(|giver| giver.unwrap_or(ranks)).collect();
        self.push(accesses, Action::Send { pieces, among: Some(among.clone()), from: places });
        for (src, dst) in copies {
            self.deliver(src, dst);
        }
        if from[own].is_none() {
            for &(_, to) in pairs {
                self.zero(to)?;
            }
        }
        Ok(())
    }

    /// Direct NVLink pull-reduction (`AllReduce` or `ReduceScatter` with `Sum`, `Max`, or `Min`)
    /// over `F32`, `Bf16`, `F16`, `S32`, or `U32` tensors between two `rime_ragged_barrier`
    /// rendezvous. Each rank publishes its fixed source buffer and pulls peers directly over P2P
    /// in fixed deterministic rank order with FP32 accumulation for 16-bit floats.
    pub fn peer_reduce(
        &mut self,
        among: &Communicator,
        kind: Kind,
        pairs: impl IntoIterator<Item = (Value, Value)>,
    ) -> Result<(), RuntimeError> {
        let (op, scatter) = PeerReduceDesc::parse_kind(kind)?;
        let ranks = among.ranks().len() as u64;
        let own = among.own() as u64;
        let raw_pairs: Vec<(Value, Value)> = pairs.into_iter().collect();
        if raw_pairs.is_empty() {
            return Ok(());
        }
        let mut resolved = Vec::with_capacity(raw_pairs.len());
        for (from_v, to_v) in raw_pairs {
            let (contracts, slots) = self.operands(&[from_v, to_v])?;
            let (from, to) = (slots[0], slots[1]);
            let dtype = contracts[0].dtype;
            let desc = PeerReduceDesc::new(op, scatter, dtype)?;
            let (_, count) = elements(kind, ranks, contracts[0], contracts[1])?;
            self.require_alignment(from, dtype)?;
            self.require_alignment(to, dtype)?;
            let out_bytes = count
                .checked_mul(desc.element_bytes())
                .ok_or_else(|| RuntimeError::Collective("peer_reduce output byte overflow".into()))?;
            let slice_offset = if desc.scatter {
                own.checked_mul(out_bytes)
                    .ok_or_else(|| RuntimeError::Collective("peer_reduce slice offset overflow".into()))?
            } else {
                0
            };
            resolved.push((from, to, desc, count, slice_offset));
        }
        // Check that logical outputs never alias each other; inputs overlapping any output or
        // needing fixed peer addresses are staged into fresh workspace before the rendezvous so
        // every peer's published source stays strictly read-only between entry and exit barriers.
        let logical_writes: Vec<Access> = resolved.iter().map(|&(_, to, ..)| write(to)).collect();
        crate::graph::apart_writes(&logical_writes, |slot| Slot::range(&self.slots, slot))?;
        let out_ranges: Vec<(Option<usize>, (u64, u64))> =
            resolved.iter().map(|&(_, to, ..)| Slot::range(&self.slots, to)).collect();
        let mut pieces = Vec::with_capacity(resolved.len());
        let mut access_pairs = Vec::with_capacity(resolved.len());
        for (from, to, desc, count, slice_offset) in resolved {
            let (fr, (fa, fb)) = Slot::range(&self.slots, from);
            let overlaps_out = out_ranges
                .iter()
                .any(|&(or, (oa, ob))| fr == or && rime_graph::overlap(fa, fb, oa, ob));
            let published = if self.needs_staging(from) || overlaps_out {
                let staged = self.place(self.slots[from].bytes);
                self.deliver(from, staged);
                staged
            } else {
                from
            };
            access_pairs.push((published, to));
            pieces.push(Piece {
                operand: published,
                route: Route::Reduce { desc, count, slice_offset, output: to },
                received: published,
            });
        }
        let accesses = rime_graph::placement::distribution(access_pairs, self.network());
        self.push(accesses, Action::Send { pieces, among: Some(among.clone()), from: Vec::new() });
        Ok(())
    }

    /// Adds a collective, which also waits for the operations before it that have the accesses `after`.
    /// What every collective writes, to keep them in order: devices that wait in each for the others must all come to
    /// them in one order.
    fn stream_token(&mut self, is_network: bool) -> usize {
        let existing = if is_network { self.network } else { self.compute };
        if let Some(id) = existing {
            return id;
        }
        self.slots.push(Slot {
            bytes: 0,
            least: 0,
            tensor: None,
            argument: None,
            dynamic_slot: DynamicSlot::None,
            frame: self.id(),
            within: None,
        });
        let id = self.slots.len() - 1;
        if is_network {
            self.network = Some(id);
        } else {
            self.compute = Some(id);
        }
        id
    }

    fn network(&mut self) -> usize {
        self.stream_token(true)
    }

    fn compute(&mut self) -> usize {
        self.stream_token(false)
    }

    fn exchange(
        &mut self,
        among: &Communicator,
        kind: Kind,
        from: Vec<usize>,
        pairs: &[(Value, Value)],
        after: Vec<Access>,
    ) -> Result<(), RuntimeError> {
        if pairs.is_empty() {
            return Ok(());
        }
        let ranks = among.ranks().len() as u64;
        let own = among.own();
        // A rank of a permutation may have nothing to give, or nothing to get.
        let gives = from.is_empty() || from.contains(&own);
        let gets = from.get(own).is_none_or(|&giver| giver < from.len());
        let mut accesses = Vec::new();
        let mut exchanged: Vec<Pair> = Vec::new();
        for &(given, got) in pairs {
            let (contracts, slots) = self.operands(&[given, got])?;
            let (from, to) = (slots[0], slots[1]);
            if self.is_argument(from) || self.is_argument(to) {
                // NCCL is given their addresses when the graph is made.
                return Err(RuntimeError::ArgumentIn("a tensor of a collective"));
            }
            let (element, count) = elements(kind, ranks, contracts[0], contracts[1])?;
            let same = Slot::range(&self.slots, from) == Slot::range(&self.slots, to);
            let in_place = same && matches!(kind, Kind::AllReduce(_));
            // Whether this rank uses them or not, so that all ranks refuse the same.
            let used = |slot| {
                let span = Slot::range(&self.slots, slot);
                exchanged.iter().any(|pair| [pair.from, pair.to].iter().any(|&prior| Slot::range(&self.slots, prior) == span))
            };
            if used(from) || used(to) || (same && !in_place) {
                let what = "its tensors must all be different, but for an all-reduce's own two";
                return Err(RuntimeError::Collective(what.into()));
            }
            if in_place {
                accesses.push(update(to));
            } else {
                accesses.extend(gives.then(|| read(from)));
                accesses.extend(gets.then(|| write(to)));
            }
            exchanged.push(Pair {
                from,
                to,
                element,
                count,
                shape: contracts[0],
            });
        }
        accesses.push(write(self.network()));
        accesses.extend(after);
        let among = among.clone();
        self.push(
            accesses,
            Action::Collective {
                among,
                kind,
                from,
                pairs: exchanged,
            },
        );
        Ok(())
    }

    /// All-reduce one signed or unsigned decision word by maximum.
    /// The same two peer rendezvous as a gather separate successive
    /// rounds. The agreed word can control a device loop even when
    /// capturing NCCL would put host nodes inside that loop.
    pub fn word_maximum(&mut self, among: &Communicator, from: Value, to: Value) -> Result<(), RuntimeError> {
        let (types, slots) = self.operands(&[from, to])?;
        if types[0] != types[1] || types[0].checked_numel() != Some(1)
            || !matches!(types[0].dtype, BufferDType::S32 | BufferDType::U32)
        {
            return Err(RuntimeError::Collective("a peer maximum requires one 32-bit integer per rank".into()));
        }
        self.require_alignment(slots[1], types[1].dtype)?;
        let network = self.network();
        let received = self.place(among.ranks().len() as u64 * size_of::<u32>() as u64);
        let route = Route::Maximum { result: slots[1], signed: types[0].dtype == BufferDType::S32 };
        let pieces = vec![Piece { operand: slots[0], route, received }];
        let same = Slot::range(&self.slots, slots[0]) == Slot::range(&self.slots, slots[1]);
        let input = if same { slots[1] } else { slots[0] };
        let accesses = rime_graph::placement::word_maximum(input, slots[1], received, network);
        self.push(accesses, Action::Send { among: Some(among.clone()), pieces, from: Vec::new() });
        Ok(())
    }

    /// Write a gather or an all-to-all from a replay's binding directly
    /// into peer workspace. All ranks must have mutual peer access.
    /// All pairs can issue in parallel, so no destination can overlap
    /// another operand or destination. They share one pair of barriers.
    pub fn distribute(
        &mut self,
        among: &Communicator,
        kind: Kind,
        pairs: impl IntoIterator<Item = (Value, Value)>,
    ) -> Result<(), RuntimeError> {
        let ranks = among.ranks().len() as u64;
        let mut pieces = Vec::new();
        for (from, to) in pairs {
            let (_, slots) = self.operands(&[from, to])?;
            let (operand, received) = (slots[0], slots[1]);
            let input = self.slots[operand].bytes;
            let bytes = match kind {
                Kind::AllGather => input,
                Kind::AllToAll if input.is_multiple_of(ranks) => input / ranks,
                _ => return Err(RuntimeError::Collective(format!("{kind:?} cannot distribute {input} bytes evenly"))),
            };
            let output = self.slots[received].bytes;
            if bytes.checked_mul(ranks) != Some(output) {
                return Err(RuntimeError::Collective(format!("{ranks} pieces of {bytes} bytes do not fill {output} bytes")));
            }
            pieces.push(Piece { operand, route: Route::Uniform { kind, bytes }, received });
        }
        if pieces.is_empty() { return Ok(()); }
        // The physical staging buffers will be disjoint even if the caller
        // asked for overlapping results. Check logical spans first. Distinct
        // argument roots are checked against each other at every binding.
        let pairs = pieces.iter().map(|piece| (piece.operand, piece.received));
        let mut accesses = rime_graph::placement::distribution(pairs, self.network());
        if pieces.iter().any(|piece| self.needs_staging(piece.received)) {
            crate::graph::apart_writes(&accesses, |slot| Slot::range(&self.slots, slot))?;
        }
        let mut copies = Vec::new();
        for piece in &mut pieces {
            let to = piece.received;
            piece.received = self.receiver(to);
            if piece.received != to { copies.push((piece.received, to)); }
        }
        if !copies.is_empty() {
            let pairs = pieces.iter().map(|piece| (piece.operand, piece.received));
            accesses = rime_graph::placement::distribution(pairs, self.network());
        }
        self.push(accesses, Action::Send { pieces, among: Some(among.clone()), from: Vec::new() });
        for (from, to) in copies { self.deliver(from, to); }
        Ok(())
    }

    /// Peer addresses must remain fixed, with a known mapping. Caller
    /// allocations can move or belong to a pool the runtime cannot grant.
    fn needs_staging(&self, slot: usize) -> bool {
        let root = &self.slots[Slot::root(&self.slots, slot)];
        root.argument.is_some() || root.tensor.as_ref().is_some_and(|t| t.pool.is_none() && !t.portable)
    }

    fn receiver(&mut self, slot: usize) -> usize {
        if self.needs_staging(slot) {
            self.place(self.slots[slot].bytes)
        } else {
            slot
        }
    }

    /// Typed consumers of byte views impose their requirement on
    /// the root allocation, including at every later relocation.
    fn require_alignment(&mut self, slot: usize, dtype: BufferDType) -> Result<(), RuntimeError> {
        let (root, at) = self.slots[slot].within.unwrap_or((slot, 0));
        self.slots[root].check_view(at, dtype)?;
        if let Some((_, need)) = &mut self.slots[root].argument
            && need.element_bytes() < dtype.element_bytes()
        {
            *need = dtype;
        }
        Ok(())
    }

    fn deliver(&mut self, from: usize, to: usize) {
        if from != to {
            self.push(vec![read(from), write(to)], Action::Copy { from, to });
        }
    }

    /// Has each rank of `among` (this one alone where `None`) send rows of its operand to the ranks they are for, as
    /// StableHLO's `ragged_all_to_all` does. Of `p` ranks, each has `n` updates for each, `p * n` of each of the three
    /// `offsets`; update `i` is for the rank at place `i / n` of `among`, whose result gets the update's `send_sizes[i]`
    /// rows from `input_offsets[i]` of the operand at row `output_offsets[i]`. Its result is `output` where no rows land.
    /// An update that would reach past the operand or the result, or that has a negative number, moves nothing.
    ///
    /// Each rank's device writes the rows into the memory of the others', which it must reach, as GPUs of one machine
    /// on NVLink or PCI Express do: [`Gpu::compile_among`](crate::Gpu::compile_among) finds where each rank's is, and is
    /// refused where a device cannot reach another's. The ranks' devices wait for each other before and after the
    /// writes, through counts in each other's memory and with no host or NCCL, which keeps a rank's result from being
    /// written before it is ready, and from being read before all have written it, in a loop too. All ranks must run
    /// it, on tensors of the same sizes.
    pub fn ragged_all_to_all(&mut self, among: Option<&Communicator>, ragged: Ragged) -> Result<(), RuntimeError> {
        self.indexed(among, 1, ragged)
    }

    /// The receive side of a staged ragged all-to-all. The operand is
    /// an all-gather of equally sized sources. The three descriptor
    /// arrays arrived by all-to-all, in that same sender order.
    pub fn land_rows(&mut self, sources: u32, ragged: Ragged) -> Result<(), RuntimeError> {
        self.indexed(None, u64::from(sources), ragged)
    }

    fn indexed(&mut self, among: Option<&Communicator>, sources: u64, ragged: Ragged) -> Result<(), RuntimeError> {
        let Ragged { operand, output, offsets, indices, result, row_bytes } = ragged;
        let (contracts, slots) = self.operands(&[operand, output, offsets[0], offsets[1], offsets[2], result])?;
        let ranks = among.map_or(sources, |among| among.ranks().len() as u64);
        let bytes = |nth: usize| contracts[nth].checked_byte_len().unwrap_or(0);
        // Its bytes' logarithm, and whether it has no sign.
        let kind = |index: &Index| {
            let log = [1, 2, 4, 8].iter().position(|bytes| *bytes == index.bytes)?;
            Some(log as u32 | u32::from(!index.signed) << 2)
        };
        let kinds: Option<Vec<u32>> = indices.iter().map(kind).collect();
        let updates = bytes(2).checked_div(u64::from(indices[0].bytes)).filter(|n| {
            *n > 0 && n.is_multiple_of(ranks) && (2..5).zip(&indices).all(|(nth, index)| {
                n.checked_mul(u64::from(index.bytes)) == Some(bytes(nth))
            })
        });
        let fits = row_bytes > 0 && sources > 0 && bytes(0).is_multiple_of(row_bytes)
            && (bytes(0) / row_bytes).is_multiple_of(sources) && bytes(1) == bytes(5)
            && bytes(1).is_multiple_of(row_bytes);
        let (Some(kinds), Some(updates), true) = (kinds, updates, fits) else {
            let what = format!(
                "a ragged all-to-all among {ranks} ranks of these tensors, rows of {row_bytes} bytes, indices \
                 {indices:?}: {contracts:?}"
            );
            return Err(RuntimeError::Collective(what));
        };
        // A block of threads each, as many as a grid has along its first dimension.
        let Some(updates) = u32::try_from(updates).ok().filter(|n| i32::try_from(*n).is_ok()) else {
            let what = format!("{updates} updates of a ragged all-to-all, a block of threads each");
            return Err(RuntimeError::Collective(what));
        };
        // Offsets are often byte views at the plugin boundary. Their
        // consumer loads typed integers, including after a relocation.
        for (&slot, &kind) in slots[2..5].iter().zip(&kinds) {
            let dtype = [BufferDType::U8, BufferDType::U16, BufferDType::U32, BufferDType::U64][(kind & 3) as usize];
            self.require_alignment(slot, dtype)?;
        }
        // Remote ranks write directly into a peer-published fixed address, so multi-rank sends
        // stage into runtime-owned memory when `result` can relocate. Local sends (`among.is_none()`,
        // including `land_rows` and single-rank `ragged_all_to_all`) patch `result` directly on
        // every replay and write straight into `slots[5]`.
        let received = if among.is_some() { self.receiver(slots[5]) } else { slots[5] };
        self.deliver(slots[1], received);
        let mut accesses = vec![read(slots[0]), read(slots[2]), read(slots[3]), read(slots[4]), update(received)];
        // Its devices wait for each other, as in a collective, so it comes in their order.
        if among.is_some() {
            accesses.push(write(self.network()));
        }
        let source_rows = bytes(0) / row_bytes / sources;
        let route = Route::Indexed {
            offsets: [slots[2], slots[3], slots[4]],
            kinds: kinds[0] | kinds[1] << 3 | kinds[2] << 6,
            updates,
            per_peer: updates / ranks as u32,
            row_bytes,
            source_stride: if sources == 1 { 0 } else { source_rows },
            rows: [source_rows, bytes(5) / row_bytes],
        };
        let pieces = vec![Piece { operand: slots[0], received, route }];
        self.push(accesses, Action::Send { pieces, among: among.cloned(), from: Vec::new() });
        self.deliver(received, slots[5]);
        Ok(())
    }

    /// Emit a choice as a sequence of device-side `CU_GRAPH_COND_TYPE_IF` branches. A slot written
    /// completely in every arm is initialized when the last arm is over.
    /// No bytes are cleared before taking the chosen arm.
    ///
    /// # Safety
    /// The caller must ensure that exactly one of these arms runs.
    pub unsafe fn alternatives(
        &mut self,
        arms: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        let first = self.innermost().nodes.len();
        arms(self)?;
        let frame = self.frames.last_mut().expect("a step has a frame");
        let mut definite = Vec::new();
        let mut last = None;
        for node in &mut frame.nodes[first..] {
            match &mut node.action {
                Action::Test { .. } => continue,
                Action::Loop { until, body, .. } => {
                    match *until {
                        Until::Zero(flag) => *until = Until::OnceIf(flag),
                        Until::OnceIf(_) => {}
                        Until::Turns(_) | Until::DynamicCount { .. } => return Err(RuntimeError::OutOfScope),
                    }
                    definite.push(outside(body, &self.slots, true));
                    last = Some(node);
                }
                _ => return Err(RuntimeError::OutOfScope),
            }
        }
        let last = last.ok_or(RuntimeError::OutOfScope)?;
        rime_graph::placement::alternatives(&definite, last.initialization_mut());
        Ok(())
    }

    /// Runs what `body` adds `count` times over, without the host.
    pub fn repeat(
        &mut self,
        count: u32,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        if count == 0 {
            return Ok(());
        }
        let condition = self.place(0);
        let counter = self.place(size_of::<u32>() as u64);
        let advance = |step: &mut Self| {
            let action = Action::Count {
                condition,
                counter,
                limit: count,
            };
            step.push(vec![write(condition), update(counter)], action);
        };
        let start = |step: &mut Self| {
            // One below zero, so that the first count makes it no turns taken, and more to take.
            let action = Action::Fill {
                slot: counter,
                byte: 0xff,
                span: None,
            };
            step.push(vec![write(counter)], action);
            advance(step);
        };
        self.add_loop(condition, Until::Turns(count), start, body, advance)
    }

    /// Runs `body` on device while fewer turns than `*limit` (a `U32[1]`, such as a [`Self::dynamic_work_field`])
    /// have run and `*early_exit`, where given, is zero: one `CU_GRAPH_COND_TYPE_WHILE` node, which reads both again
    /// before every turn.
    pub fn repeat_dynamic_count(
        &mut self,
        limit: Value,
        early_exit: Option<Value>,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        let limit_slot = self.flag_slot(limit)?;
        let early_slot = early_exit.map(|v| self.flag_slot(v)).transpose()?;
        let condition = self.place(0);
        let counter = self.place(size_of::<u32>() as u64);
        let advance = |step: &mut Self| {
            let mut accesses = vec![write(condition), update(counter), read(limit_slot)];
            if let Some(es) = early_slot {
                accesses.push(read(es));
            }
            let action = Action::DynCount {
                condition,
                counter,
                limit: limit_slot,
                early_exit: early_slot,
            };
            step.push(accesses, action);
        };
        let start = |step: &mut Self| {
            // One below zero, so the first increment yields turn index 0 (< limit).
            step.push(
                vec![write(counter)],
                Action::Fill { slot: counter, byte: 0xff, span: None },
            );
            advance(step);
        };
        self.add_loop(
            condition,
            Until::DynamicCount { limit: limit_slot, early_exit: early_slot },
            start,
            body,
            advance,
        )
    }

    /// Begins assembling complete stacks across the next `1 + remaining` write-only in-place
    /// launches in this frame without an initial fill.
    ///
    /// # Safety
    /// For each `(value, remaining)`, the next `1 + remaining` launches touching `value` must
    /// overwrite every byte without reading incoming contents, and no other use may intervene.
    pub unsafe fn begin_assembling(&mut self, stacks: &[(Value, usize)]) -> Result<(), RuntimeError> {
        let (_, slots) = self.operands(&stacks.iter().map(|(v, _)| *v).collect::<Vec<_>>())?;
        let frame = self.innermost();
        frame.assembly.begin(slots.into_iter().zip(stacks.iter().map(|(_, n)| *n)));
        Ok(())
    }

    /// As [`Self::repeat`], assembling complete stacks with the named
    /// number of further in-place writes in this frame after the loop.
    /// This concerns the enclosing graph only. Each individual launch
    /// keeps the alias of its partially written result.
    ///
    /// # Safety
    /// The count must be positive. For each stack, the turns and its remaining writes must replace
    /// every byte without reading the incoming contents. No other use
    /// may intervene before the final write.
    pub unsafe fn repeat_assembling(
        &mut self,
        count: u32,
        stacks: &[(Value, usize)],
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        let (_, slots) = self.operands(&stacks.iter().map(|(v, _)| *v).collect::<Vec<_>>())?;
        self.repeat(count, body)?;
        let frame = self.innermost();
        let Some(node @ Node { action: Action::Loop { until: Until::Turns(_), .. }, .. }) = frame.nodes.last_mut()
        else { return Err(RuntimeError::OutOfScope) };
        frame.assembly.begin(slots.into_iter().zip(stacks.iter().map(|(_, n)| *n)));
        frame.assembly.apply(node.initialization_mut());
        Ok(())
    }

    fn flag_slot(&self, flag: Value) -> Result<usize, RuntimeError> {
        let (contracts, slots) = self.operands(&[flag])?;
        let (word, _) = contract(BufferDType::U32, &[1])?;
        if contracts[0] != word {
            return Err(RuntimeError::Copy {
                from: contracts[0],
                to: word,
            });
        }
        Ok(slots[0])
    }

    fn capture_frame(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<Frame, RuntimeError> {
        let frame = Frame::new();
        let open = OpenLoop {
            frame: frame.id,
            depth: self.frames.len(),
            step: self,
        };
        open.step.frames.push(frame);
        body(open.step)?;
        if open.step.frames.last().map(|last| last.id) != Some(open.frame) {
            return Err(RuntimeError::OutOfScope);
        }
        let built = open
            .step
            .frames
            .pop()
            .expect("the frame is open until `open` is dropped");
        drop(open);
        Ok(built)
    }

    fn add_flag_loop(
        &mut self,
        flag: Value,
        once: bool,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        let flag = self.flag_slot(flag)?;
        let condition = self.place(0);
        let test = |step: &mut Self| {
            step.push(
                vec![read(flag), write(condition)],
                Action::Test { condition, flag },
            );
        };
        let until = if once { Until::OnceIf(flag) } else { Until::Zero(flag) };
        self.add_loop(condition, until, test, body, |step| {
            if !once {
                test(step);
            }
        })
    }

    /// Runs what `body` adds while `flag`, a `U32[1]`, is not zero, without the host. It is looked at
    /// before each turn, the first included, so `body` may run no times.
    pub fn repeat_while(
        &mut self,
        flag: Value,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        self.add_flag_loop(flag, false, body)
    }

    /// Runs `body` once on device via `CU_GRAPH_COND_TYPE_IF` (`size = 1`) if `flag`, a `U32[1]`,
    /// is non-zero, without the host and with no trailing re-test kernel.
    pub fn if_nonzero(
        &mut self,
        flag: Value,
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        self.add_flag_loop(flag, true, body)
    }

    /// Runs `when_nonzero` if `flag` (`U32[1]`) is non-zero or `when_zero` otherwise inside a
    /// single device-side `CU_GRAPH_COND_TYPE_IF` (`size = 2`) node. A slot definitely written in
    /// both arms is initialized when the node completes.
    pub fn if_else(
        &mut self,
        flag: Value,
        when_nonzero: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
        when_zero: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        let flag = self.flag_slot(flag)?;
        let then_body = self.capture_frame(when_nonzero)?;
        let else_body = self.capture_frame(when_zero)?;
        let condition = self.place(0);
        let mut accesses = outside(&then_body, &self.slots, false);
        accesses.extend(outside(&else_body, &self.slots, false));
        let definite = [
            outside(&then_body, &self.slots, true),
            outside(&else_body, &self.slots, true),
        ];
        rime_graph::placement::alternatives(&definite, &mut accesses);
        accesses.push(read(condition));
        self.push(vec![read(flag), write(condition)], Action::Test { condition, flag });
        self.push(
            accesses,
            Action::Conditional {
                condition,
                selector: flag,
                kind: ConditionalKind::IfElse,
                bodies: vec![then_body, else_body],
            },
        );
        Ok(())
    }

    fn add_switch(
        &mut self,
        index: Value,
        arms: &mut [SwitchArm<'_>],
        exhaustive: bool,
    ) -> Result<(), RuntimeError> {
        if crate::runtime_abi::validate_conditional_arm_count(true, arms.len()).is_none() {
            return Err(RuntimeError::OutOfScope);
        }
        let selector = self.flag_slot(index)?;
        let mut bodies = Vec::with_capacity(arms.len());
        let mut accesses = Vec::new();
        let mut definite = Vec::with_capacity(if exhaustive { arms.len() } else { 0 });
        for arm in arms {
            let body = self.capture_frame(|step| arm(step))?;
            accesses.extend(outside(&body, &self.slots, false));
            if exhaustive {
                definite.push(outside(&body, &self.slots, true));
            }
            bodies.push(body);
        }
        if exhaustive {
            rime_graph::placement::alternatives(&definite, &mut accesses);
        }
        let condition = self.place(0);
        accesses.push(read(condition));
        self.push(
            vec![read(selector), write(condition)],
            Action::Test { condition, flag: selector },
        );
        self.push(
            accesses,
            Action::Conditional {
                condition,
                selector,
                kind: ConditionalKind::Switch,
                bodies,
            },
        );
        Ok(())
    }

    /// Dispatches `arms[index]` on device inside a single `CU_GRAPH_COND_TYPE_SWITCH` node
    /// (`index` is a `U32[1]`; out-of-range values `>= arms.len()` execute no arm).
    pub fn switch(
        &mut self,
        index: Value,
        arms: &mut [SwitchArm<'_>],
    ) -> Result<(), RuntimeError> {
        self.add_switch(index, arms, false)
    }

    /// Dispatches `arms[index]` on device inside a single `CU_GRAPH_COND_TYPE_SWITCH` node where
    /// the caller proves `index < arms.len()` on every run so a slot definitely written in every
    /// arm is treated as initialized after the node completes.
    ///
    /// # Safety
    ///
    /// On every run, the `U32[1]` word in `index` must be strictly less than `arms.len()`.
    pub unsafe fn switch_exhaustive(
        &mut self,
        index: Value,
        arms: &mut [SwitchArm<'_>],
    ) -> Result<(), RuntimeError> {
        self.add_switch(index, arms, true)
    }

    /// Adds what `start` adds, then a loop of what `body` and `decide` add. `start` and `decide` set
    /// `condition`. Where `body` fails or panics, nothing is added.
    fn add_loop(
        &mut self,
        condition: usize,
        until: Until,
        start: impl FnOnce(&mut Self),
        body: impl FnOnce(&mut Self) -> Result<(), RuntimeError>,
        decide: impl FnOnce(&mut Self),
    ) -> Result<(), RuntimeError> {
        let body = self.capture_frame(|step| {
            body(step)?;
            decide(step);
            Ok(())
        })?;
        // A counted loop takes at least one turn.
        let runs = matches!(until, Until::Turns(_));
        let mut accesses = outside(&body, &self.slots, runs);
        // Every loop/conditional depends on its pre-node `Action::Count`/`Action::Test` setting
        // `condition` (critical for `Until::OnceIf`, which has no in-body `Action::Test`).
        if !accesses.iter().any(|a| a.tensor == condition) {
            accesses.push(read(condition));
        }
        start(self);
        self.push(
            accesses,
            Action::Loop {
                condition,
                until,
                body,
            },
        );
        Ok(())
    }

    /// The tensors, the one that stands for the network, and the operations, once no loop is being written.
    pub(crate) fn finish(self) -> Result<(Vec<Slot>, Option<usize>, Frame), RuntimeError> {
        let Self {
            slots,
            network,
            mut frames,
            ..
        } = self;
        match (frames.pop(), frames.is_empty()) {
            (Some(frame), true) => Ok((slots, network, frame)),
            _ => Err(RuntimeError::UnfinishedLoop),
        }
    }

    /// Memory of the innermost frame for the plan to place.
    fn place(&mut self, bytes: u64) -> usize {
        let frame = self.innermost().id;
        self.slots.push(Slot {
            bytes,
            least: bytes,
            tensor: None,
            argument: None,
            dynamic_slot: DynamicSlot::None,
            frame,
            within: None,
        });
        self.slots.len() - 1
    }

    fn last_value(&self, contract: BufferContract) -> Value {
        Value {
            step: self.id(),
            slot: self.slots.len() - 1,
            contract,
        }
    }

    fn is_argument(&self, slot: usize) -> bool {
        Slot::argument_root(&self.slots, slot).is_some()
    }

    fn innermost(&mut self) -> &mut Frame {
        self.frames
            .last_mut()
            .expect("a step's own frame is never taken")
    }

    fn push(&mut self, mut accesses: Vec<Access>, action: Action) {
        if self.serial_compute
            && matches!(
                action,
                Action::Launch { .. }
                    | Action::Fill { .. }
                    | Action::Copy { .. }
                    | Action::Send { among: None, .. }
                    | Action::External { .. }
            )
        {
            accesses.push(write(self.compute()));
        }
        let frame = self.frames.last().expect("a step has a frame");
        if !frame.barriers.is_empty() {
            let tokens = accesses.iter().filter_map(|access| {
                frame.barriers.get(&Slot::root(&self.slots, access.tensor)).copied()
            });
            let mut tokens: Vec<_> = tokens.collect();
            tokens.sort_unstable();
            tokens.dedup();
            accesses.extend(tokens.into_iter().map(read));
        }
        let initialization = if frame.assembly.is_empty() {
            None
        } else {
            let mut summary = match action {
                Action::Launch { .. } | Action::Fill { .. } => of_whole(&accesses, &self.slots),
                _ => accesses.clone(),
            };
            self.innermost().assembly.apply(&mut summary);
            Some(summary)
        };
        self.innermost().nodes.push(Node { accesses, initialization, action });
    }

    /// The shapes and slots of `values`, each of which must be of this step and still in scope.
    fn operands(
        &self,
        values: &[Value],
    ) -> Result<(Vec<BufferContract>, Vec<usize>), RuntimeError> {
        let operand = |value: &Value| {
            let slot = self
                .slots
                .get(value.slot)
                .filter(|_| value.step == self.id());
            let open = |slot: &&Slot| self.frames.iter().any(|frame| frame.id == slot.frame);
            if slot.filter(open).is_none() {
                return Err(RuntimeError::OutOfScope);
            }
            Ok((value.contract, value.slot))
        };
        values.iter().map(operand).collect()
    }
}

/// A loop being written in `step`. Dropping this closes it, whether its body returned or panicked.
struct OpenLoop<'a> {
    step: &'a mut Step,
    /// Its frame, and how many are around it.
    frame: u64,
    depth: usize,
}

impl Drop for OpenLoop<'_> {
    fn drop(&mut self) {
        if self.step.frames.get(self.depth).map(|frame| frame.id) == Some(self.frame) {
            self.step.frames.truncate(self.depth);
        }
    }
}

/// What a loop does with the slots outside it, over all its turns.
///
/// It uses what a slot held before where a turn reads the slot before it has surely written all of it. One
/// that may take no turns (`runs` false) may write what a turn writes, but surely writes nothing.
fn outside(body: &Frame, slots: &[Slot], runs: bool) -> Vec<Access> {
    let ops: Vec<_> = body.nodes.iter().map(|node| of_whole(node.for_placement(), slots)).collect();
    let external = |i: usize| slots[i].frame != body.id || slots[i].tensor.is_some();
    rime_graph::placement::outside(ops.iter().map(Vec::as_slice), external, runs)
}

/// The element type and count to ask NCCL for, to run `kind` among `ranks` ranks from one tensor to another.
fn elements(
    kind: Kind,
    ranks: u64,
    from: BufferContract,
    to: BufferContract,
) -> Result<(i32, u64), RuntimeError> {
    let size = |contract: BufferContract| -> u64 {
        contract.dims[..contract.rank as usize].iter().product()
    };
    let (dtype, had, got) = (from.dtype, size(from), size(to));
    let (fits, count) = match kind {
        Kind::AllReduce(_) | Kind::Permute(_) => (had == got, had),
        Kind::AllGather => (had.checked_mul(ranks) == Some(got), had),
        Kind::ReduceScatter(_) => (got.checked_mul(ranks) == Some(had), got),
        Kind::AllToAll => (had == got && had.is_multiple_of(ranks), had / ranks),
        Kind::RaggedAllToAll => (false, 0),
    };
    if dtype != to.dtype || !fits {
        let what = format!("{kind:?} among {ranks} ranks does not make {to:?} of {from:?}");
        return Err(RuntimeError::Collective(what));
    }
    match (nccl::element(dtype), kind) {
        (Some(element), _) => Ok((element, count)),
        // What is only moved can be moved as bytes, if each rank's part is whole bytes: some types have two
        // elements in one.
        (None, Kind::AllGather | Kind::AllToAll | Kind::Permute(_)) => {
            let part = contract(dtype, &[count]).map(|(_, bytes)| bytes as u64);
            let whole = if had < got { to } else { from };
            let ranks = if matches!(kind, Kind::Permute(_)) {
                1
            } else {
                ranks
            };
            part.ok()
                .filter(|part| part.checked_mul(ranks) == whole.checked_byte_len())
                .map(|part| (nccl::BYTE, part))
                .ok_or_else(|| {
                    let what = format!("{count} elements of {dtype:?} are not whole bytes");
                    RuntimeError::Collective(what)
                })
        }
        (None, _) => Err(RuntimeError::Collective(format!(
            "NCCL cannot reduce {dtype:?}"
        ))),
    }
}
