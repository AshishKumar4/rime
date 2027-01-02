//! A StableHLO module with its meaning worked out: every operation typed, its attributes and shapes checked, so
//! that whatever runs one can rely on them.
//!
//! What this crate does not know is kept as [`Op::Unknown`] by name, and a program that has any is refused as a
//! whole when it is compiled ([`crate::compile`]), with all of them listed.

mod dot;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use rime_xla::loops::Pass;

use crate::Error;
use crate::composed::{Algorithm, Convolution, Fourier, Maker, Norm, Places, Windows};
use crate::exchange::{Exchange, Kind, together};
use crate::flat::rename;
use crate::number::{Class, Element, Number};
use crate::read::{Attr, AttrId, BlockId, Malformed, Module, OpId, Type, TypeId, ValueId, field, module};
use crate::sharding::{Axis, Dim, Meshes, Sharding};

/// The extents of a tensor, and what it holds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub element: Element,
    pub dims: Vec<u64>,
}

impl Shape {
    /// Checks that a tensor like it can be in memory.
    fn check(&self) -> Result<(), Error> {
        let Self { element, dims } = self;
        let bytes = dims.iter().try_fold(element.bytes() as u64, |n, dim| n.checked_mul(*dim));
        if bytes.and_then(|bytes| isize::try_from(bytes).ok()).is_none() {
            return invalid(format!("a tensor of {dims:?} {element} is larger than memory can be"));
        }
        Ok(())
    }

    /// The number of elements. That it can be counted was checked when the program was read.
    pub fn count(&self) -> usize {
        if self.element == Element::Token { 0 } else { self.dims.iter().product::<u64>() as usize }
    }

    pub fn bytes(&self) -> usize {
        self.count() * self.element.bytes()
    }

    fn scalar(element: Element) -> Self {
        Self { element, dims: Vec::new() }
    }

    /// A token's, which orders what takes it after what made it and holds nothing: as JAX's runtime tokens are.
    pub fn token() -> Self {
        Self::scalar(Element::Token)
    }
}

/// One bounded-dynamic input dimension of `main`, supplied at execution time in `0..=bound`
/// while storage stays padded at `bound`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DynamicInput {
    pub param: usize,
    pub dim: usize,
    pub bound: u64,
}

/// One node in a shared typed-integer [`DimExpr`] DAG.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DimOp {
    /// Bounded-dynamic input extent `slot` (encoded as `S32`).
    Input(usize),
    /// Typed integer constant stored as sign/zero-extended bits in `i64`.
    Const { value: i64, element: Element },
    /// Symbolic parameter `idx` inside a callee function's dim DAG (substituted at call sites).
    Param(usize),
    /// Typed integer cast (truncates/extends to `element`).
    Convert { src: usize, element: Element },
    /// Typed binary integer op evaluated in `element`'s exact width and signedness.
    Binary { op: Binary, lhs: usize, rhs: usize, element: Element },
    /// Typed `Clamp(lo, x, hi)` in `element`.
    Clamp { lo: usize, x: usize, hi: usize, element: Element },
    /// Unsigned maximum of two non-negative extent expressions (used for CSE alias demand union).
    ExtentMax(usize, usize),
}

fn trunc_typed_int(val: i64, element: Element) -> i64 {
    match element {
        Element::S8 => i64::from(val as i8),
        Element::S16 => i64::from(val as i16),
        Element::S32 => i64::from(val as i32),
        Element::U8 => i64::from(val as u8),
        Element::U16 => i64::from(val as u16),
        Element::U32 => i64::from(val as u32),
        Element::S64 | Element::U64 => val,
        _ => val,
    }
}

fn eval_typed_binary(op: Binary, a: i64, b: i64, element: Element) -> i64 {
    let a = trunc_typed_int(a, element);
    let b = trunc_typed_int(b, element);
    if element.is_signed() {
        let raw = match op {
            Binary::Add => a.wrapping_add(b),
            Binary::Subtract => a.wrapping_sub(b),
            Binary::Multiply => a.wrapping_mul(b),
            Binary::Divide => if b == 0 { 0 } else { a.wrapping_div(b) },
            Binary::Minimum => a.min(b),
            Binary::Maximum => a.max(b),
            _ => 0,
        };
        trunc_typed_int(raw, element)
    } else {
        let (ua, ub) = (a as u64, b as u64);
        let raw = match op {
            Binary::Add => ua.wrapping_add(ub),
            Binary::Subtract => ua.wrapping_sub(ub),
            Binary::Multiply => ua.wrapping_mul(ub),
            Binary::Divide => ua.checked_div(ub).unwrap_or(0),
            Binary::Minimum => ua.min(ub),
            Binary::Maximum => ua.max(ub),
            _ => 0,
        };
        trunc_typed_int(raw as i64, element)
    }
}

/// Shared DAG of typed integer extent operations with linear `O(|nodes|)` host evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DimExpr {
    pub nodes: Vec<DimOp>,
    pub root: usize,
}

impl DimExpr {
    /// Returns the dynamic input slot if this expression is a direct reference to one dynamic input.
    pub fn as_input(&self) -> Option<usize> {
        match self.nodes.get(self.root) {
            Some(DimOp::Input(slot)) => Some(*slot),
            _ => None,
        }
    }

    /// Evaluates this extent DAG on the host against `dynamic_extents` using exact typed integer
    /// wrapping/truncating arithmetic matching device execution (stack-allocated for `<= 64` nodes).
    pub fn eval(&self, dynamic_extents: &[u32]) -> u64 {
        let mut stack = [0i64; 64];
        if self.nodes.len() <= stack.len() {
            return self.eval_into(dynamic_extents, &mut stack[..self.nodes.len()]);
        }
        let mut heap = vec![0i64; self.nodes.len()];
        self.eval_into(dynamic_extents, &mut heap)
    }

    /// Zero-allocation evaluation reusing caller-provided `scratch` storage for arbitrary DAG sizes.
    pub fn eval_with_scratch(&self, dynamic_extents: &[u32], scratch: &mut Vec<i64>) -> u64 {
        let mut stack = [0i64; 64];
        if self.nodes.len() <= stack.len() {
            return self.eval_into(dynamic_extents, &mut stack[..self.nodes.len()]);
        }
        if scratch.len() < self.nodes.len() {
            scratch.resize(self.nodes.len(), 0);
        }
        self.eval_into(dynamic_extents, &mut scratch[..self.nodes.len()])
    }

    fn eval_into(&self, dynamic_extents: &[u32], vals: &mut [i64]) -> u64 {
        for (i, op) in self.nodes.iter().enumerate() {
            vals[i] = match *op {
                DimOp::Input(slot) => i64::from(dynamic_extents.get(slot).copied().unwrap_or(0) as i32),
                DimOp::Const { value, element } => trunc_typed_int(value, element),
                DimOp::Param(_) => 0,
                DimOp::Convert { src, element } => trunc_typed_int(vals[src], element),
                DimOp::Binary { op, lhs, rhs, element } => eval_typed_binary(op, vals[lhs], vals[rhs], element),
                DimOp::Clamp { lo, x, hi, element } => {
                    let hi_lo = eval_typed_binary(Binary::Maximum, vals[x], vals[lo], element);
                    eval_typed_binary(Binary::Minimum, hi_lo, vals[hi], element)
                }
                DimOp::ExtentMax(a, b) => {
                    let ua = u64::try_from(vals[a]).unwrap_or(0);
                    let ub = u64::try_from(vals[b]).unwrap_or(0);
                    ua.max(ub) as i64
                }
            };
        }
        vals.get(self.root).copied().and_then(|v| u64::try_from(v).ok()).unwrap_or(0)
    }

    /// Merges two extent DAGs into a compacted DAG computing `max(a, b)` over non-negative extents.
    pub fn extent_max(a: &Self, b: &Self) -> Self {
        if a == b {
            return a.clone();
        }
        let mut nodes = Vec::with_capacity(a.nodes.len() + b.nodes.len() + 1);
        let mut intern: HashMap<DimOp, usize> = HashMap::new();
        let mut add = |op: DimOp| -> usize {
            if let Some(&id) = intern.get(&op) {
                id
            } else {
                let id = nodes.len();
                nodes.push(op.clone());
                intern.insert(op, id);
                id
            }
        };
        let remap = |dag: &Self, add: &mut dyn FnMut(DimOp) -> usize| -> usize {
            let mut map = vec![0usize; dag.nodes.len()];
            for (i, op) in dag.nodes.iter().enumerate() {
                let mapped = match *op {
                    DimOp::Input(s) => DimOp::Input(s),
                    DimOp::Const { value, element } => DimOp::Const { value, element },
                    DimOp::Param(p) => DimOp::Param(p),
                    DimOp::Convert { src, element } => DimOp::Convert { src: map[src], element },
                    DimOp::Binary { op, lhs, rhs, element } => {
                        DimOp::Binary { op, lhs: map[lhs], rhs: map[rhs], element }
                    }
                    DimOp::Clamp { lo, x, hi, element } => {
                        DimOp::Clamp { lo: map[lo], x: map[x], hi: map[hi], element }
                    }
                    DimOp::ExtentMax(x, y) => DimOp::ExtentMax(map[x], map[y]),
                };
                map[i] = add(mapped);
            }
            map[dag.root]
        };
        let ra = remap(a, &mut add);
        let rb = remap(b, &mut add);
        let root = if ra == rb { ra } else { add(DimOp::ExtentMax(ra, rb)) };
        Self { nodes, root }
    }
}

/// How a bounded-dynamic dimension of a `main` output is resolved at execution time.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum OutputDim {
    /// Host-evaluable from input `dynamic_extents` before launch (zero device sync).
    Host(DimExpr),
    /// Device-computed `S32` scalar appended as a hidden trailing `main` result at `result_idx`
    /// (for data-dependent dynamic sizes produced by `Case`/`If`/`While`).
    DeviceResult(usize),
}

/// The number of a value, in [`Program::values`].
pub type Value = usize;

#[derive(Clone, Debug)]
pub struct Program {
    pub name: String,
    /// The shape of each value.
    pub values: Vec<Shape>,
    pub functions: Vec<Function>,
    pub main: usize,
    pub bodies: Vec<Body>,
    pub replicas: u32,
    pub partitions: u32,
    /// Where values were made, of those the program says it of.
    pub origins: BTreeMap<Value, Origin>,
    /// Values produced by operations marked `mhlo.frontend_attributes = {rime_no_fusion = "1"}`
    /// (forced portable; excluded from native-kernel fusion and tensor-core absorption).
    pub no_fusion: BTreeSet<Value>,
    /// The bytes a second that each way of the links between devices along an axis carries, where the program says it
    /// (`rime.links`, by its meshes' names of axes), as its caller measured them.
    pub links: Vec<(Vec<u32>, f64)>,
    /// Bounded-dynamic input dimensions of `main`, in `(param, dim)` order.
    pub dynamic_inputs: Vec<DynamicInput>,
    /// Dynamic dimension resolvers per user `main` output (`output_dims[out][dim]`);
    /// empty when no `main` output carries a dynamic dimension.
    pub output_dims: Vec<Vec<Option<OutputDim>>>,
    /// Count of hidden trailing `S32` scalar results appended to `main` for `OutputDim::DeviceResult`.
    pub hidden_dim_outputs: usize,
    /// Values whose outermost dimension (`dim 0`) is bounded-dynamic with a host-evaluable extent,
    /// used to gate linear row-major `Loops` launches on `DynamicWorkHeader` stage tiles.
    pub dynamic_dim0: BTreeMap<Value, DimExpr>,
}

/// Where a value was made, as its program says: the name of the place (JAX's name stack), the file and line of its
/// source, and the names that `checkpoint_name` gave it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Origin {
    pub name: Option<String>,
    pub source: Option<(String, u64)>,
    pub names: Vec<String>,
}

/// Call-site remat provenance resolved from [`Program::origins`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RematState {
    Original,
    Recomputed,
    Missing,
}

impl Origin {
    /// Whether this origin's JAX name stack carries a `rematted_computation` scope token.
    /// Returns `None` when the location name was stripped.
    pub(crate) fn is_rematted(&self) -> Option<bool> {
        let name = self.name.as_deref()?;
        Some(
            name.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .any(|token| token == "rematted_computation"),
        )
    }

    /// Resolves a composite's origin from all replaced work-op origins (`products`), keeping a
    /// location `name` only when every replaced product resolves to the same known [`RematState`]
    /// (`Original` or `Recomputed`). Mixed or missing product provenance clears `name` to `None` so
    /// `model_flops` is omitted rather than guessed, while preserving `checkpoint_name` labels from
    /// `slot_origin` plus any eliminated `extra_labels`.
    pub(crate) fn resolve_products(
        products: impl IntoIterator<Item = Option<Self>>,
        slot_origin: Option<Self>,
        extra_labels: impl IntoIterator<Item = String>,
    ) -> Option<Self> {
        let mut name: Option<String> = None;
        let mut state: Option<RematState> = None;
        let mut uniform = true;
        let mut source: Option<(String, u64)> = None;
        let mut saw_any = false;
        for prod in products {
            saw_any = true;
            let remat = match prod.as_ref().and_then(Self::is_rematted) {
                Some(true) => RematState::Recomputed,
                Some(false) => RematState::Original,
                None => RematState::Missing,
            };
            if remat == RematState::Missing {
                uniform = false;
            } else if let Some(prev) = state {
                if prev != remat {
                    uniform = false;
                }
            } else {
                state = Some(remat);
                name = prod.as_ref().and_then(|p| p.name.clone());
            }
            if source.is_none() {
                source = prod.and_then(|p| p.source);
            }
        }
        if !saw_any {
            return slot_origin;
        }
        if !uniform {
            name = None;
        }
        let mut names = Vec::new();
        if let Some(slot) = slot_origin {
            if source.is_none() {
                source = slot.source;
            }
            for label in slot.names {
                if !names.contains(&label) {
                    names.push(label);
                }
            }
        }
        for label in extra_labels {
            if !names.contains(&label) {
                names.push(label);
            }
        }
        let merged = Self { name, source, names };
        (merged != Self::default()).then_some(merged)
    }
}

impl Program {
    /// Classifies remat provenance across `values` from `self.origins`: `Recomputed` if any value
    /// carries a `rematted_computation` scope token, `Original` if at least one carries a
    /// non-remat location name, and `Missing` if none carry a location name.
    pub(crate) fn remat_state(&self, values: impl IntoIterator<Item = Value>) -> RematState {
        let mut saw_name = false;
        for value in values {
            if let Some(is_remat) = self.origins.get(&value).and_then(Origin::is_rematted) {
                if is_remat {
                    return RematState::Recomputed;
                }
                saw_name = true;
            }
        }
        if saw_name { RematState::Original } else { RematState::Missing }
    }

    /// Whether `node` carries `mhlo.frontend_attributes = {rime_no_fusion = "1"}`.
    pub(crate) fn is_no_fusion(&self, node: &Node) -> bool {
        !self.no_fusion.is_empty() && node.results.iter().any(|v| self.no_fusion.contains(v))
    }
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub body: usize,
    pub params: Vec<Param>,
    /// How each result is split over devices, where that is said.
    pub results: Vec<Option<Sharding>>,
    /// The memory each result is in.
    pub spaces: Vec<Space>,
}

#[derive(Clone, Debug, Default)]
pub struct Param {
    /// The result that takes over its memory, if the caller lets go of it.
    pub alias: Option<usize>,
    /// Whether the caller lets go of its memory for whichever result of as many bytes takes it over, where it names
    /// none (JAX's `jax.buffer_donor`).
    pub donor: bool,
    pub sharding: Option<Sharding>,
    /// The memory it is in.
    pub space: Space,
}

/// Which memory of its device a tensor is in, as a frontend names it (JAX's memory kinds, `mhlo.memory_kind`): the
/// device's own, or the host's, pinned, which the device reaches as its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Space {
    #[default]
    Device,
    PinnedHost,
}

impl Space {
    pub const ALL: [Self; 2] = [Self::Device, Self::PinnedHost];

    /// Its name, as PJRT and JAX know it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::PinnedHost => "pinned_host",
        }
    }

    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|space| space.name() == name)
    }
}

/// Operations in order, with the values they start from and those they are for.
#[derive(Clone, Debug, Default)]
pub struct Body {
    pub args: Vec<Value>,
    pub nodes: Vec<Node>,
    pub results: Vec<Value>,
}

#[derive(Clone, Debug, Default)]
pub struct Node {
    pub op: Op,
    pub operands: Vec<Value>,
    pub results: Vec<Value>,
    /// What its bodies use of the values around it, each once.
    pub captures: Vec<Value>,
}

/// Elements in row-major order; one stands for all where `splat`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Literal {
    pub bytes: Vec<u8>,
    pub splat: bool,
}

/// Read-only PJRT execution inputs. Each named option has the same
/// name as its zero-operand StableHLO custom call. These lower to views
/// of the same submission's work header or descriptor table.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub enum WorkField {
    Rows,
    /// Per-update physical row, validated for exclusivity on each replay.
    Destinations(rime_graph::placement::CacheRows),
    DecodeSteps,
    LoopPasses,
    EarlyExit,
    BranchSelector,
    MoeCounts,
}

impl WorkField {
    pub(crate) fn parse(name: &str) -> Result<Option<Self>, Error> {
        Ok(Some(match name.strip_prefix("rime.dynamic_work.") {
            None => return Ok(None),
            Some("rows") => Self::Rows,
            Some("decode_steps") => Self::DecodeSteps,
            Some("loop_passes") => Self::LoopPasses,
            Some("early_exit") => Self::EarlyExit,
            Some("branch_selector") => Self::BranchSelector,
            Some("moe_counts") => Self::MoeCounts,
            Some(_) => return Err(Error::invalid(format!("unknown dynamic work field {name}"))),
        }))
    }

    pub fn accepts(self, shape: &Shape) -> bool {
        shape.element == Element::U32 && match self {
            Self::Rows => matches!(shape.dims.as_slice(), [n, 3] if *n > 0),
            Self::Destinations(_) => matches!(shape.dims.as_slice(), [n] if *n > 0),
            Self::MoeCounts => shape.dims == [2],
            _ => shape.dims.is_empty(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub enum Op {
    Constant(Literal),
    Iota { dim: usize },
    Unary(Unary),
    Binary(Binary),
    Compare(Compare),
    /// Of floats, where each has a place: what is no number before or after all others, by its sign, and zero below zero
    /// before the other.
    Order(Compare),
    Select,
    Clamp,
    /// The product of the first two and the third, rounded once.
    Fma,
    Convert,
    /// The same bits as another type of the same size.
    Bitcast,
    /// Little-endian byte reinterpretation between whole-byte types of different sizes,
    /// adding or dropping a trailing pack axis.
    BitcastBytes,
    /// Operand dimension `i` becomes dimension `dims[i]` of the result.
    Broadcast { dims: Vec<usize> },
    Reshape,
    /// Dimension `i` of the result is dimension `dims[i]` of the operand.
    Transpose { dims: Vec<usize> },
    Slice { start: Vec<u64>, stride: Vec<u64> },
    Concatenate { dim: usize },
    Pad { low: Vec<i64>, interior: Vec<u64> },
    Reverse { dims: Vec<usize> },
    /// The operand, then a start for each dimension.
    DynamicSlice,
    /// The operand, the update, then a start for each dimension.
    DynamicUpdateSlice,
    /// The operand, then where slices of it start.
    Gather(Gather),
    /// The operand, then where slices of it start, then what is put there.
    Scatter(Scatter),
    /// The operands, sorted together along a dimension: `body` says of one element of each and another of each, in pairs,
    /// whether the first come before. Those that are alike stay in their order.
    Sort { dim: usize, body: usize },
    /// One pass of a sort along the last dimension, in kernels: runs that are sorted become longer ones.
    Merge { body: usize, pass: Pass },
    Dot(Dot),
    /// A row-partitioned product with exclusive row offsets, or its weight gradient.
    Grouped(Grouped),
    /// The inputs, then a start value for each; `body` combines what is so far with one more of each.
    Reduce { dims: Vec<usize>, body: usize },
    While { condition: usize, body: usize },
    /// One body for each value of the operand; the last for all others too. An `if` has its false one first.
    Case { bodies: Vec<usize> },
    Call { function: usize },
    /// A call that may be computed another way by whoever knows `name`.
    Composite(Composite),
    /// Each result is the operand at its place.
    #[default]
    Same,
    /// The same values, with their producers and consumers optimized separately.
    Barrier,
    /// The operand, kept in this memory: as `annotate_device_placement` asks, which JAX writes to offload what is kept
    /// for the way back to the host and to bring it back (`spaces`).
    Place(Space),
    /// The operand, where it is to be split over devices so.
    Constrain(Sharding),
    /// Identity op restricting sharding propagation to the allowed directions (`sdy.propagation_barrier`).
    PropagationBarrier { forward: bool, backward: bool },
    /// `body`, run by each device on its part, along the axes `manual`, of each operand, for its part of each result.
    /// Along other axes it is as any part of the program.
    Manual { body: usize, inputs: Vec<Sharding>, outputs: Vec<Sharding>, manual: Vec<Axis> },
    Exchange(Exchange),
    /// The partition coordinate (`device % partitions`) of the device computing it.
    PartitionId,
    /// The replica coordinate (`device / partitions`) of the device computing it.
    ReplicaId,
    /// Runtime extent (`S32[]`, `0..=bound`) of bounded-dynamic input slot `slot`, patched into
    /// `DynamicWorkHeader`'s `aux_table[slot]` on CUDA and supplied via `Run::dynamic_extents`.
    DynamicDim { slot: usize, bound: u64 },
    Work(WorkField),
    /// A token after all its operands, which are tokens.
    After,
    /// Sends its first operand to the host on `channel`, after its second, a token; its result is a token after that.
    Send { channel: i64 },
    /// Its first result, received from the host on `channel` after its operand, a token; its second is a token after
    /// that.
    Recv { channel: i64 },
    /// An external custom call (`stablehlo.custom_call`), either typed XLA FFI (`api_version == 4`)
    /// or legacy untyped (`api_version <= 3`).
    CustomCall(Box<CustomCall>),
    /// Regions awaiting bottom-up resolution in the importer.
    Region(Box<Region>),
    /// Something this crate has no meaning for.
    Unknown(String),
}

/// An external custom call (`stablehlo.custom_call`), carrying its target name, API version,
/// side-effect flag, typed FFI attributes or legacy opaque payload, token flags, and aliases.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CustomCall {
    pub target: String,
    pub api_version: u32,
    pub has_side_effect: bool,
    pub config: CustomConfig,
    /// `(result_index, operand_index)` pairs from `output_operand_aliases`.
    pub aliases: Vec<(usize, usize)>,
    /// Logical dimensions per operand when wrapped by non-row-major `operand_layouts` (empty if all canonical).
    pub operand_logical_dims: Vec<Option<Vec<u64>>>,
    /// Logical dimensions per result when wrapped by non-row-major `result_layouts` (empty if all canonical).
    pub result_logical_dims: Vec<Option<Vec<u64>>>,
}

/// Configuration attached to a [`CustomCall`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CustomConfig {
    /// Legacy opaque byte payload (`api_version <= 3`).
    Opaque(Vec<u8>),
    /// Typed XLA FFI attribute dictionary (`api_version == 4`), sorted by name.
    Attrs(Vec<(String, FfiAttr)>),
}

/// One typed attribute inside an XLA FFI call's `backend_config` dictionary.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FfiAttr {
    Scalar { element: Element, bytes: Vec<u8> },
    Array { element: Element, count: usize, bytes: Vec<u8> },
    String(String),
    /// Nested dictionary, sorted by name.
    Dict(Vec<(String, FfiAttr)>),
}

/// Each group takes a consecutive range of rows. A forward product reads
/// weights in KN order, an input gradient in NK order. A weight gradient
/// reduces matching token rows of its two operands into one matrix per group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Grouped {
    Forward,
    Input,
    Weight,
}

impl Grouped {
    /// Stage 4 composite name and optional `b_layout` attribute shared by kernel dispatch and fusion.
    pub(crate) const fn composite(self) -> (&'static str, Option<&'static str>) {
        match self {
            Self::Weight => (rime_xla::schema::COMPOSITE_GROUPED_TGMM, None),
            Self::Forward => (rime_xla::schema::COMPOSITE_GROUPED_GMM, Some("kn")),
            Self::Input => (rime_xla::schema::COMPOSITE_GROUPED_GMM, Some("nk")),
        }
    }
}

/// Slices of a tensor, which start where another tensor has it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Gather {
    /// Where an element of the result is from, along each dimension of the operand.
    pub from: Vec<Along>,
    /// The dimension of the result that each dimension of the starts is. The numbers of one start lie along the one that
    /// is none.
    pub starts: Vec<Option<usize>>,
}

/// Slices put into a tensor, which start where another tensor has it. One that is not inside as a whole is left out as a
/// whole, as XLA has it and JAX promises; by the text of StableHLO, only its elements outside would be.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Scatter {
    /// StableHLO's guarantee that no two updates write the same result element.
    pub unique: bool,
    /// Where an element of a slice goes, along each dimension of the operand. Its place in the slices is `at`.
    pub to: Vec<Along>,
    /// The dimension of the slices that each dimension of the starts is. The numbers of one start lie along the one that
    /// is none.
    pub starts: Vec<Option<usize>>,
    /// What it is combined with what is there by, or none where it takes its place.
    pub by: Option<Binary>,
}

/// Where an element is along one dimension: at the sum of what is here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Along {
    /// Which number of its start, moved so that all of the slice is inside.
    pub start: Option<usize>,
    /// The dimension of the result whose index it is.
    pub at: Option<usize>,
    /// The extent of the slice.
    pub size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unary {
    Abs,
    Cbrt,
    Ceil,
    Cosine,
    Exp,
    /// `2^x`.
    Exp2,
    ExpMinusOne,
    Floor,
    Imag,
    IsFinite,
    LeadingZeros,
    Log,
    /// The logarithm to base 2.
    Log2,
    LogPlusOne,
    Logistic,
    Negate,
    Not,
    Popcnt,
    Real,
    RoundAwayFromZero,
    RoundEven,
    Rsqrt,
    Sign,
    Sine,
    Sqrt,
    Tan,
    Tanh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    And,
    Atan2,
    Complex,
    Divide,
    Maximum,
    Minimum,
    Multiply,
    Or,
    Power,
    Remainder,
    ShiftLeft,
    ShiftRightArithmetic,
    ShiftRightLogical,
    Subtract,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compare {
    Eq,
    Ne,
    Ge,
    Gt,
    Le,
    Lt,
}

/// Pairs of dimensions of the two operands. The result has the batch pairs, then what is left of each operand.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Dot {
    pub batch: Vec<(usize, usize)>,
    pub contract: Vec<(usize, usize)>,
    /// The explicit DotAlgorithm sum type, after operand rounding.
    /// An unspecified accumulator may be wider than the result.
    pub accumulator: Option<Element>,
    /// Whether products of floats of 32 bits may round them to TF32 first, as a GPU does for a product that asks no
    /// more than `HIGH` precision of it (`IsTf32Allowed` in XLA's `algorithm_util.cc`; JAX's `Precision`), or whose
    /// algorithm says so.
    pub tf32: bool,
}

#[derive(Clone, Debug)]
pub struct Composite {
    pub name: String,
    pub version: u32,
    pub attrs: Vec<(String, Setting)>,
    pub function: usize,
}

/// An attribute of a composite.
#[derive(Clone, Debug, PartialEq)]
pub enum Setting {
    Bool(bool),
    Integer(i64),
    Float(f64),
    Text(String),
    Integers(Vec<i64>),
}

impl From<Malformed> for Error {
    fn from(why: Malformed) -> Self {
        Self::invalid(format!("the program cannot be read: {why}"))
    }
}

impl Program {
    /// Reads a module, in MLIR bytecode or generic text.
    pub fn read(code: &[u8]) -> Result<Self, Error> {
        Builder::new(module(code)?).build()
    }

    /// Itself, once calls and bodies are known to fit, and what each operation's bodies use from around it.
    pub(crate) fn check_in_place(&mut self) -> Result<(), Error> {
        let order = check_calls(self)?;
        find_captures(self, &order)
    }

    /// Itself, once calls and bodies are known to fit, and what each operation's bodies use from around it.
    pub(crate) fn checked(mut self) -> Result<Self, Error> {
        self.check_in_place()?;
        Ok(self)
    }

    pub fn main(&self) -> &Function {
        &self.functions[self.main]
    }

    pub fn body_of(&self, function: usize) -> &Body {
        &self.bodies[self.functions[function].body]
    }

    /// Total logical devices across all replicas and partitions (`replicas * partitions`).
    pub fn devices(&self) -> u32 {
        self.replicas * self.partitions
    }

    /// An empty program carrying this program's name, replica/partition counts, and link table.
    pub(crate) fn empty_like(&self) -> Self {
        Self {
            name: self.name.clone(),
            values: Vec::new(),
            functions: Vec::new(),
            main: 0,
            bodies: Vec::new(),
            replicas: self.replicas,
            partitions: self.partitions,
            origins: BTreeMap::new(),
            no_fusion: BTreeSet::new(),
            links: self.links.clone(),
            dynamic_inputs: self.dynamic_inputs.clone(),
            output_dims: self.output_dims.clone(),
            hidden_dim_outputs: self.hidden_dim_outputs,
            dynamic_dim0: BTreeMap::new(),
        }
    }

    /// The names of the operations that have no meaning here, each once.
    pub fn unknown(&self) -> Vec<&str> {
        let nodes = self.bodies.iter().flat_map(|body| &body.nodes);
        let mut names: Vec<&str> = nodes
            .filter_map(|node| match &node.op {
                Op::Unknown(name) => Some(name.as_str()),
                _ => None,
            })
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }
}

enum RoundtripAxes {
    Parsed(Module, Vec<AttrId>),
    Native(Vec<AttrId>),
}

type RoundtripShardings = (Vec<Sharding>, Option<crate::sharding::Mesh>);
type ShardingWithMesh = (Sharding, Option<crate::sharding::Mesh>);

struct RoundtripBoundary {
    shardings: Option<RoundtripShardings>,
    manual_axes: Option<RoundtripAxes>,
}

type PairsAndGroups = (Vec<(u32, u32)>, Vec<Vec<u32>>);

fn remap_body_map<V>(map: &mut HashMap<(usize, usize), V>, body_idx: usize, old_to_new: &[Option<usize>]) {
    let keys: Vec<(usize, usize)> = map.keys().copied().filter(|&(b, _)| b == body_idx).collect();
    let mut moved = Vec::with_capacity(keys.len());
    for key in keys {
        if let Some(val) = map.remove(&key)
            && let Some(new_idx) = old_to_new.get(key.1).copied().flatten()
        {
            moved.push(((body_idx, new_idx), val));
        }
    }
    map.extend(moved);
}

#[derive(Default)]
struct RoundtripManuals {
    g2l: HashMap<(usize, usize), RoundtripBoundary>,
    l2g: HashMap<(usize, usize), RoundtripBoundary>,
    call_axes: HashMap<(usize, usize), RoundtripAxes>,
    /// Pre-elision `@Sharding` custom calls (including scalar / single-partition wrappers that
    /// `op()` lowers to `Op::Same`), for HloShardingV3 `takeGlobalInShardings`.
    sharding_wrappers: HashMap<(usize, usize), ShardingWithMesh>,
}

impl RoundtripManuals {
    fn remap_body(&mut self, body_idx: usize, old_to_new: &[Option<usize>]) {
        remap_body_map(&mut self.g2l, body_idx, old_to_new);
        remap_body_map(&mut self.l2g, body_idx, old_to_new);
        remap_body_map(&mut self.call_axes, body_idx, old_to_new);
        remap_body_map(&mut self.sharding_wrappers, body_idx, old_to_new);
    }
}

/// Metadata recorded for a validated device-to-device `stablehlo.send` or `stablehlo.recv`
/// (`is_host_transfer = false`) before paired lowering into `Op::Exchange(Kind::Permute)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Region {
    Map(usize),
    Device(DeviceTransferInfo),
    ShardBoundary(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceTransferInfo {
    is_send: bool,
    channel_id: i64,
    pairs: Vec<(u32, u32)>,
    groups: Vec<Vec<u32>>,
}

#[derive(Clone, Copy)]
enum ShapeElem {
    Dynamic(Value),
    Static(i64),
}

type DynDimMask = Vec<(usize, usize)>;
type CallResSpec = (usize, usize, Option<usize>);

#[derive(Clone, Debug)]
enum ValueSlot {
    Leaf(Value),
    Tuple(Vec<ValueSlot>),
}

impl ValueSlot {
    fn flatten(&self, out: &mut Vec<Value>) {
        match self {
            Self::Leaf(v) => out.push(*v),
            Self::Tuple(items) => {
                for item in items {
                    item.flatten(out);
                }
            }
        }
    }
}

type CustomLayoutPair = (Vec<Option<Vec<usize>>>, Vec<crate::layout::Layout>);

/// The result of decoding one operation. Nested region reads cannot
/// overwrite another operation's operands, layout or shape expressions.
enum Import {
    Native(Op),
    Expand,
    Extent(Value),
    SetDimension(usize, Value),
    Shaped(Op, Value),
    Layouts(Box<CustomCall>, CustomLayoutPair),
    CacheWrite(rime_graph::placement::CacheRows),
    Scatter(Scatter),
}

#[derive(Clone, Copy, Default)]
enum Sizes {
    #[default]
    Infer,
    Set(usize, Value),
    Vector(Value),
    /// The expansion has already produced the per-axis SSA values.
    Defined,
}

struct Expression {
    operands: Vec<Value>,
    results: Vec<Value>,
}

impl Expression {
    fn bind(self, op: Op) -> Node {
        Node { op, operands: self.operands, results: self.results, captures: Vec::new() }
    }
}

enum RegionInputs {
    While { body: bool, mask: DynDimMask },
    Call { function: usize, mask: DynDimMask },
}

/// Bodies still to be filled, each from a block of the module.
struct Builder {
    module: Module,
    /// Flattened value slot (single leaf or recursive tuple) for each MLIR value.
    slots: Vec<Option<ValueSlot>>,
    /// Shapes and per-axis dynamism flags by type, so that each is worked out once.
    known: HashMap<TypeId, (Shape, Vec<bool>)>,
    /// Per-axis bounded-dynamic flags for each value in `self.values`.
    val_dynamic: Vec<Vec<bool>>,
    /// Bounded-dynamic input dimensions discovered on `main`.
    dynamic_inputs: Vec<DynamicInput>,
    /// Live `S32[]` dynamic size value for `(tensor_value, axis)`.
    dim_sizes: HashMap<(Value, usize), Value>,
    /// Shared interned DAG of host-evaluable typed integer dim operations.
    dim_dag: Vec<DimOp>,
    dim_intern: HashMap<DimOp, usize>,
    /// Root node ID in `dim_dag` for each host-evaluable scalar integer value.
    host_exprs: HashMap<Value, usize>,
    /// Constant integer literals (decoded lazily on demand by `dynamic_*` ops, no element cap).
    const_literals: HashMap<Value, (Literal, Shape)>,
    /// Element descriptors of 1D integer shape tensors (`dynamic_broadcast_in_dim`, `dynamic_iota`, `dynamic_reshape`).
    shape_vec_elems: HashMap<Value, Vec<ShapeElem>>,
    region_inputs: HashMap<usize, RegionInputs>,
    /// Dynamic result specs `(res_idx, dim, symbolic_dim_dag_id)` recorded when a `Call` body finishes.
    call_result_specs: HashMap<usize, Vec<CallResSpec>>,
    /// Specialized callee cache keyed by `(orig_func_idx, dyn_arg_mask)` -> `(target_func_idx, res_specs)`.
    specialized_calls: HashMap<(usize, DynDimMask), (usize, Vec<CallResSpec>)>,
    /// Tracks which original function bodies have already been claimed by a fill mask.
    claimed_func_bodies: HashSet<usize>,
    /// Bodies currently being filled (guards against recursive eager filling).
    filling: BTreeSet<usize>,
    /// Body index of `main`, set before draining `self.open`.
    main_body: Option<usize>,
    symbols: BTreeMap<String, usize>,
    /// The operation that defines each function, by its number.
    defined: Vec<OpId>,
    /// Where the values made so far were made.
    origins: BTreeMap<Value, Origin>,
    /// Values marked `rime_no_fusion = "1"` on their defining op.
    no_fusion: BTreeSet<Value>,
    /// Explicit result shardings carried by `stablehlo.custom_call @xla.sdy.FuncResultSharding`.
    func_result_shardings: HashMap<Value, Sharding>,
    /// Round-tripped `GlobalToLocalShape`/`LocalToGlobalShape`/call `manual_axes` metadata.
    roundtrip_manuals: RoundtripManuals,
    values: Vec<Shape>,
    bodies: Vec<Body>,
    functions: Vec<Function>,
    open: VecDeque<(usize, BlockId, bool)>,
    /// True while filling a scalar element combiner body (`stablehlo.reduce` / `stablehlo.sort`),
    /// where trivial empty rank-0 `sdy.sharding_constraint` ops are no-ops.
    in_scalar_combiner: bool,
    /// Tensors whose elements are all these bytes.
    splats: HashMap<Value, Vec<u8>>,
    meshes: Meshes,
    replicas: u32,
    partitions: u32,
}

fn invalid<T>(why: impl Into<String>) -> Result<T, Error> {
    Err(Error::invalid(why))
}

impl Builder {
    fn new(module: Module) -> Self {
        let slots = vec![None; module.values.len()];
        let (known, symbols, open) = (HashMap::new(), BTreeMap::new(), VecDeque::new());
        let (values, bodies, meshes) = (Vec::new(), Vec::new(), Meshes::default());
        let (splats, defined, origins) = (HashMap::new(), Vec::new(), BTreeMap::new());
        let no_fusion = BTreeSet::new();
        let func_result_shardings = HashMap::new();
        let roundtrip_manuals = RoundtripManuals::default();
        let (replicas, partitions) = (1, 1);
        Self {
            module,
            slots,
            known,
            val_dynamic: Vec::new(),
            dynamic_inputs: Vec::new(),
            dim_sizes: HashMap::new(),
            dim_dag: Vec::new(),
            dim_intern: HashMap::new(),
            host_exprs: HashMap::new(),
            const_literals: HashMap::new(),
            shape_vec_elems: HashMap::new(),
            region_inputs: HashMap::new(),
            call_result_specs: HashMap::new(),
            specialized_calls: HashMap::new(),
            claimed_func_bodies: HashSet::new(),
            filling: BTreeSet::new(),
            main_body: None,
            symbols,
            defined,
            origins,
            no_fusion,
            func_result_shardings,
            roundtrip_manuals,
            values,
            bodies,
            functions: Vec::new(),
            open,
            in_scalar_combiner: false,
            splats,
            meshes,
            replicas,
            partitions,
        }
    }

    fn build(mut self) -> Result<Program, Error> {
        let root = match self.module.top[..] {
            [op] if self.module.ops[op].name == "builtin.module" => op,
            _ => return invalid("the program is not one module"),
        };
        let blocks = self.module.ops[root].regions.concat();
        let ops: Vec<OpId> = blocks.iter().flat_map(|block| &self.module.blocks[*block].ops).copied().collect();
        let count = |name: &str| match self.attr(root, name).map(|attr| &self.module.attrs[attr]) {
            None => Ok(1),
            Some(Attr::Integer { value, .. }) if *value >= 1 => {
                u32::try_from(*value).map_err(|_| Error::invalid(format!("{name} is too large")))
            }
            Some(_) => invalid(format!("{name} is no count")),
        };
        (self.replicas, self.partitions) = (count("mhlo.num_replicas")?, count("mhlo.num_partitions")?);
        if self.replicas.checked_mul(self.partitions).is_none() {
            return invalid("mhlo.num_replicas * mhlo.num_partitions overflows device count");
        }
        self.meshes.devices = self.partitions;
        let mut functions = Vec::new();
        for op in ops {
            match self.module.ops[op].name.as_str() {
                "func.func" => {
                    let name = self.text(op, "sym_name")?;
                    if self.symbols.insert(name.clone(), functions.len()).is_some() {
                        return invalid(format!("two functions are named {name}"));
                    }
                    self.defined.push(op);
                    functions.push((op, name));
                }
                "sdy.mesh" => {
                    let mesh = self.attr(op, "mesh").ok_or_else(|| Error::invalid("a mesh has no axes"))?;
                    let name = self.text(op, "sym_name")?;
                    self.meshes.add(name, &self.module, mesh)?;
                }
                name => return invalid(format!("the module has a {name} outside its functions")),
            }
        }
        if let Some(raw) = field(self.frontend_attrs(root), "xla.sdy.meshes") {
            let Attr::String(text) = &self.module.attrs[raw] else {
                return self.unfit(root, "mhlo.frontend_attributes");
            };
            let (parsed, attr_id) =
                crate::read::parse_attr(text).map_err(|why| Error::invalid(format!("xla.sdy.meshes: {why}")))?;
            let Attr::Dict(entries) = &parsed.attrs[attr_id] else {
                return invalid("xla.sdy.meshes is not a dictionary of meshes");
            };
            for (name, mesh) in entries {
                self.meshes.add_roundtrip(name.clone(), &parsed, *mesh)?;
            }
        }
        self.functions = functions
            .into_iter()
            .map(|(op, name)| self.function(op, name))
            .collect::<Result<_, Error>>()?;
        let main = self.symbols.get("main").copied();
        let main = main.ok_or_else(|| Error::invalid("the program has no function named main"))?;
        let main_body = self.functions[main].body;
        self.main_body = Some(main_body);
        if let Some(pos) = self.open.iter().position(|&(b, _, _)| b == main_body)
            && let Some(entry) = self.open.remove(pos)
        {
            self.open.push_front(entry);
        }
        while let Some((body, block, scalar_combiner)) = self.open.pop_front() {
            self.fill(body, block, scalar_combiner)?;
        }
        let main_results = self.bodies[self.functions[main].body].results.clone();
        let mut output_dims: Vec<Vec<Option<OutputDim>>> = Vec::with_capacity(main_results.len());
        let mut any_dyn_out = false;
        let mut hidden_dim_outputs = 0usize;
        let mut hidden_map: HashMap<Value, usize> = HashMap::new();
        for &res in &main_results {
            let rank = self.values[res].dims.len();
            let mut per_dim = vec![None; rank];
            let flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
            for (d, slot) in per_dim.iter_mut().enumerate() {
                let is_dyn = flags.get(d).copied().unwrap_or(false) || self.dim_sizes.contains_key(&(res, d));
                if is_dyn {
                    let Some(&size_val) = self.dim_sizes.get(&(res, d)) else {
                        return Err(Error::unimplemented(
                            "dynamic result dimension has no tracked size value",
                        ));
                    };
                    if let Some(&expr_id) = self.host_exprs.get(&size_val) {
                        *slot = Some(OutputDim::Host(self.extract_dim_expr(expr_id)));
                    } else {
                        let s32_val = if self.values[size_val] == Shape::scalar(Element::S32) {
                            size_val
                        } else {
                            let cast = self.fresh_value(Shape::scalar(Element::S32));
                            self.bodies[main_body].nodes.push(Node {
                                op: Op::Convert,
                                operands: vec![size_val],
                                results: vec![cast],
                                captures: Vec::new(),
                            });
                            cast
                        };
                        let result_idx = *hidden_map.entry(s32_val).or_insert_with(|| {
                            let idx = self.bodies[main_body].results.len();
                            self.bodies[main_body].results.push(s32_val);
                            self.functions[main].spaces.push(Space::Device);
                            self.functions[main].results.push(None);
                            hidden_dim_outputs += 1;
                            idx
                        });
                        *slot = Some(OutputDim::DeviceResult(result_idx));
                    }
                    any_dyn_out = true;
                }
            }
            output_dims.push(per_dim);
        }
        if !any_dyn_out {
            output_dims.clear();
        }
        if !self.func_result_shardings.is_empty() {
            for function in &mut self.functions {
                let body = &self.bodies[function.body];
                let same_of: HashMap<Value, Value> = body
                    .nodes
                    .iter()
                    .filter_map(|n| match (&n.op, &n.operands[..], &n.results[..]) {
                        (Op::Same, &[src], &[dst]) => Some((dst, src)),
                        _ => None,
                    })
                    .collect();
                for (slot, &res) in function.results.iter_mut().zip(&body.results) {
                    if slot.is_some() {
                        continue;
                    }
                    let mut cur = res;
                    let mut hops = 0usize;
                    while !self.func_result_shardings.contains_key(&cur) && hops < same_of.len() {
                        let Some(&prev) = same_of.get(&cur) else { break };
                        cur = prev;
                        hops += 1;
                    }
                    if let Some(sharding) = self.func_result_shardings.get(&cur) {
                        *slot = Some(sharding.clone());
                    }
                }
            }
        }
        let mut dynamic_dim0 = BTreeMap::new();
        for (&(val, dim), &size_val) in &self.dim_sizes {
            if dim == 0
                && let Some(&expr_id) = self.host_exprs.get(&size_val)
            {
                let expr = self.extract_dim_expr(expr_id);
                if !expr.nodes.iter().any(|op| matches!(op, DimOp::Param(_))) {
                    dynamic_dim0.insert(val, expr);
                }
            }
        }
        let links = self.links(root)?;
        let mut program = Program {
            name: self.attr(root, "sym_name").map_or(Ok("main".into()), |_| self.text(root, "sym_name"))?,
            replicas: self.replicas,
            partitions: self.partitions,
            values: self.values,
            functions: self.functions,
            main,
            bodies: self.bodies,
            origins: self.origins,
            no_fusion: self.no_fusion,
            links,
            dynamic_inputs: self.dynamic_inputs,
            output_dims,
            hidden_dim_outputs,
            dynamic_dim0,
        };
        lower_device_transfers(&mut program, &mut self.roundtrip_manuals)?;
        recover_manuals_and_lower_maps(&mut program, &self.meshes, &self.module, &self.roundtrip_manuals)?;
        for node in program.bodies.iter_mut().flat_map(|body| &mut body.nodes) {
            if let Op::Region(region) = &node.op {
                let name = match region.as_ref() {
                    Region::Map(_) => "stablehlo.map".into(),
                    Region::Device(info) => {
                        let op = if info.is_send { "send" } else { "recv" };
                        format!("stablehlo.{op} between devices")
                    }
                    Region::ShardBoundary(name) => format!("stablehlo.custom_call to {name}"),
                };
                node.op = Op::Unknown(name);
            }
        }
        own_constants(&mut program);
        lift_manual_captures(&mut program)?;
        program.checked()
    }

    /// The speeds of links along axes that the module `root` says: `rime.links`, a dictionary of each axis's name and
    /// the bytes a second that each way of its links carries.
    fn links(&self, root: OpId) -> Result<Vec<(Vec<u32>, f64)>, Error> {
        const NAME: &str = "rime.links";
        let Some(attr) = self.attr(root, NAME) else {
            return Ok(Vec::new());
        };
        let Attr::Dict(items) = &self.module.attrs[attr] else {
            return invalid(format!("{NAME} is no dictionary of axes"));
        };
        let speed = |name: &str, attr: AttrId| -> Result<f64, Error> {
            let speed = match &self.module.attrs[attr] {
                Attr::Float { ty, bits } => self.float(*ty, *bits),
                Attr::Integer { value, .. } => Some(*value as f64),
                _ => None,
            };
            let speed = speed.filter(|speed| speed.is_finite() && *speed > 0.0);
            speed.ok_or_else(|| Error::invalid(format!("{NAME} says no bytes a second for axis {name}")))
        };
        items.iter().map(|(name, attr)| Ok((self.meshes.axis_named(name)?, speed(name, *attr)?))).collect()
    }

    // --- the module --------------------------------------------------------------------------

    fn attr(&self, op: OpId, name: &str) -> Option<AttrId> {
        field(&self.module.ops[op].attrs, name)
    }

    fn value(&self, op: OpId, name: &str) -> Result<&Attr, Error> {
        match self.attr(op, name) {
            Some(attr) => Ok(&self.module.attrs[attr]),
            None => invalid(format!("{} has no {name}", self.module.ops[op].name)),
        }
    }

    fn unfit<T>(&self, op: OpId, name: &str) -> Result<T, Error> {
        invalid(format!("{} has an unusable {name}", self.module.ops[op].name))
    }

    fn text(&self, op: OpId, name: &str) -> Result<String, Error> {
        match self.value(op, name)? {
            Attr::String(text) => Ok(text.clone()),
            _ => self.unfit(op, name),
        }
    }

    /// The float of type `ty` that `bits` are.
    fn float(&self, ty: TypeId, bits: u64) -> Option<f64> {
        let Type::Element(element) = &self.module.types[ty] else { return None };
        Element::from_name(element).map(|element| Number::read(element, &bits.to_le_bytes()).float())
    }

    /// Whether `op`, a send or a receive, is to or from the host.
    fn is_host_transfer(&self, op: OpId) -> bool {
        matches!(self.attr(op, "is_host_transfer").map(|attr| &self.module.attrs[attr]), Some(Attr::Bool(true)))
    }

    fn integer(&self, op: OpId, name: &str) -> Result<i64, Error> {
        match self.value(op, name)? {
            Attr::Integer { value, .. } => Ok(*value),
            _ => self.unfit(op, name),
        }
    }

    fn dense_array_ints(&self, ty: TypeId, bytes: &[u8]) -> Option<Vec<i64>> {
        let element = self.attr_element(ty).filter(|e| e.is_integer() || *e == Element::Pred)?;
        if !bytes.len().is_multiple_of(element.bytes()) { return None; }
        bytes.chunks_exact(element.bytes()).map(|item| {
            i64::try_from(Number::read(element, item).integer(element)).ok()
        }).collect()
    }

    /// The integers an attribute lists, however it does.
    fn listed(&self, attr: AttrId) -> Option<Vec<i64>> {
        match &self.module.attrs[attr] {
            Attr::DenseArray { ty, bytes } => self.dense_array_ints(*ty, bytes),
            Attr::Array(items) => {
                let item = |attr: &AttrId| match &self.module.attrs[*attr] {
                    Attr::Integer { value, .. } => Some(*value),
                    _ => None,
                };
                items.iter().map(item).collect()
            }
            Attr::Dense(dense) => {
                let Type::Tensor { dims, element, .. } = &self.module.types[dense.ty] else {
                    return None;
                };
                let mut items = self.dense_array_ints(*element, &dense.bytes)?;
                if let ([one], true) = (&items[..], dense.splat) {
                    let value = *one;
                    let count = dims.iter().try_fold(1usize, |n, d| n.checked_mul(usize::try_from((*d)?).ok()?))?;
                    items.try_reserve_exact(count.saturating_sub(items.len())).ok()?;
                    items.resize(count, value);
                }
                Some(items)
            }
            _ => None,
        }
    }

    /// The integers in `name`; none where there is no such attribute, which is how an empty list may be written.
    fn integers(&self, op: OpId, name: &str) -> Result<Vec<i64>, Error> {
        let Some(attr) = self.attr(op, name) else {
            return Ok(Vec::new());
        };
        self.listed(attr).map_or_else(|| self.unfit(op, name), Ok)
    }

    /// Dimensions in `name`, each below `rank` and none twice.
    fn dims(&self, op: OpId, name: &str, rank: usize) -> Result<Vec<usize>, Error> {
        let mut seen = vec![false; rank];
        let dims = self.integers(op, name)?.into_iter().map(|dim| {
            let dim = usize::try_from(dim).ok().filter(|dim| *dim < rank)?;
            (!std::mem::replace(&mut seen[dim], true)).then_some(dim)
        });
        dims.collect::<Option<_>>().map_or_else(|| self.unfit(op, name), Ok)
    }

    fn dim(&self, op: OpId, name: &str, rank: usize) -> Result<usize, Error> {
        let dim = usize::try_from(self.integer(op, name)?).ok().filter(|dim| *dim < rank);
        dim.map_or_else(|| self.unfit(op, name), Ok)
    }

    /// The padded storage shape and per-axis bounded-dynamic flags of type `ty`; `None` where it is no tensor of numbers.
    fn shape_info(&mut self, ty: TypeId) -> Result<Option<(Shape, Vec<bool>)>, Error> {
        if let Some(info) = self.known.get(&ty) {
            return Ok(Some(info.clone()));
        }
        let Type::Tensor { dims, element, bounds, .. } = &self.module.types[ty] else {
            return Ok(matches!(&self.module.types[ty], Type::Other(name) if name == "token")
                .then(|| (Shape::token(), Vec::new())));
        };
        let Type::Element(name) = &self.module.types[*element] else {
            return Ok(None);
        };
        let Some(element) = Element::from_name(name) else {
            return Err(Error::unimplemented(format!("tensors of {name}")));
        };
        let mut resolved = Vec::with_capacity(dims.len());
        let mut dynamic = Vec::with_capacity(dims.len());
        for (axis, dim) in dims.iter().enumerate() {
            match *dim {
                Some(size) => {
                    resolved.push(size);
                    dynamic.push(false);
                }
                None => {
                    let Some(bound) = bounds.get(axis).copied().flatten() else {
                        return Err(Error::unimplemented("tensors whose extents are not known when compiling"));
                    };
                    resolved.push(bound);
                    dynamic.push(true);
                }
            }
        }
        let shape = Shape { element, dims: resolved };
        shape.check()?;
        let info = (shape, dynamic);
        self.known.insert(ty, info.clone());
        Ok(Some(info))
    }

    /// The shape of type `ty`; `None` where it is no tensor of numbers.
    fn shape(&mut self, ty: TypeId) -> Result<Option<Shape>, Error> {
        Ok(self.shape_info(ty)?.map(|(shape, _)| shape))
    }

    fn leaf_count(&self, ty: TypeId) -> usize {
        match &self.module.types[ty] {
            Type::Tuple(items) => items.iter().map(|&sub| self.leaf_count(sub)).sum(),
            _ => 1,
        }
    }

    fn tuple_leaf_offset(&self, mut ty: TypeId, indices: &[i64]) -> Option<(usize, usize)> {
        let mut offset = 0usize;
        for &raw in indices {
            let idx = usize::try_from(raw).ok()?;
            let Type::Tuple(items) = &self.module.types[ty] else {
                return None;
            };
            if idx >= items.len() {
                return None;
            }
            for &prev in &items[..idx] {
                offset += self.leaf_count(prev);
            }
            ty = items[idx];
        }
        Some((offset, self.leaf_count(ty)))
    }

    /// Resolve a tuple path to one range in the flattened FFI signature.
    /// Multiple operation results have an implicit outer tuple, whereas
    /// the sole result can itself contain arbitrarily nested tuples.
    fn call_leaves(&self, values: &[usize], path: &[i64]) -> Option<std::ops::Range<usize>> {
        let (&first, rest) = path.split_first()?;
        let index = usize::try_from(first).ok()?;
        let ty = self.module.values[*values.get(index)?];
        let before: usize = values[..index].iter().map(|&v| self.leaf_count(self.module.values[v])).sum();
        let (start, count) = self.tuple_leaf_offset(ty, rest)?;
        Some(before + start..before + start + count)
    }

    fn define_type(&mut self, ty: TypeId) -> Result<ValueSlot, Error> {
        if let Type::Tuple(items) = self.module.types[ty].clone() {
            let mut children = Vec::with_capacity(items.len());
            for sub in items {
                children.push(self.define_type(sub)?);
            }
            return Ok(ValueSlot::Tuple(children));
        }
        let Some((shape, dynamic)) = self.shape_info(ty)? else {
            return Err(Error::unimplemented(format!("values of type {:?}", self.module.types[ty])));
        };
        self.values.push(shape);
        self.val_dynamic.push(dynamic);
        Ok(ValueSlot::Leaf(self.values.len() - 1))
    }

    fn slot_matches_type(&mut self, slot: &ValueSlot, ty: TypeId) -> Result<bool, Error> {
        match (slot, self.module.types[ty].clone()) {
            (ValueSlot::Tuple(children), Type::Tuple(items)) => {
                if children.len() != items.len() {
                    return Ok(false);
                }
                for (child, sub) in children.iter().zip(items) {
                    if !self.slot_matches_type(child, sub)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (ValueSlot::Leaf(v), _) => Ok(self.shape(ty)?.as_ref() == Some(&self.values[*v])),
            _ => Ok(false),
        }
    }

    /// Defines the module's value `value` (flattening nested `tuple<...>` into leaf values).
    fn define(&mut self, value: ValueId) -> Result<Vec<Value>, Error> {
        let ty = self.module.values[value];
        let slot = self.define_type(ty)?;
        let mut flat = Vec::new();
        slot.flatten(&mut flat);
        self.slots[value] = Some(slot);
        Ok(flat)
    }

    fn fresh_value(&mut self, shape: Shape) -> Value {
        let rank = shape.dims.len();
        self.values.push(shape);
        if self.val_dynamic.len() + 1 < self.values.len() {
            self.val_dynamic.resize_with(self.values.len() - 1, Vec::new);
        }
        self.val_dynamic.push(vec![false; rank]);
        self.values.len() - 1
    }

    /// A body to be filled from the one block of region `nth` of `op`.
    fn region(&mut self, op: OpId, nth: usize) -> Result<usize, Error> {
        self.queue_region(op, nth, false)
    }

    /// A scalar element combiner body (`stablehlo.reduce` / `stablehlo.sort`) from region `nth`.
    fn scalar_region(&mut self, op: OpId, nth: usize) -> Result<usize, Error> {
        self.queue_region(op, nth, true)
    }

    fn queue_region(&mut self, op: OpId, nth: usize, scalar_combiner: bool) -> Result<usize, Error> {
        match self.module.ops[op].regions.get(nth).map(|blocks| &blocks[..]) {
            Some([block]) => {
                let block = *block;
                self.bodies.push(Body::default());
                self.open.push_back((self.bodies.len() - 1, block, scalar_combiner));
                Ok(self.bodies.len() - 1)
            }
            _ => invalid(format!("{} has no region of one block for its body {nth}", self.module.ops[op].name)),
        }
    }

    fn function(&mut self, op: OpId, name: String) -> Result<Function, Error> {
        let Attr::Type(ty) = *self.value(op, "function_type")? else {
            return self.unfit(op, "function_type");
        };
        let Type::Function { inputs, results } = self.module.types[ty].clone() else {
            return self.unfit(op, "function_type");
        };
        let (n_inputs, n_results) = (inputs.len(), results.len());
        let mut res_offsets = Vec::with_capacity(n_results);
        let mut total_res_leaves = 0usize;
        for &rty in &results {
            res_offsets.push((total_res_leaves, self.leaf_count(rty)));
            total_res_leaves += self.leaf_count(rty);
        }
        let attrs = |name: &str, count: usize| -> Result<Vec<Vec<(String, AttrId)>>, Error> {
            let Some(attr) = self.attr(op, name) else {
                return Ok(vec![Vec::new(); count]);
            };
            let Attr::Array(items) = &self.module.attrs[attr] else {
                return self.unfit(op, name);
            };
            // None at all may be written as an empty list.
            if items.is_empty() {
                return Ok(vec![Vec::new(); count]);
            }
            let one = |attr: &AttrId| match &self.module.attrs[*attr] {
                Attr::Dict(attrs) => Some(attrs.clone()),
                _ => None,
            };
            let all: Option<Vec<_>> = items.iter().map(one).collect();
            all.filter(|all| all.len() == count).map_or_else(|| self.unfit(op, name), Ok)
        };
        let sharding = |mut ty: TypeId, attrs: &[(String, AttrId)]| {
            while let Type::Tuple(items) = &self.module.types[ty]
                && let [one] = items.as_slice()
            {
                ty = *one;
            }
            let rank = match &self.module.types[ty] {
                Type::Tensor { dims, .. } => dims.len(),
                _ => 0,
            };
            let annotation = self.attr_sharding_with_mesh(attrs, rank)?.map(|(s, _)| s);
            if annotation.is_some() && self.leaf_count(ty) != 1 {
                return invalid("tuple function boundary cannot carry a single tensor sharding");
            }
            Ok(annotation)
        };
        let space = |attrs: &[(String, AttrId)]| -> Result<Space, Error> {
            let Some(attr) = field(attrs, "mhlo.memory_kind") else {
                return Ok(Space::Device);
            };
            match &self.module.attrs[attr] {
                Attr::String(name) => Space::named(name).ok_or_else(|| Error::unimplemented(format!("memory of kind {name}"))),
                _ => invalid("a memory's kind is not a name"),
            }
        };
        let mut params = Vec::with_capacity(n_inputs);
        for (in_ty, attrs) in inputs.iter().zip(attrs("arg_attrs", n_inputs)?) {
            let leaves = self.leaf_count(*in_ty);
            let alias = match field(&attrs, "tf.aliasing_output").map(|attr| &self.module.attrs[attr]) {
                None => None,
                Some(Attr::Integer { value, .. }) if (0..n_results as i64).contains(value) => {
                    let (off, rleaves) = res_offsets[*value as usize];
                    if leaves != 1 || rleaves != 1 {
                        return invalid("tf.aliasing_output requires non-tuple argument and result");
                    }
                    Some(off)
                }
                Some(_) => return invalid("an argument is to become a result that there is none of"),
            };
            let donor = attrs.iter().any(|(name, attr)| {
                name == "jax.buffer_donor" && matches!(self.module.attrs[*attr], Attr::Bool(true) | Attr::Unit)
            });
            let sp = space(&attrs)?;
            let sh = sharding(*in_ty, &attrs)?;
            for _ in 0..leaves {
                params.push(Param { alias, donor, sharding: sh.clone(), space: sp });
            }
        }
        let result_attrs = attrs("res_attrs", n_results)?;
        let mut flat_results = Vec::with_capacity(total_res_leaves);
        let mut spaces = Vec::with_capacity(total_res_leaves);
        for (res_ty, attrs) in results.iter().zip(&result_attrs) {
            let leaves = self.leaf_count(*res_ty);
            let sp = space(attrs)?;
            let sh = sharding(*res_ty, attrs)?;
            for _ in 0..leaves {
                flat_results.push(sh.clone());
                spaces.push(sp);
            }
        }
        let mut aliased: Vec<usize> = params.iter().filter_map(|param| param.alias).collect();
        aliased.sort_unstable();
        if aliased.windows(2).any(|pair| pair[0] == pair[1]) {
            return invalid("two arguments are to become one result");
        }
        let body = self.region(op, 0)?;
        Ok(Function { name, body, params, results: flat_results, spaces })
    }

    fn intern_dim_op(&mut self, op: DimOp) -> usize {
        if let Some(&id) = self.dim_intern.get(&op) {
            return id;
        }
        let id = self.dim_dag.len();
        self.dim_dag.push(op.clone());
        self.dim_intern.insert(op, id);
        id
    }

    fn extract_dim_expr(&self, root_id: usize) -> DimExpr {
        let mut nodes = Vec::new();
        let mut map: HashMap<usize, usize> = HashMap::new();
        fn visit(
            dag: &[DimOp],
            id: usize,
            nodes: &mut Vec<DimOp>,
            map: &mut HashMap<usize, usize>,
        ) -> usize {
            if let Some(&mapped) = map.get(&id) {
                return mapped;
            }
            let op = match dag[id] {
                DimOp::Input(s) => DimOp::Input(s),
                DimOp::Const { value, element } => DimOp::Const { value, element },
                DimOp::Param(p) => DimOp::Param(p),
                DimOp::Convert { src, element } => {
                    let s = visit(dag, src, nodes, map);
                    DimOp::Convert { src: s, element }
                }
                DimOp::Binary { op, lhs, rhs, element } => {
                    let l = visit(dag, lhs, nodes, map);
                    let r = visit(dag, rhs, nodes, map);
                    DimOp::Binary { op, lhs: l, rhs: r, element }
                }
                DimOp::Clamp { lo, x, hi, element } => {
                    let lo = visit(dag, lo, nodes, map);
                    let x = visit(dag, x, nodes, map);
                    let hi = visit(dag, hi, nodes, map);
                    DimOp::Clamp { lo, x, hi, element }
                }
                DimOp::ExtentMax(a, b) => {
                    let a = visit(dag, a, nodes, map);
                    let b = visit(dag, b, nodes, map);
                    DimOp::ExtentMax(a, b)
                }
            };
            let new_id = nodes.len();
            nodes.push(op);
            map.insert(id, new_id);
            new_id
        }
        let root = visit(&self.dim_dag, root_id, &mut nodes, &mut map);
        DimExpr { nodes, root }
    }

    fn subst_dim_params(&mut self, root_id: usize, param_exprs: &[Option<usize>]) -> Option<usize> {
        let mut memo: HashMap<usize, Option<usize>> = HashMap::new();
        fn go(
            b: &mut Builder,
            id: usize,
            param_exprs: &[Option<usize>],
            memo: &mut HashMap<usize, Option<usize>>,
        ) -> Option<usize> {
            if let Some(&res) = memo.get(&id) {
                return res;
            }
            let op = b.dim_dag[id].clone();
            let res = match op {
                DimOp::Param(k) => param_exprs.get(k).copied().flatten(),
                DimOp::Input(_) | DimOp::Const { .. } => Some(id),
                DimOp::Convert { src, element } => {
                    let s = go(b, src, param_exprs, memo)?;
                    Some(b.intern_dim_op(DimOp::Convert { src: s, element }))
                }
                DimOp::Binary { op, lhs, rhs, element } => {
                    let l = go(b, lhs, param_exprs, memo)?;
                    let r = go(b, rhs, param_exprs, memo)?;
                    Some(b.intern_dim_op(DimOp::Binary { op, lhs: l, rhs: r, element }))
                }
                DimOp::Clamp { lo, x, hi, element } => {
                    let lo = go(b, lo, param_exprs, memo)?;
                    let x = go(b, x, param_exprs, memo)?;
                    let hi = go(b, hi, param_exprs, memo)?;
                    Some(b.intern_dim_op(DimOp::Clamp { lo, x, hi, element }))
                }
                DimOp::ExtentMax(x, y) => {
                    let x = go(b, x, param_exprs, memo)?;
                    let y = go(b, y, param_exprs, memo)?;
                    Some(b.intern_dim_op(DimOp::ExtentMax(x, y)))
                }
            };
            memo.insert(id, res);
            res
        }
        go(self, root_id, param_exprs, &mut memo)
    }

    fn emit_s32_binary(&mut self, op: Binary, lhs: Value, rhs: Value, out: &mut Vec<Node>) -> Value {
        let res = self.fresh_value(Shape::scalar(Element::S32));
        out.push(Node { op: Op::Binary(op), operands: vec![lhs, rhs], results: vec![res], captures: Vec::new() });
        if let (Some(&a), Some(&b)) = (self.host_exprs.get(&lhs), self.host_exprs.get(&rhs)) {
            let id = self.intern_dim_op(DimOp::Binary { op, lhs: a, rhs: b, element: Element::S32 });
            self.host_exprs.insert(res, id);
        }
        res
    }

    fn emit_s32_const(&mut self, value: i64, out: &mut Vec<Node>) -> Value {
        let v = self.fresh_value(Shape::scalar(Element::S32));
        out.push(Node {
            op: Op::Constant(Literal { bytes: (value as i32).to_le_bytes().to_vec(), splat: true }),
            operands: Vec::new(),
            results: vec![v],
            captures: Vec::new(),
        });
        let expr_id = self.intern_dim_op(DimOp::Const { value: i64::from(value as i32), element: Element::S32 });
        self.host_exprs.insert(v, expr_id);
        v
    }

    fn ensure_s32(&mut self, val: Value, out: &mut Vec<Node>) -> Value {
        if self.values[val].element == Element::S32 {
            return val;
        }
        let c = self.fresh_value(Shape::scalar(Element::S32));
        out.push(Node { op: Op::Convert, operands: vec![val], results: vec![c], captures: Vec::new() });
        if let Some(&src_id) = self.host_exprs.get(&val) {
            let conv_id = self.intern_dim_op(DimOp::Convert { src: src_id, element: Element::S32 });
            self.host_exprs.insert(c, conv_id);
        }
        c
    }

    fn fill(&mut self, body: usize, block: BlockId, scalar_combiner: bool) -> Result<(), Error> {
        if !self.filling.insert(body) {
            return invalid("recursive function call");
        }
        let prev = std::mem::replace(&mut self.in_scalar_combiner, scalar_combiner);
        let args = self.module.blocks[block].args.clone();
        let res = (|| {
            let mut defined_args: Vec<Value> = Vec::with_capacity(args.len());
            for arg in args {
                defined_args.extend(self.define(arg)?);
            }
            let mut while_body_mask: Option<DynDimMask> = None;
            let mut call_func_idx: Option<usize> = None;
            if self.main_body == Some(body) {
                for (param_idx, &arg_val) in defined_args.iter().enumerate() {
                    let flags = self.val_dynamic[arg_val].clone();
                    for (dim_idx, is_dyn) in flags.into_iter().enumerate() {
                        if !is_dyn {
                            continue;
                        }
                        let bound = self.values[arg_val].dims[dim_idx];
                        let slot = self.dynamic_inputs.len();
                        self.dynamic_inputs.push(DynamicInput { param: param_idx, dim: dim_idx, bound });
                        let size_val = self.fresh_value(Shape::scalar(Element::S32));
                        self.bodies[body].nodes.push(Node {
                            op: Op::DynamicDim { slot, bound },
                            operands: Vec::new(),
                            results: vec![size_val],
                            captures: Vec::new(),
                        });
                        self.dim_sizes.insert((arg_val, dim_idx), size_val);
                        let expr_id = self.intern_dim_op(DimOp::Input(slot));
                        self.host_exprs.insert(size_val, expr_id);
                    }
                }
            } else if let Some(inputs) = self.region_inputs.remove(&body) {
                let mask = match &inputs {
                    RegionInputs::While { mask, .. } | RegionInputs::Call { mask, .. } => mask,
                };
                for (k, &(arg_idx, dim_idx)) in mask.iter().enumerate() {
                    let size = self.fresh_value(Shape::scalar(Element::S32));
                    self.dim_sizes.insert((defined_args[arg_idx], dim_idx), size);
                    defined_args.push(size);
                    if let RegionInputs::Call { function, .. } = &inputs {
                        let param = self.intern_dim_op(DimOp::Param(k));
                        self.host_exprs.insert(size, param);
                        self.functions[*function].params.push(Param::default());
                    }
                }
                match inputs {
                    RegionInputs::Call { function, .. } => call_func_idx = Some(function),
                    RegionInputs::While { body: true, mask } => while_body_mask = Some(mask),
                    RegionInputs::While { body: false, .. } => {}
                }
            }
            self.bodies[body].args = defined_args;
            let mut results = self.fill_ops(body, block)?;
            if let Some(mask) = while_body_mask {
                let mut extra_nodes = Vec::new();
                for (arg_idx, dim_idx) in mask {
                    let out_val = results[arg_idx];
                    let out_sz = match self.dim_sizes.get(&(out_val, dim_idx)).copied() {
                        Some(sz) => self.ensure_s32(sz, &mut extra_nodes),
                        None => {
                            let bound = self.values[out_val].dims[dim_idx] as i64;
                            self.emit_s32_const(bound, &mut extra_nodes)
                        }
                    };
                    results.push(out_sz);
                }
                self.bodies[body].nodes.append(&mut extra_nodes);
            } else if let Some(func_idx) = call_func_idx {
                let orig_res_len = results.len();
                let mut extra_nodes = Vec::new();
                let mut res_specs = Vec::new();
                for res_idx in 0..orig_res_len {
                    let out_val = results[res_idx];
                    let rank = self.values[out_val].dims.len();
                    let flags = self.val_dynamic.get(out_val).cloned().unwrap_or_default();
                    for d in 0..rank {
                        let is_dyn = flags.get(d).copied().unwrap_or(false)
                            || self.dim_sizes.contains_key(&(out_val, d));
                        if !is_dyn {
                            continue;
                        }
                        let out_sz = match self.dim_sizes.get(&(out_val, d)).copied() {
                            Some(sz) => self.ensure_s32(sz, &mut extra_nodes),
                            None => {
                                let bound = self.values[out_val].dims[d] as i64;
                                self.emit_s32_const(bound, &mut extra_nodes)
                            }
                        };
                        let expr_opt = self.host_exprs.get(&out_sz).copied();
                        results.push(out_sz);
                        self.functions[func_idx].results.push(None);
                        self.functions[func_idx].spaces.push(Space::Device);
                        res_specs.push((res_idx, d, expr_opt));
                    }
                }
                self.bodies[body].nodes.append(&mut extra_nodes);
                self.call_result_specs.insert(body, res_specs);
            }
            self.bodies[body].results = results;
            Ok(())
        })();
        self.in_scalar_combiner = prev;
        self.filling.remove(&body);
        res
    }

    fn fill_body_now(&mut self, target: usize) -> Result<(), Error> {
        if let Some(pos) = self.open.iter().position(|&(b, _, _)| b == target) {
            let (body, block, scalar_combiner) = self.open.remove(pos).expect("valid index");
            self.fill(body, block, scalar_combiner)?;
        }
        Ok(())
    }

    /// Fills `root_body` and every function body transitively reached by `Op::Call` inside it.
    fn fill_transitive_calls(&mut self, root_body: usize) -> Result<(), Error> {
        let mut stack = vec![root_body];
        let mut seen = HashSet::new();
        while let Some(b) = stack.pop() {
            if !seen.insert(b) {
                continue;
            }
            self.fill_body_now(b)?;
            let callees: Vec<usize> = self.bodies[b]
                .nodes
                .iter()
                .filter_map(|n| match n.op {
                    Op::Call { function } => Some(self.functions[function].body),
                    _ => None,
                })
                .collect();
            stack.extend(callees);
        }
        Ok(())
    }

    fn fill_ops(&mut self, body: usize, block: BlockId) -> Result<Vec<Value>, Error> {
        let ops = self.module.blocks[block].ops.clone();
        let Some((last, ops)) = ops.split_last() else {
            return invalid("a body returns nothing");
        };
        for op in ops {
            let op_name = self.module.ops[*op].name.as_str();
            if op_name == "stablehlo.tuple" {
                let &[res_id] = self.module.ops[*op].results.as_slice() else {
                    return invalid("stablehlo.tuple must have one result");
                };
                let op_ids = self.module.ops[*op].operands.clone();
                let mut children = Vec::with_capacity(op_ids.len());
                for vid in op_ids {
                    let slot = self.slots[vid]
                        .clone()
                        .ok_or_else(|| Error::invalid("a value is used before it is defined"))?;
                    children.push(slot);
                }
                let tuple_slot = ValueSlot::Tuple(children);
                let res_ty = self.module.values[res_id];
                if !self.slot_matches_type(&tuple_slot, res_ty)? {
                    return invalid("stablehlo.tuple result type does not match operands");
                }
                self.slots[res_id] = Some(tuple_slot);
                continue;
            }
            if op_name == "stablehlo.get_tuple_element" {
                let (&[arg_id], &[res_id]) = (
                    self.module.ops[*op].operands.as_slice(),
                    self.module.ops[*op].results.as_slice(),
                ) else {
                    return invalid("stablehlo.get_tuple_element must have one operand and one result");
                };
                let idx = usize::try_from(self.integer(*op, "index")?)
                    .map_err(|_| Error::invalid("negative stablehlo.get_tuple_element index"))?;
                let Some(ValueSlot::Tuple(children)) = self.slots[arg_id].as_ref() else {
                    return invalid("stablehlo.get_tuple_element operand is not a tuple");
                };
                let child = children
                    .get(idx)
                    .cloned()
                    .ok_or_else(|| Error::invalid("stablehlo.get_tuple_element index out of range"))?;
                let res_ty = self.module.values[res_id];
                if !self.slot_matches_type(&child, res_ty)? {
                    return invalid("stablehlo.get_tuple_element result type does not match tuple element");
                }
                self.slots[res_id] = Some(child);
                continue;
            }
            let at = self.bodies[body].nodes.len();
            let (nodes, sizes) = self.node(*op, body, at)?;
            for node in nodes {
                self.track_scalar_and_shape_metadata(&node);
                let expanded = match sizes {
                    Sizes::Defined => vec![node],
                    _ => self.apply_dynamic_semantics(*op, node, sizes)?,
                };
                for n in &expanded {
                    let splat = match (&n.op, &n.operands[..]) {
                        (Op::Constant(literal), _) if literal.splat => Some(literal.bytes.clone()),
                        (Op::Broadcast { .. }, [of]) => self.splats.get(of).cloned(),
                        _ => None,
                    };
                    self.splats.extend(splat.map(|bytes| (n.results[0], bytes)));
                }
                self.bodies[body].nodes.extend(expanded);
            }
        }
        if !matches!(self.module.ops[*last].name.as_str(), "func.return" | "stablehlo.return" | "sdy.return") {
            return invalid(format!("a body ends in {}", self.module.ops[*last].name));
        }
        self.operands(*last)
    }

    fn operands(&self, op: OpId) -> Result<Vec<Value>, Error> {
        let mut flat = Vec::with_capacity(self.module.ops[op].operands.len());
        for &value in &self.module.ops[op].operands {
            let slot = self.slots[value]
                .as_ref()
                .ok_or_else(|| Error::invalid("a value is used before it is defined"))?;
            slot.flatten(&mut flat);
        }
        Ok(flat)
    }

    // --- operations ---------------------------------------------------------------------------

    fn node(&mut self, op: OpId, body: usize, at: usize) -> Result<(Vec<Node>, Sizes), Error> {
        let name = self.module.ops[op].name.clone();
        let allows_tuples = matches!(
            name.as_str(),
            "func.call"
                | "stablehlo.while"
                | "stablehlo.if"
                | "stablehlo.case"
                | "stablehlo.optimization_barrier"
                | "stablehlo.custom_call"
                | "stablehlo.composite"
        );
        if !allows_tuples {
            for &vid in self.module.ops[op].operands.iter().chain(&self.module.ops[op].results) {
                if matches!(self.module.types[self.module.values[vid]], Type::Tuple(_)) {
                    return invalid(format!("{name} does not accept tuple values"));
                }
            }
        }
        let operands = self.operands(op)?;
        let raw_results = self.module.ops[op].results.clone();
        let mut results = Vec::with_capacity(raw_results.len());
        for value in raw_results {
            results.extend(self.define(value)?);
        }
        let ins: Vec<Shape> = operands.iter().map(|value| self.values[*value].clone()).collect();
        let outs: Vec<Shape> = results.iter().map(|value| self.values[*value].clone()).collect();
        let found = self.op(op, &name, &operands, &ins, &outs)?;
        if name == "chlo.constant_like"
            && let ([src], [res]) = (&operands[..], &results[..])
        {
            for (d, sz) in self.value_dyn_dims(*src) {
                self.dim_sizes.insert((*res, d), sz);
            }
        }
        let origin = self.origin(op);
        if origin != Origin::default() {
            self.origins.extend(results.iter().map(|value| (*value, origin.clone())));
        }
        if self.is_no_fusion(op) {
            self.no_fusion.extend(results.iter().copied());
        }
        let known_bodies = self.bodies.len();
        let original = results.iter().find_map(|r| self.origins.get(r)).cloned();
        let mut expr = Expression { operands, results };
        let mut sizes = Sizes::Infer;
        let known = self.values.len();
        let nodes = match found {
            Import::Expand => {
                if matches!(name.as_str(), "stablehlo.real_dynamic_slice" | "stablehlo.dynamic_pad" | "stablehlo.dynamic_gather") {
                    sizes = Sizes::Defined;
                }
                self.composed(op, &name, expr)?
            }
            Import::Scatter(spec) => {
                sizes = Sizes::Defined;
                self.lower_multi_op_scatter(op, &expr, spec)?
            }
            Import::Layouts(call, layouts) => self.custom_layout(expr, *call, layouts),
            Import::CacheWrite(rows) => {
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                maker.cache_write(rows, expr.operands[0], expr.operands[1], expr.results[0]);
                maker.nodes
            }
            Import::Native(Op::Compare(direction))
                if ins[0].element.class() == Class::Float && self.comparison_order(op) == Some("WEAKORDER") =>
            {
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                let value = maker.weak_compare(direction, expr.operands[0], expr.operands[1]);
                maker.becomes(value, expr.results[0]);
                maker.nodes
            }
            Import::Native(Op::Grouped(kind)) => {
                let attrs = self.composite_attrs(op).expect("a parsed ragged product");
                let tf32 = self.allows_tf32(field(attrs, "precision_config"));
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                maker.grouped(kind, &expr.bind(Op::Grouped(kind)), tf32);
                maker.nodes
            }
            primitive => {
                let op_kind = match primitive {
                    Import::Extent(value) => {
                        expr.operands = vec![value];
                        Op::Same
                    }
                    Import::SetDimension(dim, value) => {
                        sizes = Sizes::Set(dim, value);
                        expr.operands.truncate(1);
                        Op::Same
                    }
                    Import::Shaped(op, vector) => {
                        sizes = Sizes::Vector(vector);
                        expr.operands.pop();
                        op
                    }
                    Import::Native(kind) => {
                        match &kind {
                            Op::Constant(_) => expr.operands.clear(),
                            Op::Same if name == "stablehlo.scatter" => expr.operands.truncate(1),
                            Op::Slice { .. } if name == "stablehlo.real_dynamic_slice" => expr.operands.truncate(1),
                            Op::Gather(_) if name == "stablehlo.dynamic_gather" => expr.operands.truncate(2),
                            Op::Pad { .. } if name == "stablehlo.dynamic_pad" => expr.operands.truncate(2),
                            Op::Binary(Binary::Multiply) if name == "chlo.square" => expr.operands.push(expr.operands[0]),
                            Op::Constrain(sharding) if name == "stablehlo.custom_call"
                                && self.text(op, "call_target_name")? == "xla.sdy.FuncResultSharding" =>
                            {
                                self.func_result_shardings.insert(expr.results[0], sharding.clone());
                            }
                            _ => {}
                        }
                        kind
                    }
                    _ => unreachable!(),
                };
                let node = expr.bind(op_kind);
                self.record_roundtrip_manual(body, at, op, &node)?;
                vec![node]
            }
        };
        // Propagate the source op's location name/source (without duplicating checkpoint labels
        // onto intermediates) onto any newly synthesized work ops (`Op::Dot` / `Op::Grouped`) so
        // `chlo.ragged_dot`, `stablehlo.convolution`, `qr`/`eigh`, and expanded `dot_general`
        // retain `model_flops` remat provenance across both Host and Device.
        if let Some(origin) = original {
            let propagated = Origin { name: origin.name, source: origin.source, names: Vec::new() };
            if propagated != Origin::default() {
                let mut propagate_slice = |slice: &[Node]| {
                    for inner in slice {
                        if crate::kernel::is_work_op(&inner.op) {
                            for &r in &inner.results {
                                self.origins.entry(r).or_insert_with(|| propagated.clone());
                            }
                        }
                    }
                };
                propagate_slice(&nodes);
                for body in &self.bodies[known_bodies..] {
                    propagate_slice(&body.nodes);
                }
            }
        }
        if self.is_no_fusion(op) {
            for inner in &nodes {
                self.no_fusion.extend(inner.results.iter().copied());
            }
            for body in &self.bodies[known_bodies..] {
                for inner in &body.nodes {
                    self.no_fusion.extend(inner.results.iter().copied());
                }
            }
        }
        self.values[known..].iter().try_for_each(Shape::check)?;
        while self.val_dynamic.len() < self.values.len() {
            let rank = self.values[self.val_dynamic.len()].dims.len();
            self.val_dynamic.push(vec![false; rank]);
        }
        Ok((nodes, sizes))
    }

    fn frontend_attrs(&self, op: OpId) -> &[(String, AttrId)] {
        match self.attr(op, "mhlo.frontend_attributes").map(|attr| &self.module.attrs[attr]) {
            Some(Attr::Dict(items)) => items,
            _ => &[],
        }
    }

    /// Whether `op` carries Dew's forced-portable opt-out `mhlo.frontend_attributes = {rime_no_fusion = "1"}`.
    fn is_no_fusion(&self, op: OpId) -> bool {
        field(self.frontend_attrs(op), "rime_no_fusion")
            .is_some_and(|attr| matches!(&self.module.attrs[attr], Attr::String(value) if value == "1"))
    }

    /// Where `op` was made, as its location says, and the names `checkpoint_name` gave it, which JAX writes among XLA's
    /// annotations of it (`checkpoint_name.<n>.<name>` of `mhlo.frontend_attributes`).
    fn origin(&self, op: OpId) -> Origin {
        let at = self.module.ops[op].location;
        let name = at.and_then(|at| self.module.location_name(at)).map(str::to_owned);
        let source = at.and_then(|at| self.module.location_source(at)).map(|(file, line)| (file.to_owned(), line));
        let checkpoint = |key: &str| key.strip_prefix("checkpoint_name.")?.split_once('.').map(|(_, name)| name.to_owned());
        let names = self.frontend_attrs(op).iter().filter_map(|(key, _)| checkpoint(key)).collect();
        Origin { name, source, names }
    }

    fn custom_layout(&mut self, node: Expression, mut call: CustomCall, (op_layouts, res_layouts): CustomLayoutPair) -> Vec<Node> {
        let mut prefix = Vec::new();
        let mut suffix = Vec::new();
        let mut operands = node.operands;
        let mut results = node.results;
        let mut op_logical = vec![None; operands.len()];
        let mut res_logical = vec![None; results.len()];
        for (i, m2m_opt) in op_layouts.into_iter().enumerate() {
            if let Some(m2m) = m2m_opt {
                let logical_shape = self.values[operands[i]].clone();
                let p = crate::options::major_to_minor(&m2m);
                let phys_dims = crate::options::permute_dims(&logical_shape.dims, &m2m);
                let phys_val = self.fresh_value(Shape { element: logical_shape.element, dims: phys_dims });
                prefix.push(Node {
                    op: Op::transpose(p, &logical_shape.dims),
                    operands: vec![operands[i]],
                    results: vec![phys_val],
                    captures: Vec::new(),
                });
                operands[i] = phys_val;
                op_logical[i] = Some(logical_shape.dims);
            }
        }
        for (j, layout) in res_layouts.into_iter().enumerate() {
            if layout.order.is_none() && layout.tile_sizes.is_empty() { continue; }
            let orig = results[j];
            let Shape { element, dims } = self.values[orig].clone();
            let mut physical = if layout.tile_sizes.is_empty() {
                crate::options::permute_dims(&dims, layout.order.as_ref().unwrap())
            } else {
                layout.physical.clone()
            };
            let mut value = self.fresh_value(Shape { element, dims: physical.clone() });
            results[j] = value;
            res_logical[j] = Some(dims);
            for bounds in layout.untile() {
                let rank = bounds.len();
                let start = physical.len() - 2 * rank;
                let mut order: Vec<_> = (0..start).collect();
                let mut joined = physical[..start].to_vec();
                for i in start..start + rank {
                    order.extend([i, i + rank]);
                    joined.push(physical[i] * physical[i + rank]);
                }
                let transposed = order.iter().map(|&i| physical[i]).collect();
                let tmp = self.fresh_value(Shape { element, dims: transposed });
                suffix.push(Node { op: Op::transpose(order, &physical), operands: vec![value], results: vec![tmp], captures: vec![] });
                value = self.fresh_value(Shape { element, dims: joined.clone() });
                suffix.push(Node { op: Op::Reshape, operands: vec![tmp], results: vec![value], captures: vec![] });
                physical = joined;
                if &physical[start..] != bounds {
                    physical[start..].copy_from_slice(bounds);
                    let trimmed = self.fresh_value(Shape { element, dims: physical.clone() });
                    let op = Op::Slice { start: vec![0; physical.len()], stride: vec![1; physical.len()] };
                    suffix.push(Node { op, operands: vec![value], results: vec![trimmed], captures: vec![] });
                    value = trimmed;
                }
            }
            let op = match layout.order {
                Some(order) => Op::transpose(crate::options::inverse_perm(&crate::options::major_to_minor(&order)), &physical),
                None => Op::Same,
            };
            suffix.push(Node { op, operands: vec![value], results: vec![orig], captures: vec![] });
        }
        if op_logical.iter().any(Option::is_some) {
            call.operand_logical_dims = op_logical;
        }
        if res_logical.iter().any(Option::is_some) {
            call.result_logical_dims = res_logical;
        }
        prefix.push(Node { op: Op::CustomCall(Box::new(call)), operands, results, captures: Vec::new() });
        prefix.extend(suffix);
        prefix
    }

    fn composed(&mut self, op: OpId, name: &str, node: Expression) -> Result<Vec<Node>, Error> {
        let shape = |builder: &Self, value: Value| builder.values[value].clone();
        let mut done = None;
        match (name, &node.operands[..], &node.results[..]) {
            ("stablehlo.custom_call", inputs, outputs) => {
                let target = self.text(op, "call_target_name")?;
                let (a, matrix, vector) = match (target.as_str(), inputs, outputs) {
                    ("Qr" | "Eigh", [a], [matrix, vector]) | ("ProductOfElementaryHouseholderReflectors", [a, vector], [matrix]) =>
                        (*a, *matrix, *vector),
                    _ => return Ok(vec![node.bind(Op::Unknown(name.into()))]),
                };
                let Shape { element, dims } = shape(self, a);
                let [batch @ .., m, n] = dims.as_slice() else {
                    return invalid(format!("{target} needs a matrix, got {dims:?}"));
                };
                let eigen = target == "Eigh";
                let product = inputs.len() == 2;
                let expected = if eigen { element.part() } else { element };
                let valid = self.values[vector].dims.split_last().is_some_and(|(k, leading)| {
                    leading == batch && if product { m >= n && k <= n } else { k == m.min(n) && (!eigen || m == n) }
                });
                if !valid || self.values[a] != self.values[matrix] || self.values[vector].element != expected
                    || !matches!(element.class(), Class::Float | Class::Complex) || !element.is_number()
                {
                    return invalid(format!("{target} has incompatible matrix and vector shapes: {dims:?}, {:?}", self.values[vector]));
                }
                let config = if eigen {
                    let config = self.text(op, "backend_config")?;
                    let Some(eigen) = crate::composed::Eigen::read(&config) else { return self.unfit(op, "backend_config") };
                    Some(eigen)
                } else { None };
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                if let Some(config) = config {
                    maker.eigh(config, a, [matrix, vector]);
                } else if product {
                    maker.householder_product(a, vector, matrix);
                } else {
                    maker.qr(a, [matrix, vector]);
                }
                done = Some(maker.nodes);
            }
            ("stablehlo.rng_bit_generator", [state], [after, bits]) => {
                let algorithm = match self.value(op, "rng_algorithm")? {
                    Attr::Case(name) if name == "THREE_FRY" => Algorithm::ThreeFry,
                    // What it is by default is up to whoever runs it, and with XLA this.
                    Attr::Case(name) if matches!(name.as_str(), "DEFAULT" | "PHILOX") => Algorithm::Philox,
                    _ => return self.unfit(op, "rng_algorithm"),
                };
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                done = maker.random(algorithm, *state, [*after, *bits]).then_some(maker.nodes);
            }
            (name @ ("stablehlo.batch_norm_inference" | "stablehlo.batch_norm_training" | "stablehlo.batch_norm_grad"), ..) => {
                let epsilon = match self.value(op, "epsilon")? {
                    Attr::Float { ty, bits } => self.float(*ty, *bits),
                    _ => None,
                };
                let Some(epsilon) = epsilon else { return self.unfit(op, "epsilon") };
                let norm = match name {
                    "stablehlo.batch_norm_inference" => Norm::Inference,
                    "stablehlo.batch_norm_training" => Norm::Training,
                    _ => Norm::Grad,
                };
                // Which operands and results are shaped like the operand; the others have one element for each feature.
                let (ins, outs): (&[bool], &[bool]) = match norm {
                    Norm::Inference => (&[true, false, false, false, false], &[true]),
                    Norm::Training => (&[true, false, false], &[true, false, false]),
                    Norm::Grad => (&[true, false, false, false, true], &[true, false, false]),
                };
                if node.operands.len() != ins.len() || node.results.len() != outs.len() {
                    return self.unfit(op, "operands");
                }
                let x = shape(self, node.operands[0]);
                let Some(feature) = usize::try_from(self.integer(op, "feature_index")?).ok().filter(|dim| *dim < x.dims.len()) else {
                    return self.unfit(op, "feature_index");
                };
                let features = Shape { element: x.element, dims: vec![x.dims[feature]] };
                let fits = x.element.class() == Class::Float
                    && x.element.is_number()
                    && node.operands.iter().chain(&node.results).zip(ins.iter().chain(outs)).all(|(value, is_wide)| {
                        shape(self, *value) == if *is_wide { x.clone() } else { features.clone() }
                    });
                if fits {
                    let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                    maker.normalized(norm, &node.operands, &node.results, epsilon, feature);
                    done = Some(maker.nodes);
                }
            }
            ("stablehlo.fft", [value], [result]) => {
                let kind = match self.value(op, "fft_type")? {
                    Attr::Case(name) if name == "FFT" => Fourier::Fft,
                    Attr::Case(name) if name == "IFFT" => Fourier::Ifft,
                    Attr::Case(name) if name == "RFFT" => Fourier::Rfft,
                    Attr::Case(name) if name == "IRFFT" => Fourier::Irfft,
                    _ => return self.unfit(op, "fft_type"),
                };
                let lengths: Option<Vec<u64>> =
                    self.integers(op, "fft_length")?.into_iter().map(|n| u64::try_from(n).ok().filter(|n| *n > 0)).collect();
                let (from, to) = (shape(self, *value), shape(self, *result));
                // The transformed dimensions are the last ones, of those lengths, but for the half and one of what a
                // transform of real numbers makes and its inverse reads.
                let fits = lengths.as_ref().is_some_and(|lengths| {
                    let (k, rank) = (lengths.len(), from.dims.len());
                    let whole = |dims: &[u64]| -> Option<Vec<u64>> {
                        (rank >= k).then(|| dims[..rank - k].iter().chain(lengths).copied().collect())
                    };
                    let halved = |dims: &[u64]| whole(dims).map(|mut dims| {
                        dims[rank - 1] = lengths[k - 1] / 2 + 1;
                        dims
                    });
                    let complex = |shape: &Shape| shape.element.class() == Class::Complex;
                    (1..=3).contains(&k)
                        && to.dims.len() == rank
                        && match kind {
                            Fourier::Fft | Fourier::Ifft => complex(&from) && to == from && whole(&from.dims) == Some(from.dims.clone()),
                            Fourier::Rfft => {
                                complex(&to) && to.element.part() == from.element && from.element.class() == Class::Float
                                    && whole(&from.dims) == Some(from.dims.clone()) && halved(&from.dims) == Some(to.dims.clone())
                            }
                            Fourier::Irfft => {
                                complex(&from) && from.element.part() == to.element
                                    && whole(&from.dims) == Some(to.dims.clone()) && halved(&from.dims) == Some(from.dims.clone())
                            }
                        }
                });
                if let (true, Some(lengths)) = (fits, lengths) {
                    let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                    maker.fourier(kind, &lengths, *value, *result);
                    done = Some(maker.nodes);
                }
            }
            ("stablehlo.collective_broadcast", inputs, outputs)
                if !outputs.is_empty()
                    && (inputs.len() == outputs.len() || inputs.len() == outputs.len() + 1) =>
            {
                // StableHLO uses a `UnitAttr` (`has_dynamic_root`); VHLO uses `Bool(true)`.
                // When present, the trailing operand is a rank-1 `i32` tensor of length
                // `data_ins.len()` giving one group-relative root index (`0..group.len()`) per operand.
                let dynamic_root = matches!(
                    self.attr(op, "has_dynamic_root").map(|a| &self.module.attrs[a]),
                    Some(Attr::Unit | Attr::Bool(true))
                );
                let (data_ins, root_vec) = if dynamic_root {
                    if inputs.len() != outputs.len() + 1 {
                        return invalid("stablehlo.collective_broadcast with has_dynamic_root needs root_indices operand");
                    }
                    let (roots, rest) = inputs.split_last().expect("non-empty");
                    let rshape = shape(self, *roots);
                    if rshape.dims != [rest.len() as u64] || rshape.element != Element::S32 {
                        return invalid(
                            "stablehlo.collective_broadcast dynamic root_indices must be tensor<Nxi32> matching operand count",
                        );
                    }
                    (rest, Some(*roots))
                } else {
                    if inputs.len() != outputs.len() {
                        return invalid("stablehlo.collective_broadcast operand/result count mismatch");
                    }
                    (inputs, None)
                };
                if data_ins.iter().zip(outputs).any(|(&a, &b)| shape(self, a) != shape(self, b)) {
                    return invalid("stablehlo.collective_broadcast operand and result shapes differ");
                }
                let mut groups = self.groups(op, "collective_broadcast")?;
                let total = self.replicas * self.partitions;
                let partial = groups.iter().map(Vec::len).sum::<usize>() < total as usize;
                let mut lowered = Vec::new();
                if groups.len() == total as usize {
                    for (&inp, &out) in data_ins.iter().zip(outputs) {
                        lowered.push(Node { op: Op::Same, operands: vec![inp], results: vec![out], captures: Vec::new() });
                    }
                } else {
                    // Map this device's global rank (`replica_id * partitions + partition_id`) to
                    // its 0-based position `my_pos : S32` inside its replica group.
                    let make_u32_const = |b: &mut Self, v: u32, nodes: &mut Vec<Node>| -> Value {
                        let id = b.fresh_value(Shape::scalar(Element::U32));
                        nodes.push(Node {
                            op: Op::Constant(Literal { bytes: v.to_le_bytes().to_vec(), splat: true }),
                            operands: Vec::new(),
                            results: vec![id],
                            captures: Vec::new(),
                        });
                        id
                    };
                    let my_rank = if self.replicas == 1 {
                        let id = self.fresh_value(Shape::scalar(Element::U32));
                        lowered.push(Node { op: Op::PartitionId, operands: Vec::new(), results: vec![id], captures: Vec::new() });
                        id
                    } else if self.partitions == 1 {
                        let id = self.fresh_value(Shape::scalar(Element::U32));
                        lowered.push(Node { op: Op::ReplicaId, operands: Vec::new(), results: vec![id], captures: Vec::new() });
                        id
                    } else {
                        let r = self.fresh_value(Shape::scalar(Element::U32));
                        lowered.push(Node { op: Op::ReplicaId, operands: Vec::new(), results: vec![r], captures: Vec::new() });
                        let p = self.fresh_value(Shape::scalar(Element::U32));
                        lowered.push(Node { op: Op::PartitionId, operands: Vec::new(), results: vec![p], captures: Vec::new() });
                        let stride = make_u32_const(self, self.partitions, &mut lowered);
                        let mul = self.fresh_value(Shape::scalar(Element::U32));
                        lowered.push(Node { op: Op::Binary(Binary::Multiply), operands: vec![r, stride], results: vec![mul], captures: Vec::new() });
                        let sum = self.fresh_value(Shape::scalar(Element::U32));
                        lowered.push(Node { op: Op::Binary(Binary::Add), operands: vec![mul, p], results: vec![sum], captures: Vec::new() });
                        sum
                    };
                    let mut pos_bytes = Vec::with_capacity(total as usize * 4);
                    let mut pos_by_dev = vec![-1i32; total as usize];
                    for g in &groups {
                        for (pos, &dev) in g.iter().enumerate() {
                            pos_by_dev[dev as usize] = pos as i32;
                        }
                    }
                    // A nonparticipant contributes zero to its own singleton reduction.
                    for (rank, pos) in pos_by_dev.into_iter().enumerate() {
                        if pos < 0 {
                            groups.push(vec![rank as u32]);
                        }
                        pos_bytes.extend_from_slice(&pos.to_le_bytes());
                    }
                    let pos_tbl = self.fresh_value(Shape { element: Element::S32, dims: vec![u64::from(total)] });
                    lowered.push(Node {
                        op: Op::Constant(Literal { bytes: pos_bytes, splat: false }),
                        operands: Vec::new(),
                        results: vec![pos_tbl],
                        captures: Vec::new(),
                    });
                    let pos_1d = self.fresh_value(Shape { element: Element::S32, dims: vec![1] });
                    lowered.push(Node { op: Op::DynamicSlice, operands: vec![pos_tbl, my_rank], results: vec![pos_1d], captures: Vec::new() });
                    let my_pos = self.fresh_value(Shape::scalar(Element::S32));
                    lowered.push(Node { op: Op::Reshape, operands: vec![pos_1d], results: vec![my_pos], captures: Vec::new() });
                    let static_is_root = if root_vec.is_none() {
                        let zero_s32 = self.emit_s32_const(0, &mut lowered);
                        let eq = self.fresh_value(Shape::scalar(Element::Pred));
                        lowered.push(Node { op: Op::Compare(Compare::Eq), operands: vec![my_pos, zero_s32], results: vec![eq], captures: Vec::new() });
                        Some(eq)
                    } else {
                        None
                    };
                    // Bit-exact broadcast: root contributes raw bytes (`U32` when 4B-aligned, else `U8`),
                    // non-roots contribute 0; `AllReduce(Add)` recovers exact bits on every rank.
                    let mut masked_inputs = Vec::with_capacity(data_ins.len());
                    let mut reduced_outputs = Vec::with_capacity(data_ins.len());
                    let mut post_cast: Vec<(Value, Value, Shape)> = Vec::new();
                    for (op_idx, (&inp, &out)) in data_ins.iter().zip(outputs).enumerate() {
                        let sh = shape(self, inp);
                        let nbytes = sh.bytes();
                        if nbytes == 0 {
                            lowered.push(Node { op: Op::Same, operands: vec![inp], results: vec![out], captures: Vec::new() });
                            continue;
                        }
                        let is_root = match (static_is_root, root_vec) {
                            (Some(flag), _) => flag,
                            (None, Some(roots)) => {
                                let rk_1d = self.fresh_value(Shape { element: Element::S32, dims: vec![1] });
                                lowered.push(Node {
                                    op: Op::Slice { start: vec![op_idx as u64], stride: vec![1] },
                                    operands: vec![roots],
                                    results: vec![rk_1d],
                                    captures: Vec::new(),
                                });
                                let rk = self.fresh_value(Shape::scalar(Element::S32));
                                lowered.push(Node { op: Op::Reshape, operands: vec![rk_1d], results: vec![rk], captures: Vec::new() });
                                let eq = self.fresh_value(Shape::scalar(Element::Pred));
                                lowered.push(Node { op: Op::Compare(Compare::Eq), operands: vec![my_pos, rk], results: vec![eq], captures: Vec::new() });
                                if partial {
                                    let zero = self.emit_s32_const(0, &mut lowered);
                                    let member = self.fresh_value(Shape::scalar(Element::Pred));
                                    let selected = self.fresh_value(Shape::scalar(Element::Pred));
                                    lowered.push(Node { op: Op::Compare(Compare::Ge), operands: vec![my_pos, zero], results: vec![member], captures: Vec::new() });
                                    lowered.push(Node { op: Op::Binary(Binary::And), operands: vec![eq, member], results: vec![selected], captures: Vec::new() });
                                    selected
                                } else {
                                    eq
                                }
                            }
                            (None, None) => unreachable!(),
                        };
                        let (word_el, word_count) = if nbytes.is_multiple_of(4) {
                            (Element::U32, (nbytes / 4) as u64)
                        } else {
                            (Element::U8, nbytes as u64)
                        };
                        let flat_sh = Shape { element: word_el, dims: vec![word_count] };
                        let as_words = if sh.element.bytes() == word_el.bytes() {
                            let flat_in = self.fresh_value(Shape { element: sh.element, dims: vec![word_count] });
                            lowered.push(Node { op: Op::Reshape, operands: vec![inp], results: vec![flat_in], captures: Vec::new() });
                            let bc = self.fresh_value(flat_sh.clone());
                            lowered.push(Node { op: Op::Bitcast, operands: vec![flat_in], results: vec![bc], captures: Vec::new() });
                            bc
                        } else {
                            // Reinterpret bytes via `U8` packing (`BitcastBytes`) then `Reshape`/`Bitcast`.
                            let in_elem_bytes = sh.element.bytes() as u64;
                            let as_u8_nd = if in_elem_bytes == 1 {
                                let bc = self.fresh_value(Shape { element: Element::U8, dims: sh.dims.clone() });
                                lowered.push(Node { op: Op::Bitcast, operands: vec![inp], results: vec![bc], captures: Vec::new() });
                                bc
                            } else {
                                let mut dims_u8 = sh.dims.clone();
                                dims_u8.push(in_elem_bytes);
                                let bc = self.fresh_value(Shape { element: Element::U8, dims: dims_u8 });
                                lowered.push(Node { op: Op::BitcastBytes, operands: vec![inp], results: vec![bc], captures: Vec::new() });
                                bc
                            };
                            if word_el == Element::U8 {
                                let flat_u8 = self.fresh_value(flat_sh.clone());
                                lowered.push(Node { op: Op::Reshape, operands: vec![as_u8_nd], results: vec![flat_u8], captures: Vec::new() });
                                flat_u8
                            } else {
                                let packed_u8 = self.fresh_value(Shape { element: Element::U8, dims: vec![word_count, 4] });
                                lowered.push(Node { op: Op::Reshape, operands: vec![as_u8_nd], results: vec![packed_u8], captures: Vec::new() });
                                let flat_u32 = self.fresh_value(flat_sh.clone());
                                lowered.push(Node { op: Op::BitcastBytes, operands: vec![packed_u8], results: vec![flat_u32], captures: Vec::new() });
                                flat_u32
                            }
                        };
                        let zero_s = self.fresh_value(Shape::scalar(word_el));
                        lowered.push(Node {
                            op: Op::Constant(Literal { bytes: vec![0; word_el.bytes()], splat: true }),
                            operands: Vec::new(),
                            results: vec![zero_s],
                            captures: Vec::new(),
                        });
                        let zero_v = self.fresh_value(flat_sh.clone());
                        lowered.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![zero_s], results: vec![zero_v], captures: Vec::new() });
                        let masked = self.fresh_value(flat_sh.clone());
                        lowered.push(Node { op: Op::Select, operands: vec![is_root, as_words, zero_v], results: vec![masked], captures: Vec::new() });
                        let reduced = self.fresh_value(flat_sh);
                        masked_inputs.push(masked);
                        reduced_outputs.push(reduced);
                        post_cast.push((reduced, out, sh));
                    }
                    if !masked_inputs.is_empty() {
                        lowered.push(Node {
                            op: Op::Exchange(Exchange { kind: Kind::AllReduce(Binary::Add), groups }),
                            operands: masked_inputs,
                            results: reduced_outputs,
                            captures: Vec::new(),
                        });
                    }
                    for (reduced, out, sh) in post_cast {
                        let word_el = shape(self, reduced).element;
                        let word_count = shape(self, reduced).dims[0];
                        if sh.element.bytes() == word_el.bytes() {
                            let bc = self.fresh_value(Shape { element: sh.element, dims: vec![word_count] });
                            lowered.push(Node { op: Op::Bitcast, operands: vec![reduced], results: vec![bc], captures: Vec::new() });
                            lowered.push(Node { op: Op::Reshape, operands: vec![bc], results: vec![out], captures: Vec::new() });
                        } else {
                            let out_elem_bytes = sh.element.bytes() as u64;
                            let flat_u8 = if word_el == Element::U8 {
                                reduced
                            } else {
                                let unpacked = self.fresh_value(Shape { element: Element::U8, dims: vec![word_count, 4] });
                                lowered.push(Node { op: Op::BitcastBytes, operands: vec![reduced], results: vec![unpacked], captures: Vec::new() });
                                unpacked
                            };
                            if out_elem_bytes == 1 {
                                let shaped_u8 = self.fresh_value(Shape { element: Element::U8, dims: sh.dims.clone() });
                                lowered.push(Node { op: Op::Reshape, operands: vec![flat_u8], results: vec![shaped_u8], captures: Vec::new() });
                                lowered.push(Node { op: Op::Bitcast, operands: vec![shaped_u8], results: vec![out], captures: Vec::new() });
                            } else {
                                let mut dims_u8 = sh.dims.clone();
                                dims_u8.push(out_elem_bytes);
                                let shaped_u8 = self.fresh_value(Shape { element: Element::U8, dims: dims_u8 });
                                lowered.push(Node { op: Op::Reshape, operands: vec![flat_u8], results: vec![shaped_u8], captures: Vec::new() });
                                lowered.push(Node { op: Op::BitcastBytes, operands: vec![shaped_u8], results: vec![out], captures: Vec::new() });
                            }
                        }
                    }
                }
                done = Some(lowered);
            }
            ("stablehlo.dot_general", [_, _, ..], [result]) => {
                done = Some(self.dot_general(op, &node.operands, *result)?);
            }
            ("stablehlo.bitcast_convert", [value], [result]) => {
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                done = maker.resized(*value, *result).then_some(maker.nodes);
            }
            ("stablehlo.reduce_precision", [value], [result]) => {
                if shape(self, *value) != shape(self, *result) {
                    return invalid(format!("{name} changes the shape of its operand"));
                }
                let bits = |name: &str| self.integer(op, name).map(|bits| u32::try_from(bits).unwrap_or(0));
                let bits = (bits("exponent_bits")?, bits("mantissa_bits")?);
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                done = maker.cut(*value, bits, *result).then_some(maker.nodes);
            }
            // Factorizations use the real component type on the diagonal.
            ("stablehlo.cholesky" | "stablehlo.triangular_solve", operands, [result])
                if matches!((name, operands.len()), ("stablehlo.cholesky", 1) | ("stablehlo.triangular_solve", 2))
                    && operands.iter().all(|of| {
                        let element = shape(self, *of).element;
                        matches!(element.class(), Class::Float | Class::Complex) && element.is_number()
                    }) =>
            {
                let truth = |name: &str| matches!(self.attr(op, name).map(|attr| &self.module.attrs[attr]), Some(Attr::Bool(true)));
                let (lower, left, unit) = (truth("lower"), truth("left_side"), truth("unit_diagonal"));
                let (turned, conjugate) = match (name, self.attr(op, "transpose_a").map(|attr| &self.module.attrs[attr])) {
                    ("stablehlo.cholesky", _) => (false, false),
                    (_, Some(Attr::Case(how))) if how == "NO_TRANSPOSE" => (false, false),
                    (_, Some(Attr::Case(how))) if how == "TRANSPOSE" => (true, false),
                    (_, Some(Attr::Case(how))) if how == "ADJOINT" => (true, true),
                    _ => return self.unfit(op, "transpose_a"),
                };
                // Square matrices of one type and of the same leading dimensions, of as many rows as `b` has where they meet it.
                let dims: Vec<Vec<u64>> = operands.iter().map(|of| shape(self, *of).dims).collect();
                let a = &dims[0];
                let rank = a.len();
                let elements: Vec<Element> = operands.iter().map(|of| shape(self, *of).element).collect();
                let fits = rank >= 2
                    && elements.iter().all(|element| *element == elements[0])
                    && a[rank - 1] == a[rank - 2]
                    && shape(self, *result) == shape(self, *operands.last().unwrap_or(result))
                    && dims.get(1).is_none_or(|b| {
                        b.len() == rank && b[..rank - 2] == a[..rank - 2] && b[if left { rank - 2 } else { rank - 1 }] == a[rank - 1]
                    });
                if !fits {
                    return invalid(format!("{name} of matrices that do not fit: {dims:?}"));
                }
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                match operands {
                    [a] => maker.cholesky(*a, !lower, *result),
                    [a, b] => {
                        let a = if conjugate { maker.conjugate(*a) } else { *a };
                        maker.triangular_solve([a, *b], (left, lower, unit, turned), *result);
                    }
                    _ => return invalid(format!("{name} of {} operands", operands.len())),
                }
                done = Some(maker.nodes);
            }
            ("stablehlo.select_and_scatter", [x, source, init], [result]) => {
                let sizes = self.integers(op, "window_dimensions")?;
                let windows = self.moves(op, sizes, ["window_strides", "base_dilations", "window_dilations"])?;
                let [of, given, start] = [*x, *source, *init].map(|value| shape(self, value));
                let to = windows.as_ref().filter(|windows| windows.size.len() == of.dims.len());
                let to = to.and_then(|windows| windows.count(&of.dims));
                let fits = to.is_some_and(|dims| given == Shape { element: of.element, dims });
                let Some(windows) = windows.filter(|_| {
                    fits && start == Shape::scalar(of.element) && shape(self, *result) == of
                }) else {
                    return invalid(format!("{name} has windows that do not fit its operands"));
                };
                // Elements that are only moved are not compared or added up here.
                let ways = self.compares(op, 0).zip(self.combines(op, 1)).filter(|_| of.element.is_number());
                if let Some(ways) = ways {
                    let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                    maker.select_and_scatter([*x, *source, *init], &windows, ways, *result);
                    done = Some(maker.nodes);
                }
            }
            ("stablehlo.reduce_window", operands, results) if operands.len() == 2 * results.len() && !results.is_empty() => {
                let (inputs, inits) = operands.split_at(results.len());
                let of = shape(self, inputs[0]);
                let rank = of.dims.len();
                let sizes = self.integers(op, "window_dimensions")?;
                let windows = self.moves(op, sizes, ["window_strides", "base_dilations", "window_dilations"])?;
                let to = windows.as_ref().filter(|windows| windows.size.len() == rank).and_then(|windows| windows.count(&of.dims));
                let fits = inputs.iter().zip(inits).zip(results).all(|((input, init), result)| {
                    let (input, result) = (shape(self, *input), shape(self, *result));
                    input.dims == of.dims
                        && Some(&result.dims) == to.as_ref()
                        && [result.element, shape(self, *init).element] == [input.element; 2]
                        && shape(self, *init).dims.is_empty()
                });
                let Some(windows) = windows.filter(|_| fits) else {
                    return invalid(format!("{name} has windows that do not fit its operands"));
                };
                if let Some(other) = self.other_than_each(op) {
                    return Ok(vec![node.bind(Op::Unknown(format!("{name} by {other}")))]);
                }
                let by = self.combines(op, 0).filter(|by| {
                    self.splats.get(&inits[0]).is_some_and(|init| is_worth_nothing(of.element, *by, init))
                });
                let allow_chunked = !self.is_no_fusion(op)
                    && !(of.element == Element::F32
                        && by == Some(Binary::Add)
                        && self.splats.get(&inits[0]).is_some_and(|b| b == &(-0.0f32).to_le_bytes()));
                let body = self.region(op, 0)?;
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                maker.window((inputs, inits), &windows, (body, by), results, &mut self.functions, allow_chunked);
                done = Some(maker.nodes);
            }
            ("chlo.scan", operands, results) => {
                done = Some(self.chlo_scan(op, operands, results)?);
            }
            (
                "chlo.erf" | "chlo.erfc" | "chlo.erf_inv" | "chlo.asin" | "chlo.acos" | "chlo.atan"
                | "chlo.sinh" | "chlo.cosh" | "chlo.asinh" | "chlo.acosh" | "chlo.atanh" | "chlo.conj",
                [x],
                [result],
            ) => {
                let short = name.strip_prefix("chlo.").expect("chlo prefix");
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                done = maker.chlo_unary(short, *x, *result).then_some(maker.nodes);
            }
            ("chlo.next_after", [x, y], [result]) => {
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                done = maker.chlo_next_after(*x, *y, *result).then_some(maker.nodes);
            }
            ("chlo.top_k", [operand], [vals, idxs]) => {
                let k = u64::try_from(self.integer(op, "k")?).map_err(|_| Error::invalid("negative chlo.top_k k"))?;
                let largest = match self.attr(op, "largest").map(|a| &self.module.attrs[a]) {
                    None => true,
                    Some(Attr::Bool(b)) => *b,
                    _ => return self.unfit(op, "largest"),
                };
                let sh = shape(self, *operand);
                let Some(&last_dim) = sh.dims.last() else {
                    return invalid("chlo.top_k requires rank >= 1");
                };
                let mut want_dims = sh.dims.clone();
                *want_dims.last_mut().expect("non-empty") = k;
                if k > last_dim
                    || !sh.element.is_number()
                    || shape(self, *vals) != (Shape { element: sh.element, dims: want_dims.clone() })
                    || shape(self, *idxs) != (Shape { element: Element::S32, dims: want_dims })
                {
                    return invalid("chlo.top_k operand/result shapes do not match k");
                }
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                maker.chlo_top_k(*operand, k, largest, [*vals, *idxs]);
                done = Some(maker.nodes);
            }
            ("stablehlo.real_dynamic_slice", [_, _, _, _], [_]) => {
                done = Some(self.lower_real_dynamic_slice(&node)?);
            }
            ("stablehlo.dynamic_pad", [_, _, _, _, _], [_]) => {
                done = Some(self.lower_dynamic_pad(&node)?);
            }
            ("stablehlo.dynamic_gather", [_, _, _], [_]) => {
                done = Some(self.lower_dynamic_gather(op, &node)?);
            }
            ("stablehlo.einsum", [_, _], [_]) | ("stablehlo.unary_einsum", [_], [_]) => {
                done = Some(self.lower_einsum(op, &node)?);
            }
            ("stablehlo.convolution", [x, kernel], [result])
            | ("stablehlo.dynamic_conv", [x, kernel, _], [result]) => {
                let pad_override = if name == "stablehlo.dynamic_conv" {
                    let Some(pads) = self.const_ints_of(node.operands[2]) else {
                        return Ok(vec![node.bind(Op::Unknown(name.into()))]);
                    };
                    Some(pads)
                } else {
                    None
                };
                let place = |names: [&str; 3]| -> Result<Places, Error> {
                    let one = |name: &str| self.integer(op, name).map(|dim| dim as usize);
                    let spatial = self.integers(op, names[2])?.into_iter().map(|dim| dim as usize).collect();
                    Ok(Places { first: one(names[0])?, second: one(names[1])?, spatial })
                };
                let input = place(["input_batch_dimension", "input_feature_dimension", "input_spatial_dimensions"])?;
                let output = place(["output_batch_dimension", "output_feature_dimension", "output_spatial_dimensions"])?;
                let of_kernel =
                    ["kernel_input_feature_dimension", "kernel_output_feature_dimension", "kernel_spatial_dimensions"];
                let of_kernel = place(of_kernel)?;
                let extents = shape(self, *kernel).dims;
                let sizes = of_kernel.spatial.iter().map(|dim| extents.get(*dim).map_or(0, |size| *size as i64)).collect();
                let windows = self.moves_with_padding(
                    op,
                    sizes,
                    ["window_strides", "lhs_dilation", "rhs_dilation"],
                    pad_override,
                )?;
                let count = |name: &str| self.integer(op, name).map(|count| u64::try_from(count).unwrap_or(0));
                let (feature_groups, batch_groups) = (count("feature_group_count")?, count("batch_group_count")?);
                let reversed = match self.attr(op, "window_reversal").map(|attr| self.truths(attr, input.spatial.len())) {
                    None => vec![false; input.spatial.len()],
                    Some(reversed) => reversed.map_or_else(|| self.unfit(op, "window_reversal"), Ok)?,
                };
                let fits = reversed.len() == input.spatial.len();
                let Some(windows) = windows.filter(|windows| fits && windows.size.len() == input.spatial.len()) else {
                    return invalid(format!("{name} has windows that do not fit its operands"));
                };
                let own = Convolution {
                    input,
                    kernel: of_kernel,
                    output,
                    windows,
                    reversed,
                    feature_groups,
                    batch_groups,
                    tf32: self.lets_tf32(op),
                };
                let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
                if maker.convolution(&own, [*x, *kernel], *result).is_none() {
                    return invalid(format!("{name} has features or groups that do not fit its operands"));
                }
                done = Some(maker.nodes);
            }
            _ => {}
        }
        Ok(done.unwrap_or_else(|| vec![node.bind(Op::Unknown(name.into()))]))
    }

    /// Windows of `sizes`, with what is said of how they move and how far elements are apart, one after another by `names`.
    fn moves(&self, op: OpId, sizes: Vec<i64>, names: [&str; 3]) -> Result<Option<Windows>, Error> {
        self.moves_with_padding(op, sizes, names, None)
    }

    fn moves_with_padding(
        &self,
        op: OpId,
        sizes: Vec<i64>,
        names: [&str; 3],
        pad_override: Option<Vec<i64>>,
    ) -> Result<Option<Windows>, Error> {
        let rank = sizes.len();
        // Where nothing is said, neighbours are next to each other.
        let steps = names.map(|name| self.integers(op, name).map(|all| if all.is_empty() { vec![1; rank] } else { all }));
        let [stride, spread, apart] = steps;
        let all = [sizes, stride?, spread?, apart?].map(|all| {
            all.into_iter().map(|one| u64::try_from(one).ok().filter(|one| *one > 0)).collect::<Option<Vec<u64>>>()
        });
        let padding = match pad_override {
            Some(p) => p,
            None => self.integers(op, "padding")?,
        };
        let padding = if padding.is_empty() { vec![0; 2 * rank] } else { padding };
        let [Some(size), Some(stride), Some(spread), Some(apart)] = all else {
            return Ok(None);
        };
        if [stride.len(), spread.len(), apart.len()] != [rank; 3] || padding.len() != 2 * rank {
            return Ok(None);
        }
        let (low, high) = padding.as_chunks::<2>().0.iter().map(|[low, high]| (*low, *high)).unzip();
        Ok(Some(Windows { size, stride, spread, apart, low, high }))
    }

    /// The truth values that an attribute lists, or `count` where it has one for all.
    fn truths(&self, attr: AttrId, count: usize) -> Option<Vec<bool>> {
        match &self.module.attrs[attr] {
            Attr::DenseArray { ty, bytes } => {
                self.dense_array_ints(*ty, bytes).map(|items| items.into_iter().map(|item| item != 0).collect())
            }
            Attr::Array(items) => {
                let truth = |item: &AttrId| match &self.module.attrs[*item] {
                    Attr::Bool(truth) => Some(*truth),
                    Attr::Integer { value, .. } => Some(*value != 0),
                    _ => None,
                };
                items.iter().map(truth).collect()
            }
            Attr::Dense(dense) if dense.splat => Some(vec![*dense.bytes.first()? != 0; count]),
            Attr::Dense(dense) => Some(dense.bytes.iter().map(|byte| *byte != 0).collect()),
            _ => None,
        }
    }

    /// The first operation in the bodies of `op`, or in the functions they call, that is not done element by element, so
    /// that they can be computed for many elements at once.
    fn other_than_each(&self, op: OpId) -> Option<&str> {
        self.other_than_each_within(op, &mut Vec::new())
    }

    /// [`Self::other_than_each`], within the calls of `calls`: one of those again is a call of itself, which is no element's.
    fn other_than_each_within(&self, op: OpId, calls: &mut Vec<OpId>) -> Option<&str> {
        const EACH: [&str; 10] = [
            "constant",
            "compare",
            "select",
            "clamp",
            "convert",
            "bitcast_convert",
            "optimization_barrier",
            "chlo.square",
            "return",
            "func.return",
        ];
        let blocks = self.module.ops[op].regions.concat();
        let mut inside = blocks.iter().flat_map(|block| &self.module.blocks[*block].ops);
        inside.find_map(|op| {
            let name = self.module.ops[*op].name.as_str();
            // JAX's functions of its own, such as `jnp.where`, are calls; they are written out (`flat`).
            if name == "func.call" {
                let called = self.function_of(*op, "callee").ok().map(|nth| self.defined[nth]);
                let Some(called) = called.filter(|called| !calls.contains(called)) else { return Some(name) };
                calls.push(called);
                let other = self.other_than_each_within(called, calls);
                calls.pop();
                return other;
            }
            let short = name.strip_prefix("stablehlo.").unwrap_or(name);
            let known = EACH.contains(&short) || self.is_trivial_scalar_noop(*op);
            (!(known || unary(short).is_some() || binary(short).is_some())).then_some(name)
        })
    }

    /// Whether `op_id` is a pure scalar no-op allowed inside elementwise `reduce`/`sort`/`all_reduce`
    /// combiners: `builtin.unrealized_conversion_cast`, or a rank-0 sharding annotation carrying no
    /// dimension splits, replicated axes, or unreduced axes (with required attributes present).
    fn is_trivial_scalar_noop(&self, op_id: OpId) -> bool {
        let op = &self.module.ops[op_id];
        if op.name == "builtin.unrealized_conversion_cast" {
            return true;
        }
        let (&[arg], &[res]) = (&op.operands[..], &op.results[..]) else {
            return false;
        };
        let is_scalar = matches!(
            &self.module.types[self.module.values[arg]],
            Type::Tensor { dims, .. } if dims.is_empty()
        ) && self.same_tensor_type(arg, res);
        if !is_scalar {
            return false;
        }
        match op.name.as_str() {
            "sdy.sharding_constraint" | "sdy.reshard" => self
                .attr(op_id, "sharding")
                .is_some_and(|a| self.meshes.sharding(&self.module, a).as_ref().is_ok_and(is_empty_sharding)),
            "sdy.data_flow_edge" => match self.attr(op_id, "sharding") {
                None => true,
                Some(a) => self.meshes.sharding(&self.module, a).as_ref().is_ok_and(is_empty_sharding),
            },
            "stablehlo.custom_call"
                if matches!(
                    self.text(op_id, "call_target_name").ok().as_deref(),
                    Some("Sharding" | "xla.sdy.FuncResultSharding")
                ) =>
            {
                self.partitions == 1
                    || self
                        .custom_call_sharding(op_id, 0)
                        .ok()
                        .flatten()
                        .as_ref()
                        .is_some_and(is_empty_sharding)
            }
            _ => false,
        }
    }

    /// Decodes a sharding constraint on `shape` across native Shardy (`sdy.sharding_constraint`,
    /// `sdy.reshard`, `sdy.data_flow_edge`) and custom-call (`@Sharding`,
    /// `@xla.sdy.FuncResultSharding`) ops. Keeps rank-0 constraints (both `unreduced` partials and
    /// explicit reduced `[]` targets) whenever partitioning runs; elides only on single-partition
    /// modules or trivial empty annotations inside scalar `reduce`/`sort` combiners.
    fn constrain_op(&self, shape: &Shape, sharding: Sharding) -> Op {
        if self.partitions == 1 || (self.in_scalar_combiner && is_trivial_scalar_sharding(shape, &sharding)) {
            Op::Same
        } else {
            Op::Constrain(sharding)
        }
    }

    fn op(
        &mut self,
        op: OpId,
        name: &str,
        raw_operands: &[Value],
        ins: &[Shape],
        outs: &[Shape],
    ) -> Result<Import, Error> {
        let native = |op| Ok(Import::Native(op));
        let misshapen = || {
            let show = |shapes: &[Shape]| -> Vec<String> {
                shapes.iter().map(|shape| format!("{:?} {}", shape.dims, shape.element)).collect()
            };
            invalid(format!("{name} cannot make {:?} of {:?}", show(outs), show(ins)))
        };
        let Some(short) = name.strip_prefix("stablehlo.") else {
            return match name {
                "func.call" => native(Op::Call { function: self.function_of(op, "callee")? }),
                "chlo.square" => match (ins, outs) {
                    ([one], [out]) if one == out => {
                        if one.element.is_number() {
                            native(Op::Binary(Binary::Multiply))
                        } else {
                            native(Op::Unknown(format!("{name} of {}", one.element)))
                        }
                    }
                    _ => misshapen(),
                },
                "chlo.constant_like" => match (ins, outs) {
                    ([one], [out]) if one.dims == out.dims => self.constant_like(op, out).map(Import::Native),
                    _ => misshapen(),
                },
                "chlo.erf" | "chlo.erfc" | "chlo.erf_inv" | "chlo.asin" | "chlo.acos" | "chlo.atan"
                | "chlo.sinh" | "chlo.cosh" | "chlo.asinh" | "chlo.acosh" | "chlo.atanh" | "chlo.conj" => {
                    match (ins, outs) {
                        ([one], [out]) if one == out => Ok(Import::Expand),
                        _ => misshapen(),
                    }
                }
                "chlo.next_after" => match (ins, outs) {
                    ([a, b], [out]) if a == b && a == out => Ok(Import::Expand),
                    _ => misshapen(),
                },
                "chlo.top_k" => match (ins, outs) {
                    ([_], [_, _]) => Ok(Import::Expand),
                    _ => misshapen(),
                },
                "builtin.unrealized_conversion_cast" => if ins == outs { native(Op::Same) } else { misshapen() },
                "sdy.sharding_constraint" | "sdy.reshard" => {
                    if ins.len() != 1 || ins != outs {
                        return misshapen();
                    }
                    let sharding = self.attr(op, "sharding").map(|attr| self.meshes.sharding(&self.module, attr));
                    let sharding = sharding.unwrap_or_else(|| self.unfit(op, "sharding"))?;
                    native(self.constrain_op(&ins[0], sharding))
                }
                "sdy.data_flow_edge" => {
                    if ins.len() != 1 || ins != outs {
                        return misshapen();
                    }
                    let op = if let Some(attr) = self.attr(op, "sharding") {
                        let sharding = self.meshes.sharding(&self.module, attr)?;
                        self.constrain_op(&ins[0], sharding)
                    } else {
                        Op::Same
                    };
                    native(op)
                }
                "sdy.propagation_barrier" => {
                    if ins.len() != 1 || ins != outs {
                        return misshapen();
                    }
                    // Shardy `Sdy_PropagationDirection` is an `I32EnumAttr` (`0=NONE`, `1=FORWARD`,
                    // `2=BACKWARD`, `3=BOTH`), stored as `i32` `IntegerAttr` in generic MLIR and
                    // bytecode, and also accepted as `#sdy<propagation_direction ...>`.
                    let (forward, backward) = match self.value(op, "allowed_direction")? {
                        Attr::Integer { ty, value }
                            if matches!(&self.module.types[*ty], Type::Element(el) if el == "i32") =>
                        {
                            match *value {
                                0 => (false, false),
                                1 => (true, false),
                                2 => (false, true),
                                _ => return self.unfit(op, "allowed_direction"),
                            }
                        }
                        Attr::Case(dir) if dir == "NONE" => (false, false),
                        Attr::Case(dir) if dir == "FORWARD" => (true, false),
                        Attr::Case(dir) if dir == "BACKWARD" => (false, true),
                        _ => return self.unfit(op, "allowed_direction"),
                    };
                    native(Op::PropagationBarrier { forward, backward })
                }
                "sdy.constant" => match (ins, outs) {
                    ([], [out]) => self.dense_constant(op, name, out)?.map_or_else(misshapen, native),
                    _ => misshapen(),
                },
                "sdy.manual_computation" => self.manual(op, ins, outs).map(Import::Native),
                _ => Ok(Import::Expand),
            };
        };
        if let Some((unary, of, to)) = unary(short) {
            let [one] = ins else {
                return misshapen();
            };
            let element = match to {
                To::Same => one.element,
                To::Pred => Element::Pred,
                To::Part => one.element.part(),
            };
            let magnitude = unary == Unary::Abs && one.element.class() == Class::Complex;
            let want = Shape { element: if magnitude { one.element.part() } else { element }, dims: one.dims.clone() };
            if outs != [want] || !of.contains(&one.element.class()) {
                return misshapen();
            }
            let unknown = || Op::Unknown(format!("{name} of {}", one.element));
            return native(if one.element.is_number() { Op::Unary(unary) } else { unknown() });
        }
        if let Some((binary, of)) = binary(short) {
            let [a, b] = ins else {
                return misshapen();
            };
            let element = match (binary, a.element) {
                (Binary::Complex, Element::F32) => Element::C64,
                (Binary::Complex, Element::F64) => Element::C128,
                (Binary::Complex, _) => return misshapen(),
                (_, element) => element,
            };
            let want = Shape { element, dims: a.dims.clone() };
            if a != b || outs != [want] || !of.contains(&a.element.class()) {
                return misshapen();
            }
            let unknown = || Op::Unknown(format!("{name} of {}", a.element));
            return native(if a.element.is_number() { Op::Binary(binary) } else { unknown() });
        }
        let number = ins.iter().chain(outs).all(|shape| shape.element.is_number());
        let found = match (short, ins, outs) {
            ("get_dimension_size", [of], [out]) if *out == Shape::scalar(Element::S32) => {
                let dim = self.dim(op, "dimension", of.dims.len())?;
                if let Some(&size_val) = self.dim_sizes.get(&(raw_operands[0], dim)) {
                    return Ok(Import::Extent(size_val));
                } else {
                    let bytes = (of.dims[dim] as i32).to_le_bytes().to_vec();
                    Some(Op::Constant(Literal { bytes, splat: true }))
                }
            }
            ("set_dimension_size", [of, size], [out])
                if *size == Shape::scalar(Element::S32) && of == out =>
            {
                let dim = self.dim(op, "dimension", of.dims.len())?;
                return Ok(Import::SetDimension(dim, raw_operands[1]));
            }
            ("constant", [], [out]) => self.dense_constant(op, name, out)?,
            ("iota", [], [out]) if number => {
                Some(Op::Iota { dim: self.dim(op, "iota_dimension", out.dims.len())? })
            }
            ("dynamic_iota", [shape_vec], [out])
                if number
                    && shape_vec.dims == [out.dims.len() as u64]
                    && shape_vec.element.is_integer() =>
            {
                let dim = self.dim(op, "iota_dimension", out.dims.len())?;
                return Ok(Import::Shaped(Op::Iota { dim }, raw_operands[0]));
            }
            ("compare", [a, b], [out]) => {
                let direction = self.direction(op)?;
                let total = self.comparison_order(op) == Some("TOTALORDER");
                let fits = a == b && *out == Shape { element: Element::Pred, dims: a.dims.clone() };
                // The order of all floats of a type is that of their bits, whatever numbers they are.
                match total && a.element.class() == Class::Float {
                    true => fits.then_some(Op::Order(direction)),
                    false if number => fits.then_some(Op::Compare(direction)),
                    false => return native(Op::Unknown(name.to_owned())),
                }
            }
            ("select", [pred, yes, no], [out]) => {
                let fits = pred.element == Element::Pred && (pred.dims.is_empty() || pred.dims == yes.dims);
                (fits && yes == no && yes == out).then_some(Op::Select)
            }
            ("clamp", [low, of, high], [out]) if number => {
                let bound = |shape: &Shape| shape.element == of.element && (shape.dims.is_empty() || shape.dims == of.dims);
                (bound(low) && bound(high) && of == out).then_some(Op::Clamp)
            }
            ("fma", [a, b, c], [out]) if number && out.element.class() == Class::Float => {
                (a == b && b == c && c == out).then_some(Op::Fma)
            }
            ("convert", [from], [to]) if number || from == to => (from.dims == to.dims).then_some(Op::Convert),
            // Of a type whose values Rime has no arithmetic of, such as an exponent-only float.
            ("convert", [from], [to]) if from.dims == to.dims => {
                return native(Op::Unknown(format!("{name} of {} into {}", from.element, to.element)));
            }
            ("bitcast_convert", [from], [to]) => {
                let bits = [from, to].map(|shape| shape.element.width());
                let (one, parts) = if bits[0] > bits[1] { (from, to) } else { (to, from) };
                let (lo, hi) = (bits[0].min(bits[1]), bits[0].max(bits[1]));
                let count = u64::from(hi / lo);
                if bits[0] == bits[1] {
                    (from.dims == to.dims).then_some(Op::Bitcast)
                } else if lo >= 8 && hi % lo == 0 {
                    // Several whole-byte elements along the last dimension share the bytes of one wider element.
                    (parts.dims == [&one.dims[..], &[count]].concat()).then_some(Op::BitcastBytes)
                } else {
                    return if parts.dims == [&one.dims[..], &[count]].concat() { Ok(Import::Expand) } else { misshapen() };
                }
            }
            ("broadcast", [from], [to]) => {
                let sizes = self.integers(op, "broadcast_sizes")?;
                let prefix: Option<Vec<u64>> = sizes.into_iter().map(|s| u64::try_from(s).ok()).collect();
                if let Some(prefix) = prefix {
                    let expected: Vec<u64> = prefix.iter().chain(&from.dims).copied().collect();
                    let dims: Vec<usize> = (prefix.len()..to.dims.len()).collect();
                    (from.element == to.element && to.dims == expected).then_some(Op::Broadcast { dims })
                } else {
                    None
                }
            }
            ("broadcast_in_dim", [from], [to]) => {
                let dims = self.dims(op, "broadcast_dimensions", to.dims.len())?;
                let fits = |(size, dim): (&u64, &usize)| *size == 1 || *size == to.dims[*dim];
                let fits = dims.len() == from.dims.len() && from.dims.iter().zip(&dims).all(fits);
                (fits && from.element == to.element).then_some(Op::Broadcast { dims })
            }
            ("dynamic_broadcast_in_dim", [from, shape_vec], [to])
                if shape_vec.dims == [to.dims.len() as u64] && shape_vec.element.is_integer() =>
            {
                let dims = self.dims(op, "broadcast_dimensions", to.dims.len())?;
                let fits = |(size, dim): (&u64, &usize)| *size == 1 || *size == to.dims[*dim];
                let fits = dims.len() == from.dims.len() && from.dims.iter().zip(&dims).all(fits);
                if fits && from.element == to.element {
                    return Ok(Import::Shaped(Op::Broadcast { dims }, raw_operands[1]));
                } else {
                    None
                }
            }
            ("reshape", [from], [to]) => {
                (from.element == to.element && from.count() == to.count()).then_some(Op::Reshape)
            }
            ("dynamic_reshape", [from, shape_vec], [to])
                if shape_vec.dims == [to.dims.len() as u64] && shape_vec.element.is_integer() =>
            {
                if from.element == to.element && from.count() == to.count() {
                    return Ok(Import::Shaped(Op::Reshape, raw_operands[1]));
                } else {
                    None
                }
            }
            ("dot", [a, b], [to]) if number => {
                let (ar, br) = (a.dims.len(), b.dims.len());
                let fits = match (ar, br) {
                    (1, 1) => a.dims[0] == b.dims[0] && to.dims.is_empty(),
                    (2, 1) => a.dims[1] == b.dims[0] && to.dims == [a.dims[0]],
                    (1, 2) => a.dims[0] == b.dims[0] && to.dims == [b.dims[1]],
                    (2, 2) => a.dims[1] == b.dims[0] && to.dims == [a.dims[0], b.dims[1]],
                    _ => false,
                };
                let contract = match (ar, br) {
                    (1, 1) => vec![(0, 0)],
                    (2, 1) => vec![(1, 0)],
                    (1, 2) => vec![(0, 0)],
                    (2, 2) => vec![(1, 0)],
                    _ => Vec::new(),
                };
                fits.then(|| Op::Dot(Dot { batch: Vec::new(), contract, accumulator: None, tf32: self.lets_tf32(op) }))
            }
            ("transpose", [from], [to]) => {
                let dims = self.dims(op, "permutation", from.dims.len())?;
                let permuted = dims.iter().map(|dim| from.dims[*dim]);
                let fits = dims.len() == from.dims.len() && permuted.eq(to.dims.iter().copied());
                (fits && from.element == to.element).then(|| Op::transpose(dims, &from.dims))
            }
            ("slice", [from], [to]) => self.slice(op, from, to)?,
            ("real_dynamic_slice", [from, start_v, limit_v, stride_v], [to])
                if from.element == to.element
                    && from.dims.len() == to.dims.len()
                    && [start_v, limit_v, stride_v]
                        .iter()
                        .all(|s| s.dims == [from.dims.len() as u64] && s.element.is_integer()) =>
            {
                let any_dyn = !self.value_dyn_dims(raw_operands[0]).is_empty() || self.op_has_dynamic_result(op);
                if !any_dyn
                    && let (Some(start), Some(limit), Some(stride)) = (
                        self.const_ints_of(raw_operands[1]),
                        self.const_ints_of(raw_operands[2]),
                        self.const_ints_of(raw_operands[3]),
                    )
                    && let Some(slice_op) = self.slice_with(from, to, start, limit, stride)
                {
                    Some(slice_op)
                } else {
                    return Ok(Import::Expand);
                }
            }
            ("concatenate", [first, ..], [to]) => {
                let dim = self.dim(op, "dimension", first.dims.len())?;
                // All alike but for their extent along `dim`, which adds up.
                let without = |shape: &Shape| {
                    let mut rest = shape.clone();
                    (dim < rest.dims.len()).then(|| rest.dims.remove(dim)).map(|size| (size, rest))
                };
                let whole = without(to);
                let parts: Option<Vec<(u64, Shape)>> = ins.iter().map(without).collect();
                let fits = whole.zip(parts).is_some_and(|((size, rest), parts)| {
                    let sum = parts.iter().try_fold(0u64, |sum, (size, _)| sum.checked_add(*size));
                    sum == Some(size) && parts.iter().all(|(_, part)| *part == rest)
                });
                fits.then_some(Op::Concatenate { dim })
            }
            ("pad", [from, with], [to]) => self.pad(op, from, with, to)?,
            ("dynamic_pad", [from, with, low_v, high_v, interior_v], [to])
                if from.element == to.element
                    && *with == Shape::scalar(from.element)
                    && from.dims.len() == to.dims.len()
                    && [low_v, high_v, interior_v]
                        .iter()
                        .all(|s| s.dims == [from.dims.len() as u64] && s.element.is_integer()) =>
            {
                let any_dyn = !self.value_dyn_dims(raw_operands[0]).is_empty() || self.op_has_dynamic_result(op);
                if !any_dyn
                    && let (Some(low), Some(high), Some(interior)) = (
                        self.const_ints_of(raw_operands[2]),
                        self.const_ints_of(raw_operands[3]),
                        self.const_ints_of(raw_operands[4]),
                    )
                    && let Some(pad_op) = self.pad_with(from, with, to, low, high, interior)?
                {
                    Some(pad_op)
                } else {
                    return Ok(Import::Expand);
                }
            }
            ("reverse", [from], [to]) => {
                let dims = self.dims(op, "dimensions", from.dims.len())?;
                (from == to).then_some(Op::Reverse { dims })
            }
            ("dynamic_slice", [from, starts @ ..], [to]) => {
                let inside = from.dims.len() == to.dims.len() && from.dims.iter().zip(&to.dims).all(|(a, b)| a >= b);
                (inside && from.element == to.element && are_starts(starts, from)).then_some(Op::DynamicSlice)
            }
            ("gather", [from, starts], [to]) => self.gather(op, from, starts, to)?,
            ("dynamic_gather", [from, starts, sizes_v], [to])
                if sizes_v.dims == [from.dims.len() as u64] && sizes_v.element.is_integer() =>
            {
                if !self.op_has_dynamic_result(op)
                    && let Some(raw_sizes) = self.const_ints_of(raw_operands[2])
                    && let Some(gather_op) = self.gather_with_sizes(op, from, starts, to, raw_sizes)?
                {
                    Some(gather_op)
                } else {
                    return Ok(Import::Expand);
                }
            }
            ("torch_index_select", [from, index], [to]) => self.torch_index_select(op, from, index, to)?,
            ("scatter", [into, starts, updates], [to]) if into == to => {
                if self.is_first(op) {
                    Some(Op::Same)
                } else {
                    match (self.combiner(op, 0, true), self.is_second(op)) {
                        _ if into.count() == 0 || updates.count() == 0 => self.scatter(op, into, starts, updates, None)?,
                        (_, true) => self.scatter(op, into, starts, updates, None)?,
                        (Some(by), _) => {
                            let spec = self.scatter(op, into, starts, updates, Some(by))?;
                            if let Some(Op::Scatter(s)) = &spec
                                && !s.unique && crate::composed::ordered_fold(by, into.element)
                            {
                                return Ok(Import::Scatter(s.clone()));
                            }
                            spec
                        }
                        (None, false) => {
                            if let Some(other) = self.other_than_each(op) {
                                return native(Op::Unknown(format!("{name} by {other}")));
                            }
                            let Some(Op::Scatter(spec)) = self.scatter(op, into, starts, updates, None)? else {
                                return misshapen();
                            };
                            return Ok(Import::Scatter(spec));
                        }
                    }
                }
            }
            ("sort", [first, ..], _) if ins == outs => {
                let rank = first.dims.len() as i64;
                let dim = if self.attr(op, "dimension").is_some() { self.integer(op, "dimension")? } else { -1 };
                let dim = usize::try_from(if dim < 0 { dim + rank } else { dim }).ok().filter(|dim| *dim < rank as usize);
                if let Some(other) = self.other_than_each(op) {
                    return native(Op::Unknown(format!("{name} by {other}")));
                }
                let body = self.scalar_region(op, 0)?;
                dim.filter(|_| ins.iter().all(|shape| shape.dims == first.dims)).map(|dim| Op::Sort { dim, body })
            }
            ("dynamic_update_slice", [into, from, starts @ ..], [to]) => {
                let inside = into.dims.len() == from.dims.len() && into.dims.iter().zip(&from.dims).all(|(a, b)| a >= b);
                (inside && into == to && into.element == from.element && are_starts(starts, into))
                    .then_some(Op::DynamicUpdateSlice)
            }
            ("reduce", _, _) if number && ins.len() == 2 * outs.len() && !outs.is_empty() => {
                return match self.reduce(op, ins, outs)? {
                    Some(found) => native(found),
                    None => misshapen(),
                };
            }
            ("while", _, _) => {
                let (condition, body) = (self.region(op, 0)?, self.region(op, 1)?);
                (ins == outs).then_some(Op::While { condition, body })
            }
            ("if", [pred], _) => {
                let (yes, no) = (self.region(op, 0)?, self.region(op, 1)?);
                (*pred == Shape::scalar(Element::Pred)).then_some(Op::Case { bodies: vec![no, yes] })
            }
            ("case", [index], _) => {
                let count = self.module.ops[op].regions.len();
                let bodies: Vec<usize> = (0..count).map(|nth| self.region(op, nth)).collect::<Result<_, _>>()?;
                (*index == Shape::scalar(Element::S32) && count > 0).then_some(Op::Case { bodies })
            }
            ("optimization_barrier", _, _) => (ins == outs).then_some(Op::Barrier),
            ("create_token" | "after_all", _, [out]) => {
                (*out == Shape::token() && ins.iter().all(|shape| *shape == Shape::token())).then_some(Op::After)
            }
            // To or from the host, as JAX has its callbacks on a TPU: one tensor at a time, with a token.
            // Device-to-device `send`/`recv` (`is_host_transfer = false`) with explicit `source_target_pairs`
            // are validated here and lowered in pairs to `Op::Exchange(Kind::Permute)` after body construction.
            ("send" | "recv", _, _) if !self.is_host_transfer(op) => {
                if let Some(attr) = self.attr(op, "channel_type") {
                    match &self.module.attrs[attr] {
                        Attr::Integer { value: 1, .. } => {}
                        _ => return self.unfit(op, "channel_type"),
                    }
                }
                let channel_id = self.integer(op, "channel_id")?;
                let is_send = short == "send";
                let op_vals = &self.module.ops[op].operands;
                let res_vals = &self.module.ops[op].results;
                let shapes_ok = if is_send {
                    let Some((&tok_in, data_ins)) = op_vals.split_last() else {
                        return misshapen();
                    };
                    let &[tok_out] = res_vals.as_slice() else {
                        return misshapen();
                    };
                    !self.is_tensor_value(tok_in)
                        && !self.is_tensor_value(tok_out)
                        && data_ins.iter().all(|&v| self.is_tensor_value(v))
                } else {
                    let &[tok_in] = op_vals.as_slice() else {
                        return misshapen();
                    };
                    let Some((&tok_out, data_outs)) = res_vals.split_last() else {
                        return misshapen();
                    };
                    !self.is_tensor_value(tok_in)
                        && !self.is_tensor_value(tok_out)
                        && data_outs.iter().all(|&v| self.is_tensor_value(v))
                };
                if !shapes_ok {
                    return misshapen();
                }
                if self.attr(op, "source_target_pairs").is_some() {
                    let (pairs, groups) = self.parse_source_target_pairs(op, channel_id > 0, true)?;
                    return native(Op::Region(Box::new(Region::Device(DeviceTransferInfo { is_send, channel_id, pairs, groups }))));
                }
                return native(Op::Unknown(format!("{name} between devices")));
            }
            ("send", [_, token], [after]) if *token == Shape::token() && after == token => {
                Some(Op::Send { channel: self.integer(op, "channel_id")? })
            }
            ("recv", [token], [_, after]) if *token == Shape::token() && after == token => {
                Some(Op::Recv { channel: self.integer(op, "channel_id")? })
            }
            ("map", _, [out]) if !ins.is_empty() => {
                let all_tensors = self.module.ops[op]
                    .operands
                    .iter()
                    .chain(&self.module.ops[op].results)
                    .all(|&v| self.is_tensor_value(v));
                if !all_tensors || !ins.iter().all(|shape| shape.dims == out.dims) {
                    return misshapen();
                }
                let rank = out.dims.len();
                let dims = self.dims(op, "dimensions", rank)?;
                if !dims.iter().copied().eq(0..rank) {
                    return self.unfit(op, "dimensions");
                }
                let [blocks] = self.module.ops[op].regions.as_slice() else {
                    return invalid("stablehlo.map must have exactly one region");
                };
                let [block] = blocks.as_slice() else {
                    return invalid("stablehlo.map has no region of one block");
                };
                let block = *block;
                let block_args = self.module.blocks[block].args.clone();
                if block_args.len() != ins.len() {
                    return misshapen();
                }
                for (arg_id, inp) in block_args.into_iter().zip(ins) {
                    if !self.is_tensor_value(arg_id) {
                        return misshapen();
                    }
                    let ty = self.module.values[arg_id];
                    if self.shape(ty)?.as_ref() != Some(&Shape::scalar(inp.element)) {
                        return misshapen();
                    }
                }
                let Some(&last_op) = self.module.blocks[block].ops.last() else {
                    return invalid("stablehlo.map computation returns nothing");
                };
                if !matches!(self.module.ops[last_op].name.as_str(), "stablehlo.return" | "func.return") {
                    return invalid(format!("stablehlo.map computation ends in {}", self.module.ops[last_op].name));
                }
                let &[ret_id] = self.module.ops[last_op].operands.as_slice() else {
                    return misshapen();
                };
                let ret_ty = self.module.values[ret_id];
                if !self.is_tensor_value(ret_id)
                    || self.shape(ret_ty)?.as_ref() != Some(&Shape::scalar(out.element))
                {
                    return misshapen();
                }
                // Record the map region directly so nested `stablehlo.map` (inline or via
                // `func.call`) lowers inner-first in `lower_maps` before lifted-op validation.
                let map_body = self.region(op, 0)?;
                return native(Op::Region(Box::new(Region::Map(map_body))));
            }
            ("replica_id", [], [out]) if *out == Shape::scalar(Element::U32) => Some(if self.replicas == 1 {
                Op::Constant(Literal { bytes: vec![0; 4], splat: true })
            } else {
                Op::ReplicaId
            }),
            ("partition_id", [], [out]) if *out == Shape::scalar(Element::U32) => Some(if self.partitions == 1 {
                Op::Constant(Literal { bytes: vec![0; 4], splat: true })
            } else {
                Op::PartitionId
            }),
            ("all_reduce" | "all_gather" | "reduce_scatter" | "all_to_all" | "collective_permute", _, _) => {
                return self.exchange(op, short, ins, outs)?.map_or_else(misshapen, native);
            }
            // Marks where a sharding is wanted, for whoever splits the program.
            ("custom_call", [one], [out])
                if matches!(self.text(op, "call_target_name")?.as_str(), "Sharding" | "xla.sdy.FuncResultSharding") =>
            {
                if one != out {
                    None
                } else if self.partitions == 1 {
                    Some(Op::Same)
                } else if let Some(sharding) = self.custom_call_sharding(op, out.dims.len())? {
                    Some(self.constrain_op(out, sharding))
                } else {
                    return native(Op::Unknown(format!("{name} that asks for a sharding")));
                }
            }
            ("custom_call", [one], [out]) if self.text(op, "call_target_name")? == "annotate_device_placement" => {
                let space = self.placement(op)?;
                (one == out).then_some(Op::Place(space))
            }
            ("custom_call", _, _) if self.text(op, "call_target_name")? == "AllocateBuffer" => {
                match (ins, outs) {
                    ([], [out]) if self.is_tensor_value(self.module.ops[op].results[0]) => {
                        let literal = if out.count() == 0 {
                            Literal { bytes: Vec::new(), splat: false }
                        } else {
                            Literal { bytes: vec![0; out.element.bytes()], splat: true }
                        };
                        Some(Op::Constant(literal))
                    }
                    _ => None,
                }
            }
            ("custom_call", _, _) if self.text(op, "call_target_name")? == "ragged_all_to_all" => {
                return self.ragged(op, ins, outs)?.map_or_else(misshapen, native);
            }
            ("custom_call", [one], [out])
                if self.partitions == 1
                    && one == out
                    && matches!(
                        self.text(op, "call_target_name")?.as_str(),
                        "SPMDFullToShardShape" | "SPMDShardToFullShape"
                    ) =>
            {
                Some(Op::Same)
            }
            ("custom_call", _, _)
                if {
                    let target = self.text(op, "call_target_name")?;
                    target.starts_with("xla.sdy.")
                        || matches!(
                            target.as_str(),
                            "SPMDFullToShardShape"
                                | "SPMDShardToFullShape"
                                | "Qr"
                                | "Eigh"
                                | "ProductOfElementaryHouseholderReflectors"
                        )
                } =>
            {
                let target = self.text(op, "call_target_name")?;
                return if matches!(target.as_str(), "Qr" | "Eigh" | "ProductOfElementaryHouseholderReflectors") {
                    Ok(Import::Expand)
                } else {
                    native(Op::Region(Box::new(Region::ShardBoundary(target))))
                };
            }
            ("custom_call", _, _) => {
                return self.custom_call(op, ins, outs);
            }
            ("composite", _, _) => {
                let function = self.function_of(op, "decomposition")?;
                let name = self.text(op, "name")?;
                let version = self.attr(op, "version").map_or(Ok(0), |_| self.integer(op, "version"))?;
                let version = u32::try_from(version).or_else(|_| self.unfit(op, "version"))?;
                if name == "chlo.ragged_dot" && version == 1 && !self.is_no_fusion(op) && let Some(kind) = self.grouped(op, ins, outs) {
                    return native(Op::Grouped(kind));
                }
                match self.settings(op, &name)? {
                    Some(attrs) => Some(Op::Composite(Composite { name, version, attrs, function })),
                    None => Some(Op::Call { function }),
                }
            }
            _ => return Ok(Import::Expand),
        };
        found.map_or_else(misshapen, native)
    }

    /// The function that attribute `name` of `op` names: as a symbol, or as VHLO has it, as text.
    fn function_of(&self, op: OpId, name: &str) -> Result<usize, Error> {
        let called = match self.value(op, name)? {
            Attr::Symbol(path) => path.join("::"),
            Attr::String(called) => called.clone(),
            _ => return self.unfit(op, name),
        };
        let known = self.symbols.get(&called).copied();
        known.ok_or_else(|| Error::invalid(format!("the program calls {called}, which it does not have")))
    }

    /// The memory that `annotate_device_placement` asks for, which XLA reads among its annotations
    /// (`_xla_buffer_placement` of `mhlo.frontend_attributes`).
    fn placement(&self, op: OpId) -> Result<Space, Error> {
        const NAME: &str = "mhlo.frontend_attributes";
        let Attr::Dict(items) = self.value(op, NAME)? else { return self.unfit(op, NAME) };
        let placed = field(items, "_xla_buffer_placement").map(|attr| &self.module.attrs[attr]);
        let Some(Attr::String(name)) = placed else { return self.unfit(op, NAME) };
        Space::named(name).ok_or_else(|| Error::unimplemented(format!("memory of kind {name}")))
    }

    fn composite_attrs(&self, op: OpId) -> Option<&[(String, AttrId)]> {
        match &self.module.attrs[self.attr(op, "composite_attributes")?] {
            Attr::Dict(fields) => Some(fields),
            _ => None,
        }
    }

    /// Portable StableHLO stores CHLO's six dimension lists as an array
    /// of dense integer attributes. Recognize the normalized matrix cases
    /// by their dimensions, never by a decomposition symbol or its spelling.
    fn grouped(&self, op: OpId, ins: &[Shape], outs: &[Shape]) -> Option<Grouped> {
        let ([a, b, sizes], [out]) = (ins, outs) else { return None };
        if !matches!(a.element, Element::F32 | Element::F16 | Element::Bf16)
            || a.element != b.element || !(out.element == a.element || out.element == Element::F32)
            || !matches!(sizes.element, Element::S32 | Element::S64)
        {
            return None;
        }
        let fields = self.composite_attrs(op)?;
        let dims = field(fields, "ragged_dot_dimension_numbers")?;
        let Attr::Array(lists) = &self.module.attrs[dims] else { return None };
        let [la, lb, lc, rc, ragged, group] = lists[..] else { return None };
        let (batch, groups) = sizes.dims.split_last().map(|(&n, batch)| (batch, n))?;
        let rows = batch.len() as i64;
        let expected: Vec<_> = (0..rows).collect();
        if self.listed(la)? != expected || self.listed(lb)? != expected || self.listed(ragged)? != [rows] {
            return None;
        }
        let [tokens, k] = a.dims.strip_prefix(batch)? else { return None };
        i32::try_from(*tokens).ok()?;
        let b = b.dims.strip_prefix(batch)?;
        let (lc, rc, group) = (self.listed(lc)?, self.listed(rc)?, self.listed(group)?);
        match b {
            [g, x, y] if *g == groups && lc == [rows + 1] && group == [rows] => {
                let (kind, n) = if rc == [rows + 1] && x == k {
                    (Grouped::Forward, *y)
                } else if rc == [rows + 2] && y == k {
                    (Grouped::Input, *x)
                } else {
                    return None;
                };
                (out.dims.strip_prefix(batch)? == [*tokens, n]).then_some(kind)
            }
            [t, n] if t == tokens && lc == [rows] && rc == [rows] && group.is_empty() => {
                (out.dims.strip_prefix(&[groups])?.strip_prefix(batch)? == [*k, *n]).then_some(Grouped::Weight)
            }
            _ => None,
        }
    }

    /// A foreign composite can have attributes outside the kernel ABI.
    /// Its semantics are its decomposition, just as
    /// when no kernel takes it. Never send a kernel a partial set of attributes.
    fn settings(&self, op: OpId, composite: &str) -> Result<Option<Vec<(String, Setting)>>, Error> {
        let Some(attr) = self.attr(op, "composite_attributes") else {
            return Ok(Some(Vec::new()));
        };
        let Attr::Dict(items) = &self.module.attrs[attr] else {
            return self.unfit(op, "composite_attributes");
        };
        let mut settings = Vec::new();
        for (name, attr) in items {
            if name == "mhlo.frontend_attributes" {
                continue;
            }
            let setting = match &self.module.attrs[*attr] {
                Attr::Bool(val) => Setting::Bool(*val),
                Attr::Integer { value, .. } => Setting::Integer(*value),
                Attr::Float { ty, bits } => match self.float(*ty, *bits) {
                    Some(val) => Setting::Float(val),
                    None if !composite.starts_with("rime.") => return Ok(None),
                    None => return self.unfit(op, name),
                },
                Attr::String(text) => Setting::Text(text.clone()),
                _ => match self.listed(*attr) {
                    Some(items) => Setting::Integers(items),
                    None if !composite.starts_with("rime.") => return Ok(None),
                    None => return self.unfit(op, name),
                },
            };
            settings.push((name.clone(), setting));
        }
        Ok(Some(settings))
    }

    fn slice(&self, op: OpId, from: &Shape, to: &Shape) -> Result<Option<Op>, Error> {
        let (start, limit) = (self.integers(op, "start_indices")?, self.integers(op, "limit_indices")?);
        let stride = self.integers(op, "strides")?;
        Ok(self.slice_with(from, to, start, limit, stride))
    }

    fn slice_with(&self, from: &Shape, to: &Shape, start: Vec<i64>, limit: Vec<i64>, stride: Vec<i64>) -> Option<Op> {
        let rank = from.dims.len();
        if [start.len(), limit.len(), stride.len(), to.dims.len()] != [rank; 4] || from.element != to.element {
            return None;
        }
        let mut fits = true;
        for i in 0..rank {
            let inside = 0 <= start[i] && start[i] <= limit[i] && limit[i] as u64 <= from.dims[i] && stride[i] > 0;
            fits &= inside && to.dims[i] == ((limit[i] - start[i]) as u64).div_ceil(stride[i] as u64);
        }
        let unsigned = |items: Vec<i64>| items.into_iter().map(|item| item as u64).collect();
        fits.then(|| Op::Slice { start: unsigned(start), stride: unsigned(stride) })
    }

    fn constant_like(&self, op: OpId, out: &Shape) -> Result<Op, Error> {
        let attr = self.value(op, "value")?;
        let mut bytes = vec![0u8; out.element.bytes()];
        match attr {
            Attr::Bool(b) => Number::Int(i64::from(*b)).write(out.element, &mut bytes),
            Attr::Integer { value, .. } => Number::Int(*value).write(out.element, &mut bytes),
            Attr::Float { ty, bits } => {
                let Some(val) = self.float(*ty, *bits) else {
                    return self.unfit(op, "value");
                };
                Number::Float(val).write(out.element, &mut bytes);
            }
            Attr::Dense(dense) => {
                let Type::Tensor { dims, element, .. } = &self.module.types[dense.ty] else {
                    return self.unfit(op, "value");
                };
                let count = dims.iter().try_fold(1u64, |n, d| n.checked_mul((*d)?));
                let Some(src_el) = self.attr_element(*element) else {
                    return self.unfit(op, "value");
                };
                if count != Some(1) || dense.bytes.len() < src_el.bytes() {
                    return self.unfit(op, "value");
                }
                Number::read(src_el, &dense.bytes[..src_el.bytes()]).write(out.element, &mut bytes);
            }
            _ => return self.unfit(op, "value"),
        }
        let lit = if out.count() == 0 {
            Literal { bytes: Vec::new(), splat: false }
        } else {
            Literal { bytes, splat: true }
        };
        Ok(Op::Constant(lit))
    }

    fn pad(&self, op: OpId, from: &Shape, with: &Shape, to: &Shape) -> Result<Option<Op>, Error> {
        let (low, high) = (self.integers(op, "edge_padding_low")?, self.integers(op, "edge_padding_high")?);
        let interior = self.integers(op, "interior_padding")?;
        self.pad_with(from, with, to, low, high, interior)
    }

    fn pad_with(
        &self,
        from: &Shape,
        with: &Shape,
        to: &Shape,
        low: Vec<i64>,
        high: Vec<i64>,
        interior: Vec<i64>,
    ) -> Result<Option<Op>, Error> {
        let rank = from.dims.len();
        let same = from.element == to.element && *with == Shape::scalar(from.element);
        if [low.len(), high.len(), interior.len(), to.dims.len()] != [rank; 4] || !same {
            return Ok(None);
        }
        let fits = (0..rank).all(|i| {
            // Wide enough for any sum of these.
            let (size, gap) = (i128::from(from.dims[i]), i128::from(interior[i]));
            let spread = size + (size - 1).max(0) * gap;
            gap >= 0 && spread + i128::from(low[i]) + i128::from(high[i]) == i128::from(to.dims[i])
        });
        let interior = interior.into_iter().map(|gap| gap as u64).collect();
        Ok(fits.then_some(Op::Pad { low, interior }))
    }

    fn gather(&self, op: OpId, from: &Shape, starts: &Shape, to: &Shape) -> Result<Option<Op>, Error> {
        let raw_sizes = self.integers(op, "slice_sizes")?;
        self.gather_with_sizes(op, from, starts, to, raw_sizes)
    }

    fn gather_with_sizes(
        &self,
        op: OpId,
        from: &Shape,
        starts: &Shape,
        to: &Shape,
        raw_sizes: Vec<i64>,
    ) -> Result<Option<Op>, Error> {
        let (rank, places) = (from.dims.len(), starts.dims.len());
        let offsets = self.dims(op, "offset_dims", to.dims.len())?;
        let dropped = self.dims(op, "collapsed_slice_dims", rank)?;
        let batch = self.dims(op, "operand_batching_dims", rank)?;
        let paired = self.dims(op, "start_indices_batching_dims", places)?;
        let map = self.dims(op, "start_index_map", rank)?;
        let sizes: Option<Vec<u64>> = raw_sizes.into_iter().map(|size| size.try_into().ok()).collect();
        // Text leaves it out where it is 0.
        let along = if self.attr(op, "index_vector_dim").is_some() { self.integer(op, "index_vector_dim")? } else { 0 };
        let along = usize::try_from(along).ok().filter(|along| *along <= places);
        let (Some(sizes), Some(along)) = (sizes.filter(|sizes| sizes.len() == rank), along) else {
            return Ok(None);
        };
        // Both the starts' dimensions and those of slices are the result's in their order.
        let mut outer = (0..to.dims.len()).filter(|dim| !offsets.contains(dim));
        let own: Vec<Option<usize>> = (0..places).map(|dim| if dim == along { None } else { outer.next() }).collect();
        let mut inner = offsets.iter().copied();
        let alike = |dim: Option<usize>, size: u64| dim.is_some_and(|dim| to.dims[dim] == size);
        let numbers = starts.dims.get(along).map_or(1, |count| *count);
        let mut fits = from.element == to.element
            && matches!(starts.element.class(), Class::Signed | Class::Unsigned)
            && offsets.is_sorted()
            && map.len() as u64 == numbers
            && batch.len() == paired.len()
            && own.iter().zip(&starts.dims).enumerate().all(|(dim, (own, size))| dim == along || alike(*own, *size));
        let mut parts = Vec::with_capacity(rank);
        for (dim, (size, whole)) in sizes.into_iter().zip(&from.dims).enumerate() {
            let start = map.iter().position(|other| *other == dim);
            let pair = batch.iter().position(|other| *other == dim).and_then(|nth| paired.get(nth));
            let drops = dropped.contains(&dim);
            let at = match pair {
                Some(place) => own[*place],
                None if drops => None,
                None => inner.next(),
            };
            fits &= size <= *whole && if pair.is_some() {
                size == 1 && start.is_none() && !drops && alike(at, *whole)
            } else {
                if drops { size == 1 } else { alike(at, size) }
            };
            parts.push(Along { start, at, size });
        }
        fits &= outer.next().is_none() && inner.next().is_none();
        Ok(fits.then_some(Op::Gather(Gather { from: parts, starts: own })))
    }

    fn torch_index_select(&self, op: OpId, from: &Shape, index: &Shape, to: &Shape) -> Result<Option<Op>, Error> {
        let rank = from.dims.len();
        let batch_dims = usize::try_from(self.integer(op, "batch_dims")?).ok();
        let dim = self.dim(op, "dim", rank)?;
        let Some(batch_dims) = batch_dims.filter(|&b| b <= dim && b <= index.dims.len()) else {
            return Ok(None);
        };
        if from.element != to.element
            || !matches!(index.element.class(), Class::Signed | Class::Unsigned)
            || from.dims[..batch_dims] != index.dims[..batch_dims]
        {
            return Ok(None);
        }
        // Output dims: batch[0..b], from[b..dim], index[b..], from[dim+1..].
        let mut expected = Vec::with_capacity(rank - 1 + index.dims.len() - batch_dims);
        expected.extend_from_slice(&from.dims[..dim]);
        expected.extend_from_slice(&index.dims[batch_dims..]);
        expected.extend_from_slice(&from.dims[dim + 1..]);
        if to.dims != expected {
            return Ok(None);
        }
        let idx_extra = index.dims.len() - batch_dims;
        // `starts` maps each `index` dim to its output dim (batch dims `0..batch_dims`, then `dim..dim+idx_extra`).
        let mut starts = Vec::with_capacity(index.dims.len());
        for d in 0..batch_dims {
            starts.push(Some(d));
        }
        for k in 0..idx_extra {
            starts.push(Some(dim + k));
        }
        let mut parts = Vec::with_capacity(rank);
        for (d, &extent) in from.dims.iter().enumerate() {
            if d < batch_dims {
                parts.push(Along { start: None, at: Some(d), size: 1 });
            } else if d < dim {
                parts.push(Along { start: None, at: Some(d), size: extent });
            } else if d == dim {
                parts.push(Along { start: Some(0), at: None, size: 1 });
            } else {
                parts.push(Along { start: None, at: Some(d - 1 + idx_extra), size: extent });
            }
        }
        Ok(Some(Op::Gather(Gather { from: parts, starts })))
    }

    fn scatter(
        &self,
        op: OpId,
        into: &Shape,
        starts: &Shape,
        updates: &Shape,
        by: Option<Binary>,
    ) -> Result<Option<Op>, Error> {
        let (rank, places) = (into.dims.len(), starts.dims.len());
        let windows = self.dims(op, "update_window_dims", updates.dims.len())?;
        let dropped = self.dims(op, "inserted_window_dims", rank)?;
        let batch = self.dims(op, "input_batching_dims", rank)?;
        let paired = self.dims(op, "scatter_indices_batching_dims", places)?;
        let map = self.dims(op, "scatter_dims_to_operand_dims", rank)?;
        let along = if self.attr(op, "index_vector_dim").is_some() { self.integer(op, "index_vector_dim")? } else { 0 };
        let Some(along) = usize::try_from(along).ok().filter(|along| *along <= places) else {
            return Ok(None);
        };
        let mut outer = (0..updates.dims.len()).filter(|dim| !windows.contains(dim));
        let own: Vec<Option<usize>> = (0..places).map(|dim| if dim == along { None } else { outer.next() }).collect();
        let mut inner = windows.iter().copied();
        let numbers = starts.dims.get(along).map_or(1, |count| *count);
        let alike = |dim: Option<usize>, size: u64| dim.is_some_and(|dim| updates.dims[dim] == size);
        let mut fits = into.element == updates.element
            && matches!(starts.element.class(), Class::Signed | Class::Unsigned)
            && windows.is_sorted()
            && map.len() as u64 == numbers
            && batch.len() == paired.len()
            && own.iter().zip(&starts.dims).enumerate().all(|(dim, (own, size))| dim == along || alike(*own, *size));
        let mut to = Vec::with_capacity(rank);
        for (dim, whole) in into.dims.iter().enumerate() {
            let start = map.iter().position(|other| *other == dim);
            let pair = batch.iter().position(|other| *other == dim).and_then(|nth| paired.get(nth));
            let at = match pair {
                Some(place) => own[*place],
                None if dropped.contains(&dim) => None,
                None => inner.next(),
            };
            let size = if pair.is_some() { 1 } else { at.map_or(1, |at| updates.dims[at]) };
            // A window holds no more than the operand has along it. Along a dimension the windows leave out, or that
            // pairs updates with the operand's batch, each update is at one place, which may be none: of an operand of
            // none there, every update is outside, and the result is the operand (XLA bounds only the windows' extents,
            // `ValidateScatterShapes`).
            fits &= pair.is_some() || at.is_none() || size <= *whole;
            fits &= if pair.is_some() {
                start.is_none() && !dropped.contains(&dim) && alike(at, *whole)
            } else {
                dropped.contains(&dim) || at.is_some()
            };
            to.push(Along { start, at, size });
        }
        fits &= outer.next().is_none() && inner.next().is_none();
        let unique = matches!(self.attr(op, "unique_indices").map(|id| &self.module.attrs[id]), Some(Attr::Bool(true)));
        Ok(fits.then_some(Op::Scatter(Scatter { unique, to, starts: own, by })))
    }

    /// Whether `op`, a product or a convolution, lets floats of 32 bits be rounded to TF32 for their products: where it
    /// asks no more than `HIGH` precision of either operand.
    fn lets_tf32(&self, op: OpId) -> bool {
        self.allows_tf32(self.attr(op, "precision_config"))
    }

    fn allows_tf32(&self, attr: Option<AttrId>) -> bool {
        let Some(attr) = attr else {
            return true;
        };
        let highest = |attr: &AttrId| {
            matches!(&self.module.attrs[*attr], Attr::Case(case) | Attr::String(case) if case == "HIGHEST")
        };
        match &self.module.attrs[attr] {
            Attr::Array(levels) => !levels.iter().any(highest),
            _ => true,
        }
    }

    /// The pairs of dimensions of product `op`, of operands `a` and `b`; `None` where they do not make `to`.
    fn product(&self, op: OpId, a: &Shape, b: &Shape, to: &Shape) -> Result<Option<Dot>, Error> {
        let of = |name: &str, shape: &Shape| self.dims(op, name, shape.dims.len());
        let (a_batch, b_batch) = (of("lhs_batching_dimensions", a)?, of("rhs_batching_dimensions", b)?);
        let (a_over, b_over) = (of("lhs_contracting_dimensions", a)?, of("rhs_contracting_dimensions", b)?);
        let paired = a_batch.len() == b_batch.len() && a_over.len() == b_over.len();
        let batch: Vec<_> = a_batch.into_iter().zip(b_batch).collect();
        let contract: Vec<_> = a_over.into_iter().zip(b_over).collect();
        let pairs = || batch.iter().chain(&contract);
        let alike = pairs().all(|(i, j)| a.dims[*i] == b.dims[*j]);
        let dot = Dot { batch: batch.clone(), contract: contract.clone(), tf32: self.lets_tf32(op), ..Dot::default() };
        let (a_free, b_free) = dot.free(a.dims.len(), b.dims.len());
        let distinct = a_free.len() + batch.len() + contract.len() == a.dims.len()
            && b_free.len() + batch.len() + contract.len() == b.dims.len();
        let dims = batch.iter().map(|(i, _)| a.dims[*i]);
        let dims = dims.chain(a_free.iter().map(|i| a.dims[*i])).chain(b_free.iter().map(|j| b.dims[*j]));
        let fits = paired && alike && distinct && dims.eq(to.dims.iter().copied());
        Ok(fits.then_some(dot))
    }

    fn manual(&mut self, op: OpId, ins: &[Shape], outs: &[Shape]) -> Result<Op, Error> {
        let shardings = |name: &str, count: usize| -> Result<Vec<Sharding>, Error> {
            let listed = self.attr(op, name).map(|attr| self.meshes.shardings(&self.module, attr));
            let listed = listed.unwrap_or_else(|| Ok(Vec::new()))?;
            if listed.len() == count { Ok(listed) } else { self.unfit(op, name) }
        };
        let (inputs, outputs) = (shardings("in_shardings", ins.len())?, shardings("out_shardings", outs.len())?);
        let lists: Vec<AttrId> = ["in_shardings", "out_shardings"].iter().filter_map(|name| self.attr(op, name)).collect();
        let manual = match self.attr(op, "manual_axes").map(|attr| &self.module.attrs[attr]) {
            Some(Attr::Array(axes)) => self.meshes.manual(&self.module, axes, &lists)?,
            _ => return self.unfit(op, "manual_axes"),
        };
        if !manual_axes_valid(&inputs, &outputs, &manual) {
            return self.unfit(op, "manual_axes");
        }
        Ok(Op::Manual { body: self.region(op, 0)?, inputs, outputs, manual })
    }

    fn parse_roundtrip_axes(&self, op: OpId) -> Result<Option<RoundtripAxes>, Error> {
        if let Some(raw) = field(self.frontend_attrs(op), "xla.sdy.manual_axes") {
            let Attr::String(text) = &self.module.attrs[raw] else {
                return self.unfit(op, "xla.sdy.manual_axes");
            };
            let (parsed, attr_id) = crate::read::parse_attr(text)
                .map_err(|why| Error::invalid(format!("xla.sdy.manual_axes: {why}")))?;
            let Attr::Array(attrs) = parsed.attrs[attr_id].clone() else {
                return self.unfit(op, "xla.sdy.manual_axes");
            };
            return Ok(Some(RoundtripAxes::Parsed(parsed, attrs)));
        }
        if let Some(attr) = self.attr(op, "sdy.manual_axes").or_else(|| self.attr(op, "xla.sdy.manual_axes")) {
            let Attr::Array(attrs) = &self.module.attrs[attr] else {
                return self.unfit(op, "manual_axes");
            };
            return Ok(Some(RoundtripAxes::Native(attrs.clone())));
        }
        Ok(None)
    }

    fn parse_roundtrip_shardings(
        &self,
        op: OpId,
        frontend_key: &str,
        native_key: Option<&str>,
    ) -> Result<Option<RoundtripShardings>, Error> {
        if let Some(raw) = field(self.frontend_attrs(op), frontend_key) {
            let Attr::String(text) = &self.module.attrs[raw] else {
                return self.unfit(op, frontend_key);
            };
            let (parsed, attr_id) = crate::read::parse_attr(text)
                .map_err(|why| Error::invalid(format!("{frontend_key}: {why}")))?;
            let shardings = self.meshes.shardings(&parsed, attr_id)?;
            let mesh = self.meshes.sharding_list_mesh(&parsed, attr_id)?;
            return Ok(Some((shardings, mesh)));
        }
        if let Some(key) = native_key
            && let Some(attr) = self.attr(op, key)
        {
            let shardings = self.meshes.shardings(&self.module, attr)?;
            let mesh = self.meshes.sharding_list_mesh(&self.module, attr)?;
            return Ok(Some((shardings, mesh)));
        }
        Ok(None)
    }

    /// Records Shardy round-trip manual-computation boundary metadata (`xla.sdy.GlobalToLocalShape`,
    /// `xla.sdy.LocalToGlobalShape`, `func.call` `manual_axes`, and pre-elision `@Sharding` wrappers)
    /// so `recover_roundtrip_manuals` can reconstruct `Op::Manual` after all function bodies are built.
    fn record_roundtrip_manual(&mut self, body: usize, at: usize, op: OpId, node: &Node) -> Result<(), Error> {
        match &node.op {
            Op::Call { .. } => {
                if let Some(axes) = self.parse_roundtrip_axes(op)? {
                    self.roundtrip_manuals.call_axes.insert((body, at), axes);
                }
            }
            _ if self.module.ops[op].name == "stablehlo.custom_call" => {
                match self.text(op, "call_target_name").ok().as_deref() {
                    Some("Sharding") if node.operands.len() == 1 && node.results.len() == 1 => {
                        let out = &self.values[node.results[0]];
                        if let Some(entry) = self.custom_call_sharding_with_mesh(op, out.dims.len())? {
                            self.roundtrip_manuals.sharding_wrappers.insert((body, at), entry);
                        }
                    }
                    Some("xla.sdy.GlobalToLocalShape") if matches!(node.op, Op::Region(_)) => {
                        if node.operands.len() != node.results.len() {
                            return invalid("xla.sdy.GlobalToLocalShape operand and result counts differ");
                        }
                        let shardings = self.parse_roundtrip_shardings(op, "xla.sdy.in_shardings", None)?;
                        let manual_axes = self.parse_roundtrip_axes(op)?;
                        self.roundtrip_manuals.g2l.insert((body, at), RoundtripBoundary { shardings, manual_axes });
                    }
                    Some("xla.sdy.LocalToGlobalShape") if matches!(node.op, Op::Region(_)) => {
                        if node.operands.len() != node.results.len() {
                            return invalid("xla.sdy.LocalToGlobalShape operand and result counts differ");
                        }
                        let shardings = self.parse_roundtrip_shardings(op, "xla.sdy.out_shardings", Some("sdy.sharding"))?;
                        let manual_axes = self.parse_roundtrip_axes(op)?;
                        self.roundtrip_manuals.l2g.insert((body, at), RoundtripBoundary { shardings, manual_axes });
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Whether `a` and `b` denote the same tensor `(dims, element)` regardless of distinct MLIR
    /// `TypeId`s or dialect encodings (e.g. VHLO vs builtin `tensor<f32>` around `sdy.sharding_constraint`).
    fn same_tensor_type(&self, a: ValueId, b: ValueId) -> bool {
        let unpack = |v: ValueId| match &self.module.types[self.module.values[v]] {
            Type::Tensor { dims, element, .. } => match &self.module.types[*element] {
                Type::Element(name) => Some((dims.as_slice(), name.as_str())),
                _ => None,
            },
            _ => None,
        };
        unpack(a).is_some_and(|ta| unpack(b) == Some(ta))
    }

    /// Matches a 2-argument single-op block `[one, same..., last]` whose `last` returns `repeat`
    /// copies of the single result (`1` for reduce/scatter, `2` for `chlo.scan` `(out, carry)`).
    /// `sdy.sharding_constraint` is only elided when `scalar` is true, matching `Op::Same` in `op()`.
    fn on_two_block(&self, block: BlockId, repeat: usize, scalar: bool) -> Option<(OpId, bool)> {
        let block = &self.module.blocks[block];
        if block.args.len() != 2 {
            return None;
        }
        let [one, ref same @ .., last] = block.ops[..] else {
            return None;
        };
        let mut result = &self.module.ops[one].results;
        for &op_id in same {
            let op = &self.module.ops[op_id];
            let elidable = op.name == "builtin.unrealized_conversion_cast"
                || op.name == "stablehlo.optimization_barrier"
                || (scalar && self.is_trivial_scalar_noop(op_id));
            if !elidable
                || op.operands != *result
                || op.results.len() != result.len()
                || op.operands.iter().zip(&op.results).any(|(&a, &b)| !self.same_tensor_type(a, b))
            {
                return None;
            }
            result = &op.results;
        }
        let [res] = result[..] else {
            return None;
        };
        let mut operands = self.module.ops[one].operands.clone();
        let in_order = operands == block.args;
        let mut expected = block.args.clone();
        operands.sort_unstable();
        expected.sort_unstable();
        let returns_match = self.module.ops[last].operands.len() == repeat
            && self.module.ops[last].operands.iter().all(|&v| v == res);
        (operands == expected && returns_match).then_some((one, in_order))
    }

    /// The one operation on two scalar elements in body `nth` of `op`, if that is all it does, and whether it takes them in order.
    fn on_two(&self, op: OpId, nth: usize) -> Option<(OpId, bool)> {
        let [block] = &self.module.ops[op].regions.get(nth)?[..] else {
            return None;
        };
        self.on_two_block(*block, 1, true)
    }

    fn binary_combiner(&self, one: OpId, in_order: bool, ordered: bool, element: Option<Element>) -> Option<Binary> {
        let (by, classes) = binary(self.module.ops[one].name.strip_prefix("stablehlo.")?)?;
        if let Some(el) = element && !classes.contains(&el.class()) {
            return None;
        }
        let commutes = matches!(
            by,
            Binary::Add | Binary::And | Binary::Maximum | Binary::Minimum | Binary::Multiply | Binary::Or | Binary::Xor
        );
        (commutes || (ordered && in_order)).then_some(by)
    }

    /// The operation that combines two elements in body `nth` of `op`, in whatever order, if that is all it does.
    fn combines(&self, op: OpId, nth: usize) -> Option<Binary> {
        self.combiner(op, nth, false)
    }

    /// A scatter applies the operation to the old element first. Only a commutative
    /// operation also works in the opposite order, or for an unordered reduction.
    fn combiner(&self, op: OpId, nth: usize, ordered: bool) -> Option<Binary> {
        let (one, in_order) = self.on_two(op, nth)?;
        self.binary_combiner(one, in_order, ordered, None)
    }

    /// How body `nth` of `op` compares the first of two elements to the second, if that is all it does.
    fn compares(&self, op: OpId, nth: usize) -> Option<Compare> {
        let (one, _) = self.on_two(op, nth).filter(|(one, in_order)| {
            *in_order && self.module.ops[*one].name == "stablehlo.compare"
        })?;
        self.direction(one).ok().filter(|_| !matches!(self.comparison_order(one), Some("TOTALORDER" | "WEAKORDER")))
    }

    fn comparison_order(&self, op: OpId) -> Option<&str> {
        match &self.module.attrs[self.attr(op, "compare_type")?] {
            Attr::Case(name) => Some(name),
            _ => None,
        }
    }

    fn direction(&self, op: OpId) -> Result<Compare, Error> {
        let Attr::Case(direction) = self.value(op, "comparison_direction")? else {
            return self.unfit(op, "comparison_direction");
        };
        Ok(match direction.as_str() {
            "EQ" => Compare::Eq,
            "NE" => Compare::Ne,
            "GE" => Compare::Ge,
            "GT" => Compare::Gt,
            "LE" => Compare::Le,
            "LT" => Compare::Lt,
            _ => return self.unfit(op, "comparison_direction"),
        })
    }

    fn is_tensor_value(&self, value: ValueId) -> bool {
        matches!(self.module.types[self.module.values[value]], Type::Tensor { .. })
    }

    /// Parses and lowers `chlo.scan`: uses `O(log N)` parallel Hillis-Steele doubling when the
    /// body is an associative 1-input/1-carry single binary reduction returning `(y, y)`, and a
    /// general counted `Op::While` loop for arbitrary multi-input/multi-carry or non-associative scans.
    fn chlo_scan(&mut self, op: OpId, operands: &[Value], results: &[Value]) -> Result<Vec<Node>, Error> {
        if !self.module.ops[op].operands.iter().chain(&self.module.ops[op].results).all(|&v| self.is_tensor_value(v)) {
            return invalid("chlo.scan operands and results must be tensors");
        }
        let segments = |name: &str| -> Result<(usize, usize), Error> {
            let raw = self.integers(op, name)?;
            let [a, b] = raw[..] else { return self.unfit(op, name) };
            let (Ok(a), Ok(b)) = (usize::try_from(a), usize::try_from(b)) else {
                return self.unfit(op, name);
            };
            Ok((a, b))
        };
        let (n_inputs, n_inits) = segments("operandSegmentSizes")?;
        let (n_outputs, n_carries) = segments("resultSegmentSizes")?;
        if n_inputs + n_inits != operands.len()
            || n_outputs + n_carries != results.len()
            || n_carries != n_inits
            || (n_inputs == 0 && n_outputs == 0)
        {
            return invalid("chlo.scan segment sizes do not match operands or results");
        }
        let (inputs, inits) = operands.split_at(n_inputs);
        let (outputs, carries) = results.split_at(n_outputs);
        let opt_bool = |name: &str| -> Result<bool, Error> {
            match self.attr(op, name).map(|a| &self.module.attrs[a]) {
                None => Ok(false),
                Some(Attr::Bool(b)) => Ok(*b),
                _ => self.unfit(op, name),
            }
        };
        let is_reverse = opt_bool("is_reverse")?;
        let is_associative = opt_bool("is_associative")?;
        let ref_val = inputs.first().or_else(|| outputs.first()).copied().expect("non-empty scan");
        let dim = self.dim(op, "dimension", self.values[ref_val].dims.len())?;
        let n = self.values[ref_val].dims[dim];
        if let Some(attr) = self.attr(op, "scan_dim_size") {
            let Attr::Integer { value, .. } = &self.module.attrs[attr] else {
                return self.unfit(op, "scan_dim_size");
            };
            let Ok(want) = u64::try_from(*value) else {
                return self.unfit(op, "scan_dim_size");
            };
            if want != n {
                return invalid("chlo.scan scan_dim_size does not match tensor extent along dimension");
            }
        }

        let without_dim = |shape: &Shape| -> Option<Shape> {
            if shape.dims.len() <= dim || shape.dims[dim] != n {
                return None;
            }
            let mut dims = shape.dims.clone();
            dims.remove(dim);
            Some(Shape { element: shape.element, dims })
        };
        let mut expected_args = Vec::with_capacity(n_inputs + n_inits);
        for &inp in inputs {
            let Some(slice_shape) = without_dim(&self.values[inp]) else {
                return invalid("chlo.scan input shape does not match scan dimension");
            };
            expected_args.push(slice_shape);
        }
        for (&init, &carry) in inits.iter().zip(carries) {
            if self.values[init] != self.values[carry] {
                return invalid("chlo.scan init and carry shapes differ");
            }
            expected_args.push(self.values[init].clone());
        }
        let mut expected_rets = Vec::with_capacity(n_outputs + n_carries);
        for &out in outputs {
            let Some(slice_shape) = without_dim(&self.values[out]) else {
                return invalid("chlo.scan output shape does not match scan dimension");
            };
            expected_rets.push(slice_shape);
        }
        for &carry in carries {
            expected_rets.push(self.values[carry].clone());
        }

        let [blocks] = self.module.ops[op].regions.as_slice() else {
            return invalid("chlo.scan must have exactly one region for its body");
        };
        let [block] = blocks.as_slice() else {
            return invalid("chlo.scan has no region of one block for its body");
        };
        let block = *block;
        let block_args = self.module.blocks[block].args.clone();
        if block_args.len() != expected_args.len() {
            return invalid("chlo.scan body argument count does not match inputs and inits");
        }
        for (&arg_id, expected) in block_args.iter().zip(&expected_args) {
            if !self.is_tensor_value(arg_id) {
                return invalid("chlo.scan body arguments must be tensors");
            }
            let ty = self.module.values[arg_id];
            if self.shape(ty)?.as_ref() != Some(expected) {
                return invalid("chlo.scan body argument shape does not match operand");
            }
        }
        let Some(&last_op) = self.module.blocks[block].ops.last() else {
            return invalid("chlo.scan body returns nothing");
        };
        if !matches!(self.module.ops[last_op].name.as_str(), "stablehlo.return" | "func.return") {
            return invalid(format!("chlo.scan body ends in {}", self.module.ops[last_op].name));
        }
        let ret_ids = self.module.ops[last_op].operands.clone();
        if ret_ids.len() != expected_rets.len() {
            return invalid("chlo.scan body return count does not match outputs and carries");
        }
        for (&ret_id, expected) in ret_ids.iter().zip(&expected_rets) {
            if !self.is_tensor_value(ret_id) {
                return invalid("chlo.scan body results must be tensors");
            }
            let ty = self.module.values[ret_id];
            if self.shape(ty)?.as_ref() != Some(expected) {
                return invalid("chlo.scan body return shape does not match result");
            }
        }

        let zero_lit = |shape: &Shape| {
            if shape.count() == 0 {
                Literal { bytes: Vec::new(), splat: false }
            } else {
                Literal { bytes: vec![0; shape.element.bytes()], splat: true }
            }
        };

        if n == 0 {
            let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
            for &out in outputs {
                let lit = zero_lit(&maker.values[out]);
                maker.nodes.push(Node { op: Op::Constant(lit), operands: Vec::new(), results: vec![out], captures: Vec::new() });
            }
            for (&init, &carry) in inits.iter().zip(carries) {
                maker.becomes(init, carry);
            }
            return Ok(maker.nodes);
        }

        if let ([x], [init], [out], [final_carry]) = (inputs, inits, outputs, carries)
            && self.values[*x] == self.values[*out]
            && self.values[*x].element.is_number()
            && let element = self.values[*x].element
            && let scalar_slice = self.values[*init].dims.is_empty()
            && let Some(by) = self.scan_combiner(block, element, scalar_slice)
            && let Some(identity) = nothing(element, by)
            && (is_associative
                || !matches!(element.class(), Class::Float | Class::Complex)
                || matches!(by, Binary::Maximum | Binary::Minimum))
        {
            let init_is_identity = self.splats.get(init).is_some_and(|b| b == &identity);
            // `rime.chunked_prefix_scan` seeds additive scans with `+0.0`, so only route F32 `Add`
            // `chlo.scan` when `init` is a known non-`-0.0` splat (erasing `-0.0` vs `+0.0` signs
            // when combined once at the end); runtime carries such as `[-0.0, +0.0]` stay bit-exact.
            let init_excludes_neg_zero = self.splats.get(init).is_some_and(|b| b != &(-0.0f32).to_le_bytes());
            let allow_chunked = !self.is_no_fusion(op)
                && (element != Element::F32 || by != Binary::Add || init_excludes_neg_zero);
            let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
            maker.chlo_prefix_scan(
                (*x, *init),
                (dim, is_reverse, by),
                (&identity, init_is_identity, allow_chunked),
                [*out, *final_carry],
                &mut self.functions,
            );
            return Ok(maker.nodes);
        }

        // General counted While loop for arbitrary multi-input/multi-carry or non-associative scans.
        let index = Maker::index_type(n);
        let mut outer = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
        let first = outer.all(index, &[], 0);
        let mut state_inits = Vec::with_capacity(1 + inits.len() + outputs.len());
        state_inits.push(first);
        state_inits.extend_from_slice(inits);
        for &out in outputs {
            let shape = outer.values[out].clone();
            let lit = zero_lit(&shape);
            let acc = outer.op(Op::Constant(lit), &[], shape.element, &shape.dims);
            state_inits.push(acc);
        }
        let shapes: Vec<Shape> = state_inits.iter().map(|&v| outer.values[v].clone()).collect();

        let mut cond = Maker { values: &mut *outer.values, bodies: &mut *outer.bodies, nodes: Vec::new() };
        let cond_args = cond.values_of(&shapes);
        let limit = cond.all(index, &[], n as i64);
        let more = cond.compare(Compare::Lt, cond_args[0], limit);
        let cond_nodes = cond.nodes;
        outer.bodies.push(Body { args: cond_args, nodes: cond_nodes, results: vec![more] });
        let condition = outer.bodies.len() - 1;

        let mut prelude = Maker { values: &mut *outer.values, bodies: &mut *outer.bodies, nodes: Vec::new() };
        let body_args = prelude.values_of(&shapes);
        let step = body_args[0];
        let carry_args = &body_args[1..1 + inits.len()];
        let out_acc_args = &body_args[1 + inits.len()..];
        let idx = if is_reverse {
            let last = prelude.all(index, &[], (n - 1) as i64);
            prelude.op(Op::Binary(Binary::Subtract), &[last, step], index, &[])
        } else {
            step
        };
        let in_slices: Vec<Value> = inputs.iter().map(|&inp| prelude.line(inp, dim, idx)).collect();
        let prelude_nodes = prelude.nodes;
        let carry_args = carry_args.to_vec();
        let out_acc_args = out_acc_args.to_vec();
        let outer_nodes = outer.nodes;

        self.bodies.push(Body { args: body_args, nodes: prelude_nodes, results: Vec::new() });
        let while_body = self.bodies.len() - 1;
        for (&arg_id, val) in block_args.iter().zip(in_slices.into_iter().chain(carry_args)) {
            self.slots[arg_id] = Some(ValueSlot::Leaf(val));
        }
        let body_results = self.fill_ops(while_body, block)?;
        let (out_slices, next_carries) = body_results.split_at(outputs.len());

        let mut epilogue = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
        let updated_accs: Vec<Value> = out_acc_args
            .iter()
            .zip(out_slices)
            .map(|(&acc, &slice)| epilogue.put_line(acc, dim, idx, slice))
            .collect();
        let next_step = epilogue.by(Binary::Add, step, 1);
        let epilogue_nodes = epilogue.nodes;
        self.bodies[while_body].nodes.extend(epilogue_nodes);
        self.bodies[while_body].results = std::iter::once(next_step)
            .chain(next_carries.iter().copied())
            .chain(updated_accs)
            .collect();

        let mut finish = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: outer_nodes };
        let ends = finish.values_of(&shapes);
        finish.nodes.push(Node {
            op: Op::While { condition, body: while_body },
            operands: state_inits,
            results: ends.clone(),
            captures: Vec::new(),
        });
        for (&carry, &end) in carries.iter().zip(&ends[1..1 + inits.len()]) {
            finish.becomes(end, carry);
        }
        for (&out, &end) in outputs.iter().zip(&ends[1 + inits.len()..]) {
            finish.becomes(end, out);
        }
        Ok(finish.nodes)
    }

    /// Recognizes a 2-arg `chlo.scan` body that computes one associative commutative binary op
    /// over its two arguments and returns `(y, y)` for both output slice and carry.
    fn scan_combiner(&self, block: BlockId, element: Element, scalar: bool) -> Option<Binary> {
        let (one, in_order) = self.on_two_block(block, 2, scalar)?;
        self.binary_combiner(one, in_order, false, Some(element))
    }

    /// Whether the one body of `op` returns argument `idx` (`0` or `1`) of its two arguments,
    /// skipping trivial elidable no-ops.
    fn returns_arg(&self, op: OpId, idx: usize) -> bool {
        let blocks = self.module.ops[op].regions.concat();
        let [block] = blocks[..] else {
            return false;
        };
        let block = &self.module.blocks[block];
        if block.args.len() != 2 {
            return false;
        }
        let Some((&last, prefix)) = block.ops.split_last() else {
            return false;
        };
        let mut cur = block.args[idx];
        for &op_id in prefix {
            let inner = &self.module.ops[op_id];
            let elidable = inner.name == "builtin.unrealized_conversion_cast"
                || inner.name == "stablehlo.optimization_barrier"
                || self.is_trivial_scalar_noop(op_id);
            if !elidable
                || inner.operands != [cur]
                || inner.results.len() != 1
                || !self.same_tensor_type(cur, inner.results[0])
            {
                return false;
            }
            cur = inner.results[0];
        }
        self.module.ops[last].operands == [cur]
    }

    fn is_first(&self, op: OpId) -> bool {
        self.returns_arg(op, 0)
    }

    /// Whether the one body of `op` returns the second of its two arguments.
    fn is_second(&self, op: OpId) -> bool {
        self.returns_arg(op, 1)
    }

    /// Decodes a dense constant attribute (`value`) for `stablehlo.constant` or `sdy.constant`.
    fn dense_constant(&mut self, op: OpId, name: &str, out: &Shape) -> Result<Option<Op>, Error> {
        let Attr::Dense(dense) = self.value(op, "value")? else {
            return Ok(Some(Op::Unknown(name.into())));
        };
        let (bytes, of, one) = (dense.bytes.clone(), dense.ty, out.element.bytes());
        // Whichever way it is written, a constant is the same.
        let splat = bytes.chunks(one).all(|element| *element == bytes[..one]) && !bytes.is_empty();
        let bytes = if splat { bytes[..one].to_vec() } else { bytes };
        Ok((self.shape(of)?.as_ref() == Some(out)).then_some(Op::Constant(Literal { bytes, splat })))
    }

    /// Reads one [`Sharding`] from an attribute that is either `#sdy.sharding<...>` directly
    /// or a single-element `#sdy.sharding_per_value<[<...>]>` array.
    fn single_sharding(&self, module: &Module, attr: AttrId) -> Result<Sharding, Error> {
        match &module.attrs[attr] {
            Attr::Array(items) => match items[..] {
                [one] => self.meshes.sharding(module, one),
                _ => Err(Error::invalid("sharding list must contain exactly one sharding")),
            },
            _ => self.meshes.sharding(module, attr),
        }
    }

    /// Extracts an explicit [`Sharding`] from an attribute list carrying either `sdy.sharding` or
    /// round-tripped `mhlo.frontend_attributes = {xla.sdy.sharding = "..."}`.
    fn attr_sharding_with_mesh(
        &self,
        attrs: &[(String, AttrId)],
        rank: usize,
    ) -> Result<Option<ShardingWithMesh>, Error> {
        if let Some(attr) = field(attrs, "sdy.sharding") {
            let sharding = self.single_sharding(&self.module, attr)?;
            let mesh = self.meshes.sharding_attr_mesh(&self.module, attr)?;
            return Ok(Some((sharding, mesh)));
        }
        if let Some(fa) = field(attrs, "mhlo.frontend_attributes")
            && let Attr::Dict(items) = &self.module.attrs[fa]
            && let Some(raw_id) = field(items, "xla.sdy.sharding")
        {
            let Attr::String(text) = &self.module.attrs[raw_id] else {
                return invalid("mhlo.frontend_attributes has an unusable xla.sdy.sharding");
            };
            let (parsed, attr_id) =
                crate::read::parse_attr(text).map_err(|why| Error::invalid(format!("xla.sdy.sharding: {why}")))?;
            let sharding = self.single_sharding(&parsed, attr_id)?;
            let mesh = self.meshes.sharding_attr_mesh(&parsed, attr_id)?;
            return Ok(Some((sharding, mesh)));
        }
        if let Some(attr) = field(attrs, "mhlo.sharding") {
            let Attr::String(text) = &self.module.attrs[attr] else {
                return invalid("mhlo.sharding must be a string");
            };
            return self.meshes.legacy(text, rank).map(|sharding| Some((sharding, None)));
        }
        Ok(None)
    }

    fn custom_call_sharding_with_mesh(&self, op: OpId, rank: usize) -> Result<Option<ShardingWithMesh>, Error> {
        self.attr_sharding_with_mesh(&self.module.ops[op].attrs, rank)
    }

    fn custom_call_sharding(&self, op: OpId, rank: usize) -> Result<Option<Sharding>, Error> {
        Ok(self.custom_call_sharding_with_mesh(op, rank)?.map(|(sharding, _)| sharding))
    }

    /// Reads a `replica_groups` attribute whose IDs partition `0..limit` into groups (requiring
    /// equal group sizes unless `allow_uneven` is true, as StableHLO permits for `all_reduce`).
    fn read_group_rows(
        &self,
        op: OpId,
        name: &str,
        given: AttrId,
        limit: u32,
        allow_uneven: bool,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let all = || vec![(0..limit).collect()];
        let group = |row: &[i64]| {
            row.iter().filter(|&&id| id != -1).map(|&id| u32::try_from(id).ok()).collect::<Option<Vec<_>>>()
        };
        let groups = match &self.module.attrs[given] {
            Attr::Array(rows) => {
                if rows.is_empty() { return Ok(all()); }
                rows.iter().map(|&id| group(&self.listed(id)?)).collect::<Option<Vec<_>>>()
                    .map_or_else(|| self.unfit(op, "replica_groups"), Ok)?
            }
            Attr::Dict(fields) => {
                if limit != self.partitions {
                    return self.unfit(op, "replica_groups");
                }
                self.meshes.groups(&self.module, fields)?
            }
            Attr::Dense(dense) => {
                let cols = match &self.module.types[dense.ty] {
                    Type::Tensor { dims, .. } => match dims.as_slice() {
                        [Some(0), _] => return Ok(all()),
                        [Some(_), Some(n)] if *n != 0 => *n as usize,
                        _ => return self.unfit(op, "replica_groups"),
                    },
                    _ => return self.unfit(op, "replica_groups"),
                };
                self.listed(given).and_then(|ids| ids.chunks(cols).map(group).collect())
                    .map_or_else(|| self.unfit(op, "replica_groups"), Ok)?
            }
            _ => return self.unfit(op, "replica_groups"),
        };
        if groups.is_empty() || groups.iter().any(Vec::is_empty) {
            return self.unfit(op, "replica_groups");
        }
        let mut devices = groups.concat();
        devices.sort_unstable();
        if devices.last().is_some_and(|&id| id >= limit)
            || devices.windows(2).any(|pair| pair[0] == pair[1])
            || (name != "collective_broadcast" && devices.len() != limit as usize)
        {
            return self.unfit(op, "replica_groups");
        }
        if !allow_uneven && groups.iter().any(|group| group.len() != groups[0].len()) {
            return Err(Error::unimplemented(format!("stablehlo.{name} among groups of different sizes")));
        }
        Ok(groups)
    }

    /// Parses and validates `source_target_pairs` (`tensor<Kx2xi64>`, unique sources/targets in
    /// `0..limit`) and expands it into global `(from, to)` pairs and communication groups.
    fn parse_source_target_pairs(
        &self,
        op: OpId,
        cross_partition: bool,
        require_nonempty: bool,
    ) -> Result<PairsAndGroups, Error> {
        let (r_count, p_count) = (self.replicas, self.partitions);
        let limit = if cross_partition { p_count } else { r_count };
        if let Some(attr) = self.attr(op, "source_target_pairs")
            && let Attr::Dense(dense) = &self.module.attrs[attr]
        {
            match &self.module.types[dense.ty] {
                Type::Tensor { dims, .. } if dims.len() == 2 && dims[1] == Some(2) => {}
                _ => return self.unfit(op, "source_target_pairs"),
            }
        }
        let raw = self.integers(op, "source_target_pairs")?;
        if !raw.len().is_multiple_of(2) || (require_nonempty && raw.is_empty()) {
            return self.unfit(op, "source_target_pairs");
        }
        let pair = |[from, to]: &[i64; 2]| Some((u32::try_from(*from).ok()?, u32::try_from(*to).ok()?));
        let pairs: Option<Vec<(u32, u32)>> = raw.as_chunks().0.iter().map(pair).collect();
        let once = |mut devices: Vec<u32>| {
            devices.sort_unstable();
            devices.windows(2).all(|pair| pair[0] != pair[1]) && devices.last().is_none_or(|id| *id < limit)
        };
        let pairs = pairs.filter(|pairs| {
            let (from, to) = pairs.iter().copied().unzip();
            once(from) && once(to)
        });
        let pairs = pairs.map_or_else(|| self.unfit(op, "source_target_pairs"), Ok)?;
        let expanded: Vec<(u32, u32)> = if cross_partition {
            (0..r_count)
                .flat_map(|r| pairs.iter().map(move |&(from, to)| (r * p_count + from, r * p_count + to)))
                .collect()
        } else {
            (0..p_count)
                .flat_map(|p| pairs.iter().map(move |&(from, to)| (from * p_count + p, to * p_count + p)))
                .collect()
        };
        // Those that no pair joins do not wait for each other.
        let joined: Vec<[u32; 2]> = expanded.iter().map(|&(from, to)| [from, to]).collect();
        let groups = together(r_count * p_count, joined.iter().map(|pair| &pair[..]));
        Ok((expanded, groups))
    }

    /// Which devices do `op` among each other, in as large groups.
    fn groups(&self, op: OpId, name: &str) -> Result<Vec<Vec<u32>>, Error> {
        self.groups_of(op, name, &|field| self.attr(op, field))
    }

    /// [`Self::groups`], where `attr` finds the attributes that say: `op`'s own, or those of its configuration.
    fn groups_of(&self, op: OpId, name: &str, attr: &dyn Fn(&str) -> Option<AttrId>) -> Result<Vec<Vec<u32>>, Error> {
        let is_set = |name: &str| match attr(name).map(|attr| &self.module.attrs[attr]) {
            Some(Attr::Integer { value, .. }) => *value > 0,
            Some(Attr::Bool(set)) => *set,
            Some(Attr::Unit) => true,
            _ => false,
        };
        let (r_count, p_count) = (self.replicas, self.partitions);
        let total = r_count * p_count;
        let allow_uneven = matches!(name, "all_reduce" | "collective_broadcast");
        let has_channel = is_set("channel_id");
        let global_ids = is_set("use_global_device_ids");
        let read_replicas = || -> Result<Vec<Vec<u32>>, Error> {
            match attr("replica_groups") {
                Some(given) => self.read_group_rows(op, name, given, r_count, allow_uneven),
                None if r_count == 1 => Ok(vec![vec![0]]),
                None => invalid(format!("stablehlo.{name} has no replica_groups")),
            }
        };
        if !has_channel {
            if global_ids {
                return self.unfit(op, "use_global_device_ids");
            }
            // StableHLO `cross_replica`: each replica group runs independently on every partition.
            let replicas = read_replicas()?;
            let mut out = Vec::with_capacity(replicas.len() * p_count as usize);
            for group in replicas {
                for p in 0..p_count {
                    out.push(group.iter().map(|&r| r * p_count + p).collect());
                }
            }
            return Ok(out);
        }
        if matches!(name, "all_to_all" | "ragged_all_to_all" | "collective_broadcast") {
            let Some(given) = attr("replica_groups") else {
                return invalid(format!("stablehlo.{name} has no replica_groups"));
            };
            if global_ids {
                return self.read_group_rows(op, name, given, total, allow_uneven);
            }
            // StableHLO `cross_partition`: each partition group runs independently in every replica.
            let parts = self.read_group_rows(op, name, given, p_count, allow_uneven)?;
            return Ok(crate::exchange::replicate_groups(parts, r_count, p_count));
        }
        if !global_ids {
            // StableHLO `cross_replica_and_partition`: partition-major Cartesian expansion
            // `(replica_id, partition_id)` for each `partition_id in 0..P`, `replica_id in group`.
            let replicas = read_replicas()?;
            return Ok(replicas
                .into_iter()
                .map(|group| {
                    (0..p_count)
                        .flat_map(|p| group.iter().map(move |&r| r * p_count + p))
                        .collect()
                })
                .collect());
        }
        // StableHLO `flattened_ids`: global device IDs `replica_id * P + partition_id`.
        let Some(given) = attr("replica_groups") else {
            return invalid(format!("stablehlo.{name} has no replica_groups"));
        };
        if r_count > 1 && matches!(&self.module.attrs[given], Attr::Dict(_)) {
            let parts = self.read_group_rows(op, name, given, p_count, allow_uneven)?;
            return Ok(crate::exchange::replicate_groups(parts, r_count, p_count));
        }
        self.read_group_rows(op, name, given, total, allow_uneven)
    }

    fn exchange(&self, op: OpId, name: &str, ins: &[Shape], outs: &[Shape]) -> Result<Option<Op>, Error> {
        let reduction = matches!(name, "all_reduce" | "reduce_scatter").then(|| self.combines(op, 0));
        let Some(by) = reduction.unwrap_or(Some(Binary::Add)) else {
            let blocks = self.module.ops[op].regions.concat();
            let inside = blocks.iter().flat_map(|block| &self.module.blocks[*block].ops);
            let inside: Vec<&str> = inside.map(|op| self.module.ops[*op].name.as_str()).collect();
            return Ok(Some(Op::Unknown(format!("stablehlo.{name} by {}", inside.join(", ")))));
        };
        if name == "collective_permute" {
            let has_channel = matches!(
                self.attr(op, "channel_id").map(|attr| &self.module.attrs[attr]),
                Some(Attr::Integer { value, .. }) if *value > 0
            );
            let (expanded, groups) = self.parse_source_target_pairs(op, has_channel, false)?;
            return Ok((ins == outs).then_some(Op::Exchange(Exchange { kind: Kind::Permute(expanded), groups })));
        }
        let groups = self.groups(op, name)?;
        let count = groups.first().map_or(1, |group| group.len() as u64);
        let rank = ins.first().map_or(0, |shape| shape.dims.len());
        // Each operand with its extent along `dim` changed.
        let changed = |dim: usize, to: &dyn Fn(u64) -> Option<u64>| -> Option<Vec<Shape>> {
            let one = |shape: &Shape| {
                let mut shape = shape.clone();
                let size = shape.dims.get_mut(dim)?;
                *size = to(*size)?;
                Some(shape)
            };
            ins.iter().map(one).collect()
        };
        let more = |size: u64| size.checked_mul(count);
        let part = |size: u64| size.is_multiple_of(count).then(|| size / count);
        let (kind, want) = match name {
            "all_reduce" => (Kind::AllReduce(by), Some(ins.to_vec())),
            "all_gather" => {
                let dim = self.dim(op, "all_gather_dim", rank)?;
                (Kind::AllGather { dim }, changed(dim, &more))
            }
            "reduce_scatter" => {
                let dim = self.dim(op, "scatter_dimension", rank)?;
                (Kind::ReduceScatter { by, dim }, changed(dim, &part))
            }
            _ => {
                let (split, concat) = (self.dim(op, "split_dimension", rank)?, self.dim(op, "concat_dimension", rank)?);
                if self.integer(op, "split_count")? != count as i64 {
                    return self.unfit(op, "split_count");
                }
                let want = changed(split, &part).and_then(|parts| {
                    let one = |mut shape: Shape| {
                        shape.dims[concat] = more(shape.dims[concat])?;
                        Some(shape)
                    };
                    parts.into_iter().map(one).collect()
                });
                (Kind::AllToAll { split, concat }, want)
            }
        };
        let fits = !ins.is_empty() && want.as_deref() == Some(outs);
        Ok(fits.then_some(Op::Exchange(Exchange { kind, groups })))
    }

    /// JAX's `ragged_all_to_all`, a custom call whose operands are the rows that a device sends, the output they land in,
    /// and the offset in the rows of each update, its rows and its offset in the output; and whose devices its
    /// configuration says. Each device has as many updates for each of its group.
    fn ragged(&self, op: OpId, ins: &[Shape], outs: &[Shape]) -> Result<Option<Op>, Error> {
        let name = "ragged_all_to_all";
        let ([operand, output, offsets @ ..], [result]) = (ins, outs) else {
            return Ok(None);
        };
        let updates = offsets.first().and_then(|first| first.dims.first()).copied().unwrap_or(0);
        // Integers of whole bytes, as many as the updates.
        let index = |shape: &Shape| shape.dims == [updates] && shape.element.is_integer() && shape.element.width() >= 8;
        let rows = |shape: &Shape| shape.element == operand.element && shape.dims.get(1..) == operand.dims.get(1..);
        if offsets.len() != 4 || !offsets.iter().all(index) || operand.dims.is_empty() || !rows(output) || result != output {
            return Ok(None);
        }
        let config = match self.attr(op, "backend_config").map(|attr| &self.module.attrs[attr]) {
            Some(Attr::Dict(fields)) => fields,
            _ => return self.unfit(op, "backend_config"),
        };
        let groups = self.groups_of(op, name, &|key| field(config, key))?;
        let count = groups.first().map_or(1, |group| group.len() as u64);
        Ok((updates > 0 && updates.is_multiple_of(count)).then_some(Op::Exchange(Exchange { kind: Kind::RaggedAllToAll, groups })))
    }

    /// Parses an external `stablehlo.custom_call` (typed XLA FFI `api_version = 4` or legacy
    /// untyped `api_version <= 3`).
    fn custom_call(&mut self, op: OpId, ins: &[Shape], outs: &[Shape]) -> Result<Import, Error> {
        let target = self.text(op, "call_target_name")?;
        if let Some(called) = self.attr(op, "called_computations")
            && matches!(&self.module.attrs[called], Attr::Array(items) if !items.is_empty())
        {
            return Ok(Import::Native(Op::Unknown(format!("stablehlo.custom_call to {target} with called_computations"))));
        }
        let api_version = match self.attr(op, "api_version").map(|id| &self.module.attrs[id]) {
            None => Some(1),
            Some(Attr::Integer { value, .. }) if (0..=4).contains(value) => Some((*value as u32).max(1)),
            Some(Attr::Case(name)) => [
                "API_VERSION_UNSPECIFIED", "API_VERSION_ORIGINAL", "API_VERSION_STATUS_RETURNING",
                "API_VERSION_STATUS_RETURNING_UNIFIED", "API_VERSION_TYPED_FFI",
            ].iter().position(|&n| n == name).map(|v| v.max(1) as u32),
            _ => None,
        }.map_or_else(|| self.unfit(op, "api_version"), Ok)?;
        let has_side_effect = matches!(
            self.attr(op, "has_side_effect").map(|id| &self.module.attrs[id]),
            Some(Attr::Bool(true))
        );
        let layout_array = |name: &str| -> Result<Option<&[AttrId]>, Error> {
            let Some(id) = self.attr(op, name) else {
                return Ok(None);
            };
            match &self.module.attrs[id] {
                Attr::Array(items) => Ok(Some(items.as_slice())),
                _ => self.unfit(op, name),
            }
        };
        // VHLO encodes absent layout lists as empty arrays.
        let op_layouts = layout_array("operand_layouts")?.filter(|l| !l.is_empty());
        let res_layouts = layout_array("result_layouts")?.filter(|l| !l.is_empty());
        let parse_layouts = |attr_name: &str,
                             layouts: Option<&[AttrId]>,
                             shapes: &[Shape]|
         -> Result<Vec<Option<Vec<usize>>>, Error> {
            let mut parsed = vec![None; shapes.len()];
            let Some(items) = layouts else {
                return Ok(parsed);
            };
            if items.len() != shapes.len() {
                return self.unfit(op, attr_name);
            }
            for ((&item, shape), slot) in items.iter().zip(shapes).zip(&mut parsed) {
                let Some(order) = self.listed(item) else {
                    return self.unfit(op, attr_name);
                };
                *slot = crate::options::validate_minor_to_major(&order, shape.dims.len())?;
            }
            Ok(parsed)
        };
        let parsed_op_layouts = parse_layouts("operand_layouts", op_layouts, ins)?;
        let result_orders = parse_layouts("result_layouts", res_layouts, outs)?;
        let tilings = layout_array("result_tilings")?.unwrap_or_default();
        if !tilings.is_empty() && tilings.len() != outs.len() { return self.unfit(op, "result_tilings"); }
        let mut parsed_res_layouts = Vec::with_capacity(outs.len());
        for (i, (order, shape)) in result_orders.into_iter().zip(outs).enumerate() {
            let tiles = match tilings.get(i).map(|&t| &self.module.attrs[t]) {
                None => &[][..],
                Some(Attr::Array(items)) => items.as_slice(),
                _ => return self.unfit(op, "result_tilings"),
            };
            let mut layout = crate::options::BoundaryLayout { order, ..Default::default() };
            for &tile in tiles {
                let sizes = self.listed(tile).ok_or_else(|| Error::invalid("expected integer tile sizes"))?;
                layout.tiles.push(sizes);
            }
            parsed_res_layouts.push(layout.resolve(shape)?);
        }
        let reorder = parsed_op_layouts.iter().any(Option::is_some)
            || parsed_res_layouts.iter().any(|l| l.order.is_some() || !l.tile_sizes.is_empty());
        let mut aliases = Vec::new();
        if let Some(id) = self.attr(op, "output_operand_aliases") {
            let Attr::Array(items) = &self.module.attrs[id] else { return self.unfit(op, "output_operand_aliases") };
            let raw = &self.module.ops[op];
            let mut claimed = (vec![false; outs.len()], vec![false; ins.len()]);
            for &item in items {
                let Attr::OutputOperandAlias { output_tuple_indices, operand_index, operand_tuple_indices } =
                    &self.module.attrs[item] else { return self.unfit(op, "output_operand_aliases") };
                let source = std::iter::once(*operand_index).chain(operand_tuple_indices.iter().copied()).collect::<Vec<_>>();
                let single = matches!(raw.results.as_slice(), [v] if
                    output_tuple_indices.is_empty() || matches!(self.module.types[self.module.values[*v]], Type::Tuple(_)));
                let dest = single.then_some(0).into_iter().chain(output_tuple_indices.iter().copied()).collect::<Vec<_>>();
                let from = self.call_leaves(&raw.operands, &source);
                let to = self.call_leaves(&raw.results, &dest);
                let (Some(from), Some(to)) = (from, to) else { return invalid("invalid custom call tuple alias path") };
                if from.is_empty() || from.len() != to.len() { return invalid("custom call alias arity mismatch"); }
                for (r, a) in to.zip(from) {
                    if ins[a].element == Element::Token || outs[r].element == Element::Token
                        || ins[a].bytes() != parsed_res_layouts[r].bytes(&outs[r])
                        || std::mem::replace(&mut claimed.0[r], true) || std::mem::replace(&mut claimed.1[a], true)
                    {
                        return invalid("custom call requires exclusive equal-size aliases");
                    }
                    aliases.push((r, a));
                }
            }
        }
        let config = if api_version == 4 {
            let attrs = match self.attr(op, "backend_config").map(|id| &self.module.attrs[id]) {
                None => Vec::new(),
                Some(Attr::String(s)) if s.is_empty() => Vec::new(),
                Some(Attr::Dict(fields)) => self.ffi_fields(op, fields)?,
                _ => return self.unfit(op, "backend_config"),
            };
            CustomConfig::Attrs(attrs)
        } else {
            let bytes = match self.attr(op, "backend_config").map(|id| &self.module.attrs[id]) {
                None => Vec::new(),
                Some(Attr::String(s)) => s.as_bytes().to_vec(),
                _ => return self.unfit(op, "backend_config"),
            };
            CustomConfig::Opaque(bytes)
        };
        if matches!(target.as_str(), "rime.ring_step" | "rime.paged_kv_write") {
            use rime_graph::placement::CacheRows;
            let ([cache, updates], [out]) = (ins, outs) else { return invalid("expected cache, updates and one result") };
            let ([banks, width, trailing @ ..], [batch, row @ ..]) = (&cache.dims[..], &updates.dims[..])
                else { return invalid("cache writes need a bank and row dimension") };
            let count = |n: u64| u32::try_from(n).ok().filter(|&i| i > 0)
                .ok_or_else(|| Error::invalid("invalid cache extent"));
            let (banks, width, batch) = (count(*banks)?, count(*width)?, count(*batch)?);
            if cache != out || cache.element != updates.element || trailing != row || has_side_effect
                || !matches!(aliases.as_slice(), [] | [(0, 0)])
                || !matches!(&config, CustomConfig::Attrs(attrs) if attrs.is_empty())
                || reorder
                || banks.checked_mul(width).is_none()
            {
                return invalid("invalid cache update contract");
            }
            let rows = if target == "rime.ring_step" {
                if batch > banks { return invalid("more ring updates than streams"); }
                CacheRows::Ring { streams: banks, length: width }
            } else {
                CacheRows::Paged { pages: banks, size: width }
            };
            return Ok(Import::CacheWrite(rows));
        }
        if let Some(field) = WorkField::parse(&target)? {
            if !ins.is_empty() || !matches!(outs, [out] if field.accepts(out))
                || has_side_effect || !aliases.is_empty()
                || !matches!(&config, CustomConfig::Attrs(attrs) if attrs.is_empty())
                || reorder
            {
                return self.unfit(op, "dynamic work input");
            }
            return Ok(Import::Native(Op::Work(field)));
        }
        let call = Box::new(CustomCall {
            target,
            api_version,
            has_side_effect,
            config,
            aliases,
            operand_logical_dims: Vec::new(),
            result_logical_dims: Vec::new(),
        });
        if reorder {
            Ok(Import::Layouts(call, (parsed_op_layouts, parsed_res_layouts)))
        } else {
            Ok(Import::Native(Op::CustomCall(call)))
        }
    }

    fn attr_element(&self, ty: TypeId) -> Option<Element> {
        let Type::Element(name) = &self.module.types[ty] else {
            return None;
        };
        if name == "index" {
            Some(Element::S64)
        } else {
            Element::from_name(name)
        }
    }

    fn ffi_attr(&self, op: OpId, id: AttrId) -> Result<FfiAttr, Error> {
        let element_of = |ty| self.attr_element(ty).filter(|e| *e != Element::Token)
            .map_or_else(|| self.unfit(op, "backend_config"), Ok);
        let scalar = |ty, word: [u8; 8]| {
            let element = element_of(ty)?;
            let bytes = word.get(..element.bytes()).ok_or_else(|| Error::invalid("FFI scalar width exceeds its carrier"))?;
            Ok(FfiAttr::Scalar { element, bytes: bytes.to_vec() })
        };
        match &self.module.attrs[id] {
            Attr::Bool(b) => Ok(FfiAttr::Scalar { element: Element::Pred, bytes: vec![u8::from(*b)] }),
            Attr::Integer { ty, value } => scalar(*ty, value.to_le_bytes()),
            Attr::Float { ty, bits } => scalar(*ty, bits.to_le_bytes()),
            Attr::String(s) => Ok(FfiAttr::String(s.clone())),
            Attr::DenseArray { ty, bytes } => {
                let element = element_of(*ty)?;
                if !bytes.len().is_multiple_of(element.bytes()) { return invalid("incomplete FFI array element"); }
                Ok(FfiAttr::Array { element, count: bytes.len() / element.bytes(), bytes: bytes.clone() })
            }
            Attr::Dense(dense) => {
                let Type::Tensor { dims, element: elem_ty, .. } = &self.module.types[dense.ty] else {
                    return self.unfit(op, "backend_config");
                };
                let element = element_of(*elem_ty)?;
                let count = dims.iter().try_fold(1usize, |n, d| n.checked_mul(usize::try_from((*d)?).ok()?))
                    .ok_or_else(|| Error::invalid("custom_call dense attribute shape overflows"))?;
                let bytes = if dense.splat {
                    let len = count.checked_mul(element.bytes()).ok_or_else(|| Error::invalid("FFI array byte count"))?;
                    let mut expanded = Vec::new();
                    expanded.try_reserve_exact(len).map_err(|e| Error::exhausted(e.to_string()))?;
                    for _ in 0..count { expanded.extend_from_slice(&dense.bytes); }
                    expanded
                } else { dense.bytes.clone() };
                Ok(FfiAttr::Array { element, count, bytes })
            }
            Attr::Array(items) => {
                // Flatten repeated scalar and typed array fragments into
                // the single contiguous array accepted by XLA FFI.
                let mut dtype = None;
                let mut data = Vec::new();
                for &item in items {
                    let (element, bytes) = match self.ffi_attr(op, item)? {
                        FfiAttr::Scalar { element, bytes } | FfiAttr::Array { element, bytes, .. } => (element, bytes),
                        _ => return self.unfit(op, "backend_config"),
                    };
                    if dtype.replace(element).is_some_and(|old| old != element) {
                        return invalid("mixed FFI array element types");
                    }
                    data.extend(bytes);
                }
                let element = dtype.ok_or_else(|| Error::invalid("an empty FFI array needs an element type"))?;
                Ok(FfiAttr::Array { element, count: data.len() / element.bytes(), bytes: data })
            }
            Attr::Dict(fields) => self.ffi_fields(op, fields).map(FfiAttr::Dict),
            _ => self.unfit(op, "backend_config"),
        }
    }

    fn ffi_fields(&self, op: OpId, fields: &[(String, AttrId)]) -> Result<Vec<(String, FfiAttr)>, Error> {
        let mut attrs = fields.iter().map(|(key, id)| Ok((key.clone(), self.ffi_attr(op, *id)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        attrs.sort_by(|a, b| a.0.cmp(&b.0));
        if attrs.windows(2).any(|pair| pair[0].0 == pair[1].0) { return invalid("duplicate FFI attribute"); }
        Ok(attrs)
    }

    fn reduce(&mut self, op: OpId, ins: &[Shape], outs: &[Shape]) -> Result<Option<Op>, Error> {
        let (inputs, starts) = ins.split_at(outs.len());
        // Whichever way it goes over them is as good, so it is one way everywhere: row after row.
        let mut dims = self.dims(op, "dimensions", inputs[0].dims.len())?;
        dims.sort_unstable();
        let kept = |shape: &Shape| -> Vec<u64> {
            let kept = shape.dims.iter().enumerate().filter(|(i, _)| !dims.contains(i));
            kept.map(|(_, size)| *size).collect()
        };
        let fits = inputs.iter().zip(starts).zip(outs).all(|((input, start), out)| {
            input.dims == inputs[0].dims
                && *start == Shape::scalar(input.element)
                && *out == Shape { element: input.element, dims: kept(input) }
        });
        if let Some(other) = self.other_than_each(op) {
            return Ok(Some(Op::Unknown(format!("stablehlo.reduce by {other}"))));
        }
        let body = self.scalar_region(op, 0)?;
        Ok(fits.then_some(Op::Reduce { dims, body }))
    }

    /// Decodes a tracked constant integer tensor on demand (no arbitrary element-count cap).
    fn const_ints_of(&self, val: Value) -> Option<Vec<i64>> {
        let (lit, shape) = self.const_literals.get(&val)?;
        let count = shape.count();
        let width = shape.element.bytes();
        Some(if lit.splat {
            let v = Number::read(shape.element, &lit.bytes).int();
            vec![v; count]
        } else {
            lit.bytes.chunks_exact(width).map(|c| Number::read(shape.element, c).int()).collect()
        })
    }

    /// Resolves a 1D integer shape vector into per-axis [`ShapeElem`]s (either live dynamic scalar
    /// SSA values or static constant integers decoded lazily from `const_literals`).
    fn shape_vec_elems_of(&self, val: Value) -> Option<Vec<ShapeElem>> {
        if let Some(elems) = self.shape_vec_elems.get(&val) {
            return Some(elems.clone());
        }
        let ints = self.const_ints_of(val)?;
        if self.values[val].dims.len() == 1 {
            Some(ints.into_iter().map(ShapeElem::Static).collect())
        } else {
            None
        }
    }

    /// Records constant integer literals, host-evaluable typed [`DimOp`] DAG nodes on scalar
    /// integer values, and 1D shape-vector elements (`Reshape`/`Concatenate`).
    fn track_scalar_and_shape_metadata(&mut self, node: &Node) {
        let &[res] = &node.results[..] else {
            return;
        };
        let shape = self.values[res].clone();
        if let Op::Constant(lit) = &node.op
            && shape.element.is_integer()
            && shape.dims.len() <= 2
        {
            if shape.dims.is_empty() {
                let value = Number::read(shape.element, &lit.bytes).int();
                let id = self.intern_dim_op(DimOp::Const { value, element: shape.element });
                self.host_exprs.insert(res, id);
            }
            self.const_literals.insert(res, (lit.clone(), shape.clone()));
        }
        if shape.dims.is_empty() && shape.element.is_integer() {
            let expr_id = match (&node.op, &node.operands[..]) {
                (Op::Same | Op::Barrier | Op::Place(_) | Op::Constrain(_) | Op::PropagationBarrier { .. }, &[src]) => {
                    self.host_exprs.get(&src).copied()
                }
                (Op::Convert, &[src]) => self
                    .host_exprs
                    .get(&src)
                    .copied()
                    .map(|src_id| self.intern_dim_op(DimOp::Convert { src: src_id, element: shape.element })),
                (Op::Binary(bin), &[a, b])
                    if matches!(
                        bin,
                        Binary::Add
                            | Binary::Subtract
                            | Binary::Multiply
                            | Binary::Divide
                            | Binary::Minimum
                            | Binary::Maximum
                    ) =>
                {
                    match (self.host_exprs.get(&a).copied(), self.host_exprs.get(&b).copied()) {
                        (Some(lhs), Some(rhs)) => {
                            Some(self.intern_dim_op(DimOp::Binary { op: *bin, lhs, rhs, element: shape.element }))
                        }
                        _ => None,
                    }
                }
                (Op::Clamp, &[lo, x, hi]) => {
                    match (
                        self.host_exprs.get(&lo).copied(),
                        self.host_exprs.get(&x).copied(),
                        self.host_exprs.get(&hi).copied(),
                    ) {
                        (Some(lo), Some(x), Some(hi)) => {
                            Some(self.intern_dim_op(DimOp::Clamp { lo, x, hi, element: shape.element }))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(id) = expr_id {
                self.host_exprs.insert(res, id);
            }
        }
        if shape.dims.len() <= 2 && shape.element.is_integer() {
            match (&node.op, &node.operands[..]) {
                (Op::Same | Op::Barrier | Op::Place(_) | Op::Constrain(_), &[src]) => {
                    if let Some(lit) = self.const_literals.get(&src).cloned() {
                        self.const_literals.insert(res, lit);
                    }
                }
                (Op::Convert, &[src]) => {
                    if let Some(ints) = self.const_ints_of(src) {
                        let mut bytes = Vec::with_capacity(ints.len() * shape.element.bytes());
                        for v in ints {
                            let mut buf = vec![0u8; shape.element.bytes()];
                            Number::Int(v).write(shape.element, &mut buf);
                            bytes.extend_from_slice(&buf);
                        }
                        self.const_literals.insert(res, (Literal { bytes, splat: false }, shape.clone()));
                    }
                }
                _ => {}
            }
        }
        // Track 1D shape tensors (`tensor<NxI32>`) constructed from scalar extents via Reshape/Concatenate.
        if shape.dims.len() == 1 && shape.element.is_integer() {
            match (&node.op, &node.operands[..]) {
                (Op::Same | Op::Convert | Op::Barrier | Op::Place(_) | Op::Constrain(_), &[src]) => {
                    if let Some(elems) = self.shape_vec_elems.get(&src).cloned() {
                        self.shape_vec_elems.insert(res, elems);
                    }
                }
                (Op::Reshape | Op::Broadcast { .. }, &[src])
                    if shape.dims == [1] && self.values[src].dims.is_empty() =>
                {
                    let elem = if let Some(ints) = self.const_ints_of(src) {
                        ShapeElem::Static(ints[0])
                    } else {
                        ShapeElem::Dynamic(src)
                    };
                    self.shape_vec_elems.insert(res, vec![elem]);
                }
                (Op::Concatenate { dim: 0 }, ops) => {
                    let mut elems = Vec::new();
                    let mut all_known = true;
                    for &v in ops {
                        if let Some(part) = self.shape_vec_elems_of(v) {
                            elems.extend_from_slice(&part);
                        } else {
                            all_known = false;
                            break;
                        }
                    }
                    if all_known && elems.len() as u64 == shape.dims[0] {
                        self.shape_vec_elems.insert(res, elems);
                    }
                }
                _ => {}
            }
        }
    }

    /// Emits `AND_{(axis, sz) in dyn_axes} (Iota(axis) < Broadcast(sz))` as `Pred[dims]`.
    fn emit_valid_mask(&mut self, dims: &[u64], dyn_axes: &[(usize, Value)], out: &mut Vec<Node>) -> Value {
        let mut mask: Option<Value> = None;
        for &(axis, size_val) in dyn_axes {
            let idx = self.fresh_value(Shape { element: Element::S32, dims: dims.to_vec() });
            out.push(Node { op: Op::Iota { dim: axis }, operands: Vec::new(), results: vec![idx], captures: Vec::new() });
            let size_s32 = self.ensure_s32(size_val, out);
            let bcast_lim = self.fresh_value(Shape { element: Element::S32, dims: dims.to_vec() });
            out.push(Node {
                op: Op::Broadcast { dims: Vec::new() },
                operands: vec![size_s32],
                results: vec![bcast_lim],
                captures: Vec::new(),
            });
            let lt = self.fresh_value(Shape { element: Element::Pred, dims: dims.to_vec() });
            out.push(Node {
                op: Op::Compare(Compare::Lt),
                operands: vec![idx, bcast_lim],
                results: vec![lt],
                captures: Vec::new(),
            });
            mask = Some(match mask {
                None => lt,
                Some(prev) => {
                    let both = self.fresh_value(Shape { element: Element::Pred, dims: dims.to_vec() });
                    out.push(Node {
                        op: Op::Binary(Binary::And),
                        operands: vec![prev, lt],
                        results: vec![both],
                        captures: Vec::new(),
                    });
                    both
                }
            });
        }
        mask.expect("non-empty dynamic axes")
    }

    /// Gathers from `src` along a single `axis` using 1D `S32` `indices` (`[out_len]`), producing
    /// `src`'s shape with `dims[axis] = out_len` (writing directly to `dst` if provided).
    fn emit_gather_along_axis(
        &mut self,
        src: Value,
        axis: usize,
        indices: Value,
        dst: Option<Value>,
        out: &mut Vec<Node>,
    ) -> Value {
        let src_sh = self.values[src].clone();
        let out_len = self.values[indices].dims[0];
        let mut out_dims = src_sh.dims.clone();
        out_dims[axis] = out_len;
        let res = dst.unwrap_or_else(|| self.fresh_value(Shape { element: src_sh.element, dims: out_dims }));
        let from: Vec<Along> = src_sh
            .dims
            .iter()
            .enumerate()
            .map(|(k, &size)| {
                if k == axis {
                    Along { start: Some(0), at: None, size: 1 }
                } else {
                    Along { start: None, at: Some(k), size }
                }
            })
            .collect();
        out.push(Node {
            op: Op::Gather(Gather { from, starts: vec![Some(axis)] }),
            operands: vec![src, indices],
            results: vec![res],
            captures: Vec::new(),
        });
        res
    }

    /// Clamps 1D `S32` tensor `idx` to `[0, max_val]`.
    fn emit_clamp_1d_s32(&mut self, idx: Value, max_val: u64, out: &mut Vec<Node>) -> Value {
        let sh = self.values[idx].clone();
        let zero_s = self.emit_s32_const(0, out);
        let max_s = self.emit_s32_const(max_val as i64, out);
        let lo = self.fresh_value(sh.clone());
        let hi = self.fresh_value(sh.clone());
        out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![zero_s], results: vec![lo], captures: Vec::new() });
        out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![max_s], results: vec![hi], captures: Vec::new() });
        let clamped = self.fresh_value(sh);
        out.push(Node { op: Op::Clamp, operands: vec![lo, idx, hi], results: vec![clamped], captures: Vec::new() });
        clamped
    }

    /// Clamps scalar start index `start` (any signed/unsigned integer type) losslessly in `S64`
    /// (or `U64` for `U64` starts) to `[0, max(limit_s32 - slice_len, 0)]`, avoiding `ui32::MAX`
    /// wraparound and narrow-integer truncation.
    fn clamp_scalar_start_wide(&mut self, start: Value, limit_s32: Value, slice_len: Value, out: &mut Vec<Node>) -> Value {
        let orig_el = self.values[start].element;
        let zero = self.emit_s32_const(0, out);
        let diff = self.emit_s32_binary(Binary::Subtract, limit_s32, slice_len, out);
        let hi_s32 = self.emit_s32_binary(Binary::Maximum, diff, zero, out);
        if orig_el == Element::U64 {
            let hi_u64 = self.fresh_value(Shape::scalar(Element::U64));
            out.push(Node { op: Op::Convert, operands: vec![hi_s32], results: vec![hi_u64], captures: Vec::new() });
            let c = self.fresh_value(Shape::scalar(Element::U64));
            out.push(Node { op: Op::Binary(Binary::Minimum), operands: vec![start, hi_u64], results: vec![c], captures: Vec::new() });
            return c;
        }
        let start_s64 = if orig_el == Element::S64 {
            start
        } else {
            let c = self.fresh_value(Shape::scalar(Element::S64));
            out.push(Node { op: Op::Convert, operands: vec![start], results: vec![c], captures: Vec::new() });
            c
        };
        let hi_s64 = self.fresh_value(Shape::scalar(Element::S64));
        out.push(Node { op: Op::Convert, operands: vec![hi_s32], results: vec![hi_s64], captures: Vec::new() });
        let zero_s64 = self.fresh_value(Shape::scalar(Element::S64));
        out.push(Node {
            op: Op::Constant(Literal { bytes: 0i64.to_le_bytes().to_vec(), splat: true }),
            operands: Vec::new(),
            results: vec![zero_s64],
            captures: Vec::new(),
        });
        let c = self.fresh_value(Shape::scalar(Element::S64));
        out.push(Node { op: Op::Clamp, operands: vec![zero_s64, start_s64, hi_s64], results: vec![c], captures: Vec::new() });
        c
    }

    /// Clamps scalar start index `start` (any integer type) to `[0, max(limit - slice_len, 0)]`,
    /// preserving `start`'s original element type.
    fn clamp_scalar_start(&mut self, start: Value, limit_s32: Value, slice_len: Value, out: &mut Vec<Node>) -> Value {
        let orig_el = self.values[start].element;
        let clamped = self.clamp_scalar_start_wide(start, limit_s32, slice_len, out);
        if self.values[clamped].element == orig_el {
            clamped
        } else {
            let back = self.fresh_value(Shape::scalar(orig_el));
            out.push(Node { op: Op::Convert, operands: vec![clamped], results: vec![back], captures: Vec::new() });
            back
        }
    }

    /// Clamps scalar start index `start` (any integer type) to `[0, max(limit - slice_len, 0)]`
    /// and returns `S32` (lossless since `0 <= result <= limit <= i32::MAX`).
    fn clamp_scalar_start_to_s32(&mut self, start: Value, limit_s32: Value, slice_len: Value, out: &mut Vec<Node>) -> Value {
        let clamped = self.clamp_scalar_start_wide(start, limit_s32, slice_len, out);
        self.ensure_s32(clamped, out)
    }

    /// Applies `replacement` only along coordinate `slot` of `idx_dim` when `idx_dim` is `Some`,
    /// otherwise replaces `cur_starts` directly (shared by dynamic `Gather` and `Scatter`).
    fn select_index_slot(
        &mut self,
        cur_starts: Value,
        replacement: Value,
        idx_dim: Option<usize>,
        slot: usize,
        out: &mut Vec<Node>,
    ) -> Value {
        let Some(vdim) = idx_dim else {
            return replacement;
        };
        let sh = self.values[cur_starts].clone();
        let iota = self.fresh_value(Shape { element: Element::S32, dims: sh.dims.clone() });
        out.push(Node { op: Op::Iota { dim: vdim }, operands: Vec::new(), results: vec![iota], captures: Vec::new() });
        let slot_s = self.emit_s32_const(slot as i64, out);
        let slot_b = self.fresh_value(Shape { element: Element::S32, dims: sh.dims.clone() });
        out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![slot_s], results: vec![slot_b], captures: Vec::new() });
        let is_slot = self.fresh_value(Shape { element: Element::Pred, dims: sh.dims.clone() });
        out.push(Node { op: Op::Compare(Compare::Eq), operands: vec![iota, slot_b], results: vec![is_slot], captures: Vec::new() });
        let sel = self.fresh_value(sh);
        out.push(Node { op: Op::Select, operands: vec![is_slot, replacement, cur_starts], results: vec![sel], captures: Vec::new() });
        sel
    }

    /// Emits `Select(AND_d(Iota(d) < Broadcast(size_d)), input, Broadcast(fill_bytes))` to mask
    /// padding elements along `dyn_axes` before a reduction or contracting dot product.
    fn mask_dynamic_axes(
        &mut self,
        input: Value,
        dyn_axes: &[(usize, Value)],
        fill_bytes: Vec<u8>,
        out: &mut Vec<Node>,
    ) -> Value {
        let sh = self.values[input].clone();
        let mask = self.emit_valid_mask(&sh.dims, dyn_axes, out);
        let fill_s = self.fresh_value(Shape::scalar(sh.element));
        out.push(Node {
            op: Op::Constant(Literal { bytes: fill_bytes, splat: true }),
            operands: Vec::new(),
            results: vec![fill_s],
            captures: Vec::new(),
        });
        let fill_t = self.fresh_value(sh.clone());
        out.push(Node {
            op: Op::Broadcast { dims: Vec::new() },
            operands: vec![fill_s],
            results: vec![fill_t],
            captures: Vec::new(),
        });
        let masked = self.fresh_value(sh);
        out.push(Node {
            op: Op::Select,
            operands: vec![mask, input, fill_t],
            results: vec![masked],
            captures: Vec::new(),
        });
        masked
    }

    fn neutral_mask_bytes(element: Element, by: Binary) -> Option<Vec<u8>> {
        if by == Binary::And {
            return match element {
                Element::Pred => Some(vec![1]),
                _ if element.is_integer() => Some(vec![0xff; element.bytes()]),
                _ => None,
            };
        }
        nothing(element, by)
    }

    fn value_dyn_dims(&self, value: Value) -> Vec<(usize, Value)> {
        let rank = self.values[value].dims.len();
        (0..rank)
            .filter_map(|d| self.dim_sizes.get(&(value, d)).map(|&s| (d, s)))
            .collect()
    }

    /// Propagates bounded-dynamic dimension sizes, inserts automatic padding masks for reductions
    /// and contractions over dynamic axes, and refuses operations that are not sound over padded
    /// dynamic storage.
    fn apply_dynamic_semantics(&mut self, op: OpId, mut node: Node, sizes: Sizes) -> Result<Vec<Node>, Error> {
        let shape_vec = match sizes { Sizes::Vector(v) => Some(v), _ => None };
        if let Sizes::Set(dim, size_val) = sizes {
            let src = node.operands[0];
            let dst = node.results[0];
            let rank = self.values[dst].dims.len();
            for d in 0..rank {
                if d == dim {
                    let is_dyn_ty = self.val_dynamic.get(dst).and_then(|f| f.get(d)).copied().unwrap_or(false);
                    let clears_to_bound = !is_dyn_ty
                        && self
                            .const_ints_of(size_val)
                            .is_some_and(|v| v.first().copied() == Some(self.values[dst].dims[d] as i64));
                    if !clears_to_bound {
                        self.dim_sizes.insert((dst, d), size_val);
                    }
                } else if let Some(&s) = self.dim_sizes.get(&(src, d)) {
                    self.dim_sizes.insert((dst, d), s);
                }
            }
            return Ok(vec![node]);
        }
        let has_dyn_op = node.operands.iter().any(|&v| !self.value_dyn_dims(v).is_empty());
        let has_dyn_res = node
            .results
            .iter()
            .any(|&v| self.val_dynamic.get(v).is_some_and(|f| f.iter().any(|&b| b)));
        if !has_dyn_op && !has_dyn_res {
            return Ok(vec![node]);
        }
        match &node.op {
            Op::Barrier => {
                // `optimization_barrier` forwards each operand's dynamic dims 1-to-1 onto its paired result.
                for (&inp, &res) in node.operands.iter().zip(&node.results) {
                    for (d, s) in self.value_dyn_dims(inp) {
                        self.dim_sizes.insert((res, d), s);
                    }
                }
                Ok(vec![node])
            }
            Op::Constant(_) => {
                let res = node.results[0];
                let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                if out_flags
                    .iter()
                    .enumerate()
                    .all(|(d, &is_dyn)| !is_dyn || self.dim_sizes.contains_key(&(res, d)))
                {
                    Ok(vec![node])
                } else {
                    Err(Error::unimplemented(format!(
                        "{} over bounded-dynamic dimensions",
                        self.module.ops[op].name
                    )))
                }
            }
            op if op.is_scalar_elementwise() || op.map_body().is_some()
                || matches!(op, Op::Place(_) | Op::Constrain(_) | Op::PropagationBarrier { .. }) =>
            {
                // Elementwise ops are padding-safe: propagate dynamic dims from matching-rank operands.
                for &res in &node.results {
                    let rank = self.values[res].dims.len();
                    for &inp in &node.operands {
                        if self.values[inp].dims.len() != rank {
                            continue;
                        }
                        for (d, s) in self.value_dyn_dims(inp) {
                            self.dim_sizes.entry((res, d)).or_insert(s);
                        }
                    }
                }
                Ok(vec![node])
            }
            Op::Iota { .. } => {
                let mut prefix = Vec::new();
                if let (&[res], Some(sv)) = (&node.results[..], shape_vec) {
                    let elems = self.shape_elements(sv, &mut prefix);
                    for (d, elem) in elems.into_iter().enumerate() {
                        if !self.val_dynamic.get(res).and_then(|f| f.get(d)).copied().unwrap_or(false) {
                            continue;
                        }
                        let sz = match elem {
                            ShapeElem::Dynamic(v) => self.ensure_s32(v, &mut prefix),
                            ShapeElem::Static(c) => self.emit_s32_const(c, &mut prefix),
                        };
                        self.dim_sizes.insert((res, d), sz);
                    }
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::Broadcast { dims } => {
                let dims = dims.clone();
                let (src, res) = (node.operands[0], node.results[0]);
                let mut prefix = Vec::new();
                let out_dims = self.values[res].dims.clone();
                let out_rank = out_dims.len();
                let out_is_dyn: Vec<bool> = (0..out_rank)
                    .map(|d| self.val_dynamic.get(res).and_then(|f| f.get(d)).copied().unwrap_or(false))
                    .collect();
                let mut out_sizes: Vec<Option<Value>> = vec![None; out_rank];
                if let Some(sv) = shape_vec {
                    let elems = self.shape_elements(sv, &mut prefix);
                    for (d, elem) in elems.into_iter().enumerate() {
                        if d >= out_rank {
                            break;
                        }
                        let sz = match elem {
                            ShapeElem::Dynamic(v) => Some(self.ensure_s32(v, &mut prefix)),
                            ShapeElem::Static(c) if out_is_dyn[d] => Some(self.emit_s32_const(c, &mut prefix)),
                            ShapeElem::Static(_) => None,
                        };
                        out_sizes[d] = sz;
                    }
                }
                let known_nonexpanding = self.integers(op, "known_nonexpanding_dimensions")?;
                let mut cur_src = src;
                let in_sh = self.values[src].clone();
                for (in_d, &out_d) in dims.iter().enumerate() {
                    let Some(&in_sz) = self.dim_sizes.get(&(src, in_d)) else { continue };
                    let same_size = if let Some(os) = out_sizes[out_d] {
                        os == in_sz
                            || (self.host_exprs.contains_key(&os)
                                && self.host_exprs.get(&os) == self.host_exprs.get(&in_sz))
                    } else if !out_is_dyn[out_d] {
                        // Destination axis is static `out_dims[out_d]`: only provably non-expanding
                        // if `in_sz` is known constant equal to `out_dims[out_d]`.
                        self.host_exprs.get(&in_sz).is_some_and(|&id| {
                            matches!(
                                self.dim_dag.get(id),
                                Some(DimOp::Const { value, .. }) if *value == out_dims[out_d] as i64
                            )
                        })
                    } else {
                        false
                    };
                    if in_sh.dims[in_d] > 1
                        && !known_nonexpanding.contains(&(in_d as i64))
                        && !same_size
                    {
                        // Guard runtime size-1 dynamic axis expansion: when `in_sz == 1`, replicate
                        // slice `0..1` across `in_d` so broadcast never reads garbage padding.
                        let in_s32 = self.ensure_s32(in_sz, &mut prefix);
                        let one_s = self.emit_s32_const(1, &mut prefix);
                        let is_one = self.fresh_value(Shape::scalar(Element::Pred));
                        prefix.push(Node {
                            op: Op::Compare(Compare::Eq),
                            operands: vec![in_s32, one_s],
                            results: vec![is_one],
                            captures: Vec::new(),
                        });
                        let mut slice_dims = in_sh.dims.clone();
                        slice_dims[in_d] = 1;
                        let first = self.fresh_value(Shape { element: in_sh.element, dims: slice_dims });
                        prefix.push(Node {
                            op: Op::Slice { start: vec![0; in_sh.dims.len()], stride: vec![1; in_sh.dims.len()] },
                            operands: vec![cur_src],
                            results: vec![first],
                            captures: Vec::new(),
                        });
                        let rep = self.fresh_value(in_sh.clone());
                        prefix.push(Node {
                            op: Op::Broadcast { dims: (0..in_sh.dims.len()).collect() },
                            operands: vec![first],
                            results: vec![rep],
                            captures: Vec::new(),
                        });
                        let sel = self.fresh_value(in_sh.clone());
                        prefix.push(Node {
                            op: Op::Select,
                            operands: vec![is_one, rep, cur_src],
                            results: vec![sel],
                            captures: Vec::new(),
                        });
                        cur_src = sel;
                    }
                    // Never propagate a dynamic input extent onto a static destination axis.
                    if out_is_dyn[out_d] && out_sizes[out_d].is_none() {
                        out_sizes[out_d] = Some(in_sz);
                    }
                }
                node.operands[0] = cur_src;
                for (d, sz) in out_sizes.into_iter().enumerate() {
                    if let Some(sz) = sz {
                        self.dim_sizes.insert((res, d), sz);
                    }
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::BitcastBytes => {
                // Packing or splitting whole bytes changes only the
                // fixed innermost lane axis. All outer sizes survive.
                let (src, dst) = (node.operands[0], node.results[0]);
                let rank = self.values[src].dims.len().min(self.values[dst].dims.len());
                for (axis, size) in self.value_dyn_dims(src) {
                    if axis >= rank { return invalid("bitcast requires complete element lanes"); }
                    self.dim_sizes.insert((dst, axis), size);
                }
                Ok(vec![node])
            }
            Op::Transpose { dims } => {
                let (src, res) = (node.operands[0], node.results[0]);
                for (out_d, &in_d) in dims.iter().enumerate() {
                    if let Some(&s) = self.dim_sizes.get(&(src, in_d)) {
                        self.dim_sizes.insert((res, out_d), s);
                    }
                }
                Ok(vec![node])
            }
            Op::Reshape => {
                let (src, res) = (node.operands[0], node.results[0]);
                let in_dyn = self.value_dyn_dims(src);
                let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                let out_dyn: Vec<usize> = out_flags
                    .iter()
                    .enumerate()
                    .filter_map(|(d, &b)| b.then_some(d))
                    .collect();
                let in_dims = self.values[src].dims.clone();
                let out_dims = self.values[res].dims.clone();
                let elem_ty = self.values[src].element;
                let mut prefix = Vec::new();
                let sv_elems = shape_vec.map(|sv| self.shape_elements(sv, &mut prefix));
                let resolve_sv = |b: &mut Self, d: usize, prefix: &mut Vec<Node>| -> Option<Value> {
                    sv_elems.as_ref()?.get(d).copied().map(|e| match e {
                        ShapeElem::Dynamic(v) => b.ensure_s32(v, prefix),
                        ShapeElem::Static(c) => b.emit_s32_const(c, prefix),
                    })
                };
                // Case A (zero-copy): 1-to-1 matching dynamic axes at identical padded strides AND
                // provably identical runtime extents on every dynamic axis (so no padding gap moves).
                let out_dyn_resolved: Vec<Option<Value>> =
                    out_dyn.iter().map(|&od| resolve_sv(self, od, &mut prefix)).collect();
                let same_logical_layout = !in_dyn.is_empty()
                    && in_dyn.len() == out_dyn.len()
                    && in_dyn.iter().zip(out_dyn.iter().zip(&out_dyn_resolved)).all(
                        |(&(id, in_sz), (&od, &out_sv))| {
                            let lead_in: u64 = in_dims[..id].iter().product();
                            let lead_out: u64 = out_dims[..od].iter().product();
                            let tail_in: u64 = in_dims[id + 1..].iter().product();
                            let tail_out: u64 = out_dims[od + 1..].iter().product();
                            let extents_match = match out_sv {
                                None => true,
                                Some(os) => {
                                    os == in_sz
                                        || (self.host_exprs.contains_key(&os)
                                            && self.host_exprs.get(&os) == self.host_exprs.get(&in_sz))
                                }
                            };
                            in_dims[id] == out_dims[od]
                                && lead_in == lead_out
                                && tail_in == tail_out
                                && extents_match
                        },
                    );
                if same_logical_layout {
                    for (&(_, sz), (&od, &out_sv)) in in_dyn.iter().zip(out_dyn.iter().zip(&out_dyn_resolved)) {
                        self.dim_sizes.insert((res, od), out_sv.unwrap_or(sz));
                    }
                    prefix.push(node);
                    return Ok(prefix);
                }
                // Case B (zero-copy): single outermost dynamic axis `0 -> 0` (active elements form an
                // identical contiguous row-major prefix `[0 .. actual_in * tail_in)` == `[0 .. actual_out * tail_out)`).
                if let &[(0, in_sz)] = in_dyn.as_slice()
                    && out_dyn.as_slice() == [0]
                {
                    let tail_in: u64 = in_dims[1..].iter().product();
                    let tail_out: u64 = out_dims[1..].iter().product();
                    let out_sz = if let Some(sv_sz) = out_dyn_resolved[0] {
                        sv_sz
                    } else if tail_in == tail_out {
                        in_sz
                    } else {
                        let in_s32 = self.ensure_s32(in_sz, &mut prefix);
                        let mul_c = self.emit_s32_const(tail_in as i64, &mut prefix);
                        let div_c = self.emit_s32_const(tail_out as i64, &mut prefix);
                        let prod = self.emit_s32_binary(Binary::Multiply, in_s32, mul_c, &mut prefix);
                        self.emit_s32_binary(Binary::Divide, prod, div_c, &mut prefix)
                    };
                    self.dim_sizes.insert((res, 0), out_sz);
                    prefix.push(node);
                    return Ok(prefix);
                }
                // Case C (general logical-stride reindexing via 1D Gather): maps every output logical
                // coordinate through logical strides into `src`'s padded storage so inter-row padding
                // is never read as data (e.g. `[2, 4] -> [4, 2]` inside padded `[8, 8]`).
                let mut in_logical = Vec::with_capacity(in_dims.len());
                for (d, &bound) in in_dims.iter().enumerate() {
                    let sz = if let Some(&s) = self.dim_sizes.get(&(src, d)) {
                        self.ensure_s32(s, &mut prefix)
                    } else {
                        self.emit_s32_const(bound as i64, &mut prefix)
                    };
                    in_logical.push(sz);
                }
                // Equal contiguous products delimit independent groups.
                // A group can infer one missing extent from its input
                // volume. Other groups may contain independent variables.
                let groups = reshape_groups(&in_dims, &out_dims);
                let mut out_logical = Vec::with_capacity(out_dims.len());
                for (d, &bound) in out_dims.iter().enumerate() {
                    let is_dyn = out_flags.get(d).copied().unwrap_or(false);
                    let sz = if let Some(sv_sz) = resolve_sv(self, d, &mut prefix) {
                        sv_sz
                    } else if !is_dyn {
                        self.emit_s32_const(bound as i64, &mut prefix)
                    } else {
                        let (input, output) = if out_dyn.len() == 1 {
                            (0..in_dims.len(), 0..out_dims.len())
                        } else {
                            groups.iter().find(|(_, out)| out.contains(&d)).cloned()
                                .ok_or_else(|| Error::invalid("dynamic reshape needs an explicit result shape"))?
                        };
                        if out_dyn.iter().any(|&other| other != d && output.contains(&other)) {
                            return invalid("multiple unknown extents in one reshape group require an explicit result shape");
                        }
                        let mut volume = self.emit_s64_const(1, &mut prefix);
                        for &value in &in_logical[input] {
                            let wide = self.ensure_s64(value, &mut prefix);
                            volume = self.emit_s64_binary(Binary::Multiply, volume, wide, &mut prefix);
                        }
                        let static_dims = output.filter(|&i| i != d).map(|i| out_dims[i]).product::<u64>();
                        if static_dims == 0 {
                            return invalid("zero-volume reshape needs an explicit dynamic extent");
                        }
                        let divisor = self.emit_s64_const(static_dims as i64, &mut prefix);
                        let inferred = self.emit_s64_binary(Binary::Divide, volume, divisor, &mut prefix);
                        self.ensure_s32(inferred, &mut prefix)
                    };
                    if is_dyn {
                        self.dim_sizes.insert((res, d), sz);
                    }
                    out_logical.push(sz);
                }
                let in_total: u64 = in_dims.iter().product();
                let out_total: u64 = out_dims.iter().product();
                if in_total == 0 || out_total == 0 {
                    prefix.push(node);
                    return Ok(prefix);
                }
                let idx_shape = Shape { element: Element::S32, dims: out_dims.clone() };
                let bcast_s32 = |b: &mut Self, scalar: Value, prefix: &mut Vec<Node>| -> Value {
                    if out_dims.is_empty() {
                        return scalar;
                    }
                    let v = b.fresh_value(idx_shape.clone());
                    prefix.push(Node {
                        op: Op::Broadcast { dims: Vec::new() },
                        operands: vec![scalar],
                        results: vec![v],
                        captures: Vec::new(),
                    });
                    v
                };
                // 1. Output logical flat index `((o_0 * O_1 + o_1) * O_2 + o_2) ...`.
                let mut flat = if out_dims.is_empty() {
                    self.emit_s32_const(0, &mut prefix)
                } else {
                    let i0 = self.fresh_value(idx_shape.clone());
                    prefix.push(Node {
                        op: Op::Iota { dim: 0 },
                        operands: Vec::new(),
                        results: vec![i0],
                        captures: Vec::new(),
                    });
                    let mut acc = i0;
                    for (d, &o_sz) in out_logical.iter().enumerate().skip(1) {
                        let o_b = bcast_s32(self, o_sz, &mut prefix);
                        let mul = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Multiply),
                            operands: vec![acc, o_b],
                            results: vec![mul],
                            captures: Vec::new(),
                        });
                        let id_v = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Iota { dim: d },
                            operands: Vec::new(),
                            results: vec![id_v],
                            captures: Vec::new(),
                        });
                        let sum = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Add),
                            operands: vec![mul, id_v],
                            results: vec![sum],
                            captures: Vec::new(),
                        });
                        acc = sum;
                    }
                    acc
                };
                // 2. Decompose `flat` into input logical coords and accumulate padded input offset.
                let mut in_strides = vec![1u64; in_dims.len()];
                for d in (0..in_dims.len().saturating_sub(1)).rev() {
                    in_strides[d] = in_strides[d + 1] * in_dims[d + 1];
                }
                let one_s = self.emit_s32_const(1, &mut prefix);
                let one_t = bcast_s32(self, one_s, &mut prefix);
                let mut padded_off: Option<Value> = None;
                for d in (0..in_dims.len()).rev() {
                    let coord = if d == 0 {
                        flat
                    } else {
                        let i_b = bcast_s32(self, in_logical[d], &mut prefix);
                        let safe_d = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Maximum),
                            operands: vec![i_b, one_t],
                            results: vec![safe_d],
                            captures: Vec::new(),
                        });
                        let q = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Divide),
                            operands: vec![flat, safe_d],
                            results: vec![q],
                            captures: Vec::new(),
                        });
                        let qm = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Multiply),
                            operands: vec![q, safe_d],
                            results: vec![qm],
                            captures: Vec::new(),
                        });
                        let r = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Subtract),
                            operands: vec![flat, qm],
                            results: vec![r],
                            captures: Vec::new(),
                        });
                        flat = q;
                        r
                    };
                    let term = if in_strides[d] == 1 {
                        coord
                    } else {
                        let sc = self.emit_s32_const(in_strides[d] as i64, &mut prefix);
                        let sb = bcast_s32(self, sc, &mut prefix);
                        let t = self.fresh_value(idx_shape.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Multiply),
                            operands: vec![coord, sb],
                            results: vec![t],
                            captures: Vec::new(),
                        });
                        t
                    };
                    padded_off = Some(match padded_off {
                        None => term,
                        Some(prev) => {
                            let s = self.fresh_value(idx_shape.clone());
                            prefix.push(Node {
                                op: Op::Binary(Binary::Add),
                                operands: vec![prev, term],
                                results: vec![s],
                                captures: Vec::new(),
                            });
                            s
                        }
                    });
                }
                let raw_off = padded_off.unwrap_or_else(|| {
                    let z = self.emit_s32_const(0, &mut prefix);
                    bcast_s32(self, z, &mut prefix)
                });
                let zero_s = self.emit_s32_const(0, &mut prefix);
                let zero_t = bcast_s32(self, zero_s, &mut prefix);
                let max_s = self.emit_s32_const((in_total - 1) as i64, &mut prefix);
                let max_t = bcast_s32(self, max_s, &mut prefix);
                let clamped_lo = self.fresh_value(idx_shape.clone());
                prefix.push(Node {
                    op: Op::Binary(Binary::Maximum),
                    operands: vec![raw_off, zero_t],
                    results: vec![clamped_lo],
                    captures: Vec::new(),
                });
                let clamped = self.fresh_value(idx_shape);
                prefix.push(Node {
                    op: Op::Binary(Binary::Minimum),
                    operands: vec![clamped_lo, max_t],
                    results: vec![clamped],
                    captures: Vec::new(),
                });
                // 3. Flatten `src` to 1D `[in_total]` and gather into `res`.
                let flat_src = if in_dims.len() == 1 {
                    src
                } else {
                    let v = self.fresh_value(Shape { element: elem_ty, dims: vec![in_total] });
                    prefix.push(Node {
                        op: Op::Reshape,
                        operands: vec![src],
                        results: vec![v],
                        captures: Vec::new(),
                    });
                    v
                };
                prefix.push(Node {
                    op: Op::Gather(Gather {
                        from: vec![Along { start: Some(0), at: None, size: 1 }],
                        starts: (0..out_dims.len()).map(Some).collect(),
                    }),
                    operands: vec![flat_src, clamped],
                    results: vec![res],
                    captures: Vec::new(),
                });
                Ok(prefix)
            }
            Op::Slice { start, stride } => {
                let (start, stride) = (start.clone(), stride.clone());
                let (src, res) = (node.operands[0], node.results[0]);
                let src_dims = self.values[src].dims.clone();
                let res_dims = self.values[res].dims.clone();
                let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                let mut prefix = Vec::new();
                for (d, sz) in self.value_dyn_dims(src) {
                    let out_b = res_dims[d];
                    if start[d] == 0 && stride[d] == 1 && out_b == src_dims[d] {
                        self.dim_sizes.insert((res, d), sz);
                        continue;
                    }
                    let out_is_dyn = out_flags.get(d).copied().unwrap_or(false);
                    if !out_is_dyn {
                        continue;
                    }
                    let sz_s32 = self.ensure_s32(sz, &mut prefix);
                    let out_sz = if out_b == 0 {
                        self.emit_s32_const(0, &mut prefix)
                    } else {
                        let limit_d = start[d] + (out_b - 1) * stride[d] + 1;
                        let lim_c = self.emit_s32_const(limit_d as i64, &mut prefix);
                        let st_c = self.emit_s32_const(start[d] as i64, &mut prefix);
                        let zero_c = self.emit_s32_const(0, &mut prefix);
                        let cap = self.emit_s32_binary(Binary::Minimum, sz_s32, lim_c, &mut prefix);
                        let sub = self.emit_s32_binary(Binary::Subtract, cap, st_c, &mut prefix);
                        let avail = self.emit_s32_binary(Binary::Maximum, sub, zero_c, &mut prefix);
                        let cnt = if stride[d] == 1 {
                            avail
                        } else {
                            let bump = self.emit_s32_const((stride[d] - 1) as i64, &mut prefix);
                            let str_c = self.emit_s32_const(stride[d] as i64, &mut prefix);
                            let num = self.emit_s32_binary(Binary::Add, avail, bump, &mut prefix);
                            self.emit_s32_binary(Binary::Divide, num, str_c, &mut prefix)
                        };
                        let bound_c = self.emit_s32_const(out_b as i64, &mut prefix);
                        self.emit_s32_binary(Binary::Minimum, cnt, bound_c, &mut prefix)
                    };
                    self.dim_sizes.insert((res, d), out_sz);
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::Pad { low, interior } => {
                let (low, interior) = (low.clone(), interior.clone());
                let (src, pad_val, res) = (node.operands[0], node.operands[1], node.results[0]);
                let src_sh = self.values[src].clone();
                let res_dims = self.values[res].dims.clone();
                let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                let dyn_axes = self.value_dyn_dims(src);
                let mut prefix = Vec::new();
                if !dyn_axes.is_empty() && src_sh.count() > 0 {
                    // Replace padding elements `>= L_d` in `src` with dynamic `pad_val` so
                    // edge_padding_high / interior padding never exposes stale poison.
                    let mask = self.emit_valid_mask(&src_sh.dims, &dyn_axes, &mut prefix);
                    let pad_b = self.fresh_value(src_sh.clone());
                    prefix.push(Node {
                        op: Op::Broadcast { dims: Vec::new() },
                        operands: vec![pad_val],
                        results: vec![pad_b],
                        captures: Vec::new(),
                    });
                    let masked = self.fresh_value(src_sh.clone());
                    prefix.push(Node {
                        op: Op::Select,
                        operands: vec![mask, src, pad_b],
                        results: vec![masked],
                        captures: Vec::new(),
                    });
                    node.operands[0] = masked;
                }
                for (d, sz) in dyn_axes {
                    if !out_flags.get(d).copied().unwrap_or(false) {
                        continue;
                    }
                    let in_b = src_sh.dims[d] as i64;
                    let out_b = res_dims[d] as i64;
                    let high_d = out_b - low[d] - in_b - (in_b - 1).max(0) * (interior[d] as i64);
                    if low[d] == 0 && high_d == 0 && interior[d] == 0 && out_b == in_b {
                        self.dim_sizes.insert((res, d), sz);
                        continue;
                    }
                    let sz_s32 = self.ensure_s32(sz, &mut prefix);
                    let zero_c = self.emit_s32_const(0, &mut prefix);
                    let inner = if interior[d] == 0 {
                        sz_s32
                    } else {
                        let one_c = self.emit_s32_const(1, &mut prefix);
                        let sub1 = self.emit_s32_binary(Binary::Subtract, sz_s32, one_c, &mut prefix);
                        let gaps = self.emit_s32_binary(Binary::Maximum, sub1, zero_c, &mut prefix);
                        let int_c = self.emit_s32_const(interior[d] as i64, &mut prefix);
                        let extra = self.emit_s32_binary(Binary::Multiply, gaps, int_c, &mut prefix);
                        self.emit_s32_binary(Binary::Add, sz_s32, extra, &mut prefix)
                    };
                    let delta = self.emit_s32_const(low[d] + high_d, &mut prefix);
                    let raw = self.emit_s32_binary(Binary::Add, inner, delta, &mut prefix);
                    let lo = self.emit_s32_binary(Binary::Maximum, raw, zero_c, &mut prefix);
                    let bound_c = self.emit_s32_const(out_b, &mut prefix);
                    let out_sz = self.emit_s32_binary(Binary::Minimum, lo, bound_c, &mut prefix);
                    self.dim_sizes.insert((res, d), out_sz);
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::Concatenate { dim } => {
                let dim = *dim;
                let res = node.results[0];
                let res_sh = self.values[res].clone();
                let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                let dyn_along_dim = node.operands.iter().any(|&inp| self.dim_sizes.contains_key(&(inp, dim)));
                for &inp in &node.operands {
                    for (d, sz) in self.value_dyn_dims(inp) {
                        if d != dim && out_flags.get(d).copied().unwrap_or(false) {
                            self.dim_sizes.entry((res, d)).or_insert(sz);
                        }
                    }
                }
                if !dyn_along_dim {
                    return Ok(vec![node]);
                }
                let mut prefix = Vec::new();
                let mut prefix_starts = Vec::with_capacity(node.operands.len() + 1);
                let mut running = self.emit_s32_const(0, &mut prefix);
                prefix_starts.push(running);
                for &inp in &node.operands {
                    let len_i = match self.dim_sizes.get(&(inp, dim)).copied() {
                        Some(sz) => self.ensure_s32(sz, &mut prefix),
                        None => self.emit_s32_const(self.values[inp].dims[dim] as i64, &mut prefix),
                    };
                    running = self.emit_s32_binary(Binary::Add, running, len_i, &mut prefix);
                    prefix_starts.push(running);
                }
                if out_flags.get(dim).copied().unwrap_or(false) {
                    let bound_c = self.emit_s32_const(res_sh.dims[dim] as i64, &mut prefix);
                    let out_sz = self.emit_s32_binary(Binary::Minimum, running, bound_c, &mut prefix);
                    self.dim_sizes.insert((res, dim), out_sz);
                }
                let out_len = res_sh.dims[dim];
                if res_sh.count() == 0 {
                    prefix.push(node);
                    return Ok(prefix);
                }
                let idx_sh = Shape { element: Element::S32, dims: vec![out_len] };
                let idx_1d = self.fresh_value(idx_sh.clone());
                prefix.push(Node { op: Op::Iota { dim: 0 }, operands: Vec::new(), results: vec![idx_1d], captures: Vec::new() });
                let mut pieces: Vec<(Value, Value)> = Vec::new();
                for (i, &inp) in node.operands.iter().enumerate() {
                    let b_i = self.values[inp].dims[dim];
                    if b_i == 0 {
                        continue;
                    }
                    let rel = if i == 0 {
                        idx_1d
                    } else {
                        let p_b = self.fresh_value(idx_sh.clone());
                        prefix.push(Node {
                            op: Op::Broadcast { dims: Vec::new() },
                            operands: vec![prefix_starts[i]],
                            results: vec![p_b],
                            captures: Vec::new(),
                        });
                        let sub = self.fresh_value(idx_sh.clone());
                        prefix.push(Node {
                            op: Op::Binary(Binary::Subtract),
                            operands: vec![idx_1d, p_b],
                            results: vec![sub],
                            captures: Vec::new(),
                        });
                        sub
                    };
                    let clamped = self.emit_clamp_1d_s32(rel, b_i - 1, &mut prefix);
                    pieces.push((inp, clamped));
                    let _ = prefix_starts[i + 1];
                }
                let nonempty_ends: Vec<Value> = node
                    .operands
                    .iter()
                    .enumerate()
                    .filter(|&(_, &inp)| self.values[inp].dims[dim] > 0)
                    .map(|(i, _)| prefix_starts[i + 1])
                    .collect();
                if pieces.len() == 1 {
                    let (inp, clamped) = pieces[0];
                    self.emit_gather_along_axis(inp, dim, clamped, Some(res), &mut prefix);
                    return Ok(prefix);
                }
                let mut gathered = Vec::with_capacity(pieces.len());
                for (inp, clamped) in pieces {
                    gathered.push(self.emit_gather_along_axis(inp, dim, clamped, None, &mut prefix));
                }
                let mut acc = *gathered.last().expect("non-empty pieces");
                for i in (0..gathered.len() - 1).rev() {
                    let end_b = self.fresh_value(idx_sh.clone());
                    prefix.push(Node {
                        op: Op::Broadcast { dims: Vec::new() },
                        operands: vec![nonempty_ends[i]],
                        results: vec![end_b],
                        captures: Vec::new(),
                    });
                    let lt_1d = self.fresh_value(Shape { element: Element::Pred, dims: vec![out_len] });
                    prefix.push(Node {
                        op: Op::Compare(Compare::Lt),
                        operands: vec![idx_1d, end_b],
                        results: vec![lt_1d],
                        captures: Vec::new(),
                    });
                    let pred_nd = if res_sh.dims.len() == 1 {
                        lt_1d
                    } else {
                        let p = self.fresh_value(Shape { element: Element::Pred, dims: res_sh.dims.clone() });
                        prefix.push(Node {
                            op: Op::Broadcast { dims: vec![dim] },
                            operands: vec![lt_1d],
                            results: vec![p],
                            captures: Vec::new(),
                        });
                        p
                    };
                    let out_v = if i == 0 { res } else { self.fresh_value(res_sh.clone()) };
                    prefix.push(Node {
                        op: Op::Select,
                        operands: vec![pred_nd, gathered[i], acc],
                        results: vec![out_v],
                        captures: Vec::new(),
                    });
                    acc = out_v;
                }
                Ok(prefix)
            }
            Op::Reverse { dims } => {
                let dims = dims.clone();
                let (src, res) = (node.operands[0], node.results[0]);
                let sh = self.values[src].clone();
                let mut dyn_rev = Vec::new();
                let mut static_rev = Vec::new();
                for &d in &dims {
                    if let Some(&sz) = self.dim_sizes.get(&(src, d)) {
                        dyn_rev.push((d, sz));
                    } else {
                        static_rev.push(d);
                    }
                }
                for (d, sz) in self.value_dyn_dims(src) {
                    self.dim_sizes.insert((res, d), sz);
                }
                if dyn_rev.is_empty() || sh.count() == 0 {
                    return Ok(vec![node]);
                }
                let mut prefix = Vec::new();
                let mut cur = src;
                if !static_rev.is_empty() {
                    let mid = self.fresh_value(sh.clone());
                    prefix.push(Node {
                        op: Op::Reverse { dims: static_rev },
                        operands: vec![cur],
                        results: vec![mid],
                        captures: Vec::new(),
                    });
                    cur = mid;
                }
                let one_s = self.emit_s32_const(1, &mut prefix);
                for (pos, (d, sz)) in dyn_rev.iter().enumerate() {
                    let b_d = sh.dims[*d];
                    let idx_sh = Shape { element: Element::S32, dims: vec![b_d] };
                    let idx_1d = self.fresh_value(idx_sh.clone());
                    prefix.push(Node { op: Op::Iota { dim: 0 }, operands: Vec::new(), results: vec![idx_1d], captures: Vec::new() });
                    let sz_s32 = self.ensure_s32(*sz, &mut prefix);
                    let last = self.emit_s32_binary(Binary::Subtract, sz_s32, one_s, &mut prefix);
                    let last_b = self.fresh_value(idx_sh.clone());
                    prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![last], results: vec![last_b], captures: Vec::new() });
                    let raw = self.fresh_value(idx_sh);
                    prefix.push(Node { op: Op::Binary(Binary::Subtract), operands: vec![last_b, idx_1d], results: vec![raw], captures: Vec::new() });
                    let clamped = self.emit_clamp_1d_s32(raw, b_d - 1, &mut prefix);
                    let target = (pos + 1 == dyn_rev.len()).then_some(res);
                    cur = self.emit_gather_along_axis(cur, *d, clamped, target, &mut prefix);
                }
                Ok(prefix)
            }
            Op::Sort { dim, body } => {
                let (dim, orig_body) = (*dim, *body);
                let mut shared_dyn: Vec<(usize, Value)> = Vec::new();
                for &inp in &node.operands {
                    for (d, sz) in self.value_dyn_dims(inp) {
                        if !shared_dyn.iter().any(|&(seen_d, _)| seen_d == d) {
                            shared_dyn.push((d, sz));
                        }
                    }
                }
                for &res in &node.results {
                    for &(d, sz) in &shared_dyn {
                        self.dim_sizes.insert((res, d), sz);
                    }
                }
                let dyn_sz = node.operands.iter().find_map(|&v| self.dim_sizes.get(&(v, dim)).copied());
                let sh = self.values[node.operands[0]].clone();
                let Some(sz) = dyn_sz.filter(|_| sh.count() > 0) else {
                    return Ok(vec![node]);
                };
                self.fill_body_now(orig_body)?;
                if self.bodies[orig_body].args.len() != 2 * node.operands.len()
                    || self.bodies[orig_body].results.len() != 1
                {
                    return invalid("sort comparator arity mismatch");
                }
                let mut prefix = Vec::new();
                let valid = self.emit_valid_mask(&sh.dims, &[(dim, sz)], &mut prefix);
                let is_pad = self.fresh_value(Shape { element: Element::Pred, dims: sh.dims.clone() });
                prefix.push(Node { op: Op::Unary(Unary::Not), operands: vec![valid], results: vec![is_pad], captures: Vec::new() });
                // Wrap comparator so active elements (`is_pad == false`) always sort strictly
                // before padding (`is_pad == true`), with strict weak ordering (`false`) on pairs of padding.
                let orig = std::mem::take(&mut self.bodies[orig_body]);
                let a_pad = self.fresh_value(Shape::scalar(Element::Pred));
                let b_pad = self.fresh_value(Shape::scalar(Element::Pred));
                let mut wrap_args = Vec::with_capacity(orig.args.len() + 2);
                wrap_args.push(a_pad);
                wrap_args.push(b_pad);
                wrap_args.extend(orig.args);
                let mut wrap_nodes = orig.nodes;
                let orig_cmp = orig.results[0];
                let diff = self.fresh_value(Shape::scalar(Element::Pred));
                wrap_nodes.push(Node { op: Op::Compare(Compare::Ne), operands: vec![a_pad, b_pad], results: vec![diff], captures: Vec::new() });
                let a_act = self.fresh_value(Shape::scalar(Element::Pred));
                wrap_nodes.push(Node { op: Op::Unary(Unary::Not), operands: vec![a_pad], results: vec![a_act], captures: Vec::new() });
                let c_false = self.fresh_value(Shape::scalar(Element::Pred));
                wrap_nodes.push(Node {
                    op: Op::Constant(Literal { bytes: vec![0], splat: true }),
                    operands: Vec::new(),
                    results: vec![c_false],
                    captures: Vec::new(),
                });
                let same_cmp = self.fresh_value(Shape::scalar(Element::Pred));
                wrap_nodes.push(Node { op: Op::Select, operands: vec![a_pad, c_false, orig_cmp], results: vec![same_cmp], captures: Vec::new() });
                let final_cmp = self.fresh_value(Shape::scalar(Element::Pred));
                wrap_nodes.push(Node { op: Op::Select, operands: vec![diff, a_act, same_cmp], results: vec![final_cmp], captures: Vec::new() });
                self.bodies[orig_body] = Body { args: wrap_args, nodes: wrap_nodes, results: vec![final_cmp] };
                let dummy_pad_out = self.fresh_value(Shape { element: Element::Pred, dims: sh.dims });
                node.operands.insert(0, is_pad);
                node.results.insert(0, dummy_pad_out);
                prefix.push(node);
                Ok(prefix)
            }
            Op::Reduce { dims, body } => {
                let (dims, orig_body) = (dims.clone(), *body);
                let n_res = node.results.len();
                let in_dims = self.values[node.operands[0]].dims.clone();
                let in_rank = in_dims.len();
                let mut dyn_reduced = Vec::new();
                let mut kept_dyn = Vec::new();
                let mut out_d = 0usize;
                for d in 0..in_rank {
                    if dims.contains(&d) {
                        if let Some(&sz) = self.dim_sizes.get(&(node.operands[0], d)) {
                            dyn_reduced.push((d, sz));
                        }
                    } else {
                        if let Some(&sz) = self.dim_sizes.get(&(node.operands[0], d)) {
                            kept_dyn.push((out_d, sz));
                        }
                        out_d += 1;
                    }
                }
                for &res in &node.results {
                    for &(od, sz) in &kept_dyn {
                        self.dim_sizes.insert((res, od), sz);
                    }
                }
                if dyn_reduced.is_empty() {
                    return Ok(vec![node]);
                }
                let mut prefix = Vec::new();
                let fast_neutral = self.combines(op, 0).and_then(|by| {
                    node.operands[..n_res]
                        .iter()
                        .map(|&inp| Self::neutral_mask_bytes(self.values[inp].element, by))
                        .collect::<Option<Vec<_>>>()
                });
                if let Some(neutrals) = fast_neutral {
                    for (slot, neutral) in node.operands.iter_mut().take(n_res).zip(neutrals) {
                        *slot = self.mask_dynamic_axes(*slot, &dyn_reduced, neutral, &mut prefix);
                    }
                    prefix.push(node);
                    return Ok(prefix);
                }
                // General Pred-guarded combiner with two-sided monoid identity `(any, false)`:
                // every parallel warp lane / SplitFold chunk starts at `(init_i, false)` so `init`
                // is never applied more than once, then a single post-reduce step applies `orig`
                // once to `(init, reduced)` when `valid_out == true` (else returns `init`).
                self.fill_transitive_calls(orig_body)?;
                if self.bodies[orig_body].args.len() != 2 * n_res
                    || self.bodies[orig_body].results.len() != n_res
                {
                    return invalid("reduce combiner arity mismatch");
                }
                let valid_in = self.emit_valid_mask(&in_dims, &dyn_reduced, &mut prefix);
                let init_valid = self.fresh_value(Shape::scalar(Element::Pred));
                prefix.push(Node {
                    op: Op::Constant(Literal { bytes: vec![0], splat: true }),
                    operands: Vec::new(),
                    results: vec![init_valid],
                    captures: Vec::new(),
                });
                let orig = std::mem::take(&mut self.bodies[orig_body]);
                let orig_accs = orig.args[..n_res].to_vec();
                let orig_elems = orig.args[n_res..2 * n_res].to_vec();
                let orig_post = orig.clone();
                let acc_valid = self.fresh_value(Shape::scalar(Element::Pred));
                let elem_valid = self.fresh_value(Shape::scalar(Element::Pred));
                let mut wrap_args = Vec::with_capacity(2 * n_res + 2);
                wrap_args.extend_from_slice(&orig_accs);
                wrap_args.push(acc_valid);
                wrap_args.extend_from_slice(&orig_elems);
                wrap_args.push(elem_valid);
                let mut wrap_nodes = orig.nodes;
                let mut wrap_results = Vec::with_capacity(n_res + 1);
                for i in 0..n_res {
                    let sh = self.values[orig.results[i]].clone();
                    let both_or_elem = self.fresh_value(sh.clone());
                    wrap_nodes.push(Node {
                        op: Op::Select,
                        operands: vec![acc_valid, orig.results[i], orig_elems[i]],
                        results: vec![both_or_elem],
                        captures: Vec::new(),
                    });
                    let chosen = self.fresh_value(sh);
                    wrap_nodes.push(Node {
                        op: Op::Select,
                        operands: vec![elem_valid, both_or_elem, orig_accs[i]],
                        results: vec![chosen],
                        captures: Vec::new(),
                    });
                    wrap_results.push(chosen);
                }
                let out_valid_body = self.fresh_value(Shape::scalar(Element::Pred));
                wrap_nodes.push(Node {
                    op: Op::Binary(Binary::Or),
                    operands: vec![acc_valid, elem_valid],
                    results: vec![out_valid_body],
                    captures: Vec::new(),
                });
                wrap_results.push(out_valid_body);
                self.bodies[orig_body] = Body { args: wrap_args, nodes: wrap_nodes, results: wrap_results };
                let final_results = node.results.clone();
                let init_vals: Vec<Value> = node.operands[n_res..2 * n_res].to_vec();
                let out_dims = self.values[final_results[0]].dims.clone();
                let mut red_results = Vec::with_capacity(n_res + 1);
                for &fr in &final_results {
                    red_results.push(self.fresh_value(self.values[fr].clone()));
                }
                let valid_out = self.fresh_value(Shape { element: Element::Pred, dims: out_dims.clone() });
                red_results.push(valid_out);
                node.operands.insert(n_res, valid_in);
                node.operands.push(init_valid);
                node.results = red_results.clone();
                prefix.push(node);
                // Apply `orig(init, reduced)` exactly once where `valid_out` is true; else `init`.
                let mut init_b = Vec::with_capacity(n_res);
                for i in 0..n_res {
                    let ib = if out_dims.is_empty() {
                        init_vals[i]
                    } else {
                        let b = self.fresh_value(self.values[final_results[i]].clone());
                        prefix.push(Node {
                            op: Op::Broadcast { dims: Vec::new() },
                            operands: vec![init_vals[i]],
                            results: vec![b],
                            captures: Vec::new(),
                        });
                        b
                    };
                    init_b.push(ib);
                }
                let mut post_args = Vec::with_capacity(2 * n_res);
                post_args.extend_from_slice(&init_b);
                post_args.extend_from_slice(&red_results[..n_res]);
                let mut scalar_bcasts = HashMap::new();
                let mut visiting = vec![orig_body];
                let val_dynamic = &mut self.val_dynamic;
                let Some(lifted_combined) = lift_scalar_body_values(
                    &mut self.values,
                    &self.bodies,
                    &self.functions,
                    &orig_post,
                    &post_args,
                    &out_dims,
                    &mut scalar_bcasts,
                    &mut visiting,
                    &mut prefix,
                    &mut |_, _| {
                        val_dynamic.push(vec![false; out_dims.len()]);
                    },
                )?
                else {
                    return invalid("reduce combiner cannot be lifted to output shape");
                };
                for i in 0..n_res {
                    prefix.push(Node {
                        op: Op::Select,
                        operands: vec![valid_out, lifted_combined[i], init_b[i]],
                        results: vec![final_results[i]],
                        captures: Vec::new(),
                    });
                }
                Ok(prefix)
            }
            Op::DynamicSlice => {
                let (src, res) = (node.operands[0], node.results[0]);
                let src_dims = self.values[src].dims.clone();
                let res_dims = self.values[res].dims.clone();
                let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                let mut prefix = Vec::new();
                for (d, sz) in self.value_dyn_dims(src) {
                    let sz_s32 = self.ensure_s32(sz, &mut prefix);
                    let slice_len = self.emit_s32_const(res_dims[d] as i64, &mut prefix);
                    node.operands[1 + d] = self.clamp_scalar_start(node.operands[1 + d], sz_s32, slice_len, &mut prefix);
                    if out_flags.get(d).copied().unwrap_or(false) {
                        let out_sz = if res_dims[d] == src_dims[d] {
                            sz
                        } else {
                            self.emit_s32_binary(Binary::Minimum, sz_s32, slice_len, &mut prefix)
                        };
                        self.dim_sizes.insert((res, d), out_sz);
                    }
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::DynamicUpdateSlice => {
                let (into, from, res) = (node.operands[0], node.operands[1], node.results[0]);
                let into_sh = self.values[into].clone();
                let from_sh = self.values[from].clone();
                let into_dyn = self.value_dyn_dims(into);
                let from_dyn = self.value_dyn_dims(from);
                for &(d, sz) in &into_dyn {
                    self.dim_sizes.insert((res, d), sz);
                }
                if into_dyn.is_empty() && from_dyn.is_empty() {
                    return Ok(vec![node]);
                }
                let mut prefix = Vec::new();
                if from_dyn.is_empty() {
                    for &(d, sz) in &into_dyn {
                        let into_s32 = self.ensure_s32(sz, &mut prefix);
                        let from_len = self.emit_s32_const(from_sh.dims[d] as i64, &mut prefix);
                        node.operands[2 + d] =
                            self.clamp_scalar_start(node.operands[2 + d], into_s32, from_len, &mut prefix);
                    }
                    prefix.push(node);
                    return Ok(prefix);
                }
                if into_sh.count() == 0 {
                    prefix.push(node);
                    return Ok(prefix);
                }
                if from_sh.count() == 0 {
                    prefix.push(Node { op: Op::Same, operands: vec![into], results: vec![res], captures: Vec::new() });
                    return Ok(prefix);
                }
                // Lower dynamic-`from` update via logical-start clamping + 1D axis gathers + `Select`
                // so `start` clamps against `into_len - from_len` (not padded `from_bound`) and
                // padding rows in `from` never overwrite valid elements of `into`.
                let rank = into_sh.dims.len();
                let zero_s = self.emit_s32_const(0, &mut prefix);
                let mut cur = from;
                let mut in_win: Option<Value> = None;
                for d in 0..rank {
                    let into_len = match self.dim_sizes.get(&(into, d)).copied() {
                        Some(sz) => self.ensure_s32(sz, &mut prefix),
                        None => self.emit_s32_const(into_sh.dims[d] as i64, &mut prefix),
                    };
                    let from_len = match self.dim_sizes.get(&(from, d)).copied() {
                        Some(sz) => self.ensure_s32(sz, &mut prefix),
                        None => self.emit_s32_const(from_sh.dims[d] as i64, &mut prefix),
                    };
                    let start_d = self.clamp_scalar_start_to_s32(node.operands[2 + d], into_len, from_len, &mut prefix);
                    let idx_sh = Shape { element: Element::S32, dims: vec![into_sh.dims[d]] };
                    let idx_1d = self.fresh_value(idx_sh.clone());
                    prefix.push(Node { op: Op::Iota { dim: 0 }, operands: Vec::new(), results: vec![idx_1d], captures: Vec::new() });
                    let st_b = self.fresh_value(idx_sh.clone());
                    prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![start_d], results: vec![st_b], captures: Vec::new() });
                    let rel_1d = self.fresh_value(idx_sh.clone());
                    prefix.push(Node { op: Op::Binary(Binary::Subtract), operands: vec![idx_1d, st_b], results: vec![rel_1d], captures: Vec::new() });
                    let zero_b = self.fresh_value(idx_sh.clone());
                    prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![zero_s], results: vec![zero_b], captures: Vec::new() });
                    let flen_b = self.fresh_value(idx_sh.clone());
                    prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![from_len], results: vec![flen_b], captures: Vec::new() });
                    let ge0 = self.fresh_value(Shape { element: Element::Pred, dims: vec![into_sh.dims[d]] });
                    prefix.push(Node { op: Op::Compare(Compare::Ge), operands: vec![rel_1d, zero_b], results: vec![ge0], captures: Vec::new() });
                    let lt_f = self.fresh_value(Shape { element: Element::Pred, dims: vec![into_sh.dims[d]] });
                    prefix.push(Node { op: Op::Compare(Compare::Lt), operands: vec![rel_1d, flen_b], results: vec![lt_f], captures: Vec::new() });
                    let ok_1d = self.fresh_value(Shape { element: Element::Pred, dims: vec![into_sh.dims[d]] });
                    prefix.push(Node { op: Op::Binary(Binary::And), operands: vec![ge0, lt_f], results: vec![ok_1d], captures: Vec::new() });
                    let ok_nd = if rank == 1 {
                        ok_1d
                    } else {
                        let p = self.fresh_value(Shape { element: Element::Pred, dims: into_sh.dims.clone() });
                        prefix.push(Node { op: Op::Broadcast { dims: vec![d] }, operands: vec![ok_1d], results: vec![p], captures: Vec::new() });
                        p
                    };
                    in_win = Some(match in_win {
                        None => ok_nd,
                        Some(prev) => {
                            let both = self.fresh_value(Shape { element: Element::Pred, dims: into_sh.dims.clone() });
                            prefix.push(Node { op: Op::Binary(Binary::And), operands: vec![prev, ok_nd], results: vec![both], captures: Vec::new() });
                            both
                        }
                    });
                    let clamped_rel = self.emit_clamp_1d_s32(rel_1d, from_sh.dims[d] - 1, &mut prefix);
                    cur = self.emit_gather_along_axis(cur, d, clamped_rel, None, &mut prefix);
                }
                let win_mask = in_win.expect("non-empty rank for dynamic update slice");
                prefix.push(Node {
                    op: Op::Select,
                    operands: vec![win_mask, cur, into],
                    results: vec![res],
                    captures: Vec::new(),
                });
                Ok(prefix)
            }
            Op::Gather(gather) => {
                let gather = gather.clone();
                let (src, starts_t, res) = (node.operands[0], node.operands[1], node.results[0]);
                let src_dims = self.values[src].dims.clone();
                let starts_sh = self.values[starts_t].clone();
                let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                let mut prefix = Vec::new();
                for (sd, s_sz) in self.value_dyn_dims(starts_t) {
                    if let Some(od) = gather.starts.get(sd).copied().flatten()
                        && out_flags.get(od).copied().unwrap_or(false)
                    {
                        self.dim_sizes.insert((res, od), s_sz);
                    }
                }
                let src_dyn = self.value_dyn_dims(src);
                let idx_dim = gather.starts.iter().position(Option::is_none);
                let any_dyn_start = starts_sh.count() > 0
                    && src_dyn.iter().any(|&(d, _)| gather.from[d].start.is_some());
                // Widen start indices losslessly (`U64` stays `U64`, all other signed/unsigned
                // types widen to `S64`) so clamping never truncates `hi` into `ui8` or wraps `ui32::MAX`.
                let wide_el = if starts_sh.element == Element::U64 { Element::U64 } else { Element::S64 };
                let wide_sh = Shape { element: wide_el, dims: starts_sh.dims.clone() };
                let mut cur_starts = if any_dyn_start && starts_sh.element != wide_el {
                    let w = self.fresh_value(wide_sh.clone());
                    prefix.push(Node { op: Op::Convert, operands: vec![starts_t], results: vec![w], captures: Vec::new() });
                    w
                } else {
                    starts_t
                };
                for (d, sz) in src_dyn {
                    let along = gather.from[d];
                    if let Some(od) = along.at
                        && along.start.is_none()
                        && out_flags.get(od).copied().unwrap_or(false)
                    {
                        // Paired batch axes share `along.at` with `gather.starts` and carry
                        // convention `along.size == 1`; preserve full batch extent `sz`.
                        let is_batch = gather.starts.contains(&Some(od));
                        if is_batch {
                            self.dim_sizes.entry((res, od)).or_insert(sz);
                        } else {
                            let out_sz = if along.size == src_dims[d] {
                                sz
                            } else {
                                let sz_s32 = self.ensure_s32(sz, &mut prefix);
                                let sl_c = self.emit_s32_const(along.size as i64, &mut prefix);
                                self.emit_s32_binary(Binary::Minimum, sz_s32, sl_c, &mut prefix)
                            };
                            self.dim_sizes.insert((res, od), out_sz);
                        }
                    }
                    if let Some(slot) = along.start
                        && starts_sh.count() > 0
                    {
                        let sz_s32 = self.ensure_s32(sz, &mut prefix);
                        let slice_c = self.emit_s32_const(along.size as i64, &mut prefix);
                        let zero_c = self.emit_s32_const(0, &mut prefix);
                        let diff = self.emit_s32_binary(Binary::Subtract, sz_s32, slice_c, &mut prefix);
                        let hi_s32 = self.emit_s32_binary(Binary::Maximum, diff, zero_c, &mut prefix);
                        let hi_w = self.fresh_value(Shape::scalar(wide_el));
                        prefix.push(Node { op: Op::Convert, operands: vec![hi_s32], results: vec![hi_w], captures: Vec::new() });
                        let hi_t = self.fresh_value(wide_sh.clone());
                        prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![hi_w], results: vec![hi_t], captures: Vec::new() });
                        let clamped = self.fresh_value(wide_sh.clone());
                        if wide_el == Element::U64 {
                            prefix.push(Node {
                                op: Op::Binary(Binary::Minimum),
                                operands: vec![cur_starts, hi_t],
                                results: vec![clamped],
                                captures: Vec::new(),
                            });
                        } else {
                            let zero_w = self.fresh_value(Shape::scalar(Element::S64));
                            prefix.push(Node {
                                op: Op::Constant(Literal { bytes: 0i64.to_le_bytes().to_vec(), splat: true }),
                                operands: Vec::new(),
                                results: vec![zero_w],
                                captures: Vec::new(),
                            });
                            let lo_t = self.fresh_value(wide_sh.clone());
                            prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![zero_w], results: vec![lo_t], captures: Vec::new() });
                            prefix.push(Node { op: Op::Clamp, operands: vec![lo_t, cur_starts, hi_t], results: vec![clamped], captures: Vec::new() });
                        }
                        cur_starts = self.select_index_slot(cur_starts, clamped, idx_dim, slot, &mut prefix);
                    }
                }
                node.operands[1] = cur_starts;
                prefix.push(node);
                Ok(prefix)
            }
            Op::Scatter(scatter) => {
                let scatter = scatter.clone();
                let (into, starts_t, updates, res) = (node.operands[0], node.operands[1], node.operands[2], node.results[0]);
                let into_sh = self.values[into].clone();
                let starts_sh = self.values[starts_t].clone();
                let upd_sh = self.values[updates].clone();
                let into_dyn = self.value_dyn_dims(into);
                for &(d, sz) in &into_dyn {
                    self.dim_sizes.insert((res, d), sz);
                }
                // Separate paired batching dims (shared between `scatter.starts` and `scatter.to.at`)
                // from true update window dims (`scatter.to.at` not in `scatter.starts`).
                let mut upd_win_dyn: Vec<(usize, Value)> = Vec::new();
                for along in &scatter.to {
                    if let Some(ud) = along.at
                        && !scatter.starts.contains(&Some(ud))
                        && let Some(&u_sz) = self.dim_sizes.get(&(updates, ud))
                        && !upd_win_dyn.iter().any(|&(d, _)| d == ud)
                    {
                        upd_win_dyn.push((ud, u_sz));
                    }
                }
                let mut starts_dyn = self.value_dyn_dims(starts_t);
                let mut unpaired_batch_dyn: Vec<(usize, Value)> = Vec::new();
                for (sd, &opt_ud) in scatter.starts.iter().enumerate() {
                    if let Some(ud) = opt_ud {
                        let paired_into_sz = scatter
                            .to
                            .iter()
                            .enumerate()
                            .find_map(|(d, a)| (a.at == Some(ud)).then(|| self.dim_sizes.get(&(into, d)).copied()).flatten());
                        let eff_sz = self
                            .dim_sizes
                            .get(&(updates, ud))
                            .copied()
                            .or_else(|| self.dim_sizes.get(&(starts_t, sd)).copied())
                            .or(paired_into_sz);
                        if let Some(sz) = eff_sz {
                            if !starts_dyn.iter().any(|&(d, _)| d == sd) {
                                starts_dyn.push((sd, sz));
                            }
                            if !scatter.to.iter().any(|a| a.at == Some(ud))
                                && !unpaired_batch_dyn.iter().any(|&(d, _)| d == ud)
                            {
                                unpaired_batch_dyn.push((ud, sz));
                            }
                        }
                    }
                }
                let mut prefix = Vec::new();
                let has_index_slot = scatter.to.iter().any(|a| a.start.is_some()) && starts_sh.count() > 0;
                let has_unindexed_dyn_into = into_dyn.iter().any(|&(d, _)| {
                    let a = scatter.to[d];
                    a.start.is_none() && !a.at.is_some_and(|ud| scatter.starts.contains(&Some(ud)))
                });
                // Unified point-scatter expansion for non-scalar destinations whenever dynamic update
                // windows, empty index vectors with unpaired dynamic batch dims, or unindexed dynamic
                // destination axes require per-update bounds + lane predication (supports both
                // overwrite and associative combiners while preserving untouched destination slices).
                let needs_point_scatter = !into_sh.dims.is_empty()
                    && into_sh.count() > 0
                    && upd_sh.count() > 0
                    && (!upd_win_dyn.is_empty()
                        || (!has_index_slot && !unpaired_batch_dyn.is_empty())
                        || has_unindexed_dyn_into);
                if needs_point_scatter {
                    let rank_into = into_sh.dims.len();
                    let rank_upd = upd_sh.dims.len();
                    let upd_s64_sh = Shape { element: Element::S64, dims: upd_sh.dims.clone() };
                    let upd_pred_sh = Shape { element: Element::Pred, dims: upd_sh.dims.clone() };
                    let mut upd_elem_dyn = self.value_dyn_dims(updates);
                    for &(sd, sz) in &starts_dyn {
                        if let Some(ud) = scatter.starts.get(sd).copied().flatten()
                            && !upd_elem_dyn.iter().any(|&(d, _)| d == ud)
                        {
                            upd_elem_dyn.push((ud, sz));
                        }
                    }
                    let mut elem_valid: Option<Value> = (!upd_elem_dyn.is_empty())
                        .then(|| self.emit_valid_mask(&upd_sh.dims, &upd_elem_dyn, &mut prefix));
                    let zero_s64_s = self.fresh_value(Shape::scalar(Element::S64));
                    prefix.push(Node {
                        op: Op::Constant(Literal { bytes: 0i64.to_le_bytes().to_vec(), splat: true }),
                        operands: Vec::new(),
                        results: vec![zero_s64_s],
                        captures: Vec::new(),
                    });
                    let zero_s64_t = self.fresh_value(upd_s64_sh.clone());
                    prefix.push(Node {
                        op: Op::Broadcast { dims: Vec::new() },
                        operands: vec![zero_s64_s],
                        results: vec![zero_s64_t],
                        captures: Vec::new(),
                    });
                    let oob_s64_s = self.fresh_value(Shape::scalar(Element::S64));
                    prefix.push(Node {
                        op: Op::Constant(Literal { bytes: (-1i64).to_le_bytes().to_vec(), splat: true }),
                        operands: Vec::new(),
                        results: vec![oob_s64_s],
                        captures: Vec::new(),
                    });
                    let oob_s64_t = self.fresh_value(upd_s64_sh.clone());
                    prefix.push(Node {
                        op: Op::Broadcast { dims: Vec::new() },
                        operands: vec![oob_s64_s],
                        results: vec![oob_s64_t],
                        captures: Vec::new(),
                    });
                    let starts_s64 = if has_index_slot {
                        if starts_sh.element == Element::S64 {
                            Some(starts_t)
                        } else {
                            let w = self.fresh_value(Shape { element: Element::S64, dims: starts_sh.dims.clone() });
                            prefix.push(Node {
                                op: Op::Convert,
                                operands: vec![starts_t],
                                results: vec![w],
                                captures: Vec::new(),
                            });
                            Some(w)
                        }
                    } else {
                        None
                    };
                    let idx_dim = scatter.starts.iter().position(Option::is_none);
                    let batch_upd_dims: Vec<usize> = scatter.starts.iter().flatten().copied().collect();
                    let mut raw_coords = Vec::with_capacity(rank_into);
                    for d in 0..rank_into {
                        let along = scatter.to[d];
                        let is_batch = along.at.is_some_and(|ud| scatter.starts.contains(&Some(ud)));
                        let base_d = if let Some(slot) = along.start {
                            let st_s64 = starts_s64.expect("indexed scatter has starts");
                            let squeezed = if let Some(vdim) = idx_dim {
                                let mut sl_start = vec![0u64; starts_sh.dims.len()];
                                sl_start[vdim] = slot as u64;
                                let mut sl_dims = starts_sh.dims.clone();
                                sl_dims[vdim] = 1;
                                let sl = self.fresh_value(Shape { element: Element::S64, dims: sl_dims });
                                prefix.push(Node {
                                    op: Op::Slice { start: sl_start, stride: vec![1; starts_sh.dims.len()] },
                                    operands: vec![st_s64],
                                    results: vec![sl],
                                    captures: Vec::new(),
                                });
                                let sq_dims: Vec<u64> = starts_sh
                                    .dims
                                    .iter()
                                    .enumerate()
                                    .filter(|&(i, _)| i != vdim)
                                    .map(|(_, &e)| e)
                                    .collect();
                                let sq = self.fresh_value(Shape { element: Element::S64, dims: sq_dims });
                                prefix.push(Node { op: Op::Reshape, operands: vec![sl], results: vec![sq], captures: Vec::new() });
                                sq
                            } else {
                                st_s64
                            };
                            if self.values[squeezed].dims == upd_sh.dims && batch_upd_dims.iter().copied().eq(0..rank_upd) {
                                squeezed
                            } else {
                                let b = self.fresh_value(upd_s64_sh.clone());
                                prefix.push(Node {
                                    op: Op::Broadcast { dims: batch_upd_dims.clone() },
                                    operands: vec![squeezed],
                                    results: vec![b],
                                    captures: Vec::new(),
                                });
                                b
                            }
                        } else {
                            zero_s64_t
                        };
                        let offset_d = if let Some(ud) = along.at {
                            let iota = self.fresh_value(Shape { element: Element::S32, dims: upd_sh.dims.clone() });
                            prefix.push(Node { op: Op::Iota { dim: ud }, operands: Vec::new(), results: vec![iota], captures: Vec::new() });
                            let off = self.fresh_value(upd_s64_sh.clone());
                            prefix.push(Node { op: Op::Convert, operands: vec![iota], results: vec![off], captures: Vec::new() });
                            off
                        } else {
                            zero_s64_t
                        };
                        let coord_d = if along.start.is_some() && along.at.is_some() {
                            let sum = self.fresh_value(upd_s64_sh.clone());
                            prefix.push(Node {
                                op: Op::Binary(Binary::Add),
                                operands: vec![base_d, offset_d],
                                results: vec![sum],
                                captures: Vec::new(),
                            });
                            sum
                        } else if along.start.is_some() {
                            base_d
                        } else {
                            offset_d
                        };
                        raw_coords.push(coord_d);
                        let into_len_s32 = match self.dim_sizes.get(&(into, d)).copied() {
                            Some(sz) => self.ensure_s32(sz, &mut prefix),
                            None => self.emit_s32_const(into_sh.dims[d] as i64, &mut prefix),
                        };
                        let into_len_s64 = self.fresh_value(Shape::scalar(Element::S64));
                        prefix.push(Node { op: Op::Convert, operands: vec![into_len_s32], results: vec![into_len_s64], captures: Vec::new() });
                        let axis_ok = if is_batch {
                            let into_b = self.fresh_value(upd_s64_sh.clone());
                            prefix.push(Node {
                                op: Op::Broadcast { dims: Vec::new() },
                                operands: vec![into_len_s64],
                                results: vec![into_b],
                                captures: Vec::new(),
                            });
                            let lt = self.fresh_value(upd_pred_sh.clone());
                            prefix.push(Node {
                                op: Op::Compare(Compare::Lt),
                                operands: vec![offset_d, into_b],
                                results: vec![lt],
                                captures: Vec::new(),
                            });
                            lt
                        } else {
                            // Whole-logical-window bounds check without S64 overflow:
                            // `0 <= base_d && base_d <= into_len_d - win_len_d`.
                            let win_len_s32 = match along.at.and_then(|ud| self.dim_sizes.get(&(updates, ud)).copied()) {
                                Some(sz) => self.ensure_s32(sz, &mut prefix),
                                None => self.emit_s32_const(along.size as i64, &mut prefix),
                            };
                            let win_len_s64 = self.fresh_value(Shape::scalar(Element::S64));
                            prefix.push(Node { op: Op::Convert, operands: vec![win_len_s32], results: vec![win_len_s64], captures: Vec::new() });
                            let lim_s64 = self.fresh_value(Shape::scalar(Element::S64));
                            prefix.push(Node {
                                op: Op::Binary(Binary::Subtract),
                                operands: vec![into_len_s64, win_len_s64],
                                results: vec![lim_s64],
                                captures: Vec::new(),
                            });
                            let lim_t = self.fresh_value(upd_s64_sh.clone());
                            prefix.push(Node {
                                op: Op::Broadcast { dims: Vec::new() },
                                operands: vec![lim_s64],
                                results: vec![lim_t],
                                captures: Vec::new(),
                            });
                            let le_lim = self.fresh_value(upd_pred_sh.clone());
                            prefix.push(Node {
                                op: Op::Compare(Compare::Le),
                                operands: vec![base_d, lim_t],
                                results: vec![le_lim],
                                captures: Vec::new(),
                            });
                            if along.start.is_some() {
                                let ge0 = self.fresh_value(upd_pred_sh.clone());
                                prefix.push(Node {
                                    op: Op::Compare(Compare::Ge),
                                    operands: vec![base_d, zero_s64_t],
                                    results: vec![ge0],
                                    captures: Vec::new(),
                                });
                                let both = self.fresh_value(upd_pred_sh.clone());
                                prefix.push(Node {
                                    op: Op::Binary(Binary::And),
                                    operands: vec![ge0, le_lim],
                                    results: vec![both],
                                    captures: Vec::new(),
                                });
                                both
                            } else {
                                le_lim
                            }
                        };
                        elem_valid = Some(match elem_valid {
                            None => axis_ok,
                            Some(prev) => {
                                let both = self.fresh_value(upd_pred_sh.clone());
                                prefix.push(Node {
                                    op: Op::Binary(Binary::And),
                                    operands: vec![prev, axis_ok],
                                    results: vec![both],
                                    captures: Vec::new(),
                                });
                                both
                            }
                        });
                    }
                    let valid_pred = elem_valid.expect("non-empty rank_into");
                    let mut coord_cols = Vec::with_capacity(rank_into);
                    let mut col_dims = upd_sh.dims.clone();
                    col_dims.push(1);
                    for coord in raw_coords {
                        let guarded = self.fresh_value(upd_s64_sh.clone());
                        prefix.push(Node {
                            op: Op::Select,
                            operands: vec![valid_pred, coord, oob_s64_t],
                            results: vec![guarded],
                            captures: Vec::new(),
                        });
                        let col = self.fresh_value(Shape { element: Element::S64, dims: col_dims.clone() });
                        prefix.push(Node { op: Op::Reshape, operands: vec![guarded], results: vec![col], captures: Vec::new() });
                        coord_cols.push(col);
                    }
                    let point_starts = if rank_into == 1 {
                        coord_cols[0]
                    } else {
                        let mut full_dims = upd_sh.dims.clone();
                        full_dims.push(rank_into as u64);
                        let cat = self.fresh_value(Shape { element: Element::S64, dims: full_dims });
                        prefix.push(Node {
                            op: Op::Concatenate { dim: rank_upd },
                            operands: coord_cols,
                            results: vec![cat],
                            captures: Vec::new(),
                        });
                        cat
                    };
                    let point_to: Vec<Along> = (0..rank_into)
                        .map(|d| Along { start: Some(d), at: None, size: 1 })
                        .collect();
                    let point_starts_map: Vec<Option<usize>> =
                        (0..rank_upd).map(Some).chain(std::iter::once(None)).collect();
                    prefix.push(Node {
                        op: Op::Scatter(Scatter {
                            unique: scatter.unique,
                            to: point_to,
                            starts: point_starts_map,
                            by: scatter.by,
                        }),
                        operands: vec![into, point_starts, updates],
                        results: vec![res],
                        captures: Vec::new(),
                    });
                    return Ok(prefix);
                }
                if !has_index_slot {
                    // Scalar destination (`into_sh.dims.is_empty()`) with empty index vectors `[B, 0]`:
                    // no destination axis exists to index; guard unpaired dynamic update lanes directly.
                    if !unpaired_batch_dyn.is_empty() && upd_sh.count() > 0 {
                        if let Some(neutral) = scatter.by.and_then(|by| Self::neutral_mask_bytes(upd_sh.element, by)) {
                            let cur_updates = self.mask_dynamic_axes(updates, &unpaired_batch_dyn, neutral, &mut prefix);
                            node.operands[2] = cur_updates;
                            prefix.push(node);
                            return Ok(prefix);
                        } else if scatter.by.is_none() {
                            let zero_s = self.emit_s32_const(0, &mut prefix);
                            let mut any_valid: Option<Value> = None;
                            for &(_, sz) in &unpaired_batch_dyn {
                                let sz_s32 = self.ensure_s32(sz, &mut prefix);
                                let gt = self.fresh_value(Shape::scalar(Element::Pred));
                                prefix.push(Node {
                                    op: Op::Compare(Compare::Gt),
                                    operands: vec![sz_s32, zero_s],
                                    results: vec![gt],
                                    captures: Vec::new(),
                                });
                                any_valid = Some(match any_valid {
                                    None => gt,
                                    Some(prev) => {
                                        let both = self.fresh_value(Shape::scalar(Element::Pred));
                                        prefix.push(Node {
                                            op: Op::Binary(Binary::And),
                                            operands: vec![prev, gt],
                                            results: vec![both],
                                            captures: Vec::new(),
                                        });
                                        both
                                    }
                                });
                            }
                            let sliced = self.fresh_value(Shape {
                                element: upd_sh.element,
                                dims: vec![1; upd_sh.dims.len()],
                            });
                            prefix.push(Node {
                                op: Op::Slice { start: vec![0; upd_sh.dims.len()], stride: vec![1; upd_sh.dims.len()] },
                                operands: vec![updates],
                                results: vec![sliced],
                                captures: Vec::new(),
                            });
                            let first_scalar = self.fresh_value(into_sh);
                            prefix.push(Node { op: Op::Reshape, operands: vec![sliced], results: vec![first_scalar], captures: Vec::new() });
                            let any_v = any_valid.expect("non-empty unpaired batch dims");
                            prefix.push(Node { op: Op::Select, operands: vec![any_v, first_scalar, into], results: vec![res], captures: Vec::new() });
                            return Ok(prefix);
                        } else {
                            // No identity exists for this reduction. Iterate
                            // only valid updates through the scalar combiner.
                            return self.lower_multi_op_scatter(op, &Expression {
                                operands: node.operands, results: node.results,
                            }, scatter);
                        }
                    }
                    prefix.push(node);
                    return Ok(prefix);
                }
                let any_into_dyn_start = into_dyn.iter().any(|&(d, _)| scatter.to[d].start.is_some());
                let mut cur_starts = starts_t;
                if !starts_dyn.is_empty() || any_into_dyn_start {
                    // Normalize start indices to `S64` so bounds never truncate (e.g. `300 -> 44u8`)
                    // and OOB sentinel `-1i64` can never alias real rows (e.g. `0xff == 255` in `[256]`).
                    let s64_sh = Shape { element: Element::S64, dims: starts_sh.dims.clone() };
                    if starts_sh.element != Element::S64 {
                        let w = self.fresh_value(s64_sh.clone());
                        prefix.push(Node { op: Op::Convert, operands: vec![cur_starts], results: vec![w], captures: Vec::new() });
                        cur_starts = w;
                    }
                    let oob_s64 = (-1i64).to_le_bytes().to_vec();
                    if !starts_dyn.is_empty() {
                        cur_starts = self.mask_dynamic_axes(cur_starts, &starts_dyn, oob_s64.clone(), &mut prefix);
                    }
                    let idx_dim = scatter.starts.iter().position(Option::is_none);
                    for &(d, into_sz) in &into_dyn {
                        let along = scatter.to[d];
                        if let Some(slot) = along.start {
                            let sz_s32 = self.ensure_s32(into_sz, &mut prefix);
                            let slice_c = self.emit_s32_const(along.size as i64, &mut prefix);
                            let sz_s64 = self.fresh_value(Shape::scalar(Element::S64));
                            let slice_s64 = self.fresh_value(Shape::scalar(Element::S64));
                            prefix.push(Node { op: Op::Convert, operands: vec![sz_s32], results: vec![sz_s64], captures: Vec::new() });
                            prefix.push(Node { op: Op::Convert, operands: vec![slice_c], results: vec![slice_s64], captures: Vec::new() });
                            let lim_s64 = self.fresh_value(Shape::scalar(Element::S64));
                            prefix.push(Node {
                                op: Op::Binary(Binary::Subtract),
                                operands: vec![sz_s64, slice_s64],
                                results: vec![lim_s64],
                                captures: Vec::new(),
                            });
                            let lim_t = self.fresh_value(s64_sh.clone());
                            prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![lim_s64], results: vec![lim_t], captures: Vec::new() });
                            let in_bounds = self.fresh_value(Shape { element: Element::Pred, dims: s64_sh.dims.clone() });
                            prefix.push(Node { op: Op::Compare(Compare::Le), operands: vec![cur_starts, lim_t], results: vec![in_bounds], captures: Vec::new() });
                            let oob_s = self.fresh_value(Shape::scalar(Element::S64));
                            prefix.push(Node {
                                op: Op::Constant(Literal { bytes: oob_s64.clone(), splat: true }),
                                operands: Vec::new(),
                                results: vec![oob_s],
                                captures: Vec::new(),
                            });
                            let oob_t = self.fresh_value(s64_sh.clone());
                            prefix.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![oob_s], results: vec![oob_t], captures: Vec::new() });
                            let masked = self.fresh_value(s64_sh.clone());
                            prefix.push(Node { op: Op::Select, operands: vec![in_bounds, cur_starts, oob_t], results: vec![masked], captures: Vec::new() });
                            cur_starts = self.select_index_slot(cur_starts, masked, idx_dim, slot, &mut prefix);
                        }
                    }
                }
                node.operands[1] = cur_starts;
                prefix.push(node);
                Ok(prefix)
            }
            Op::Dot(dot) => {
                let dot = dot.clone();
                let (lhs, rhs, res) = (node.operands[0], node.operands[1], node.results[0]);
                let (lhs_free, rhs_free) = dot.free(self.values[lhs].dims.len(), self.values[rhs].dims.len());
                let mut out_d = 0usize;
                for &(la, rb) in &dot.batch {
                    if let Some(&sz) = self.dim_sizes.get(&(lhs, la)).or_else(|| self.dim_sizes.get(&(rhs, rb))) {
                        self.dim_sizes.insert((res, out_d), sz);
                    }
                    out_d += 1;
                }
                for &la in &lhs_free {
                    if let Some(&sz) = self.dim_sizes.get(&(lhs, la)) {
                        self.dim_sizes.insert((res, out_d), sz);
                    }
                    out_d += 1;
                }
                for &rb in &rhs_free {
                    if let Some(&sz) = self.dim_sizes.get(&(rhs, rb)) {
                        self.dim_sizes.insert((res, out_d), sz);
                    }
                    out_d += 1;
                }
                let lhs_dyn_k: Vec<(usize, Value)> = dot
                    .contract
                    .iter()
                    .filter_map(|&(la, rb)| {
                        self.dim_sizes
                            .get(&(lhs, la))
                            .or_else(|| self.dim_sizes.get(&(rhs, rb)))
                            .map(|&sz| (la, sz))
                    })
                    .collect();
                let rhs_dyn_k: Vec<(usize, Value)> = dot
                    .contract
                    .iter()
                    .filter_map(|&(la, rb)| {
                        self.dim_sizes
                            .get(&(rhs, rb))
                            .or_else(|| self.dim_sizes.get(&(lhs, la)))
                            .map(|&sz| (rb, sz))
                    })
                    .collect();
                let mut prefix = Vec::new();
                if !lhs_dyn_k.is_empty() {
                    let zero = vec![0u8; self.values[lhs].element.bytes()];
                    node.operands[0] = self.mask_dynamic_axes(lhs, &lhs_dyn_k, zero, &mut prefix);
                }
                if !rhs_dyn_k.is_empty() {
                    let zero = vec![0u8; self.values[rhs].element.bytes()];
                    node.operands[1] = self.mask_dynamic_axes(rhs, &rhs_dyn_k, zero, &mut prefix);
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::While { condition, body } => {
                let (cond_b, body_b) = (*condition, *body);
                let orig_n = node.operands.len();
                let mut prefix = Vec::new();
                let mut carried: Vec<(usize, usize, Value)> = Vec::new();
                for (arg_idx, (&inp, &res)) in node.operands.iter().zip(&node.results).enumerate() {
                    let rank = self.values[inp].dims.len();
                    let in_flags = self.val_dynamic.get(inp).cloned().unwrap_or_default();
                    let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
                    for d in 0..rank {
                        let is_dyn = in_flags.get(d).copied().unwrap_or(false)
                            || out_flags.get(d).copied().unwrap_or(false)
                            || self.dim_sizes.contains_key(&(inp, d));
                        if !is_dyn {
                            continue;
                        }
                        let init_sz = match self.dim_sizes.get(&(inp, d)).copied() {
                            Some(sz) => self.ensure_s32(sz, &mut prefix),
                            None => {
                                let bound = self.values[inp].dims[d] as i64;
                                self.emit_s32_const(bound, &mut prefix)
                            }
                        };
                        carried.push((arg_idx, d, init_sz));
                    }
                }
                let mask: DynDimMask = carried.iter().map(|&(a, d, _)| (a, d)).collect();
                self.region_inputs.insert(cond_b, RegionInputs::While { body: false, mask: mask.clone() });
                self.region_inputs.insert(body_b, RegionInputs::While { body: true, mask });
                self.fill_body_now(cond_b)?;
                self.fill_body_now(body_b)?;
                for (k, &(arg_idx, d, init_sz)) in carried.iter().enumerate() {
                    node.operands.push(init_sz);
                    let res_sz = self.fresh_value(Shape::scalar(Element::S32));
                    node.results.push(res_sz);
                    let res_tensor = node.results[arg_idx];
                    self.dim_sizes.insert((res_tensor, d), res_sz);
                    // Preserve host-evaluable extent when the loop body leaves this carried size invariant.
                    let body_arg_sz = self.bodies[body_b].args[orig_n + k];
                    let body_res_sz = self.bodies[body_b].results[orig_n + k];
                    if body_res_sz == body_arg_sz
                        && let Some(&expr_id) = self.host_exprs.get(&init_sz)
                    {
                        self.host_exprs.insert(res_sz, expr_id);
                    }
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::Call { function } | Op::Composite(Composite { function, .. }) => {
                // Thread dynamic sizes as explicit `S32` parameters and results so helper calls
                // (and decomposed composites) handle arbitrary runtime lengths across multiple sites.
                let orig_func = *function;
                let mut prefix = Vec::new();
                let mut dyn_args: Vec<(usize, usize, Value)> = Vec::new();
                for (arg_idx, &inp) in node.operands.iter().enumerate() {
                    let rank = self.values[inp].dims.len();
                    let flags = self.val_dynamic.get(inp).cloned().unwrap_or_default();
                    for d in 0..rank {
                        let is_dyn = flags.get(d).copied().unwrap_or(false)
                            || self.dim_sizes.contains_key(&(inp, d));
                        if !is_dyn {
                            continue;
                        }
                        let sz = match self.dim_sizes.get(&(inp, d)).copied() {
                            Some(sz) => self.ensure_s32(sz, &mut prefix),
                            None => {
                                let bound = self.values[inp].dims[d] as i64;
                                self.emit_s32_const(bound, &mut prefix)
                            }
                        };
                        dyn_args.push((arg_idx, d, sz));
                    }
                }
                let mask: DynDimMask = dyn_args.iter().map(|&(a, d, _)| (a, d)).collect();
                let (target_func, res_specs) = if let Some(cached) = self.specialized_calls.get(&(orig_func, mask.clone())) {
                    cached.clone()
                } else {
                    let orig_body = self.functions[orig_func].body;
                    let (target_func, target_body) = if self.claimed_func_bodies.insert(orig_body)
                        && self.open.iter().any(|&(b, _, _)| b == orig_body)
                    {
                        (orig_func, orig_body)
                    } else {
                        let func_op = self.defined[orig_func];
                        let new_body = self.region(func_op, 0)?;
                        let mut cloned = self.functions[orig_func].clone();
                        cloned.name = format!("{}$dyn{}", cloned.name, self.functions.len());
                        cloned.body = new_body;
                        let new_idx = self.functions.len();
                        self.functions.push(cloned);
                        (new_idx, new_body)
                    };
                    self.region_inputs.insert(target_body, RegionInputs::Call { function: target_func, mask: mask.clone() });
                    self.fill_body_now(target_body)?;
                    let specs = self.call_result_specs.get(&target_body).cloned().unwrap_or_default();
                    self.specialized_calls.insert((orig_func, mask), (target_func, specs.clone()));
                    (target_func, specs)
                };
                node.op = Op::Call { function: target_func };
                let caller_param_exprs: Vec<Option<usize>> =
                    dyn_args.iter().map(|&(_, _, sz)| self.host_exprs.get(&sz).copied()).collect();
                for &(_, _, sz) in &dyn_args {
                    node.operands.push(sz);
                }
                for &(res_idx, d, sym_expr_opt) in &res_specs {
                    let res_sz = self.fresh_value(Shape::scalar(Element::S32));
                    node.results.push(res_sz);
                    let call_res = node.results[res_idx];
                    self.dim_sizes.insert((call_res, d), res_sz);
                    if let Some(sym_id) = sym_expr_opt
                        && let Some(subst_id) = self.subst_dim_params(sym_id, &caller_param_exprs)
                    {
                        self.host_exprs.insert(res_sz, subst_id);
                    }
                }
                prefix.push(node);
                Ok(prefix)
            }
            Op::Case { bodies } => {
                let bodies = bodies.clone();
                for &branch in &bodies {
                    self.fill_body_now(branch)?;
                }
                let orig_res_len = node.results.len();
                let mut dyn_outs: Vec<(usize, usize)> = Vec::new();
                for (res_idx, &case_res) in node.results.iter().enumerate().take(orig_res_len) {
                    let rank = self.values[case_res].dims.len();
                    let flags = self.val_dynamic.get(case_res).cloned().unwrap_or_default();
                    for d in 0..rank {
                        let any_dyn = flags.get(d).copied().unwrap_or(false)
                            || bodies.iter().any(|&b| {
                                self.bodies[b]
                                    .results
                                    .get(res_idx)
                                    .is_some_and(|&br| self.dim_sizes.contains_key(&(br, d)))
                            });
                        if any_dyn {
                            dyn_outs.push((res_idx, d));
                        }
                    }
                }
                for (res_idx, d) in dyn_outs {
                    let case_res = node.results[res_idx];
                    let bound = self.values[case_res].dims[d] as i64;
                    let mut branch_exprs: Vec<Option<usize>> = Vec::with_capacity(bodies.len());
                    for &b in &bodies {
                        let br = self.bodies[b].results[res_idx];
                        let mut b_nodes = Vec::new();
                        let b_sz = match self.dim_sizes.get(&(br, d)).copied() {
                            Some(sz) => self.ensure_s32(sz, &mut b_nodes),
                            None => self.emit_s32_const(bound, &mut b_nodes),
                        };
                        self.bodies[b].nodes.append(&mut b_nodes);
                        self.bodies[b].results.push(b_sz);
                        branch_exprs.push(self.host_exprs.get(&b_sz).copied());
                    }
                    let case_sz = self.fresh_value(Shape::scalar(Element::S32));
                    node.results.push(case_sz);
                    self.dim_sizes.insert((case_res, d), case_sz);
                    if let Some(Some(first_id)) = branch_exprs.first().copied()
                        && branch_exprs.iter().all(|&e| e == Some(first_id))
                    {
                        self.host_exprs.insert(case_sz, first_id);
                    }
                }
                Ok(vec![node])
            }
            _ => Err(Error::unimplemented(format!(
                "{} over bounded-dynamic dimensions",
                self.module.ops[op].name
            ))),
        }
    }

    fn emit_s64_const(&mut self, value: i64, out: &mut Vec<Node>) -> Value {
        let v = self.fresh_value(Shape::scalar(Element::S64));
        out.push(Node {
            op: Op::Constant(Literal { bytes: value.to_le_bytes().to_vec(), splat: true }),
            operands: Vec::new(),
            results: vec![v],
            captures: Vec::new(),
        });
        let id = self.intern_dim_op(DimOp::Const { value, element: Element::S64 });
        self.host_exprs.insert(v, id);
        v
    }

    fn ensure_s64(&mut self, val: Value, out: &mut Vec<Node>) -> Value {
        if self.values[val].element == Element::S64 {
            return val;
        }
        let c = self.fresh_value(Shape::scalar(Element::S64));
        out.push(Node { op: Op::Convert, operands: vec![val], results: vec![c], captures: Vec::new() });
        if let Some(&src_id) = self.host_exprs.get(&val) {
            let conv_id = self.intern_dim_op(DimOp::Convert { src: src_id, element: Element::S64 });
            self.host_exprs.insert(c, conv_id);
        }
        c
    }

    fn emit_s64_binary(&mut self, op: Binary, lhs: Value, rhs: Value, out: &mut Vec<Node>) -> Value {
        let res = self.fresh_value(Shape::scalar(Element::S64));
        out.push(Node { op: Op::Binary(op), operands: vec![lhs, rhs], results: vec![res], captures: Vec::new() });
        if let (Some(&a), Some(&b)) = (self.host_exprs.get(&lhs), self.host_exprs.get(&rhs)) {
            let id = self.intern_dim_op(DimOp::Binary { op, lhs: a, rhs: b, element: Element::S64 });
            self.host_exprs.insert(res, id);
        }
        res
    }

    /// Shape arguments are runtime values. Recognized scalar expressions
    /// can be evaluated at dispatch, otherwise slice the device vector.
    fn shape_elements(&mut self, value: Value, out: &mut Vec<Node>) -> Vec<ShapeElem> {
        self.shape_vec_elems_of(value).unwrap_or_else(|| {
            (0..self.values[value].dims[0] as usize)
                .map(|d| ShapeElem::Dynamic(self.extract_vec_elem_s64(value, d, out)))
                .collect()
        })
    }

    /// Extracts element `idx` from 1D integer tensor `vec_val` as an `S64` scalar, preserving
    /// `host_exprs` whenever `vec_val` comes from tracked constants or `shape_vec_elems`.
    fn extract_vec_elem_s64(&mut self, vec_val: Value, idx: usize, out: &mut Vec<Node>) -> Value {
        if let Some(elems) = self.shape_vec_elems_of(vec_val)
            && let Some(elem) = elems.get(idx).copied()
        {
            return match elem {
                ShapeElem::Static(c) => self.emit_s64_const(c, out),
                ShapeElem::Dynamic(v) => self.ensure_s64(v, out),
            };
        }
        let el = self.values[vec_val].element;
        let sl = self.fresh_value(Shape { element: el, dims: vec![1] });
        out.push(Node {
            op: Op::Slice { start: vec![idx as u64], stride: vec![1] },
            operands: vec![vec_val],
            results: vec![sl],
            captures: Vec::new(),
        });
        let sc = self.fresh_value(Shape::scalar(el));
        out.push(Node { op: Op::Reshape, operands: vec![sl], results: vec![sc], captures: Vec::new() });
        self.ensure_s64(sc, out)
    }

    /// Gathers `input` along axis `dim` using 1D `S64` `indices` (`[new_len]`).
    fn gather_1d_axis(&mut self, input: Value, dim: usize, indices: Value, out: &mut Vec<Node>) -> Value {
        let in_sh = self.values[input].clone();
        let new_len = self.values[indices].dims[0];
        let mut out_dims = in_sh.dims.clone();
        out_dims[dim] = new_len;
        let from = (0..in_sh.dims.len())
            .map(|k| {
                if k == dim {
                    Along { start: Some(0), at: None, size: 1 }
                } else {
                    Along { start: None, at: Some(k), size: in_sh.dims[k] }
                }
            })
            .collect();
        let res = self.fresh_value(Shape { element: in_sh.element, dims: out_dims });
        out.push(Node {
            op: Op::Gather(Gather { from, starts: vec![Some(dim)] }),
            operands: vec![input, indices],
            results: vec![res],
            captures: Vec::new(),
        });
        res
    }

    fn op_has_dynamic_result(&self, op: OpId) -> bool {
        self.module.ops[op]
            .results
            .first()
            .and_then(|&vid| self.slots[vid].as_ref())
            .is_some_and(|slot| {
                let mut flat = Vec::new();
                slot.flatten(&mut flat);
                flat.iter().any(|&v| self.val_dynamic.get(v).is_some_and(|f| f.iter().any(|&b| b)))
            })
    }

    fn validate_1d_int_vectors(&self, op_name: &str, rank: usize, vectors: &[(&str, Value)]) -> Result<(), Error> {
        for &(label, v) in vectors {
            let sh = &self.values[v];
            if !sh.element.is_integer() || sh.dims != [rank as u64] {
                return invalid(format!("{op_name} {label} must be 1D integer of length {rank}"));
            }
        }
        Ok(())
    }

    fn finish_empty_dynamic(&mut self, res: Value, mut out: Vec<Node>) -> Result<Vec<Node>, Error> {
        out.push(Node {
            op: Op::Constant(Literal { bytes: Vec::new(), splat: false }),
            operands: Vec::new(),
            results: vec![res],
            captures: Vec::new(),
        });
        Ok(out)
    }

    fn init_dynamic_vec_op(
        &mut self,
        op_name: &str,
        operand: Value,
        res: Value,
        vectors: &[(&str, Value)],
        out: &mut Vec<Node>,
    ) -> Result<(Shape, Shape, Vec<bool>, Value, Value), Error> {
        let in_sh = self.values[operand].clone();
        let out_sh = self.values[res].clone();
        self.validate_1d_int_vectors(op_name, in_sh.dims.len(), vectors)?;
        let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
        let zero_s = self.emit_s64_const(0, out);
        let one_s = self.emit_s64_const(1, out);
        Ok((in_sh, out_sh, out_flags, zero_s, one_s))
    }

    /// Lowers `stablehlo.real_dynamic_slice(operand, start_indices, limit_indices, strides)` via
    /// per-axis 1D `Op::Gather` with dynamic clamping and exact bounded-dynamic output extent tracking.
    fn lower_real_dynamic_slice(&mut self, node: &Expression) -> Result<Vec<Node>, Error> {
        let [operand, start_v, limit_v, stride_v] = node.operands[..] else {
            return invalid("stablehlo.real_dynamic_slice requires 4 operands");
        };
        let [res] = node.results[..] else {
            return invalid("stablehlo.real_dynamic_slice requires 1 result");
        };
        let mut out = Vec::new();
        let (in_sh, out_sh, out_flags, zero_s, one_s) = self.init_dynamic_vec_op(
            "stablehlo.real_dynamic_slice",
            operand,
            res,
            &[("start_indices", start_v), ("limit_indices", limit_v), ("strides", stride_v)],
            &mut out,
        )?;
        let rank = in_sh.dims.len();
        let mut starts = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        for d in 0..rank {
            let st = self.extract_vec_elem_s64(start_v, d, &mut out);
            let lim = self.extract_vec_elem_s64(limit_v, d, &mut out);
            let strd = self.extract_vec_elem_s64(stride_v, d, &mut out);
            if out_flags.get(d).copied().unwrap_or(false) {
                let raw_diff = self.emit_s64_binary(Binary::Subtract, lim, st, &mut out);
                let diff = self.emit_s64_binary(Binary::Maximum, raw_diff, zero_s, &mut out);
                let strd_m1 = self.emit_s64_binary(Binary::Subtract, strd, one_s, &mut out);
                let num = self.emit_s64_binary(Binary::Add, diff, strd_m1, &mut out);
                let safe_strd = self.emit_s64_binary(Binary::Maximum, strd, one_s, &mut out);
                let sz_s64 = self.emit_s64_binary(Binary::Divide, num, safe_strd, &mut out);
                let sz_s32 = self.ensure_s32(sz_s64, &mut out);
                self.dim_sizes.insert((res, d), sz_s32);
            }
            starts.push(st);
            strides.push(strd);
        }
        if out_sh.count() == 0 {
            return self.finish_empty_dynamic(res, out);
        }
        if in_sh.count() == 0 {
            return invalid("stablehlo.real_dynamic_slice cannot produce non-empty output from empty operand");
        }
        let mut cur = operand;
        for d in 0..rank {
            let out_len = out_sh.dims[d];
            let len_sh = Shape { element: Element::S64, dims: vec![out_len] };
            let iota_d = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Iota { dim: 0 }, operands: Vec::new(), results: vec![iota_d], captures: Vec::new() });
            let st_b = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![starts[d]], results: vec![st_b], captures: Vec::new() });
            let strd_b = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![strides[d]], results: vec![strd_b], captures: Vec::new() });
            let prod = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Binary(Binary::Multiply), operands: vec![iota_d, strd_b], results: vec![prod], captures: Vec::new() });
            let mut coord = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Binary(Binary::Add), operands: vec![st_b, prod], results: vec![coord], captures: Vec::new() });
            let in_sz = match self.dim_sizes.get(&(operand, d)).copied() {
                Some(sz) => self.ensure_s64(sz, &mut out),
                None => self.emit_s64_const(in_sh.dims[d] as i64, &mut out),
            };
            let hi_raw = self.emit_s64_binary(Binary::Subtract, in_sz, one_s, &mut out);
            let hi = self.emit_s64_binary(Binary::Maximum, hi_raw, zero_s, &mut out);
            let clamped = self.fresh_value(len_sh);
            out.push(Node { op: Op::Clamp, operands: vec![zero_s, coord, hi], results: vec![clamped], captures: Vec::new() });
            coord = clamped;
            cur = self.gather_1d_axis(cur, d, coord, &mut out);
        }
        out.push(Node { op: Op::Same, operands: vec![cur], results: vec![res], captures: Vec::new() });
        Ok(out)
    }

    /// Lowers runtime-dynamic `stablehlo.dynamic_pad(operand, pad_val, low, high, interior)` via
    /// per-axis coordinate validation + 1D `Op::Gather` + `Op::Select`.
    fn lower_dynamic_pad(&mut self, node: &Expression) -> Result<Vec<Node>, Error> {
        let [operand, pad_val, low_v, high_v, int_v] = node.operands[..] else {
            return invalid("stablehlo.dynamic_pad requires 5 operands");
        };
        let [res] = node.results[..] else {
            return invalid("stablehlo.dynamic_pad requires 1 result");
        };
        let mut out = Vec::new();
        let (in_sh, out_sh, out_flags, zero_s, one_s) = self.init_dynamic_vec_op(
            "stablehlo.dynamic_pad",
            operand,
            res,
            &[("edge_padding_low", low_v), ("edge_padding_high", high_v), ("interior_padding", int_v)],
            &mut out,
        )?;
        let rank = in_sh.dims.len();
        let mut lows = Vec::with_capacity(rank);
        let mut ints = Vec::with_capacity(rank);
        let mut in_szs = Vec::with_capacity(rank);
        for (d, &in_dim) in in_sh.dims.iter().enumerate() {
            let low_d = self.extract_vec_elem_s64(low_v, d, &mut out);
            let high_d = self.extract_vec_elem_s64(high_v, d, &mut out);
            let int_d = self.extract_vec_elem_s64(int_v, d, &mut out);
            let in_sz_d = match self.dim_sizes.get(&(operand, d)).copied() {
                Some(sz) => self.ensure_s64(sz, &mut out),
                None => self.emit_s64_const(in_dim as i64, &mut out),
            };
            if out_flags.get(d).copied().unwrap_or(false) {
                let in_m1_raw = self.emit_s64_binary(Binary::Subtract, in_sz_d, one_s, &mut out);
                let in_m1 = self.emit_s64_binary(Binary::Maximum, in_m1_raw, zero_s, &mut out);
                let gaps = self.emit_s64_binary(Binary::Multiply, in_m1, int_d, &mut out);
                let spread = self.emit_s64_binary(Binary::Add, in_sz_d, gaps, &mut out);
                let with_lo = self.emit_s64_binary(Binary::Add, spread, low_d, &mut out);
                let raw_out = self.emit_s64_binary(Binary::Add, with_lo, high_d, &mut out);
                let out_sz = self.emit_s64_binary(Binary::Maximum, raw_out, zero_s, &mut out);
                let out_s32 = self.ensure_s32(out_sz, &mut out);
                self.dim_sizes.insert((res, d), out_s32);
            }
            lows.push(low_d);
            ints.push(int_d);
            in_szs.push(in_sz_d);
        }
        if out_sh.count() == 0 {
            return self.finish_empty_dynamic(res, out);
        }
        if in_sh.count() == 0 {
            out.push(Node {
                op: Op::Broadcast { dims: Vec::new() },
                operands: vec![pad_val],
                results: vec![res],
                captures: Vec::new(),
            });
            return Ok(out);
        }
        let mut cur = operand;
        let mut axis_valids = Vec::with_capacity(rank);
        for d in 0..rank {
            let out_len = out_sh.dims[d];
            let len_sh = Shape { element: Element::S64, dims: vec![out_len] };
            let pred_sh = Shape { element: Element::Pred, dims: vec![out_len] };
            let o = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Iota { dim: 0 }, operands: Vec::new(), results: vec![o], captures: Vec::new() });
            let low_b = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![lows[d]], results: vec![low_b], captures: Vec::new() });
            let zero_b = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![zero_s], results: vec![zero_b], captures: Vec::new() });
            let rel = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Binary(Binary::Subtract), operands: vec![o, low_b], results: vec![rel], captures: Vec::new() });
            let ge0 = self.fresh_value(pred_sh.clone());
            out.push(Node { op: Op::Compare(Compare::Ge), operands: vec![rel, zero_b], results: vec![ge0], captures: Vec::new() });
            let safe_rel = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Select, operands: vec![ge0, rel, zero_b], results: vec![safe_rel], captures: Vec::new() });
            let step_s = self.emit_s64_binary(Binary::Add, ints[d], one_s, &mut out);
            let safe_step = self.emit_s64_binary(Binary::Maximum, step_s, one_s, &mut out);
            let step_b = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![safe_step], results: vec![step_b], captures: Vec::new() });
            let rem = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Binary(Binary::Remainder), operands: vec![safe_rel, step_b], results: vec![rem], captures: Vec::new() });
            let quot = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Binary(Binary::Divide), operands: vec![safe_rel, step_b], results: vec![quot], captures: Vec::new() });
            let rem_zero = self.fresh_value(pred_sh.clone());
            out.push(Node { op: Op::Compare(Compare::Eq), operands: vec![rem, zero_b], results: vec![rem_zero], captures: Vec::new() });
            let in_sz_b = self.fresh_value(len_sh.clone());
            out.push(Node { op: Op::Broadcast { dims: Vec::new() }, operands: vec![in_szs[d]], results: vec![in_sz_b], captures: Vec::new() });
            let lt_in = self.fresh_value(pred_sh.clone());
            out.push(Node { op: Op::Compare(Compare::Lt), operands: vec![quot, in_sz_b], results: vec![lt_in], captures: Vec::new() });
            let v1 = self.fresh_value(pred_sh.clone());
            out.push(Node { op: Op::Binary(Binary::And), operands: vec![ge0, rem_zero], results: vec![v1], captures: Vec::new() });
            let valid_d = self.fresh_value(pred_sh);
            out.push(Node { op: Op::Binary(Binary::And), operands: vec![v1, lt_in], results: vec![valid_d], captures: Vec::new() });
            let hi_bound = self.emit_s64_const((in_sh.dims[d] - 1) as i64, &mut out);
            let clamped = self.fresh_value(len_sh);
            out.push(Node { op: Op::Clamp, operands: vec![zero_s, quot, hi_bound], results: vec![clamped], captures: Vec::new() });
            cur = self.gather_1d_axis(cur, d, clamped, &mut out);
            axis_valids.push((d, valid_d));
        }
        let full_pred_sh = Shape { element: Element::Pred, dims: out_sh.dims.clone() };
        let mut all_valid: Option<Value> = None;
        for (d, valid_d) in axis_valids {
            let bcast = self.fresh_value(full_pred_sh.clone());
            out.push(Node {
                op: Op::Broadcast { dims: vec![d] },
                operands: vec![valid_d],
                results: vec![bcast],
                captures: Vec::new(),
            });
            all_valid = Some(match all_valid {
                None => bcast,
                Some(prev) => {
                    let both = self.fresh_value(full_pred_sh.clone());
                    out.push(Node {
                        op: Op::Binary(Binary::And),
                        operands: vec![prev, bcast],
                        results: vec![both],
                        captures: Vec::new(),
                    });
                    both
                }
            });
        }
        let pad_bcast = self.fresh_value(out_sh);
        out.push(Node {
            op: Op::Broadcast { dims: Vec::new() },
            operands: vec![pad_val],
            results: vec![pad_bcast],
            captures: Vec::new(),
        });
        if let Some(mask) = all_valid {
            out.push(Node { op: Op::Select, operands: vec![mask, cur, pad_bcast], results: vec![res], captures: Vec::new() });
        } else {
            out.push(Node { op: Op::Same, operands: vec![cur], results: vec![res], captures: Vec::new() });
        }
        Ok(out)
    }

    /// Lowers runtime-dynamic `stablehlo.dynamic_gather(operand, start_indices, slice_sizes)` via
    /// point-coordinate `Op::Gather` so dynamic slice windows never over-clamp against padded bounds.
    fn lower_dynamic_gather(&mut self, op: OpId, node: &Expression) -> Result<Vec<Node>, Error> {
        let [from, starts, sizes_v] = node.operands[..] else {
            return invalid("stablehlo.dynamic_gather requires 3 operands");
        };
        let [res] = node.results[..] else {
            return invalid("stablehlo.dynamic_gather requires 1 result");
        };
        let from_sh = self.values[from].clone();
        let starts_sh = self.values[starts].clone();
        let out_sh = self.values[res].clone();
        let (rank, places) = (from_sh.dims.len(), starts_sh.dims.len());
        self.validate_1d_int_vectors("stablehlo.dynamic_gather", rank, &[("slice_sizes", sizes_v)])?;
        let offsets = self.dims(op, "offset_dims", out_sh.dims.len())?;
        let dropped = self.dims(op, "collapsed_slice_dims", rank)?;
        let batch = self.dims(op, "operand_batching_dims", rank)?;
        let paired = self.dims(op, "start_indices_batching_dims", places)?;
        let map = self.dims(op, "start_index_map", rank)?;
        let along = if self.attr(op, "index_vector_dim").is_some() { self.integer(op, "index_vector_dim")? } else { 0 };
        let Some(along) = usize::try_from(along).ok().filter(|&a| a <= places) else {
            return invalid("stablehlo.dynamic_gather has invalid index_vector_dim");
        };
        let mut outer = (0..out_sh.dims.len()).filter(|dim| !offsets.contains(dim));
        let own: Vec<Option<usize>> = (0..places).map(|dim| if dim == along { None } else { outer.next() }).collect();
        let mut inner = offsets.iter().copied();
        let alike = |dim: Option<usize>, size: u64| dim.is_some_and(|dim| out_sh.dims[dim] == size);
        let numbers = starts_sh.dims.get(along).copied().unwrap_or(1);
        let mut fits = from_sh.element == out_sh.element
            && matches!(starts_sh.element.class(), Class::Signed | Class::Unsigned)
            && offsets.is_sorted()
            && map.len() as u64 == numbers
            && batch.len() == paired.len()
            && own.iter().zip(&starts_sh.dims).enumerate().all(|(d, (o, sz))| d == along || alike(*o, *sz));
        let mut parts = Vec::with_capacity(rank);
        let mut is_batch = vec![false; rank];
        for (dim, &whole) in from_sh.dims.iter().enumerate() {
            let start = map.iter().position(|&other| other == dim);
            let pair = batch.iter().position(|&other| other == dim).and_then(|nth| paired.get(nth));
            let drops = dropped.contains(&dim);
            let at = match pair {
                Some(place) => {
                    is_batch[dim] = true;
                    own[*place]
                }
                None if drops => None,
                None => inner.next(),
            };
            let size = if pair.is_some() || drops { 1 } else { at.map_or(0, |d| out_sh.dims[d]) };
            fits &= size <= whole && if pair.is_some() {
                start.is_none() && !drops && alike(at, whole)
            } else {
                drops || at.is_some()
            };
            parts.push(Along { start, at, size });
        }
        fits &= outer.next().is_none() && inner.next().is_none();
        if !fits {
            return invalid("stablehlo.dynamic_gather operand/result shapes do not match dimension numbers");
        }
        let mut out = Vec::new();
        let out_flags = self.val_dynamic.get(res).cloned().unwrap_or_default();
        let mut slice_szs = Vec::with_capacity(rank);
        for d in 0..rank {
            let sz_s64 = self.extract_vec_elem_s64(sizes_v, d, &mut out);
            if !is_batch[d]
                && let Some(out_d) = parts[d].at
                && out_flags.get(out_d).copied().unwrap_or(false)
            {
                let sz_s32 = self.ensure_s32(sz_s64, &mut out);
                self.dim_sizes.insert((res, out_d), sz_s32);
            }
            slice_szs.push(sz_s64);
        }
        for (sd, &out_d_opt) in own.iter().enumerate() {
            if let Some(out_d) = out_d_opt
                && let Some(&sz) = self.dim_sizes.get(&(starts, sd))
            {
                self.dim_sizes.insert((res, out_d), sz);
            }
        }
        if out_sh.count() == 0 {
            return self.finish_empty_dynamic(res, out);
        }
        if from_sh.count() == 0 {
            return invalid("stablehlo.dynamic_gather cannot gather non-empty result from empty operand");
        }
        let point_axes: Vec<usize> = (0..rank).filter(|&d| parts[d].start.is_some()).collect();
        if point_axes.is_empty() {
            out.push(Node {
                op: Op::Gather(Gather { from: parts, starts: own }),
                operands: vec![from, starts],
                results: vec![res],
                captures: Vec::new(),
            });
            return Ok(out);
        }
        let starts_s64 = if starts_sh.element == Element::S64 {
            starts
        } else {
            let src_starts = if starts_sh.element == Element::U64 {
                let lo = self.fresh_value(Shape::scalar(Element::U64));
                out.push(Node {
                    op: Op::Constant(Literal { bytes: 0u64.to_le_bytes().to_vec(), splat: true }),
                    operands: Vec::new(),
                    results: vec![lo],
                    captures: Vec::new(),
                });
                let hi = self.fresh_value(Shape::scalar(Element::U64));
                out.push(Node {
                    op: Op::Constant(Literal { bytes: (i64::MAX as u64).to_le_bytes().to_vec(), splat: true }),
                    operands: Vec::new(),
                    results: vec![hi],
                    captures: Vec::new(),
                });
                let clamped = self.fresh_value(starts_sh.clone());
                out.push(Node {
                    op: Op::Clamp,
                    operands: vec![lo, starts, hi],
                    results: vec![clamped],
                    captures: Vec::new(),
                });
                clamped
            } else {
                starts
            };
            let w = self.fresh_value(Shape { element: Element::S64, dims: starts_sh.dims.clone() });
            out.push(Node { op: Op::Convert, operands: vec![src_starts], results: vec![w], captures: Vec::new() });
            w
        };
        let zero_s = self.emit_s64_const(0, &mut out);
        let one_s = self.emit_s64_const(1, &mut out);
        let out_s64_sh = Shape { element: Element::S64, dims: out_sh.dims.clone() };
        let non_offset_out_dims: Vec<usize> = own.iter().flatten().copied().collect();
        let mut coord_slices = Vec::with_capacity(point_axes.len());
        let mut new_parts = parts.clone();
        for (p_slot, &d) in point_axes.iter().enumerate() {
            let slot = parts[d].start.expect("point axis has start");
            let squeezed = if along < places {
                let mut sl_start = vec![0u64; places];
                sl_start[along] = slot as u64;
                let mut sl_dims = starts_sh.dims.clone();
                sl_dims[along] = 1;
                let sl = self.fresh_value(Shape { element: Element::S64, dims: sl_dims });
                out.push(Node {
                    op: Op::Slice { start: sl_start, stride: vec![1; places] },
                    operands: vec![starts_s64],
                    results: vec![sl],
                    captures: Vec::new(),
                });
                let sq_dims: Vec<u64> = starts_sh
                    .dims
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != along)
                    .map(|(_, &e)| e)
                    .collect();
                let sq = self.fresh_value(Shape { element: Element::S64, dims: sq_dims });
                out.push(Node { op: Op::Reshape, operands: vec![sl], results: vec![sq], captures: Vec::new() });
                sq
            } else {
                starts_s64
            };
            let start_b = if self.values[squeezed].dims == out_sh.dims
                && non_offset_out_dims.iter().copied().eq(0..out_sh.dims.len())
            {
                squeezed
            } else {
                let b = self.fresh_value(out_s64_sh.clone());
                out.push(Node {
                    op: Op::Broadcast { dims: non_offset_out_dims.clone() },
                    operands: vec![squeezed],
                    results: vec![b],
                    captures: Vec::new(),
                });
                b
            };
            let in_sz = match self.dim_sizes.get(&(from, d)).copied() {
                Some(sz) => self.ensure_s64(sz, &mut out),
                None => self.emit_s64_const(from_sh.dims[d] as i64, &mut out),
            };
            let hi_raw = self.emit_s64_binary(Binary::Subtract, in_sz, slice_szs[d], &mut out);
            let hi = self.emit_s64_binary(Binary::Maximum, hi_raw, zero_s, &mut out);
            let clamped_start = self.fresh_value(out_s64_sh.clone());
            out.push(Node {
                op: Op::Clamp,
                operands: vec![zero_s, start_b, hi],
                results: vec![clamped_start],
                captures: Vec::new(),
            });
            let coord = if let Some(at_d) = parts[d].at {
                let iota = self.fresh_value(out_s64_sh.clone());
                out.push(Node { op: Op::Iota { dim: at_d }, operands: Vec::new(), results: vec![iota], captures: Vec::new() });
                let sum = self.fresh_value(out_s64_sh.clone());
                out.push(Node {
                    op: Op::Binary(Binary::Add),
                    operands: vec![clamped_start, iota],
                    results: vec![sum],
                    captures: Vec::new(),
                });
                let in_hi_raw = self.emit_s64_binary(Binary::Subtract, in_sz, one_s, &mut out);
                let in_hi = self.emit_s64_binary(Binary::Maximum, in_hi_raw, zero_s, &mut out);
                let final_c = self.fresh_value(out_s64_sh.clone());
                out.push(Node { op: Op::Clamp, operands: vec![zero_s, sum, in_hi], results: vec![final_c], captures: Vec::new() });
                final_c
            } else {
                clamped_start
            };
            let mut ext_dims = out_sh.dims.clone();
            ext_dims.push(1);
            let reshaped = self.fresh_value(Shape { element: Element::S64, dims: ext_dims });
            out.push(Node { op: Op::Reshape, operands: vec![coord], results: vec![reshaped], captures: Vec::new() });
            coord_slices.push(reshaped);
            new_parts[d] = Along { start: Some(p_slot), at: None, size: 1 };
        }
        let coords = if coord_slices.len() == 1 {
            coord_slices[0]
        } else {
            let mut cat_dims = out_sh.dims.clone();
            cat_dims.push(coord_slices.len() as u64);
            let c = self.fresh_value(Shape { element: Element::S64, dims: cat_dims });
            out.push(Node {
                op: Op::Concatenate { dim: out_sh.dims.len() },
                operands: coord_slices,
                results: vec![c],
                captures: Vec::new(),
            });
            c
        };
        let mut new_starts: Vec<Option<usize>> = (0..out_sh.dims.len()).map(Some).collect();
        new_starts.push(None);
        out.push(Node {
            op: Op::Gather(Gather { from: new_parts, starts: new_starts }),
            operands: vec![from, coords],
            results: vec![res],
            captures: Vec::new(),
        });
        Ok(out)
    }

    /// Lowers a `stablehlo.scatter` with an arbitrary multi-op elementwise scalar combiner body
    /// into a deterministic counted `Op::While` loop over update elements, applying the lifted
    /// scalar combiner onto each addressed window and gating out-of-bounds or padded updates.
    fn lower_multi_op_scatter(
        &mut self,
        op: OpId,
        node: &Expression,
        scatter: Scatter,
    ) -> Result<Vec<Node>, Error> {
        let [into, starts, updates] = node.operands[..] else {
            return invalid("stablehlo.scatter requires 3 operands");
        };
        let [res] = node.results[..] else {
            return invalid("stablehlo.scatter requires 1 result");
        };
        let comb_body = self.scalar_region(op, 0)?;
        self.fill_body_now(comb_body)?;
        self.fill_transitive_calls(comb_body)?;
        for (d, s) in self.value_dyn_dims(into) {
            self.dim_sizes.insert((res, d), s);
        }
        let into_sh = self.values[into].clone();
        let starts_sh = self.values[starts].clone();
        let upd_sh = self.values[updates].clone();
        if into_sh.count() == 0 || upd_sh.count() == 0 {
            return Ok(vec![Node { op: Op::Same, operands: vec![into], results: vec![res], captures: Vec::new() }]);
        }
        let into_rank = into_sh.dims.len();
        let upd_rank = upd_sh.dims.len();
        let placed: Vec<usize> = scatter.starts.iter().flatten().copied().collect();
        let mut dyn_win_upd_dims: Vec<usize> = Vec::new();
        for ud in 0..upd_rank {
            if !placed.contains(&ud) && self.dim_sizes.contains_key(&(updates, ud)) {
                dyn_win_upd_dims.push(ud);
            }
        }
        let mut iter_upd_dims: Vec<usize> = Vec::with_capacity(placed.len() + dyn_win_upd_dims.len());
        iter_upd_dims.extend_from_slice(&placed);
        iter_upd_dims.extend_from_slice(&dyn_win_upd_dims);
        let placed_sizes: Vec<u64> = placed.iter().map(|&ud| upd_sh.dims[ud]).collect();
        let iter_sizes: Vec<u64> = iter_upd_dims.iter().map(|&ud| upd_sh.dims[ud]).collect();
        let batch_count: u64 = placed_sizes.iter().product::<u64>().max(1);
        let total_iters: u64 = iter_sizes.iter().product::<u64>().max(1);
        let mut win_dims = vec![1u64; into_rank];
        let mut win_order: Vec<usize> = Vec::new();
        for (d, along) in scatter.to.iter().enumerate() {
            if let Some(ud) = along.at
                && !placed.contains(&ud)
                && !dyn_win_upd_dims.contains(&ud)
            {
                win_dims[d] = upd_sh.dims[ud];
                win_order.push(ud);
            }
        }
        let mut out = Vec::new();
        let upd_perm: Vec<usize> = iter_upd_dims.iter().chain(&win_order).copied().collect();
        let upd_reordered = if upd_perm.is_sorted() {
            updates
        } else {
            let perm_dims: Vec<u64> = upd_perm.iter().map(|&d| upd_sh.dims[d]).collect();
            let t = self.fresh_value(Shape { element: upd_sh.element, dims: perm_dims });
            out.push(Node {
                op: Op::transpose(upd_perm, &upd_sh.dims),
                operands: vec![updates],
                results: vec![t],
                captures: Vec::new(),
            });
            t
        };
        let mut flat_upd_dims = vec![total_iters];
        flat_upd_dims.extend(win_order.iter().map(|&ud| upd_sh.dims[ud]));
        let upd_flat = self.fresh_value(Shape { element: upd_sh.element, dims: flat_upd_dims.clone() });
        out.push(Node { op: Op::Reshape, operands: vec![upd_reordered], results: vec![upd_flat], captures: Vec::new() });

        let idx_dim = scatter.starts.iter().position(Option::is_none);
        let num_slots = idx_dim.map_or(1, |vdim| starts_sh.dims[vdim]);
        let starts_flat = if num_slots > 0 {
            let st_order: Vec<usize> = (0..starts_sh.dims.len())
                .filter(|&d| Some(d) != idx_dim)
                .chain(idx_dim)
                .collect();
            let st_reordered = if st_order.is_sorted() {
                starts
            } else {
                let st_pdims: Vec<u64> = st_order.iter().map(|&d| starts_sh.dims[d]).collect();
                let t = self.fresh_value(Shape { element: starts_sh.element, dims: st_pdims });
                out.push(Node {
                    op: Op::transpose(st_order, &starts_sh.dims),
                    operands: vec![starts],
                    results: vec![t],
                    captures: Vec::new(),
                });
                t
            };
            let st_2d = self.fresh_value(Shape { element: starts_sh.element, dims: vec![batch_count, num_slots] });
            out.push(Node { op: Op::Reshape, operands: vec![st_reordered], results: vec![st_2d], captures: Vec::new() });
            if starts_sh.element == Element::S64 {
                st_2d
            } else {
                let c = self.fresh_value(Shape { element: Element::S64, dims: vec![batch_count, num_slots] });
                out.push(Node { op: Op::Convert, operands: vec![st_2d], results: vec![c], captures: Vec::new() });
                c
            }
        } else {
            starts
        };

        let zero_s64 = self.emit_s64_const(0, &mut out);
        let mut into_sz_s64 = Vec::with_capacity(into_rank);
        for (d, &into_dim) in into_sh.dims.iter().enumerate() {
            let sz = match self.dim_sizes.get(&(into, d)).copied() {
                Some(v) => self.ensure_s64(v, &mut out),
                None => self.emit_s64_const(into_dim as i64, &mut out),
            };
            into_sz_s64.push(sz);
        }
        let mut iter_dyn_sz: Vec<Option<Value>> = Vec::with_capacity(iter_upd_dims.len());
        for &ud in &iter_upd_dims {
            let sz = self.dim_sizes.get(&(updates, ud)).copied().map(|v| self.ensure_s64(v, &mut out));
            iter_dyn_sz.push(sz);
        }

        // Condition body: `(i, acc) -> i < total_iters`.
        let c_i = self.fresh_value(Shape::scalar(Element::S64));
        let c_acc = self.fresh_value(into_sh.clone());
        let c_lim = self.fresh_value(Shape::scalar(Element::S64));
        let c_pred = self.fresh_value(Shape::scalar(Element::Pred));
        let cond_nodes = vec![
            Node {
                op: Op::Constant(Literal { bytes: (total_iters as i64).to_le_bytes().to_vec(), splat: true }),
                operands: Vec::new(),
                results: vec![c_lim],
                captures: Vec::new(),
            },
            Node { op: Op::Compare(Compare::Lt), operands: vec![c_i, c_lim], results: vec![c_pred], captures: Vec::new() },
        ];
        let cond_body = self.bodies.len();
        self.bodies.push(Body { args: vec![c_i, c_acc], nodes: cond_nodes, results: vec![c_pred] });

        // Loop body: `(i, acc) -> (i + 1, next_acc)`.
        let b_i = self.fresh_value(Shape::scalar(Element::S64));
        let b_acc = self.fresh_value(into_sh.clone());
        let mut b_nodes = Vec::new();
        let b_zero = self.emit_s64_const(0, &mut b_nodes);
        let b_one = self.emit_s64_const(1, &mut b_nodes);
        let b_true = self.fresh_value(Shape::scalar(Element::Pred));
        b_nodes.push(Node {
            op: Op::Constant(Literal { bytes: vec![1], splat: true }),
            operands: Vec::new(),
            results: vec![b_true],
            captures: Vec::new(),
        });

        // Unravel `b_i` across `iter_sizes` into per-iter coordinates.
        let mut iter_coords = vec![b_zero; iter_sizes.len()];
        let mut rem_i = b_i;
        for k in (0..iter_sizes.len()).rev() {
            let extent = iter_sizes[k] as i64;
            if extent <= 1 {
                iter_coords[k] = b_zero;
            } else {
                let ext_c = self.emit_s64_const(extent, &mut b_nodes);
                let coord = self.emit_s64_binary(Binary::Remainder, rem_i, ext_c, &mut b_nodes);
                rem_i = self.emit_s64_binary(Binary::Divide, rem_i, ext_c, &mut b_nodes);
                iter_coords[k] = coord;
            }
        }
        // Validate dynamic batch/window coordinates against their logical extents.
        let mut all_valid = b_true;
        for (k, &dyn_sz_opt) in iter_dyn_sz.iter().enumerate() {
            if let Some(dyn_sz) = dyn_sz_opt {
                let lt = self.fresh_value(Shape::scalar(Element::Pred));
                b_nodes.push(Node {
                    op: Op::Compare(Compare::Lt),
                    operands: vec![iter_coords[k], dyn_sz],
                    results: vec![lt],
                    captures: Vec::new(),
                });
                let both = self.fresh_value(Shape::scalar(Element::Pred));
                b_nodes.push(Node {
                    op: Op::Binary(Binary::And),
                    operands: vec![all_valid, lt],
                    results: vec![both],
                    captures: Vec::new(),
                });
                all_valid = both;
            }
        }
        // Compute flat `batch_idx` from `iter_coords[..placed.len()]`.
        let mut batch_idx = b_zero;
        for k in 0..placed.len() {
            let ext_c = self.emit_s64_const(placed_sizes[k] as i64, &mut b_nodes);
            let shifted = self.emit_s64_binary(Binary::Multiply, batch_idx, ext_c, &mut b_nodes);
            batch_idx = self.emit_s64_binary(Binary::Add, shifted, iter_coords[k], &mut b_nodes);
        }

        // Compute per-operand-axis `pos_d` and check full StableHLO window bounds.
        let mut pos_vals = Vec::with_capacity(into_rank);
        for d in 0..into_rank {
            let along = scatter.to[d];
            let base = if let Some(slot) = along.start {
                let slot_c = self.emit_s64_const(slot as i64, &mut b_nodes);
                let sl = self.fresh_value(Shape { element: Element::S64, dims: vec![1, 1] });
                b_nodes.push(Node {
                    op: Op::DynamicSlice,
                    operands: vec![starts_flat, batch_idx, slot_c],
                    results: vec![sl],
                    captures: Vec::new(),
                });
                let sc = self.fresh_value(Shape::scalar(Element::S64));
                b_nodes.push(Node { op: Op::Reshape, operands: vec![sl], results: vec![sc], captures: Vec::new() });
                sc
            } else if let Some(ud) = along.at
                && let Some(pk) = placed.iter().position(|&p| p == ud)
            {
                iter_coords[pk]
            } else {
                b_zero
            };
            // Check StableHLO whole-window bounds `0 <= base <= into_sz[d] - actual_win_sz`.
            let (win_sz_check, pos_d) = if let Some(ud) = along.at
                && let Some(dk) = dyn_win_upd_dims.iter().position(|&w| w == ud)
            {
                let ik = placed.len() + dk;
                let dyn_w = iter_dyn_sz[ik].expect("dynamic window dim has size");
                let pos = self.emit_s64_binary(Binary::Add, base, iter_coords[ik], &mut b_nodes);
                (dyn_w, pos)
            } else {
                let static_w = self.emit_s64_const(win_dims[d] as i64, &mut b_nodes);
                (static_w, base)
            };
            let ge0 = self.fresh_value(Shape::scalar(Element::Pred));
            b_nodes.push(Node { op: Op::Compare(Compare::Ge), operands: vec![base, b_zero], results: vec![ge0], captures: Vec::new() });
            let max_base = self.emit_s64_binary(Binary::Subtract, into_sz_s64[d], win_sz_check, &mut b_nodes);
            let le_hi = self.fresh_value(Shape::scalar(Element::Pred));
            b_nodes.push(Node { op: Op::Compare(Compare::Le), operands: vec![base, max_base], results: vec![le_hi], captures: Vec::new() });
            let in_d = self.fresh_value(Shape::scalar(Element::Pred));
            b_nodes.push(Node { op: Op::Binary(Binary::And), operands: vec![ge0, le_hi], results: vec![in_d], captures: Vec::new() });
            let next_v = self.fresh_value(Shape::scalar(Element::Pred));
            b_nodes.push(Node { op: Op::Binary(Binary::And), operands: vec![all_valid, in_d], results: vec![next_v], captures: Vec::new() });
            all_valid = next_v;
            pos_vals.push(pos_d);
        }
        let win_sh = Shape { element: into_sh.element, dims: win_dims.clone() };
        let old_slice = if into_rank == 0 {
            b_acc
        } else {
            let mut ds_ops = Vec::with_capacity(1 + into_rank);
            ds_ops.push(b_acc);
            ds_ops.extend_from_slice(&pos_vals);
            let s = self.fresh_value(win_sh.clone());
            b_nodes.push(Node { op: Op::DynamicSlice, operands: ds_ops, results: vec![s], captures: Vec::new() });
            s
        };

        let mut upd_ds_ops = vec![upd_flat, b_i];
        upd_ds_ops.resize(1 + flat_upd_dims.len(), b_zero);
        let mut upd_sl_dims = flat_upd_dims;
        upd_sl_dims[0] = 1;
        let upd_sl = self.fresh_value(Shape { element: upd_sh.element, dims: upd_sl_dims });
        b_nodes.push(Node { op: Op::DynamicSlice, operands: upd_ds_ops, results: vec![upd_sl], captures: Vec::new() });
        let upd_slice = self.fresh_value(win_sh.clone());
        b_nodes.push(Node { op: Op::Reshape, operands: vec![upd_sl], results: vec![upd_slice], captures: Vec::new() });

        // Both Scatter and Map invoke a scalar region on congruent
        // windows. Lower them together, after resolving nested calls.
        let combiner = &self.bodies[comb_body];
        if combiner.args.len() != 2 || combiner.results.len() != 1 {
            return invalid("stablehlo.scatter combiner requires two inputs and one result");
        }
        let combined = self.fresh_value(win_sh.clone());
        b_nodes.push(Node {
            op: Op::Region(Box::new(Region::Map(comb_body))),
            operands: vec![old_slice, upd_slice],
            results: vec![combined],
            captures: Vec::new(),
        });
        let written = self.fresh_value(win_sh);
        b_nodes.push(Node {
            op: Op::Select,
            operands: vec![all_valid, combined, old_slice],
            results: vec![written],
            captures: Vec::new(),
        });
        let next_acc = if into_rank == 0 {
            written
        } else {
            let mut dus_ops = Vec::with_capacity(2 + into_rank);
            dus_ops.push(b_acc);
            dus_ops.push(written);
            dus_ops.extend_from_slice(&pos_vals);
            let next = self.fresh_value(into_sh);
            b_nodes.push(Node { op: Op::DynamicUpdateSlice, operands: dus_ops, results: vec![next], captures: Vec::new() });
            next
        };
        let next_i = self.emit_s64_binary(Binary::Add, b_i, b_one, &mut b_nodes);
        let loop_body = self.bodies.len();
        self.bodies.push(Body { args: vec![b_i, b_acc], nodes: b_nodes, results: vec![next_i, next_acc] });

        let end_i = self.fresh_value(Shape::scalar(Element::S64));
        out.push(Node {
            op: Op::While { condition: cond_body, body: loop_body },
            operands: vec![zero_s64, into],
            results: vec![end_i, res],
            captures: Vec::new(),
        });
        Ok(out)
    }

    /// Collapses any repeated subscript label within a single einsum operand via diagonal `Op::Gather`
    /// (e.g. `"ii->"` trace or `"iij->ij"`), returning `(deduped_value, unique_labels)`.
    fn einsum_dedup_operand(
        &mut self,
        mut val: Value,
        mut labels: Vec<u8>,
        out: &mut Vec<Node>,
    ) -> Result<(Value, Vec<u8>), Error> {
        let mut dyn_axes: Vec<Option<Value>> = (0..self.values[val].dims.len())
            .map(|d| self.dim_sizes.get(&(val, d)).copied())
            .collect();
        loop {
            let Some((first, dup)) = (0..labels.len()).find_map(|i| {
                (i + 1..labels.len()).find(|&j| labels[j] == labels[i]).map(|j| (i, j))
            }) else {
                return Ok((val, labels));
            };
            let sh = self.values[val].clone();
            let extent = sh.dims[first];
            if sh.dims[dup] != extent {
                return invalid("einsum repeated subscript dimensions disagree");
            }
            let diag_sz = match (dyn_axes[first], dyn_axes[dup]) {
                (Some(a), Some(b)) if a == b => Some(a),
                (Some(a), Some(b)) => {
                    let a32 = self.ensure_s32(a, out);
                    let b32 = self.ensure_s32(b, out);
                    Some(self.emit_s32_binary(Binary::Minimum, a32, b32, out))
                }
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            // Gather diagonal `(first, dup)` into axis `first`, removing axis `dup`.
            let mut new_dims = sh.dims.clone();
            new_dims.remove(dup);
            let mut new_labels = labels.clone();
            new_labels.remove(dup);
            let mut new_dyn = dyn_axes.clone();
            new_dyn[first] = diag_sz;
            new_dyn.remove(dup);
            if extent == 0 || sh.count() == 0 {
                let empty = self.fresh_value(Shape { element: sh.element, dims: new_dims });
                self.val_dynamic[empty] = new_dyn.iter().map(Option::is_some).collect();
                for (od, opt_sz) in new_dyn.iter().enumerate() {
                    if let Some(sz) = *opt_sz {
                        self.dim_sizes.insert((empty, od), sz);
                    }
                }
                out.push(Node {
                    op: Op::Constant(Literal { bytes: Vec::new(), splat: false }),
                    operands: Vec::new(),
                    results: vec![empty],
                    captures: Vec::new(),
                });
                val = empty;
                labels = new_labels;
                dyn_axes = new_dyn;
                continue;
            }
            let iota = self.fresh_value(Shape { element: Element::S64, dims: vec![extent] });
            out.push(Node { op: Op::Iota { dim: 0 }, operands: Vec::new(), results: vec![iota], captures: Vec::new() });
            let col = self.fresh_value(Shape { element: Element::S64, dims: vec![extent, 1] });
            out.push(Node { op: Op::Reshape, operands: vec![iota], results: vec![col], captures: Vec::new() });
            let coords = self.fresh_value(Shape { element: Element::S64, dims: vec![extent, 2] });
            if let Some(dsz) = diag_sz {
                self.val_dynamic[coords][0] = true;
                self.dim_sizes.insert((coords, 0), dsz);
            }
            out.push(Node {
                op: Op::Concatenate { dim: 1 },
                operands: vec![col, col],
                results: vec![coords],
                captures: Vec::new(),
            });
            let mut from = Vec::with_capacity(sh.dims.len());
            for (d, &sz) in sh.dims.iter().enumerate() {
                if d == first {
                    from.push(Along { start: Some(0), at: None, size: 1 });
                } else if d == dup {
                    from.push(Along { start: Some(1), at: None, size: 1 });
                } else {
                    let out_d = if d < dup { d } else { d - 1 };
                    from.push(Along { start: None, at: Some(out_d), size: sz });
                }
            }
            let diag = self.fresh_value(Shape { element: sh.element, dims: new_dims });
            self.val_dynamic[diag] = new_dyn.iter().map(Option::is_some).collect();
            out.push(Node {
                op: Op::Gather(Gather { from, starts: vec![Some(first), None] }),
                operands: vec![val, coords],
                results: vec![diag],
                captures: Vec::new(),
            });
            val = diag;
            labels = new_labels;
            dyn_axes = new_dyn;
        }
    }

    /// Reduces `val` by `Binary::Add` over `reduce_dims`, returning `(reduced_val, remaining_labels)`.
    fn einsum_reduce_sum(
        &mut self,
        val: Value,
        labels: Vec<u8>,
        reduce_dims: Vec<usize>,
        out: &mut Vec<Node>,
    ) -> (Value, Vec<u8>) {
        if reduce_dims.is_empty() {
            return (val, labels);
        }
        let sh = self.values[val].clone();
        let kept_dims: Vec<u64> = sh
            .dims
            .iter()
            .enumerate()
            .filter(|(d, _)| !reduce_dims.contains(d))
            .map(|(_, &sz)| sz)
            .collect();
        let kept_labels: Vec<u8> = labels
            .into_iter()
            .enumerate()
            .filter(|(d, _)| !reduce_dims.contains(d))
            .map(|(_, c)| c)
            .collect();
        let a = self.fresh_value(Shape::scalar(sh.element));
        let b = self.fresh_value(Shape::scalar(sh.element));
        let sum = self.fresh_value(Shape::scalar(sh.element));
        let body = self.bodies.len();
        self.bodies.push(Body {
            args: vec![a, b],
            nodes: vec![Node { op: Op::Binary(Binary::Add), operands: vec![a, b], results: vec![sum], captures: Vec::new() }],
            results: vec![sum],
        });
        let init = self.fresh_value(Shape::scalar(sh.element));
        out.push(Node {
            op: Op::Constant(Literal { bytes: vec![0; sh.element.bytes()], splat: true }),
            operands: Vec::new(),
            results: vec![init],
            captures: Vec::new(),
        });
        let res = self.fresh_value(Shape { element: sh.element, dims: kept_dims });
        out.push(Node {
            op: Op::Reduce { dims: reduce_dims, body },
            operands: vec![val, init],
            results: vec![res],
            captures: Vec::new(),
        });
        (res, kept_labels)
    }

    /// Lowers `stablehlo.einsum` and `stablehlo.unary_einsum` into diagonal `Op::Gather` +
    /// `Op::Reduce(Add)` + `Op::Dot` + `Op::Transpose`.
    fn lower_einsum(&mut self, op: OpId, node: &Expression) -> Result<Vec<Node>, Error> {
        let raw_config = self.text(op, "einsum_config")?;
        let config: String = raw_config.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        let Some((lhs_all, out_str)) = config.split_once("->") else {
            return invalid("einsum_config must contain '->'");
        };
        let is_labels = |s: &str| s.bytes().all(|b| b.is_ascii_alphabetic());
        if !is_labels(out_str) {
            return invalid(format!("invalid einsum output subscripts `{out_str}`"));
        }
        let out_labels: Vec<u8> = out_str.bytes().collect();
        if (0..out_labels.len()).any(|i| out_labels[i + 1..].contains(&out_labels[i])) {
            return invalid("einsum output subscripts must be unique");
        }
        let [res] = node.results[..] else {
            return invalid("einsum requires 1 result");
        };
        let out_sh = self.values[res].clone();
        if !out_sh.element.is_number() || out_labels.len() != out_sh.dims.len() {
            return invalid("einsum result shape does not match subscripts");
        }
        let mut out = Vec::new();
        let (cur_val, cur_labels) = match node.operands[..] {
            [a] => {
                let in_str = lhs_all.strip_prefix(',').unwrap_or(lhs_all);
                if !is_labels(in_str) || in_str.len() != self.values[a].dims.len() {
                    return invalid(format!("invalid unary_einsum subscripts `{config}`"));
                }
                if self.values[a].element != out_sh.element {
                    return invalid("unary_einsum operand and result types differ");
                }
                let (a_val, a_labels) = self.einsum_dedup_operand(a, in_str.bytes().collect(), &mut out)?;
                let red: Vec<usize> = a_labels
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !out_labels.contains(c))
                    .map(|(d, _)| d)
                    .collect();
                self.einsum_reduce_sum(a_val, a_labels, red, &mut out)
            }
            [a, b] => {
                let Some((a_str, b_str)) = lhs_all.split_once(',') else {
                    return invalid(format!("invalid binary einsum subscripts `{config}`"));
                };
                if !is_labels(a_str)
                    || !is_labels(b_str)
                    || a_str.len() != self.values[a].dims.len()
                    || b_str.len() != self.values[b].dims.len()
                {
                    return invalid(format!("invalid binary einsum subscripts `{config}`"));
                }
                if !self.values[a].element.is_number() || !self.values[b].element.is_number() {
                    return invalid("einsum requires numeric operands");
                }
                let (a_val, a_labels) = self.einsum_dedup_operand(a, a_str.bytes().collect(), &mut out)?;
                let (b_val, b_labels) = self.einsum_dedup_operand(b, b_str.bytes().collect(), &mut out)?;
                let red_a: Vec<usize> = a_labels
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !b_labels.contains(c) && !out_labels.contains(c))
                    .map(|(d, _)| d)
                    .collect();
                let red_b: Vec<usize> = b_labels
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !a_labels.contains(c) && !out_labels.contains(c))
                    .map(|(d, _)| d)
                    .collect();
                let (a_val, a_labels) = self.einsum_reduce_sum(a_val, a_labels, red_a, &mut out);
                let (b_val, b_labels) = self.einsum_reduce_sum(b_val, b_labels, red_b, &mut out);
                let a_dims = self.values[a_val].dims.clone();
                let b_dims = self.values[b_val].dims.clone();
                let mut batch = Vec::new();
                let mut contract = Vec::new();
                let mut dot_labels = Vec::new();
                let mut dot_dims = Vec::new();
                for (i, &c) in a_labels.iter().enumerate() {
                    if let Some(j) = b_labels.iter().position(|&bc| bc == c) {
                        if a_dims[i] != b_dims[j] {
                            return invalid("einsum shared subscript dimensions disagree");
                        }
                        if out_labels.contains(&c) {
                            batch.push((i, j));
                            dot_labels.push(c);
                            dot_dims.push(a_dims[i]);
                        } else {
                            contract.push((i, j));
                        }
                    }
                }
                for (i, &c) in a_labels.iter().enumerate() {
                    if !b_labels.contains(&c) {
                        dot_labels.push(c);
                        dot_dims.push(a_dims[i]);
                    }
                }
                for (j, &c) in b_labels.iter().enumerate() {
                    if !a_labels.contains(&c) {
                        dot_labels.push(c);
                        dot_dims.push(b_dims[j]);
                    }
                }
                let dot_res = self.fresh_value(Shape { element: out_sh.element, dims: dot_dims });
                out.push(Node {
                    op: Op::Dot(Dot { batch, contract, accumulator: None, tf32: true }),
                    operands: vec![a_val, b_val],
                    results: vec![dot_res],
                    captures: Vec::new(),
                });
                (dot_res, dot_labels)
            }
            _ => return invalid("einsum requires 1 or 2 operands"),
        };
        if cur_labels.len() != out_labels.len() {
            return invalid("einsum output subscripts do not match surviving dimensions");
        }
        let mut perm = Vec::with_capacity(out_labels.len());
        for &c in &out_labels {
            let Some(pos) = cur_labels.iter().position(|&x| x == c) else {
                return invalid("einsum output subscript missing from operands");
            };
            perm.push(pos);
        }
        let cur_dims = self.values[cur_val].dims.clone();
        let expected_dims: Vec<u64> = perm.iter().map(|&p| cur_dims[p]).collect();
        if expected_dims != out_sh.dims {
            return invalid("einsum output shape does not match operand dimensions");
        }
        if perm.is_sorted() {
            out.push(Node { op: Op::Same, operands: vec![cur_val], results: vec![res], captures: Vec::new() });
        } else {
            let has_dyn = !self.value_dyn_dims(cur_val).is_empty()
                || self.val_dynamic.get(res).is_some_and(|f| f.iter().any(|&b| b))
                || node.operands.iter().any(|&v| !self.value_dyn_dims(v).is_empty());
            let op_t = if has_dyn {
                Op::Transpose { dims: perm }
            } else {
                Op::transpose(perm, &cur_dims)
            };
            out.push(Node {
                op: op_t,
                operands: vec![cur_val],
                results: vec![res],
                captures: Vec::new(),
            });
        }
        Ok(out)
    }
}

/// Within a dimension, a device's own manual axes must precede any auto-sharded axes.
fn manual_axes_valid(inputs: &[Sharding], outputs: &[Sharding], manual: &[Axis]) -> bool {
    let is_own = |axis: &Axis| manual.iter().any(|own| axis.is_in(*own));
    inputs
        .iter()
        .chain(outputs)
        .flat_map(|sharding| &sharding.dims)
        .all(|dim| dim.axes.is_sorted_by_key(|axis| !is_own(axis)))
}

/// Partition a reshape at common physical element boundaries. Size-one
/// axes that follow a boundary belong to the next contiguous group.
fn reshape_groups(input: &[u64], output: &[u64]) -> Vec<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    let (mut i, mut j) = (0, 0);
    let mut groups = Vec::new();
    while i < input.len() || j < output.len() {
        let (start, dest) = (i, j);
        let (mut a, mut b) = (1u64, 1u64);
        loop {
            if i < input.len() && (a <= b || j == output.len()) {
                a *= input[i];
                i += 1;
            } else if j < output.len() {
                b *= output[j];
                j += 1;
            } else {
                return groups;
            }
            if a == b && (i > start || i == input.len()) && (j > dest || j == output.len()) { break; }
        }
        groups.push((start..i, dest..j));
    }
    groups
}

/// Recursively lifts a scalar `Body` (inlining scalar `Op::Call` callees and broadcasting
/// captured outer scalars) onto `target_dims`, returning one lifted value per `body.results` entry.
/// Shared by `stablehlo.map` lowering and bounded-dynamic `Op::Reduce` post-init application.
#[allow(clippy::too_many_arguments)]
fn lift_scalar_body_values(
    values: &mut Vec<Shape>,
    bodies: &[Body],
    functions: &[Function],
    body: &Body,
    args: &[Value],
    target_dims: &[u64],
    scalar_bcasts: &mut HashMap<Value, Value>,
    visiting: &mut Vec<usize>,
    out: &mut Vec<Node>,
    on_fresh: &mut impl FnMut(Value, Option<Value>),
) -> Result<Option<Vec<Value>>, Error> {
    if body.args.len() != args.len() {
        return Ok(None);
    }
    let mut env: HashMap<Value, Value> = body.args.iter().copied().zip(args.iter().copied()).collect();
    let resolve = |values: &mut Vec<Shape>,
                   env: &HashMap<Value, Value>,
                   scalar_bcasts: &mut HashMap<Value, Value>,
                   v: Value,
                   out: &mut Vec<Node>,
                   on_fresh: &mut dyn FnMut(Value, Option<Value>)|
     -> Result<Option<Value>, Error> {
        if let Some(&mapped) = env.get(&v) {
            return Ok(Some(mapped));
        }
        if !values[v].dims.is_empty() {
            return Ok(None);
        }
        if target_dims.is_empty() {
            return Ok(Some(v));
        }
        if let Some(&bcast) = scalar_bcasts.get(&v) {
            return Ok(Some(bcast));
        }
        let shape = Shape { element: values[v].element, dims: target_dims.to_vec() };
        shape.check()?;
        values.push(shape);
        let fresh = values.len() - 1;
        on_fresh(fresh, None);
        out.push(Node {
            op: Op::Broadcast { dims: Vec::new() },
            operands: vec![v],
            results: vec![fresh],
            captures: Vec::new(),
        });
        scalar_bcasts.insert(v, fresh);
        Ok(Some(fresh))
    };
    let count: u64 = target_dims.iter().product();
    for node in &body.nodes {
        if let Op::Call { function } = node.op {
            let mut call_args = Vec::with_capacity(node.operands.len());
            for &op_v in &node.operands {
                let Some(mapped) = resolve(values, &env, scalar_bcasts, op_v, out, on_fresh)? else {
                    return Ok(None);
                };
                call_args.push(mapped);
            }
            let callee = functions[function].body;
            if visiting.contains(&callee) {
                return Ok(None);
            }
            visiting.push(callee);
            let lifted = lift_scalar_body_values(
                values,
                bodies,
                functions,
                &bodies[callee],
                &call_args,
                target_dims,
                scalar_bcasts,
                visiting,
                out,
                on_fresh,
            )?;
            visiting.pop();
            let Some(callee_res) = lifted else {
                return Ok(None);
            };
            if callee_res.len() != node.results.len() {
                return Ok(None);
            }
            for (&old_r, lifted_r) in node.results.iter().zip(callee_res) {
                env.insert(old_r, lifted_r);
            }
            continue;
        }
        if !node.results.iter().all(|&r| values[r].dims.is_empty()) {
            return Ok(None);
        }
        let mut operands = Vec::with_capacity(node.operands.len());
        for &op_v in &node.operands {
            let Some(mapped) = resolve(values, &env, scalar_bcasts, op_v, out, on_fresh)? else {
                return Ok(None);
            };
            operands.push(mapped);
        }
        let lifted_op = match &node.op {
            Op::Constant(lit) => {
                let lifted = if count == 0 {
                    Literal { bytes: Vec::new(), splat: false }
                } else {
                    Literal { bytes: lit.bytes.clone(), splat: true }
                };
                Op::Constant(lifted)
            }
            Op::Reshape | Op::Broadcast { .. } => Op::Same,
            op if op.is_scalar_elementwise() => op.clone(),
            _ => return Ok(None),
        };
        let mut results = Vec::with_capacity(node.results.len());
        for &old_r in &node.results {
            let shape = Shape { element: values[old_r].element, dims: target_dims.to_vec() };
            shape.check()?;
            values.push(shape);
            let fresh = values.len() - 1;
            on_fresh(fresh, Some(old_r));
            env.insert(old_r, fresh);
            results.push(fresh);
        }
        out.push(Node { op: lifted_op, operands, results, captures: Vec::new() });
    }
    let mut out_results = Vec::with_capacity(body.results.len());
    for &ret in &body.results {
        let Some(mapped) = resolve(values, &env, scalar_bcasts, ret, out, on_fresh)? else {
            return Ok(None);
        };
        out_results.push(mapped);
    }
    Ok(Some(out_results))
}

/// Lowers all `stablehlo.map` operations in `body_idx` after every inner `map` body, called
/// function, and round-trip manual in inner bodies has already been resolved.
fn lower_maps_in_body(
    program: &mut Program,
    body_idx: usize,
    copier: &mut Option<crate::flat::Copier>,
) -> Result<(), Error> {
    if !program.bodies[body_idx].nodes.iter().any(|n| n.op.map_body().is_some()) {
        return Ok(());
    }
    let old = std::mem::take(&mut program.bodies[body_idx].nodes);
    let mut next = Vec::with_capacity(old.len());
    for node in old {
        let Some(map_body) = node.op.map_body() else {
            next.push(node);
            continue;
        };
        let map_res = node.results[0];
        let target_dims = program.values[map_res].dims.clone();
        let no_fusion = program.no_fusion.contains(&map_res);
        let origin = program
            .origins
            .get(&map_res)
            .cloned()
            .map(|o| Origin { name: o.name, source: o.source, names: Vec::new() })
            .filter(|o| *o != Origin::default());
        if target_dims.is_empty() {
            let c = copier.get_or_insert_with(|| crate::flat::Copier::new(program));
            let src_args = program.bodies[map_body].args.clone();
            let src_nodes = program.bodies[map_body].nodes.clone();
            let src_ret = program.bodies[map_body].results[0];
            let names: HashMap<Value, Value> = src_args.into_iter().zip(node.operands.iter().copied()).collect();
            let copied = c.copy(program, &src_nodes, names);
            let mapped_ret = copied.names.get(&src_ret).copied().unwrap_or(src_ret);
            if no_fusion {
                for inner in &copied.nodes {
                    program.no_fusion.extend(inner.results.iter().copied());
                }
            }
            next.extend(copied.nodes);
            next.push(Node { op: Op::Same, operands: vec![mapped_ret], results: vec![map_res], captures: Vec::new() });
        } else {
            let mut lifted = Vec::new();
            let mut scalar_bcasts = HashMap::new();
            let mut visiting = vec![map_body];
            let origins = &mut program.origins;
            let no_fusions = &mut program.no_fusion;
            let before = program.values.len();
            let lifted_res = if program.bodies[map_body].results.len() == 1 {
                lift_scalar_body_values(
                    &mut program.values,
                    &program.bodies,
                    &program.functions,
                    &program.bodies[map_body],
                    &node.operands,
                    &target_dims,
                    &mut scalar_bcasts,
                    &mut visiting,
                    &mut lifted,
                    &mut |fresh, old_r| {
                        if let Some(o) = origin.as_ref() {
                            origins.entry(fresh).or_insert_with(|| o.clone());
                        }
                        if no_fusion || old_r.is_some_and(|r| no_fusions.contains(&r)) {
                            no_fusions.insert(fresh);
                        }
                    },
                )?
            } else {
                None
            };
            if let Some(mapped_rets) = lifted_res
                && mapped_rets.len() == 1
            {
                next.extend(lifted);
                next.push(Node {
                    op: Op::Same,
                    operands: vec![mapped_rets[0]],
                    results: vec![map_res],
                    captures: Vec::new(),
                });
            } else {
                for value in before..program.values.len() {
                    origins.remove(&value);
                    no_fusions.remove(&value);
                }
                program.values.truncate(before);
                let body = program.bodies[map_body].clone();
                let [ret] = body.results[..] else { return invalid("map region must return a scalar") };
                if body.args.len() != node.operands.len() { return invalid("map arity mismatch") }
                let args: Vec<_> = body.args.iter().map(|&a| {
                    let index = program.values.len();
                    program.values.push(program.values[a].clone());
                    index
                }).collect();
                let names = body.args.into_iter().zip(args.iter().copied()).collect();
                let copied = copier.get_or_insert_with(|| crate::flat::Copier::new(program))
                    .copy(program, &body.nodes, names);
                let ret = copied.names.get(&ret).copied().unwrap_or(ret);
                let mut maker = crate::composed::Maker {
                    values: &mut program.values, bodies: &mut program.bodies, nodes: Vec::new(),
                };
                maker.map_scalars(&node.operands, map_res, &args, copied.nodes, ret);
                next.extend(maker.nodes);
                if no_fusion { program.no_fusion.extend(before..program.values.len()); }
            }
        }
    }
    program.bodies[body_idx].nodes = next;
    Ok(())
}

/// Verifies that no node in `body_idx` reads a value defined by the same or a later node in `body_idx`.
fn verify_body_ssa(program: &Program, body_idx: usize) -> Result<(), Error> {
    let body = &program.bodies[body_idx];
    let body_defs: HashSet<Value> = body.nodes.iter().flat_map(|n| n.results.iter().copied()).collect();
    let mut seen: HashSet<Value> = body.args.iter().copied().collect();
    for node in &body.nodes {
        for &op_v in &node.operands {
            if body_defs.contains(&op_v) && !seen.contains(&op_v) {
                return Err(Error::internal(format!(
                    "SSA forward reference to value {op_v} in body {body_idx}"
                )));
            }
        }
        seen.extend(node.results.iter().copied());
    }
    Ok(())
}

/// Lowers matched same-body device-to-device `stablehlo.send`/`stablehlo.recv` pairs into
/// token-linked `Op::Exchange(Kind::Permute)` + `Op::After` nodes while preserving nested-capture,
/// fence, and token ordering invariants.
fn lower_device_transfers(
    program: &mut Program,
    manuals: &mut RoundtripManuals,
) -> Result<(), Error> {
    let mut sends_by_ch: HashMap<i64, Vec<(usize, usize)>> = HashMap::new();
    let mut recvs_by_ch: HashMap<i64, Vec<(usize, usize)>> = HashMap::new();
    for (b, body) in program.bodies.iter().enumerate() {
        for (i, op) in body.nodes.iter().enumerate() {
            if let Op::Region(region) = &op.op && let Region::Device(info) = region.as_ref() {
                let channel = if info.is_send { &mut sends_by_ch } else { &mut recvs_by_ch };
                channel.entry(info.channel_id).or_default().push((b, i));
            }
        }
    }
    fn transfer(node: &Node) -> &DeviceTransferInfo {
        if let Op::Region(region) = &node.op && let Region::Device(info) = region.as_ref() {
            return info;
        }
        unreachable!("channel collected from a device transfer")
    }
    let mut by_body: BTreeMap<usize, Vec<(i64, usize, usize)>> = BTreeMap::new();
    for (ch, sends) in &sends_by_ch {
        let Some(recvs) = recvs_by_ch.get(ch) else {
            continue;
        };
        if sends.len() == 1 && recvs.len() == 1 && sends[0].0 == recvs[0].0 {
            by_body.entry(sends[0].0).or_default().push((*ch, sends[0].1, recvs[0].1));
        }
    }
    fn is_body_fence(op: &Op) -> bool {
        matches!(
            op,
            Op::Exchange(_)
                | Op::Send { .. }
                | Op::Recv { .. }
                | Op::CustomCall(_)
                | Op::While { .. }
                | Op::Case { .. }
                | Op::Call { .. }
                | Op::Manual { .. }
                | Op::Barrier
                | Op::Region(_)
                | Op::Unknown(_)
        )
    }
    /// True when `node` (or any nested body reachable from it, including unlowered `map` bodies,
    /// before `find_captures` runs) references any value in `set`.
    fn node_uses_any(
        program: &Program,
        node: &Node,
        set: &HashSet<Value>,
    ) -> bool {
        if node.operands.iter().any(|o| set.contains(o)) {
            return true;
        }
        let mut stack: Vec<usize> = node.op.bodies();
        let mut seen = HashSet::new();
        while let Some(b) = stack.pop() {
            if !seen.insert(b) {
                continue;
            }
            let body = &program.bodies[b];
            if body.results.iter().any(|v| set.contains(v)) {
                return true;
            }
            for inner in &body.nodes {
                if inner.operands.iter().any(|o| set.contains(o)) {
                    return true;
                }
                stack.extend(inner.op.bodies());
            }
        }
        false
    }
    fn after_tokens(tokens: &[Value], result: Value) -> Node {
        let mut unique = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            if !unique.contains(&tok) {
                unique.push(tok);
            }
        }
        Node { op: Op::After, operands: unique, results: vec![result], captures: Vec::new() }
    }
    fn join_token(program: &mut Program, a: Value, b: Value, out: &mut Vec<Node>) -> Value {
        if a == b {
            return a;
        }
        let joined = crate::flat::value(program, Shape::token());
        out.push(after_tokens(&[a, b], joined));
        joined
    }
    fn rename_in_node(program: &mut Program, node: &mut Node, from: Value, to: Value) {
        for op_v in &mut node.operands {
            if *op_v == from { *op_v = to; }
        }
        rename(program, &node.op.bodies(), &HashMap::from([(from, to)]));
    }
    enum Placement {
        Send,
        Recv { send_tok_used_mid: bool, tainted_mid_tokens: Vec<Value> },
        SendAfterRecv,
    }
    for (body_idx, pairs) in by_body {
        let mut valid_pairs = Vec::with_capacity(pairs.len());
        {
            let nodes = &program.bodies[body_idx].nodes;
            for (ch, s_idx, r_idx) in pairs {
                let s_info = transfer(&nodes[s_idx]);
                let r_info = transfer(&nodes[r_idx]);
                if s_info.pairs != r_info.pairs || s_info.groups != r_info.groups {
                    return invalid(format!(
                        "stablehlo.send and stablehlo.recv source_target_pairs differ on channel {ch}"
                    ));
                }
                let send_data = &nodes[s_idx].operands[..nodes[s_idx].operands.len() - 1];
                let recv_data = &nodes[r_idx].results[..nodes[r_idx].results.len() - 1];
                if send_data.len() != recv_data.len()
                    || send_data
                        .iter()
                        .zip(recv_data)
                        .any(|(&a, &b)| program.values[a] != program.values[b])
                {
                    return invalid(format!(
                        "stablehlo.send and stablehlo.recv tensor shapes differ on channel {ch}"
                    ));
                }
                valid_pairs.push((ch, s_idx, r_idx));
            }
        }
        // Iteratively determine the largest set of lowerable pairs whose fence, nested-capture,
        // and token ordering remain exact.
        let mut active: Vec<(i64, usize, usize)> = valid_pairs;
        let placements: Vec<(i64, usize, usize, Placement)> = loop {
            let active_nodes: HashSet<usize> = active.iter().flat_map(|&(_, s, r)| [s, r]).collect();
            let mut kept = Vec::with_capacity(active.len());
            let mut resolved = Vec::with_capacity(active.len());
            let nodes = &program.bodies[body_idx].nodes;
            for &(ch, s_idx, r_idx) in &active {
                let placement = if s_idx < r_idx {
                    let has_mid_fence = (s_idx + 1..r_idx).any(|i| is_body_fence(&nodes[i].op));
                    // Backward closure of `recv_tok_in` inside `(s_idx, r_idx)`.
                    let mut need_recv = HashSet::from([nodes[r_idx].operands[0]]);
                    let mut has_mid_recv_dep = false;
                    for i in (s_idx + 1..r_idx).rev() {
                        if nodes[i].results.iter().any(|r| need_recv.contains(r)) {
                            has_mid_recv_dep = true;
                            need_recv.extend(nodes[i].operands.iter().copied());
                        }
                    }
                    // Forward closure of `send_tok_out` inside `(s_idx, r_idx)`, including nested
                    // `While`/`Case`/`Manual`/`map` captures before `find_captures` runs.
                    let mut tainted = HashSet::from([nodes[s_idx].results[0]]);
                    let mut tainted_mid_tokens = vec![nodes[s_idx].results[0]];
                    let mut send_tok_used_mid = false;
                    let mut blocked_at_recv = false;
                    for (i, mid) in nodes.iter().enumerate().take(r_idx).skip(s_idx + 1) {
                        if node_uses_any(program, mid, &tainted) {
                            send_tok_used_mid = true;
                            if is_body_fence(&mid.op) && !active_nodes.contains(&i) {
                                blocked_at_recv = true;
                                break;
                            }
                            for &r in &mid.results {
                                if tainted.insert(r) && program.values[r] == Shape::token() {
                                    tainted_mid_tokens.push(r);
                                }
                            }
                        }
                    }
                    if !has_mid_fence && !has_mid_recv_dep {
                        Some(Placement::Send)
                    } else if !blocked_at_recv {
                        Some(Placement::Recv { send_tok_used_mid, tainted_mid_tokens })
                    } else {
                        None
                    }
                } else {
                    let has_mid_fence = (r_idx + 1..s_idx).any(|i| is_body_fence(&nodes[i].op));
                    let recv_outs: HashSet<Value> = nodes[r_idx].results.iter().copied().collect();
                    let used_before_send = (r_idx + 1..=s_idx)
                        .any(|i| node_uses_any(program, &nodes[i], &recv_outs));
                    (!has_mid_fence && !used_before_send).then_some(Placement::SendAfterRecv)
                };
                if let Some(p) = placement {
                    kept.push((ch, s_idx, r_idx));
                    resolved.push((ch, s_idx, r_idx, p));
                }
            }
            if kept.len() == active.len() {
                break resolved;
            }
            active = kept;
        };
        let mut placements = placements;
        if placements.is_empty() {
            continue;
        }
        // Sort by ascending exchange emission index so transitive token rewrites compose in
        // strict program order (every `after_r < pos` is already recorded before any `pos` emits).
        let emit_site = |s_idx: usize, r_idx: usize, p: &Placement| match p {
            Placement::Send | Placement::SendAfterRecv => s_idx,
            Placement::Recv { .. } => r_idx,
        };
        placements.sort_by_key(|(_, s, r, p)| (emit_site(*s, *r, p), *s, *r));

        let active_nodes: HashSet<usize> = placements.iter().flat_map(|&(_, s, r, _)| [s, r]).collect();
        let mut token_def_idx: HashMap<Value, usize> = HashMap::new();
        {
            let nodes = &program.bodies[body_idx].nodes;
            for (i, node) in nodes.iter().enumerate() {
                if !active_nodes.contains(&i) {
                    for &r in &node.results {
                        if program.values[r] == Shape::token() {
                            token_def_idx.insert(r, i);
                        }
                    }
                }
            }
            for (_, s_idx, r_idx, placement) in &placements {
                let send_tok_out = nodes[*s_idx].results[0];
                let recv_tok_out = *nodes[*r_idx].results.last().expect("recv token");
                match placement {
                    Placement::Send | Placement::Recv { send_tok_used_mid: true, .. } => {
                        token_def_idx.insert(send_tok_out, *s_idx);
                        token_def_idx.insert(recv_tok_out, *r_idx);
                    }
                    Placement::Recv { send_tok_used_mid: false, .. } => {
                        token_def_idx.insert(send_tok_out, *r_idx);
                        token_def_idx.insert(recv_tok_out, *r_idx);
                    }
                    Placement::SendAfterRecv => {
                        token_def_idx.insert(send_tok_out, *s_idx);
                        token_def_idx.insert(recv_tok_out, *s_idx);
                    }
                }
            }
        }

        let apply_renames_before = |mut val: Value, at_idx: usize, post_renames: &[(usize, Value, Value)]| -> Value {
            for &(after_r, from, to) in post_renames {
                if at_idx > after_r && val == from {
                    val = to;
                }
            }
            val
        };

        let mut emit_at: HashMap<usize, Vec<Node>> = HashMap::new();
        let mut post_renames: Vec<(usize, Value, Value)> = Vec::new();
        for (_, s_idx, r_idx, placement) in placements {
            let s_info = transfer(&program.bodies[body_idx].nodes[s_idx]).clone();
            let (send_data, raw_send_tok_in, send_tok_out, raw_recv_tok_in, recv_data, recv_tok_out) = {
                let nodes = &program.bodies[body_idx].nodes;
                let send_node = &nodes[s_idx];
                let recv_node = &nodes[r_idx];
                (
                    send_node.operands[..send_node.operands.len() - 1].to_vec(),
                    *send_node.operands.last().expect("send token"),
                    send_node.results[0],
                    recv_node.operands[0],
                    recv_node.results[..recv_node.results.len() - 1].to_vec(),
                    *recv_node.results.last().expect("recv token"),
                )
            };
            // Always carry a real token pair `(tok_pre, tok_post)` through `Op::Exchange` so:
            // (a) a recv whose data is unused but whose token feeds a host callback keeps the
            //     exchange live in `Frame::drop_unused`, and
            // (b) two identical permutations separated by a host token fence never coalesce in
            //     `Frame::join`.
            let make_exchange = |mut ops: Vec<Value>, tok_in: Value, mut ress: Vec<Value>, tok_out: Value| {
                ops.push(tok_in);
                ress.push(tok_out);
                Node {
                    op: Op::Exchange(Exchange {
                        kind: Kind::Permute(s_info.pairs.clone()),
                        groups: s_info.groups.clone(),
                    }),
                    operands: ops,
                    results: ress,
                    captures: Vec::new(),
                }
            };
            match placement {
                Placement::Send => {
                    let send_tok_in = apply_renames_before(raw_send_tok_in, s_idx, &post_renames);
                    let recv_tok_in = apply_renames_before(raw_recv_tok_in, s_idx, &post_renames);
                    let mut at_send = Vec::with_capacity(2);
                    let tok_pre = if raw_recv_tok_in == send_tok_out {
                        send_tok_in
                    } else {
                        join_token(program, send_tok_in, recv_tok_in, &mut at_send)
                    };
                    at_send.push(make_exchange(send_data, tok_pre, recv_data, send_tok_out));
                    emit_at.insert(s_idx, at_send);
                    emit_at.insert(r_idx, vec![after_tokens(&[send_tok_out], recv_tok_out)]);
                }
                Placement::Recv { send_tok_used_mid, tainted_mid_tokens } => {
                    let send_tok_in_at_s = apply_renames_before(raw_send_tok_in, s_idx, &post_renames);
                    let send_tok_in_at_r = apply_renames_before(raw_send_tok_in, r_idx, &post_renames);
                    let recv_tok_in_at_r = apply_renames_before(raw_recv_tok_in, r_idx, &post_renames);
                    let mut at_recv = Vec::with_capacity(3 + tainted_mid_tokens.len());
                    let tok_pre = if !send_tok_used_mid && raw_recv_tok_in == send_tok_out {
                        send_tok_in_at_r
                    } else {
                        join_token(program, send_tok_in_at_r, recv_tok_in_at_r, &mut at_recv)
                    };
                    at_recv.push(make_exchange(send_data, tok_pre, recv_data, recv_tok_out));
                    if send_tok_used_mid {
                        emit_at.insert(s_idx, vec![after_tokens(&[send_tok_in_at_s], send_tok_out)]);
                        // Preserve the full transitive mid-span token frontier (including inner
                        // pairs whose token is defined strictly before `r_idx`) so downstream
                        // host callbacks keep this Exchange alive and ordered before them.
                        let mut seen_cur = HashSet::new();
                        for mid_tok in tainted_mid_tokens {
                            if token_def_idx.get(&mid_tok).copied().is_none_or(|def| def >= r_idx) {
                                continue;
                            }
                            let cur_tok = apply_renames_before(mid_tok, r_idx, &post_renames);
                            if !seen_cur.insert(cur_tok) {
                                continue;
                            }
                            let post_tok = crate::flat::value(program, Shape::token());
                            at_recv.push(after_tokens(&[recv_tok_out, cur_tok], post_tok));
                            post_renames.push((r_idx, cur_tok, post_tok));
                        }
                    } else {
                        emit_at.insert(s_idx, Vec::new());
                        at_recv.push(after_tokens(&[recv_tok_out], send_tok_out));
                    }
                    emit_at.insert(r_idx, at_recv);
                }
                Placement::SendAfterRecv => {
                    let send_tok_in = apply_renames_before(raw_send_tok_in, s_idx, &post_renames);
                    let recv_tok_in = apply_renames_before(raw_recv_tok_in, s_idx, &post_renames);
                    emit_at.insert(r_idx, Vec::new());
                    let mut at_send = Vec::with_capacity(3);
                    let tok_pre = join_token(program, send_tok_in, recv_tok_in, &mut at_send);
                    at_send.push(make_exchange(send_data, tok_pre, recv_data, send_tok_out));
                    at_send.push(after_tokens(&[send_tok_out], recv_tok_out));
                    emit_at.insert(s_idx, at_send);
                }
            }
        }
        let old = std::mem::take(&mut program.bodies[body_idx].nodes);
        let mut next = Vec::with_capacity(old.len() + emit_at.len());
        let mut old_to_new: Vec<Option<usize>> = vec![None; old.len()];
        for (idx, mut node) in old.into_iter().enumerate() {
            if let Some(repls) = emit_at.remove(&idx) {
                next.extend(repls);
            } else {
                for &(after_r, from, to) in &post_renames {
                    if idx > after_r {
                        rename_in_node(program, &mut node, from, to);
                    }
                }
                old_to_new[idx] = Some(next.len());
                next.push(node);
            }
        }
        for &(_, from, to) in &post_renames {
            for res in &mut program.bodies[body_idx].results {
                if *res == from {
                    *res = to;
                }
            }
        }
        program.bodies[body_idx].nodes = next;
        verify_body_ssa(program, body_idx)?;
        manuals.remap_body(body_idx, &old_to_new);
    }
    Ok(())
}

/// Reconstructs Shardy round-trip `Op::Manual` nodes and lowers `stablehlo.map` regions in a
/// single bottom-up topological pass so every callee
/// and inner `map` body is fully lowered before any enclosing caller clones or copies it.
fn recover_manuals_and_lower_maps(
    program: &mut Program,
    meshes: &Meshes,
    module: &Module,
    manuals: &RoundtripManuals,
) -> Result<(), Error> {
    if manuals.g2l.is_empty() && manuals.l2g.is_empty() && manuals.call_axes.is_empty()
        && !program.bodies.iter().flat_map(|b| &b.nodes).any(|node| node.op.map_body().is_some())
    {
        return Ok(());
    }
    // Validate call and map edges before expanding/cloning any body, and walk inner bodies
    // before enclosing callers so nested round-trip manuals (including inside 0-D `map` bodies
    // or shared callees) are reconstructed before any caller copies them.
    let order = check_calls(program)?;
    let mut use_counts: HashMap<Value, usize> = HashMap::new();
    let mut const_literals: HashMap<Value, Literal> = HashMap::new();
    let mut same_src: HashMap<Value, Value> = HashMap::new();
    for body in &program.bodies {
        for node in &body.nodes {
            for &v in node.operands.iter().chain(&node.captures) {
                *use_counts.entry(v).or_insert(0) += 1;
            }
            match (&node.op, &node.results[..]) {
                (Op::Constant(lit), &[res]) => {
                    const_literals.insert(res, lit.clone());
                }
                (Op::Same, _) => {
                    for (&src, &dst) in node.operands.iter().zip(&node.results) {
                        same_src.insert(dst, src);
                    }
                }
                _ => {}
            }
        }
        for &v in &body.results {
            *use_counts.entry(v).or_insert(0) += 1;
        }
    }
    let local_const = |program: &Program, mut v: Value| -> Option<Literal> {
        // A token carries ordering even though it has no payload.
        if program.values[v].count() == 0 && program.values[v] != Shape::token() {
            return Some(Literal { bytes: Vec::new(), splat: false });
        }
        for _ in 0..=same_src.len() {
            if let Some(lit) = const_literals.get(&v) {
                return Some(lit.clone());
            }
            let Some(&prev) = same_src.get(&v) else { break };
            v = prev;
        }
        None
    };
    // Count how many non-rewritten sites reference each body so single-use manual bodies can be
    // moved directly while shared bodies are cloned with fresh SSA IDs.
    let mut claimed_bodies: HashSet<usize> = HashSet::new();
    let mut call_refs: HashMap<usize, usize> = HashMap::new();
    for body in &program.bodies {
        for node in &body.nodes {
            if let Op::Call { function } = node.op {
                *call_refs.entry(program.functions[function].body).or_insert(0) += 1;
            }
        }
    }
    let mut copier: Option<crate::flat::Copier> = None;
    for body_idx in order.into_iter().rev() {
        let node_count = program.bodies[body_idx].nodes.len();
        let mut def_at: HashMap<Value, usize> = HashMap::with_capacity(node_count);
        let mut single_consumer: HashMap<Value, usize> = HashMap::with_capacity(node_count);
        let mut unique_consumer: HashMap<Value, usize> = HashMap::with_capacity(node_count);
        for (nth, node) in program.bodies[body_idx].nodes.iter().enumerate() {
            for &r in &node.results {
                def_at.insert(r, nth);
            }
            for &op_v in &node.operands {
                let total_uses = use_counts.get(&op_v).copied().unwrap_or(0);
                if total_uses == 1 {
                    single_consumer.insert(op_v, nth);
                    unique_consumer.insert(op_v, nth);
                } else if total_uses > 1
                    && node.operands.iter().filter(|&&o| o == op_v).count() == total_uses
                {
                    unique_consumer.insert(op_v, nth);
                }
            }
        }
        let mut removed: HashSet<usize> = HashSet::new();
        let mut peeled_lanes: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut replacements: HashMap<usize, Node> = HashMap::new();
        for call_idx in 0..node_count {
            if removed.contains(&call_idx) {
                continue;
            }
            let Op::Call { function } = program.bodies[body_idx].nodes[call_idx].op else {
                continue;
            };
            let call_operands = program.bodies[body_idx].nodes[call_idx].operands.clone();
            let call_results = program.bodies[body_idx].nodes[call_idx].results.clone();
            // Trace operands backward through positional single-use `Op::Same` lanes (e.g.
            // variadic VHLO conversion casts) to at most one `GlobalToLocalShape` producer,
            // allowing zero-element or constant-folded lanes to bypass `g2l` and dead `g2l`
            // results (`use_counts == 0`) to be dropped.
            enum ArgOrigin {
                G2l(usize),
                LocalConst(Value, Literal),
            }
            let mut g2l_idx: Option<usize> = None;
            let mut g2l_lanes: Vec<(usize, usize)> = Vec::new();
            let mut arg_origins: Vec<ArgOrigin> = Vec::with_capacity(call_operands.len());
            let mut g2l_ok = true;
            if !call_operands.is_empty() {
                let mut traced = Vec::with_capacity(call_operands.len());
                let mut per_arg_lanes: Vec<Vec<(usize, usize)>> = Vec::with_capacity(call_operands.len());
                for &arg in &call_operands {
                    let mut cur = arg;
                    let mut lanes = Vec::new();
                    while let Some(&n_idx) = def_at.get(&cur) {
                        let node = &program.bodies[body_idx].nodes[n_idx];
                        if !removed.contains(&n_idx)
                            && use_counts.get(&cur).copied() == Some(1)
                            && matches!(node.op, Op::Same)
                            && let Some(slot) = node.results.iter().position(|&r| r == cur)
                            && !peeled_lanes.get(&n_idx).is_some_and(|s| s.contains(&slot))
                        {
                            lanes.push((n_idx, slot));
                            cur = node.operands[slot];
                        } else {
                            break;
                        }
                    }
                    traced.push(cur);
                    per_arg_lanes.push(lanes);
                }
                for &v in &traced {
                    if let Some(&cand) = def_at.get(&v)
                        && !removed.contains(&cand)
                        && manuals.g2l.contains_key(&(body_idx, cand))
                    {
                        match g2l_idx {
                            None => g2l_idx = Some(cand),
                            Some(prev) if prev == cand => {}
                            Some(_) => {
                                g2l_ok = false;
                                break;
                            }
                        }
                    }
                }
                if g2l_ok {
                    if let Some(cand) = g2l_idx {
                        let g2l_results = &program.bodies[body_idx].nodes[cand].results;
                        let mut matched_slots: HashMap<usize, usize> = HashMap::new();
                        for (v, lanes) in traced.iter().copied().zip(per_arg_lanes) {
                            if let Some(slot) = g2l_results.iter().position(|&r| r == v) {
                                *matched_slots.entry(slot).or_insert(0) += 1;
                                g2l_lanes.extend(lanes);
                                arg_origins.push(ArgOrigin::G2l(slot));
                            } else if let Some(lit) = local_const(program, v) {
                                arg_origins.push(ArgOrigin::LocalConst(v, lit));
                            } else {
                                g2l_ok = false;
                                break;
                            }
                        }
                        if g2l_ok {
                            for (slot, &r) in g2l_results.iter().enumerate() {
                                let uses = use_counts.get(&r).copied().unwrap_or(0);
                                let expected = matched_slots.get(&slot).copied().unwrap_or(0);
                                if uses != expected {
                                    g2l_ok = false;
                                    break;
                                }
                            }
                        }
                    } else {
                        for &v in &traced {
                            if let Some(lit) = local_const(program, v) {
                                arg_origins.push(ArgOrigin::LocalConst(v, lit));
                            } else {
                                g2l_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            // Trace results forward through positional single-use `Op::Same` lanes to at most one
            // `LocalToGlobalShape` consumer, allowing zero-element/constant-folded `l2g` operands
            // and unused dead `func.call` results.
            let mut l2g_idx: Option<usize> = None;
            let mut l2g_lanes: Vec<(usize, usize)> = Vec::new();
            let mut l2g_ok = true;
            let mut res_traced: Vec<Value> = Vec::with_capacity(call_results.len());
            if !call_results.is_empty() {
                let mut per_res_lanes: Vec<Vec<(usize, usize)>> = Vec::with_capacity(call_results.len());
                for &res in &call_results {
                    let mut cur = res;
                    let mut lanes = Vec::new();
                    while let Some(&c_idx) = single_consumer.get(&cur) {
                        let node = &program.bodies[body_idx].nodes[c_idx];
                        if !removed.contains(&c_idx)
                            && matches!(node.op, Op::Same)
                            && let Some(slot) = node.operands.iter().position(|&o| o == cur)
                            && !peeled_lanes.get(&c_idx).is_some_and(|s| s.contains(&slot))
                        {
                            let next_v = node.results[slot];
                            if use_counts.get(&next_v).copied() != Some(1) {
                                break;
                            }
                            lanes.push((c_idx, slot));
                            cur = next_v;
                        } else {
                            break;
                        }
                    }
                    res_traced.push(cur);
                    per_res_lanes.push(lanes);
                }
                for &v in &res_traced {
                    if let Some(&cand) = unique_consumer.get(&v)
                        && !removed.contains(&cand)
                        && manuals.l2g.contains_key(&(body_idx, cand))
                    {
                        match l2g_idx {
                            None => l2g_idx = Some(cand),
                            Some(prev) if prev == cand => {}
                            Some(_) => {
                                l2g_ok = false;
                                break;
                            }
                        }
                    }
                }
                if l2g_ok {
                    if let Some(cand) = l2g_idx {
                        let l2g_operands = &program.bodies[body_idx].nodes[cand].operands;
                        let mut matched_res = HashSet::new();
                        for (k, (&v, lanes)) in res_traced.iter().zip(per_res_lanes).enumerate() {
                            if l2g_operands.contains(&v) {
                                let l2g_uses = l2g_operands.iter().filter(|&&o| o == v).count();
                                if use_counts.get(&v).copied() != Some(l2g_uses) {
                                    l2g_ok = false;
                                    break;
                                }
                                matched_res.insert(k);
                                l2g_lanes.extend(lanes);
                            } else if use_counts.get(&call_results[k]).copied().unwrap_or(0) != 0 {
                                l2g_ok = false;
                                break;
                            }
                        }
                        if l2g_ok {
                            for &op_v in l2g_operands {
                                let from_call = res_traced
                                    .iter()
                                    .enumerate()
                                    .any(|(k, &rv)| matched_res.contains(&k) && rv == op_v);
                                if !from_call && local_const(program, op_v).is_none() {
                                    l2g_ok = false;
                                    break;
                                }
                            }
                        }
                    } else if call_results.iter().any(|r| use_counts.get(r).copied().unwrap_or(0) != 0) {
                        l2g_ok = false;
                    }
                }
            }
            let call_axes = manuals.call_axes.get(&(body_idx, call_idx));
            if !g2l_ok || !l2g_ok || (g2l_idx.is_none() && l2g_idx.is_none() && call_axes.is_none()) {
                continue;
            }
            let g2l_meta = g2l_idx.and_then(|i| manuals.g2l.get(&(body_idx, i)));
            let l2g_meta = l2g_idx.and_then(|i| manuals.l2g.get(&(body_idx, i)));
            let mut full_global_ins = g2l_idx
                .map(|i| program.bodies[body_idx].nodes[i].operands.clone())
                .unwrap_or_default();
            let global_outs = l2g_idx
                .map(|i| program.bodies[body_idx].nodes[i].results.clone())
                .unwrap_or_default();
            let mut wrapper_constrains: Vec<usize> = Vec::new();
            let (full_inputs, in_mesh) = match g2l_meta.and_then(|m| m.shardings.as_ref()) {
                Some((sh, mesh)) => {
                    if sh.len() != full_global_ins.len() {
                        return invalid("xla.sdy.in_shardings count mismatches GlobalToLocalShape operands");
                    }
                    (sh.clone(), mesh.as_ref())
                }
                None if !full_global_ins.is_empty() => {
                    // HloShardingV3 fallback (`takeGlobalInShardings` in shard_map_import.cc):
                    // recover per-operand `@Sharding` wrappers (recorded before scalar/single-
                    // partition elision to `Op::Same`) around `g2l`.
                    let mut sh = Vec::with_capacity(full_global_ins.len());
                    let mut unwrapped = Vec::with_capacity(full_global_ins.len());
                    let mut found_mesh: Option<&crate::sharding::Mesh> = None;
                    let mut all_wrapped = true;
                    for &v in &full_global_ins {
                        if let Some(&n_idx) = def_at.get(&v)
                            && !removed.contains(&n_idx)
                            && let Some((s, mesh)) = manuals.sharding_wrappers.get(&(body_idx, n_idx))
                        {
                            sh.push(s.clone());
                            if found_mesh.is_none() {
                                found_mesh = mesh.as_ref();
                            }
                            unwrapped.push(program.bodies[body_idx].nodes[n_idx].operands[0]);
                            let g2l_uses = full_global_ins.iter().filter(|&&o| o == v).count();
                            if use_counts.get(&v).copied() == Some(g2l_uses) {
                                wrapper_constrains.push(n_idx);
                            }
                        } else {
                            all_wrapped = false;
                            break;
                        }
                    }
                    if !all_wrapped {
                        return invalid("xla.sdy.GlobalToLocalShape has no xla.sdy.in_shardings");
                    }
                    full_global_ins = unwrapped;
                    (sh, found_mesh)
                }
                None => (Vec::new(), None),
            };
            let (outputs, out_mesh) = match l2g_meta.and_then(|m| m.shardings.as_ref()) {
                Some((sh, mesh)) => {
                    if sh.len() != global_outs.len() {
                        return invalid("xla.sdy.out_shardings count mismatches LocalToGlobalShape results");
                    }
                    (sh.clone(), mesh.as_ref())
                }
                None if !global_outs.is_empty() => {
                    return invalid("xla.sdy.LocalToGlobalShape has no xla.sdy.out_shardings");
                }
                None => (Vec::new(), None),
            };
            let axes_src = g2l_meta
                .and_then(|m| m.manual_axes.as_ref())
                .or_else(|| l2g_meta.and_then(|m| m.manual_axes.as_ref()))
                .or(call_axes);
            let manual = match axes_src {
                Some(RoundtripAxes::Parsed(parsed, attrs)) => meshes.manual_in(in_mesh.or(out_mesh), parsed, attrs)?,
                Some(RoundtripAxes::Native(attrs)) => meshes.manual_in(in_mesh.or(out_mesh), module, attrs)?,
                None => Vec::new(),
            };
            if !manual_axes_valid(&full_inputs, &outputs, &manual) {
                return invalid("xla.sdy.manual_axes must precede auto-sharded axes");
            }
            let callee_body = program.functions[function].body;
            let main_body = program.functions[program.main].body;
            // Clone `callee_body` whenever we reshape its args/results (so `program.functions[function]`
            // stays consistent with its body) or when `callee_body` is shared/main.
            let reshapes_body = arg_origins.iter().any(|o| matches!(o, ArgOrigin::LocalConst(..)))
                || {
                    let mut seen_slots = HashSet::new();
                    arg_origins.iter().any(|o| matches!(o, ArgOrigin::G2l(s) if !seen_slots.insert(*s)))
                }
                || l2g_idx.map_or(!call_results.is_empty(), |cand| {
                    program.bodies[body_idx].nodes[cand].operands != res_traced
                });
            let manual_body = if !reshapes_body
                && callee_body != main_body
                && claimed_bodies.insert(callee_body)
                && call_refs.get(&callee_body).copied().unwrap_or(0) <= 1
            {
                callee_body
            } else {
                let c = copier.get_or_insert_with(|| crate::flat::Copier::new(program));
                let src_args = program.bodies[callee_body].args.clone();
                let src_nodes = program.bodies[callee_body].nodes.clone();
                let src_results = program.bodies[callee_body].results.clone();
                let mut new_args = Vec::with_capacity(src_args.len());
                let mut names = HashMap::with_capacity(src_args.len());
                for arg in src_args {
                    let fresh = crate::flat::value(program, program.values[arg].clone());
                    names.insert(arg, fresh);
                    new_args.push(fresh);
                }
                let copied = c.copy(program, &src_nodes, names);
                let new_results = src_results
                    .into_iter()
                    .map(|v| copied.names.get(&v).copied().unwrap_or(v))
                    .collect();
                program.bodies.push(Body { args: new_args, nodes: copied.nodes, results: new_results });
                program.bodies.len() - 1
            };
            // Align `manual_body.args` with matched unique `g2l` lanes, inlining constant-folded
            // or zero-element call operands as local constants inside `manual_body`.
            let old_body_args = program.bodies[manual_body].args.clone();
            let mut global_ins = Vec::new();
            let mut inputs = Vec::new();
            let mut new_body_args = Vec::new();
            let mut slot_to_arg: HashMap<usize, Value> = HashMap::new();
            let mut arg_subs: HashMap<Value, Value> = HashMap::new();
            let mut const_inits: Vec<Node> = Vec::new();
            for (arg_val, origin) in old_body_args.into_iter().zip(arg_origins) {
                match origin {
                    ArgOrigin::G2l(slot) => {
                        if let Some(&first_arg) = slot_to_arg.get(&slot) {
                            arg_subs.insert(arg_val, first_arg);
                        } else {
                            slot_to_arg.insert(slot, arg_val);
                            global_ins.push(full_global_ins[slot]);
                            inputs.push(full_inputs[slot].clone());
                            new_body_args.push(arg_val);
                        }
                    }
                    ArgOrigin::LocalConst(src_v, lit) => {
                        let fresh = clone_value_with_metadata(program, src_v);
                        const_inits.push(Node {
                            op: Op::Constant(lit),
                            operands: Vec::new(),
                            results: vec![fresh],
                            captures: Vec::new(),
                        });
                        arg_subs.insert(arg_val, fresh);
                    }
                }
            }
            program.bodies[manual_body].args = new_body_args;
            if !arg_subs.is_empty() {
                rename(program, &[manual_body], &arg_subs);
            }
            if !const_inits.is_empty() {
                program.bodies[manual_body].nodes.splice(0..0, const_inits);
            }
            // Align `manual_body.results` with `l2g.operands` in exact slot order, materializing
            // local constants for constant-folded or zero-element boundary outputs.
            if let Some(cand) = l2g_idx {
                let old_body_results = program.bodies[manual_body].results.clone();
                let l2g_operands = program.bodies[body_idx].nodes[cand].operands.clone();
                let mut new_results = Vec::with_capacity(l2g_operands.len());
                for op_v in l2g_operands {
                    if let Some(k) = res_traced.iter().position(|&rv| rv == op_v) {
                        new_results.push(old_body_results[k]);
                    } else {
                        let lit = local_const(program, op_v).expect("validated constant l2g operand");
                        let fresh = clone_value_with_metadata(program, op_v);
                        program.bodies[manual_body].nodes.push(Node {
                            op: Op::Constant(lit),
                            operands: Vec::new(),
                            results: vec![fresh],
                            captures: Vec::new(),
                        });
                        new_results.push(fresh);
                    }
                }
                program.bodies[manual_body].results = new_results;
            } else {
                program.bodies[manual_body].results.clear();
            }
            if let Some(i) = g2l_idx {
                removed.insert(i);
            }
            if let Some(i) = l2g_idx {
                removed.insert(i);
            }
            for (n_idx, slot) in g2l_lanes.into_iter().chain(l2g_lanes) {
                peeled_lanes.entry(n_idx).or_default().insert(slot);
            }
            removed.extend(wrapper_constrains);
            replacements.insert(
                call_idx,
                Node {
                    op: Op::Manual { body: manual_body, inputs, outputs, manual },
                    operands: global_ins,
                    results: global_outs,
                    captures: Vec::new(),
                },
            );
        }
        // Recover any remaining standalone constant/zero-element-only `LocalToGlobalShape` (when
        // the entire shard_map body folded away) and retire dead zero-use `GlobalToLocalShape`.
        for idx in 0..node_count {
            if removed.contains(&idx) || replacements.contains_key(&idx) {
                continue;
            }
            if let Some(l2g_meta) = manuals.l2g.get(&(body_idx, idx)) {
                let operands = program.bodies[body_idx].nodes[idx].operands.clone();
                let results = program.bodies[body_idx].nodes[idx].results.clone();
                if operands.len() == results.len()
                    && operands.iter().all(|&v| local_const(program, v).is_some())
                    && let Some((outputs, out_mesh)) = l2g_meta.shardings.as_ref()
                    && outputs.len() == results.len()
                    && let Some(axes_src) = l2g_meta.manual_axes.as_ref()
                {
                    let manual = match axes_src {
                        RoundtripAxes::Parsed(parsed, attrs) => {
                            meshes.manual_in(out_mesh.as_ref(), parsed, attrs)?
                        }
                        RoundtripAxes::Native(attrs) => meshes.manual_in(out_mesh.as_ref(), module, attrs)?,
                    };
                    if !manual_axes_valid(&[], outputs, &manual) {
                        return invalid("xla.sdy.manual_axes must precede auto-sharded axes");
                    }
                    let mut const_nodes = Vec::with_capacity(operands.len());
                    let mut body_results = Vec::with_capacity(operands.len());
                    for op_v in operands {
                        let lit = local_const(program, op_v).expect("validated constant");
                        let fresh = clone_value_with_metadata(program, op_v);
                        const_nodes.push(Node {
                            op: Op::Constant(lit),
                            operands: Vec::new(),
                            results: vec![fresh],
                            captures: Vec::new(),
                        });
                        body_results.push(fresh);
                    }
                    program.bodies.push(Body {
                        args: Vec::new(),
                        nodes: const_nodes,
                        results: body_results,
                    });
                    let manual_body = program.bodies.len() - 1;
                    replacements.insert(
                        idx,
                        Node {
                            op: Op::Manual {
                                body: manual_body,
                                inputs: Vec::new(),
                                outputs: outputs.clone(),
                                manual,
                            },
                            operands: Vec::new(),
                            results,
                            captures: Vec::new(),
                        },
                    );
                }
            } else if let Some(g2l_meta) = manuals.g2l.get(&(body_idx, idx)) {
                let g2l_results = &program.bodies[body_idx].nodes[idx].results;
                let g2l_operands = &program.bodies[body_idx].nodes[idx].operands;
                if g2l_results.iter().all(|r| use_counts.get(r).copied().unwrap_or(0) == 0) {
                    if let Some((sh, mesh)) = g2l_meta.shardings.as_ref() {
                        if sh.len() != g2l_operands.len() {
                            return invalid("xla.sdy.in_shardings count mismatches GlobalToLocalShape operands");
                        }
                        if let Some(axes_src) = g2l_meta.manual_axes.as_ref() {
                            let manual = match axes_src {
                                RoundtripAxes::Parsed(parsed, attrs) => {
                                    meshes.manual_in(mesh.as_ref(), parsed, attrs)?
                                }
                                RoundtripAxes::Native(attrs) => {
                                    meshes.manual_in(mesh.as_ref(), module, attrs)?
                                }
                            };
                            if !manual_axes_valid(sh, &[], &manual) {
                                return invalid("xla.sdy.manual_axes must precede auto-sharded axes");
                            }
                        }
                    }
                    removed.insert(idx);
                }
            }
        }
        if !replacements.is_empty() || !removed.is_empty() {
            let old = std::mem::take(&mut program.bodies[body_idx].nodes);
            let mut next = Vec::with_capacity(old.len());
            for (idx, mut node) in old.into_iter().enumerate() {
                if let Some(replacement) = replacements.remove(&idx) {
                    next.push(replacement);
                } else if removed.contains(&idx) {
                    continue;
                } else if let Some(lanes) = peeled_lanes.get(&idx) {
                    // Retire a variadic `Op::Same` only when all lanes are absorbed; otherwise
                    // preserve unabsorbed live sibling lanes intact.
                    if lanes.len() < node.results.len() {
                        node.operands = node
                            .operands
                            .into_iter()
                            .enumerate()
                            .filter_map(|(i, v)| (!lanes.contains(&i)).then_some(v))
                            .collect();
                        node.results = node
                            .results
                            .into_iter()
                            .enumerate()
                            .filter_map(|(i, v)| (!lanes.contains(&i)).then_some(v))
                            .collect();
                        next.push(node);
                    }
                } else {
                    next.push(node);
                }
            }
            program.bodies[body_idx].nodes = next;
        }
        lower_maps_in_body(program, body_idx, &mut copier)?;
    }
    Ok(())
}

/// Whether `sharding` carries no dimension splits, replicated axes, or unreduced axes.
pub(crate) fn is_empty_sharding(sharding: &Sharding) -> bool {
    sharding.dims.is_empty() && sharding.axes().next().is_none()
        && sharding.placement == crate::sharding::Placement::Distributed
}

/// Whether `sharding` on `shape` is a trivial rank-0 annotation with no splits, replicated axes,
/// or unreduced axes (a no-op inside scalar `reduce`/`sort` combiners).
pub(crate) fn is_trivial_scalar_sharding(shape: &Shape, sharding: &Sharding) -> bool {
    shape.dims.is_empty() && is_empty_sharding(sharding)
}

/// What changes nothing when it is combined with an element by `by`, if there is such a thing. To add zero to its negative
/// makes it zero, so of floats it is the negative one.
pub(crate) fn nothing(element: Element, by: Binary) -> Option<Vec<u8>> {
    if let (Binary::Maximum | Binary::Minimum, Class::Float) = (by, element.class()) {
        return element.float_extremum_bytes(by == Binary::Maximum);
    }
    let mut bytes = vec![0; element.bytes()];
    let val = match (by, element.class()) {
        (Binary::Add, Class::Float) => Number::Float(-0.0),
        (Binary::Add, Class::Complex) => Number::Complex(-0.0, -0.0),
        (Binary::Add | Binary::Or | Binary::Xor, _) => Number::Int(0),
        (Binary::Multiply, _) => Number::Int(1),
        (Binary::Maximum, Class::Signed | Class::Unsigned) => Number::Int(least(element)),
        (Binary::Minimum, Class::Signed | Class::Unsigned) => Number::Int(element.most()? as i64),
        _ => return None,
    };
    val.write(element, &mut bytes);
    Some(bytes)
}

/// Whether a fold by `by` may start from the element `bytes` any number of times instead of once. Sums may from either zero.
pub(crate) fn is_worth_nothing(element: Element, by: Binary, bytes: &[u8]) -> bool {
    let zero = by == Binary::Add && Number::read(element, bytes) == Number::read(element, &vec![0; element.bytes()]);
    zero || nothing(element, by).is_some_and(|nothing| nothing == bytes)
}

const fn least(element: Element) -> i64 {
    match (element.class(), element.most()) {
        (Class::Signed, Some(max)) => (-max - 1) as i64,
        _ => 0,
    }
}

/// Whether `starts` are where a slice of `of` may start: a scalar integer for each of its dimensions.
fn are_starts(starts: &[Shape], of: &Shape) -> bool {
    let is_start = |start: &Shape| {
        start.dims.is_empty() && matches!(start.element.class(), Class::Signed | Class::Unsigned)
    };
    starts.len() == of.dims.len() && starts.iter().all(is_start)
}

impl Op {
    /// Whether `self` is a pure scalar-to-scalar op that lifts verbatim to a tensor grid inside
    /// `stablehlo.map`.
    pub(crate) const fn is_scalar_elementwise(&self) -> bool {
        matches!(
            self,
            Self::Unary(_)
                | Self::Binary(_)
                | Self::Compare(_)
                | Self::Order(_)
                | Self::Select
                | Self::Clamp
                | Self::Fma
                | Self::Convert
                | Self::Bitcast
                | Self::Barrier
                | Self::Same
        )
    }

    /// Whether it only moves the elements of its first operand: each of its result is one of those.
    pub(crate) const fn is_move(&self) -> bool {
        matches!(
            self,
            Self::Reshape
                | Self::Transpose { .. }
                | Self::Broadcast { .. }
                | Self::Reverse { .. }
                | Self::Slice { .. }
                | Self::DynamicSlice
        )
    }

    /// What takes dimension `order[i]` of an operand of `dims` to place `i`: a reshape where every dimension it moves
    /// past another is of size 1, as it then leaves each element where it was.
    pub(crate) fn transpose(order: Vec<usize>, dims: &[u64]) -> Self {
        let moved = order.iter().filter(|dim| dims[**dim] != 1);
        if moved.is_sorted() { Self::Reshape } else { Self::Transpose { dims: order } }
    }

    /// The bodies it has, but for those of a function.
    fn map_body(&self) -> Option<usize> {
        if let Self::Region(region) = self && let Region::Map(body) = region.as_ref() {
            Some(*body)
        } else {
            None
        }
    }

    pub(crate) fn bodies(&self) -> Vec<usize> {
        match self {
            Self::Region(_) => self.map_body().into_iter().collect(),
            Self::While { condition, body } => vec![*condition, *body],
            Self::Case { bodies } => bodies.clone(),
            Self::Manual { body, .. } | Self::Reduce { body, .. } | Self::Sort { body, .. } | Self::Merge { body, .. } => {
                vec![*body]
            }
            _ => Vec::new(),
        }
    }
}

impl Dot {
    /// The dimensions of each operand, of these ranks, that are in no pair.
    pub fn free(&self, a: usize, b: usize) -> (Vec<usize>, Vec<usize>) {
        let pairs = || self.batch.iter().chain(&self.contract);
        let a = (0..a).filter(|i| pairs().all(|(paired, _)| paired != i)).collect();
        let b = (0..b).filter(|j| pairs().all(|(_, paired)| paired != j)).collect();
        (a, b)
    }

    /// Remaps operand `a` (`is_rhs == false`) or `b` (`is_rhs == true`) through an input
    /// `Transpose { dims: perm }` when the operand's free dimensions stay in ascending order,
    /// returning the rewritten contraction whose output layout is unchanged.
    pub(crate) fn absorb_transpose(&self, rank_a: usize, rank_b: usize, is_rhs: bool, perm: &[usize]) -> Option<Self> {
        let (a_free, b_free) = self.free(rank_a, rank_b);
        let free = if is_rhs { &b_free } else { &a_free };
        if !free.windows(2).all(|w| perm[w[0]] < perm[w[1]]) {
            return None;
        }
        Some(Self {
            batch: self
                .batch
                .iter()
                .map(|&(i, j)| if is_rhs { (i, perm[j]) } else { (perm[i], j) })
                .collect(),
            contract: self
                .contract
                .iter()
                .map(|&(i, j)| if is_rhs { (i, perm[j]) } else { (perm[i], j) })
                .collect(),
            ..self.clone()
        })
    }

    /// Total multiply-add count of this dot product given LHS shape `a` and result shape `to`.
    pub(crate) fn products(&self, a: &Shape, to: &Shape) -> f64 {
        let over = self.contract.iter().map(|(dim, _)| a.dims[*dim] as f64);
        to.count() as f64 * over.product::<f64>()
    }
}

/// What the result of an elementwise operation holds, by what its operand does.
enum To {
    Same,
    Pred,
    Part,
}

const NUMBERS: &[Class] = &[Class::Signed, Class::Unsigned, Class::Float, Class::Complex];
const INTEGERS: &[Class] = &[Class::Signed, Class::Unsigned];
const BITS: &[Class] = &[Class::Pred, Class::Signed, Class::Unsigned];
const FLOATS: &[Class] = &[Class::Float];
const ANALYTIC: &[Class] = &[Class::Float, Class::Complex];

/// The elementwise operation of one operand named `name`, and the operands it takes.
fn unary(name: &str) -> Option<(Unary, &'static [Class], To)> {
    Some(match name {
        "abs" => (Unary::Abs, &[Class::Signed, Class::Float, Class::Complex], To::Same),
        "cbrt" => (Unary::Cbrt, FLOATS, To::Same),
        "ceil" => (Unary::Ceil, FLOATS, To::Same),
        "cosine" => (Unary::Cosine, FLOATS, To::Same),
        "exponential" => (Unary::Exp, ANALYTIC, To::Same),
        "exponential_minus_one" => (Unary::ExpMinusOne, FLOATS, To::Same),
        "exp2" => (Unary::Exp2, FLOATS, To::Same),
        "floor" => (Unary::Floor, FLOATS, To::Same),
        "imag" => (Unary::Imag, ANALYTIC, To::Part),
        "is_finite" => (Unary::IsFinite, FLOATS, To::Pred),
        "count_leading_zeros" => (Unary::LeadingZeros, INTEGERS, To::Same),
        "log" => (Unary::Log, ANALYTIC, To::Same),
        "log_plus_one" => (Unary::LogPlusOne, FLOATS, To::Same),
        "log2" => (Unary::Log2, FLOATS, To::Same),
        "logistic" => (Unary::Logistic, FLOATS, To::Same),
        "negate" => (Unary::Negate, NUMBERS, To::Same),
        "not" => (Unary::Not, BITS, To::Same),
        "popcnt" => (Unary::Popcnt, INTEGERS, To::Same),
        "real" => (Unary::Real, ANALYTIC, To::Part),
        "round_nearest_afz" => (Unary::RoundAwayFromZero, FLOATS, To::Same),
        "round_nearest_even" => (Unary::RoundEven, FLOATS, To::Same),
        "rsqrt" => (Unary::Rsqrt, FLOATS, To::Same),
        "sign" => (Unary::Sign, &[Class::Signed, Class::Float], To::Same),
        "sine" => (Unary::Sine, FLOATS, To::Same),
        "sqrt" => (Unary::Sqrt, FLOATS, To::Same),
        "tan" => (Unary::Tan, FLOATS, To::Same),
        "tanh" => (Unary::Tanh, FLOATS, To::Same),
        _ => return None,
    })
}

/// The elementwise operation of two operands named `name`, and the operands it takes.
fn binary(name: &str) -> Option<(Binary, &'static [Class])> {
    const ALL: &[Class] = &[Class::Pred, Class::Signed, Class::Unsigned, Class::Float, Class::Complex];
    const ORDERED: &[Class] = &[Class::Pred, Class::Signed, Class::Unsigned, Class::Float];
    const REAL: &[Class] = &[Class::Signed, Class::Unsigned, Class::Float];
    Some(match name {
        "add" => (Binary::Add, ALL),
        "and" => (Binary::And, BITS),
        "atan2" => (Binary::Atan2, FLOATS),
        "complex" => (Binary::Complex, FLOATS),
        "divide" => (Binary::Divide, NUMBERS),
        "maximum" => (Binary::Maximum, ORDERED),
        "minimum" => (Binary::Minimum, ORDERED),
        "multiply" => (Binary::Multiply, ALL),
        "or" => (Binary::Or, BITS),
        "power" => (Binary::Power, REAL),
        "remainder" => (Binary::Remainder, REAL),
        "shift_left" => (Binary::ShiftLeft, INTEGERS),
        "shift_right_arithmetic" => (Binary::ShiftRightArithmetic, INTEGERS),
        "shift_right_logical" => (Binary::ShiftRightLogical, INTEGERS),
        "subtract" => (Binary::Subtract, NUMBERS),
        "xor" => (Binary::Xor, BITS),
        _ => return None,
    })
}

/// Checks what only the whole program shows: that calls and bodies take and return what their operations say, and
/// that no function calls itself, by whatever way. The bodies, each before those it is computed by.
fn check_calls(program: &Program) -> Result<Vec<usize>, Error> {
    let shapes = |values: &[Value]| -> Vec<&Shape> { values.iter().map(|value| &program.values[*value]).collect() };
    let fits = |body: usize, args: &[&Shape], results: &[&Shape]| {
        let body = &program.bodies[body];
        if shapes(&body.args) == args && shapes(&body.results) == results {
            Ok(())
        } else {
            invalid("a function or body does not take or return what its use says")
        }
    };
    // The bodies each body is computed by.
    let mut within: Vec<Vec<usize>> = vec![Vec::new(); program.bodies.len()];
    for (at, body) in program.bodies.iter().enumerate() {
        for node in &body.nodes {
            if let Some(map_body) = node.op.map_body() {
                within[at].push(map_body);
                continue;
            }
            let (ins, outs) = (shapes(&node.operands), shapes(&node.results));
            let inner = match &node.op {
                Op::Call { function } | Op::Composite(Composite { function, .. }) => {
                    let body = program.functions[*function].body;
                    fits(body, &ins, &outs)?;
                    vec![body]
                }
                Op::While { condition, body } => {
                    let pred = Shape::scalar(Element::Pred);
                    fits(*condition, &ins, &[&pred])?;
                    fits(*body, &ins, &outs)?;
                    vec![*condition, *body]
                }
                Op::Case { bodies } => {
                    for body in bodies {
                        fits(*body, &[], &outs)?;
                    }
                    bodies.clone()
                }
                Op::Manual { body, inputs, outputs, manual } => {
                    let parts = |shardings: &[Sharding], of: &[&Shape]| -> Result<Vec<Shape>, Error> {
                        shardings.iter().zip(of).map(|(sharding, shape)| sharding.part(shape, manual)).collect()
                    };
                    let (ins, outs) = (parts(inputs, &ins)?, parts(outputs, &outs)?);
                    fits(*body, &ins.iter().collect::<Vec<_>>(), &outs.iter().collect::<Vec<_>>())?;
                    vec![*body]
                }
                Op::Sort { body, .. } => {
                    let one = |shape: &&Shape| [Shape::scalar(shape.element), Shape::scalar(shape.element)];
                    let pairs: Vec<Shape> = ins.iter().flat_map(one).collect();
                    fits(*body, &pairs.iter().collect::<Vec<_>>(), &[&Shape::scalar(Element::Pred)])?;
                    vec![*body]
                }
                Op::Reduce { body, .. } => {
                    let starts: Vec<Shape> = outs.iter().map(|out| Shape::scalar(out.element)).collect();
                    let starts: Vec<&Shape> = starts.iter().collect();
                    fits(*body, &[&starts[..], &starts[..]].concat(), &starts)?;
                    vec![*body]
                }
                _ => continue,
            };
            within[at].extend(inner);
        }
    }
    let main = program.main();
    let body = &program.bodies[main.body];
    if (body.args.len(), body.results.len()) != (main.params.len(), main.results.len()) {
        return invalid("main does not take or return what its type says");
    }
    let shardings = main.params.iter().map(|param| &param.sharding).zip(&body.args);
    for (sharding, value) in shardings.chain(main.results.iter().zip(&body.results)) {
        if let Some(sharding) = sharding {
            let axes: Vec<Axis> = sharding.axes().collect();
            sharding.part(&program.values[*value], &axes)?;
        }
    }
    for (param, arg) in main.params.iter().zip(&body.args) {
        let alias = param.alias.map(|result| body.results[result]);
        if alias.is_some_and(|result| program.values[result].bytes() != program.values[*arg].bytes()) {
            return invalid("an argument is to become a result of another size");
        }
    }
    // Taking away whatever nothing left uses takes away everything, unless some of it uses itself.
    let mut users = vec![0usize; within.len()];
    within.iter().flatten().for_each(|body| users[*body] += 1);
    let mut unused: Vec<usize> = (0..within.len()).filter(|body| users[*body] == 0).collect();
    let mut order = Vec::with_capacity(within.len());
    while let Some(body) = unused.pop() {
        order.push(body);
        for inner in &within[body] {
            users[*inner] -= 1;
            if users[*inner] == 0 {
                unused.push(*inner);
            }
        }
    }
    if order.len() == within.len() { Ok(order) } else { invalid("a function calls itself") }
}

/// Allocates a new `Value` copying `value`'s shape, `origins`, and `no_fusion` metadata.
fn clone_value_with_metadata(program: &mut Program, value: Value) -> Value {
    let shape = program.values[value].clone();
    let new = program.values.len();
    program.values.push(shape);
    if let Some(origin) = program.origins.get(&value).cloned() {
        program.origins.insert(new, origin);
    }
    if program.no_fusion.contains(&value) {
        program.no_fusion.insert(new);
    }
    new
}

/// Gives what reductions and sorts compute constants of its own, where it uses those around it: it is computed for many
/// elements at once, apart from anything else.
fn own_constants(program: &mut Program) {
    let nodes = program.bodies.iter().flat_map(|body| &body.nodes);
    let of = |node: &Node| match &node.op {
        Op::Constant(literal) => Some((node.results[0], literal.clone())),
        _ => None,
    };
    let constants: HashMap<Value, Literal> = nodes.clone().filter_map(of).collect();
    let apart = |node: &Node| match node.op {
        Op::Reduce { body, .. } | Op::Sort { body, .. } => Some(body),
        _ => None,
    };
    let apart: Vec<usize> = nodes.filter_map(apart).collect();
    for body in apart {
        let own = &program.bodies[body];
        let inside: HashSet<Value> = own.nodes.iter().flat_map(|node| &node.results).copied().collect();
        let used: BTreeSet<Value> = own.nodes.iter().flat_map(|node| &node.operands).chain(&own.results).copied().collect();
        let mut same = HashMap::new();
        let mut nodes = Vec::new();
        for value in used.into_iter().filter(|value| !inside.contains(value)) {
            if let Some(literal) = constants.get(&value) {
                let new = clone_value_with_metadata(program, value);
                same.insert(value, new);
                nodes.push(Node { op: Op::Constant(literal.clone()), results: vec![new], ..Node::default() });
            }
        }
        rename(program, &[body], &same);
        program.bodies[body].nodes.splice(0..0, nodes);
    }
}

/// Lifts free captures out of `Op::Manual` regions bottom-up so Shardy `sdy.manual_computation`
/// bodies closing over outer constants or tensors (including inside nested `While`/`Case`/`Manual`
/// regions) become explicit local splat constants or open-on-non-manual operands.
fn lift_manual_captures(program: &mut Program) -> Result<(), Error> {
    let has_manual = program
        .bodies
        .iter()
        .any(|b| b.nodes.iter().any(|n| matches!(n.op, Op::Manual { .. })));
    if !has_manual {
        return Ok(());
    }
    let order = check_calls(program)?;
    let splats: HashMap<Value, Literal> = program
        .bodies
        .iter()
        .flat_map(|body| &body.nodes)
        .filter_map(|node| match (&node.op, &node.results[..]) {
            (Op::Constant(literal), &[value]) if literal.splat => Some((value, literal.clone())),
            _ => None,
        })
        .collect();
    let mut free: Vec<HashSet<Value>> = vec![HashSet::new(); program.bodies.len()];
    for &body in order.iter().rev() {
        for nth in 0..program.bodies[body].nodes.len() {
            let inner = match program.bodies[body].nodes[nth].op {
                Op::Manual { body: inner, .. } => inner,
                _ => continue,
            };
            if free[inner].is_empty() {
                continue;
            }
            let captured: BTreeSet<Value> = std::mem::take(&mut free[inner]).into_iter().collect();
            let devices = match &program.bodies[body].nodes[nth].op {
                Op::Manual { inputs, outputs, .. } => inputs
                    .iter()
                    .chain(outputs.iter())
                    .find(|s| !s.devices.is_empty())
                    .map(|s| s.devices.clone())
                    .unwrap_or_default(),
                _ => Vec::new(),
            };
            let mut same = HashMap::with_capacity(captured.len());
            let mut const_nodes = Vec::new();
            let mut extra_operands = Vec::new();
            let mut extra_args = Vec::new();
            let mut extra_inputs = Vec::new();
            for value in captured {
                let new = clone_value_with_metadata(program, value);
                same.insert(value, new);
                if let Some(literal) = splats.get(&value) {
                    const_nodes.push(Node {
                        op: Op::Constant(literal.clone()),
                        results: vec![new],
                        ..Node::default()
                    });
                } else {
                    let shape = &program.values[new];
                    let is_token = *shape == Shape::token();
                    let dims = shape
                        .dims
                        .iter()
                        .map(|&sz| Dim { axes: Vec::new(), open: !is_token && sz > 0, priority: 0 })
                        .collect();
                    extra_operands.push(value);
                    extra_args.push(new);
                    extra_inputs.push(Sharding {
                        devices: devices.clone(),
                        dims,
                        ..Sharding::default()
                    });
                }
            }
            rename(program, &[inner], &same);
            if !const_nodes.is_empty() {
                program.bodies[inner].nodes.splice(0..0, const_nodes);
            }
            if !extra_args.is_empty() {
                program.bodies[inner].args.extend(extra_args);
                let node = &mut program.bodies[body].nodes[nth];
                node.operands.extend(extra_operands);
                if let Op::Manual { inputs, .. } = &mut node.op {
                    inputs.extend(extra_inputs);
                }
            }
        }
        free[body] = body_free_values(&mut program.bodies[body], |b| &free[b], false);
    }
    Ok(())
}

/// Computes `node.captures` (when `record_captures` is true) for `nodes` given each nested body's
/// free values, returning all values read by `nodes` (operands plus nested-body free values).
fn body_node_captures<'a>(
    nodes: &mut [Node],
    free_of: impl Fn(usize) -> &'a HashSet<Value>,
    record_captures: bool,
) -> HashSet<Value> {
    let mut around = HashSet::with_capacity(nodes.len());
    for node in nodes {
        let mut captures: Vec<Value> = match &node.op {
            Op::While { condition, body } => free_of(*condition).iter().chain(free_of(*body)).copied().collect(),
            Op::Case { bodies } => bodies.iter().flat_map(|body| free_of(*body)).copied().collect(),
            Op::Manual { body, .. } if record_captures && !free_of(*body).is_empty() => {
                node.op = Op::Unknown("sdy.manual_computation that uses values from around it".into());
                Vec::new()
            }
            Op::Reduce { body, .. } | Op::Sort { body, .. } if record_captures && !free_of(*body).is_empty() => {
                let name = if matches!(node.op, Op::Sort { .. }) { "sort" } else { "reduce" };
                node.op = Op::Unknown(format!("stablehlo.{name} that uses values from around it"));
                Vec::new()
            }
            _ => Vec::new(),
        };
        around.extend(node.operands.iter().chain(&captures));
        if record_captures {
            if captures.len() > 1 {
                captures.sort_unstable();
                captures.dedup();
            }
            node.captures = captures;
        }
    }
    around
}

/// Returns all free values referenced by `body` (operands, nested-body free values, and results,
/// minus `body`'s own arguments and node results), optionally recording `node.captures`.
fn body_free_values<'a>(
    body: &mut Body,
    free_of: impl Fn(usize) -> &'a HashSet<Value>,
    record_captures: bool,
) -> HashSet<Value> {
    let mut around = body_node_captures(&mut body.nodes, free_of, record_captures);
    around.extend(&body.results);
    body.args.iter().chain(body.nodes.iter().flat_map(|node| &node.results)).for_each(|own| {
        around.remove(own);
    });
    around
}

/// Populates `node.captures` for new or copied nodes. Each nested body
/// precedes its parent in `bottom_up`.
pub(crate) fn populate_captures(
    bodies: &mut [Body], nodes: &mut [Node], bottom_up: impl ExactSizeIterator<Item = usize>,
) {
    let mut free: HashMap<usize, HashSet<Value>> = HashMap::with_capacity(bottom_up.len());
    let empty = HashSet::new();
    for body in bottom_up {
        let around = body_free_values(&mut bodies[body], |b| free.get(&b).unwrap_or(&empty), true);
        free.insert(body, around);
    }
    body_node_captures(nodes, |b| free.get(&b).unwrap_or(&empty), true);
}

/// Finds what the bodies of each operation use of the values around it. `order` has every body before those inside.
fn find_captures(program: &mut Program, order: &[usize]) -> Result<(), Error> {
    let mut free: Vec<HashSet<Value>> = vec![HashSet::new(); program.bodies.len()];
    for body in order.iter().rev() {
        free[*body] = body_free_values(&mut program.bodies[*body], |b| &free[b], true);
    }
    if program.functions.iter().any(|function| !free[function.body].is_empty()) {
        return invalid("a function uses values that are not its own");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// XLA's annotations that JAX writes among a composite's attributes (a `chlo.top_k` traced under an annotation's
    /// scope) are not the composite's: the program reads, and its composite holds what it computes by alone.
    #[test]
    fn annotations_among_a_composites_attributes_are_not_its_own() {
        let ty = "tensor<4xf32>";
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({ty}) -> {ty}}}> ({{
                 ^bb0(%x: {ty}):
                 %y = \"stablehlo.composite\"(%x) <{{composite_attributes = {{k = 2 : i64,
                   mhlo.frontend_attributes = {{output_dims = \"[[[[0,0]]]]\"}}}}, decomposition = @negated,
                   name = \"chlo.negated\"}}> : ({ty}) -> {ty}
                 \"func.return\"(%y) : ({ty}) -> ()
               }}) : () -> ()
               \"func.func\"() <{{sym_name = \"negated\", sym_visibility = \"private\", function_type = ({ty}) -> {ty}}}> ({{
                 ^bb0(%x: {ty}):
                 %n = \"stablehlo.negate\"(%x) : ({ty}) -> {ty}
                 \"func.return\"(%n) : ({ty}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        );
        let program = Program::read(module.as_bytes()).expect("a program");
        let composites: Vec<&Vec<(String, Setting)>> = program.bodies.iter().flat_map(|body| &body.nodes)
            .filter_map(|node| match &node.op { Op::Composite(found) => Some(&found.attrs), _ => None })
            .collect();
        assert_eq!(composites, [&vec![("k".to_owned(), Setting::Integer(2))]]);
    }

    /// What a program says of its links along its meshes' axes, by their names, is each axis's speed; an axis that no
    /// mesh names is no axis to say it of.
    #[test]
    fn the_links_a_program_says_are_along_its_axes() {
        let read = |links: &str| {
            let ty = "tensor<4xf32>";
            let module = format!(
                "\"builtin.module\"() ({{
                   \"sdy.mesh\"() <{{mesh = #sdy.mesh<[\"data\"=2, \"model\"=2]>, sym_name = \"mesh\"}}> : () -> ()
                   \"func.func\"() <{{sym_name = \"main\", function_type = ({ty}) -> {ty}}}> ({{
                     ^bb0(%x: {ty}):
                     \"func.return\"(%x) : ({ty}) -> ()
                   }}) : () -> ()
                 }}) {{mhlo.num_partitions = 4 : i32, rime.links = {{{links}}}}} : () -> ()"
            );
            Program::read(module.as_bytes()).map(|program| program.links)
        };
        let links = read("data = 1.0e+09 : f64, model = 4.5e+11 : f64").expect("links");
        assert_eq!(links, [(vec![0, 0, 1, 1], 1e9), (vec![0, 1, 0, 1], 4.5e11)]);
        assert!(read("rows = 1.0e+09 : f64").is_err());
        assert!(read("data = 0.0 : f64").is_err());
    }

    /// JAX's `ragged_all_to_all` within `shard_map` is a custom call whose devices its configuration says; its updates
    /// are as many for each device of a group, or it is no exchange.
    #[test]
    fn a_ragged_all_to_all_is_read_as_the_exchange_it_is() {
        let read = |updates: u64| {
            let (rows, landing, index) = ("tensor<8x3xf32>", "tensor<6x3xf32>", format!("tensor<{updates}xi32>"));
            let module = format!(
                "\"builtin.module\"() ({{
                   \"func.func\"() <{{sym_name = \"main\", function_type = ({rows}, {landing}, {index}, {index}, {index}, {index}) -> {landing}}}> ({{
                     ^bb0(%r: {rows}, %o: {landing}, %a: {index}, %b: {index}, %c: {index}, %d: {index}):
                     %y = \"stablehlo.custom_call\"(%r, %o, %a, %b, %c, %d) <{{api_version = 4 : i32,
                       backend_config = {{channel_id = 1 : i64, replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>}},
                       call_target_name = \"ragged_all_to_all\"}}> : ({rows}, {landing}, {index}, {index}, {index}, {index}) -> {landing}
                     \"func.return\"(%y) : ({landing}) -> ()
                   }}) : () -> ()
                 }}) {{mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"
            );
            Program::read(module.as_bytes())
        };
        let program = read(8).expect("a program");
        let exchanges: Vec<&Exchange> = program.bodies.iter().flat_map(|body| &body.nodes)
            .filter_map(|node| match &node.op { Op::Exchange(what) => Some(what), _ => None })
            .collect();
        assert_eq!(exchanges, [&Exchange { kind: Kind::RaggedAllToAll, groups: vec![vec![0, 1, 2, 3]] }]);
        assert!(read(6).is_err(), "six updates among four devices");
    }

    #[test]
    fn exported_programs_are_understood() {
        for name in crate::fixtures::NAMES {
            for form in ["1.27.3.mixed.mlirbc", "1.9.0.plain.mlirbc", "generic.mlir"] {
                let program = Program::read(&crate::fixtures::read(&format!("{name}.{form}")));
                let program = program.unwrap_or_else(|why| panic!("{name}.{form}: {why}"));
                let unknown = program.unknown();
                let split = matches!(*name, "manual" | "quantized" | "sharded");
                assert!(unknown.is_empty(), "{name}.{form}: {unknown:?}");
                assert_eq!(program.partitions, if split { 8 } else { 1 }, "{name}.{form}");
            }
        }
        // Plain VHLO 1.9.0 round-trip sharding metadata matches generic `sdy` ops directly.
        let sharded_generic = Program::read(&crate::fixtures::read("sharded.generic.mlir")).unwrap();
        let sharded_plain = Program::read(&crate::fixtures::read("sharded.1.9.0.plain.mlirbc")).unwrap();
        let param_shardings = |p: &Program| p.main().params.iter().map(|a| a.sharding.clone()).collect::<Vec<_>>();
        assert_eq!(param_shardings(&sharded_plain), param_shardings(&sharded_generic));
        assert_eq!(sharded_plain.main().results, sharded_generic.main().results);

        // Plain VHLO 1.9.0 round-trip `GlobalToLocalShape -> call -> LocalToGlobalShape`
        // reconstructs the exact same `Op::Manual` contract as `manual.generic.mlir`.
        let manual_generic = Program::read(&crate::fixtures::read("manual.generic.mlir")).unwrap();
        let manual_plain = Program::read(&crate::fixtures::read("manual.1.9.0.plain.mlirbc")).unwrap();
        let manual_contract = |p: &Program| {
            p.bodies[p.main().body]
                .nodes
                .iter()
                .filter_map(|n| match &n.op {
                    Op::Manual { inputs, outputs, manual, .. } => Some((inputs.clone(), outputs.clone(), manual.clone())),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(manual_contract(&manual_plain), manual_contract(&manual_generic));
        assert_eq!(manual_contract(&manual_plain).len(), 1);

        // Variadic `builtin.unrealized_conversion_cast` between `GlobalToLocalShape`/`func.call`/
        // `LocalToGlobalShape` preserves positional lanes `[a, b]` and keeps unabsorbed sibling
        // lanes alive.
        let variadic_manual = r##""builtin.module"() ({
          "func.func"() <{
            sym_name = "main",
            function_type = (tensor<4xf32>, tensor<4xf32>, tensor<2xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<2xf32>)
          }> ({
          ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>, %extra: tensor<2xf32>):
            %l:2 = "stablehlo.custom_call"(%a, %b) <{call_target_name = "xla.sdy.GlobalToLocalShape"}> {
              mhlo.frontend_attributes = {
                xla.sdy.in_shardings = "#sdy.sharding_per_value<[<@m, [{\"d\"}]>, <@m, [{\"d\"}]>]>",
                xla.sdy.manual_axes = "#sdy<manual_axes{\"d\"}>"
              }
            } : (tensor<4xf32>, tensor<4xf32>) -> (tensor<2xf32>, tensor<2xf32>)
            %c:3 = "builtin.unrealized_conversion_cast"(%l#0, %l#1, %extra) : (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>)
            %r:2 = "func.call"(%c#0, %c#1) <{callee = @xla.sdy.manual_computation_body}> : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)
            %rc:2 = "builtin.unrealized_conversion_cast"(%r#0, %r#1) : (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)
            %g:2 = "stablehlo.custom_call"(%rc#0, %rc#1) <{call_target_name = "xla.sdy.LocalToGlobalShape"}> {
              mhlo.frontend_attributes = {
                xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@m, [{\"d\"}]>, <@m, [{\"d\"}]>]>"
              }
            } : (tensor<2xf32>, tensor<2xf32>) -> (tensor<4xf32>, tensor<4xf32>)
            "func.return"(%g#0, %g#1, %c#2) : (tensor<4xf32>, tensor<4xf32>, tensor<2xf32>) -> ()
          }) : () -> ()
          "func.func"() <{sym_name = "xla.sdy.manual_computation_body", function_type = (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)}> ({
          ^bb0(%x0: tensor<2xf32>, %x1: tensor<2xf32>):
            %s = "stablehlo.add"(%x0, %x1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
            "func.return"(%s, %x1) : (tensor<2xf32>, tensor<2xf32>) -> ()
          }) : () -> ()
        }) {mhlo.frontend_attributes = {xla.sdy.meshes = "{m = #sdy.mesh<[\"d\"=2]>}"}, mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"##;
        let vprog = Program::read(variadic_manual.as_bytes()).expect("variadic manual round-trip");
        assert!(vprog.unknown().is_empty(), "unexpected unknown: {:?}", vprog.unknown());
        assert_eq!(manual_contract(&vprog).len(), 1);
        let main_body = &vprog.bodies[vprog.main().body];
        let manual_node = main_body.nodes.iter().find(|n| matches!(n.op, Op::Manual { .. })).unwrap();
        assert_eq!(manual_node.operands, vec![main_body.args[0], main_body.args[1]]);
        // The third lane (`%extra -> %cex`) of the mixed variadic cast survives intact.
        let kept_same = main_body.nodes.iter().find(|n| matches!(n.op, Op::Same)).unwrap();
        assert_eq!(kept_same.operands, vec![main_body.args[2]]);
        assert_eq!(kept_same.results, vec![main_body.results[2]]);

        // HloShardingV3 `@Sharding` wrappers on (tensor + scalar) recover cleanly even though the
        // scalar wrapper elides to `Op::Same`; a shared outer manual body called twice with a
        // nested manual in a later-defined body recovers bottom-up with zero remaining Unknowns.
        let v3_nested = r##""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>}> ({
          ^bb0(%x: tensor<4xf32>, %s: tensor<f32>):
            %w0 = "stablehlo.custom_call"(%x) <{call_target_name = "Sharding"}> {sdy.sharding = #sdy.sharding<@m, [{"d"}]>} : (tensor<4xf32>) -> tensor<4xf32>
            %ws = "stablehlo.custom_call"(%s) <{call_target_name = "Sharding"}> {sdy.sharding = #sdy.sharding<@m, []>} : (tensor<f32>) -> tensor<f32>
            %l0:2 = "stablehlo.custom_call"(%w0, %ws) <{call_target_name = "xla.sdy.GlobalToLocalShape"}> {
              mhlo.frontend_attributes = {xla.sdy.manual_axes = "#sdy<manual_axes{\"d\"}>"}
            } : (tensor<4xf32>, tensor<f32>) -> (tensor<2xf32>, tensor<f32>)
            %r0 = "func.call"(%l0#0, %l0#1) <{callee = @outer_manual}> : (tensor<2xf32>, tensor<f32>) -> tensor<2xf32>
            %g0 = "stablehlo.custom_call"(%r0) <{call_target_name = "xla.sdy.LocalToGlobalShape"}> {
              mhlo.frontend_attributes = {xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@m, [{\"d\"}]>]>"}
            } : (tensor<2xf32>) -> tensor<4xf32>
            %w1 = "stablehlo.custom_call"(%g0) <{call_target_name = "Sharding"}> {sdy.sharding = #sdy.sharding<@m, [{"d"}]>} : (tensor<4xf32>) -> tensor<4xf32>
            %ws2 = "stablehlo.custom_call"(%s) <{call_target_name = "Sharding"}> {sdy.sharding = #sdy.sharding<@m, []>} : (tensor<f32>) -> tensor<f32>
            %l1:2 = "stablehlo.custom_call"(%w1, %ws2) <{call_target_name = "xla.sdy.GlobalToLocalShape"}> {
              mhlo.frontend_attributes = {xla.sdy.manual_axes = "#sdy<manual_axes{\"d\"}>"}
            } : (tensor<4xf32>, tensor<f32>) -> (tensor<2xf32>, tensor<f32>)
            %r1 = "func.call"(%l1#0, %l1#1) <{callee = @outer_manual}> : (tensor<2xf32>, tensor<f32>) -> tensor<2xf32>
            %g1 = "stablehlo.custom_call"(%r1) <{call_target_name = "xla.sdy.LocalToGlobalShape"}> {
              mhlo.frontend_attributes = {xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@m, [{\"d\"}]>]>"}
            } : (tensor<2xf32>) -> tensor<4xf32>
            "func.return"(%g1) : (tensor<4xf32>) -> ()
          }) : () -> ()
          "func.func"() <{sym_name = "outer_manual", function_type = (tensor<2xf32>, tensor<f32>) -> tensor<2xf32>}> ({
          ^bb0(%a: tensor<2xf32>, %b: tensor<f32>):
            %li = "stablehlo.custom_call"(%a) <{call_target_name = "xla.sdy.GlobalToLocalShape"}> {
              mhlo.frontend_attributes = {
                xla.sdy.in_shardings = "#sdy.sharding_per_value<[<@m, [{}]>]>",
                xla.sdy.manual_axes = "#sdy<manual_axes{}>"
              }
            } : (tensor<2xf32>) -> tensor<2xf32>
            %ri = "func.call"(%li) <{callee = @inner_manual}> : (tensor<2xf32>) -> tensor<2xf32>
            %gi = "stablehlo.custom_call"(%ri) <{call_target_name = "xla.sdy.LocalToGlobalShape"}> {
              mhlo.frontend_attributes = {xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@m, [{}]>]>"}
            } : (tensor<2xf32>) -> tensor<2xf32>
            %bb = "stablehlo.broadcast_in_dim"(%b) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<2xf32>
            %sum = "stablehlo.add"(%gi, %bb) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
            "func.return"(%sum) : (tensor<2xf32>) -> ()
          }) : () -> ()
          "func.func"() <{sym_name = "inner_manual", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
          ^bb0(%v: tensor<2xf32>):
            %y = "stablehlo.negate"(%v) : (tensor<2xf32>) -> tensor<2xf32>
            "func.return"(%y) : (tensor<2xf32>) -> ()
          }) : () -> ()
        }) {mhlo.frontend_attributes = {xla.sdy.meshes = "{m = #sdy.mesh<[\"d\"=2]>}"}, mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"##;
        let v3_prog = Program::read(v3_nested.as_bytes()).expect("V3 scalar+tensor & nested shared manual");
        assert!(v3_prog.unknown().is_empty(), "v3_nested unknown: {:?}", v3_prog.unknown());
        assert_eq!(manual_contract(&v3_prog).len(), 2);

        // Recursive call inside a round-trip manual wrapper is rejected before cloning.
        let recursive_manual = r##""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
          ^bb0(%x: tensor<4xf32>):
            %l = "stablehlo.custom_call"(%x) <{call_target_name = "xla.sdy.GlobalToLocalShape"}> {
              mhlo.frontend_attributes = {
                xla.sdy.in_shardings = "#sdy.sharding_per_value<[<@m, [{\"d\"}]>]>",
                xla.sdy.manual_axes = "#sdy<manual_axes{\"d\"}>"
              }
            } : (tensor<4xf32>) -> tensor<2xf32>
            %r = "func.call"(%l) <{callee = @rec_body}> : (tensor<2xf32>) -> tensor<2xf32>
            %g = "stablehlo.custom_call"(%r) <{call_target_name = "xla.sdy.LocalToGlobalShape"}> {
              mhlo.frontend_attributes = {xla.sdy.out_shardings = "#sdy.sharding_per_value<[<@m, [{\"d\"}]>]>"}
            } : (tensor<2xf32>) -> tensor<4xf32>
            "func.return"(%g) : (tensor<4xf32>) -> ()
          }) : () -> ()
          "func.func"() <{sym_name = "rec_body", function_type = (tensor<2xf32>) -> tensor<2xf32>}> ({
          ^bb0(%v: tensor<2xf32>):
            %y = "func.call"(%v) <{callee = @rec_body}> : (tensor<2xf32>) -> tensor<2xf32>
            "func.return"(%y) : (tensor<2xf32>) -> ()
          }) : () -> ()
        }) {mhlo.frontend_attributes = {xla.sdy.meshes = "{m = #sdy.mesh<[\"d\"=2]>}"}, mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"##;
        assert!(Program::read(recursive_manual.as_bytes()).is_err(), "recursive manual callee must fail");
    }

    /// A module whose main takes and returns `ty`, computing `body` from `%a`.
    fn with(ty: &str, body: &str) -> Result<Program, Error> {
        let text = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({ty}) -> {ty}}}> ({{
                 ^bb0(%a: {ty}):
                 {body}
                 \"func.return\"(%r) : ({ty}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        );
        Program::read(text.as_bytes())
    }

    #[test]
    fn operations_that_do_not_fit_their_shapes_are_refused() {
        let ty = "tensor<4x6xf32>";
        assert!(with(ty, "%r = \"stablehlo.add\"(%a, %a) : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>").is_ok());
        for body in [
            "%b = \"stablehlo.reshape\"(%a) : (tensor<4x6xf32>) -> tensor<4x5xf32>",
            "%b = \"stablehlo.transpose\"(%a) <{permutation = array<i64: 0, 0>}> : (tensor<4x6xf32>) -> tensor<4x4xf32>",
            "%b = \"stablehlo.transpose\"(%a) <{permutation = array<i64: 0, 7>}> : (tensor<4x6xf32>) -> tensor<4x6xf32>",
            "%b = \"stablehlo.slice\"(%a) <{start_indices = array<i64: 0, 0>, limit_indices = array<i64: 5, 6>, \
              strides = array<i64: 1, 1>}> : (tensor<4x6xf32>) -> tensor<5x6xf32>",
            "%b = \"stablehlo.slice\"(%a) <{start_indices = array<i64: 0, 0>, limit_indices = array<i64: 4, 6>, \
              strides = array<i64: 0, 1>}> : (tensor<4x6xf32>) -> tensor<4x6xf32>",
            "%b = \"stablehlo.concatenate\"(%a, %a) <{dimension = 1 : i64}> : \
              (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x11xf32>",
            "%b = \"stablehlo.broadcast_in_dim\"(%a) <{broadcast_dimensions = array<i64: 0, 1>}> : \
              (tensor<4x6xf32>) -> tensor<4x7xf32>",
            "%b = \"stablehlo.dot_general\"(%a, %a) <{dot_dimension_numbers = \
              #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : \
              (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>",
            "%b = \"stablehlo.and\"(%a, %a) : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>",
            "%b = \"func.call\"(%a) <{callee = @other}> : (tensor<4x6xf32>) -> tensor<4x6xf32>",
            "%b = \"func.call\"(%a) <{callee = @main}> : (tensor<4x6xf32>) -> tensor<4x6xf32>",
            "%b = \"stablehlo.constant\"() <{value = dense<1.0> : tensor<4xf32>}> : () -> tensor<4x6xf32>",
        ] {
            let found = with(ty, &format!("{body}\n %r = \"stablehlo.negate\"(%a) : ({ty}) -> {ty}"));
            assert!(found.is_err(), "{body}");
        }
    }

    /// A factor of the upper triangle reads that one alone, whatever is below it.
    #[test]
    fn an_upper_factor_reads_the_upper_triangle() {
        use crate::compile::{Target, compile};
        use crate::fuse::tests::run;
        use crate::options::Options;
        let factor = "%r = \"stablehlo.cholesky\"(%a) <{lower = false}> : (tensor<2x2xf32>) -> tensor<2x2xf32>";
        let program = with("tensor<2x2xf32>", factor).expect("a module");
        let compiled = compile(program, &Options::default(), &Target::default()).expect("a program");
        let given: Vec<u8> = [4.0f32, 2.0, f32::NAN, 5.0].iter().flat_map(|val| val.to_le_bytes()).collect();
        let found = run(&compiled, &vec![vec![given]]).remove(0).remove(0);
        let found: Vec<f32> = found.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect();
        assert_eq!([found[0], found[1], found[3]], [2.0, 1.0, 2.0], "{found:?}");
    }

    /// Batch normalisations are what the specification says they are, of each feature apart.
    #[test]
    fn batch_norms_are_of_each_feature() {
        use crate::compile::{Target, compile};
        use crate::fuse::tests::run;
        use crate::options::Options;
        let x = [[1.0f64, 2.0], [3.0, 4.0], [5.0, 9.0]];
        let (scale, offset, epsilon) = ([2.0, 3.0], [1.0, -1.0], 0.25);
        let mean = |of: &dyn Fn(usize) -> f64| (0..3).map(of).sum::<f64>() / 3.0;
        let means = [0, 1].map(|c| mean(&|r| x[r][c]));
        let deviations = [0, 1].map(|c| (mean(&|r| (x[r][c] - means[c]).powi(2)) + epsilon).sqrt());
        let normal = |r: usize, c: usize| (x[r][c] - means[c]) / deviations[c];
        let trained: Vec<f64> = (0..6).map(|at| scale[at % 2] * normal(at / 2, at % 2) + offset[at % 2]).collect();
        // Of what is given back as the operand itself.
        let back = |at: usize| {
            let (r, c) = (at / 2, at % 2);
            scale[c] / deviations[c] * (x[r][c] - means[c] - normal(r, c) * mean(&|r| x[r][c] * normal(r, c)))
        };
        let (t, f) = ("tensor<3x2xf32>", "tensor<2xf32>");
        let norm = "<{epsilon = 2.500000e-01 : f32, feature_index = 1 : i64}>";
        let given = format!(
            "%s = \"stablehlo.constant\"() <{{value = dense<[2.0, 3.0]> : {f}}}> : () -> {f}
             %o = \"stablehlo.constant\"() <{{value = dense<[1.0, -1.0]> : {f}}}> : () -> {f}
             %n:3 = \"stablehlo.batch_norm_training\"(%a, %s, %o) {norm} : ({t}, {f}, {f}) -> ({t}, {f}, {f})"
        );
        let inferred = format!("%r = \"stablehlo.batch_norm_inference\"(%a, %s, %o, %n#1, %n#2) {norm} : ({t}, {f}, {f}, {f}, {f}) -> {t}");
        let grads = format!(
            "%g:3 = \"stablehlo.batch_norm_grad\"(%a, %s, %n#1, %n#2, %a) {norm} : ({t}, {f}, {f}, {f}, {t}) -> ({t}, {f}, {f})
             %r = \"stablehlo.negate\"(%g#0) : ({t}) -> {t}"
        );
        let cases = [
            ("trained", format!("%r = \"stablehlo.negate\"(%n#0) : ({t}) -> {t}"), trained.iter().map(|val| -val).collect::<Vec<_>>()),
            ("inferred", inferred, trained.clone()),
            ("back", grads, (0..6).map(|at| -back(at)).collect()),
        ];
        let bytes: Vec<u8> = x.iter().flatten().flat_map(|val| (*val as f32).to_le_bytes()).collect();
        for (case, body, wanted) in cases {
            let program = with(t, &format!("{given}\n{body}")).expect("a module");
            let compiled = compile(program, &Options::default(), &Target::default()).expect("a program");
            let found = run(&compiled, &vec![vec![bytes.clone()]]).remove(0).remove(0);
            let found: Vec<f64> = found.as_chunks::<4>().0.iter().map(|bytes| f64::from(f32::from_le_bytes(*bytes))).collect();
            let near = found.iter().zip(&wanted).all(|(found, wanted)| (found - wanted).abs() < 1e-5 * (1.0 + wanted.abs()));
            assert!(near, "{case}: {found:?} is not {wanted:?}");
        }
        // Narrower floats are summed in wider ones: of more ones than they count to, the mean is one and the variance none.
        let (t, f) = ("tensor<32x64x64x1xf16>", "tensor<1xf16>");
        let body = format!(
            "%s = \"stablehlo.constant\"() <{{value = dense<2.0> : {f}}}> : () -> {f}
             %o = \"stablehlo.constant\"() <{{value = dense<0.5> : {f}}}> : () -> {f}
             %n:3 = \"stablehlo.batch_norm_training\"(%a, %s, %o) <{{epsilon = 2.500000e-01 : f32, feature_index = 3 : i64}}> : ({t}, {f}, {f}) -> ({t}, {f}, {f})
             %r = \"stablehlo.negate\"(%n#0) : ({t}) -> {t}"
        );
        let compiled = compile(with(t, &body).expect("a module"), &Options::default(), &Target::default()).expect("a program");
        let ones: Vec<u8> = std::iter::repeat_n(0x3c00u16.to_le_bytes(), 32 * 64 * 64).flatten().collect();
        let found = run(&compiled, &vec![vec![ones]]).remove(0).remove(0);
        assert!(found.as_chunks::<2>().0.iter().all(|half| u16::from_le_bytes(*half) == 0xb800), "{:?}", &found[..8]);
    }

    /// For Hermitian A = UᴴU, solving UᴴX = A must give U, including
    /// its imaginary sign. A plain transpose gives a different result.
    #[test]
    fn a_complex_factor_and_its_adjoint_solve_agree() {
        use crate::compile::{Target, compile};
        use crate::fuse::tests::{B200, run};
        use crate::options::Options;
        for element in [Element::C64, Element::C128] {
            let t = format!("tensor<2x2x{element}>");
            let body = format!(
                "%u = \"stablehlo.cholesky\"(%a) <{{lower = false}}> : ({t}) -> {t}
                 %r = \"stablehlo.triangular_solve\"(%u, %a) <{{left_side = true, lower = false,
                   transpose_a = #stablehlo<transpose ADJOINT>, unit_diagonal = false}}> : ({t}, {t}) -> {t}"
            );
            let program = with(&t, &body).unwrap();
            let bytes = |values: [(f64, f64); 4]| {
                let mut out = vec![0; 4 * element.bytes()];
                for ((x, y), part) in values.into_iter().zip(out.chunks_mut(element.bytes())) {
                    Number::Complex(x, y).write(element, part);
                }
                out
            };
            let input = bytes([(4., 0.), (2., 2.), (2., -2.), (6., 0.)]);
            let want = bytes([(2., 0.), (1., 1.), (0., 0.), (2., 0.)]);
            for device in [None, Some(B200)] {
                let target = Target { device, devices: vec![0], ..Target::default() };
                let compiled = compile(program.clone(), &Options::default(), &target).unwrap();
                let found = run(&compiled, &vec![vec![input.clone()]]).remove(0).remove(0);
                for (x, y) in found.chunks(element.bytes()).zip(want.chunks(element.bytes())) {
                    assert_eq!(Number::read(element, x), Number::read(element, y));
                }
            }
        }
    }

    /// The packed tails and coefficients are public results too. One
    /// batch rotates the first column, the other has an empty first
    /// column and rotates the second.
    #[test]
    fn householder_qr_keeps_the_packed_reflectors() {
        use crate::compile::{Target, compile};
        use crate::fuse::tests::{B200, run};
        use crate::options::Options;
        let text = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2x3x2xf32>) -> (tensor<2x3x2xf32>, tensor<2x2xf32>, tensor<2x3x2xf32>)}> ({
          ^bb0(%a: tensor<2x3x2xf32>):
            %r:2 = "stablehlo.custom_call"(%a) <{call_target_name = "Qr", api_version = 1 : i32}> :
              (tensor<2x3x2xf32>) -> (tensor<2x3x2xf32>, tensor<2x2xf32>)
            %q = "stablehlo.custom_call"(%r#0, %r#1) <{call_target_name = "ProductOfElementaryHouseholderReflectors", api_version = 1 : i32}> :
              (tensor<2x3x2xf32>, tensor<2x2xf32>) -> tensor<2x3x2xf32>
            "func.return"(%r#0, %r#1, %q) : (tensor<2x3x2xf32>, tensor<2x2xf32>, tensor<2x3x2xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let program = Program::read(text.as_bytes()).unwrap();
        let a = [3f32, 0., 4., 5., 0., 0., 0., 3., 0., 0., 0., 4.];
        let packed = [-5., -4., 0.5, 3., 0., 0., 0., 3., 0., -4., 0., 1.];
        let tau = [1.6, 0., 0., 1.];
        let q = [-0.6, -0.8, -0.8, 0.6, 0., 0., 1., 0., 0., 0., 0., -1.];
        let input = vec![vec![a.into_iter().flat_map(f32::to_le_bytes).collect()]];
        for device in [None, Some(B200)] {
            let target = Target { device, devices: vec![0], ..Target::default() };
            let compiled = compile(program.clone(), &Options::default(), &target).unwrap();
            let found = run(&compiled, &input).remove(0);
            for (bytes, expected) in found.iter().zip([&packed[..], &tau[..], &q[..]]) {
                assert_eq!(bytes.len(), 4 * expected.len());
                for (part, want) in bytes.as_chunks::<4>().0.iter().zip(expected) {
                    let got = f32::from_le_bytes(*part);
                    assert!((got - want).abs() < 2e-6, "{got}, expected {want}");
                }
            }
        }
    }

    /// Eigenvectors are defined up to phase. Test the defining equations
    /// and column order on two odd-sized matrices with different spectra.
    #[test]
    fn parallel_jacobi_returns_ordered_orthogonal_eigenpairs() {
        use crate::compile::{Target, compile};
        use crate::fuse::tests::{B200, run};
        use crate::options::Options;
        let text = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2x3x3xf32>) -> (tensor<2x3x3xf32>, tensor<2x3xf32>)}> ({
          ^bb0(%a: tensor<2x3x3xf32>):
            %r:2 = "stablehlo.custom_call"(%a) <{call_target_name = "Eigh", api_version = 1 : i32,
              backend_config = "1,1,100,1e-6"}> : (tensor<2x3x3xf32>) -> (tensor<2x3x3xf32>, tensor<2x3xf32>)
            "func.return"(%r#0, %r#1) : (tensor<2x3x3xf32>, tensor<2x3xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let program = Program::read(text.as_bytes()).unwrap();
        let matrices = [[3f32, 1., 0., 1., 3., 0., 0., 0., 1.], [4., 1., -1., 1., 3., 1., -1., 1., 2.]];
        let input: Vec<_> = matrices.iter().flatten().enumerate().flat_map(|(i, &x)| {
            (if i % 3 > (i / 3) % 3 { f32::NAN } else { x }).to_le_bytes()
        }).collect();
        for device in [None, Some(B200)] {
            let target = Target { device, devices: vec![0], ..Target::default() };
            let compiled = compile(program.clone(), &Options::default(), &target).unwrap();
            let found = run(&compiled, &vec![vec![input.clone()]]).remove(0);
            let [vectors, values] = [0, 1].map(|i| {
                found[i].as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect::<Vec<_>>()
            });
            for (batch, a) in matrices.iter().enumerate() {
                let (v, w) = (&vectors[batch * 9..], &values[batch * 3..][..3]);
                assert!(w.is_sorted());
                for i in 0..3 {
                    for j in 0..3 {
                        let av: f32 = (0..3).map(|k| a[i * 3 + k] * v[k * 3 + j]).sum();
                        let vv: f32 = (0..3).map(|k| v[k * 3 + i] * v[k * 3 + j]).sum();
                        assert!((av - v[i * 3 + j] * w[j]).abs() < 2e-5, "{av}, {v:?}, {w:?}");
                        assert!((vv - f32::from(i == j)).abs() < 2e-5, "{vv}, {v:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn what_has_no_meaning_is_named() {
        assert!(with("tensor<?xf32>", "%r = \"stablehlo.negate\"(%a) : (tensor<?xf32>) -> tensor<?xf32>").is_err());
        // Floats that nothing is calculated with have an order all the same.
        for (order, unknown) in [("TOTALORDER", &[][..]), ("FLOAT", &["stablehlo.compare"][..])] {
            let program = with("tensor<4xf8E3M4>", &format!(
                "%c = \"stablehlo.compare\"(%a, %a) <{{comparison_direction = #stablehlo<comparison_direction LT>, \
                 compare_type = #stablehlo<comparison_type {order}>}}> : \
                 (tensor<4xf8E3M4>, tensor<4xf8E3M4>) -> tensor<4xi1>\n \
                 %r = \"stablehlo.select\"(%c, %a, %a) : (tensor<4xi1>, tensor<4xf8E3M4>, tensor<4xf8E3M4>) -> tensor<4xf8E3M4>"
            ));
            assert_eq!(program.expect("a module").unknown(), unknown);
        }
        // Windows an exabyte apart, of which two are inside.
        let windows = |by: i64| {
            let attrs = format!("window_dimensions = array<i64: 1>, window_strides = array<i64: {by}>, padding = dense<[[0, {by}]]>");
            let sum = "^bb0(%p: tensor<f32>, %q: tensor<f32>): %s = \"stablehlo.add\"(%p, %q) : (tensor<f32>, tensor<f32>) -> tensor<f32> \
                       \"stablehlo.return\"(%s) : (tensor<f32>) -> ()";
            let zero = "%z = \"stablehlo.constant\"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>";
            let ty = "(tensor<1xf32>, tensor<f32>) -> tensor<2xf32>";
            with("tensor<1xf32>", &format!(
                "{zero}\n %w = \"stablehlo.reduce_window\"(%a, %z) <{{{attrs} : tensor<1x2xi64>}}> ({{ {sum} }}) : {ty}\n \
                 %r = \"stablehlo.negate\"(%a) : (tensor<1xf32>) -> tensor<1xf32>"
            ))
        };
        assert!(windows(1).is_ok());
        assert!(windows(1 << 62).is_err());
    }
}
