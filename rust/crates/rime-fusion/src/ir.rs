//! Compact typed tensor-graph IR shared between Stage 5 (`rime-xla`) and Stage 6 (`rime-pjrt`).

use std::collections::{HashMap, HashSet, VecDeque};

use rime_ptx::codegen::hooks::Dtype as HookDtype;
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::reduction::ReductionIoDType;

/// Index of a value in [`Graph::values`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

/// Index of a node in [`Graph::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u32);

/// Scalar element dtype across HLO, StableHLO, and Rime kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    F64,
    F8E4M3Fn,
    F8E5M2,
    F8E8M0Fnu,
    S8,
    S32,
    U32,
    S64,
    U64,
    Pred,
    U8,
}

impl Dtype {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F8E4M3Fn | Self::F8E5M2 | Self::F8E8M0Fnu | Self::S8 | Self::Pred | Self::U8 => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::S32 | Self::U32 => 4,
            Self::F64 | Self::S64 | Self::U64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::Bf16 | Self::F16 | Self::F32 | Self::F64 | Self::F8E4M3Fn | Self::F8E5M2
        )
    }

    pub const fn to_hook_dtype(self) -> Option<HookDtype> {
        match self {
            Self::F32 => Some(HookDtype::F32),
            Self::Bf16 => Some(HookDtype::Bf16),
            Self::F16 => Some(HookDtype::F16),
            Self::F8E4M3Fn => Some(HookDtype::F8E4M3),
            Self::F8E5M2 => Some(HookDtype::F8E5M2),
            Self::Pred => Some(HookDtype::Pred),
            Self::U8 => Some(HookDtype::U8),
            Self::U32 => Some(HookDtype::U32),
            _ => None,
        }
    }

    pub const fn to_mma_dtype(self) -> Option<MmaDType> {
        match self {
            Self::Bf16 => Some(MmaDType::Bf16),
            Self::F16 => Some(MmaDType::F16),
            Self::F8E4M3Fn => Some(MmaDType::F8E4M3),
            Self::F8E5M2 => Some(MmaDType::F8E5M2),
            _ => None,
        }
    }

    pub const fn to_row_io_dtype(self) -> Option<ReductionIoDType> {
        match self {
            Self::Bf16 => Some(ReductionIoDType::Bf16),
            Self::F16 => Some(ReductionIoDType::F16),
            Self::F32 => Some(ReductionIoDType::F32),
            _ => None,
        }
    }

    pub const fn wire_tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F8E4M3Fn => "f8_e4m3fn",
            Self::F8E5M2 => "f8_e5m2",
            Self::F8E8M0Fnu => "f8_e8m0fnu",
            Self::S8 => "s8",
            Self::S32 => "s32",
            Self::U32 => "u32",
            Self::S64 => "s64",
            Self::U64 => "u64",
            Self::Pred => "pred",
            Self::U8 => "u8",
        }
    }
}

/// Static tensor shape and element dtype.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    pub dtype: Dtype,
    pub dims: Vec<u64>,
}

impl Shape {
    pub fn new(dtype: Dtype, dims: impl Into<Vec<u64>>) -> Self {
        Self { dtype, dims: dims.into() }
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn num_elements(&self) -> Option<u64> {
        self.dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }

    pub fn byte_size(&self) -> Option<u64> {
        self.num_elements()?.checked_mul(self.dtype.byte_width() as u64)
    }
}

/// Scalar or splat constant payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarConst {
    F32(u32),
    F64(u64),
    I64(i64),
    U32(u32),
    Bool(bool),
}

impl ScalarConst {
    pub fn from_f32(v: f32) -> Self {
        Self::F32(v.to_bits())
    }

    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F32(b) => Some(f32::from_bits(b) as f64),
            Self::F64(b) => Some(f64::from_bits(b)),
            Self::I64(v) => Some(v as f64),
            Self::U32(v) => Some(v as f64),
            Self::Bool(_) => None,
        }
    }

    pub fn as_f32_bits(self) -> Option<u32> {
        match self {
            Self::F32(b) => Some(b),
            Self::F64(b) => Some((f64::from_bits(b) as f32).to_bits()),
            Self::I64(v) => Some((v as f32).to_bits()),
            Self::U32(v) => Some((v as f32).to_bits()),
            Self::Bool(_) => None,
        }
    }
}

/// Typed composite attribute value matching `rime_xla::wire::AttrValue`.
#[derive(Debug, Clone, PartialEq)]
pub enum AttrVal {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(String),
    I64List(Vec<i64>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Exp2,
    Log,
    Log2,
    Sqrt,
    Rsqrt,
    Recip,
    Tanh,
    Sigmoid,
    Silu,
    GeluTanh,
    Erf,
    Floor,
    Ceil,
    RoundEven,
    Trunc,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceKind {
    Sum,
    Max,
    Min,
    Prod,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DotDims {
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub lhs_contract: Vec<usize>,
    pub rhs_contract: Vec<usize>,
}

/// Operation kind of a [`Node`].
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Parameter(u32),
    Constant(ScalarConst),
    Unary(UnaryOp),
    Binary(BinaryOp),
    Compare(CompareOp),
    Select,
    Clamp,
    Convert,
    Bitcast,
    /// Operand axis `i` maps to result axis `dims[i]` (HLO/StableHLO `broadcast_in_dim`).
    Broadcast { dims: Vec<usize> },
    Reshape,
    /// Result axis `i` comes from operand axis `perm[i]`.
    Transpose { perm: Vec<usize> },
    Slice { starts: Vec<u64>, limits: Vec<u64>, strides: Vec<u64> },
    Concatenate { dim: usize },
    Dot(DotDims),
    Reduce { dims: Vec<usize>, kind: ReduceKind },
    Composite { name: String, version: u32, attrs: Vec<(String, AttrVal)> },
    /// Unrecognized / side-effectful / collective barrier. Never fused across.
    Opaque { opcode: String },
}

impl Op {
    /// Whether this op is purely elementwise (maps element `i` of each operand to element `i` of
    /// its single result with no cross-element dependencies).
    pub fn is_elementwise(&self) -> bool {
        matches!(
            self,
            Self::Constant(_)
                | Self::Unary(_)
                | Self::Binary(_)
                | Self::Compare(_)
                | Self::Select
                | Self::Clamp
                | Self::Convert
                | Self::Bitcast
        )
    }
}

/// One SSA instruction in a [`Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub op: Op,
    pub operands: Vec<ValueId>,
    pub results: Vec<ValueId>,
}

/// A flat topological SSA computation graph.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub values: Vec<Shape>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<ValueId>,
}

impl Graph {
    pub fn value_shape(&self, v: ValueId) -> &Shape {
        &self.values[v.0 as usize]
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    /// Convenience builder helper for tests and frontend adapters.
    pub fn push_node(&mut self, op: Op, operands: Vec<ValueId>, result_shapes: Vec<Shape>) -> (NodeId, Vec<ValueId>) {
        let id = NodeId(self.nodes.len() as u32);
        let mut results = Vec::with_capacity(result_shapes.len());
        for shape in result_shapes {
            let vid = ValueId(self.values.len() as u32);
            self.values.push(shape);
            results.push(vid);
        }
        self.nodes.push(Node { id, op, operands, results: results.clone() });
        (id, results)
    }
}

/// Precomputed def-use and topological reachability index over a [`Graph`].
#[derive(Debug)]
pub struct GraphIndex {
    /// For each [`ValueId`], the `(NodeId, result_slot)` that defines it.
    pub producer: Vec<Option<(NodeId, usize)>>,
    /// For each [`ValueId`], the ordered list of [`NodeId`]s consuming it.
    pub users: Vec<Vec<NodeId>>,
    /// Set of [`ValueId`]s returned by the enclosing computation.
    pub graph_outputs: HashSet<ValueId>,
    /// Topological position of each [`NodeId`] in `graph.nodes`.
    pub topo_pos: HashMap<NodeId, usize>,
}

impl GraphIndex {
    pub fn build(graph: &Graph) -> Self {
        let mut producer = vec![None; graph.values.len()];
        let mut users = vec![Vec::new(); graph.values.len()];
        let mut topo_pos = HashMap::with_capacity(graph.nodes.len());

        for (pos, node) in graph.nodes.iter().enumerate() {
            topo_pos.insert(node.id, pos);
            for (slot, &res) in node.results.iter().enumerate() {
                producer[res.0 as usize] = Some((node.id, slot));
            }
            for &op in &node.operands {
                let u = &mut users[op.0 as usize];
                if !u.contains(&node.id) {
                    u.push(node.id);
                }
            }
        }
        let graph_outputs = graph.outputs.iter().copied().collect();
        Self { producer, users, graph_outputs, topo_pos }
    }

    pub fn producer_of(&self, v: ValueId) -> Option<(NodeId, usize)> {
        self.producer.get(v.0 as usize).copied().flatten()
    }

    pub fn users_of(&self, v: ValueId) -> &[NodeId] {
        self.users.get(v.0 as usize).map_or(&[], Vec::as_slice)
    }

    pub fn is_graph_output(&self, v: ValueId) -> bool {
        self.graph_outputs.contains(&v)
    }

    /// True if `v` has any consumer outside `region` or is an output of the enclosing graph.
    pub fn escapes(&self, v: ValueId, region: &HashSet<NodeId>) -> bool {
        self.is_graph_output(v) || self.users_of(v).iter().any(|u| !region.contains(u))
    }

    /// Returns true if `target` is reachable by walking forward edges from any node in `sources`.
    /// Used to guarantee fusing a candidate region introduces no cycle in the DAG.
    pub fn reaches_any(&self, graph: &Graph, sources: &[NodeId], targets: &HashSet<NodeId>) -> bool {
        let max_target_pos = match targets.iter().filter_map(|t| self.topo_pos.get(t)).max() {
            Some(&p) => p,
            None => return false,
        };
        let mut seen: HashSet<NodeId> = HashSet::new();
        let mut queue: VecDeque<NodeId> = VecDeque::new();
        for &s in sources {
            if seen.insert(s) {
                queue.push_back(s);
            }
        }
        while let Some(cur) = queue.pop_front() {
            if targets.contains(&cur) {
                return true;
            }
            if self.topo_pos.get(&cur).copied().unwrap_or(usize::MAX) > max_target_pos {
                continue;
            }
            for &res in &graph.node(cur).results {
                for &u in self.users_of(res) {
                    if seen.insert(u) {
                        queue.push_back(u);
                    }
                }
            }
        }
        false
    }

    /// Unwraps trivial same-value layout wrappers (single-element broadcast, identity reshape)
    /// when inspecting a scalar constant.
    pub fn scalar_const(&self, graph: &Graph, mut v: ValueId) -> Option<ScalarConst> {
        for _ in 0..8 {
            let (nid, _) = self.producer_of(v)?;
            let node = graph.node(nid);
            match &node.op {
                Op::Constant(c) => return Some(*c),
                Op::Broadcast { .. } | Op::Reshape => {
                    v = *node.operands.first()?;
                }
                Op::Convert => {
                    let inner = self.scalar_const(graph, *node.operands.first()?)?;
                    let target = graph.value_shape(v).dtype;
                    return match target {
                        Dtype::F32 | Self::BF16_OR_F16_MARKER => inner.as_f32_bits().map(ScalarConst::F32),
                        Dtype::F64 => inner.as_f64().map(|x| ScalarConst::F64(x.to_bits())),
                        _ => None,
                    };
                }
                _ => return None,
            }
        }
        None
    }

    const BF16_OR_F16_MARKER: Dtype = Dtype::Bf16;
}

/// Optional view adaptation between a graph value's shape and a composite slot's expected rank.
///
/// For operands, `value` is always `Some(vid)`. For results, `Some(vid)` binds the composite's
/// result slot to an existing graph value being replaced, while `None` denotes an auxiliary
/// kernel output (such as `stat0`/`lse`/`lse_tail` on forward norms/attention) that the caller
/// materializes as an unused tuple slot when constructing the composite call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotShape {
    pub value: Option<ValueId>,
    pub dtype: Dtype,
    /// Shape passed to / returned by the `rime.*` composite (e.g. flattened `[M, K]` for a
    /// `[B, S, K]` tensor). Equal to `graph.value_shape(value)` when no reshape is needed.
    pub composite_dims: Vec<u64>,
}

impl SlotShape {
    pub fn bound(value: ValueId, dtype: Dtype, composite_dims: Vec<u64>) -> Self {
        Self { value: Some(value), dtype, composite_dims }
    }

    pub fn auxiliary(dtype: Dtype, composite_dims: Vec<u64>) -> Self {
        Self { value: None, dtype, composite_dims }
    }
}

/// One composite replacement produced by [`crate::rewrite_graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct Replacement {
    /// Original anchor node (e.g. `Dot`, `Reduce`, or `Composite`) for deterministic ordering.
    pub anchor: NodeId,
    /// Nodes privately absorbed by this replacement (safe for the caller to erase after splicing).
    /// Replayed shared prologue nodes are intentionally NOT in this list.
    pub replaced_nodes: Vec<NodeId>,
    /// Target `rime.*` composite name matching `rime_xla::schema`.
    pub composite_name: String,
    /// Canonical composite attributes (including `"hook"`, `"prologue_a"`, `"prologue_b"`).
    pub attrs: Vec<(String, AttrVal)>,
    /// Positional operand slots passed to the composite.
    pub operands: Vec<SlotShape>,
    /// Positional result slots replacing the corresponding original graph values.
    pub results: Vec<SlotShape>,
    /// Positive when CM02 estimates the fused replacement saves runtime over unfused execution.
    pub estimated_saved_seconds: f64,
}

/// Full output of [`crate::rewrite_graph`].
#[derive(Debug, Clone, Default)]
pub struct RewritePlan {
    pub replacements: Vec<Replacement>,
}
