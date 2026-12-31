//! Compact typed tensor-graph IR shared between Stage 5 (`rime-xla`) and Stage 6 (`rime-pjrt`).

use std::collections::{HashMap, HashSet, VecDeque};

use rime_ptx::codegen::abi::FormalKernelAbi;
use rime_ptx::codegen::hooks::Dtype as HookDtype;
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::tma::{BufferContract, BufferDType, KernelParamBinding};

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
            Self::F8E8M0Fnu => Some(HookDtype::F8E8M0),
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

    /// Storage element type for GEMM prologue `Stored::Elements(...)` (includes FP32 master weights
    /// and activations mapped to `MmaDType::Tf32` per `gemm::hooked::element_type`).
    pub const fn to_stored_mma_dtype(self) -> Option<MmaDType> {
        match self {
            Self::F32 => Some(MmaDType::Tf32),
            other => other.to_mma_dtype(),
        }
    }

    pub const fn to_buffer_dtype(self) -> Option<BufferDType> {
        Some(match self {
            Self::Bf16 => BufferDType::Bf16,
            Self::F16 => BufferDType::F16,
            Self::F32 => BufferDType::F32,
            Self::F64 => BufferDType::F64,
            Self::F8E4M3Fn => BufferDType::F8E4M3Fn,
            Self::F8E5M2 => BufferDType::F8E5M2,
            Self::F8E8M0Fnu => BufferDType::F8E8M0Fnu,
            Self::S8 => BufferDType::S8,
            Self::S32 => BufferDType::S32,
            Self::U32 => BufferDType::U32,
            Self::S64 => BufferDType::S64,
            Self::U64 => BufferDType::U64,
            Self::U8 => BufferDType::U8,
            Self::Pred => return None,
        })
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

    pub fn to_buffer_contract(&self) -> Option<BufferContract> {
        if self.dims.is_empty() || self.dims.len() > 5 {
            return None;
        }
        let dtype = self.dtype.to_buffer_dtype()?;
        let mut dims = [0u64; 5];
        for (i, &d) in self.dims.iter().enumerate() {
            if d == 0 {
                return None;
            }
            dims[i] = d;
        }
        Some(BufferContract { dtype, rank: self.dims.len() as u8, dims })
    }
}

/// Returns `true` when `attrs` declares any key more than once.
pub(crate) fn has_duplicate_attrs(attrs: &[(String, AttrVal)]) -> bool {
    let mut seen: HashSet<&str> = HashSet::with_capacity(attrs.len());
    !attrs.iter().all(|(k, _)| seen.insert(k.as_str()))
}

/// Replaces the first attribute matching `key` or appends `(key, val)`.
pub(crate) fn set_attr(attrs: &mut Vec<(String, AttrVal)>, key: &str, val: AttrVal) {
    if let Some((_, slot)) = attrs.iter_mut().find(|(k, _)| k == key) {
        *slot = val;
    } else {
        attrs.push((key.to_owned(), val));
    }
}

/// Validates candidate `SlotShape` operands and results against a planned `FormalKernelAbi`
/// with explicit `free_scalars`.
pub(crate) fn validate_abi_slots_with_scalars(
    abi: &FormalKernelAbi,
    operands: &[SlotShape],
    results: &[SlotShape],
    free_scalars: &[KernelParamBinding],
    target: NvidiaTargetFacts,
) -> bool {
    let to_buf = |s: &SlotShape| Shape::new(s.dtype, s.composite_dims.clone()).to_buffer_contract();
    let Some(args) = operands.iter().map(to_buf).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let Some(rets) = results.iter().map(to_buf).collect::<Option<Vec<_>>>() else {
        return false;
    };
    abi.eval_launch(target.target_sm, &args, &rets, free_scalars, Some(&[])).is_ok()
}

/// Validates candidate `SlotShape` operands and results against a planned `FormalKernelAbi`.
pub(crate) fn validate_abi_slots(
    abi: &FormalKernelAbi,
    operands: &[SlotShape],
    results: &[SlotShape],
    target: NvidiaTargetFacts,
) -> bool {
    validate_abi_slots_with_scalars(abi, operands, results, &[], target)
}

/// Launch and accuracy control attributes shared across Stage 4 `rows` composites.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowLaunchAttrs {
    pub accurate: bool,
    pub uses_pdl: bool,
    pub threads_per_block: u32,
    pub row_width_hint: u32,
}

impl RowLaunchAttrs {
    /// Consumes a recognized row-launch attribute (`accurate`, `uses_pdl`, `threads_per_block`,
    /// `row_width_hint`). Returns `Some(true)` if consumed, `Some(false)` if unrecognized, or
    /// `None` on wrong value type or out-of-range integer.
    pub(crate) fn parse_attr(
        &mut self,
        key: &str,
        val: &AttrVal,
        allow_accurate: bool,
        allow_row_width_hint: bool,
    ) -> Option<bool> {
        match key {
            "accurate" if allow_accurate => {
                let AttrVal::Bool(b) = val else { return None };
                self.accurate = *b;
                Some(true)
            }
            "uses_pdl" => {
                let AttrVal::Bool(b) = val else { return None };
                self.uses_pdl = *b;
                Some(true)
            }
            "threads_per_block" => {
                let AttrVal::I64(x) = val else { return None };
                self.threads_per_block = u32::try_from(*x).ok()?;
                Some(true)
            }
            "row_width_hint" if allow_row_width_hint => {
                let AttrVal::I64(x) = val else { return None };
                self.row_width_hint = u32::try_from(*x).ok()?;
                Some(true)
            }
            _ => Some(false),
        }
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

    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(v),
            Self::U32(v) => Some(i64::from(v)),
            Self::F32(_) | Self::F64(_) | Self::Bool(_) => None,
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

/// StableHLO / HLO `gather` dimension numbers and slice sizes, shared across Stage 5
/// (`HloGatherInstruction`) and Stage 6 (`rime-pjrt::Gather`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GatherDims {
    pub offset_dims: Vec<usize>,
    pub collapsed_slice_dims: Vec<usize>,
    pub start_index_map: Vec<usize>,
    pub index_vector_dim: usize,
    pub slice_sizes: Vec<u64>,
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
    /// Monotonic `0..dims[dim]` index tensor along `dim` (HLO/StableHLO `iota`).
    Iota { dim: usize },
    /// Indexed slice gather `(operand, start_indices) -> out` (HLO/StableHLO `gather`).
    Gather(GatherDims),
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

    pub fn bound_slot(&self, v: ValueId) -> SlotShape {
        let sh = self.value_shape(v);
        SlotShape::bound(v, sh.dtype, sh.dims.clone())
    }

    pub fn bound_slots(&self, vals: &[ValueId]) -> Vec<SlotShape> {
        vals.iter().map(|&v| self.bound_slot(v)).collect()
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
    /// Validates structural SSA, sequential node IDs, value-index bounds, exact op arities, and
    /// axis/rank invariants so downstream matchers and untrusted wire callers never observe cycles,
    /// undefined values, or out-of-bounds operand indexing.
    pub fn validate(&self) -> Result<(), String> {
        let mut defined = vec![false; self.values.len()];
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.id.0 as usize != idx {
                return Err(format!("node id {} does not match sequential index {idx}", node.id.0));
            }
            for &op in &node.operands {
                let oi = op.0 as usize;
                if oi >= self.values.len() {
                    return Err(format!("node {idx} operand ValueId {oi} out of range"));
                }
                if !defined[oi] {
                    return Err(format!(
                        "node {idx} operand ValueId {oi} is not defined earlier (SSA violation)"
                    ));
                }
            }
            validate_op_arity(self, idx, node)?;
            for &res in &node.results {
                let ri = res.0 as usize;
                if ri >= self.values.len() {
                    return Err(format!("node {idx} result ValueId {ri} out of range"));
                }
                if defined[ri] {
                    return Err(format!("ValueId {ri} defined more than once"));
                }
                defined[ri] = true;
            }
        }
        for &out in &self.outputs {
            let oi = out.0 as usize;
            if oi >= self.values.len() || !defined[oi] {
                return Err(format!("graph output ValueId {oi} is out of range or undefined"));
            }
        }
        Ok(())
    }
}

fn validate_op_arity(graph: &Graph, idx: usize, node: &Node) -> Result<(), String> {
    let (ops, rets) = (node.operands.len(), node.results.len());
    let expect = |want_ops: usize, want_rets: usize, label: &str| -> Result<(), String> {
        if ops != want_ops || rets != want_rets {
            return Err(format!(
                "node {idx} ({label}) expects ({want_ops} ops, {want_rets} rets), got ({ops}, {rets})"
            ));
        }
        Ok(())
    };
    match &node.op {
        Op::Parameter(_) => expect(0, 1, "Parameter")?,
        Op::Constant(_) => expect(0, 1, "Constant")?,
        Op::Iota { dim } => {
            expect(0, 1, "Iota")?;
            let r = graph.value_shape(node.results[0]).rank();
            if *dim >= r {
                return Err(format!("node {idx} Iota dim {dim} out of range for rank {r}"));
            }
        }
        Op::Unary(_) => expect(1, 1, "Unary")?,
        Op::Binary(_) => expect(2, 1, "Binary")?,
        Op::Compare(_) => expect(2, 1, "Compare")?,
        Op::Select => expect(3, 1, "Select")?,
        Op::Clamp => expect(3, 1, "Clamp")?,
        Op::Convert => expect(1, 1, "Convert")?,
        Op::Bitcast => expect(1, 1, "Bitcast")?,
        Op::Broadcast { dims } => {
            expect(1, 1, "Broadcast")?;
            let src_r = graph.value_shape(node.operands[0]).rank();
            let dst_r = graph.value_shape(node.results[0]).rank();
            if dims.len() != src_r || dims.iter().any(|&d| d >= dst_r) {
                return Err(format!("node {idx} invalid Broadcast dims {dims:?}"));
            }
        }
        Op::Reshape => expect(1, 1, "Reshape")?,
        Op::Transpose { perm } => {
            expect(1, 1, "Transpose")?;
            let src_r = graph.value_shape(node.operands[0]).rank();
            if perm.len() != src_r || perm.iter().any(|&d| d >= src_r) {
                return Err(format!("node {idx} invalid Transpose perm {perm:?}"));
            }
        }
        Op::Slice { starts, limits, strides } => {
            expect(1, 1, "Slice")?;
            let src_r = graph.value_shape(node.operands[0]).rank();
            if starts.len() != src_r || limits.len() != src_r || strides.len() != src_r {
                return Err(format!("node {idx} Slice bounds length does not match rank {src_r}"));
            }
        }
        Op::Concatenate { dim } => {
            if ops == 0 || rets != 1 {
                return Err(format!("node {idx} Concatenate expects >=1 ops and 1 ret"));
            }
            let dst_r = graph.value_shape(node.results[0]).rank();
            if *dim >= dst_r {
                return Err(format!("node {idx} Concatenate dim {dim} out of range for rank {dst_r}"));
            }
        }
        Op::Dot(_) => expect(2, 1, "Dot")?,
        Op::Reduce { dims, .. } => {
            expect(1, 1, "Reduce")?;
            let src_r = graph.value_shape(node.operands[0]).rank();
            if dims.iter().any(|&d| d >= src_r) {
                return Err(format!("node {idx} Reduce dims {dims:?} out of range for rank {src_r}"));
            }
        }
        Op::Gather(g) => {
            expect(2, 1, "Gather")?;
            let data_r = graph.value_shape(node.operands[0]).rank();
            let starts_r = graph.value_shape(node.operands[1]).rank();
            let out_r = graph.value_shape(node.results[0]).rank();
            if g.slice_sizes.len() != data_r
                || g.collapsed_slice_dims.iter().any(|&d| d >= data_r)
                || g.start_index_map.iter().any(|&d| d >= data_r)
                || g.offset_dims.iter().any(|&d| d >= out_r)
                || g.index_vector_dim > starts_r
            {
                return Err(format!("node {idx} invalid Gather dims {g:?}"));
            }
        }
        Op::Composite { .. } | Op::Opaque { .. } => {}
    }
    Ok(())
}

/// Exact IEEE-754 round-to-nearest-even from `f32` to `bf16` (stored back as exact `f32`).
fn round_f32_to_bf16_rne(x: f32) -> f32 {
    let bits = x.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        // Inf stays Inf; quieten NaN payload in top 16 bits.
        let mant = bits & 0x007f_ffff;
        let out = if mant == 0 { bits & 0xffff_0000 } else { (bits & 0xffff_0000) | 0x0040_0000 };
        return f32::from_bits(out);
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(rounded)
}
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
                if u.last() != Some(&node.id) {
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

    /// Iteratively unwraps trivial same-value layout wrappers (`Broadcast`, `Reshape`) and
    /// semantics-preserving or exact-rounded `Convert` steps when inspecting a scalar constant.
    ///
    /// Never strips narrowing conversions without applying their exact IEEE rounding (e.g.
    /// `f32 -> bf16` uses exact round-to-nearest-even; unsupported narrowings return `None`).
    pub fn scalar_const(&self, graph: &Graph, mut v: ValueId) -> Option<ScalarConst> {
        let mut casts: Vec<Dtype> = Vec::new();
        let mut base: Option<ScalarConst> = None;
        let mut seen: HashSet<ValueId> = HashSet::new();
        while seen.insert(v) {
            let (nid, _) = self.producer_of(v)?;
            let node = graph.node(nid);
            match &node.op {
                Op::Constant(c) => {
                    base = Some(*c);
                    break;
                }
                Op::Broadcast { .. } | Op::Reshape => {
                    v = *node.operands.first()?;
                }
                Op::Convert => {
                    casts.push(graph.value_shape(v).dtype);
                    v = *node.operands.first()?;
                }
                _ => return None,
            }
        }
        let mut val = base?;
        for dst in casts.into_iter().rev() {
            val = match dst {
                Dtype::F32 => ScalarConst::F32(val.as_f32_bits()?),
                Dtype::F64 => ScalarConst::F64(val.as_f64()?.to_bits()),
                Dtype::Bf16 => {
                    let f = f32::from_bits(val.as_f32_bits()?);
                    ScalarConst::F32(round_f32_to_bf16_rne(f).to_bits())
                }
                _ => return None,
            };
        }
        Some(val)
    }
}

impl Graph {
    /// Multiply-add FLOPs of every `Op::Dot` in `nodes` (`2 * batch * lhs_non * rhs_non * contract`),
    /// matching Dew's `instrumentation._dot_flops`.
    pub fn replaced_dot_flops(&self, nodes: &[NodeId]) -> f64 {
        let mut total = 0.0f64;
        for &nid in nodes {
            let Some(node) = self.nodes.get(nid.0 as usize) else {
                continue;
            };
            let Op::Dot(ref d) = node.op else {
                continue;
            };
            if node.operands.len() < 2 {
                continue;
            }
            let lhs = &self.value_shape(node.operands[0]).dims;
            let rhs = &self.value_shape(node.operands[1]).dims;
            let prod = |dims: &[u64], idxs: &[usize]| -> f64 {
                idxs.iter()
                    .fold(1.0f64, |acc, &i| acc * (dims.get(i).copied().unwrap_or(0) as f64))
            };
            let non_prod = |dims: &[u64], a: &[usize], b: &[usize]| -> f64 {
                dims.iter().enumerate().fold(1.0f64, |acc, (i, &dim)| {
                    if a.contains(&i) || b.contains(&i) {
                        acc
                    } else {
                        acc * (dim as f64)
                    }
                })
            };
            let batch = prod(lhs, &d.lhs_batch);
            let contract = prod(lhs, &d.lhs_contract);
            let lhs_non = non_prod(lhs, &d.lhs_batch, &d.lhs_contract);
            let rhs_non = non_prod(rhs, &d.rhs_batch, &d.rhs_contract);
            total += 2.0 * batch * lhs_non * rhs_non * contract;
        }
        total
    }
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
    /// Model multiply-add FLOPs represented by this fused launch (0.0 for non-contraction ops).
    pub model_flops: f64,
    /// Hardware multiply-add FLOPs executed by this fused launch.
    pub hardware_flops: f64,
}

impl Replacement {
    pub fn new(
        anchor: NodeId,
        replaced_nodes: Vec<NodeId>,
        composite_name: impl Into<String>,
        attrs: Vec<(String, AttrVal)>,
        operands: Vec<SlotShape>,
        results: Vec<SlotShape>,
        estimated_saved_seconds: f64,
    ) -> Self {
        Self {
            anchor,
            replaced_nodes,
            composite_name: composite_name.into(),
            attrs,
            operands,
            results,
            estimated_saved_seconds,
            model_flops: 0.0,
            hardware_flops: 0.0,
        }
    }
}

/// Full output of [`crate::rewrite_graph`].
#[derive(Debug, Clone, Default)]
pub struct RewritePlan {
    pub replacements: Vec<Replacement>,
}
