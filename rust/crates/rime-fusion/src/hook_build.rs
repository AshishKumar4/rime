//! Compiles entrywise tensor-graph subgraphs over a logical 2D tile `[rows, cols]` into canonical
//! `rime_ptx::codegen::hooks::Program`s (reused across GEMM prologues, GEMM epilogues, and row-norm
//! hooks).

use std::collections::HashMap;

use rime_ptx::codegen::hooks::{
    Axis, Binary, Builder, Compare, Dtype as HookDtype, Index, Logic, Program, Unary, Value as HookVal,
};

use crate::ir::{BinaryOp, CompareOp, Dtype, Graph, GraphIndex, NodeId, Op, Shape, SlotShape, UnaryOp, ValueId};

/// Result of compiling a subgraph into a canonical `hooks::Program`.
#[derive(Debug, Clone)]
pub struct CompiledHook {
    pub program: Program,
    /// Side operands in exact `Program::sides()` declaration order, with the rank expected by
    /// `Program::side_specs` (broadcast/unit dimensions stripped to match `Index`).
    pub sides: Vec<SlotShape>,
    /// Graph values corresponding to each output of `program.outputs()` in order.
    pub outputs: Vec<SlotShape>,
}

/// Logical 2D coordinate grid `[rows, cols]` that a hook evaluates over.
#[derive(Debug, Clone)]
pub struct TileGrid {
    pub rows: u64,
    pub cols: u64,
    /// Original leading dimensions that flatten to `rows` (e.g. `[B, S]` -> `rows = B * S`).
    pub row_dims: Vec<u64>,
}

impl TileGrid {
    pub fn from_2d(rows: u64, cols: u64) -> Self {
        Self { rows, cols, row_dims: vec![rows] }
    }

    pub fn from_shape(shape: &Shape) -> Option<Self> {
        if shape.dims.is_empty() {
            return None;
        }
        let cols = *shape.dims.last()?;
        let row_dims = shape.dims[..shape.dims.len() - 1].to_vec();
        let rows = row_dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
        if rows == 0 || cols == 0 {
            return None;
        }
        Some(Self { rows, cols, row_dims })
    }

    /// True if `shape` has the exact same logical `[rows, cols]` element grid (either `[rows, cols]`
    /// directly or `[*row_dims, cols]`).
    pub fn matches_element_grid(&self, shape: &Shape) -> bool {
        if shape.dims.as_slice() == [self.rows, self.cols] {
            return true;
        }
        if shape.dims.len() == self.row_dims.len() + 1
            && shape.dims[..self.row_dims.len()] == self.row_dims[..]
            && shape.dims[self.row_dims.len()] == self.cols
        {
            return true;
        }
        false
    }
}

/// Unwraps lossless float widening casts (`bf16 -> f32`, `f16 -> f32`), since `hooks::Builder::read`
/// always widens BF16/F16 side buffers to F32 in registers bit-identically.
fn unwrap_lossless_widen(graph: &Graph, index: &GraphIndex, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        if let Some((nid, _)) = index.producer_of(v)
            && matches!(graph.node(nid).op, Op::Convert)
            && let Some(&src) = graph.node(nid).operands.first()
        {
            let src_dt = graph.value_shape(src).dtype;
            let dst_dt = graph.value_shape(v).dtype;
            if dst_dt == Dtype::F32 && matches!(src_dt, Dtype::Bf16 | Dtype::F16) {
                v = src;
                continue;
            }
        }
        break;
    }
    v
}

/// Unwraps pure unit-dimension broadcasts/reshapes (e.g. `[256] -> [1, 1, 256]`) that keep the
/// exact same element count and contiguous order, plus lossless float widening casts.
fn unwrap_unit_shape_and_widen(graph: &Graph, index: &GraphIndex, mut v: ValueId) -> ValueId {
    for _ in 0..6 {
        v = unwrap_lossless_widen(graph, index, v);
        if let Some((nid, _)) = index.producer_of(v) {
            let node = graph.node(nid);
            if matches!(node.op, Op::Broadcast { .. } | Op::Reshape)
                && let Some(&src) = node.operands.first()
                && graph.value_shape(src).num_elements() == graph.value_shape(v).num_elements()
            {
                v = src;
                continue;
            }
        }
        break;
    }
    v
}
/// Infers how a side tensor (possibly reached through lossless widening `Convert`, `Broadcast`, or
/// `Reshape`, including JAX/XLA's `Reshape(Broadcast)` lowerings of `jnp.repeat` / `jnp.tile`)
/// maps onto `grid`, returning `(source_value, hooks::Index, stripped_dims_for_abi)`.
pub fn resolve_side_index(
    graph: &Graph,
    index: &GraphIndex,
    value: ValueId,
    grid: &TileGrid,
) -> Option<(ValueId, Index, Vec<u64>)> {
    let mut cur = unwrap_lossless_widen(graph, index, value);
    // Unwrap explicit Convert / Broadcast / Reshape that project a smaller tensor onto `grid`.
    for _ in 0..8 {
        cur = unwrap_lossless_widen(graph, index, cur);
        if let Some((nid, _)) = index.producer_of(cur) {
            let node = graph.node(nid);
            match &node.op {
                Op::Broadcast { dims } => {
                    let src = unwrap_lossless_widen(graph, index, *node.operands.first()?);
                    let src_shape = graph.value_shape(src);
                    let dst_shape = graph.value_shape(cur);
                    if let Some((idx, abi_dims)) =
                        broadcast_to_index(src_shape, dst_shape, dims, grid)
                    {
                        let leaf = unwrap_unit_shape_and_widen(graph, index, src);
                        return Some((leaf, idx, abi_dims));
                    }
                    // Continue unwrapping chained broadcasts/reshapes if the inner tensor is simpler.
                    cur = src;
                    continue;
                }
                Op::Reshape => {
                    let mid = unwrap_lossless_widen(graph, index, *node.operands.first()?);
                    let mid_shape = graph.value_shape(mid);
                    let dst_shape = graph.value_shape(cur);
                    // Recognize XLA's `Reshape(Broadcast(src))` for column-blocked repeat
                    // (`[*row_dims, streams] -> [*row_dims, streams, span] -> [*row_dims, cols]`)
                    // and row-periodic tile (`[period, cols] -> [repeats, period, cols] -> [rows, cols]`).
                    if grid.matches_element_grid(dst_shape)
                        && let Some((bid, _)) = index.producer_of(mid)
                        && let Op::Broadcast { dims: bdims } = &graph.node(bid).op
                        && let Some(&bsrc_raw) = graph.node(bid).operands.first()
                    {
                        let bsrc = unwrap_lossless_widen(graph, index, bsrc_raw);
                        if let Some((idx, abi_dims)) =
                            reshape_broadcast_to_index(graph.value_shape(bsrc), mid_shape, bdims, grid)
                        {
                            return Some((bsrc, idx, abi_dims));
                        }
                    }
                    if let Some((idx, abi_dims)) = direct_shape_to_index(mid_shape, grid) {
                        // Guard against non-trivial reshapes that change element ordering on
                        // multi-dimensional tensors; only unwrap when rank drops to a canonical
                        // scalar/row/col/element/block-stream view preserving contiguous layout.
                        if mid_shape.num_elements() == dst_shape.num_elements() {
                            return Some((mid, idx, abi_dims));
                        }
                    }
                }
                _ => {}
            }
        }
        break;
    }

    let shape = graph.value_shape(cur);
    let (idx, abi_dims) = direct_shape_to_index(shape, grid)?;
    Some((cur, idx, abi_dims))
}

/// Recognizes XLA's canonical `Reshape(Broadcast(src, bdims) -> mid) -> grid` patterns:
/// 1. Column-blocked repeat (`jnp.repeat(x, span, axis=-1)`):
///    `src = [*row_dims, streams]` (or `[rows, streams]`),
///    `mid = [*row_dims, streams, span]`, `bdims = [0..src.rank()]`, `streams * span == grid.cols`.
/// 2. Row-periodic tile (`jnp.tile(w, (repeats, 1))`):
///    `src = [period, cols]`, `mid = [repeats, period, cols]`, `bdims = [1, 2]`,
///    `repeats * period == grid.rows`.
fn reshape_broadcast_to_index(
    src: &Shape,
    mid: &Shape,
    bdims: &[usize],
    grid: &TileGrid,
) -> Option<(Index, Vec<u64>)> {
    if mid.num_elements() != grid.rows.checked_mul(grid.cols) {
        return None;
    }
    // Pattern 1: trailing repeat axis -> `Axis::Block(span)`
    if mid.rank() == src.rank() + 1 && bdims.len() == src.rank() {
        let trailing_axis = mid.rank() - 1;
        let is_prefix_bcast = bdims.iter().enumerate().all(|(i, &d)| d == i);
        if is_prefix_bcast && src.rank() >= 2 {
            let streams = *src.dims.last()?;
            let span = mid.dims[trailing_axis];
            let src_rows = src.dims[..src.rank() - 1]
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
            if src_rows == grid.rows
                && streams > 1
                && span > 1
                && streams.checked_mul(span) == Some(grid.cols)
                && let Ok(span_u16) = u16::try_from(span)
            {
                return Some((
                    Index { group: false, row: Axis::EACH, col: Axis::Block(span_u16) },
                    vec![grid.rows, streams],
                ));
            }
        }
    }
    // Pattern 2: leading tile axis -> `Axis::Periodic(period)`
    if src.rank() == 2
        && mid.rank() == 3
        && bdims == [1, 2]
        && mid.dims[2] == grid.cols
        && src.dims[1] == grid.cols
    {
        let repeats = mid.dims[0];
        let period = src.dims[0];
        if repeats > 1
            && period > 1
            && repeats.checked_mul(period) == Some(grid.rows)
            && let Ok(period_u16) = u16::try_from(period)
        {
            return Some((
                Index { group: false, row: Axis::Periodic(period_u16), col: Axis::EACH },
                vec![period, grid.cols],
            ));
        }
    }
    None
}

fn broadcast_to_index(
    src: &Shape,
    dst: &Shape,
    broadcast_dims: &[usize],
    grid: &TileGrid,
) -> Option<(Index, Vec<u64>)> {
    if !grid.matches_element_grid(dst) {
        return None;
    }
    let col_dim = dst.rank().checked_sub(1)?;
    let row_rank = col_dim;

    // Collect non-unit source dims and whether they land in row axes vs col axis.
    let mut spans_row = false;
    let mut spans_col = false;
    let mut row_elems = 1u64;
    let mut col_elems = 1u64;
    for (src_axis, &dst_axis) in broadcast_dims.iter().enumerate() {
        let d = *src.dims.get(src_axis)?;
        if d == 1 {
            continue;
        }
        if dst_axis == col_dim {
            spans_col = true;
            col_elems = col_elems.checked_mul(d)?;
        } else if dst_axis < row_rank {
            spans_row = true;
            row_elems = row_elems.checked_mul(d)?;
        } else {
            return None;
        }
    }

    match (spans_row, spans_col) {
        (false, false) => Some((Index::SCALAR, vec![1])),
        (true, false) if row_elems == grid.rows => Some((Index::ROW, vec![grid.rows])),
        (false, true) if col_elems == grid.cols => Some((Index::COL, vec![grid.cols])),
        (true, true) if row_elems == grid.rows && col_elems == grid.cols => {
            Some((Index::ELEMENT, vec![grid.rows, grid.cols]))
        }
        _ => None,
    }
}

fn direct_shape_to_index(shape: &Shape, grid: &TileGrid) -> Option<(Index, Vec<u64>)> {
    let dims = &shape.dims;
    if dims.is_empty() || dims.iter().all(|&d| d == 1) {
        return Some((Index::SCALAR, vec![1]));
    }
    if grid.matches_element_grid(shape) {
        return Some((Index::ELEMENT, vec![grid.rows, grid.cols]));
    }
    // Check `[R, H]` where `cols % H == 0` -> column-blocked side (e.g. per-stream `inv_rms`
    // produced by `rime.row_norm_fwd(epilogue="stats_only")`!).
    if dims.len() == 2
        && dims[0] == grid.rows
        && dims[1] > 1
        && grid.cols.is_multiple_of(dims[1])
        && let Ok(span_u16) = u16::try_from(grid.cols / dims[1])
        && span_u16 > 1
    {
        return Some((
            Index { group: false, row: Axis::EACH, col: Axis::Block(span_u16) },
            vec![grid.rows, dims[1]],
        ));
    }
    // Same `[B, S, H]` with leading `row_dims`.
    if dims.len() == grid.row_dims.len() + 1
        && dims[..grid.row_dims.len()] == grid.row_dims[..]
        && dims[grid.row_dims.len()] > 1
        && grid.cols.is_multiple_of(dims[grid.row_dims.len()])
        && let Ok(span_u16) = u16::try_from(grid.cols / dims[grid.row_dims.len()])
        && span_u16 > 1
    {
        let streams = dims[grid.row_dims.len()];
        return Some((
            Index { group: false, row: Axis::EACH, col: Axis::Block(span_u16) },
            vec![grid.rows, streams],
        ));
    }
    // Periodic rows `[P, cols]` where `P > 1` and `rows % P == 0` (e.g. per-stream norm weights).
    if dims.len() == 2
        && dims[1] == grid.cols
        && dims[0] > 1
        && grid.rows.is_multiple_of(dims[0])
        && let Ok(period) = u16::try_from(dims[0])
    {
        return Some((
            Index { group: false, row: Axis::Periodic(period), col: Axis::EACH },
            vec![dims[0], grid.cols],
        ));
    }
    // 1D row or col vector when unambiguous.
    if dims.len() == 1 {
        if dims[0] == grid.cols && grid.cols != grid.rows {
            return Some((Index::COL, vec![grid.cols]));
        }
        if dims[0] == grid.rows && grid.rows != grid.cols {
            return Some((Index::ROW, vec![grid.rows]));
        }
    }
    // 2D `[R, 1]` or `[1, C]` (or `[*row_dims, 1]`).
    if dims.len() == 2 && dims[0] == grid.rows && dims[1] == 1 {
        return Some((Index::ROW, vec![grid.rows]));
    }
    if dims.len() == 2 && dims[0] == 1 && dims[1] == grid.cols {
        return Some((Index::COL, vec![grid.cols]));
    }
    if dims.len() == grid.row_dims.len() + 1
        && dims[..grid.row_dims.len()] == grid.row_dims[..]
        && dims[grid.row_dims.len()] == 1
    {
        return Some((Index::ROW, vec![grid.rows]));
    }
    None
}

/// Compiles `nodes` (in topological order, all elementwise/broadcast/reshape over `grid`) with
/// `lane_seeds` mapped to `hooks::Builder::lane(0..N)` and `output_values` written as the hook's
/// outputs (each with its own `Dtype`).
pub fn compile_hook_subgraph(
    graph: &Graph,
    index: &GraphIndex,
    grid: &TileGrid,
    lane_seeds: &[ValueId],
    nodes: &[NodeId],
    output_values: &[ValueId],
) -> Option<CompiledHook> {
    if lane_seeds.is_empty() || output_values.is_empty() {
        return None;
    }
    let mut builder = Builder::new(u8::try_from(lane_seeds.len()).ok()?);
    let mut env: HashMap<ValueId, HookVal> = HashMap::new();
    let mut side_map: HashMap<(ValueId, Index), u8> = HashMap::new();
    let mut sides: Vec<SlotShape> = Vec::new();

    for (i, &seed) in lane_seeds.iter().enumerate() {
        let hv = builder.lane(u8::try_from(i).ok()?).ok()?;
        env.insert(seed, hv);
    }

    let resolve_operand = |v: ValueId,
                               builder: &mut Builder,
                               env: &mut HashMap<ValueId, HookVal>,
                               side_map: &mut HashMap<(ValueId, Index), u8>,
                               sides: &mut Vec<SlotShape>|
     -> Option<HookVal> {
        if let Some(&hv) = env.get(&v) {
            return Some(hv);
        }
        // Inline scalar/splat constants directly as hook constants instead of side buffers!
        if let Some(c) = index.scalar_const(graph, v) {
            let bits = c.as_f32_bits()?;
            let hv = builder.constant_bits(bits).ok()?;
            env.insert(v, hv);
            return Some(hv);
        }
        let (src, side_idx, abi_dims) = resolve_side_index(graph, index, v, grid)?;
        let hook_dt = graph.value_shape(src).dtype.to_hook_dtype()?;
        let side_id = if let Some(&existing) = side_map.get(&(src, side_idx)) {
            existing
        } else {
            let id = builder.declare(hook_dt, side_idx).ok()?;
            side_map.insert((src, side_idx), id);
            sides.push(SlotShape::bound(src, graph.value_shape(src).dtype, abi_dims));
            id
        };
        let hv = builder.read(side_id).ok()?;
        env.insert(v, hv);
        Some(hv)
    };

    for &nid in nodes {
        let node = graph.node(nid);
        if node.results.len() != 1 {
            return None;
        }
        let res = node.results[0];
        let res_shape = graph.value_shape(res);
        // Allow element-grid reshapes/broadcasts inside the region to pass through unchanged.
        match &node.op {
            Op::Reshape => {
                if !grid.matches_element_grid(res_shape) {
                    return None;
                }
                let a = resolve_operand(node.operands[0], &mut builder, &mut env, &mut side_map, &mut sides)?;
                env.insert(res, a);
                continue;
            }
            Op::Broadcast { .. } => {
                let a = resolve_operand(res, &mut builder, &mut env, &mut side_map, &mut sides)?;
                env.insert(res, a);
                continue;
            }
            Op::Constant(c) => {
                let bits = c.as_f32_bits()?;
                let hv = builder.constant_bits(bits).ok()?;
                env.insert(res, hv);
                continue;
            }
            _ => {}
        }

        if !grid.matches_element_grid(res_shape) {
            return None;
        }

        let hv = match &node.op {
            Op::Convert => {
                let a = resolve_operand(node.operands[0], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let dst_dt = res_shape.dtype;
                let src_dt = graph.value_shape(node.operands[0]).dtype;
                if dst_dt == src_dt || dst_dt == Dtype::F32 {
                    a
                } else {
                    let hdt = dst_dt.to_hook_dtype()?;
                    if matches!(hdt, HookDtype::Bf16 | HookDtype::F16 | HookDtype::F8E4M3 | HookDtype::F8E5M2) {
                        builder.round(hdt, a).ok()?
                    } else {
                        return None;
                    }
                }
            }
            Op::Unary(u) => {
                let a = resolve_operand(node.operands[0], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let out = match u {
                    UnaryOp::Not => builder.not(a).ok()?,
                    _ => builder.unary(map_unary(*u)?, a).ok()?,
                };
                maybe_round_io(&mut builder, out, res_shape.dtype)?
            }
            Op::Binary(b) => {
                let a = resolve_operand(node.operands[0], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let b_val = resolve_operand(node.operands[1], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let out = match b {
                    BinaryOp::And => builder.logic(Logic::And, a, b_val).ok()?,
                    BinaryOp::Or => builder.logic(Logic::Or, a, b_val).ok()?,
                    _ => builder.binary(map_binary(*b)?, a, b_val).ok()?,
                };
                maybe_round_io(&mut builder, out, res_shape.dtype)?
            }
            Op::Compare(c) => {
                let a = resolve_operand(node.operands[0], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let b_val = resolve_operand(node.operands[1], &mut builder, &mut env, &mut side_map, &mut sides)?;
                builder.compare(map_compare(*c), a, b_val).ok()?
            }
            Op::Select => {
                let p = resolve_operand(node.operands[0], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let t = resolve_operand(node.operands[1], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let f = resolve_operand(node.operands[2], &mut builder, &mut env, &mut side_map, &mut sides)?;
                builder.select(p, t, f).ok()?
            }
            Op::Clamp => {
                let lo = resolve_operand(node.operands[0], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let x = resolve_operand(node.operands[1], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let hi = resolve_operand(node.operands[2], &mut builder, &mut env, &mut side_map, &mut sides)?;
                let above = builder.binary(Binary::Max, x, lo).ok()?;
                let clamped = builder.binary(Binary::Min, above, hi).ok()?;
                maybe_round_io(&mut builder, clamped, res_shape.dtype)?
            }
            _ => return None,
        };
        env.insert(res, hv);
    }

    let mut outputs = Vec::with_capacity(output_values.len());
    for &out_v in output_values {
        let hv = *env.get(&out_v)?;
        let out_shape = graph.value_shape(out_v);
        let hdt = out_shape.dtype.to_hook_dtype()?;
        builder.output(hv, hdt).ok()?;
        outputs.push(SlotShape::bound(out_v, out_shape.dtype, vec![grid.rows, grid.cols]));
    }

    let program = builder.finish().ok()?;
    Some(CompiledHook { program, sides, outputs })
}

fn maybe_round_io(builder: &mut Builder, val: HookVal, dtype: Dtype) -> Option<HookVal> {
    match dtype {
        Dtype::F32 | Dtype::Pred => Some(val),
        Dtype::Bf16 | Dtype::F16 | Dtype::F8E4M3Fn | Dtype::F8E5M2 => {
            builder.round(dtype.to_hook_dtype()?, val).ok()
        }
        _ => None,
    }
}

const fn map_unary(u: UnaryOp) -> Option<Unary> {
    Some(match u {
        UnaryOp::Neg => Unary::Neg,
        UnaryOp::Abs => Unary::Abs,
        UnaryOp::Exp => Unary::Exp,
        UnaryOp::Exp2 => Unary::Exp2,
        UnaryOp::Log => Unary::Log,
        UnaryOp::Log2 => Unary::Log2,
        UnaryOp::Sqrt => Unary::Sqrt,
        UnaryOp::Rsqrt => Unary::Rsqrt,
        UnaryOp::Recip => Unary::Recip,
        UnaryOp::Tanh => Unary::Tanh,
        UnaryOp::Sigmoid => Unary::Sigmoid,
        UnaryOp::Silu => Unary::Silu,
        UnaryOp::GeluTanh => Unary::GeluTanh,
        UnaryOp::Erf => Unary::Erf,
        UnaryOp::Floor => Unary::Floor,
        UnaryOp::Ceil => Unary::Ceil,
        UnaryOp::RoundEven => Unary::RoundEven,
        UnaryOp::Trunc => Unary::Trunc,
        UnaryOp::Not => return None,
    })
}

const fn map_binary(b: BinaryOp) -> Option<Binary> {
    Some(match b {
        BinaryOp::Add => Binary::Add,
        BinaryOp::Sub => Binary::Sub,
        BinaryOp::Mul => Binary::Mul,
        BinaryOp::Div => Binary::Div,
        BinaryOp::Max => Binary::Max,
        BinaryOp::Min => Binary::Min,
        _ => return None,
    })
}

const fn map_compare(c: CompareOp) -> Compare {
    match c {
        CompareOp::Lt => Compare::Lt,
        CompareOp::Le => Compare::Le,
        CompareOp::Gt => Compare::Gt,
        CompareOp::Ge => Compare::Ge,
        CompareOp::Eq => Compare::Eq,
        CompareOp::Ne => Compare::Ne,
    }
}
