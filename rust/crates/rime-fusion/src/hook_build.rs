//! Compiles entrywise tensor-graph subgraphs over a logical 2D tile `[rows, cols]` into canonical
//! `rime_ptx::codegen::hooks::Program`s (reused across GEMM prologues, GEMM epilogues, and row-norm
//! hooks).

use std::collections::{HashMap, HashSet, VecDeque};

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

/// Collected acyclic forward consumer region anchored on one seed value (`dot_out` or `dx`).
pub(crate) struct ForwardElementwiseRegion {
    /// Actually replaced consumer nodes in original topological order (escaping pure views kept
    /// outside so consumers share one zero-copy value instead of duplicating DRAM outputs).
    pub nodes: Vec<NodeId>,
    /// Minimal topological subset needed by hook compilers (`nodes` plus any kept ancestor view
    /// nodes feeding them).
    pub compile_nodes: Vec<NodeId>,
    /// Anchor + actually replaced consumer nodes (for escape checks).
    pub region_set: HashSet<NodeId>,
    /// Escaping output values in canonical hook order (last consumer first, then earlier escaping
    /// consumers, optionally followed by `seed_val` when `include_escaping_seed` is true).
    pub outputs: Vec<ValueId>,
}

pub(crate) fn is_pure_view_node(graph: &Graph, nid: NodeId) -> bool {
    let node = graph.node(nid);
    match node.op {
        Op::Reshape => true,
        Op::Bitcast | Op::Convert => node.operands.first().is_some_and(|&src| {
            graph.value_shape(src).dtype == graph.value_shape(node.results[0]).dtype
        }),
        _ => false,
    }
}

/// Shared forward BFS collecting fusible elementwise/reshape consumers of `seed_val` on `grid`
/// while rejecting cycles and any consumer reading another result of `anchor_id`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_forward_elementwise_region(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    seed_val: ValueId,
    grid: &TileGrid,
    allow_op: impl Fn(&Op) -> bool,
    include_escaping_seed: bool,
) -> Option<ForwardElementwiseRegion> {
    collect_forward_elementwise_region_matching(
        graph,
        index,
        claimed,
        anchor_id,
        seed_val,
        |sh| grid.matches_element_grid(sh),
        allow_op,
        include_escaping_seed,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_forward_elementwise_region_matching(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    seed_val: ValueId,
    shape_matches: impl Fn(&Shape) -> bool,
    allow_op: impl Fn(&Op) -> bool,
    include_escaping_seed: bool,
) -> Option<ForwardElementwiseRegion> {
    let mut region_nodes: Vec<NodeId> = Vec::new();
    let mut region_set: HashSet<NodeId> = HashSet::new();
    region_set.insert(anchor_id);

    let mut frontier: VecDeque<NodeId> = VecDeque::new();
    for &u in index.users_of(seed_val) {
        frontier.push_back(u);
    }

    while let Some(cand_id) = frontier.pop_front() {
        if claimed.contains(&cand_id) || region_set.contains(&cand_id) {
            continue;
        }
        let cand = graph.node(cand_id);
        if cand.results.len() != 1 || !allow_op(&cand.op) {
            continue;
        }
        let res = cand.results[0];
        if !shape_matches(graph.value_shape(res)) {
            continue;
        }

        // Reject any consumer reading a DIFFERENT result of `anchor_id` (prevents self-cycles on
        // multi-output anchors such as `rime.row_norm_bwd` returning `(dx, dgate, dw)`).
        let reads_other_anchor_result = cand.operands.iter().any(|&op| {
            op != seed_val && index.producer_of(op).is_some_and(|(p, _)| p == anchor_id)
        });
        if reads_other_anchor_result {
            continue;
        }

        // Cycle-freedom check: no external operand of `cand` may transitively depend on `region_set`.
        let side_targets: HashSet<NodeId> = cand
            .operands
            .iter()
            .filter_map(|&op| index.producer_of(op).map(|(p, _)| p))
            .filter(|p| !region_set.contains(p))
            .collect();
        if !side_targets.is_empty() {
            let region_vec: Vec<NodeId> = region_set.iter().copied().collect();
            if index.reaches_any(graph, &region_vec, &side_targets) {
                continue;
            }
        }

        region_set.insert(cand_id);
        region_nodes.push(cand_id);
        for &u in index.users_of(res) {
            frontier.push_back(u);
        }
    }

    if region_nodes.is_empty() {
        return None;
    }

    region_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    // Keep any escaping pure view (`Op::Reshape` / dtype-preserving `Op::Bitcast`) outside the
    // replaced set so external users read the single producer output through a zero-copy view
    // instead of duplicating full-size DRAM outputs across the hook ABI.
    let bfs_set: HashSet<NodeId> = region_nodes.iter().copied().collect();
    for &nid in region_nodes.iter().rev() {
        if is_pure_view_node(graph, nid) && index.escapes(graph.node(nid).results[0], &region_set) {
            region_set.remove(&nid);
        }
    }

    let nodes: Vec<NodeId> =
        region_nodes.iter().copied().filter(|nid| region_set.contains(nid)).collect();
    if nodes.is_empty() {
        return None;
    }

    let mut outputs: Vec<ValueId> = Vec::new();
    let last_res = graph.node(*nodes.last()?).results[0];
    if index.escapes(last_res, &region_set) {
        outputs.push(last_res);
    }
    for &nid in &nodes {
        let r = graph.node(nid).results[0];
        if r != last_res && index.escapes(r, &region_set) {
            outputs.push(r);
        }
    }
    // Require at least one live non-seed output produced by the absorbed nodes.
    if outputs.is_empty() {
        return None;
    }
    if include_escaping_seed && index.escapes(seed_val, &region_set) {
        outputs.push(seed_val);
    }

    // Minimal compile set: every replaced node plus any kept ancestor view node feeding it.
    let mut needed: HashSet<NodeId> = nodes.iter().copied().collect();
    for &nid in region_nodes.iter().rev() {
        if needed.contains(&nid) {
            for &op_v in &graph.node(nid).operands {
                if let Some((pid, _)) = index.producer_of(op_v)
                    && bfs_set.contains(&pid)
                {
                    needed.insert(pid);
                }
            }
        }
    }
    let compile_nodes: Vec<NodeId> =
        region_nodes.into_iter().filter(|nid| needed.contains(nid)).collect();

    Some(ForwardElementwiseRegion { nodes, compile_nodes, region_set, outputs })
}

/// Logical coordinate grid `[rows, cols]` (or grouped `[groups, rows, cols]`) that a hook
/// evaluates over.
#[derive(Debug, Clone)]
pub struct TileGrid {
    pub groups: Option<u64>,
    pub rows: u64,
    pub cols: u64,
    /// Original leading dimensions that flatten to `rows` (e.g. `[B, S]` -> `rows = B * S`).
    pub row_dims: Vec<u64>,
}

impl TileGrid {
    pub fn from_2d(rows: u64, cols: u64) -> Self {
        Self { groups: None, rows, cols, row_dims: vec![rows] }
    }

    pub fn grouped(groups: u64, rows: u64, cols: u64) -> Self {
        Self { groups: Some(groups), rows, cols, row_dims: vec![rows] }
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
        Some(Self { groups: None, rows, cols, row_dims })
    }

    /// True if `shape` has the exact same row-major `[rows, cols]` (or `[groups, rows, cols]`)
    /// element grid under any leading row-axis factorization.
    pub fn matches_element_grid(&self, shape: &Shape) -> bool {
        if let Some(g) = self.groups {
            let Some((&first, rest)) = shape.dims.split_first() else {
                return false;
            };
            let Some((&last, mid)) = rest.split_last() else {
                return false;
            };
            return first == g
                && last == self.cols
                && !mid.is_empty()
                && mid.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)) == Some(self.rows);
        }
        let Some((&last, lead)) = shape.dims.split_last() else {
            return false;
        };
        last == self.cols
            && lead.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)) == Some(self.rows)
    }

    /// True if `shape` has the exact same row-major `[rows, streams * cols]` layout, either
    /// flattened (`[rows, S*C]` / `[*row_dims, S*C]`) or explicitly parted (`[*lead, S, C]` with
    /// `prod(lead) == rows`).
    pub fn matches_parted_grid(&self, shape: &Shape, streams: u32) -> bool {
        if self.matches_element_grid(shape) {
            return true;
        }
        let s_u64 = u64::from(streams);
        if streams == 0 || !self.cols.is_multiple_of(s_u64) || shape.dims.len() < 2 {
            return false;
        }
        let c = self.cols / s_u64;
        let rank = shape.dims.len();
        if shape.dims[rank - 1] != c || shape.dims[rank - 2] != s_u64 {
            return false;
        }
        shape.dims[..rank - 2]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            == Some(self.rows)
    }
}

/// Unwraps lossless float widening casts (`bf16 -> f32`, `f16 -> f32`), since `hooks::Builder::read`
/// always widens BF16/F16 side buffers to F32 in registers bit-identically.
fn unwrap_lossless_widen(graph: &Graph, index: &GraphIndex, mut v: ValueId) -> ValueId {
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(v) {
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

/// Unwraps pure order-preserving unit-dimension broadcasts/reshapes (e.g. `[256] -> [1, 1, 256]`)
/// that keep the exact same element count and linear order, plus lossless float widening casts.
/// Never strips a permuting broadcast (e.g. `[128, 2]` `dims=[1, 0]` -> `[2, 128]`).
fn unwrap_unit_shape_and_widen(graph: &Graph, index: &GraphIndex, mut v: ValueId) -> ValueId {
    let mut seen: HashSet<ValueId> = HashSet::new();
    loop {
        v = unwrap_lossless_widen(graph, index, v);
        if !seen.insert(v) {
            break;
        }
        if let Some((nid, _)) = index.producer_of(v) {
            let node = graph.node(nid);
            match &node.op {
                Op::Reshape => {
                    if let Some(&src) = node.operands.first()
                        && graph.value_shape(src).num_elements() == graph.value_shape(v).num_elements()
                    {
                        v = src;
                        continue;
                    }
                }
                Op::Broadcast { dims } => {
                    if let Some(&src) = node.operands.first()
                        && graph.value_shape(src).num_elements() == graph.value_shape(v).num_elements()
                    {
                        let src_dims = &graph.value_shape(src).dims;
                        let mut prev: Option<usize> = None;
                        let ordered = dims.iter().enumerate().all(|(sa, &da)| {
                            if src_dims.get(sa).copied().unwrap_or(0) <= 1 {
                                return true;
                            }
                            let ok = prev.is_none_or(|p| da > p);
                            prev = Some(da);
                            ok
                        });
                        if ordered {
                            v = src;
                            continue;
                        }
                    }
                }
                _ => {}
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
    let cur = unwrap_lossless_widen(graph, index, value);
    // Unwrap explicit Convert / Broadcast / Reshape that project a smaller tensor onto `grid`.
    if let Some((nid, _)) = index.producer_of(cur) {
        let node = graph.node(nid);
        match &node.op {
            Op::Broadcast { dims } => {
                let src = unwrap_lossless_widen(graph, index, *node.operands.first()?);
                let src_shape = graph.value_shape(src);
                let dst_shape = graph.value_shape(cur);
                if let Some((idx, abi_dims)) = broadcast_to_index(src_shape, dst_shape, dims, grid) {
                    let leaf = unwrap_unit_shape_and_widen(graph, index, src);
                    return Some((leaf, idx, abi_dims));
                }
                // Never drop an unmatched broadcast into shape-only inference (e.g.
                // `[B, N]` broadcast over `[B, S, N]` must not be misread as Periodic);
                // keep the broadcast output `cur` as an ELEMENT side instead.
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
    if grid.groups.is_some() || mid.num_elements() != grid.rows.checked_mul(grid.cols) {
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
    if !grid.matches_element_grid(dst) || broadcast_dims.len() != src.rank() {
        return None;
    }
    let col_dim = dst.rank().checked_sub(1)?;
    let row_start = usize::from(grid.groups.is_some());
    let row_rank = col_dim.checked_sub(row_start)?;

    // Track which group/row axes and col axis receive non-unit source dims, requiring strictly
    // ascending destination axes so source element order matches row-major flattened order.
    let mut spans_group = false;
    let mut row_present = vec![false; row_rank];
    let mut spans_col = false;
    let mut col_elems = 1u64;
    let mut prev_dst_axis: Option<usize> = None;
    for (src_axis, &dst_axis) in broadcast_dims.iter().enumerate() {
        let d = *src.dims.get(src_axis)?;
        if d == 1 {
            continue;
        }
        if let Some(prev) = prev_dst_axis
            && dst_axis <= prev
        {
            return None;
        }
        prev_dst_axis = Some(dst_axis);
        if grid.groups.is_some() && dst_axis == 0 {
            if Some(d) != grid.groups {
                return None;
            }
            spans_group = true;
        } else if dst_axis == col_dim {
            if d != grid.cols {
                return None;
            }
            spans_col = true;
            col_elems = d;
        } else if dst_axis >= row_start && dst_axis < col_dim {
            if d != dst.dims[dst_axis] {
                return None;
            }
            row_present[dst_axis - row_start] = true;
        } else {
            return None;
        }
    }

    // Classify the row axis subset: none (Broadcast), all (Each), contiguous prefix (Block),
    // or contiguous suffix (Periodic). Any non-contiguous gap stays un-unwrapped (None).
    let active_row_axes: Vec<usize> = (0..row_rank)
        .filter(|&a| row_present[a] && dst.dims[row_start + a] > 1)
        .collect();
    let row_axis = if active_row_axes.is_empty() {
        (Axis::Broadcast, None)
    } else {
        let all_non_unit: Vec<usize> =
            (0..row_rank).filter(|&a| dst.dims[row_start + a] > 1).collect();
        if active_row_axes == all_non_unit {
            (Axis::EACH, Some(grid.rows))
        } else {
            let first = active_row_axes[0];
            let last = *active_row_axes.last()?;
            let is_prefix = all_non_unit
                .iter()
                .all(|&a| row_present[a] == (a <= last));
            let is_suffix = all_non_unit
                .iter()
                .all(|&a| row_present[a] == (a >= first));
            let active_prod = active_row_axes
                .iter()
                .try_fold(1u64, |acc, &a| acc.checked_mul(dst.dims[row_start + a]))?;
            if is_prefix && grid.rows.is_multiple_of(active_prod) {
                let span = grid.rows / active_prod;
                let span_u16 = u16::try_from(span).ok()?;
                if span_u16 <= 1 {
                    return None;
                }
                (Axis::Block(span_u16), Some(active_prod))
            } else if is_suffix && grid.rows.is_multiple_of(active_prod) {
                let period_u16 = u16::try_from(active_prod).ok()?;
                if period_u16 <= 1 {
                    return None;
                }
                (Axis::Periodic(period_u16), Some(active_prod))
            } else {
                return None;
            }
        }
    };

    let col_axis = if spans_col && col_elems == grid.cols {
        Axis::EACH
    } else if !spans_col {
        Axis::Broadcast
    } else {
        return None;
    };

    let idx = Index { group: spans_group, row: row_axis.0, col: col_axis };
    let mut abi_dims = Vec::with_capacity(3);
    if let Some(g) = grid.groups.filter(|_| spans_group) {
        abi_dims.push(g);
    }
    if let Some(r) = row_axis.1 {
        abi_dims.push(r);
    }
    if spans_col {
        abi_dims.push(grid.cols);
    }
    if abi_dims.is_empty() {
        abi_dims.push(1);
    }
    Some((idx, abi_dims))
}

fn direct_shape_to_index(shape: &Shape, grid: &TileGrid) -> Option<(Index, Vec<u64>)> {
    let dims = &shape.dims;
    if dims.is_empty() || dims.iter().all(|&d| d == 1) {
        return Some((Index::SCALAR, vec![1]));
    }
    if let Some(g) = grid.groups {
        if grid.matches_element_grid(shape) {
            return Some((
                Index { group: true, row: Axis::EACH, col: Axis::EACH },
                vec![g, grid.rows, grid.cols],
            ));
        }
        if dims.len() == 3 {
            match (dims[0], dims[1], dims[2]) {
                (d0, d1, 1) if d0 == g && d1 == grid.rows => {
                    return Some((
                        Index { group: true, row: Axis::EACH, col: Axis::Broadcast },
                        vec![g, grid.rows],
                    ));
                }
                (d0, 1, d2) if d0 == g && d2 == grid.cols => {
                    return Some((
                        Index { group: true, row: Axis::Broadcast, col: Axis::EACH },
                        vec![g, grid.cols],
                    ));
                }
                (d0, 1, 1) if d0 == g => {
                    return Some((
                        Index { group: true, row: Axis::Broadcast, col: Axis::Broadcast },
                        vec![g],
                    ));
                }
                (1, d1, d2) if d1 == grid.rows && d2 == grid.cols => {
                    return Some((Index::ELEMENT, vec![grid.rows, grid.cols]));
                }
                (1, d1, 1) if d1 == grid.rows => return Some((Index::ROW, vec![grid.rows])),
                (1, 1, d2) if d2 == grid.cols => return Some((Index::COL, vec![grid.cols])),
                _ => {}
            }
        }
        return None;
    }
    if grid.matches_element_grid(shape) {
        return Some((Index::ELEMENT, vec![grid.rows, grid.cols]));
    }
    // Check `[..., H]` where leading axes multiply to `rows` and `cols % H == 0` -> column-blocked
    // side (e.g. per-stream `inv_rms` produced by `rime.row_norm_fwd(epilogue="stats_only")`).
    if let Some((&last, lead)) = dims.split_last()
        && !lead.is_empty()
        && lead.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d)) == Some(grid.rows)
    {
        if last == 1 {
            return Some((Index::ROW, vec![grid.rows]));
        }
        if last > 1
            && grid.cols.is_multiple_of(last)
            && let Ok(span_u16) = u16::try_from(grid.cols / last)
            && span_u16 > 1
        {
            return Some((
                Index { group: false, row: Axis::EACH, col: Axis::Block(span_u16) },
                vec![grid.rows, last],
            ));
        }
    }
    // Note: never infer `Axis::Periodic` from shape alone (shape `[B, N]` cannot distinguish
    // `row / S` Block from `row % B` Periodic); `Periodic` and `Block` along rows are derived
    // strictly from explicit `Broadcast` / `Reshape(Broadcast)` mappings above.
    // 1D row or col vector when unambiguous.
    if dims.len() == 1 {
        if dims[0] == grid.cols && grid.cols != grid.rows {
            return Some((Index::COL, vec![grid.cols]));
        }
        if dims[0] == grid.rows && grid.rows != grid.cols {
            return Some((Index::ROW, vec![grid.rows]));
        }
    }
    // `[1, ..., C]` column vector with unit leading dimensions.
    if let Some((&last, lead)) = dims.split_last()
        && !lead.is_empty()
        && last == grid.cols
        && lead.iter().all(|&d| d == 1)
    {
        return Some((Index::COL, vec![grid.cols]));
    }
    None
}

fn emit_elementwise_op(
    builder: &mut Builder,
    graph: &Graph,
    node: &crate::ir::Node,
    res_dtype: Dtype,
    resolve: &mut impl FnMut(&mut Builder, ValueId) -> Option<HookVal>,
) -> Option<HookVal> {
    match &node.op {
        Op::Convert => {
            let a = resolve(builder, node.operands[0])?;
            let src_dt = graph.value_shape(node.operands[0]).dtype;
            if res_dtype == src_dt || res_dtype == Dtype::F32 {
                Some(a)
            } else {
                let hdt = res_dtype.to_hook_dtype()?;
                if matches!(hdt, HookDtype::Bf16 | HookDtype::F16 | HookDtype::F8E4M3 | HookDtype::F8E5M2) {
                    builder.round(hdt, a).ok()
                } else {
                    None
                }
            }
        }
        Op::Unary(u) => {
            let a = resolve(builder, node.operands[0])?;
            let out = match u {
                UnaryOp::Not => builder.not(a).ok()?,
                _ => builder.unary(map_unary(*u)?, a).ok()?,
            };
            maybe_round_io(builder, out, res_dtype)
        }
        Op::Binary(b) => {
            let a = resolve(builder, node.operands[0])?;
            let b_val = resolve(builder, node.operands[1])?;
            let out = match b {
                BinaryOp::And => builder.logic(Logic::And, a, b_val).ok()?,
                BinaryOp::Or => builder.logic(Logic::Or, a, b_val).ok()?,
                _ => builder.binary(map_binary(*b)?, a, b_val).ok()?,
            };
            maybe_round_io(builder, out, res_dtype)
        }
        Op::Compare(c) => {
            let a = resolve(builder, node.operands[0])?;
            let b_val = resolve(builder, node.operands[1])?;
            builder.compare(map_compare(*c), a, b_val).ok()
        }
        Op::Select => {
            let p = resolve(builder, node.operands[0])?;
            let t = resolve(builder, node.operands[1])?;
            let f = resolve(builder, node.operands[2])?;
            builder.select(p, t, f).ok()
        }
        Op::Clamp => {
            let lo = resolve(builder, node.operands[0])?;
            let x = resolve(builder, node.operands[1])?;
            let hi = resolve(builder, node.operands[2])?;
            let above = builder.binary(Binary::Max, x, lo).ok()?;
            let clamped = builder.binary(Binary::Min, above, hi).ok()?;
            maybe_round_io(builder, clamped, res_dtype)
        }
        _ => None,
    }
}

/// Resolves a side operand `v` for stream `stream_idx` of a `streams`-parted hook over
/// `parted_grid` (`[R, S * C]` with row width `C = parted_grid.cols / streams`).
fn resolve_parted_side_index(
    graph: &Graph,
    index: &GraphIndex,
    v: ValueId,
    parted_grid: &TileGrid,
    streams: u32,
    stream_idx: u32,
) -> Option<(ValueId, Index, Vec<u64>)> {
    let s_u64 = u64::from(streams);
    if streams == 0 || !parted_grid.cols.is_multiple_of(s_u64) {
        return None;
    }
    let cols = parted_grid.cols / s_u64;
    let s_u16 = u16::try_from(stream_idx).ok()?;
    let count_u16 = u16::try_from(streams).ok()?;

    let cur = unwrap_unit_shape_and_widen(graph, index, v);
    let cur_sh = graph.value_shape(cur);

    // Check explicit broadcast into a parted grid (`[R, S*C]` or `[row_dims..., S, C]`).
    if let Some((pid, _)) = index.producer_of(cur)
        && let Op::Broadcast { dims } = &graph.node(pid).op
        && parted_grid.matches_parted_grid(cur_sh, streams)
    {
        let raw_src = graph.node(pid).operands[0];
        let src = unwrap_unit_shape_and_widen(graph, index, raw_src);
        let src_sh = graph.value_shape(src);
        if src_sh.dims.is_empty() || src_sh.dims.iter().all(|&d| d == 1) {
            return Some((src, Index::SCALAR, vec![1]));
        }
        // Check broadcast directly into `[row_dims..., S, C]` (explicit stream & column axes).
        if cur_sh.rank() >= 2
            && cur_sh.dims[cur_sh.rank() - 1] == cols
            && cur_sh.dims[cur_sh.rank() - 2] == s_u64
        {
            let row_rank = cur_sh.rank() - 2;
            let s_axis = row_rank;
            let c_axis = row_rank + 1;
            let mut row_present = vec![false; row_rank];
            let mut spans_s = false;
            let mut spans_c = false;
            let mut prev_dst: Option<usize> = None;
            let mut ok = true;
            for (src_axis, &dst_axis) in dims.iter().enumerate() {
                let d = match src_sh.dims.get(src_axis).copied() {
                    Some(d) => d,
                    None => {
                        ok = false;
                        break;
                    }
                };
                if d == 1 {
                    continue;
                }
                if prev_dst.is_some_and(|prev| dst_axis <= prev) {
                    ok = false;
                    break;
                }
                prev_dst = Some(dst_axis);
                if dst_axis == c_axis && d == cols {
                    spans_c = true;
                } else if dst_axis == s_axis && d == s_u64 {
                    spans_s = true;
                } else if dst_axis < row_rank && d == cur_sh.dims[dst_axis] {
                    row_present[dst_axis] = true;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let all_non_unit_rows: Vec<usize> =
                    (0..row_rank).filter(|&a| cur_sh.dims[a] > 1).collect();
                let active_rows: Vec<usize> =
                    (0..row_rank).filter(|&a| row_present[a] && cur_sh.dims[a] > 1).collect();
                let row_axis = if active_rows.is_empty() {
                    Some((Axis::Broadcast, None))
                } else if active_rows == all_non_unit_rows {
                    Some((Axis::EACH, Some(parted_grid.rows)))
                } else {
                    None
                };
                if let Some((r_ax, r_dim)) = row_axis {
                    let col_mapping = match (spans_s, spans_c) {
                        (false, false) => Some((Axis::Broadcast, None)),
                        (false, true) => Some((Axis::EACH, Some(cols))),
                        (true, false) => Some((
                            if streams == 1 {
                                Axis::Broadcast
                            } else {
                                Axis::Slot { at: s_u16, count: count_u16 }
                            },
                            if streams == 1 { None } else { Some(s_u64) },
                        )),
                        (true, true) => Some((
                            if streams == 1 {
                                Axis::EACH
                            } else {
                                Axis::Part { at: s_u16, count: count_u16 }
                            },
                            Some(parted_grid.cols),
                        )),
                    };
                    if let Some((c_ax, c_dim)) = col_mapping {
                        let abi_dims = match (r_dim, c_dim) {
                            (None, None) => vec![1],
                            (Some(r), None) => vec![r],
                            (None, Some(c)) => vec![c],
                            (Some(r), Some(c)) => vec![r, c],
                        };
                        return Some((
                            src,
                            Index { group: false, row: r_ax, col: c_ax },
                            abi_dims,
                        ));
                    }
                }
            }
        }
        // Broadcast of `[R]` along all non-row axes into `[R, S*C]`.
        if cur_sh.rank() == 2
            && cur_sh.dims == [parted_grid.rows, parted_grid.cols]
            && dims.as_slice() == [0]
            && src_sh.dims.as_slice() == [parted_grid.rows]
        {
            return Some((src, Index::ROW, vec![parted_grid.rows]));
        }
    }

    if cur_sh.dims.is_empty() || cur_sh.dims.iter().all(|&d| d == 1) {
        return Some((cur, Index::SCALAR, vec![1]));
    }
    if parted_grid.matches_parted_grid(cur_sh, streams) {
        let col_ax = if streams == 1 {
            Axis::EACH
        } else {
            Axis::Part { at: s_u16, count: count_u16 }
        };
        return Some((
            cur,
            Index { group: false, row: Axis::EACH, col: col_ax },
            vec![parted_grid.rows, parted_grid.cols],
        ));
    }
    None
}

/// Compiles `nodes` (elementwise/reshape consumers over `parted_grid` `[R, S * C]`) into a
/// `streams`-lane `hooks::Program` for `rime.mhc_collapsed_norm(backward=true)` where lane `s`
/// carries stream `s` of `seed_val` and every output in `output_values` is emitted as `S`
/// consecutive `Parted` program outputs.
pub fn compile_parted_hook_subgraph(
    graph: &Graph,
    index: &GraphIndex,
    parted_grid: &TileGrid,
    streams: u32,
    seed_val: ValueId,
    nodes: &[NodeId],
    output_values: &[ValueId],
) -> Option<CompiledHook> {
    if streams == 0 || output_values.is_empty() {
        return None;
    }
    let streams_u8 = u8::try_from(streams).ok()?;
    let mut builder = Builder::new(streams_u8);
    let mut side_map: HashMap<(ValueId, Index), u8> = HashMap::new();
    let mut sides: Vec<SlotShape> = Vec::new();
    let mut envs: Vec<HashMap<ValueId, HookVal>> = Vec::with_capacity(streams as usize);

    for s in 0..streams {
        let mut env: HashMap<ValueId, HookVal> = HashMap::new();
        let lane_hv = builder.lane(u8::try_from(s).ok()?).ok()?;
        env.insert(seed_val, lane_hv);

        let resolve_for_stream =
            |builder: &mut Builder,
             v: ValueId,
             env: &mut HashMap<ValueId, HookVal>,
             side_map: &mut HashMap<(ValueId, Index), u8>,
             sides: &mut Vec<SlotShape>|
             -> Option<HookVal> {
                if let Some(&hv) = env.get(&v) {
                    return Some(hv);
                }
                if let Some(c) = index.scalar_const(graph, v) {
                    let bits = c.as_f32_bits()?;
                    let hv = builder.constant_bits(bits).ok()?;
                    env.insert(v, hv);
                    return Some(hv);
                }
                let (src, side_idx, abi_dims) =
                    resolve_parted_side_index(graph, index, v, parted_grid, streams, s)?;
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
            match &node.op {
                Op::Reshape => {
                    if !parted_grid.matches_parted_grid(res_shape, streams) {
                        return None;
                    }
                    let a = resolve_for_stream(
                        &mut builder,
                        node.operands[0],
                        &mut env,
                        &mut side_map,
                        &mut sides,
                    )?;
                    env.insert(res, a);
                    continue;
                }
                Op::Broadcast { .. } => {
                    let a = resolve_for_stream(&mut builder, res, &mut env, &mut side_map, &mut sides)?;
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
            if !parted_grid.matches_parted_grid(res_shape, streams) {
                return None;
            }
            let hv = emit_elementwise_op(
                &mut builder,
                graph,
                node,
                res_shape.dtype,
                &mut |b, op_v| resolve_for_stream(b, op_v, &mut env, &mut side_map, &mut sides),
            )?;
            env.insert(res, hv);
        }
        envs.push(env);
    }

    let mut outputs = Vec::with_capacity(output_values.len());
    for &out_v in output_values {
        let out_shape = graph.value_shape(out_v);
        let hdt = out_shape.dtype.to_hook_dtype()?;
        for env in &envs {
            let hv = *env.get(&out_v)?;
            builder.output(hv, hdt).ok()?;
        }
        outputs.push(SlotShape::bound(
            out_v,
            out_shape.dtype,
            vec![parted_grid.rows, parted_grid.cols],
        ));
    }

    let program = builder.finish().ok()?;
    Some(CompiledHook { program, sides, outputs })
}

/// Compiles `nodes` (in topological order, all elementwise/broadcast/reshape over `grid`) with
/// `lane_seeds` mapped to `hooks::Builder::lane(0..N)` and `output_values` written as the hook's
/// outputs (each with its own `Dtype`).
///
/// When `round_seed_lanes` is true (e.g., GEMM epilogue seeding from the unrounded F32 MMA
/// accumulator), any non-F32 seed value (`Bf16`, `F16`, `F8E4M3Fn`, `F8E5M2`) is explicitly
/// rounded to its original dtype via `Builder::round` before any downstream consumer reads it.
pub fn compile_hook_subgraph(
    graph: &Graph,
    index: &GraphIndex,
    grid: &TileGrid,
    lane_seeds: &[ValueId],
    nodes: &[NodeId],
    output_values: &[ValueId],
    round_seed_lanes: bool,
) -> Option<CompiledHook> {
    if lane_seeds.is_empty() || output_values.is_empty() {
        return None;
    }
    let mut builder = Builder::new(u8::try_from(lane_seeds.len()).ok()?);
    let mut env: HashMap<ValueId, HookVal> = HashMap::new();
    let mut side_map: HashMap<(ValueId, Index), u8> = HashMap::new();
    let mut sides: Vec<SlotShape> = Vec::new();

    for (i, &seed) in lane_seeds.iter().enumerate() {
        let mut hv = builder.lane(u8::try_from(i).ok()?).ok()?;
        if round_seed_lanes {
            let seed_dt = graph.value_shape(seed).dtype;
            if seed_dt != Dtype::F32 {
                let hdt = seed_dt.to_hook_dtype()?;
                if matches!(hdt, HookDtype::Bf16 | HookDtype::F16 | HookDtype::F8E4M3 | HookDtype::F8E5M2) {
                    hv = builder.round(hdt, hv).ok()?;
                } else {
                    return None;
                }
            }
        }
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
        // Allow element-grid reshapes/dtype-preserving bitcasts and broadcasts to pass through unchanged.
        match &node.op {
            Op::Reshape | Op::Bitcast
                if matches!(node.op, Op::Reshape)
                    || graph.value_shape(node.operands[0]).dtype == res_shape.dtype =>
            {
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

        let hv = emit_elementwise_op(
            &mut builder,
            graph,
            node,
            res_shape.dtype,
            &mut |b, op_v| resolve_operand(op_v, b, &mut env, &mut side_map, &mut sides),
        )?;
        env.insert(res, hv);
    }

    let out_dims = match grid.groups {
        Some(g) => vec![g, grid.rows, grid.cols],
        None => vec![grid.rows, grid.cols],
    };
    let mut outputs = Vec::with_capacity(output_values.len());
    for &out_v in output_values {
        let hv = *env.get(&out_v)?;
        let out_shape = graph.value_shape(out_v);
        let hdt = out_shape.dtype.to_hook_dtype()?;
        builder.output(hv, hdt).ok()?;
        outputs.push(SlotShape::bound(out_v, out_shape.dtype, out_dims.clone()));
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

/// Returns whether `v` has NO escaping live consumer outside `replaced_set` — walking forward
/// through any peeled view/convert chain (`Reshape`, `Bitcast`, `Broadcast`, `Transpose`,
/// `Convert`) so values stripped by `resolve_side_index` (such as `f32(term_bf16)`) or private
/// view chains (`Reshape(Mul(...))`) are accurately recognized as feeding ONLY `replaced_set`.
fn value_feeds_only_region(
    graph: &Graph,
    index: &GraphIndex,
    v: ValueId,
    replaced_set: &HashSet<NodeId>,
    memo: &mut HashMap<ValueId, bool>,
) -> bool {
    if let Some(&res) = memo.get(&v) {
        return res;
    }
    if index.is_graph_output(v) {
        memo.insert(v, false);
        return false;
    }
    // Insert `true` optimistically to break any hypothetical cycle in malformed graphs.
    memo.insert(v, true);
    for &u in index.users_of(v) {
        if replaced_set.contains(&u) {
            continue;
        }
        let unode = graph.node(u);
        let is_peeled_wrapper = matches!(
            unode.op,
            Op::Convert | Op::Reshape | Op::Bitcast | Op::Broadcast { .. } | Op::Transpose { .. }
        );
        if !is_peeled_wrapper
            || unode.results.len() != 1
            || !value_feeds_only_region(graph, index, unode.results[0], replaced_set, memo)
        {
            memo.insert(v, false);
            return false;
        }
    }
    true
}

/// Returns whether `sv` is a private external side operand whose unabsorbed producer would stay
/// register-fused inside XLA's elementwise fusion rather than being materialized in DRAM (an
/// elementwise compute op, or an expanding broadcast, reachable through private view ops whose
/// values feed ONLY `replaced_set`).
fn is_private_fusable_side(
    graph: &Graph,
    index: &GraphIndex,
    sv: ValueId,
    replaced_set: &HashSet<NodeId>,
    only_region_memo: &mut HashMap<ValueId, bool>,
) -> bool {
    if !value_feeds_only_region(graph, index, sv, replaced_set, only_region_memo) {
        return false;
    }
    let mut cur = sv;
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(cur) {
        let Some((pid, _)) = index.producer_of(cur) else {
            return false;
        };
        if replaced_set.contains(&pid) {
            return false;
        }
        let node = graph.node(pid);
        // Classify pure view/layout ops (`Bitcast`, `Reshape`, `Transpose`, `Broadcast`) BEFORE
        // `is_elementwise()` (since `Bitcast` is marked elementwise in `ir.rs`).
        match &node.op {
            Op::Broadcast { .. } => {
                let src = node.operands[0];
                if graph.value_shape(cur).num_elements() > graph.value_shape(src).num_elements() {
                    return true;
                }
                if !value_feeds_only_region(graph, index, src, replaced_set, only_region_memo) {
                    return false;
                }
                cur = src;
            }
            Op::Reshape | Op::Bitcast | Op::Transpose { .. } => {
                let src = node.operands[0];
                if !value_feeds_only_region(graph, index, src, replaced_set, only_region_memo) {
                    return false;
                }
                cur = src;
            }
            Op::Constant(_) => return false,
            op if op.is_elementwise() => return true,
            _ => return false,
        }
    }
    false
}

/// Computes `(extra_materialized_bytes, severed_producers)` when a hook's external `sides` sever
/// unabsorbed private elementwise/broadcast producers across an opaque custom-call boundary: each
/// distinct severed value (deduplicated across caller-shared `seen`) forces an extra DRAM write +
/// read (`2 * byte_size`) that unfused XLA fusion would have kept in registers.
pub(crate) fn severed_side_materialization_cost(
    graph: &Graph,
    index: &GraphIndex,
    sides: &[SlotShape],
    replaced_set: &HashSet<NodeId>,
    seen: &mut HashSet<ValueId>,
    only_region_memo: &mut HashMap<ValueId, bool>,
) -> (u64, usize) {
    let mut bytes = 0u64;
    let mut count = 0usize;
    for side in sides {
        let Some(sv) = side.value else {
            continue;
        };
        if !seen.insert(sv) {
            continue;
        }
        if is_private_fusable_side(graph, index, sv, replaced_set, only_region_memo) {
            bytes = bytes
                .saturating_add(graph.value_shape(sv).byte_size().unwrap_or(0).saturating_mul(2));
            count += 1;
        }
    }
    (bytes, count)
}
