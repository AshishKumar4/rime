//! Compiles entrywise tensor-graph subgraphs over a logical 2D tile `[rows, cols]` into canonical
//! `rime_ptx::codegen::hooks::Program`s (reused across GEMM prologues, GEMM epilogues, and row-norm
//! hooks).

use std::collections::{HashMap, HashSet, VecDeque};

use rime_ptx::codegen::hooks::{
    Axis, Binary, Builder, Compare, Dtype as HookDtype, Index, Kind as HookKind, Logic, Program,
    Unary, Value as HookVal,
};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::hooked::validate_row_program;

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

    /// Splits `dims` into `(row_start, col_start)` such that:
    /// - when `self.groups == Some(g)`, `dims[0] == g` and `row_start == 1`, else `row_start == 0`;
    /// - `prod(dims[row_start..col_start]) == self.rows` (non-empty when `self.groups.is_some()`);
    /// - `prod(dims[col_start..]) == self.cols` (shortest trailing suffix multiplying to `self.cols`).
    ///
    /// Because non-unit factors are strictly `>= 2`, the non-unit split point is unique, and taking
    /// the shortest suffix preserves exact trailing `dims.last() == self.cols` splits when `cols`
    /// is unfactored while accepting column-factorized layouts such as `[1, 1024, 4, 2048]` for
    /// `[1024, 8192]`.
    pub(crate) fn split_row_col_axes(&self, dims: &[u64]) -> Option<(usize, usize)> {
        if self.rows == 0 || self.cols == 0 {
            return None;
        }
        let row_start = if let Some(g) = self.groups {
            if dims.first().copied() != Some(g) {
                return None;
            }
            1
        } else {
            0
        };
        let min_col_start = if self.groups.is_some() { 2 } else { 0 };
        if dims.len() <= min_col_start {
            return None;
        }
        let mut suffix_prod = 1u64;
        for col_start in (min_col_start..dims.len()).rev() {
            let d = dims[col_start];
            if d == 0 {
                return None;
            }
            suffix_prod = suffix_prod.checked_mul(d)?;
            if suffix_prod == self.cols {
                let prefix_prod = dims[row_start..col_start]
                    .iter()
                    .try_fold(1u64, |acc, &x| (x > 0).then(|| acc.checked_mul(x)).flatten())?;
                if prefix_prod == self.rows {
                    return Some((row_start, col_start));
                }
            }
            if suffix_prod > self.cols {
                break;
            }
        }
        None
    }

    /// True if `shape` has the exact same row-major `[rows, cols]` (or `[groups, rows, cols]`)
    /// element grid under any contiguous row-axis and column-axis factorization.
    pub fn matches_element_grid(&self, shape: &Shape) -> bool {
        self.split_row_col_axes(&shape.dims).is_some()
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
            Op::Reshape | Op::Bitcast
                if matches!(node.op, Op::Reshape)
                    || node
                        .operands
                        .first()
                        .is_some_and(|&op| graph.value_shape(op).dtype == graph.value_shape(cur).dtype) =>
            {
                let mid = unwrap_lossless_widen(graph, index, *node.operands.first()?);
                let mid_shape = graph.value_shape(mid);
                let dst_shape = graph.value_shape(cur);
                // Unwrap XLA's `Reshape/Bitcast(Broadcast(src))` through the unified
                // `broadcast_to_index` classifier (covers column-blocked repeats, row-periodic
                // tiles, and column-periodic broadcasts such as `[C] -> [M, S, C] -> [M, S*C]`).
                let mid_is_bcast = if grid.matches_element_grid(dst_shape)
                    && let Some((bid, _)) = index.producer_of(mid)
                    && let Op::Broadcast { dims: bdims } = &graph.node(bid).op
                    && let Some(&bsrc_raw) = graph.node(bid).operands.first()
                {
                    let bsrc = unwrap_lossless_widen(graph, index, bsrc_raw);
                    if let Some((idx, abi_dims)) =
                        broadcast_to_index(graph.value_shape(bsrc), mid_shape, bdims, grid)
                    {
                        let leaf = unwrap_unit_shape_and_widen(graph, index, bsrc);
                        return Some((leaf, idx, abi_dims));
                    }
                    true
                } else {
                    false
                };
                if !mid_is_bcast
                    && let Some((idx, abi_dims)) = direct_shape_to_index(mid_shape, grid)
                    && mid_shape.num_elements() == dst_shape.num_elements()
                {
                    return Some((mid, idx, abi_dims));
                }
            }
            _ => {}
        }
    }

    let shape = graph.value_shape(cur);
    let (idx, abi_dims) = direct_shape_to_index(shape, grid)?;
    Some((cur, idx, abi_dims))
}

/// Classifies which subset of a logical axis's factorized dimensions (`dst_dims`) are covered by a
/// broadcast source: none (`Broadcast`), all (`EACH`), contiguous prefix (`Block(span)`), or
/// contiguous suffix (`Periodic(period)`). Non-contiguous gaps return `None`.
fn classify_axis_subset(
    dst_dims: &[u64],
    present: &[bool],
    total_extent: u64,
) -> Option<(Axis, Option<u64>)> {
    let all_non_unit: Vec<usize> = (0..dst_dims.len()).filter(|&a| dst_dims[a] > 1).collect();
    let active: Vec<usize> = (0..dst_dims.len())
        .filter(|&a| present[a] && dst_dims[a] > 1)
        .collect();
    if active.is_empty() {
        return Some((Axis::Broadcast, None));
    }
    if active == all_non_unit {
        return Some((Axis::EACH, Some(total_extent)));
    }
    let first = active[0];
    let last = *active.last()?;
    let is_prefix = all_non_unit.iter().all(|&a| present[a] == (a <= last));
    let is_suffix = all_non_unit.iter().all(|&a| present[a] == (a >= first));
    let active_prod = active
        .iter()
        .try_fold(1u64, |acc, &a| acc.checked_mul(dst_dims[a]))?;
    if is_prefix && total_extent.is_multiple_of(active_prod) {
        let span = total_extent / active_prod;
        let span_u16 = u16::try_from(span).ok()?;
        if span_u16 <= 1 {
            return None;
        }
        Some((Axis::Block(span_u16), Some(active_prod)))
    } else if is_suffix && total_extent.is_multiple_of(active_prod) {
        let period_u16 = u16::try_from(active_prod).ok()?;
        if period_u16 <= 1 {
            return None;
        }
        Some((Axis::Periodic(period_u16), Some(active_prod)))
    } else {
        None
    }
}

fn broadcast_to_index(
    src: &Shape,
    dst: &Shape,
    broadcast_dims: &[usize],
    grid: &TileGrid,
) -> Option<(Index, Vec<u64>)> {
    let (row_start, col_start) = grid.split_row_col_axes(&dst.dims)?;
    if broadcast_dims.len() != src.rank() {
        return None;
    }
    let row_rank = col_start.checked_sub(row_start)?;
    let col_rank = dst.rank().checked_sub(col_start)?;

    // Track which group, row, and col axes receive non-unit source dims, requiring strictly
    // ascending destination axes so source element order matches row-major flattened order.
    let mut spans_group = false;
    let mut row_present = vec![false; row_rank];
    let mut col_present = vec![false; col_rank];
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
        } else if dst_axis >= row_start && dst_axis < col_start {
            if d != dst.dims[dst_axis] {
                return None;
            }
            row_present[dst_axis - row_start] = true;
        } else if dst_axis >= col_start && dst_axis < dst.rank() {
            if d != dst.dims[dst_axis] {
                return None;
            }
            col_present[dst_axis - col_start] = true;
        } else {
            return None;
        }
    }

    let (row_axis, row_dim) =
        classify_axis_subset(&dst.dims[row_start..col_start], &row_present, grid.rows)?;
    let (col_axis, col_dim) =
        classify_axis_subset(&dst.dims[col_start..], &col_present, grid.cols)?;

    let idx = Index { group: spans_group, row: row_axis, col: col_axis };
    let mut abi_dims = Vec::with_capacity(3);
    if let Some(g) = grid.groups.filter(|_| spans_group) {
        abi_dims.push(g);
    }
    if let Some(r) = row_dim {
        abi_dims.push(r);
    }
    if let Some(c) = col_dim {
        abi_dims.push(c);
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

/// Maximum finite magnitude for OCP `E4M3Fn`.
const F8E4M3_MAX_FINITE: f64 = 448.0;
/// Exact round-to-nearest-even overflow cutoff for OCP `E4M3Fn`: `448 = 1.75 * 2^8` has an even
/// significand (`110_2`), so `|x| <= 464.0` rounds to finite `<= 448.0` and `|x| > 464.0` (or
/// `±Inf`) overflows to `NaN` (`0x7f`/`0xff`), never saturating to `±448.0`.
const F8E4M3_NON_SAT_CUTOFF: f32 = 464.0;

/// Emits exact non-saturating StableHLO/IEEE `f32 -> f8_e4m3fn` rounding inside a `hooks::Program`:
/// finite `|a| <= 464.0` rounds identically under hardware `cvt.rn.satfinite.e4m3x2.f32`, while
/// `|a| > 464.0` and `±Inf` become quiet `NaN` (`0x7fc00000`, which `cvt.rn.satfinite` encodes as
/// `0x7f` `NaN`) instead of saturating to `±448.0`.
pub(crate) fn emit_non_saturating_e4m3_round(builder: &mut Builder, a: HookVal) -> Option<HookVal> {
    let abs_a = builder.unary(Unary::Abs, a).ok()?;
    let limit = builder.constant(F8E4M3_NON_SAT_CUTOFF).ok()?;
    let oob = builder.compare(Compare::Gt, abs_a, limit).ok()?;
    let qnan = builder.constant_bits(f32::NAN.to_bits()).ok()?;
    let guarded = builder.select(oob, qnan, a).ok()?;
    builder.round(HookDtype::F8E4M3, guarded).ok()
}

/// Returns true iff `v` (after unwrapping pure dtype-preserving views) is produced by an explicit
/// `Op::Clamp(lo, x, hi)` with finite scalar bounds inside `[-max_abs, +max_abs]`, proving
/// hardware `cvt.rn.satfinite` is bit-identical to non-saturating FP8 conversion on all inputs.
fn is_clamped_within(graph: &Graph, index: &GraphIndex, mut v: ValueId, max_abs: f64) -> bool {
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(v) {
        let Some((pid, _)) = index.producer_of(v) else {
            return false;
        };
        let pnode = graph.node(pid);
        if is_pure_view_node(graph, pid) && pnode.operands.len() == 1 {
            v = pnode.operands[0];
            continue;
        }
        if matches!(pnode.op, Op::Clamp) && pnode.operands.len() == 3 {
            let lo = index.scalar_const(graph, pnode.operands[0]).and_then(|c| c.as_f64());
            let hi = index.scalar_const(graph, pnode.operands[2]).and_then(|c| c.as_f64());
            return matches!(
                (lo, hi),
                (Some(l), Some(h))
                    if l.is_finite() && h.is_finite() && l <= h && l >= -max_abs && h <= max_abs
            );
        }
        return false;
    }
    false
}

fn emit_elementwise_op(
    builder: &mut Builder,
    graph: &Graph,
    index: &GraphIndex,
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
                match res_dtype {
                    Dtype::Bf16 => builder.round(HookDtype::Bf16, a).ok(),
                    Dtype::F16 => builder.round(HookDtype::F16, a).ok(),
                    Dtype::F8E4M3Fn => {
                        if is_clamped_within(graph, index, node.operands[0], F8E4M3_MAX_FINITE) {
                            builder.round(HookDtype::F8E4M3, a).ok()
                        } else {
                            emit_non_saturating_e4m3_round(builder, a)
                        }
                    }
                    Dtype::F8E5M2 => {
                        // `hooks/emit.rs` + `staging.rs` + `grouped.rs` encode `F8E5M2` with exact
                        // non-saturating overflow (`|x| >= 61440 -> ±Inf`), so both unclamped
                        // converts and clamped saturating quantize lower directly to `F8E5M2`.
                        builder.round(HookDtype::F8E5M2, a).ok()
                    }
                    _ => None,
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
            match res_dtype {
                Dtype::F8E4M3Fn if is_clamped_within(graph, index, node.results[0], F8E4M3_MAX_FINITE) => {
                    builder.round(HookDtype::F8E4M3, clamped).ok()
                }
                _ => maybe_round_io(builder, clamped, res_dtype),
            }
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
        let raw_src_sh = graph.value_shape(raw_src);
        let src = unwrap_unit_shape_and_widen(graph, index, raw_src);
        if raw_src_sh.dims.is_empty() || raw_src_sh.dims.iter().all(|&d| d == 1) {
            return Some((src, Index::SCALAR, vec![1]));
        }
        // Check broadcast directly into `[row_dims..., S, C]` (explicit stream & column axes),
        // classifying `dims` against the raw broadcast operand shape BEFORE peeling reshapes.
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
                let d = match raw_src_sh.dims.get(src_axis).copied() {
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
            && raw_src_sh.dims.as_slice() == [parted_grid.rows]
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

struct HookEmitState<'a> {
    graph: &'a Graph,
    index: &'a GraphIndex,
    builder: &'a mut Builder,
    env: &'a mut HashMap<ValueId, HookVal>,
    side_map: &'a mut HashMap<(ValueId, Index), u8>,
    sides: &'a mut Vec<SlotShape>,
}

/// Emits `nodes` in topological order into `state.builder`, updating `state.env`, inlining scalar
/// constants, and declaring deduplicated side buffers via `resolve_side`. When `stream_concat` is
/// `Some((parted_grid, elem_grid, streams, stream_idx))`, a matching stream-stacking
/// `Op::Concatenate` resolves operand `stream_idx` on `elem_grid`.
fn emit_hook_node_list(
    state: &mut HookEmitState<'_>,
    nodes: &[NodeId],
    grid_matches: impl Fn(&Shape) -> bool,
    resolve_side: impl Fn(ValueId) -> Option<(ValueId, Index, Vec<u64>)>,
    stream_concat: Option<(&TileGrid, &TileGrid, u32, u32)>,
) -> Option<()> {
    let (graph, index, side_map, sides) =
        (state.graph, state.index, &mut *state.side_map, &mut *state.sides);
    let mut resolve_with = |b: &mut Builder,
                            v: ValueId,
                            env: &mut HashMap<ValueId, HookVal>,
                            side_fn: &dyn Fn(ValueId) -> Option<(ValueId, Index, Vec<u64>)>|
     -> Option<HookVal> {
        if let Some(&hv) = env.get(&v) {
            return Some(hv);
        }
        if let Some(c) = index.scalar_const(graph, v) {
            let hv = b.constant_bits(c.as_f32_bits()?).ok()?;
            env.insert(v, hv);
            return Some(hv);
        }
        let (src, side_idx, abi_dims) = side_fn(v)?;
        let hook_dt = graph.value_shape(src).dtype.to_hook_dtype()?;
        let side_id = if let Some(&existing) = side_map.get(&(src, side_idx)) {
            existing
        } else {
            let id = b.declare(hook_dt, side_idx).ok()?;
            side_map.insert((src, side_idx), id);
            sides.push(SlotShape::bound(src, graph.value_shape(src).dtype, abi_dims));
            id
        };
        let hv = b.read(side_id).ok()?;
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
        let hv = match &node.op {
            Op::Reshape | Op::Bitcast
                if matches!(node.op, Op::Reshape)
                    || graph.value_shape(node.operands[0]).dtype == res_shape.dtype =>
            {
                if !grid_matches(res_shape) {
                    return None;
                }
                resolve_with(state.builder, node.operands[0], state.env, &resolve_side)?
            }
            Op::Broadcast { .. } => resolve_with(state.builder, res, state.env, &resolve_side)?,
            Op::Constant(c) => state.builder.constant_bits(c.as_f32_bits()?).ok()?,
            Op::Concatenate { .. }
                if stream_concat.is_some_and(|(parted_grid, _, streams, _)| {
                    is_stream_stack_concat(graph, node, parted_grid, streams)
                }) =>
            {
                let (_, elem_grid, _, stream_idx) = stream_concat?;
                let op_s = *node.operands.get(stream_idx as usize)?;
                let elem_resolver = |v| resolve_side_index(graph, index, v, elem_grid);
                resolve_with(state.builder, op_s, state.env, &elem_resolver)?
            }
            _ => {
                if !grid_matches(res_shape) {
                    return None;
                }
                emit_elementwise_op(state.builder, graph, index, node, res_shape.dtype, &mut |b, op_v| {
                    resolve_with(b, op_v, state.env, &resolve_side)
                })?
            }
        };
        state.env.insert(res, hv);
    }
    Some(())
}

/// True iff `node` is an `Op::Concatenate` stacking `streams` per-stream `[R, C]` operands into
/// `parted_grid` (`[R, S * C]` along `dim == 1`, or `[row_dims..., S, C]` along `dim == rank - 2`).
fn is_stream_stack_concat(
    graph: &Graph,
    node: &crate::ir::Node,
    parted_grid: &TileGrid,
    streams: u32,
) -> bool {
    let Op::Concatenate { dim } = node.op else {
        return false;
    };
    if node.results.len() != 1 || node.operands.len() != streams as usize || streams == 0 {
        return false;
    }
    let s_u64 = u64::from(streams);
    if !parted_grid.cols.is_multiple_of(s_u64) {
        return false;
    }
    let cols = parted_grid.cols / s_u64;
    let out_sh = graph.value_shape(node.results[0]);
    if !parted_grid.matches_parted_grid(out_sh, streams) {
        return false;
    }
    let case_2d = out_sh.rank() == 2
        && dim == 1
        && out_sh.dims == [parted_grid.rows, parted_grid.cols]
        && node.operands.iter().all(|&op| {
            let sh = graph.value_shape(op);
            sh.dtype == out_sh.dtype && sh.dims == [parted_grid.rows, cols]
        });
    let rank = out_sh.rank();
    let case_stream_axis = rank >= 2
        && dim == rank - 2
        && out_sh.dims[rank - 2] == s_u64
        && out_sh.dims[rank - 1] == cols
        && node.operands.iter().all(|&op| {
            let sh = graph.value_shape(op);
            sh.dtype == out_sh.dtype
                && sh.rank() == rank
                && sh.dims[..rank - 2] == out_sh.dims[..rank - 2]
                && sh.dims[rank - 2] == 1
                && sh.dims[rank - 1] == cols
        });
    case_2d || case_stream_axis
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

        let mut st = HookEmitState {
            graph, index, builder: &mut builder, env: &mut env,
            side_map: &mut side_map, sides: &mut sides,
        };
        emit_hook_node_list(
            &mut st,
            nodes,
            |sh| parted_grid.matches_parted_grid(sh, streams),
            |v| resolve_parted_side_index(graph, index, v, parted_grid, streams, s),
            None,
        )?;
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

    let mut st = HookEmitState {
        graph, index, builder: &mut builder, env: &mut env,
        side_map: &mut side_map, sides: &mut sides,
    };
    emit_hook_node_list(
        &mut st,
        nodes,
        |sh| grid.matches_element_grid(sh),
        |v| resolve_side_index(graph, index, v, grid),
        None,
    )?;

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
        Dtype::Bf16 | Dtype::F16 | Dtype::F8E5M2 => builder.round(dtype.to_hook_dtype()?, val).ok(),
        Dtype::F8E4M3Fn => emit_non_saturating_e4m3_round(builder, val),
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

/// If `node` is a single-result zero-copy view over one source value (`Reshape`, `Bitcast`,
/// `Transpose`, non-expanding `Broadcast`, identity `Slice`, or single-nonempty-operand
/// `Concatenate`), returns that source `ValueId`.
fn zero_copy_view_input(graph: &Graph, node: &crate::ir::Node) -> Option<ValueId> {
    if node.results.len() != 1 {
        return None;
    }
    match &node.op {
        Op::Reshape | Op::Bitcast | Op::Transpose { .. } => Some(node.operands[0]),
        Op::Broadcast { .. } => {
            let src = node.operands[0];
            (graph.value_shape(node.results[0]).num_elements()
                <= graph.value_shape(src).num_elements())
            .then_some(src)
        }
        Op::Slice { starts, limits, strides } => {
            let src = node.operands[0];
            let is_identity = starts.iter().all(|&s| s == 0)
                && strides.iter().all(|&s| s == 1)
                && limits == &graph.value_shape(src).dims;
            is_identity.then_some(src)
        }
        Op::Concatenate { .. } => {
            let mut nonempty = node
                .operands
                .iter()
                .copied()
                .filter(|&op| graph.value_shape(op).num_elements() != Some(0));
            let first = nonempty.next()?;
            nonempty.next().is_none().then_some(first)
        }
        _ => None,
    }
}

/// Returns whether `v` has NO escaping live consumer outside `replaced_set` — walking forward
/// through any peeled view/convert chain (`Reshape`, `Bitcast`, `Broadcast`, `Transpose`,
/// `Convert`, identity `Slice`, single-nonempty `Concatenate`) so values stripped by
/// `resolve_side_index` (such as `f32(term_bf16)`) or private view chains (`Reshape(Mul(...))`)
/// are accurately recognized as feeding ONLY `replaced_set`.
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
        let is_peeled_wrapper = matches!(unode.op, Op::Convert | Op::Broadcast { .. })
            || zero_copy_view_input(graph, unode) == Some(v);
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
/// elementwise compute op, expanding broadcast, non-identity slice, multi-input concatenate, iota,
/// or loop-fusable gather/dynamic-slice/pad/reverse reachable through private view ops whose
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
        // Classify pure view/layout ops BEFORE `is_elementwise()` (since `Bitcast` is marked
        // elementwise in `ir.rs`).
        if let Some(src) = zero_copy_view_input(graph, node) {
            if !value_feeds_only_region(graph, index, src, replaced_set, only_region_memo) {
                return false;
            }
            cur = src;
            continue;
        }
        if graph.value_shape(cur).num_elements() == Some(0) {
            return false;
        }
        match &node.op {
            Op::Broadcast { .. }
            | Op::Slice { .. }
            | Op::Concatenate { .. }
            | Op::Iota { .. }
            | Op::Gather(_) => return true,
            Op::Opaque { opcode }
                if matches!(opcode.as_str(), "gather" | "dynamic-slice" | "pad" | "reverse") =>
            {
                return true;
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

/// Verifies that no value in `operand_values` is produced by or transitively depends on any node
/// in `replaced_nodes`.
pub(crate) fn is_region_cycle_free(
    graph: &Graph,
    index: &GraphIndex,
    replaced_nodes: &[NodeId],
    operand_values: impl IntoIterator<Item = ValueId>,
) -> bool {
    let replaced_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    let mut producers: HashSet<NodeId> = HashSet::new();
    for v in operand_values {
        if let Some((pid, _)) = index.producer_of(v) {
            if replaced_set.contains(&pid) {
                return false;
            }
            producers.insert(pid);
        }
    }
    producers.is_empty() || !index.reaches_any(graph, replaced_nodes, &producers)
}

/// Private backward elementwise prologue chain captured over a 2D `[rows, cols]` tile grid for
/// 1-lane Stage 4 row hooks (`rime.block_quantize(prologue=...)`, `rime.gated_read(streams_prologue=...)`).
pub(crate) struct PrivateRowPrologue {
    pub(crate) root_val: ValueId,
    pub(crate) nodes: Vec<NodeId>,
    pub(crate) compiled: CompiledHook,
}

/// Shared context for capturing upstream elementwise prologues into a row kernel.
pub(crate) struct RowPrologueCtx<'a> {
    pub(crate) graph: &'a Graph,
    pub(crate) index: &'a GraphIndex,
    pub(crate) target: NvidiaTargetFacts,
    pub(crate) claimed: &'a HashSet<NodeId>,
    pub(crate) anchor_id: NodeId,
    pub(crate) grid: &'a TileGrid,
    pub(crate) extra_operands: &'a [ValueId],
}

/// Walks backward from `input_val` (`[rows, cols]`) across private same-grid elementwise ops
/// (casts, scales, adds, activations), compiles them into a validated 1-lane `F32`-kind
/// `hooks::Program`, and verifies neither `root_val`, any side operand, nor `extra_operands`
/// depends on any absorbed node.
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_private_row_prologue(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    input_val: ValueId,
    grid: &TileGrid,
    extra_operands: &[ValueId],
) -> Option<PrivateRowPrologue> {
    let ctx = RowPrologueCtx { graph, index, target, claimed, anchor_id, grid, extra_operands };
    capture_row_prologue(&ctx, input_val, false)
}

/// Captures an upstream 1-lane elementwise prologue feeding `input_val`; when `allow_output_escape`
/// is true, `input_val` itself may have other users (for emitters supporting `keep_activation`),
/// while all strictly internal prologue nodes remain private.
pub(crate) fn capture_row_prologue(
    ctx: &RowPrologueCtx<'_>,
    input_val: ValueId,
    allow_output_escape: bool,
) -> Option<PrivateRowPrologue> {
    let &RowPrologueCtx { graph, index, target, claimed, anchor_id, grid, extra_operands } = ctx;
    let x_sh = graph.value_shape(input_val);
    let mut visited = Vec::new();
    let mut seen: HashSet<NodeId> = HashSet::new();
    let mut cur = input_val;
    let root_val = loop {
        if cur == input_val {
            if !allow_output_escape
                && (index.is_graph_output(cur) || index.users_of(cur) != [anchor_id])
            {
                break cur;
            }
        } else if index.is_graph_output(cur)
            || index.users_of(cur).iter().any(|&u| !seen.contains(&u))
        {
            break cur;
        }
        let Some((pid, _)) = index.producer_of(cur) else {
            break cur;
        };
        if claimed.contains(&pid) || pid == anchor_id || !seen.insert(pid) {
            break cur;
        }
        let pn = graph.node(pid);
        if pn.results.len() != 1 || !pn.op.is_elementwise() || !grid.matches_element_grid(graph.value_shape(cur)) {
            seen.remove(&pid);
            break cur;
        }
        let next = pn.operands.iter().copied().find(|&op| {
            grid.matches_element_grid(graph.value_shape(op))
                && index.scalar_const(graph, op).is_none()
                && resolve_side_index(graph, index, op, grid).is_none_or(|(_, idx, _)| idx == Index::ELEMENT)
        });
        visited.push(pid);
        match next {
            Some(v) => cur = v,
            None => {
                visited.pop();
                seen.remove(&pid);
                break cur;
            }
        }
    };
    if visited.is_empty() || root_val == input_val {
        return None;
    }
    visited.reverse();
    let compiled = compile_hook_subgraph(graph, index, grid, &[root_val], &visited, &[input_val], false)?;
    if compiled.program.outputs().len() != 1
        || compiled.program.outputs()[0].dtype.kind() != HookKind::F32
        || validate_row_program(&compiled.program, 1, target).is_err()
    {
        return None;
    }
    let root_sh = graph.value_shape(root_val);
    if root_sh.dtype.to_row_io_dtype().is_none() || root_sh.dims != x_sh.dims {
        return None;
    }
    let mut replaced_nodes = visited.clone();
    replaced_nodes.push(anchor_id);
    if !is_region_cycle_free(
        graph,
        index,
        &replaced_nodes,
        std::iter::once(root_val)
            .chain(extra_operands.iter().copied())
            .chain(compiled.sides.iter().filter_map(|s| s.value)),
    ) {
        return None;
    }
    Some(PrivateRowPrologue { root_val, nodes: visited, compiled })
}

/// Captures an upstream packed 2-part elementwise DAG (`Slice(0..H)` + `Slice(H..2H)` from one
/// `[rows, 2*cols]` tensor, e.g. `silu(gate) * up [* routing_weight]`) into a validated 2-lane
/// `hooks::Program` for `rime.block_quantize(input_parts=2, prologue=...)`.
pub(crate) fn capture_packed_two_part_row_prologue(
    ctx: &RowPrologueCtx<'_>,
    input_val: ValueId,
    allow_output_escape: bool,
) -> Option<PrivateRowPrologue> {
    let &RowPrologueCtx { graph, index, target, claimed, anchor_id, grid, extra_operands } = ctx;
    if !allow_output_escape
        && (index.is_graph_output(input_val) || index.users_of(input_val) != [anchor_id])
    {
        return None;
    }
    let (root_nid, _) = index.producer_of(input_val)?;
    if claimed.contains(&root_nid) || root_nid == anchor_id {
        return None;
    }
    let root_node = graph.node(root_nid);
    if root_node.results.len() != 1
        || !root_node.op.is_elementwise()
        || !grid.matches_element_grid(graph.value_shape(input_val))
    {
        return None;
    }

    let mut dag_set: HashSet<NodeId> = HashSet::from([root_nid]);
    let mut worklist = vec![root_nid];
    let mut slice_leaves: Vec<ValueId> = Vec::new();
    while let Some(nid) = worklist.pop() {
        for &op in &graph.node(nid).operands {
            if index.scalar_const(graph, op).is_some() {
                continue;
            }
            if resolve_side_index(graph, index, op, grid)
                .is_some_and(|(_, idx, _)| idx != Index::ELEMENT)
            {
                continue;
            }
            if !grid.matches_element_grid(graph.value_shape(op)) {
                continue;
            }
            let Some((pid, _)) = index.producer_of(op) else { continue };
            if claimed.contains(&pid) || pid == anchor_id {
                continue;
            }
            let pn = graph.node(pid);
            if matches!(pn.op, Op::Slice { .. }) {
                if !slice_leaves.contains(&op) {
                    slice_leaves.push(op);
                }
            } else if pn.results.len() == 1
                && pn.op.is_elementwise()
                && dag_set.insert(pid)
            {
                worklist.push(pid);
            }
        }
    }
    if slice_leaves.len() != 2 {
        return None;
    }
    let (packed_val, s0, s1) =
        crate::recognize::match_packed_halves(graph, index, claimed, slice_leaves[0], slice_leaves[1])
            .or_else(|| {
                crate::recognize::match_packed_halves(
                    graph,
                    index,
                    claimed,
                    slice_leaves[1],
                    slice_leaves[0],
                )
            })?;
    let packed_sh = graph.value_shape(packed_val);
    if packed_sh.rank() != 2
        || packed_sh.dtype.to_row_io_dtype().is_none()
        || packed_sh.dims.as_slice() != [grid.rows, grid.cols.checked_mul(2)?]
    {
        return None;
    }

    let mut dag_nodes: Vec<NodeId> = dag_set.iter().copied().collect();
    dag_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    let mut rep_set = dag_set;
    rep_set.insert(anchor_id);
    for &nid in &dag_nodes {
        let r = graph.node(nid).results[0];
        if r != input_val && index.escapes(r, &rep_set) {
            return None;
        }
    }

    let compiled = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[graph.node(s0).results[0], graph.node(s1).results[0]],
        &dag_nodes,
        &[input_val],
        false,
    )?;
    if compiled.program.outputs().len() != 1
        || compiled.program.outputs()[0].dtype.kind() != HookKind::F32
        || validate_row_program(&compiled.program, 2, target).is_err()
    {
        return None;
    }

    let mut all_nodes = dag_nodes;
    let mut slice_set = rep_set;
    slice_set.insert(s0);
    slice_set.insert(s1);
    for sid in [s0, s1] {
        if !index.escapes(graph.node(sid).results[0], &slice_set) {
            all_nodes.push(sid);
        }
    }
    all_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    all_nodes.dedup();
    let mut replaced_nodes = all_nodes.clone();
    replaced_nodes.push(anchor_id);
    if !is_region_cycle_free(
        graph,
        index,
        &replaced_nodes,
        std::iter::once(packed_val)
            .chain(extra_operands.iter().copied())
            .chain(compiled.sides.iter().filter_map(|s| s.value)),
    ) {
        return None;
    }
    Some(PrivateRowPrologue { root_val: packed_val, nodes: all_nodes, compiled })
}

/// Private upstream parted elementwise / stream-concatenation prologue captured as a 0-lane,
/// `streams`-output `hooks::Program` for `rime.mhc_collapsed_norm(formed=...)`.
pub(crate) struct PrivateFormedPrologue {
    pub(crate) nodes: Vec<NodeId>,
    pub(crate) compiled: CompiledHook,
}

/// Captures a private upstream parted DAG (elementwise ops, casts, reshapes, and/or stream-stacking
/// `Op::Concatenate`) producing `streams_val` (`[R, S * C]`) into a validated 0-lane,
/// `streams`-output `formed` `hooks::Program`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_private_parted_formed(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    streams_val: ValueId,
    parted_grid: &TileGrid,
    streams: u32,
    extra_operands: &[ValueId],
) -> Option<PrivateFormedPrologue> {
    if streams == 0
        || !parted_grid.cols.is_multiple_of(u64::from(streams))
        || index.is_graph_output(streams_val)
        || index.users_of(streams_val) != [anchor_id]
    {
        return None;
    }
    let out_sh = graph.value_shape(streams_val);
    let out_hook_dt = out_sh.dtype.to_hook_dtype()?;
    if out_hook_dt.kind() != HookKind::F32 {
        return None;
    }
    let cols = parted_grid.cols / u64::from(streams);
    let elem_grid = TileGrid::from_2d(parted_grid.rows, cols);

    let (root_pid, _) = index.producer_of(streams_val)?;
    if claimed.contains(&root_pid) || root_pid == anchor_id {
        return None;
    }

    let is_eligible_parted = |nid: NodeId| -> bool {
        if claimed.contains(&nid) || nid == anchor_id {
            return false;
        }
        let n = graph.node(nid);
        if n.results.len() != 1 {
            return false;
        }
        let sh = graph.value_shape(n.results[0]);
        if !parted_grid.matches_parted_grid(sh, streams) {
            return false;
        }
        match &n.op {
            Op::Concatenate { .. } => is_stream_stack_concat(graph, n, parted_grid, streams),
            Op::Reshape => {
                n.operands.len() == 1
                    && parted_grid.matches_parted_grid(graph.value_shape(n.operands[0]), streams)
            }
            Op::Bitcast => {
                n.operands.len() == 1
                    && graph.value_shape(n.operands[0]).dtype == sh.dtype
                    && parted_grid.matches_parted_grid(graph.value_shape(n.operands[0]), streams)
            }
            op if op.is_elementwise() => true,
            _ => false,
        }
    };

    if !is_eligible_parted(root_pid) {
        return None;
    }

    // 1. Optimistic backward DFS collecting eligible parted producers from `root_pid`.
    let mut kept: HashSet<NodeId> = HashSet::new();
    let mut stack = vec![root_pid];
    while let Some(nid) = stack.pop() {
        if !kept.insert(nid) {
            continue;
        }
        let n = graph.node(nid);
        if matches!(n.op, Op::Concatenate { .. }) {
            // Stream-stacking Concatenate forms the parted boundary; per-stream operands resolve on `elem_grid`.
            continue;
        }
        for &op_v in &n.operands {
            if index.scalar_const(graph, op_v).is_some() {
                continue;
            }
            if let Some((pid, _)) = index.producer_of(op_v)
                && !kept.contains(&pid)
                && is_eligible_parted(pid)
            {
                stack.push(pid);
            }
        }
    }

    // 2. Fixed-point pruning: remove any node whose output escapes `kept ∪ {anchor_id}` or is no
    //    longer backward-reachable from `root_pid` inside `kept`.
    loop {
        let mut allowed = kept.clone();
        allowed.insert(anchor_id);
        let prev_len = kept.len();
        kept.retain(|&nid| !index.escapes(graph.node(nid).results[0], &allowed));
        if !kept.contains(&root_pid) {
            return None;
        }
        let mut reachable: HashSet<NodeId> = HashSet::new();
        let mut rstack = vec![root_pid];
        while let Some(nid) = rstack.pop() {
            if !reachable.insert(nid) {
                continue;
            }
            let n = graph.node(nid);
            if matches!(n.op, Op::Concatenate { .. }) {
                continue;
            }
            for &op_v in &n.operands {
                if let Some((pid, _)) = index.producer_of(op_v)
                    && kept.contains(&pid)
                    && !reachable.contains(&pid)
                {
                    rstack.push(pid);
                }
            }
        }
        kept = reachable;
        if kept.len() == prev_len {
            break;
        }
    }

    // Require at least one materialized compute/concat node (never replace vectorized raw reads
    // with scalar `formed` solely to peel zero-cost reshapes).
    if !kept.iter().any(|&nid| !is_pure_view_node(graph, nid)) {
        return None;
    }

    let mut compile_nodes: Vec<NodeId> = kept.iter().copied().collect();
    compile_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    // 3. Compile into a 0-lane, `streams`-output `hooks::Program`.
    let mut builder = Builder::new(0);
    let mut side_map: HashMap<(ValueId, Index), u8> = HashMap::new();
    let mut sides: Vec<SlotShape> = Vec::new();
    let mut stream_outs: Vec<HookVal> = Vec::with_capacity(streams as usize);

    for s in 0..streams {
        let mut env: HashMap<ValueId, HookVal> = HashMap::new();
        let mut st = HookEmitState {
            graph, index, builder: &mut builder, env: &mut env,
            side_map: &mut side_map, sides: &mut sides,
        };
        emit_hook_node_list(
            &mut st,
            &compile_nodes,
            |sh| parted_grid.matches_parted_grid(sh, streams),
            |v| resolve_parted_side_index(graph, index, v, parted_grid, streams, s),
            Some((parted_grid, &elem_grid, streams, s)),
        )?;
        stream_outs.push(*env.get(&streams_val)?);
    }
    for hv in stream_outs {
        builder.output(hv, out_hook_dt).ok()?;
    }
    let program = builder.finish().ok()?;
    if program.outputs().len() != streams as usize
        || validate_row_program(&program, 0, target).is_err()
    {
        return None;
    }

    // 4. Absorb dead peeled wrapper/constant helpers strictly between `compile_nodes` and final operands.
    let final_operands: HashSet<ValueId> = extra_operands
        .iter()
        .copied()
        .chain(sides.iter().filter_map(|s| s.value))
        .collect();
    let mut rep_set: HashSet<NodeId> = compile_nodes.iter().copied().collect();
    rep_set.insert(anchor_id);
    let empty_keep = HashSet::new();
    absorb_private_peeled_helpers(
        graph,
        index,
        claimed,
        &empty_keep,
        &final_operands,
        &mut rep_set,
    );

    rep_set.remove(&anchor_id);
    let mut nodes: Vec<NodeId> = rep_set.into_iter().collect();
    nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let mut replaced_with_anchor = nodes.clone();
    replaced_with_anchor.push(anchor_id);
    if !is_region_cycle_free(graph, index, &replaced_with_anchor, final_operands.iter().copied()) {
        return None;
    }

    let compiled = CompiledHook {
        program,
        sides,
        outputs: vec![SlotShape::bound(streams_val, out_sh.dtype, vec![parted_grid.rows, parted_grid.cols])],
    };
    Some(PrivateFormedPrologue { nodes, compiled })
}

/// Absorbs private peeled wrapper helpers (`Broadcast`, `Reshape`, `Bitcast`, `Convert`,
/// `Constant`) feeding `rep_set` that become dead once `rep_set` binds `final_operands` directly
/// (stopping at any `claimed`, `keep`, or `final_operands` boundary). Processes reachable helpers
/// in strict reverse topological order so shared peeled chains (e.g. `B` used by both the region
/// and a private `Convert(B)`) are resolved deterministically without cloning `rep_set`.
pub(crate) fn absorb_private_peeled_helpers(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    keep: &HashSet<NodeId>,
    final_operands: &HashSet<ValueId>,
    rep_set: &mut HashSet<NodeId>,
) {
    let mut stack: Vec<ValueId> = Vec::new();
    for &nid in rep_set.iter() {
        stack.extend_from_slice(&graph.node(nid).operands);
    }
    let mut seen_vals: HashSet<ValueId> = HashSet::new();
    let mut candidates: Vec<NodeId> = Vec::new();
    let mut seen_nodes: HashSet<NodeId> = HashSet::new();
    while let Some(v) = stack.pop() {
        if !seen_vals.insert(v) || final_operands.contains(&v) {
            continue;
        }
        let Some((hid, _)) = index.producer_of(v) else {
            continue;
        };
        if rep_set.contains(&hid) || claimed.contains(&hid) || keep.contains(&hid) {
            continue;
        }
        let hn = graph.node(hid);
        if hn.results.len() != 1
            || !matches!(
                hn.op,
                Op::Broadcast { .. } | Op::Reshape | Op::Bitcast | Op::Convert | Op::Constant(_)
            )
        {
            continue;
        }
        if seen_nodes.insert(hid) {
            candidates.push(hid);
            stack.extend_from_slice(&hn.operands);
        }
    }
    // Reverse topological order guarantees every downstream helper consumer is evaluated (and
    // added to `rep_set` if dead) strictly before any upstream shared helper it consumes.
    candidates.sort_by(|a, b| {
        let pa = index.topo_pos.get(a).copied().unwrap_or(0);
        let pb = index.topo_pos.get(b).copied().unwrap_or(0);
        pb.cmp(&pa)
    });
    for hid in candidates {
        let rv = graph.node(hid).results[0];
        if !index.graph_outputs.contains(&rv)
            && index.users[rv.0 as usize].iter().all(|u| rep_set.contains(u))
        {
            rep_set.insert(hid);
        }
    }
}
