//! Post-op hook and write-statistics fusion for Stage 4 `rows` composites:
//! - `rime.row_norm_bwd` (`dx`) cotangent hooks (`hook=`),
//! - `rime.mhc_collapsed_norm` (`backward=true`, `dstreams`) parted cotangent hooks (`hook=`, `hook_outs=`),
//! - `rime.gated_read` (`backward=true`, `d_streams`) parted cotangent hooks (`hook=`, `hook_outs=`),
//! - `rime.row_norm_fwd` (`y`) and `rime.mhc_collapsed_norm` (`backward=false`, `y`) post-norm
//!   epilogue hooks (`hook=` / `epilogue_hook=`, preserving source rounding sites),
//! - `rime.mhc_stream_mix` (`backward=false`, `out`) + next-site sum-of-squares (`emit_squares=true`).

use std::collections::HashSet;

use rime_ptx::codegen::hooks::Program as HookProgram;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::hooked::validate_row_program;

use crate::RewriteOptions;
use crate::hook_build::{
    TileGrid, collect_forward_elementwise_region, collect_forward_elementwise_region_matching,
    compile_hook_subgraph, compile_parted_hook_subgraph, is_pure_view_node,
    severed_side_materialization_cost,
};
use crate::ir::{
    AttrVal, BinaryOp, Dtype, Graph, GraphIndex, NodeId, Op, ReduceKind, Replacement, SlotShape,
    ValueId,
};

#[derive(Clone, Copy)]
struct RowHookCtx<'a> {
    graph: &'a Graph,
    index: &'a GraphIndex,
    target: NvidiaTargetFacts,
    options: &'a RewriteOptions,
    claimed: &'a HashSet<NodeId>,
}

/// Strictly parses an optional typed attribute, returning `None` if `key` is present with a
/// mismatched value type or duplicated (preserving invalid attributes for Stage 4 contract validation).
fn opt_attr<'a, T>(
    attrs: &'a [(String, AttrVal)],
    key: &str,
    default: T,
    parse: impl Fn(&'a AttrVal) -> Option<T>,
) -> Option<T> {
    let mut out = default;
    let mut seen = false;
    for (k, v) in attrs {
        if k == key {
            if seen {
                return None;
            }
            out = parse(v)?;
            seen = true;
        }
    }
    Some(out)
}

fn opt_attr_bool(attrs: &[(String, AttrVal)], key: &str, default: bool) -> Option<bool> {
    opt_attr(attrs, key, default, |v| match v { AttrVal::Bool(b) => Some(*b), _ => None })
}

fn opt_attr_str<'a>(attrs: &'a [(String, AttrVal)], key: &str, default: &'a str) -> Option<&'a str> {
    opt_attr(attrs, key, default, |v| match v { AttrVal::Str(s) => Some(s.as_str()), _ => None })
}

/// Matched pre-norm residual add `sum = x + branch` (either direct IO-dtype `Add` or narrowed
/// `Convert(io_dtype, Add(widen(x), widen(branch)))`) feeding `rime.row_norm_fwd(residual="none")`
/// through zero or more dtype-preserving `Reshape`/`Bitcast` views.
pub(crate) struct UpstreamResidualAdd {
    pub(crate) x_val: ValueId,
    pub(crate) branch_val: ValueId,
    pub(crate) sum_val: ValueId,
    pub(crate) sum_escapes: bool,
    pub(crate) replaced_nodes: Vec<NodeId>,
    pub(crate) sum_bytes: u64,
    pub(crate) severed_bytes: u64,
    pub(crate) severed_cnt: usize,
}

/// Matches an upstream residual `Add` feeding `norm_id`'s operand 0 (`norm_x`, logical `[rows, cols]`)
/// whose arithmetic is bit-identical to `rows/norm.rs`'s `ResidualMode::Add`
/// (`round_to_io(f32(x) + f32(branch))`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn match_upstream_residual_add(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    norm_id: NodeId,
    norm_x: ValueId,
    rows: u64,
    cols: u64,
    other_norm_operands: &[ValueId],
    extra_region_nodes: &[NodeId],
) -> Option<UpstreamResidualAdd> {
    if rows == 0 || cols == 0 {
        return None;
    }
    let total_elems = rows.checked_mul(cols)?;
    let norm_x_sh = graph.value_shape(norm_x);
    let io_dt = norm_x_sh.dtype;
    io_dt.to_row_io_dtype()?;
    if norm_x_sh.num_elements() != Some(total_elems) {
        return None;
    }

    // Walk backward across zero or more dtype-preserving `Reshape`/`Bitcast` bridges from `norm_x`
    // to the candidate `Add` (or narrowed F32 `Add`) output `sum_val`.
    let mut bridge_nodes: Vec<NodeId> = Vec::new();
    let mut seen_vals: HashSet<ValueId> = HashSet::from([norm_x]);
    let mut cur = norm_x;
    loop {
        let (pid, _) = index.producer_of(cur)?;
        if claimed.contains(&pid) || pid == norm_id {
            return None;
        }
        let pnode = graph.node(pid);
        match &pnode.op {
            Op::Reshape | Op::Bitcast if pnode.operands.len() == 1 && pnode.results.len() == 1 => {
                let src = pnode.operands[0];
                let src_sh = graph.value_shape(src);
                if src_sh.dtype != io_dt
                    || src_sh.num_elements() != Some(total_elems)
                    || !seen_vals.insert(src)
                {
                    return None;
                }
                bridge_nodes.push(pid);
                cur = src;
            }
            _ => break,
        }
    }

    let sum_val = cur;
    let sum_sh = graph.value_shape(sum_val);
    let (sum_id, _) = index.producer_of(sum_val)?;
    if claimed.contains(&sum_id) || sum_id == norm_id {
        return None;
    }
    let sum_node = graph.node(sum_id);

    let (x_val, branch_val, mut core_nodes, widen_candidates): (
        ValueId,
        ValueId,
        Vec<NodeId>,
        [Option<NodeId>; 2],
    ) = match &sum_node.op {
        Op::Binary(BinaryOp::Add) if sum_node.operands.len() == 2 && sum_node.results.len() == 1 => {
            let lhs = sum_node.operands[0];
            let rhs = sum_node.operands[1];
            let lhs_sh = graph.value_shape(lhs);
            let rhs_sh = graph.value_shape(rhs);
            if lhs_sh.dtype != io_dt
                || rhs_sh.dtype != io_dt
                || lhs_sh.dims != sum_sh.dims
                || rhs_sh.dims != sum_sh.dims
            {
                return None;
            }
            (lhs, rhs, vec![sum_id], [None, None])
        }
        Op::Convert
            if sum_node.operands.len() == 1
                && sum_node.results.len() == 1
                && matches!(io_dt, Dtype::Bf16 | Dtype::F16) =>
        {
            let f32_add_val = sum_node.operands[0];
            if graph.value_shape(f32_add_val).dtype != Dtype::F32 {
                return None;
            }
            let (add_id, _) = index.producer_of(f32_add_val)?;
            if claimed.contains(&add_id) || add_id == norm_id || add_id == sum_id {
                return None;
            }
            let add_node = graph.node(add_id);
            if !matches!(add_node.op, Op::Binary(BinaryOp::Add))
                || add_node.operands.len() != 2
                || add_node.results.len() != 1
            {
                return None;
            }
            let add_only: HashSet<NodeId> = [add_id, sum_id].into_iter().collect();
            if index.escapes(f32_add_val, &add_only) {
                return None;
            }
            let unwrap_widen = |op_v: ValueId| -> (ValueId, Option<NodeId>) {
                if let Some((wid, _)) = index.producer_of(op_v)
                    && !claimed.contains(&wid)
                    && wid != norm_id
                    && wid != sum_id
                    && wid != add_id
                    && matches!(graph.node(wid).op, Op::Convert)
                    && graph.node(wid).operands.len() == 1
                {
                    let src = graph.node(wid).operands[0];
                    if matches!(graph.value_shape(src).dtype, Dtype::Bf16 | Dtype::F16) {
                        return (src, Some(wid));
                    }
                }
                (op_v, None)
            };
            let (raw0, wid0) = unwrap_widen(add_node.operands[0]);
            let (raw1, wid1) = unwrap_widen(add_node.operands[1]);
            let sh0 = graph.value_shape(raw0);
            let sh1 = graph.value_shape(raw1);
            sh0.dtype.to_row_io_dtype()?;
            sh1.dtype.to_row_io_dtype()?;
            if sh0.dims != sum_sh.dims || sh1.dims != sum_sh.dims {
                return None;
            }
            let (xv, bv) = if sh0.dtype == io_dt {
                (raw0, raw1)
            } else if sh1.dtype == io_dt {
                (raw1, raw0)
            } else {
                return None;
            };
            (xv, bv, vec![add_id, sum_id], [wid0, wid1])
        }
        _ => return None,
    };

    // Absorb private widening converts whose results feed only the replaced region.
    let mut region_set: HashSet<NodeId> = HashSet::with_capacity(core_nodes.len() + bridge_nodes.len() + 4);
    region_set.insert(norm_id);
    region_set.extend(extra_region_nodes.iter().copied());
    region_set.extend(core_nodes.iter().copied());
    for wid in widen_candidates.into_iter().flatten() {
        if region_set.contains(&wid) {
            continue;
        }
        let wres = graph.node(wid).results[0];
        if !index.escapes(wres, &region_set) {
            region_set.insert(wid);
            core_nodes.push(wid);
        }
    }

    // Absorb private Reshape/Bitcast bridges walking from `norm_id` back toward `sum_val`.
    let mut replaced_nodes = core_nodes;
    for &bid in &bridge_nodes {
        let bres = graph.node(bid).results[0];
        if !index.escapes(bres, &region_set) {
            region_set.insert(bid);
            replaced_nodes.push(bid);
        }
    }
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();

    // Verify no operand of the fused norm (including `x_val`, `branch_val`, weight, bias, gate, or
    // epilogue sides) transitively depends on any replaced add/bridge node.
    let mut operand_producers: HashSet<NodeId> = HashSet::new();
    for &op_v in [x_val, branch_val].iter().chain(other_norm_operands.iter()) {
        if let Some((pid, _)) = index.producer_of(op_v) {
            if region_set.contains(&pid) {
                return None;
            }
            operand_producers.insert(pid);
        }
    }
    if !operand_producers.is_empty() && index.reaches_any(graph, &replaced_nodes, &operand_producers) {
        return None;
    }

    let sum_escapes = index.escapes(sum_val, &region_set);
    let sum_bytes = sum_sh.byte_size().unwrap_or(0);
    let side_slots = [
        SlotShape::bound(x_val, graph.value_shape(x_val).dtype, vec![rows, cols]),
        SlotShape::bound(branch_val, graph.value_shape(branch_val).dtype, vec![rows, cols]),
    ];
    let mut seen_severed = HashSet::new();
    let mut only_region_memo = std::collections::HashMap::new();
    let (severed_bytes, severed_cnt) = severed_side_materialization_cost(
        graph,
        index,
        &side_slots,
        &region_set,
        &mut seen_severed,
        &mut only_region_memo,
    );

    Some(UpstreamResidualAdd {
        x_val,
        branch_val,
        sum_val,
        sum_escapes,
        replaced_nodes,
        sum_bytes,
        severed_bytes,
        severed_cnt,
    })
}

/// Absorbs fusible elementwise consumers and next-site sum-of-squares reductions into Stage 4
/// `rows` composites.
pub fn fuse_row_hooks(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    let mut out = Vec::new();
    // Pass 1: run `rime.row_norm_bwd` first so consumer-side `add(dy0, dy1) -> row_norm_bwd`
    // absorbs cleanly into vectorized `has_dy_add=true` before upstream producers (such as
    // `rime.gated_read`, which drops from 128-bit `v4.b32` to scalar when hooked) can claim it.
    for row_norm_bwd_pass in [true, false] {
        for node in &graph.nodes {
            if claimed.contains(&node.id) {
                continue;
            }
            let Op::Composite { name, version: 1, attrs } = &node.op else {
                continue;
            };
            let is_rnb = name == "rime.row_norm_bwd";
            if is_rnb != row_norm_bwd_pass {
                continue;
            }
            let Some(&primary_val) = node.results.first() else {
                continue;
            };
            let ctx = RowHookCtx { graph, index, target, options, claimed };
            let rep = match name.as_str() {
                "rime.row_norm_bwd" => {
                    TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                        try_hook_row_norm_bwd(ctx, node.id, attrs, primary_val, &grid)
                    })
                }
                "rime.row_norm_fwd" => try_fuse_row_norm_fwd(ctx, node.id, attrs),
                "rime.mhc_collapsed_norm" => {
                    match opt_attr_bool(attrs, "backward", false) {
                        Some(true) => {
                            if attrs.iter().any(|(k, _)| k == "hook" || k == "hook_outs") {
                                None
                            } else {
                                TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                                    try_hook_mhc_collapsed_bwd(ctx, node.id, attrs, primary_val, &grid)
                                })
                            }
                        }
                        Some(false) => {
                            if attrs.iter().any(|(k, _)| k == "epilogue_hook") {
                                None
                            } else {
                                TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                                    try_hook_mhc_collapsed_fwd(ctx, node.id, attrs, primary_val, &grid)
                                })
                            }
                        }
                        None => None,
                    }
                }
                "rime.gated_read" => {
                    if attrs.iter().any(|(k, _)| k == "hook" || k == "hook_outs") {
                        None
                    } else {
                        try_hook_gated_read_bwd(ctx, node.id, attrs)
                    }
                }
                "rime.mhc_stream_mix" => {
                    TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                        try_fuse_mhc_stream_mix_squares(ctx, node.id, attrs, primary_val, &grid)
                    })
                }
                _ => None,
            };
            let Some(rep) = rep else {
                continue;
            };
            if !admit(&rep) {
                continue;
            }
            for &nid in &rep.replaced_nodes {
                claimed.insert(nid);
            }
            out.push(rep);
        }
    }
    out.sort_by_key(|r| r.anchor);
    out
}

fn try_hook_gated_read_bwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    if !opt_attr_bool(orig_attrs, "backward", false)? {
        return None;
    }
    let ways = orig_attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("ways", AttrVal::I64(w)) if *w >= 1 => u32::try_from(*w).ok(),
        _ => None,
    })?;
    let anchor_node = graph.node(anchor_id);
    if anchor_node.results.len() != 2 {
        return None;
    }
    let d_up_val = anchor_node.results[0];
    let d_streams_val = anchor_node.results[1];
    let parted_grid = TileGrid::from_shape(graph.value_shape(d_streams_val))?;
    if !parted_grid.cols.is_multiple_of(u64::from(ways)) {
        return None;
    }

    let (region, compiled) = compile_parted_row_hook(
        graph,
        index,
        target,
        claimed,
        anchor_id,
        d_streams_val,
        &parted_grid,
        ways,
    )?;

    let mut operands = graph.bound_slots(&anchor_node.operands);
    operands.extend(compiled.sides.iter().cloned());

    // Hooked `rime.gated_read` backward ABI: `[d_up, hook_outs...]`.
    let d_up_sh = graph.value_shape(d_up_val);
    let mut results = vec![SlotShape::bound(d_up_val, d_up_sh.dtype, d_up_sh.dims.clone())];
    results.extend(compiled.outputs.iter().cloned());

    let hook_outs = vec!["parted"; compiled.outputs.len()].join(",");
    let mut attrs = orig_attrs.to_vec();
    attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
    attrs.push(("hook_outs".to_owned(), AttrVal::Str(hook_outs)));

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);

    let estimated_saved_seconds = row_hook_saved_seconds(
        graph,
        index,
        target,
        d_streams_val,
        &compiled.sides,
        &compiled.outputs,
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.gated_read",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

/// Compiles a single-output post-norm forward epilogue hook on `y_val`, preserving `y_val`'s
/// source rounding site and enforcing the row-hook validation and cost gates.
fn compile_forward_norm_epilogue(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    y_val: ValueId,
    grid: &TileGrid,
) -> Option<(crate::hook_build::ForwardElementwiseRegion, crate::hook_build::CompiledHook, f64)> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let region = collect_row_hook_region(graph, index, claimed, anchor_id, y_val, grid)?;
    // Single-output forward epilogue replaces `results[0]`, so `y_val` must be private to the
    // consumer chain and produce exactly one escaping elementwise output.
    if index.escapes(y_val, &region.region_set) || region.outputs.len() != 1 {
        return None;
    }
    let compiled = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[y_val],
        &region.compile_nodes,
        &region.outputs,
        true,
    )?;
    if compiled.program.outputs().len() != 1
        || validate_row_program(&compiled.program, 1, target).is_err()
    {
        return None;
    }
    let saved_s = row_hook_saved_seconds(
        graph,
        index,
        target,
        y_val,
        &compiled.sides,
        &compiled.outputs,
        &region.region_set,
    );
    if options.use_cost_gate && saved_s <= 0.0 {
        return None;
    }
    Some((region, compiled, saved_s))
}

/// Absorbs an upstream pre-norm residual `Add` (`residual="none" -> "add"`) and/or a downstream
/// post-norm elementwise epilogue hook (`hook=`) into `rime.row_norm_fwd`.
fn try_fuse_row_norm_fwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let anchor_node = graph.node(anchor_id);
    let x_val = *anchor_node.operands.first()?;
    let x_grid = TileGrid::from_shape(graph.value_shape(x_val))?;
    let ep = opt_attr_str(orig_attrs, "epilogue", "plain")?;
    let residual = opt_attr_str(orig_attrs, "residual", "none")?;
    let has_total = opt_attr_bool(orig_attrs, "has_total", false)?;
    let has_weight = opt_attr_bool(orig_attrs, "has_weight", true)?;
    let has_bias = opt_attr_bool(orig_attrs, "has_bias", false)?;
    let has_hook = orig_attrs.iter().any(|(k, _)| k == "hook");

    // 1. Check optional downstream post-norm epilogue hook on `y` (`epilogue="plain"`, no hook yet).
    let y_val = *anchor_node.results.first()?;
    let downstream = if ep == "plain" && !has_hook {
        TileGrid::from_shape(graph.value_shape(y_val))
            .and_then(|y_grid| compile_forward_norm_epilogue(ctx, anchor_id, y_val, &y_grid))
    } else {
        None
    };

    // 2. Check optional upstream pre-norm residual `Add` (`residual="none"`, `!has_total`).
    let branch_insert_idx = 1 + usize::from(has_weight) + usize::from(has_bias);
    let upstream_add = if residual == "none" && !has_total && anchor_node.operands.len() >= branch_insert_idx {
        let mut other_ops: Vec<ValueId> = anchor_node.operands[1..].to_vec();
        let mut extra_nodes: Vec<NodeId> = Vec::new();
        if let Some((ref region, ref compiled, _)) = downstream {
            other_ops.extend(compiled.sides.iter().filter_map(|s| s.value));
            extra_nodes.extend(region.nodes.iter().copied());
        }
        match_upstream_residual_add(
            graph,
            index,
            claimed,
            anchor_id,
            x_val,
            x_grid.rows,
            x_grid.cols,
            &other_ops,
            &extra_nodes,
        )
        .and_then(|add| {
            let bw = crate::dram_bytes_per_sec(target);
            let launch_s = if add.severed_cnt == 0 { crate::kernel_launch_seconds(target) } else { 0.0 };
            let add_saved_s = launch_s + (add.sum_bytes as f64 - add.severed_bytes as f64) / bw;
            if options.use_cost_gate && add_saved_s <= 0.0 {
                None
            } else {
                Some((add, add_saved_s))
            }
        })
    } else {
        None
    };

    if downstream.is_none() && upstream_add.is_none() {
        return None;
    }

    let mut operands = graph.bound_slots(&anchor_node.operands);
    let mut results = graph.bound_slots(&anchor_node.results);
    let mut attrs: Vec<(String, AttrVal)> = orig_attrs.to_vec();
    let mut replaced_nodes = vec![anchor_id];
    let mut estimated_saved_seconds = 0.0;

    if let Some((region, compiled, hook_saved_s)) = downstream {
        operands.extend(compiled.sides.iter().cloned());
        results[0] = compiled.outputs[0].clone();
        attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
        replaced_nodes.extend(&region.nodes);
        estimated_saved_seconds += hook_saved_s;
    }
    if let Some((add, add_saved_s)) = upstream_add {
        let x_dt = graph.value_shape(add.x_val).dtype;
        let br_dt = graph.value_shape(add.branch_val).dtype;
        let sum_dt = graph.value_shape(add.sum_val).dtype;
        operands[0] = SlotShape::bound(add.x_val, x_dt, vec![x_grid.rows, x_grid.cols]);
        operands.insert(
            branch_insert_idx,
            SlotShape::bound(add.branch_val, br_dt, vec![x_grid.rows, x_grid.cols]),
        );
        let stream_slot = if add.sum_escapes {
            SlotShape::bound(add.sum_val, sum_dt, vec![x_grid.rows, x_grid.cols])
        } else {
            SlotShape::auxiliary(sum_dt, vec![x_grid.rows, x_grid.cols])
        };
        let stream_idx = usize::from(ep != "stats_only");
        results.insert(stream_idx, stream_slot);
        attrs.retain(|(k, _)| k != "residual");
        attrs.push(("residual".to_owned(), AttrVal::Str("add".to_owned())));
        replaced_nodes.extend(&add.replaced_nodes);
        estimated_saved_seconds += add_saved_s;
    }

    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.row_norm_fwd",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

fn try_hook_mhc_collapsed_fwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    y_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let (region, compiled, estimated_saved_seconds) =
        compile_forward_norm_epilogue(ctx, anchor_id, y_val, grid)?;
    let anchor_node = ctx.graph.node(anchor_id);
    let mut operands = ctx.graph.bound_slots(&anchor_node.operands);
    operands.extend(compiled.sides.iter().cloned());

    let mut results = vec![compiled.outputs[0].clone()];
    results.extend(ctx.graph.bound_slots(&anchor_node.results[1..]));

    let mut attrs = orig_attrs.to_vec();
    attrs.push(("epilogue_hook".to_owned(), AttrVal::Str(compiled.program.canonical())));

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);
    Some(Replacement::new(
        anchor_id, replaced_nodes, "rime.mhc_collapsed_norm", attrs, operands, results,
        estimated_saved_seconds,
    ))
}

#[allow(clippy::too_many_arguments)]
fn compile_parted_row_hook(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    seed_val: ValueId,
    parted_grid: &TileGrid,
    lanes: u32,
) -> Option<(crate::hook_build::ForwardElementwiseRegion, crate::hook_build::CompiledHook)> {
    let region = collect_forward_elementwise_region_matching(
        graph,
        index,
        claimed,
        anchor_id,
        seed_val,
        |sh| parted_grid.matches_parted_grid(sh, lanes),
        |op| op.is_elementwise() || matches!(op, Op::Reshape),
        true,
    )?;
    if !region.nodes.iter().any(|&nid| !is_pure_view_node(graph, nid)) {
        return None;
    }
    let compiled = compile_parted_hook_subgraph(
        graph,
        index,
        parted_grid,
        lanes,
        seed_val,
        &region.compile_nodes,
        &region.outputs,
    )?;
    let lanes_u8 = u8::try_from(lanes).ok()?;
    if validate_row_program(&compiled.program, lanes_u8, target).is_err() {
        return None;
    }
    Some((region, compiled))
}

fn collect_row_hook_region(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    seed_val: ValueId,
    grid: &TileGrid,
) -> Option<crate::hook_build::ForwardElementwiseRegion> {
    let region = collect_forward_elementwise_region(
        graph,
        index,
        claimed,
        anchor_id,
        seed_val,
        grid,
        |op| op.is_elementwise() || matches!(op, Op::Reshape),
        false,
    )?;
    region
        .nodes
        .iter()
        .any(|&nid| !is_pure_view_node(graph, nid))
        .then_some(region)
}

/// Fuses `rime.mhc_stream_mix(backward=false)` with a downstream per-row FP32 sum of squares
/// (`reduce_sum(mul(wide, wide), axis=trailing)` through optional reshapes and F32 cast, e.g.,
/// the next hyper-connection site's `stream_mixes` RMS statistics). Keeps shared `reshape`/`convert`
/// nodes alive when read by another consumer such as `dot(flat, fn.T)`.
fn try_fuse_mhc_stream_mix_squares(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    out_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let is_backward = opt_attr_bool(orig_attrs, "backward", false)?;
    let already_squares = opt_attr_bool(orig_attrs, "emit_squares", false)?;
    let anchor_node = graph.node(anchor_id);
    if is_backward || already_squares || anchor_node.results.len() != 1 {
        return None;
    }
    let streams = orig_attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("streams", AttrVal::I64(s)) if *s >= 1 => u32::try_from(*s).ok(),
        _ => None,
    })?;
    if !grid.cols.is_multiple_of(u64::from(streams)) {
        return None;
    }
    let rows = grid.rows;
    let total_elems = rows.checked_mul(grid.cols)?;

    // BFS forward through reshapes and optional widen-to-F32 to locate `sq = wide * wide` -> `reduce_sum(sq)`.
    // Preserve any intermediate `reshape`/`convert` node that escapes to another consumer (like `dot(flat, fn.T)`).
    let mut stack: Vec<(ValueId, Vec<NodeId>)> = vec![(out_val, Vec::new())];
    let mut seen_vals: HashSet<ValueId> = HashSet::from([out_val]);
    let mut matched: Option<(Vec<NodeId>, NodeId, NodeId, ValueId)> = None;

    'search: while let Some((val, path)) = stack.pop() {
        let val_sh = graph.value_shape(val);
        for &uid in index.users_of(val) {
            if claimed.contains(&uid) {
                continue;
            }
            let u = graph.node(uid);
            if u.results.len() != 1 {
                continue;
            }
            let ures = u.results[0];
            let ures_sh = graph.value_shape(ures);
            match &u.op {
                Op::Reshape if ures_sh.num_elements() == Some(total_elems) && ures_sh.dtype == val_sh.dtype => {
                    if seen_vals.insert(ures) {
                        let mut next = path.clone();
                        next.push(uid);
                        stack.push((ures, next));
                    }
                }
                Op::Convert if ures_sh.dtype == Dtype::F32 && ures_sh.dims == val_sh.dims => {
                    if seen_vals.insert(ures) {
                        let mut next = path.clone();
                        next.push(uid);
                        stack.push((ures, next));
                    }
                }
                Op::Binary(BinaryOp::Mul)
                    if val_sh.dtype == Dtype::F32
                        && u.operands.len() == 2
                        && u.operands[0] == val
                        && u.operands[1] == val =>
                {
                    // Find a `Reduce(Sum)` collapsing the trailing `grid.cols` elements per row.
                    for &rid in index.users_of(ures) {
                        if claimed.contains(&rid) {
                            continue;
                        }
                        let rnode = graph.node(rid);
                        let Op::Reduce { kind: ReduceKind::Sum, dims } = &rnode.op else {
                            continue;
                        };
                        if rnode.results.len() != 1 {
                            continue;
                        }
                        let red_val = rnode.results[0];
                        let red_sh = graph.value_shape(red_val);
                        if red_sh.dtype != Dtype::F32 || red_sh.num_elements() != Some(rows) {
                            continue;
                        }
                        // Reduced axes must be a contiguous trailing suffix whose product equals `grid.cols`.
                        let rank = ures_sh.rank();
                        let mut sorted_dims = dims.clone();
                        sorted_dims.sort_unstable();
                        sorted_dims.dedup();
                        let expected_start = rank.checked_sub(sorted_dims.len());
                        let is_trailing = expected_start.is_some_and(|st| {
                            sorted_dims.iter().enumerate().all(|(i, &ax)| ax == st + i)
                        });
                        let reduced_prod = sorted_dims
                            .iter()
                            .try_fold(1u64, |acc, &ax| acc.checked_mul(*ures_sh.dims.get(ax)?));
                        if !is_trailing || reduced_prod != Some(grid.cols) {
                            continue;
                        }
                        // Verify `sq` (`ures`) does not escape outside `rid`.
                        let sq_only_red: HashSet<NodeId> = [uid, rid].into_iter().collect();
                        if index.escapes(ures, &sq_only_red) {
                            continue;
                        }
                        matched = Some((path, uid, rid, red_val));
                        break 'search;
                    }
                }
                _ => {}
            }
        }
    }

    let (path, sq_id, red_id, red_val) = matched?;
    // Keep only private path nodes (walking backward from `sq_id` so we don't delete a shared
    // `flat = convert(reshape(out_val))` read by `dot(flat, fn.T)`).
    let mut replaced_set: HashSet<NodeId> = [anchor_id, sq_id, red_id].into_iter().collect();
    let mut replaced_nodes = vec![anchor_id];
    let mut private_path = Vec::new();
    for &pid in path.iter().rev() {
        let pval = graph.node(pid).results[0];
        if !index.escapes(pval, &replaced_set) {
            replaced_set.insert(pid);
            private_path.push(pid);
        }
    }
    private_path.reverse();
    replaced_nodes.extend(private_path);
    replaced_nodes.push(sq_id);
    replaced_nodes.push(red_id);

    let out_bytes = graph.value_shape(out_val).byte_size().unwrap_or(0);
    let sq_out_bytes = rows.saturating_mul(4);
    let bw = crate::dram_bytes_per_sec(target);
    let estimated_saved_seconds =
        crate::kernel_launch_seconds(target) + (out_bytes as f64 - sq_out_bytes as f64) / bw;
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    let operands = graph.bound_slots(&anchor_node.operands);
    let out_sh = graph.value_shape(out_val);
    let results = vec![
        SlotShape::bound(out_val, out_sh.dtype, vec![rows, grid.cols]),
        SlotShape::bound(red_val, Dtype::F32, vec![rows]),
    ];

    let mut attrs: Vec<(String, AttrVal)> = orig_attrs
        .iter()
        .filter(|(k, _)| k != "emit_squares")
        .cloned()
        .collect();
    attrs.push(("emit_squares".to_owned(), AttrVal::Bool(true)));

    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.mhc_stream_mix",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

fn try_hook_mhc_collapsed_bwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    dstreams_val: ValueId,
    parted_grid: &TileGrid,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    if !opt_attr_bool(orig_attrs, "backward", false)? {
        return None;
    }
    let streams = orig_attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("streams", AttrVal::I64(s)) if *s >= 1 => u32::try_from(*s).ok(),
        _ => None,
    })?;
    if !parted_grid.cols.is_multiple_of(u64::from(streams)) {
        return None;
    }

    let (region, compiled) = compile_parted_row_hook(
        graph,
        index,
        target,
        claimed,
        anchor_id,
        dstreams_val,
        parted_grid,
        streams,
    )?;

    let anchor_node = graph.node(anchor_id);
    let mut operands = graph.bound_slots(&anchor_node.operands);
    operands.extend(compiled.sides.iter().cloned());

    // Hooked `rime.mhc_collapsed_norm` backward ABI (`rows/pointwise.rs:730-757`):
    // omits unhooked `p_dstreams` (slot 0) and emits `[dpre, (dw_partials), hook_outs...]`.
    let mut results = graph.bound_slots(&anchor_node.results[1..]);
    results.extend(compiled.outputs.iter().cloned());

    let hook_outs = vec!["parted"; compiled.outputs.len()].join(",");
    let mut attrs = orig_attrs.to_vec();
    attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
    attrs.push(("hook_outs".to_owned(), AttrVal::Str(hook_outs)));

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);

    let estimated_saved_seconds = row_hook_saved_seconds(
        graph,
        index,
        target,
        dstreams_val,
        &compiled.sides,
        &compiled.outputs,
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement::new(
        anchor_id, replaced_nodes, "rime.mhc_collapsed_norm", attrs, operands, results,
        estimated_saved_seconds,
    ))
}

/// Finds a private single-user `Binary(Add)` (optionally followed by single-user `Reshape` /
/// `Bitcast` views of matching element count & dtype) feeding `rime.row_norm_bwd` operand 1 (`dy`).
fn match_row_norm_bwd_dy_add(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    grid: &TileGrid,
) -> Option<(Vec<NodeId>, ValueId, ValueId, Dtype)> {
    let ep = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("epilogue", AttrVal::Str(s)) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("plain");
    if ep == "stats_only"
        || orig_attrs
            .iter()
            .any(|(k, v)| k == "has_dy_add" && *v == AttrVal::Bool(true))
    {
        return None;
    }
    let anchor_node = graph.node(anchor_id);
    let dy_val = *anchor_node.operands.get(1)?;
    let dy_sh = graph.value_shape(dy_val);
    if !matches!(dy_sh.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
        || dy_sh.dims.as_slice() != [grid.rows, grid.cols]
    {
        return None;
    }
    let expected_elems = grid.rows.checked_mul(grid.cols)?;
    let mut chain = Vec::new();
    let mut cur_val = dy_val;
    let mut expected_user = anchor_id;
    let (add_id, lhs, rhs) = loop {
        if index.is_graph_output(cur_val) || index.users_of(cur_val) != [expected_user] {
            return None;
        }
        let (def_id, _) = index.producer_of(cur_val)?;
        if def_id == anchor_id || claimed.contains(&def_id) {
            return None;
        }
        let def = graph.node(def_id);
        match &def.op {
            Op::Reshape | Op::Bitcast | Op::Convert if def.operands.len() == 1 => {
                let src = def.operands[0];
                let src_sh = graph.value_shape(src);
                if src_sh.dtype != dy_sh.dtype || src_sh.num_elements() != Some(expected_elems) {
                    return None;
                }
                chain.push(def_id);
                expected_user = def_id;
                cur_val = src;
            }
            Op::Binary(BinaryOp::Add) if def.operands.len() == 2 => {
                let lhs = def.operands[0];
                let rhs = def.operands[1];
                let l_sh = graph.value_shape(lhs);
                let r_sh = graph.value_shape(rhs);
                if l_sh.dtype != dy_sh.dtype
                    || r_sh.dtype != dy_sh.dtype
                    || l_sh.dims != r_sh.dims
                    || l_sh.num_elements() != Some(expected_elems)
                {
                    return None;
                }
                chain.push(def_id);
                break (def_id, lhs, rhs);
            }
            _ => return None,
        }
    };
    let _ = add_id;
    chain.reverse();
    Some((chain, lhs, rhs, dy_sh.dtype))
}

fn try_hook_row_norm_bwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    dx_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let dy_add = match_row_norm_bwd_dy_add(graph, index, claimed, anchor_id, orig_attrs, grid);
    let dy_add_set: HashSet<NodeId> = dy_add
        .as_ref()
        .map(|(nodes, ..)| nodes.iter().copied().collect())
        .unwrap_or_default();

    let hook_part = if orig_attrs
        .iter()
        .any(|(k, v)| k == "hook" || matches!((k.as_str(), v), ("omit_dx", AttrVal::Bool(true))))
    {
        None
    } else if let Some(region) =
        collect_row_hook_region(graph, index, claimed, anchor_id, dx_val, grid)
    {
        if region.nodes.iter().any(|nid| dy_add_set.contains(nid)) {
            None
        } else if let Some(compiled) = compile_hook_subgraph(
            graph,
            index,
            grid,
            &[dx_val],
            &region.compile_nodes,
            &region.outputs,
            false,
        ) {
            if validate_row_program(&compiled.program, 1, target).is_ok() {
                let hook_saved = row_hook_saved_seconds(
                    graph,
                    index,
                    target,
                    dx_val,
                    &compiled.sides,
                    &compiled.outputs,
                    &region.region_set,
                );
                if options.use_cost_gate && hook_saved <= 0.0 {
                    None
                } else {
                    Some((region, compiled, hook_saved))
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    if dy_add.is_none() && hook_part.is_none() {
        return None;
    }

    let anchor_node = graph.node(anchor_id);
    let mut operands = graph.bound_slots(&anchor_node.operands);
    let mut attrs: Vec<(String, AttrVal)> = orig_attrs.to_vec();
    let mut replaced_nodes = Vec::new();
    let mut estimated_saved_seconds = 0.0;

    if let Some((add_chain, lhs, rhs, dy_dtype)) = dy_add {
        // Count existing trailing hook sides so `dy2` inserts at the exact schema slot
        // (`opt_slot("dy2", "has_dy_add")` immediately before `epilogue_hook_sides` / `hook_sides`).
        let mut trailing_hook_sides = 0usize;
        for attr_name in ["epilogue_hook", "hook"] {
            if let Some(text) = orig_attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
                (n, AttrVal::Str(s)) if n == attr_name => Some(s.as_str()),
                _ => None,
            }) {
                trailing_hook_sides += HookProgram::parse(text).ok()?.sides().len();
            }
        }
        let insert_at = operands.len().checked_sub(trailing_hook_sides)?;
        let dy_dims = vec![grid.rows, grid.cols];
        operands[1] = SlotShape::bound(lhs, dy_dtype, dy_dims.clone());
        operands.insert(insert_at, SlotShape::bound(rhs, dy_dtype, dy_dims));
        attrs.retain(|(k, _)| k != "has_dy_add");
        attrs.push(("has_dy_add".to_owned(), AttrVal::Bool(true)));
        replaced_nodes.extend(add_chain);
        let dy_bytes = grid.rows.saturating_mul(grid.cols).saturating_mul(dy_dtype.byte_width() as u64);
        estimated_saved_seconds +=
            crate::kernel_launch_seconds(target) + (2.0 * dy_bytes as f64) / crate::dram_bytes_per_sec(target);
    }

    replaced_nodes.push(anchor_id);

    let results: Vec<SlotShape> = if let Some((region, compiled, hook_saved)) = hook_part {
        operands.extend(compiled.sides.iter().cloned());
        attrs.retain(|(k, _)| k != "omit_dx");
        attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
        replaced_nodes.extend(&region.nodes);
        estimated_saved_seconds += hook_saved;
        let dx_escapes = index.escapes(dx_val, &region.region_set);
        if !dx_escapes {
            attrs.push(("omit_dx".to_owned(), AttrVal::Bool(true)));
        }
        let dx_shape = graph.value_shape(dx_val);
        let mut r = Vec::with_capacity(
            usize::from(dx_escapes) + anchor_node.results.len().saturating_sub(1) + compiled.outputs.len(),
        );
        if dx_escapes {
            r.push(SlotShape::bound(dx_val, dx_shape.dtype, vec![grid.rows, grid.cols]));
        }
        r.extend(graph.bound_slots(&anchor_node.results[1..]));
        r.extend(compiled.outputs.iter().cloned());
        r
    } else {
        graph.bound_slots(&anchor_node.results)
    };
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.row_norm_bwd",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

/// Returns whether every external user of `val` (following single-user shape-only views) is an
/// `Op::Reduce` that XLA would otherwise fuse directly with the preceding elementwise chain without
/// materializing `val` to HBM.
fn feeds_only_reduces(
    graph: &Graph,
    index: &GraphIndex,
    mut val: ValueId,
    region_set: &HashSet<NodeId>,
) -> bool {
    let mut hops = 0u32;
    loop {
        if index.is_graph_output(val) {
            return false;
        }
        let ext_users: Vec<NodeId> = index
            .users_of(val)
            .iter()
            .copied()
            .filter(|uid| !region_set.contains(uid))
            .collect();
        if ext_users.is_empty() {
            return false;
        }
        if ext_users.iter().all(|&uid| matches!(graph.node(uid).op, Op::Reduce { .. })) {
            return true;
        }
        if ext_users.len() == 1 && hops < 4 {
            let u = graph.node(ext_users[0]);
            let src_sh = graph.value_shape(val);
            if matches!(u.op, Op::Reshape | Op::Bitcast | Op::Transpose { .. })
                && u.results.len() == 1
                && graph.value_shape(u.results[0]).dtype == src_sh.dtype
            {
                val = u.results[0];
                hops += 1;
                continue;
            }
        }
        return false;
    }
}

fn row_hook_saved_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    primary_val: ValueId,
    sides: &[SlotShape],
    outputs: &[SlotShape],
    region_set: &HashSet<NodeId>,
) -> f64 {
    let primary_bytes = graph.value_shape(primary_val).byte_size().unwrap_or(0);
    let primary_escapes = index.escapes(primary_val, region_set);
    let saved_bytes = if !primary_escapes {
        primary_bytes.saturating_mul(2)
    } else {
        primary_bytes
    };
    // Pulling elementwise arithmetic out of a downstream XLA `Reduce` forces materializing the
    // hook's output to HBM (write + reduce read = 2 * out_bytes) and saves no kernel launch.
    let mut reduce_mat_bytes: u64 = 0;
    let mut reduce_only_outs = 0usize;
    let mut total_out_bytes: u64 = 0;
    for slot in outputs {
        let Some(val) = slot.value else { continue };
        let ob = graph.value_shape(val).byte_size().unwrap_or(0);
        total_out_bytes = total_out_bytes.saturating_add(ob);
        if feeds_only_reduces(graph, index, val, region_set) {
            reduce_mat_bytes = reduce_mat_bytes.saturating_add(ob.saturating_mul(2));
            reduce_only_outs += 1;
        }
    }
    let mut seen_severed: HashSet<ValueId> = HashSet::new();
    let mut only_region_memo: std::collections::HashMap<ValueId, bool> =
        std::collections::HashMap::new();
    let (severed_bytes, severed_cnt) = severed_side_materialization_cost(
        graph,
        index,
        sides,
        region_set,
        &mut seen_severed,
        &mut only_region_memo,
    );
    let all_reduce_only = !outputs.is_empty() && reduce_only_outs == outputs.len();
    let bw = crate::dram_bytes_per_sec(target);
    let launch_s = if severed_cnt == 0 && !all_reduce_only {
        crate::kernel_launch_seconds(target)
    } else {
        0.0
    };
    // When `primary_val` still escapes and non-reduce hook outputs widen traffic beyond what
    // skipping the primary read saves, account for the extra hook write cost.
    let widen_extra = if primary_escapes && !all_reduce_only {
        total_out_bytes.saturating_sub(primary_bytes)
    } else {
        0
    };
    launch_s
        + (saved_bytes as f64 - severed_bytes as f64 - reduce_mat_bytes as f64 - widen_extra as f64)
            / bw
}
