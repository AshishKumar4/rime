//! Post-op hook and write-statistics fusion for Stage 4 `rows` composites:
//! - `rime.row_norm_bwd` (`dx`) cotangent hooks (`hook=`),
//! - `rime.mhc_collapsed_norm` (`backward=true`, `dstreams`) parted cotangent hooks (`hook=`, `hook_outs=`),
//! - `rime.gated_read` (`backward=true`, `d_streams`) parted cotangent hooks (`hook=`, `hook_outs=`),
//! - `rime.row_norm_fwd` (`y`) and `rime.mhc_collapsed_norm` (`backward=false`, `y`) post-norm
//!   epilogue hooks (`hook=` / `epilogue_hook=`, preserving source rounding sites),
//! - `rime.mhc_stream_mix` (`backward=false`, `out`) + next-site sum-of-squares (`emit_squares=true`).

use std::collections::HashSet;

use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::hooked::validate_row_program;

use crate::RewriteOptions;
use crate::hook_build::{
    TileGrid, collect_forward_elementwise_region, collect_forward_elementwise_region_matching,
    compile_hook_subgraph, compile_parted_hook_subgraph, severed_side_materialization_cost,
};
use crate::ir::{
    AttrVal, BinaryOp, Dtype, Graph, GraphIndex, NodeId, Op, ReduceKind, Replacement, SlotShape,
    ValueId,
};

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
        let Some((pid, _)) = index.producer_of(cur) else {
            return None;
        };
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
    for node in &graph.nodes {
        if claimed.contains(&node.id) {
            continue;
        }
        let Op::Composite { name, version: 1, attrs } = &node.op else {
            continue;
        };
        let Some(&primary_val) = node.results.first() else {
            continue;
        };
        let rep = match name.as_str() {
            "rime.row_norm_bwd" => {
                if attrs.iter().any(|(k, _)| k == "hook") {
                    None
                } else {
                    TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                        try_hook_row_norm_bwd(
                            graph,
                            index,
                            target,
                            options,
                            claimed,
                            node.id,
                            attrs,
                            primary_val,
                            &grid,
                        )
                    })
                }
            }
            "rime.row_norm_fwd" => try_fuse_row_norm_fwd(
                graph,
                index,
                target,
                options,
                claimed,
                node.id,
                attrs,
            ),
            "rime.mhc_collapsed_norm" => {
                let is_bwd = attrs
                    .iter()
                    .find_map(|(k, v)| match (k.as_str(), v) {
                        ("backward", AttrVal::Bool(b)) => Some(*b),
                        _ => None,
                    })
                    .unwrap_or(false);
                if is_bwd {
                    if attrs.iter().any(|(k, _)| k == "hook" || k == "hook_outs") {
                        None
                    } else {
                        TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                            try_hook_mhc_collapsed_bwd(
                                graph,
                                index,
                                target,
                                options,
                                claimed,
                                node.id,
                                attrs,
                                primary_val,
                                &grid,
                            )
                        })
                    }
                } else if attrs.iter().any(|(k, _)| k == "epilogue_hook") {
                    None
                } else {
                    TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                        try_hook_mhc_collapsed_fwd(
                            graph,
                            index,
                            target,
                            options,
                            claimed,
                            node.id,
                            attrs,
                            primary_val,
                            &grid,
                        )
                    })
                }
            }
            "rime.gated_read" => {
                if attrs.iter().any(|(k, _)| k == "hook" || k == "hook_outs") {
                    None
                } else {
                    try_hook_gated_read_bwd(
                        graph,
                        index,
                        target,
                        options,
                        claimed,
                        node.id,
                        attrs,
                    )
                }
            }
            "rime.mhc_stream_mix" => {
                TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                    try_fuse_mhc_stream_mix_squares(
                        graph,
                        index,
                        target,
                        options,
                        claimed,
                        node.id,
                        attrs,
                        primary_val,
                        &grid,
                    )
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
    out
}

#[allow(clippy::too_many_arguments)]
fn try_hook_gated_read_bwd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let is_backward = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("backward", AttrVal::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    if !is_backward {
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

    let region = collect_forward_elementwise_region_matching(
        graph,
        index,
        claimed,
        anchor_id,
        d_streams_val,
        |sh| parted_grid.matches_parted_grid(sh, ways),
        |op| op.is_elementwise() || matches!(op, Op::Reshape),
        true,
    )?;
    if !region
        .nodes
        .iter()
        .any(|&nid| graph.node(nid).op.is_elementwise())
    {
        return None;
    }

    // `rows/gated_read.rs` already rounds each stream cotangent lane to `io_dtype` before the hook.
    let compiled = compile_parted_hook_subgraph(
        graph,
        index,
        &parted_grid,
        ways,
        d_streams_val,
        &region.nodes,
        &region.outputs,
    )?;
    let ways_u8 = u8::try_from(ways).ok()?;
    if validate_row_program(&compiled.program, ways_u8, target).is_err() {
        return None;
    }

    let mut operands: Vec<SlotShape> = anchor_node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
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
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.gated_read".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

/// Compiles a single-output post-norm forward epilogue hook on `y_val`, preserving `y_val`'s
/// source rounding site and enforcing the row-hook validation and cost gates.
#[allow(clippy::too_many_arguments)]
fn compile_forward_norm_epilogue(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    y_val: ValueId,
    grid: &TileGrid,
) -> Option<(crate::hook_build::ForwardElementwiseRegion, crate::hook_build::CompiledHook, f64)> {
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
        &region.nodes,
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
        &region.region_set,
    );
    if options.use_cost_gate && saved_s <= 0.0 {
        return None;
    }
    Some((region, compiled, saved_s))
}

/// Absorbs an upstream pre-norm residual `Add` (`residual="none" -> "add"`) and/or a downstream
/// post-norm elementwise epilogue hook (`hook=`) into `rime.row_norm_fwd`.
#[allow(clippy::too_many_arguments)]
fn try_fuse_row_norm_fwd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let anchor_node = graph.node(anchor_id);
    let x_val = *anchor_node.operands.first()?;
    let x_grid = TileGrid::from_shape(graph.value_shape(x_val))?;
    let ep = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("epilogue", AttrVal::Str(s)) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("plain");
    let residual = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("residual", AttrVal::Str(s)) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("none");
    let has_total = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("has_total", AttrVal::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    let has_weight = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("has_weight", AttrVal::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(true);
    let has_bias = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("has_bias", AttrVal::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    let has_hook = orig_attrs.iter().any(|(k, _)| k == "hook");

    // 1. Check optional downstream post-norm epilogue hook on `y` (`epilogue="plain"`, no hook yet).
    let y_val = *anchor_node.results.first()?;
    let downstream = if ep == "plain" && !has_hook {
        TileGrid::from_shape(graph.value_shape(y_val)).and_then(|y_grid| {
            compile_forward_norm_epilogue(
                graph, index, target, options, claimed, anchor_id, y_val, &y_grid,
            )
        })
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

    let mut operands: Vec<SlotShape> = anchor_node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut results: Vec<SlotShape> = anchor_node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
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

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.row_norm_fwd".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_hook_mhc_collapsed_fwd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    y_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let (region, compiled, estimated_saved_seconds) = compile_forward_norm_epilogue(
        graph, index, target, options, claimed, anchor_id, y_val, grid,
    )?;
    let anchor_node = graph.node(anchor_id);
    let mut operands: Vec<SlotShape> = anchor_node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    operands.extend(compiled.sides.iter().cloned());

    let mut results = vec![compiled.outputs[0].clone()];
    for &orig_r in anchor_node.results.iter().skip(1) {
        let sh = graph.value_shape(orig_r);
        results.push(SlotShape::bound(orig_r, sh.dtype, sh.dims.clone()));
    }

    let mut attrs = orig_attrs.to_vec();
    attrs.push(("epilogue_hook".to_owned(), AttrVal::Str(compiled.program.canonical())));

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.mhc_collapsed_norm".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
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
        .any(|&nid| graph.node(nid).op.is_elementwise())
        .then_some(region)
}

/// Fuses `rime.mhc_stream_mix(backward=false)` with a downstream per-row FP32 sum of squares
/// (`reduce_sum(mul(wide, wide), axis=trailing)` through optional reshapes and F32 cast, e.g.,
/// the next hyper-connection site's `stream_mixes` RMS statistics). Keeps shared `reshape`/`convert`
/// nodes alive when read by another consumer such as `dot(flat, fn.T)`.
#[allow(clippy::too_many_arguments)]
fn try_fuse_mhc_stream_mix_squares(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    out_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let is_backward = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("backward", AttrVal::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    let already_squares = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("emit_squares", AttrVal::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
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

    let operands: Vec<SlotShape> = anchor_node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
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

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.mhc_stream_mix".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_hook_mhc_collapsed_bwd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    dstreams_val: ValueId,
    parted_grid: &TileGrid,
) -> Option<Replacement> {
    let is_backward = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("backward", AttrVal::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    if !is_backward {
        return None;
    }
    let streams = orig_attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("streams", AttrVal::I64(s)) if *s >= 1 => u32::try_from(*s).ok(),
        _ => None,
    })?;
    if !parted_grid.cols.is_multiple_of(u64::from(streams)) {
        return None;
    }

    let region = collect_forward_elementwise_region_matching(
        graph,
        index,
        claimed,
        anchor_id,
        dstreams_val,
        |sh| parted_grid.matches_parted_grid(sh, streams),
        |op| op.is_elementwise() || matches!(op, Op::Reshape),
        true,
    )?;

    // Do not rewrite if the only captured nodes are pure reshapes (no arithmetic absorbed).
    if !region
        .nodes
        .iter()
        .any(|&nid| graph.node(nid).op.is_elementwise())
    {
        return None;
    }

    // `rows/pointwise.rs:1208` already rounds each stream lane to `io_dtype` before the hook.
    let compiled = compile_parted_hook_subgraph(
        graph,
        index,
        parted_grid,
        streams,
        dstreams_val,
        &region.nodes,
        &region.outputs,
    )?;
    let streams_u8 = u8::try_from(streams).ok()?;
    if validate_row_program(&compiled.program, streams_u8, target).is_err() {
        return None;
    }

    let anchor_node = graph.node(anchor_id);
    let mut operands: Vec<SlotShape> = anchor_node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    operands.extend(compiled.sides.iter().cloned());

    // Hooked `rime.mhc_collapsed_norm` backward ABI (`rows/pointwise.rs:730-757`):
    // omits unhooked `p_dstreams` (slot 0) and emits `[dpre, (dw_partials), hook_outs...]`.
    let mut results: Vec<SlotShape> = anchor_node
        .results
        .iter()
        .skip(1)
        .map(|&orig_r| {
            let sh = graph.value_shape(orig_r);
            SlotShape::bound(orig_r, sh.dtype, sh.dims.clone())
        })
        .collect();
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
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.mhc_collapsed_norm".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_hook_row_norm_bwd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    dx_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let region = collect_row_hook_region(graph, index, claimed, anchor_id, dx_val, grid)?;

    // `rows/norm.rs:1335` already rounds `dx` to `io_dtype` before feeding hook lane 0.
    let compiled = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[dx_val],
        &region.nodes,
        &region.outputs,
        false,
    )?;
    // Validate against Rime's real row-hook contract (lane kind, FP8 target support, side rank).
    if validate_row_program(&compiled.program, 1, target).is_err() {
        return None;
    }

    let anchor_node = graph.node(anchor_id);
    let mut operands: Vec<SlotShape> = anchor_node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    operands.extend(compiled.sides.iter().cloned());

    // Exact `rime.row_norm_bwd` hooked ABI (`rows/norm.rs:1573-1628`):
    // `[dx (slot 0, auxiliary if absorbed privately), original non-dx results..., hook_outs...]`.
    let dx_shape = graph.value_shape(dx_val);
    let dx_slot = if index.escapes(dx_val, &region.region_set) {
        SlotShape::bound(dx_val, dx_shape.dtype, vec![grid.rows, grid.cols])
    } else {
        SlotShape::auxiliary(dx_shape.dtype, vec![grid.rows, grid.cols])
    };
    let mut results = vec![dx_slot];
    for &orig_r in anchor_node.results.iter().skip(1) {
        let sh = graph.value_shape(orig_r);
        results.push(SlotShape::bound(orig_r, sh.dtype, sh.dims.clone()));
    }
    results.extend(compiled.outputs.iter().cloned());

    let mut attrs = orig_attrs.to_vec();
    attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);

    let estimated_saved_seconds = row_hook_saved_seconds(
        graph,
        index,
        target,
        dx_val,
        &compiled.sides,
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.row_norm_bwd".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

fn row_hook_saved_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    primary_val: ValueId,
    sides: &[SlotShape],
    region_set: &HashSet<NodeId>,
) -> f64 {
    let primary_bytes = graph.value_shape(primary_val).byte_size().unwrap_or(0);
    let saved_bytes = if !index.escapes(primary_val, region_set) {
        primary_bytes.saturating_mul(2)
    } else {
        primary_bytes
    };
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
    let bw = crate::dram_bytes_per_sec(target);
    let launch_s = if severed_cnt == 0 { crate::kernel_launch_seconds(target) } else { 0.0 };
    launch_s + (saved_bytes as f64 - severed_bytes as f64) / bw
}
