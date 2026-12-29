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
    compile_hook_subgraph, compile_parted_hook_subgraph, severed_side_materialization_cost,
};
use crate::ir::{
    AttrVal, BinaryOp, Dtype, Graph, GraphIndex, NodeId, Op, ReduceKind, Replacement, SlotShape,
    ValueId,
};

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
            let Some(grid) = TileGrid::from_shape(graph.value_shape(primary_val)) else {
                continue;
            };
            let rep = match name.as_str() {
                "rime.row_norm_bwd" => try_hook_row_norm_bwd(
                    graph,
                    index,
                    target,
                    options,
                    claimed,
                    node.id,
                    attrs,
                    primary_val,
                    &grid,
                ),
                "rime.row_norm_fwd" => {
                    if attrs.iter().any(|(k, _)| k == "hook") {
                        None
                    } else {
                        try_hook_row_norm_fwd(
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
                    }
                }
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
                        }
                    } else if attrs.iter().any(|(k, _)| k == "epilogue_hook") {
                        None
                    } else {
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
                "rime.mhc_stream_mix" => try_fuse_mhc_stream_mix_squares(
                    graph,
                    index,
                    target,
                    options,
                    claimed,
                    node.id,
                    attrs,
                    primary_val,
                    &grid,
                ),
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
        &compiled.outputs,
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

#[allow(clippy::too_many_arguments)]
fn try_hook_row_norm_fwd(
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
    let ep = orig_attrs
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("epilogue", AttrVal::Str(s)) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("plain");
    if ep != "plain" {
        return None;
    }
    try_hook_forward_norm_epilogue(
        graph,
        index,
        target,
        options,
        claimed,
        anchor_id,
        orig_attrs,
        y_val,
        grid,
        "rime.row_norm_fwd",
        "hook",
    )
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
    try_hook_forward_norm_epilogue(
        graph,
        index,
        target,
        options,
        claimed,
        anchor_id,
        orig_attrs,
        y_val,
        grid,
        "rime.mhc_collapsed_norm",
        "epilogue_hook",
    )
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

#[allow(clippy::too_many_arguments)]
fn try_hook_forward_norm_epilogue(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    y_val: ValueId,
    grid: &TileGrid,
    composite_name: &str,
    hook_attr_name: &str,
) -> Option<Replacement> {
    let region = collect_row_hook_region(graph, index, claimed, anchor_id, y_val, grid)?;
    // Single-output forward epilogue replaces `results[0]`, so `y_val` must be private to the
    // consumer chain and produce exactly one escaping elementwise output.
    if index.escapes(y_val, &region.region_set) || region.outputs.len() != 1 {
        return None;
    }

    // Preserve the source rounding site of `y_val` (`round_seed_lanes = true`) before feeding
    // downstream epilogue arithmetic.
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
    attrs.push((hook_attr_name.to_owned(), AttrVal::Str(compiled.program.canonical())));

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);

    let estimated_saved_seconds = row_hook_saved_seconds(
        graph,
        index,
        target,
        y_val,
        &compiled.sides,
        &compiled.outputs,
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: composite_name.to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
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
        &compiled.outputs,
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
    let dy_add = match_row_norm_bwd_dy_add(graph, index, claimed, anchor_id, orig_attrs, grid);
    let dy_add_set: HashSet<NodeId> = dy_add
        .as_ref()
        .map(|(nodes, ..)| nodes.iter().copied().collect())
        .unwrap_or_default();

    let hook_part = if orig_attrs.iter().any(|(k, _)| k == "hook") {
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
            &region.nodes,
            &region.outputs,
            false,
        ) {
            if validate_row_program(&compiled.program, 1, target).is_ok() {
                Some((region, compiled))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let hook_part = hook_part.and_then(|(region, compiled)| {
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
    });

    if dy_add.is_none() && hook_part.is_none() {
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
        attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
        replaced_nodes.extend(&region.nodes);
        estimated_saved_seconds += hook_saved;
        // Exact `rime.row_norm_bwd` hooked ABI (`rows/norm.rs:1573-1628`):
        // `[dx (slot 0, auxiliary if absorbed privately), original non-dx results..., hook_outs...]`.
        let dx_shape = graph.value_shape(dx_val);
        let dx_slot = if index.escapes(dx_val, &region.region_set) {
            SlotShape::bound(dx_val, dx_shape.dtype, vec![grid.rows, grid.cols])
        } else {
            SlotShape::auxiliary(dx_shape.dtype, vec![grid.rows, grid.cols])
        };
        let mut r = vec![dx_slot];
        for &orig_r in anchor_node.results.iter().skip(1) {
            let sh = graph.value_shape(orig_r);
            r.push(SlotShape::bound(orig_r, sh.dtype, sh.dims.clone()));
        }
        r.extend(compiled.outputs.iter().cloned());
        r
    } else {
        anchor_node
            .results
            .iter()
            .map(|&orig_r| {
                let sh = graph.value_shape(orig_r);
                SlotShape::bound(orig_r, sh.dtype, sh.dims.clone())
            })
            .collect()
    };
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
