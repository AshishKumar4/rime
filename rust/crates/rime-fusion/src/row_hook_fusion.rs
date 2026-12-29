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
        let Some(grid) = TileGrid::from_shape(graph.value_shape(primary_val)) else {
            continue;
        };
        let rep = match name.as_str() {
            "rime.row_norm_bwd" => {
                if attrs.iter().any(|(k, v)| {
                    k == "hook" || matches!((k.as_str(), v), ("omit_dx", AttrVal::Bool(true)))
                }) {
                    None
                } else {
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
                }
            }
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
        &region.compile_nodes,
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
        &region.compile_nodes,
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
        &region.compile_nodes,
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

    // `rows/norm.rs` already rounds `dx` to `io_dtype` before feeding hook lane 0.
    let compiled = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[dx_val],
        &region.compile_nodes,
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

    // Exact `rime.row_norm_bwd` hooked ABI (`rows/norm.rs`):
    // - when `dx` escapes: `[dx, original non-dx results..., hook_outs...]`,
    // - when `dx` is private to the hook: `omit_dx = true`, `[original non-dx results..., hook_outs...]`
    //   so no dead `p_dx` buffer is allocated or written.
    let dx_escapes = index.escapes(dx_val, &region.region_set);
    let dx_shape = graph.value_shape(dx_val);
    let mut results = Vec::with_capacity(
        usize::from(dx_escapes) + anchor_node.results.len().saturating_sub(1) + compiled.outputs.len(),
    );
    if dx_escapes {
        results.push(SlotShape::bound(dx_val, dx_shape.dtype, vec![grid.rows, grid.cols]));
    }
    for &orig_r in anchor_node.results.iter().skip(1) {
        let sh = graph.value_shape(orig_r);
        results.push(SlotShape::bound(orig_r, sh.dtype, sh.dims.clone()));
    }
    results.extend(compiled.outputs.iter().cloned());

    let mut attrs: Vec<(String, AttrVal)> = orig_attrs
        .iter()
        .filter(|(k, _)| k != "omit_dx")
        .cloned()
        .collect();
    attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
    if !dx_escapes {
        attrs.push(("omit_dx".to_owned(), AttrVal::Bool(true)));
    }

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
