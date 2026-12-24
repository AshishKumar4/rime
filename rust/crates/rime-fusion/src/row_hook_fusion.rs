//! Post-op cotangent hook fusion for `rime.row_norm_bwd` and `rime.mhc_collapsed_norm`
//! (`backward=true`) composites.
//!
//! Replaces Python `src/dew/algebra/hooked.py`: absorbs fusible elementwise consumers of a
//! `rime.row_norm_bwd` (`dx`) or `rime.mhc_collapsed_norm` (`dstreams`) primary output (e.g.
//! residual cotangent sum `dx + d_res` / `dstreams + d_res`, casts, broadcasts, multiple escaping
//! outputs) directly into the composite's `hook=` attribute, eliminating the extra memory
//! round-trip.

use std::collections::HashSet;

use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::hooked::validate_row_program;

use crate::RewriteOptions;
use crate::hook_build::{
    TileGrid, collect_forward_elementwise_region, collect_forward_elementwise_region_matching,
    compile_hook_subgraph, compile_parted_hook_subgraph, severed_side_materialization_cost,
};
use crate::ir::{AttrVal, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId};

/// Absorbs fusible elementwise consumers of `rime.row_norm_bwd` (`dx`) and
/// `rime.mhc_collapsed_norm` (`backward=true`, `dstreams`) primary outputs into `hook=`.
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
        // Skip if already hooked.
        if attrs.iter().any(|(k, _)| k == "hook" || k == "hook_outs") {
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
            "rime.mhc_collapsed_norm" => try_hook_mhc_collapsed_bwd(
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
    let region = collect_forward_elementwise_region(
        graph,
        index,
        claimed,
        anchor_id,
        dx_val,
        grid,
        |op| op.is_elementwise(),
        false,
    )?;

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
