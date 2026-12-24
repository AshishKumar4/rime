//! Post-op cotangent hook fusion for `rime.row_norm_bwd` composites.
//!
//! Replaces Python `src/dew/algebra/hooked.py`: absorbs fusible elementwise consumers of a
//! `rime.row_norm_bwd` composite's first output (`dx`, e.g. residual cotangent sum `dx + d_res`,
//! casts, broadcasts, multiple escaping outputs) directly into the composite's `hook=` attribute,
//! eliminating the extra memory round-trip of `dx`.

use std::collections::HashSet;

use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::hooked::validate_row_program;

use crate::RewriteOptions;
use crate::hook_build::{TileGrid, collect_forward_elementwise_region, compile_hook_subgraph};
use crate::ir::{AttrVal, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId};

const MAX_ROW_HOOK_NODES: usize = 24;

/// Absorbs fusible elementwise consumers of `rime.row_norm_bwd` primary outputs (`dx`) into `hook=`.
pub fn fuse_row_hooks(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    _options: &RewriteOptions,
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
        if name != "rime.row_norm_bwd" {
            continue;
        }
        // Skip if already hooked.
        if attrs.iter().any(|(k, _)| k == "hook") {
            continue;
        }
        let Some(&dx_val) = node.results.first() else {
            continue;
        };
        let Some(grid) = TileGrid::from_shape(graph.value_shape(dx_val)) else {
            continue;
        };
        let Some(rep) = try_hook_row_norm_bwd(graph, index, target, claimed, node.id, attrs, dx_val, &grid)
        else {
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
fn try_hook_row_norm_bwd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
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
        MAX_ROW_HOOK_NODES,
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

    let mut eliminated_bytes = 0u64;
    if !index.escapes(dx_val, &region.region_set) {
        eliminated_bytes += graph.value_shape(dx_val).byte_size().unwrap_or(0);
    }
    for &nid in &region.nodes {
        let r = graph.node(nid).results[0];
        if !index.escapes(r, &region.region_set) {
            eliminated_bytes += graph.value_shape(r).byte_size().unwrap_or(0);
        }
    }
    let bw = crate::dram_bytes_per_sec(target);
    let estimated_saved_seconds = (2.0 * eliminated_bytes as f64) / bw;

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
