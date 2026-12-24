//! Post-op cotangent hook fusion for `rime.row_norm_bwd` composites.
//!
//! Replaces Python `src/dew/algebra/hooked.py`: absorbs fusible elementwise consumers of a
//! `rime.row_norm_bwd` composite's first output (`dx`, e.g. residual cotangent sum `dx + d_res`,
//! casts, broadcasts, multiple escaping outputs) directly into the composite's `hook=` attribute,
//! eliminating the extra memory round-trip of `dx`.

use std::collections::{HashSet, VecDeque};

use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::hooked::validate_row_program;

use crate::RewriteOptions;
use crate::hook_build::{TileGrid, compile_hook_subgraph};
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
        let Op::Composite { name, attrs, .. } = &node.op else {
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
    let mut region_nodes: Vec<NodeId> = Vec::new();
    let mut region_set: HashSet<NodeId> = HashSet::new();
    region_set.insert(anchor_id);

    let mut frontier: VecDeque<NodeId> = VecDeque::new();
    for &u in index.users_of(dx_val) {
        frontier.push_back(u);
    }

    while let Some(cand_id) = frontier.pop_front() {
        if region_nodes.len() >= MAX_ROW_HOOK_NODES {
            break;
        }
        if claimed.contains(&cand_id) || region_set.contains(&cand_id) {
            continue;
        }
        let cand = graph.node(cand_id);
        if cand.results.len() != 1 || !cand.op.is_elementwise() {
            continue;
        }
        let res = cand.results[0];
        if !grid.matches_element_grid(graph.value_shape(res)) {
            continue;
        }

        // Cycle-freedom check: no external operand of `cand` may depend on `region_set`.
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

    let mut hook_outs: Vec<ValueId> = Vec::new();
    let last_res = graph.node(*region_nodes.last()?).results[0];
    if index.escapes(last_res, &region_set) {
        hook_outs.push(last_res);
    }
    for &nid in &region_nodes {
        let r = graph.node(nid).results[0];
        if r != last_res && index.escapes(r, &region_set) {
            hook_outs.push(r);
        }
    }
    if hook_outs.is_empty() {
        return None;
    }

    let compiled = compile_hook_subgraph(graph, index, grid, &[dx_val], &region_nodes, &hook_outs)?;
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
    let dx_slot = if index.escapes(dx_val, &region_set) {
        SlotShape::bound(dx_val, dx_shape.dtype, vec![grid.rows, grid.cols])
    } else {
        SlotShape::auxiliary(dx_shape.dtype, vec![grid.rows, grid.cols])
    };
    let mut results = vec![dx_slot];
    for &orig_r in anchor_node.results.iter().skip(1) {
        let sh = graph.value_shape(orig_r);
        results.push(SlotShape::bound(orig_r, sh.dtype, sh.dims.clone()));
    }
    // Avoid duplicating `dx_val` in `hook_outs` if it is already kept at slot 0; only emit
    // `compiled.outputs` that are not bare `dx_val` (already covered by slot 0).
    results.extend(compiled.outputs.iter().cloned());

    let mut attrs = orig_attrs.to_vec();
    attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region_nodes);

    let mut eliminated_bytes = 0u64;
    if !index.escapes(dx_val, &region_set) {
        eliminated_bytes += graph.value_shape(dx_val).byte_size().unwrap_or(0);
    }
    for &nid in &region_nodes {
        let r = graph.node(nid).results[0];
        if !index.escapes(r, &region_set) {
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
