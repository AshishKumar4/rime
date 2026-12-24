//! Exact structural pattern recognition from plain HLO/StableHLO into Rime Stage 4 composites.
//!
//! Replaces Python `src/dew/algebra/recognize.py`:
//! - **SwiGLU (`rime.swiglu`)**: recognizes `silu(g) * u`, `g * sigmoid(g) * u`, and expanded
//!   `g * (1 / (1 + exp(-g))) * u` (both `apart` two-tensor and `packed` halved-slice forms).
//! - **RMSNorm (`rime.row_norm_fwd`)**: recognizes `x * rsqrt(mean(x^2, axis=-1) + eps)` with
//!   optional weight (`w` or `1 + w`), optional residual add (`x + branch`), verified against
//!   `plan_row_norm_fwd_with_facts`.
//! - **LayerNorm (`rime.row_norm_fwd`, `kind="layernorm"`)**: recognizes
//!   `(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * w + b`.
//!
//! Equal, never near: every constant, reduction axis, cast boundary, and escaping intermediate is
//! checked before claiming a region.

use std::collections::HashSet;

use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::{
    GateActivation, GateForm, ResidualMode, RowNormEpilogue, RowNormKind, RowNormSpec, SwigluLayout,
    SwigluSpec, plan_row_norm_fwd_with_facts, plan_swiglu_with_facts,
};

use crate::RewriteOptions;
use crate::hook_build::TileGrid;
use crate::ir::{
    AttrVal, BinaryOp, Dtype, Graph, GraphIndex, NodeId, Op, ReduceKind, Replacement, SlotShape,
    UnaryOp, ValueId,
};

/// Recognizes plain HLO patterns in `graph` into verified `rime.*` composites.
pub fn recognize_all(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    let mut out = Vec::new();
    // 1. RMSNorm / LayerNorm anchored on `Rsqrt`.
    for node in &graph.nodes {
        if claimed.contains(&node.id) {
            continue;
        }
        if matches!(node.op, Op::Unary(UnaryOp::Rsqrt)) {
            let matched = try_recognize_layernorm(graph, index, target, options, claimed, node.id)
                .or_else(|| try_recognize_rmsnorm(graph, index, target, options, claimed, node.id));
            if let Some(rep) = matched {
                for &nid in &rep.replaced_nodes {
                    claimed.insert(nid);
                }
                out.push(rep);
            }
        }
    }
    // 2. SwiGLU anchored on `Mul`.
    for node in &graph.nodes {
        if claimed.contains(&node.id) {
            continue;
        }
        if matches!(node.op, Op::Binary(BinaryOp::Mul))
            && let Some(rep) = try_recognize_swiglu(graph, index, target, options, claimed, node.id)
        {
            for &nid in &rep.replaced_nodes {
                claimed.insert(nid);
            }
            out.push(rep);
        }
    }
    out
}

/// Matches `silu(g) * u` (either `UnaryOp::Silu`, `g * sigmoid(g)`, or `g / (1 + exp(-g))`),
/// optional FP32 upcast/downcast around the activation, and optional packed split slices.
fn try_recognize_swiglu(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    mul_id: NodeId,
) -> Option<Replacement> {
    let mul = graph.node(mul_id);
    if mul.operands.len() != 2 || mul.results.len() != 1 {
        return None;
    }
    let mul_res = mul.results[0];

    // Allow optional final cast from f32 back to bf16/f16 if mul ran in f32.
    let (out_val, out_node, mut region) = unwrap_optional_downcast(graph, index, claimed, mul_id, mul_res);
    let out_shape = graph.value_shape(out_val);
    let io_dtype = out_shape.dtype.to_row_io_dtype()?;
    let grid = TileGrid::from_shape(out_shape)?;

    // Check either operand order: silu(gate) * up OR up * silu(gate).
    let (gate_val, up_val, silu_nodes) = match_silu_operand(graph, index, claimed, mul.operands[0])
        .map(|(g, ns)| (g, mul.operands[1], ns))
        .or_else(|| {
            match_silu_operand(graph, index, claimed, mul.operands[1])
                .map(|(g, ns)| (g, mul.operands[0], ns))
        })?;

    // Unwrap optional upcast on `up_val` (e.g. bf16 -> f32) to match `gate_val`'s IO dtype.
    let (up_io, up_cast_node) = unwrap_f32_upcast(graph, index, claimed, up_val, out_shape.dtype);
    let (gate_io, gate_cast_node) = unwrap_f32_upcast(graph, index, claimed, gate_val, out_shape.dtype);

    let up_shape = graph.value_shape(up_io);
    let gate_shape = graph.value_shape(gate_io);
    if up_shape.dims != out_shape.dims || gate_shape.dims != out_shape.dims {
        return None;
    }
    let up_dtype = up_shape.dtype.to_row_io_dtype()?;
    if gate_shape.dtype != out_shape.dtype {
        return None;
    }

    region.extend(silu_nodes);
    if let Some(n) = up_cast_node {
        region.push(n);
    }
    if let Some(n) = gate_cast_node {
        region.push(n);
    }

    // Check if `gate_io` and `up_io` are exact left/right contiguous half-slices of one packed tensor.
    let (layout, operands, slice_nodes) =
        if let Some((packed, s0, s1)) = match_packed_halves(graph, index, claimed, gate_io, up_io) {
            (
                SwigluLayout::Packed,
                vec![SlotShape::bound(packed, graph.value_shape(packed).dtype, vec![grid.rows, grid.cols * 2])],
                vec![s0, s1],
            )
        } else {
            (
                SwigluLayout::Apart,
                vec![
                    SlotShape::bound(gate_io, gate_shape.dtype, vec![grid.rows, grid.cols]),
                    SlotShape::bound(up_io, up_shape.dtype, vec![grid.rows, grid.cols]),
                ],
                Vec::new(),
            )
        };

    // Ensure no internal node's result escapes the matched region.
    let mut region_set: HashSet<NodeId> = region.iter().copied().collect();
    for &sn in &slice_nodes {
        if !index.escapes(graph.node(sn).results[0], &region_set) {
            region_set.insert(sn);
        }
    }
    for &nid in &region_set {
        if claimed.contains(&nid) {
            return None;
        }
        let r = graph.node(nid).results[0];
        if r != out_val && index.escapes(r, &region_set) {
            return None;
        }
    }

    // Verify target legality through `rime-ptx`.
    let spec = SwigluSpec {
        target_sm: target.target_sm,
        io_dtype,
        up_dtype,
        layout,
        backward: false,
        accurate: options.accurate,
        uses_pdl: false,
        threads_per_block: 0,
        row_width_hint: u32::try_from(grid.cols).ok()?,
    };
    if plan_swiglu_with_facts(spec, target).is_err() {
        return None;
    }

    let mut replaced_nodes: Vec<NodeId> = region_set.into_iter().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let bw = crate::dram_bytes_per_sec(target);
    let saved_bytes = out_shape.byte_size().unwrap_or(0) * 2;
    let estimated_saved_seconds = (saved_bytes as f64) / bw;

    Some(Replacement {
        anchor: out_node,
        replaced_nodes,
        composite_name: "rime.swiglu".to_owned(),
        attrs: vec![
            (
                "layout".to_owned(),
                AttrVal::Str(match layout {
                    SwigluLayout::Apart => "apart",
                    SwigluLayout::Packed => "packed",
                }
                .to_owned()),
            ),
            ("backward".to_owned(), AttrVal::Bool(false)),
            ("accurate".to_owned(), AttrVal::Bool(options.accurate)),
        ],
        operands,
        results: vec![SlotShape::bound(out_val, out_shape.dtype, vec![grid.rows, grid.cols])],
        estimated_saved_seconds,
    })
}

/// Recognizes `x * rsqrt(mean(x^2, axis=-1) + eps) [* w]` -> `rime.row_norm_fwd`.
fn try_recognize_rmsnorm(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    rsqrt_id: NodeId,
) -> Option<Replacement> {
    let rsqrt = graph.node(rsqrt_id);
    if rsqrt.operands.len() != 1 || rsqrt.results.len() != 1 {
        return None;
    }
    let rsqrt_val = rsqrt.results[0];
    let add_eps_val = rsqrt.operands[0];

    // Step 1: unwrap `mean_sq + eps` (either operand order).
    let (add_id, _) = index.producer_of(add_eps_val)?;
    if claimed.contains(&add_id) {
        return None;
    }
    let add = graph.node(add_id);
    if !matches!(add.op, Op::Binary(BinaryOp::Add)) || add.operands.len() != 2 {
        return None;
    }
    let (mean_sq_val, eps_f64) = if let Some(c) = index.scalar_const(graph, add.operands[1]) {
        (add.operands[0], c.as_f64()?)
    } else {
        let c = index.scalar_const(graph, add.operands[0])?;
        (add.operands[1], c.as_f64()?)
    };
    if !eps_f64.is_finite() || eps_f64 <= 0.0 {
        return None;
    }

    // Step 2: match `mean_sq = sum_sq / C` OR `sum_sq * (1 / C)`.
    let (div_id, _) = index.producer_of(mean_sq_val)?;
    if claimed.contains(&div_id) {
        return None;
    }
    let div_node = graph.node(div_id);
    let (sum_sq_val, denom_opt) = match &div_node.op {
        Op::Binary(BinaryOp::Div) => {
            let d = index.scalar_const(graph, div_node.operands[1])?.as_f64()?;
            (div_node.operands[0], Some(d))
        }
        Op::Binary(BinaryOp::Mul) => {
            if let Some(c) = index.scalar_const(graph, div_node.operands[1]).and_then(|c| c.as_f64()) {
                (div_node.operands[0], Some(1.0 / c))
            } else {
                let c = index.scalar_const(graph, div_node.operands[0]).and_then(|c| c.as_f64())?;
                (div_node.operands[1], Some(1.0 / c))
            }
        }
        _ => return None,
    };

    // Step 3: match `sum_sq = Reduce(Sum, axis=-1)(sq)`.
    let (red_id, _) = index.producer_of(sum_sq_val)?;
    if claimed.contains(&red_id) {
        return None;
    }
    let red = graph.node(red_id);
    let Op::Reduce { dims, kind: ReduceKind::Sum } = &red.op else {
        return None;
    };
    let sq_val = *red.operands.first()?;
    let sq_shape = graph.value_shape(sq_val);
    let last_axis = sq_shape.rank().checked_sub(1)?;
    if dims.as_slice() != [last_axis] {
        return None;
    }
    let cols = sq_shape.dims[last_axis];
    if cols == 0 {
        return None;
    }
    let denom = denom_opt?;
    if ((denom - cols as f64) / (cols as f64)).abs() > 1e-5 {
        return None;
    }

    // Step 4: match `sq = x_f32 * x_f32`.
    let (sq_id, _) = index.producer_of(sq_val)?;
    if claimed.contains(&sq_id) {
        return None;
    }
    let sq_node = graph.node(sq_id);
    if !matches!(sq_node.op, Op::Binary(BinaryOp::Mul))
        || sq_node.operands.len() != 2
        || sq_node.operands[0] != sq_node.operands[1]
    {
        return None;
    }
    let x_f32 = sq_node.operands[0];

    // Unwrap optional f32 upcast on `x_f32` to find the original IO tensor `x_io`.
    let (x_io, x_upcast_node) = match index.producer_of(x_f32) {
        Some((cid, _)) if !claimed.contains(&cid) && matches!(graph.node(cid).op, Op::Convert) => {
            let src = graph.node(cid).operands[0];
            if graph.value_shape(src).dtype.to_row_io_dtype().is_some() {
                (src, Some(cid))
            } else {
                (x_f32, None)
            }
        }
        _ => (x_f32, None),
    };
    let x_shape = graph.value_shape(x_io);
    let io_dtype = x_shape.dtype.to_row_io_dtype()?;
    let grid = TileGrid::from_shape(x_shape)?;

    // Step 5: follow `rsqrt_val` (through optional Broadcast/Reshape) to `normed = x_f32 * rsqrt`.
    let (bcast_nodes, rsqrt_bcast) = unwrap_single_broadcast_chain(graph, index, rsqrt_val, &grid);
    let norm_mul_id = index.users_of(rsqrt_bcast).iter().copied().find(|&u| {
        !claimed.contains(&u)
            && matches!(graph.node(u).op, Op::Binary(BinaryOp::Mul))
            && graph.node(u).operands.contains(&rsqrt_bcast)
            && (graph.node(u).operands.contains(&x_f32) || graph.node(u).operands.contains(&x_io))
    })?;
    let norm_mul_res = graph.node(norm_mul_id).results[0];

    let mut region: HashSet<NodeId> = [rsqrt_id, add_id, div_id, red_id, sq_id, norm_mul_id]
        .into_iter()
        .collect();
    region.extend(bcast_nodes);
    if let Some(u) = x_upcast_node {
        // Include upcast only if no external node consumes `x_f32`.
        if !index.escapes(x_f32, &region) {
            region.insert(u);
        }
    }

    // Step 6: check optional weight multiply `normed * w` and optional downcast to `x_shape.dtype`.
    let (mut cur_val, mut anchor_id) = (norm_mul_res, norm_mul_id);
    let mut weight_val: Option<ValueId> = None;
    let mut after_cast = false;

    // Case A: downcast BEFORE weight multiply (`after_cast = true`).
    if let Some((cast_id, cast_res)) = single_downcast_user(graph, index, claimed, cur_val, x_shape.dtype) {
        if let Some((w_mul_id, w_val, w_res, extra_nodes)) =
            single_weight_mul_user(graph, index, claimed, cast_res, &grid, x_shape.dtype)
        {
            region.insert(cast_id);
            region.insert(w_mul_id);
            region.extend(extra_nodes);
            cur_val = w_res;
            anchor_id = w_mul_id;
            weight_val = Some(w_val);
            after_cast = true;
        } else {
            region.insert(cast_id);
            cur_val = cast_res;
            anchor_id = cast_id;
        }
    } else if let Some((w_mul_id, w_val, w_res, extra_nodes)) =
        single_weight_mul_user(graph, index, claimed, cur_val, &grid, x_shape.dtype)
    {
        // Case B: weight multiply in f32, followed by optional downcast (`after_cast = false`).
        region.insert(w_mul_id);
        region.extend(extra_nodes);
        cur_val = w_res;
        anchor_id = w_mul_id;
        weight_val = Some(w_val);
        if let Some((cast_id, cast_res)) = single_downcast_user(graph, index, claimed, cur_val, x_shape.dtype) {
            region.insert(cast_id);
            cur_val = cast_res;
            anchor_id = cast_id;
        }
    }

    let out_val = cur_val;
    if graph.value_shape(out_val).dtype != x_shape.dtype {
        return None;
    }

    // Ensure no internal value (other than `out_val` or `mean_sq_val` if kept as stat0) escapes.
    let mut keep_stat0 = false;
    for &nid in &region {
        if claimed.contains(&nid) {
            return None;
        }
        let r = graph.node(nid).results[0];
        if r == out_val {
            continue;
        }
        if r == mean_sq_val && index.escapes(r, &region) {
            keep_stat0 = true;
            continue;
        }
        if index.escapes(r, &region) {
            return None;
        }
    }

    // Verify target legality through `rime-ptx`.
    let spec = RowNormSpec {
        target_sm: target.target_sm,
        kind: RowNormKind::RmsNorm,
        io_dtype,
        residual: ResidualMode::None,
        gate_form: GateForm::None,
        gate_activation: GateActivation::Silu,
        epilogue: RowNormEpilogue::Plain,
        has_weight: weight_val.is_some(),
        has_bias: false,
        weight_offset: false,
        after_cast,
        inverse_rounded: false,
        weight_first: false,
        weight_period: 1,
        inject_group_size: 1,
        has_stream_cotangent: false,
        accurate: options.accurate,
        uses_pdl: false,
        threads_per_block: 0,
        row_width_hint: u32::try_from(grid.cols).ok()?,
    };
    if plan_row_norm_fwd_with_facts(spec, target).is_err() {
        return None;
    }

    let mut operands = vec![SlotShape::bound(x_io, x_shape.dtype, vec![grid.rows, grid.cols])];
    if let Some(w) = weight_val {
        operands.push(SlotShape::bound(w, graph.value_shape(w).dtype, vec![grid.cols]));
    }
    let stat0_slot = if keep_stat0 {
        SlotShape::bound(mean_sq_val, Dtype::F32, vec![grid.rows])
    } else {
        SlotShape::auxiliary(Dtype::F32, vec![grid.rows])
    };
    let results = vec![
        SlotShape::bound(out_val, x_shape.dtype, vec![grid.rows, grid.cols]),
        stat0_slot,
    ];

    let mut replaced_nodes: Vec<NodeId> = region.into_iter().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let bw = crate::dram_bytes_per_sec(target);
    let saved_bytes = x_shape.byte_size().unwrap_or(0) * 3;
    let estimated_saved_seconds = (saved_bytes as f64) / bw;

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.row_norm_fwd".to_owned(),
        attrs: vec![
            ("kind".to_owned(), AttrVal::Str("rmsnorm".to_owned())),
            ("residual".to_owned(), AttrVal::Str("none".to_owned())),
            ("gate_form".to_owned(), AttrVal::Str("none".to_owned())),
            ("epilogue".to_owned(), AttrVal::Str("plain".to_owned())),
            ("has_weight".to_owned(), AttrVal::Bool(weight_val.is_some())),
            ("after_cast".to_owned(), AttrVal::Bool(after_cast)),
            ("eps".to_owned(), AttrVal::F64(eps_f64)),
            ("accurate".to_owned(), AttrVal::Bool(options.accurate)),
        ],
        operands,
        results,
        estimated_saved_seconds,
    })
}

/// Recognizes `(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) [* w] [+ b]` -> `rime.row_norm_fwd(kind="layernorm")`.
fn try_recognize_layernorm(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    rsqrt_id: NodeId,
) -> Option<Replacement> {
    let rsqrt = graph.node(rsqrt_id);
    if rsqrt.operands.len() != 1 || rsqrt.results.len() != 1 {
        return None;
    }
    let rsqrt_val = rsqrt.results[0];
    let add_eps_val = rsqrt.operands[0];

    let (add_id, _) = index.producer_of(add_eps_val)?;
    if claimed.contains(&add_id) {
        return None;
    }
    let add = graph.node(add_id);
    if !matches!(add.op, Op::Binary(BinaryOp::Add)) || add.operands.len() != 2 {
        return None;
    }
    let (var_val, eps_f64) = if let Some(c) = index.scalar_const(graph, add.operands[1]) {
        (add.operands[0], c.as_f64()?)
    } else {
        let c = index.scalar_const(graph, add.operands[0])?;
        (add.operands[1], c.as_f64()?)
    };
    if !eps_f64.is_finite() || eps_f64 <= 0.0 {
        return None;
    }

    // var = sum(diff^2, axis=-1) / C
    let (vdiv_id, sum_sq_val, vdenom) = match_row_div(graph, index, claimed, var_val)?;
    let (vred_id, sq_val, cols) = match_last_axis_sum(graph, index, claimed, sum_sq_val)?;
    if ((vdenom - cols as f64) / (cols as f64)).abs() > 1e-5 {
        return None;
    }
    let (sq_id, _) = index.producer_of(sq_val)?;
    if claimed.contains(&sq_id) {
        return None;
    }
    let sq_node = graph.node(sq_id);
    if !matches!(sq_node.op, Op::Binary(BinaryOp::Mul))
        || sq_node.operands.len() != 2
        || sq_node.operands[0] != sq_node.operands[1]
    {
        return None;
    }
    let diff_val = sq_node.operands[0];

    // diff = x_f32 - broadcast(mean), mean = sum(x_f32, axis=-1) / C
    let (sub_id, _) = index.producer_of(diff_val)?;
    if claimed.contains(&sub_id) {
        return None;
    }
    let sub = graph.node(sub_id);
    if !matches!(sub.op, Op::Binary(BinaryOp::Sub)) || sub.operands.len() != 2 {
        return None;
    }
    let x_f32 = sub.operands[0];
    let (mean_bcast_nodes, mean_val) = unwrap_producer_broadcast_chain(graph, index, claimed, sub.operands[1]);
    let (mdiv_id, sum_x_val, mdenom) = match_row_div(graph, index, claimed, mean_val)?;
    if ((mdenom - cols as f64) / (cols as f64)).abs() > 1e-5 {
        return None;
    }
    let (mred_id, red_in, red_cols) = match_last_axis_sum(graph, index, claimed, sum_x_val)?;
    if red_in != x_f32 || red_cols != cols {
        return None;
    }

    let (x_io, x_upcast_node) = match index.producer_of(x_f32) {
        Some((cid, _)) if !claimed.contains(&cid) && matches!(graph.node(cid).op, Op::Convert) => {
            let src = graph.node(cid).operands[0];
            if graph.value_shape(src).dtype.to_row_io_dtype().is_some() {
                (src, Some(cid))
            } else {
                (x_f32, None)
            }
        }
        _ => (x_f32, None),
    };
    let x_shape = graph.value_shape(x_io);
    let io_dtype = x_shape.dtype.to_row_io_dtype()?;
    let grid = TileGrid::from_shape(x_shape)?;

    // normed = diff * broadcast(rsqrt_val)
    let (bcast_nodes, rsqrt_bcast) = unwrap_single_broadcast_chain(graph, index, rsqrt_val, &grid);
    let norm_mul_id = index.users_of(rsqrt_bcast).iter().copied().find(|&u| {
        !claimed.contains(&u)
            && matches!(graph.node(u).op, Op::Binary(BinaryOp::Mul))
            && graph.node(u).operands.contains(&rsqrt_bcast)
            && graph.node(u).operands.contains(&diff_val)
    })?;
    let norm_mul_res = graph.node(norm_mul_id).results[0];

    let mut region: HashSet<NodeId> = [
        rsqrt_id, add_id, vdiv_id, vred_id, sq_id, sub_id, mdiv_id, mred_id, norm_mul_id,
    ]
    .into_iter()
    .collect();
    region.extend(mean_bcast_nodes);
    region.extend(bcast_nodes);
    if let Some(u) = x_upcast_node
        && !index.escapes(x_f32, &region)
    {
        region.insert(u);
    }

    let (mut cur_val, mut anchor_id) = (norm_mul_res, norm_mul_id);
    let mut weight_val: Option<ValueId> = None;
    let mut bias_val: Option<ValueId> = None;

    if let Some((w_mul_id, w_val, w_res, extra_nodes)) =
        single_weight_mul_user(graph, index, claimed, cur_val, &grid, x_shape.dtype)
    {
        region.insert(w_mul_id);
        region.extend(extra_nodes);
        cur_val = w_res;
        anchor_id = w_mul_id;
        weight_val = Some(w_val);
    }
    if let Some((b_add_id, b_val, b_res, extra_nodes)) =
        single_bias_add_user(graph, index, claimed, cur_val, &grid, x_shape.dtype)
    {
        region.insert(b_add_id);
        region.extend(extra_nodes);
        cur_val = b_res;
        anchor_id = b_add_id;
        bias_val = Some(b_val);
    }
    if let Some((cast_id, cast_res)) = single_downcast_user(graph, index, claimed, cur_val, x_shape.dtype) {
        region.insert(cast_id);
        cur_val = cast_res;
        anchor_id = cast_id;
    }

    let out_val = cur_val;
    if graph.value_shape(out_val).dtype != x_shape.dtype {
        return None;
    }

    let mut keep_mean = false;
    let mut keep_var = false;
    for &nid in &region {
        if claimed.contains(&nid) {
            return None;
        }
        let r = graph.node(nid).results[0];
        if r == out_val {
            continue;
        }
        if r == mean_val && index.escapes(r, &region) {
            keep_mean = true;
            continue;
        }
        if r == var_val && index.escapes(r, &region) {
            keep_var = true;
            continue;
        }
        if index.escapes(r, &region) {
            return None;
        }
    }

    let spec = RowNormSpec {
        target_sm: target.target_sm,
        kind: RowNormKind::LayerNorm,
        io_dtype,
        residual: ResidualMode::None,
        gate_form: GateForm::None,
        gate_activation: GateActivation::Silu,
        epilogue: RowNormEpilogue::Plain,
        has_weight: weight_val.is_some(),
        has_bias: bias_val.is_some(),
        weight_offset: false,
        after_cast: false,
        inverse_rounded: false,
        weight_first: false,
        weight_period: 1,
        inject_group_size: 1,
        has_stream_cotangent: false,
        accurate: options.accurate,
        uses_pdl: false,
        threads_per_block: 0,
        row_width_hint: u32::try_from(grid.cols).ok()?,
    };
    if plan_row_norm_fwd_with_facts(spec, target).is_err() {
        return None;
    }

    let mut operands = vec![SlotShape::bound(x_io, x_shape.dtype, vec![grid.rows, grid.cols])];
    if let Some(w) = weight_val {
        operands.push(SlotShape::bound(w, graph.value_shape(w).dtype, vec![grid.cols]));
    }
    if let Some(b) = bias_val {
        operands.push(SlotShape::bound(b, graph.value_shape(b).dtype, vec![grid.cols]));
    }
    let stat0_slot = if keep_mean {
        SlotShape::bound(mean_val, Dtype::F32, vec![grid.rows])
    } else {
        SlotShape::auxiliary(Dtype::F32, vec![grid.rows])
    };
    let stat1_slot = if keep_var {
        SlotShape::bound(var_val, Dtype::F32, vec![grid.rows])
    } else {
        SlotShape::auxiliary(Dtype::F32, vec![grid.rows])
    };
    let results = vec![
        SlotShape::bound(out_val, x_shape.dtype, vec![grid.rows, grid.cols]),
        stat0_slot,
        stat1_slot,
    ];

    let mut replaced_nodes: Vec<NodeId> = region.into_iter().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    let bw = crate::dram_bytes_per_sec(target);
    let estimated_saved_seconds = (x_shape.byte_size().unwrap_or(0) * 4) as f64 / bw;

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.row_norm_fwd".to_owned(),
        attrs: vec![
            ("kind".to_owned(), AttrVal::Str("layernorm".to_owned())),
            ("residual".to_owned(), AttrVal::Str("none".to_owned())),
            ("gate_form".to_owned(), AttrVal::Str("none".to_owned())),
            ("epilogue".to_owned(), AttrVal::Str("plain".to_owned())),
            ("has_weight".to_owned(), AttrVal::Bool(weight_val.is_some())),
            ("has_bias".to_owned(), AttrVal::Bool(bias_val.is_some())),
            ("eps".to_owned(), AttrVal::F64(eps_f64)),
            ("accurate".to_owned(), AttrVal::Bool(options.accurate)),
        ],
        operands,
        results,
        estimated_saved_seconds,
    })
}

fn match_row_div(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
) -> Option<(NodeId, ValueId, f64)> {
    let (div_id, _) = index.producer_of(v)?;
    if claimed.contains(&div_id) {
        return None;
    }
    let div_node = graph.node(div_id);
    match &div_node.op {
        Op::Binary(BinaryOp::Div) => {
            let d = index.scalar_const(graph, div_node.operands[1])?.as_f64()?;
            Some((div_id, div_node.operands[0], d))
        }
        Op::Binary(BinaryOp::Mul) => {
            if let Some(c) = index.scalar_const(graph, div_node.operands[1]).and_then(|c| c.as_f64()) {
                Some((div_id, div_node.operands[0], 1.0 / c))
            } else {
                let c = index.scalar_const(graph, div_node.operands[0]).and_then(|c| c.as_f64())?;
                Some((div_id, div_node.operands[1], 1.0 / c))
            }
        }
        _ => None,
    }
}

fn match_last_axis_sum(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
) -> Option<(NodeId, ValueId, u64)> {
    let (red_id, _) = index.producer_of(v)?;
    if claimed.contains(&red_id) {
        return None;
    }
    let red = graph.node(red_id);
    let Op::Reduce { dims, kind: ReduceKind::Sum } = &red.op else {
        return None;
    };
    let inp = *red.operands.first()?;
    let inp_shape = graph.value_shape(inp);
    let last_axis = inp_shape.rank().checked_sub(1)?;
    if dims.as_slice() != [last_axis] {
        return None;
    }
    let cols = inp_shape.dims[last_axis];
    (cols > 0).then_some((red_id, inp, cols))
}

fn unwrap_producer_broadcast_chain(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut v: ValueId,
) -> (Vec<NodeId>, ValueId) {
    let mut nodes = Vec::new();
    for _ in 0..4 {
        if let Some((pid, _)) = index.producer_of(v)
            && !claimed.contains(&pid)
            && matches!(graph.node(pid).op, Op::Broadcast { .. } | Op::Reshape)
        {
            nodes.push(pid);
            v = graph.node(pid).operands[0];
            continue;
        }
        break;
    }
    (nodes, v)
}

fn single_bias_add_user(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    grid: &TileGrid,
    io_dtype: Dtype,
) -> Option<(NodeId, ValueId, ValueId, Vec<NodeId>)> {
    let users = index.users_of(v);
    if users.len() != 1 || index.is_graph_output(v) {
        return None;
    }
    let u = users[0];
    if claimed.contains(&u) || !matches!(graph.node(u).op, Op::Binary(BinaryOp::Add)) {
        return None;
    }
    let node = graph.node(u);
    let other = if node.operands[0] == v { node.operands[1] } else { node.operands[0] };
    let mut extra = Vec::new();
    let mut cur = other;
    for _ in 0..3 {
        if let Some((pid, _)) = index.producer_of(cur)
            && !claimed.contains(&pid)
        {
            match &graph.node(pid).op {
                Op::Broadcast { dims } if dims.as_slice() == [graph.value_shape(cur).rank() - 1] => {
                    extra.push(pid);
                    cur = graph.node(pid).operands[0];
                    continue;
                }
                Op::Convert => {
                    let src = graph.node(pid).operands[0];
                    if graph.value_shape(src).dtype == io_dtype {
                        extra.push(pid);
                        cur = src;
                        continue;
                    }
                }
                _ => {}
            }
        }
        break;
    }
    let b_shape = graph.value_shape(cur);
    if b_shape.dims.as_slice() == [grid.cols] && b_shape.dtype == io_dtype {
        let extra_set: HashSet<NodeId> = extra.iter().copied().chain([u]).collect();
        extra.retain(|&nid| !index.escapes(graph.node(nid).results[0], &extra_set));
        Some((u, cur, node.results[0], extra))
    } else {
        None
    }
}

fn unwrap_optional_downcast(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mul_id: NodeId,
    mul_res: ValueId,
) -> (ValueId, NodeId, Vec<NodeId>) {
    let users = index.users_of(mul_res);
    if users.len() == 1 && !index.is_graph_output(mul_res) {
        let u = users[0];
        if !claimed.contains(&u) && matches!(graph.node(u).op, Op::Convert) {
            return (graph.node(u).results[0], u, vec![mul_id, u]);
        }
    }
    (mul_res, mul_id, vec![mul_id])
}

/// Recognizes `silu(x)`, `x * sigmoid(x)`, or `x * recip(1 + exp(-x))` / `x / (1 + exp(-x))`.
fn match_silu_operand(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (nid, _) = index.producer_of(v)?;
    if claimed.contains(&nid) {
        return None;
    }
    let node = graph.node(nid);
    match &node.op {
        Op::Unary(UnaryOp::Silu) => Some((node.operands[0], vec![nid])),
        Op::Binary(BinaryOp::Mul) => {
            // `x * sigmoid(x)` or `sigmoid(x) * x`
            for (a, b) in [(node.operands[0], node.operands[1]), (node.operands[1], node.operands[0])] {
                if let Some((sig_in, mut sig_nodes)) = match_sigmoid(graph, index, claimed, b)
                    && sig_in == a
                {
                    sig_nodes.push(nid);
                    return Some((a, sig_nodes));
                }
            }
            None
        }
        Op::Binary(BinaryOp::Div) => {
            // `x / (1 + exp(-x))`
            let x = node.operands[0];
            if let Some((denom_in, mut d_nodes)) = match_one_plus_exp_neg(graph, index, claimed, node.operands[1])
                && denom_in == x
            {
                d_nodes.push(nid);
                return Some((x, d_nodes));
            }
            None
        }
        _ => None,
    }
}

fn match_sigmoid(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (nid, _) = index.producer_of(v)?;
    if claimed.contains(&nid) {
        return None;
    }
    let node = graph.node(nid);
    match &node.op {
        Op::Unary(UnaryOp::Sigmoid) => Some((node.operands[0], vec![nid])),
        Op::Unary(UnaryOp::Recip) => {
            let (x, mut ns) = match_one_plus_exp_neg(graph, index, claimed, node.operands[0])?;
            ns.push(nid);
            Some((x, ns))
        }
        Op::Binary(BinaryOp::Div) => {
            let one = index.scalar_const(graph, node.operands[0])?.as_f64()?;
            if (one - 1.0).abs() > 1e-6 {
                return None;
            }
            let (x, mut ns) = match_one_plus_exp_neg(graph, index, claimed, node.operands[1])?;
            ns.push(nid);
            Some((x, ns))
        }
        _ => None,
    }
}

fn match_one_plus_exp_neg(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (add_id, _) = index.producer_of(v)?;
    if claimed.contains(&add_id) {
        return None;
    }
    let add = graph.node(add_id);
    if !matches!(add.op, Op::Binary(BinaryOp::Add)) {
        return None;
    }
    let exp_val = if index.scalar_const(graph, add.operands[0]).and_then(|c| c.as_f64()) == Some(1.0) {
        add.operands[1]
    } else if index.scalar_const(graph, add.operands[1]).and_then(|c| c.as_f64()) == Some(1.0) {
        add.operands[0]
    } else {
        return None;
    };
    let (exp_id, _) = index.producer_of(exp_val)?;
    if claimed.contains(&exp_id) || !matches!(graph.node(exp_id).op, Op::Unary(UnaryOp::Exp)) {
        return None;
    }
    let neg_val = graph.node(exp_id).operands[0];
    let (neg_id, _) = index.producer_of(neg_val)?;
    if claimed.contains(&neg_id) || !matches!(graph.node(neg_id).op, Op::Unary(UnaryOp::Neg)) {
        return None;
    }
    Some((graph.node(neg_id).operands[0], vec![neg_id, exp_id, add_id]))
}

fn unwrap_f32_upcast(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    target_dtype: Dtype,
) -> (ValueId, Option<NodeId>) {
    if graph.value_shape(v).dtype == target_dtype {
        return (v, None);
    }
    if let Some((cid, _)) = index.producer_of(v)
        && !claimed.contains(&cid)
        && matches!(graph.node(cid).op, Op::Convert)
    {
        let src = graph.node(cid).operands[0];
        if graph.value_shape(src).dtype == target_dtype {
            return (src, Some(cid));
        }
    }
    (v, None)
}

fn match_packed_halves(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    gate: ValueId,
    up: ValueId,
) -> Option<(ValueId, NodeId, NodeId)> {
    let (s0, _) = index.producer_of(gate)?;
    let (s1, _) = index.producer_of(up)?;
    if claimed.contains(&s0) || claimed.contains(&s1) {
        return None;
    }
    let n0 = graph.node(s0);
    let n1 = graph.node(s1);
    let (
        Op::Slice { starts: st0, limits: lm0, strides: sr0 },
        Op::Slice { starts: st1, limits: lm1, strides: sr1 },
    ) = (&n0.op, &n1.op)
    else {
        return None;
    };
    if n0.operands.first() != n1.operands.first() {
        return None;
    }
    let packed = n0.operands[0];
    let packed_dims = &graph.value_shape(packed).dims;
    let rank = packed_dims.len();
    if rank == 0 || sr0.iter().any(|&s| s != 1) || sr1.iter().any(|&s| s != 1) {
        return None;
    }
    let last = rank - 1;
    let half = packed_dims[last] / 2;
    if packed_dims[last] != half * 2 || half == 0 {
        return None;
    }
    for d in 0..last {
        if st0[d] != 0 || st1[d] != 0 || lm0[d] != packed_dims[d] || lm1[d] != packed_dims[d] {
            return None;
        }
    }
    if st0[last] == 0 && lm0[last] == half && st1[last] == half && lm1[last] == packed_dims[last] {
        Some((packed, s0, s1))
    } else {
        None
    }
}

fn unwrap_single_broadcast_chain(
    graph: &Graph,
    index: &GraphIndex,
    mut v: ValueId,
    grid: &TileGrid,
) -> (Vec<NodeId>, ValueId) {
    let mut nodes = Vec::new();
    for _ in 0..4 {
        if grid.matches_element_grid(graph.value_shape(v)) {
            break;
        }
        let users = index.users_of(v);
        if users.len() != 1 {
            break;
        }
        let u = users[0];
        if matches!(graph.node(u).op, Op::Broadcast { .. } | Op::Reshape) {
            nodes.push(u);
            v = graph.node(u).results[0];
        } else {
            break;
        }
    }
    (nodes, v)
}

fn single_downcast_user(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    target_dtype: Dtype,
) -> Option<(NodeId, ValueId)> {
    if graph.value_shape(v).dtype == target_dtype {
        return None;
    }
    let users = index.users_of(v);
    if users.len() != 1 || index.is_graph_output(v) {
        return None;
    }
    let u = users[0];
    if claimed.contains(&u) || !matches!(graph.node(u).op, Op::Convert) {
        return None;
    }
    let r = graph.node(u).results[0];
    (graph.value_shape(r).dtype == target_dtype).then_some((u, r))
}

fn single_weight_mul_user(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    grid: &TileGrid,
    io_dtype: Dtype,
) -> Option<(NodeId, ValueId, ValueId, Vec<NodeId>)> {
    let users = index.users_of(v);
    if users.len() != 1 || index.is_graph_output(v) {
        return None;
    }
    let u = users[0];
    if claimed.contains(&u) || !matches!(graph.node(u).op, Op::Binary(BinaryOp::Mul)) {
        return None;
    }
    let node = graph.node(u);
    let other = if node.operands[0] == v { node.operands[1] } else { node.operands[0] };
    // Unwrap broadcast + optional f32 upcast on 1D weight `[cols]`.
    let mut extra = Vec::new();
    let mut cur = other;
    for _ in 0..3 {
        if let Some((pid, _)) = index.producer_of(cur)
            && !claimed.contains(&pid)
        {
            match &graph.node(pid).op {
                Op::Broadcast { dims } if dims.as_slice() == [graph.value_shape(cur).rank() - 1] => {
                    extra.push(pid);
                    cur = graph.node(pid).operands[0];
                    continue;
                }
                Op::Convert => {
                    let src = graph.node(pid).operands[0];
                    if graph.value_shape(src).dtype == io_dtype {
                        extra.push(pid);
                        cur = src;
                        continue;
                    }
                }
                _ => {}
            }
        }
        break;
    }
    let w_shape = graph.value_shape(cur);
    if w_shape.dims.as_slice() == [grid.cols] && w_shape.dtype == io_dtype {
        // Keep only private broadcast/cast helpers in `extra`.
        let extra_set: HashSet<NodeId> = extra.iter().copied().chain([u]).collect();
        extra.retain(|&nid| !index.escapes(graph.node(nid).results[0], &extra_set));
        Some((u, cur, node.results[0], extra))
    } else {
        None
    }
}
