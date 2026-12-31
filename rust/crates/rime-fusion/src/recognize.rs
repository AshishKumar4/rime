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

use rime_ptx::codegen::attention::AttentionMask;
use rime_ptx::codegen::attention::plan::{
    AttentionPlanRequest, AttentionScheduleKind, GRADIENTS_MADE, derive_attention_plan,
};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    GateActivation, GateForm, GatherRowKind, GatherRowSpec, ResidualMode, RowNormEpilogue,
    RowNormKind, RowNormSpec, SwigluLayout, SwigluSpec, plan_gather_row_with_facts,
    plan_row_norm_fwd_with_facts, plan_swiglu_with_facts,
};

use crate::RewriteOptions;
use crate::hook_build::TileGrid;
use crate::ir::{
    AttrVal, BinaryOp, CompareOp, Dtype, Graph, GraphIndex, NodeId, Op, ReduceKind, Replacement,
    ScalarConst, SlotShape, UnaryOp, ValueId,
};

/// Which recognition stage to run in `rewrite_graph_with_admission`: attention and norms must
/// claim their reductions before product fusion, whereas standalone `rime.swiglu` runs after so
/// product boundary fusion gets first chance to absorb raw SwiGLU directly into GEMM/GMM.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecognizeStage {
    AttentionAndNorms,
    Swiglu,
    All,
}

/// One recognized composite paired with any real `Graph` `ValueId`s produced inside
/// `rep.replaced_nodes` for auxiliary (`value: None`) result slots (such as an unescaped
/// `mean(x^2) + eps` statistic or residual stream on recognized `RMSNorm`), allowing a subsequent
/// rewrite round (e.g. `rms_split_fusion`) to wire them directly without synthetic values.
pub(crate) struct RecognizedRep {
    pub(crate) rep: Replacement,
    pub(crate) aux_real_vals: Vec<Option<ValueId>>,
}

impl RecognizedRep {
    fn plain(rep: Replacement) -> Self {
        Self { aux_real_vals: Vec::new(), rep }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recognize_stage(
    stage: RecognizeStage, graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts,
    options: &RewriteOptions, admit: &dyn Fn(&Replacement) -> bool, claimed: &mut HashSet<NodeId>,
) -> Vec<RecognizedRep> {
    let mut out = Vec::new();
    let run_attn_norms = matches!(stage, RecognizeStage::AttentionAndNorms | RecognizeStage::All);
    let run_swiglu = matches!(stage, RecognizeStage::Swiglu | RecognizeStage::All);
    if run_attn_norms {
        // 0. Scaled Dot-Product Attention anchored on the PV `Dot` (before generic product fusion).
        for node in &graph.nodes {
            if claimed.contains(&node.id) {
                continue;
            }
            if matches!(node.op, Op::Dot(_))
                && let Some(rep) = try_recognize_attention(graph, index, target, options, claimed, node.id)
                && admit(&rep)
            {
                claimed.extend(rep.replaced_nodes.iter().copied());
                out.push(RecognizedRep::plain(rep));
            }
        }
        // 1. RMSNorm / LayerNorm anchored on `Rsqrt`.
        for node in &graph.nodes {
            if claimed.contains(&node.id) {
                continue;
            }
            if matches!(node.op, Op::Unary(UnaryOp::Rsqrt)) {
                let matched = try_recognize_layernorm(graph, index, target, options, claimed, node.id)
                    .filter(|rep| admit(rep))
                    .map(RecognizedRep::plain)
                    .or_else(|| {
                        try_recognize_rmsnorm(graph, index, target, options, claimed, node.id)
                            .filter(|r| admit(&r.rep))
                    });
                if let Some(rec) = matched {
                    claimed.extend(rec.rep.replaced_nodes.iter().copied());
                    out.push(rec);
                }
            }
        }
        // 1b. Routed indexed row sum (`rime.gather_row`, kind="gather_sum") anchored on `Reduce(Sum)`.
        let nonneg_s32 = compute_nonneg_s32(graph);
        for node in &graph.nodes {
            if claimed.contains(&node.id) {
                continue;
            }
            if matches!(node.op, Op::Reduce { kind: ReduceKind::Sum, .. })
                && let Some(rep) =
                    try_recognize_gather_row(graph, index, target, options, claimed, &nonneg_s32, node.id)
                && admit(&rep)
            {
                claimed.extend(rep.replaced_nodes.iter().copied());
                out.push(RecognizedRep::plain(rep));
            }
        }
    }
    if run_swiglu {
        // 2. Standalone SwiGLU anchored on `Mul`.
        for node in &graph.nodes {
            if claimed.contains(&node.id) {
                continue;
            }
            if matches!(node.op, Op::Binary(BinaryOp::Mul))
                && let Some(rep) = try_recognize_swiglu(graph, index, target, options, claimed, node.id)
                && admit(&rep)
            {
                claimed.extend(rep.replaced_nodes.iter().copied());
                out.push(RecognizedRep::plain(rep));
            }
        }
    }
    out
}

/// Recognizes plain HLO patterns in `graph` into verified `rime.*` composites.
pub fn recognize_all(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    recognize_stage(RecognizeStage::All, graph, index, target, options, admit, claimed)
        .into_iter()
        .map(|r| r.rep)
        .collect()
}

/// Structural match of raw `silu(gate) * up` (`UnaryOp::Silu`, `g * sigmoid(g)`, or
/// `g / (1 + exp(-g))`, in either operand order), with optional lossless `bf16/f16 -> f32`
/// input upcasts and optional `f32 -> bf16/f16` narrowing downcast.
pub(crate) struct RawSwiglu {
    pub anchor: NodeId,
    pub out_val: ValueId,
    pub gate_val: ValueId,
    pub up_val: ValueId,
    /// True when the raw expression matches `rime.swiglu`'s exact rounding contract
    /// (`rows/pointwise.rs:115-117`): pure F32 `silu(gate)` rounded once to `out_val`'s dtype
    /// before multiplying by `up` (or all-F32 with no narrow rounding).
    pub matches_standalone_swiglu: bool,
    pub nodes: Vec<NodeId>,
}

fn unwrap_f32_to_io_downcast(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    io_dtype: Dtype,
) -> (ValueId, Option<NodeId>) {
    if !matches!(io_dtype, Dtype::Bf16 | Dtype::F16) || graph.value_shape(v).dtype != io_dtype {
        return (v, None);
    }
    if let Some((cid, _)) = index.producer_of(v)
        && !claimed.contains(&cid)
        && matches!(graph.node(cid).op, Op::Convert)
        && let Some(&src) = graph.node(cid).operands.first()
        && graph.value_shape(src).dtype == Dtype::F32
    {
        return (src, Some(cid));
    }
    (v, None)
}

fn match_silu_branch(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    operand: ValueId,
    out_dtype: Dtype,
) -> Option<(ValueId, Vec<NodeId>, bool)> {
    let (after_downcast, silu_upcast) = unwrap_f32_upcast(graph, index, claimed, operand, out_dtype);
    let (silu_expr, silu_downcast) =
        unwrap_f32_to_io_downcast(graph, index, claimed, after_downcast, out_dtype);
    let (gate_raw, mut silu_nodes) = match_silu_operand(graph, index, claimed, silu_expr)?;
    let all_silu_f32 = silu_nodes
        .iter()
        .all(|&nid| graph.value_shape(graph.node(nid).results[0]).dtype == Dtype::F32);
    let single_narrow_silu = silu_nodes.len() == 1
        && matches!(graph.node(silu_nodes[0]).op, Op::Unary(UnaryOp::Silu))
        && graph.value_shape(graph.node(silu_nodes[0]).results[0]).dtype == out_dtype;
    let silu_exact = if out_dtype == Dtype::F32 {
        all_silu_f32 && silu_upcast.is_none() && silu_downcast.is_none()
    } else {
        (all_silu_f32 && silu_downcast.is_some()) || single_narrow_silu
    };
    if let Some(n) = silu_downcast {
        silu_nodes.push(n);
    }
    if let Some(n) = silu_upcast {
        silu_nodes.push(n);
    }
    Some((gate_raw, silu_nodes, silu_exact))
}

/// Matches raw `silu(gate) * up` anchored on the outer `Mul`, shared between standalone
/// `rime.swiglu` recognition and `boundary_fusion`'s fused GEMM/GMM `epilogue="swiglu"` pass.
pub(crate) fn match_raw_swiglu(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mul_id: NodeId,
) -> Option<RawSwiglu> {
    let mul = graph.node(mul_id);
    if !matches!(mul.op, Op::Binary(BinaryOp::Mul))
        || mul.operands.len() != 2
        || mul.results.len() != 1
    {
        return None;
    }
    let mul_res = mul.results[0];
    let mul_dt = graph.value_shape(mul_res).dtype;

    // Allow optional final narrowing cast from f32 to bf16/f16 when mul ran in f32.
    let (out_val, anchor, mut nodes) = unwrap_optional_downcast(graph, index, claimed, mul_id, mul_res);
    let out_shape = graph.value_shape(out_val);
    let _ = out_shape.dtype.to_row_io_dtype()?;

    // Check either operand order: silu(gate) * up OR up * silu(gate).
    let (gate_raw, up_raw, silu_nodes, silu_exact) =
        match_silu_branch(graph, index, claimed, mul.operands[0], out_shape.dtype)
            .map(|(g, ns, ex)| (g, mul.operands[1], ns, ex))
            .or_else(|| {
                match_silu_branch(graph, index, claimed, mul.operands[1], out_shape.dtype)
                    .map(|(g, ns, ex)| (g, mul.operands[0], ns, ex))
            })?;

    // Unwrap optional lossless widening upcasts (bf16/f16 -> f32) matching the output dtype.
    let (up_val, up_cast_node) = unwrap_f32_upcast(graph, index, claimed, up_raw, out_shape.dtype);
    let (gate_val, gate_cast_node) = unwrap_f32_upcast(graph, index, claimed, gate_raw, out_shape.dtype);

    if graph.value_shape(up_val).dims != out_shape.dims
        || graph.value_shape(gate_val).dims != out_shape.dims
    {
        return None;
    }

    nodes.extend(silu_nodes);
    if let Some(n) = up_cast_node {
        nodes.push(n);
    }
    if let Some(n) = gate_cast_node {
        nodes.push(n);
    }

    let matches_standalone_swiglu = silu_exact
        && (out_shape.dtype == Dtype::F32
            || mul_dt == out_shape.dtype
            || mul_dt == Dtype::F32);

    Some(RawSwiglu { anchor, out_val, gate_val, up_val, matches_standalone_swiglu, nodes })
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
    let raw = match_raw_swiglu(graph, index, claimed, mul_id)?;
    if !raw.matches_standalone_swiglu {
        return None;
    }
    let out_val = raw.out_val;
    let out_node = raw.anchor;
    let region = raw.nodes;
    let out_shape = graph.value_shape(out_val);
    let io_dtype = out_shape.dtype.to_row_io_dtype()?;
    let grid = TileGrid::from_shape(out_shape)?;

    let gate_io = raw.gate_val;
    let up_io = raw.up_val;
    let up_shape = graph.value_shape(up_io);
    let gate_shape = graph.value_shape(gate_io);
    let up_dtype = up_shape.dtype.to_row_io_dtype()?;
    if gate_shape.dtype != out_shape.dtype {
        return None;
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
        model_flops: 0.0,
        hardware_flops: 0.0,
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
) -> Option<RecognizedRep> {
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

    // Step 2 & 3: match `mean_sq = Reduce(Sum, axis=-1)(sq) / C` (shared with LayerNorm).
    let (div_id, sum_sq_val, denom) = match_row_div(graph, index, claimed, mean_sq_val)?;
    let (red_id, sq_val, cols) = match_last_axis_sum(graph, index, claimed, sum_sq_val)?;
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

    // Unwrap optional lossless F32 upcast (`bf16/f16 -> f32`) on `x_f32`.
    let (x_io, x_upcast_node) = unwrap_lossless_io_to_f32(graph, index, claimed, x_f32);
    let x_shape = graph.value_shape(x_io);
    let io_dtype = x_shape.dtype.to_row_io_dtype()?;
    let grid = TileGrid::from_shape(x_shape)?;

    // Unwrap optional `x_io = stream_in + branch` residual add (`residual = "add"`).
    let (base_x, branch_val, residual_add_node, residual_mode) = match index.producer_of(x_io) {
        Some((aid, _))
            if !claimed.contains(&aid)
                && matches!(graph.node(aid).op, Op::Binary(BinaryOp::Add))
                && graph.node(aid).operands.len() == 2
                && graph.value_shape(graph.node(aid).operands[0]) == x_shape
                && graph.value_shape(graph.node(aid).operands[1]) == x_shape =>
        {
            let an = graph.node(aid);
            (an.operands[0], Some(an.operands[1]), Some(aid), ResidualMode::Add)
        }
        _ => (x_io, None, None, ResidualMode::None),
    };

    // Step 5: follow `rsqrt_val` through an axis-verified row broadcast to `normed = x_f32 * rsqrt`.
    let (bcast_nodes, rsqrt_bcast) = unwrap_single_broadcast_chain(graph, index, rsqrt_val, &grid)?;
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
    if let Some(u) = x_upcast_node
        && !index.escapes(x_f32, &region)
    {
        region.insert(u);
    }
    if let Some(aid) = residual_add_node {
        region.insert(aid);
    }

    // Step 6: check optional weight multiply `normed * w` (or `normed * (1 + w)` -> `weight_offset`)
    // and optional downcast to `x_shape.dtype`.
    let (mut cur_val, mut anchor_id) = (norm_mul_res, norm_mul_id);
    let mut weight_val: Option<ValueId> = None;
    let mut weight_offset = false;
    let mut after_cast = false;

    // Case A: downcast BEFORE weight multiply (`after_cast = true`).
    if let Some((cast_id, cast_res)) = single_downcast_user(graph, index, claimed, cur_val, x_shape.dtype) {
        if let Some((w_mul_id, w_val, w_off, w_res, extra_nodes)) =
            single_weight_mul_user(graph, index, claimed, cast_res, &grid, x_shape.dtype)
        {
            region.insert(cast_id);
            region.insert(w_mul_id);
            region.extend(extra_nodes);
            cur_val = w_res;
            anchor_id = w_mul_id;
            weight_val = Some(w_val);
            weight_offset = w_off;
            after_cast = true;
        } else {
            region.insert(cast_id);
            cur_val = cast_res;
            anchor_id = cast_id;
        }
    } else if let Some((w_mul_id, w_val, w_off, w_res, extra_nodes)) =
        single_weight_mul_user(graph, index, claimed, cur_val, &grid, x_shape.dtype)
    {
        // Case B: weight multiply in f32, followed by optional downcast (`after_cast = false`).
        region.insert(w_mul_id);
        region.extend(extra_nodes);
        cur_val = w_res;
        anchor_id = w_mul_id;
        weight_val = Some(w_val);
        weight_offset = w_off;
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

    // `rows/norm.rs:591` stores `stat0 = mean_sq + eps` (`add_eps_val`), NOT raw `mean_sq_val`.
    // Ensure no internal value (other than `out_val`, `x_io` stream_out, or `add_eps_val` stat0) escapes.
    let mut keep_stat0 = false;
    let mut keep_stream = false;
    for &nid in &region {
        if claimed.contains(&nid) {
            return None;
        }
        let r = graph.node(nid).results[0];
        if r == out_val {
            continue;
        }
        if residual_add_node == Some(nid) && r == x_io && index.escapes(r, &region) {
            keep_stream = true;
            continue;
        }
        if r == add_eps_val && index.escapes(r, &region) {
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
        residual: residual_mode,
        gate_form: GateForm::None,
        gate_activation: GateActivation::Silu,
        epilogue: RowNormEpilogue::Plain,
        has_weight: weight_val.is_some(),
        has_bias: false,
        weight_offset,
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

    let mut operands = vec![SlotShape::bound(base_x, x_shape.dtype, vec![grid.rows, grid.cols])];
    if let Some(w) = weight_val {
        operands.push(SlotShape::bound(w, graph.value_shape(w).dtype, vec![grid.cols]));
    }
    if let Some(br) = branch_val {
        operands.push(SlotShape::bound(br, x_shape.dtype, vec![grid.rows, grid.cols]));
    }
    let mut results = vec![SlotShape::bound(out_val, x_shape.dtype, vec![grid.rows, grid.cols])];
    let mut aux_real_vals: Vec<Option<ValueId>> = vec![None];
    if residual_mode == ResidualMode::Add {
        results.push(if keep_stream {
            SlotShape::bound(x_io, x_shape.dtype, vec![grid.rows, grid.cols])
        } else {
            SlotShape::auxiliary(x_shape.dtype, vec![grid.rows, grid.cols])
        });
        aux_real_vals.push((!keep_stream).then_some(x_io));
    }
    let stat0_slot = if keep_stat0 {
        SlotShape::bound(add_eps_val, Dtype::F32, vec![grid.rows])
    } else {
        SlotShape::auxiliary(Dtype::F32, vec![grid.rows])
    };
    results.push(stat0_slot);
    aux_real_vals.push((!keep_stat0).then_some(add_eps_val));

    let mut replaced_nodes: Vec<NodeId> = region.into_iter().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let bw = crate::dram_bytes_per_sec(target);
    let saved_bytes = x_shape.byte_size().unwrap_or(0) * 3;
    let estimated_saved_seconds = (saved_bytes as f64) / bw;

    Some(RecognizedRep {
        rep: Replacement {
            anchor: anchor_id,
            replaced_nodes,
            composite_name: "rime.row_norm_fwd".to_owned(),
            attrs: vec![
                ("kind".to_owned(), AttrVal::Str("rmsnorm".to_owned())),
                (
                    "residual".to_owned(),
                    AttrVal::Str(match residual_mode {
                        ResidualMode::Add => "add",
                        _ => "none",
                    }
                    .to_owned()),
                ),
                ("gate_form".to_owned(), AttrVal::Str("none".to_owned())),
                ("epilogue".to_owned(), AttrVal::Str("plain".to_owned())),
                ("has_weight".to_owned(), AttrVal::Bool(weight_val.is_some())),
                ("weight_offset".to_owned(), AttrVal::Bool(weight_offset)),
                ("after_cast".to_owned(), AttrVal::Bool(after_cast)),
                ("eps".to_owned(), AttrVal::F64(eps_f64)),
                ("accurate".to_owned(), AttrVal::Bool(options.accurate)),
            ],
            operands,
            results,
            estimated_saved_seconds,
            model_flops: 0.0,
            hardware_flops: 0.0,
        },
        aux_real_vals,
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
    let (x_io, x_upcast_node) = unwrap_lossless_io_to_f32(graph, index, claimed, x_f32);
    let x_shape = graph.value_shape(x_io);
    let io_dtype = x_shape.dtype.to_row_io_dtype()?;
    let grid = TileGrid::from_shape(x_shape)?;

    let (mean_bcast_nodes, mean_val) =
        unwrap_producer_broadcast_chain(graph, index, claimed, sub.operands[1], &grid.row_dims, grid.cols)?;
    let (mdiv_id, sum_x_val, mdenom) = match_row_div(graph, index, claimed, mean_val)?;
    if ((mdenom - cols as f64) / (cols as f64)).abs() > 1e-5 {
        return None;
    }
    let (mred_id, red_in, red_cols) = match_last_axis_sum(graph, index, claimed, sum_x_val)?;
    if red_in != x_f32 || red_cols != cols {
        return None;
    }

    // normed = diff * broadcast(rsqrt_val) (axis-verified row broadcast)
    let (bcast_nodes, rsqrt_bcast) = unwrap_single_broadcast_chain(graph, index, rsqrt_val, &grid)?;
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

    if let Some((w_mul_id, w_val, false, w_res, extra_nodes)) =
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

    // `rows/norm.rs:585-587` stores `stat0 = mean` and `stat1 = var + eps` (`add_eps_val`), NOT raw `var_val`.
    let mut keep_mean = false;
    let mut keep_var_plus_eps = false;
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
        if r == add_eps_val && index.escapes(r, &region) {
            keep_var_plus_eps = true;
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
    let stat1_slot = if keep_var_plus_eps {
        SlotShape::bound(add_eps_val, Dtype::F32, vec![grid.rows])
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
        model_flops: 0.0,
        hardware_flops: 0.0,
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

/// Checks that a single `Broadcast` or `Reshape` step preserves the leading `row_dims` axes
/// verbatim and ONLY expands along the trailing reduced axis `cols` (never allowing column-axis
/// broadcasts on square tensors such as `[128, 128]` or `[BH, 256, 256]`).
fn is_row_broadcast_step(
    src_dims: &[u64],
    dst_dims: &[u64],
    op: &Op,
    row_dims: &[u64],
    cols: u64,
) -> bool {
    let row_rank = row_dims.len();
    let is_row = |d: &[u64]| d == row_dims;
    let is_row_unit = |d: &[u64]| d.len() == row_rank + 1 && &d[..row_rank] == row_dims && d[row_rank] == 1;
    let is_full = |d: &[u64]| d.len() == row_rank + 1 && &d[..row_rank] == row_dims && d[row_rank] == cols;
    match op {
        Op::Reshape => {
            (is_row(src_dims) && is_row_unit(dst_dims)) || (is_row_unit(src_dims) && is_row(dst_dims))
        }
        Op::Broadcast { dims } => {
            if is_row(src_dims) && (is_row_unit(dst_dims) || is_full(dst_dims)) {
                dims.len() == row_rank && dims.iter().enumerate().all(|(i, &a)| a == i)
            } else if is_row_unit(src_dims) && is_full(dst_dims) {
                dims.len() == row_rank + 1 && dims.iter().enumerate().all(|(i, &a)| a == i)
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Unwraps a lossless widening `Op::Convert` (`bf16/f16 -> f32`) on `v`; never strips narrowing
/// casts (`f64 -> f32`, `f32 -> bf16`) or integer casts.
fn unwrap_lossless_io_to_f32(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
) -> (ValueId, Option<NodeId>) {
    if graph.value_shape(v).dtype != Dtype::F32 {
        return (v, None);
    }
    if let Some((cid, _)) = index.producer_of(v)
        && !claimed.contains(&cid)
        && matches!(graph.node(cid).op, Op::Convert)
        && let Some(&src) = graph.node(cid).operands.first()
        && matches!(graph.value_shape(src).dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
    {
        return (src, Some(cid));
    }
    (v, None)
}

fn unwrap_producer_broadcast_chain(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut v: ValueId,
    row_dims: &[u64],
    cols: u64,
) -> Option<(Vec<NodeId>, ValueId)> {
    let mut nodes = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(v) {
        if graph.value_shape(v).dims.as_slice() == row_dims {
            return Some((nodes, v));
        }
        let (pid, _) = index.producer_of(v)?;
        if claimed.contains(&pid) {
            return None;
        }
        let node = graph.node(pid);
        let src = *node.operands.first()?;
        if !is_row_broadcast_step(
            &graph.value_shape(src).dims,
            &graph.value_shape(v).dims,
            &node.op,
            row_dims,
            cols,
        ) {
            return None;
        }
        nodes.push(pid);
        v = src;
    }
    None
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
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(cur) {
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
    if graph.value_shape(mul_res).dtype == Dtype::F32
        && users.len() == 1
        && !index.is_graph_output(mul_res)
    {
        let u = users[0];
        if !claimed.contains(&u)
            && matches!(graph.node(u).op, Op::Convert)
            && let Some(&dst) = graph.node(u).results.first()
            && matches!(graph.value_shape(dst).dtype, Dtype::Bf16 | Dtype::F16)
        {
            return (dst, u, vec![mul_id, u]);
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
            if let Some((denom_in, mut d_nodes)) = match_one_plus_exp(graph, index, claimed, node.operands[1], UnaryOp::Exp, ExpSign::Negated)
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

pub(crate) fn match_sigmoid(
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
    if matches!(node.op, Op::Unary(UnaryOp::Sigmoid)) {
        return Some((node.operands[0], vec![nid]));
    }
    // `1 / (1 + exp(-x))` with exact numerator `1.0` (rejecting NaN or non-unit scales).
    let denom = if matches!(node.op, Op::Unary(UnaryOp::Recip)) {
        node.operands[0]
    } else if matches!(node.op, Op::Binary(BinaryOp::Div))
        && index.scalar_const(graph, node.operands[0]).and_then(|c| c.as_f64()) == Some(1.0)
    {
        node.operands[1]
    } else {
        return None;
    };
    let (x, mut ns) = match_one_plus_exp(graph, index, claimed, denom, UnaryOp::Exp, ExpSign::Negated)?;
    ns.push(nid);
    Some((x, ns))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpSign {
    Positive,
    Negated,
}

pub(crate) fn match_one_plus_exp(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    exp_op: UnaryOp,
    sign: ExpSign,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (add_id, _) = index.producer_of(v)?;
    if claimed.contains(&add_id) {
        return None;
    }
    let add = graph.node(add_id);
    if !matches!(add.op, Op::Binary(BinaryOp::Add)) || add.operands.len() != 2 {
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
    if claimed.contains(&exp_id) || graph.node(exp_id).op != Op::Unary(exp_op) {
        return None;
    }
    let exp_in = graph.node(exp_id).operands[0];
    if sign == ExpSign::Positive {
        return Some((exp_in, vec![exp_id, add_id]));
    }
    let (neg_id, _) = index.producer_of(exp_in)?;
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
    // Only unwrap true lossless widening (`bf16/f16 -> f32`), never narrowing (`f64 -> f32`).
    if graph.value_shape(v).dtype != Dtype::F32
        || !matches!(target_dtype, Dtype::Bf16 | Dtype::F16)
    {
        return (v, None);
    }
    if let Some((cid, _)) = index.producer_of(v)
        && !claimed.contains(&cid)
        && matches!(graph.node(cid).op, Op::Convert)
        && let Some(&src) = graph.node(cid).operands.first()
        && graph.value_shape(src).dtype == target_dtype
    {
        return (src, Some(cid));
    }
    (v, None)
}

pub(crate) fn match_packed_halves(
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
) -> Option<(Vec<NodeId>, ValueId)> {
    let mut nodes = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(v) {
        if grid.matches_element_grid(graph.value_shape(v)) {
            return Some((nodes, v));
        }
        let users = index.users_of(v);
        if users.len() != 1 {
            return None;
        }
        let u = users[0];
        let node = graph.node(u);
        let dst = *node.results.first()?;
        if !is_row_broadcast_step(
            &graph.value_shape(v).dims,
            &graph.value_shape(dst).dims,
            &node.op,
            &grid.row_dims,
            grid.cols,
        ) {
            return None;
        }
        nodes.push(u);
        v = dst;
    }
    None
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
) -> Option<(NodeId, ValueId, bool, ValueId, Vec<NodeId>)> {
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
    // Unwrap broadcast, optional `1 + w` / `w + 1` offset, and optional f32 upcast on 1D weight `[cols]`.
    // `rows/norm.rs` computes `io_dtype(f32(w) + 1.0)` when `weight_offset` is true, so for narrow
    // `io_dtype` an `Add(..., 1)` is only eligible when it executes in `io_dtype` or is immediately
    // rounded back to `io_dtype` before widening to F32 (never collapsing unrounded `f32(w_bf16) + 1`).
    let mut extra = Vec::new();
    let mut cur = other;
    let mut weight_offset = false;
    let mut rounded_to_io = false;
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(cur) {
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
                    let cur_dt = graph.value_shape(cur).dtype;
                    let src = graph.node(pid).operands[0];
                    let src_dt = graph.value_shape(src).dtype;
                    if cur_dt == Dtype::F32 && src_dt == io_dtype && !rounded_to_io {
                        extra.push(pid);
                        cur = src;
                        continue;
                    }
                    if cur_dt == io_dtype
                        && src_dt == Dtype::F32
                        && io_dtype != Dtype::F32
                        && !weight_offset
                        && !rounded_to_io
                    {
                        extra.push(pid);
                        cur = src;
                        rounded_to_io = true;
                        continue;
                    }
                }
                Op::Binary(BinaryOp::Add)
                    if !weight_offset
                        && graph.node(pid).operands.len() == 2
                        && (graph.value_shape(cur).dtype == io_dtype || rounded_to_io) =>
                {
                    let pn = graph.node(pid);
                    if index.scalar_const(graph, pn.operands[0]).and_then(|c| c.as_f64()) == Some(1.0) {
                        extra.push(pid);
                        cur = pn.operands[1];
                        weight_offset = true;
                        rounded_to_io = false;
                        continue;
                    }
                    if index.scalar_const(graph, pn.operands[1]).and_then(|c| c.as_f64()) == Some(1.0) {
                        extra.push(pid);
                        cur = pn.operands[0];
                        weight_offset = true;
                        rounded_to_io = false;
                        continue;
                    }
                }
                _ => {}
            }
        }
        break;
    }
    let w_shape = graph.value_shape(cur);
    if !rounded_to_io && w_shape.dims.as_slice() == [grid.cols] && w_shape.dtype == io_dtype {
        // Keep only private broadcast/cast/offset helpers in `extra`.
        let extra_set: HashSet<NodeId> = extra.iter().copied().chain([u]).collect();
        extra.retain(|&nid| !index.escapes(graph.node(nid).results[0], &extra_set));
        Some((u, cur, weight_offset, node.results[0], extra))
    } else {
        None
    }
}

/// Recognizes plain HLO scaled dot-product attention `softmax(mask(softcap(scale * (Q @ K^T)))) @ V`
/// on any rank `>= 3` (`[..., S, D]`, flattening leading batch/head axes into `BH`; full, causal,
/// or sliding-window mask; optional tanh softcap; optional GQA K/V head repeat; arbitrary `value_dim`)
/// into `rime.attention(direction="forward")`.
fn try_recognize_attention(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    pv_dot_id: NodeId,
) -> Option<Replacement> {
    let pv = graph.node(pv_dot_id);
    let Op::Dot(pv_dims) = &pv.op else {
        return None;
    };
    if pv.operands.len() != 2 || pv.results.len() != 1 {
        return None;
    }
    let probs_val = pv.operands[0];
    let v_val_raw = pv.operands[1];
    let out_val = pv.results[0];
    // Prefill `rime.attention(direction="forward")` writes F32 `O` (`attention/mod.rs:369,990`).
    if graph.value_shape(out_val).dtype != Dtype::F32 {
        return None;
    }
    let v_shape_raw = graph.value_shape(v_val_raw);
    let probs_shape = graph.value_shape(probs_val);
    let rank = v_shape_raw.rank();
    if rank < 3 || probs_shape.rank() != rank {
        return None;
    }
    let batch_axes: Vec<usize> = (0..rank - 2).collect();
    if pv_dims.lhs_batch != batch_axes
        || pv_dims.rhs_batch != batch_axes
        || pv_dims.lhs_contract.as_slice() != [rank - 1]
        || pv_dims.rhs_contract.as_slice() != [rank - 2]
    {
        return None;
    }
    let mma_dtype = v_shape_raw.dtype.to_mma_dtype()?;
    if !matches!(mma_dtype, rime_ptx::codegen::ir::MmaDType::Bf16 | rime_ptx::codegen::ir::MmaDType::F16) {
        return None;
    }

    // `rime.attention` computes QK logits and softmax in F32, then narrows P to `v_shape_raw.dtype`
    // for tensor-core PV MMA. Require an explicit `Convert(F32 -> io_dtype)` (or F32 probs already
    // feeding narrow MMA is rejected so source rounding sites are preserved).
    if probs_shape.dtype != v_shape_raw.dtype {
        return None;
    }
    let (probs_cast_id, _) = index.producer_of(probs_val)?;
    if claimed.contains(&probs_cast_id) || !matches!(graph.node(probs_cast_id).op, Op::Convert) {
        return None;
    }
    let probs_f32 = graph.node(probs_cast_id).operands[0];
    if graph.value_shape(probs_f32).dtype != Dtype::F32 {
        return None;
    }
    let probs_cast = Some(probs_cast_id);
    let score_dims = &graph.value_shape(probs_f32).dims;
    if score_dims.len() != rank {
        return None;
    }
    let score_row_dims = &score_dims[..rank - 1];
    let score_cols = score_dims[rank - 1];

    // Match `probs_f32 = exp_scores / broadcast(sum_exp)` in F32 (axis-verified row broadcast!).
    let (div_id, _) = index.producer_of(probs_f32)?;
    if claimed.contains(&div_id) {
        return None;
    }
    let div = graph.node(div_id);
    if !matches!(div.op, Op::Binary(BinaryOp::Div)) || div.operands.len() != 2 {
        return None;
    }
    let exp_val = div.operands[0];
    if graph.value_shape(exp_val).dtype != Dtype::F32 {
        return None;
    }
    let (sum_bcast_nodes, sum_val) = unwrap_producer_broadcast_chain(
        graph,
        index,
        claimed,
        div.operands[1],
        score_row_dims,
        score_cols,
    )?;
    if graph.value_shape(sum_val).dtype != Dtype::F32 {
        return None;
    }
    let (sum_red_id, sum_in, _) = match_last_axis_sum(graph, index, claimed, sum_val)?;
    if sum_in != exp_val {
        return None;
    }

    // Match `exp_val = Exp(scores - broadcast(max_scores))` in F32 (axis-verified row broadcast!).
    let (exp_id, _) = index.producer_of(exp_val)?;
    if claimed.contains(&exp_id) || !matches!(graph.node(exp_id).op, Op::Unary(UnaryOp::Exp)) {
        return None;
    }
    let shifted_val = graph.node(exp_id).operands[0];
    if graph.value_shape(shifted_val).dtype != Dtype::F32 {
        return None;
    }
    let (sub_id, _) = index.producer_of(shifted_val)?;
    if claimed.contains(&sub_id) || !matches!(graph.node(sub_id).op, Op::Binary(BinaryOp::Sub)) {
        return None;
    }
    let scores_val = graph.node(sub_id).operands[0];
    if graph.value_shape(scores_val).dtype != Dtype::F32 {
        return None;
    }
    let (max_bcast_nodes, max_val) = unwrap_producer_broadcast_chain(
        graph,
        index,
        claimed,
        graph.node(sub_id).operands[1],
        score_row_dims,
        score_cols,
    )?;
    if graph.value_shape(max_val).dtype != Dtype::F32 {
        return None;
    }
    let (max_red_id, _) = index.producer_of(max_val)?;
    if claimed.contains(&max_red_id) {
        return None;
    }
    let max_red = graph.node(max_red_id);
    let Op::Reduce { dims: max_dims, kind: ReduceKind::Max } = &max_red.op else {
        return None;
    };
    if max_dims.as_slice() != [rank - 1] || max_red.operands.first() != Some(&scores_val) {
        return None;
    }

    // Match optional causal / sliding-window mask `Select(pred, unmasked_scores, -inf)`.
    let score_axes = ScoreAxes { q_axis: rank - 2, k_axis: rank - 1, dims: score_dims };
    let (unmasked_val, mask, mask_select_node, aux_mask_nodes) =
        match_attention_mask(graph, index, claimed, scores_val, score_axes);
    if graph.value_shape(unmasked_val).dtype != Dtype::F32 {
        return None;
    }

    // Match optional softcap `cap * tanh(pre_cap / cap)` (or `cap * tanh(pre_cap * (1/cap))`).
    let (pre_cap_val, softcap_val, softcap_nodes) =
        match_attention_softcap(graph, index, claimed, unmasked_val);
    if graph.value_shape(pre_cap_val).dtype != Dtype::F32 {
        return None;
    }

    // Match optional scalar `scale * (Q @ K^T)` or bare `Q @ K^T` (`scale = 1.0`).
    let (qk_val, scale_f64, scale_node) = match index.producer_of(pre_cap_val) {
        Some((sid, _))
            if !claimed.contains(&sid) && matches!(graph.node(sid).op, Op::Binary(BinaryOp::Mul)) =>
        {
            let sn = graph.node(sid);
            if let Some(c) = index.scalar_const(graph, sn.operands[1]).and_then(|c| c.as_f64()) {
                (sn.operands[0], c, Some(sid))
            } else if let Some(c) = index.scalar_const(graph, sn.operands[0]).and_then(|c| c.as_f64()) {
                (sn.operands[1], c, Some(sid))
            } else {
                (pre_cap_val, 1.0, None)
            }
        }
        _ => (pre_cap_val, 1.0, None),
    };
    if !scale_f64.is_finite() || scale_f64 <= 0.0 || graph.value_shape(qk_val).dtype != Dtype::F32 {
        return None;
    }

    // Match `qk_val = Dot(Q, K)` producing F32 logits (never dropping BF16/F16 QK rounding!).
    let (qk_dot_id, _) = index.producer_of(qk_val)?;
    if claimed.contains(&qk_dot_id) {
        return None;
    }
    let qk = graph.node(qk_dot_id);
    let Op::Dot(qk_dims) = &qk.op else {
        return None;
    };
    if qk.operands.len() != 2
        || qk_dims.lhs_batch != batch_axes
        || qk_dims.rhs_batch != batch_axes
        || qk_dims.lhs_contract.as_slice() != [rank - 1]
        || qk_dims.rhs_contract.as_slice() != [rank - 1]
    {
        return None;
    }
    let (q_val, k_val_raw) = (qk.operands[0], qk.operands[1]);
    let (q_shape, k_shape_raw) = (graph.value_shape(q_val), graph.value_shape(k_val_raw));
    if q_shape.dtype != v_shape_raw.dtype || k_shape_raw.dtype != v_shape_raw.dtype {
        return None;
    }
    if q_shape.rank() != rank || k_shape_raw.rank() != rank {
        return None;
    }
    let lead_dims = &q_shape.dims[..rank - 2];
    if &v_shape_raw.dims[..rank - 2] != lead_dims || &k_shape_raw.dims[..rank - 2] != lead_dims {
        return None;
    }
    let bh_q = lead_dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let seq_q = q_shape.dims[rank - 2];
    let seq_kv = k_shape_raw.dims[rank - 2];
    let head_dim = q_shape.dims[rank - 1];
    let value_dim = v_shape_raw.dims[rank - 1];
    if k_shape_raw.dims[rank - 1] != head_dim || v_shape_raw.dims[rank - 2] != seq_kv {
        return None;
    }

    // Unwrap matching GQA K/V head repeats by flattened leading prefix product (`bh_kv * g == bh_q`).
    let (k_val, v_val, bh_kv, gqa_ratio, gqa_aux_nodes) = match (
        unwrap_gqa_head_repeat(graph, index, claimed, k_val_raw, bh_q),
        unwrap_gqa_head_repeat(graph, index, claimed, v_val_raw, bh_q),
    ) {
        (Some((ks, bhk_kv, gk, kn)), Some((vs, bhv_kv, gv, vn)))
            if bhk_kv == bhv_kv
                && gk == gv
                && graph.value_shape(ks).dtype == q_shape.dtype
                && graph.value_shape(vs).dtype == q_shape.dtype =>
        {
            let mut aux = kn;
            aux.extend(vn);
            (ks, vs, bhk_kv, gk, aux)
        }
        _ => (k_val_raw, v_val_raw, bh_q, 1, Vec::new()),
    };

    let mut region: HashSet<NodeId> = [
        pv_dot_id, div_id, sum_red_id, exp_id, sub_id, max_red_id, qk_dot_id,
    ]
    .into_iter()
    .collect();
    region.extend(sum_bcast_nodes);
    region.extend(max_bcast_nodes);
    if let Some(c) = probs_cast {
        region.insert(c);
    }
    if let Some(m) = mask_select_node {
        region.insert(m);
    }
    region.extend(softcap_nodes);
    if let Some(s) = scale_node {
        region.insert(s);
    }
    // Absorb private mask / GQA repeat helpers only when they have no external users; shared
    // masks or K/V expansions stay alive in the graph.
    let mut aux_candidates: Vec<NodeId> = aux_mask_nodes;
    aux_candidates.extend(gqa_aux_nodes);
    let mut expanded = true;
    while expanded {
        expanded = false;
        for &aid in &aux_candidates {
            if !claimed.contains(&aid)
                && !region.contains(&aid)
                && graph.node(aid).results.iter().all(|&r| !index.escapes(r, &region))
            {
                region.insert(aid);
                expanded = true;
            }
        }
    }

    for &nid in &region {
        if claimed.contains(&nid) {
            return None;
        }
        let r = graph.node(nid).results[0];
        if r != out_val && index.escapes(r, &region) {
            return None;
        }
    }

    let req = AttentionPlanRequest {
        kind: AttentionScheduleKind::PrefillForward,
        dtype: mma_dtype,
        batch: u32::try_from(bh_kv).ok()?,
        seq_q: u32::try_from(seq_q).ok()?,
        seq_kv: u32::try_from(seq_kv).ok()?,
        num_q_heads: u32::try_from(gqa_ratio).ok()?,
        num_kv_heads: 1,
        head_dim: u32::try_from(head_dim).ok()?,
        value_dim: u32::try_from(value_dim).ok()?,
        page_size: 0,
        mask,
        softcap: softcap_val.is_some(),
        has_sinks: false,
        has_doc_ids: false,
        accurate: options.accurate,
        uses_pdl: false,
        keeps_probabilities: false,
        staged_key_bytes: 0,
        values_in_key: false,
        makes: GRADIENTS_MADE,
        split_grads: false,
        requested_block_q: 0,
        requested_block_kv: 0,
        requested_stages: 0,
        requested_splits: 0,
    };
    if derive_attention_plan(req, target).is_err() {
        return None;
    }

    let mut replaced_nodes: Vec<NodeId> = region.into_iter().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    let scores_bytes = bh_q.saturating_mul(seq_q).saturating_mul(seq_kv).saturating_mul(4);
    let bw = crate::dram_bytes_per_sec(target);
    let estimated_saved_seconds = (2.0 * scores_bytes as f64) / bw;

    let mut attrs = vec![
        ("direction".to_owned(), AttrVal::Str("forward".to_owned())),
        (
            "mask".to_owned(),
            AttrVal::Str(match mask {
                AttentionMask::Full => "full",
                AttentionMask::Causal => "causal",
                AttentionMask::SlidingWindow { .. } => "sliding_window",
            }
            .to_owned()),
        ),
        ("scale".to_owned(), AttrVal::F64(scale_f64)),
        ("head_dim".to_owned(), AttrVal::I64(head_dim as i64)),
        ("accurate".to_owned(), AttrVal::Bool(options.accurate)),
    ];
    if let AttentionMask::SlidingWindow { window_size } = mask {
        attrs.push(("window_size".to_owned(), AttrVal::I64(i64::from(window_size))));
    }
    if gqa_ratio > 1 {
        attrs.push(("gqa_ratio".to_owned(), AttrVal::I64(gqa_ratio as i64)));
    }
    if let Some(cap) = softcap_val {
        attrs.push(("softcap".to_owned(), AttrVal::Bool(true)));
        attrs.push(("softcap_val".to_owned(), AttrVal::F64(cap)));
    }

    let visible_pairs: u64 = match mask {
        AttentionMask::Full => seq_q.saturating_mul(seq_kv),
        AttentionMask::Causal => {
            let shift = seq_kv.saturating_sub(seq_q);
            (0..seq_q).map(|q| seq_kv.min(q + 1 + shift)).sum()
        }
        AttentionMask::SlidingWindow { window_size } => {
            let shift = seq_kv.saturating_sub(seq_q);
            let win = u64::from(window_size);
            (0..seq_q)
                .map(|q| {
                    let hi = seq_kv.min(q + 1 + shift);
                    let lo = (q + 1 + shift).saturating_sub(win);
                    hi.saturating_sub(lo)
                })
                .sum()
        }
    };
    let attn_flops = 2.0 * (bh_q as f64) * (visible_pairs as f64) * ((head_dim + value_dim) as f64);

    Some(Replacement {
        anchor: pv_dot_id,
        replaced_nodes,
        composite_name: "rime.attention".to_owned(),
        attrs,
        operands: vec![
            SlotShape::bound(q_val, q_shape.dtype, vec![bh_q, seq_q, head_dim]),
            SlotShape::bound(k_val, q_shape.dtype, vec![bh_kv, seq_kv, head_dim]),
            SlotShape::bound(v_val, q_shape.dtype, vec![bh_kv, seq_kv, value_dim]),
        ],
        results: vec![
            SlotShape::bound(out_val, graph.value_shape(out_val).dtype, vec![bh_q, seq_q, value_dim]),
            SlotShape::auxiliary(Dtype::F32, vec![bh_q, seq_q]),
            SlotShape::auxiliary(Dtype::F32, vec![bh_q, seq_q]),
        ],
        estimated_saved_seconds,
        model_flops: attn_flops,
        hardware_flops: attn_flops,
    })
}

fn is_neg_inf(graph: &Graph, index: &GraphIndex, v: ValueId) -> bool {
    index
        .scalar_const(graph, v)
        .and_then(|c| c.as_f64())
        .is_some_and(|x| x.is_infinite() && x < 0.0)
}

/// Returns whether `dtype` represents every integer coordinate in `0..len` (and signed
/// differences when `requires_signed_diff` is true) without rounding or wraparound.
fn is_exact_coord_dtype(dtype: Dtype, len: u64, requires_signed_diff: bool) -> bool {
    match dtype {
        Dtype::S32 => {
            if requires_signed_diff {
                len <= (i32::MAX as u64) / 2
            } else {
                len <= i32::MAX as u64
            }
        }
        Dtype::S64 => {
            if requires_signed_diff {
                len <= (i64::MAX as u64) / 2
            } else {
                len <= i64::MAX as u64
            }
        }
        Dtype::U32 => !requires_signed_diff && len <= u32::MAX as u64,
        Dtype::U64 => !requires_signed_diff,
        Dtype::F32 => len <= (1u64 << 24),
        Dtype::F64 => len <= (1u64 << 53),
        // Narrow floats (BF16/F16/F8) and 8-bit ints lose precision or wrap on sequence indices.
        _ => false,
    }
}

/// Checks whether `v` represents the exact monotonic coordinate `0..score_dims[target_axis]` along
/// `target_axis` of `score_dims`, proven strictly from `Op::Iota` through axis-preserving
/// `Broadcast`/`Reshape` steps with exact coordinate arithmetic (`is_exact_coord_dtype`).
fn trace_axis_iota(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut v: ValueId,
    target_axis: usize,
    score_dims: &[u64],
    requires_signed_diff: bool,
) -> Option<Vec<NodeId>> {
    let want_len = *score_dims.get(target_axis)?;
    let v_shape = graph.value_shape(v);
    if v_shape.dims != score_dims || !is_exact_coord_dtype(v_shape.dtype, want_len, requires_signed_diff) {
        return None;
    }
    let mut cur_axis = target_axis;
    let mut nodes = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(v) {
        let (nid, _) = index.producer_of(v)?;
        if claimed.contains(&nid) {
            return None;
        }
        let node = graph.node(nid);
        match &node.op {
            Op::Iota { dim } => {
                let sh = graph.value_shape(v);
                if *dim == cur_axis
                    && sh.dims.get(*dim) == Some(&want_len)
                    && is_exact_coord_dtype(sh.dtype, want_len, requires_signed_diff)
                {
                    nodes.push(nid);
                    return Some(nodes);
                }
                return None;
            }
            Op::Broadcast { dims } => {
                let src = *node.operands.first()?;
                let src_axis = dims.iter().position(|&d| d == cur_axis)?;
                if graph.value_shape(src).dims.get(src_axis) != Some(&want_len) {
                    return None;
                }
                nodes.push(nid);
                cur_axis = src_axis;
                v = src;
            }
            Op::Reshape => {
                let src = *node.operands.first()?;
                let src_dims = &graph.value_shape(src).dims;
                let dst_dims = &graph.value_shape(v).dims;
                // Only unwrap pure unit-dim reshapes where `want_len` is the sole non-unit dim.
                if dst_dims.get(cur_axis) != Some(&want_len)
                    || dst_dims.iter().enumerate().any(|(i, &d)| i != cur_axis && d != 1)
                {
                    return None;
                }
                let non_unit: Vec<usize> = src_dims
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &d)| (d != 1).then_some(i))
                    .collect();
                if non_unit.len() != 1 || src_dims[non_unit[0]] != want_len {
                    return None;
                }
                nodes.push(nid);
                cur_axis = non_unit[0];
                v = src;
            }
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy)]
struct ScoreAxes<'a> {
    q_axis: usize,
    k_axis: usize,
    dims: &'a [u64],
}

fn match_causal_cmp(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    pred: ValueId,
    axes: ScoreAxes<'_>,
    negated: bool,
) -> Option<Vec<NodeId>> {
    let (nid, _) = index.producer_of(pred)?;
    if claimed.contains(&nid) {
        return None;
    }
    let node = graph.node(nid);
    if let Op::Unary(UnaryOp::Not) = &node.op {
        let mut ns = match_causal_cmp(graph, index, claimed, node.operands[0], axes, !negated)?;
        ns.push(nid);
        return Some(ns);
    }
    let Op::Compare(cmp) = &node.op else {
        return None;
    };
    let (lhs, rhs) = (node.operands[0], node.operands[1]);
    let effective = if negated {
        match cmp {
            CompareOp::Ge => CompareOp::Lt,
            CompareOp::Le => CompareOp::Gt,
            CompareOp::Gt => CompareOp::Le,
            CompareOp::Lt => CompareOp::Ge,
            other => *other,
        }
    } else {
        *cmp
    };
    // Valid causal keep predicate: `q >= k` or `k <= q` (no subtraction -> unsigned OK).
    let (q_cand, k_cand) = match effective {
        CompareOp::Ge => (lhs, rhs),
        CompareOp::Le => (rhs, lhs),
        _ => return None,
    };
    let mut ns = trace_axis_iota(graph, index, claimed, q_cand, axes.q_axis, axes.dims, false)?;
    ns.extend(trace_axis_iota(graph, index, claimed, k_cand, axes.k_axis, axes.dims, false)?);
    ns.push(nid);
    Some(ns)
}

fn match_window_cmp(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    pred: ValueId,
    axes: ScoreAxes<'_>,
) -> Option<(u32, Vec<NodeId>)> {
    let (nid, _) = index.producer_of(pred)?;
    if claimed.contains(&nid) {
        return None;
    }
    let Op::Compare(cmp) = &graph.node(nid).op else {
        return None;
    };
    let (lhs, rhs) = (graph.node(nid).operands[0], graph.node(nid).operands[1]);

    // Form 1: `(q - k) < W` or `(q - k) <= W - 1` (requires non-wrapping signed/exact subtraction!)
    let try_q_minus_k = |diff_v: ValueId, bound_v: ValueId, strict: bool| -> Option<(u32, Vec<NodeId>)> {
        let (sub_id, _) = index.producer_of(diff_v)?;
        if claimed.contains(&sub_id) || !matches!(graph.node(sub_id).op, Op::Binary(BinaryOp::Sub)) {
            return None;
        }
        let sn = graph.node(sub_id);
        let mut ns = trace_axis_iota(graph, index, claimed, sn.operands[0], axes.q_axis, axes.dims, true)?;
        ns.extend(trace_axis_iota(graph, index, claimed, sn.operands[1], axes.k_axis, axes.dims, true)?);
        let raw = index.scalar_const(graph, bound_v)?.as_f64()?;
        if !raw.is_finite() || raw.fract() != 0.0 || raw < 0.0 {
            return None;
        }
        let w = if strict { raw as i64 } else { (raw as i64) + 1 };
        let w_u32 = u32::try_from(w).ok().filter(|&v| v >= 1)?;
        if !is_exact_coord_dtype(graph.value_shape(diff_v).dtype, u64::from(w_u32), true) {
            return None;
        }
        ns.push(sub_id);
        ns.push(nid);
        Some((w_u32, ns))
    };

    // Form 2: `k > (q - W)` or `k >= (q - (W - 1))` (requires non-wrapping signed/exact subtraction!)
    let try_k_vs_q_sub = |k_v: ValueId, q_sub_v: ValueId, strict: bool| -> Option<(u32, Vec<NodeId>)> {
        let mut ns = trace_axis_iota(graph, index, claimed, k_v, axes.k_axis, axes.dims, true)?;
        let (sub_id, _) = index.producer_of(q_sub_v)?;
        if claimed.contains(&sub_id) || !matches!(graph.node(sub_id).op, Op::Binary(BinaryOp::Sub)) {
            return None;
        }
        let sn = graph.node(sub_id);
        ns.extend(trace_axis_iota(graph, index, claimed, sn.operands[0], axes.q_axis, axes.dims, true)?);
        let raw = index.scalar_const(graph, sn.operands[1])?.as_f64()?;
        if !raw.is_finite() || raw.fract() != 0.0 || raw < 0.0 {
            return None;
        }
        let w = if strict { raw as i64 } else { (raw as i64) + 1 };
        let w_u32 = u32::try_from(w).ok().filter(|&v| v >= 1)?;
        if !is_exact_coord_dtype(graph.value_shape(q_sub_v).dtype, u64::from(w_u32), true) {
            return None;
        }
        ns.push(sub_id);
        ns.push(nid);
        Some((w_u32, ns))
    };

    match cmp {
        CompareOp::Lt => try_q_minus_k(lhs, rhs, true).or_else(|| try_k_vs_q_sub(rhs, lhs, true)),
        CompareOp::Le => try_q_minus_k(lhs, rhs, false).or_else(|| try_k_vs_q_sub(rhs, lhs, false)),
        CompareOp::Gt => try_q_minus_k(rhs, lhs, true).or_else(|| try_k_vs_q_sub(lhs, rhs, true)),
        CompareOp::Ge => try_q_minus_k(rhs, lhs, false).or_else(|| try_k_vs_q_sub(lhs, rhs, false)),
        _ => None,
    }
}

fn match_attention_mask(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    scores_val: ValueId,
    axes: ScoreAxes<'_>,
) -> (ValueId, AttentionMask, Option<NodeId>, Vec<NodeId>) {
    let Some((sel_id, _)) = index.producer_of(scores_val) else {
        return (scores_val, AttentionMask::Full, None, Vec::new());
    };
    if claimed.contains(&sel_id) || !matches!(graph.node(sel_id).op, Op::Select) {
        return (scores_val, AttentionMask::Full, None, Vec::new());
    }
    let sel = graph.node(sel_id);
    let (pred, t_val, f_val) = (sel.operands[0], sel.operands[1], sel.operands[2]);
    let (inner, negated) = if is_neg_inf(graph, index, f_val) {
        (t_val, false)
    } else if is_neg_inf(graph, index, t_val) {
        (f_val, true)
    } else {
        return (scores_val, AttentionMask::Full, None, Vec::new());
    };

    // Check sliding window (`And(causal, window)` when `!negated`).
    if !negated
        && let Some((and_id, _)) = index.producer_of(pred)
        && !claimed.contains(&and_id)
        && matches!(graph.node(and_id).op, Op::Binary(BinaryOp::And))
    {
        let an = graph.node(and_id);
        let pairs = [(an.operands[0], an.operands[1]), (an.operands[1], an.operands[0])];
        for (c_op, w_op) in pairs {
            if let Some(mut c_nodes) =
                match_causal_cmp(graph, index, claimed, c_op, axes, false)
                && let Some((w, w_nodes)) =
                    match_window_cmp(graph, index, claimed, w_op, axes)
            {
                c_nodes.extend(w_nodes);
                c_nodes.push(and_id);
                return (inner, AttentionMask::SlidingWindow { window_size: w }, Some(sel_id), c_nodes);
            }
        }
    }

    if let Some(c_nodes) = match_causal_cmp(graph, index, claimed, pred, axes, negated) {
        return (inner, AttentionMask::Causal, Some(sel_id), c_nodes);
    }

    (scores_val, AttentionMask::Full, None, Vec::new())
}

/// Recognizes `cap * tanh(scores / cap)` or `cap * tanh(scores * (1 / cap))`.
fn match_attention_softcap(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> (ValueId, Option<f64>, Vec<NodeId>) {
    let Some((mul_id, _)) = index.producer_of(val) else {
        return (val, None, Vec::new());
    };
    if claimed.contains(&mul_id) || !matches!(graph.node(mul_id).op, Op::Binary(BinaryOp::Mul)) {
        return (val, None, Vec::new());
    }
    let mul = graph.node(mul_id);
    let Some((tanh_v, cap)) = (if let Some(c) = index.scalar_const(graph, mul.operands[1]).and_then(|c| c.as_f64()) {
        Some((mul.operands[0], c))
    } else {
        index.scalar_const(graph, mul.operands[0]).and_then(|c| c.as_f64()).map(|c| (mul.operands[1], c))
    }) else {
        return (val, None, Vec::new());
    };
    if !cap.is_finite() || cap <= 0.0 {
        return (val, None, Vec::new());
    }
    let Some((tanh_id, _)) = index.producer_of(tanh_v) else {
        return (val, None, Vec::new());
    };
    if claimed.contains(&tanh_id) || !matches!(graph.node(tanh_id).op, Op::Unary(UnaryOp::Tanh)) {
        return (val, None, Vec::new());
    }
    let scaled_v = graph.node(tanh_id).operands[0];
    let Some((div_id, pre_cap, inner_cap)) = match_row_div(graph, index, claimed, scaled_v) else {
        return (val, None, Vec::new());
    };
    if ((inner_cap - cap) / cap).abs() > 1e-5 {
        return (val, None, Vec::new());
    }
    (pre_cap, Some(cap), vec![div_id, tanh_id, mul_id])
}

/// Unwraps canonical JAX/XLA GQA head expansion by flattened leading prefix product:
/// `[...prefix, S, D]` -> (optional `Reshape([...prefix, 1, S, D])`) -> `Broadcast([...prefix, G, S, D])`
/// -> `Reshape([...lead, S, D])` where `prod(prefix) * G == bh_q` and `G > 1`.
fn unwrap_gqa_head_repeat(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    bh_q: u64,
) -> Option<(ValueId, u64, u64, Vec<NodeId>)> {
    let (resh_id, _) = index.producer_of(v)?;
    if claimed.contains(&resh_id) || !matches!(graph.node(resh_id).op, Op::Reshape) {
        return None;
    }
    let mid = graph.node(resh_id).operands[0];
    let (bcast_id, _) = index.producer_of(mid)?;
    if claimed.contains(&bcast_id) {
        return None;
    }
    let Op::Broadcast { dims: bdims } = &graph.node(bcast_id).op else {
        return None;
    };
    let mid_dims = &graph.value_shape(mid).dims;
    let bsrc = graph.node(bcast_id).operands[0];
    let bsrc_dims = &graph.value_shape(bsrc).dims;
    let out_dims = &graph.value_shape(v).dims;
    let rank = out_dims.len();
    let mid_rank = mid_dims.len();
    if rank < 3 || mid_rank < 4 {
        return None;
    }
    let seq = out_dims[rank - 2];
    let dim = out_dims[rank - 1];
    if mid_dims[mid_rank - 2] != seq || mid_dims[mid_rank - 1] != dim {
        return None;
    }
    let g_axis = mid_rank - 3;
    let g = mid_dims[g_axis];
    let bh_kv = mid_dims[..g_axis].iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if g <= 1 || bh_kv == 0 || bh_kv.checked_mul(g) != Some(bh_q) {
        return None;
    }

    // Verify EVERY non-`g_axis` dimension matches `mid_dims` verbatim (never unwrap a broadcast
    // that also expands batch, seq, or head_dim!).
    let non_group_extents_match = |bdims: &[usize], src_dims: &[u64]| -> bool {
        bdims
            .iter()
            .enumerate()
            .all(|(sa, &da)| da == g_axis || src_dims.get(sa) == mid_dims.get(da))
    };

    // Either `bsrc` omits `g_axis` (`dims` skips `g_axis`), or `bsrc` has a unit dim at `g_axis`
    // produced by a unit-inserting `Reshape`.
    let mut aux = vec![bcast_id, resh_id];
    let want_skip: Vec<usize> = (0..mid_dims.len()).filter(|&a| a != g_axis).collect();
    if bdims.as_slice() == want_skip.as_slice() && non_group_extents_match(bdims, bsrc_dims) {
        return Some((bsrc, bh_kv, g, aux));
    }
    let want_all: Vec<usize> = (0..mid_dims.len()).collect();
    if bdims.as_slice() == want_all.as_slice()
        && bsrc_dims.get(g_axis) == Some(&1)
        && non_group_extents_match(bdims, bsrc_dims)
    {
        if let Some((ur_id, _)) = index.producer_of(bsrc)
            && !claimed.contains(&ur_id)
            && matches!(graph.node(ur_id).op, Op::Reshape)
        {
            let orig = graph.node(ur_id).operands[0];
            if graph.value_shape(orig).num_elements() == graph.value_shape(bsrc).num_elements() {
                aux.push(ur_id);
                return Some((orig, bh_kv, g, aux));
            }
        }
        return Some((bsrc, bh_kv, g, aux));
    }
    None
}

/// Computes a memoized DAG table marking every `S32` value provably `>= 0` across all elements
/// in one topological pass over `graph.nodes` (no depth cap; `Clamp(lo, x, hi)` requires BOTH
/// `lo >= 0` and `hi >= 0` because `min(max(x, lo), hi)` returns `hi` when `hi < lo`).
fn compute_nonneg_s32(graph: &Graph) -> Vec<bool> {
    let mut nonneg = vec![false; graph.values.len()];
    for node in &graph.nodes {
        for (slot, &res) in node.results.iter().enumerate() {
            let sh = graph.value_shape(res);
            if sh.dtype != Dtype::S32 {
                continue;
            }
            let ok = match &node.op {
                Op::Constant(c) => c.as_i64().is_some_and(|v| v >= 0),
                Op::Iota { dim } => sh
                    .dims
                    .get(*dim)
                    .is_some_and(|&ext| ext <= (i32::MAX as u64) + 1),
                Op::Reshape
                | Op::Broadcast { .. }
                | Op::Transpose { .. }
                | Op::Slice { .. }
                | Op::Bitcast => node
                    .operands
                    .first()
                    .is_some_and(|&src| nonneg[src.0 as usize]),
                Op::Convert => node.operands.first().is_some_and(|&src| {
                    matches!(graph.value_shape(src).dtype, Dtype::Pred | Dtype::U8)
                        || nonneg[src.0 as usize]
                }),
                Op::Concatenate { .. } => node.operands.iter().all(|&op| {
                    graph.value_shape(op).num_elements() == Some(0) || nonneg[op.0 as usize]
                }),
                Op::Select => {
                    node.operands.len() == 3
                        && nonneg[node.operands[1].0 as usize]
                        && nonneg[node.operands[2].0 as usize]
                }
                Op::Gather(_) => node
                    .operands
                    .first()
                    .is_some_and(|&data| nonneg[data.0 as usize]),
                Op::Binary(BinaryOp::Max | BinaryOp::And) => {
                    node.operands.len() == 2
                        && (nonneg[node.operands[0].0 as usize]
                            || nonneg[node.operands[1].0 as usize])
                }
                Op::Binary(BinaryOp::Min | BinaryOp::Or | BinaryOp::Xor) => {
                    node.operands.len() == 2
                        && nonneg[node.operands[0].0 as usize]
                        && nonneg[node.operands[1].0 as usize]
                }
                Op::Clamp => {
                    node.operands.len() == 3
                        && nonneg[node.operands[0].0 as usize]
                        && nonneg[node.operands[2].0 as usize]
                }
                // StableHLO/HLO `sort` permutes each operand independently into its matching result slot.
                Op::Opaque { opcode } if opcode == "sort" => node
                    .operands
                    .get(slot)
                    .is_some_and(|&src| nonneg[src.0 as usize]),
                _ => false,
            };
            nonneg[res.0 as usize] = ok;
        }
    }
    nonneg
}

/// Strips element-count-preserving `Op::Reshape` chains to find a value's canonical row-major root.
fn canonical_index_root(graph: &Graph, index: &GraphIndex, mut val: ValueId) -> ValueId {
    let want_elems = graph.value_shape(val).num_elements();
    while let Some((nid, _)) = index.producer_of(val) {
        let node = graph.node(nid);
        if matches!(node.op, Op::Reshape)
            && node.operands.len() == 1
            && graph.value_shape(node.operands[0]).num_elements() == want_elems
        {
            val = node.operands[0];
        } else {
            break;
        }
    }
    val
}

/// Unwraps a strict trailing-feature-axis broadcast from `full_dims` (`[prefix..., routes, cols]`)
/// down to a `[prefix..., routes]` (`tk_elems`-element) tensor in exact row-major `(token, route)`
/// order. Rejects any broadcast that maps into the trailing feature axis (e.g. `dims = [0, 2]`),
/// transposes axes, or stretches a route/token axis.
fn unwrap_feature_broadcast(
    graph: &Graph,
    index: &GraphIndex,
    val: ValueId,
    full_dims: &[u64],
    tk_elems: u64,
) -> Option<(ValueId, Vec<NodeId>)> {
    if graph.value_shape(val).dims.as_slice() != full_dims || full_dims.len() < 2 {
        return None;
    }
    let rank = full_dims.len();
    let prefix_dims = &full_dims[..rank - 1];
    let (nid, _) = index.producer_of(val)?;
    let Op::Broadcast { dims: bdims } = &graph.node(nid).op else {
        return None;
    };
    let mut aux = vec![nid];
    let mut src = graph.node(nid).operands[0];
    let src_dims = &graph.value_shape(src).dims;
    let want_prefix: Vec<usize> = (0..rank - 1).collect();
    if bdims.as_slice() == want_prefix.as_slice() && src_dims.as_slice() == prefix_dims {
        return (graph.value_shape(src).num_elements() == Some(tk_elems)).then_some((src, aux));
    }
    let want_all: Vec<usize> = (0..rank).collect();
    if bdims.as_slice() == want_all.as_slice()
        && src_dims.len() == rank
        && &src_dims[..rank - 1] == prefix_dims
        && src_dims[rank - 1] == 1
    {
        if let Some((rnid, _)) = index.producer_of(src)
            && matches!(graph.node(rnid).op, Op::Reshape)
            && graph.value_shape(graph.node(rnid).operands[0]).num_elements() == Some(tk_elems)
        {
            aux.push(rnid);
            src = graph.node(rnid).operands[0];
        }
        return (graph.value_shape(src).num_elements() == Some(tk_elems)).then_some((src, aux));
    }
    None
}

fn is_splat_zero(graph: &Graph, index: &GraphIndex, mut cur: ValueId, aux: &mut Vec<NodeId>) -> bool {
    while let Some((nid, _)) = index.producer_of(cur) {
        let node = graph.node(nid);
        match &node.op {
            Op::Constant(c) => {
                if c.as_f64() == Some(0.0) {
                    aux.push(nid);
                    return true;
                }
                return false;
            }
            Op::Broadcast { .. } | Op::Reshape | Op::Convert if node.operands.len() == 1 => {
                aux.push(nid);
                cur = node.operands[0];
            }
            _ => return false,
        }
    }
    false
}

/// Checks whether `val` is a `Compare` matching `idx` against an integer splat constant `bound`,
/// returning `(idx_val, normalized_op, bound_i64, unsigned_bitcast, helper_nodes)` where
/// `normalized_op` is oriented as `idx <op> bound`. When `full_dims` is `Some(dims)`, requires
/// `idx` to arrive via a strict [`unwrap_feature_broadcast`] from `dims` (`tk_elems`); when
/// `None`, requires `idx` to already have `tk_elems` elements with zero broadcasts.
fn match_index_compare(
    graph: &Graph,
    index: &GraphIndex,
    val: ValueId,
    full_dims: Option<&[u64]>,
    tk_elems: u64,
) -> Option<(ValueId, CompareOp, i64, bool, Vec<NodeId>)> {
    let (nid, _) = index.producer_of(val)?;
    let Op::Compare(cmp) = graph.node(nid).op else {
        return None;
    };
    let node = graph.node(nid);
    let (lhs, rhs) = (node.operands[0], node.operands[1]);
    let mut aux = vec![nid];
    let read_const = |mut cur: ValueId, aux: &mut Vec<NodeId>| -> Option<i64> {
        while let Some((cnid, _)) = index.producer_of(cur) {
            match &graph.node(cnid).op {
                Op::Constant(c) => {
                    aux.push(cnid);
                    return c.as_i64();
                }
                Op::Broadcast { .. } | Op::Reshape => {
                    aux.push(cnid);
                    cur = graph.node(cnid).operands[0];
                }
                _ => return None,
            }
        }
        None
    };
    let unwrap_idx = |v: ValueId, aux: &mut Vec<NodeId>| -> Option<(ValueId, bool)> {
        let mut cur = v;
        let mut unsigned_bitcast = false;
        let strip_u32_bitcast = |cur: &mut ValueId, unsigned: &mut bool, aux: &mut Vec<NodeId>| {
            if !*unsigned
                && let Some((inid, _)) = index.producer_of(*cur)
                && matches!(graph.node(inid).op, Op::Bitcast)
                && graph.value_shape(*cur).dtype == Dtype::U32
                && graph.value_shape(graph.node(inid).operands[0]).dtype == Dtype::S32
            {
                aux.push(inid);
                *cur = graph.node(inid).operands[0];
                *unsigned = true;
            }
        };
        strip_u32_bitcast(&mut cur, &mut unsigned_bitcast, aux);
        if let Some(dims) = full_dims {
            let (base, b_aux) = unwrap_feature_broadcast(graph, index, cur, dims, tk_elems)?;
            aux.extend(b_aux);
            cur = base;
            strip_u32_bitcast(&mut cur, &mut unsigned_bitcast, aux);
        }
        while let Some((inid, _)) = index.producer_of(cur) {
            if matches!(graph.node(inid).op, Op::Reshape)
                && graph.value_shape(graph.node(inid).operands[0]).num_elements() == Some(tk_elems)
            {
                aux.push(inid);
                cur = graph.node(inid).operands[0];
                strip_u32_bitcast(&mut cur, &mut unsigned_bitcast, aux);
            } else {
                break;
            }
        }
        (graph.value_shape(cur).dtype == Dtype::S32
            && graph.value_shape(cur).num_elements() == Some(tk_elems))
            .then_some((cur, unsigned_bitcast))
    };
    if let Some(c) = read_const(rhs, &mut aux) {
        let (idx_v, u_cast) = unwrap_idx(lhs, &mut aux)?;
        return Some((idx_v, cmp, c, u_cast, aux));
    }
    aux.truncate(1);
    if let Some(c) = read_const(lhs, &mut aux) {
        let flipped = match cmp {
            CompareOp::Lt => CompareOp::Gt,
            CompareOp::Le => CompareOp::Ge,
            CompareOp::Gt => CompareOp::Lt,
            CompareOp::Ge => CompareOp::Le,
            CompareOp::Eq => CompareOp::Eq,
            CompareOp::Ne => CompareOp::Ne,
        };
        let (idx_v, u_cast) = unwrap_idx(rhs, &mut aux)?;
        return Some((idx_v, flipped, c, u_cast, aux));
    }
    None
}

/// Proves that an `F32` route weight tensor `w_val` (`tk_elems` elements) is strictly finite
/// (zero or finite constant) on every out-of-bounds route (`idx < 0 || idx >= src_rows`), so
/// skipping invalid routes in `rime.gather_row` preserves exact IEEE `0.0 * w == 0.0` semantics
/// even when in-bounds or unconstrained inputs contain `NaN`/`Inf`:
/// - a finite splat constant,
/// - `Select(in_bounds(table, src_rows), w_raw, finite_const)` (or inverted), or
/// - `Gather(Concatenate([w_src, finite_pad]), table)` with `w_src.dims == [src_rows]` and
///   `nonneg_s32[table]` (the exact MoE `jnp.append(weights, 0.0)[table]` pattern).
#[allow(clippy::too_many_arguments)]
fn weight_finite_on_invalid(
    graph: &Graph,
    index: &GraphIndex,
    nonneg_s32: &[bool],
    w_val: ValueId,
    src_rows: i64,
    gather_idx: ValueId,
    tk_elems: u64,
) -> bool {
    let is_finite_splat = |v: ValueId| -> bool {
        index
            .scalar_const(graph, v)
            .and_then(ScalarConst::as_f64)
            .is_some_and(f64::is_finite)
    };
    if is_finite_splat(w_val) {
        return true;
    }
    let cur = canonical_index_root(graph, index, w_val);
    let Some((nid, _)) = index.producer_of(cur) else {
        return false;
    };
    let want_root = canonical_index_root(graph, index, gather_idx);
    match &graph.node(nid).op {
        Op::Select => {
            let sel = graph.node(nid);
            let (pred_v, yes_v, no_v) = (sel.operands[0], sel.operands[1], sel.operands[2]);
            let expect_inv = if is_finite_splat(no_v) {
                false
            } else if is_finite_splat(yes_v) {
                true
            } else {
                return false;
            };
            let mut p_cur = pred_v;
            let mut inv = false;
            while let Some((pnid, _)) = index.producer_of(p_cur) {
                match &graph.node(pnid).op {
                    Op::Unary(UnaryOp::Not) => {
                        p_cur = graph.node(pnid).operands[0];
                        inv = !inv;
                    }
                    Op::Reshape
                        if graph.value_shape(graph.node(pnid).operands[0]).num_elements()
                            == Some(tk_elems) =>
                    {
                        p_cur = graph.node(pnid).operands[0];
                    }
                    _ => break,
                }
            }
            match_bounds_pred_inner(graph, index, nonneg_s32, p_cur, None, src_rows, want_root, tk_elems, inv)
                .is_some_and(|(is_inv, _)| is_inv == expect_inv)
        }
        Op::Gather(g) => {
            let node = graph.node(nid);
            let (data_v, starts_v) = (node.operands[0], node.operands[1]);
            let data_sh = graph.value_shape(data_v);
            let starts_sh = graph.value_shape(starts_v);
            let iv_ok = g.index_vector_dim == starts_sh.rank()
                || starts_sh.dims.get(g.index_vector_dim).copied() == Some(1);
            if data_sh.rank() != 1
                || starts_sh.dtype != Dtype::S32
                || starts_sh.num_elements() != Some(tk_elems)
                || !iv_ok
                || g.slice_sizes.as_slice() != [1]
                || g.collapsed_slice_dims.as_slice() != [0]
                || g.start_index_map.as_slice() != [0]
                || !g.offset_dims.is_empty()
                || canonical_index_root(graph, index, starts_v) != want_root
                || !nonneg_s32[starts_v.0 as usize]
            {
                return false;
            }
            let Some((cat_id, _)) = index.producer_of(data_v) else {
                return false;
            };
            let Op::Concatenate { dim: 0 } = graph.node(cat_id).op else {
                return false;
            };
            let cat = graph.node(cat_id);
            let Ok(src_rows_u64) = u64::try_from(src_rows) else {
                return false;
            };
            cat.operands.len() == 2
                && graph.value_shape(cat.operands[0]).dims.as_slice() == [src_rows_u64]
                && graph
                    .value_shape(cat.operands[1])
                    .dims
                    .as_slice()
                    .first()
                    .is_some_and(|&n| n > 0)
                && graph.value_shape(cat.operands[1]).rank() == 1
                && is_finite_splat(cat.operands[1])
        }
        _ => false,
    }
}

/// Shared predicate matcher on `cur` (either at `full_dims` `[prefix..., routes, cols]` when
/// `full_dims.is_some()` or already at `[prefix..., routes]` `tk_elems` when `None`), returning
/// `(inverted, helper_nodes)`.
#[allow(clippy::too_many_arguments)]
fn match_bounds_pred_inner(
    graph: &Graph,
    index: &GraphIndex,
    nonneg_s32: &[bool],
    cur: ValueId,
    full_dims: Option<&[u64]>,
    src_rows: i64,
    want_root: ValueId,
    tk_elems: u64,
    inverted: bool,
) -> Option<(bool, Vec<NodeId>)> {
    let is_same_idx = |v: ValueId| -> bool {
        graph.value_shape(v).dtype == Dtype::S32
            && graph.value_shape(v).num_elements() == Some(tk_elems)
            && canonical_index_root(graph, index, v) == want_root
    };
    let is_ge_zero = |cmp: CompareOp, c: i64| -> bool {
        (cmp == CompareOp::Ge && c == 0) || (cmp == CompareOp::Gt && c == -1)
    };
    let is_lt_rows = |cmp: CompareOp, c: i64| -> bool {
        (cmp == CompareOp::Lt && c == src_rows) || (cmp == CompareOp::Le && c == src_rows - 1)
    };
    let is_lt_zero = |cmp: CompareOp, c: i64| -> bool {
        (cmp == CompareOp::Lt && c == 0) || (cmp == CompareOp::Le && c == -1)
    };
    let is_ge_rows = |cmp: CompareOp, c: i64| -> bool {
        (cmp == CompareOp::Ge && c == src_rows) || (cmp == CompareOp::Gt && c == src_rows - 1)
    };
    let match_arm_compare = |arm: ValueId| -> Option<(ValueId, CompareOp, i64, bool, Vec<NodeId>)> {
        if let Some(dims) = full_dims {
            if let Some((base, mut b_aux)) = unwrap_feature_broadcast(graph, index, arm, dims, tk_elems) {
                let (iv, cmp, c, u, c_aux) = match_index_compare(graph, index, base, None, tk_elems)?;
                b_aux.extend(c_aux);
                return Some((iv, cmp, c, u, b_aux));
            }
            match_index_compare(graph, index, arm, Some(dims), tk_elems)
        } else {
            match_index_compare(graph, index, arm, None, tk_elems)
        }
    };
    let (nid, _) = index.producer_of(cur)?;
    match &graph.node(nid).op {
        Op::Compare(_) => {
            let (idx_v, cmp, c, u_cast, c_aux) = match_index_compare(graph, index, cur, full_dims, tk_elems)?;
            if !is_same_idx(idx_v) {
                return None;
            }
            if u_cast {
                if src_rows <= i64::from(i32::MAX) && is_lt_rows(cmp, c) {
                    return Some((inverted, c_aux));
                }
                if src_rows <= i64::from(i32::MAX) && is_ge_rows(cmp, c) {
                    return Some((!inverted, c_aux));
                }
                return None;
            }
            if nonneg_s32[idx_v.0 as usize] {
                if is_lt_rows(cmp, c) {
                    return Some((inverted, c_aux));
                }
                if is_ge_rows(cmp, c) {
                    return Some((!inverted, c_aux));
                }
            }
            None
        }
        Op::Binary(BinaryOp::And) => {
            let (a, b) = (graph.node(nid).operands[0], graph.node(nid).operands[1]);
            let (ia, ca, ba, ua, aux_a) = match_arm_compare(a)?;
            let (ib, cb, bb, ub, aux_b) = match_arm_compare(b)?;
            if ua || ub || !is_same_idx(ia) || !is_same_idx(ib) {
                return None;
            }
            if (is_ge_zero(ca, ba) && is_lt_rows(cb, bb)) || (is_lt_rows(ca, ba) && is_ge_zero(cb, bb)) {
                let mut aux = vec![nid];
                aux.extend(aux_a);
                aux.extend(aux_b);
                return Some((inverted, aux));
            }
            None
        }
        Op::Binary(BinaryOp::Or) => {
            let (a, b) = (graph.node(nid).operands[0], graph.node(nid).operands[1]);
            let (ia, ca, ba, ua, aux_a) = match_arm_compare(a)?;
            let (ib, cb, bb, ub, aux_b) = match_arm_compare(b)?;
            if ua || ub || !is_same_idx(ia) || !is_same_idx(ib) {
                return None;
            }
            if (is_lt_zero(ca, ba) && is_ge_rows(cb, bb)) || (is_ge_rows(ca, ba) && is_lt_zero(cb, bb)) {
                let mut aux = vec![nid];
                aux.extend(aux_a);
                aux.extend(aux_b);
                return Some((!inverted, aux));
            }
            None
        }
        _ => None,
    }
}

/// Matches a `Pred` mask of shape `full_dims` (`[prefix..., routes, cols]`) equivalent to
/// `0 <= idx < src_rows` (`inverted = false`) or `idx < 0 || idx >= src_rows` (`inverted = true`)
/// on `gather_idx`, proving exact route-coordinate mapping across all predicate and index views
/// (both broadcast-around-compare and compare-inside-broadcast).
#[allow(clippy::too_many_arguments)]
fn match_gather_bounds_pred(
    graph: &Graph,
    index: &GraphIndex,
    nonneg_s32: &[bool],
    pred_val: ValueId,
    full_dims: &[u64],
    src_rows: i64,
    gather_idx: ValueId,
    tk_elems: u64,
) -> Option<(bool, Vec<NodeId>)> {
    if graph.value_shape(pred_val).dtype != Dtype::Pred
        || graph.value_shape(pred_val).dims.as_slice() != full_dims
    {
        return None;
    }
    let mut cur = pred_val;
    let mut aux = Vec::new();
    let mut inverted = false;
    let mut at_full = true;
    while let Some((nid, _)) = index.producer_of(cur) {
        match &graph.node(nid).op {
            Op::Unary(UnaryOp::Not) => {
                aux.push(nid);
                cur = graph.node(nid).operands[0];
                inverted = !inverted;
            }
            Op::Broadcast { .. } if at_full => {
                let (base, b_aux) = unwrap_feature_broadcast(graph, index, cur, full_dims, tk_elems)?;
                aux.extend(b_aux);
                cur = base;
                at_full = false;
            }
            Op::Reshape if !at_full => {
                let src = graph.node(nid).operands[0];
                if graph.value_shape(src).num_elements() == Some(tk_elems) {
                    aux.push(nid);
                    cur = src;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    let want_root = canonical_index_root(graph, index, gather_idx);
    let (is_inv, inner_aux) = match_bounds_pred_inner(
        graph,
        index,
        nonneg_s32,
        cur,
        at_full.then_some(full_dims),
        src_rows,
        want_root,
        tk_elems,
        inverted,
    )?;
    aux.extend(inner_aux);
    Some((is_inv, aux))
}

/// Recognizes routed weighted/unweighted indexed row reductions into `rime.gather_row`
/// (`kind="gather_sum"`), covering BOTH:
/// - Form A (explicit bounds-masked gather, as emitted by Stage 6 `simplify.rs` or JAX `jnp.where`):
///   `Reduce(Sum, Mul(Select(in_bounds, Gather(rows, table), 0), weights))`
/// - Form B (sentinel zero-row concatenated gather, as emitted by Stage 5 XLA for MoE slot sums):
///   `Reduce(Sum, Mul(Gather(Concatenate([rows, zeros]), table), weights))` with provably
///   non-negative `table` (`nonneg_s32`).
#[allow(clippy::too_many_arguments)]
fn try_recognize_gather_row(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    nonneg_s32: &[bool],
    reduce_id: NodeId,
) -> Option<Replacement> {
    let reduce = graph.node(reduce_id);
    let Op::Reduce { dims, kind: ReduceKind::Sum } = &reduce.op else {
        return None;
    };
    if dims.len() != 1 || reduce.operands.len() != 1 || reduce.results.len() != 1 {
        return None;
    }
    let reduce_in = reduce.operands[0];
    let reduce_out = reduce.results[0];
    let in_sh = graph.value_shape(reduce_in);
    let out_sh = graph.value_shape(reduce_out);
    if in_sh.dtype != Dtype::F32 || out_sh.dtype != Dtype::F32 || in_sh.rank() < 3 {
        return None;
    }
    let reduce_dim = dims[0];
    if reduce_dim + 2 != in_sh.rank() {
        return None;
    }
    let cols = *in_sh.dims.last()?;
    let routes = in_sh.dims[reduce_dim];
    let tokens = in_sh.dims[..reduce_dim]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if cols == 0 || routes == 0 || tokens == 0 {
        return None;
    }
    let routes_u32 = u32::try_from(routes).ok()?;
    let cols_u32 = u32::try_from(cols).ok()?;
    let tk_elems = tokens.checked_mul(routes)?;
    let tkd_elems = tk_elems.checked_mul(cols)?;

    let mut core_nodes: Vec<NodeId> = vec![reduce_id];
    let mut optional_nodes: Vec<NodeId> = Vec::new();

    // Optional sole-use trailing narrowing cast (`f32 -> bf16|f16`) when not feeding a residual
    // `Add` (leaving `Add` for Round-1 `row_hook_fusion` to absorb `has_initial=true`).
    let mut final_out = reduce_out;
    let mut out_dtype = Dtype::F32;
    if !index.graph_outputs.contains(&reduce_out) && index.users[reduce_out.0 as usize].len() == 1 {
        let uid = index.users[reduce_out.0 as usize][0];
        if !claimed.contains(&uid) && matches!(graph.node(uid).op, Op::Convert) {
            let res = graph.node(uid).results[0];
            let dt = graph.value_shape(res).dtype;
            if matches!(dt, Dtype::Bf16 | Dtype::F16) {
                core_nodes.push(uid);
                final_out = res;
                out_dtype = dt;
            }
        }
    }

    // Optional per-route F32 weight multiply: `Mul(term, Broadcast(weights[tokens, routes]))`.
    let match_weight_bcast = |v: ValueId, full_dims: &[u64]| -> Option<(ValueId, Vec<NodeId>)> {
        let (src, aux) = unwrap_feature_broadcast(graph, index, v, full_dims, tk_elems)?;
        (graph.value_shape(src).dtype == Dtype::F32).then_some((src, aux))
    };
    let split_weight_mul = |v: ValueId,
                            full_dims: &[u64],
                            core: &mut Vec<NodeId>,
                            opt: &mut Vec<NodeId>|
     -> (ValueId, Option<ValueId>) {
        if let Some((mul_id, _)) = index.producer_of(v)
            && !claimed.contains(&mul_id)
            && matches!(graph.node(mul_id).op, Op::Binary(BinaryOp::Mul))
        {
            let mul = graph.node(mul_id);
            let (a, b) = (mul.operands[0], mul.operands[1]);
            if let Some((w, w_aux)) = match_weight_bcast(b, full_dims) {
                core.push(mul_id);
                opt.extend(w_aux);
                return (a, Some(w));
            }
            if let Some((w, w_aux)) = match_weight_bcast(a, full_dims) {
                core.push(mul_id);
                opt.extend(w_aux);
                return (b, Some(w));
            }
        }
        (v, None)
    };

    let (term_val, mut weights_val) =
        split_weight_mul(reduce_in, &in_sh.dims, &mut core_nodes, &mut optional_nodes);
    let mul_outside_select = weights_val.is_some();

    // Unwrap optional widening `Convert(Bf16|F16 -> F32)` around `Select` or `Gather`.
    let unwrap_widen = |mut v: ValueId, nodes: &mut Vec<NodeId>| -> ValueId {
        if let Some((nid, _)) = index.producer_of(v)
            && !claimed.contains(&nid)
            && matches!(graph.node(nid).op, Op::Convert)
        {
            let src = graph.node(nid).operands[0];
            let src_dt = graph.value_shape(src).dtype;
            let dst_dt = graph.value_shape(v).dtype;
            if dst_dt == Dtype::F32 && matches!(src_dt, Dtype::Bf16 | Dtype::F16) {
                nodes.push(nid);
                v = src;
            }
        }
        v
    };

    // Matches a row-gather chain `(optional Convert) -> (optional Reshape) -> Gather(data, starts)`
    // returning `(data_val, starts_val, io_dtype)`.
    let match_gather_chain = |val: ValueId, core: &mut Vec<NodeId>| -> Option<(ValueId, ValueId, Dtype)> {
        let mut cur = unwrap_widen(val, core);
        if let Some((rnid, _)) = index.producer_of(cur)
            && !claimed.contains(&rnid)
            && matches!(graph.node(rnid).op, Op::Reshape)
            && graph.value_shape(graph.node(rnid).operands[0]).num_elements() == Some(tkd_elems)
        {
            core.push(rnid);
            cur = graph.node(rnid).operands[0];
        }
        cur = unwrap_widen(cur, core);
        let (gnid, _) = index.producer_of(cur)?;
        if claimed.contains(&gnid) {
            return None;
        }
        let Op::Gather(g) = &graph.node(gnid).op else {
            return None;
        };
        let data_val = graph.node(gnid).operands[0];
        let starts_val = graph.node(gnid).operands[1];
        let data_sh = graph.value_shape(data_val);
        let starts_sh = graph.value_shape(starts_val);
        let g_out_sh = graph.value_shape(cur);
        if data_sh.rank() != 2
            || data_sh.dims[1] != cols
            || starts_sh.dtype != Dtype::S32
            || starts_sh.num_elements() != Some(tk_elems)
            || g_out_sh.num_elements() != Some(tkd_elems)
            || g_out_sh.dims.last().copied() != Some(cols)
        {
            return None;
        }
        let iv_ok = g.index_vector_dim == starts_sh.rank()
            || starts_sh.dims.get(g.index_vector_dim).copied() == Some(1);
        if !iv_ok
            || g.slice_sizes.as_slice() != [1, cols]
            || g.collapsed_slice_dims.as_slice() != [0]
            || g.start_index_map.as_slice() != [0]
            || g.offset_dims.as_slice() != [g_out_sh.rank() - 1]
        {
            return None;
        }
        let io_dt = data_sh.dtype;
        if !matches!(io_dt, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
            return None;
        }
        core.push(gnid);
        Some((data_val, starts_val, io_dt))
    };

    // Unwrap optional `Convert(F32, rows_bf16)` before Gather/Concat so `rime.gather_row` reads
    // narrow `Bf16`/`F16` rows directly.
    let unwrap_rows_widen = |rows_v: ValueId, opt: &mut Vec<NodeId>| -> (ValueId, Dtype) {
        if let Some((cnid, _)) = index.producer_of(rows_v)
            && matches!(graph.node(cnid).op, Op::Convert)
            && graph.value_shape(rows_v).dtype == Dtype::F32
        {
            let inner = graph.node(cnid).operands[0];
            let dt = graph.value_shape(inner).dtype;
            if matches!(dt, Dtype::Bf16 | Dtype::F16) {
                opt.push(cnid);
                return (inner, dt);
            }
        }
        (rows_v, graph.value_shape(rows_v).dtype)
    };

    // Form A (`Select(bounds, Gather | Mul(Gather, w), 0)`, optionally wrapped in a row-preserving
    // `Reshape` such as `[T*K, D] -> [T, K, D]` emitted after `simplify::rewrite_gather_concat_splat`)
    // vs Form B (`Gather(Concat([rows, zeros]), table)`).
    let term_unwrapped = unwrap_widen(term_val, &mut core_nodes);
    let select_target = {
        let mut peek_nodes = Vec::new();
        let mut cur = term_unwrapped;
        if let Some((rnid, _)) = index.producer_of(cur)
            && !claimed.contains(&rnid)
            && matches!(graph.node(rnid).op, Op::Reshape)
        {
            let inner = graph.node(rnid).operands[0];
            let inner_sh = graph.value_shape(inner);
            if inner_sh.num_elements() == Some(tkd_elems) && inner_sh.dims.last().copied() == Some(cols) {
                peek_nodes.push(rnid);
                cur = unwrap_widen(inner, &mut peek_nodes);
            }
        }
        index
            .producer_of(cur)
            .filter(|&(sel_id, _)| !claimed.contains(&sel_id) && matches!(graph.node(sel_id).op, Op::Select))
            .map(|(sel_id, _)| (sel_id, cur, peek_nodes))
    };
    let (rows_val, table_val, io_dtype) = if let Some((sel_id, sel_val, pre_sel_nodes)) = select_target {
        core_nodes.extend(pre_sel_nodes);
        let sel_dims = graph.value_shape(sel_val).dims.as_slice();
        let sel = graph.node(sel_id);
        let (pred_v, yes_v, no_v) = (sel.operands[0], sel.operands[1], sel.operands[2]);
        let mut z_aux = Vec::new();
        let (mut g_branch, expect_inverted) = if is_splat_zero(graph, index, no_v, &mut z_aux) {
            (yes_v, false)
        } else {
            z_aux.clear();
            if is_splat_zero(graph, index, yes_v, &mut z_aux) {
                (no_v, true)
            } else {
                return None;
            }
        };
        core_nodes.push(sel_id);
        optional_nodes.extend(z_aux);
        // When `Select` is outside `Mul` (`Select(in_bounds, Mul(Gather, w), 0.0)`), invalid
        // routes yield `0.0` directly even for `NaN`/`Inf` weights.
        if weights_val.is_none() {
            let (inner_g, inner_w) =
                split_weight_mul(g_branch, sel_dims, &mut core_nodes, &mut optional_nodes);
            g_branch = inner_g;
            weights_val = inner_w;
        }
        let (raw_rows, starts_v, _) = match_gather_chain(g_branch, &mut core_nodes)?;
        let (rows_v, io_dt) = unwrap_rows_widen(raw_rows, &mut optional_nodes);
        let src_rows = i64::try_from(graph.value_shape(rows_v).dims[0]).ok().filter(|&n| n > 0)?;
        let (is_inv, p_aux) = match_gather_bounds_pred(
            graph,
            index,
            nonneg_s32,
            pred_v,
            sel_dims,
            src_rows,
            starts_v,
            tk_elems,
        )?;
        if is_inv != expect_inverted {
            return None;
        }
        optional_nodes.extend(p_aux);
        (rows_v, starts_v, io_dt)
    } else {
        // Form B: `Gather(Concatenate { dim: 0 }([rows, zeros]), table)` with provably non-negative `table`.
        let (concat_v, starts_v, _) = match_gather_chain(term_unwrapped, &mut core_nodes)?;
        if !nonneg_s32[starts_v.0 as usize] {
            return None;
        }
        let (cat_id, _) = index.producer_of(concat_v)?;
        let Op::Concatenate { dim: 0 } = graph.node(cat_id).op else {
            return None;
        };
        let cat = graph.node(cat_id);
        if cat.operands.len() != 2 {
            return None;
        }
        let (raw_rows, pad_v) = (cat.operands[0], cat.operands[1]);
        if graph.value_shape(raw_rows).dims.first().copied().unwrap_or(0) == 0
            || graph.value_shape(pad_v).dims.first().copied().unwrap_or(0) == 0
        {
            return None;
        }
        let mut z_aux = Vec::new();
        if !is_splat_zero(graph, index, pad_v, &mut z_aux) {
            return None;
        }
        optional_nodes.push(cat_id);
        optional_nodes.extend(z_aux);
        let (rows_v, io_dt) = unwrap_rows_widen(raw_rows, &mut optional_nodes);
        (rows_v, starts_v, io_dt)
    };

    // Weighted `rime.gather_row` uses `fma.rn.f32` (decline under `accurate=true`) and skips
    // invalid routes directly instead of computing `0.0 * w`. When `Mul` sits outside `Select`
    // (or in Form B), prove `w` is finite on invalid routes so `0.0 * NaN/Inf` is never dropped.
    let has_weights = weights_val.is_some();
    if has_weights && options.accurate {
        return None;
    }
    if mul_outside_select
        && let Some(w_v) = weights_val
    {
        let src_rows = i64::try_from(graph.value_shape(rows_val).dims[0]).ok()?;
        if !weight_finite_on_invalid(graph, index, nonneg_s32, w_v, src_rows, table_val, tk_elems) {
            return None;
        }
    }

    // Unwrap a private `Reshape` on `table_val` if its source already has shape `[tokens, routes]`.
    let mut final_table = table_val;
    if let Some((rnid, _)) = index.producer_of(table_val)
        && matches!(graph.node(rnid).op, Op::Reshape)
    {
        let src = graph.node(rnid).operands[0];
        let src_sh = graph.value_shape(src);
        if src_sh.dtype == Dtype::S32 && src_sh.dims.as_slice() == [tokens, routes] {
            optional_nodes.push(rnid);
            final_table = src;
        }
    }

    // Core nodes must be unclaimed and have zero escaping intermediates outside `final_out`.
    let mut replaced_set: HashSet<NodeId> = core_nodes.iter().copied().collect();
    if replaced_set.iter().any(|nid| claimed.contains(nid)) {
        return None;
    }
    for &nid in &core_nodes {
        for &rv in &graph.node(nid).results {
            if rv == final_out {
                continue;
            }
            if index.graph_outputs.contains(&rv)
                || index.users[rv.0 as usize].iter().any(|u| !replaced_set.contains(u))
            {
                return None;
            }
        }
    }

    // Fixpoint-absorb private helper nodes (`Concat`, `Broadcast`, `Compare`, `Constant`, `Reshape`)
    // whose outputs are consumed exclusively inside `replaced_set` AND are not bound as operands of
    // this replacement (otherwise `ContractedDag` rejects a self-produced external operand).
    let mut bound_operand_vals: HashSet<ValueId> = HashSet::from([rows_val, final_table]);
    if let Some(w_val) = weights_val {
        bound_operand_vals.insert(w_val);
    }
    optional_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    optional_nodes.dedup();
    loop {
        let mut added = false;
        for &opt in optional_nodes.iter().rev() {
            if replaced_set.contains(&opt) || claimed.contains(&opt) {
                continue;
            }
            let private = graph.node(opt).results.iter().all(|&rv| {
                !bound_operand_vals.contains(&rv)
                    && !index.graph_outputs.contains(&rv)
                    && index.users[rv.0 as usize].iter().all(|u| replaced_set.contains(u))
            });
            if private {
                replaced_set.insert(opt);
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    let mut replaced_nodes: Vec<NodeId> = replaced_set.into_iter().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let io_row_dt = io_dtype.to_row_io_dtype()?;
    let out_row_dt = out_dtype.to_row_io_dtype()?;
    let spec = GatherRowSpec {
        target_sm: target.target_sm,
        io_dtype: io_row_dt,
        out_dtype: out_row_dt,
        kind: GatherRowKind::GatherSum,
        routes: routes_u32,
        has_weights,
        has_initial: false,
        uses_pdl: false,
        threads_per_block: 0,
        row_width_hint: cols_u32,
    };
    plan_gather_row_with_facts(spec, target).ok()?;

    let out_dt_str = match out_row_dt {
        ReductionIoDType::F32 => "f32",
        ReductionIoDType::Bf16 => "bf16",
        ReductionIoDType::F16 => "f16",
    };
    let attrs = vec![
        ("kind".into(), AttrVal::Str("gather_sum".into())),
        ("routes".into(), AttrVal::I64(i64::from(routes_u32))),
        ("has_weights".into(), AttrVal::Bool(has_weights)),
        ("has_initial".into(), AttrVal::Bool(false)),
        ("output_dtype".into(), AttrVal::Str(out_dt_str.into())),
    ];
    let src_rows = graph.value_shape(rows_val).dims[0];
    let mut operands = vec![
        SlotShape::bound(rows_val, io_dtype, vec![src_rows, cols]),
        SlotShape::bound(final_table, Dtype::S32, vec![tokens, routes]),
    ];
    if let Some(w_val) = weights_val {
        operands.push(SlotShape::bound(w_val, Dtype::F32, vec![tokens, routes]));
    }
    let results = vec![SlotShape::bound(final_out, out_dtype, vec![tokens, cols])];
    let mut rep = Replacement::new(
        reduce_id,
        replaced_nodes,
        "rime.gather_row",
        attrs,
        operands,
        results,
        0.0,
    );
    let saved = crate::candidate_saved_seconds(graph, index, target, &[&rep], &[]);
    if !saved.is_finite() || (options.use_cost_gate && saved <= 0.0) {
        return None;
    }
    rep.estimated_saved_seconds = saved;
    Some(rep)
}
