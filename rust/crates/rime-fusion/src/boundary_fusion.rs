//! Cross-template Stage 5/6 boundary fusion (`#![forbid(unsafe_code)]`) for `rime-fusion`.
//!
//! Absorbs surrounding layout transposes, output gates, packed SwiGLU activations, and post-GEMM /
//! post-activation MXFP8/NVFP4 block quantization across `rime.*` composite boundaries so XLA
//! `PriorityFusion` opacity never forces extra transpose, activation, or quantize kernels:
//! 1. **Attention layout + gate fusion (`rime.attention`, `rime.attention_decode_merge`)**:
//!    unwraps `[B, S, H, D] -> Transpose([0, 2, 1, 3]) -> Reshape([BH, S, D])` input/output chains
//!    by switching `layout="bshd"` (`heads=Hq`), and absorbs `O * act(G) [* scale]` (`sigmoid`,
//!    `silu`, `softplus`, `softplus2`, full or per-head, with `keeps_ungated=true` when `O` escapes).
//! 2. **GEMM / Grouped-GMM post-op fusion (`rime.gemm`, `rime.grouped_gmm`, `Op::Dot`)**:
//!    absorbs downstream packed `rime.swiglu` (`epilogue="swiglu"`) and/or `rime.block_quantize`
//!    (`output_dtype="mxfp8"|"nvfp4"`, `tiled_scales`, `out_tensor_scale` / `has_out_tensor_scale_buf`),
//!    as well as private/shared 2D/3D weight transposes on `B` (`b_layout` `"kn"` <-> `"nk"`).
//! 3. **SwiGLU + BlockQuantize fusion (`rime.swiglu` -> `rime.block_quantize`)**:
//!    absorbs packed forward `rime.swiglu` directly into `rime.block_quantize(fused_gated_swiglu=true,
//!    input_parts=2)` (with `keep_activation=true` when the activation also escapes to backward).
//! 4. **BlockQuantize prologue fusion (`rime.block_quantize`)**:
//!    absorbs private elementwise prologues into `rime.block_quantize(prologue=...)`.

use std::collections::HashSet;

use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::hooked::validate_row_program;

use crate::hook_build::{TileGrid, compile_hook_subgraph};
use crate::ir::{
    AttrVal, BinaryOp, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, UnaryOp, ValueId,
};
use crate::product_fusion::{DenseMatmul, match_dense_matmul, match_plain_gemm_composite};
use crate::{RewriteOptions, deterministic_splits, dram_bytes_per_sec, kernel_launch_seconds};

/// Runs GEMM/Dot boundary fusions that should claim `Op::Dot` / `rime.gemm` / `rime.grouped_gmm`
/// before generic elementwise `product_fusion`:
/// - `Op::Dot` / `rime.gemm` / `rime.grouped_gmm` + packed `rime.swiglu` (+ optional `rime.block_quantize`),
/// - `Op::Dot` / `rime.gemm` / `rime.grouped_gmm` + `rime.block_quantize` (`mxfp8` / `nvfp4`).
pub fn fuse_product_boundaries(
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
        let Some(mm) = match_plain_product(graph, node.id) else {
            continue;
        };
        if let Some(rep) = try_fuse_gemm_swiglu_and_quant(graph, index, target, options, claimed, node.id, &mm)
            && admit(&rep)
        {
            for &nid in &rep.replaced_nodes {
                claimed.insert(nid);
            }
            out.push(rep);
        }
    }
    out
}

/// Runs post-product cross-template boundary fusions on remaining unclaimed composites:
/// 1. `rime.attention` BSHD layout transpose + output gate absorption,
/// 2. `rime.attention_decode_merge` output gate absorption,
/// 3. `rime.gemm` / `rime.grouped_gmm` weight `Op::Transpose` flip (`b_layout`),
/// 4. Packed `rime.swiglu` -> `rime.block_quantize(fused_gated_swiglu=true)`,
/// 5. Private elementwise prologue -> `rime.block_quantize(prologue=...)`.
pub fn fuse_composite_boundaries(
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
        let rep = match name.as_str() {
            "rime.attention" => {
                try_fuse_attention_boundary(graph, index, target, options, claimed, node.id, attrs)
            }
            "rime.attention_decode_merge" => {
                try_fuse_decode_merge_gate(graph, index, target, options, claimed, node.id, attrs)
            }
            "rime.recurrence_step_staged" => {
                try_fuse_recurrence_step_staged_gated_norm(graph, index, target, options, claimed, node.id, attrs)
                    .or_else(|| {
                        try_fuse_recurrence_step_staged_cast(
                            graph, index, target, options, claimed, node.id, attrs,
                        )
                    })
            }
            "rime.recurrence_chunk_o" => {
                try_fuse_recurrence_chunk_o_narrow(graph, index, target, options, claimed, node.id, attrs)
            }
            "rime.gemm" | "rime.grouped_gmm" => try_fuse_gemm_weight_transpose(
                graph,
                index,
                target,
                options,
                claimed,
                node.id,
                name.as_str(),
                attrs,
            ),
            "rime.block_quantize" => {
                try_fuse_swiglu_into_block_quantize(graph, index, target, options, claimed, node.id, attrs)
                    .or_else(|| {
                        try_fuse_block_quantize_prologue(
                            graph, index, target, options, claimed, node.id, attrs,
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

fn attr_str<'a>(attrs: &'a [(String, AttrVal)], key: &str) -> Option<&'a str> {
    attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        (k0, AttrVal::Str(s)) if k0 == key => Some(s.as_str()),
        _ => None,
    })
}

fn attr_bool(attrs: &[(String, AttrVal)], key: &str) -> Option<bool> {
    attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        (k0, AttrVal::Bool(b)) if k0 == key => Some(*b),
        _ => None,
    })
}

fn attr_i64(attrs: &[(String, AttrVal)], key: &str) -> Option<i64> {
    attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        (k0, AttrVal::I64(i)) if k0 == key => Some(*i),
        _ => None,
    })
}

fn attr_f64(attrs: &[(String, AttrVal)], key: &str) -> Option<f64> {
    attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        (k0, AttrVal::F64(f)) if k0 == key => Some(*f),
        _ => None,
    })
}

fn set_attr(attrs: &mut Vec<(String, AttrVal)>, key: &str, val: AttrVal) {
    if let Some((_, slot)) = attrs.iter_mut().find(|(k, _)| k == key) {
        *slot = val;
    } else {
        attrs.push((key.to_owned(), val));
    }
}

fn saved_kernel_dram_seconds(target: NvidiaTargetFacts, saved_bytes: u64, saved_launches: u32) -> f64 {
    let bw = dram_bytes_per_sec(target);
    let launch = kernel_launch_seconds(target);
    (saved_bytes as f64) / bw + f64::from(saved_launches) * launch
}

/// Unwraps a chain of dtype-preserving `Reshape` / `Bitcast` nodes leading from `val` to a single
/// downstream consumer, returning `(final_val, view_nodes)` where every intermediate value has
/// exactly one user and does not escape the graph.
fn single_forward_view_chain(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut val: ValueId,
) -> (ValueId, Vec<NodeId>) {
    let mut views = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(val) {
        if index.is_graph_output(val) {
            break;
        }
        let users = index.users_of(val);
        if users.len() != 1 {
            break;
        }
        let u = users[0];
        if claimed.contains(&u) {
            break;
        }
        let node = graph.node(u);
        if !matches!(node.op, Op::Reshape | Op::Bitcast) || node.results.len() != 1 {
            break;
        }
        let next = node.results[0];
        if graph.value_shape(next).dtype != graph.value_shape(val).dtype {
            break;
        }
        views.push(u);
        val = next;
    }
    (val, views)
}

/// Unwraps backward through dtype-preserving `Reshape` / `Bitcast` nodes, collecting view nodes.
fn backward_view_chain(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut val: ValueId,
) -> (ValueId, Vec<NodeId>) {
    let mut views = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(val) {
        let Some((pid, _)) = index.producer_of(val) else {
            break;
        };
        if claimed.contains(&pid) {
            break;
        }
        let node = graph.node(pid);
        if !matches!(node.op, Op::Reshape | Op::Bitcast) || node.operands.len() != 1 {
            break;
        }
        let src = node.operands[0];
        if graph.value_shape(src).dtype != graph.value_shape(val).dtype {
            break;
        }
        views.push(pid);
        val = src;
    }
    (val, views)
}

fn match_plain_product(graph: &Graph, node_id: NodeId) -> Option<DenseMatmul> {
    let node = graph.node(node_id);
    match &node.op {
        Op::Dot(dims) => match_dense_matmul(graph, node_id, dims),
        Op::Composite { name, version: 1, attrs } if name == "rime.gemm" => {
            match_plain_gemm_composite(graph, node_id, attrs, false)
        }
        Op::Composite { name, version: 1, attrs } if name == "rime.grouped_gmm" => {
            match_plain_gemm_composite(graph, node_id, attrs, true)
        }
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------
// 1. GEMM / Grouped-GMM + Packed SwiGLU + BlockQuantize (MXFP8 / NVFP4)
// ------------------------------------------------------------------------------------------------

struct MatchedBlockQuant {
    node_id: NodeId,
    format: &'static str,
    tiled_scales: bool,
    tensor_scale: Option<f64>,
    scale_operand: Option<ValueId>,
    accurate: bool,
    results: Vec<SlotShape>,
}

fn match_post_gemm_block_quantize(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    expected_rows: u64,
    expected_cols: u64,
    is_grouped: bool,
) -> Option<(MatchedBlockQuant, Vec<NodeId>)> {
    let (fed, views) = single_forward_view_chain(graph, index, claimed, val);
    if index.is_graph_output(fed) {
        return None;
    }
    let users = index.users_of(fed);
    if users.len() != 1 {
        return None;
    }
    let bq_id = users[0];
    if claimed.contains(&bq_id) {
        return None;
    }
    let node = graph.node(bq_id);
    let Op::Composite { name, version: 1, attrs } = &node.op else {
        return None;
    };
    if name != "rime.block_quantize" || node.operands.first() != Some(&fed) || node.results.len() != 2 {
        return None;
    }
    let format = match attr_str(attrs, "format")? {
        "mxfp8" => "mxfp8",
        "nvfp4" => "nvfp4",
        _ => return None,
    };
    // Grouped GEMM does not support block-quantized epilogue outputs (`stage4_gemm.rs:444`).
    if is_grouped {
        return None;
    }
    // Decline any block_quantize variant with transpose, dual orientation, batched, live-mask,
    // slices, decoded output, custom scale groups, prologue, or fused SwiGLU already set.
    if attr_bool(attrs, "transpose").unwrap_or(false)
        || attr_bool(attrs, "dual_orientation").unwrap_or(false)
        || attr_bool(attrs, "batched").unwrap_or(false)
        || attr_bool(attrs, "has_live").unwrap_or(false)
        || attr_bool(attrs, "fused_gated_swiglu").unwrap_or(false)
        || attr_bool(attrs, "keep_activation").unwrap_or(false)
        || attr_str(attrs, "prologue").is_some()
        || attr_str(attrs, "decoded_dtype").is_some()
        || attr_str(attrs, "kept_dtype").is_some()
        || attr_str(attrs, "rounded_to").is_some()
        || attr_i64(attrs, "input_parts").unwrap_or(1) != 1
        || attr_i64(attrs, "scale_group_blocks").unwrap_or(1) != 1
        || attrs.iter().any(|(k, _)| k == "slices")
    {
        return None;
    }
    let fed_sh = graph.value_shape(fed);
    if fed_sh.dims.as_slice() != [expected_rows, expected_cols] {
        return None;
    }
    let tiled_scales = attr_bool(attrs, "tiled_scales").unwrap_or(false);
    let dynamic_tensor_scale = attr_bool(attrs, "dynamic_tensor_scale").unwrap_or(false);
    let tensor_scale = if format == "nvfp4" && !dynamic_tensor_scale {
        Some(attr_f64(attrs, "tensor_scale")?)
    } else {
        None
    };
    let scale_operand = if format == "nvfp4" && dynamic_tensor_scale {
        if node.operands.len() != 2 {
            return None;
        }
        Some(node.operands[1])
    } else {
        if node.operands.len() != 1 {
            return None;
        }
        None
    };
    let accurate = attr_bool(attrs, "accurate").unwrap_or(false);
    let results = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    Some((
        MatchedBlockQuant {
            node_id: bq_id,
            format,
            tiled_scales,
            tensor_scale,
            scale_operand,
            accurate,
            results,
        },
        views,
    ))
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_gemm_swiglu_and_quant(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    mm: &DenseMatmul,
) -> Option<Replacement> {
    let mut mm_adj = mm.clone();
    if options.deterministic && mm_adj.grouped.is_none() {
        mm_adj.controls.requested_splits = deterministic_splits(mm_adj.controls.requested_splits)?;
    }
    let (after_dot, dot_views) = single_forward_view_chain(graph, index, claimed, mm_adj.out_val);
    if index.is_graph_output(after_dot) {
        return None;
    }
    let users = index.users_of(after_dot);
    if users.len() != 1 {
        return None;
    }
    let next_id = users[0];
    if claimed.contains(&next_id) {
        return None;
    }

    // Check optional packed `rime.swiglu` right after the matmul.
    let mut swiglu_id: Option<NodeId> = None;
    let mut swiglu_accurate = false;
    let mut post_val = mm_adj.out_val;
    let mut post_cols = mm_adj.n;
    let mut replaced_nodes = vec![anchor_id];
    let mut saved_bytes = 0u64;
    let mut saved_launches = 0u32;

    if let Op::Composite { name, version: 1, attrs } = &graph.node(next_id).op
        && name == "rime.swiglu"
        && graph.node(next_id).operands.as_slice() == [after_dot]
        && graph.node(next_id).results.len() == 1
        && attr_str(attrs, "layout") == Some("packed")
        && !attr_bool(attrs, "backward").unwrap_or(false)
        && mm_adj.n.is_multiple_of(2)
    {
        let sw_res = graph.node(next_id).results[0];
        let sw_sh = graph.value_shape(sw_res);
        if sw_sh.dtype == graph.value_shape(mm_adj.out_val).dtype
            && sw_sh.num_elements() == mm_adj.m.checked_mul(mm_adj.n / 2)
        {
            swiglu_id = Some(next_id);
            swiglu_accurate = attr_bool(attrs, "accurate").unwrap_or(false);
            post_val = sw_res;
            post_cols = mm_adj.n / 2;
            replaced_nodes.extend(&dot_views);
            replaced_nodes.push(next_id);
            let inter_bytes = graph.value_shape(mm_adj.out_val).byte_size().unwrap_or(0);
            saved_bytes = saved_bytes.saturating_add(inter_bytes.saturating_mul(2));
            saved_launches += 1;
        }
    }

    // Check optional `rime.block_quantize` after either `rime.swiglu` or directly after the matmul.
    let quant_match = match_post_gemm_block_quantize(
        graph,
        index,
        claimed,
        post_val,
        mm_adj.m,
        post_cols,
        mm_adj.grouped.is_some(),
    );
    if swiglu_id.is_none() && quant_match.is_none() {
        return None;
    }

    // Also absorb a private/shared weight transpose on B (`[K, N] <-> [N, K]` or `[G, K, N] <-> [G, N, K]`).
    let (b_val, b_kn, b_transpose_node, b_transpose_bytes) =
        unwrap_gemm_b_transpose(graph, index, claimed, mm_adj.b_val, mm_adj.b_kn, mm_adj.grouped.is_some());

    let mut operands = vec![
        SlotShape::bound(mm_adj.a_val, graph.value_shape(mm_adj.a_val).dtype, vec![mm_adj.m, mm_adj.k]),
        SlotShape::bound(
            b_val,
            graph.value_shape(b_val).dtype,
            gemm_b_dims(mm_adj.grouped.map(|(_, g)| g), b_kn, mm_adj.k, mm_adj.n),
        ),
    ];
    if let Some((offsets_val, g)) = mm_adj.grouped {
        operands.push(SlotShape::bound(
            offsets_val,
            graph.value_shape(offsets_val).dtype,
            vec![u64::from(g) + 1],
        ));
    }

    let mut quant_accurate = false;
    let (results, output_dtype_str, extra_quant_attrs): (Vec<SlotShape>, Option<&'static str>, Vec<(String, AttrVal)>) =
        if let Some((bq, bq_views)) = quant_match {
            replaced_nodes.extend(&bq_views);
            replaced_nodes.push(bq.node_id);
            let inter_bytes = graph.value_shape(post_val).byte_size().unwrap_or(0);
            saved_bytes = saved_bytes.saturating_add(inter_bytes.saturating_mul(2));
            saved_launches += 1;
            quant_accurate = bq.accurate;
            let mut q_attrs = Vec::new();
            if bq.tiled_scales {
                q_attrs.push(("tiled_scales".to_owned(), AttrVal::Bool(true)));
            }
            if let Some(sc_val) = bq.scale_operand {
                let sc_sh = graph.value_shape(sc_val);
                operands.push(SlotShape::bound(sc_val, sc_sh.dtype, sc_sh.dims.clone()));
                q_attrs.push(("has_out_tensor_scale_buf".to_owned(), AttrVal::Bool(true)));
            } else if let Some(ts) = bq.tensor_scale {
                q_attrs.push(("out_tensor_scale".to_owned(), AttrVal::F64(ts)));
            }
            (bq.results, Some(bq.format), q_attrs)
        } else {
            let sh = graph.value_shape(post_val);
            (vec![SlotShape::bound(post_val, sh.dtype, vec![mm_adj.m, post_cols])], None, Vec::new())
        };

    // Include `b_transpose_node` in `replaced_nodes` only when it has no surviving external user.
    if let Some(tid) = b_transpose_node {
        let rep_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
        let tv = graph.node(tid).results[0];
        if !index.escapes(tv, &rep_set) {
            replaced_nodes.push(tid);
            saved_bytes = saved_bytes.saturating_add(b_transpose_bytes.saturating_mul(2));
            saved_launches += 1;
        }
    }

    let mut attrs = vec![
        ("b_layout".to_owned(), AttrVal::Str(if b_kn { "kn" } else { "nk" }.to_owned())),
        (
            "accurate".to_owned(),
            AttrVal::Bool(options.accurate || mm_adj.controls.accurate || swiglu_accurate || quant_accurate),
        ),
    ];
    mm_adj.controls.push_attrs(&mut attrs, mm_adj.grouped.is_some());
    if swiglu_id.is_some() {
        attrs.push(("epilogue".to_owned(), AttrVal::Str("swiglu".to_owned())));
        // `stage4_gemm.rs:427`: `round_pre_act` applies only to f32/bf16/f16 outputs (not block-quant
        // `mxfp8`/`nvfp4` outputs, which quantize directly from the epilogue's f32 registers).
        if output_dtype_str.is_none()
            && matches!(graph.value_shape(mm_adj.out_val).dtype, Dtype::Bf16 | Dtype::F16)
        {
            attrs.push(("round_pre_act".to_owned(), AttrVal::Bool(true)));
        }
    }
    if let Some(out_dt) = output_dtype_str {
        attrs.push(("output_dtype".to_owned(), AttrVal::Str(out_dt.to_owned())));
    }
    attrs.extend(extra_quant_attrs);

    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, saved_launches);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: if mm_adj.grouped.is_some() {
            "rime.grouped_gmm".to_owned()
        } else {
            "rime.gemm".to_owned()
        },
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

fn gemm_b_dims(grouped: Option<u32>, b_kn: bool, k: u64, n: u64) -> Vec<u64> {
    match grouped {
        Some(g) => {
            if b_kn {
                vec![u64::from(g), k, n]
            } else {
                vec![u64::from(g), n, k]
            }
        }
        None => {
            if b_kn {
                vec![k, n]
            } else {
                vec![n, k]
            }
        }
    }
}

/// Checks if `b_val` is produced by a pure 2D `[1, 0]` or grouped 3D `[0, 2, 1]` `Op::Transpose`,
/// returning `(new_b_val, flipped_b_kn, Some(transpose_node), byte_size)`.
fn unwrap_gemm_b_transpose(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    b_val: ValueId,
    b_kn: bool,
    grouped: bool,
) -> (ValueId, bool, Option<NodeId>, u64) {
    let Some((pid, _)) = index.producer_of(b_val) else {
        return (b_val, b_kn, None, 0);
    };
    if claimed.contains(&pid) {
        return (b_val, b_kn, None, 0);
    }
    let node = graph.node(pid);
    let Op::Transpose { perm } = &node.op else {
        return (b_val, b_kn, None, 0);
    };
    let expected: &[usize] = if grouped { &[0, 2, 1] } else { &[1, 0] };
    if perm.as_slice() != expected || node.operands.len() != 1 {
        return (b_val, b_kn, None, 0);
    }
    let src = node.operands[0];
    let bytes = graph.value_shape(b_val).byte_size().unwrap_or(0);
    (src, !b_kn, Some(pid), bytes)
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_gemm_weight_transpose(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    composite_name: &str,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let grouped = composite_name == "rime.grouped_gmm";
    // Skip packed-B / multi-part / block-scaled B layouts whose storage axis order is fixed.
    if attr_str(orig_attrs, "b_packing").is_some()
        || attr_str(orig_attrs, "prologue_b").is_some()
        || attr_i64(orig_attrs, "b_parts").unwrap_or(1) != 1
        || matches!(
            attr_str(orig_attrs, "scale_mode"),
            Some("block_scaled_mxfp8" | "block_scaled_nvfp4" | "step_scales_1x128")
        )
    {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.operands.len() < 2 {
        return None;
    }
    let b_kn = match attr_str(orig_attrs, "b_layout") {
        None | Some("kn") => true,
        Some("nk") => false,
        Some(_) => return None,
    };
    let b_val = node.operands[1];
    let (new_b, new_b_kn, Some(tid), bytes) =
        unwrap_gemm_b_transpose(graph, index, claimed, b_val, b_kn, grouped)
    else {
        return None;
    };
    let mut replaced_nodes = vec![anchor_id];
    let anchor_set: HashSet<NodeId> = [anchor_id].into_iter().collect();
    let private_transpose = !index.escapes(b_val, &anchor_set);
    if private_transpose {
        replaced_nodes.push(tid);
    } else {
        // Shared transpose still has to run for another reader; skipping it saves zero DRAM traffic.
        return None;
    }

    let mut operands: Vec<SlotShape> = node
        .operands
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let bound_v = if i == 1 { new_b } else { v };
            let sh = graph.value_shape(bound_v);
            SlotShape::bound(bound_v, sh.dtype, sh.dims.clone())
        })
        .collect();
    // Preserve exact operand list.
    let _ = &mut operands;
    let results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut attrs = orig_attrs.to_vec();
    set_attr(
        &mut attrs,
        "b_layout",
        AttrVal::Str(if new_b_kn { "kn" } else { "nk" }.to_owned()),
    );
    let saved_seconds = saved_kernel_dram_seconds(target, bytes.saturating_mul(2), 1);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: composite_name.to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

// ------------------------------------------------------------------------------------------------
// 2. Attention BSHD<->BHSD Layout Transpose + Output Gate Absorption
// ------------------------------------------------------------------------------------------------

struct BshdInputChain {
    bshd_val: ValueId,
    dims: [u64; 4],
    nodes: Vec<NodeId>,
    bytes: u64,
}

/// Matches `[B, S, H, D] -> Transpose([0, 2, 1, 3]) [B, H, S, D] -> Reshape([B*H, S, D])`.
fn unwrap_bshd_to_bhsd(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> Option<BshdInputChain> {
    let sh3 = graph.value_shape(val);
    if sh3.rank() != 3 {
        return None;
    }
    let (resh_id, _) = index.producer_of(val)?;
    if claimed.contains(&resh_id) || !matches!(graph.node(resh_id).op, Op::Reshape) {
        return None;
    }
    let mid = *graph.node(resh_id).operands.first()?;
    let mid_sh = graph.value_shape(mid);
    if mid_sh.rank() != 4 || mid_sh.dtype != sh3.dtype {
        return None;
    }
    let (tr_id, _) = index.producer_of(mid)?;
    if claimed.contains(&tr_id) {
        return None;
    }
    let Op::Transpose { perm } = &graph.node(tr_id).op else {
        return None;
    };
    if perm.as_slice() != [0, 2, 1, 3] {
        return None;
    }
    let src = *graph.node(tr_id).operands.first()?;
    let src_sh = graph.value_shape(src);
    if src_sh.rank() != 4 || src_sh.dtype != sh3.dtype {
        return None;
    }
    let [b, s, h, d] = [src_sh.dims[0], src_sh.dims[1], src_sh.dims[2], src_sh.dims[3]];
    if mid_sh.dims.as_slice() != [b, h, s, d] || sh3.dims.as_slice() != [b.checked_mul(h)?, s, d] {
        return None;
    }
    Some(BshdInputChain {
        bshd_val: src,
        dims: [b, s, h, d],
        nodes: vec![tr_id, resh_id],
        bytes: sh3.byte_size().unwrap_or(0),
    })
}

struct BshdOutputChain {
    bshd_val: ValueId,
    dims: [u64; 4],
    nodes: Vec<NodeId>,
    bytes: u64,
}

/// Matches `[B*H, S, D] -> Reshape([B, H, S, D]) -> Transpose([0, 2, 1, 3]) [B, S, H, D]`,
/// requiring the intermediate reshape not to escape.
fn unwrap_bhsd_to_bshd_output(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    b: u64,
    h: u64,
) -> Option<BshdOutputChain> {
    let sh3 = graph.value_shape(val);
    if sh3.rank() != 3 || sh3.dims[0] != b.checked_mul(h)? || index.is_graph_output(val) {
        return None;
    }
    let users = index.users_of(val);
    if users.len() != 1 {
        return None;
    }
    let resh_id = users[0];
    if claimed.contains(&resh_id) || !matches!(graph.node(resh_id).op, Op::Reshape) {
        return None;
    }
    let mid = graph.node(resh_id).results[0];
    let mid_sh = graph.value_shape(mid);
    let [s, d] = [sh3.dims[1], sh3.dims[2]];
    if mid_sh.dims.as_slice() != [b, h, s, d] || mid_sh.dtype != sh3.dtype || index.is_graph_output(mid) {
        return None;
    }
    let mid_users = index.users_of(mid);
    if mid_users.len() != 1 {
        return None;
    }
    let tr_id = mid_users[0];
    if claimed.contains(&tr_id) {
        return None;
    }
    let Op::Transpose { perm } = &graph.node(tr_id).op else {
        return None;
    };
    if perm.as_slice() != [0, 2, 1, 3] {
        return None;
    }
    let out_v = graph.node(tr_id).results[0];
    let out_sh = graph.value_shape(out_v);
    if out_sh.dims.as_slice() != [b, s, h, d] || out_sh.dtype != sh3.dtype {
        return None;
    }
    Some(BshdOutputChain {
        bshd_val: out_v,
        dims: [b, s, h, d],
        nodes: vec![resh_id, tr_id],
        bytes: sh3.byte_size().unwrap_or(0),
    })
}

struct MatchedOutputGate {
    act: &'static str,
    gate_val: ValueId,
    out_val: ValueId,
    output_scale: Option<f64>,
    keeps_ungated: bool,
    nodes: Vec<NodeId>,
}

/// Matches exact gate activation `act(g)` in `sigmoid`, `silu`, `softplus`, or `softplus2`.
fn match_gate_activation(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> Option<(&'static str, ValueId, Vec<NodeId>)> {
    // Strip optional widening cast `bf16/f16 -> f32` around the gate activation output.
    let mut nodes = Vec::new();
    let mut cur = val;
    if let Some((cid, _)) = index.producer_of(cur)
        && !claimed.contains(&cid)
        && matches!(graph.node(cid).op, Op::Convert)
        && graph.value_shape(cur).dtype == Dtype::F32
    {
        let src = graph.node(cid).operands[0];
        if matches!(graph.value_shape(src).dtype, Dtype::Bf16 | Dtype::F16) {
            nodes.push(cid);
            cur = src;
        }
    }
    // Strip optional per-head broadcast `[..., 1] -> [..., Dv]` on the activation result.
    let mut bcast_tail = Vec::new();
    loop {
        let Some((bid, _)) = index.producer_of(cur) else {
            break;
        };
        if claimed.contains(&bid) {
            break;
        }
        let Op::Broadcast { dims } = &graph.node(bid).op else {
            break;
        };
        let src = graph.node(bid).operands[0];
        let cur_dims = &graph.value_shape(cur).dims;
        let src_dims = &graph.value_shape(src).dims;
        let same_prefix = src_dims.len() == cur_dims.len()
            && dims.as_slice() == (0..cur_dims.len()).collect::<Vec<_>>().as_slice()
            && src_dims[..src_dims.len() - 1] == cur_dims[..cur_dims.len() - 1]
            && src_dims.last() == Some(&1);
        if !same_prefix {
            break;
        }
        bcast_tail.push(bid);
        cur = src;
    }

    let (act, raw_g, act_nodes) = match_gate_act_core(graph, index, claimed, cur)?;
    nodes.extend(bcast_tail);
    nodes.extend(act_nodes);

    // Strip optional lossless upcast `bf16/f16 -> f32` on gate input `raw_g`.
    let mut g = raw_g;
    if let Some((cid, _)) = index.producer_of(g)
        && !claimed.contains(&cid)
        && matches!(graph.node(cid).op, Op::Convert)
        && graph.value_shape(g).dtype == Dtype::F32
    {
        let src = graph.node(cid).operands[0];
        if matches!(graph.value_shape(src).dtype, Dtype::Bf16 | Dtype::F16) {
            nodes.push(cid);
            g = src;
        }
    }
    Some((act, g, nodes))
}

fn match_gate_act_core(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> Option<(&'static str, ValueId, Vec<NodeId>)> {
    let (nid, _) = index.producer_of(val)?;
    if claimed.contains(&nid) {
        return None;
    }
    let node = graph.node(nid);
    match &node.op {
        Op::Unary(UnaryOp::Sigmoid) => Some(("sigmoid", node.operands[0], vec![nid])),
        Op::Unary(UnaryOp::Silu) => Some(("silu", node.operands[0], vec![nid])),
        Op::Binary(BinaryOp::Mul) if node.operands.len() == 2 => {
            let (a, b) = (node.operands[0], node.operands[1]);
            // `silu(x) = x * sigmoid(x)`
            if let Some((g, mut sn)) = match_sigmoid_val(graph, index, claimed, a)
                && g == b
            {
                sn.push(nid);
                return Some(("silu", g, sn));
            }
            if let Some((g, mut sn)) = match_sigmoid_val(graph, index, claimed, b)
                && g == a
            {
                sn.push(nid);
                return Some(("silu", g, sn));
            }
            // `softplus2(x) = softplus(x) * softplus(x)`
            if a == b
                && let Some((g, mut spn)) = match_softplus_val(graph, index, claimed, a)
            {
                spn.push(nid);
                return Some(("softplus2", g, spn));
            }
            None
        }
        _ => {
            if let Some((g, sn)) = match_sigmoid_val(graph, index, claimed, val) {
                return Some(("sigmoid", g, sn));
            }
            if let Some((g, spn)) = match_softplus_val(graph, index, claimed, val) {
                return Some(("softplus", g, spn));
            }
            None
        }
    }
}

fn match_sigmoid_val(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (nid, _) = index.producer_of(val)?;
    if claimed.contains(&nid) {
        return None;
    }
    let node = graph.node(nid);
    if matches!(node.op, Op::Unary(UnaryOp::Sigmoid)) {
        return Some((node.operands[0], vec![nid]));
    }
    // `1 / (1 + exp(-x))`
    let denom = if matches!(node.op, Op::Unary(UnaryOp::Recip)) {
        node.operands[0]
    } else if matches!(node.op, Op::Binary(BinaryOp::Div))
        && index.scalar_const(graph, node.operands[0]).and_then(|c| c.as_f64()) == Some(1.0)
    {
        node.operands[1]
    } else {
        return None;
    };
    let (add_id, _) = index.producer_of(denom)?;
    if claimed.contains(&add_id) || !matches!(graph.node(add_id).op, Op::Binary(BinaryOp::Add)) {
        return None;
    }
    let an = graph.node(add_id);
    let exp_v = if index.scalar_const(graph, an.operands[0]).and_then(|c| c.as_f64()) == Some(1.0) {
        an.operands[1]
    } else if index.scalar_const(graph, an.operands[1]).and_then(|c| c.as_f64()) == Some(1.0) {
        an.operands[0]
    } else {
        return None;
    };
    let (exp_id, _) = index.producer_of(exp_v)?;
    if claimed.contains(&exp_id) || !matches!(graph.node(exp_id).op, Op::Unary(UnaryOp::Exp)) {
        return None;
    }
    let neg_v = graph.node(exp_id).operands[0];
    let (neg_id, _) = index.producer_of(neg_v)?;
    if claimed.contains(&neg_id) || !matches!(graph.node(neg_id).op, Op::Unary(UnaryOp::Neg)) {
        return None;
    }
    Some((graph.node(neg_id).operands[0], vec![neg_id, exp_id, add_id, nid]))
}

fn match_softplus_val(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (log_id, _) = index.producer_of(val)?;
    if claimed.contains(&log_id) || !matches!(graph.node(log_id).op, Op::Unary(UnaryOp::Log)) {
        return None;
    }
    let add_v = graph.node(log_id).operands[0];
    let (add_id, _) = index.producer_of(add_v)?;
    if claimed.contains(&add_id) || !matches!(graph.node(add_id).op, Op::Binary(BinaryOp::Add)) {
        return None;
    }
    let an = graph.node(add_id);
    let exp_v = if index.scalar_const(graph, an.operands[0]).and_then(|c| c.as_f64()) == Some(1.0) {
        an.operands[1]
    } else if index.scalar_const(graph, an.operands[1]).and_then(|c| c.as_f64()) == Some(1.0) {
        an.operands[0]
    } else {
        return None;
    };
    let (exp_id, _) = index.producer_of(exp_v)?;
    if claimed.contains(&exp_id) || !matches!(graph.node(exp_id).op, Op::Unary(UnaryOp::Exp)) {
        return None;
    }
    Some((graph.node(exp_id).operands[0], vec![exp_id, add_id, log_id]))
}

fn match_attention_output_gate(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    o_val: ValueId,
    expected_dims: &[u64],
    allow_keeps_ungated: bool,
) -> Option<MatchedOutputGate> {
    let o_sh = graph.value_shape(o_val);
    let users = index.users_of(o_val);
    let mut found = None;
    for &u in users {
        if claimed.contains(&u) {
            continue;
        }
        let un = graph.node(u);
        if !matches!(un.op, Op::Binary(BinaryOp::Mul)) || un.operands.len() != 2 || un.results.len() != 1 {
            continue;
        }
        let other = if un.operands[0] == o_val { un.operands[1] } else { un.operands[0] };
        let Some((act, gate_val, act_nodes)) = match_gate_activation(graph, index, claimed, other) else {
            continue;
        };
        let gate_sh = graph.value_shape(gate_val);
        let rank = expected_dims.len();
        if gate_sh.rank() != rank || gate_sh.dims[..rank - 1] != expected_dims[..rank - 1] {
            continue;
        }
        let last_g = gate_sh.dims[rank - 1];
        if last_g != expected_dims[rank - 1] && last_g != 1 {
            continue;
        }
        let mut mul_out = un.results[0];
        if graph.value_shape(mul_out).dtype != o_sh.dtype || graph.value_shape(mul_out).dims != expected_dims {
            continue;
        }
        let mut nodes = act_nodes;
        nodes.push(u);

        // Optional scalar `output_scale` right after the gate multiply.
        let mut output_scale = None;
        if !index.is_graph_output(mul_out) && index.users_of(mul_out).len() == 1 {
            let su = index.users_of(mul_out)[0];
            if !claimed.contains(&su)
                && matches!(graph.node(su).op, Op::Binary(BinaryOp::Mul))
                && graph.node(su).operands.len() == 2
            {
                let sn = graph.node(su);
                let sc_op = if sn.operands[0] == mul_out { sn.operands[1] } else { sn.operands[0] };
                if let Some(sc) = index.scalar_const(graph, sc_op).and_then(|c| c.as_f64())
                    && sc.is_finite()
                    && graph.value_shape(sn.results[0]).dtype == o_sh.dtype
                    && graph.value_shape(sn.results[0]).dims == expected_dims
                {
                    output_scale = Some(sc);
                    mul_out = sn.results[0];
                    nodes.push(su);
                }
            }
        }

        // Keep only private gate-activation helper nodes in `nodes`.
        let mut region: HashSet<NodeId> = nodes.iter().copied().collect();
        let mut private_nodes = Vec::new();
        for &nid in &nodes {
            if nid == u || graph.node(nid).results[0] == mul_out {
                private_nodes.push(nid);
            } else if !index.escapes(graph.node(nid).results[0], &region) {
                private_nodes.push(nid);
            } else {
                region.remove(&nid);
            }
        }
        let o_escapes = index.is_graph_output(o_val)
            || users.iter().any(|&other_u| !region.contains(&other_u));
        if o_escapes && !allow_keeps_ungated {
            continue;
        }
        found = Some(MatchedOutputGate {
            act,
            gate_val,
            out_val: mul_out,
            output_scale,
            keeps_ungated: o_escapes,
            nodes: private_nodes,
        });
        break;
    }
    found
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_attention_boundary(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let direction = attr_str(orig_attrs, "direction").unwrap_or("forward");
    if direction == "backward" {
        return try_fuse_attention_backward_bshd(
            graph, index, target, options, claimed, anchor_id, orig_attrs,
        );
    }
    if direction != "forward" {
        return None;
    }
    let values_in_key = attr_str(orig_attrs, "values") == Some("key");
    let has_gate = attr_str(orig_attrs, "gate").is_some();
    let has_prologue_keeps = attr_bool(orig_attrs, "keeps_prologued").unwrap_or(false);
    let is_bhsd = matches!(attr_str(orig_attrs, "layout"), None | Some("bhsd"));

    let node = graph.node(anchor_id);
    let qkv_count = 2 + usize::from(!values_in_key);
    if node.operands.len() < qkv_count || node.results.is_empty() {
        return None;
    }

    let mut operands: Vec<SlotShape> = node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut attrs = orig_attrs.to_vec();
    let mut replaced_nodes = vec![anchor_id];
    let mut saved_bytes = 0u64;
    let mut saved_launches = 0u32;
    let mut changed = false;

    // Step A: Unwrap BSHD -> BHSD on Q, K, [V], [existing gate] AND BHSD -> BSHD on O.
    let mut active_o_val = node.results[0];
    let mut active_o_dims = graph.value_shape(active_o_val).dims.clone();
    if is_bhsd && !has_prologue_keeps {
        let q_tr = unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[0]);
        let k_tr = unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[1]);
        let v_tr = if values_in_key {
            None
        } else {
            unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[2])
        };
        if let (Some(q_ch), Some(k_ch)) = (q_tr, k_tr)
            && (values_in_key || v_tr.is_some())
        {
            let [b, _sq, hq, _dq] = q_ch.dims;
            let [bk, _sk, hkv, _dk] = k_ch.dims;
            let v_ok = v_tr
                .as_ref()
                .is_none_or(|v| v.dims[0] == b && v.dims[2] == hkv && v.dims[1] == k_ch.dims[1]);
            let gate_tr = if has_gate {
                unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[qkv_count])
                    .filter(|g| g.dims[0] == b && g.dims[1] == q_ch.dims[1] && g.dims[2] == hq)
            } else {
                None
            };
            let o_tr = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[0], b, hq);
            if b == bk
                && hkv > 0
                && hq.is_multiple_of(hkv)
                && v_ok
                && (!has_gate || gate_tr.is_some())
                && let Some(o_ch) = o_tr
            {
                operands[0] = SlotShape::bound(q_ch.bshd_val, graph.value_shape(q_ch.bshd_val).dtype, q_ch.dims.to_vec());
                operands[1] = SlotShape::bound(k_ch.bshd_val, graph.value_shape(k_ch.bshd_val).dtype, k_ch.dims.to_vec());
                if let Some(ref v_ch) = v_tr {
                    operands[2] = SlotShape::bound(v_ch.bshd_val, graph.value_shape(v_ch.bshd_val).dtype, v_ch.dims.to_vec());
                }
                if let Some(ref g_ch) = gate_tr {
                    operands[qkv_count] =
                        SlotShape::bound(g_ch.bshd_val, graph.value_shape(g_ch.bshd_val).dtype, g_ch.dims.to_vec());
                }
                results[0] = SlotShape::bound(o_ch.bshd_val, graph.value_shape(o_ch.bshd_val).dtype, o_ch.dims.to_vec());
                // Under `layout="bshd"`, LSE and `lse_tail` carry 3D `[B, Hq, Sq]` shape (`attention/mod.rs:1157`),
                // identical in row-major element order to `[B*Hq, Sq]`.
                let sq = q_ch.dims[1];
                for res_slot in results.iter_mut().skip(1) {
                    if res_slot.composite_dims.as_slice() == [b * hq, sq] {
                        res_slot.composite_dims = vec![b, hq, sq];
                    }
                }
                active_o_val = o_ch.bshd_val;
                active_o_dims = o_ch.dims.to_vec();

                // Absorb output transpose chain unconditionally (private by `unwrap_bhsd_to_bshd_output`).
                replaced_nodes.extend(&o_ch.nodes);
                saved_bytes = saved_bytes.saturating_add(o_ch.bytes.saturating_mul(2));
                saved_launches += 1;

                // Absorb each input transpose chain only if its intermediate values don't escape.
                for ch in [Some(&q_ch), Some(&k_ch), v_tr.as_ref(), gate_tr.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    let mut cand_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
                    cand_set.extend(&ch.nodes);
                    if ch.nodes.iter().all(|&nid| !index.escapes(graph.node(nid).results[0], &cand_set)) {
                        replaced_nodes.extend(&ch.nodes);
                        saved_bytes = saved_bytes.saturating_add(ch.bytes.saturating_mul(2));
                        saved_launches += 1;
                    }
                }
                set_attr(&mut attrs, "layout", AttrVal::Str("bshd".to_owned()));
                set_attr(&mut attrs, "heads", AttrVal::I64(hq as i64));
                changed = true;
            }
        }
    }

    // Step B: Absorb upstream query RMSNorm (`rime.row_norm_fwd`) into `query_norm=true` when
    // no `query_norm` or `rope` prologue is set yet.
    if !attr_bool(&attrs, "query_norm").unwrap_or(false)
        && attr_str(&attrs, "rope").is_none()
        && !has_prologue_keeps
        && let Some(qn) = match_attention_query_norm(
            graph,
            index,
            claimed,
            operands[0].value?,
            &operands[0].composite_dims,
            &replaced_nodes,
        )
    {
        operands[0] = SlotShape::bound(qn.raw_q, graph.value_shape(qn.raw_q).dtype, operands[0].composite_dims.clone());
        let w_sh = graph.value_shape(qn.weight);
        operands.push(SlotShape::bound(qn.weight, w_sh.dtype, w_sh.dims.clone()));
        set_attr(&mut attrs, "query_norm", AttrVal::Bool(true));
        set_attr(&mut attrs, "query_norm_eps", AttrVal::F64(qn.eps));
        if qn.keeps_prologued {
            results.push(SlotShape::bound(
                qn.normed_q,
                graph.value_shape(qn.normed_q).dtype,
                operands[0].composite_dims.clone(),
            ));
            set_attr(&mut attrs, "keeps_prologued", AttrVal::Bool(true));
        }
        replaced_nodes.extend(&qn.nodes);
        let q_bytes = graph.value_shape(qn.raw_q).byte_size().unwrap_or(0);
        let saved_q = if qn.keeps_prologued { q_bytes } else { q_bytes.saturating_mul(2) };
        saved_bytes = saved_bytes.saturating_add(saved_q);
        saved_launches += 1;
        changed = true;
    }

    // Step C: Absorb downstream output gate `O * act(G) [* output_scale]` when `gate` is not yet set.
    let q_dtype = operands[0].dtype;
    if !has_gate
        && let Some(gm) =
            match_attention_output_gate(graph, index, claimed, active_o_val, &active_o_dims, !has_prologue_keeps)
        && graph.value_shape(gm.gate_val).dtype == q_dtype
    {
        let gate_sh = graph.value_shape(gm.gate_val);
        operands.insert(qkv_count, SlotShape::bound(gm.gate_val, gate_sh.dtype, gate_sh.dims.clone()));
        let ungated_slot = results[0].clone();
        let out_sh = graph.value_shape(gm.out_val);
        results[0] = SlotShape::bound(gm.out_val, out_sh.dtype, out_sh.dims.clone());
        if gm.keeps_ungated {
            // `attention/mod.rs:1194-1201`: `O_ungated` precedes `Q_prologued` when both are kept.
            if attr_bool(&attrs, "keeps_prologued").unwrap_or(false) {
                let insert_at = results.len() - 1;
                results.insert(insert_at, ungated_slot);
            } else {
                results.push(ungated_slot);
            }
            set_attr(&mut attrs, "keeps_ungated", AttrVal::Bool(true));
        }
        set_attr(&mut attrs, "gate", AttrVal::Str(gm.act.to_owned()));
        if let Some(sc) = gm.output_scale {
            set_attr(&mut attrs, "output_scale", AttrVal::F64(sc));
        }
        replaced_nodes.extend(&gm.nodes);
        let o_bytes = graph.value_shape(active_o_val).byte_size().unwrap_or(0);
        saved_bytes = saved_bytes.saturating_add(o_bytes.saturating_mul(2));
        saved_launches += 1;
        changed = true;
    }

    if !changed {
        return None;
    }
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, saved_launches);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.attention".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

/// Absorbs BSHD<->BHSD input/output transpose chains on `rime.attention(direction="backward")`
/// (`Q`, `K`, `[V]`, `[gate]`, `dO` inputs and `dQ`, `[dK, dV]` outputs), updating `LSE`/`lse_tail`/`D`
/// and optional zero-initialized `dQ_zeros` slot dims to the `[B, Hq, Sq]` / `[B, Sq, Hq, D]` BSHD ABI.
#[allow(clippy::too_many_arguments)]
fn try_fuse_attention_backward_bshd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if !matches!(attr_str(orig_attrs, "layout"), None | Some("bhsd"))
        || attr_str(orig_attrs, "gate").is_some()
    {
        return None;
    }
    let values_in_key = attr_str(orig_attrs, "values") == Some("key");
    let dq_only = attr_str(orig_attrs, "grads") == Some("dq");
    let node = graph.node(anchor_id);
    let qkv_count = 2 + usize::from(!values_in_key);
    let d_out_idx = qkv_count;
    // Backward needs at least Q, K, [V], dO, LSE, lse_tail, D.
    if node.operands.len() < d_out_idx + 4 || node.results.len() < if dq_only { 1 } else { 3 } {
        return None;
    }

    let q_ch = unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[0])?;
    let k_ch = unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[1])?;
    let v_ch = if values_in_key {
        None
    } else {
        Some(unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[2])?)
    };
    let do_ch = unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[d_out_idx])?;
    let [b, sq, hq, dq] = q_ch.dims;
    let [bk, sk, hkv, _dk] = k_ch.dims;
    let dv = v_ch.as_ref().map_or(do_ch.dims[3], |v| v.dims[3]);
    if b != bk
        || hkv == 0
        || !hq.is_multiple_of(hkv)
        || v_ch.as_ref().is_some_and(|v| v.dims[0] != b || v.dims[1] != sk || v.dims[2] != hkv)
        || do_ch.dims != [b, sq, hq, dv]
    {
        return None;
    }

    let dq_out = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[0], b, hq)?;
    if dq_out.dims != [b, sq, hq, dq] {
        return None;
    }
    let dkv_outs = if dq_only {
        None
    } else {
        let dk_out = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[1], b, hkv)?;
        let dv_out = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[2], b, hkv)?;
        Some((dk_out, dv_out))
    };

    let mut operands: Vec<SlotShape> = node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    operands[0] = SlotShape::bound(q_ch.bshd_val, graph.value_shape(q_ch.bshd_val).dtype, q_ch.dims.to_vec());
    operands[1] = SlotShape::bound(k_ch.bshd_val, graph.value_shape(k_ch.bshd_val).dtype, k_ch.dims.to_vec());
    if let Some(ref v) = v_ch {
        operands[2] = SlotShape::bound(v.bshd_val, graph.value_shape(v.bshd_val).dtype, v.dims.to_vec());
    }
    operands[d_out_idx] =
        SlotShape::bound(do_ch.bshd_val, graph.value_shape(do_ch.bshd_val).dtype, do_ch.dims.to_vec());

    // Re-shape `[BH, Sq]` stats (`LSE`, `lse_tail`, `D`) into `[B, Hq, Sq]` (identical memory layout).
    for stat_slot in &mut operands[d_out_idx + 1..d_out_idx + 4] {
        if stat_slot.composite_dims.as_slice() != [b * hq, sq] {
            return None;
        }
        stat_slot.composite_dims = vec![b, hq, sq];
    }
    // Optional `dQ_zeros` operand right after `D`: must be a zero-constant broadcast (same all-zero
    // bytes in `[B, Sq, Hq, dq]`) or unwrapped from a BSHD transpose.
    let mut extra_dq_init_ch = None;
    if let Some(dq_init_slot) = operands.get_mut(d_out_idx + 4)
        && dq_init_slot.composite_dims.as_slice() == [b * hq, sq, dq]
    {
        let dq_init_v = dq_init_slot.value?;
        if let Some(ch) = unwrap_bshd_to_bhsd(graph, index, claimed, dq_init_v)
            .filter(|c| c.dims == [b, sq, hq, dq])
        {
            *dq_init_slot = SlotShape::bound(ch.bshd_val, graph.value_shape(ch.bshd_val).dtype, ch.dims.to_vec());
            extra_dq_init_ch = Some(ch);
        } else if index.scalar_const(graph, dq_init_v).and_then(|c| c.as_f64()) == Some(0.0) {
            dq_init_slot.composite_dims = vec![b, sq, hq, dq];
        } else {
            return None;
        }
    }

    let mut results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    results[0] = SlotShape::bound(dq_out.bshd_val, graph.value_shape(dq_out.bshd_val).dtype, dq_out.dims.to_vec());

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&dq_out.nodes);
    let mut saved_bytes = dq_out.bytes.saturating_mul(2);
    let mut saved_launches = 1u32;
    if let Some((dk_out, dv_out)) = dkv_outs {
        results[1] = SlotShape::bound(dk_out.bshd_val, graph.value_shape(dk_out.bshd_val).dtype, dk_out.dims.to_vec());
        results[2] = SlotShape::bound(dv_out.bshd_val, graph.value_shape(dv_out.bshd_val).dtype, dv_out.dims.to_vec());
        replaced_nodes.extend(&dk_out.nodes);
        replaced_nodes.extend(&dv_out.nodes);
        saved_bytes = saved_bytes
            .saturating_add(dk_out.bytes.saturating_mul(2))
            .saturating_add(dv_out.bytes.saturating_mul(2));
        saved_launches += 2;
    }
    for ch in [
        Some(&q_ch),
        Some(&k_ch),
        v_ch.as_ref(),
        Some(&do_ch),
        extra_dq_init_ch.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        let mut cand_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
        cand_set.extend(&ch.nodes);
        if ch.nodes.iter().all(|&nid| !index.escapes(graph.node(nid).results[0], &cand_set)) {
            replaced_nodes.extend(&ch.nodes);
            saved_bytes = saved_bytes.saturating_add(ch.bytes.saturating_mul(2));
            saved_launches += 1;
        }
    }

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "layout", AttrVal::Str("bshd".to_owned()));
    set_attr(&mut attrs, "heads", AttrVal::I64(hq as i64));
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, saved_launches);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.attention".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

struct MatchedQueryNorm {
    raw_q: ValueId,
    normed_q: ValueId,
    weight: ValueId,
    eps: f64,
    keeps_prologued: bool,
    nodes: Vec<NodeId>,
}

/// Matches a plain `rime.row_norm_fwd(kind="rmsnorm")` producing `q_val` (through optional
/// dtype-preserving `Reshape` views) whose weight is `[head_dim]` F32 and whose `msq` result does
/// not escape, eligible for `rime.attention(query_norm=true, query_norm_eps=...)`.
fn match_attention_query_norm(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    q_val: ValueId,
    q_dims: &[u64],
    existing_replaced: &[NodeId],
) -> Option<MatchedQueryNorm> {
    let head_dim = *q_dims.last()?;
    let (norm_y, view_nodes) = backward_view_chain(graph, index, claimed, q_val);
    let (norm_id, _) = index.producer_of(norm_y)?;
    if claimed.contains(&norm_id) || existing_replaced.contains(&norm_id) {
        return None;
    }
    let norm = graph.node(norm_id);
    let Op::Composite { name, version: 1, attrs } = &norm.op else {
        return None;
    };
    if name != "rime.row_norm_fwd"
        || !matches!(attr_str(attrs, "kind"), None | Some("rmsnorm"))
        || !matches!(attr_str(attrs, "residual"), None | Some("none"))
        || !matches!(attr_str(attrs, "gate_form"), None | Some("none"))
        || !matches!(attr_str(attrs, "epilogue"), None | Some("plain"))
        || !attr_bool(attrs, "has_weight").unwrap_or(true)
        || attr_bool(attrs, "has_bias").unwrap_or(false)
        || attr_bool(attrs, "weight_offset").unwrap_or(false)
        || attr_bool(attrs, "after_cast").unwrap_or(false)
        || attr_bool(attrs, "inverse_rounded").unwrap_or(false)
        || attr_bool(attrs, "weight_first").unwrap_or(false)
        || attr_bool(attrs, "has_total").unwrap_or(false)
        || attr_i64(attrs, "weight_period").unwrap_or(1) != 1
        || attr_str(attrs, "hook").is_some()
        || norm.operands.len() != 2
        || norm.results.is_empty()
        || norm.results[0] != norm_y
    {
        return None;
    }
    let raw_q = norm.operands[0];
    let weight = norm.operands[1];
    let raw_sh = graph.value_shape(raw_q);
    let q_sh = graph.value_shape(q_val);
    let w_sh = graph.value_shape(weight);
    if raw_sh.dtype != q_sh.dtype
        || raw_sh.num_elements() != q_sh.num_elements()
        || w_sh.dtype != Dtype::F32
        || w_sh.dims.as_slice() != [head_dim]
    {
        return None;
    }
    let eps = attr_f64(attrs, "eps").unwrap_or(1e-6);
    if !eps.is_finite() || eps < 0.0 {
        return None;
    }

    let mut nodes = vec![norm_id];
    nodes.extend(&view_nodes);
    let mut region: HashSet<NodeId> = existing_replaced.iter().copied().collect();
    region.extend(&nodes);
    // `msq` (or any extra norm output beyond `y`) must not escape.
    if norm.results.iter().skip(1).any(|&r| index.escapes(r, &region)) {
        return None;
    }
    if view_nodes
        .iter()
        .any(|&vn| index.escapes(graph.node(vn).results[0], &region))
    {
        return None;
    }
    let keeps_prologued = index.escapes(norm_y, &region);
    // When `keeps_prologued` is true, `norm_y` must match `q_dims` (no intervening shape change).
    if keeps_prologued && graph.value_shape(norm_y).dims != q_dims {
        return None;
    }
    Some(MatchedQueryNorm {
        raw_q,
        normed_q: norm_y,
        weight,
        eps,
        keeps_prologued,
        nodes,
    })
}

/// Absorbs a trailing gated RMSNorm (`rime.row_norm_fwd(kind="rmsnorm", gate_form="gate_before"|"gate_after")`)
/// into `rime.recurrence_step_staged(has_gated_rmsnorm=true, ...)`, appending `z` and `out_weight`
/// to the staged step operands.
#[allow(clippy::too_many_arguments)]
fn try_fuse_recurrence_step_staged_gated_norm(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if !attr_bool(orig_attrs, "has_output").unwrap_or(true)
        || attr_bool(orig_attrs, "has_gated_rmsnorm").unwrap_or(false)
    {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.results.is_empty() {
        return None;
    }
    let out_val = node.results[0];
    let out_sh = graph.value_shape(out_val);
    if out_sh.rank() != 4 {
        return None;
    }
    let dv = out_sh.dims[3];
    let (fed, views) = single_forward_view_chain(graph, index, claimed, out_val);
    if index.is_graph_output(fed) {
        return None;
    }
    let users = index.users_of(fed);
    if users.len() != 1 {
        return None;
    }
    let norm_id = users[0];
    if claimed.contains(&norm_id) {
        return None;
    }
    let norm = graph.node(norm_id);
    let Op::Composite { name, version: 1, attrs: norm_attrs } = &norm.op else {
        return None;
    };
    if name != "rime.row_norm_fwd"
        || !matches!(attr_str(norm_attrs, "kind"), None | Some("rmsnorm"))
        || !matches!(attr_str(norm_attrs, "residual"), None | Some("none"))
        || !matches!(attr_str(norm_attrs, "epilogue"), None | Some("plain"))
        || !attr_bool(norm_attrs, "has_weight").unwrap_or(true)
        || attr_bool(norm_attrs, "has_bias").unwrap_or(false)
        || attr_bool(norm_attrs, "weight_offset").unwrap_or(false)
        || attr_bool(norm_attrs, "after_cast").unwrap_or(false)
        || attr_bool(norm_attrs, "inverse_rounded").unwrap_or(false)
        || attr_bool(norm_attrs, "weight_first").unwrap_or(false)
        || attr_bool(norm_attrs, "has_total").unwrap_or(false)
        || attr_i64(norm_attrs, "weight_period").unwrap_or(1) != 1
        || attr_str(norm_attrs, "hook").is_some()
        || norm.operands.len() != 3
        || norm.operands[0] != fed
        || norm.results.is_empty()
    {
        return None;
    }
    let gate_first = match attr_str(norm_attrs, "gate_form")? {
        "gate_before" => true,
        "gate_after" => false,
        _ => return None,
    };
    let gate_act = match attr_str(norm_attrs, "gate_activation").unwrap_or("silu") {
        "silu" => "silu",
        "sigmoid" => "sigmoid",
        _ => return None,
    };
    let weight_val = norm.operands[1];
    let gate_val = norm.operands[2];
    let w_sh = graph.value_shape(weight_val);
    let z_sh = graph.value_shape(gate_val);
    let norm_y = norm.results[0];
    let y_sh = graph.value_shape(norm_y);
    if w_sh.dims.as_slice() != [dv]
        || z_sh.num_elements() != out_sh.num_elements()
        || y_sh.num_elements() != out_sh.num_elements()
    {
        return None;
    }
    if !matches!(y_sh.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32) {
        return None;
    }
    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&views);
    replaced_nodes.push(norm_id);
    let rep_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    if norm.results.iter().skip(1).any(|&r| index.escapes(r, &rep_set)) {
        return None;
    }

    let mut operands: Vec<SlotShape> = node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    operands.push(SlotShape::bound(gate_val, z_sh.dtype, out_sh.dims.clone()));
    operands.push(SlotShape::bound(weight_val, w_sh.dtype, w_sh.dims.clone()));

    let mut results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    results[0] = SlotShape::bound(norm_y, y_sh.dtype, out_sh.dims.clone());

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "has_gated_rmsnorm", AttrVal::Bool(true));
    if out_sh.dtype != Dtype::F32 {
        set_attr(&mut attrs, "norm_round_in", AttrVal::Bool(true));
    }
    if gate_first {
        set_attr(&mut attrs, "gate_first", AttrVal::Bool(true));
    }
    if gate_act != "silu" {
        set_attr(&mut attrs, "gate_activation", AttrVal::Str(gate_act.to_owned()));
    }
    if let Some(eps) = attr_f64(norm_attrs, "eps") {
        set_attr(&mut attrs, "norm_eps", AttrVal::F64(eps));
    }

    let saved_bytes = out_sh.byte_size().unwrap_or(0).saturating_mul(2);
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, 1);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.recurrence_step_staged".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

/// Absorbs a trailing `Convert(out -> bf16/f16/f32)` into `rime.recurrence_step_staged`'s native
/// `out_dtype` store when the unconverted output does not escape.
#[allow(clippy::too_many_arguments)]
fn try_fuse_recurrence_step_staged_cast(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if !attr_bool(orig_attrs, "has_output").unwrap_or(true) {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.results.is_empty() {
        return None;
    }
    let out_val = node.results[0];
    let out_sh = graph.value_shape(out_val);
    // Only fuse narrowing/same-precision casts from F32 (never erase BF16/F16 rounding before widening).
    if out_sh.dtype != Dtype::F32 || index.is_graph_output(out_val) {
        return None;
    }
    let users = index.users_of(out_val);
    if users.len() != 1 {
        return None;
    }
    let cast_id = users[0];
    if claimed.contains(&cast_id) || !matches!(graph.node(cast_id).op, Op::Convert) {
        return None;
    }
    let cast_out = graph.node(cast_id).results[0];
    let cast_sh = graph.value_shape(cast_out);
    if !matches!(cast_sh.dtype, Dtype::Bf16 | Dtype::F16) || cast_sh.dims != out_sh.dims {
        return None;
    }
    let operands: Vec<SlotShape> = node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    // `rime.recurrence_step_staged` derives `out_dtype` directly from `results[0].dtype`.
    results[0] = SlotShape::bound(cast_out, cast_sh.dtype, cast_sh.dims.clone());
    let attrs = orig_attrs.to_vec();
    let saved_bytes = out_sh.byte_size().unwrap_or(0).saturating_mul(2);
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, 1);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes: vec![anchor_id, cast_id],
        composite_name: "rime.recurrence_step_staged".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

/// Absorbs a trailing `Convert(f32 -> io_dtype)` on `rime.recurrence_chunk_o(wide=true)` by
/// flipping `wide=false` so the kernel stores directly in `io_dtype` with identical rounding.
#[allow(clippy::too_many_arguments)]
fn try_fuse_recurrence_chunk_o_narrow(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if !attr_bool(orig_attrs, "wide").unwrap_or(false) {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.operands.is_empty() || node.results.is_empty() {
        return None;
    }
    let io_dt = graph.value_shape(node.operands[0]).dtype;
    if !matches!(io_dt, Dtype::Bf16 | Dtype::F16) {
        return None;
    }
    let out_val = node.results[0];
    let out_sh = graph.value_shape(out_val);
    if out_sh.dtype != Dtype::F32 || index.is_graph_output(out_val) {
        return None;
    }
    let users = index.users_of(out_val);
    if users.len() != 1 {
        return None;
    }
    let cast_id = users[0];
    if claimed.contains(&cast_id) || !matches!(graph.node(cast_id).op, Op::Convert) {
        return None;
    }
    let cast_out = graph.node(cast_id).results[0];
    let cast_sh = graph.value_shape(cast_out);
    if cast_sh.dtype != io_dt || cast_sh.dims != out_sh.dims {
        return None;
    }
    let operands: Vec<SlotShape> = node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    results[0] = SlotShape::bound(cast_out, cast_sh.dtype, cast_sh.dims.clone());
    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "wide", AttrVal::Bool(false));
    let saved_bytes = out_sh.byte_size().unwrap_or(0).saturating_mul(2);
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, 1);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes: vec![anchor_id, cast_id],
        composite_name: "rime.recurrence_chunk_o".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_decode_merge_gate(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if attr_str(orig_attrs, "gate").is_some() {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.operands.len() < 2 || node.results.is_empty() {
        return None;
    }
    let o_val = node.results[0];
    let o_dims = graph.value_shape(o_val).dims.clone();
    // `rime.attention_decode_merge` sets `keeps_ungated = false` (`stage4_attention.rs:696`).
    let gm = match_attention_output_gate(graph, index, claimed, o_val, &o_dims, false)?;

    let mut operands: Vec<SlotShape> = node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let gate_sh = graph.value_shape(gm.gate_val);
    operands.push(SlotShape::bound(gm.gate_val, gate_sh.dtype, gate_sh.dims.clone()));

    let mut results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let out_sh = graph.value_shape(gm.out_val);
    results[0] = SlotShape::bound(gm.out_val, out_sh.dtype, out_sh.dims.clone());

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "gate", AttrVal::Str(gm.act.to_owned()));
    if let Some(sc) = gm.output_scale {
        set_attr(&mut attrs, "output_scale", AttrVal::F64(sc));
    }

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&gm.nodes);
    let o_bytes = graph.value_shape(o_val).byte_size().unwrap_or(0);
    let saved_seconds = saved_kernel_dram_seconds(target, o_bytes.saturating_mul(2), 1);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name: "rime.attention_decode_merge".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

// ------------------------------------------------------------------------------------------------
// 3. Packed `rime.swiglu` -> `rime.block_quantize(fused_gated_swiglu=true)`
// ------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn try_fuse_swiglu_into_block_quantize(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    bq_id: NodeId,
    bq_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if attr_bool(bq_attrs, "fused_gated_swiglu").unwrap_or(false)
        || attr_bool(bq_attrs, "dual_orientation").unwrap_or(false)
        || attr_bool(bq_attrs, "keep_activation").unwrap_or(false)
        || attr_str(bq_attrs, "prologue").is_some()
        || attr_str(bq_attrs, "decoded_dtype").is_some()
        || attr_str(bq_attrs, "kept_dtype").is_some()
        || attrs_has_slices(bq_attrs)
        || attr_i64(bq_attrs, "input_parts").unwrap_or(1) != 1
    {
        return None;
    }
    let bq_node = graph.node(bq_id);
    if bq_node.operands.is_empty() || bq_node.results.len() != 2 {
        return None;
    }
    let x_in = bq_node.operands[0];
    let (sw_val, view_nodes) = backward_view_chain(graph, index, claimed, x_in);
    let (sw_id, _) = index.producer_of(sw_val)?;
    if claimed.contains(&sw_id) {
        return None;
    }
    let sw_node = graph.node(sw_id);
    let Op::Composite { name, version: 1, attrs: sw_attrs } = &sw_node.op else {
        return None;
    };
    if name != "rime.swiglu"
        || attr_str(sw_attrs, "layout") != Some("packed")
        || attr_bool(sw_attrs, "backward").unwrap_or(false)
        || sw_node.operands.len() != 1
        || sw_node.results.len() != 1
    {
        return None;
    }
    let packed_in = sw_node.operands[0];
    let packed_sh = graph.value_shape(packed_in);
    let x_sh = graph.value_shape(x_in);
    if packed_sh.dtype != x_sh.dtype || packed_sh.rank() != x_sh.rank() {
        return None;
    }
    let last = packed_sh.rank().checked_sub(1)?;
    if packed_sh.dims[..last] != x_sh.dims[..last]
        || packed_sh.dims[last] != x_sh.dims[last].checked_mul(2)?
    {
        return None;
    }
    if attr_bool(sw_attrs, "accurate").unwrap_or(false)
        != attr_bool(bq_attrs, "accurate").unwrap_or(false)
    {
        return None;
    }

    let mut replaced_nodes = vec![sw_id];
    replaced_nodes.extend(&view_nodes);
    replaced_nodes.push(bq_id);
    let rep_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    // Views between `sw_val` and `x_in` must not escape; `sw_val` itself may escape via `keep_activation=true`.
    if view_nodes
        .iter()
        .any(|&vn| index.escapes(graph.node(vn).results[0], &rep_set))
    {
        return None;
    }
    let sw_escapes = index.escapes(sw_val, &rep_set);

    let mut operands: Vec<SlotShape> = bq_node
        .operands
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let bound = if i == 0 { packed_in } else { v };
            let sh = graph.value_shape(bound);
            SlotShape::bound(bound, sh.dtype, sh.dims.clone())
        })
        .collect();
    let _ = &mut operands;

    let mut results: Vec<SlotShape> = bq_node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut attrs = bq_attrs.to_vec();
    set_attr(&mut attrs, "fused_gated_swiglu", AttrVal::Bool(true));
    set_attr(&mut attrs, "input_parts", AttrVal::I64(2));
    if sw_escapes {
        let sw_sh = graph.value_shape(sw_val);
        results.push(SlotShape::bound(sw_val, sw_sh.dtype, sw_sh.dims.clone()));
        set_attr(&mut attrs, "keep_activation", AttrVal::Bool(true));
    }

    let act_bytes = x_sh.byte_size().unwrap_or(0);
    // If `sw_val` escapes we still write it once (via `keep_activation`), saving 1 read + 1 launch;
    // otherwise we save both the write and the read + 1 launch.
    let saved_bytes = if sw_escapes { act_bytes } else { act_bytes.saturating_mul(2) };
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, 1);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: bq_id,
        replaced_nodes,
        composite_name: "rime.block_quantize".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

fn attrs_has_slices(attrs: &[(String, AttrVal)]) -> bool {
    attrs.iter().any(|(k, v)| match (k.as_str(), v) {
        ("slices", AttrVal::I64List(xs)) => !(xs.is_empty() || xs.as_slice() == [0]),
        ("slices", _) => true,
        _ => false,
    })
}

// ------------------------------------------------------------------------------------------------
// 4. Private Elementwise Prologue -> `rime.block_quantize(prologue=...)`
// ------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn try_fuse_block_quantize_prologue(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    bq_id: NodeId,
    bq_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if attr_bool(bq_attrs, "fused_gated_swiglu").unwrap_or(false)
        || attr_bool(bq_attrs, "dual_orientation").unwrap_or(false)
        || attr_bool(bq_attrs, "batched").unwrap_or(false)
        || attr_bool(bq_attrs, "has_live").unwrap_or(false)
        || attr_str(bq_attrs, "prologue").is_some()
        || attr_i64(bq_attrs, "input_parts").unwrap_or(1) != 1
        || attrs_has_slices(bq_attrs)
    {
        return None;
    }
    let bq_node = graph.node(bq_id);
    if bq_node.operands.is_empty() {
        return None;
    }
    let x_val = bq_node.operands[0];
    let x_sh = graph.value_shape(x_val);
    if x_sh.rank() != 2 {
        return None;
    }
    let grid = TileGrid::from_shape(x_sh)?;

    // Walk backward along a private chain of same-grid elementwise ops (casts, scales, activations).
    let mut visited = Vec::new();
    let mut seen: HashSet<NodeId> = HashSet::new();
    let mut cur = x_val;
    let root_val = loop {
        if index.is_graph_output(cur) {
            break cur;
        }
        let users = index.users_of(cur);
        if cur == x_val && users != [bq_id] {
            break cur;
        }
        if cur != x_val && users.iter().any(|&u| !seen.contains(&u)) {
            break cur;
        }
        let Some((pid, _)) = index.producer_of(cur) else {
            break cur;
        };
        if claimed.contains(&pid) || pid == bq_id || !seen.insert(pid) {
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
                && crate::hook_build::resolve_side_index(graph, index, op, &grid)
                    .is_none_or(|(_, idx, _)| idx == rime_ptx::codegen::hooks::Index::ELEMENT)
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
    if visited.is_empty() || root_val == x_val {
        return None;
    }
    visited.reverse();
    let compiled = compile_hook_subgraph(graph, index, &grid, &[root_val], &visited, &[x_val], false)?;
    // `rime.block_quantize` prologue takes 1 lane and zero extra side buffers in the simple wire ABI;
    // require coordinate-free / side-free unary/scalar-scaled chain unless sides are wired.
    if !compiled.sides.is_empty()
        || compiled.program.outputs().len() != 1
        || validate_row_program(&compiled.program, 1, target).is_err()
    {
        return None;
    }
    let root_sh = graph.value_shape(root_val);
    if root_sh.dtype.to_row_io_dtype().is_none() || root_sh.dims != x_sh.dims {
        return None;
    }
    let mut operands: Vec<SlotShape> = bq_node
        .operands
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let bound = if i == 0 { root_val } else { v };
            let sh = graph.value_shape(bound);
            SlotShape::bound(bound, sh.dtype, sh.dims.clone())
        })
        .collect();
    let _ = &mut operands;
    let results: Vec<SlotShape> = bq_node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut attrs = bq_attrs.to_vec();
    set_attr(&mut attrs, "prologue", AttrVal::Str(compiled.program.canonical()));

    let mut replaced_nodes = visited;
    replaced_nodes.push(bq_id);
    let inter_bytes = x_sh.byte_size().unwrap_or(0);
    let saved_seconds = saved_kernel_dram_seconds(target, inter_bytes.saturating_mul(2), 1);
    if options.use_cost_gate && saved_seconds <= 0.0 {
        return None;
    }
    Some(Replacement {
        anchor: bq_id,
        replaced_nodes,
        composite_name: "rime.block_quantize".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DotDims, ScalarConst, Shape};
    use crate::rewrite_graph;
    use rime_facts::TargetSm;

    trait GraphTestExt {
        fn add_param(&mut self, index: u32, shape: Shape) -> ValueId;
        fn add_node(&mut self, op: Op, operands: Vec<ValueId>, shapes: Vec<Shape>) -> Vec<ValueId>;
    }

    impl GraphTestExt for Graph {
        fn add_param(&mut self, index: u32, shape: Shape) -> ValueId {
            self.push_node(Op::Parameter(index), vec![], vec![shape]).1[0]
        }

        fn add_node(&mut self, op: Op, operands: Vec<ValueId>, shapes: Vec<Shape>) -> Vec<ValueId> {
            self.push_node(op, operands, shapes).1
        }
    }

    fn b300_facts() -> NvidiaTargetFacts {
        NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm_103a facts")
    }

    #[test]
    fn fuses_attention_bshd_transposes_and_sigmoid_output_gate() {
        let mut g = Graph::default();
        let q = g.add_param(0, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));
        let k = g.add_param(1, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
        let v = g.add_param(2, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
        let gate = g.add_param(3, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));

        let qt = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![q], vec![Shape::new(Dtype::Bf16, [2, 8, 128, 64])])[0];
        let qr = g.add_node(Op::Reshape, vec![qt], vec![Shape::new(Dtype::Bf16, [16, 128, 64])])[0];
        let kt = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![k], vec![Shape::new(Dtype::Bf16, [2, 2, 128, 64])])[0];
        let kr = g.add_node(Op::Reshape, vec![kt], vec![Shape::new(Dtype::Bf16, [4, 128, 64])])[0];
        let vt = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![v], vec![Shape::new(Dtype::Bf16, [2, 2, 128, 64])])[0];
        let vr = g.add_node(Op::Reshape, vec![vt], vec![Shape::new(Dtype::Bf16, [4, 128, 64])])[0];

        let attn_res = g.add_node(
            Op::Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), AttrVal::Str("forward".into())),
                    ("mask".into(), AttrVal::Str("causal".into())),
                    ("scale".into(), AttrVal::F64(0.125)),
                ],
            },
            vec![qr, kr, vr],
            vec![
                Shape::new(Dtype::F32, [16, 128, 64]),
                Shape::new(Dtype::F32, [16, 128]),
                Shape::new(Dtype::F32, [16, 128]),
            ],
        );
        let o_resh = g.add_node(Op::Reshape, vec![attn_res[0]], vec![Shape::new(Dtype::F32, [2, 8, 128, 64])])[0];
        let o_bshd = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![o_resh], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
        let g_f32 = g.add_node(Op::Convert, vec![gate], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
        let g_sig = g.add_node(Op::Unary(UnaryOp::Sigmoid), vec![g_f32], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
        let gated = g.add_node(Op::Binary(BinaryOp::Mul), vec![o_bshd, g_sig], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
        g.outputs = vec![gated, attn_res[1], attn_res[2]];

        let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.attention");
        assert_eq!(attr_str(&rep.attrs, "layout"), Some("bshd"));
        assert_eq!(attr_i64(&rep.attrs, "heads"), Some(8));
        assert_eq!(attr_str(&rep.attrs, "gate"), Some("sigmoid"));
        assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(q), Some(k), Some(v), Some(gate)]);
        assert_eq!(rep.results[0].value, Some(gated));
        assert_eq!(rep.results[0].composite_dims, vec![2, 128, 8, 64]);
        // All 4 transpose chains + sigmoid + mul + attention composite absorbed in one replacement.
        assert_eq!(rep.replaced_nodes.len(), 12);
    }

    #[test]
    fn fuses_dot_plus_swiglu_plus_nvfp4_block_quantize_into_one_gemm() {
        let mut g = Graph::default();
        let a = g.add_param(0, Shape::new(Dtype::Bf16, [256, 512]));
        let w = g.add_param(1, Shape::new(Dtype::Bf16, [1024, 512]));
        let wt = g.add_node(Op::Transpose { perm: vec![1, 0] }, vec![w], vec![Shape::new(Dtype::Bf16, [512, 1024])])[0];
        let dot = g.add_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![a, wt],
            vec![Shape::new(Dtype::Bf16, [256, 1024])],
        )[0];
        let sw = g.add_node(
            Op::Composite {
                name: "rime.swiglu".into(),
                version: 1,
                attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
            },
            vec![dot],
            vec![Shape::new(Dtype::Bf16, [256, 512])],
        )[0];
        let bq = g.add_node(
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![
                    ("format".into(), AttrVal::Str("nvfp4".into())),
                    ("tensor_scale".into(), AttrVal::F64(0.5)),
                    ("tiled_scales".into(), AttrVal::Bool(true)),
                ],
            },
            vec![sw],
            vec![Shape::new(Dtype::U8, [256, 256]), Shape::new(Dtype::F8E4M3Fn, [2, 8, 32, 16])],
        );
        g.outputs = bq.clone();

        let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.gemm");
        assert_eq!(attr_str(&rep.attrs, "b_layout"), Some("nk"));
        assert_eq!(attr_str(&rep.attrs, "epilogue"), Some("swiglu"));
        assert_eq!(attr_str(&rep.attrs, "output_dtype"), Some("nvfp4"));
        assert_eq!(attr_bool(&rep.attrs, "tiled_scales"), Some(true));
        assert_eq!(attr_f64(&rep.attrs, "out_tensor_scale"), Some(0.5));
        assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(a), Some(w)]);
        assert_eq!(rep.results.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(bq[0]), Some(bq[1])]);
        assert_eq!(rep.replaced_nodes.len(), 4);
    }

    #[test]
    fn fuses_swiglu_into_block_quantize_with_escaping_activation() {
        let mut g = Graph::default();
        let x = g.add_param(0, Shape::new(Dtype::Bf16, [128, 512]));
        let sw = g.add_node(
            Op::Composite {
                name: "rime.swiglu".into(),
                version: 1,
                attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
            },
            vec![x],
            vec![Shape::new(Dtype::Bf16, [128, 256])],
        )[0];
        let bq = g.add_node(
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
            },
            vec![sw],
            vec![Shape::new(Dtype::F8E4M3Fn, [128, 256]), Shape::new(Dtype::F8E8M0Fnu, [128, 8])],
        );
        // `sw` also escapes as a graph output (saved activation for backward).
        g.outputs = vec![bq[0], bq[1], sw];

        let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.block_quantize");
        assert_eq!(attr_bool(&rep.attrs, "fused_gated_swiglu"), Some(true));
        assert_eq!(attr_i64(&rep.attrs, "input_parts"), Some(2));
        assert_eq!(attr_bool(&rep.attrs, "keep_activation"), Some(true));
        assert_eq!(rep.operands[0].value, Some(x));
        assert_eq!(
            rep.results.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(bq[0]), Some(bq[1]), Some(sw)]
        );
    }

    #[test]
    fn fuses_scaled_elementwise_prologue_into_block_quantize() {
        let mut g = Graph::default();
        let x = g.add_param(0, Shape::new(Dtype::Bf16, [128, 256]));
        let half = g.add_node(Op::Constant(ScalarConst::from_f32(0.5)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
        let hb = g.add_node(Op::Broadcast { dims: vec![] }, vec![half], vec![Shape::new(Dtype::F32, [128, 256])])[0];
        let xf = g.add_node(Op::Convert, vec![x], vec![Shape::new(Dtype::F32, [128, 256])])[0];
        let scaled = g.add_node(Op::Binary(BinaryOp::Mul), vec![xf, hb], vec![Shape::new(Dtype::F32, [128, 256])])[0];
        let x2 = g.add_node(Op::Convert, vec![scaled], vec![Shape::new(Dtype::Bf16, [128, 256])])[0];
        let bq = g.add_node(
            Op::Composite {
                name: "rime.block_quantize".into(),
                version: 1,
                attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
            },
            vec![x2],
            vec![Shape::new(Dtype::F8E4M3Fn, [128, 256]), Shape::new(Dtype::F8E8M0Fnu, [128, 8])],
        );
        g.outputs = bq;

        let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.block_quantize");
        assert!(attr_str(&rep.attrs, "prologue").is_some());
        assert_eq!(rep.operands[0].value, Some(x));
    }

    #[test]
    fn fuses_attention_backward_bshd_transposes() {
        let mut g = Graph::default();
        let q = g.add_param(0, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));
        let k = g.add_param(1, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
        let v = g.add_param(2, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
        let d_o = g.add_param(3, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));
        let lse = g.add_param(4, Shape::new(Dtype::F32, [16, 128]));
        let lse_tail = g.add_param(5, Shape::new(Dtype::F32, [16, 128]));
        let d_vec = g.add_param(6, Shape::new(Dtype::F32, [16, 128]));
        let z0 = g.add_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
        let dq_zeros = g.add_node(Op::Broadcast { dims: vec![] }, vec![z0], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];

        let qt = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![q], vec![Shape::new(Dtype::Bf16, [2, 8, 128, 64])])[0];
        let qr = g.add_node(Op::Reshape, vec![qt], vec![Shape::new(Dtype::Bf16, [16, 128, 64])])[0];
        let kt = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![k], vec![Shape::new(Dtype::Bf16, [2, 2, 128, 64])])[0];
        let kr = g.add_node(Op::Reshape, vec![kt], vec![Shape::new(Dtype::Bf16, [4, 128, 64])])[0];
        let vt = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![v], vec![Shape::new(Dtype::Bf16, [2, 2, 128, 64])])[0];
        let vr = g.add_node(Op::Reshape, vec![vt], vec![Shape::new(Dtype::Bf16, [4, 128, 64])])[0];
        let dot = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![d_o], vec![Shape::new(Dtype::Bf16, [2, 8, 128, 64])])[0];
        let dor = g.add_node(Op::Reshape, vec![dot], vec![Shape::new(Dtype::Bf16, [16, 128, 64])])[0];

        let bwd = g.add_node(
            Op::Composite {
                name: "rime.attention".into(),
                version: 1,
                attrs: vec![
                    ("direction".into(), AttrVal::Str("backward".into())),
                    ("mask".into(), AttrVal::Str("causal".into())),
                    ("scale".into(), AttrVal::F64(0.125)),
                ],
            },
            vec![qr, kr, vr, dor, lse, lse_tail, d_vec, dq_zeros],
            vec![
                Shape::new(Dtype::F32, [16, 128, 64]),
                Shape::new(Dtype::F32, [4, 128, 64]),
                Shape::new(Dtype::F32, [4, 128, 64]),
            ],
        );
        let dq_r = g.add_node(Op::Reshape, vec![bwd[0]], vec![Shape::new(Dtype::F32, [2, 8, 128, 64])])[0];
        let dq_bshd = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![dq_r], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
        let dk_r = g.add_node(Op::Reshape, vec![bwd[1]], vec![Shape::new(Dtype::F32, [2, 2, 128, 64])])[0];
        let dk_bshd = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![dk_r], vec![Shape::new(Dtype::F32, [2, 128, 2, 64])])[0];
        let dv_r = g.add_node(Op::Reshape, vec![bwd[2]], vec![Shape::new(Dtype::F32, [2, 2, 128, 64])])[0];
        let dv_bshd = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![dv_r], vec![Shape::new(Dtype::F32, [2, 128, 2, 64])])[0];
        g.outputs = vec![dq_bshd, dk_bshd, dv_bshd];

        let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.attention");
        assert_eq!(attr_str(&rep.attrs, "layout"), Some("bshd"));
        assert_eq!(attr_i64(&rep.attrs, "heads"), Some(8));
        assert_eq!(rep.operands[0].value, Some(q));
        assert_eq!(rep.operands[3].value, Some(d_o));
        assert_eq!(rep.operands[4].composite_dims, vec![2, 8, 128]);
        assert_eq!(rep.operands[7].composite_dims, vec![2, 128, 8, 64]);
        assert_eq!(
            rep.results.iter().map(|s| s.value).collect::<Vec<_>>(),
            vec![Some(dq_bshd), Some(dk_bshd), Some(dv_bshd)]
        );
        // 4 input chains + 3 output chains (14 nodes) + attention backward composite = 15 nodes.
        assert_eq!(rep.replaced_nodes.len(), 15);
    }

    #[test]
    fn fuses_recurrence_trailing_narrowing_casts() {
        let mut g = Graph::default();
        let q = g.add_param(0, Shape::new(Dtype::Bf16, [2, 64, 4, 64]));
        let k = g.add_param(1, Shape::new(Dtype::Bf16, [2, 64, 4, 64]));
        let v = g.add_param(2, Shape::new(Dtype::Bf16, [2, 64, 4, 64]));
        let h = g.add_param(3, Shape::new(Dtype::F32, [2, 1, 4, 64, 64]));
        let o_wide = g.add_node(
            Op::Composite {
                name: "rime.recurrence_chunk_o".into(),
                version: 1,
                attrs: vec![
                    ("decay".into(), AttrVal::Str("per_head".into())),
                    ("wide".into(), AttrVal::Bool(true)),
                ],
            },
            vec![q, k, v, h],
            vec![Shape::new(Dtype::F32, [2, 64, 4, 64])],
        )[0];
        let o_bf16 = g.add_node(Op::Convert, vec![o_wide], vec![Shape::new(Dtype::Bf16, [2, 64, 4, 64])])[0];

        let st_out = g.add_node(
            Op::Composite {
                name: "rime.recurrence_step_staged".into(),
                version: 1,
                attrs: vec![
                    ("decay".into(), AttrVal::Str("per_head".into())),
                    ("delta_rule".into(), AttrVal::Bool(true)),
                    ("has_output".into(), AttrVal::Bool(true)),
                ],
            },
            vec![q, k, v, h],
            vec![Shape::new(Dtype::F32, [2, 64, 4, 64]), Shape::new(Dtype::F32, [2, 4, 64, 64])],
        );
        let st_bf16 = g.add_node(Op::Convert, vec![st_out[0]], vec![Shape::new(Dtype::Bf16, [2, 64, 4, 64])])[0];
        g.outputs = vec![o_bf16, st_bf16, st_out[1]];

        let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 2);
        assert_eq!(plan.replacements[0].composite_name, "rime.recurrence_chunk_o");
        assert_eq!(attr_bool(&plan.replacements[0].attrs, "wide"), Some(false));
        assert_eq!(plan.replacements[0].results[0].value, Some(o_bf16));
        assert_eq!(plan.replacements[1].composite_name, "rime.recurrence_step_staged");
        assert_eq!(plan.replacements[1].results[0].dtype, Dtype::Bf16);
        assert_eq!(plan.replacements[1].results[0].value, Some(st_bf16));
    }
}
